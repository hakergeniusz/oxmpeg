// Native AIFF / AIFF-C demuxer for oxmpeg.
//
// C references:
//   libavformat/aiffdec.c  (aiff_probe, aiff_read_header, get_aiff_header, aiff_read_packet)
//   libavformat/aiff.c     (ff_codec_aiff_tags)
//   libavformat/pcm.c      (ff_pcm_read_seek)
//
// AIFF stores everything big-endian: FORM size, COMM fields and the PCM
// samples. AIFF-C keeps the same chunk layout but adds an FVER chunk and a
// compression fourcc in COMM; 'sowt' is little-endian PCM, 'fl32'/'fl64' are
// IEEE floats, 'alaw'/'ulaw' are companded. Packet framing matches FFmpeg:
// MAX_SIZE (4096) aligned down to whole blocks.

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::rational::Rational;
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, PROBE_SCORE_MAX, ProbeData,
    SeekFlags, Stream,
};
use oxmpeg_format::io::{BufferedIo, read_tag};
use oxmpeg_format::registry::DemuxerFactory;
use tracing::debug;

use crate::extended::decode_sample_rate;

/// Plain AIFF: the sample rate is authoritative and the codec follows the
/// sample size (AIFF has no compression tag).
pub const AIFF: u32 = 0;
/// AIFF-C version 1, the value stored in the FVER chunk.
pub const AIFF_C_VERSION1: u32 = 0xA2805140;

/// FFmpeg's MAX_SIZE in aiffdec.c: packet payload cap before block alignment.
const MAX_SIZE: u32 = 4096;

// ---------------------------------------------------------------------------
// Codec / format mapping (libavformat/aiff.c, libavformat/aiffdec.c)
// ---------------------------------------------------------------------------

/// `aiff_codec_get_id()` from aiffdec.c.
fn aiff_codec_get_id(bits_per_sample: u32) -> CodecId {
    if bits_per_sample <= 8 {
        CodecId::PcmS8
    } else if bits_per_sample <= 16 {
        CodecId::PcmS16be
    } else if bits_per_sample <= 24 {
        CodecId::PcmS24be
    } else if bits_per_sample <= 32 {
        CodecId::PcmS32be
    } else {
        CodecId::None
    }
}

/// `av_get_bits_per_sample()` for the codecs this demuxer produces.
fn bits_per_sample(codec_id: CodecId) -> u32 {
    match codec_id {
        CodecId::PcmS8 | CodecId::PcmU8 | CodecId::PcmAlaw | CodecId::PcmMulaw => 8,
        CodecId::PcmS16le | CodecId::PcmS16be => 16,
        CodecId::PcmS24le | CodecId::PcmS24be => 24,
        CodecId::PcmS32le | CodecId::PcmS32be | CodecId::PcmF32le | CodecId::PcmF32be => 32,
        CodecId::PcmF64le | CodecId::PcmF64be => 64,
        _ => 0,
    }
}

/// Map an AIFF-C compression fourcc to a codec, following `ff_codec_aiff_tags`.
///
/// Only the PCM family is represented; compressed AIFF-C codecs (MACE, GSM,
/// ADPCM, QDM2...) map to `CodecId::None` and are demuxed as opaque blocks.
fn codec_tag_to_id(tag: &[u8; 4]) -> CodecId {
    if tag == b"NONE" || tag == b"twos" {
        CodecId::PcmS16be
    } else if tag == b"sowt" {
        CodecId::PcmS16le
    } else if tag == b"raw " {
        CodecId::PcmU8
    } else if tag == b"in24" {
        CodecId::PcmS24be
    } else if tag == b"in32" {
        CodecId::PcmS32be
    } else if tag == b"fl32" {
        CodecId::PcmF32be
    } else if tag == b"fl64" {
        CodecId::PcmF64be
    } else if tag == b"alaw" {
        CodecId::PcmAlaw
    } else if tag == b"ulaw" {
        CodecId::PcmMulaw
    } else {
        CodecId::None
    }
}

fn codec_id_to_sample_format(codec_id: CodecId) -> SampleFormat {
    match codec_id {
        CodecId::PcmS8 | CodecId::PcmU8 => SampleFormat::U8,
        CodecId::PcmS16le | CodecId::PcmS16be => SampleFormat::S16,
        CodecId::PcmS24le | CodecId::PcmS24be | CodecId::PcmS32le | CodecId::PcmS32be => {
            SampleFormat::S32
        }
        CodecId::PcmF32le | CodecId::PcmF32be => SampleFormat::Flt,
        CodecId::PcmF64le | CodecId::PcmF64be => SampleFormat::Dbl,
        // A-law / mu-law are decoded to signed 16-bit PCM.
        CodecId::PcmAlaw | CodecId::PcmMulaw => SampleFormat::S16,
        _ => SampleFormat::None,
    }
}

fn default_channel_layout(channels: u32) -> ChannelLayout {
    match channels {
        1 => ChannelLayout::mono(),
        2 => ChannelLayout::stereo(),
        6 => ChannelLayout::surround_5_1(),
        8 => ChannelLayout::surround_7_1(),
        n => ChannelLayout::unspec(n as i32),
    }
}

// ---------------------------------------------------------------------------
// Metadata string chunks (get_meta in aiffdec.c)
// ---------------------------------------------------------------------------

/// Read a NUL-terminated metadata string of `size` bytes.
///
/// The chunk is bounded by the FORM size, but a malformed size field can claim
/// gigabytes; only the first MiB is kept as a tag and the rest is skipped.
fn read_meta(io: &mut BufferedIo, metadata: &mut Metadata, key: &str, size: u64) -> Result<()> {
    const MAX_META: u64 = 1 << 20;
    let len = size.min(MAX_META) as usize;
    let buf = io.read_up_to(len)?;
    let value = String::from_utf8_lossy(&buf);
    let value = value.trim_end_matches('\0');
    if !value.is_empty() {
        metadata.set(key, value);
    }
    let read = buf.len() as u64;
    if read < size {
        io.skip(size - read)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Demuxer state
// ---------------------------------------------------------------------------

struct AiffDemuxer {
    /// Absolute offset of the first sound byte.
    data_offset: u64,
    /// Absolute offset just past the SSND payload.
    data_end: u64,
    /// Block align used to split packets at sample boundaries.
    block_align: u32,
    /// Samples per block (1 for every PCM codec).
    block_duration: i32,
    /// Samples per second, for seeking.
    sample_rate: u32,
    /// Bit rate from COMM, for seeking.
    bit_rate: i64,
    /// Next packet PTS in samples (the stream time base is 1/sample_rate).
    next_pts: i64,
    header_read: bool,
}

impl AiffDemuxer {
    fn new() -> Self {
        Self {
            data_offset: 0,
            data_end: 0,
            block_align: 0,
            block_duration: 1,
            sample_rate: 0,
            bit_rate: 0,
            next_pts: 0,
            header_read: false,
        }
    }

    /// Parse a COMM chunk, filling `params` and returning the frame count.
    ///
    /// Follows `get_aiff_header()` in aiffdec.c. The caller handles the
    /// chunk padding byte.
    fn parse_comm(
        &mut self,
        io: &mut BufferedIo,
        size: i64,
        version: u32,
        params: &mut CodecParameters,
    ) -> Result<u32> {
        if size < 18 {
            return Err(Error::InvalidData);
        }
        let mut remaining = size;

        let channels = u32::from(io.read_u16be()?);
        if params.channel_layout.nb_channels > 0
            && params.channel_layout.nb_channels != channels as i32
        {
            return Err(Error::InvalidData);
        }
        let num_frames = io.read_u32be()?;
        let mut bits = u32::from(io.read_u16be()?);

        let mut extended = [0u8; 10];
        extended[..2].copy_from_slice(&io.read_u16be()?.to_be_bytes());
        extended[2..].copy_from_slice(&io.read_u64be()?.to_be_bytes());
        let sample_rate = decode_sample_rate(&extended).ok_or(Error::InvalidData)?;
        remaining -= 18;

        // AIFF-C keeps the version and a compression tag inside COMM.
        let mut version = version;
        let mut codec_tag = 0u32;
        let mut codec_id = CodecId::None;
        if remaining < 4 {
            version = AIFF;
        } else if version == AIFF_C_VERSION1 {
            let tag = read_tag(io)?;
            codec_tag = u32::from_le_bytes(tag);
            codec_id = codec_tag_to_id(&tag);
            remaining -= 4;
        }

        if version != AIFF_C_VERSION1 || codec_id == CodecId::PcmS16be {
            // Plain AIFF (or AIFF-C 'NONE'/'twos'): the sample size decides.
            codec_id = aiff_codec_get_id(bits);
            bits = bits_per_sample(codec_id);
            self.block_duration = 1;
        } else {
            // Every codec this demuxer decodes (PCM, float PCM, A-law,
            // mu-law) consumes one block per frame.
            self.block_duration = 1;
        }

        if self.block_align == 0 {
            // av_get_bits_per_sample(codec_id), falling back to the COMM
            // value for codecs we do not know (FFmpeg would set a codec
            // specific block align for those).
            let codec_bits = bits_per_sample(codec_id);
            let align_bits = if codec_bits > 0 { codec_bits } else { bits };
            self.block_align = (align_bits * channels) >> 3;
        }

        self.sample_rate = sample_rate;
        if self.block_duration > 0 {
            self.bit_rate = (i64::from(sample_rate) * i64::from(self.block_align) * 8)
                / i64::from(self.block_duration);
            if self.bit_rate < 0 {
                self.bit_rate = 0;
            }
        }

        params.codec_id = codec_id;
        params.media_type = MediaType::Audio;
        params.sample_rate = sample_rate;
        params.sample_format = codec_id_to_sample_format(codec_id);
        params.channel_layout = default_channel_layout(channels);
        params.bits_per_coded_sample = bits;
        params.codec_tag = codec_tag;
        params.block_align = self.block_align;
        params.bit_rate = self.bit_rate;

        if remaining > 0 {
            io.skip(remaining as u64)?;
        }
        Ok(num_frames)
    }
}

// ---------------------------------------------------------------------------
// Demuxer trait implementation
// ---------------------------------------------------------------------------

impl Demuxer for AiffDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        if read_tag(io)? != *b"FORM" {
            return Err(Error::InvalidData);
        }
        let mut filesize = i64::from(io.read_u32be()?);
        if filesize < 4 {
            return Err(Error::InvalidData);
        }
        let form_type = read_tag(io)?;
        let mut version = AIFF_C_VERSION1;
        if form_type == *b"AIFF" {
            version = AIFF;
        } else if form_type != *b"AIFC" {
            return Err(Error::InvalidData);
        }
        filesize -= 4;

        let mut params = CodecParameters::new(CodecId::None, MediaType::Audio);
        let mut metadata = Metadata::new();
        let mut num_frames = 0u32;
        let mut offset = 0u64;
        let mut got_sound = false;

        while filesize > 0 {
            let chunk_tag = match read_tag(io) {
                Ok(tag) => tag,
                // A truncated FORM size at EOF is tolerated once the sound
                // chunk and COMM were seen, like FFmpeg's "header parser hit
                // EOF" path.
                Err(Error::Eof) => break,
                Err(e) => return Err(e),
            };
            let size = i64::from(io.read_u32be()?);
            let padding = size & 1;
            filesize -= size + 8;

            if chunk_tag == *b"COMM" {
                num_frames = self.parse_comm(io, size, version, &mut params)?;
                // COMM after SSND: the header is complete.
                if offset > 0 {
                    got_sound = true;
                }
            } else if chunk_tag == *b"SSND" {
                if size < 8 {
                    return Err(Error::InvalidData);
                }
                self.data_end = io.tell()?.saturating_add(size as u64);
                let data_offset = u64::from(io.read_u32be()?);
                let _block_size = io.read_u32be()?;
                offset = data_offset.saturating_add(io.tell()?);
                self.data_offset = offset;
                if self.block_align > 0 && !io.is_seekable() {
                    // Assume COMM was already parsed.
                    got_sound = true;
                } else if !io.is_seekable() {
                    return Err(Error::InvalidData);
                } else {
                    io.skip((size - 8) as u64)?;
                }
            } else if chunk_tag == *b"FVER" {
                version = io.read_u32be()?;
            } else if chunk_tag == *b"NAME" {
                read_meta(io, &mut metadata, "title", size as u64)?;
            } else if chunk_tag == *b"AUTH" {
                read_meta(io, &mut metadata, "author", size as u64)?;
            } else if chunk_tag == *b"(c) " {
                read_meta(io, &mut metadata, "copyright", size as u64)?;
            } else if chunk_tag == *b"ANNO" {
                read_meta(io, &mut metadata, "comment", size as u64)?;
            } else {
                // ID3 tags, CHAN layouts, 'wave' extradata and unknown chunks
                // are skipped.
                io.skip(size as u64)?;
            }

            if got_sound {
                break;
            }
            if padding != 0 {
                filesize -= 1;
                io.skip(1)?;
            }
        }

        if self.block_align == 0 {
            return Err(Error::InvalidData);
        }
        if self.block_duration < 0 || params.sample_rate == 0 {
            return Err(Error::InvalidData);
        }

        // Position the stream at the first block.
        io.seek(offset)?;

        let mut stream = Stream::new(0, params);
        stream.time_base = Rational::new(1, self.sample_rate as i32);
        stream.nb_frames = i64::from(num_frames);
        stream.duration = i64::from(num_frames) * i64::from(self.block_duration);
        let duration = stream.duration;

        debug!(
            data_offset = offset,
            data_end = self.data_end,
            block_align = self.block_align,
            sample_rate = self.sample_rate,
            num_frames,
            "AIFF header"
        );

        self.next_pts = 0;
        self.header_read = true;

        Ok(DemuxerHeader {
            streams: vec![stream],
            metadata,
            duration,
            start_time: 0,
            chapters: Vec::new(),
            programs: Vec::new(),
        })
    }

    fn read_packet(&mut self, io: &mut BufferedIo) -> Result<Packet> {
        if !self.header_read {
            return Err(Error::InvalidData);
        }
        if self.block_align == 0 {
            return Err(Error::InvalidData);
        }

        let pos = io.tell()?;
        let max_size = self.data_end.saturating_sub(pos);
        if max_size == 0 {
            return Err(Error::Eof);
        }

        // aiff_read_packet(): align the 4096-byte cap down to whole blocks.
        let mut size = (MAX_SIZE / self.block_align) * self.block_align;
        if size == 0 {
            return Err(Error::InvalidData);
        }
        size = size.min(max_size.min(u64::from(u32::MAX)) as u32);

        let data = io.read_up_to(size as usize)?;
        if data.is_empty() {
            return Err(Error::Eof);
        }
        let duration =
            (data.len() as i64 / i64::from(self.block_align)) * i64::from(self.block_duration);

        let mut pkt = Packet::new();
        pkt.data = Buffer::from_slice(&data);
        pkt.pts = self.next_pts;
        pkt.dts = self.next_pts;
        pkt.duration = duration;
        pkt.stream_index = 0;
        pkt.flags = PacketFlags::KEY;
        pkt.pos = pos as i64;

        self.next_pts += duration;
        Ok(pkt)
    }

    fn seek(
        &mut self,
        io: &mut BufferedIo,
        stream_index: usize,
        timestamp: i64,
        flags: SeekFlags,
    ) -> Result<()> {
        if !self.header_read || stream_index != 0 {
            return Err(Error::InvalidArgument);
        }
        if self.sample_rate == 0 || self.block_align == 0 {
            return Err(Error::InvalidArgument);
        }

        // ff_pcm_read_seek() from libavformat/pcm.c; with time_base
        // 1/sample_rate this reduces to timestamp samples * block_align bytes.
        let byte_rate = if self.bit_rate > 0 {
            self.bit_rate / 8
        } else {
            i64::from(self.block_align) * i64::from(self.sample_rate)
        };
        if byte_rate <= 0 {
            return Err(Error::InvalidArgument);
        }

        let timestamp = timestamp.max(0);
        let num = (timestamp as i128) * i128::from(byte_rate);
        let den = i128::from(self.sample_rate) * i128::from(self.block_align);
        let samples = if flags.contains(SeekFlags::BACKWARD) {
            num.div_euclid(den)
        } else {
            // Round up, like AV_ROUND_UP in ff_pcm_read_seek().
            num / den + i128::from(num % den != 0)
        };
        let samples = samples.max(0) as u64;
        let offset = samples * u64::from(self.block_align);
        let target = self.data_offset.saturating_add(offset).min(self.data_end);

        io.seek(target)?;
        self.next_pts =
            target.saturating_sub(self.data_offset) as i64 / i64::from(self.block_align);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Factory / registration
// ---------------------------------------------------------------------------

struct AiffDemuxerFactory;

impl DemuxerFactory for AiffDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "aiff",
            long_name: "Audio IFF",
            extensions: "aif,aiff,afc,aifc",
            mime_types: "audio/aiff",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        // aiff_probe() from libavformat/aiffdec.c.
        let buf = data.buf;
        if buf.len() < 12 {
            return 0;
        }
        if &buf[0..4] == b"FORM"
            && u32::from_be_bytes([buf[4], buf[5], buf[6], buf[7]]) >= 4
            && buf[8] == b'A'
            && buf[9] == b'I'
            && buf[10] == b'F'
            && (buf[11] == b'F' || buf[11] == b'C')
        {
            PROBE_SCORE_MAX
        } else {
            0
        }
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(AiffDemuxer::new()))
    }
}

inventory::submit!(&AiffDemuxerFactory as &dyn DemuxerFactory);
