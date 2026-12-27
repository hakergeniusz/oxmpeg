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
use oxmpeg_core::channel_layout::{Channel, ChannelLayout, ChannelOrder};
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
use oxmpeg_format::id3v2;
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
// CHAN channel-layout chunk (ff_mov_read_chan in libavformat/mov_chan.c)
// ---------------------------------------------------------------------------

/// Parse an AIFF `CHAN` channel-layout chunk, mirroring FFmpeg's
/// `ff_mov_read_chan()` (libavformat/mov_chan.c).
///
/// Chunk body (big-endian unless noted):
///   layout_tag (u32), bitmap (u32), num_descriptions (u32),
///   then num_descriptions x 20-byte descriptions:
///     mChannelLabel (u32 BE), mChannelFlags (u32 BE),
///     mCoordinates[3] (3 x f32 LE — skipped).
///
/// `layout_tag == 0` means per-channel descriptions; `1 << 16` means a WAVE
/// channel bitmap; any other tag with a nonzero low 16 bits is a standard
/// layout tag whose low 16 bits are the channel count.
///
/// Like FFmpeg, a parsed layout only replaces the current one when the
/// channel count is unset or matches, so CHAN refines (never contradicts)
/// the layout already established by COMM.
fn parse_chan(io: &mut BufferedIo, layout: &mut ChannelLayout, size: u64) -> Result<()> {
    const USE_DESCRIPTIONS: u32 = 0;
    const USE_BITMAP: u32 = 0x0001_0000;

    if size < 12 {
        return Err(Error::InvalidData);
    }
    let layout_tag = io.read_u32be()?;
    let bitmap = io.read_u32be()?;
    let num_descr = io.read_u32be()?;
    let mut consumed = 12u64;

    if layout_tag == USE_DESCRIPTIONS {
        let needed = u64::from(num_descr)
            .checked_mul(20)
            .ok_or(Error::InvalidData)?;
        if size < consumed + needed {
            return io.skip(size - consumed).map(|_| ());
        }
        let mut channels = Vec::with_capacity(num_descr as usize);
        let mut all_mapped = true;
        for _ in 0..num_descr {
            let label = io.read_u32be()?;
            io.skip(4)?; // mChannelFlags
            io.skip(12)?; // mCoordinates[3]
            consumed += 20;
            match chan_label_to_channel(label) {
                Some(channel) => channels.push(channel),
                None => all_mapped = false,
            }
        }
        // Only apply when every label maps to a channel we can represent.
        // Dropping unknown/unused labels would produce a wrong layout.
        if all_mapped {
            apply_chan_channels(layout, channels);
        }
    } else if layout_tag == USE_BITMAP {
        if (layout.nb_channels <= 0 || bitmap.count_ones() as i32 == layout.nb_channels)
            && bitmap < 0x40000
        {
            *layout = ChannelLayout::from_wav_channel_mask(bitmap);
        }
    } else if layout_tag & 0xFFFF != 0 {
        let nb_channels = (layout_tag & 0xFFFF) as usize;
        if (layout.nb_channels <= 0 || nb_channels == layout.nb_channels as usize)
            && let Some(channels) = chan_layout_tag_channels(layout_tag)
        {
            apply_chan_channels(layout, channels.to_vec());
        }
    }

    io.skip(size - consumed)?;
    Ok(())
}

/// Replace `layout` with the parsed channels when the channel count is unset
/// or matches, mirroring FFmpeg's conservative CHAN handling.
fn apply_chan_channels(layout: &mut ChannelLayout, channels: Vec<Channel>) {
    if channels.is_empty() {
        return;
    }
    let nb = channels.len() as i32;
    if layout.nb_channels > 0 && layout.nb_channels != nb {
        return;
    }
    layout.nb_channels = nb;
    layout.channels = channels;
    layout.order = ChannelOrder::Custom;
}

/// Map an Apple channel label (`mChannelLabel`) to an oxmpeg `Channel`,
/// mirroring FFmpeg's `mov_get_channel_id()` (libavformat/mov_chan.c).
/// Returns `None` for labels with no oxmpeg counterpart.
fn chan_label_to_channel(label: u32) -> Option<Channel> {
    match label {
        0 => None, // AV_CHAN_UNUSED
        1 => Some(Channel::FrontLeft),
        2 => Some(Channel::FrontRight),
        3 => Some(Channel::FrontCenter),
        4 => Some(Channel::LowFrequency),
        5 => Some(Channel::BackLeft),
        6 => Some(Channel::BackRight),
        7 => Some(Channel::FrontLeftOfCenter),
        8 => Some(Channel::FrontRightOfCenter),
        9 => Some(Channel::BackCenter),
        10 => Some(Channel::SideLeft),
        11 => Some(Channel::SideRight),
        12 => Some(Channel::TopCenter),
        13 => Some(Channel::TopFrontLeft),
        14 => Some(Channel::TopFrontCenter),
        15 => Some(Channel::TopFrontRight),
        16 => Some(Channel::TopBackLeft),
        17 => Some(Channel::TopBackCenter),
        18 => Some(Channel::TopBackRight),
        35 => Some(Channel::WideLeft),
        36 => Some(Channel::WideRight),
        37 => Some(Channel::LowFrequency2),
        38 => Some(Channel::StereoLeft),
        39 => Some(Channel::StereoRight),
        _ => None, // AV_CHAN_UNKNOWN or unsupported
    }
}

/// Standard CHAN layout tags and their channel lists, from FFmpeg's
/// `mov_ch_layout_map` (libavformat/mov_chan.c). The tag packs the layout id
/// in the high 16 bits and the channel count in the low 16 bits.
fn chan_layout_tag_channels(tag: u32) -> Option<&'static [Channel]> {
    match tag {
        0x0064_0001 => Some(&[Channel::FrontCenter]), // MONO
        0x0065_0002 => Some(&[Channel::FrontLeft, Channel::FrontRight]), // STEREO
        0x0071_0003 => {
            Some(&[
                Channel::FrontLeft,
                Channel::FrontRight,
                Channel::FrontCenter,
            ]) // MPEG_3_0_A
        }
        0x0079_0006 => Some(&[
            Channel::FrontLeft,
            Channel::FrontRight,
            Channel::FrontCenter,
            Channel::LowFrequency,
            Channel::SideLeft,
            Channel::SideRight,
        ]), // MPEG_5_1_A
        0x00BD_0008 => Some(&[
            Channel::FrontLeft,
            Channel::FrontRight,
            Channel::FrontCenter,
            Channel::LowFrequency,
            Channel::BackLeft,
            Channel::BackRight,
            Channel::SideLeft,
            Channel::SideRight,
        ]), // WAVE_7_1
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// ID3v2 metadata chunk (ff_id3v2_read in libavformat/aiffdec.c)
// ---------------------------------------------------------------------------

/// Parse an AIFF `ID3 ` chunk as an ID3v2 tag, mirroring FFmpeg's
/// `ff_id3v2_read()` path in aiffdec.c. Text frames are merged into the
/// container metadata (first occurrence wins, like FFmpeg's ID3v2 reader)
/// and any `CHAP` frames are collected for chapter extraction.
fn read_id3v2(
    io: &mut BufferedIo,
    metadata: &mut Metadata,
    id3_tags: &mut Vec<id3v2::Id3v2Tag>,
    size: u64,
) -> Result<()> {
    let data = io.read_up_to(size as usize)?;
    let read = data.len() as u64;
    if read < size {
        // Tolerate a truncated header like FFmpeg's "header parser hit EOF".
        let _ = io.skip(size - read);
    }
    if let Ok(Some((tag, _))) = id3v2::parse_tag(&data) {
        for (key, value) in tag.metadata.iter() {
            if metadata.get(key).is_none() {
                metadata.set(key, value);
            }
        }
        id3_tags.push(tag);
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
        let mut id3_tags: Vec<id3v2::Id3v2Tag> = Vec::new();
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
            } else if chunk_tag == *b"ID3 " {
                read_id3v2(io, &mut metadata, &mut id3_tags, size as u64)?;
            } else if chunk_tag == *b"CHAN" {
                parse_chan(io, &mut params.channel_layout, size as u64)?;
            } else {
                // 'wave' extradata and unknown chunks are skipped.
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
            chapters: id3v2::chapters(&id3_tags),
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
