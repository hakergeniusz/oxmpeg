// Native Sun AU / NeXT .snd demuxer for oxmpeg.
//
// C references:
//   libavformat/au.c    (au_probe, au_read_annotation, au_read_header)
//   libavformat/pcm.c   (ff_pcm_default_packet_size, ff_pcm_read_packet, ff_pcm_read_seek)
//
// The file starts with the 24-byte header below; an optional annotation field
// of `data offset - 24` bytes follows it, then the PCM payload:
//
//   ".snd"  u32be data offset  u32be data size  u32be encoding
//   u32be sample rate  u32be channels
//
// Multi-byte samples are big-endian (Sun convention). A data size of
// 0xFFFFFFFF means "read until EOF".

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
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;
use tracing::debug;

/// `AU_UNKNOWN_SIZE` from au.c: the data size field was not patched.
pub const AU_UNKNOWN_SIZE: u32 = u32::MAX;

/// `AU_UNKNOWN_SIZE` (0xFFFFFFFF) read as a signed 32-bit integer, i.e. `-1`.
/// FFmpeg's `data_size` is `int`; only this "negative" value is accepted,
/// every other negative data size is invalid data.
const AU_UNKNOWN_SIZE_SIGNED: i32 = i32::from_be_bytes(AU_UNKNOWN_SIZE.to_be_bytes());

/// `PCM_DEMUX_TARGET_FPS` from pcm.c.
const PCM_DEMUX_TARGET_FPS: i64 = 10;

// ---------------------------------------------------------------------------
// Codec mapping (codec_au_tags in au.c)
// ---------------------------------------------------------------------------

/// Map a Sun AU encoding number to a codec, following `codec_au_tags`.
pub fn au_tag_to_codec(tag: u32) -> Option<CodecId> {
    match tag {
        1 => Some(CodecId::PcmMulaw),
        2 => Some(CodecId::PcmS8),
        3 => Some(CodecId::PcmS16be),
        4 => Some(CodecId::PcmS24be),
        5 => Some(CodecId::PcmS32be),
        6 => Some(CodecId::PcmF32be),
        7 => Some(CodecId::PcmF64be),
        23 => Some(CodecId::AdpcmG726Le), // G.726LE encoding 23 (4-bit)
        24 => Some(CodecId::AdpcmG722),   // G.722 encoding 24
        25 => Some(CodecId::AdpcmG726Le), // G.726LE encoding 25 (3-bit)
        26 => Some(CodecId::AdpcmG726Le), // G.726LE encoding 26 (5-bit)
        27 => Some(CodecId::PcmAlaw),
        _ => None,
    }
}

/// Inverse of [`au_tag_to_codec`] for the encodings the muxer writes.
pub fn codec_to_au_tag(codec_id: CodecId) -> Option<u32> {
    match codec_id {
        CodecId::PcmMulaw => Some(1),
        CodecId::PcmS8 => Some(2),
        CodecId::PcmS16be => Some(3),
        CodecId::PcmS24be => Some(4),
        CodecId::PcmS32be => Some(5),
        CodecId::PcmF32be => Some(6),
        CodecId::PcmF64be => Some(7),
        CodecId::PcmAlaw => Some(27),
        CodecId::AdpcmG726Le => Some(23), // G.726LE encoding 23 (default)
        CodecId::AdpcmG722 => Some(24),   // G.722 encoding 24
        _ => None,
    }
}

/// `av_get_bits_per_sample()` for the codecs this format carries.
pub fn bits_per_sample(codec_id: CodecId) -> u32 {
    match codec_id {
        CodecId::PcmS8 | CodecId::PcmU8 | CodecId::PcmAlaw | CodecId::PcmMulaw => 8,
        CodecId::PcmS16le | CodecId::PcmS16be => 16,
        CodecId::PcmS24le | CodecId::PcmS24be => 24,
        CodecId::PcmS32le | CodecId::PcmS32be | CodecId::PcmF32le | CodecId::PcmF32be => 32,
        CodecId::PcmF64le | CodecId::PcmF64be => 64,
        // ADPCM codecs with variable bits per sample per encoding tag
        CodecId::AdpcmG726Le => 4, // default; actual bps depends on AU encoding tag (23→4, 25→3, 26→5)
        CodecId::AdpcmG722 => 16,  // G.722 is 16-bit per sample
        _ => 0,
    }
}

fn codec_to_sample_format(codec_id: CodecId) -> SampleFormat {
    match codec_id {
        CodecId::PcmS8 | CodecId::PcmU8 => SampleFormat::U8,
        CodecId::PcmS16le | CodecId::PcmS16be => SampleFormat::S16,
        CodecId::PcmS24le | CodecId::PcmS24be | CodecId::PcmS32le | CodecId::PcmS32be => {
            SampleFormat::S32
        }
        CodecId::PcmF32le | CodecId::PcmF32be => SampleFormat::Flt,
        CodecId::PcmF64le | CodecId::PcmF64be => SampleFormat::Dbl,
        // A-law / mu-law decode to signed 16-bit PCM.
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
// Annotation field (au_read_annotation in au.c)
// ---------------------------------------------------------------------------

/// Keys au.c recognises in the annotation field, matched case-insensitively.
const ANNOTATION_KEYS: [&str; 5] = ["title", "artist", "album", "track", "genre"];

/// Cap on the annotation bytes kept in memory; the rest is skipped. The
/// field length comes straight from the file, so it is untrusted.
const MAX_ANNOTATION: u64 = 1 << 20;

/// Parse the `key=value` annotation field.
///
/// Mirrors `au_read_annotation()`: pairs are NUL-terminated, a newline ends a
/// value and starts the next key, and parsing stops at the first NUL.
fn parse_annotations(bytes: &[u8], metadata: &mut Metadata) {
    for record in bytes.split(|b| *b == 0) {
        if record.is_empty() {
            break;
        }
        for line in record.split(|b| *b == b'\n') {
            let Some(eq) = line.iter().position(|b| *b == b'=') else {
                continue;
            };
            let key = String::from_utf8_lossy(&line[..eq]).to_ascii_lowercase();
            if !ANNOTATION_KEYS.contains(&key.as_str()) {
                continue;
            }
            let value = String::from_utf8_lossy(&line[eq + 1..]);
            metadata.set(&key, value.as_ref());
        }
    }
}

// ---------------------------------------------------------------------------
// Demuxer state
// ---------------------------------------------------------------------------

struct AuDemuxer {
    /// Absolute offset of the first sound byte (the header's data offset).
    data_offset: u64,
    /// Absolute offset just past the payload, or `u64::MAX` when unknown.
    data_end: u64,
    /// Block align used to split packets at sample boundaries.
    block_align: u32,
    /// Samples per second, for the time base and seeking.
    sample_rate: u32,
    /// Bit rate from the header, for seeking.
    bit_rate: i64,
    /// Next packet PTS in samples (the stream time base is 1/sample_rate).
    next_pts: i64,
    header_read: bool,
}

impl AuDemuxer {
    fn new() -> Self {
        Self {
            data_offset: 0,
            data_end: u64::MAX,
            block_align: 0,
            sample_rate: 0,
            bit_rate: 0,
            next_pts: 0,
            header_read: false,
        }
    }

    /// `ff_pcm_default_packet_size()` from pcm.c, in bytes.
    fn default_packet_size(&self) -> Result<usize> {
        if self.block_align == 0 {
            return Err(Error::InvalidData);
        }
        let block_align = i64::from(self.block_align);
        let max_samples = i64::from(i32::MAX) / block_align;
        let bitrate = self.bit_rate;
        let nb_samples = if bitrate > 0 {
            let samples = bitrate / 8 / PCM_DEMUX_TARGET_FPS / block_align;
            let samples = samples.clamp(1, max_samples);
            1i64 << (63 - samples.leading_zeros())
        } else {
            (4096 / block_align).clamp(1, max_samples)
        };
        Ok((block_align * nb_samples) as usize)
    }
}

// ---------------------------------------------------------------------------
// Demuxer trait implementation
// ---------------------------------------------------------------------------

impl Demuxer for AuDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        let mut magic = [0u8; 4];
        io.read_exact(&mut magic)?;
        if &magic != b".snd" {
            return Err(Error::InvalidData);
        }
        let data_offset = io.read_u32be()?;
        let data_size = io.read_i32be()?; /* data size in bytes */
        let encoding = io.read_u32be()?;
        let sample_rate = io.read_u32be()?;
        let channels = io.read_u32be()?;

        // FFmpeg reads `data_size` as a signed 32-bit integer and rejects every
        // negative value except `AU_UNKNOWN_SIZE` (0xFFFFFFFF == -1 as signed).
        if data_size < 0 && data_size != AU_UNKNOWN_SIZE_SIGNED {
            return Err(Error::InvalidData);
        }
        let data_size = u32::try_from(data_size).unwrap_or(AU_UNKNOWN_SIZE);

        if data_offset < 24 {
            return Err(Error::InvalidData);
        }
        if channels == 0 || sample_rate == 0 || sample_rate > i32::MAX as u32 {
            return Err(Error::InvalidData);
        }

        let codec_id = au_tag_to_codec(encoding).ok_or(Error::PatchwelcomeNotImplemented)?;
        let bps = bits_per_sample(codec_id);
        if bps == 0 {
            return Err(Error::PatchwelcomeNotImplemented);
        }

        let mut metadata = Metadata::new();
        if data_offset > 24 {
            let len = u64::from(data_offset) - 24;
            let keep = len.min(MAX_ANNOTATION) as usize;
            let bytes = io.read_up_to(keep)?;
            parse_annotations(&bytes, &mut metadata);
            let read = bytes.len() as u64;
            if read < len {
                io.skip(len - read)?;
            }
        }

        self.data_offset = u64::from(data_offset);
        self.data_end = if data_size == AU_UNKNOWN_SIZE {
            u64::MAX
        } else {
            self.data_offset.saturating_add(u64::from(data_size))
        };
        self.block_align = (bps * channels / 8).max(1);
        self.sample_rate = sample_rate;
        self.bit_rate = i64::from(channels) * i64::from(sample_rate) * i64::from(bps);
        self.next_pts = 0;
        self.header_read = true;

        let mut params = CodecParameters::new(codec_id, MediaType::Audio);
        params.sample_rate = sample_rate;
        params.sample_format = codec_to_sample_format(codec_id);
        params.channel_layout = default_channel_layout(channels);
        params.bits_per_coded_sample = bps;
        params.codec_tag = encoding;
        params.block_align = self.block_align;
        params.bit_rate = self.bit_rate;

        let mut stream = Stream::new(0, params);
        stream.time_base = Rational::new(1, sample_rate as i32);
        let duration = if data_size != AU_UNKNOWN_SIZE {
            (u64::from(data_size) << 3) as i64 / (i64::from(channels) * i64::from(bps))
        } else {
            0
        };
        stream.duration = duration;

        debug!(
            data_offset = self.data_offset,
            data_size, encoding, sample_rate, channels, "AU header"
        );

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
        let pos = io.tell()?;
        if pos >= self.data_end {
            return Err(Error::Eof);
        }

        let size = self.default_packet_size()?;
        let avail = self.data_end.saturating_sub(pos);
        let size = (size as u64).min(avail) as usize;
        let data = io.read_up_to(size)?;
        if data.is_empty() {
            return Err(Error::Eof);
        }

        let duration = data.len() as i64 / i64::from(self.block_align);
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

        // ff_pcm_read_seek() from pcm.c; with time base 1/sample_rate this is
        // timestamp samples * block_align bytes, rounded per the seek flags.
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

struct AuDemuxerFactory;

impl DemuxerFactory for AuDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "au",
            long_name: "Sun AU",
            extensions: "au,snd",
            mime_types: "audio/basic",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        // au_probe() from au.c.
        let buf = data.buf;
        if buf.len() < 24 || &buf[0..4] != b".snd" {
            return 0;
        }
        let nonzero = |off: usize| u32::from_be_bytes(buf[off..off + 4].try_into().unwrap()) != 0;
        if nonzero(4) && nonzero(8) && nonzero(12) && nonzero(16) && nonzero(20) {
            PROBE_SCORE_MAX
        } else {
            0
        }
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(AuDemuxer::new()))
    }
}

inventory::submit!(&AuDemuxerFactory as &dyn DemuxerFactory);
