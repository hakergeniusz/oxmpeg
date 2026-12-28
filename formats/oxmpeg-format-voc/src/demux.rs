// Native Creative Voice File (VOC) demuxer for oxmpeg.
//
// C references:
//   libavformat/voc.h        (VocType, ff_voc_magic, ff_voc_codec_tags)
//   libavformat/vocdec.c     (voc_probe, voc_read_header, voc_read_packet)
//   libavformat/voc_packet.c (ff_voc_get_packet)
//
// Layout: a 26-byte header, then a sequence of blocks.
//
//   "Creative Voice File\x1A"  u16le 26  u16le version  u16le check
//   <type:u8> <size:u24le> <payload>
//
// Type 1 (sound data) starts with a time constant and a codec tag, type 8
// (extended) overrides rate/channels, type 9 (new sound data) carries the
// exact sample rate, and type 2 continues the previous sound block.

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::rational::Rational;
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, PROBE_SCORE_MAX, ProbeData,
    Stream,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;
use tracing::debug;

/// `ff_voc_magic` without its terminating NUL.
pub const VOC_MAGIC: &[u8; 20] = b"Creative Voice File\x1A";

/// The fixed header size written by the muxer and required by vocdec.c.
pub const VOC_HEADER_SIZE: u16 = 26;

/// Block types from voc.h.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum VocType {
    Eof = 0x00,
    VoiceData = 0x01,
    VoiceDataCont = 0x02,
    Silence = 0x03,
    Marker = 0x04,
    Ascii = 0x05,
    RepetitionStart = 0x06,
    RepetitionEnd = 0x07,
    Extended = 0x08,
    NewVoiceData = 0x09,
}

impl VocType {
    fn from_u8(value: u8) -> Option<Self> {
        Some(match value {
            0x00 => Self::Eof,
            0x01 => Self::VoiceData,
            0x02 => Self::VoiceDataCont,
            0x03 => Self::Silence,
            0x04 => Self::Marker,
            0x05 => Self::Ascii,
            0x06 => Self::RepetitionStart,
            0x07 => Self::RepetitionEnd,
            0x08 => Self::Extended,
            0x09 => Self::NewVoiceData,
            _ => return None,
        })
    }
}

/// Packet payload cap, matching the `max_size <= 0` fallback in
/// ff_voc_get_packet().
const MAX_PACKET_SIZE: u32 = 2048;

// ---------------------------------------------------------------------------
// Codec mapping (ff_voc_codec_tags in voc.c)
// ---------------------------------------------------------------------------

/// Map a VOC codec tag to a codec, following `ff_voc_codec_tags`.
pub fn voc_tag_to_codec(tag: u16) -> Option<CodecId> {
    match tag {
        0x00 => Some(CodecId::PcmU8),
        0x01 => Some(CodecId::AdpcmSbpro4),
        0x02 => Some(CodecId::AdpcmSbpro3),
        0x03 => Some(CodecId::AdpcmSbpro2),
        0x04 => Some(CodecId::PcmS16le),
        0x06 => Some(CodecId::PcmAlaw),
        0x07 => Some(CodecId::PcmMulaw),
        0x0200 => Some(CodecId::AdpcmCt),
        _ => None,
    }
}

/// Inverse of [`voc_tag_to_codec`] for the tags the muxer writes.
pub fn codec_to_voc_tag(codec_id: CodecId) -> Option<u16> {
    match codec_id {
        CodecId::PcmU8 => Some(0x00),
        CodecId::AdpcmSbpro4 => Some(0x01),
        CodecId::AdpcmSbpro3 => Some(0x02),
        CodecId::AdpcmSbpro2 => Some(0x03),
        CodecId::PcmS16le => Some(0x04),
        CodecId::PcmAlaw => Some(0x06),
        CodecId::PcmMulaw => Some(0x07),
        CodecId::AdpcmCt => Some(0x0200),
        _ => None,
    }
}

/// `av_get_bits_per_sample()` for the codecs this format carries.
pub fn bits_per_sample(codec_id: CodecId) -> u32 {
    match codec_id {
        CodecId::PcmU8 | CodecId::PcmS8 | CodecId::PcmAlaw | CodecId::PcmMulaw => 8,
        CodecId::PcmS16le | CodecId::PcmS16be => 16,
        CodecId::PcmS24le | CodecId::PcmS24be => 24,
        CodecId::PcmS32le | CodecId::PcmS32be | CodecId::PcmF32le | CodecId::PcmF32be => 32,
        CodecId::PcmF64le | CodecId::PcmF64be => 64,
        CodecId::AdpcmSbpro2 => 2,
        CodecId::AdpcmSbpro3 => 3,
        CodecId::AdpcmSbpro4 | CodecId::AdpcmCt => 4,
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

/// Read a 24-bit little-endian value.
fn read_u24le(io: &mut BufferedIo) -> Result<u32> {
    let b0 = io.read_u8()?;
    let b1 = io.read_u8()?;
    let b2 = io.read_u8()?;
    Ok(u32::from(b0) | (u32::from(b1) << 8) | (u32::from(b2) << 16))
}

/// Resolve a block's reported size to the number of payload bytes that follow
/// the block header (type + 24-bit size), at which point `io` is positioned.
///
/// A reported size of zero means "read until end of file", matching
/// `ff_voc_get_packet()` in libavformat/voc_packet.c: when the size is zero,
/// FFmpeg requires a seekable input and falls back to
/// `voc->remaining_size = filesize - avio_tell(pb)`. The position used here is
/// right after the block header, exactly as FFmpeg's `avio_tell(pb)` is taken
/// after reading the block header.
///
/// This only applies to sound-data blocks whose size drives `remaining_size`;
/// auxiliary blocks (silence, marker, ...) keep their reported size so a
/// zero-size auxiliary block stays an empty block instead of swallowing the
/// rest of the file.
fn block_remaining_size(io: &mut BufferedIo, size: u32) -> Result<u32> {
    if size != 0 {
        return Ok(size);
    }
    if !io.is_seekable() {
        return Err(Error::InvalidData);
    }
    let filesize = io.size()?;
    let pos = io.tell()?;
    let remaining = filesize.checked_sub(pos).ok_or(Error::InvalidData)?;
    if remaining > i32::MAX as u64 {
        return Err(Error::InvalidData);
    }
    Ok(remaining as u32)
}

// ---------------------------------------------------------------------------
// Demuxer state
// ---------------------------------------------------------------------------

struct VocDemuxer {
    /// Bytes left in the current sound-data block.
    remaining_size: u32,
    /// Next packet PTS in samples (the stream time base is 1/sample_rate).
    next_pts: i64,
    sample_rate: u32,
    channels: u32,
    bits: u32,
    codec_id: CodecId,
    block_align: u32,
    header_read: bool,
}

impl VocDemuxer {
    fn new() -> Self {
        Self {
            remaining_size: 0,
            next_pts: 0,
            sample_rate: 0,
            channels: 1,
            bits: 0,
            codec_id: CodecId::None,
            block_align: 0,
            header_read: false,
        }
    }

    /// Consume `size` bytes of a block the demuxer does not interpret.
    fn skip_block(io: &mut BufferedIo, size: u32) -> Result<()> {
        io.skip(u64::from(size))
    }
}

// ---------------------------------------------------------------------------
// Demuxer trait implementation
// ---------------------------------------------------------------------------

impl Demuxer for VocDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        let mut magic = [0u8; 20];
        io.read_exact(&mut magic)?;
        if &magic != VOC_MAGIC {
            return Err(Error::InvalidData);
        }
        // voc_read_header(): header size 26 means exactly 4 bytes of version
        // and check follow (the probe validates the check value).
        let header_size = io.read_u16le()?;
        if header_size != VOC_HEADER_SIZE {
            return Err(Error::PatchwelcomeNotImplemented);
        }
        let _version = io.read_u16le()?;
        let _check = io.read_u16le()?;

        // Scan blocks until the first sound block establishes the stream
        // parameters. Unlike FFmpeg's AVFMTCTX_NOHEADER laziness this must
        // happen inside read_header(), which has to return a stream.
        let mut pending_channels: u32 = 1;
        let mut pending_rate: u32 = 0;
        loop {
            let block_type = io.read_u8()?;
            let size = read_u24le(io)?;
            let block_type = VocType::from_u8(block_type).ok_or(Error::InvalidData)?;

            match block_type {
                VocType::Eof => return Err(Error::InvalidData),
                VocType::VoiceData => {
                    let remaining = block_remaining_size(io, size)?;
                    if remaining < 2 {
                        return Err(Error::InvalidData);
                    }
                    let time_constant = io.read_u8()?;
                    let tag = u16::from(io.read_u8()?);
                    if self.sample_rate == 0 {
                        let time_rate = 1_000_000 / (256 - u32::from(time_constant));
                        // A preceding extended block wins over the time constant,
                        // like the `if (sample_rate)` override in voc_packet.c.
                        self.sample_rate = if pending_rate > 0 {
                            pending_rate
                        } else {
                            time_rate
                        };
                        self.channels = pending_channels;
                        self.codec_id = voc_tag_to_codec(tag).ok_or(Error::InvalidData)?;
                        self.bits = bits_per_sample(self.codec_id);
                    }
                    self.remaining_size = remaining - 2;
                    break;
                }
                VocType::VoiceDataCont => {
                    if self.sample_rate == 0 {
                        return Err(Error::InvalidData);
                    }
                    self.remaining_size = block_remaining_size(io, size)?;
                    break;
                }
                VocType::Extended => {
                    if size < 4 {
                        Self::skip_block(io, size)?;
                        continue;
                    }
                    let time_constant = io.read_u16le()?;
                    let _tag = io.read_u8()?;
                    let channels = u32::from(io.read_u8()?) + 1;
                    Self::skip_block(io, size - 4)?;
                    if self.sample_rate == 0 {
                        let denominator = channels * (65536 - u32::from(time_constant));
                        pending_rate = 256_000_000u32.checked_div(denominator).unwrap_or(0);
                        pending_channels = channels;
                    }
                }
                VocType::NewVoiceData => {
                    let remaining = block_remaining_size(io, size)?;
                    if remaining < 12 {
                        return Err(Error::InvalidData);
                    }
                    let rate = io.read_u32le()?;
                    let bits = u32::from(io.read_u8()?);
                    let channels = u32::from(io.read_u8()?);
                    let tag = io.read_u16le()?;
                    io.skip(4)?;
                    if self.sample_rate == 0 {
                        self.sample_rate = rate;
                        self.channels = channels.max(1);
                        self.codec_id = voc_tag_to_codec(tag).ok_or(Error::InvalidData)?;
                        self.bits = if bits > 0 {
                            bits
                        } else {
                            bits_per_sample(self.codec_id)
                        };
                    }
                    self.remaining_size = remaining - 12;
                    break;
                }
                // Silence is dropped (voc_packet.c skips it too), markers and
                // other auxiliary blocks carry no audio.
                VocType::Silence
                | VocType::Marker
                | VocType::Ascii
                | VocType::RepetitionStart
                | VocType::RepetitionEnd => Self::skip_block(io, size)?,
            }
        }

        if self.sample_rate == 0 || self.sample_rate > i32::MAX as u32 {
            return Err(Error::InvalidData);
        }
        self.block_align = (self.bits * self.channels / 8).max(1);
        self.header_read = true;

        let mut params = CodecParameters::new(self.codec_id, MediaType::Audio);
        params.sample_rate = self.sample_rate;
        params.sample_format = codec_to_sample_format(self.codec_id);
        params.channel_layout = default_channel_layout(self.channels);
        params.bits_per_coded_sample = self.bits;
        params.block_align = self.block_align;
        params.bit_rate =
            i64::from(self.sample_rate) * i64::from(self.channels) * i64::from(self.bits);

        let mut stream = Stream::new(0, params);
        stream.time_base = Rational::new(1, self.sample_rate as i32);

        debug!(
            sample_rate = self.sample_rate,
            channels = self.channels,
            bits = self.bits,
            codec = ?self.codec_id,
            "VOC header"
        );

        Ok(DemuxerHeader {
            streams: vec![stream],
            metadata: oxmpeg_core::metadata::Metadata::new(),
            duration: 0,
            start_time: 0,
            chapters: Vec::new(),
            programs: Vec::new(),
        })
    }

    fn read_packet(&mut self, io: &mut BufferedIo) -> Result<Packet> {
        if !self.header_read {
            return Err(Error::InvalidData);
        }
        loop {
            if self.remaining_size > 0 {
                let size = self.remaining_size.min(MAX_PACKET_SIZE);
                let data = io.read_up_to(size as usize)?;
                if data.is_empty() {
                    return Err(Error::Eof);
                }
                self.remaining_size -= data.len() as u32;
                let duration = data.len() as i64 / i64::from(self.block_align);
                let mut pkt = Packet::new();
                pkt.data = Buffer::from_slice(&data);
                pkt.pts = self.next_pts;
                pkt.dts = self.next_pts;
                pkt.duration = duration;
                pkt.stream_index = 0;
                pkt.flags = PacketFlags::KEY;
                self.next_pts += duration;
                return Ok(pkt);
            }

            let block_type = io.read_u8()?;
            let size = read_u24le(io)?;
            let block_type = VocType::from_u8(block_type).ok_or(Error::InvalidData)?;
            match block_type {
                VocType::Eof => return Err(Error::Eof),
                VocType::VoiceData => {
                    let remaining = block_remaining_size(io, size)?;
                    if remaining < 2 {
                        return Err(Error::InvalidData);
                    }
                    // Parameters were fixed by the first block; ignore any
                    // mid-stream change like ff_voc_get_packet().
                    io.skip(2)?;
                    self.remaining_size = remaining - 2;
                }
                VocType::VoiceDataCont => self.remaining_size = block_remaining_size(io, size)?,
                VocType::Extended => {
                    let skip = size.min(4);
                    io.skip(u64::from(skip))?;
                    Self::skip_block(io, size - skip)?;
                }
                VocType::NewVoiceData => {
                    let remaining = block_remaining_size(io, size)?;
                    if remaining < 12 {
                        return Err(Error::InvalidData);
                    }
                    io.skip(12)?;
                    self.remaining_size = remaining - 12;
                }
                VocType::Silence
                | VocType::Marker
                | VocType::Ascii
                | VocType::RepetitionStart
                | VocType::RepetitionEnd => Self::skip_block(io, size)?,
            }
        }
    }

    fn seek(
        &mut self,
        _io: &mut BufferedIo,
        _stream_index: usize,
        _timestamp: i64,
        _flags: oxmpeg_format::demuxer::SeekFlags,
    ) -> Result<()> {
        // vocdec.c only seeks through an index built while reading; without
        // one, byte seeking is not supported.
        Err(Error::InvalidArgument)
    }
}

// ---------------------------------------------------------------------------
// Factory / registration
// ---------------------------------------------------------------------------

struct VocDemuxerFactory;

impl DemuxerFactory for VocDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "voc",
            long_name: "Creative Voice",
            extensions: "voc",
            mime_types: "audio/x-voc",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        // voc_probe() from vocdec.c.
        let buf = data.buf;
        if buf.len() < 20 || &buf[0..20] != VOC_MAGIC {
            return 0;
        }
        if buf.len() < 26 {
            return 10;
        }
        let version = u16::from_le_bytes([buf[22], buf[23]]);
        let check = u16::from_le_bytes([buf[24], buf[25]]);
        if (!version).wrapping_add(0x1234) != check {
            return 10;
        }
        PROBE_SCORE_MAX
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(VocDemuxer::new()))
    }
}

inventory::submit!(&VocDemuxerFactory as &dyn DemuxerFactory);
