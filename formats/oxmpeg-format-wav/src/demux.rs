// Native WAV demuxer for oxmpeg.
//
// C references:
//   libavformat/wavdec.c   (wav_probe, wav_read_header, wav_read_packet, wav_read_seek)
//   libavformat/riffdec.c  (ff_get_wav_header, parse_waveformatex)
//   libavformat/pcm.c      (ff_pcm_default_packet_size, ff_pcm_read_seek)
//
// Packet framing deliberately follows FFmpeg: `ff_pcm_default_packet_size()`
// picks a multiple of block_align derived from the bitrate, rounded down to a
// power of two. For 48 kHz stereo s16le that is 4096 samples (16384 bytes).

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
use tracing::{debug, warn};

use crate::{BEXT_RAW_KEY, DISP_KEY, INST_KEY, encode_hex};

const WAVE_FORMAT_PCM: u16 = 0x0001;
const WAVE_FORMAT_ADPCM: u16 = 0x0002;
const WAVE_FORMAT_IEEE_FLOAT: u16 = 0x0003;
const WAVE_FORMAT_ALAW: u16 = 0x0006;
const WAVE_FORMAT_MULAW: u16 = 0x0007;
const WAVE_FORMAT_IMA_ADPCM: u16 = 0x0011;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

/// Maximum number of fmt-chunk bytes we parse. WAVEFORMATEXTENSIBLE needs 40.
const FMT_PARSE_BYTES: u64 = 64;

/// Fixed BEXT header size before the coding history (EBU Tech 3285).
const BEXT_FIXED_SIZE: u64 = 602;

/// FFmpeg caps the BEXT coding history at 1 MiB (wavdec.c).
const BEXT_MAX_CODING_HISTORY: u64 = 1 << 20;

// Sony Wave64 GUIDs (libavformat/w64.c). A Wave64 file is a RIFF-like
// structure whose chunk ids are 16-byte GUIDs and whose sizes are 64-bit
// and include the 24-byte chunk header (GUID + size). Shared with the
// Wave64 muxer in `w64.rs`.
pub(crate) const W64_GUID_RIFF: [u8; 16] = [
    b'r', b'i', b'f', b'f', 0x2E, 0x91, 0xCF, 0x11, 0xA5, 0xD6, 0x28, 0xDB, 0x04, 0xC1, 0x00, 0x00,
];
pub(crate) const W64_GUID_WAVE: [u8; 16] = [
    b'w', b'a', b'v', b'e', 0xF3, 0xAC, 0xD3, 0x11, 0x8C, 0xD1, 0x00, 0xC0, 0x4F, 0x8E, 0xDB, 0x8A,
];
pub(crate) const W64_GUID_FMT: [u8; 16] = [
    b'f', b'm', b't', b' ', 0xF3, 0xAC, 0xD3, 0x11, 0x8C, 0xD1, 0x00, 0xC0, 0x4F, 0x8E, 0xDB, 0x8A,
];
pub(crate) const W64_GUID_FACT: [u8; 16] = [
    b'f', b'a', b'c', b't', 0xF3, 0xAC, 0xD3, 0x11, 0x8C, 0xD1, 0x00, 0xC0, 0x4F, 0x8E, 0xDB, 0x8A,
];
pub(crate) const W64_GUID_DATA: [u8; 16] = [
    b'd', b'a', b't', b'a', 0xF3, 0xAC, 0xD3, 0x11, 0x8C, 0xD1, 0x00, 0xC0, 0x4F, 0x8E, 0xDB, 0x8A,
];

/// Largest `inst` chunk we buffer. The chunk is 7 bytes (baseNote, detune,
/// gain, lowNote, highNote, lowVelocity, highVelocity), so this only guards
/// against a malformed size field.
const MAX_INST_CHUNK: u64 = 1 << 20;

/// Chunk kinds the demuxer reacts to, shared by RIFF and Wave64.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ChunkKind {
    Fmt,
    Data,
    Fact,
    Disp,
    Inst,
    Bext,
    Pad,
    Other,
}

/// Largest `DISP` chunk we buffer. Artwork is usually a small BMP/TIFF, so this
/// only guards against a malformed size field.
const MAX_DISP_CHUNK: u64 = 1 << 20;

// ---------------------------------------------------------------------------
// Codec / format mapping (libavformat/riffdec.c, libavformat/utils.c)
// ---------------------------------------------------------------------------

/// `ff_get_pcm_codec_id(bps, 0, be, ~1)` from libavformat/utils.c.
/// For WAVE_FORMAT_PCM every sample size except 8 bits is signed.
fn pcm_codec_id(bits_per_sample: u32, big_endian: bool) -> Option<CodecId> {
    if bits_per_sample == 0 || bits_per_sample > 64 {
        return None;
    }
    let bytes = (bits_per_sample + 7) >> 3;
    let signed = bytes > 1; // sflags == ~1: bit 0 clear, all others set
    match (bytes, signed, big_endian) {
        (1, false, _) => Some(CodecId::PcmU8),
        (2, true, false) => Some(CodecId::PcmS16le),
        (2, true, true) => Some(CodecId::PcmS16be),
        (3, true, false) => Some(CodecId::PcmS24le),
        (3, true, true) => Some(CodecId::PcmS24be),
        (4, true, false) => Some(CodecId::PcmS32le),
        (4, true, true) => Some(CodecId::PcmS32be),
        _ => None,
    }
}

/// `ff_get_pcm_codec_id(bps, 1, be, 0)` from libavformat/utils.c.
fn float_codec_id(bits_per_sample: u32, big_endian: bool) -> Option<CodecId> {
    match (bits_per_sample, big_endian) {
        (32, false) => Some(CodecId::PcmF32le),
        (32, true) => Some(CodecId::PcmF32be),
        (64, false) => Some(CodecId::PcmF64le),
        (64, true) => Some(CodecId::PcmF64be),
        _ => None,
    }
}

/// `ff_wav_codec_get_id(tag, bps)` for the audio codecs the WAV demuxer maps.
/// Tags are compared as 32-bit values like FFmpeg's `ff_codec_get_id()`:
/// a tag above 0xFFFF never matches the 16-bit table entries.
fn wav_codec_get_id(tag: u32, bits_per_sample: u32, big_endian: bool) -> Option<CodecId> {
    match u16::try_from(tag).ok()? {
        WAVE_FORMAT_PCM => pcm_codec_id(bits_per_sample, big_endian),
        WAVE_FORMAT_IEEE_FLOAT => float_codec_id(bits_per_sample, big_endian),
        WAVE_FORMAT_ALAW => Some(CodecId::PcmAlaw),
        WAVE_FORMAT_MULAW => Some(CodecId::PcmMulaw),
        WAVE_FORMAT_ADPCM => Some(CodecId::AdpcmMs),
        WAVE_FORMAT_IMA_ADPCM => Some(CodecId::AdpcmImaWav),
        _ => None,
    }
}

fn codec_id_to_sample_format(codec_id: CodecId) -> SampleFormat {
    match codec_id {
        CodecId::PcmU8 => SampleFormat::U8,
        CodecId::PcmS16le | CodecId::PcmS16be => SampleFormat::S16,
        CodecId::PcmS24le | CodecId::PcmS24be | CodecId::PcmS32le | CodecId::PcmS32be => {
            SampleFormat::S32
        }
        CodecId::PcmF32le | CodecId::PcmF32be => SampleFormat::Flt,
        CodecId::PcmF64le | CodecId::PcmF64be => SampleFormat::Dbl,
        // A-law / mu-law are decoded to signed 16-bit PCM, and so are the
        // ADPCM variants.
        CodecId::PcmAlaw | CodecId::PcmMulaw | CodecId::AdpcmImaWav | CodecId::AdpcmMs => {
            SampleFormat::S16
        }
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
// Packet sizing (libavformat/pcm.c: ff_pcm_default_packet_size)
// ---------------------------------------------------------------------------

/// Return the packet size in bytes, exactly as `ff_pcm_default_packet_size()`.
///
/// ```text
/// #define PCM_DEMUX_TARGET_FPS  10
/// max_samples = INT_MAX / par->block_align;
/// bits_per_sample = av_get_bits_per_sample(par->codec_id);
/// bitrate = par->bit_rate;
/// if (bits_per_sample > 0 && sample_rate > 0 && channels > 0)
///     bitrate = bits_per_sample * sample_rate * channels;
/// nb_samples = av_clip64(bitrate / 8 / 10 / block_align, 1, max_samples);
/// nb_samples = 1 << av_log2(nb_samples);
/// return block_align * nb_samples;
/// ```
fn pcm_default_packet_size(
    bits_per_sample: u32,
    sample_rate: u32,
    channels: u32,
    block_align: u32,
    bit_rate: i64,
) -> Result<usize> {
    if block_align == 0 {
        return Err(Error::InvalidArgument);
    }

    let max_samples = i32::MAX as u64 / u64::from(block_align);
    let mut bitrate = bit_rate;

    // Don't trust the codecpar bitrate if we can calculate it ourselves.
    if bits_per_sample > 0 && sample_rate > 0 && channels > 0 {
        let bps = i64::from(bits_per_sample);
        if i64::from(sample_rate) * i64::from(channels) < i64::MAX / bps {
            bitrate = bps * i64::from(sample_rate) * i64::from(channels);
        }
    }

    let nb_samples = if bitrate > 0 {
        let n = (bitrate / 8 / 10 / i64::from(block_align)).clamp(1, max_samples as i64) as u64;
        // av_log2(n) = floor(log2(n)); n >= 1 here.
        1u64 << (63 - n.leading_zeros())
    } else {
        // Fallback to a size based method for a non-pcm codec with unknown bitrate.
        (4096 / u64::from(block_align)).clamp(1, max_samples)
    };

    Ok((u64::from(block_align) * nb_samples) as usize)
}

// ---------------------------------------------------------------------------
// Sample count reconciliation (wav_read_header, RF64)
// ---------------------------------------------------------------------------

/// `av_get_bits_per_sample()` for the codecs this demuxer maps. ADPCM reports
/// 0 (it is not a fixed bit depth), which matters for packet sizing.
fn pcm_bits_per_sample(codec_id: CodecId) -> u32 {
    match codec_id {
        CodecId::PcmU8 | CodecId::PcmAlaw | CodecId::PcmMulaw => 8,
        CodecId::PcmS16le | CodecId::PcmS16be => 16,
        CodecId::PcmS24le | CodecId::PcmS24be => 24,
        CodecId::PcmS32le | CodecId::PcmS32be | CodecId::PcmF32le | CodecId::PcmF32be => 32,
        CodecId::PcmF64le | CodecId::PcmF64be => 64,
        _ => 0,
    }
}

/// `av_get_exact_bits_per_sample()`: the bit depth for uncompressed codecs and
/// 0 for lossy ones (A-law, mu-law, ADPCM).
fn exact_bits_per_sample(codec_id: CodecId) -> u32 {
    match codec_id {
        CodecId::PcmAlaw | CodecId::PcmMulaw => 0,
        _ => pcm_bits_per_sample(codec_id),
    }
}

/// Samples per block for the ADPCM variants, mirroring the matching arms of
/// `get_audio_frame_duration()` (libavcodec/utils.c) for one block.
fn adpcm_samples_per_block(
    codec_id: CodecId,
    bits_per_coded_sample: u32,
    channels: u32,
    block_align: u32,
) -> i64 {
    let ch = i64::from(channels);
    let ba = i64::from(block_align);
    if ch <= 0 || ba <= 0 {
        return 0;
    }
    let samples = match codec_id {
        CodecId::AdpcmImaWav => {
            let bps = i64::from(bits_per_coded_sample);
            if !(2..=5).contains(&bps) {
                return 0;
            }
            1 + (ba - 4 * ch) / (bps * ch) * 8
        }
        CodecId::AdpcmMs => 2 + (ba - 7 * ch) * 2 / ch,
        _ => return 0,
    };
    samples.max(0)
}

/// `compute_bitrate()` from riffdec.c: the expected bitrate for codecs with a
/// deterministic block structure, or 0 when it cannot be derived.
fn compute_bitrate(
    codec_id: CodecId,
    sample_rate: u32,
    channels: u32,
    block_align: u32,
    bits_per_coded_sample: u32,
) -> i64 {
    if sample_rate == 0 || block_align == 0 || channels == 0 {
        return 0;
    }

    let bits = pcm_bits_per_sample(codec_id);
    if bits > 0 {
        // Compressed PCM (A-law/mu-law included): only trust the bitrate when
        // block_align matches the sample layout.
        let expected_align = bits.div_ceil(8) * channels;
        if block_align != expected_align {
            return 0;
        }
        return i64::from(sample_rate) * i64::from(expected_align) * 8;
    }

    let frame_size =
        adpcm_samples_per_block(codec_id, bits_per_coded_sample, channels, block_align);
    if frame_size > 0 {
        8 * i64::from(sample_rate) * i64::from(block_align) / frame_size
    } else {
        0
    }
}

/// Finalize the sample count, mirroring wav_read_header()
/// (libavformat/wavdec.c lines 640-672).
///
/// `sample_count` comes from the `fact` chunk (or the ds64 `sampleCount`
/// field for RF64). The ds64 count is not trustworthy: some muxers store the
/// total across channels instead of per-channel frames, and FFmpeg ignores
/// counts that disagree with the data size.
#[allow(clippy::too_many_arguments)]
fn reconcile_sample_count(
    codec_id: CodecId,
    channels: u32,
    bits_per_coded_sample: u32,
    sample_rate: u32,
    bit_rate: i64,
    data_size: u64,
    data_end: u64,
    file_size: Option<u64>,
    mut sample_count: i64,
) -> i64 {
    let bits = pcm_bits_per_sample(codec_id);
    let exact_bits = exact_bits_per_sample(codec_id);

    // If the count looks like total samples across channels, halve it:
    // fabs(8 * data_size * channels * sample_rate / sample_count / bit_rate - 1) < 0.3
    if bit_rate > 0
        && data_size > 0
        && sample_rate > 0
        && sample_count > 0
        && channels > 1
        && sample_count % i64::from(channels) == 0
    {
        let ratio = 8.0 * data_size as f64 * f64::from(channels) * f64::from(sample_rate)
            / sample_count as f64
            / bit_rate as f64
            - 1.0;
        if ratio.abs() < 0.3 {
            sample_count /= i64::from(channels);
        }
    }

    // Ignore a count that implies more than one extra bit per sample.
    if data_size > 0
        && sample_count != 0
        && channels != 0
        && (data_size << 3) / sample_count as u64 / u64::from(channels)
            > u64::from(bits_per_coded_sample) + 1
    {
        sample_count = 0;
    }

    // Codecs with an exact bits-per-sample get the count recomputed from the
    // data size, but only when the data fits the file. ADPCM has no exact bit
    // depth and keeps the count from the fact chunk.
    if (sample_count == 0 || exact_bits > 0)
        && channels != 0
        && data_size != 0
        && bits > 0
        && file_size.is_some_and(|size| data_end <= size)
    {
        sample_count = ((data_size << 3) / (u64::from(channels) * u64::from(bits))) as i64;
    }

    sample_count
}

// ---------------------------------------------------------------------------
// Little/big endian field readers
// ---------------------------------------------------------------------------

fn field_u16(data: &[u8], offset: usize, big_endian: bool) -> Option<u16> {
    let bytes = data.get(offset..offset + 2)?;
    Some(if big_endian {
        u16::from_be_bytes([bytes[0], bytes[1]])
    } else {
        u16::from_le_bytes([bytes[0], bytes[1]])
    })
}

fn field_u32(data: &[u8], offset: usize, big_endian: bool) -> Option<u32> {
    let bytes = data.get(offset..offset + 4)?;
    Some(if big_endian {
        u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    } else {
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    })
}

// ---------------------------------------------------------------------------
// Broadcast Wave Extension (libavformat/wavdec.c: wav_parse_bext_tag)
// ---------------------------------------------------------------------------

/// Read a fixed-length, NUL-padded BEXT string field.
///
/// Mirrors `wav_parse_bext_string()`: the value ends at the first NUL, and
/// empty fields are not stored. FFmpeg keeps raw bytes; our metadata values
/// are UTF-8, so invalid sequences are replaced. The exact bytes survive in
/// [`BEXT_RAW_KEY`] regardless.
fn bext_string(data: &[u8], offset: usize, len: usize) -> Option<String> {
    let bytes = data.get(offset..offset.checked_add(len)?)?;
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    if end == 0 {
        return None;
    }
    Some(String::from_utf8_lossy(&bytes[..end]).into_owned())
}

fn set_bext_string(metadata: &mut Metadata, data: &[u8], key: &str, offset: usize, len: usize) {
    if let Some(value) = bext_string(data, offset, len) {
        metadata.set(key, value);
    }
}

/// Parse the `bext` chunk payload into metadata.
///
/// Fixed layout (EBU Tech 3285): description 256, originator 32,
/// originator_reference 32, origination_date 10, origination_time 8,
/// time_reference 8 (u64 LE sample count), version 2, UMID 64, loudness 10,
/// reserved 180, coding history up to the end of the chunk.
fn parse_bext(data: &[u8], metadata: &mut Metadata) {
    set_bext_string(metadata, data, "description", 0, 256);
    set_bext_string(metadata, data, "originator", 256, 32);
    set_bext_string(metadata, data, "originator_reference", 288, 32);
    set_bext_string(metadata, data, "origination_date", 320, 10);
    set_bext_string(metadata, data, "origination_time", 330, 8);

    if let Some(bytes) = data.get(338..346) {
        let time_reference = u64::from_le_bytes(bytes.try_into().expect("8 bytes"));
        metadata.set("time_reference", time_reference.to_string());
    }

    // Version >= 1 carries a UMID; version 2 adds loudness fields, which are
    // left to the raw chunk (FFmpeg skips them too).
    let version = data
        .get(346..348)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .unwrap_or(0);
    if version >= 1
        && let Some(umid) = data.get(348..412)
    {
        let mut parts = [0u64; 8];
        let mut mask = 0u64;
        for (i, part) in parts.iter_mut().enumerate() {
            *part = u64::from_be_bytes(umid[i * 8..i * 8 + 8].try_into().expect("8 bytes"));
            mask |= *part;
        }
        if mask != 0 {
            // SMPTE 330M-2004 Annex C: a basic UMID has only the first four
            // parts, an extended one all eight.
            let basic = parts[4] == 0 && parts[5] == 0 && parts[6] == 0 && parts[7] == 0;
            let hex: String = parts
                .iter()
                .take(if basic { 4 } else { 8 })
                .map(|p| format!("{p:016X}"))
                .collect();
            metadata.set("umid", format!("0x{hex}"));
        }
    }

    if data.len() > BEXT_FIXED_SIZE as usize {
        let history = &data[BEXT_FIXED_SIZE as usize..];
        let end = history
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(history.len());
        metadata.set("coding_history", String::from_utf8_lossy(&history[..end]));
    }

    // FFmpeg then runs wav_metadata_conv over the dictionary. Keep the raw
    // BEXT field names above (they are the BWF contract) and add the same
    // aliases for consumers that expect FFmpeg's generic tag names.
    for (from, to) in [
        ("description", "comment"),
        ("originator", "encoded_by"),
        ("origination_date", "date"),
        ("origination_time", "creation_time"),
    ] {
        if let Some(value) = metadata.get(from).map(str::to_owned) {
            metadata.set(to, value);
        }
    }
}

// ---------------------------------------------------------------------------
// Demuxer state
// ---------------------------------------------------------------------------

struct WavDemuxer {
    /// RIFX files store integers big-endian and use big-endian PCM codecs.
    big_endian: bool,
    /// Sony Wave64: 16-byte GUID chunk ids, 64-bit sizes including headers.
    w64: bool,
    /// Absolute offset of the first data byte.
    data_offset: u64,
    /// Absolute offset just past the last data byte.
    data_end: u64,
    /// Block align used to split packets at sample boundaries.
    block_align: u32,
    /// Packet size in bytes from `ff_pcm_default_packet_size()`.
    max_size: usize,
    /// Next packet PTS, in samples (the stream time base is 1/sample_rate).
    next_pts: i64,
    /// Samples per second, for seeking.
    sample_rate: u32,
    /// Bit rate from the fmt chunk, for seeking.
    bit_rate: i64,
    /// WAVE format tag from the fmt chunk (or the SubFormat GUID code),
    /// kept as a 32-bit codec tag like FFmpeg's CodecParameters.
    format_tag: u32,
    /// Decoded samples per ADPCM block (`get_audio_frame_duration()`), used to
    /// give packets the same pts/duration FFmpeg's demuxer computes. 0 for
    /// codecs without block-based sample counts.
    samples_per_block: i64,
    header_read: bool,
}

impl WavDemuxer {
    fn new() -> Self {
        Self {
            big_endian: false,
            w64: false,
            data_offset: 0,
            data_end: 0,
            block_align: 1,
            max_size: 4096,
            next_pts: 0,
            sample_rate: 0,
            bit_rate: 0,
            format_tag: 0,
            samples_per_block: 0,
            header_read: false,
        }
    }

    /// Parse the `fmt ` chunk data (see `ff_get_wav_header()` in riffdec.c).
    #[allow(clippy::too_many_arguments)]
    fn parse_fmt(
        &mut self,
        data: &[u8],
        fmt_size: u64,
        channels: &mut u32,
        bits_per_sample: &mut u32,
        byte_rate: &mut u32,
        channel_mask: &mut u32,
        codec_id: &mut CodecId,
        extradata: &mut Vec<u8>,
    ) -> Result<()> {
        let be = self.big_endian;
        let format_tag = field_u16(data, 0, be).ok_or(Error::InvalidData)?;
        *channels = u32::from(field_u16(data, 2, be).ok_or(Error::InvalidData)?);
        let sample_rate = field_u32(data, 4, be).ok_or(Error::InvalidData)?;
        *byte_rate = field_u32(data, 8, be).ok_or(Error::InvalidData)?;
        let block_align = u32::from(field_u16(data, 12, be).ok_or(Error::InvalidData)?);

        // WAVEFORMAT (size 14) implies 8 bits per sample.
        *bits_per_sample = if fmt_size == 14 {
            8
        } else {
            u32::from(field_u16(data, 14, be).ok_or(Error::InvalidData)?)
        };

        // ff_get_wav_header(): a WAVEFORMATEXTENSIBLE tag leaves codec_tag at
        // 0 until parse_waveformatex() reads the SubFormat GUID.
        let mut effective_tag = if format_tag == WAVE_FORMAT_EXTENSIBLE {
            0
        } else {
            u32::from(format_tag)
        };
        let mut extra = Vec::new();
        if fmt_size >= 18 {
            let cb_size = u32::from(field_u16(data, 16, be).ok_or(Error::InvalidData)?);
            // cbSize is clamped to what is actually in the chunk.
            let mut cb_size = u64::from(cb_size).min(fmt_size - 18) as usize;
            if cb_size >= 22 && format_tag == WAVE_FORMAT_EXTENSIBLE && data.len() >= 40 {
                // WAVEFORMATEXTENSIBLE: parse_waveformatex() in riffdec.c.
                let valid_bits = u32::from(field_u16(data, 18, be).ok_or(Error::InvalidData)?);
                if valid_bits != 0 {
                    *bits_per_sample = valid_bits;
                }
                *channel_mask = field_u32(data, 20, be).ok_or(Error::InvalidData)?;
                // SubFormat GUID: parse_waveformatex() takes AV_RB16 of the
                // first bytes for RIFX and AV_RL32 for RIFF. For a standard
                // little-endian format-code GUID the RIFX case therefore
                // yields 0x0100, not 0x0001 - reproduced as-is.
                let sub = data.get(24..28).ok_or(Error::InvalidData)?;
                effective_tag = if be {
                    u32::from(u16::from_be_bytes([sub[0], sub[1]]))
                } else {
                    u32::from_le_bytes([sub[0], sub[1], sub[2], sub[3]])
                };
                cb_size -= 22;
                // Whatever follows the 40-byte WAVEFORMATEXTENSIBLE is
                // codec-private extradata.
                let start = 40;
                let avail = data.len().saturating_sub(start);
                let n = cb_size.min(avail);
                if n > 0 {
                    extra.extend_from_slice(&data[start..start + n]);
                }
            } else if cb_size > 0 {
                // Codec-private bytes after the 18-byte WAVEFORMATEX.
                let avail = data.len().saturating_sub(18);
                let n = cb_size.min(avail);
                extra.extend_from_slice(&data[18..18 + n]);
            }
        }
        *extradata = extra;

        if sample_rate == 0 {
            return Err(Error::InvalidData);
        }

        // ff_get_wav_header() overrides the bitrate with the value computed
        // from the format when it is inconsistent. The packet-size helper
        // recomputes it again from bits/sample rate/channels, so we only need
        // a sane value for seek().
        *codec_id = wav_codec_get_id(effective_tag, *bits_per_sample, be).unwrap_or(CodecId::None);

        self.sample_rate = sample_rate;
        self.block_align = if block_align > 0 {
            block_align
        } else {
            (*bits_per_sample * *channels) >> 3
        };
        self.bit_rate = i64::from(*byte_rate) * 8;
        // ff_get_wav_header() overrides an inconsistent nAvgBytesPerSec with
        // the value derived from the codec's block layout.
        let expected = compute_bitrate(
            *codec_id,
            sample_rate,
            *channels,
            block_align,
            *bits_per_sample,
        );
        if expected > 0 && self.bit_rate / 8 != expected / 8 {
            debug!(
                byte_rate = *byte_rate,
                expected = expected / 8,
                "WAV: nAvgBytesPerSec inconsistent with other fields, overriding"
            );
            self.bit_rate = expected;
        }
        self.format_tag = effective_tag;

        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Demuxer trait implementation
// ---------------------------------------------------------------------------

impl Demuxer for WavDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        // Read the chunk ID (RIFF / RIFX / RF64 / BW64) or the start of the
        // Wave64 riff GUID.
        let tag = read_tag(io)?;
        let mut rf64 = false;
        let mut bw64 = false;
        match &tag {
            b"RIFF" => self.big_endian = false,
            b"RIFX" => self.big_endian = true,
            b"RF64" => rf64 = true,
            b"BW64" => {
                // BW64 is the EBU 3306 successor of RF64: same ds64 layout.
                rf64 = true;
                bw64 = true;
            }
            b"riff" => {
                // Sony Wave64: GUID chunk ids and 64-bit chunk sizes.
                let mut guid = [0u8; 16];
                guid[..4].copy_from_slice(&tag);
                io.read_exact(&mut guid[4..])?;
                if guid != W64_GUID_RIFF {
                    return Err(Error::InvalidData);
                }
                self.w64 = true;
            }
            _ => return Err(Error::InvalidData),
        }

        if self.w64 {
            // riff GUID is followed by the file size and the wave GUID.
            let riff_size = io.read_u64le()?;
            // riff + wave + fmt + sizes: FFmpeg's minimum sanity check.
            if riff_size < 16 + 8 + 16 + 8 + 16 + 8 {
                return Err(Error::InvalidData);
            }
            let mut guid = [0u8; 16];
            io.read_exact(&mut guid)?;
            if guid != W64_GUID_WAVE {
                return Err(Error::InvalidData);
            }
        } else {
            // RIFF chunk size (unused; RF64 keeps the real one in ds64).
            let _riff_size = io.read_u32le()?;
            if read_tag(io)? != *b"WAVE" {
                return Err(Error::InvalidData);
            }
        }

        let mut ds64_data_size: u64 = 0;
        let mut ds64_sample_count: i64 = 0;
        if rf64 {
            if read_tag(io)? != *b"ds64" {
                return Err(Error::InvalidData);
            }
            let ds64_size = io.read_u32le()? as u64;
            if ds64_size < 24 {
                return Err(Error::InvalidData);
            }
            let _riff_size_large = io.read_u64le()?;
            ds64_data_size = io.read_u64le()?;
            ds64_sample_count = io.read_u64le()? as i64;
            if ds64_data_size > i64::MAX as u64 || ds64_sample_count < 0 {
                return Err(Error::InvalidData);
            }
            let extra = ds64_size - 24;
            if extra > 0 {
                io.skip(extra)?;
            }
        }

        let mut channels: u32 = 0;
        let mut bits_per_sample: u32 = 0;
        let mut byte_rate: u32 = 0;
        let mut sample_count: i64 = ds64_sample_count;
        let mut channel_mask: u32 = 0;
        let mut codec_id = CodecId::None;
        let mut extradata: Vec<u8> = Vec::new();
        let mut got_fmt = false;
        let mut data_size: u64 = ds64_data_size;
        let mut got_data = false;
        // Container metadata: chunks such as `DISP` or `inst` can sit before
        // or after the audio payload in RF64 files, so they are collected
        // here.
        let mut metadata = Metadata::new();

        loop {
            // Read the chunk id and size. RIFF-family chunks use a 4-byte tag
            // and a 32-bit payload size; Wave64 chunks use a 16-byte GUID and
            // a 64-bit size that includes the 24-byte chunk header.
            let (kind, raw_size, payload_size, padding) = if self.w64 {
                let mut guid = [0u8; 16];
                match io.read_exact(&mut guid) {
                    Ok(()) => {}
                    Err(Error::Eof) => break,
                    Err(e) => return Err(e),
                }
                let size = io.read_u64le()?;
                if size <= 24 || size > i64::MAX as u64 - 8 {
                    if got_data {
                        break;
                    }
                    return Err(Error::InvalidData);
                }
                let kind = if guid == W64_GUID_FMT {
                    ChunkKind::Fmt
                } else if guid == W64_GUID_DATA {
                    ChunkKind::Data
                } else if guid == W64_GUID_FACT {
                    ChunkKind::Fact
                } else {
                    ChunkKind::Other
                };
                // Wave64 chunks are padded to an 8-byte boundary.
                (kind, size, size - 24, ((size + 7) & !7) - size)
            } else {
                let chunk_tag = match read_tag(io) {
                    Ok(t) => t,
                    Err(Error::Eof) => break,
                    Err(e) => return Err(e),
                };
                let size_u32 = if self.big_endian {
                    io.read_u32be()?
                } else {
                    io.read_u32le()?
                };
                let kind = match &chunk_tag {
                    b"fmt " => ChunkKind::Fmt,
                    b"data" => ChunkKind::Data,
                    b"fact" => ChunkKind::Fact,
                    b"DISP" => ChunkKind::Disp,
                    b"inst" => ChunkKind::Inst,
                    b"bext" => ChunkKind::Bext,
                    b"PAD " => ChunkKind::Pad,
                    _ => ChunkKind::Other,
                };
                (
                    kind,
                    u64::from(size_u32),
                    u64::from(size_u32),
                    u64::from(size_u32 & 1),
                )
            };
            let mut next_tag_ofs = io
                .tell()?
                .saturating_add(payload_size)
                .saturating_add(padding);

            if kind == ChunkKind::Fmt {
                // Only parse the first fmt chunk.
                if !got_fmt {
                    if payload_size < 14 {
                        return Err(Error::InvalidData);
                    }
                    let read_len = payload_size.min(FMT_PARSE_BYTES) as usize;
                    let fmt_data = io.read_bytes(read_len)?;
                    self.parse_fmt(
                        &fmt_data,
                        payload_size,
                        &mut channels,
                        &mut bits_per_sample,
                        &mut byte_rate,
                        &mut channel_mask,
                        &mut codec_id,
                        &mut extradata,
                    )?;
                    if payload_size > read_len as u64 {
                        io.skip(payload_size - read_len as u64)?;
                    }
                    got_fmt = true;
                    if self.w64 {
                        // w64_read_header(): repair a broken block_align.
                        const FF_SANE_NB_CHANNELS: u32 = 64;
                        if self.block_align > 0
                            && channels < FF_SANE_NB_CHANNELS
                            && bits_per_sample < 128
                        {
                            let min_align =
                                u64::from(bits_per_sample.div_ceil(8)) * u64::from(channels);
                            if min_align > u64::from(self.block_align) {
                                debug!(
                                    block_align = self.block_align,
                                    min_align, "W64: invalid block_align, broken file"
                                );
                                self.block_align = min_align as u32;
                            }
                        }
                    }
                }
            } else if kind == ChunkKind::Data {
                let data_ofs = io.tell()?;
                if rf64 {
                    // ds64 holds the real data size; the data chunk's 32-bit
                    // size is normally the 0xFFFFFFFF placeholder.
                    data_size = ds64_data_size;
                    next_tag_ofs = data_ofs
                        .saturating_add(data_size)
                        .saturating_add(data_size & 1);
                } else if self.w64 {
                    // Wave64 chunk sizes include the 24-byte header.
                    data_size = payload_size;
                } else if raw_size > 0 && raw_size != u64::from(u32::MAX) {
                    data_size = raw_size;
                } else {
                    // Unknown length: read until EOF, like FFmpeg's INT64_MAX.
                    data_size = io.size().unwrap_or(0).saturating_sub(data_ofs);
                }
                self.data_offset = data_ofs;
                self.data_end = data_ofs.saturating_add(data_size);
                got_data = true;
                // wav_read_header(): RF64 keeps scanning past 'data' (the
                // real size is only known from ds64, and trailing chunks
                // such as 'fact' or a late 'fmt ' still count); BW64 stops
                // unless the 32-bit size field is set. Plain RIFF keeps the
                // old behavior and stops here: some files carry junk chunks
                // after data.
                if !(rf64 && io.is_seekable() && (!bw64 || raw_size != 0)) {
                    break;
                }
            } else if kind == ChunkKind::Inst {
                // FFmpeg's wav_read_header() skips `inst` as an unknown chunk;
                // oxmpeg keeps the first one verbatim (hex in metadata) so the
                // muxer can restore the instrument definition.
                if metadata.get(INST_KEY).is_none()
                    && payload_size <= MAX_INST_CHUNK
                    && let Ok(data) = io.read_bytes(payload_size as usize)
                {
                    metadata.set(INST_KEY, encode_hex(&data));
                }
            } else if kind == ChunkKind::Fact && sample_count == 0 {
                if self.w64 {
                    if payload_size >= 8 {
                        // Wave64 fact holds a 64-bit sample count.
                        sample_count = io.read_u64le()? as i64;
                    }
                } else if payload_size >= 4 {
                    let count = if self.big_endian {
                        io.read_u32be()?
                    } else {
                        io.read_u32le()?
                    };
                    sample_count = i64::from(count);
                }
            } else if kind == ChunkKind::Disp {
                // FFmpeg's wav_read_header() skips `DISP` as an unknown chunk;
                // oxmpeg keeps the first one verbatim (hex in metadata) so the
                // muxer can restore the displayable text or artwork.
                if metadata.get(DISP_KEY).is_none()
                    && payload_size <= MAX_DISP_CHUNK
                    && let Ok(data) = io.read_bytes(payload_size as usize)
                {
                    metadata.set(DISP_KEY, encode_hex(&data));
                }
            } else if kind == ChunkKind::Pad {
                // 'PAD ' is an alignment filler chunk with no metadata:
                // FFmpeg skips it, and the generic seek below skips its
                // payload and any odd-size pad byte.
                debug!(size = payload_size, "WAV: skipping 'PAD ' filler chunk");
            } else if kind == ChunkKind::Bext {
                // Broadcast Wave Extension. The fixed header is 602 bytes,
                // the rest is the coding history (capped at 1 MiB by FFmpeg).
                if payload_size > BEXT_FIXED_SIZE + BEXT_MAX_CODING_HISTORY {
                    return Err(Error::InvalidData);
                }
                let blob = io.read_bytes((payload_size + padding) as usize)?;
                let payload = &blob[..payload_size as usize];
                if payload_size >= BEXT_FIXED_SIZE {
                    parse_bext(payload, &mut metadata);
                }
                // Keep the chunk (id, size, payload and pad byte) in the
                // container's endianness so the muxer can re-emit it losslessly.
                let mut raw = Vec::with_capacity(8 + blob.len());
                raw.extend_from_slice(b"bext");
                let size_bytes = if self.big_endian {
                    (payload_size as u32).to_be_bytes()
                } else {
                    (payload_size as u32).to_le_bytes()
                };
                raw.extend_from_slice(&size_bytes);
                raw.extend_from_slice(&blob);
                metadata.set(BEXT_RAW_KEY, encode_hex(&raw));
            }

            // Seek/skip to the next chunk (chunks are word/8-byte aligned).
            match io.tell() {
                Ok(cur) if cur < next_tag_ofs => {
                    if io.skip(next_tag_ofs - cur).is_err() {
                        break;
                    }
                }
                Ok(_) => {}
                Err(_) => break,
            }
        }

        if !got_fmt || !got_data {
            return Err(Error::InvalidData);
        }
        if self.block_align == 0 {
            return Err(Error::InvalidData);
        }

        // wav_read_header(): a data size beyond INT64_MAX>>3 is unusable and
        // is dropped (data_end, used for packet framing, is already set).
        if data_size > (i64::MAX as u64 >> 3) {
            data_size = 0;
        }
        sample_count = reconcile_sample_count(
            codec_id,
            channels,
            bits_per_sample,
            self.sample_rate,
            self.bit_rate,
            data_size,
            self.data_end,
            io.size().ok(),
            sample_count,
        );

        // wav_read_header(): for MS ADPCM with more than two channels some
        // muxers store a per-channel block_align, so FFmpeg multiplies it.
        if codec_id == CodecId::AdpcmMs
            && channels > 2
            && self.block_align < i32::MAX as u32 / channels
        {
            self.block_align *= channels;
        }

        // Position the stream at the start of the data payload.
        io.seek(self.data_offset)?;

        // ff_pcm_default_packet_size() uses av_get_bits_per_sample(codec_id),
        // which is 0 for ADPCM: the fmt chunk's bits_per_coded_sample must not
        // leak into the packet size.
        self.max_size = pcm_default_packet_size(
            pcm_bits_per_sample(codec_id),
            self.sample_rate,
            channels,
            self.block_align,
            self.bit_rate,
        )
        .unwrap_or(4096);
        self.samples_per_block =
            adpcm_samples_per_block(codec_id, bits_per_sample, channels, self.block_align);
        self.next_pts = 0;
        self.header_read = true;

        let sample_format = codec_id_to_sample_format(codec_id);
        let mut params = CodecParameters::new(codec_id, MediaType::Audio);
        params.sample_rate = self.sample_rate;
        params.sample_format = sample_format;
        params.channel_layout = if channel_mask != 0 {
            let layout = ChannelLayout::from_wav_channel_mask(channel_mask);
            if layout.nb_channels == channels as i32 {
                layout
            } else {
                // riffdec.c: "ignore WAVEFORMATEXTENSIBLE layout if different
                // from channel count", keeping the count as an unspecified
                // layout.
                warn!(
                    channel_mask,
                    channels,
                    mask_channels = layout.nb_channels,
                    "WAV: channel mask does not match channel count, ignoring it"
                );
                ChannelLayout::unspec(channels as i32)
            }
        } else {
            default_channel_layout(channels)
        };
        params.bits_per_coded_sample = bits_per_sample;
        params.codec_tag = self.format_tag;
        params.bit_rate = self.bit_rate;
        params.block_align = self.block_align;
        params.extradata = extradata;

        let mut stream = Stream::new(0, params);
        stream.time_base = Rational::new(1, self.sample_rate as i32);
        if sample_count > 0 {
            stream.duration = sample_count;
        }

        debug!(
            data_offset = self.data_offset,
            data_size,
            block_align = self.block_align,
            max_size = self.max_size,
            sample_rate = self.sample_rate,
            channels,
            ?codec_id,
            "WAV header"
        );

        let duration = stream.duration;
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
        let left = self.data_end.saturating_sub(pos);
        if left == 0 {
            return Err(Error::Eof);
        }

        // wav_read_packet(): block_align first pads the size up, then the size
        // is aligned down to whole blocks and clamped to the bytes left.
        let block_align = u64::from(self.block_align);
        let mut size = self.max_size as u64;
        if block_align > 1 {
            if size < block_align {
                size = block_align;
            }
            size = (size / block_align) * block_align;
        }
        size = size.min(left);
        if size == 0 {
            return Err(Error::Eof);
        }

        let data = io.read_up_to(size as usize)?;
        if data.is_empty() {
            return Err(Error::Eof);
        }

        // FFmpeg derives the packet duration from the codec's block layout
        // (compute_frame_duration -> av_get_audio_frame_duration2), so an
        // ADPCM packet carries decoded samples, not compressed blocks.
        let nb_samples = if self.samples_per_block > 0 {
            let blocks = ((data.len() as u64 / block_align).max(1)) as i64;
            blocks * self.samples_per_block
        } else {
            (data.len() / self.block_align as usize) as i64
        };

        let mut pkt = Packet::new();
        pkt.data = Buffer::from_slice(&data);
        pkt.pts = self.next_pts;
        pkt.dts = self.next_pts;
        pkt.duration = nb_samples;
        pkt.stream_index = 0;
        pkt.flags = PacketFlags::KEY;
        pkt.pos = pos as i64;

        self.next_pts += nb_samples;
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

        // ff_pcm_read_seek() from libavformat/pcm.c. With time_base 1/sample_rate
        // this reduces to timestamp samples * block_align bytes.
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
        let blocks = (target - self.data_offset) / u64::from(self.block_align);
        self.next_pts = if self.samples_per_block > 0 {
            blocks as i64 * self.samples_per_block
        } else {
            blocks as i64
        };
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Factory / registration
// ---------------------------------------------------------------------------

pub(crate) struct WavDemuxerFactory;

impl DemuxerFactory for WavDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "wav",
            long_name: "WAV / WAVE (Waveform Audio)",
            extensions: "wav,w64",
            mime_types: "audio/x-wav",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        // wav_probe() from libavformat/wavdec.c.
        if data.buf.len() <= 32 {
            return 0;
        }
        if &data.buf[8..12] == b"WAVE" {
            if &data.buf[0..4] == b"RIFF" || &data.buf[0..4] == b"RIFX" {
                // Since the ACT demuxer has a standard WAV header at the top of
                // its own, the returned score is decreased to avoid a probe
                // conflict between ACT and WAV.
                return PROBE_SCORE_MAX - 1;
            }
            if (&data.buf[0..4] == b"RF64" || &data.buf[0..4] == b"BW64")
                && data.buf.len() > 16
                && &data.buf[12..16] == b"ds64"
            {
                return PROBE_SCORE_MAX;
            }
        }
        // w64_probe() from libavformat/wavdec.c.
        if data.buf.len() > 40
            && data.buf[0..16] == W64_GUID_RIFF
            && data.buf[24..40] == W64_GUID_WAVE
        {
            return PROBE_SCORE_MAX;
        }
        0
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(WavDemuxer::new()))
    }
}

inventory::submit!(&WavDemuxerFactory as &dyn DemuxerFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_core::channel_layout::{Channel, ChannelOrder};

    #[test]
    fn pcm_packet_size_matches_ffmpeg() {
        // 48 kHz, stereo, s16le: bitrate/8/10/block_align == 4800,
        // av_log2(4800) == 12 -> 4096 samples * 4 bytes.
        assert_eq!(
            pcm_default_packet_size(16, 48000, 2, 4, 1_536_000).unwrap(),
            16384
        );
        // 44.1 kHz, stereo, s16le: 4410 -> 4096 samples.
        assert_eq!(
            pcm_default_packet_size(16, 44100, 2, 4, 1_411_200).unwrap(),
            16384
        );
        // 44.1 kHz, mono, s16le: 4410 -> 4096 samples * 2 bytes.
        assert_eq!(
            pcm_default_packet_size(16, 44100, 1, 2, 705_600).unwrap(),
            8192
        );
        // 8 kHz, mono, u8: 800 -> 512 samples * 1 byte.
        assert_eq!(pcm_default_packet_size(8, 8000, 1, 1, 64_000).unwrap(), 512);
        // A zero block align is rejected, like ff_pcm_default_packet_size().
        assert!(pcm_default_packet_size(16, 48000, 2, 0, 0).is_err());
    }

    /// Write `bytes` to a temp file and run the demuxer over it.
    fn demux_bytes(bytes: &[u8]) -> (DemuxerHeader, Vec<Packet>) {
        use oxmpeg_format::io::FileIo;
        use std::sync::atomic::{AtomicU64, Ordering};

        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "oxmpeg_wav_demux_unit_{}_{}.wav",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&path, bytes).unwrap();
        let mut io = BufferedIo::new(Box::new(FileIo::open(path.to_str().unwrap()).unwrap()));
        let mut demuxer = WavDemuxer::new();
        let header = demuxer.read_header(&mut io).unwrap();
        let mut packets = Vec::new();
        while let Ok(p) = demuxer.read_packet(&mut io) {
            packets.push(p);
        }
        let _ = std::fs::remove_file(&path);
        (header, packets)
    }

    fn pcm_fmt(channels: u16, sample_rate: u32, bits: u16, extra: usize) -> Vec<u8> {
        let block_align = channels * bits / 8;
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&1u16.to_le_bytes()); // WAVE_FORMAT_PCM
        fmt.extend_from_slice(&channels.to_le_bytes());
        fmt.extend_from_slice(&sample_rate.to_le_bytes());
        fmt.extend_from_slice(&(sample_rate * u32::from(block_align)).to_le_bytes());
        fmt.extend_from_slice(&block_align.to_le_bytes());
        fmt.extend_from_slice(&bits.to_le_bytes());
        fmt.resize(fmt.len() + extra, 0);
        fmt
    }

    /// 40-byte WAVEFORMATEXTENSIBLE fmt payload with the given speaker mask.
    fn extensible_fmt(channels: u16, sample_rate: u32, bits: u16, mask: u32) -> Vec<u8> {
        let block_align = channels * bits / 8;
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&0xFFFEu16.to_le_bytes()); // WAVE_FORMAT_EXTENSIBLE
        fmt.extend_from_slice(&channels.to_le_bytes());
        fmt.extend_from_slice(&sample_rate.to_le_bytes());
        fmt.extend_from_slice(&(sample_rate * u32::from(block_align)).to_le_bytes());
        fmt.extend_from_slice(&block_align.to_le_bytes());
        fmt.extend_from_slice(&bits.to_le_bytes());
        fmt.extend_from_slice(&22u16.to_le_bytes()); // cbSize
        fmt.extend_from_slice(&bits.to_le_bytes()); // wValidBitsPerSample
        fmt.extend_from_slice(&mask.to_le_bytes()); // dwChannelMask
        // SubFormat GUID for PCM: 00000001-0000-0010-8000-00aa00389b71.
        fmt.extend_from_slice(&1u32.to_le_bytes());
        fmt.extend_from_slice(&0x0010_0000u32.to_le_bytes());
        fmt.extend_from_slice(&0xAA00_0080u32.to_le_bytes());
        fmt.extend_from_slice(&0x719B_3800u32.to_le_bytes());
        fmt
    }

    /// Demux an extensible WAV carrying `mask` for `channels` channels.
    fn demux_layout(mask: u32, channels: u16) -> ChannelLayout {
        let wav = make_wav(&extensible_fmt(channels, 48000, 16, mask), None, &[0u8; 64]);
        let (header, _) = demux_bytes(&wav);
        header.streams[0].codec_params.channel_layout.clone()
    }

    fn native(channels: &[Channel]) -> ChannelLayout {
        ChannelLayout {
            order: ChannelOrder::Native,
            nb_channels: channels.len() as i32,
            channels: channels.to_vec(),
        }
    }

    #[test]
    fn extensible_channel_masks_map_to_layouts() {
        use Channel::*;

        // 5.1 (back): FL FR FC LFE BL BR.
        assert_eq!(
            demux_layout(0x3F, 6),
            native(&[
                FrontLeft,
                FrontRight,
                FrontCenter,
                LowFrequency,
                BackLeft,
                BackRight
            ])
        );
        // 5.1(side): FL FR FC LFE SL SR.
        assert_eq!(
            demux_layout(0x60F, 6),
            native(&[
                FrontLeft,
                FrontRight,
                FrontCenter,
                LowFrequency,
                SideLeft,
                SideRight
            ])
        );
        // 7.1: FL FR FC LFE BL BR SL SR.
        assert_eq!(
            demux_layout(0x63F, 8),
            native(&[
                FrontLeft,
                FrontRight,
                FrontCenter,
                LowFrequency,
                BackLeft,
                BackRight,
                SideLeft,
                SideRight
            ])
        );
        // quad: FL FR BL BR.
        assert_eq!(
            demux_layout(0x33, 4),
            native(&[FrontLeft, FrontRight, BackLeft, BackRight])
        );
        // A non-standard but well defined mask keeps its exact channels.
        let weird = demux_layout(0xF, 4);
        assert_eq!(
            weird,
            native(&[FrontLeft, FrontRight, FrontCenter, LowFrequency])
        );
        assert_eq!(weird.to_string(), "3.1");
    }

    #[test]
    fn extensible_mask_mismatch_falls_back_to_channel_count() {
        // The mask says 5.1 but the header claims two channels: riffdec.c
        // ignores the WAVEFORMATEXTENSIBLE layout and keeps the count as an
        // unspecified layout.
        let layout = demux_layout(0x3F, 2);
        assert_eq!(layout.order, ChannelOrder::Unspec);
        assert_eq!(layout.nb_channels, 2);

        // Reserved mask bits carry no channel we know: only two of the three
        // bits map, so the 3-channel count wins and the layout is unspecified.
        let layout = demux_layout(0x40003, 3);
        assert_eq!(layout.order, ChannelOrder::Unspec);
        assert_eq!(layout.nb_channels, 3);
    }

    fn test_pcm() -> Vec<u8> {
        (0..4096u32).map(|i| (i % 251) as u8).collect()
    }

    fn collect_pcm(packets: &[Packet]) -> Vec<u8> {
        packets
            .iter()
            .flat_map(|p| p.data.data().to_vec())
            .collect()
    }

    /// Build a Sony Wave64 file with fmt and data GUID chunks.
    fn make_w64(pcm: &[u8], fmt: &[u8]) -> Vec<u8> {
        fn guid_chunk(out: &mut Vec<u8>, guid: [u8; 16], payload: &[u8]) {
            out.extend_from_slice(&guid);
            // Wave64 chunk sizes include the 24-byte GUID + size header.
            out.extend_from_slice(&(24 + payload.len() as u64).to_le_bytes());
            out.extend_from_slice(payload);
            while !out.len().is_multiple_of(8) {
                out.push(0);
            }
        }

        let mut out = Vec::new();
        out.extend_from_slice(&W64_GUID_RIFF);
        let riff_size_pos = out.len();
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&W64_GUID_WAVE);
        guid_chunk(&mut out, W64_GUID_FMT, fmt);
        guid_chunk(&mut out, W64_GUID_DATA, pcm);
        // The riff size covers everything after the riff GUID + size field.
        let riff_size = (out.len() - 24) as u64;
        out[riff_size_pos..riff_size_pos + 8].copy_from_slice(&riff_size.to_le_bytes());
        out
    }

    /// Hand-built RF64/BW64 file for the demuxer tests (EBU tech 3306).
    struct Rf64Fixture {
        magic: [u8; 4],
        pcm: Vec<u8>,
        fmt: Vec<u8>,
        /// ds64 data size; the PCM length when None.
        ds64_data_size: Option<u64>,
        sample_count: u64,
        /// Extra ds64 table entries (4-byte chunk id + 64-bit size).
        table: Vec<u8>,
        /// The 32-bit size field of the data chunk.
        data_size_field: u32,
        fmt_after_data: bool,
    }

    impl Rf64Fixture {
        fn new(pcm: &[u8], fmt: &[u8]) -> Self {
            Self {
                magic: *b"RF64",
                pcm: pcm.to_vec(),
                fmt: fmt.to_vec(),
                ds64_data_size: None,
                sample_count: 0,
                table: Vec::new(),
                data_size_field: u32::MAX,
                fmt_after_data: false,
            }
        }

        fn build(&self) -> Vec<u8> {
            let ds64_data_size = self.ds64_data_size.unwrap_or(self.pcm.len() as u64);
            let mut body = Vec::new();
            if !self.fmt_after_data {
                body.extend_from_slice(b"fmt ");
                body.extend_from_slice(&(self.fmt.len() as u32).to_le_bytes());
                body.extend_from_slice(&self.fmt);
            }
            body.extend_from_slice(b"data");
            body.extend_from_slice(&self.data_size_field.to_le_bytes());
            body.extend_from_slice(&self.pcm);
            if self.fmt_after_data {
                body.extend_from_slice(b"fmt ");
                body.extend_from_slice(&(self.fmt.len() as u32).to_le_bytes());
                body.extend_from_slice(&self.fmt);
            }

            let ds64_payload = 28 + self.table.len();
            let riff_size = 4 + (8 + ds64_payload) as u64 + body.len() as u64;
            let mut out = Vec::new();
            out.extend_from_slice(&self.magic);
            out.extend_from_slice(&u32::MAX.to_le_bytes());
            out.extend_from_slice(b"WAVE");
            out.extend_from_slice(b"ds64");
            out.extend_from_slice(&(ds64_payload as u32).to_le_bytes());
            out.extend_from_slice(&riff_size.to_le_bytes());
            out.extend_from_slice(&ds64_data_size.to_le_bytes());
            out.extend_from_slice(&self.sample_count.to_le_bytes());
            out.extend_from_slice(&((self.table.len() / 12) as u32).to_le_bytes());
            out.extend_from_slice(&self.table);
            out.extend_from_slice(&body);
            out
        }
    }

    /// Build a standard RF64 file: RF64 header plus ds64 64-bit sizes.
    fn make_rf64(pcm: &[u8], fmt: &[u8]) -> Vec<u8> {
        Rf64Fixture::new(pcm, fmt).build()
    }

    fn assert_demuxed_pcm(bytes: &[u8], expected_pcm: &[u8]) {
        let (header, packets) = demux_bytes(bytes);
        assert_eq!(header.streams.len(), 1);
        let params = &header.streams[0].codec_params;
        assert_eq!(params.codec_id, CodecId::PcmS16le);
        assert_eq!(params.sample_rate, 48000);
        assert_eq!(params.block_align, 4);
        assert_eq!(collect_pcm(&packets), expected_pcm);
    }

    #[test]
    fn w64_demux_reads_guid_chunks() {
        let pcm = test_pcm();
        // 18-byte WAVEFORMATEX forces 8-byte chunk padding.
        let fmt = pcm_fmt(2, 48000, 16, 2);
        assert_demuxed_pcm(&make_w64(&pcm, &fmt), &pcm);
    }

    #[test]
    fn rf64_demux_uses_ds64_sizes() {
        let pcm = test_pcm();
        assert_demuxed_pcm(&make_rf64(&pcm, &pcm_fmt(2, 48000, 16, 0)), &pcm);
    }

    #[test]
    fn bw64_demux_uses_ds64_sizes() {
        // BW64 is the EBU 3306 successor of RF64: same ds64 layout, new magic.
        let pcm = test_pcm();
        let mut fixture = Rf64Fixture::new(&pcm, &pcm_fmt(2, 48000, 16, 0));
        fixture.magic = *b"BW64";
        let (header, packets) = demux_bytes(&fixture.build());
        assert_eq!(header.streams[0].codec_params.codec_id, CodecId::PcmS16le);
        assert_eq!(header.streams[0].duration, 1024);
        assert_eq!(collect_pcm(&packets), pcm);
    }

    #[test]
    fn rf64_total_sample_count_is_normalized() {
        // Some muxers store the total across channels in ds64 sampleCount;
        // FFmpeg divides it by the channel count. 4096 bytes / 4 = 1024 frames.
        let pcm = test_pcm();
        let mut fixture = Rf64Fixture::new(&pcm, &pcm_fmt(2, 48000, 16, 0));
        fixture.sample_count = 1024 * 2;
        let (header, packets) = demux_bytes(&fixture.build());
        assert_eq!(header.streams[0].duration, 1024);
        assert_eq!(header.duration, 1024);
        assert_eq!(collect_pcm(&packets), pcm);
    }

    #[test]
    fn rf64_ds64_table_entries_are_skipped() {
        let pcm = test_pcm();
        let mut fixture = Rf64Fixture::new(&pcm, &pcm_fmt(2, 48000, 16, 0));
        fixture.table.extend_from_slice(b"JUNK");
        fixture.table.extend_from_slice(&0u64.to_le_bytes());
        assert_demuxed_pcm(&fixture.build(), &pcm);
    }

    #[test]
    fn rf64_fmt_after_data_is_accepted() {
        // RF64 keeps scanning past 'data' (the real size comes from ds64),
        // so a late fmt chunk still counts, like wav_read_header().
        let pcm = test_pcm();
        let mut fixture = Rf64Fixture::new(&pcm, &pcm_fmt(2, 48000, 16, 0));
        fixture.fmt_after_data = true;
        assert_demuxed_pcm(&fixture.build(), &pcm);
    }

    #[test]
    fn rf64_ds64_data_size_overrides_data_field() {
        // The data chunk's 32-bit size is ignored for RF64: ds64 wins.
        let pcm = test_pcm();
        let mut fixture = Rf64Fixture::new(&pcm, &pcm_fmt(2, 48000, 16, 0));
        fixture.data_size_field = pcm.len() as u32;
        fixture.ds64_data_size = Some((pcm.len() / 2) as u64);
        let (header, packets) = demux_bytes(&fixture.build());
        assert_eq!(header.streams[0].duration, 512);
        assert_eq!(collect_pcm(&packets), pcm[..pcm.len() / 2]);
    }

    /// Build a RIFF/WAVE file with an arbitrary fmt payload and optional
    /// fact chunk.
    fn make_wav(fmt: &[u8], fact: Option<u32>, data: &[u8]) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(b"fmt ");
        body.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
        body.extend_from_slice(fmt);
        if let Some(fact) = fact {
            body.extend_from_slice(b"fact");
            body.extend_from_slice(&4u32.to_le_bytes());
            body.extend_from_slice(&fact.to_le_bytes());
        }
        body.extend_from_slice(b"data");
        body.extend_from_slice(&(data.len() as u32).to_le_bytes());
        body.extend_from_slice(data);

        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&((body.len() + 4) as u32).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(&body);
        out
    }

    /// Big-endian `fmt ` payload for RIFX: same fields as [`pcm_fmt`], stored
    /// big-endian. `tag` is the WAVE format code.
    fn pcm_fmt_be(tag: u16, channels: u16, sample_rate: u32, bits: u16) -> Vec<u8> {
        let block_align = channels * bits / 8;
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&tag.to_be_bytes());
        fmt.extend_from_slice(&channels.to_be_bytes());
        fmt.extend_from_slice(&sample_rate.to_be_bytes());
        fmt.extend_from_slice(&(sample_rate * u32::from(block_align)).to_be_bytes());
        fmt.extend_from_slice(&block_align.to_be_bytes());
        fmt.extend_from_slice(&bits.to_be_bytes());
        fmt
    }

    /// Build a RIFX (big-endian RIFF) file: chunk sizes and fmt fields are
    /// big-endian, the payload is copied verbatim.
    fn make_rifx(fmt: &[u8], data: &[u8]) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(b"fmt ");
        body.extend_from_slice(&(fmt.len() as u32).to_be_bytes());
        body.extend_from_slice(fmt);
        body.extend_from_slice(b"data");
        body.extend_from_slice(&(data.len() as u32).to_be_bytes());
        body.extend_from_slice(data);

        let mut out = Vec::new();
        out.extend_from_slice(b"RIFX");
        out.extend_from_slice(&((body.len() + 4) as u32).to_be_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(&body);
        out
    }

    #[test]
    fn rifx_demux_maps_big_endian_pcm() {
        let pcm = test_pcm();
        let bytes = make_rifx(&pcm_fmt_be(WAVE_FORMAT_PCM, 2, 48000, 16), &pcm);
        let (header, packets) = demux_bytes(&bytes);
        let params = &header.streams[0].codec_params;
        assert_eq!(params.codec_id, CodecId::PcmS16be);
        assert_eq!(params.sample_rate, 48000);
        assert_eq!(params.block_align, 4);
        assert_eq!(header.streams[0].duration, 1024);
        // Packet payloads are the file's big-endian data, bit for bit.
        assert_eq!(collect_pcm(&packets), pcm);
    }

    #[test]
    fn rifx_waveformatex_cb_size_is_big_endian() {
        // fmt size 18: cbSize is read big-endian like the rest of the header.
        let pcm = test_pcm();
        let mut fmt = pcm_fmt_be(WAVE_FORMAT_PCM, 2, 48000, 16);
        fmt.extend_from_slice(&0u16.to_be_bytes());
        let (header, packets) = demux_bytes(&make_rifx(&fmt, &pcm));
        assert_eq!(header.streams[0].codec_params.codec_id, CodecId::PcmS16be);
        assert_eq!(collect_pcm(&packets), pcm);
    }

    #[test]
    fn rifx_u8_has_no_big_endian_variant() {
        // FFmpeg has no PCM_U8BE: RIFX 8-bit PCM stays AV_CODEC_ID_PCM_U8.
        let pcm = test_pcm();
        let bytes = make_rifx(&pcm_fmt_be(WAVE_FORMAT_PCM, 1, 8000, 8), &pcm);
        let (header, packets) = demux_bytes(&bytes);
        assert_eq!(header.streams[0].codec_params.codec_id, CodecId::PcmU8);
        assert_eq!(collect_pcm(&packets), pcm);
    }

    #[test]
    fn rifx_float_maps_to_big_endian() {
        let pcm = vec![0u8; 128];
        let bytes = make_rifx(&pcm_fmt_be(WAVE_FORMAT_IEEE_FLOAT, 1, 8000, 32), &pcm);
        let (header, _) = demux_bytes(&bytes);
        assert_eq!(header.streams[0].codec_params.codec_id, CodecId::PcmF32be);
    }

    #[test]
    fn rifx_fact_chunk_is_big_endian() {
        let pcm = test_pcm();
        let fmt = pcm_fmt_be(WAVE_FORMAT_PCM, 2, 48000, 16);
        let mut body = Vec::new();
        body.extend_from_slice(b"fmt ");
        body.extend_from_slice(&(fmt.len() as u32).to_be_bytes());
        body.extend_from_slice(&fmt);
        body.extend_from_slice(b"fact");
        body.extend_from_slice(&4u32.to_be_bytes());
        body.extend_from_slice(&1024u32.to_be_bytes());
        body.extend_from_slice(b"data");
        body.extend_from_slice(&(pcm.len() as u32).to_be_bytes());
        body.extend_from_slice(&pcm);
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFX");
        bytes.extend_from_slice(&((body.len() + 4) as u32).to_be_bytes());
        bytes.extend_from_slice(b"WAVE");
        bytes.extend_from_slice(&body);

        let (header, packets) = demux_bytes(&bytes);
        assert_eq!(header.streams[0].duration, 1024);
        assert_eq!(collect_pcm(&packets), pcm);
    }

    fn adpcm_ima_fmt(
        channels: u16,
        sample_rate: u32,
        block_align: u16,
        samples_per_block: u16,
    ) -> Vec<u8> {
        let byte_rate = sample_rate * u32::from(block_align) / u32::from(samples_per_block);
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&0x0011u16.to_le_bytes()); // WAVE_FORMAT_IMA_ADPCM
        fmt.extend_from_slice(&channels.to_le_bytes());
        fmt.extend_from_slice(&sample_rate.to_le_bytes());
        fmt.extend_from_slice(&byte_rate.to_le_bytes());
        fmt.extend_from_slice(&block_align.to_le_bytes());
        fmt.extend_from_slice(&4u16.to_le_bytes()); // bits per sample
        fmt.extend_from_slice(&2u16.to_le_bytes()); // cbSize
        fmt.extend_from_slice(&samples_per_block.to_le_bytes());
        fmt
    }

    fn adpcm_ms_fmt(
        channels: u16,
        sample_rate: u32,
        block_align: u16,
        samples_per_block: u16,
    ) -> Vec<u8> {
        let byte_rate = sample_rate * u32::from(block_align) / u32::from(samples_per_block);
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&0x0002u16.to_le_bytes()); // WAVE_FORMAT_ADPCM
        fmt.extend_from_slice(&channels.to_le_bytes());
        fmt.extend_from_slice(&sample_rate.to_le_bytes());
        fmt.extend_from_slice(&byte_rate.to_le_bytes());
        fmt.extend_from_slice(&block_align.to_le_bytes());
        fmt.extend_from_slice(&4u16.to_le_bytes()); // bits per sample
        fmt.extend_from_slice(&32u16.to_le_bytes()); // cbSize
        fmt.extend_from_slice(&samples_per_block.to_le_bytes());
        fmt.extend_from_slice(&7u16.to_le_bytes()); // wNumCoef
        for i in 0..7u16 {
            fmt.extend_from_slice(&(256 * (i + 1) as i16).to_le_bytes());
            fmt.extend_from_slice(&(-16i16 * i as i16).to_le_bytes());
        }
        fmt
    }

    #[test]
    fn ima_adpcm_fmt_is_mapped() {
        let data = vec![0u8; 256];
        // 505 samples per block keeps the fact count consistent with the data
        // size check in wav_read_header().
        let wav = make_wav(&adpcm_ima_fmt(1, 8000, 256, 505), Some(505), &data);
        let (header, packets) = demux_bytes(&wav);
        let params = &header.streams[0].codec_params;
        assert_eq!(params.codec_id, CodecId::AdpcmImaWav);
        assert_eq!(
            params.sample_format,
            oxmpeg_core::sample_format::SampleFormat::S16
        );
        assert_eq!(params.block_align, 256);
        assert_eq!(params.bits_per_coded_sample, 4);
        // The fmt cbSize bytes become codec extradata.
        assert_eq!(params.extradata, 505u16.to_le_bytes());
        assert_eq!(header.streams[0].duration, 505);
        // One packet: 1 + (256 - 4) / 4 * 8 decoded samples per block.
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].duration, 505);
        assert_eq!(packets[0].pts, 0);
    }

    #[test]
    fn ms_adpcm_fmt_is_mapped() {
        let data = vec![0u8; 256];
        let wav = make_wav(&adpcm_ms_fmt(1, 8000, 256, 500), Some(500), &data);
        let (header, packets) = demux_bytes(&wav);
        let params = &header.streams[0].codec_params;
        assert_eq!(params.codec_id, CodecId::AdpcmMs);
        assert_eq!(params.block_align, 256);
        assert_eq!(params.bits_per_coded_sample, 4);
        assert_eq!(params.extradata.len(), 32);
        assert_eq!(header.streams[0].duration, 500);
        // 2 + (256 - 7) * 2 samples per block.
        assert_eq!(packets[0].duration, 500);
    }

    #[test]
    fn ms_adpcm_multichannel_block_align_is_scaled() {
        // wavdec.c multiplies block_align by the channel count for MS ADPCM
        // with more than two channels (some muxers store it per channel).
        let data = vec![0u8; 1536];
        let wav = make_wav(&adpcm_ms_fmt(6, 8000, 256, 500), Some(500), &data);
        let (header, packets) = demux_bytes(&wav);
        assert_eq!(header.streams[0].codec_params.block_align, 1536);
        // 2 + (1536 - 7 * 6) * 2 / 6 samples per block.
        assert_eq!(packets[0].duration, 500);
    }

    #[test]
    fn adpcm_inconsistent_fact_is_ignored() {
        // A fact count implying far more than bits_per_coded_sample + 1 bits
        // per sample is dropped (wav_read_header), and ADPCM has no exact bit
        // depth to recompute it from the data size.
        let data = vec![0u8; 256];
        let wav = make_wav(&adpcm_ima_fmt(1, 8000, 256, 505), Some(100), &data);
        let (header, _) = demux_bytes(&wav);
        assert_eq!(header.streams[0].duration, 0);
    }

    #[test]
    fn bext_chunk_is_parsed_into_metadata() {
        use crate::test_util::{bext_payload, find_bext_chunk, riff_wav_with_chunk};

        let payload = bext_payload();
        let pcm = test_pcm();
        let bytes = riff_wav_with_chunk(b"bext", &payload, &pcm);
        let (header, packets) = demux_bytes(&bytes);
        let m = &header.metadata;

        // BEXT field names.
        assert_eq!(m.get("description"), Some("Broadcast test"));
        assert_eq!(m.get("originator"), Some("OxmpegHQ"));
        assert_eq!(m.get("originator_reference"), Some("ref-123"));
        assert_eq!(m.get("origination_date"), Some("2026-12-22"));
        assert_eq!(m.get("origination_time"), Some("10:20:30"));
        assert_eq!(m.get("time_reference"), Some("123456789"));
        assert_eq!(
            m.get("umid"),
            Some("0x060A2B3401010101131415161718191A00000000000000000000000000000000")
        );
        assert_eq!(
            m.get("coding_history"),
            Some("A=PCM,F=48000,W=16,M=stereo\r\n")
        );
        // FFmpeg's wav_metadata_conv aliases.
        assert_eq!(m.get("comment"), Some("Broadcast test"));
        assert_eq!(m.get("encoded_by"), Some("OxmpegHQ"));
        assert_eq!(m.get("date"), Some("2026-12-22"));
        assert_eq!(m.get("creation_time"), Some("10:20:30"));

        // The raw chunk is kept byte for byte for the muxer.
        let raw = crate::decode_hex(m.get(BEXT_RAW_KEY).unwrap()).unwrap();
        assert_eq!(Some(raw.as_slice()), find_bext_chunk(&bytes));
        assert_eq!(collect_pcm(&packets), pcm);
    }

    #[test]
    fn probe_matches_ffmpeg() {
        let factory = WavDemuxerFactory;
        let mut buf = vec![0u8; 64];
        buf[0..4].copy_from_slice(b"RIFF");
        buf[8..12].copy_from_slice(b"WAVE");
        let probe = ProbeData {
            filename: "test.wav",
            buf: &buf,
        };
        assert_eq!(factory.probe(&probe), PROBE_SCORE_MAX - 1);

        // RIFX probes exactly like RIFF (wav_probe checks both magics).
        buf[0..4].copy_from_slice(b"RIFX");
        let probe = ProbeData {
            filename: "test.wav",
            buf: &buf,
        };
        assert_eq!(factory.probe(&probe), PROBE_SCORE_MAX - 1);

        buf[0..4].copy_from_slice(b"RF64");
        buf[12..16].copy_from_slice(b"ds64");
        let probe = ProbeData {
            filename: "test.wav",
            buf: &buf,
        };
        assert_eq!(factory.probe(&probe), PROBE_SCORE_MAX);

        let short = ProbeData {
            filename: "test.wav",
            buf: &buf[..32],
        };
        assert_eq!(factory.probe(&short), 0);

        // Sony Wave64: riff GUID at 0, wave GUID at 24.
        let mut w64 = vec![0u8; 64];
        w64[0..16].copy_from_slice(&W64_GUID_RIFF);
        w64[24..40].copy_from_slice(&W64_GUID_WAVE);
        let probe = ProbeData {
            filename: "test.w64",
            buf: &w64,
        };
        assert_eq!(factory.probe(&probe), PROBE_SCORE_MAX);

        let short = ProbeData {
            filename: "test.w64",
            buf: &w64[..40],
        };
        assert_eq!(factory.probe(&short), 0);
    }
}
