#![forbid(unsafe_code)]
// WebM/Matroska container demuxer for oxmpeg.
//
// WebM is a subset of the Matroska container format. Video, audio and
// subtitle tracks (SubRip, ASS/SSA, WebVTT, VobSub, DVB) are exposed as
// streams; other track kinds are skipped.
//
// Format reference: https://www.matroska.org/technical/elements.html
// EBML spec: https://matroska-org.github.io/libebml/specs.html
//
// File structure (EBML):
//   [EBML Header]
//   [Segment]
//     [SeekHead] [Info] [Tracks] [Cluster [SimpleBlock]* ]* [Cues] ...

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_core::timestamp::NOPTS_VALUE;
use oxmpeg_format::demuxer::{
    Chapter, Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, PROBE_SCORE_MAX,
    ProbeData, SeekFlags, Stream,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;
use tracing::{debug, trace, warn};

// ---------------------------------------------------------------------------
// EBML element IDs
// ---------------------------------------------------------------------------

// EBML Header
const EBML_HEADER: u32 = 0x1A45_DFA3;
const EBML_DOCTYPE: u32 = 0x4282;
const EBML_DOC_TYPE_READ_VERSION: u32 = 0x4285;
const EBML_VERSION: u32 = 0x4286;
const EBML_READ_VERSION: u32 = 0x42F7;
const EBML_MAX_ID_LENGTH: u32 = 0x42F2;
const EBML_MAX_SIZE_LENGTH: u32 = 0x42F3;

// Segment
const SEGMENT: u32 = 0x1853_8067;

// Info
const INFO: u32 = 0x1549_A966;
const TIMECODE_SCALE: u32 = 0x2AD7B1;
const DURATION: u32 = 0x4489;

// Tracks
const TRACKS: u32 = 0x1654_AE6B;
const TRACK_ENTRY: u32 = 0xAE;
const TRACK_NUMBER: u32 = 0xD7;
const TRACK_TYPE: u32 = 0x83;
const CODEC_ID: u32 = 0x86;
const CODEC_PRIVATE: u32 = 0x63A2;
const DEFAULT_DURATION: u32 = 0x0023_E383;

// Video
const VIDEO: u32 = 0xE0;
const PIXEL_WIDTH: u32 = 0xB0;
const PIXEL_HEIGHT: u32 = 0xBA;

// Audio
const AUDIO: u32 = 0xE1;
const SAMPLING_FREQUENCY: u32 = 0xB5;
const CHANNELS: u32 = 0x9F;
const AUDIO_BIT_DEPTH: u32 = 0x6264;

// Cluster
const CLUSTER: u32 = 0x1F43_B675;
const CLUSTER_TIMECODE: u32 = 0xE7;
const SIMPLE_BLOCK: u32 = 0xA3;
const BLOCK_GROUP: u32 = 0xA0;
const BLOCK: u32 = 0xA1;
const BLOCK_DURATION: u32 = 0x9B;
const DISCARD_PADDING: u32 = 0x75A2;

// EBML global elements (can appear anywhere)
const EBML_VOID: u32 = 0xEC;
const EBML_CRC32: u32 = 0xBF;

// SeekHead
const SEEK_HEAD: u32 = 0x114D_9B74;
const SEEK: u32 = 0x4DBB;
const SEEK_ID: u32 = 0x53AB;
const SEEK_POSITION: u32 = 0x53AC;

// Chapters (matroska.h MATROSKA_ID_*)
const CHAPTERS: u32 = 0x1043_A770;
const EDITION_ENTRY: u32 = 0x45B9;
const EDITION_UID: u32 = 0x45BC;
const EDITION_FLAG_HIDDEN: u32 = 0x45BD;
const EDITION_FLAG_DEFAULT: u32 = 0x45DB;
const EDITION_FLAG_ORDERED: u32 = 0x45DD;
const CHAPTER_ATOM: u32 = 0xB6;
const CHAPTER_UID: u32 = 0x73C4;
const CHAPTER_TIME_START: u32 = 0x91;
const CHAPTER_TIME_END: u32 = 0x92;
const CHAPTER_DISPLAY: u32 = 0x80;
const CHAP_STRING: u32 = 0x85;
const CHAP_LANGUAGE: u32 = 0x437C;
const CHAP_COUNTRY: u32 = 0x437E;
const CHAPTER_FLAG_HIDDEN: u32 = 0x98;
const CHAPTER_FLAG_ENABLED: u32 = 0x4598;

// Other top-level elements to skip
const CUES: u32 = 0x1C53_BB6B;
const TAGS: u32 = 0x1254_C367;
const ATTACHMENTS: u32 = 0x1941_A469;

// Matroska track types
const TRACK_TYPE_VIDEO: u8 = 1;
const TRACK_TYPE_AUDIO: u8 = 2;
const TRACK_TYPE_SUBTITLE: u8 = 0x11;

// ---------------------------------------------------------------------------
// EBML variable-length integer reading
// ---------------------------------------------------------------------------

/// Read an EBML element ID. The leading-zero pattern is part of the ID value.
/// Returns (id, bytes_consumed).
fn read_element_id(io: &mut BufferedIo) -> Result<u32> {
    let mut first = [0u8; 1];
    io.read_exact(&mut first)?;
    let b0 = first[0];

    if b0 == 0 {
        return Err(Error::InvalidData);
    }

    if b0 & 0x80 != 0 {
        // 1-byte ID
        Ok(b0 as u32)
    } else if b0 & 0x40 != 0 {
        // 2-byte ID
        let mut buf = [0u8; 1];
        io.read_exact(&mut buf)?;
        Ok(((b0 as u32) << 8) | buf[0] as u32)
    } else if b0 & 0x20 != 0 {
        // 3-byte ID
        let mut buf = [0u8; 2];
        io.read_exact(&mut buf)?;
        Ok(((b0 as u32) << 16) | ((buf[0] as u32) << 8) | buf[1] as u32)
    } else if b0 & 0x10 != 0 {
        // 4-byte ID
        let mut buf = [0u8; 3];
        io.read_exact(&mut buf)?;
        Ok(((b0 as u32) << 24) | ((buf[0] as u32) << 16) | ((buf[1] as u32) << 8) | buf[2] as u32)
    } else {
        // IDs longer than 4 bytes are not used in WebM/Matroska in practice.
        Err(Error::InvalidData)
    }
}

/// Size value indicating "unknown size" — the element continues until a
/// same-level or higher-level element is encountered.
const SIZE_UNKNOWN: u64 = u64::MAX;

/// Read an EBML variable-length size. The leading bits are masked off to get
/// the numeric value. An all-ones payload means "unknown size".
fn read_vint_size(io: &mut BufferedIo) -> Result<u64> {
    let mut first = [0u8; 1];
    io.read_exact(&mut first)?;
    let b0 = first[0];

    if b0 == 0 {
        return Err(Error::InvalidData);
    }

    // Determine width from leading zeros.
    let width = b0.leading_zeros() + 1; // 1..=8
    if width > 8 {
        return Err(Error::InvalidData);
    }

    // Mask off the leading 1-bit marker.
    let mask = 0xFFu8.checked_shr(width).unwrap_or(0);
    let mut value = (b0 & mask) as u64;

    // Read remaining bytes.
    let extra = (width - 1) as usize;
    if extra > 0 {
        let mut buf = [0u8; 7];
        io.read_exact(&mut buf[..extra])?;
        for &b in &buf[..extra] {
            value = (value << 8) | b as u64;
        }
    }

    // Check for "unknown size" (all data bits set to 1).
    let all_ones = (1u64 << (7 * width)) - 1;
    if value == all_ones {
        return Ok(SIZE_UNKNOWN);
    }

    Ok(value)
}

/// Read a VINT used for track number in SimpleBlock (uses size encoding,
/// i.e. leading bits are masked off).
fn read_vint_track_number(data: &[u8]) -> Result<(u64, usize)> {
    if data.is_empty() {
        return Err(Error::InvalidData);
    }
    let b0 = data[0];
    if b0 == 0 {
        return Err(Error::InvalidData);
    }

    let width = (b0.leading_zeros() + 1) as usize;
    if width > 8 || width > data.len() {
        return Err(Error::InvalidData);
    }

    let mask = 0xFFu8.checked_shr(width as u32).unwrap_or(0);
    let mut value = (b0 & mask) as u64;
    for &b in &data[1..width] {
        value = (value << 8) | b as u64;
    }

    Ok((value, width))
}

// ---------------------------------------------------------------------------
// EBML element helper: read an unsigned integer element body
// ---------------------------------------------------------------------------

fn read_uint(io: &mut BufferedIo, size: u64) -> Result<u64> {
    if size == 0 || size > 8 {
        return Err(Error::InvalidData);
    }
    let mut buf = [0u8; 8];
    let n = size as usize;
    io.read_exact(&mut buf[..n])?;
    let mut val = 0u64;
    for &b in &buf[..n] {
        val = (val << 8) | b as u64;
    }
    Ok(val)
}

/// Read an EBML float element (4 or 8 bytes).
fn read_float(io: &mut BufferedIo, size: u64) -> Result<f64> {
    match size {
        4 => {
            let mut buf = [0u8; 4];
            io.read_exact(&mut buf)?;
            Ok(f32::from_be_bytes(buf) as f64)
        }
        8 => {
            let mut buf = [0u8; 8];
            io.read_exact(&mut buf)?;
            Ok(f64::from_be_bytes(buf))
        }
        _ => Err(Error::InvalidData),
    }
}

/// Read an EBML string (ASCII) element body.
fn read_string(io: &mut BufferedIo, size: u64) -> Result<String> {
    if size > 1024 {
        return Err(Error::InvalidData);
    }
    let expected = size as usize;
    let data = io.read_up_to(expected)?;
    if data.len() != expected {
        return Err(Error::Eof);
    }
    // Strip trailing NULs (Matroska allows NUL-padded strings).
    let end = data.iter().position(|&b| b == 0).unwrap_or(data.len());
    String::from_utf8(data[..end].to_vec()).map_err(|_| Error::InvalidData)
}

/// Convert nanoseconds to samples at `sample_rate`, rounding to nearest.
///
/// Params: signed `ns` duration and `sample_rate` in Hz.
/// Returns: signed sample count (matches FFmpeg's av_rescale_q rounding).
fn ns_to_samples(ns: i64, sample_rate: u32) -> i64 {
    let num = i128::from(ns) * i128::from(sample_rate);
    let den = 1_000_000_000i128;
    let rounded = if num >= 0 {
        (num + den / 2) / den
    } else {
        -((-num + den / 2) / den)
    };
    rounded as i64
}

/// Skip `size` bytes in the stream.
fn skip_element(io: &mut BufferedIo, size: u64) -> Result<()> {
    if size == SIZE_UNKNOWN {
        // Cannot skip an unknown-size element by byte count; caller must handle.
        return Err(Error::InvalidData);
    }
    // Read and discard in chunks. Use u64 to avoid truncation on 32-bit.
    let mut remaining = size;
    while remaining > 0 {
        let chunk = remaining.min(65536) as usize;
        let read = io.read_up_to(chunk)?;
        if read.is_empty() {
            return Err(Error::Eof);
        }
        remaining -= read.len() as u64;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Codec ID mapping
// ---------------------------------------------------------------------------

fn codec_id_from_matroska(s: &str) -> CodecId {
    match s {
        "V_VP9" => CodecId::Vp9,
        "V_VP8" => CodecId::Vp8,
        "V_AV1" => CodecId::Av1,
        // FFmpeg's ff_mkv_codec_tags[] (libavformat/matroska.c). The
        // H.264/HEVC entries carry avcC/hvcC CodecPrivate and
        // length-prefixed packets, exactly as in MP4; the decoders parse
        // both forms natively, so no Annex B conversion happens here
        // (matching FFmpeg's matroskadec, which also keeps them as-is).
        "V_MPEG4/ISO/AVC" => CodecId::H264,
        "V_MPEGH/ISO/HEVC" => CodecId::Hevc,
        "V_MPEG4/ISO/ASP" | "V_MPEG4/ISO/AP" | "V_MPEG4/ISO/SP" => CodecId::Mpeg4,
        "V_MPEG1" => CodecId::Mpeg1video,
        "V_MPEG2" => CodecId::Mpeg2video,
        "V_MJPEG" => CodecId::Mjpeg,
        "V_FFV1" => CodecId::Ffv1,
        "V_PRORES" => CodecId::Prores,
        "V_THEORA" => CodecId::Theora,
        "V_UNCOMPRESSED" => CodecId::Rawvideo,
        "V_REAL/RV10" => CodecId::Rv10,
        "V_REAL/RV20" => CodecId::Rv20,
        "A_OPUS" | "A_OPUS/EXPERIMENTAL" => CodecId::Opus,
        "A_AAC" => CodecId::Aac,
        "A_VORBIS" => CodecId::Vorbis,
        "A_AC3" => CodecId::Ac3,
        "A_EAC3" => CodecId::Eac3,
        "A_FLAC" => CodecId::Flac,
        "A_MPEG/L1" => CodecId::Mp1,
        "A_MPEG/L2" => CodecId::Mp2,
        "A_MPEG/L3" => CodecId::Mp3,
        "A_ALAC" => CodecId::Alac,
        "A_WAVPACK4" => CodecId::WavPack,
        // A_PCM/* strings are ambiguous about bit depth; these are the
        // first entries for each string in FFmpeg's table, refined by
        // refine_pcm_by_bitdepth() using the track's BitDepth element
        // (FFmpeg's mka_parse_audio_codec() does the same).
        "A_PCM/INT/BIG" => CodecId::PcmS16be,
        "A_PCM/INT/LIT" => CodecId::PcmS16le,
        "A_PCM/FLOAT/IEEE" => CodecId::PcmF32le,
        // D_WEBVTT/SUBTITLES is the track kind our muxer writes;
        // CAPTIONS/DESCRIPTIONS/METADATA share the WebVTT codec.
        "D_WEBVTT/SUBTITLES"
        | "D_WEBVTT/CAPTIONS"
        | "D_WEBVTT/DESCRIPTIONS"
        | "D_WEBVTT/METADATA" => CodecId::SubWebvtt,
        "S_TEXT/UTF8" => CodecId::SubSrt,
        "S_TEXT/ASCII" => CodecId::SubText,
        "S_TEXT/ASS" | "S_TEXT/SSA" | "S_ASS" | "S_SSA" => CodecId::SubSsa,
        "S_VOBSUB" => CodecId::SubDvdSubtitle,
        "S_DVBSUB" => CodecId::SubDvbSubtitle,
        "S_HDMV/PGS" => CodecId::SubPgs,
        // Deliberately unmapped (still skipped as unknown): FFmpeg entries
        // with no CodecId in oxmpeg-core, e.g. video V_AVS2, V_AVS3,
        // V_DIRAC, V_JPEG2000, V_MPEGI/ISO/VVC, V_MPEG4/MS/V3,
        // V_REAL/RV30, V_REAL/RV40, V_SNOW; audio A_ATRAC/AT1, A_DTS,
        // A_MLP, A_QUICKTIME/*, A_REAL/*, A_TRUEHD, A_TTA1; subtitles
        // S_HDMV/TEXTST, S_ARIBSUB. Map them here once CodecId gains
        // the corresponding variants.
        _ => CodecId::None,
    }
}

/// Refine an ambiguous A_PCM/* codec by the track BitDepth element,
/// mirroring the PCM cases of FFmpeg mka_parse_audio_codec() in
/// matroskadec.c. Non-PCM codecs and unknown depths pass through.
fn refine_pcm_by_bitdepth(codec_id: CodecId, bit_depth: u32) -> CodecId {
    match (codec_id, bit_depth) {
        (CodecId::PcmS16be, 8) | (CodecId::PcmS16le, 8) => CodecId::PcmU8,
        (CodecId::PcmS16be, 24) => CodecId::PcmS24be,
        (CodecId::PcmS16be, 32) => CodecId::PcmS32be,
        (CodecId::PcmS16le, 24) => CodecId::PcmS24le,
        (CodecId::PcmS16le, 32) => CodecId::PcmS32le,
        (CodecId::PcmF32le, 64) => CodecId::PcmF64le,
        _ => codec_id,
    }
}

// ---------------------------------------------------------------------------
// Track info parsed from the Tracks element
// ---------------------------------------------------------------------------

struct TrackInfo {
    /// Matroska track number (used in SimpleBlock headers).
    number: u64,
    /// Track type (1 = video, 2 = audio, 0x11 = subtitle).
    track_type: u8,
    /// Mapped codec ID.
    codec_id: CodecId,
    /// Video pixel width.
    width: u32,
    /// Video pixel height.
    height: u32,
    /// Audio sample rate in Hz.
    sample_rate: u32,
    /// Audio channel count.
    channels: u16,
    /// Default frame duration in nanoseconds (0 if not present).
    default_duration_ns: u64,
    /// CodecPrivate data (SPS/PPS, OpusHead, AV1 config OBUs, etc.).
    codec_private: Vec<u8>,
    /// AV1 config OBUs have been prepended to the first frame.
    av1_config_sent: bool,
    /// Index into the output streams vector.
    stream_index: usize,
}

// ---------------------------------------------------------------------------
// Chapter info parsed from the Chapters element
// ---------------------------------------------------------------------------

/// One `ChapterAtom` entry, mirroring FFmpeg's `MatroskaChapter`.
#[derive(Debug, Clone)]
struct MatroskaChapter {
    /// ChapterTimeStart in nanoseconds, or `NOPTS_VALUE` when absent.
    start: i64,
    /// ChapterTimeEnd in nanoseconds, or `NOPTS_VALUE` when absent.
    end: i64,
    /// ChapterUID (0 when absent).
    uid: u64,
    /// Title from the first ChapterDisplay/ChapString pair.
    title: Option<String>,
}

impl MatroskaChapter {
    fn new() -> Self {
        Self {
            start: NOPTS_VALUE,
            end: NOPTS_VALUE,
            uid: 0,
            title: None,
        }
    }
}

// ---------------------------------------------------------------------------
// WebM demuxer state
// ---------------------------------------------------------------------------

struct WebmDemuxer {
    /// Parsed video tracks.
    tracks: Vec<TrackInfo>,
    /// TimecodeScale from the Info element (nanoseconds per timestamp unit).
    /// Default is 1_000_000 (= 1 ms per unit).
    timecode_scale_ns: u64,
    /// Current cluster's base timecode.
    cluster_timecode: i64,
    /// Whether we are currently positioned inside a Cluster element.
    in_cluster: bool,
    /// Byte position of the end of the current cluster (None if unknown size).
    cluster_end: Option<u64>,
    /// Byte position of the end of the segment (None if unknown size).
    segment_end: Option<u64>,
    /// (element ID, position relative to segment data start) pairs from the
    /// SeekHead, used to find Chapters written after the clusters.
    seek_entries: Vec<(u32, u64)>,
    /// Chapters parsed from the Chapters element.
    chapters: Vec<Chapter>,
}

impl WebmDemuxer {
    fn new() -> Self {
        Self {
            tracks: Vec::new(),
            timecode_scale_ns: 1_000_000,
            cluster_timecode: 0,
            in_cluster: false,
            cluster_end: None,
            segment_end: None,
            seek_entries: Vec::new(),
            chapters: Vec::new(),
        }
    }

    /// Build a packet from a Matroska Block/SimpleBlock payload.
    ///
    /// Params: raw block `data` (track VINT, 16-bit timecode delta, flags
    /// byte, frame), byte `pos`, optional `block_duration` in timestamp
    /// units, and `discard_padding_ns` (positive trims the end, negative
    /// trims the start).
    /// Returns: `Ok(Some(packet))` for a wanted track, `Ok(None)` when the
    /// block belongs to a track that is not exposed.
    fn emit_block(
        &mut self,
        data: &[u8],
        pos: u64,
        block_duration: Option<u64>,
        discard_padding_ns: i64,
    ) -> Result<Option<Packet>> {
        // Parse track number (VINT with size encoding).
        let (track_number, vint_len) = read_vint_track_number(data)?;

        if data.len() < vint_len + 3 {
            return Err(Error::InvalidData);
        }

        // Timecode delta: signed 16-bit big-endian.
        let timecode_delta = i16::from_be_bytes([data[vint_len], data[vint_len + 1]]);

        // Flags byte.
        let flags_byte = data[vint_len + 2];
        let keyframe = flags_byte & 0x80 != 0;
        let lacing = (flags_byte >> 1) & 0x03;

        if lacing != 0 {
            // We don't implement lacing — VP9 video should never use it.
            return Err(Error::InvalidData);
        }

        // Frame data starts after track_number + 2 bytes timecode + 1 byte flags.
        let header_len = vint_len + 3;
        let mut frame_data = data[header_len..].to_vec();
        // Matroska AV1 stores sequence-header OBUs in CodecPrivate.
        // Prepend them to the first frame so rav1d can decode it.
        if let Some(track) = self.tracks.iter_mut().find(|t| t.number == track_number)
            && track.codec_id == CodecId::Av1
            && !track.codec_private.is_empty()
            && !track.av1_config_sent
        {
            let mut with_config = if track.codec_private.first() == Some(&0x81) {
                // AV1CodecConfigurationRecord: 4-byte header
                // followed by concatenated config OBUs.
                track.codec_private[4..].to_vec()
            } else {
                track.codec_private.clone()
            };
            with_config.extend_from_slice(&frame_data);
            frame_data = with_config;
            track.av1_config_sent = true;
        }

        // Look up the track — skip tracks that are not exposed as streams.
        let stream_index = match self.find_stream_index(track_number) {
            Some(idx) => idx,
            None => {
                trace!(track_number, "skipping block for unexposed track");
                return Ok(None);
            }
        };

        // Compute PTS.
        let pts = self.cluster_timecode + timecode_delta as i64;

        let mut pkt = Packet::new();
        pkt.data = Buffer::from_slice(&frame_data);
        pkt.pts = pts;
        pkt.dts = pts;
        pkt.stream_index = stream_index;
        pkt.pos = pos as i64;

        if keyframe {
            pkt.flags = PacketFlags::KEY;
        }

        // Duration: an explicit BlockDuration wins over DefaultDuration.
        if let Some(duration) = block_duration {
            pkt.duration = duration as i64;
        } else if let Some(track) = self.tracks.iter().find(|t| t.number == track_number)
            && track.default_duration_ns > 0
            && self.timecode_scale_ns > 0
        {
            // Convert nanoseconds to timestamp units.
            pkt.duration = (track.default_duration_ns / self.timecode_scale_ns) as i64;
        }

        // Matroska DiscardPadding is in nanoseconds and trims decoded
        // samples at the end (or the start when negative), matching
        // FFmpeg's AV_PKT_DATA_SKIP_SAMPLES mapping.
        if discard_padding_ns != 0
            && let Some(track) = self.tracks.iter().find(|t| t.number == track_number)
            && track.sample_rate > 0
        {
            let samples = ns_to_samples(discard_padding_ns, track.sample_rate);
            if samples >= 0 {
                pkt.trim_end = samples.min(i64::from(u32::MAX)) as u32;
            } else {
                pkt.trim_start = (-samples).min(i64::from(u32::MAX)) as u32;
            }
        }

        trace!(
            stream_index,
            track_number,
            pts,
            keyframe,
            size = frame_data.len(),
            "block"
        );

        Ok(Some(pkt))
    }

    /// Find the output stream index for a given Matroska track number.
    /// Returns None if the track is not a video track we care about.
    fn find_stream_index(&self, track_number: u64) -> Option<usize> {
        self.tracks
            .iter()
            .find(|t| t.number == track_number)
            .map(|t| t.stream_index)
    }

    // -----------------------------------------------------------------------
    // Header parsing helpers
    // -----------------------------------------------------------------------

    /// Parse the EBML header and validate DocType.
    fn parse_ebml_header(&mut self, io: &mut BufferedIo) -> Result<()> {
        let id = read_element_id(io)?;
        if id != EBML_HEADER {
            return Err(Error::InvalidData);
        }
        let header_size = read_vint_size(io)?;
        if header_size == SIZE_UNKNOWN {
            return Err(Error::InvalidData);
        }

        let header_end = io.tell()? + header_size;
        let mut doc_type = String::new();

        while io.tell()? < header_end {
            let child_id = read_element_id(io)?;
            let child_size = read_vint_size(io)?;

            match child_id {
                EBML_DOCTYPE => {
                    doc_type = read_string(io, child_size)?;
                    debug!(doc_type = %doc_type, "EBML DocType");
                }
                EBML_VERSION
                | EBML_READ_VERSION
                | EBML_DOC_TYPE_READ_VERSION
                | EBML_MAX_ID_LENGTH
                | EBML_MAX_SIZE_LENGTH => {
                    // Read and discard — we don't enforce version constraints.
                    skip_element(io, child_size)?;
                }
                _ => {
                    trace!(
                        id = child_id,
                        size = child_size,
                        "skipping unknown EBML header child"
                    );
                    skip_element(io, child_size)?;
                }
            }
        }

        if doc_type != "webm" && doc_type != "matroska" {
            warn!(doc_type = %doc_type, "unsupported EBML DocType");
            return Err(Error::InvalidData);
        }

        Ok(())
    }

    /// Parse the Info element to extract TimecodeScale.
    fn parse_info(&mut self, io: &mut BufferedIo, size: u64) -> Result<()> {
        let end = io.tell()? + size;

        while io.tell()? < end {
            let child_id = read_element_id(io)?;
            let child_size = read_vint_size(io)?;

            match child_id {
                TIMECODE_SCALE => {
                    self.timecode_scale_ns = read_uint(io, child_size)?;
                    debug!(timecode_scale_ns = self.timecode_scale_ns, "TimecodeScale");
                }
                DURATION => {
                    let dur = read_float(io, child_size)?;
                    debug!(duration_ms = dur, "Segment duration");
                }
                _ => {
                    skip_element(io, child_size)?;
                }
            }
        }

        Ok(())
    }

    /// Parse the Video sub-element of a TrackEntry.
    fn parse_video_element(
        io: &mut BufferedIo,
        size: u64,
        width: &mut u32,
        height: &mut u32,
    ) -> Result<()> {
        let end = io.tell()? + size;

        while io.tell()? < end {
            let child_id = read_element_id(io)?;
            let child_size = read_vint_size(io)?;

            match child_id {
                PIXEL_WIDTH => {
                    *width = read_uint(io, child_size)? as u32;
                }
                PIXEL_HEIGHT => {
                    *height = read_uint(io, child_size)? as u32;
                }
                _ => {
                    skip_element(io, child_size)?;
                }
            }
        }

        Ok(())
    }

    /// Parse the Audio sub-element of a TrackEntry.
    fn parse_audio_element(
        io: &mut BufferedIo,
        size: u64,
        sample_rate: &mut u32,
        channels: &mut u16,
        bit_depth: &mut u32,
    ) -> Result<()> {
        let end = io.tell()? + size;

        while io.tell()? < end {
            let child_id = read_element_id(io)?;
            let child_size = read_vint_size(io)?;
            match child_id {
                SAMPLING_FREQUENCY => {
                    *sample_rate = read_float(io, child_size)? as u32;
                }
                CHANNELS => {
                    *channels = read_uint(io, child_size)? as u16;
                }
                AUDIO_BIT_DEPTH => {
                    *bit_depth = read_uint(io, child_size)? as u32;
                }
                _ => skip_element(io, child_size)?,
            }
        }

        Ok(())
    }

    /// Parse a single TrackEntry element.
    fn parse_track_entry(&mut self, io: &mut BufferedIo, size: u64) -> Result<()> {
        let end = io.tell()? + size;

        let mut track_number: u64 = 0;
        let mut track_type: u8 = 0;
        let mut codec_string = String::new();
        let mut codec_private: Vec<u8> = Vec::new();
        let mut width: u32 = 0;
        let mut height: u32 = 0;
        let mut sample_rate: u32 = 0;
        let mut channels: u16 = 0;
        let mut bit_depth: u32 = 0;
        let mut default_duration_ns: u64 = 0;

        while io.tell()? < end {
            let child_id = read_element_id(io)?;
            let child_size = read_vint_size(io)?;

            match child_id {
                TRACK_NUMBER => {
                    track_number = read_uint(io, child_size)?;
                }
                TRACK_TYPE => {
                    track_type = read_uint(io, child_size)? as u8;
                }
                CODEC_ID => {
                    codec_string = read_string(io, child_size)?;
                }
                CODEC_PRIVATE => {
                    if child_size > 10 * 1024 * 1024 {
                        return Err(Error::InvalidData);
                    }
                    let expected = child_size as usize;
                    codec_private = io.read_up_to(expected)?;
                    if codec_private.len() != expected {
                        return Err(Error::Eof);
                    }
                }
                DEFAULT_DURATION => {
                    default_duration_ns = read_uint(io, child_size)?;
                }
                VIDEO => {
                    Self::parse_video_element(io, child_size, &mut width, &mut height)?;
                }
                AUDIO => {
                    Self::parse_audio_element(
                        io,
                        child_size,
                        &mut sample_rate,
                        &mut channels,
                        &mut bit_depth,
                    )?;
                }
                _ => {
                    skip_element(io, child_size)?;
                }
            }
        }

        if track_type != TRACK_TYPE_VIDEO
            && track_type != TRACK_TYPE_AUDIO
            && track_type != TRACK_TYPE_SUBTITLE
        {
            trace!(track_number, track_type, "skipping unsupported track");
            return Ok(());
        }

        let codec_id = refine_pcm_by_bitdepth(codec_id_from_matroska(&codec_string), bit_depth);
        if codec_id == CodecId::None {
            trace!(track_number, codec = %codec_string, "skipping unknown codec");
            return Ok(());
        }
        let stream_index = self.tracks.len();

        debug!(
            track_number,
            codec = %codec_string,
            track_type,
            width,
            height,
            sample_rate,
            channels,
            "track"
        );

        self.tracks.push(TrackInfo {
            number: track_number,
            track_type,
            codec_id,
            width,
            height,
            sample_rate,
            channels,
            default_duration_ns,
            codec_private,
            av1_config_sent: false,
            stream_index,
        });

        Ok(())
    }

    /// Parse the Tracks element.
    fn parse_tracks(&mut self, io: &mut BufferedIo, size: u64) -> Result<()> {
        let end = io.tell()? + size;

        while io.tell()? < end {
            let child_id = read_element_id(io)?;
            let child_size = read_vint_size(io)?;

            if child_id == TRACK_ENTRY {
                self.parse_track_entry(io, child_size)?;
            } else {
                skip_element(io, child_size)?;
            }
        }

        Ok(())
    }

    /// Parse the SeekHead element into (element ID, position relative to the
    /// segment data start) pairs. Positions are used to find level-one
    /// elements written after the clusters, like Chapters.
    fn parse_seek_head(&mut self, io: &mut BufferedIo, size: u64) -> Result<()> {
        let end = io.tell()? + size;

        while io.tell()? < end {
            let child_id = read_element_id(io)?;
            let child_size = read_vint_size(io)?;

            if child_id != SEEK {
                skip_element(io, child_size)?;
                continue;
            }
            if child_size == SIZE_UNKNOWN {
                return Err(Error::InvalidData);
            }
            let seek_end = io.tell()? + child_size;
            let mut seek_id: Option<u32> = None;
            let mut seek_position: Option<u64> = None;
            while io.tell()? < seek_end {
                let grandchild_id = read_element_id(io)?;
                let grandchild_size = read_vint_size(io)?;
                match grandchild_id {
                    SEEK_ID => {
                        if grandchild_size == 0 || grandchild_size > 4 {
                            return Err(Error::InvalidData);
                        }
                        let bytes = io.read_up_to(grandchild_size as usize)?;
                        if bytes.len() != grandchild_size as usize {
                            return Err(Error::Eof);
                        }
                        let mut id = 0u32;
                        for &b in &bytes {
                            id = (id << 8) | u32::from(b);
                        }
                        seek_id = Some(id);
                    }
                    SEEK_POSITION => {
                        seek_position = Some(read_uint(io, grandchild_size)?);
                    }
                    _ => skip_element(io, grandchild_size)?,
                }
            }
            if let (Some(id), Some(position)) = (seek_id, seek_position) {
                trace!(id, position, "SeekHead entry");
                self.seek_entries.push((id, position));
            }
        }

        Ok(())
    }

    /// Parse the Chapters master element and append the resulting chapters.
    fn parse_chapters(&mut self, io: &mut BufferedIo, size: u64) -> Result<()> {
        let end = io.tell()? + size;
        let mut entries: Vec<MatroskaChapter> = Vec::new();

        while io.tell()? < end {
            let child_id = read_element_id(io)?;
            let child_size = read_vint_size(io)?;
            if child_id == EDITION_ENTRY {
                self.parse_edition_entry(io, child_size, &mut entries)?;
            } else {
                skip_element(io, child_size)?;
            }
        }

        // matroska_read_header(): only chapters with a start time, a non-zero
        // UID and a strictly increasing start time become AVChapters. This
        // drops nested atoms, which repeat their parent's start time.
        let mut max_start = 0i64;
        for entry in entries {
            if entry.start == NOPTS_VALUE
                || entry.uid == 0
                || (max_start != 0 && entry.start <= max_start)
            {
                continue;
            }
            let start = entry.start;
            self.add_chapter(entry);
            max_start = start;
        }

        Ok(())
    }

    /// Parse one EditionEntry, collecting its direct ChapterAtom children.
    fn parse_edition_entry(
        &mut self,
        io: &mut BufferedIo,
        size: u64,
        entries: &mut Vec<MatroskaChapter>,
    ) -> Result<()> {
        if size == SIZE_UNKNOWN {
            return Err(Error::InvalidData);
        }
        let end = io.tell()? + size;

        while io.tell()? < end {
            let child_id = read_element_id(io)?;
            let child_size = read_vint_size(io)?;
            match child_id {
                CHAPTER_ATOM => entries.push(self.parse_chapter_atom(io, child_size)?),
                EDITION_UID | EDITION_FLAG_HIDDEN | EDITION_FLAG_DEFAULT | EDITION_FLAG_ORDERED => {
                    skip_element(io, child_size)?
                }
                _ => skip_element(io, child_size)?,
            }
        }

        Ok(())
    }

    /// Parse one ChapterAtom. Nested ChapterAtoms are skipped, matching
    /// FFmpeg's `matroska_chapter_entry` syntax where they map to EBML_NONE.
    fn parse_chapter_atom(&mut self, io: &mut BufferedIo, size: u64) -> Result<MatroskaChapter> {
        if size == SIZE_UNKNOWN {
            return Err(Error::InvalidData);
        }
        let end = io.tell()? + size;
        let mut chapter = MatroskaChapter::new();

        while io.tell()? < end {
            let child_id = read_element_id(io)?;
            let child_size = read_vint_size(io)?;
            match child_id {
                CHAPTER_TIME_START => chapter.start = read_uint(io, child_size)? as i64,
                CHAPTER_TIME_END => chapter.end = read_uint(io, child_size)? as i64,
                CHAPTER_UID => chapter.uid = read_uint(io, child_size)?,
                CHAPTER_DISPLAY => self.parse_chapter_display(io, child_size, &mut chapter)?,
                CHAPTER_FLAG_HIDDEN | CHAPTER_FLAG_ENABLED => skip_element(io, child_size)?,
                _ => skip_element(io, child_size)?,
            }
        }

        Ok(chapter)
    }

    /// Parse a ChapterDisplay element into the chapter title.
    fn parse_chapter_display(
        &mut self,
        io: &mut BufferedIo,
        size: u64,
        chapter: &mut MatroskaChapter,
    ) -> Result<()> {
        let end = io.tell()? + size;

        while io.tell()? < end {
            let child_id = read_element_id(io)?;
            let child_size = read_vint_size(io)?;
            match child_id {
                CHAP_STRING => chapter.title = Some(read_string(io, child_size)?),
                CHAP_LANGUAGE | CHAP_COUNTRY => skip_element(io, child_size)?,
                _ => skip_element(io, child_size)?,
            }
        }

        Ok(())
    }

    /// `avpriv_new_chapter()`: reject a chapter whose end precedes its start,
    /// replace a chapter with the same ID, otherwise append.
    fn add_chapter(&mut self, entry: MatroskaChapter) {
        let id = entry.uid as i64;
        if entry.end != NOPTS_VALUE && entry.start > entry.end {
            warn!(
                start = entry.start,
                end = entry.end,
                "chapter end time before start; dropping"
            );
            return;
        }
        // Matroska chapter times are nanoseconds; FFmpeg passes
        // (AVRational){1, 1000000000} to avpriv_new_chapter().
        let mut chapter = Chapter::new(id, Rational::new(1, 1_000_000_000), entry.start, entry.end);
        if let Some(title) = entry.title {
            chapter.set_title(title);
        }
        if let Some(existing) = self.chapters.iter_mut().find(|c| c.id == id) {
            *existing = chapter;
        } else {
            self.chapters.push(chapter);
        }
    }

    /// Enter a cluster: parse the Cluster element header and extract the
    /// cluster timecode. After this, the IO position is at the first child
    /// element after the timecode (or at the start of child elements if no
    /// timecode comes first).
    fn enter_cluster(&mut self, io: &mut BufferedIo, size: u64) -> Result<()> {
        self.in_cluster = true;
        if size != SIZE_UNKNOWN {
            self.cluster_end = Some(io.tell()? + size);
        } else {
            self.cluster_end = None;
        }

        // The first child of a Cluster is typically the Timecode element,
        // but we'll handle it in read_packet's main loop.
        Ok(())
    }

    /// Check whether we've reached the end of the current cluster.
    fn past_cluster_end(&self, pos: u64) -> bool {
        if let Some(end) = self.cluster_end {
            pos >= end
        } else {
            false
        }
    }

    /// Check whether we've reached the end of the segment.
    fn past_segment_end(&self, pos: u64) -> bool {
        if let Some(end) = self.segment_end {
            pos >= end
        } else {
            false
        }
    }
}

// ---------------------------------------------------------------------------
// Demuxer trait implementation
// ---------------------------------------------------------------------------

impl Demuxer for WebmDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        // 1. Parse the EBML header.
        self.parse_ebml_header(io)?;

        // 2. Read the Segment element.
        let seg_id = read_element_id(io)?;
        if seg_id != SEGMENT {
            return Err(Error::InvalidData);
        }
        let seg_size = read_vint_size(io)?;
        let seg_data_start = io.tell()?;
        if seg_size != SIZE_UNKNOWN {
            self.segment_end = Some(seg_data_start + seg_size);
        }

        // 3. Scan Segment children until we hit the first Cluster.
        loop {
            let pos = io.tell()?;
            if self.past_segment_end(pos) {
                break;
            }

            let child_id = match read_element_id(io) {
                Ok(id) => id,
                Err(Error::Eof) => break,
                Err(e) => return Err(e),
            };
            let child_size = read_vint_size(io)?;

            match child_id {
                INFO => {
                    if child_size == SIZE_UNKNOWN {
                        return Err(Error::InvalidData);
                    }
                    self.parse_info(io, child_size)?;
                }
                TRACKS => {
                    if child_size == SIZE_UNKNOWN {
                        return Err(Error::InvalidData);
                    }
                    self.parse_tracks(io, child_size)?;
                }
                CLUSTER => {
                    // We've reached the first cluster. Enter it but don't
                    // consume its children yet — read_packet will do that.
                    self.enter_cluster(io, child_size)?;
                    break;
                }
                SEEK_HEAD => {
                    if child_size == SIZE_UNKNOWN {
                        return Err(Error::InvalidData);
                    }
                    self.parse_seek_head(io, child_size)?;
                }
                CHAPTERS => {
                    if child_size == SIZE_UNKNOWN {
                        return Err(Error::InvalidData);
                    }
                    self.parse_chapters(io, child_size)?;
                }
                CUES | TAGS | ATTACHMENTS => {
                    trace!(
                        id = child_id,
                        size = child_size,
                        "skipping top-level element"
                    );
                    if child_size == SIZE_UNKNOWN {
                        return Err(Error::InvalidData);
                    }
                    skip_element(io, child_size)?;
                }
                _ => {
                    trace!(
                        id = child_id,
                        size = child_size,
                        "skipping unknown segment child"
                    );
                    if child_size == SIZE_UNKNOWN {
                        return Err(Error::InvalidData);
                    }
                    skip_element(io, child_size)?;
                }
            }
        }

        if self.tracks.is_empty() {
            warn!("no supported tracks found");
            return Err(Error::InvalidData);
        }

        if self.timecode_scale_ns == 0 {
            warn!("TimecodeScale is 0, invalid");
            return Err(Error::InvalidData);
        }

        // Chapters are commonly written after the clusters. Follow the
        // SeekHead entry for them (FFmpeg's matroska_execute_seekhead()) and
        // then resume after the cluster header we just parsed.
        if self.chapters.is_empty()
            && io.is_seekable()
            && let Some(&(_, position)) = self.seek_entries.iter().find(|(id, _)| *id == CHAPTERS)
        {
            let resume = io.tell()?;
            io.seek(seg_data_start + position)?;
            let id = read_element_id(io)?;
            let size = read_vint_size(io)?;
            if id == CHAPTERS && size != SIZE_UNKNOWN {
                self.parse_chapters(io, size)?;
            }
            io.seek(resume)?;
        }

        // 4. Build output streams.
        let mut streams = Vec::with_capacity(self.tracks.len());
        for track in &self.tracks {
            let media_type = match track.track_type {
                TRACK_TYPE_AUDIO => MediaType::Audio,
                TRACK_TYPE_SUBTITLE => MediaType::Subtitle,
                _ => MediaType::Video,
            };
            let mut params = CodecParameters::new(track.codec_id, media_type);
            match media_type {
                MediaType::Video => {
                    params.width = track.width;
                    params.height = track.height;
                    params.pixel_format = PixelFormat::Yuv420p; // decoder refines
                }
                MediaType::Audio => {
                    params.sample_rate = track.sample_rate;
                    // PCM bit depth is carried by the codec ID (24-bit PCM
                    // is delivered in 32-bit samples, as in FFmpeg); other
                    // audio codecs keep the S16 default the decoder refines.
                    params.sample_format = match track.codec_id {
                        CodecId::PcmU8 | CodecId::PcmS8 => SampleFormat::U8,
                        CodecId::PcmS24le
                        | CodecId::PcmS24be
                        | CodecId::PcmS32le
                        | CodecId::PcmS32be
                        | CodecId::PcmU32le
                        | CodecId::PcmU32be => SampleFormat::S32,
                        CodecId::PcmF32le | CodecId::PcmF32be => SampleFormat::Flt,
                        CodecId::PcmF64le | CodecId::PcmF64be => SampleFormat::Dbl,
                        _ => SampleFormat::S16,
                    };
                    params.channel_layout = match track.channels {
                        1 => ChannelLayout::mono(),
                        2 => ChannelLayout::stereo(),
                        n => ChannelLayout::unspec(n as i32),
                    };
                }
                // Subtitles carry their header (ASS script info, WebVTT
                // header) in CodecPrivate, which becomes extradata.
                _ => {}
            }
            // Matroska AV1 CodecPrivate is a configuration record, not a
            // decodable OBU frame. rav1d wants in-band sequence headers, so
            // never feed it as an initial packet.
            // For H.264/HEVC the CodecPrivate below is the avcC/hvcC record
            // and packets stay length-prefixed, exactly as in MP4 and in
            // FFmpeg matroskadec: both decoders parse that form natively,
            // so no AVCC-to-AnnexB conversion happens in this demuxer.
            if track.codec_id != CodecId::Av1 && !track.codec_private.is_empty() {
                params.extradata = track.codec_private.clone();
            }

            let mut stream = Stream::new(track.stream_index, params);

            // Time base: TimecodeScale is in nanoseconds per timestamp unit.
            // With default 1_000_000 ns/unit, timestamps are in milliseconds,
            // so time_base = 1/1000.
            //
            // General formula: time_base = timecode_scale_ns / 1_000_000_000
            // We reduce to avoid overflow. For the common case (1_000_000):
            //   time_base = Rational(1, 1000)
            let tb_num = self.timecode_scale_ns as i64;
            let tb_den = 1_000_000_000i64;
            let g = gcd(tb_num, tb_den);
            let reduced_num = tb_num / g;
            let reduced_den = tb_den / g;
            // Guard against values that don't fit in i32 (would require a
            // TimecodeScale > ~2.1 billion which is extremely unusual).
            if reduced_num > i32::MAX as i64 || reduced_den > i32::MAX as i64 {
                return Err(Error::InvalidData);
            }
            stream.time_base = Rational::new(reduced_num as i32, reduced_den as i32);

            streams.push(stream);
        }

        debug!(
            num_tracks = streams.len(),
            timecode_scale_ns = self.timecode_scale_ns,
            "WebM header parsed"
        );

        Ok(DemuxerHeader {
            streams,
            metadata: Metadata::new(),
            duration: 0,
            start_time: 0,
            chapters: std::mem::take(&mut self.chapters),
            programs: Vec::new(),
        })
    }

    fn read_packet(&mut self, io: &mut BufferedIo) -> Result<Packet> {
        loop {
            let pos = io.tell()?;

            // Check if we've left the current cluster.
            if self.in_cluster && self.past_cluster_end(pos) {
                self.in_cluster = false;
            }

            // Check if we've left the segment entirely.
            if self.past_segment_end(pos) {
                return Err(Error::Eof);
            }

            // Read the next EBML element.
            let elem_id = match read_element_id(io) {
                Ok(id) => id,
                Err(Error::Eof) => return Err(Error::Eof),
                Err(e) => return Err(e),
            };
            let elem_size = read_vint_size(io)?;

            match elem_id {
                CLUSTER => {
                    // New cluster — enter it and continue to read children.
                    self.enter_cluster(io, elem_size)?;
                    trace!("entered new cluster");
                    continue;
                }
                CLUSTER_TIMECODE => {
                    // Cluster timecode — update state and continue.
                    self.cluster_timecode = read_uint(io, elem_size)? as i64;
                    trace!(cluster_timecode = self.cluster_timecode, "cluster timecode");
                    continue;
                }
                SIMPLE_BLOCK => {
                    if elem_size == SIZE_UNKNOWN || elem_size < 4 {
                        return Err(Error::InvalidData);
                    }

                    // Read the entire SimpleBlock payload.
                    let expected_len = elem_size as usize;
                    let data = io.read_up_to(expected_len)?;
                    if data.len() != expected_len {
                        return Err(Error::Eof);
                    }
                    if data.len() < 4 {
                        return Err(Error::InvalidData);
                    }

                    if let Some(pkt) = self.emit_block(&data, pos, None, 0)? {
                        return Ok(pkt);
                    }
                    continue;
                }
                BLOCK_GROUP => {
                    // A BlockGroup wraps a Block with optional BlockDuration
                    // and DiscardPadding. The last audio block of gapless
                    // streams is commonly a BlockGroup, so skipping it drops
                    // a whole packet.
                    if elem_size == SIZE_UNKNOWN {
                        return Err(Error::InvalidData);
                    }
                    let group_end = io.tell()? + elem_size;
                    let mut block: Option<Vec<u8>> = None;
                    let mut block_duration: Option<u64> = None;
                    let mut discard_padding_ns: i64 = 0;
                    while io.tell()? < group_end {
                        let child_id = read_element_id(io)?;
                        let child_size = read_vint_size(io)?;
                        match child_id {
                            BLOCK => {
                                if child_size == SIZE_UNKNOWN || child_size < 4 {
                                    return Err(Error::InvalidData);
                                }
                                let expected = child_size as usize;
                                let data = io.read_up_to(expected)?;
                                if data.len() != expected {
                                    return Err(Error::Eof);
                                }
                                block = Some(data);
                            }
                            BLOCK_DURATION => {
                                block_duration = Some(read_uint(io, child_size)?);
                            }
                            DISCARD_PADDING => {
                                if child_size == 0 || child_size > 8 {
                                    return Err(Error::InvalidData);
                                }
                                let n = child_size as usize;
                                let mut buf = [0u8; 8];
                                io.read_exact(&mut buf[..n])?;
                                let mut value = 0i64;
                                for &b in &buf[..n] {
                                    value = (value << 8) | i64::from(b);
                                }
                                let shift = 64 - 8 * n as u32;
                                discard_padding_ns = (value << shift) >> shift;
                            }
                            _ => skip_element(io, child_size)?,
                        }
                    }
                    if let Some(block) = block
                        && let Some(pkt) =
                            self.emit_block(&block, pos, block_duration, discard_padding_ns)?
                    {
                        return Ok(pkt);
                    }
                    continue;
                }
                // EBML global elements — silently skip.
                EBML_VOID | EBML_CRC32 => {
                    if elem_size == SIZE_UNKNOWN {
                        return Err(Error::InvalidData);
                    }
                    skip_element(io, elem_size)?;
                    continue;
                }
                // Skip known segment-level elements that may appear between clusters.
                SEEK_HEAD | CUES | CHAPTERS | TAGS | ATTACHMENTS | INFO | TRACKS => {
                    if elem_size == SIZE_UNKNOWN {
                        return Err(Error::InvalidData);
                    }
                    trace!(
                        id = elem_id,
                        size = elem_size,
                        "skipping segment-level element"
                    );
                    skip_element(io, elem_size)?;
                    continue;
                }
                _ => {
                    // Unknown element — skip if size is known.
                    if elem_size == SIZE_UNKNOWN {
                        // Unknown size for an unknown element inside a cluster:
                        // we cannot safely skip. Treat as end of cluster.
                        if self.in_cluster {
                            self.in_cluster = false;
                            continue;
                        }
                        return Err(Error::InvalidData);
                    }
                    trace!(id = elem_id, size = elem_size, "skipping unknown element");
                    skip_element(io, elem_size)?;
                    continue;
                }
            }
        }
    }

    fn seek(
        &mut self,
        _io: &mut BufferedIo,
        _stream_index: usize,
        _timestamp: i64,
        _flags: SeekFlags,
    ) -> Result<()> {
        Err(Error::PatchwelcomeNotImplemented)
    }
}

// ---------------------------------------------------------------------------
// GCD helper
// ---------------------------------------------------------------------------

fn gcd(mut a: i64, mut b: i64) -> i64 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a
}

// ---------------------------------------------------------------------------
// DemuxerFactory
// ---------------------------------------------------------------------------

struct WebmDemuxerFactory;

impl DemuxerFactory for WebmDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "webm",
            long_name: "WebM (Matroska subset)",
            extensions: "webm,mkv",
            mime_types: "video/webm,video/x-matroska",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        // EBML files start with the EBML Header element ID: 0x1A 0x45 0xDF 0xA3.
        // We also look for "webm" or "matroska" DocType strings in the probe
        // buffer to distinguish from other EBML-based formats.
        if data.buf.len() < 4 || data.buf[0..4] != [0x1A, 0x45, 0xDF, 0xA3] {
            return 0;
        }
        // Search for DocType string in the probe buffer. The DocType element
        // (0x4282) is followed by a VINT size and then the string payload.
        // A quick heuristic: look for "webm" or "matroska" as a substring.
        let buf = data.buf;
        for window in buf.windows(4) {
            if window == b"webm" {
                return PROBE_SCORE_MAX;
            }
        }
        for window in buf.windows(8) {
            if window == b"matroska" {
                return PROBE_SCORE_MAX;
            }
        }
        // DocType may be beyond the probe window. Still outrank the Symphonia
        // Matroska demuxer; parse_ebml_header validates DocType properly.
        PROBE_SCORE_MAX - 5
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(WebmDemuxer::new()))
    }
}

inventory::submit!(&WebmDemuxerFactory as &dyn DemuxerFactory);

#[cfg(test)]
mod tests {
    use std::io::{Cursor, Read, Seek, SeekFrom, Write};

    use oxmpeg_format::io::IoContext;

    use super::*;

    /// In-memory IoContext over a byte buffer, for header-parsing tests.
    struct CursorIo(Cursor<Vec<u8>>);

    impl IoContext for CursorIo {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            Ok(self.0.read(buf)?)
        }

        fn write(&mut self, buf: &[u8]) -> Result<usize> {
            Ok(self.0.write(buf)?)
        }

        fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
            Ok(self.0.seek(pos)?)
        }

        fn tell(&mut self) -> Result<u64> {
            Ok(self.0.stream_position()?)
        }

        fn size(&mut self) -> Result<u64> {
            Ok(self.0.get_ref().len() as u64)
        }

        fn is_seekable(&self) -> bool {
            true
        }
    }

    /// EBML VINT size encoding using the smallest width that fits.
    fn vint_size(size: u64) -> Vec<u8> {
        for n in 1..=8u32 {
            let data_bits = 7 * n;
            if size < (1u64 << data_bits) - 1 {
                let encoded = (1u64 << data_bits) | size;
                return encoded.to_be_bytes()[(8 - n as usize)..].to_vec();
            }
        }
        unreachable!("size fits in an 8-byte VINT")
    }

    fn element(id: &[u8], payload: &[u8]) -> Vec<u8> {
        let mut out = id.to_vec();
        out.extend_from_slice(&vint_size(payload.len() as u64));
        out.extend_from_slice(payload);
        out
    }

    fn uint_element(id: &[u8], value: u64) -> Vec<u8> {
        let bytes = value.to_be_bytes();
        let first = bytes.iter().position(|b| *b != 0).unwrap_or(7);
        element(id, &bytes[first..])
    }

    fn video_entry(
        number: u64,
        codec: &str,
        codec_private: &[u8],
        width: u32,
        height: u32,
    ) -> Vec<u8> {
        let mut entry = Vec::new();
        entry.extend_from_slice(&uint_element(&[0xD7], number));
        entry.extend_from_slice(&uint_element(&[0x83], 1));
        entry.extend_from_slice(&element(&[0x86], codec.as_bytes()));
        if !codec_private.is_empty() {
            entry.extend_from_slice(&element(&[0x63, 0xA2], codec_private));
        }
        let mut video = Vec::new();
        video.extend_from_slice(&uint_element(&[0xB0], u64::from(width)));
        video.extend_from_slice(&uint_element(&[0xBA], u64::from(height)));
        entry.extend_from_slice(&element(&[0xE0], &video));
        element(&[0xAE], &entry)
    }

    fn audio_entry(
        number: u64,
        codec: &str,
        codec_private: &[u8],
        sample_rate: f64,
        channels: u64,
        bit_depth: u64,
    ) -> Vec<u8> {
        let mut entry = Vec::new();
        entry.extend_from_slice(&uint_element(&[0xD7], number));
        entry.extend_from_slice(&uint_element(&[0x83], 2));
        entry.extend_from_slice(&element(&[0x86], codec.as_bytes()));
        if !codec_private.is_empty() {
            entry.extend_from_slice(&element(&[0x63, 0xA2], codec_private));
        }
        let mut audio = Vec::new();
        audio.extend_from_slice(&element(&[0xB5], &sample_rate.to_be_bytes()));
        audio.extend_from_slice(&uint_element(&[0x9F], channels));
        if bit_depth > 0 {
            audio.extend_from_slice(&uint_element(&[0x62, 0x64], bit_depth));
        }
        entry.extend_from_slice(&element(&[0xE1], &audio));
        element(&[0xAE], &entry)
    }

    fn subtitle_entry(number: u64, codec: &str) -> Vec<u8> {
        let mut entry = Vec::new();
        entry.extend_from_slice(&uint_element(&[0xD7], number));
        entry.extend_from_slice(&uint_element(&[0x83], 0x11));
        entry.extend_from_slice(&element(&[0x86], codec.as_bytes()));
        element(&[0xAE], &entry)
    }

    fn matroska_file(entries: &[Vec<u8>]) -> Vec<u8> {
        let mut tracks = Vec::new();
        for entry in entries {
            tracks.extend_from_slice(entry);
        }
        let mut out = element(
            &[0x1A, 0x45, 0xDF, 0xA3],
            &element(&[0x42, 0x82], b"matroska"),
        );
        // Segment with unknown size (0xFF VINT), as live muxers write.
        out.extend_from_slice(&[0x18, 0x53, 0x80, 0x67, 0xFF]);
        out.extend_from_slice(&element(&[0x16, 0x54, 0xAE, 0x6B], &tracks));
        out
    }

    fn read_header(bytes: Vec<u8>) -> DemuxerHeader {
        let mut demuxer = WebmDemuxer::new();
        let mut io = BufferedIo::new(Box::new(CursorIo(Cursor::new(bytes))));
        demuxer.read_header(&mut io).expect("parse header")
    }

    #[test]
    fn matroska_codec_table_covers_ffmpeg_mkv_tags() {
        let cases = [
            ("V_MPEG4/ISO/AVC", CodecId::H264),
            ("V_MPEGH/ISO/HEVC", CodecId::Hevc),
            ("V_MPEG4/ISO/ASP", CodecId::Mpeg4),
            ("V_MPEG4/ISO/AP", CodecId::Mpeg4),
            ("V_MPEG4/ISO/SP", CodecId::Mpeg4),
            ("V_MPEG1", CodecId::Mpeg1video),
            ("V_MPEG2", CodecId::Mpeg2video),
            ("V_MJPEG", CodecId::Mjpeg),
            ("V_FFV1", CodecId::Ffv1),
            ("V_PRORES", CodecId::Prores),
            ("V_THEORA", CodecId::Theora),
            ("V_UNCOMPRESSED", CodecId::Rawvideo),
            ("V_REAL/RV10", CodecId::Rv10),
            ("V_REAL/RV20", CodecId::Rv20),
            ("V_VP8", CodecId::Vp8),
            ("V_VP9", CodecId::Vp9),
            ("V_AV1", CodecId::Av1),
            ("A_OPUS", CodecId::Opus),
            ("A_OPUS/EXPERIMENTAL", CodecId::Opus),
            ("A_AAC", CodecId::Aac),
            ("A_VORBIS", CodecId::Vorbis),
            ("A_AC3", CodecId::Ac3),
            ("A_EAC3", CodecId::Eac3),
            ("A_FLAC", CodecId::Flac),
            ("A_MPEG/L1", CodecId::Mp1),
            ("A_MPEG/L2", CodecId::Mp2),
            ("A_MPEG/L3", CodecId::Mp3),
            ("A_ALAC", CodecId::Alac),
            ("A_WAVPACK4", CodecId::WavPack),
            ("A_PCM/INT/BIG", CodecId::PcmS16be),
            ("A_PCM/INT/LIT", CodecId::PcmS16le),
            ("A_PCM/FLOAT/IEEE", CodecId::PcmF32le),
            ("S_TEXT/UTF8", CodecId::SubSrt),
            ("S_TEXT/ASS", CodecId::SubSsa),
            ("S_HDMV/PGS", CodecId::SubPgs),
            // No CodecId variant exists for these FFmpeg entries yet,
            // so the tracks stay skipped (documented in the mapping).
            ("A_DTS", CodecId::None),
            ("A_TRUEHD", CodecId::None),
            ("V_MPEG4/MS/V3", CodecId::None),
            ("V_MPEGI/ISO/VVC", CodecId::None),
        ];
        for (codec_string, expected) in cases {
            assert_eq!(
                codec_id_from_matroska(codec_string),
                expected,
                "codec string {codec_string}"
            );
        }
    }

    #[test]
    fn pcm_bitdepth_refinement_matches_ffmpeg() {
        assert_eq!(refine_pcm_by_bitdepth(CodecId::PcmS16le, 8), CodecId::PcmU8);
        assert_eq!(refine_pcm_by_bitdepth(CodecId::PcmS16be, 8), CodecId::PcmU8);
        assert_eq!(
            refine_pcm_by_bitdepth(CodecId::PcmS16le, 24),
            CodecId::PcmS24le
        );
        assert_eq!(
            refine_pcm_by_bitdepth(CodecId::PcmS16be, 32),
            CodecId::PcmS32be
        );
        assert_eq!(
            refine_pcm_by_bitdepth(CodecId::PcmF32le, 64),
            CodecId::PcmF64le
        );
        // Unknown or already-exact depths, and non-PCM codecs, are kept.
        assert_eq!(
            refine_pcm_by_bitdepth(CodecId::PcmS16le, 16),
            CodecId::PcmS16le
        );
        assert_eq!(
            refine_pcm_by_bitdepth(CodecId::PcmS16le, 0),
            CodecId::PcmS16le
        );
        assert_eq!(refine_pcm_by_bitdepth(CodecId::H264, 24), CodecId::H264);
    }

    #[test]
    fn h264_aac_subtitle_tracks_are_exposed() {
        // avcC-shaped CodecPrivate; the demuxer stores it verbatim as
        // extradata and the H.264 decoder parses it (as for MP4 files).
        let avcc = [
            1, 0x64, 0, 0x2a, 0xFF, 0xE1, 0, 4, 0x67, 0x42, 0, 0x1E, 1, 0, 2, 0x68, 0xCE, 0x38,
            0x80,
        ];
        let header = read_header(matroska_file(&[
            video_entry(1, "V_MPEG4/ISO/AVC", &avcc, 1920, 1080),
            audio_entry(2, "A_AAC", &[0x12, 0x10], 48_000.0, 2, 0),
            subtitle_entry(3, "S_TEXT/UTF8"),
            subtitle_entry(4, "S_TEXT/UTF8"),
        ]));
        assert_eq!(header.streams.len(), 4);
        let video = &header.streams[0].codec_params;
        assert_eq!(video.codec_id, CodecId::H264);
        assert_eq!(video.media_type, MediaType::Video);
        assert_eq!((video.width, video.height), (1920, 1080));
        assert_eq!(video.extradata, avcc.to_vec());
        let audio = &header.streams[1].codec_params;
        assert_eq!(audio.codec_id, CodecId::Aac);
        assert_eq!(audio.sample_rate, 48_000);
        assert_eq!(audio.channel_layout.nb_channels, 2);
        assert_eq!(header.streams[2].codec_params.codec_id, CodecId::SubSrt);
        assert_eq!(header.streams[3].codec_params.codec_id, CodecId::SubSrt);
    }

    #[test]
    fn hevc_track_is_exposed_with_hvcc_extradata() {
        // hvcC-shaped CodecPrivate (at least 23 bytes); stored verbatim.
        let hvcc = [
            1, 0x60, 0, 0, 0x90, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 3, 1, 0xA0, 0, 2,
            0x40, 0x01,
        ];
        let header = read_header(matroska_file(&[video_entry(
            1,
            "V_MPEGH/ISO/HEVC",
            &hvcc,
            1280,
            720,
        )]));
        assert_eq!(header.streams.len(), 1);
        let video = &header.streams[0].codec_params;
        assert_eq!(video.codec_id, CodecId::Hevc);
        assert_eq!((video.width, video.height), (1280, 720));
        assert_eq!(video.extradata, hvcc.to_vec());
    }

    #[test]
    fn pcm_track_bitdepth_selects_codec() {
        let header = read_header(matroska_file(&[audio_entry(
            1,
            "A_PCM/INT/LIT",
            &[],
            44_100.0,
            2,
            24,
        )]));
        assert_eq!(header.streams.len(), 1);
        assert_eq!(header.streams[0].codec_params.codec_id, CodecId::PcmS24le);
        assert_eq!(header.streams[0].codec_params.sample_rate, 44_100);
        assert_eq!(header.streams[0].codec_params.channel_layout.nb_channels, 2);
    }

    #[test]
    fn discard_padding_nanoseconds_round_to_samples() {
        // 570 samples at 48 kHz is exactly 11.875 ms.
        assert_eq!(ns_to_samples(11_875_000, 48_000), 570);
        // Round to nearest sample.
        assert_eq!(ns_to_samples(10_000, 48_000), 0);
        assert_eq!(ns_to_samples(10_417, 48_000), 1);
        // Negative padding trims the start.
        assert_eq!(ns_to_samples(-11_875_000, 48_000), -570);
        assert_eq!(ns_to_samples(0, 48_000), 0);
    }
}
