#![forbid(unsafe_code)]
// WebM/Matroska container demuxer for oxmpeg.
//
// WebM is a subset of the Matroska container format. Video, audio and
// subtitle tracks (SubRip, ASS/SSA, WebVTT, VobSub, DVB) are exposed as
// streams; other track kinds are skipped. Matroska attachments (fonts,
// cover art) become attachment streams whose file bytes live in
// CodecPrivate/extradata.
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
use oxmpeg_core::disposition::Disposition;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::{Packet, PacketFlags, PacketSideData, PacketSideDataType};
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_core::timestamp::NOPTS_VALUE;
use std::collections::VecDeque;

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
const TITLE: u32 = 0x7BA9;

// Tracks
const TRACKS: u32 = 0x1654_AE6B;
const TRACK_ENTRY: u32 = 0xAE;
const TRACK_NUMBER: u32 = 0xD7;
const TRACK_UID: u32 = 0x73C5;
const TRACK_TYPE: u32 = 0x83;
const TRACK_NAME: u32 = 0x536E;
const TRACK_LANGUAGE: u32 = 0x22B59C;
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
const REFERENCE_BLOCK: u32 = 0xFB;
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
const CHAP_LANGUAGE_IETF: u32 = 0x437D;
const CHAP_COUNTRY: u32 = 0x437E;
const CHAPTER_FLAG_HIDDEN: u32 = 0x98;
const CHAPTER_FLAG_ENABLED: u32 = 0x4598;

// Tags (matroska.h MATROSKA_ID_*)
const TAGS: u32 = 0x1254_C367;
const TAG: u32 = 0x7373;
const SIMPLE_TAG: u32 = 0x67C8;
const TAG_NAME: u32 = 0x45A3;
const TAG_STRING: u32 = 0x4487;
const TAG_LANGUAGE: u32 = 0x447A;
const TAG_DEFAULT: u32 = 0x4484;
const TAG_DEFAULT_BUG: u32 = 0x44B4;
const TARGETS: u32 = 0x63C0;
const TARGET_TYPE: u32 = 0x63CA;
const TARGET_TYPE_VALUE: u32 = 0x68CA;
const TAG_TRACK_UID: u32 = 0x63C5;
const TAG_CHAPTER_UID: u32 = 0x63C4;
const TAG_ATTACHMENT_UID: u32 = 0x63C6;

// Other top-level elements to skip
const CUES: u32 = 0x1C53_BB6B;

// Attachments (fonts, cover art): matroska.h MATROSKA_ID_*
const ATTACHMENTS: u32 = 0x1941_A469;
const ATTACHED_FILE: u32 = 0x61A7;
const FILE_DESCRIPTION: u32 = 0x467E;
const FILE_NAME: u32 = 0x466E;
const FILE_MIME_TYPE: u32 = 0x4660;
const FILE_DATA: u32 = 0x465C;

/// Upper bound for one attachment's file data. Fonts and cover art are a few
/// hundred kilobytes; the cap keeps a corrupt FileData size from allocating
/// the declared length up front.
const MAX_ATTACHMENT_SIZE: u64 = 64 * 1024 * 1024;

// Cues (the seek index written by most muxers)
const CUE_POINT: u32 = 0xBB;
const CUE_TIME: u32 = 0xB3;
const CUE_TRACK_POSITIONS: u32 = 0xB7;
const CUE_TRACK: u32 = 0xF7;
const CUE_CLUSTER_POSITION: u32 = 0xF1;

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

/// Read an EBML VINT with the marker bit stripped (used for track numbers
/// in SimpleBlock and for lace sizes).
fn read_ebml_num(data: &[u8]) -> Result<(u64, usize)> {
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

/// Maximum laces in one block: the lace count is stored as one byte holding
/// `laces - 1`.
const MAX_LACES: usize = 256;

/// Split a block body into lace (frame) slices.
///
/// `data` starts at the lace count byte for laced blocks (i.e. after the
/// track number, timecode delta and flags byte), or at the frame itself for
/// unlaced ones. `lacing` is the two-bit lacing type from the flags byte:
/// 0 none, 1 Xiph, 2 fixed-size, 3 EBML. Mirrors FFmpeg's
/// `matroska_parse_laces()`.
fn split_laces(data: &[u8], lacing: u8) -> Result<Vec<&[u8]>> {
    if lacing == 0 {
        return Ok(vec![data]);
    }

    let Some((&count, mut rest)) = data.split_first() else {
        return Err(Error::InvalidData);
    };
    let laces = count as usize + 1;
    let mut sizes = [0usize; MAX_LACES];

    match lacing {
        1 => {
            // Xiph lacing: each of the first laces-1 sizes is a run of 255
            // bytes terminated by a byte below 255; the last lace takes the
            // remainder.
            let mut total = 0usize;
            for size in &mut sizes[..laces - 1] {
                loop {
                    // The size bytes themselves count against the remaining
                    // payload, matching FFmpeg's `size <= total` guard.
                    if rest.len() <= total {
                        return Err(Error::InvalidData);
                    }
                    let (&byte, tail) = rest.split_first().ok_or(Error::InvalidData)?;
                    rest = tail;
                    total += byte as usize;
                    *size += byte as usize;
                    if byte != 0xff {
                        break;
                    }
                }
            }
            if rest.len() < total {
                return Err(Error::InvalidData);
            }
            sizes[laces - 1] = rest.len() - total;
        }
        2 => {
            // Fixed-size lacing: every lace has the same size.
            if rest.len() % laces != 0 {
                return Err(Error::InvalidData);
            }
            sizes[..laces].fill(rest.len() / laces);
        }
        3 => {
            // EBML lacing: the first size is an unsigned VINT, the next ones
            // are signed VINT deltas from the previous size, and the last
            // lace takes the remainder.
            let (first, len) = read_ebml_num(rest)?;
            rest = &rest[len..];
            if first > i32::MAX as u64 {
                return Err(Error::InvalidData);
            }
            sizes[0] = first as usize;
            let mut total = first;
            for n in 1..laces - 1 {
                let (raw, len) = read_ebml_num(rest)?;
                rest = &rest[len..];
                // Signed VINT: the value is biased by half its range.
                let delta = raw as i64 - ((1i64 << (7 * len - 1)) - 1);
                let next = sizes[n - 1] as i64 + delta;
                // A negative or oversized size can never fit the block;
                // FFmpeg rejects it through the final `size < total` check.
                if !(0..=i64::from(i32::MAX)).contains(&next) {
                    return Err(Error::InvalidData);
                }
                sizes[n] = next as usize;
                total += sizes[n] as u64;
            }
            if (rest.len() as u64) < total {
                return Err(Error::InvalidData);
            }
            sizes[laces - 1] = rest.len() - total as usize;
        }
        _ => return Err(Error::InvalidData),
    }

    let mut frames = Vec::with_capacity(laces);
    for &size in &sizes[..laces] {
        if rest.len() < size {
            return Err(Error::InvalidData);
        }
        let (frame, tail) = rest.split_at(size);
        frames.push(frame);
        rest = tail;
    }
    Ok(frames)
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

/// Map an attachment mime type to a cover-art codec, mirroring FFmpeg's
/// `mkv_image_mime_tags[]` (matroskadec.c). Prefix match, like `av_strstart`.
fn image_codec_from_mime(mime: &str) -> Option<CodecId> {
    if mime.starts_with("image/gif") {
        Some(CodecId::Gif)
    } else if mime.starts_with("image/jpeg") {
        Some(CodecId::Mjpeg)
    } else if mime.starts_with("image/png") {
        Some(CodecId::Png)
    } else {
        None
    }
}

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
    /// Track UID, the target of per-track Tags.
    uid: u64,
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
    /// Track metadata from TrackEntry (title, language) and Tags.
    metadata: Metadata,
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
    /// ChapLanguage (legacy Matroska language string, e.g. "eng").
    language: Option<String>,
    /// ChapLanguageIETF (BCP 47), preferred over legacy language when present.
    language_ietf: Option<String>,
}

impl MatroskaChapter {
    fn new() -> Self {
        Self {
            start: NOPTS_VALUE,
            end: NOPTS_VALUE,
            uid: 0,
            title: None,
            language: None,
            language_ietf: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Tag info parsed from the Tags element
// ---------------------------------------------------------------------------

/// One `SimpleTag` entry, mirroring FFmpeg's `MatroskaTag`.
#[derive(Debug, Clone)]
struct MatroskaTag {
    /// TagName (None when the element is absent).
    name: Option<String>,
    /// TagString (None when the element is absent).
    string: Option<String>,
    /// TagLanguage; Matroska's default is "und".
    lang: String,
    /// TagDefault (or the historical TagDefaultBogus ID).
    default: bool,
    /// Nested SimpleTag children.
    sub: Vec<MatroskaTag>,
}

impl MatroskaTag {
    fn new() -> Self {
        Self {
            name: None,
            string: None,
            lang: "und".to_string(),
            default: false,
            sub: Vec::new(),
        }
    }
}

/// The `Targets` element of a Tag, mirroring FFmpeg's `MatroskaTagTarget`.
#[derive(Debug, Clone)]
struct MatroskaTagTarget {
    /// TargetType string, used as the metadata key prefix.
    target_type: Option<String>,
    /// TargetTypeValue (parsed but not used for metadata, as in FFmpeg).
    type_value: u64,
    /// TagTrackUID: apply the tags to this track's stream metadata.
    track_uid: u64,
    /// TagChapterUID: apply the tags to this chapter's metadata.
    chapter_uid: u64,
    /// TagAttachmentUID: apply the tags to this attachment's metadata.
    attachment_uid: u64,
}

impl MatroskaTagTarget {
    fn new() -> Self {
        Self {
            target_type: None,
            // FFmpeg's matroska_tagtargets syntax defaults this to 50.
            type_value: 50,
            track_uid: 0,
            chapter_uid: 0,
            attachment_uid: 0,
        }
    }
}

/// One `Tag` element, mirroring FFmpeg's `MatroskaTags`.
#[derive(Debug, Clone)]
struct MatroskaTags {
    target: MatroskaTagTarget,
    tag: Vec<MatroskaTag>,
}

impl MatroskaTags {
    fn new() -> Self {
        Self {
            target: MatroskaTagTarget::new(),
            tag: Vec::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// Attachment info parsed from the Attachments element
// ---------------------------------------------------------------------------

/// One `AttachedFile`, mirroring FFmpeg's `MatroskaAttachment`
/// (libavformat/matroskadec.h). Image mime types become attached-picture
/// streams; other files become attachment streams: the file bytes go to
/// CodecPrivate/extradata and the name, mime type and description become
/// stream metadata.
#[derive(Debug, Clone, Default)]
struct MatroskaAttachment {
    /// FileName: original name, exposed as stream metadata.
    filename: String,
    /// FileMimeType: decides whether the file becomes a cover-art stream,
    /// and is exposed as stream metadata.
    mime: String,
    /// FileDescription: exposed as the stream title.
    description: String,
    /// FileData: the raw attached bytes.
    data: Vec<u8>,
}

// ---------------------------------------------------------------------------
// WebM demuxer state
// ---------------------------------------------------------------------------

/// WebM/Matroska (EBML) container demuxer.
pub struct WebmDemuxer {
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
    /// Absolute byte position of the segment data (after the Segment
    /// element header). SeekHead and Cues positions are relative to it.
    segment_data_start: u64,
    /// Time base shared by every output stream (set by read_header); seek
    /// timestamps arrive in these units.
    stream_time_base: Rational,
    /// (element ID, position relative to segment data start) pairs from the
    /// SeekHead, used to find Chapters and Tags written after the clusters.
    seek_entries: Vec<(u32, u64)>,
    /// Chapters parsed from the Chapters element.
    chapters: Vec<Chapter>,
    /// Container metadata from Info (Title) and global Tags.
    metadata: Metadata,
    /// Whether the Tags element was already parsed, so the SeekHead
    /// fallback does not parse it twice.
    tags_seen: bool,
    /// Tag groups parsed from the Tags element.
    tags: Vec<MatroskaTags>,
    /// Attachments parsed from the Attachments element.
    attachments: Vec<MatroskaAttachment>,
    /// Attached-picture packets (cover art) queued by `read_header`, in
    /// stream order. FFmpeg keeps them in each stream's `attached_pic` and
    /// delivers them before the first regular packet.
    attachment_packets: VecDeque<Packet>,
    /// Cluster seek index, built lazily on the first seek: (timestamp in
    /// timecode units, absolute byte position of the Cluster element),
    /// sorted by timestamp. Comes from the Cues element when present,
    /// otherwise from scanning the Cluster elements.
    cluster_index: Vec<ClusterIndexEntry>,
    /// Whether `cluster_index` has been built.
    index_built: bool,
    /// After a seek: drop every packet with pts below this timestamp (in
    /// timecode units) until the next seek. Set by `seek`, cleared by
    /// `read_header`.
    skip_before: Option<i64>,
    /// Packets held back after a seek until the alignment keyframe (see
    /// `seek_keyframe_stream`) has been seen, then flushed in file order.
    pending_packets: VecDeque<Packet>,
    /// Packets from a laced block that are ready to be returned, in block
    /// order. One block yields several packets but `read_packet` returns
    /// one at a time, so the rest wait here.
    ready_packets: VecDeque<Packet>,
    /// While aligning after a seek: the stream index of the reference
    /// video track. Non-keyframe packets of this stream at/after the seek
    /// target are dropped and packets of other streams are held in
    /// `pending_packets` until the first keyframe at/after the target
    /// arrives; delivery then starts at that keyframe for every stream, so
    /// the decoder starts from a complete GOP and audio stays aligned
    /// with video. Cleared when the keyframe is delivered, at EOF, or when
    /// the hold buffer grows past `MAX_HELD_SEEK_PACKETS`.
    seek_keyframe_stream: Option<usize>,
}

/// Cap on packets held while aligning to the first post-seek keyframe;
/// past it the alignment is abandoned and held packets are delivered.
const MAX_HELD_SEEK_PACKETS: usize = 1024;

/// One cluster-index entry: a timestamp in timecode units and the absolute
/// byte position of its Cluster element.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ClusterIndexEntry {
    timestamp: i64,
    pos: u64,
}

impl Default for WebmDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

/// Split a D_WEBVTT block payload into its text and the optional cue
/// identifier and settings, mirroring FFmpeg's `matroska_parse_webvtt()`
/// (libavformat/matroskadec.c).
///
/// WebM stores a WebVTT cue as `<id>\n<settings>\n<text>`, where the
/// identifier and settings lines may be empty (`webm_reformat_vtt()` in
/// matroskaenc.c writes exactly that). CRLF line endings are accepted and
/// trailing CR/LF bytes are trimmed from the text.
///
/// Returns `(text, id, settings)` with empty slices for absent fields, or
/// `None` when the payload does not contain two line breaks.
fn split_webvtt_block(data: &[u8]) -> Option<(&[u8], &[u8], &[u8])> {
    let mut p = 0;

    let id_start = p;
    while p < data.len() && data[p] != b'\r' && data[p] != b'\n' {
        p += 1;
    }
    if p >= data.len() {
        return None;
    }
    let id = &data[id_start..p];
    if data[p] == b'\r' {
        p += 1;
    }
    if p >= data.len() || data[p] != b'\n' {
        return None;
    }
    p += 1;

    let settings_start = p;
    while p < data.len() && data[p] != b'\r' && data[p] != b'\n' {
        p += 1;
    }
    if p >= data.len() {
        return None;
    }
    let settings = &data[settings_start..p];
    if data[p] == b'\r' {
        p += 1;
    }
    if p >= data.len() || data[p] != b'\n' {
        return None;
    }
    p += 1;

    let mut text_len = data.len() - p;
    while text_len > 0 {
        let len = text_len - 1;
        let c = data[p + len];
        if c != b'\r' && c != b'\n' {
            break;
        }
        text_len = len;
    }
    let text = &data[p..p + text_len];
    Some((text, id, settings))
}

impl WebmDemuxer {
    /// Create an empty demuxer; call `read_header` before reading packets.
    pub fn new() -> Self {
        Self {
            tracks: Vec::new(),
            timecode_scale_ns: 1_000_000,
            cluster_timecode: 0,
            in_cluster: false,
            cluster_end: None,
            segment_end: None,
            segment_data_start: 0,
            stream_time_base: Rational::new(1, 1000),
            seek_entries: Vec::new(),
            chapters: Vec::new(),
            metadata: Metadata::new(),
            tags_seen: false,
            tags: Vec::new(),
            attachments: Vec::new(),
            attachment_packets: VecDeque::new(),
            cluster_index: Vec::new(),
            index_built: false,
            skip_before: None,
            pending_packets: VecDeque::new(),
            ready_packets: VecDeque::new(),
            seek_keyframe_stream: None,
        }
    }

    /// Build packets from a Matroska Block/SimpleBlock payload.
    ///
    /// Params: raw block `data` (track VINT, 16-bit timecode delta, flags
    /// byte, laces), byte `pos`, optional `block_duration` in timestamp
    /// units, `is_keyframe` (None for a SimpleBlock, whose keyframe bit is
    /// authoritative; Some for a BlockGroup, whose ReferenceBlock presence
    /// decides), and `discard_padding_ns` (positive trims the end, negative
    /// trims the start).
    /// Returns: one packet per lace for a wanted track (a single packet when
    /// the block is not laced), or an empty vector when the block belongs to
    /// a track that is not exposed.
    fn emit_block(
        &mut self,
        data: &[u8],
        pos: u64,
        block_duration: Option<u64>,
        is_keyframe: Option<bool>,
        discard_padding_ns: i64,
    ) -> Result<Vec<Packet>> {
        // Parse track number (VINT with size encoding).
        let (track_number, vint_len) = read_ebml_num(data)?;

        if data.len() < vint_len + 3 {
            return Err(Error::InvalidData);
        }

        // Timecode delta: signed 16-bit big-endian.
        let timecode_delta = i16::from_be_bytes([data[vint_len], data[vint_len + 1]]);

        // Flags byte: bit 7 keyframe, bits 2-1 lacing, bit 3 invisible, bit 0
        // discardable. FFmpeg's matroska_parse_block only reads the keyframe
        // bit, and only for SimpleBlocks: invisible and discardable blocks
        // keep their normal packet flags. For a BlockGroup the caller passes
        // the keyframe decision instead (ReferenceBlock presence).
        let flags_byte = data[vint_len + 2];
        let keyframe = is_keyframe.unwrap_or(flags_byte & 0x80 != 0);
        let lacing = (flags_byte >> 1) & 0x03;

        // Split the block body into laces; a plain block is one lace.
        let frames = split_laces(&data[vint_len + 3..], lacing)?;

        // Look up the track - skip tracks that are not exposed as streams.
        let Some(stream_index) = self.find_stream_index(track_number) else {
            trace!(track_number, "skipping block for unexposed track");
            return Ok(Vec::new());
        };

        // Every lace shares the block timestamp: Matroska timestamps the
        // block, not its individual frames.
        let pts = self.cluster_timecode + timecode_delta as i64;

        let laces = frames.len();

        // Block duration in timestamp units: an explicit BlockDuration is the
        // duration of the whole block, while DefaultDuration is per frame and
        // therefore counts once per lace (FFmpeg: `default_duration * laces`).
        // It is split across the laces below.
        let duration = if let Some(duration) = block_duration {
            // FFmpeg clamps BlockDuration to INT64_MAX before using it.
            duration.min(i64::MAX as u64) as i64
        } else if let Some(track) = self.tracks.iter().find(|t| t.number == track_number)
            && track.default_duration_ns > 0
            && self.timecode_scale_ns > 0
        {
            // Convert nanoseconds to timestamp units.
            (track.default_duration_ns / self.timecode_scale_ns) as i64 * laces as i64
        } else {
            0
        };
        let mut packets = Vec::with_capacity(laces);
        for (n, frame) in frames.iter().enumerate() {
            // Matroska AV1 stores sequence-header OBUs in CodecPrivate.
            // Prepend them to the first frame so rav1d can decode it.
            let frame_data: Vec<u8>;
            let frame: &[u8] = if n == 0
                && let Some(track) = self.tracks.iter_mut().find(|t| t.number == track_number)
                && track.codec_id == CodecId::Av1
                && !track.codec_private.is_empty()
                && !track.av1_config_sent
            {
                let mut with_config = if track.codec_private.first() == Some(&0x81) {
                    // AV1CodecConfigurationRecord: 4-byte header
                    // followed by concatenated config OBUs. A truncated record
                    // has no config OBUs to prepend.
                    track.codec_private.get(4..).unwrap_or_default().to_vec()
                } else {
                    track.codec_private.clone()
                };
                with_config.extend_from_slice(frame);
                track.av1_config_sent = true;
                frame_data = with_config;
                &frame_data
            } else {
                frame
            };

            let mut pkt = Packet::new();
            let mut pkt_data = frame;
            // D_WEBVTT blocks are `<id>\n<settings>\n<text>`; FFmpeg's
            // matroska_parse_webvtt() splits them back into packet side data
            // and a text-only payload (matroskadec.c).
            if let Some(track) = self.tracks.iter().find(|t| t.number == track_number)
                && track.codec_id == CodecId::SubWebvtt
            {
                let (text, id, settings) = split_webvtt_block(frame).ok_or(Error::InvalidData)?;
                if !id.is_empty() {
                    pkt.side_data.push(PacketSideData {
                        data_type: PacketSideDataType::WebvttIdentifier,
                        data: id.to_vec(),
                    });
                }
                if !settings.is_empty() {
                    pkt.side_data.push(PacketSideData {
                        data_type: PacketSideDataType::WebvttSettings,
                        data: settings.to_vec(),
                    });
                }
                pkt_data = text;
            }
            pkt.data = Buffer::from_slice(pkt_data);
            pkt.pts = pts;
            pkt.dts = pts;
            pkt.stream_index = stream_index;
            pkt.pos = pos as i64;

            if keyframe {
                pkt.flags = PacketFlags::KEY;
            }

            // Split the block duration evenly across the laces, using
            // FFmpeg's `d*(n+1)/laces - d*n/laces` so the parts sum exactly.
            let total = i128::from(duration);
            let laces_i = laces as i128;
            let n_i = n as i128;
            pkt.duration = ((total * (n_i + 1) / laces_i) - (total * n_i / laces_i)) as i64;

            // Matroska DiscardPadding is in nanoseconds and trims decoded
            // samples at the end (or the start when negative). FFmpeg maps it
            // to AV_PKT_DATA_SKIP_SAMPLES side data; we fill the convenience
            // trim fields and attach the same side data. FFmpeg attaches it
            // to every lace of the block, so do the same.
            if discard_padding_ns != 0
                && let Some(track) = self.tracks.iter().find(|t| t.number == track_number)
                && track.sample_rate > 0
            {
                let samples = ns_to_samples(discard_padding_ns, track.sample_rate);
                let mut side = [0u8; 10];
                if samples >= 0 {
                    pkt.trim_end = samples.min(i64::from(u32::MAX)) as u32;
                    side[4..8].copy_from_slice(&pkt.trim_end.to_le_bytes());
                } else {
                    pkt.trim_start = (-samples).min(i64::from(u32::MAX)) as u32;
                    side[0..4].copy_from_slice(&pkt.trim_start.to_le_bytes());
                }
                pkt.side_data.push(PacketSideData {
                    data_type: PacketSideDataType::SkipSamples,
                    data: side.to_vec(),
                });
            }

            trace!(
                stream_index,
                track_number,
                pts,
                keyframe,
                lace = n,
                laces,
                size = frame.len(),
                "block"
            );

            packets.push(pkt);
        }

        Ok(packets)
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

    /// Time base shared by every output stream: TimecodeScale is in
    /// nanoseconds per timestamp unit, so `time_base = scale / 1e9`,
    /// reduced. With the default 1_000_000 ns/unit this is 1/1000.
    fn stream_time_base(&self) -> Result<Rational> {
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
        Ok(Rational::new(reduced_num as i32, reduced_den as i32))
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
                TITLE => {
                    self.metadata.set("title", read_string(io, child_size)?);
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
        let mut track_uid: u64 = 0;
        let mut track_type: u8 = 0;
        let mut track_name: Option<String> = None;
        let mut track_language: Option<String> = None;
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
                TRACK_UID => {
                    track_uid = read_uint(io, child_size)?;
                }
                TRACK_TYPE => {
                    track_type = read_uint(io, child_size)? as u8;
                }
                TRACK_NAME => {
                    track_name = Some(read_string(io, child_size)?);
                }
                TRACK_LANGUAGE => {
                    track_language = Some(read_string(io, child_size)?);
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

        let mut metadata = Metadata::new();
        if let Some(name) = track_name {
            metadata.set("title", name);
        }
        if let Some(language) = track_language {
            metadata.set("language", language);
        }

        self.tracks.push(TrackInfo {
            number: track_number,
            uid: track_uid,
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
            metadata,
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

    /// Parse the Attachments master element and append each AttachedFile.
    /// Reference: matroska_read_header() -> matroska_parse_attachments().
    fn parse_attachments(&mut self, io: &mut BufferedIo, size: u64) -> Result<()> {
        if size == SIZE_UNKNOWN {
            return Err(Error::InvalidData);
        }
        let end = io.tell()? + size;

        while io.tell()? < end {
            let child_id = read_element_id(io)?;
            let child_size = read_vint_size(io)?;
            if child_id == ATTACHED_FILE {
                if child_size == SIZE_UNKNOWN {
                    return Err(Error::InvalidData);
                }
                self.parse_attached_file(io, child_size)?;
            } else {
                skip_element(io, child_size)?;
            }
        }

        Ok(())
    }

    /// Parse one AttachedFile into `self.attachments`.
    fn parse_attached_file(&mut self, io: &mut BufferedIo, size: u64) -> Result<()> {
        let end = io.tell()? + size;
        let mut attachment = MatroskaAttachment::default();

        while io.tell()? < end {
            let child_id = read_element_id(io)?;
            let child_size = read_vint_size(io)?;
            match child_id {
                FILE_NAME => attachment.filename = read_string(io, child_size)?,
                FILE_MIME_TYPE => attachment.mime = read_string(io, child_size)?,
                FILE_DESCRIPTION => attachment.description = read_string(io, child_size)?,
                FILE_DATA => {
                    if child_size == SIZE_UNKNOWN || child_size > MAX_ATTACHMENT_SIZE {
                        return Err(Error::InvalidData);
                    }
                    let expected = child_size as usize;
                    attachment.data = io.read_up_to(expected)?;
                    if attachment.data.len() != expected {
                        return Err(Error::Eof);
                    }
                }
                _ => skip_element(io, child_size)?,
            }
        }

        trace!(
            filename = %attachment.filename,
            mime = %attachment.mime,
            size = attachment.data.len(),
            "Matroska attachment"
        );
        self.attachments.push(attachment);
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

    /// Parse a ChapterDisplay element into the chapter title and language.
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
                CHAP_STRING => {
                    let title = read_string(io, child_size)?;
                    if !title.is_empty() {
                        chapter.title = Some(title);
                    }
                }
                CHAP_LANGUAGE => {
                    let language = read_string(io, child_size)?;
                    if !language.is_empty() {
                        chapter.language = Some(language);
                    }
                }
                CHAP_LANGUAGE_IETF => {
                    let language = read_string(io, child_size)?;
                    if !language.is_empty() {
                        chapter.language_ietf = Some(language);
                    }
                }
                CHAP_COUNTRY => skip_element(io, child_size)?,
                _ => skip_element(io, child_size)?,
            }
        }

        Ok(())
    }

    /// Parse the Tags master element and collect its Tag groups.
    fn parse_tags(&mut self, io: &mut BufferedIo, size: u64) -> Result<()> {
        if size == SIZE_UNKNOWN {
            return Err(Error::InvalidData);
        }
        let end = io.tell()? + size;

        while io.tell()? < end {
            let child_id = read_element_id(io)?;
            let child_size = read_vint_size(io)?;
            match child_id {
                TAG => {
                    let tag = self.parse_tag(io, child_size)?;
                    self.tags.push(tag);
                }
                _ => skip_element(io, child_size)?,
            }
        }
        self.tags_seen = true;

        Ok(())
    }

    /// Parse one Tag element: its Targets and its SimpleTag list.
    fn parse_tag(&mut self, io: &mut BufferedIo, size: u64) -> Result<MatroskaTags> {
        if size == SIZE_UNKNOWN {
            return Err(Error::InvalidData);
        }
        let end = io.tell()? + size;
        let mut tags = MatroskaTags::new();

        while io.tell()? < end {
            let child_id = read_element_id(io)?;
            let child_size = read_vint_size(io)?;
            match child_id {
                SIMPLE_TAG => tags.tag.push(self.parse_simple_tag(io, child_size)?),
                TARGETS => self.parse_tag_targets(io, child_size, &mut tags.target)?,
                _ => skip_element(io, child_size)?,
            }
        }

        Ok(tags)
    }

    /// Parse the Targets element of a Tag.
    fn parse_tag_targets(
        &mut self,
        io: &mut BufferedIo,
        size: u64,
        target: &mut MatroskaTagTarget,
    ) -> Result<()> {
        if size == SIZE_UNKNOWN {
            return Err(Error::InvalidData);
        }
        let end = io.tell()? + size;

        while io.tell()? < end {
            let child_id = read_element_id(io)?;
            let child_size = read_vint_size(io)?;
            match child_id {
                TARGET_TYPE => target.target_type = Some(read_string(io, child_size)?),
                TARGET_TYPE_VALUE => target.type_value = read_uint(io, child_size)?,
                TAG_TRACK_UID => target.track_uid = read_uint(io, child_size)?,
                TAG_CHAPTER_UID => target.chapter_uid = read_uint(io, child_size)?,
                TAG_ATTACHMENT_UID => target.attachment_uid = read_uint(io, child_size)?,
                _ => skip_element(io, child_size)?,
            }
        }

        Ok(())
    }

    /// Parse one SimpleTag, including its nested SimpleTag children.
    fn parse_simple_tag(&mut self, io: &mut BufferedIo, size: u64) -> Result<MatroskaTag> {
        if size == SIZE_UNKNOWN {
            return Err(Error::InvalidData);
        }
        let end = io.tell()? + size;
        let mut tag = MatroskaTag::new();

        while io.tell()? < end {
            let child_id = read_element_id(io)?;
            let child_size = read_vint_size(io)?;
            match child_id {
                TAG_NAME => tag.name = Some(read_string(io, child_size)?),
                TAG_STRING => tag.string = Some(read_string(io, child_size)?),
                TAG_LANGUAGE => tag.lang = read_string(io, child_size)?,
                TAG_DEFAULT | TAG_DEFAULT_BUG => tag.default = read_uint(io, child_size)? != 0,
                SIMPLE_TAG => tag.sub.push(self.parse_simple_tag(io, child_size)?),
                _ => skip_element(io, child_size)?,
            }
        }

        Ok(tag)
    }

    /// Apply the parsed Tag groups to container, stream and chapter metadata,
    /// mirroring FFmpeg's `matroska_convert_tags()`.
    fn convert_tags(
        &mut self,
        metadata: &mut Metadata,
        streams: &mut [Stream],
        chapters: &mut [Chapter],
    ) {
        for tags in &self.tags {
            let target = &tags.target;
            if target.attachment_uid != 0 {
                // Attachments are not exposed as streams by this demuxer.
                warn!(
                    uid = target.attachment_uid,
                    "tags refer to an attachment; ignoring"
                );
            } else if target.chapter_uid != 0 {
                let uid = target.chapter_uid as i64;
                match chapters.iter_mut().find(|chapter| chapter.id == uid) {
                    Some(chapter) => convert_tag_list(&tags.tag, &mut chapter.metadata, None),
                    None => warn!(uid, "tags refer to a non-existent chapter"),
                }
            } else if target.track_uid != 0 {
                let uid = target.track_uid;
                let stream_index = self
                    .tracks
                    .iter()
                    .find(|track| track.uid == uid)
                    .map(|track| track.stream_index);
                match stream_index.and_then(|index| streams.get_mut(index)) {
                    Some(stream) => convert_tag_list(&tags.tag, &mut stream.metadata, None),
                    None => warn!(uid, "tags refer to a non-existent track"),
                }
            } else {
                convert_tag_list(&tags.tag, metadata, target.target_type.as_deref());
            }
        }

        mkv_metadata_conv(metadata);
        for stream in streams {
            mkv_metadata_conv(&mut stream.metadata);
        }
        for chapter in chapters {
            mkv_metadata_conv(&mut chapter.metadata);
        }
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
        // Prefer BCP 47 ChapLanguageIETF over legacy ChapLanguage.
        let language = entry.language_ietf.or(entry.language);
        if let Some(language) = language {
            chapter.metadata.set("language", language);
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

    /// Convert a seek timestamp (in stream time-base units) to Matroska
    /// timecode units, the domain of packet pts and cluster timestamps:
    /// `tc = ts * tb * 1e9 / timecode_scale_ns`, rounded to nearest like
    /// FFmpeg's `av_rescale_q`. With the usual scale of 1_000_000 the stream
    /// time base is the reduced form of the same ratio, so this is exact.
    fn timestamp_to_timecode(&self, ts: i64) -> i64 {
        let tb = self.stream_time_base;
        if tb.num <= 0 || tb.den <= 0 || self.timecode_scale_ns == 0 {
            return ts;
        }
        let num = i128::from(ts) * i128::from(tb.num) * 1_000_000_000;
        let den = i128::from(tb.den) * i128::from(self.timecode_scale_ns);
        let quotient = num / den;
        let remainder = num % den;
        let adjust = if remainder.abs() * 2 >= den {
            num.signum()
        } else {
            0
        };
        (quotient + adjust).clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
    }

    /// Whether a packet with this pts falls before the post-seek skip target.
    fn before_seek_target(&self, pts: i64) -> bool {
        matches!(self.skip_before, Some(target) if pts < target)
    }

    /// Post-seek packet gate. Packets before the seek target are dropped.
    /// While aligning to the first reference-video keyframe at/after the
    /// target, non-keyframe video packets are dropped and other streams'
    /// packets are held; when the keyframe arrives, held packets at/after
    /// its pts are queued ahead of it (file order) and alignment ends, so
    /// delivery starts at a complete GOP for every stream. Returns the
    /// next packet to deliver, if any.
    fn handle_seek_packet(&mut self, pkt: Packet) -> Option<Packet> {
        if self.before_seek_target(pkt.pts) {
            return None;
        }
        let Some(video_stream) = self.seek_keyframe_stream else {
            return Some(pkt);
        };
        if pkt.stream_index == video_stream {
            if pkt.flags.contains(PacketFlags::KEY) {
                let keyframe_pts = pkt.pts;
                self.seek_keyframe_stream = None;
                let mut aligned: VecDeque<Packet> = self
                    .pending_packets
                    .drain(..)
                    .filter(|held| held.pts >= keyframe_pts)
                    .collect();
                aligned.push_back(pkt);
                self.pending_packets = aligned;
                return self.pending_packets.pop_front();
            }
            // Non-keyframe video before the alignment keyframe: its
            // references were dropped with the pre-target packets.
            return None;
        }
        if self.pending_packets.len() >= MAX_HELD_SEEK_PACKETS {
            // Pathological gap to the next keyframe: stop holding and
            // deliver what was queued, in order.
            warn!("seek keyframe alignment abandoned after held packet cap");
            self.seek_keyframe_stream = None;
        } else {
            self.pending_packets.push_back(pkt);
            return None;
        }
        self.pending_packets.push_back(pkt);
        self.pending_packets.pop_front()
    }

    /// Run every packet of one block through seek alignment and queue the
    /// ones ready for delivery, in block order. Returns the first one.
    fn deliver_block(&mut self, packets: Vec<Packet>) -> Option<Packet> {
        for pkt in packets {
            if let Some(pkt) = self.handle_seek_packet(pkt) {
                self.ready_packets.push_back(pkt);
            }
        }
        self.ready_packets.pop_front()
    }

    /// Pop a held packet at EOF, abandoning keyframe alignment: the
    /// alignment keyframe never arrived, but the held packets are at/after
    /// the seek target and still belong to the caller.
    fn take_pending_at_eof(&mut self) -> Option<Packet> {
        let pkt = self.pending_packets.pop_front()?;
        self.seek_keyframe_stream = None;
        Some(pkt)
    }

    /// Parse a Cues element at the current position (`size` may be unknown,
    /// in which case parsing stops at EOF). Returns (CueTime, absolute
    /// Cluster position) entries, one per CueTrackPositions child.
    fn parse_cues_element(
        io: &mut BufferedIo,
        size: u64,
        segment_data_start: u64,
    ) -> Result<Vec<ClusterIndexEntry>> {
        let end = if size == SIZE_UNKNOWN {
            u64::MAX
        } else {
            io.tell()? + size
        };
        let mut entries = Vec::new();
        while io.tell()? < end {
            let child_id = match read_element_id(io) {
                Ok(id) => id,
                Err(Error::Eof) => break,
                Err(e) => return Err(e),
            };
            let child_size = read_vint_size(io)?;
            if child_id == CUE_POINT {
                if child_size == SIZE_UNKNOWN {
                    return Err(Error::InvalidData);
                }
                Self::parse_cue_point(io, child_size, segment_data_start, &mut entries)?;
            } else {
                skip_element(io, child_size)?;
            }
        }
        Ok(entries)
    }

    /// Parse one CuePoint, appending an entry per CueTrackPositions child.
    fn parse_cue_point(
        io: &mut BufferedIo,
        size: u64,
        segment_data_start: u64,
        entries: &mut Vec<ClusterIndexEntry>,
    ) -> Result<()> {
        let end = io.tell()? + size;
        let mut cue_time: Option<i64> = None;
        let mut positions: Vec<u64> = Vec::new();
        while io.tell()? < end {
            let child_id = read_element_id(io)?;
            let child_size = read_vint_size(io)?;
            match child_id {
                CUE_TIME => {
                    if child_size == SIZE_UNKNOWN {
                        return Err(Error::InvalidData);
                    }
                    cue_time = Some(read_uint(io, child_size)? as i64);
                }
                CUE_TRACK_POSITIONS => {
                    if child_size == SIZE_UNKNOWN {
                        return Err(Error::InvalidData);
                    }
                    let pos_end = io.tell()? + child_size;
                    while io.tell()? < pos_end {
                        let grandchild_id = read_element_id(io)?;
                        let grandchild_size = read_vint_size(io)?;
                        match grandchild_id {
                            CUE_CLUSTER_POSITION => {
                                if grandchild_size == SIZE_UNKNOWN {
                                    return Err(Error::InvalidData);
                                }
                                positions
                                    .push(segment_data_start + read_uint(io, grandchild_size)?);
                            }
                            // CueRelativePosition, CueDuration and
                            // CueBlockNumber do not move the seek target:
                            // the whole Cluster is entered and packets
                            // before the target are dropped.
                            CUE_TRACK => skip_element(io, grandchild_size)?,
                            _ => skip_element(io, grandchild_size)?,
                        }
                    }
                }
                _ => skip_element(io, child_size)?,
            }
        }
        if let Some(time) = cue_time {
            entries.extend(positions.into_iter().map(|pos| ClusterIndexEntry {
                timestamp: time,
                pos,
            }));
        }
        Ok(())
    }

    /// Try to read the Cues element at the current position. Returns the
    /// index entries, or None when the element there is not Cues or parses
    /// to nothing usable.
    fn cues_from_seek_head(&self, io: &mut BufferedIo) -> Option<Vec<ClusterIndexEntry>> {
        let id = read_element_id(io).ok()?;
        if id != CUES {
            return None;
        }
        let size = read_vint_size(io).ok()?;
        let entries = Self::parse_cues_element(io, size, self.segment_data_start).ok()?;
        if entries.is_empty() {
            None
        } else {
            Some(entries)
        }
    }

    /// Build the cluster index on first use (like FFmpeg's deferred
    /// `matroska_parse_cues`): prefer the Cues element reachable through the
    /// SeekHead, otherwise scan the segment's Cluster elements directly.
    fn build_cluster_index(&mut self, io: &mut BufferedIo) -> Result<()> {
        if self.index_built {
            return Ok(());
        }
        if !io.is_seekable() {
            warn!("cannot build seek index on a non-seekable source");
            return Err(Error::InvalidData);
        }

        let mut entries: Vec<ClusterIndexEntry> = Vec::new();
        if let Some(&(_, position)) = self.seek_entries.iter().find(|(id, _)| *id == CUES) {
            let cues_pos = self.segment_data_start + position;
            if io.seek(cues_pos).is_ok()
                && let Some(cues_entries) = self.cues_from_seek_head(io)
            {
                entries = cues_entries;
                debug!(
                    index_entries = entries.len(),
                    source = "cues",
                    "cluster index built"
                );
            }
        }
        if entries.is_empty() {
            entries = self.scan_clusters(io)?;
            debug!(
                index_entries = entries.len(),
                source = "scan",
                "cluster index built"
            );
        }
        if entries.is_empty() {
            warn!("no clusters found; cannot seek");
            return Err(Error::InvalidData);
        }
        entries.sort_by_key(|e| (e.timestamp, e.pos));
        self.cluster_index = entries;
        self.index_built = true;
        Ok(())
    }

    /// Scan segment-level elements from the segment start, recording each
    /// Cluster's Timestamp and file position. A Cues element met along the
    /// way replaces the scanned entries (cue timestamps name the block the
    /// cue points at, which is the more precise seek target). Unknown-size
    /// clusters are walked child by child until the next level-1 element.
    fn scan_clusters(&self, io: &mut BufferedIo) -> Result<Vec<ClusterIndexEntry>> {
        let mut entries = Vec::new();
        io.seek(self.segment_data_start)?;
        loop {
            let elem_pos = io.tell()?;
            if self.past_segment_end(elem_pos) {
                break;
            }
            let elem_id = match read_element_id(io) {
                Ok(id) => id,
                Err(Error::Eof) => break,
                Err(e) => return Err(e),
            };
            let elem_size = match read_vint_size(io) {
                Ok(size) => size,
                Err(Error::Eof) => break,
                Err(e) => return Err(e),
            };
            match elem_id {
                CLUSTER => {
                    let data_start = io.tell()?;
                    let cluster_end = if elem_size != SIZE_UNKNOWN {
                        Some(data_start + elem_size)
                    } else {
                        None
                    };
                    let mut timestamp: Option<i64> = None;
                    // Set when the walk reaches EOF / a segment boundary,
                    // so the entry collected so far is still recorded
                    // before the scan stops.
                    let mut finished = false;
                    match cluster_end {
                        Some(end) => {
                            // The Timestamp element precedes the blocks;
                            // stop the search at the first block.
                            while io.tell()? < end {
                                let child_id = read_element_id(io)?;
                                let child_size = read_vint_size(io)?;
                                if child_id == CLUSTER_TIMECODE {
                                    if child_size == SIZE_UNKNOWN {
                                        return Err(Error::InvalidData);
                                    }
                                    timestamp = Some(read_uint(io, child_size)? as i64);
                                    break;
                                }
                                if child_id == SIMPLE_BLOCK
                                    || child_id == BLOCK_GROUP
                                    || child_size == SIZE_UNKNOWN
                                {
                                    break;
                                }
                                skip_element(io, child_size)?;
                            }
                            io.seek(end)?;
                        }
                        None => {
                            // Unknown-size cluster: walk its children until
                            // the next level-1 element (rewound for `outer`)
                            // or the end of the segment/file.
                            loop {
                                let child_pos = io.tell()?;
                                if self.past_segment_end(child_pos) {
                                    finished = true;
                                    break;
                                }
                                let child_id = match read_element_id(io) {
                                    Ok(id) => id,
                                    Err(Error::Eof) => {
                                        finished = true;
                                        break;
                                    }
                                    Err(e) => return Err(e),
                                };
                                if is_segment_level_element(child_id) {
                                    io.seek(child_pos)?;
                                    break;
                                }
                                let child_size = read_vint_size(io)?;
                                if child_id == CLUSTER_TIMECODE && timestamp.is_none() {
                                    if child_size == SIZE_UNKNOWN {
                                        return Err(Error::InvalidData);
                                    }
                                    timestamp = Some(read_uint(io, child_size)? as i64);
                                } else if child_size == SIZE_UNKNOWN {
                                    finished = true;
                                    break;
                                } else {
                                    skip_element(io, child_size)?;
                                }
                            }
                        }
                    }
                    if let Some(timestamp) = timestamp {
                        entries.push(ClusterIndexEntry {
                            timestamp,
                            pos: elem_pos,
                        });
                    }
                    if finished {
                        break;
                    }
                }
                CUES => {
                    let data_start = io.tell()?;
                    match Self::parse_cues_element(io, elem_size, self.segment_data_start) {
                        Ok(cue_entries) if !cue_entries.is_empty() => {
                            return Ok(cue_entries);
                        }
                        // Unusable Cues: skip past them and keep the
                        // entries scanned so far.
                        _ => {
                            if elem_size == SIZE_UNKNOWN {
                                break;
                            }
                            io.seek(data_start + elem_size)?;
                        }
                    }
                }
                _ => {
                    if elem_size == SIZE_UNKNOWN {
                        break;
                    }
                    match skip_element(io, elem_size) {
                        Ok(()) => {}
                        Err(Error::Eof) => break,
                        Err(e) => return Err(e),
                    }
                }
            }
        }
        Ok(entries)
    }
}

/// Convert a SimpleTag list into metadata entries, mirroring FFmpeg's
/// `matroska_convert_tag()`.
///
/// `prefix` is the TargetType (global tags) or the parent key (nested tags),
/// joined to the tag name with `/`. A tag whose language is set and not
/// "und" also produces a `<key>-<lang>` entry, and the plain key is written
/// when the tag is marked default. A SimpleTag without TagString removes the
/// key, exactly like `av_dict_set(dict, key, NULL, 0)`.
fn convert_tag_list(tags: &[MatroskaTag], metadata: &mut Metadata, prefix: Option<&str>) {
    for tag in tags {
        let lang = if tag.lang.is_empty() || tag.lang == "und" {
            None
        } else {
            Some(tag.lang.as_str())
        };
        let Some(name) = tag.name.as_deref() else {
            warn!("skipping invalid tag with no TagName");
            continue;
        };
        let key = match prefix {
            Some(prefix) => format!("{prefix}/{name}"),
            None => name.to_string(),
        };
        if tag.default || lang.is_none() {
            set_or_remove(metadata, &key, tag.string.as_deref());
            if !tag.sub.is_empty() {
                convert_tag_list(&tag.sub, metadata, Some(&key));
            }
        }
        if let Some(lang) = lang {
            let key = format!("{key}-{lang}");
            set_or_remove(metadata, &key, tag.string.as_deref());
            if !tag.sub.is_empty() {
                convert_tag_list(&tag.sub, metadata, Some(&key));
            }
        }
    }
}

/// `av_dict_set(metadata, key, value, 0)`: a present value replaces the
/// entry, a missing value removes it.
fn set_or_remove(metadata: &mut Metadata, key: &str, value: Option<&str>) {
    match value {
        Some(value) => metadata.set(key, value),
        None => {
            metadata.remove(key);
        }
    }
}

/// Apply `ff_mkv_metadata_conv`: Matroska-native tag names to FFmpeg's
/// generic metadata names. Only these two entries exist in FFmpeg.
fn mkv_metadata_conv(metadata: &mut Metadata) {
    let entries: Vec<(String, String)> = metadata
        .iter()
        .map(|(key, value)| (key.to_string(), value.to_string()))
        .collect();
    let mut converted = Metadata::new();
    for (key, value) in entries {
        let key = if key.eq_ignore_ascii_case("LEAD_PERFORMER") {
            "performer".to_string()
        } else if key.eq_ignore_ascii_case("PART_NUMBER") {
            "track".to_string()
        } else {
            key
        };
        converted.set(key, value);
    }
    *metadata = converted;
}

/// Whether `id` is a segment-level (level-1) element, i.e. a direct child
/// of the Segment. Encountering one ends an unknown-size Cluster.
fn is_segment_level_element(id: u32) -> bool {
    matches!(
        id,
        CLUSTER | SEEK_HEAD | INFO | TRACKS | CHAPTERS | CUES | TAGS | ATTACHMENTS
    )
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
        self.segment_data_start = seg_data_start;
        // A fresh header invalidates any index or post-seek skip left over
        // from a previous use of this demuxer instance.
        self.cluster_index.clear();
        self.index_built = false;
        self.skip_before = None;
        self.pending_packets.clear();
        self.ready_packets.clear();
        self.attachment_packets.clear();
        self.attachments.clear();
        self.seek_keyframe_stream = None;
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
                TAGS => {
                    if child_size == SIZE_UNKNOWN {
                        return Err(Error::InvalidData);
                    }
                    self.parse_tags(io, child_size)?;
                }
                ATTACHMENTS => {
                    if child_size == SIZE_UNKNOWN {
                        return Err(Error::InvalidData);
                    }
                    self.parse_attachments(io, child_size)?;
                }
                CUES => {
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

        if self.tracks.is_empty() && self.attachments.is_empty() {
            warn!("no supported tracks found");
            return Err(Error::InvalidData);
        }

        if self.timecode_scale_ns == 0 {
            warn!("TimecodeScale is 0, invalid");
            return Err(Error::InvalidData);
        }

        // Chapters and Tags are commonly written after the clusters.
        // Follow their SeekHead entries (FFmpeg's matroska_execute_seekhead())
        // and then resume after the cluster header we just parsed.
        if io.is_seekable() {
            let resume = io.tell()?;
            let entries = self.seek_entries.clone();
            for (seek_id, position) in entries {
                let wanted = match seek_id {
                    CHAPTERS => self.chapters.is_empty(),
                    TAGS => !self.tags_seen,
                    _ => false,
                };
                if !wanted {
                    continue;
                }
                io.seek(seg_data_start + position)?;
                let id = read_element_id(io)?;
                let size = read_vint_size(io)?;
                if id == seek_id && size != SIZE_UNKNOWN {
                    match id {
                        CHAPTERS => self.parse_chapters(io, size)?,
                        TAGS => self.parse_tags(io, size)?,
                        _ => {}
                    }
                }
            }
            io.seek(resume)?;
        }

        // Attachments sit after the clusters in files written by some muxers
        // (including Oxmpeg, which writes them in the trailer). Follow the
        // SeekHead entry for them like the Chapters lookup above
        // (FFmpeg's matroska_execute_seekhead()).
        if self.attachments.is_empty()
            && io.is_seekable()
            && let Some(&(_, position)) =
                self.seek_entries.iter().find(|(id, _)| *id == ATTACHMENTS)
        {
            let resume = io.tell()?;
            io.seek(seg_data_start + position)?;
            let id = read_element_id(io)?;
            let size = read_vint_size(io)?;
            if id == ATTACHMENTS && size != SIZE_UNKNOWN {
                self.parse_attachments(io, size)?;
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
            stream.time_base = self.stream_time_base()?;
            stream.metadata = track.metadata.clone();
            streams.push(stream);
        }

        // Attachments become streams after every track, like FFmpeg's
        // matroska_read_header(): image mime types are cover art (a video
        // stream carrying one attached-picture packet), anything else is an
        // attachment stream with the file bytes in extradata.
        for attachment in &self.attachments {
            let stream_index = streams.len();
            if let Some(codec_id) = image_codec_from_mime(&attachment.mime) {
                let params = CodecParameters::new(codec_id, MediaType::Video);
                let mut stream = Stream::new(stream_index, params);
                // Attached pictures have no timing; FFmpeg leaves them on the
                // default 1/90000 stream time base.
                stream.time_base = Rational::new(1, 90_000);
                stream.disposition = Disposition::ATTACHED_PIC;
                stream.metadata.set("filename", attachment.filename.clone());
                stream.metadata.set("mimetype", attachment.mime.clone());
                if !attachment.description.is_empty() {
                    stream.metadata.set("title", attachment.description.clone());
                }
                streams.push(stream);

                let mut pkt = Packet::new();
                pkt.data = Buffer::from_slice(&attachment.data);
                pkt.stream_index = stream_index;
                pkt.flags = PacketFlags::KEY;
                self.attachment_packets.push_back(pkt);
            } else {
                let mut params = CodecParameters::new(CodecId::None, MediaType::Attachment);
                params.extradata = attachment.data.clone();
                let mut stream = Stream::new(stream_index, params);
                stream.time_base = self.stream_time_base()?;
                if !attachment.filename.is_empty() {
                    stream.metadata.set("filename", attachment.filename.clone());
                }
                if !attachment.mime.is_empty() {
                    stream.metadata.set("mimetype", attachment.mime.clone());
                }
                if !attachment.description.is_empty() {
                    stream.metadata.set("title", attachment.description.clone());
                }
                streams.push(stream);
            }
        }

        // Every stream shares this time base; `seek` converts timestamps
        // from it back to timecode units.
        if let Some(first) = streams.first() {
            self.stream_time_base = first.time_base;
        }

        // Apply the Tags to the container, stream and chapter metadata, then
        // hand the chapters over to the caller.
        let mut metadata = std::mem::take(&mut self.metadata);
        let mut chapters = std::mem::take(&mut self.chapters);
        self.convert_tags(&mut metadata, &mut streams, &mut chapters);

        debug!(
            num_tracks = streams.len(),
            timecode_scale_ns = self.timecode_scale_ns,
            "WebM header parsed"
        );

        Ok(DemuxerHeader {
            streams,
            metadata,
            duration: 0,
            start_time: 0,
            chapters,
            programs: Vec::new(),
        })
    }

    fn read_packet(&mut self, io: &mut BufferedIo) -> Result<Packet> {
        // Attached pictures queued at header time are delivered first, like
        // FFmpeg's per-stream `attached_pic` packet.
        if let Some(pkt) = self.attachment_packets.pop_front() {
            return Ok(pkt);
        }
        loop {
            // Flush packets queued by seek alignment once it has ended.
            if self.seek_keyframe_stream.is_none()
                && let Some(pkt) = self.pending_packets.pop_front()
            {
                return Ok(pkt);
            }
            // Then the remaining packets of a laced block already parsed.
            if let Some(pkt) = self.ready_packets.pop_front() {
                return Ok(pkt);
            }
            let pos = io.tell()?;

            // Check if we've left the current cluster.
            if self.in_cluster && self.past_cluster_end(pos) {
                self.in_cluster = false;
            }

            // Check if we've left the segment entirely.
            if self.past_segment_end(pos) {
                if let Some(pkt) = self.take_pending_at_eof() {
                    return Ok(pkt);
                }
                return Err(Error::Eof);
            }

            // Read the next EBML element.
            let elem_id = match read_element_id(io) {
                Ok(id) => id,
                Err(Error::Eof) => {
                    if let Some(pkt) = self.take_pending_at_eof() {
                        return Ok(pkt);
                    }
                    return Err(Error::Eof);
                }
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

                    let packets = self.emit_block(&data, pos, None, None, 0)?;
                    if let Some(pkt) = self.deliver_block(packets) {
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
                    let mut has_reference = false;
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
                            REFERENCE_BLOCK => {
                                // FFmpeg: a non-simple block is a keyframe
                                // only when it has no ReferenceBlock.
                                has_reference = true;
                                skip_element(io, child_size)?;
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
                    if let Some(block) = block {
                        let packets = self.emit_block(
                            &block,
                            pos,
                            block_duration,
                            Some(!has_reference),
                            discard_padding_ns,
                        )?;
                        if let Some(pkt) = self.deliver_block(packets) {
                            return Ok(pkt);
                        }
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
        io: &mut BufferedIo,
        stream_index: usize,
        timestamp: i64,
        flags: SeekFlags,
    ) -> Result<()> {
        // Byte seeking is not supported (`supports_byte_seek` stays false,
        // so well-behaved callers never ask); BACKWARD/ANY/FRAME do not
        // change the outcome here because packets before the target are
        // dropped either way. A stream_index of usize::MAX is the
        // `avformat_seek_file` "default stream" convention and is treated
        // like any other index: every stream shares the time base and the
        // drop target, so the choice of stream cannot change the landing.
        if flags.contains(SeekFlags::BYTE) {
            return Err(Error::PatchwelcomeNotImplemented);
        }
        if stream_index != usize::MAX && self.tracks.iter().all(|t| t.stream_index != stream_index)
        {
            return Err(Error::StreamNotFound);
        }
        if !io.is_seekable() {
            return Err(Error::InvalidData);
        }

        self.build_cluster_index(io)?;
        let target = self.timestamp_to_timecode(timestamp);

        // Nearest index entry at or before the target; a target before the
        // first entry starts at the first cluster, one past the end at the
        // last (read_packet then drops everything and reports EOF).
        let idx = self
            .cluster_index
            .partition_point(|e| e.timestamp <= target);
        let entry = self.cluster_index[idx.saturating_sub(1)];

        // Reset the packet-reader state: the next read_packet re-enters the
        // Cluster at its element start and re-reads its Timestamp, AV1
        // tracks re-emit their sequence header with the first frame after
        // the seek, and every packet before the target is dropped. This
        // mirrors FFmpeg's matroska_read_seek + skip_to_timecode, with the
        // drop applied to all streams so audio and video stay aligned.
        // Delivery additionally holds at the first reference-video keyframe
        // at/after the target (see `handle_seek_packet`): starting the
        // decoder mid-GOP makes it emit one B-frame pair out of order, and
        // starting audio at the target while video waits for its keyframe
        // would split the streams by up to a GOP.
        self.in_cluster = false;
        self.cluster_end = None;
        self.cluster_timecode = 0;
        for track in &mut self.tracks {
            track.av1_config_sent = false;
        }
        self.skip_before = Some(target);
        self.pending_packets.clear();
        self.ready_packets.clear();
        self.seek_keyframe_stream = self
            .tracks
            .iter()
            .find(|t| t.track_type == TRACK_TYPE_VIDEO)
            .map(|t| t.stream_index);
        io.seek(entry.pos)?;
        debug!(
            stream_index,
            timestamp,
            target_timecode = target,
            cluster_pos = entry.pos,
            cluster_timestamp = entry.timestamp,
            "seek"
        );
        Ok(())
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
        matroska_segment(&[element(&[0x16, 0x54, 0xAE, 0x6B], &tracks)])
    }

    /// Full Matroska file (EBML header, unknown-size Segment) around the
    /// given segment-level children.
    fn matroska_segment(children: &[Vec<u8>]) -> Vec<u8> {
        let mut out = element(
            &[0x1A, 0x45, 0xDF, 0xA3],
            &element(&[0x42, 0x82], b"matroska"),
        );
        // Segment with unknown size (0xFF VINT), as live muxers write.
        out.extend_from_slice(&[0x18, 0x53, 0x80, 0x67, 0xFF]);
        for child in children {
            out.extend_from_slice(child);
        }
        out
    }

    fn attachment_entry(name: &str, mime: &str, data: &[u8]) -> Vec<u8> {
        let mut file = Vec::new();
        file.extend_from_slice(&element(&[0x46, 0x6E], name.as_bytes()));
        file.extend_from_slice(&element(&[0x46, 0x60], mime.as_bytes()));
        file.extend_from_slice(&element(&[0x46, 0x5C], data));
        element(&[0x61, 0xA7], &file)
    }

    #[test]
    fn attachments_become_attached_pic_streams() {
        let cover = [
            0xFFu8, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0xFF, 0xD9,
        ];
        let mut attachments = Vec::new();
        attachments.extend_from_slice(&attachment_entry("cover.jpg", "image/jpeg", &cover));
        attachments.extend_from_slice(&attachment_entry(
            "font.ttf",
            "application/x-truetype-font",
            b"font",
        ));

        let mut bytes = element(
            &[0x1A, 0x45, 0xDF, 0xA3],
            &element(&[0x42, 0x82], b"matroska"),
        );
        bytes.extend_from_slice(&[0x18, 0x53, 0x80, 0x67, 0xFF]);
        bytes.extend_from_slice(&element(
            &[0x16, 0x54, 0xAE, 0x6B],
            &video_entry(1, "V_VP8", &[], 64, 64),
        ));
        bytes.extend_from_slice(&element(&[0x19, 0x41, 0xA4, 0x69], &attachments));

        let mut demuxer = WebmDemuxer::new();
        let mut io = BufferedIo::new(Box::new(CursorIo(Cursor::new(bytes))));
        let header = demuxer.read_header(&mut io).expect("parse header");

        // One track, then the image attachment and the generic attachment.
        assert_eq!(header.streams.len(), 3);
        let cover_stream = &header.streams[1];
        assert_eq!(cover_stream.codec_params.codec_id, CodecId::Mjpeg);
        assert_eq!(cover_stream.codec_params.media_type, MediaType::Video);
        assert!(cover_stream.is_attached_pic());
        assert_eq!(cover_stream.metadata.get("filename"), Some("cover.jpg"));
        assert_eq!(cover_stream.metadata.get("mimetype"), Some("image/jpeg"));

        let font_stream = &header.streams[2];
        assert_eq!(font_stream.codec_params.media_type, MediaType::Attachment);
        assert_eq!(font_stream.codec_params.extradata, b"font");

        // The attached picture is delivered as a keyframe packet first.
        let pkt = demuxer.read_packet(&mut io).expect("cover packet");
        assert_eq!(pkt.stream_index, 1);
        assert_eq!(pkt.data.data(), &cover);
        assert!(pkt.flags.contains(PacketFlags::KEY));
    }

    fn read_header(bytes: Vec<u8>) -> DemuxerHeader {
        let mut demuxer = WebmDemuxer::new();
        let mut io = BufferedIo::new(Box::new(CursorIo(Cursor::new(bytes))));
        demuxer.read_header(&mut io).expect("parse header")
    }

    // -----------------------------------------------------------------------
    // Tags helpers
    // -----------------------------------------------------------------------

    fn simple_tag(name: &str, value: Option<&str>) -> Vec<u8> {
        let mut body = element(&[0x45, 0xA3], name.as_bytes());
        if let Some(value) = value {
            body.extend_from_slice(&element(&[0x44, 0x87], value.as_bytes()));
        }
        element(&[0x67, 0xC8], &body)
    }

    fn simple_tag_lang(name: &str, value: &str, lang: &str, default: u64) -> Vec<u8> {
        let mut body = element(&[0x45, 0xA3], name.as_bytes());
        body.extend_from_slice(&element(&[0x44, 0x87], value.as_bytes()));
        body.extend_from_slice(&element(&[0x44, 0x7A], lang.as_bytes()));
        body.extend_from_slice(&uint_element(&[0x44, 0x84], default));
        element(&[0x67, 0xC8], &body)
    }

    /// Targets element; `uid_id` is the raw EBML ID bytes of the UID field
    /// (TagTrackUID, TagChapterUID, ...), or None for a container tag.
    fn tag_targets(target_type: Option<&str>, uid_id: Option<&[u8]>, uid: u64) -> Vec<u8> {
        let mut body = Vec::new();
        if let Some(target_type) = target_type {
            body.extend_from_slice(&element(&[0x63, 0xCA], target_type.as_bytes()));
        }
        if let Some(uid_id) = uid_id {
            body.extend_from_slice(&uint_element(uid_id, uid));
        }
        element(&[0x63, 0xC0], &body)
    }

    fn tag(targets: &[u8], simple_tags: &[Vec<u8>]) -> Vec<u8> {
        let mut body = targets.to_vec();
        for simple in simple_tags {
            body.extend_from_slice(simple);
        }
        element(&[0x73, 0x73], &body)
    }

    fn tags_element(tags: &[Vec<u8>]) -> Vec<u8> {
        let mut body = Vec::new();
        for tag in tags {
            body.extend_from_slice(tag);
        }
        element(&[0x12, 0x54, 0xC3, 0x67], &body)
    }

    fn video_entry_with_uid(number: u64, uid: u64) -> Vec<u8> {
        let mut entry = uint_element(&[0xD7], number);
        entry.extend_from_slice(&uint_element(&[0x73, 0xC5], uid));
        entry.extend_from_slice(&uint_element(&[0x83], 1));
        entry.extend_from_slice(&element(&[0x86], b"V_VP9"));
        let mut video = uint_element(&[0xB0], 64);
        video.extend_from_slice(&uint_element(&[0xBA], 64));
        entry.extend_from_slice(&element(&[0xE0], &video));
        element(&[0xAE], &entry)
    }

    fn chapter_atom(uid: u64, start: u64, end: u64, title: &str) -> Vec<u8> {
        let mut atom = uint_element(&[0x73, 0xC4], uid);
        atom.extend_from_slice(&uint_element(&[0x91], start));
        atom.extend_from_slice(&uint_element(&[0x92], end));
        atom.extend_from_slice(&element(&[0x80], &element(&[0x85], title.as_bytes())));
        element(&[0xB6], &atom)
    }

    fn chapters_element(atoms: &[Vec<u8>]) -> Vec<u8> {
        let mut edition = Vec::new();
        for atom in atoms {
            edition.extend_from_slice(atom);
        }
        element(&[0x10, 0x43, 0xA7, 0x70], &element(&[0x45, 0xB9], &edition))
    }

    #[test]
    fn tags_fill_container_track_and_chapter_metadata() {
        let tracks = element(&[0x16, 0x54, 0xAE, 0x6B], &video_entry_with_uid(1, 42));
        let tags = tags_element(&[
            // Container-level tag.
            tag(
                &tag_targets(None, None, 0),
                &[simple_tag("TITLE", Some("Global Title"))],
            ),
            // Track-targeted tag, matched through TrackUID.
            tag(
                &tag_targets(None, Some(&[0x63, 0xC5]), 42),
                &[simple_tag("ARTIST", Some("Track Artist"))],
            ),
            // Native name mapped by ff_mkv_metadata_conv, with a nested
            // SimpleTag that inherits the parent key as its prefix.
            tag(
                &tag_targets(None, None, 0),
                &[{
                    let mut parent = element(&[0x45, 0xA3], b"LEAD_PERFORMER");
                    parent.extend_from_slice(&element(&[0x44, 0x87], b"Someone"));
                    parent.extend_from_slice(&simple_tag("NOTE", Some("nested")));
                    element(&[0x67, 0xC8], &parent)
                }],
            ),
            // Non-default language: only the suffixed key is written.
            tag(
                &tag_targets(None, None, 0),
                &[simple_tag_lang("COMMENT", "English note", "eng", 0)],
            ),
        ]);
        let chapters = chapters_element(&[chapter_atom(7, 0, 1_000_000_000, "Intro")]);
        // A second Tags element targeting the chapter.
        let chapter_tags = tags_element(&[tag(
            &tag_targets(None, Some(&[0x63, 0xC4]), 7),
            &[simple_tag("DESCRIPTION", Some("Chapter description"))],
        )]);

        let header = read_header(matroska_segment(&[tracks, chapters, tags, chapter_tags]));

        assert_eq!(header.metadata.get("TITLE"), Some("Global Title"));
        assert_eq!(header.metadata.get("performer"), Some("Someone"));
        assert_eq!(header.metadata.get("LEAD_PERFORMER"), None);
        assert_eq!(header.metadata.get("LEAD_PERFORMER/NOTE"), Some("nested"));
        assert_eq!(header.metadata.get("COMMENT"), None);
        assert_eq!(header.metadata.get("COMMENT-eng"), Some("English note"));
        assert_eq!(
            header.streams[0].metadata.get("ARTIST"),
            Some("Track Artist")
        );
        assert_eq!(header.chapters.len(), 1);
        assert_eq!(header.chapters[0].title(), Some("Intro"));
        assert_eq!(
            header.chapters[0].metadata.get("DESCRIPTION"),
            Some("Chapter description")
        );
    }

    #[test]
    fn chapter_display_language_is_parsed() {
        let tracks = element(
            &[0x16, 0x54, 0xAE, 0x6B],
            &video_entry(1, "V_VP9", &[], 64, 64),
        );
        // ChapterDisplay: ChapString + ChapLanguage + ChapCountry (skipped).
        let mut display = element(&[0x85], b"Intro");
        display.extend_from_slice(&element(&[0x43, 0x7C], b"pol")); // ChapLanguage
        display.extend_from_slice(&element(&[0x43, 0x7E], b"PL")); // ChapCountry

        let mut atom = uint_element(&[0x73, 0xC4], 1);
        atom.extend_from_slice(&uint_element(&[0x91], 0));
        atom.extend_from_slice(&uint_element(&[0x92], 1_000_000_000));
        atom.extend_from_slice(&element(&[0x80], &display));
        let chapters = chapters_element(&[element(&[0xB6], &atom)]);

        let header = read_header(matroska_segment(&[tracks, chapters]));

        assert_eq!(header.chapters.len(), 1);
        assert_eq!(header.chapters[0].title(), Some("Intro"));
        assert_eq!(header.chapters[0].metadata.get("language"), Some("pol"));
    }

    #[test]
    fn chapter_display_ietf_language_takes_precedence() {
        let tracks = element(
            &[0x16, 0x54, 0xAE, 0x6B],
            &video_entry(1, "V_VP9", &[], 64, 64),
        );
        // Both legacy and IETF language present: IETF (BCP 47) wins.
        let mut display = element(&[0x85], b"Chapter");
        display.extend_from_slice(&element(&[0x43, 0x7C], b"eng")); // ChapLanguage
        display.extend_from_slice(&element(&[0x43, 0x7D], b"en-US")); // ChapLanguageIETF

        let mut atom = uint_element(&[0x73, 0xC4], 2);
        atom.extend_from_slice(&uint_element(&[0x91], 0));
        atom.extend_from_slice(&uint_element(&[0x92], 500_000_000));
        atom.extend_from_slice(&element(&[0x80], &display));
        let chapters = chapters_element(&[element(&[0xB6], &atom)]);

        let header = read_header(matroska_segment(&[tracks, chapters]));

        assert_eq!(header.chapters.len(), 1);
        assert_eq!(header.chapters[0].metadata.get("language"), Some("en-US"));
    }

    #[test]
    fn chapter_display_empty_title_is_omitted() {
        let tracks = element(
            &[0x16, 0x54, 0xAE, 0x6B],
            &video_entry(1, "V_VP9", &[], 64, 64),
        );
        // Empty mandatory ChapString with only an IETF language: title is noise.
        let mut display = element(&[0x85], b""); // ChapString = ""
        display.extend_from_slice(&element(&[0x43, 0x7D], b"pl")); // ChapLanguageIETF

        let mut atom = uint_element(&[0x73, 0xC4], 3);
        atom.extend_from_slice(&uint_element(&[0x91], 0));
        atom.extend_from_slice(&uint_element(&[0x92], 2_000_000_000));
        atom.extend_from_slice(&element(&[0x80], &display));
        let chapters = chapters_element(&[element(&[0xB6], &atom)]);

        let header = read_header(matroska_segment(&[tracks, chapters]));

        assert_eq!(header.chapters.len(), 1);
        assert_eq!(header.chapters[0].title(), None);
        assert_eq!(header.chapters[0].metadata.get("title"), None);
        assert_eq!(header.chapters[0].metadata.get("language"), Some("pl"));
    }

    #[test]
    fn tags_after_the_cluster_are_found_through_the_seek_head() {
        let tracks = element(
            &[0x16, 0x54, 0xAE, 0x6B],
            &video_entry(1, "V_VP9", &[], 64, 64),
        );
        let cluster = cluster(0, &[]);
        let tags = tags_element(&[tag(
            &tag_targets(None, None, 0),
            &[simple_tag("TITLE", Some("Late"))],
        )]);
        // Fixed-width SeekPosition keeps the SeekHead length stable, so the
        // real position can be patched in after sizing the other children.
        let seek_head = |position: u64| {
            let mut seek = element(&[0x53, 0xAB], &[0x12, 0x54, 0xC3, 0x67]);
            seek.extend_from_slice(&element(&[0x53, 0xAC], &position.to_be_bytes()));
            element(&[0x11, 0x4D, 0x9B, 0x74], &element(&[0x4D, 0xBB], &seek))
        };
        let position = seek_head(0).len() as u64 + tracks.len() as u64 + cluster.len() as u64;
        let header = read_header(matroska_segment(&[
            seek_head(position),
            tracks,
            cluster,
            tags,
        ]));
        assert_eq!(header.metadata.get("TITLE"), Some("Late"));
    }

    #[test]
    fn tag_without_string_removes_the_key() {
        let tracks = element(
            &[0x16, 0x54, 0xAE, 0x6B],
            &video_entry(1, "V_VP9", &[], 64, 64),
        );
        let tags = tags_element(&[tag(
            &tag_targets(None, None, 0),
            &[
                simple_tag("TITLE", Some("first")),
                // av_dict_set(dict, key, NULL, 0) deletes the entry.
                simple_tag("TITLE", None),
            ],
        )]);
        let header = read_header(matroska_segment(&[tracks, tags]));
        assert_eq!(header.metadata.get("TITLE"), None);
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
    fn attachments_are_exposed_as_attachment_streams() {
        let mut file = Vec::new();
        file.extend_from_slice(&element(&[0x46, 0x7E], b"My Font"));
        file.extend_from_slice(&element(&[0x46, 0x6E], b"font.ttf"));
        file.extend_from_slice(&element(&[0x46, 0x60], b"font/ttf"));
        file.extend_from_slice(&element(&[0x46, 0x5C], b"OTTO font bytes"));
        // FileUID is not exposed: it is skipped.
        file.extend_from_slice(&element(&[0x46, 0xAE], &[0u8; 8]));
        let attachments = element(&[0x61, 0xA7], &file);

        let mut out = element(
            &[0x1A, 0x45, 0xDF, 0xA3],
            &element(&[0x42, 0x82], b"matroska"),
        );
        out.extend_from_slice(&[0x18, 0x53, 0x80, 0x67, 0xFF]);
        out.extend_from_slice(&element(
            &[0x16, 0x54, 0xAE, 0x6B],
            &video_entry(1, "V_VP9", &[], 320, 240),
        ));
        // Attachments are written after the clusters by Oxmpeg; here they sit
        // between Tracks and the end of the segment.
        out.extend_from_slice(&element(&[0x19, 0x41, 0xA4, 0x69], &attachments));

        let header = read_header(out);
        assert_eq!(header.streams.len(), 2);
        let attachment = &header.streams[1];
        assert_eq!(attachment.codec_params.media_type, MediaType::Attachment);
        assert_eq!(attachment.codec_params.codec_id, CodecId::None);
        assert_eq!(
            attachment.codec_params.extradata,
            b"OTTO font bytes".to_vec()
        );
        assert_eq!(attachment.metadata.get("filename"), Some("font.ttf"));
        assert_eq!(attachment.metadata.get("mimetype"), Some("font/ttf"));
        assert_eq!(attachment.metadata.get("title"), Some("My Font"));
        assert_eq!(attachment.time_base, header.streams[0].time_base);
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
    fn short_av1_config_record_is_not_sliced() {
        // AV1 CodecPrivate starting with 0x81 is an AV1CodecConfigurationRecord,
        // which is at least 4 bytes long. A truncated one must not make the
        // block path slice past the end of the buffer.
        let mut bytes = matroska_file(&[video_entry(1, "V_AV1", &[0x81], 320, 240)]);
        bytes.extend_from_slice(&cluster(0, &[simple_block(1, 0, true, b"frame")]));
        let (mut demuxer, mut io) = open_seek_demuxer(bytes);
        // Ok or Err are both fine; a panic is the bug.
        let _ = demuxer.read_packet(&mut io);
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

    // -----------------------------------------------------------------------
    // WebVTT block splitting
    // -----------------------------------------------------------------------

    /// Matroska file with one D_WEBVTT/SUBTITLES track and one Block
    /// carrying `payload`.
    fn webvtt_file(payload: &[u8]) -> Vec<u8> {
        let mut bytes = matroska_file(&[subtitle_entry(1, "D_WEBVTT/SUBTITLES")]);
        bytes.extend_from_slice(&cluster(0, &[simple_block(1, 0, true, payload)]));
        bytes
    }

    fn read_webvtt_packet(payload: &[u8]) -> Packet {
        let (mut demuxer, mut io) = open_seek_demuxer(webvtt_file(payload));
        demuxer.read_packet(&mut io).expect("read webvtt packet")
    }

    #[test]
    fn webvtt_block_splits_id_and_settings_into_side_data() {
        // What webm_reformat_vtt() writes: id line, settings line, text.
        let pkt = read_webvtt_packet(b"cue-1\nalign:start position:10%\nHello\nworld\n");
        assert_eq!(pkt.data.data(), b"Hello\nworld");
        assert_eq!(pkt.side_data.len(), 2);
        assert_eq!(
            pkt.side_data[0].data_type,
            PacketSideDataType::WebvttIdentifier
        );
        assert_eq!(pkt.side_data[0].data, b"cue-1");
        assert_eq!(
            pkt.side_data[1].data_type,
            PacketSideDataType::WebvttSettings
        );
        assert_eq!(pkt.side_data[1].data, b"align:start position:10%");
    }

    #[test]
    fn webvtt_block_with_empty_id_and_settings_has_no_side_data() {
        let pkt = read_webvtt_packet(b"\n\nHello");
        assert_eq!(pkt.data.data(), b"Hello");
        assert!(pkt.side_data.is_empty());
    }

    #[test]
    fn webvtt_block_crlf_and_trailing_newlines() {
        let pkt = read_webvtt_packet(b"id\r\nsettings\r\nHello\r\n");
        assert_eq!(pkt.data.data(), b"Hello");
        assert_eq!(pkt.side_data[0].data, b"id");
        assert_eq!(pkt.side_data[1].data, b"settings");
    }

    #[test]
    fn webvtt_block_without_two_line_breaks_is_invalid() {
        // FFmpeg's matroska_parse_webvtt() rejects payloads that do not
        // contain both an id and a settings line.
        for payload in [b"".as_slice(), b"bare text", b"id\nonly text"] {
            let (mut demuxer, mut io) = open_seek_demuxer(webvtt_file(payload));
            assert!(
                matches!(demuxer.read_packet(&mut io), Err(Error::InvalidData)),
                "payload {payload:?} should be rejected"
            );
        }
    }

    // -----------------------------------------------------------------------
    // Lacing tests
    // -----------------------------------------------------------------------

    /// Block body with a lacing type set in the flags byte.
    fn laced_block_payload(
        track: u64,
        delta: i16,
        keyframe: bool,
        lacing: u8,
        body: &[u8],
    ) -> Vec<u8> {
        let mut data = vec![0x80 | track as u8];
        data.extend_from_slice(&delta.to_be_bytes());
        data.push((if keyframe { 0x80 } else { 0x00 }) | (lacing << 1));
        data.extend_from_slice(body);
        data
    }

    fn laced_simple_block(track: u64, delta: i16, lacing: u8, body: &[u8]) -> Vec<u8> {
        element(
            &[0xA3],
            &laced_block_payload(track, delta, false, lacing, body),
        )
    }

    /// Xiph-laced body: lace count byte, 255-terminated sizes, frames.
    fn xiph_body(frames: &[&[u8]]) -> Vec<u8> {
        let mut body = vec![frames.len() as u8 - 1];
        for frame in &frames[..frames.len() - 1] {
            let mut left = frame.len();
            while left >= 255 {
                body.push(255);
                left -= 255;
            }
            body.push(left as u8);
        }
        for frame in frames {
            body.extend_from_slice(frame);
        }
        body
    }

    /// Fixed-size-laced body: lace count byte then equal-size frames.
    fn fixed_body(frames: &[&[u8]]) -> Vec<u8> {
        let mut body = vec![frames.len() as u8 - 1];
        for frame in frames {
            body.extend_from_slice(frame);
        }
        body
    }

    /// Signed EBML VINT (value biased by half the range), as used for the
    /// size deltas of EBML lacing.
    fn sint_vint(value: i64) -> Vec<u8> {
        for n in 1..=8u32 {
            let bias = (1i64 << (7 * n - 1)) - 1;
            let raw = value + bias;
            if (0..(1i64 << (7 * n))).contains(&raw) {
                let encoded = (1u64 << (7 * n)) | raw as u64;
                return encoded.to_be_bytes()[(8 - n as usize)..].to_vec();
            }
        }
        unreachable!("value fits in an 8-byte signed VINT")
    }

    /// EBML-laced body: lace count byte, first size, signed size deltas,
    /// frames.
    fn ebml_body(frames: &[&[u8]]) -> Vec<u8> {
        let mut body = vec![frames.len() as u8 - 1];
        body.extend_from_slice(&vint_size(frames[0].len() as u64));
        for i in 1..frames.len() - 1 {
            body.extend_from_slice(&sint_vint(
                frames[i].len() as i64 - frames[i - 1].len() as i64,
            ));
        }
        for frame in frames {
            body.extend_from_slice(frame);
        }
        body
    }

    /// A one-track Matroska file with a single block in a cluster at t=0.
    fn audio_file_with_block(block: Vec<u8>) -> Vec<u8> {
        let mut bytes = matroska_file(&[audio_entry(2, "A_OPUS", &[], 48_000.0, 2, 0)]);
        bytes.extend_from_slice(&cluster(0, &[block]));
        bytes
    }

    fn demux_packets(bytes: Vec<u8>) -> Vec<Packet> {
        let (mut demuxer, mut io) = open_seek_demuxer(bytes);
        let mut packets = Vec::new();
        loop {
            match demuxer.read_packet(&mut io) {
                Ok(pkt) => packets.push(pkt),
                Err(Error::Eof) => break,
                Err(e) => panic!("read_packet failed: {e}"),
            }
        }
        packets
    }

    #[test]
    fn xiph_laced_block_yields_one_packet_per_frame() {
        // 260 bytes exercise the 255-run encoding of a Xiph lace size.
        let frames: [&[u8]; 3] = [&[1, 2, 3], &[4; 260], &[5, 6, 7]];
        let bytes = audio_file_with_block(laced_simple_block(2, 0, 1, &xiph_body(&frames)));
        let packets = demux_packets(bytes);
        assert_eq!(packets.len(), 3);
        for pkt in &packets {
            assert_eq!(pkt.stream_index, 0);
            // Every lace keeps the block timestamp.
            assert_eq!(pkt.pts, 0);
            assert_eq!(pkt.dts, 0);
        }
        let sizes: Vec<usize> = packets.iter().map(|p| p.data.data().len()).collect();
        assert_eq!(sizes, [3, 260, 3]);
        assert_eq!(packets[0].data.data(), frames[0]);
        assert_eq!(packets[1].data.data(), frames[1]);
        assert_eq!(packets[2].data.data(), frames[2]);
    }

    #[test]
    fn fixed_size_laced_block_yields_equal_frames() {
        let frames: [&[u8]; 3] = [&[1, 2, 3], &[4, 5, 6], &[7, 8, 9]];
        let bytes = audio_file_with_block(laced_simple_block(2, 0, 2, &fixed_body(&frames)));
        let packets = demux_packets(bytes);
        assert_eq!(packets.len(), 3);
        for (pkt, frame) in packets.iter().zip(frames) {
            assert_eq!(pkt.data.data(), frame);
            assert_eq!(pkt.pts, 0);
        }
    }

    #[test]
    fn split_webvtt_block_matches_ffmpeg_rules() {
        assert_eq!(
            split_webvtt_block(b"id\nsettings\ntext"),
            Some((&b"text"[..], &b"id"[..], &b"settings"[..]))
        );
        // Empty id/settings lines are kept as empty slices.
        assert_eq!(
            split_webvtt_block(b"\n\ntext"),
            Some((&b"text"[..], &b""[..], &b""[..]))
        );
        // CRLF is accepted; trailing CR/LF is trimmed from the text only.
        assert_eq!(
            split_webvtt_block(b"id\r\nsettings\r\ntext\r\n"),
            Some((&b"text"[..], &b"id"[..], &b"settings"[..]))
        );
        // A lone CR must be followed by LF.
        assert_eq!(split_webvtt_block(b"id\rx\nsettings\ntext"), None);
        assert_eq!(split_webvtt_block(b"id\nsettings"), None);
        assert_eq!(split_webvtt_block(b""), None);
    }

    #[test]
    fn ebml_laced_block_yields_one_packet_per_frame() {
        // Size deltas +300 (2-byte signed VINT) and -5 (1-byte).
        let big = [7u8; 305];
        let frames: [&[u8]; 4] = [&[1, 2, 3, 4, 5], &big, &[9; 300], &[8; 10]];
        let bytes = audio_file_with_block(laced_simple_block(2, 0, 3, &ebml_body(&frames)));
        let packets = demux_packets(bytes);
        assert_eq!(packets.len(), 4);
        let sizes: Vec<usize> = packets.iter().map(|p| p.data.data().len()).collect();
        assert_eq!(sizes, [5, 305, 300, 10]);
        for (pkt, frame) in packets.iter().zip(frames) {
            assert_eq!(pkt.data.data(), frame);
        }
    }

    #[test]
    fn laced_block_duration_is_split_across_frames() {
        let frames: [&[u8]; 3] = [b"a", b"bb", b"ccc"];
        let block = laced_block_payload(2, 0, false, 1, &xiph_body(&frames));
        let mut group = element(&[0xA1], &block);
        group.extend_from_slice(&uint_element(&[0x9B], 100));
        let bytes = audio_file_with_block(element(&[0xA0], &group));
        let durations: Vec<i64> = demux_packets(bytes).iter().map(|p| p.duration).collect();
        // 100 = 33 + 33 + 34, like FFmpeg's d*(n+1)/laces - d*n/laces.
        assert_eq!(durations, [33, 33, 34]);
    }

    #[test]
    fn invalid_lacing_is_rejected() {
        // (lacing type, lace body): each one is malformed in its own way.
        let cases: [(u8, Vec<u8>); 4] = [
            // Xiph: the size bytes claim more data than the block holds.
            (1, vec![1, 5, 0, 0, 0]),
            // Fixed-size: payload is not divisible by the lace count.
            (2, vec![2, 0, 0, 0, 0]),
            // EBML: first lace size exceeds the remaining payload.
            (3, vec![0, 0x8A, 0, 0, 0, 0]),
            // EBML: delta pushes the size past the payload.
            (3, vec![2, 0x8A, 0xC2]),
        ];
        for (lacing, body) in cases {
            let bytes = audio_file_with_block(laced_simple_block(2, 0, lacing, &body));
            let (mut demuxer, mut io) = open_seek_demuxer(bytes);
            match demuxer.read_packet(&mut io) {
                Err(Error::InvalidData) => {}
                Err(e) => panic!("lacing {lacing} body {body:02x?}: expected InvalidData, got {e}"),
                Ok(pkt) => panic!(
                    "lacing {lacing} body {body:02x?}: expected InvalidData, got a {} byte packet",
                    pkt.data.data().len()
                ),
            }
        }
    }

    // -----------------------------------------------------------------------
    // Block flag tests
    // -----------------------------------------------------------------------

    /// A raw Block/SimpleBlock payload with an explicit flags byte.
    fn plain_block(track: u64, delta: i16, flags: u8, payload: &[u8]) -> Vec<u8> {
        let mut data = vec![0x80 | track as u8];
        data.extend_from_slice(&delta.to_be_bytes());
        data.push(flags);
        data.extend_from_slice(payload);
        data
    }

    fn skip_samples_side_data(pkt: &Packet) -> Option<&[u8]> {
        pkt.side_data
            .iter()
            .find(|side| side.data_type == PacketSideDataType::SkipSamples)
            .map(|side| side.data.as_slice())
    }

    #[test]
    fn simple_block_key_bit_sets_key_flag() {
        // 0x80 set means key, and the mapping is not inverted.
        let key = audio_file_with_block(element(&[0xA3], &plain_block(2, 0, 0x80, b"k")));
        let packets = demux_packets(key);
        assert_eq!(packets.len(), 1);
        assert!(packets[0].flags.contains(PacketFlags::KEY));

        let non_key = audio_file_with_block(element(&[0xA3], &plain_block(2, 0, 0x00, b"n")));
        let packets = demux_packets(non_key);
        assert_eq!(packets.len(), 1);
        assert!(!packets[0].flags.contains(PacketFlags::KEY));
    }

    #[test]
    fn simple_block_invisible_and_discardable_bits_keep_flags() {
        // FFmpeg's matroska demuxer only reads the keyframe bit out of the
        // SimpleBlock flags byte: invisible (0x08) and discardable (0x01)
        // do not set AV_PKT_FLAG_DISCARD or drop the packet.
        let bytes = audio_file_with_block(element(&[0xA3], &plain_block(2, 0, 0x09, b"x")));
        let packets = demux_packets(bytes);
        assert_eq!(packets.len(), 1);
        assert!(!packets[0].flags.contains(PacketFlags::KEY));
        assert!(!packets[0].flags.contains(PacketFlags::DISCARD));
        assert_eq!(packets[0].data.data(), b"x");
    }

    #[test]
    fn block_group_without_reference_block_is_key() {
        // The Block flags byte is 0 (it is undefined for a Block), yet a
        // BlockGroup with no ReferenceBlock is a keyframe in FFmpeg.
        let group = element(&[0xA1], &plain_block(2, 0, 0x00, b"g"));
        let bytes = audio_file_with_block(element(&[0xA0], &group));
        let packets = demux_packets(bytes);
        assert_eq!(packets.len(), 1);
        assert!(packets[0].flags.contains(PacketFlags::KEY));
    }

    #[test]
    fn block_group_with_reference_block_is_not_key() {
        // A ReferenceBlock wins even when the Block flags byte has 0x80 set:
        // FFmpeg ignores the flags byte for non-simple blocks.
        let mut group = element(&[0xA1], &plain_block(2, 0, 0x80, b"g"));
        group.extend_from_slice(&element(&[0xFB], &[0x81]));
        let bytes = audio_file_with_block(element(&[0xA0], &group));
        let packets = demux_packets(bytes);
        assert_eq!(packets.len(), 1);
        assert!(!packets[0].flags.contains(PacketFlags::KEY));
    }

    #[test]
    fn block_group_discard_padding_becomes_skip_samples_side_data() {
        // 1 ms at 48 kHz is 48 samples of end trim.
        let mut group = element(&[0xA1], &plain_block(2, 0, 0x00, b"g"));
        group.extend_from_slice(&uint_element(&[0x9B], 100));
        group.extend_from_slice(&element(&[0x75, 0xA2], &1_000_000i64.to_be_bytes()));
        let bytes = audio_file_with_block(element(&[0xA0], &group));
        let packets = demux_packets(bytes);
        assert_eq!(packets.len(), 1);
        let pkt = &packets[0];
        assert_eq!(pkt.duration, 100);
        assert_eq!(pkt.trim_end, 48);
        assert_eq!(pkt.trim_start, 0);
        let mut expected = [0u8; 10];
        expected[4..8].copy_from_slice(&48u32.to_le_bytes());
        assert_eq!(skip_samples_side_data(pkt), Some(&expected[..]));
    }

    #[test]
    fn block_group_negative_discard_padding_trims_the_start() {
        let mut group = element(&[0xA1], &plain_block(2, 0, 0x00, b"g"));
        group.extend_from_slice(&element(&[0x75, 0xA2], &(-1_000_000i64).to_be_bytes()));
        let bytes = audio_file_with_block(element(&[0xA0], &group));
        let packets = demux_packets(bytes);
        assert_eq!(packets.len(), 1);
        let pkt = &packets[0];
        assert_eq!(pkt.trim_start, 48);
        assert_eq!(pkt.trim_end, 0);
        let mut expected = [0u8; 10];
        expected[0..4].copy_from_slice(&48u32.to_le_bytes());
        assert_eq!(skip_samples_side_data(pkt), Some(&expected[..]));
    }

    // -----------------------------------------------------------------------
    // Seek tests
    // -----------------------------------------------------------------------

    fn block_payload(track: u64, delta: i16, keyframe: bool, payload: &[u8]) -> Vec<u8> {
        let mut data = vec![0x80 | track as u8];
        data.extend_from_slice(&delta.to_be_bytes());
        data.push(if keyframe { 0x80 } else { 0x00 });
        data.extend_from_slice(payload);
        data
    }

    fn simple_block(track: u64, delta: i16, keyframe: bool, payload: &[u8]) -> Vec<u8> {
        element(&[0xA3], &block_payload(track, delta, keyframe, payload))
    }

    /// BlockGroup holding a non-key video block: the ReferenceBlock makes it
    /// non-key regardless of the (ignored) Block flags byte, matching
    /// FFmpeg's matroska_parse_block.
    fn block_group(track: u64, delta: i16, payload: &[u8]) -> Vec<u8> {
        let mut group = element(&[0xA1], &block_payload(track, delta, false, payload));
        group.extend_from_slice(&uint_element(&[0x9B], 33));
        group.extend_from_slice(&element(&[0xFB], &[0x81]));
        element(&[0xA0], &group)
    }

    fn cluster(tc: u64, blocks: &[Vec<u8>]) -> Vec<u8> {
        let mut payload = uint_element(&[0xE7], tc);
        for block in blocks {
            payload.extend_from_slice(block);
        }
        element(&[0x1F, 0x43, 0xB6, 0x75], &payload)
    }

    /// Cluster with an unknown size (0xFF VINT), as live/streaming muxers
    /// write: the scan must walk its children to find the next cluster.
    fn cluster_unknown_size(tc: u64, blocks: &[Vec<u8>]) -> Vec<u8> {
        let mut out = vec![0x1F, 0x43, 0xB6, 0x75, 0xFF];
        out.extend_from_slice(&uint_element(&[0xE7], tc));
        for block in blocks {
            out.extend_from_slice(block);
        }
        out
    }

    fn seek_head_for_cues(position: u64) -> Vec<u8> {
        // The SeekPosition is written as a fixed 8-byte uint so rebuilding
        // the SeekHead with the real position keeps its length unchanged.
        let mut seek = element(&[0x53, 0xAB], &[0x1C, 0x53, 0xBB, 0x6B]);
        seek.extend_from_slice(&element(&[0x53, 0xAC], &position.to_be_bytes()));
        element(&[0x11, 0x4D, 0x9B, 0x74], &element(&[0x4D, 0xBB], &seek))
    }

    fn cues_element(points: &[(u64, u64)]) -> Vec<u8> {
        // points: (CueTime, CueClusterPosition relative to segment start)
        let mut payload = Vec::new();
        for (time, rel_pos) in points {
            let mut point = uint_element(&[0xB3], *time);
            let mut track_pos = uint_element(&[0xF7], 1);
            track_pos.extend_from_slice(&uint_element(&[0xF1], *rel_pos));
            point.extend_from_slice(&element(&[0xB7], &track_pos));
            payload.extend_from_slice(&element(&[0xBB], &point));
        }
        element(&[0x1C, 0x53, 0xBB, 0x6B], &payload)
    }

    /// Assemble a synthetic Matroska file: EBML header, unknown-size
    /// Segment, [SeekHead], Info (given TimecodeScale), Tracks (VP8 video
    /// track 1, AAC audio track 2), the given clusters and optional Cues
    /// (one point per cluster with the given CueTimes).
    fn seek_file(
        scale_ns: u64,
        clusters: &[Vec<u8>],
        cue_times: Option<&[u64]>,
        seekhead_cues: bool,
    ) -> Vec<u8> {
        let ebml = element(
            &[0x1A, 0x45, 0xDF, 0xA3],
            &element(&[0x42, 0x82], b"matroska"),
        );
        let segment_header = [0x18, 0x53, 0x80, 0x67, 0xFF];
        let segment_data_start = ebml.len() + segment_header.len();

        let info = element(
            &[0x15, 0x49, 0xA9, 0x66],
            &uint_element(&[0x2A, 0xD7, 0xB1], scale_ns),
        );
        let mut tracks_payload = video_entry(1, "V_VP8", &[], 320, 240);
        tracks_payload.extend_from_slice(&audio_entry(2, "A_AAC", &[0x12, 0x10], 48_000.0, 2, 0));
        let tracks = element(&[0x16, 0x54, 0xAE, 0x6B], &tracks_payload);

        let seek_head = if seekhead_cues {
            seek_head_for_cues(0)
        } else {
            Vec::new()
        };
        let clusters_start = segment_data_start + seek_head.len() + info.len() + tracks.len();
        let mut rel_positions = Vec::with_capacity(clusters.len());
        let mut offset = clusters_start;
        for cluster_blob in clusters {
            rel_positions.push((offset - segment_data_start) as u64);
            offset += cluster_blob.len();
        }

        let cues = cue_times.map(|times| {
            let points: Vec<(u64, u64)> = times
                .iter()
                .zip(&rel_positions)
                .map(|(&time, &pos)| (time, pos))
                .collect();
            cues_element(&points)
        });

        let seek_head = if seekhead_cues {
            let rewritten = seek_head_for_cues((offset - segment_data_start) as u64);
            assert_eq!(rewritten.len(), seek_head.len());
            rewritten
        } else {
            seek_head
        };

        let mut out = ebml;
        out.extend_from_slice(&segment_header);
        out.extend_from_slice(&seek_head);
        out.extend_from_slice(&info);
        out.extend_from_slice(&tracks);
        for cluster_blob in clusters {
            out.extend_from_slice(cluster_blob);
        }
        if let Some(cues) = cues {
            out.extend_from_slice(&cues);
        }
        out
    }

    /// Clusters at t=0/1000/2000/3000 (timecode units) with interleaved
    /// video (track 1) and audio (track 2) blocks, one BlockGroup each in
    /// the first and third cluster.
    fn seek_test_clusters(unknown_size: bool) -> Vec<Vec<u8>> {
        let make = |tc: u64, blocks: &[Vec<u8>]| {
            if unknown_size {
                cluster_unknown_size(tc, blocks)
            } else {
                cluster(tc, blocks)
            }
        };
        vec![
            make(
                0,
                &[
                    simple_block(1, 0, true, b"v0000"),
                    simple_block(2, 21, false, b"a0021"),
                    simple_block(1, 40, false, b"v0040"),
                    block_group(1, 80, b"v0080"),
                ],
            ),
            make(
                1000,
                &[
                    simple_block(1, 0, true, b"v1000"),
                    simple_block(2, 10, false, b"a1010"),
                    simple_block(1, 500, false, b"v1500"),
                ],
            ),
            make(
                2000,
                &[
                    simple_block(1, 0, true, b"v2000"),
                    simple_block(2, 0, false, b"a2000"),
                    block_group(1, 250, b"v2250"),
                ],
            ),
            make(
                3000,
                &[
                    simple_block(1, 0, true, b"v3000"),
                    simple_block(2, 100, false, b"a3100"),
                ],
            ),
        ]
    }

    fn open_seek_demuxer(bytes: Vec<u8>) -> (WebmDemuxer, BufferedIo) {
        let mut demuxer = WebmDemuxer::new();
        let mut io = BufferedIo::new(Box::new(CursorIo(Cursor::new(bytes))));
        demuxer.read_header(&mut io).expect("parse header");
        (demuxer, io)
    }

    /// (stream_index, pts, payload) for every remaining packet.
    fn collect_packets(
        demuxer: &mut WebmDemuxer,
        io: &mut BufferedIo,
    ) -> Vec<(usize, i64, Vec<u8>)> {
        let mut packets = Vec::new();
        loop {
            match demuxer.read_packet(io) {
                Ok(pkt) => packets.push((pkt.stream_index, pkt.pts, pkt.data.data().to_vec())),
                Err(Error::Eof) => break,
                Err(e) => panic!("read_packet failed: {e}"),
            }
        }
        packets
    }

    fn payloads(packets: &[(usize, i64, Vec<u8>)]) -> Vec<Vec<u8>> {
        packets.iter().map(|(_, _, data)| data.clone()).collect()
    }

    #[test]
    fn seek_by_scan_drops_packets_before_target() {
        let bytes = seek_file(1_000_000, &seek_test_clusters(false), None, false);
        let (mut demuxer, mut io) = open_seek_demuxer(bytes);
        let baseline = collect_packets(&mut demuxer, &mut io);
        assert_eq!(baseline.len(), 12);

        // Forward seek into the middle of the second cluster (stream time
        // base 1/1000, so timestamp 1500 == timecode 1500).
        demuxer
            .seek(&mut io, 0, 1500, SeekFlags::empty())
            .expect("seek");
        // The index came from the cluster scan: cluster timestamps.
        assert_eq!(
            demuxer
                .cluster_index
                .iter()
                .map(|e| e.timestamp)
                .collect::<Vec<_>>(),
            vec![0, 1000, 2000, 3000]
        );
        // Delivery aligns to the first video keyframe at/after the target
        // (v2000 at t=2000): the non-keyframe v1500 is dropped with its
        // broken references, and every delivered packet is at/after both
        // the target and that keyframe, in uninterrupted file order.
        let after = collect_packets(&mut demuxer, &mut io);
        assert!(after.iter().all(|&(_, pts, _)| pts >= 2000));
        let expected: Vec<Vec<u8>> = baseline
            .iter()
            .filter(|&&(_, pts, _)| pts >= 2000)
            .map(|(_, _, data)| data.clone())
            .collect();
        assert_eq!(payloads(&after), expected);
        assert_eq!(after[0].2, b"v2000".to_vec());

        // Backward seek: delivery re-aligns to the first keyframe at/after
        // the new target (v1000 at t=1000); the BlockGroup at t=80 falls
        // before it and is dropped again.
        demuxer
            .seek(&mut io, 0, 50, SeekFlags::empty())
            .expect("seek back");
        let after = collect_packets(&mut demuxer, &mut io);
        assert!(after.iter().all(|&(_, pts, _)| pts >= 1000));
        assert_eq!(after[0].2, b"v1000".to_vec());

        // Seeking by the audio stream drops the same packets.
        demuxer
            .seek(&mut io, 1, 3100, SeekFlags::empty())
            .expect("seek by audio stream");
        let after = collect_packets(&mut demuxer, &mut io);
        assert_eq!(payloads(&after), vec![b"a3100".to_vec()]);
    }

    #[test]
    fn seek_holds_other_streams_until_the_alignment_keyframe() {
        // The audio block at t=2500 sits in the file before the video
        // keyframe at t=2000. Seeking to 1200 must hold it (not deliver it
        // ahead of the keyframe it aligns with) and deliver it first once
        // the keyframe lands, because 2500 >= 2000.
        let clusters = vec![
            cluster(
                0,
                &[
                    simple_block(1, 0, true, b"v0000"),
                    simple_block(2, 0, false, b"a0000"),
                ],
            ),
            cluster(
                1000,
                &[
                    simple_block(2, 1500, false, b"a2500"),
                    simple_block(1, 1000, true, b"v2000"),
                ],
            ),
        ];
        let bytes = seek_file(1_000_000, &clusters, None, false);
        let (mut demuxer, mut io) = open_seek_demuxer(bytes);
        demuxer
            .seek(&mut io, 0, 1200, SeekFlags::empty())
            .expect("seek");
        let after = collect_packets(&mut demuxer, &mut io);
        assert_eq!(payloads(&after), vec![b"a2500".to_vec(), b"v2000".to_vec()]);
    }

    #[test]
    fn seek_uses_cues_from_seekhead() {
        // CueTimes are offset from the cluster timestamps on purpose: the
        // index timestamps prove the Cues path was taken, not the scan.
        let cue_times = [100, 1100, 2100, 3100];
        let bytes = seek_file(
            1_000_000,
            &seek_test_clusters(false),
            Some(&cue_times),
            true,
        );
        let (mut demuxer, mut io) = open_seek_demuxer(bytes);
        let baseline = {
            let (mut d, mut i) = open_seek_demuxer(seek_file(
                1_000_000,
                &seek_test_clusters(false),
                None,
                false,
            ));
            collect_packets(&mut d, &mut i)
        };

        demuxer
            .seek(&mut io, 0, 2500, SeekFlags::empty())
            .expect("seek");
        assert_eq!(
            demuxer
                .cluster_index
                .iter()
                .map(|e| e.timestamp)
                .collect::<Vec<_>>(),
            cue_times
                .iter()
                .map(|&t| i64::try_from(t).unwrap())
                .collect::<Vec<_>>()
        );
        let after = collect_packets(&mut demuxer, &mut io);
        assert!(after.iter().all(|&(_, pts, _)| pts >= 2500));
        let expected: Vec<Vec<u8>> = baseline
            .iter()
            .filter(|&&(_, pts, _)| pts >= 2500)
            .map(|(_, _, data)| data.clone())
            .collect();
        assert_eq!(payloads(&after), expected);
        assert_eq!(after[0].2, b"v3000".to_vec());
    }

    #[test]
    fn seek_scan_finds_cues_at_end_of_segment() {
        // No SeekHead: the scan walks the clusters, meets the Cues element
        // at the end and adopts its entries.
        let cue_times = [100, 1100, 2100, 3100];
        let bytes = seek_file(
            1_000_000,
            &seek_test_clusters(false),
            Some(&cue_times),
            false,
        );
        let (mut demuxer, mut io) = open_seek_demuxer(bytes);
        demuxer
            .seek(&mut io, 0, 2500, SeekFlags::empty())
            .expect("seek");
        assert_eq!(
            demuxer
                .cluster_index
                .iter()
                .map(|e| e.timestamp)
                .collect::<Vec<_>>(),
            cue_times
                .iter()
                .map(|&t| i64::try_from(t).unwrap())
                .collect::<Vec<_>>()
        );
        let after = collect_packets(&mut demuxer, &mut io);
        assert!(after.iter().all(|&(_, pts, _)| pts >= 2500));
        assert_eq!(after[0].2, b"v3000".to_vec());
    }

    #[test]
    fn seek_scan_handles_unknown_size_clusters() {
        let bytes = seek_file(1_000_000, &seek_test_clusters(true), None, false);
        let (mut demuxer, mut io) = open_seek_demuxer(bytes);
        demuxer
            .seek(&mut io, 0, 1500, SeekFlags::empty())
            .expect("seek");
        assert_eq!(
            demuxer
                .cluster_index
                .iter()
                .map(|e| e.timestamp)
                .collect::<Vec<_>>(),
            vec![0, 1000, 2000, 3000]
        );
        let after = collect_packets(&mut demuxer, &mut io);
        assert!(after.iter().all(|&(_, pts, _)| pts >= 2000));
        assert_eq!(after[0].2, b"v2000".to_vec());
        assert_eq!(after.len(), 5);
    }

    #[test]
    fn seek_converts_timestamp_from_stream_time_base() {
        // TimecodeScale 500_000 ns/unit gives a 1/2000 stream time base, so
        // timestamp 3000 (in stream units) is 1.5 s == timecode 3000, while
        // timestamp 1500 is 0.75 s == timecode 1500.
        let bytes = seek_file(500_000, &seek_test_clusters(false), None, false);
        let (mut demuxer, mut io) = open_seek_demuxer(bytes);
        assert_eq!(demuxer.stream_time_base, Rational::new(1, 2000));
        demuxer
            .seek(&mut io, 0, 1500, SeekFlags::empty())
            .expect("seek");
        let after = collect_packets(&mut demuxer, &mut io);
        assert!(after.iter().all(|&(_, pts, _)| pts >= 1500));
        assert_eq!(after[0].2, b"v2000".to_vec());
    }

    #[test]
    fn seek_to_start_and_past_end() {
        let bytes = seek_file(1_000_000, &seek_test_clusters(false), None, false);
        let (mut demuxer, mut io) = open_seek_demuxer(bytes);

        demuxer
            .seek(&mut io, 0, 0, SeekFlags::empty())
            .expect("seek to start");
        assert_eq!(collect_packets(&mut demuxer, &mut io).len(), 12);

        demuxer
            .seek(&mut io, 0, 999_999, SeekFlags::empty())
            .expect("seek past end");
        assert!(collect_packets(&mut demuxer, &mut io).is_empty());

        // And back to the start again: the index is reused, not rebuilt.
        demuxer
            .seek(&mut io, 0, 0, SeekFlags::empty())
            .expect("seek to start again");
        assert_eq!(collect_packets(&mut demuxer, &mut io).len(), 12);
    }

    #[test]
    fn seek_rejects_byte_flag_and_unknown_stream() {
        let bytes = seek_file(1_000_000, &seek_test_clusters(false), None, false);
        let (mut demuxer, mut io) = open_seek_demuxer(bytes);
        assert_eq!(
            demuxer.seek(&mut io, 0, 100, SeekFlags::BYTE),
            Err(Error::PatchwelcomeNotImplemented)
        );
        assert_eq!(
            demuxer.seek(&mut io, 99, 100, SeekFlags::empty()),
            Err(Error::StreamNotFound)
        );
    }

    #[test]
    fn seek_without_seekable_io_fails() {
        struct NonSeekableIo(CursorIo);
        impl IoContext for NonSeekableIo {
            fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
                self.0.read(buf)
            }
            fn write(&mut self, buf: &[u8]) -> Result<usize> {
                self.0.write(buf)
            }
            fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
                self.0.seek(pos)
            }
            fn tell(&mut self) -> Result<u64> {
                self.0.tell()
            }
            fn size(&mut self) -> Result<u64> {
                self.0.size()
            }
            fn is_seekable(&self) -> bool {
                false
            }
        }
        let bytes = seek_file(1_000_000, &seek_test_clusters(false), None, false);
        let mut demuxer = WebmDemuxer::new();
        let mut io = BufferedIo::new(Box::new(NonSeekableIo(CursorIo(Cursor::new(bytes)))));
        demuxer.read_header(&mut io).expect("parse header");
        assert_eq!(
            demuxer.seek(&mut io, 0, 100, SeekFlags::empty()),
            Err(Error::InvalidData)
        );
    }
}
