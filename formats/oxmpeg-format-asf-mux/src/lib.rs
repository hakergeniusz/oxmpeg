#![forbid(unsafe_code)]
//! ASF (Advanced Systems Format) muxer, translated from FFmpeg's
//! `libavformat/asfenc.c` (GUIDs from `asf_tags.c`, the packet layout from
//! `asf.h`).
//!
//! ASF is the container behind WMV and WMA files.  Everything is a
//! little-endian object: a 16-byte GUID, a 64-bit size that includes the
//! 24-byte object header, and an object-specific body.
//!
//! File layout written here:
//!
//! ```text
//! Header Object
//!   File Properties Object       (packet size, play duration, preroll)
//!   Header Extension Object      (empty; FFmpeg puts languages/SAR here)
//!   Stream Properties Objects    (one per stream)
//!   Codec Comment Object
//!   Content Description Object   (title/author/copyright/comment/rating)
//!   Extended Content Object      (every metadata tag)
//! Data Object                    (fixed-size packets)
//! Simple Index Object            (packet number for every second)
//! ```
//!
//! Data packets have a fixed size (`packet_size`, 3200 bytes by default,
//! FFmpeg's default).  A packet is:
//!
//! ```text
//! | Payload Parsing Information (PPI) |
//! | Payload header + data, repeated  |
//! | Padding                           |
//! ```
//!
//! Small media objects are packed together (multiple payloads per packet);
//! objects that do not fit are split into fragments that repeat the media
//! object size and carry an offset into the media object.  Each payload's
//! replicated data stores the media object size and its presentation time
//! (`dts + PREROLL_TIME`, in milliseconds), which is exactly what the
//! `oxmpeg-format-asf-demux` crate reads back.
//!
//! Like FFmpeg, the header is written twice: once with placeholder sizes
//! when muxing starts, then from the trailer (seeking back to offset 0) with
//! the final file size, packet count and duration.  On non-seekable output
//! the placeholder values stay and the broadcast flag is set instead.

mod guid;

#[cfg(test)]
mod tests;

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::rational::{Rational, rescale_q};
use oxmpeg_core::timestamp::NOPTS_VALUE;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor};
use oxmpeg_format::registry::MuxerFactory;
use tracing::trace;

use guid::{
    ASF_AUDIO_CONCEAL_SPREAD, ASF_AUDIO_STREAM, ASF_CODEC_COMMENT_HEADER,
    ASF_CODEC_COMMENT1_HEADER, ASF_COMMENT_HEADER, ASF_DATA_HEADER, ASF_EXT_STREAM_HEADER,
    ASF_EXTENDED_CONTENT_HEADER, ASF_FILE_HEADER, ASF_GROUP_MUTUAL_EXCLUSION_OBJECT,
    ASF_HEAD1_GUID, ASF_HEAD2_GUID, ASF_HEADER, ASF_LANGUAGE_GUID, ASF_METADATA_HEADER,
    ASF_MUTEX_LANGUAGE, ASF_MY_GUID, ASF_SIMPLE_INDEX_HEADER, ASF_STREAM_HEADER,
    ASF_VIDEO_CONCEAL_NONE, ASF_VIDEO_STREAM, Guid,
};

// ---------------------------------------------------------------------------
// Constants (asfenc.c, asf.h)
// ---------------------------------------------------------------------------

/// Simple Index Object resolution: one entry per second (100ns units).
const ASF_INDEXED_INTERVAL: i64 = 10_000_000;
/// Maximum number of payloads in one data packet (`ASF_PAYLOADS_PER_PACKET`).
const ASF_PAYLOADS_PER_PACKET: u32 = 63;
/// Default data packet size (`packet_size` AVOption default in asfenc.c).
const DEFAULT_PACKET_SIZE: usize = 3200;
const PACKET_SIZE_MAX: usize = 65536;
const PACKET_SIZE_MIN: usize = 100;
/// Size of the Data Object header (GUID + size + file id + packet count + 2).
const DATA_HEADER_SIZE: u64 = 50;
/// Preroll (ms) added to every stored presentation time.
const PREROLL_TIME: u32 = 3100;

/// `ASF_PACKET_ERROR_CORRECTION_FLAGS` (`asf.h`): error correction present
/// with two bytes of correction data.
const ASF_PACKET_ERROR_CORRECTION_FLAGS: u8 = 0x82;
const ASF_PACKET_ERROR_CORRECTION_DATA_SIZE: usize = 2;
/// `ASF_PPI_PROPERTY_FLAGS`: replicated-data length is a byte, offset into
/// media object is a dword, media object number and stream number are bytes.
const ASF_PPI_PROPERTY_FLAGS: u8 = 0x01 | 0x0C | 0x10 | 0x40;
/// `ASF_PPI_FLAG_MULTIPLE_PAYLOADS_PRESENT`.
const ASF_PPI_FLAG_MULTIPLE_PAYLOADS_PRESENT: u8 = 0x01;
/// `ASF_PPI_FLAG_PADDING_LENGTH_FIELD_IS_BYTE` / `..._IS_WORD`.
const ASF_PPI_FLAG_PADDING_LENGTH_FIELD_IS_BYTE: u8 = 0x08;
const ASF_PPI_FLAG_PADDING_LENGTH_FIELD_IS_WORD: u8 = 0x10;
/// `ASF_PL_FLAG_PAYLOAD_LENGTH_FIELD_IS_WORD`.
const ASF_PAYLOAD_FLAGS: u8 = 0x80;
/// `ASF_PL_FLAG_KEY_FRAME`.
const ASF_PL_FLAG_KEY_FRAME: u8 = 0x80;
/// Replicated data length written per payload (object size + timestamp).
const ASF_PAYLOAD_REPLICATED_DATA_LENGTH: u8 = 8;

/// Minimum PPI size: ECC flags + ECC data + length type flags + property
/// flags + timestamp + duration.
const PACKET_HEADER_MIN_SIZE: i64 = 11;
/// Stream number (1) + media object number (1) + offset (4) + replicated
/// data length (1) + replicated data (8).
const PAYLOAD_HEADER_SIZE_SINGLE_PAYLOAD: i64 = 15;
/// Same, plus the payload length word.
const PAYLOAD_HEADER_SIZE_MULTIPLE_PAYLOADS: i64 = 17;
const SINGLE_PAYLOAD_HEADERS: i64 = PACKET_HEADER_MIN_SIZE + PAYLOAD_HEADER_SIZE_SINGLE_PAYLOAD;
const MULTI_PAYLOAD_HEADERS: i64 =
    PACKET_HEADER_MIN_SIZE + 1 + 2 * PAYLOAD_HEADER_SIZE_MULTIPLE_PAYLOADS;

/// Windows FILETIME for the Unix epoch (1970-01-01), used as creation time
/// when no `creation_time` metadata is given.
const FILETIME_EPOCH: u64 = 116_444_736_000_000_000;

/// Metadata keys stored in the Content Description Object.
const TITLE_TAGS: [&str; 5] = ["title", "author", "copyright", "comment", "rating"];

/// Simple Index entries are one per second; cap the table so a bogus
/// timestamp cannot make the muxer allocate gigabytes (the demuxer falls
/// back to a packet scan when there is no index).
const MAX_INDEX_SECONDS: usize = 1 << 20;

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

/// Per-stream muxer state (`ASFStream` in asfenc.c).
#[derive(Debug, Default)]
struct AsfStream {
    /// ASF stream number (1-based).
    num: u8,
    /// Media object number, incremented per frame.
    seq: u8,
}

/// One Simple Index entry (`ASFIndex`).
#[derive(Debug, Clone, Copy)]
struct AsfIndex {
    packet_number: u32,
    packet_count: u16,
    /// Send time and file offset are kept for FFmpeg's ASF marker object
    /// (chapters), which this muxer does not write yet.
    #[allow(dead_code)]
    send_time: i64,
    #[allow(dead_code)]
    offset: u64,
}

/// ASF muxer state (`ASFContext`).
pub struct AsfMuxer {
    /// Fixed data packet size (`packet_size` AVOption).
    packet_size: usize,
    streams: Vec<AsfStream>,
    /// In-progress data packet.
    packet_buf: Vec<u8>,
    packet_pos: usize,
    packet_size_left: i64,
    multi_payloads_present: bool,
    packet_timestamp_start: i64,
    packet_timestamp_end: i64,
    packet_nb_payloads: u32,
    /// Flushed data packets.
    nb_packets: u64,
    /// Longest stream duration seen, in 100ns units.
    duration: i64,
    /// Absolute offset of the Data Object.
    data_offset: u64,
    /// Simple Index entries (one per second).
    index: Vec<AsfIndex>,
    next_packet_number: u32,
    next_packet_count: u16,
    next_packet_offset: u64,
    next_start_sec: i32,
    maximum_packet: u16,
    end_sec: i32,
    /// Streams passed to `write_header`, re-used by the trailer rewrite.
    header_streams: Vec<Stream>,
    metadata: Metadata,
    header_written: bool,
}

impl Default for AsfMuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl AsfMuxer {
    /// Create an ASF muxer with FFmpeg's defaults.
    pub fn new() -> Self {
        Self {
            packet_size: DEFAULT_PACKET_SIZE,
            streams: Vec::new(),
            packet_buf: Vec::new(),
            packet_pos: 0,
            packet_size_left: 0,
            multi_payloads_present: false,
            packet_timestamp_start: -1,
            packet_timestamp_end: -1,
            packet_nb_payloads: 0,
            nb_packets: 0,
            duration: 0,
            data_offset: 0,
            index: Vec::new(),
            next_packet_number: 0,
            next_packet_count: 0,
            next_packet_offset: 0,
            next_start_sec: 0,
            maximum_packet: 0,
            end_sec: 0,
            header_streams: Vec::new(),
            metadata: Metadata::new(),
            header_written: false,
        }
    }

    /// Reset the in-progress data packet (`ffio_init_write_context` +
    /// timestamp state).
    fn reset_packet_state(&mut self) {
        self.packet_pos = 0;
        self.packet_size_left = 0;
        self.multi_payloads_present = false;
        self.packet_timestamp_start = -1;
        self.packet_timestamp_end = -1;
        self.packet_nb_payloads = 0;
    }
}

// ---------------------------------------------------------------------------
// Object helpers
// ---------------------------------------------------------------------------

/// `put_header()`: write a GUID and a placeholder object size; returns the
/// object start offset for [`end_header`].
fn put_header(io: &mut BufferedIo, g: &Guid) -> Result<u64> {
    let pos = io.tell()?;
    io.write_bytes(g)?;
    io.write_u64le(24)?;
    Ok(pos)
}

/// `end_header()`: patch the object size at `pos + 16`.
fn end_header(io: &mut BufferedIo, pos: u64) -> Result<()> {
    let pos1 = io.tell()?;
    io.seek(pos + 16)?;
    io.write_u64le(pos1 - pos)?;
    io.seek(pos1)?;
    Ok(())
}

/// UTF-16LE bytes including the terminating NUL, matching
/// `avio_put_str16le()`.
fn utf16le(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() * 2 + 2);
    for unit in s.encode_utf16() {
        out.extend_from_slice(&unit.to_le_bytes());
    }
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

/// `put_str16()`: 16-bit byte length followed by the UTF-16LE string.
fn put_str16(io: &mut BufferedIo, s: &str) -> Result<()> {
    let data = utf16le(s);
    if data.len() > usize::from(u16::MAX) {
        return Err(Error::InvalidArgument);
    }
    io.write_u16le(data.len() as u16)?;
    io.write_bytes(&data)
}

fn gcd(a: u32, b: u32) -> u32 {
    let (mut a, mut b) = (a, b);
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a.max(1)
}

/// Codec tag to store in the stream properties: the stream's own tag, or the
/// canonical WAV/BMP tag for well-known codecs (`ff_codec_wav_tags` /
/// `ff_codec_bmp_tags`).
fn codec_tag_for(par: &CodecParameters) -> Option<u32> {
    if par.codec_tag != 0 {
        return Some(par.codec_tag);
    }
    let tag = match par.codec_id {
        CodecId::PcmU8 | CodecId::PcmS16le | CodecId::PcmS24le | CodecId::PcmS32le => 0x0001,
        CodecId::PcmF32le | CodecId::PcmF64le => 0x0003,
        CodecId::PcmAlaw => 0x0006,
        CodecId::PcmMulaw => 0x0007,
        CodecId::AdpcmMs => 0x0002,
        CodecId::AdpcmImaWav => 0x0011,
        CodecId::Mp2 => 0x0050,
        CodecId::Mp3 => 0x0055,
        CodecId::Aac => 0x00FF,
        CodecId::Ac3 => 0x2000,
        CodecId::Wmav1 => 0x0160,
        CodecId::Wmav2 => 0x0161,
        CodecId::Mjpeg => u32::from_le_bytes(*b"MJPG"),
        CodecId::Mpeg4 => u32::from_le_bytes(*b"MP4S"),
        CodecId::Wmv1 => u32::from_le_bytes(*b"WMV1"),
        CodecId::Wmv2 => u32::from_le_bytes(*b"WMV2"),
        CodecId::Wmv3 => u32::from_le_bytes(*b"WMV3"),
        CodecId::H264 => u32::from_le_bytes(*b"H264"),
        CodecId::Hevc => u32::from_le_bytes(*b"HEVC"),
        _ => return None,
    };
    Some(tag)
}

/// `ff_put_wav_header()` with `FF_PUT_WAV_HEADER_FORCE_WAVEFORMATEX`: build
/// the WAVEFORMATEX (or WAVEFORMATEXTENSIBLE) payload of a Stream Properties
/// Object.
fn put_wav_header(par: &CodecParameters) -> Result<Vec<u8>> {
    let codec_tag = codec_tag_for(par).ok_or(Error::InvalidArgument)?;
    if codec_tag > 0xFFFF {
        return Err(Error::InvalidArgument);
    }
    let channels = par.channel_layout.nb_channels.max(0) as u32;
    let waveformatextensible = channels > 2 || par.sample_rate > 48_000;

    let bps = if matches!(par.codec_id, CodecId::Mp2 | CodecId::Mp3) {
        0
    } else if par.bits_per_coded_sample != 0 {
        par.bits_per_coded_sample
    } else {
        16
    };

    let blkalign: i64 = if par.codec_id == CodecId::Mp2 {
        if par.sample_rate > 0 {
            (144 * par.bit_rate.max(0) - 1) / i64::from(par.sample_rate) + 1
        } else {
            0
        }
    } else if par.codec_id == CodecId::Mp3 {
        576 * if par.sample_rate <= 28_000 { 1 } else { 2 }
    } else if par.codec_id == CodecId::Ac3 {
        3840
    } else if par.codec_id == CodecId::Aac {
        768 * i64::from(channels)
    } else if par.block_align != 0 {
        i64::from(par.block_align)
    } else {
        i64::from(bps * channels / gcd(8, bps))
    };

    let pcm_like = matches!(
        par.codec_id,
        CodecId::PcmU8
            | CodecId::PcmS16le
            | CodecId::PcmS24le
            | CodecId::PcmS32le
            | CodecId::PcmF32le
            | CodecId::PcmF64le
    );
    let byte_rate: u64 = if pcm_like {
        u64::from(par.sample_rate) * blkalign.max(0) as u64
    } else if par.bit_rate > 0 {
        (par.bit_rate / 8) as u64
    } else {
        u64::from(par.sample_rate) * blkalign.max(0) as u64
    };

    // Codec-specific WAVEFORMATEX extradata.
    let extradata: Vec<u8> = if par.codec_id == CodecId::Mp3 {
        let mut e = Vec::with_capacity(12);
        e.extend_from_slice(&1u16.to_le_bytes()); // wID
        e.extend_from_slice(&2u32.to_le_bytes()); // fdwFlags
        e.extend_from_slice(&1152u16.to_le_bytes()); // nBlockSize
        e.extend_from_slice(&1u16.to_le_bytes()); // nFramesPerBlock
        e.extend_from_slice(&1393u16.to_le_bytes()); // nCodecDelay
        e
    } else {
        par.extradata.clone()
    };

    let mut out = Vec::new();
    out.extend_from_slice(
        &(if waveformatextensible {
            0xFFFEu16
        } else {
            codec_tag as u16
        })
        .to_le_bytes(),
    );
    out.extend_from_slice(&(channels as u16).to_le_bytes());
    out.extend_from_slice(&par.sample_rate.to_le_bytes());
    out.extend_from_slice(&((byte_rate.min(u64::from(u32::MAX))) as u32).to_le_bytes());
    out.extend_from_slice(&(blkalign.max(0) as u16).to_le_bytes());
    out.extend_from_slice(&(bps as u16).to_le_bytes());

    if waveformatextensible {
        if extradata.len() > usize::from(u16::MAX) - 22 {
            return Err(Error::InvalidArgument);
        }
        let cb = extradata.len() as u16 + 22;
        out.extend_from_slice(&cb.to_le_bytes());
        out.extend_from_slice(&(bps as u16).to_le_bytes()); // valid bits
        out.extend_from_slice(&0u32.to_le_bytes()); // channel mask
        out.extend_from_slice(&codec_tag.to_le_bytes()); // sub format
        out.extend_from_slice(&0x0010_0000u32.to_le_bytes());
        out.extend_from_slice(&0xAA00_0080u32.to_le_bytes());
        out.extend_from_slice(&0x719B_3800u32.to_le_bytes());
        out.extend_from_slice(&extradata);
    } else {
        out.extend_from_slice(&(extradata.len() as u16).to_le_bytes()); // cbSize
        out.extend_from_slice(&extradata);
    }

    if !out.len().is_multiple_of(2) {
        out.push(0);
    }
    Ok(out)
}

/// `ff_put_bmp_header()` with `for_asf = 1`: BITMAPINFOHEADER followed by the
/// codec extradata.
fn put_bmp_header(out: &mut Vec<u8>, par: &CodecParameters, codec_tag: u32) {
    let bps = if par.bits_per_coded_sample != 0 {
        par.bits_per_coded_sample
    } else {
        24
    };
    let extradata = &par.extradata;
    out.extend_from_slice(&(40 + extradata.len() as u32).to_le_bytes());
    out.extend_from_slice(&par.width.to_le_bytes());
    out.extend_from_slice(&par.height.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // planes
    out.extend_from_slice(&(bps as u16).to_le_bytes()); // depth
    out.extend_from_slice(&codec_tag.to_le_bytes()); // compression
    let image_size = (u64::from(par.width) * u64::from(par.height) * u64::from(bps)).div_ceil(8);
    out.extend_from_slice(&(image_size as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // x pixels per meter
    out.extend_from_slice(&0u32.to_le_bytes()); // y pixels per meter
    out.extend_from_slice(&0u32.to_le_bytes()); // color indices used
    out.extend_from_slice(&0u32.to_le_bytes()); // color indices important
    out.extend_from_slice(extradata);
}

/// Human-readable codec name for the Codec Comment Object.
fn codec_description(codec: CodecId) -> Option<&'static str> {
    match codec {
        CodecId::Wmav2 => Some("Windows Media Audio V8"),
        CodecId::Wmav1 => Some("Windows Media Audio V7"),
        CodecId::Mp3 => Some("MP3 (MPEG audio layer 3)"),
        CodecId::Mp2 => Some("MP2 (MPEG audio layer 2)"),
        CodecId::PcmS16le => Some("PCM signed 16-bit little-endian"),
        CodecId::PcmU8 => Some("PCM unsigned 8-bit"),
        CodecId::PcmF32le => Some("PCM 32-bit floating point"),
        CodecId::Mjpeg => Some("MJPEG (Motion JPEG)"),
        CodecId::Wmv1 => Some("Windows Media Video 7"),
        CodecId::Wmv2 => Some("Windows Media Video 8"),
        CodecId::Wmv3 => Some("Windows Media Video 9"),
        _ => None,
    }
}

/// Normalize a language tag to an ISO 639-1 2-letter code, matching FFmpeg's
/// `ff_convert_lang_to(..., AV_LANG_ISO639_1)` behavior for the common cases.
fn iso6391_lang(value: &str) -> Option<String> {
    let primary = value.split(['-', '_']).next().unwrap_or(value).trim();
    if primary.len() == 2 && primary.bytes().all(|b| b.is_ascii_alphabetic()) {
        return Some(primary.to_ascii_lowercase());
    }
    let two = match primary.to_ascii_lowercase().as_str() {
        "eng" => "en",
        "ger" | "deu" => "de",
        "fre" | "fra" => "fr",
        "spa" => "es",
        "ita" => "it",
        "jpn" => "ja",
        "kor" => "ko",
        "rus" => "ru",
        "chi" | "zho" => "zh",
        "por" => "pt",
        "pol" => "pl",
        "dut" | "nld" => "nl",
        "swe" => "sv",
        "nor" | "nob" | "nno" => "no",
        "dan" => "da",
        "fin" => "fi",
        "cze" | "ces" => "cs",
        "hun" => "hu",
        "rum" | "ron" => "ro",
        "ukr" => "uk",
        "ara" => "ar",
        "heb" => "he",
        "tur" => "tr",
        "gre" | "ell" => "el",
        _ => return None,
    };
    Some(two.to_owned())
}

fn stream_language_index(streams: &[Stream]) -> (Vec<Option<usize>>, Vec<String>) {
    let mut languages: Vec<String> = Vec::new();
    let mut indices: Vec<Option<usize>> = Vec::with_capacity(streams.len());
    for st in streams {
        let idx = st
            .metadata
            .get("language")
            .and_then(iso6391_lang)
            .and_then(|iso| {
                if let Some(pos) = languages.iter().position(|l| l == &iso) {
                    Some(pos)
                } else if languages.len() < 128 {
                    languages.push(iso);
                    Some(languages.len() - 1)
                } else {
                    None
                }
            });
        indices.push(idx);
    }
    (indices, languages)
}

/// Write one Stream Properties Object.
fn write_stream_properties(io: &mut BufferedIo, stream: &Stream, stream_number: u16) -> Result<()> {
    let par = &stream.codec_params;
    let is_audio = par.media_type == MediaType::Audio;
    let codec_tag = codec_tag_for(par).ok_or(Error::InvalidArgument)?;

    let (type_specific, error_correction): (Vec<u8>, Vec<u8>) = if is_audio {
        // Error correction data: span, packet size, chunk size, data size,
        // silence data (asfenc.c writes block_align twice).
        let align = if par.block_align == 0 {
            0x0190
        } else {
            par.block_align.min(u32::from(u16::MAX)) as u16
        };
        let mut ecc = Vec::with_capacity(8);
        ecc.push(0x01);
        ecc.extend_from_slice(&align.to_le_bytes());
        ecc.extend_from_slice(&align.to_le_bytes());
        ecc.extend_from_slice(&1u16.to_le_bytes());
        ecc.push(0x00);
        (put_wav_header(par)?, ecc)
    } else {
        let mut bmp = Vec::new();
        bmp.extend_from_slice(&par.width.to_le_bytes());
        bmp.extend_from_slice(&par.height.to_le_bytes());
        bmp.push(2);
        bmp.extend_from_slice(&((40 + par.extradata.len()) as u16).to_le_bytes());
        put_bmp_header(&mut bmp, par, codec_tag);
        (bmp, Vec::new())
    };

    let hpos = put_header(io, &ASF_STREAM_HEADER)?;
    io.write_bytes(if is_audio {
        &ASF_AUDIO_STREAM
    } else {
        &ASF_VIDEO_STREAM
    })?;
    io.write_bytes(if is_audio {
        &ASF_AUDIO_CONCEAL_SPREAD
    } else {
        &ASF_VIDEO_CONCEAL_NONE
    })?;
    io.write_u64le(0)?; // time offset
    io.write_u32le(type_specific.len() as u32)?;
    io.write_u32le(error_correction.len() as u32)?;
    io.write_u16le(stream_number)?;
    io.write_u32le(0)?; // reserved
    io.write_bytes(&type_specific)?;
    io.write_bytes(&error_correction)?;
    end_header(io, hpos)
}

/// Write the Codec Comment Object.
fn write_codec_comment(io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
    let hpos = put_header(io, &ASF_CODEC_COMMENT_HEADER)?;
    io.write_bytes(&ASF_CODEC_COMMENT1_HEADER)?;
    io.write_u32le(streams.len() as u32)?;
    for stream in streams {
        let par = &stream.codec_params;
        match par.media_type {
            MediaType::Audio => io.write_u16le(2)?,
            MediaType::Video => io.write_u16le(1)?,
            _ => io.write_u16le(u16::MAX)?,
        }
        let desc = codec_description(par.codec_id)
            .map(utf16le)
            .unwrap_or_default();
        io.write_u16le((desc.len() / 2) as u16)?; // number of UTF-16 code units
        io.write_bytes(&desc)?;
        io.write_u16le(0)?; // no parameters
        let tag = codec_tag_for(par).ok_or(Error::InvalidArgument)?;
        if par.media_type == MediaType::Audio {
            io.write_u16le(2)?;
            io.write_u16le(tag as u16)?;
        } else {
            io.write_u16le(4)?;
            io.write_u32le(tag)?;
        }
    }
    end_header(io, hpos)
}

/// Write the Content Description Object (title, author, copyright, comment,
/// rating).
fn write_content_description(io: &mut BufferedIo, metadata: &Metadata) -> Result<()> {
    let hpos = put_header(io, &ASF_COMMENT_HEADER)?;
    let mut values: Vec<Vec<u8>> = Vec::with_capacity(TITLE_TAGS.len());
    for key in TITLE_TAGS {
        let value = metadata.get(key).map(utf16le).unwrap_or_default();
        if value.len() > usize::from(u16::MAX) {
            return Err(Error::InvalidArgument);
        }
        io.write_u16le(value.len() as u16)?;
        values.push(value);
    }
    for value in &values {
        io.write_bytes(value)?;
    }
    end_header(io, hpos)
}

/// Write the Extended Content Description Object with every metadata tag.
fn write_extended_content(io: &mut BufferedIo, metadata: &Metadata) -> Result<()> {
    if metadata.len() > usize::from(u16::MAX) {
        return Err(Error::InvalidArgument);
    }
    let hpos = put_header(io, &ASF_EXTENDED_CONTENT_HEADER)?;
    io.write_u16le(metadata.len() as u16)?;
    for (key, value) in metadata.iter() {
        put_str16(io, key)?;
        io.write_u16le(0)?; // ASF_UNICODE
        put_str16(io, value)?;
    }
    end_header(io, hpos)
}

/// Parse a `creation_time` metadata value into microseconds since the Unix
/// epoch.
///
/// Accepts the ISO-8601 form FFmpeg writes (`YYYY-MM-DDTHH:MM:SS[.ffffff]Z`,
/// optionally with a numeric timezone) and a Unix timestamp in seconds
/// (integer or decimal). Returns `None` when the value cannot be parsed.
fn parse_creation_time_us(value: &str) -> Option<i64> {
    let value = value.trim();
    if value.is_empty() {
        return None;
    }
    // ISO-8601: starts with a year and has '-' date separators.
    if value.len() >= 19 && value.as_bytes().get(4) == Some(&b'-') {
        return parse_iso8601_us(value);
    }
    parse_unix_timestamp_us(value)
}

fn parse_unix_timestamp_us(value: &str) -> Option<i64> {
    let (sign, digits) = match value.as_bytes().first() {
        Some(b'-') => (-1i64, &value[1..]),
        Some(b'+') => (1i64, &value[1..]),
        _ => (1i64, value),
    };
    let (whole, frac) = match digits.split_once('.') {
        Some((w, f)) => (w, Some(f)),
        None => (digits, None),
    };
    if whole.is_empty() || !whole.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let secs: i64 = whole.parse().ok()?;
    let mut us_frac: i64 = 0;
    if let Some(frac) = frac {
        if !frac.is_empty() && !frac.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let mut frac_digits = frac.as_bytes().iter().copied();
        for _ in 0..6 {
            let d = i64::from(frac_digits.next().unwrap_or(b'0') - b'0');
            us_frac = us_frac * 10 + d;
        }
        // Round half-up from the 7th fractional digit, matching common
        // metadata formatting precision.
        if let Some(d7) = frac_digits.next()
            && (b'5'..=b'9').contains(&d7)
        {
            us_frac += 1;
        }
        if us_frac == 1_000_000 {
            let total_secs = secs.checked_add(1)?;
            return total_secs.checked_mul(1_000_000)?.checked_mul(sign);
        }
    }
    let total = secs.checked_mul(1_000_000)?.checked_add(us_frac)?;
    total.checked_mul(sign)
}

/// Parse `YYYY-MM-DDTHH:MM:SS[.frac][Z|(+|-)HH[:MM[:SS]]]` to microseconds
/// since the Unix epoch.
fn parse_iso8601_us(value: &str) -> Option<i64> {
    let bytes = value.as_bytes();
    if bytes.len() < 19 {
        return None;
    }
    let year: i64 = value.get(0..4)?.parse().ok()?;
    if bytes.get(4) != Some(&b'-') {
        return None;
    }
    let month: i64 = value.get(5..7)?.parse().ok()?;
    if bytes.get(7) != Some(&b'-') {
        return None;
    }
    let day: i64 = value.get(8..10)?.parse().ok()?;
    let sep = *bytes.get(10)?;
    if sep != b'T' && sep != b't' && sep != b' ' {
        return None;
    }
    let hour: i64 = value.get(11..13)?.parse().ok()?;
    if bytes.get(13) != Some(&b':') {
        return None;
    }
    let minute: i64 = value.get(14..16)?.parse().ok()?;
    if bytes.get(16) != Some(&b':') {
        return None;
    }
    let second: i64 = value.get(17..19)?.parse().ok()?;

    if !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || !(0..=23).contains(&hour)
        || !(0..=59).contains(&minute)
        || !(0..=60).contains(&second)
    {
        return None;
    }

    let mut pos = 19usize;
    let mut us_frac: i64 = 0;
    if bytes.get(pos) == Some(&b'.') {
        pos += 1;
        let start = pos;
        while bytes.get(pos).is_some_and(u8::is_ascii_digit) {
            pos += 1;
        }
        let frac = &value[start..pos];
        if frac.is_empty() {
            return None;
        }
        let mut frac_digits = frac.as_bytes().iter().copied();
        for _ in 0..6 {
            let d = i64::from(frac_digits.next().unwrap_or(b'0') - b'0');
            us_frac = us_frac * 10 + d;
        }
    }

    let mut tz_offset_secs: i64 = 0;
    if let Some(&b) = bytes.get(pos) {
        match b {
            b'Z' | b'z' => {
                pos += 1;
            }
            b'+' | b'-' => {
                let sign: i64 = if b == b'-' { -1 } else { 1 };
                pos += 1;
                let (tz_h, tz_m, consumed) = parse_tz_hm(&value[pos..])?;
                tz_offset_secs = sign * (tz_h * 3600 + tz_m * 60);
                pos += consumed;
            }
            _ if b.is_ascii_whitespace() => {}
            _ => return None,
        }
    }
    if !value[pos..].trim().is_empty() {
        return None;
    }

    let days = days_from_civil(year, month, day);
    let day_secs = days
        .checked_mul(86_400)?
        .checked_add(hour * 3600 + minute * 60 + second)?;
    let utc_secs = day_secs.checked_sub(tz_offset_secs)?;
    utc_secs.checked_mul(1_000_000)?.checked_add(us_frac)
}

fn parse_tz_hm(tz: &str) -> Option<(i64, i64, usize)> {
    let tz = tz.trim_end();
    let bytes = tz.as_bytes();
    let (h, m, consumed) = if bytes.len() >= 5 && bytes[2] == b':' {
        let h: i64 = tz.get(0..2)?.parse().ok()?;
        let m: i64 = tz.get(3..5)?.parse().ok()?;
        let consumed =
            if bytes.len() >= 8 && bytes[5] == b':' && bytes[6..8].iter().all(u8::is_ascii_digit) {
                8
            } else {
                5
            };
        (h, m, consumed)
    } else if bytes.len() >= 4 && bytes[0..4].iter().all(u8::is_ascii_digit) {
        let h: i64 = tz.get(0..2)?.parse().ok()?;
        let m: i64 = tz.get(2..4)?.parse().ok()?;
        (h, m, 4)
    } else if bytes.len() >= 2 && bytes[0..2].iter().all(u8::is_ascii_digit) {
        let h: i64 = tz.get(0..2)?.parse().ok()?;
        (h, 0, 2)
    } else {
        return None;
    };
    if !(0..=23).contains(&h) || !(0..=59).contains(&m) {
        return None;
    }
    Some((h, m, consumed))
}

/// Howard Hinnant's `days_from_civil`.
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let y = year - i64::from(month <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (if month > 2 { month - 3 } else { month + 9 }) + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Convert `creation_time` metadata to a Windows FILETIME (100-ns intervals
/// since 1601-01-01), falling back to [`FILETIME_EPOCH`] when absent or not
/// parseable.
fn creation_time_filetime(metadata: &Metadata) -> u64 {
    metadata
        .get("creation_time")
        .and_then(parse_creation_time_us)
        .and_then(|us| {
            let ft = i128::from(us) * 10 + i128::from(FILETIME_EPOCH);
            u64::try_from(ft).ok()
        })
        .unwrap_or(FILETIME_EPOCH)
}

// ---------------------------------------------------------------------------
// Header writing
// ---------------------------------------------------------------------------

impl AsfMuxer {
    /// `asf_write_header1()`: write (or rewrite) the whole header plus the
    /// Data Object header.
    fn write_header1(
        &mut self,
        io: &mut BufferedIo,
        file_size: u64,
        data_chunk_size: u64,
    ) -> Result<()> {
        let duration = self.duration + i64::from(PREROLL_TIME) * 10_000;
        // FFmpeg converts metadata to ASF tag names first; oxmpeg stores the
        // tags as given, so "title"/"author"/... are looked up directly.
        let has_title = TITLE_TAGS.iter().any(|k| self.metadata.get(k).is_some());
        let metadata_count = self.metadata.len();
        let bit_rate: i64 = self
            .header_streams
            .iter()
            .map(|s| s.codec_params.bit_rate)
            .sum();

        let header_start = io.tell()?;
        io.write_bytes(&ASF_HEADER)?;
        io.write_u64le(0)?; // header size, patched below
        let nb_objects = 3
            + u32::from(has_title)
            + u32::from(metadata_count > 0)
            + self.header_streams.len() as u32;
        io.write_u32le(nb_objects)?;
        io.write_u8(1)?;
        io.write_u8(2)?;

        // File Properties Object.
        let hpos = put_header(io, &ASF_FILE_HEADER)?;
        io.write_bytes(&ASF_MY_GUID)?; // file id
        io.write_u64le(file_size)?;
        io.write_u64le(creation_time_filetime(&self.metadata))?; // creation time
        io.write_u64le(self.nb_packets)?; // number of packets
        io.write_u64le(duration as u64)?; // end timestamp (100ns)
        io.write_u64le(self.duration as u64)?; // duration (100ns)
        io.write_u64le(u64::from(PREROLL_TIME))?; // start timestamp
        io.write_u32le(if io.is_seekable() { 2 } else { 3 })?; // flags
        io.write_u32le(self.packet_size as u32)?;
        io.write_u32le(self.packet_size as u32)?;
        io.write_u32le(if bit_rate > 0 {
            bit_rate as u32
        } else {
            u32::MAX
        })?;
        end_header(io, hpos)?;

        // Header Extension Object.
        let (lang_indices, languages) = stream_language_index(&self.header_streams);
        let has_aspect_ratio = self
            .header_streams
            .iter()
            .filter(|s| {
                s.codec_params.media_type == MediaType::Video
                    && s.sample_aspect_ratio.num > 0
                    && s.sample_aspect_ratio.den > 0
            })
            .count();

        let hpos = put_header(io, &ASF_HEAD1_GUID)?;
        io.write_bytes(&ASF_HEAD2_GUID)?;
        io.write_u16le(6)?; // reserved
        io.write_u32le(0)?; // extension data length, patched below

        if !languages.is_empty() {
            let hpos2 = put_header(io, &ASF_LANGUAGE_GUID)?;
            io.write_u16le(languages.len() as u16)?;
            for lang in &languages {
                let data = utf16le(lang);
                if data.len() > u8::MAX as usize {
                    return Err(Error::InvalidArgument);
                }
                io.write_u8(data.len() as u8)?;
                io.write_bytes(&data)?;
            }
            end_header(io, hpos2)?;

            let mut audio_language_counts = vec![0u16; languages.len()];
            for (i, st) in self.header_streams.iter().enumerate() {
                if st.codec_params.media_type == MediaType::Audio
                    && let Some(li) = lang_indices[i]
                {
                    audio_language_counts[li] += 1;
                }
            }
            let nb_audio_languages = audio_language_counts.iter().filter(|&&c| c > 0).count();
            if nb_audio_languages > 1 {
                let hpos2 = put_header(io, &ASF_GROUP_MUTUAL_EXCLUSION_OBJECT)?;
                io.write_bytes(&ASF_MUTEX_LANGUAGE)?;
                io.write_u16le(nb_audio_languages as u16)?;
                for (li, &count) in audio_language_counts.iter().enumerate() {
                    if count == 0 {
                        continue;
                    }
                    io.write_u16le(count)?;
                    for (n, st) in self.header_streams.iter().enumerate() {
                        if lang_indices[n] == Some(li)
                            && st.codec_params.media_type == MediaType::Audio
                        {
                            io.write_u16le(n as u16 + 1)?;
                        }
                    }
                }
                end_header(io, hpos2)?;
            }

            let seekable = io.is_seekable();
            for (n, st) in self.header_streams.iter().enumerate() {
                let Some(lang_idx) = lang_indices[n] else {
                    continue;
                };
                let es_pos = put_header(io, &ASF_EXT_STREAM_HEADER)?;
                io.write_u64le(0)?; // start time
                io.write_u64le(0)?; // end time
                let br = st.codec_params.bit_rate.max(0) as u32;
                io.write_u32le(br)?; // data bitrate bps
                io.write_u32le(5000)?; // buffer size ms
                io.write_u32le(0)?; // initial buffer fullness
                io.write_u32le(br)?; // peak data bitrate
                io.write_u32le(5000)?; // maximum buffer size ms
                io.write_u32le(0)?; // max initial buffer fullness
                io.write_u32le(0)?; // max object size
                io.write_u32le(u32::from(seekable) << 1)?; // flags
                io.write_u16le(n as u16 + 1)?; // stream number
                io.write_u16le(lang_idx as u16)?; // language id index
                io.write_u64le(0)?; // avg time per frame
                io.write_u16le(0)?; // stream name count
                io.write_u16le(0)?; // payload extension system count
                end_header(io, es_pos)?;
            }
        }

        if has_aspect_ratio > 0 {
            let hpos2 = put_header(io, &ASF_METADATA_HEADER)?;
            io.write_u16le((2 * has_aspect_ratio) as u16)?;
            for (n, st) in self.header_streams.iter().enumerate() {
                if st.codec_params.media_type != MediaType::Video {
                    continue;
                }
                let sar = st.sample_aspect_ratio;
                if sar.num <= 0 || sar.den <= 0 {
                    continue;
                }
                for (name, value) in [("AspectRatioX", sar.num), ("AspectRatioY", sar.den)] {
                    io.write_u16le(0)?; // lang list index
                    io.write_u16le(n as u16 + 1)?; // stream number
                    let name_bytes = utf16le(name);
                    io.write_u16le(name_bytes.len() as u16)?; // name_len
                    io.write_u16le(3)?; // value_type = DWORD
                    io.write_u32le(4)?; // value_len
                    io.write_bytes(&name_bytes)?;
                    io.write_u32le(value as u32)?;
                }
            }
            end_header(io, hpos2)?;
        }

        let pos1 = io.tell()?;
        io.seek(hpos + 42)?;
        io.write_u32le((pos1 - hpos - 46) as u32)?;
        io.seek(pos1)?;
        end_header(io, hpos)?;

        if has_title {
            write_content_description(io, &self.metadata)?;
        }
        if metadata_count > 0 {
            write_extended_content(io, &self.metadata)?;
        }

        // Stream Properties Objects.
        let streams = self.header_streams.clone();
        for (n, stream) in streams.iter().enumerate() {
            write_stream_properties(io, stream, n as u16 + 1)?;
        }
        write_codec_comment(io, &streams)?;

        // Patch the Header Object size.
        let cur_pos = io.tell()?;
        io.seek(header_start + 16)?;
        io.write_u64le(cur_pos - header_start)?;
        io.seek(cur_pos)?;

        // Data Object header; the size and packet count are patched by the
        // trailer rewrite when the output is seekable.
        self.data_offset = cur_pos;
        io.write_bytes(&ASF_DATA_HEADER)?;
        io.write_u64le(data_chunk_size)?;
        io.write_bytes(&ASF_MY_GUID)?;
        io.write_u64le(self.nb_packets)?;
        io.write_u8(1)?;
        io.write_u8(1)?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Payload and packet writing (put_payload_header / put_frame / flush_packet)
// ---------------------------------------------------------------------------

impl AsfMuxer {
    /// Append bytes to the in-progress packet buffer.
    fn packet_write(&mut self, bytes: &[u8]) -> Result<()> {
        let end = self.packet_pos.checked_add(bytes.len()).ok_or(Error::Bug)?;
        if end > self.packet_buf.len() {
            return Err(Error::Bug);
        }
        self.packet_buf[self.packet_pos..end].copy_from_slice(bytes);
        self.packet_pos = end;
        Ok(())
    }

    /// `put_payload_header()`.
    fn put_payload_header(
        &mut self,
        stream_index: usize,
        presentation_time: i64,
        m_obj_size: usize,
        m_obj_offset: usize,
        payload_len: usize,
        flags: PacketFlags,
    ) -> Result<()> {
        let multi = self.multi_payloads_present;
        let st = &self.streams[stream_index];
        let mut header = Vec::with_capacity(if multi { 17 } else { 15 });
        let mut val = st.num;
        if flags.contains(PacketFlags::KEY) {
            val |= ASF_PL_FLAG_KEY_FRAME;
        }
        header.push(val);
        header.push(st.seq); // media object number
        header.extend_from_slice(&(m_obj_offset as u32).to_le_bytes());
        header.push(ASF_PAYLOAD_REPLICATED_DATA_LENGTH);
        header.extend_from_slice(&(m_obj_size as u32).to_le_bytes());
        header.extend_from_slice(&(presentation_time as u32).to_le_bytes());
        if multi {
            header.extend_from_slice(&(payload_len as u16).to_le_bytes());
        }
        self.packet_write(&header)
    }

    /// `put_frame()`: append one media object (possibly fragmented) to the
    /// packet stream.
    fn put_frame(
        &mut self,
        io: &mut BufferedIo,
        stream_index: usize,
        timestamp: i64,
        data: &[u8],
        flags: PacketFlags,
    ) -> Result<()> {
        let m_obj_size = data.len();
        let is_audio =
            self.header_streams[stream_index].codec_params.media_type == MediaType::Audio;
        let mut m_obj_offset = 0usize;
        while m_obj_offset < m_obj_size {
            let mut payload_len = m_obj_size - m_obj_offset;
            let frag_len1: i64;
            if self.packet_timestamp_start == -1 {
                let multi_payload_constant = self.packet_size as i64 - MULTI_PAYLOAD_HEADERS;
                self.multi_payloads_present = (payload_len as i64) < multi_payload_constant;
                self.packet_size_left = self.packet_size as i64;
                frag_len1 = if self.multi_payloads_present {
                    multi_payload_constant - 1
                } else {
                    self.packet_size as i64 - SINGLE_PAYLOAD_HEADERS
                };
                self.packet_timestamp_start = timestamp;
            } else {
                // Continuing a packet: only multiple-payload packets get here.
                frag_len1 = self.packet_size_left
                    - PAYLOAD_HEADER_SIZE_MULTIPLE_PAYLOADS
                    - PACKET_HEADER_MIN_SIZE
                    - 1;
                if frag_len1 < payload_len as i64 && is_audio {
                    self.flush_packet(io)?;
                    continue;
                }
                if self.packet_timestamp_start > i64::MAX - i64::from(u16::MAX)
                    || timestamp > self.packet_timestamp_start + i64::from(u16::MAX)
                {
                    self.flush_packet(io)?;
                    continue;
                }
            }
            if frag_len1 > 0 {
                if payload_len as i64 > frag_len1 {
                    payload_len = frag_len1 as usize;
                } else if payload_len as i64 == frag_len1 - 1 {
                    // Reserve one byte for the padding length field.
                    payload_len = (frag_len1 - 2) as usize;
                }
                self.put_payload_header(
                    stream_index,
                    timestamp + i64::from(PREROLL_TIME),
                    m_obj_size,
                    m_obj_offset,
                    payload_len,
                    flags,
                )?;
                self.packet_write(&data[m_obj_offset..m_obj_offset + payload_len])?;
                if self.multi_payloads_present {
                    self.packet_size_left -=
                        payload_len as i64 + PAYLOAD_HEADER_SIZE_MULTIPLE_PAYLOADS;
                } else {
                    self.packet_size_left -=
                        payload_len as i64 + PAYLOAD_HEADER_SIZE_SINGLE_PAYLOAD;
                }
                self.packet_timestamp_end = timestamp;
                self.packet_nb_payloads += 1;
            } else {
                payload_len = 0;
            }
            m_obj_offset += payload_len;

            if !self.multi_payloads_present
                || self.packet_size_left
                    <= PAYLOAD_HEADER_SIZE_MULTIPLE_PAYLOADS + PACKET_HEADER_MIN_SIZE + 1
                || self.packet_nb_payloads == ASF_PAYLOADS_PER_PACKET
            {
                self.flush_packet(io)?;
            }
        }
        self.streams[stream_index].seq = self.streams[stream_index].seq.wrapping_add(1);
        Ok(())
    }

    /// `put_payload_parsing_info()`: build the PPI that starts a data packet.
    fn build_payload_parsing_info(
        &self,
        sendtime: i64,
        duration: i64,
        nb_payloads: u32,
    ) -> Result<Vec<u8>> {
        let mut ppi = Vec::with_capacity(16);
        let mut padsize = self.packet_size_left - PACKET_HEADER_MIN_SIZE;
        if self.multi_payloads_present {
            padsize -= 1;
        }
        if padsize < 0 {
            return Err(Error::Bug);
        }

        let mut length_type_flags = 0u8;
        if self.multi_payloads_present {
            length_type_flags |= ASF_PPI_FLAG_MULTIPLE_PAYLOADS_PRESENT;
        }
        if padsize > 0 {
            if padsize < 256 {
                length_type_flags |= ASF_PPI_FLAG_PADDING_LENGTH_FIELD_IS_BYTE;
            } else {
                length_type_flags |= ASF_PPI_FLAG_PADDING_LENGTH_FIELD_IS_WORD;
            }
        }

        ppi.push(ASF_PACKET_ERROR_CORRECTION_FLAGS);
        ppi.extend_from_slice(&[0u8; ASF_PACKET_ERROR_CORRECTION_DATA_SIZE]);
        ppi.push(length_type_flags);
        ppi.push(ASF_PPI_PROPERTY_FLAGS);
        if length_type_flags & ASF_PPI_FLAG_PADDING_LENGTH_FIELD_IS_WORD != 0 {
            ppi.extend_from_slice(&((padsize - 2) as u16).to_le_bytes());
        }
        if length_type_flags & ASF_PPI_FLAG_PADDING_LENGTH_FIELD_IS_BYTE != 0 {
            ppi.push((padsize - 1) as u8);
        }
        ppi.extend_from_slice(&(sendtime as u32).to_le_bytes());
        ppi.extend_from_slice(&(duration as u16).to_le_bytes());
        if self.multi_payloads_present {
            ppi.push((nb_payloads as u8) | ASF_PAYLOAD_FLAGS);
        }
        Ok(ppi)
    }

    /// `flush_packet()`: write the PPI, the payloads and the padding.
    fn flush_packet(&mut self, io: &mut BufferedIo) -> Result<()> {
        if self.packet_timestamp_end < self.packet_timestamp_start {
            return Err(Error::Bug);
        }
        let ppi = self.build_payload_parsing_info(
            self.packet_timestamp_start,
            self.packet_timestamp_end - self.packet_timestamp_start,
            self.packet_nb_payloads,
        )?;
        let ppi_size = ppi.len();
        if ppi_size as i64 > self.packet_size_left {
            return Err(Error::Bug);
        }
        let packet_filled_size = self.packet_size - self.packet_size_left as usize;
        if packet_filled_size > self.packet_buf.len() {
            return Err(Error::Bug);
        }
        // Zero the unused tail (payloads were written sequentially).
        self.packet_buf[packet_filled_size..].fill(0);
        io.write_bytes(&ppi)?;
        io.write_bytes(&self.packet_buf[..self.packet_size - ppi_size])?;

        self.nb_packets += 1;
        self.packet_nb_payloads = 0;
        self.packet_timestamp_start = -1;
        self.packet_timestamp_end = -1;
        self.packet_pos = 0;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Simple index (update_index / asf_write_index)
// ---------------------------------------------------------------------------

impl AsfMuxer {
    /// `update_index()`: close the index entries of every second between the
    /// previous keyframe and this one.
    fn update_index(
        &mut self,
        start_sec: i32,
        packet_number: u32,
        packet_count: u16,
        packet_offset: u64,
    ) {
        if start_sec > self.next_start_sec {
            if self.next_start_sec == 0 {
                self.next_packet_number = packet_number;
                self.next_packet_count = packet_count;
                self.next_packet_offset = packet_offset;
            }
            let target = (start_sec.max(0) as usize).min(MAX_INDEX_SECONDS);
            while self.index.len() < target {
                let sec = self.index.len() as i64;
                self.index.push(AsfIndex {
                    packet_number: self.next_packet_number,
                    packet_count: self.next_packet_count,
                    send_time: sec * ASF_INDEXED_INTERVAL,
                    offset: self.next_packet_offset,
                });
            }
        }
        self.maximum_packet = self.maximum_packet.max(packet_count);
        self.next_packet_number = packet_number;
        self.next_packet_count = packet_count;
        self.next_packet_offset = packet_offset;
        self.next_start_sec = start_sec;
    }

    /// `asf_write_index()`: write the Simple Index Object.
    fn write_index(&mut self, io: &mut BufferedIo) -> Result<()> {
        let count = self.index.len() as u32;
        io.write_bytes(&ASF_SIMPLE_INDEX_HEADER)?;
        io.write_u64le(24 + 16 + 8 + 4 + 4 + u64::from(count) * 6)?;
        io.write_bytes(&ASF_MY_GUID)?;
        io.write_u64le(ASF_INDEXED_INTERVAL as u64)?;
        io.write_u32le(u32::from(self.maximum_packet))?;
        io.write_u32le(count)?;
        for entry in &self.index {
            io.write_u32le(entry.packet_number)?;
            io.write_u16le(entry.packet_count)?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Muxer trait implementation
// ---------------------------------------------------------------------------

impl Muxer for AsfMuxer {
    fn write_header(&mut self, io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        if streams.len() > 127 {
            return Err(Error::InvalidArgument);
        }
        self.header_streams = streams.to_vec();
        self.streams = (0..streams.len())
            .map(|n| AsfStream {
                num: (n + 1) as u8,
                seq: 1,
            })
            .collect();
        self.nb_packets = 0;
        self.duration = 0;
        self.index.clear();
        self.next_start_sec = 0;
        self.next_packet_number = 0;
        self.next_packet_count = 0;
        self.next_packet_offset = 0;
        self.maximum_packet = 0;
        self.end_sec = 0;
        self.packet_buf = vec![0u8; self.packet_size];
        self.reset_packet_state();
        self.write_header1(io, 0, DATA_HEADER_SIZE)?;
        self.header_written = true;
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        if !self.header_written {
            return Err(Error::InvalidArgument);
        }
        let stream_index = packet.stream_index;
        if stream_index >= self.header_streams.len() {
            return Err(Error::InvalidArgument);
        }
        let tb = {
            let tb = self.header_streams[stream_index].time_base;
            if tb.num > 0 && tb.den > 0 {
                tb
            } else {
                Rational::new(1, 1000)
            }
        };
        let ms = Rational::new(1, 1000);
        // FFmpeg sets the stream time base to 1/1000 in the header and expects
        // packet timestamps in it; oxmpeg muxers rescale themselves.
        let pts = if packet.pts != NOPTS_VALUE {
            rescale_q(packet.pts, tb, ms)
        } else {
            rescale_q(packet.dts, tb, ms)
        };
        let dts = if packet.dts != NOPTS_VALUE {
            rescale_q(packet.dts, tb, ms)
        } else {
            pts
        };
        let pkt_duration = rescale_q(packet.duration, tb, ms);

        let offset = io.tell()?;
        let mut flags = packet.flags;
        if self.header_streams[stream_index].codec_params.media_type == MediaType::Audio {
            flags.remove(PacketFlags::KEY);
        }

        if pts < -i64::from(PREROLL_TIME)
            || pts
                > (i64::from(i32::MAX - 3)) / 10_000 * ASF_INDEXED_INTERVAL
                    - i64::from(PREROLL_TIME)
        {
            return Err(Error::InvalidArgument);
        }
        // The replicated timestamp is stored as `dts + PREROLL_TIME` in a
        // 32-bit field, so a dts below -preroll cannot be represented.
        // FFmpeg's generic muxing code shifts such timestamps
        // (`avoid_negative_ts`); the muxer API here has no such stage.
        if dts < -i64::from(PREROLL_TIME) {
            return Err(Error::InvalidArgument);
        }
        self.duration = self.duration.max(pts * 10_000 + pkt_duration * 10_000);

        let packet_number = self.nb_packets as u32;
        self.put_frame(io, stream_index, dts, packet.data.data(), flags)?;

        let start_sec = ((i64::from(PREROLL_TIME) * 10_000 + pts * 10_000 + ASF_INDEXED_INTERVAL
            - 1)
            / ASF_INDEXED_INTERVAL) as i32;
        if flags.contains(PacketFlags::KEY) {
            let packet_count = (self.nb_packets - u64::from(packet_number)) as u16;
            self.update_index(start_sec, packet_number, packet_count, offset);
        }
        self.end_sec = start_sec;
        Ok(())
    }

    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()> {
        if !self.header_written {
            return Ok(());
        }
        if self.packet_pos > 0 {
            self.flush_packet(io)?;
        }
        let data_size = io.tell()?;
        if io.is_seekable() && self.next_start_sec > 0 {
            self.update_index(self.end_sec + 1, 0, 0, 0);
            self.write_index(io)?;
        }
        let file_size = io.tell()?;
        if io.is_seekable() {
            trace!(file_size, "rewriting ASF header");
            io.seek(0)?;
            self.write_header1(io, file_size, data_size - self.data_offset)?;
            io.seek(file_size)?;
        }
        self.header_written = false;
        Ok(())
    }

    fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        if key == "packet_size" {
            if self.header_written {
                return Err(Error::InvalidArgument);
            }
            let size: usize = value.parse().map_err(|_| Error::InvalidArgument)?;
            if !(PACKET_SIZE_MIN..=PACKET_SIZE_MAX).contains(&size) {
                return Err(Error::InvalidArgument);
            }
            self.packet_size = size;
            Ok(())
        } else {
            Err(Error::OptionNotFound)
        }
    }

    fn set_metadata(&mut self, key: &str, value: &str) -> Result<()> {
        self.metadata.set(key, value);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// MuxerFactory + registration
// ---------------------------------------------------------------------------

struct AsfMuxerFactory;

impl MuxerFactory for AsfMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "asf",
            long_name: "ASF (Advanced / Active Streaming Format)",
            extensions: "asf,wmv,wma",
            mime_types: "video/x-ms-asf",
            flags: oxmpeg_format::muxer::OutputFormatFlags::GLOBALHEADER,
            audio_codec: CodecId::Wmav2,
            // FFmpeg's ASF muxer defaults to MSMPEG4V3, which oxmpeg does not
            // register; WMV2 is the closest supported ASF video codec.
            video_codec: CodecId::Wmv2,
            subtitle_codec: CodecId::None,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(AsfMuxer::new()))
    }
}

inventory::submit!(&AsfMuxerFactory as &dyn MuxerFactory);
