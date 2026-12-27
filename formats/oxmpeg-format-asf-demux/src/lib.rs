#![forbid(unsafe_code)]
//! ASF (Advanced Systems Format) demuxer, translated from FFmpeg's
//! `libavformat/asfdec_f.c` (with `asf.c`, `asf.h`, `asf_tags.c` and the
//! `ff_get_wav_header()` half of `riffdec.c`).
//!
//! ASF is the container behind WMV and WMA files.  Everything is a
//! little-endian object: a 16-byte GUID, a 64-bit size that includes the
//! 24-byte object header, and an object-specific body.  The Header Object
//! carries the streams (Stream Properties Objects with WAVEFORMATEX or
//! BITMAPINFOHEADER payloads) plus metadata; the Data Object carries
//! fixed-size packets, each holding one or more variable-size media objects;
//! the Simple Index Object maps timestamps to packet numbers for seeking.
//!
//! ASF data packet structure (asf.h):
//!
//! ```text
//! -----------------------------------
//! | Error Correction Data   | Optional
//! -----------------------------------
//! | Payload Parsing Information (PPI) |
//! -----------------------------------
//! | Payload Data                      |
//! -----------------------------------
//! | Padding Data                      |
//! -----------------------------------
//! ```
//!
//! A packet starts with an optional error-correction byte (`0x82` for the
//! standard scheme), a flags byte, a property byte, optional length fields,
//! a timestamp, a duration and (when `ASF_PPI_FLAG_MULTIPLE_PAYLOADS_PRESENT`
//! is set) a segment-size/type byte.  Each payload then has a stream-number
//! byte followed by per-payload fields whose widths are encoded in the
//! packet property byte.

mod guid;
mod tags;

#[cfg(test)]
mod tests;

use std::collections::VecDeque;

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::{Packet, PacketFlags, PacketSideData, PacketSideDataType};
use oxmpeg_core::rational::Rational;
use oxmpeg_format::demuxer::{
    Chapter, Demuxer, DemuxerHeader, Discard, InputFormatDescriptor, InputFormatFlags,
    PROBE_SCORE_MAX, ProbeData, SeekFlags, Stream,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;
use tracing::{debug, trace, warn};

use guid::{
    ASF_COMMENT_HEADER, ASF_CONTENT_ENCRYPTION, ASF_DATA_HEADER, ASF_DIGITAL_SIGNATURE,
    ASF_EXT_CONTENT_ENCRYPTION, ASF_EXT_STREAM_AUDIO_STREAM, ASF_EXT_STREAM_EMBED_STREAM_HEADER,
    ASF_EXT_STREAM_HEADER, ASF_EXTENDED_CONTENT_HEADER, ASF_FILE_HEADER, ASF_HEAD1_GUID,
    ASF_HEADER, ASF_JFIF_MEDIA, ASF_LANGUAGE_GUID, ASF_MARKER_HEADER, ASF_METADATA_HEADER,
    ASF_METADATA_LIBRARY_HEADER, ASF_SIMPLE_INDEX_HEADER, ASF_STREAM_HEADER, ASF_VIDEO_STREAM,
    Guid,
};

// ---------------------------------------------------------------------------
// Constants (asf.h)
// ---------------------------------------------------------------------------

// ASF data types (ASFDataType in asf.h).
const ASF_UNICODE: i64 = 0;
const ASF_BYTE_ARRAY: i64 = 1;
const ASF_BOOL: i64 = 2;
const ASF_DWORD: i64 = 3;
const ASF_QWORD: i64 = 4;
const ASF_WORD: i64 = 5;
const ASF_GUID: i64 = 6;

// Fix Me! FRAME_HEADER_SIZE may be different.
// (7 is known to be too large for GipsyGuitar.wmv)
const FRAME_HEADER_SIZE: i64 = 6;

const AV_NOPTS_VALUE: i64 = i64::MIN;

const MAX_STREAMS: usize = 128;

/// `AVPALETTE_SIZE` (libavutil/pixfmt.h).
const AVPALETTE_SIZE: usize = 1024;

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

/// One payload extension declared by the Extended Stream Properties Object
/// (`ASFPayload`).
#[derive(Debug, Clone, Copy, Default)]
struct AsfPayload {
    payload_type: u8,
    size: u16,
}

/// Per-stream state (`ASFStream`).
struct AsfStream {
    /// `ASFStream::seq`, kept for the trace log (FFmpeg stores it for debug
    /// output only).
    seq: i64,
    /// Packet being assembled (FFmpeg's `ASFStream::pkt`).
    pkt_data: Vec<u8>,
    pkt_pts: i64,
    pkt_dts: i64,
    pkt_stream_index: usize,
    pkt_pos: i64,
    pkt_flags: PacketFlags,
    pkt_side_data: Vec<PacketSideData>,
    /// Whether `pkt_data` currently holds an allocated packet
    /// (`pkt.data != NULL` in C).
    pkt_valid: bool,
    frag_offset: usize,
    packet_obj_size: usize,
    skip_to_key: bool,
    pkt_clean: bool,
    // descrambling
    ds_span: i32,
    ds_packet_size: i32,
    ds_chunk_size: i32,
    stream_language_index: u16,
    palette_changed: bool,
    palette: [u8; AVPALETTE_SIZE],
    payload_ext_ct: usize,
    payload: [AsfPayload; 8],
    metadata: Metadata,
}

impl Default for AsfStream {
    fn default() -> Self {
        Self {
            seq: 0,
            pkt_data: Vec::new(),
            pkt_pts: AV_NOPTS_VALUE,
            pkt_dts: AV_NOPTS_VALUE,
            pkt_stream_index: 0,
            pkt_pos: -1,
            pkt_flags: PacketFlags::empty(),
            pkt_side_data: Vec::new(),
            pkt_valid: false,
            frag_offset: 0,
            packet_obj_size: 0,
            skip_to_key: false,
            pkt_clean: false,
            ds_span: 0,
            ds_packet_size: 0,
            ds_chunk_size: 0,
            stream_language_index: 0,
            palette_changed: false,
            palette: [0; AVPALETTE_SIZE],
            payload_ext_ct: 0,
            payload: [AsfPayload::default(); 8],
            metadata: Metadata::new(),
        }
    }
}

/// Fixed header fields of the File Properties Object (`ASFMainHeader`).
// Some fields are informational only (FFmpeg stores them without reading
// them back either).
#[allow(dead_code)]
#[derive(Debug, Default)]
struct AsfMainHeader {
    /// generated by client computer
    guid: Guid,
    /// in bytes; invalid if broadcasting
    file_size: u64,
    /// time of creation, in 100-nanosecond units since 1.1.1601; invalid if broadcasting
    create_time: u64,
    /// play time, in 100-nanosecond units; invalid if broadcasting
    play_time: u64,
    /// time to send file, in 100-nanosecond units; invalid if broadcasting (could be ignored)
    send_time: u64,
    /// timestamp of the first packet, in milliseconds; if nonzero - subtract from time
    preroll: u32,
    /// preroll is 64 bits - but let's just ignore it
    ignore: u32,
    /// 0x01 - broadcast, 0x02 - seekable, rest is reserved should be 0
    flags: u32,
    /// size of a data packet; invalid if broadcasting
    min_pktsize: u32,
    /// shall be the same as for min_pktsize; invalid if broadcasting
    max_pktsize: u32,
    /// bandwidth of stream in bps; should be the sum of bitrates of the individual media streams
    max_bitrate: u32,
}

/// One entry of the Simple Index Object (`ASFIndex`).
#[derive(Debug, Clone, Copy)]
struct IndexEntry {
    /// Packet timestamp in stream time base (ms).
    timestamp: i64,
    /// Absolute file position of the packet.
    pos: u64,
}

/// ASF demuxer state (`ASFContext`).
struct AsfDemuxer {
    /// conversion table from asf ID 2 AVStream ID
    asfid2avid: [i32; MAX_STREAMS],
    /// it's max number and it's not that big
    streams: Vec<AsfStream>,
    /// max number of streams, bitrate for each (for streaming)
    stream_bitrates: [u32; MAX_STREAMS],
    /// display aspect ratio per ASF stream number (container uses index 0)
    dar: [(i32, i32); MAX_STREAMS],
    /// max number of streams, language for each (RFC1766, e.g. en-US)
    stream_languages: [String; MAX_STREAMS],
    /// Streams returned by read_header, in creation order.
    out_streams: Vec<Stream>,
    /// ASF stream id ("stream number") of each entry in `out_streams`.
    out_stream_ids: Vec<usize>,
    // non streamed additionnal info
    // packet filling
    packet_size_left: i64,
    /// beginning of the first data packet
    data_offset: u64,
    /// data object offset (excl. GUID & size)
    data_object_offset: u64,
    /// size of the data object
    data_object_size: u64,
    index_read: i32,
    hdr: AsfMainHeader,
    packet_flags: u32,
    packet_property: u32,
    packet_timestamp: i64,
    packet_segsizetype: u32,
    packet_segments: i32,
    packet_seq: i64,
    packet_replic_size: i64,
    packet_key_frame: i32,
    packet_padsize: i64,
    packet_frag_offset: i64,
    packet_frag_size: i64,
    packet_frag_timestamp: i64,
    ts_is_pts: bool,
    packet_multi_size: i64,
    packet_time_delta: i64,
    packet_time_start: i64,
    packet_pos: u64,
    stream_index: i32,
    /// currently decoded stream (`ASFStream *asf_st`)
    asf_st: Option<usize>,
    no_resync_search: bool,
    export_xmp: bool,
    uses_std_ecc: i32,
    /// `AVFormatContext::packet_size`, from max_pktsize.
    packet_size: i64,
    /// Simple index entries built for `index_stream`.
    index: Vec<IndexEntry>,
    index_stream: usize,
    header_read: bool,
    /// Attached-picture packets from `WM/Picture` byte-array metadata.
    /// FFmpeg queues these via `ff_add_attached_pic()` / demuxer-attached
    /// picture plumbing; we drain them at `read_packet()` start, matching the
    /// queue-then-drain pattern used by the Ogg demuxer.
    pending_pictures: VecDeque<Packet>,
}

impl Default for AsfDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl AsfDemuxer {
    fn new() -> Self {
        Self {
            asfid2avid: [-1; MAX_STREAMS],
            streams: (0..MAX_STREAMS).map(|_| AsfStream::default()).collect(),
            stream_bitrates: [0; MAX_STREAMS],
            dar: [(0, 0); MAX_STREAMS],
            stream_languages: std::array::from_fn(|_| String::new()),
            out_streams: Vec::new(),
            out_stream_ids: Vec::new(),
            packet_size_left: 0,
            data_offset: 0,
            data_object_offset: 0,
            data_object_size: 0,
            index_read: 0,
            hdr: AsfMainHeader::default(),
            packet_flags: 0,
            packet_property: 0,
            packet_timestamp: 0,
            packet_segsizetype: 0,
            packet_segments: 0,
            packet_seq: 0,
            packet_replic_size: 0,
            packet_key_frame: 0,
            packet_padsize: 0,
            packet_frag_offset: 0,
            packet_frag_size: 0,
            packet_frag_timestamp: 0,
            ts_is_pts: false,
            packet_multi_size: 0,
            packet_time_delta: 0,
            packet_time_start: 0,
            packet_pos: 0,
            stream_index: -1,
            asf_st: None,
            no_resync_search: false,
            export_xmp: false,
            uses_std_ecc: 0,
            packet_size: 0,
            index: Vec::new(),
            index_stream: 0,
            header_read: false,
            pending_pictures: VecDeque::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

/// `ff_get_guid()`: read 16 bytes.
fn read_guid(io: &mut BufferedIo) -> Result<Guid> {
    let mut g: Guid = [0; 16];
    io.read_exact(&mut g)?;
    Ok(g)
}

/// `avio_get_str16le()`: read a NUL-terminated UTF-16LE string.
///
/// Reads at most `maxlen` bytes and writes at most `buflen - 1` characters to
/// the returned `String`.  Returns the string and the number of bytes
/// consumed (which FFmpeg uses to skip the rest of a fixed-size field).
fn read_utf16le(io: &mut BufferedIo, maxlen: usize, buflen: usize) -> Result<(String, usize)> {
    let mut out = String::new();
    let mut ret = 0usize;
    if buflen == 0 {
        return Ok((out, ret));
    }
    while ret + 1 < maxlen {
        let mut val = u32::from(io.read_u16le()?);
        ret += 2;
        if (0xD800..=0xDBFF).contains(&val) {
            // GET_UTF16: high surrogate, read the low half.
            let low = u32::from(io.read_u16le()?);
            ret += 2;
            if (0xDC00..=0xDFFF).contains(&low) {
                val = ((val - 0xD800) << 10) + (low - 0xDC00) + 0x10000;
            } else {
                break;
            }
        } else if (0xDC00..=0xDFFF).contains(&val) {
            break;
        }
        if val == 0 {
            break;
        }
        if out.len() < buflen - 1 {
            out.push(char::from_u32(val).unwrap_or('\u{FFFD}'));
        }
    }
    Ok((out, ret))
}

/// `ff_asf_filetime_to_avtime()`: Windows FILETIME (100ns since 1601) to
/// microseconds since the Unix epoch.
fn filetime_to_avtime(filetime: u64) -> i64 {
    filetime as i64 / 10 - 11_644_473_600_000_000
}

/// `ff_dict_set_timestamp()`: store a `%Y-%m-%dT%H:%M:%S.%06dZ` timestamp.
fn set_timestamp(metadata: &mut Metadata, key: &str, timestamp: i64) {
    let seconds = timestamp.div_euclid(1_000_000);
    let micros = timestamp.rem_euclid(1_000_000);
    let days = seconds.div_euclid(86400);
    let rem = seconds.rem_euclid(86400);
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    let h = rem / 3600;
    let mi = (rem % 3600) / 60;
    let s = rem % 60;
    metadata.set(
        key,
        format!("{y:04}-{m:02}-{d:02}T{h:02}:{mi:02}:{s:02}.{micros:06}Z"),
    );
}

/// `av_rescale()` with the default `AV_ROUND_NEAR_INF` rounding.
fn rescale(a: i64, b: i64, c: i64) -> i64 {
    if c <= 0 {
        return 0;
    }
    let prod = a as i128 * b as i128;
    let c = c as i128;
    let r = if prod >= 0 {
        (prod + c / 2) / c
    } else {
        (prod - c / 2) / c
    };
    r as i64
}

/// `ff_id3v2_picture_types` name lookup (same table as FFmpeg).
fn picture_type_name(index: u32) -> &'static str {
    const TYPES: [&str; 21] = [
        "Other",
        "32x32 pixels 'file icon'",
        "Other file icon",
        "Cover (front)",
        "Cover (back)",
        "Leaflet page",
        "Media (e.g. label side of CD)",
        "Lead artist/lead performer/soloist",
        "Artist/performer",
        "Conductor",
        "Band/Orchestra",
        "Composer",
        "Lyricist/text writer",
        "Recording Location",
        "During recording",
        "During performance",
        "Movie/video screen capture",
        "A bright coloured fish",
        "Illustration",
        "Band/artist logotype",
        "Publisher/Studio logotype",
    ];
    TYPES.get(index as usize).copied().unwrap_or("Other")
}

/// Map ASF `WM/Picture` MIME type to a codec id (FFmpeg `ff_id3v2_mime_tags`
/// subset relevant for attached pictures, plus common uppercase aliases).
fn asf_picture_mime_to_codec_id(mime: &str) -> Option<CodecId> {
    if mime.eq_ignore_ascii_case("image/jpeg") || mime.eq_ignore_ascii_case("image/jpg") {
        Some(CodecId::Mjpeg)
    } else if mime.eq_ignore_ascii_case("image/png") {
        Some(CodecId::Png)
    } else if mime.eq_ignore_ascii_case("image/gif") {
        Some(CodecId::Gif)
    } else if mime.eq_ignore_ascii_case("image/bmp") {
        Some(CodecId::Bmp)
    } else if mime.eq_ignore_ascii_case("image/tiff") {
        Some(CodecId::Tiff)
    } else if mime.eq_ignore_ascii_case("image/webp") {
        Some(CodecId::Webp)
    } else if mime.eq_ignore_ascii_case("image/jxl") {
        Some(CodecId::JpegXl)
    } else {
        None
    }
}

/// `get_value()`: read a scalar metadata value.
fn get_value(io: &mut BufferedIo, value_type: i64) -> Result<u64> {
    Ok(match value_type {
        ASF_BOOL => u64::from(io.read_u16le()?),
        ASF_DWORD => u64::from(io.read_u32le()?),
        ASF_QWORD => io.read_u64le()?,
        ASF_WORD => u64::from(io.read_u16le()?),
        _ => 0,
    })
}

// `get_tag` is implemented as `AsfDemuxer::get_tag()`.

// ---------------------------------------------------------------------------
// Header Object parsing (asf_read_header and friends)
// ---------------------------------------------------------------------------

impl AsfDemuxer {
    /// `get_tag()`: read one metadata tag of `len` bytes and always leave the
    /// I/O context at `off + len`.
    fn get_tag(
        &mut self,
        io: &mut BufferedIo,
        metadata: &mut Metadata,
        key: &str,
        value_type: i64,
        len: i64,
    ) -> Result<()> {
        let off = io.tell()?;
        if len < 0 {
            return Ok(());
        }
        // FFmpeg asserts (unsigned)len < (INT_MAX - 22) / 2 instead; skip the
        // tag rather than abort on a crafted length.
        if len > (i64::from(i32::MAX) - 22) / 2 {
            warn!(key, len, "ASF tag too large, skipping");
            io.seek(off + len as u64)?;
            return Ok(());
        }
        if !self.export_xmp && key.starts_with("xmp") {
            io.seek(off + len as u64)?;
            return Ok(());
        }
        let value = match value_type {
            ASF_UNICODE => read_utf16le(io, len as usize, usize::MAX)?.0,
            -1 => {
                // ASCII
                let data = io.read_bytes(len as usize)?;
                String::from_utf8_lossy(&data).into_owned()
            }
            ASF_BYTE_ARRAY => {
                // FFmpeg's ff_asf_handle_byte_array() handles WM/Picture and
                // ID3 byte arrays; everything else is logged and skipped.
                // Always restore the I/O position to the end of the value, like
                // FFmpeg's get_tag() finish path.
                let res = self.handle_byte_array(io, metadata, key, len);
                io.seek(off + len as u64)?;
                match res {
                    Ok(true) => {}
                    Ok(false) => debug!(key, len, "Unsupported byte array in tag"),
                    Err(e) => return Err(e),
                }
                return Ok(());
            }
            ASF_BOOL | ASF_DWORD | ASF_QWORD | ASF_WORD => get_value(io, value_type)?.to_string(),
            ASF_GUID => {
                debug!(key, "Unsupported GUID value in tag");
                io.seek(off + len as u64)?;
                return Ok(());
            }
            _ => {
                debug!(key, value_type, "Unsupported value type in tag");
                io.seek(off + len as u64)?;
                return Ok(());
            }
        };
        if !value.is_empty() {
            metadata.set(key, value);
        }
        io.seek(off + len as u64)?;
        Ok(())
    }

    /// `ff_asf_handle_byte_array()`: dispatch WM/Picture and ID3 byte arrays.
    /// Returns Ok(true) when handled, Ok(false) when unknown (caller logs),
    /// or Err for malformed data.
    fn handle_byte_array(
        &mut self,
        io: &mut BufferedIo,
        metadata: &mut Metadata,
        key: &str,
        len: i64,
    ) -> Result<bool> {
        if key == "WM/Picture" {
            self.read_asf_picture(io, len)?;
            Ok(true)
        } else if key == "ID3" {
            self.read_id3_byte_array(io, metadata, len)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// `asf_read_picture()` from FFmpeg's `libavformat/asf.c`.
    fn read_asf_picture(&mut self, io: &mut BufferedIo, mut len: i64) -> Result<()> {
        // type + picsize + mime + desc
        if len < 1 + 4 + 2 + 2 {
            warn!(len, "Invalid attached picture size");
            return Err(Error::InvalidData);
        }

        // picture type
        let mut picture_type = io.read_u8()? as i64;
        len -= 1;
        if !(0..21).contains(&picture_type) {
            warn!(picture_type, "Unknown attached picture type");
            picture_type = 0;
        }

        // picture data size
        let picsize = i64::from(io.read_u32le()?);
        len -= 4;

        // picture MIME type
        let (mimetype, consumed) = read_utf16le(io, len as usize, 64)?;
        len -= consumed as i64;

        let codec_id = match asf_picture_mime_to_codec_id(&mimetype) {
            Some(id) => id,
            None => {
                warn!(mimetype = %mimetype, "Unknown attached picture mimetype");
                return Ok(());
            }
        };

        if picsize >= len || (len - picsize) * 2 + 1 > i64::from(i32::MAX) {
            warn!(picsize, len, "Invalid attached picture data size");
            return Err(Error::InvalidData);
        }

        // picture description
        let desc_bytes = (len - picsize) as usize;
        let (desc, consumed) = read_utf16le(io, desc_bytes, desc_bytes * 2 + 1)?;
        let remaining = desc_bytes.saturating_sub(consumed);
        if remaining > 0 {
            io.skip(remaining as u64)?;
        }

        // picture data
        let picture_data = io.read_bytes(picsize as usize)?;

        let index = self.out_streams.len();
        let mut params = CodecParameters::new(codec_id, MediaType::Video);
        params.width = 0;
        params.height = 0;
        let mut stream = Stream::new(index, params);
        // avformat_new_stream() defaults to 1/90000 for new streams.
        stream.time_base = Rational::new(1, 90_000);
        stream
            .metadata
            .set("comment", picture_type_name(picture_type as u32));
        if !desc.is_empty() {
            stream.metadata.set("title", desc);
        }
        self.out_streams.push(stream);

        let mut pkt = Packet::new();
        pkt.data = Buffer::from_slice(&picture_data);
        pkt.stream_index = index;
        pkt.pts = 0;
        pkt.dts = 0;
        pkt.flags = PacketFlags::KEY;
        self.pending_pictures.push_back(pkt);

        Ok(())
    }

    /// `get_id3_tag()` from FFmpeg's `libavformat/asf.c`: parse ID3v2 tags
    /// from a byte-array payload and merge metadata into the current tag
    /// target. FFmpeg reads into the format context; we merge into the
    /// `metadata` target passed to `get_tag()` (file-level or per-stream,
    /// depending on the ASF metadata object context) to respect borrow
    /// constraints while keeping the parsed tags visible in the same metadata
    /// scope as neighboring ASF tags.
    fn read_id3_byte_array(
        &mut self,
        io: &mut BufferedIo,
        metadata: &mut Metadata,
        len: i64,
    ) -> Result<()> {
        if len < 0 {
            return Err(Error::InvalidData);
        }
        let data = io.read_bytes(len as usize)?;
        match oxmpeg_format::id3v2::parse_tags(&data) {
            Ok((tags, _consumed)) => {
                for tag in tags {
                    for (k, v) in tag.metadata.iter() {
                        if !k.is_empty() && !v.is_empty() {
                            metadata.set(k, v);
                        }
                    }
                    // CHAP/TOC frames are not represented in ASF demuxer
                    // chapter output here; FFmpeg's get_id3_tag would parse
                    // them, but ASF already has its own marker/chapters. The
                    // metadata merge is the parity-relevant part for ID3
                    // byte-array tags.
                }
            }
            Err(e) => {
                debug!(len, err = %e, "Failed to parse ASF ID3 byte array");
            }
        }
        Ok(())
    }

    /// `asf_read_file_properties()`.
    fn read_file_properties(&mut self, io: &mut BufferedIo, metadata: &mut Metadata) -> Result<()> {
        self.hdr.guid = read_guid(io)?;
        self.hdr.file_size = io.read_u64le()?;
        self.hdr.create_time = io.read_u64le()?;
        io.read_u64le()?; // number of packets
        self.hdr.play_time = io.read_u64le()?;
        self.hdr.send_time = io.read_u64le()?;
        self.hdr.preroll = io.read_u32le()?;
        self.hdr.ignore = io.read_u32le()?;
        self.hdr.flags = io.read_u32le()?;
        self.hdr.min_pktsize = io.read_u32le()?;
        self.hdr.max_pktsize = io.read_u32le()?;
        if self.hdr.min_pktsize >= (1u32 << 29) {
            return Err(Error::InvalidData);
        }
        self.hdr.max_bitrate = io.read_u32le()?;
        self.packet_size = i64::from(self.hdr.max_pktsize);

        set_timestamp(
            metadata,
            "creation_time",
            filetime_to_avtime(self.hdr.create_time),
        );
        Ok(())
    }

    /// `asf_read_stream_properties()`.
    fn read_stream_properties(&mut self, io: &mut BufferedIo, size: i64) -> Result<()> {
        let pos1 = io.tell()? as i64;

        let index = self.out_streams.len();
        let mut par = CodecParameters::new(CodecId::None, MediaType::Data);
        let mut st = Stream::new(index, par.clone());
        st.time_base = Rational::new(1, 1000); // 32 bit pts in ms
        let start_time = i64::from(self.hdr.preroll);

        if self.hdr.flags & 0x01 == 0 {
            // if we aren't streaming...
            let fsize = io.size().unwrap_or(0) as i64;
            let hdr_file_size = self.hdr.file_size as i64;
            if fsize <= 0
                || hdr_file_size <= 0
                || (fsize - hdr_file_size).abs() < fsize.min(hdr_file_size) / 20
            {
                st.duration = self.hdr.play_time as i64 / (10_000_000 / 1000) - start_time;
            }
        }

        let mut g = read_guid(io)?;

        let mut test_for_ext_stream_audio = false;
        let mut is_dvr_ms_audio = false;
        let mut media_type;
        if g == guid::ASF_AUDIO_STREAM {
            media_type = MediaType::Audio;
        } else if g == ASF_VIDEO_STREAM {
            media_type = MediaType::Video;
        } else if g == ASF_JFIF_MEDIA {
            media_type = MediaType::Video;
            par.codec_id = CodecId::Mjpeg;
        } else if g == guid::ASF_COMMAND_STREAM {
            media_type = MediaType::Data;
        } else if g == ASF_EXT_STREAM_EMBED_STREAM_HEADER {
            test_for_ext_stream_audio = true;
            media_type = MediaType::Data;
        } else {
            return Err(Error::InvalidData);
        }

        g = read_guid(io)?; // error correction GUID
        let _ = g;
        io.skip(8)?; // total_size
        let type_specific_size = i64::from(io.read_u32le()?);
        io.read_u32le()?;
        let stream_id = (io.read_u16le()? & 0x7f) as usize; // stream id
        // mapping of asf ID to AV stream ID
        self.asfid2avid[stream_id] = index as i32;

        io.read_u32le()?;

        if test_for_ext_stream_audio {
            g = read_guid(io)?;
            if g == ASF_EXT_STREAM_AUDIO_STREAM {
                media_type = MediaType::Audio;
                is_dvr_ms_audio = true;
                g = read_guid(io)?;
                let _ = g;
                io.read_u32le()?;
                io.read_u32le()?;
                io.read_u32le()?;
                g = read_guid(io)?;
                let _ = g;
                io.read_u32le()?;
            }
        }

        par.media_type = media_type;
        if media_type == MediaType::Audio {
            parse_wav_header(io, &mut par, type_specific_size)?;
            if is_dvr_ms_audio {
                // codec_id and codec_tag are unreliable in dvr_ms files.
                // Set them later by probing stream.
                par.codec_tag = 0;
            }
            // We have to init the frame size at some point ....
            let pos2 = io.tell()? as i64;
            if size >= pos2 + 8 - pos1 + 24 {
                let asf_st = &mut self.streams[stream_id];
                asf_st.ds_span = i32::from(io.read_u8()?);
                asf_st.ds_packet_size = i32::from(io.read_u16le()?);
                asf_st.ds_chunk_size = i32::from(io.read_u16le()?);
                io.read_u16le()?; // ds_data_size
                io.read_u8()?; // ds_silence_data
            }
            let asf_st = &mut self.streams[stream_id];
            if asf_st.ds_span > 1
                && (asf_st.ds_chunk_size == 0
                    || asf_st.ds_packet_size / asf_st.ds_chunk_size <= 1
                    || asf_st.ds_packet_size % asf_st.ds_chunk_size != 0)
            {
                asf_st.ds_span = 0; // disable descrambling
            }
        } else if media_type == MediaType::Video && size - (io.tell()? as i64 - pos1 + 24) >= 51 {
            io.read_u32le()?;
            io.read_u32le()?;
            io.read_u8()?;
            io.read_u16le()?; // size
            let size_x = i64::from(io.read_u32le()?); // size
            par.width = io.read_u32le()?;
            par.height = io.read_u32le()?;
            // not available for asf
            io.read_u16le()?; // panes
            par.bits_per_coded_sample = u32::from(io.read_u16le()?); // depth
            let tag1 = io.read_u32le()?;
            io.skip(20)?;
            if size_x > 40 {
                if size < size_x - 40 {
                    return Err(Error::InvalidData);
                }
                par.extradata = io.read_bytes((size_x - 40) as usize)?;
            }

            // Extract palette from extradata if bpp <= 8.
            // This code assumes that extradata contains only palette.
            // This is true for all paletted codecs implemented in libavcodec.
            if !par.extradata.is_empty() && par.bits_per_coded_sample <= 8 {
                let asf_st = &mut self.streams[stream_id];
                let len = par.extradata.len().min(AVPALETTE_SIZE);
                asf_st.palette[..len].copy_from_slice(&par.extradata[..len]);
                asf_st.palette_changed = true;
            }

            par.codec_tag = tag1;
            par.codec_id = tags::bmp_tag_to_codec_id(tag1);
            if tag1 == u32::from_le_bytes(*b"DVR ") {
                // issue658 contains wrong w/h and MS even puts a fake seq header
                // with wrong w/h in extradata while a correct one is in the stream.
                // maximum lameness
                par.width = 0;
                par.height = 0;
                par.extradata.clear();
            }
        }
        // avio_skip(size - (pos2 - pos1 + 24)): always lands on the object end
        // (gpos + gsize), even when the payload over-read.
        io.seek((pos1 + size - 24).max(0) as u64)?;

        st.codec_params = par;
        self.out_streams.push(st);
        self.out_stream_ids.push(stream_id);
        Ok(())
    }

    /// `asf_read_ext_stream_properties()`.
    fn read_ext_stream_properties(&mut self, io: &mut BufferedIo) -> Result<()> {
        io.read_u64le()?; // starttime
        io.read_u64le()?; // endtime
        let leak_rate = io.read_u32le()?; // leak-datarate
        io.read_u32le()?; // bucket-datasize
        io.read_u32le()?; // init-bucket-fullness
        io.read_u32le()?; // alt-leak-datarate
        io.read_u32le()?; // alt-bucket-datasize
        io.read_u32le()?; // alt-init-bucket-fullness
        io.read_u32le()?; // max-object-size
        io.read_u32le()?; // flags (reliable,seekable,no_cleanpoints?,resend-live-cleanpoints, rest of bits reserved)
        let stream_num = io.read_u16le()? as usize; // stream-num

        let stream_languageid_index = io.read_u16le()?; // stream-language-id-index
        if stream_num < MAX_STREAMS {
            self.streams[stream_num].stream_language_index = stream_languageid_index;
        }

        io.read_u64le()?; // avg frametime in 100ns units
        let stream_ct = io.read_u16le()?; // stream-name-count
        let payload_ext_ct = io.read_u16le()?; // payload-extension-system-count

        if stream_num < MAX_STREAMS {
            self.stream_bitrates[stream_num] = leak_rate;
            self.streams[stream_num].payload_ext_ct = 0;
        }

        for _ in 0..stream_ct {
            io.read_u16le()?;
            let ext_len = io.read_u16le()?;
            io.skip(u64::from(ext_len))?;
        }

        for i in 0..payload_ext_ct {
            let g = read_guid(io)?;
            let size = io.read_u16le()?;
            let ext_len = io.read_u32le()?;
            io.skip(u64::from(ext_len))?;
            if stream_num < MAX_STREAMS && usize::from(i) < self.streams[stream_num].payload.len() {
                let payload = &mut self.streams[stream_num].payload[usize::from(i)];
                payload.payload_type = g[0];
                payload.size = size;
                debug!(payload_type = g[0], size, "ASF payload extension");
                self.streams[stream_num].payload_ext_ct += 1;
            }
        }
        Ok(())
    }

    /// `asf_read_content_desc()`.
    fn read_content_desc(&mut self, io: &mut BufferedIo, metadata: &mut Metadata) -> Result<()> {
        let len1 = io.read_u16le()?;
        let len2 = io.read_u16le()?;
        let len3 = io.read_u16le()?;
        let len4 = io.read_u16le()?;
        let len5 = io.read_u16le()?;
        self.get_tag(io, metadata, "title", ASF_UNICODE, i64::from(len1))?;
        self.get_tag(io, metadata, "author", ASF_UNICODE, i64::from(len2))?;
        self.get_tag(io, metadata, "copyright", ASF_UNICODE, i64::from(len3))?;
        self.get_tag(io, metadata, "comment", ASF_UNICODE, i64::from(len4))?;
        io.skip(u64::from(len5))?;
        Ok(())
    }

    /// `asf_read_ext_content_desc()`.
    fn read_ext_content_desc(
        &mut self,
        io: &mut BufferedIo,
        metadata: &mut Metadata,
    ) -> Result<()> {
        let desc_count = io.read_u16le()?;
        for _ in 0..desc_count {
            let mut name_len = io.read_u16le()? as usize;
            if !name_len.is_multiple_of(2) {
                // must be even, broken lavf versions wrote len-1
                name_len += 1;
            }
            let (name, ret) = read_utf16le(io, name_len, 1024)?;
            if ret < name_len {
                io.skip((name_len - ret) as u64)?;
            }
            let mut value_type = i64::from(io.read_u16le()?);
            let mut value_len = i64::from(io.read_u16le()?);
            if value_type == ASF_UNICODE && value_len % 2 != 0 {
                value_len += 1;
            }
            // size of type 2 (BOOL) is 32bit for "Extended Content Description Object"
            // but 16 bit for "Metadata Object" and "Metadata Library Object"
            if value_type == ASF_BOOL {
                value_type = ASF_DWORD;
            }
            // My sample has that stream set to 0 maybe that mean the container.
            // ASF stream count starts at 1. I am using 0 to the container value
            // since it's unused.
            if name == "AspectRatioX" {
                self.dar[0].0 = get_value(io, value_type)? as i32;
            } else if name == "AspectRatioY" {
                self.dar[0].1 = get_value(io, value_type)? as i32;
            } else {
                self.get_tag(io, metadata, &name, value_type, value_len)?;
            }
        }
        Ok(())
    }

    /// `asf_read_language_list()`.
    fn read_language_list(&mut self, io: &mut BufferedIo) -> Result<()> {
        let stream_count = io.read_u16le()?;
        for j in 0..stream_count {
            let lang_len = usize::from(io.read_u8()?);
            let (lang, ret) = read_utf16le(io, lang_len, 6)?;
            if ret < lang_len {
                io.skip((lang_len - ret) as u64)?;
            }
            if usize::from(j) < MAX_STREAMS {
                self.stream_languages[usize::from(j)] = lang;
            }
        }
        Ok(())
    }

    /// `asf_read_metadata()`: Metadata Object and Metadata Library Object.
    fn read_metadata(&mut self, io: &mut BufferedIo, metadata: &mut Metadata) -> Result<()> {
        let n = io.read_u16le()?;
        for _ in 0..n {
            io.read_u16le()?; // lang_list_index
            let stream_num = io.read_u16le()?;
            let name_len_utf16 = io.read_u16le()?;
            let value_type = i64::from(io.read_u16le()?); // value_type
            let value_len = io.read_u32le()?;

            let (name, ret) = read_utf16le(io, usize::from(name_len_utf16), usize::MAX)?;
            if ret < usize::from(name_len_utf16) {
                io.skip((usize::from(name_len_utf16) - ret) as u64)?;
            }
            trace!(
                stream_num,
                name_len_utf16, value_type, value_len, name, "ASF metadata entry"
            );

            if name == "AspectRatioX" {
                let aspect_x = get_value(io, value_type)? as i32;
                if (stream_num as usize) < MAX_STREAMS {
                    self.dar[stream_num as usize].0 = aspect_x;
                }
            } else if name == "AspectRatioY" {
                let aspect_y = get_value(io, value_type)? as i32;
                if (stream_num as usize) < MAX_STREAMS {
                    self.dar[stream_num as usize].1 = aspect_y;
                }
            } else if stream_num > 0 && usize::from(stream_num) < MAX_STREAMS {
                let mut stream_meta =
                    std::mem::take(&mut self.streams[usize::from(stream_num)].metadata);
                self.get_tag(
                    io,
                    &mut stream_meta,
                    &name,
                    value_type,
                    i64::from(value_len),
                )?;
                self.streams[usize::from(stream_num)].metadata = stream_meta;
            } else {
                self.get_tag(io, metadata, &name, value_type, i64::from(value_len))?;
            }
        }
        Ok(())
    }

    /// `asf_read_marker()`: markers become chapters.
    fn read_marker(&mut self, io: &mut BufferedIo, chapters: &mut Vec<Chapter>) -> Result<()> {
        io.read_u64le()?; // reserved 16 bytes
        io.read_u64le()?; // ...
        let count = io.read_u32le()?; // markers count
        io.read_u16le()?; // reserved 2 bytes
        let name_len = io.read_u16le()?; // name length
        io.skip(u64::from(name_len))?;

        for i in 0..count {
            io.read_u64le()?; // offset, 8 bytes
            let pres_time = io.read_u64le()? as i64; // presentation time
            let pres_time = pres_time.saturating_sub(i64::from(self.hdr.preroll) * 10000);
            io.read_u16le()?; // entry length
            io.read_u32le()?; // send time
            io.read_u32le()?; // flags
            let name_len = io.read_u32le()?; // name length
            let (name, ret) = read_utf16le(io, (name_len as usize) * 2, 1024)?;
            if ret < name_len as usize {
                io.skip((name_len as usize - ret) as u64)?;
            }
            let mut meta = Metadata::new();
            if !name.is_empty() {
                meta.set("title", name);
            }
            chapters.push(Chapter {
                id: i64::from(i),
                time_base: Rational::new(1, 10_000_000),
                start: pres_time,
                end: AV_NOPTS_VALUE,
                metadata: meta,
            });
        }
        Ok(())
    }
}

/// `ff_get_wav_header()` from `libavformat/riffdec.c`.
fn parse_wav_header(io: &mut BufferedIo, par: &mut CodecParameters, size: i64) -> Result<()> {
    if size < 14 {
        return Err(Error::InvalidData);
    }
    par.channel_layout = ChannelLayout::unspec(0);
    par.media_type = MediaType::Audio;

    let mut channels = 0u32;
    let id = io.read_u16le()?;
    if id != 0x0165 {
        channels = u32::from(io.read_u16le()?);
        par.sample_rate = io.read_u32le()?;
        par.bit_rate = i64::from(io.read_u32le()?) * 8;
        par.block_align = u32::from(io.read_u16le()?);
    }
    let mut size = size;
    if size == 14 {
        // We're dealing with plain vanilla WAVEFORMAT
        par.bits_per_coded_sample = 8;
    } else {
        par.bits_per_coded_sample = u32::from(io.read_u16le()?);
    }
    if id == 0xFFFE {
        par.codec_tag = 0;
    } else {
        par.codec_tag = u32::from(id);
        par.codec_id = tags::wav_tag_to_codec_id(id, par.bits_per_coded_sample);
    }
    if size >= 18 && id != 0x0165 {
        // We're obviously dealing with WAVEFORMATEX
        let mut cb_size = i64::from(io.read_u16le()?); // cbSize
        size -= 18;
        cb_size = size.min(cb_size);
        if cb_size >= 22 && id == 0xFFFE {
            // WAVEFORMATEXTENSIBLE: parse_waveformatex()
            let bps = u32::from(io.read_u16le()?);
            if bps != 0 {
                par.bits_per_coded_sample = bps;
            }
            let channel_mask = io.read_u32le()?; // dwChannelMask
            par.channel_layout = ChannelLayout::from_wav_channel_mask(channel_mask);
            let sub_format = read_guid(io)?;
            // FF_MEDIASUBTYPE_BASE_GUID: {00000000-0000-0010-8000-00aa00389b71}
            const MEDIASUBTYPE_BASE_GUID: [u8; 12] = [
                0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
            ];
            if sub_format[4..] == MEDIASUBTYPE_BASE_GUID {
                par.codec_tag = u32::from_le_bytes([
                    sub_format[0],
                    sub_format[1],
                    sub_format[2],
                    sub_format[3],
                ]);
                par.codec_id =
                    tags::wav_tag_to_codec_id(par.codec_tag as u16, par.bits_per_coded_sample);
            } else {
                // ff_codec_guid_get_id(ff_codec_wav_guids, subformat)
                par.codec_id = CodecId::None;
                warn!("ASF: unknown audio subformat GUID");
            }
            cb_size -= 22;
            size -= 22;
        } else if cb_size >= 12 && id == 0x1610 {
            // HEAACWAVEFORMAT
            let w_payload_type = io.read_u16le()?;
            if w_payload_type == 3 {
                par.codec_id = CodecId::Aac;
            }
            io.skip(2)?; // wAudioProfileLevelIndication
            let w_struct_type = io.read_u16le()?;
            if w_struct_type != 0 {
                return Err(Error::PatchwelcomeNotImplemented);
            }
            io.skip(2)?; // wReserved1
            io.skip(4)?; // dwReserved2
            cb_size -= 12;
            size -= 12;
        }
        if cb_size > 0 {
            par.extradata = io.read_bytes(cb_size as usize)?;
            size -= cb_size;
        }
        // It is possible for the chunk to contain garbage at the end
        if size > 0 {
            io.skip(size as u64)?;
        }
    } else if id == 0x0165 && size >= 32 {
        // XMA: unsupported codec, but the payload is consumed like FFmpeg does.
        size -= 4;
        par.extradata = io.read_bytes(size as usize)?;
        channels = 0;
        par.bit_rate = 0;
        if par.extradata.len() < 8 {
            return Err(Error::InvalidData);
        }
        // par->sample_rate = AV_RL32(par->extradata + 12);
        if par.extradata.len() >= 16 {
            par.sample_rate = u32::from_le_bytes([
                par.extradata[12],
                par.extradata[13],
                par.extradata[14],
                par.extradata[15],
            ]);
        }
        let nb_streams = u16::from_le_bytes([par.extradata[4], par.extradata[5]]) as usize;
        if par.extradata.len() < 8 + nb_streams * 20 {
            return Err(Error::InvalidData);
        }
        for i in 0..nb_streams {
            channels += u32::from(par.extradata[8 + i * 20 + 17]);
        }
    }

    if par.sample_rate == 0 {
        return Err(Error::InvalidData);
    }
    // ignore WAVEFORMATEXTENSIBLE layout if different from channel count
    if par.channel_layout.nb_channels != channels as i32 {
        par.channel_layout = ChannelLayout::unspec(channels as i32);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Packet parsing (asf_get_packet / asf_read_frame_header / asf_parse_packet)
// ---------------------------------------------------------------------------

/// `DO_2BITS()`: read a field whose width is encoded in two flag bits.
macro_rules! do_2bits {
    ($io:expr, $bits:expr, $var:expr, $defval:expr, $rsize:expr) => {{
        match ($bits) & 3 {
            3 => {
                $var = i64::from($io.read_u32le()?);
                $rsize += 4;
            }
            2 => {
                $var = i64::from($io.read_u16le()?);
                $rsize += 2;
            }
            1 => {
                $var = i64::from($io.read_u8()?);
                $rsize += 1;
            }
            _ => {
                $var = $defval;
            }
        }
    }};
}

/// Result of parsing inside one ASF packet.
enum ParseOutcome {
    /// A completed media packet.
    Packet(Packet),
    /// The current ASF packet is exhausted; load the next one.
    MoreData,
}

impl AsfDemuxer {
    /// `asf_get_packet()`: load one ASF data packet header.
    fn get_packet(&mut self, io: &mut BufferedIo) -> Result<()> {
        let mut rsize: i64 = 8;

        if self.uses_std_ecc > 0 {
            // if we do not know packet size, allow skipping up to 32 kB
            let mut off = if self.no_resync_search { 3 } else { 32768 };
            let mut c = -1i32;
            let mut d = -1i32;
            let mut e = -1i32;
            while off > 0 {
                off -= 1;
                c = d;
                d = e;
                e = i32::from(io.read_u8()?);
                if c == 0x82 && d == 0 && e == 0 {
                    break;
                }
            }

            if c != 0x82 {
                warn!("ff asf bad header {c:x} at:{}", io.tell()?);
            }
            if (c & 0x8f) == 0x82 {
                if d != 0 || e != 0 {
                    warn!("ff asf bad non zero");
                    return Err(Error::InvalidData);
                }
                c = i32::from(io.read_u8()?);
                d = i32::from(io.read_u8()?);
                rsize += 3;
            } else {
                let pos = io.tell()?;
                io.seek(pos - 1)?; // FIXME
            }
            self.packet_flags = c as u32;
            self.packet_property = d as u32;
        } else {
            let mut c = i32::from(io.read_u8()?);
            if c & 0x80 != 0 {
                rsize += 1;
                if c & 0x60 == 0 {
                    let d0 = i32::from(io.read_u8()?);
                    let e0 = i32::from(io.read_u8()?);
                    let target = io.tell()? as i64 + i64::from(c & 0xF) - 2;
                    if target < 0 {
                        return Err(Error::InvalidData);
                    }
                    io.seek(target as u64)?;
                    rsize += i64::from(c & 0xF);
                    if c != 0x82 {
                        warn!("Invalid ECC byte");
                    }
                    if self.uses_std_ecc == 0 {
                        self.uses_std_ecc = if c == 0x82 && d0 == 0 && e0 == 0 {
                            1
                        } else {
                            -1
                        };
                    }
                } else if c != 0x82 {
                    warn!("Invalid ECC byte");
                }
                c = i32::from(io.read_u8()?);
            } else {
                self.uses_std_ecc = -1;
            }
            let d = i32::from(io.read_u8()?);
            self.packet_flags = c as u32;
            self.packet_property = d as u32;
        }

        let packet_length: i64;
        let mut padsize: i64;
        do_2bits!(
            io,
            self.packet_flags >> 5,
            packet_length,
            self.packet_size,
            rsize
        );
        let sequence: i64;
        do_2bits!(io, self.packet_flags >> 1, sequence, 0, rsize); // sequence ignored
        let _ = sequence;
        do_2bits!(io, self.packet_flags >> 3, padsize, 0, rsize); // padding length

        // the following checks prevent overflows and infinite loops
        if packet_length <= 0 || packet_length >= (1 << 29) {
            warn!("invalid packet_length {packet_length} at:{}", io.tell()?);
            return Err(Error::InvalidData);
        }
        if padsize >= packet_length {
            warn!("invalid padsize {padsize} at:{}", io.tell()?);
            return Err(Error::InvalidData);
        }

        self.packet_timestamp = i64::from(io.read_u32le()?);
        io.read_u16le()?; // duration
        // rsize has at least 11 bytes which have to be present

        if self.packet_flags & 0x01 != 0 {
            self.packet_segsizetype = u32::from(io.read_u8()?);
            rsize += 1;
            self.packet_segments = (self.packet_segsizetype & 0x3f) as i32;
        } else {
            self.packet_segments = 1;
            self.packet_segsizetype = 0x80;
        }
        if rsize > packet_length - padsize {
            self.packet_size_left = 0;
            warn!(
                "invalid packet header length {rsize} for pktlen {packet_length}-{padsize} at {}",
                io.tell()?
            );
            return Err(Error::InvalidData);
        }
        self.packet_size_left = packet_length - padsize - rsize;
        if packet_length < i64::from(self.hdr.min_pktsize) {
            padsize += i64::from(self.hdr.min_pktsize) - packet_length;
        }
        self.packet_padsize = padsize;
        trace!(
            size = self.packet_size,
            padsize = self.packet_padsize,
            left = self.packet_size_left,
            "ASF packet"
        );
        Ok(())
    }

    /// `asf_read_frame_header()`: parse one payload header.
    fn read_frame_header(&mut self, io: &mut BufferedIo) -> Result<()> {
        let mut rsize: i64 = 1;
        let num = io.read_u8()?;
        self.packet_segments -= 1;
        self.packet_key_frame = i32::from(num >> 7);
        self.stream_index = self.asfid2avid[usize::from(num & 0x7f)];
        let asfst = usize::from(num & 0x7f);
        // sequence should be ignored!
        do_2bits!(io, self.packet_property >> 4, self.packet_seq, 0, rsize);
        do_2bits!(
            io,
            self.packet_property >> 2,
            self.packet_frag_offset,
            0,
            rsize
        );
        do_2bits!(io, self.packet_property, self.packet_replic_size, 0, rsize);
        trace!(
            key = self.packet_key_frame,
            stream = self.stream_index,
            seq = self.packet_seq,
            offset = self.packet_frag_offset,
            replic_size = self.packet_replic_size,
            num,
            packet_property = self.packet_property,
            "ASF frame header"
        );
        if rsize + self.packet_replic_size > self.packet_size_left {
            warn!(
                replic_size = self.packet_replic_size,
                "packet_replic_size is invalid"
            );
            return Err(Error::InvalidData);
        }
        if self.packet_replic_size >= 8 {
            let end = io.tell()? as i64 + self.packet_replic_size;
            let obj_size = i64::from(io.read_u32le()?);
            self.streams[asfst].packet_obj_size = obj_size.max(0) as usize;
            if !(0..(1 << 24)).contains(&obj_size) {
                warn!("packet_obj_size {obj_size} invalid");
                self.streams[asfst].packet_obj_size = 0;
                return Err(Error::InvalidData);
            }
            self.packet_frag_timestamp = i64::from(io.read_u32le()?); // timestamp

            let payload_ext_ct = self.streams[asfst].payload_ext_ct;
            let payloads = self.streams[asfst].payload;
            for i in 0..payload_ext_ct.min(payloads.len()) {
                let p = payloads[i];
                let mut size = i64::from(p.size);
                if p.size == 0xFFFF {
                    size = i64::from(io.read_u16le()?);
                }
                let payend = io.tell()? as i64 + size;
                if payend > end {
                    warn!("too long payload");
                    break;
                }
                match p.payload_type {
                    0x50 => {
                        // duration = avio_rl16(pb);
                    }
                    0x54 => {
                        let aspect_num = u32::from(io.read_u8()?);
                        let aspect_den = u32::from(io.read_u8()?);
                        if aspect_num > 0 && aspect_den > 0 && self.stream_index >= 0 {
                            let si = self.stream_index as usize;
                            if si < self.out_streams.len() {
                                self.out_streams[si].sample_aspect_ratio =
                                    Rational::new(aspect_num as i32, aspect_den as i32);
                            }
                        }
                    }
                    0x2A => {
                        io.skip(8)?;
                        let ts0 = io.read_u64le()? as i64;
                        let _ts1 = io.read_u64le()?;
                        if ts0 != -1 {
                            self.packet_frag_timestamp = ts0 / 10000;
                        } else {
                            self.packet_frag_timestamp = AV_NOPTS_VALUE;
                        }
                        self.ts_is_pts = true;
                    }
                    0x5B | 0xB7 | 0xCC | 0xC0 | 0xA0 => {
                        // unknown
                    }
                    _ => {}
                }
                io.seek(payend as u64)?;
            }

            io.seek(end as u64)?;
            rsize += self.packet_replic_size; // FIXME - check validity
        } else if self.packet_replic_size == 1 {
            // multipacket - frag_offset is beginning timestamp
            self.packet_time_start = self.packet_frag_offset;
            self.packet_frag_offset = 0;
            self.packet_frag_timestamp = self.packet_timestamp;

            self.packet_time_delta = i64::from(io.read_u8()?);
            rsize += 1;
        } else if self.packet_replic_size != 0 {
            warn!(
                replic_size = self.packet_replic_size,
                "unexpected packet_replic_size"
            );
            return Err(Error::InvalidData);
        }
        if self.packet_flags & 0x01 != 0 {
            do_2bits!(
                io,
                self.packet_segsizetype >> 6,
                self.packet_frag_size,
                0,
                rsize
            ); // 0 is illegal
            if rsize > self.packet_size_left {
                warn!("packet_replic_size is invalid");
                return Err(Error::InvalidData);
            } else if self.packet_frag_size > self.packet_size_left - rsize {
                if self.packet_frag_size > self.packet_size_left - rsize + self.packet_padsize {
                    warn!(
                        frag_size = self.packet_frag_size,
                        size_left = self.packet_size_left,
                        rsize,
                        padsize = self.packet_padsize,
                        "packet_frag_size is invalid"
                    );
                    return Err(Error::InvalidData);
                } else {
                    let diff = self.packet_frag_size - (self.packet_size_left - rsize);
                    self.packet_size_left += diff;
                    self.packet_padsize -= diff;
                }
            }
        } else {
            self.packet_frag_size = self.packet_size_left - rsize;
        }
        if self.packet_replic_size == 1 {
            self.packet_multi_size = self.packet_frag_size;
            if self.packet_multi_size > self.packet_size_left {
                return Err(Error::InvalidData);
            }
        }
        self.packet_size_left -= rsize;

        Ok(())
    }

    /// `asf_parse_packet()`: assemble media packets from loaded ASF packets.
    fn parse_packet(&mut self, io: &mut BufferedIo) -> Result<ParseOutcome> {
        loop {
            if self.packet_size_left < FRAME_HEADER_SIZE
                || (self.packet_segments < 1 && self.packet_time_start == 0)
            {
                let ret = self.packet_size_left + self.packet_padsize;
                if self.packet_size_left != 0 && self.packet_size_left < FRAME_HEADER_SIZE {
                    warn!("Skip due to FRAME_HEADER_SIZE");
                }
                // fail safe
                if ret > 0 {
                    io.skip(ret as u64)?;
                }
                self.packet_pos = io.tell()?;
                if self.data_object_size != u64::MAX
                    && self.packet_pos.saturating_sub(self.data_object_offset)
                        >= self.data_object_size
                {
                    return Err(Error::Eof); // Do not exceed the size of the data object
                }
                return Ok(ParseOutcome::MoreData);
            }
            if self.packet_time_start == 0 {
                if self.read_frame_header(io).is_err() {
                    self.packet_time_start = 0;
                    self.packet_segments = 0;
                    continue;
                }
                let discard = self
                    .out_streams
                    .get(self.stream_index.max(0) as usize)
                    .map(|st| st.discard)
                    .unwrap_or(Discard::Default);
                let skip_to_key = self
                    .asf_st
                    .map(|idx| self.streams[idx].skip_to_key)
                    .unwrap_or(false);
                if self.stream_index < 0
                    || discard >= Discard::All
                    || (self.packet_key_frame == 0 && (discard >= Discard::NonKey || skip_to_key))
                {
                    self.packet_time_start = 0;
                    // unhandled packet (should not happen)
                    if self.packet_frag_size > 0 {
                        io.skip(self.packet_frag_size as u64)?;
                    }
                    self.packet_size_left -= self.packet_frag_size;
                    if self.stream_index < 0 {
                        debug!(
                            frag_size = self.packet_frag_size,
                            "ff asf skip (unknown stream)"
                        );
                    }
                    continue;
                }
                // asf->asf_st = &asf->streams[s->streams[asf->stream_index]->id]
                let asf_id = self.out_stream_ids[self.stream_index as usize];
                self.asf_st = Some(asf_id);
                if self.packet_frag_offset == 0 {
                    self.streams[asf_id].skip_to_key = false;
                }
            }
            let asf_st_idx = self.asf_st.ok_or(Error::Bug)?;

            if self.streams[asf_st_idx].frag_offset == 0 && self.packet_frag_offset != 0 {
                trace!(
                    stream = self.stream_index,
                    expected = self.streams[asf_st_idx].frag_offset,
                    got = self.packet_frag_offset,
                    "skipping asf data pkt with fragment offset"
                );
                if self.packet_frag_size > 0 {
                    io.skip(self.packet_frag_size as u64)?;
                }
                self.packet_size_left -= self.packet_frag_size;
                continue;
            }

            if self.packet_replic_size == 1 {
                // frag_offset is here used as the beginning timestamp
                self.packet_frag_timestamp = self.packet_time_start;
                self.packet_time_start += self.packet_time_delta;
                let obj_size = i64::from(io.read_u8()?);
                self.streams[asf_st_idx].packet_obj_size = obj_size.max(0) as usize;
                self.packet_frag_size = obj_size;
                self.packet_size_left -= 1;
                self.packet_multi_size -= 1;
                if self.packet_multi_size < self.streams[asf_st_idx].packet_obj_size as i64 {
                    self.packet_time_start = 0;
                    if self.packet_multi_size > 0 {
                        io.skip(self.packet_multi_size as u64)?;
                    }
                    self.packet_size_left -= self.packet_multi_size;
                    continue;
                }
                self.packet_multi_size -= self.streams[asf_st_idx].packet_obj_size as i64;
            }

            {
                let frag_size = self.packet_frag_size.max(0) as usize;
                let st = &mut self.streams[asf_st_idx];
                if !st.pkt_valid
                    || st.pkt_data.len() != st.packet_obj_size
                    || st.frag_offset + frag_size > st.pkt_data.len()
                {
                    if st.pkt_valid {
                        debug!(
                            old = st.pkt_data.len(),
                            new = st.packet_obj_size,
                            "freeing incomplete packet"
                        );
                        st.frag_offset = 0;
                        st.pkt_valid = false;
                        st.pkt_data.clear();
                        st.pkt_side_data.clear();
                    }
                    // new packet
                    st.pkt_data = vec![0u8; st.packet_obj_size];
                    st.pkt_valid = true;
                    st.seq = self.packet_seq;
                    if self.packet_frag_timestamp != AV_NOPTS_VALUE {
                        if self.ts_is_pts {
                            st.pkt_pts = self.packet_frag_timestamp - i64::from(self.hdr.preroll);
                        } else {
                            st.pkt_dts = self.packet_frag_timestamp - i64::from(self.hdr.preroll);
                        }
                    }
                    st.pkt_stream_index = self.stream_index.max(0) as usize;
                    st.pkt_pos = self.packet_pos as i64;
                    st.pkt_clean = false;
                    if st.palette_changed {
                        st.pkt_side_data.push(PacketSideData {
                            data_type: PacketSideDataType::Palette,
                            data: st.palette.to_vec(),
                        });
                        st.palette_changed = false;
                    }
                    trace!(
                        stream = self.stream_index,
                        key = self.packet_key_frame,
                        seq = st.seq,
                        size = st.packet_obj_size,
                        "new ASF packet"
                    );
                    let is_audio = self.out_streams[st.pkt_stream_index]
                        .codec_params
                        .media_type
                        == MediaType::Audio;
                    if is_audio {
                        self.packet_key_frame = 1;
                    }
                    if self.packet_key_frame != 0 {
                        st.pkt_flags |= PacketFlags::KEY;
                    }
                }
            }

            // read data
            trace!(
                os = self.streams[asf_st_idx].pkt_data.len(),
                frag_offset = self.packet_frag_offset,
                stream_frag_offset = self.streams[asf_st_idx].frag_offset,
                frag_size = self.packet_frag_size,
                "READ ASF PACKET"
            );
            self.packet_size_left -= self.packet_frag_size;
            if self.packet_size_left < 0 {
                continue;
            }

            let offset = self.packet_frag_offset.max(0) as usize;
            let frag_size = self.packet_frag_size.max(0) as usize;
            {
                let st = &self.streams[asf_st_idx];
                if offset >= st.pkt_data.len() || frag_size > st.pkt_data.len() - offset {
                    warn!(
                        offset = self.packet_frag_offset,
                        frag_size = self.packet_frag_size,
                        size = st.pkt_data.len(),
                        "packet fragment position invalid"
                    );
                    continue;
                }
            }

            if self.packet_frag_offset != self.streams[asf_st_idx].frag_offset as i64
                && !self.streams[asf_st_idx].pkt_clean
            {
                let st = &mut self.streams[asf_st_idx];
                st.pkt_data[st.frag_offset..].fill(0);
                st.pkt_clean = true;
            }

            let read = io.read_up_to(frag_size)?;
            let mut read_len = read.len();
            {
                let st = &mut self.streams[asf_st_idx];
                if read_len != frag_size {
                    if offset + read_len == 0 {
                        return Err(Error::Eof);
                    }
                    if st.ds_span > 1 {
                        // scrambling, we can either drop it completely or fill the remainder
                        // TODO: should we fill the whole packet instead of just the current
                        // fragment?
                        read_len = frag_size;
                    } else {
                        // no scrambling, so we can return partial packets
                        st.pkt_data.truncate(offset + read_len);
                    }
                }
                let copy_end = (offset + read_len).min(st.pkt_data.len());
                let from_read = (copy_end - offset).min(read.len());
                st.pkt_data[offset..offset + from_read].copy_from_slice(&read[..from_read]);
                // The scrambling path can claim more bytes than avio_read()
                // returned; FFmpeg has them in place already, so fill the
                // remainder with zeros.
                st.pkt_data[offset + from_read..copy_end].fill(0);
                st.frag_offset += read_len;

                // test if whole packet is read
                if st.frag_offset == st.pkt_data.len() {
                    // workaround for macroshit radio DVR-MS files
                    if self.out_streams[st.pkt_stream_index].codec_params.codec_id
                        == CodecId::Mpeg2video
                        && st.pkt_data.len() > 100
                        && st.pkt_data.iter().all(|&b| b == 0)
                    {
                        debug!("discarding ms fart");
                        st.frag_offset = 0;
                        st.pkt_valid = false;
                        st.pkt_data.clear();
                        st.pkt_side_data.clear();
                        continue;
                    }

                    // return packet
                    let data = if st.ds_span > 1 {
                        if st.pkt_data.len() != st.ds_packet_size as usize * st.ds_span as usize {
                            warn!(
                                pkt_size = st.pkt_data.len(),
                                ds_packet_size = st.ds_packet_size,
                                ds_span = st.ds_span,
                                "pkt.size != ds_packet_size * ds_span"
                            );
                            st.pkt_data.clone()
                        } else {
                            // packet descrambling
                            let chunk = st.ds_chunk_size as usize;
                            let span = st.ds_span as usize;
                            let ds_size = st.ds_packet_size as usize;
                            let mut newdata = vec![0u8; st.pkt_data.len()];
                            let mut pos = 0;
                            while pos < st.pkt_data.len() {
                                let off = pos / chunk;
                                let row = off / span;
                                let col = off % span;
                                let idx = row + col * ds_size / chunk;
                                if pos + chunk > st.pkt_data.len()
                                    || (idx + 1) * chunk > st.pkt_data.len()
                                {
                                    break;
                                }
                                newdata[pos..pos + chunk]
                                    .copy_from_slice(&st.pkt_data[idx * chunk..(idx + 1) * chunk]);
                                pos += chunk;
                            }
                            newdata
                        }
                    } else {
                        std::mem::take(&mut st.pkt_data)
                    };

                    let mut pkt = Packet::new();
                    pkt.data = Buffer::from_slice(&data);
                    pkt.pts = st.pkt_pts;
                    pkt.dts = st.pkt_dts;
                    pkt.stream_index = st.pkt_stream_index;
                    pkt.pos = st.pkt_pos;
                    pkt.flags = st.pkt_flags;
                    pkt.side_data = std::mem::take(&mut st.pkt_side_data);
                    // avformat's compute_pkt_fields() fills a missing pts with
                    // the dts for streams without reordering; do it here
                    // because oxmpeg has no equivalent post-processing step.
                    if pkt.pts == AV_NOPTS_VALUE && pkt.dts != AV_NOPTS_VALUE {
                        pkt.pts = pkt.dts;
                    }
                    st.frag_offset = 0;
                    st.pkt_valid = false;
                    st.pkt_pts = AV_NOPTS_VALUE;
                    st.pkt_dts = AV_NOPTS_VALUE;
                    st.pkt_flags = PacketFlags::empty();
                    return Ok(ParseOutcome::Packet(pkt));
                }
            }
        }
    }

    /// `asf_reset_header()`.
    fn reset_header(&mut self) {
        self.packet_size_left = 0;
        self.packet_flags = 0;
        self.packet_property = 0;
        self.packet_timestamp = 0;
        self.packet_segsizetype = 0;
        self.packet_segments = 0;
        self.packet_seq = 0;
        self.packet_replic_size = 0;
        self.packet_key_frame = 0;
        self.packet_padsize = 0;
        self.packet_frag_offset = 0;
        self.packet_frag_size = 0;
        self.packet_frag_timestamp = 0;
        self.packet_multi_size = 0;
        self.packet_time_delta = 0;
        self.packet_time_start = 0;
        for st in &mut self.streams {
            st.pkt_valid = false;
            st.pkt_data.clear();
            st.pkt_side_data.clear();
            st.packet_obj_size = 0;
            st.frag_offset = 0;
            st.seq = 0;
        }
        self.asf_st = None;
    }

    /// `skip_to_key()`.
    fn skip_to_key(&mut self) {
        for i in 0..MAX_STREAMS {
            let j = self.asfid2avid[i];
            if j < 0 || self.out_streams[j as usize].codec_params.media_type != MediaType::Video {
                continue;
            }
            self.streams[i].skip_to_key = true;
        }
    }

    /// `asf_build_simple_index()`: read the Simple Index Object that follows
    /// the Data Object and fill the seek index.
    fn build_simple_index(&mut self, io: &mut BufferedIo, stream_index: usize) -> Result<()> {
        let current_pos = io.tell()?;
        let result = self.build_simple_index_inner(io, stream_index);
        io.seek(current_pos)?;
        result
    }

    fn build_simple_index_inner(&mut self, io: &mut BufferedIo, stream_index: usize) -> Result<()> {
        io.seek(self.data_object_offset + self.data_object_size)?;

        let mut g = read_guid(io)?;
        // the data object can be followed by other top-level objects,
        // skip them until the simple index object is reached
        while g != ASF_SIMPLE_INDEX_HEADER {
            let gsize = io.read_u64le()? as i64;
            if gsize < 24 {
                return Err(Error::InvalidData);
            }
            io.skip((gsize - 24) as u64)?;
            g = read_guid(io)?;
        }

        let _gsize = io.read_u64le()?;
        let _file_id = read_guid(io)?;
        let itime = io.read_u64le()? as i64;
        let _pct = io.read_u32le()?;
        let ict = io.read_u32le()?;
        debug!(itime, ict, "ASF simple index");

        self.index.clear();
        self.index_stream = stream_index;
        let mut last_pos: i64 = -1;
        for i in 0..ict {
            let pktnum = io.read_u32le()?;
            let _pktct = io.read_u16le()?;
            let pos = self.data_offset as i64 + self.packet_size * i64::from(pktnum);
            let index_pts = rescale(itime, i64::from(i), 10000)
                .saturating_sub(i64::from(self.hdr.preroll))
                .max(0);

            if pos != last_pos {
                trace!(pktnum, pts = index_pts, "ASF index entry");
                self.index.push(IndexEntry {
                    timestamp: index_pts,
                    pos: pos.max(0) as u64,
                });
                last_pos = pos;
            }
        }
        self.index_read = if ict > 1 { 1 } else { 0 };
        Ok(())
    }

    /// `ff_index_search_timestamp()`: find the index entry for a timestamp.
    fn search_index(&self, wanted: i64, flags: SeekFlags) -> Option<usize> {
        let entries = &self.index;
        let nb = entries.len() as i32;
        let mut a: i32 = -1;
        let mut b: i32 = nb;

        // Optimize appending index entries at the end.
        if b > 0 && entries[(b - 1) as usize].timestamp < wanted {
            a = b - 1;
        }

        while b - a > 1 {
            let m = (a + b) >> 1;
            let timestamp = entries[m as usize].timestamp;
            if timestamp >= wanted {
                b = m;
            }
            if timestamp <= wanted {
                a = m;
            }
        }
        let m = if flags.contains(SeekFlags::BACKWARD) {
            a
        } else {
            b
        };
        // Every simple-index entry is a keyframe (AVINDEX_KEYFRAME), so the
        // "search for the next non-discarded packet" loop never moves.
        if m == nb || m < 0 {
            None
        } else {
            Some(m as usize)
        }
    }

    /// Fallback seek without a usable index: scan packets from the start of
    /// the Data Object, tracking keyframes (the role of `asf_read_pts()` +
    /// `ff_seek_frame_binary()`).
    fn seek_by_scan(
        &mut self,
        io: &mut BufferedIo,
        stream_index: usize,
        timestamp: i64,
        flags: SeekFlags,
    ) -> Result<()> {
        self.reset_header();
        io.seek(self.data_offset)?;

        let forward = !flags.contains(SeekFlags::BACKWARD);
        let mut best: Option<u64> = None;
        while let Ok(pkt) = self.read_packet(io) {
            if pkt.flags.contains(PacketFlags::KEY)
                && pkt.stream_index == stream_index
                && pkt.pos >= 0
            {
                if forward && pkt.pts >= timestamp {
                    best = Some(pkt.pos as u64);
                    break;
                }
                if !forward && pkt.pts <= timestamp {
                    best = Some(pkt.pos as u64);
                }
            }
        }
        match best {
            Some(pos) => {
                io.seek(pos)?;
                self.reset_header();
                self.skip_to_key();
                Ok(())
            }
            None => Err(Error::PatchwelcomeNotImplemented),
        }
    }
}

// ---------------------------------------------------------------------------
// Demuxer trait implementation
// ---------------------------------------------------------------------------

impl Demuxer for AsfDemuxer {
    fn updated_streams(&self) -> Option<&[Stream]> {
        Some(&self.out_streams)
    }

    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        let g = read_guid(io)?;
        if g != ASF_HEADER {
            return Err(Error::InvalidData);
        }
        io.read_u64le()?;
        io.read_u32le()?;
        io.read_u8()?;
        io.read_u8()?;

        let mut metadata = Metadata::new();
        let mut chapters = Vec::new();

        for st in &mut self.streams {
            st.stream_language_index = 128; // invalid stream index means no language info
        }

        loop {
            let gpos = io.tell()?;
            let g = match read_guid(io) {
                Ok(g) => g,
                Err(Error::Eof) => return Err(Error::Eof),
                Err(_) => return Err(Error::InvalidData),
            };
            let gsize = io.read_u64le()? as i64;
            trace!(?g, gsize, "ASF top-level object");
            if g == ASF_DATA_HEADER {
                self.data_object_offset = io.tell()?;
                // If not streaming, gsize is not unlimited (how?),
                // and there is enough space in the file..
                if self.hdr.flags & 0x01 == 0 && gsize >= 100 {
                    self.data_object_size = (gsize - 24) as u64;
                } else {
                    self.data_object_size = u64::MAX;
                }
                break;
            }
            if gsize < 24 {
                return Err(Error::InvalidData);
            }
            if g == ASF_FILE_HEADER {
                self.read_file_properties(io, &mut metadata)?;
            } else if g == ASF_STREAM_HEADER {
                self.read_stream_properties(io, gsize)?;
            } else if g == ASF_COMMENT_HEADER {
                self.read_content_desc(io, &mut metadata)?;
            } else if g == ASF_LANGUAGE_GUID {
                self.read_language_list(io)?;
            } else if g == ASF_EXTENDED_CONTENT_HEADER {
                self.read_ext_content_desc(io, &mut metadata)?;
            } else if g == ASF_METADATA_HEADER || g == ASF_METADATA_LIBRARY_HEADER {
                self.read_metadata(io, &mut metadata)?;
            } else if g == ASF_EXT_STREAM_HEADER {
                self.read_ext_stream_properties(io)?;
                // there could be an optional stream properties object to follow
                // if so the next iteration will pick it up
                continue;
            } else if g == ASF_HEAD1_GUID {
                read_guid(io)?;
                io.skip(6)?;
                continue;
            } else if g == ASF_MARKER_HEADER {
                self.read_marker(io, &mut chapters)?;
            } else if g == ASF_CONTENT_ENCRYPTION {
                warn!("DRM protected stream detected, decoding will likely fail!");
            } else if g == ASF_EXT_CONTENT_ENCRYPTION {
                warn!("Ext DRM protected stream detected, decoding will likely fail!");
                metadata.set("encryption", "ASF Extended Content Encryption");
            } else if g == ASF_DIGITAL_SIGNATURE {
                debug!("Digital signature detected!");
            }
            io.seek((gpos as i64 + gsize) as u64)?;
        }
        read_guid(io)?;
        io.read_u64le()?;
        io.read_u8()?;
        io.read_u8()?;
        self.data_offset = io.tell()?;
        self.packet_size_left = 0;

        for i in 0..MAX_STREAMS {
            let stream_num = self.asfid2avid[i];
            if stream_num < 0 {
                continue;
            }
            let st = &mut self.out_streams[stream_num as usize];
            for (k, v) in self.streams[i].metadata.iter() {
                st.metadata.set(k, v);
            }
            tags::convert_metadata(&mut st.metadata);
            if st.codec_params.bit_rate == 0 {
                st.codec_params.bit_rate = i64::from(self.stream_bitrates[i]);
            }
            if self.dar[i].0 > 0 && self.dar[i].1 > 0 {
                let (n, d, _) = oxmpeg_core::rational::reduce(
                    i64::from(self.dar[i].0),
                    i64::from(self.dar[i].1),
                    i64::from(i32::MAX),
                );
                st.sample_aspect_ratio = Rational::new(n, d);
            } else if self.dar[0].0 > 0
                && self.dar[0].1 > 0
                && st.codec_params.media_type == MediaType::Video
            {
                // Use ASF container value if the stream doesn't set AR.
                let (n, d, _) = oxmpeg_core::rational::reduce(
                    i64::from(self.dar[0].0),
                    i64::from(self.dar[0].1),
                    i64::from(i32::MAX),
                );
                st.sample_aspect_ratio = Rational::new(n, d);
            }
            // copy and convert language codes to the frontend
            if self.streams[i].stream_language_index < 128 {
                let rfc1766 =
                    &self.stream_languages[self.streams[i].stream_language_index as usize];
                if rfc1766.len() > 1 {
                    // FFmpeg converts the RFC 1766 primary tag (first two
                    // bytes, country code ignored) to ISO 639-2/B and only
                    // sets the metadata when a conversion exists.
                    let primary = &rfc1766[..2];
                    if let Some(language) = tags::rfc1766_to_iso639_2(primary) {
                        st.metadata.set("language", language);
                    }
                }
            }
        }

        tags::convert_metadata(&mut metadata);

        // update_stream_timings(): ic->duration is the largest stream
        // duration, rescaled to AV_TIME_BASE (microseconds).
        let mut duration = i64::MIN;
        for st in &self.out_streams {
            let d = rescale(
                st.duration,
                i64::from(st.time_base.num) * 1_000_000,
                i64::from(st.time_base.den),
            );
            duration = duration.max(d);
        }
        let duration = if duration == i64::MIN { 0 } else { duration };

        self.header_read = true;
        Ok(DemuxerHeader {
            streams: self.out_streams.clone(),
            metadata,
            duration,
            start_time: 0,
            chapters,
            programs: Vec::new(),
        })
    }

    fn read_packet(&mut self, io: &mut BufferedIo) -> Result<Packet> {
        if !self.header_read {
            return Err(Error::InvalidData);
        }
        if let Some(pkt) = self.pending_pictures.pop_front() {
            return Ok(pkt);
        }
        loop {
            match self.parse_packet(io)? {
                ParseOutcome::Packet(pkt) => return Ok(pkt),
                ParseOutcome::MoreData => {
                    if let Err(e) = self.get_packet(io)
                        && e == Error::Eof
                    {
                        return Err(Error::Eof);
                    }
                    self.packet_time_start = 0;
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
        // The generic byte seek (av_seek_frame with AVSEEK_FLAG_BYTE) is
        // handled before the demuxer's own read_seek, exactly like FFmpeg.
        if flags.contains(SeekFlags::BYTE) {
            io.seek(timestamp.max(0) as u64)?;
            self.reset_header();
            return Ok(());
        }

        if self.packet_size <= 0 {
            return Err(Error::InvalidArgument);
        }

        // explicitly handle the case of seeking to 0
        if timestamp == 0 {
            self.reset_header();
            io.seek(self.data_offset)?;
            return Ok(());
        }

        if self.index_read == 0 && self.build_simple_index(io, stream_index).is_err() {
            self.index_read = -1;
        }

        if self.index_read > 0
            && self.index_stream == stream_index
            && !self.index.is_empty()
            && let Some(idx) = self.search_index(timestamp, flags)
        {
            let pos = self.index[idx].pos;
            debug!(pos, "SEEKTO");
            io.seek(pos)?;
            self.reset_header();
            self.skip_to_key();
            return Ok(());
        }

        // no index or seeking by index failed
        self.seek_by_scan(io, stream_index, timestamp, flags)
    }

    fn supports_byte_seek(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// DemuxerFactory + registration
// ---------------------------------------------------------------------------

struct AsfDemuxerFactory;

impl DemuxerFactory for AsfDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "asf",
            long_name: "ASF (Advanced / Active Streaming Format)",
            extensions: "asf,wmv,wma",
            mime_types: "video/x-ms-asf",
            flags: InputFormatFlags::NOBINSEARCH.union(InputFormatFlags::NOGENSEARCH),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        let buf = data.buf;
        if buf.len() >= 16 && buf[..16] == ASF_HEADER {
            PROBE_SCORE_MAX
        } else {
            0
        }
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(AsfDemuxer::new()))
    }
}

inventory::submit!(&AsfDemuxerFactory as &dyn DemuxerFactory);
