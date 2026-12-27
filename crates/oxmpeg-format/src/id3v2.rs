//! ID3v2 tag reader and writer, translated from FFmpeg's
//! `libavformat/id3v2/reader.c` and `libavformat/id3v2/writer.c`.
//!
//! Only the frames that carry the metadata this crate consumes are
//! interpreted: text frames (`T*`), `CHAP` chapter frames and `CTOC` tables of
//! contents. Other frames (`APIC`, `PRIV`, `GEOB`, ...) are skipped, the same
//! way FFmpeg's generic ID3v2 path ignores metadata it has no consumer for.

use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::rational::{Rational, rescale_q};

use crate::demuxer::Chapter;

/// Size of an ID3v2 tag header (`ID3v2_HEADER_SIZE`).
pub const ID3V2_HEADER_SIZE: usize = 10;

/// Size of an ID3v2.3/2.4 frame header.
pub const ID3V2_FRAME_HEADER_SIZE: usize = 10;

/// ID3v2.4 frame flag: the frame payload starts with a 4-byte data length.
const FLAG_DATALEN: u16 = 0x0001;
/// ID3v2.4 frame flag: the frame payload is unsynchronised.
const FLAG_UNSYNCH: u16 = 0x0002;
/// ID3v2.4 frame flag: the frame payload is encrypted.
const FLAG_ENCRYPTION: u16 = 0x0004;
/// ID3v2.4 frame flag: the frame payload is compressed.
const FLAG_COMPRESSION: u16 = 0x0008;
/// ID3v2.3 frame flag: the frame payload is compressed.
const V23_FLAG_COMPRESSION: u16 = 0x0080;
/// ID3v2.3 frame flag: the frame payload is encrypted.
const V23_FLAG_ENCRYPTION: u16 = 0x0040;

/// Time base FFmpeg gives ID3v2 chapters (`avpriv_new_chapter(s, i, {1,1000}, ...)`).
pub const CHAPTER_TIME_BASE: Rational = Rational::new(1, 1000);

/// Text encoding byte of an ID3v2 frame (`ID3v2_ENCODING_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Id3v2Encoding {
    /// ISO-8859-1.
    Iso8859 = 0,
    /// UTF-16 with a byte-order mark.
    Utf16Bom = 1,
    /// UTF-16 big endian, no byte-order mark.
    Utf16Be = 2,
    /// UTF-8.
    Utf8 = 3,
}

impl Id3v2Encoding {
    fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Iso8859),
            1 => Some(Self::Utf16Bom),
            2 => Some(Self::Utf16Be),
            3 => Some(Self::Utf8),
            _ => None,
        }
    }
}

/// One `CHAP` chapter frame (`ID3v2ExtraMetaCHAP`).
#[derive(Debug, Clone, Default)]
pub struct Id3v2Chapter {
    /// Chapter element id (`ch0` for FFmpeg's writer).
    pub element_id: String,
    /// Start time in milliseconds.
    pub start: u32,
    /// End time in milliseconds.
    pub end: u32,
    /// Metadata from the nested frames (`TIT2` -> `title`, ...).
    pub metadata: Metadata,
}

/// One `CTOC` table-of-contents frame.
#[derive(Debug, Clone, Default)]
pub struct Id3v2Toc {
    /// Table-of-contents element id (`toc` for FFmpeg's writer).
    pub element_id: String,
    /// Top-level flag: this table lists the whole file's structure.
    pub top_level: bool,
    /// Ordered flag: the child ids appear in playback order.
    pub ordered: bool,
    /// Child element ids, in the order stored in the frame.
    pub child_ids: Vec<String>,
}

/// A parsed ID3v2 tag.
#[derive(Debug, Clone, Default)]
pub struct Id3v2Tag {
    /// Major version (2, 3 or 4).
    pub version: u8,
    /// Tag-level metadata from text frames.
    pub metadata: Metadata,
    /// `CHAP` frames, in tag order.
    pub chapters: Vec<Id3v2Chapter>,
    /// `CTOC` frames, in tag order.
    pub tocs: Vec<Id3v2Toc>,
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Read a 28-bit synchsafe integer (`get_size()` / `id3v2_put_size()`).
pub fn syncsafe(bytes: &[u8]) -> u32 {
    bytes
        .iter()
        .take(4)
        .fold(0u32, |acc, &b| (acc << 7) | (b as u32 & 0x7f))
}

/// Write a 28-bit synchsafe integer.
pub fn syncsafe_bytes(value: u32) -> [u8; 4] {
    [
        ((value >> 21) & 0x7f) as u8,
        ((value >> 14) & 0x7f) as u8,
        ((value >> 7) & 0x7f) as u8,
        (value & 0x7f) as u8,
    ]
}

/// `is_syncsafe()`: true when no byte has the high bit set.
fn is_syncsafe(size: u32) -> bool {
    size & 0x8080_8080 == 0
}

/// `size_to_syncsafe()`: reinterpret a plain 32-bit size as if it had been
/// written synchsafe.
fn size_to_syncsafe(size: u32) -> u32 {
    (size & 0x0000_007f)
        + ((size & 0x0000_7f00) >> 1)
        + ((size & 0x007f_0000) >> 2)
        + ((size & 0x7f00_0000) >> 3)
}

/// `is_tag()`: frame ids are capital alphanumerics.
fn is_tag(tag: &[u8]) -> bool {
    !tag.is_empty()
        && tag
            .iter()
            .all(|&b| b.is_ascii_uppercase() || b.is_ascii_digit())
}

/// `check_tag()`: guess whether a frame boundary is plausible, used to
/// recover tags whose v2.4 sizes were written as plain integers.
fn check_tag(body: &[u8], offset: usize, rem: usize) -> i32 {
    if rem == 0 {
        return 1;
    }
    if offset >= body.len() {
        return 0;
    }
    if rem < 4 {
        return body[offset..(offset + rem).min(body.len())]
            .iter()
            .all(|&b| b == 0) as i32;
    }
    let tag = &body[offset..offset + 4];
    if tag == [0, 0, 0, 0] {
        return 1;
    }
    if rem < ID3V2_HEADER_SIZE || !is_tag(tag) {
        return 0;
    }
    let Some(size_bytes) = body.get(offset + 4..offset + 8) else {
        return 0;
    };
    let nsize = u32::from_be_bytes([size_bytes[0], size_bytes[1], size_bytes[2], size_bytes[3]]);
    let nlen = if is_syncsafe(nsize) {
        size_to_syncsafe(nsize)
    } else {
        nsize
    };
    (nlen as usize <= rem - ID3V2_HEADER_SIZE) as i32
}

/// Remove ID3v2 unsynchronisation (`0xFF 0x00` -> `0xFF`).
fn unsynchronise(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let mut i = 0;
    while i < data.len() {
        out.push(data[i]);
        if i + 1 < data.len() && data[i] == 0xff && data[i + 1] == 0 {
            i += 2;
        } else {
            i += 1;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Strings
// ---------------------------------------------------------------------------

/// Decode one ID3v2 string (`decode_str()`) starting at `data`.
///
/// Returns the decoded UTF-8 string and the number of input bytes consumed,
/// including the terminator when one was found.
pub fn decode_string(data: &[u8], encoding: Id3v2Encoding) -> (String, usize) {
    let mut out = String::new();
    let mut pos = 0;
    match encoding {
        Id3v2Encoding::Iso8859 => {
            while pos < data.len() {
                let b = data[pos];
                pos += 1;
                if b == 0 {
                    break;
                }
                out.push(b as char);
            }
        }
        Id3v2Encoding::Utf16Bom => {
            if data.len() < 2 {
                return (out, data.len());
            }
            let bom = u16::from_be_bytes([data[0], data[1]]);
            pos = 2;
            match bom {
                0xfffe => decode_utf16(data, &mut pos, &mut out, false),
                0xfeff => decode_utf16(data, &mut pos, &mut out, true),
                // 0 is an empty string without a BOM; anything else is an
                // invalid BOM, which FFmpeg treats as an empty string too.
                _ => {}
            }
        }
        Id3v2Encoding::Utf16Be => decode_utf16(data, &mut pos, &mut out, true),
        Id3v2Encoding::Utf8 => {
            let end = data.iter().position(|&b| b == 0).unwrap_or(data.len());
            out = String::from_utf8_lossy(&data[..end]).into_owned();
            pos = (end + 1).min(data.len());
        }
    }
    (out, pos)
}

fn decode_utf16(data: &[u8], pos: &mut usize, out: &mut String, big_endian: bool) {
    while *pos + 1 < data.len() {
        let unit = if big_endian {
            u16::from_be_bytes([data[*pos], data[*pos + 1]])
        } else {
            u16::from_le_bytes([data[*pos], data[*pos + 1]])
        };
        *pos += 2;
        if unit == 0 {
            break;
        }
        if (0xd800..0xdc00).contains(&unit) {
            if *pos + 1 < data.len() {
                let low = if big_endian {
                    u16::from_be_bytes([data[*pos], data[*pos + 1]])
                } else {
                    u16::from_le_bytes([data[*pos], data[*pos + 1]])
                };
                if (0xdc00..0xe000).contains(&low) {
                    *pos += 2;
                    let code = 0x10000 + (((unit - 0xd800) as u32) << 10) + (low - 0xdc00) as u32;
                    if let Some(ch) = char::from_u32(code) {
                        out.push(ch);
                    }
                    continue;
                }
            }
        } else if let Some(ch) = char::from_u32(unit as u32) {
            out.push(ch);
        }
    }
}

/// Encode one ID3v2 string, appending to `out`.
fn encode_string(out: &mut Vec<u8>, value: &str, encoding: Id3v2Encoding) {
    match encoding {
        Id3v2Encoding::Iso8859 => {
            // avio_put_str(): bytes are written verbatim; the writer only
            // picks this encoding for ASCII strings.
            out.extend_from_slice(value.as_bytes());
            out.push(0);
        }
        Id3v2Encoding::Utf16Bom => {
            out.extend_from_slice(&[0xff, 0xfe]);
            for unit in value.encode_utf16() {
                out.extend_from_slice(&unit.to_le_bytes());
            }
            out.extend_from_slice(&[0, 0]);
        }
        Id3v2Encoding::Utf16Be => {
            for unit in value.encode_utf16() {
                out.extend_from_slice(&unit.to_be_bytes());
            }
            out.extend_from_slice(&[0, 0]);
        }
        Id3v2Encoding::Utf8 => {
            out.extend_from_slice(value.as_bytes());
            out.push(0);
        }
    }
}

// ---------------------------------------------------------------------------
// Metadata key conversion (ff_id3v2_34_metadata_conv / ff_id3v2_4_metadata_conv)
// ---------------------------------------------------------------------------

/// Map a raw frame id to FFmpeg's metadata key name.
fn metadata_key(frame_id: &str) -> &str {
    match frame_id {
        "COMM" => "comment",
        "TALB" => "album",
        "TCOM" => "composer",
        "TCON" => "genre",
        "TCOP" => "copyright",
        "TENC" => "encoded_by",
        "TIT2" => "title",
        "TLAN" => "language",
        "TPE1" => "artist",
        "TPE2" => "album_artist",
        "TPE3" => "performer",
        "TPOS" => "disc",
        "TPUB" => "publisher",
        "TRCK" => "track",
        "TSSE" => "encoder",
        "USLT" => "lyrics",
        // ff_id3v2_4_metadata_conv
        "TCMP" => "compilation",
        "TDRC" | "TDRL" => "date",
        "TDEN" => "creation_time",
        "TSOA" => "album-sort",
        "TSOP" => "artist-sort",
        "TSOT" => "title-sort",
        "TSST" => "disc_subtitle",
        "TIT1" => "grouping",
        other => other,
    }
}

/// Common text frame ids accepted verbatim by the writer (`ff_id3v2_tags`).
const COMMON_TEXT_TAGS: &[&str] = &[
    "TALB", "TBPM", "TCOM", "TCON", "TCOP", "TDLY", "TENC", "TEXT", "TFLT", "TIT1", "TIT2", "TIT3",
    "TKEY", "TLAN", "TLEN", "TMED", "TOAL", "TOFN", "TOLY", "TOPE", "TOWN", "TPE1", "TPE2", "TPE3",
    "TPE4", "TPOS", "TPUB", "TRCK", "TRSN", "TRSO", "TSRC", "TSSE",
];

/// ID3v2.4-only text frame ids (`ff_id3v2_4_tags`).
const V24_TEXT_TAGS: &[&str] = &[
    "TDEN", "TDOR", "TDRC", "TDRL", "TDTG", "TIPL", "TMCL", "TMOO", "TPRO", "TSOA", "TSOP", "TSOT",
    "TSST",
];

/// ID3v2.3-only text frame ids (`ff_id3v2_3_tags`).
const V23_TEXT_TAGS: &[&str] = &["TDAT", "TIME", "TORY", "TRDA", "TSIZ", "TYER"];

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

/// Parse one ID3v2 tag at the start of `data`.
///
/// Returns the tag and the number of bytes it occupies (header, body and an
/// optional v2.4 footer), or `None` when `data` does not start with a valid
/// ID3v2 header (`ff_id3v2_match()`).
pub fn parse_tag(data: &[u8]) -> Result<Option<(Id3v2Tag, usize)>> {
    if data.len() < ID3V2_HEADER_SIZE {
        return Ok(None);
    }
    if &data[0..3] != b"ID3" || data[3] == 0xff || data[4] == 0xff {
        return Ok(None);
    }
    if data[6..10].iter().any(|&b| b & 0x80 != 0) {
        return Ok(None);
    }
    let size = syncsafe(&data[6..10]) as usize;
    let version = data[3];
    let flags = data[5];
    let footer = if version == 4 && flags & 0x10 != 0 {
        ID3V2_HEADER_SIZE
    } else {
        0
    };
    let total = ID3V2_HEADER_SIZE + size + footer;
    if data.len() < total {
        return Err(Error::Eof);
    }

    let mut tag = Id3v2Tag {
        version,
        ..Id3v2Tag::default()
    };
    if version == 3 || version == 4 {
        let body = &data[ID3V2_HEADER_SIZE..ID3V2_HEADER_SIZE + size];
        parse_frames(&mut tag, body, flags);
    }
    Ok(Some((tag, total)))
}

/// Parse every consecutive ID3v2 tag at the start of `data`
/// (`id3v2_read_internal()`).
///
/// Returns the tags and the total number of bytes they occupy.
pub fn parse_tags(data: &[u8]) -> Result<(Vec<Id3v2Tag>, usize)> {
    let mut tags = Vec::new();
    let mut pos = 0;
    while pos < data.len() {
        match parse_tag(&data[pos..])? {
            Some((tag, len)) if len > 0 => {
                tags.push(tag);
                pos += len;
            }
            _ => break,
        }
    }
    Ok((tags, pos))
}

fn parse_frames(tag: &mut Id3v2Tag, body: &[u8], flags: u8) {
    let version = tag.version;
    let tag_unsync = flags & 0x80 != 0;
    let mut pos = 0usize;
    let mut len = body.len();

    // Extended header: FFmpeg only skips over it.
    if flags & 0x40 != 0 {
        if len < 4 {
            return;
        }
        let mut extlen = u32::from_be_bytes([body[0], body[1], body[2], body[3]]) as usize;
        if version == 4 {
            // In v2.4 the length includes the length field itself.
            extlen = extlen.saturating_sub(4);
        }
        if extlen + 4 > len {
            return;
        }
        pos += 4 + extlen;
        len -= 4 + extlen;
    }

    while len >= ID3V2_FRAME_HEADER_SIZE {
        let frame_id = &body[pos..pos + 4];
        let size_bytes = [body[pos + 4], body[pos + 5], body[pos + 6], body[pos + 7]];
        let mut tlen = u32::from_be_bytes(size_bytes) as usize;
        if version == 4 && tlen > 0x7f {
            // Some encoders write v2.3 (plain) sizes into v2.4 tags; check
            // whether the next frame header only makes sense with one of the
            // two interpretations (`is_syncsafe()` / `check_tag()`).
            let rem = len - ID3V2_FRAME_HEADER_SIZE;
            let payload_start = pos + ID3V2_FRAME_HEADER_SIZE;
            if tlen <= rem {
                let ss_tlen = size_to_syncsafe(tlen as u32) as usize;
                if is_syncsafe(tlen as u32)
                    && check_tag(body, payload_start + ss_tlen, rem - ss_tlen) == 1
                {
                    tlen = ss_tlen;
                } else if check_tag(body, payload_start + tlen, rem - tlen) != 1 {
                    break;
                }
            } else if is_syncsafe(tlen as u32) {
                tlen = size_to_syncsafe(tlen as u32) as usize;
            }
        }
        let tflags = u16::from_be_bytes([body[pos + 8], body[pos + 9]]);
        pos += ID3V2_FRAME_HEADER_SIZE;
        len -= ID3V2_FRAME_HEADER_SIZE;

        if tlen > (1 << 28) || tlen > len {
            break;
        }
        let payload = &body[pos..pos + tlen];
        pos += tlen;
        len -= tlen;

        if tlen == 0 {
            continue;
        }

        let mut data_off = 0;
        if tflags & FLAG_DATALEN != 0 {
            if tlen < 4 {
                break;
            }
            data_off = 4;
        }
        let (tcomp, tencr, tunsync) = if version == 4 {
            (
                tflags & FLAG_COMPRESSION != 0,
                tflags & FLAG_ENCRYPTION != 0,
                tflags & FLAG_UNSYNCH != 0,
            )
        } else {
            (
                tflags & V23_FLAG_COMPRESSION != 0,
                tflags & V23_FLAG_ENCRYPTION != 0,
                false,
            )
        };
        if tencr || tcomp {
            continue;
        }

        let payload = &payload[data_off..];
        let payload = if tag_unsync || tunsync {
            unsynchronise(payload)
        } else {
            payload.to_vec()
        };

        // A zero frame id with a non-zero size is padding with garbage after
        // it; FFmpeg stops parsing here.
        if frame_id[0] == 0 {
            break;
        }

        match frame_id {
            b"CHAP" => read_chapter(tag, &payload, version),
            b"CTOC" => read_ctoc(tag, &payload),
            id if id[0] == b'T' => {
                let key = std::str::from_utf8(id).unwrap_or("TXXX");
                read_text_frame(&mut tag.metadata, key, &payload);
            }
            _ => {}
        }
    }
}

fn read_text_frame(metadata: &mut Metadata, key: &str, data: &[u8]) {
    if data.is_empty() {
        return;
    }
    let encoding = Id3v2Encoding::from_u8(data[0]).unwrap_or(Id3v2Encoding::Iso8859);
    let (decoded, consumed) = decode_string(&data[1..], encoding);
    if key == "TXXX" || key == "TXX" {
        let (value, _) = decode_string(&data[1 + consumed..], encoding);
        if !decoded.is_empty() && metadata.get(&decoded).is_none() {
            metadata.set(decoded, value);
        }
        return;
    }
    if decoded.is_empty() {
        return;
    }
    let key = metadata_key(key);
    // AV_DICT_DONT_OVERWRITE: the first occurrence wins.
    if metadata.get(key).is_none() {
        metadata.set(key, decoded);
    }
}

fn read_chapter(tag: &mut Id3v2Tag, payload: &[u8], version: u8) {
    let (element_id, consumed) = decode_string(payload, Id3v2Encoding::Iso8859);
    let rest = &payload[consumed..];
    if rest.len() < 16 {
        return;
    }
    let start = u32::from_be_bytes([rest[0], rest[1], rest[2], rest[3]]);
    let end = u32::from_be_bytes([rest[4], rest[5], rest[6], rest[7]]);
    let mut metadata = Metadata::new();
    let mut pos = 16usize;
    let mut len = rest.len() - 16;

    while len > ID3V2_FRAME_HEADER_SIZE {
        let frame_id = &rest[pos..pos + 4];
        let tlen = if version == 4 {
            syncsafe(&rest[pos + 4..pos + 8]) as usize
        } else {
            u32::from_be_bytes([rest[pos + 4], rest[pos + 5], rest[pos + 6], rest[pos + 7]])
                as usize
        };
        pos += ID3V2_FRAME_HEADER_SIZE;
        len -= ID3V2_FRAME_HEADER_SIZE;
        if tlen > len {
            // Invalid subframe; keep the chapter like FFmpeg does.
            break;
        }
        let frame = &rest[pos..pos + tlen];
        if frame_id[0] == b'T' {
            let key = std::str::from_utf8(frame_id).unwrap_or("TXXX");
            read_text_frame(&mut metadata, key, frame);
        }
        pos += tlen;
        len -= tlen;
    }

    tag.chapters.push(Id3v2Chapter {
        element_id,
        start,
        end,
        metadata,
    });
}

fn read_ctoc(tag: &mut Id3v2Tag, payload: &[u8]) {
    let (element_id, consumed) = decode_string(payload, Id3v2Encoding::Iso8859);
    let rest = &payload[consumed..];
    if rest.len() < 2 {
        return;
    }
    let flags = rest[0];
    let count = rest[1] as usize;
    let mut child_ids = Vec::new();
    let mut pos = 2usize;
    for _ in 0..count {
        if pos >= rest.len() {
            break;
        }
        let (id, used) = decode_string(&rest[pos..], Id3v2Encoding::Iso8859);
        if used == 0 {
            break;
        }
        pos += used;
        child_ids.push(id);
    }
    tag.tocs.push(Id3v2Toc {
        element_id,
        top_level: flags & 0x02 != 0,
        ordered: flags & 0x01 != 0,
        child_ids,
    });
}

/// Convert parsed tags to demuxer chapters, mirroring FFmpeg's
/// `ff_id3v2_parse_chapters()`: one chapter per `CHAP` frame, in tag order,
/// with a 1/1000 time base, id = running index and the element id as the
/// initial title (nested `TIT2` overrides it).
pub fn chapters(tags: &[Id3v2Tag]) -> Vec<Chapter> {
    let mut chapters = Vec::new();
    for tag in tags {
        for chap in &tag.chapters {
            let mut chapter = Chapter::new(
                chapters.len() as i64,
                CHAPTER_TIME_BASE,
                chap.start as i64,
                chap.end as i64,
            );
            if !chap.element_id.is_empty() {
                chapter.set_title(&chap.element_id);
            }
            for (key, value) in chap.metadata.iter() {
                chapter.metadata.set(key, value);
            }
            chapters.push(chapter);
        }
    }
    chapters
}

// ---------------------------------------------------------------------------
// Writing
// ---------------------------------------------------------------------------

/// Incremental ID3v2 tag writer (`ID3v2EncContext`).
///
/// `new()` emits the tag header, the `write_*` methods append frames and
/// `finish()` appends padding and patches the tag size.
#[derive(Debug, Clone)]
pub struct Id3v2Writer {
    version: u8,
    buf: Vec<u8>,
}

impl Id3v2Writer {
    /// Start a tag. Only ID3v2.3 and ID3v2.4 are supported, like FFmpeg.
    pub fn new(version: u8) -> Result<Self> {
        if version != 3 && version != 4 {
            return Err(Error::InvalidArgument);
        }
        let mut buf = Vec::with_capacity(1024);
        buf.extend_from_slice(b"ID3");
        buf.push(version);
        buf.push(0); // revision
        buf.push(0); // flags
        buf.extend_from_slice(&[0; 4]); // size, patched by finish()
        Ok(Self { version, buf })
    }

    /// Write the tag-level metadata (`write_metadata()`).
    pub fn write_metadata(&mut self, metadata: &Metadata) -> Result<()> {
        write_metadata_frames(&mut self.buf, self.version, metadata);
        Ok(())
    }

    /// Write the `CTOC` frame followed by one `CHAP` frame per chapter
    /// (`write_ctoc()` + `write_chapter()`).
    pub fn write_chapters(&mut self, chapters: &[Chapter]) -> Result<()> {
        if chapters.is_empty() {
            return Ok(());
        }
        self.write_ctoc(chapters);
        for (id, chapter) in chapters.iter().enumerate() {
            self.write_chapter(chapter, id)?;
        }
        Ok(())
    }

    fn write_ctoc(&mut self, chapters: &[Chapter]) {
        let mut payload = Vec::new();
        payload.extend_from_slice(b"toc\0");
        // FFmpeg always writes both the top-level and the ordered flag.
        payload.push(0x03);
        payload.push(chapters.len() as u8);
        for i in 0..chapters.len() {
            payload.extend_from_slice(format!("ch{i}").as_bytes());
            payload.push(0);
        }
        put_frame(&mut self.buf, self.version, b"CTOC", &payload, 0);
    }

    fn write_chapter(&mut self, chapter: &Chapter, id: usize) -> Result<()> {
        let start = rescale_q(chapter.start, chapter.time_base, CHAPTER_TIME_BASE);
        // FFmpeg rescales AVChapter::end unconditionally
        // (libavformat/id3v2/writer.c write_chapter()). For a chapter with no
        // end time (NOPTS_VALUE) that yields an implementation-defined large
        // unsigned value; match FFmpeg byte-for-byte instead of falling back
        // to the start.
        let end = rescale_q(chapter.end, chapter.time_base, CHAPTER_TIME_BASE);

        let mut payload = Vec::new();
        payload.extend_from_slice(format!("ch{id}").as_bytes());
        payload.push(0);
        payload.extend_from_slice(&(start as u32).to_be_bytes());
        payload.extend_from_slice(&(end as u32).to_be_bytes());
        payload.extend_from_slice(&[0xff; 4]); // start offset, unknown
        payload.extend_from_slice(&[0xff; 4]); // end offset, unknown
        write_metadata_frames(&mut payload, self.version, &chapter.metadata);
        put_frame(&mut self.buf, self.version, b"CHAP", &payload, 0);
        Ok(())
    }

    /// Append padding, patch the size field and return the complete tag
    /// (`ff_id3v2_finish()`).
    pub fn finish(mut self, padding: usize) -> Vec<u8> {
        // FFmpeg clamps to [10, 2^28-1 - current tag length].
        let max_padding = 0x0fff_ffffusize.saturating_sub(self.buf.len() - ID3V2_HEADER_SIZE);
        let padding = padding.max(10).min(max_padding);
        self.buf.resize(self.buf.len() + padding, 0);
        let size = (self.buf.len() - ID3V2_HEADER_SIZE) as u32;
        self.buf[6..10].copy_from_slice(&syncsafe_bytes(size));
        self.buf
    }
}

fn put_frame_header(buf: &mut Vec<u8>, version: u8, frame_id: &[u8; 4], len: usize, flags: u16) {
    buf.extend_from_slice(frame_id);
    if version == 3 {
        buf.extend_from_slice(&(len as u32).to_be_bytes());
    } else {
        buf.extend_from_slice(&syncsafe_bytes(len as u32));
    }
    buf.extend_from_slice(&flags.to_be_bytes());
}

fn put_frame(buf: &mut Vec<u8>, version: u8, frame_id: &[u8; 4], payload: &[u8], flags: u16) {
    put_frame_header(buf, version, frame_id, payload.len(), flags);
    buf.extend_from_slice(payload);
}

fn put_text_frame(buf: &mut Vec<u8>, version: u8, frame_id: &[u8; 4], strings: &[&str]) {
    let mut encoding = if version == 3 {
        Id3v2Encoding::Utf16Bom
    } else {
        Id3v2Encoding::Utf8
    };
    // FFmpeg falls back to ISO-8859-1 for pure ASCII in v2.3.
    if encoding == Id3v2Encoding::Utf16Bom && strings.iter().all(|s| s.is_ascii()) {
        encoding = Id3v2Encoding::Iso8859;
    }
    let mut payload = vec![encoding as u8];
    for string in strings {
        encode_string(&mut payload, string, encoding);
    }
    put_frame(buf, version, frame_id, &payload, 0);
}

fn put_lang_descr_frame(
    buf: &mut Vec<u8>,
    version: u8,
    frame_id: &[u8; 4],
    language: &str,
    description: &str,
    text: &str,
) {
    let mut encoding = if version == 3 {
        Id3v2Encoding::Utf16Bom
    } else {
        Id3v2Encoding::Utf8
    };
    if encoding == Id3v2Encoding::Utf16Bom && text.is_ascii() && description.is_ascii() {
        encoding = Id3v2Encoding::Iso8859;
    }
    let mut payload = vec![encoding as u8];
    let mut lang = *b"und";
    for (slot, byte) in lang.iter_mut().zip(language.bytes()) {
        *slot = byte;
    }
    payload.extend_from_slice(&lang);
    encode_string(&mut payload, description, encoding);
    encode_string(&mut payload, text, encoding);
    put_frame(buf, version, frame_id, &payload, 0);
}

/// Map a metadata key to the text frame FFmpeg's writer would use.
fn metadata_frame_id(version: u8, key: &str) -> Option<[u8; 4]> {
    let id: [u8; 4] = match key {
        "album" => *b"TALB",
        "album_artist" => *b"TPE2",
        "artist" => *b"TPE1",
        "comment" => *b"COMM",
        "compilation" if version == 4 => *b"TCMP",
        "composer" => *b"TCOM",
        "copyright" => *b"TCOP",
        "date" if version == 4 => *b"TDRC",
        "date" => *b"TYER",
        "disc" => *b"TPOS",
        "encoded_by" => *b"TENC",
        "encoder" => *b"TSSE",
        "genre" => *b"TCON",
        "grouping" if version == 4 => *b"TIT1",
        "language" => *b"TLAN",
        "lyrics" => *b"USLT",
        "performer" => *b"TPE3",
        "publisher" => *b"TPUB",
        "track" => *b"TRCK",
        _ => return None,
    };
    Some(id)
}

/// Whether `key` is a raw text frame id the writer accepts verbatim.
fn is_known_text_id(version: u8, key: &str) -> bool {
    if key.len() != 4 || !key.starts_with('T') {
        return false;
    }
    COMMON_TEXT_TAGS.contains(&key)
        || if version == 4 {
            V24_TEXT_TAGS.contains(&key)
        } else {
            V23_TEXT_TAGS.contains(&key)
        }
}

fn write_metadata_frames(buf: &mut Vec<u8>, version: u8, metadata: &Metadata) {
    for (key, value) in metadata.iter() {
        if let Some(frame_id) = metadata_frame_id(version, key) {
            if &frame_id == b"COMM" || &frame_id == b"USLT" {
                put_lang_descr_frame(buf, version, &frame_id, "und", "", value);
            } else {
                put_text_frame(buf, version, &frame_id, &[value]);
            }
        } else if is_known_text_id(version, key) {
            let mut frame_id = [0u8; 4];
            frame_id.copy_from_slice(key.as_bytes());
            put_text_frame(buf, version, &frame_id, &[value]);
        } else {
            // Unknown tag, written as TXXX like FFmpeg.
            put_text_frame(buf, version, b"TXXX", &[key, value]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use oxmpeg_core::timestamp::NOPTS_VALUE;

    fn chapter(start: i64, end: i64, title: &str) -> Chapter {
        let mut chapter = Chapter::new(0, CHAPTER_TIME_BASE, start, end);
        chapter.set_title(title);
        chapter
    }

    fn roundtrip(version: u8, chapters: &[Chapter]) -> Vec<Chapter> {
        let mut writer = Id3v2Writer::new(version).unwrap();
        writer.write_chapters(chapters).unwrap();
        let tag = writer.finish(10);
        let (parsed, len) = parse_tag(&tag).unwrap().unwrap();
        assert_eq!(len, tag.len());
        assert_eq!(parsed.version, version);
        chapters_of(&parsed)
    }

    fn chapters_of(tag: &Id3v2Tag) -> Vec<Chapter> {
        chapters(std::slice::from_ref(tag))
    }

    #[test]
    fn chap_ctoc_roundtrip_v24() {
        let expected = [
            chapter(0, 1_000, "Intro"),
            chapter(1_000, 2_500, "Middle"),
            chapter(2_500, 3_000, "Outro"),
        ];
        let got = roundtrip(4, &expected);
        assert_eq!(got.len(), expected.len());
        for (got, want) in got.iter().zip(&expected) {
            assert_eq!(got.start, want.start);
            assert_eq!(got.end, want.end);
            assert_eq!(got.title(), want.title());
        }
    }

    #[test]
    fn chap_ctoc_roundtrip_v23() {
        let expected = [
            chapter(0, 500, "First"),
            chapter(500, 1_500, "Später"), // non-ASCII forces UTF-16
        ];
        let got = roundtrip(3, &expected);
        assert_eq!(got.len(), expected.len());
        for (got, want) in got.iter().zip(&expected) {
            assert_eq!(got.start, want.start);
            assert_eq!(got.end, want.end);
            assert_eq!(got.title(), want.title());
        }
    }

    #[test]
    fn ctoc_records_top_level_flag_and_order() {
        let mut writer = Id3v2Writer::new(4).unwrap();
        writer
            .write_chapters(&[chapter(0, 100, "A"), chapter(100, 200, "B")])
            .unwrap();
        let tag = writer.finish(10);
        let (parsed, _) = parse_tag(&tag).unwrap().unwrap();
        assert_eq!(parsed.tocs.len(), 1);
        let toc = &parsed.tocs[0];
        assert_eq!(toc.element_id, "toc");
        assert!(toc.top_level);
        assert!(toc.ordered);
        assert_eq!(toc.child_ids, ["ch0", "ch1"]);
    }

    #[test]
    fn ctoc_without_flags_parses() {
        let mut payload = Vec::new();
        payload.extend_from_slice(b"toc\0");
        payload.push(0x00);
        payload.push(1);
        payload.extend_from_slice(b"ch7\0");
        let mut buf = Vec::new();
        put_frame(&mut buf, 4, b"CTOC", &payload, 0);
        let mut writer = Id3v2Writer::new(4).unwrap();
        writer.buf.extend_from_slice(&buf);
        let tag = writer.finish(10);
        let (parsed, _) = parse_tag(&tag).unwrap().unwrap();
        let toc = &parsed.tocs[0];
        assert!(!toc.top_level);
        assert!(!toc.ordered);
        assert_eq!(toc.child_ids, ["ch7"]);
    }

    #[test]
    fn chapter_nested_frames_beyond_title() {
        let mut chapter = chapter(10, 20, "Titled");
        // Only text (T*) subframes are read back, like FFmpeg's read_chapter().
        chapter.metadata.set("artist", "Someone");
        chapter.metadata.set("album", "Some Album");
        let got = roundtrip(4, &[chapter]);
        assert_eq!(got[0].title(), Some("Titled"));
        assert_eq!(got[0].metadata.get("artist"), Some("Someone"));
        assert_eq!(got[0].metadata.get("album"), Some("Some Album"));
    }

    #[test]
    fn chapter_without_title_uses_element_id() {
        let chapter = Chapter::new(0, CHAPTER_TIME_BASE, 0, 100);
        let got = roundtrip(4, &[chapter]);
        assert_eq!(got[0].title(), Some("ch0"));
    }

    #[test]
    fn tag_metadata_roundtrip() {
        let mut metadata = Metadata::new();
        metadata.set("title", "Song");
        metadata.set("artist", "Artist");
        metadata.set("custom_key", "custom value");
        let mut writer = Id3v2Writer::new(4).unwrap();
        writer.write_metadata(&metadata).unwrap();
        let tag = writer.finish(10);
        let (parsed, _) = parse_tag(&tag).unwrap().unwrap();
        assert_eq!(parsed.metadata.get("title"), Some("Song"));
        assert_eq!(parsed.metadata.get("artist"), Some("Artist"));
        assert_eq!(parsed.metadata.get("custom_key"), Some("custom value"));
    }

    #[test]
    fn multiple_tags_are_concatenated() {
        let mut first = Id3v2Writer::new(4).unwrap();
        first.write_chapters(&[chapter(0, 100, "One")]).unwrap();
        let mut second = Id3v2Writer::new(3).unwrap();
        second.write_chapters(&[chapter(100, 200, "Two")]).unwrap();
        let mut data = first.finish(10);
        data.extend_from_slice(&second.finish(10));
        let (tags, len) = parse_tags(&data).unwrap();
        assert_eq!(len, data.len());
        assert_eq!(tags.len(), 2);
        let chapters = chapters(&tags);
        assert_eq!(chapters.len(), 2);
        assert_eq!(chapters[0].title(), Some("One"));
        assert_eq!(chapters[1].title(), Some("Two"));
        // FFmpeg numbers chapters across all tags.
        assert_eq!(chapters[1].id, 1);
    }

    #[test]
    fn rejects_short_or_foreign_data() {
        assert!(parse_tag(b"ID3").unwrap().is_none());
        assert!(parse_tag(b"RIFF00000000").unwrap().is_none());
        // Claims 16 bytes of body, none present.
        let mut header = [0u8; ID3V2_HEADER_SIZE];
        header[..3].copy_from_slice(b"ID3");
        header[3] = 4;
        header[9] = 0x10;
        assert!(matches!(parse_tag(&header), Err(Error::Eof)));
    }

    #[test]
    fn syncsafe_roundtrip() {
        for value in [0, 1, 0x7f, 0x80, 0x1234, 0x0fff_ffff] {
            assert_eq!(syncsafe(&syncsafe_bytes(value)), value);
        }
    }

    #[test]
    fn unsynchronised_payload_is_restored() {
        let raw = [0xff, 0x00, 0x01, 0xff, 0x00];
        assert_eq!(unsynchronise(&raw), [0xff, 0x01, 0xff]);
    }

    #[test]
    fn chapter_without_end_writes_rescaled_nopts_like_ffmpeg() {
        // FFmpeg rescales AVChapter::end unconditionally in
        // libavformat/id3v2/writer.c write_chapter(). For a chapter with no
        // end time (NOPTS_VALUE) the stored CHAP end is
        // rescale_q(NOPTS_VALUE, 1/1000, 1/1000) truncated to u32, not the
        // start time. Oxmpeg must match that instead of falling back to start.
        let mut chapter = Chapter::new(0, CHAPTER_TIME_BASE, 1000, NOPTS_VALUE);
        chapter.set_title("NoEnd");
        let mut writer = Id3v2Writer::new(4).unwrap();
        writer.write_chapters(&[chapter]).unwrap();
        let tag = writer.finish(10);
        let (parsed, _) = parse_tag(&tag).unwrap().unwrap();
        assert_eq!(parsed.chapters.len(), 1);
        let expected = rescale_q(NOPTS_VALUE, CHAPTER_TIME_BASE, CHAPTER_TIME_BASE) as u32;
        assert_eq!(parsed.chapters[0].end, expected);
        // The end must not silently collapse onto the start.
        assert_ne!(parsed.chapters[0].end, parsed.chapters[0].start);
    }
}
