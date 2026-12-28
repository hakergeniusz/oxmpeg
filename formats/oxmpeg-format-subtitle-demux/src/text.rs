//! Shared text helpers for the text subtitle demuxers.
//!
//! Mirrors the pieces of FFmpeg's `libavformat/subtitles.c` the three
//! demuxers need: BOM-aware decoding (`FFTextReader`), line splitting with
//! FFmpeg's line-ending rules (`ff_subtitles_read_line`), blank-line chunking
//! (`ff_subtitles_read_text_chunk`) and the `strtol`/`sscanf` numeric parsers
//! used by the format-specific header readers.

use oxmpeg_core::error::Result;
use oxmpeg_format::io::BufferedIo;

/// Decode a whole input file to UTF-8.
///
/// Mirrors `ff_text_init_avio()`: a UTF-16 LE/BE BOM switches the codec and is
/// dropped, a UTF-8 BOM is stripped. FFmpeg then passes every remaining byte
/// through untouched. Oxmpeg instead keeps valid UTF-8 as is and falls back to
/// the legacy-encoding heuristic in [`decode_legacy`] when the bytes are not
/// valid UTF-8.
pub(crate) fn decode_file(bytes: &[u8]) -> String {
    if let Some(rest) = bytes.strip_prefix(&[0xFF, 0xFE]) {
        decode_utf16(rest, false)
    } else if let Some(rest) = bytes.strip_prefix(&[0xFE, 0xFF]) {
        decode_utf16(rest, true)
    } else {
        let rest = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
        std::str::from_utf8(rest)
            .map(str::to_owned)
            .unwrap_or_else(|_| decode_legacy(rest))
    }
}

/// Heuristic decode for legacy single-byte subtitle text.
///
/// FFmpeg has no such fallback: it hands the raw bytes to the subtitle parser.
/// Oxmpeg only gets here when the input is not valid UTF-8, so the bytes are
/// decoded as both Latin-1 (ISO-8859-1) and CP1250 and the more plausible text
/// wins. Plausibility scores every character: control characters cost 10,
/// letters and digits earn 2, whitespace 1, everything else 0. CP1250 text
/// (Polish, Czech, ...) wins whenever it turns a byte into a letter where
/// Latin-1 yields a C1 control or a symbol; on a tie Latin-1 wins, which keeps
/// Western European files unchanged. Undefined CP1250 bytes keep their
/// Latin-1 character, so no input byte is lost.
fn decode_legacy(bytes: &[u8]) -> String {
    let latin1: String = bytes.iter().map(|&b| b as char).collect();
    let cp1250: String = bytes.iter().map(|&b| cp1250_char(b)).collect();
    if plausibility(&cp1250) > plausibility(&latin1) {
        cp1250
    } else {
        latin1
    }
}

fn cp1250_char(b: u8) -> char {
    if b < 0x80 {
        b as char
    } else {
        CP1250_HIGH[usize::from(b) - 0x80]
    }
}

fn plausibility(text: &str) -> i64 {
    text.chars()
        .map(|c| match c {
            '\r' | '\n' | '\t' => 0,
            c if c.is_control() => -10,
            c if c.is_alphanumeric() => 2,
            c if c.is_whitespace() => 1,
            _ => 0,
        })
        .sum()
}

/// CP1250 (Windows-1250 "Central European") for bytes 0x80..=0xFF. Bytes
/// undefined in CP1250 map to their Latin-1 character (`U+0081`, `U+0083`,
/// `U+0088`, `U+0090`, `U+0098`) so decoding never loses data.
const CP1250_HIGH: [char; 128] = [
    '\u{20AC}', '\u{0081}', '\u{201A}', '\u{0083}', '\u{201E}', '\u{2026}', '\u{2020}', '\u{2021}',
    '\u{0088}', '\u{2030}', '\u{0160}', '\u{2039}', '\u{015A}', '\u{0164}', '\u{017D}', '\u{0179}',
    '\u{0090}', '\u{2018}', '\u{2019}', '\u{201C}', '\u{201D}', '\u{2022}', '\u{2013}', '\u{2014}',
    '\u{0098}', '\u{2122}', '\u{0161}', '\u{203A}', '\u{015B}', '\u{0165}', '\u{017E}', '\u{017A}',
    '\u{00A0}', '\u{02C7}', '\u{02D8}', '\u{0141}', '\u{00A4}', '\u{0104}', '\u{00A6}', '\u{00A7}',
    '\u{00A8}', '\u{00A9}', '\u{015E}', '\u{00AB}', '\u{00AC}', '\u{00AD}', '\u{00AE}', '\u{017B}',
    '\u{00B0}', '\u{00B1}', '\u{02DB}', '\u{0142}', '\u{00B4}', '\u{00B5}', '\u{00B6}', '\u{00B7}',
    '\u{00B8}', '\u{0105}', '\u{015F}', '\u{00BB}', '\u{013D}', '\u{02DD}', '\u{013E}', '\u{017C}',
    '\u{0154}', '\u{00C1}', '\u{00C2}', '\u{0102}', '\u{00C4}', '\u{0139}', '\u{0106}', '\u{00C7}',
    '\u{010C}', '\u{00C9}', '\u{0118}', '\u{00CB}', '\u{011A}', '\u{00CD}', '\u{00CE}', '\u{010E}',
    '\u{0110}', '\u{0143}', '\u{0147}', '\u{00D3}', '\u{00D4}', '\u{0150}', '\u{00D6}', '\u{00D7}',
    '\u{0158}', '\u{016E}', '\u{00DA}', '\u{0170}', '\u{00DC}', '\u{00DD}', '\u{0162}', '\u{00DF}',
    '\u{0155}', '\u{00E1}', '\u{00E2}', '\u{0103}', '\u{00E4}', '\u{013A}', '\u{0107}', '\u{00E7}',
    '\u{010D}', '\u{00E9}', '\u{0119}', '\u{00EB}', '\u{011B}', '\u{00ED}', '\u{00EE}', '\u{010F}',
    '\u{0111}', '\u{0144}', '\u{0148}', '\u{00F3}', '\u{00F4}', '\u{0151}', '\u{00F6}', '\u{00F7}',
    '\u{0159}', '\u{016F}', '\u{00FA}', '\u{0171}', '\u{00FC}', '\u{00FD}', '\u{0163}', '\u{02D9}',
];

fn decode_utf16(bytes: &[u8], big_endian: bool) -> String {
    let units = bytes.chunks_exact(2).map(|pair| {
        if big_endian {
            u16::from_be_bytes([pair[0], pair[1]])
        } else {
            u16::from_le_bytes([pair[0], pair[1]])
        }
    });
    char::decode_utf16(units)
        .map(|unit| unit.unwrap_or('\u{FFFD}'))
        .collect()
}

/// Read an entire input into memory. Subtitle text files are small.
pub(crate) fn read_all(io: &mut BufferedIo) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    loop {
        let chunk = io.read_up_to(64 * 1024)?;
        if chunk.is_empty() {
            return Ok(data);
        }
        data.extend_from_slice(&chunk);
    }
}

fn is_eol(b: u8) -> bool {
    b == b'\r' || b == b'\n'
}

/// Iterator over the logical lines of a decoded text file.
///
/// Mirrors `ff_subtitles_read_line()`: a line ends at a single `\r` or
/// `\n`; after the terminator any run of `\r` and one optional following
/// `\n` is swallowed. Yields `(byte_offset, line)` where the offset is the
/// line's first byte in the decoded string.
pub(crate) struct Lines<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Lines<'a> {
    pub(crate) fn new(text: &'a str) -> Self {
        Self {
            bytes: text.as_bytes(),
            pos: 0,
        }
    }
}

impl<'a> Iterator for Lines<'a> {
    type Item = (usize, &'a str);

    fn next(&mut self) -> Option<Self::Item> {
        if self.pos >= self.bytes.len() {
            return None;
        }
        let start = self.pos;
        let mut i = start;
        while i < self.bytes.len() && !is_eol(self.bytes[i]) {
            i += 1;
        }
        // Consume the line terminator: the EOL char itself, then any run of
        // \r and one optional \n (ff_subtitles_read_line()).
        let mut end = (i + 1).min(self.bytes.len());
        while end < self.bytes.len() && self.bytes[end] == b'\r' {
            end += 1;
        }
        if end < self.bytes.len() && self.bytes[end] == b'\n' {
            end += 1;
        }
        self.pos = end;
        // Split points are at ASCII EOLs, so the slice is valid UTF-8.
        let line = std::str::from_utf8(&self.bytes[start..i]).unwrap_or("");
        Some((start, line))
    }
}

/// One blank-line-separated chunk of a decoded text file.
pub(crate) struct TextChunk<'a> {
    /// Byte offset just past the chunk and its terminating blank line, like
    /// `avio_tell()` right after `ff_subtitles_read_chunk()`.
    pub end: usize,
    /// The chunk text, without the trailing line breaks.
    pub text: &'a str,
}

/// Yield the blank-line-separated chunks of a decoded text file.
///
/// Mirrors `ff_subtitles_read_text_chunk()`: leading line breaks are
/// skipped, a chunk ends at the second consecutive line break (CRLF counts
/// as one), internal single line breaks are kept, and the trailing line
/// breaks are not part of the chunk.
pub(crate) fn chunks(text: &str) -> Vec<TextChunk<'_>> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        // Ignore all initial line breaks.
        while i < bytes.len() && is_eol(bytes[i]) {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        let mut content_end = start;
        let mut nb_eol = 0u32;
        let mut last_was_cr = false;
        while i < bytes.len() {
            let c = bytes[i];
            i += 1;
            if is_eol(c) {
                // A CRLF pair counts as one line break.
                if c == b'\n' || last_was_cr {
                    nb_eol += 1;
                }
                last_was_cr = c == b'\r';
                if nb_eol == 2 {
                    break;
                }
                continue;
            }
            last_was_cr = false;
            nb_eol = 0;
            content_end = i;
        }
        out.push(TextChunk {
            end: i,
            text: &text[start..content_end],
        });
    }
    out
}

/// Skip ASCII whitespace, like the implicit whitespace skip before a
/// `scanf` conversion or a space in its format string.
pub(crate) fn skip_whitespace(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    i
}

/// Whether a filename ends in one of the given extensions (with the dot),
/// case-insensitively.
pub(crate) fn has_extension(filename: &str, extensions: &[&str]) -> bool {
    let name = filename.to_ascii_lowercase();
    extensions.iter().any(|ext| name.ends_with(ext))
}

/// Parse an optional sign followed by ASCII digits, like `strtol` with base
/// 10 (clamped, leading whitespace skipped). Returns the value and the index
/// just past the digits, or `None` when no digits are present.
pub(crate) fn parse_int(bytes: &[u8], start: usize) -> Option<(i64, usize)> {
    let mut i = skip_whitespace(bytes, start);
    let mut negative = false;
    if i < bytes.len() && (bytes[i] == b'-' || bytes[i] == b'+') {
        negative = bytes[i] == b'-';
        i += 1;
    }
    let digits_start = i;
    let mut value: i64 = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        value = value
            .saturating_mul(10)
            .saturating_add((bytes[i] - b'0') as i64);
        i += 1;
    }
    if i == digits_start {
        return None;
    }
    Some((if negative { -value } else { value }, i))
}

/// Parse an unsigned ASCII integer (no sign, no whitespace skip).
fn parse_uint(bytes: &[u8], start: usize) -> Option<(u64, usize)> {
    let mut i = start;
    let mut value: u64 = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        value = value
            .checked_mul(10)?
            .checked_add((bytes[i] - b'0') as u64)?;
        i += 1;
    }
    if i == start {
        return None;
    }
    Some((value, i))
}

/// Parse `HH:MM:SS<sep>mmm` where `<sep>` is `,` or `.`. Returns the time in
/// milliseconds and the index past the last digit.
pub(crate) fn parse_ms_timestamp(bytes: &[u8], start: usize) -> Option<(i64, usize)> {
    // C stores each `%d` conversion into an `int`, so values above INT_MAX
    // wrap before the 64-bit arithmetic. Ported from rustmpeg (LGPL-2.1).
    let (hh, i) = parse_int(bytes, start)?;
    if i >= bytes.len() || bytes[i] != b':' {
        return None;
    }
    let (mm, i) = parse_int(bytes, i + 1)?;
    if i >= bytes.len() || bytes[i] != b':' {
        return None;
    }
    let (ss, i) = parse_int(bytes, i + 1)?;
    if i >= bytes.len() || (bytes[i] != b',' && bytes[i] != b'.') {
        return None;
    }
    let (ms, i) = parse_int(bytes, i + 1)?;
    let (hh, mm, ss, ms) = (
        hh as i32 as i64,
        mm as i32 as i64,
        ss as i32 as i64,
        ms as i32 as i64,
    );
    Some(((hh * 3600 + mm * 60 + ss) * 1000 + ms, i))
}

/// Parse a WebVTT timestamp: `HH:MM:SS.mmm` or `MM:SS.mmm`.
/// Returns the time in milliseconds.
pub(crate) fn parse_vtt_timestamp(text: &str) -> Option<i64> {
    let bytes = text.as_bytes();
    let start = skip_whitespace(bytes, 0);
    let (a, i) = parse_uint(bytes, start)?;
    if i >= bytes.len() || bytes[i] != b':' {
        return None;
    }
    let (b, i) = parse_uint(bytes, i + 1)?;
    if i < bytes.len() && bytes[i] == b':' {
        // HH:MM:SS.mmm
        let (s, i) = parse_uint(bytes, i + 1)?;
        if i >= bytes.len() || bytes[i] != b'.' {
            return None;
        }
        let (ms, _) = parse_uint(bytes, i + 1)?;
        // C stores each %u into an int; wrap to reproduce rustmpeg semantics.
        let (a, b, s, ms) = (
            a as u32 as i32 as i64,
            b as u32 as i32 as i64,
            s as u32 as i32 as i64,
            ms as u32 as i32 as i64,
        );
        Some(((a * 3600 + b * 60 + s) * 1000 + ms))
    } else if i < bytes.len() && bytes[i] == b'.' {
        // MM:SS.mmm
        let (ms, _) = parse_uint(bytes, i + 1)?;
        let (a, b, ms) = (
            a as u32 as i32 as i64,
            b as u32 as i32 as i64,
            ms as u32 as i32 as i64,
        );
        Some(((a * 60 + b) * 1000 + ms))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_split_on_all_terminators() {
        // Kept from the pre-rebase lib.rs read_line test: LF, CRLF and a
        // lone CR all terminate a line.
        let lines: Vec<&str> = Lines::new("one\r\ntwo\rthree\nfour")
            .map(|(_, line)| line)
            .collect();
        assert_eq!(lines, ["one", "two", "three", "four"]);
    }

    fn utf16_with_bom(text: &str, big_endian: bool) -> Vec<u8> {
        let mut out = if big_endian {
            vec![0xFE, 0xFF]
        } else {
            vec![0xFF, 0xFE]
        };
        for unit in text.encode_utf16() {
            let bytes = if big_endian {
                unit.to_be_bytes()
            } else {
                unit.to_le_bytes()
            };
            out.extend_from_slice(&bytes);
        }
        out
    }

    #[test]
    fn decode_file_keeps_utf8_and_strips_the_utf8_bom() {
        let text = "Zażółć gęślą jaźń";
        assert_eq!(decode_file(text.as_bytes()), text);
        let mut with_bom = vec![0xEF, 0xBB, 0xBF];
        with_bom.extend_from_slice(text.as_bytes());
        assert_eq!(decode_file(&with_bom), text);
    }

    #[test]
    fn decode_file_decodes_utf16_with_bom() {
        let text = "Zażółć gęślą jaźń\r\nsecond line";
        assert_eq!(decode_file(&utf16_with_bom(text, false)), text);
        assert_eq!(decode_file(&utf16_with_bom(text, true)), text);
    }

    #[test]
    fn decode_file_falls_back_to_latin1_and_cp1250() {
        // Latin-1: "Café déjà vu" (é = 0xE9, à = 0xE0). CP1250 decodes these
        // bytes to letters too, so the tie keeps Latin-1.
        assert_eq!(decode_file(b"Caf\xE9 d\xE9j\xE0 vu"), "Café déjà vu");
        // CP1250: "Zażółć gęślą jaźń". Latin-1 would turn 0x9C/0x9F into C1
        // controls, so the plausibility score picks CP1250.
        assert_eq!(
            decode_file(b"Za\xBF\xF3\xB3\xE6 g\xEA\x9Cl\xB9 ja\x9F\xF1"),
            "Zażółć gęślą jaźń"
        );
    }
}
