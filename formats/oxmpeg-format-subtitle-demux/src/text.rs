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
/// Mirrors `ff_text_init_avio()`: a UTF-16 LE/BE BOM switches the codec,
/// a UTF-8 BOM is stripped, invalid sequences are replaced.
pub(crate) fn decode_file(bytes: &[u8]) -> String {
    if bytes.starts_with(&[0xFF, 0xFE]) {
        decode_utf16(&bytes[2..], false)
    } else if bytes.starts_with(&[0xFE, 0xFF]) {
        decode_utf16(&bytes[2..], true)
    } else if let Some(rest) = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
        String::from_utf8_lossy(rest).into_owned()
    } else {
        String::from_utf8_lossy(bytes).into_owned()
    }
}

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
        Some(((a * 3600 + b * 60 + s) * 1000 + ms) as i64)
    } else if i < bytes.len() && bytes[i] == b'.' {
        // MM:SS.mmm
        let (ms, _) = parse_uint(bytes, i + 1)?;
        Some(((a * 60 + b) * 1000 + ms) as i64)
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
}
