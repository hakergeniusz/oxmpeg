#![forbid(unsafe_code)]
//! Raw text subtitle demuxers.
//!
//! Translated from FFmpeg's `libavformat/srtdec.c`: the SubRip demuxer reads
//! the plain text file, splits it into events and hands each cue body to the
//! subtitle decoder as one packet, with the timing line's timestamps turned
//! into the packet pts/duration (millisecond time base).
//!
//! MicroDVD (`libavformat/microdvddec.c`) and SCC (`libavformat/sccdec.c`)
//! follow the same "parse the whole file in read_header, serve a queue"
//! pattern. Both convert their payload to plain text inside the demuxer -
//! MicroDVD frame text to lines, EIA-608 caption pairs to characters - so
//! they can be exposed as SubRip text: oxmpeg has no MicroDVD or EIA-608
//! decoder yet, and the existing text subtitle decoders can then consume
//! the packets.
//!
//! Every demuxer registers itself through `inventory`. The oxmpeg CLI links
//! this crate so `-i in.srt` opens a SubRip file, and the SRT decoder
//! (`oxmpeg-subtitle-oxideav`) turns the packets into cue frames.

mod cea608;
mod microdvd;
mod queue;
mod scc;
mod srt;

pub use microdvd::MicroDvdDemuxer;
pub use scc::SccDemuxer;
pub use srt::SrtDemuxer;

use oxmpeg_core::error::{Error, Result};
use oxmpeg_format::io::BufferedIo;

/// Read the whole input and decode it to UTF-8.
///
/// Mirrors `ff_text_init_avio()`: a UTF-16 LE/BE BOM switches the encoding,
/// a UTF-8 BOM is stripped, everything else is treated as UTF-8. Invalid
/// sequences (and unpaired UTF-16 surrogates) become U+FFFD.
pub(crate) fn read_text_file(io: &mut BufferedIo) -> Result<String> {
    let mut raw = Vec::new();
    loop {
        let chunk = io.read_up_to(64 * 1024)?;
        if chunk.is_empty() {
            break;
        }
        raw.extend_from_slice(&chunk);
    }
    Ok(decode_text(&raw))
}

/// Decode a text buffer to UTF-8, handling the BOMs `FFTextReader` accepts.
pub(crate) fn decode_text(bytes: &[u8]) -> String {
    if let Some(rest) = bytes.strip_prefix(&[0xFF, 0xFE]) {
        decode_utf16(rest, false)
    } else if let Some(rest) = bytes.strip_prefix(&[0xFE, 0xFF]) {
        decode_utf16(rest, true)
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
        .map(|unit| unit.unwrap_or(char::REPLACEMENT_CHARACTER))
        .collect()
}

/// Read one text line, accepting LF, CRLF and lone CR terminators like
/// FFmpeg's `ff_subtitles_read_line()`. Returns `None` at end of file.
pub(crate) fn read_line(io: &mut BufferedIo) -> Result<Option<String>> {
    let mut bytes = Vec::new();
    loop {
        match io.read_u8() {
            Ok(b'\n') => break,
            Ok(b'\r') => {
                // A CRLF pair is one terminator; a stray byte after CR is
                // pushed back for the next line.
                match io.read_u8() {
                    Ok(b'\n') | Err(Error::Eof) => {}
                    Ok(other) => io.prepend(&[other]),
                    Err(e) => return Err(e),
                }
                break;
            }
            Ok(b) => bytes.push(b),
            Err(Error::Eof) => {
                if bytes.is_empty() {
                    return Ok(None);
                }
                break;
            }
            Err(e) => return Err(e),
        }
    }
    Ok(Some(String::from_utf8_lossy(&bytes).into_owned()))
}

/// Parse a SubRip timing line: `hh:mm:ss[,.]ms --> hh:mm:ss[,.]ms`
/// (FFmpeg's `get_event_info()` `sscanf` pattern), optionally followed by
/// `X1:.. X2:.. Y1:.. Y2:..` position data.
pub(crate) fn parse_timing_line(line: &str) -> Option<(i64, i64, [i32; 4])> {
    let mid = line.find("-->")?;
    let (lhs, rhs) = line.split_at(mid);
    let rhs = &rhs[3..];
    let start = parse_timestamp(lhs.trim())?;
    // The end timestamp stops before the optional position fields.
    let rhs = rhs.trim_start();
    let end_str: &str = rhs.split_whitespace().next().unwrap_or(rhs);
    let end = parse_timestamp(end_str)?;

    let mut position = [-1i32; 4];
    for (i, key) in ["X1:", "X2:", "Y1:", "Y2:"].iter().enumerate() {
        if let Some(pos) = rhs.find(key) {
            let value = rhs[pos + key.len()..]
                .split(|c: char| !c.is_ascii_digit() && c != '-')
                .next()
                .unwrap_or("");
            if let Ok(parsed) = value.parse::<i32>() {
                position[i] = parsed;
            }
        }
    }
    Some((start, end, position))
}

/// Parse `hh:mm:ss[,.]ms` into milliseconds.
fn parse_timestamp(text: &str) -> Option<i64> {
    let text = text.trim();
    let mut parts = text.split([':', ',', '.']);
    let hours: i64 = parts.next()?.trim().parse().ok()?;
    let minutes: i64 = parts.next()?.trim().parse().ok()?;
    let seconds: i64 = parts.next()?.trim().parse().ok()?;
    let millis: i64 = parts.next().unwrap_or("0").trim().parse().ok()?;
    Some(((hours * 60 + minutes) * 60 + seconds) * 1000 + millis)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_srt_timing_lines() {
        assert_eq!(
            parse_timing_line("00:00:01,000 --> 00:00:02,500"),
            Some((1000, 2500, [-1; 4]))
        );
        assert_eq!(
            parse_timing_line("01:02:03.004 --> 01:02:05.006"),
            Some((3_723_004, 3_725_006, [-1; 4]))
        );
        assert_eq!(
            parse_timing_line("00:00:01,000 --> 00:00:02,500  X1:001 X2:030 Y1:002 Y2:040"),
            Some((1000, 2500, [1, 30, 2, 40]))
        );
        assert_eq!(parse_timing_line("not a timing line"), None);
    }

    #[test]
    fn reads_lines_with_all_terminators() {
        use oxmpeg_format::io::IoContext;
        use std::io::SeekFrom;

        struct MemoryIo {
            data: Vec<u8>,
            pos: usize,
        }
        impl IoContext for MemoryIo {
            fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
                let n = (self.data.len() - self.pos).min(buf.len());
                buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
                self.pos += n;
                Ok(n)
            }
            fn write(&mut self, _buf: &[u8]) -> Result<usize> {
                Err(Error::InvalidData)
            }
            fn seek(&mut self, _pos: SeekFrom) -> Result<u64> {
                Err(Error::InvalidData)
            }
            fn tell(&mut self) -> Result<u64> {
                Ok(self.pos as u64)
            }
            fn size(&mut self) -> Result<u64> {
                Ok(self.data.len() as u64)
            }
            fn is_seekable(&self) -> bool {
                false
            }
        }

        let mut io = BufferedIo::new(Box::new(MemoryIo {
            data: b"one\r\ntwo\rthree\nfour".to_vec(),
            pos: 0,
        }));
        assert_eq!(read_line(&mut io).unwrap().as_deref(), Some("one"));
        assert_eq!(read_line(&mut io).unwrap().as_deref(), Some("two"));
        assert_eq!(read_line(&mut io).unwrap().as_deref(), Some("three"));
        assert_eq!(read_line(&mut io).unwrap().as_deref(), Some("four"));
        assert_eq!(read_line(&mut io).unwrap(), None);
    }

    #[test]
    fn decodes_utf16_and_strips_boms() {
        assert_eq!(decode_text(b"hello"), "hello");
        assert_eq!(decode_text(b"\xEF\xBB\xBFhello"), "hello");
        assert_eq!(decode_text(&[0xFF, 0xFE, b'h', 0, b'i', 0]), "hi");
        assert_eq!(decode_text(&[0xFE, 0xFF, 0, b'h', 0, b'i']), "hi");
        // Unpaired surrogate -> replacement character.
        assert_eq!(decode_text(&[0xFF, 0xFE, 0x3D, 0xD8]), "\u{FFFD}");
    }
}
