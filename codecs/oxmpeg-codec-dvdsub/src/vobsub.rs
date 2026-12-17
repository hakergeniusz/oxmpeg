//! VobSub `.idx` index parsing, mirroring FFmpeg's VobSub demuxer header
//! (\`libavformat/mpeg.c\`, \`vobsub_read_header\`).
//!
//! The index file lists one \`id:\` section per subtitle stream, one
//! \`timestamp: ... filepos: ...\` entry per SPU packet, and the header
//! lines (\`size:\`, \`palette:\`) that become the decoder's extradata.
//! Extracting the SPU packets themselves needs an MPEG-PS demuxer for the
//! companion \`.sub\` file, which the format layer does not have yet, so this
//! module stops at the index.

use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::rational::Rational;

use crate::spu::parse_palette;

/// One \`timestamp:\` entry: a SPU packet position and its presentation time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VobSubEntry {
    /// Subtitle stream index (from the preceding \`id:\` line).
    pub stream_index: u32,
    /// Start time in milliseconds, including any \`delay:\`.
    pub timestamp_ms: i64,
    /// Byte offset of the SPU packet inside the \`.sub\` file.
    pub filepos: u64,
}

/// Parsed VobSub index file.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VobSubIndex {
    /// Header lines kept verbatim, as FFmpeg copies them into extradata.
    pub header: String,
    /// Declared subtitle canvas size (\`size: WxH\`).
    pub size: Option<(u32, u32)>,
    /// 16-entry palette (\`palette:\`), \`0xRRGGBB\` entries.
    pub palette: Option<[u32; 16]>,
    /// \`langidx:\` default stream.
    pub langidx: Option<usize>,
    /// Timestamp/filepos entries in file order.
    pub entries: Vec<VobSubEntry>,
}

/// Parses \`HH:MM:SS:mmm\` into milliseconds.
fn parse_time_ms(s: &str) -> Option<i64> {
    let mut parts = s.split(':');
    let hh: i64 = parts.next()?.trim().parse().ok()?;
    let mm: i64 = parts.next()?.trim().parse().ok()?;
    let ss: i64 = parts.next()?.trim().parse().ok()?;
    let ms: i64 = parts.next()?.trim().parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some(((hh * 3600 + mm * 60 + ss) * 1000) + ms)
}

impl VobSubIndex {
    /// Parse the text of a \`.idx\` file.
    ///
    /// Malformed \`timestamp:\` lines are an error, matching FFmpeg's
    /// demuxer; unknown lines before the first \`id:\` are kept in
    /// \`header\` for the decoder extradata.
    pub fn parse(text: &str) -> Result<Self> {
        let mut idx = Self::default();
        let mut header_parsed = false;
        let mut stream_id: Option<u32> = None;
        let mut delay_ms: i64 = 0;

        for line in text.lines() {
            let line = line.trim_end_matches(['\r', '\n']);
            if let Some(rest) = line.strip_prefix("id:") {
                // "id: en, index: 0" (FFmpeg sscanf "id: %63[^,], index: %u")
                let index: Option<u32> = rest
                    .split_once(',')
                    .and_then(|(_, index)| index.trim().strip_prefix("index:"))
                    .and_then(|v| v.trim().parse().ok());
                let index = match index {
                    Some(index) => index,
                    None => {
                        // FFmpeg warns and assumes "id: und, index: 0".
                        tracing::warn!("vobsub: cannot parse index line '{line}', assuming und/0");
                        0
                    }
                };
                if index >= 32 {
                    return Err(Error::InvalidData
                        .with_context("vobsub: maximum number of subtitle streams reached"));
                }
                header_parsed = true;
                stream_id = Some(index);
            } else if let Some(rest) = line.strip_prefix("timestamp:") {
                let Some(stream) = stream_id else {
                    return Err(Error::InvalidData
                        .with_context("vobsub: timestamp declared before any stream"));
                };
                let rest = rest.trim();
                let (time, pos) = rest.rsplit_once(", filepos:").ok_or_else(|| {
                    Error::InvalidData
                        .with_context(format!("vobsub: cannot parse timestamp line '{line}'"))
                })?;
                let time_ms = parse_time_ms(time).ok_or_else(|| {
                    Error::InvalidData
                        .with_context(format!("vobsub: cannot parse timestamp line '{line}'"))
                })?;
                let filepos = u64::from_str_radix(pos.trim(), 16).map_err(|_| {
                    Error::InvalidData
                        .with_context(format!("vobsub: cannot parse filepos in '{line}'"))
                })?;
                idx.entries.push(VobSubEntry {
                    stream_index: stream,
                    timestamp_ms: time_ms + delay_ms,
                    filepos,
                });
            } else if line.starts_with("alt:") {
                header_parsed = true;
            } else if let Some(rest) = line.strip_prefix("delay:") {
                let p = rest.trim();
                let (sign, p) = match p.strip_prefix('-') {
                    Some(p) => (-1i64, p),
                    None => (1i64, p.strip_prefix('+').unwrap_or(p)),
                };
                delay_ms = parse_time_ms(p).map(|v| v * sign).unwrap_or(0);
            } else if let Some(rest) = line.strip_prefix("langidx:") {
                idx.langidx = rest.trim().parse().ok();
            } else if !header_parsed && !line.is_empty() && !line.starts_with('#') {
                // FFmpeg copies every other header line verbatim into
                // extradata; \`size:\` and \`palette:\` are parsed from there too.
                idx.header.push_str(line);
                idx.header.push('\n');
                if let Some(rest) = line.strip_prefix("size:") {
                    let mut wh = rest.trim().split('x');
                    if let (Some(w), Some(h)) = (wh.next(), wh.next())
                        && let (Ok(w), Ok(h)) = (w.trim().parse(), h.trim().parse())
                    {
                        idx.size = Some((w, h));
                    }
                } else if let Some(rest) = line.strip_prefix("palette:") {
                    idx.palette = Some(parse_palette(rest));
                }
            }
        }
        Ok(idx)
    }

    /// Extradata for the \`dvdsub\` decoder, exactly the header lines FFmpeg
    /// forwards (\`palette:\` and \`size:\` among them).
    pub fn extradata(&self) -> Vec<u8> {
        self.header.clone().into_bytes()
    }

    /// Time base of the entries, matching the VobSub demuxer: 1/1000.
    pub fn time_base(&self) -> Rational {
        Rational::new(1, 1000)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const IDX: &str = "\
# VobSub index file, v7 (do not modify this line!)
size: 720x480
palette: 000000, 828282, 0000ff, ff0000, 00ff00, ffffff, 000000, 000000, 000000, 000000, 000000, 000000, 000000, 000000, 000000, 000000
langidx: 0
id: en, index: 0
timestamp: 00:00:05:123, filepos: 000000000
timestamp: 00:00:07:000, filepos: 00000123a
id: tr, index: 1
timestamp: 00:01:00:000, filepos: 000009000
";

    #[test]
    fn parses_header_entries_and_streams() {
        let idx = VobSubIndex::parse(IDX).unwrap();
        assert_eq!(idx.size, Some((720, 480)));
        assert_eq!(idx.palette.unwrap()[3], 0x00ff_0000);
        assert_eq!(idx.langidx, Some(0));
        assert_eq!(idx.entries.len(), 3);
        assert_eq!(
            idx.entries[0],
            VobSubEntry {
                stream_index: 0,
                timestamp_ms: 5123,
                filepos: 0
            }
        );
        assert_eq!(idx.entries[1].filepos, 0x123a);
        assert_eq!(idx.entries[2].stream_index, 1);
        assert_eq!(idx.entries[2].timestamp_ms, 60_000);
        assert!(idx.header.contains("size: 720x480"));
        assert!(idx.header.contains("palette: 000000"));
        assert!(!idx.header.contains("langidx"));
    }

    #[test]
    fn delay_shifts_timestamps() {
        let idx = VobSubIndex::parse(
            "delay: 00:00:01:500\nid: und, index: 0\ntimestamp: 00:00:02:000, filepos: 000000010\n",
        )
        .unwrap();
        assert_eq!(idx.entries[0].timestamp_ms, 3500);
        let idx = VobSubIndex::parse("delay: -00:00:00:500\nid: und, index: 0\ntimestamp: 00:00:02:000, filepos: 000000010\n").unwrap();
        assert_eq!(idx.entries[0].timestamp_ms, 1500);
    }

    #[test]
    fn rejects_timestamp_before_stream_and_bad_lines() {
        assert!(VobSubIndex::parse("timestamp: 00:00:01:000, filepos: 0\n").is_err());
        assert!(VobSubIndex::parse("id: en, index: 0\ntimestamp: nonsense\n").is_err());
        assert!(
            VobSubIndex::parse("id: en, index: 0\ntimestamp: 00:00:01:000, filepos: zz\n").is_err()
        );
    }

    #[test]
    fn extradata_is_the_raw_header() {
        let idx = VobSubIndex::parse(IDX).unwrap();
        let extra = String::from_utf8(idx.extradata()).unwrap();
        assert_eq!(extra.lines().count(), 2);
        assert!(extra.starts_with("size: 720x480\npalette: "));
    }
}
