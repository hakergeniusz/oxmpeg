//! FFmpeg metadata text demuxer, translated from
//! `libavformat/ffmetadec.c`.

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::rational::{Rational, rescale_q};
use oxmpeg_core::timestamp::NOPTS_VALUE;
use oxmpeg_format::demuxer::{
    Chapter, Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, PROBE_SCORE_MAX,
    ProbeData, SeekFlags, Stream,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;
use tracing::error;

use crate::{ID_CHAPTER, ID_STREAM, ID_STRING};

/// Default chapter time base, `{1, 1e9}` in `read_chapter()`.
const DEFAULT_CHAPTER_TIME_BASE: Rational = Rational::new(1, 1_000_000_000);

/// Size of the chapter-line buffer in `read_chapter()` (`uint8_t line[256]`).
const CHAPTER_LINE_SIZE: usize = 256;

/// FFmpeg metadata text demuxer.
#[derive(Default)]
pub struct FfMetadataDemuxer;

impl FfMetadataDemuxer {
    pub fn new() -> Self {
        Self
    }
}

impl Demuxer for FfMetadataDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        // The parser needs one-byte lookahead and push-back; read the whole
        // (text-sized) payload once, like AVIOContext over the file.
        let mut data = Vec::new();
        loop {
            let chunk = io.read_up_to(64 * 1024)?;
            if chunk.is_empty() {
                break;
            }
            data.extend_from_slice(&chunk);
        }
        let mut cursor = Cursor::new(&data);

        let mut streams: Vec<Stream> = Vec::new();
        let mut metadata = Metadata::new();
        let mut chapters: Vec<Chapter> = Vec::new();

        // `m` in read_header(): where the next `key=value` line goes.
        enum Target {
            Global,
            Stream(usize),
            Chapter(usize),
        }
        let mut target = Target::Global;

        while !cursor.feof() {
            let Some(line) = next_line(&mut cursor) else {
                break;
            };
            if line == ID_STREAM {
                let params = CodecParameters::new(CodecId::Ffmetadata, MediaType::Data);
                streams.push(Stream::new(streams.len(), params));
                target = Target::Stream(streams.len() - 1);
            } else if line == ID_CHAPTER {
                let last_end = chapters.last().map(|chapter| chapter.end);
                chapters.push(read_chapter(&mut cursor, chapters.len(), last_end));
                target = Target::Chapter(chapters.len() - 1);
            } else {
                let meta = match target {
                    Target::Global => &mut metadata,
                    Target::Stream(index) => &mut streams[index].metadata,
                    Target::Chapter(index) => &mut chapters[index].metadata,
                };
                read_tag(&line, meta);
            }
        }

        // read_header(): duration is the end of the last chapter, rescaled to
        // AV_TIME_BASE (1/1e6); start_time is forced to 0.
        let duration = match chapters.last() {
            Some(chapter) => rescale_q(chapter.end, chapter.time_base, Rational::new(1, 1_000_000)),
            None => NOPTS_VALUE,
        };
        Ok(DemuxerHeader {
            streams,
            metadata,
            duration,
            start_time: 0,
            chapters,
            programs: Vec::new(),
        })
    }

    fn read_packet(&mut self, _io: &mut BufferedIo) -> Result<Packet> {
        // Metadata files carry no packets.
        Err(Error::Eof)
    }

    fn seek(
        &mut self,
        _io: &mut BufferedIo,
        _stream_index: usize,
        _timestamp: i64,
        _flags: SeekFlags,
    ) -> Result<()> {
        // Nothing to seek over; the whole file was consumed by read_header().
        Ok(())
    }
}

/// Byte source with `avio_r8()` semantics: reads past the end return 0 and
/// latch `eof_reached`, exactly like FFmpeg's `AVIOContext` at end of file.
struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
    eof_reached: bool,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            eof_reached: false,
        }
    }

    fn r8(&mut self) -> u8 {
        match self.data.get(self.pos) {
            Some(&byte) => {
                self.pos += 1;
                byte
            }
            None => {
                self.eof_reached = true;
                0
            }
        }
    }

    fn feof(&self) -> bool {
        self.eof_reached
    }

    /// `avio_skip(s, -1)` for the single pushed-back byte after a `\r`.
    fn skip_back(&mut self) {
        self.pos = self.pos.saturating_sub(1);
        self.eof_reached = false;
    }
}

/// Port of `read_line_to_bprint_escaped()`: read one line, keeping newlines
/// that are escaped by a preceding backslash. `None` is `AVERROR_EOF` (end of
/// file before any byte was read).
fn read_line(cursor: &mut Cursor<'_>) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut prev = b' ';
    let mut read = 0usize;
    // Always assigned by the inner loop before use; the C original keeps the
    // last byte read for the trailing `\r` check below.
    let mut c;
    loop {
        let mut len = 0usize;
        let mut end;
        loop {
            c = cursor.r8();
            end = prev != b'\\' && (c == b'\r' || c == b'\n' || c == 0);
            if !end {
                out.push(c);
                len += 1;
            }
            prev = c;
            if end || len >= 1024 {
                break;
            }
        }
        read += len;
        if end {
            break;
        }
    }

    // A lone \r: consume the following byte, and push it back when it is not
    // the \n of a CRLF pair.
    if c == b'\r' {
        let next = cursor.r8();
        if next != b'\n' && !cursor.feof() {
            cursor.skip_back();
        }
    }

    if c == 0 && read == 0 && cursor.feof() {
        return None;
    }
    Some(out)
}

/// Port of `get_bprint_line()`: the next line that is neither a comment
/// (`;`, `#`) nor empty.
fn next_line(cursor: &mut Cursor<'_>) -> Option<Vec<u8>> {
    loop {
        let line = read_line(cursor)?;
        let comment = matches!(line.first(), Some(b';') | Some(b'#'));
        if !cursor.feof() && (comment || line.is_empty()) {
            continue;
        }
        return Some(line);
    }
}

/// Port of `get_line()`: read one line into a 256-byte buffer, keeping
/// backslashes and their escaped byte, and skipping comments/empty lines.
fn read_plain_line(cursor: &mut Cursor<'_>) -> Vec<u8> {
    loop {
        let mut line = Vec::new();
        loop {
            let c = cursor.r8();
            if c == 0 {
                break;
            }
            if c == b'\\' {
                if line.len() < CHAPTER_LINE_SIZE - 1 {
                    line.push(c);
                }
                let escaped = cursor.r8();
                if line.len() < CHAPTER_LINE_SIZE - 1 {
                    line.push(escaped);
                }
            } else if c == b'\n' {
                break;
            } else if line.len() < CHAPTER_LINE_SIZE - 1 {
                line.push(c);
            }
        }
        let comment = matches!(line.first(), Some(b';') | Some(b'#'));
        if !cursor.feof() && (comment || line.is_empty()) {
            continue;
        }
        // The C code passes a NUL-terminated buffer around; everything after
        // an embedded NUL is invisible to it.
        if let Some(nul) = line.iter().position(|&b| b == 0) {
            line.truncate(nul);
        }
        return line;
    }
}

/// `sscanf`-style integer prefix: optional whitespace, sign, then digits.
fn parse_int_prefix(text: &str) -> Option<i64> {
    let text = text.trim_start();
    let bytes = text.as_bytes();
    let mut end = 0usize;
    if matches!(bytes.first(), Some(b'+') | Some(b'-')) {
        end += 1;
    }
    let digits = end;
    while end < bytes.len() && bytes[end].is_ascii_digit() {
        end += 1;
    }
    if end == digits {
        return None;
    }
    text[..end].parse().ok()
}

/// `sscanf(line, "TIMEBASE=%d/%d", ...)`: the denominator keeps its default
/// when only the numerator parses. The fields are C `int`s.
fn parse_timebase(line: &[u8]) -> Option<Rational> {
    let text = String::from_utf8_lossy(line);
    let rest = text.strip_prefix("TIMEBASE=")?;
    let num = parse_int_prefix(rest)?;
    let den = rest
        .split_once('/')
        .and_then(|(_, den)| parse_int_prefix(den))
        .unwrap_or(DEFAULT_CHAPTER_TIME_BASE.den as i64);
    Some(Rational::new(num as i32, den as i32))
}

/// `sscanf(line, "START=%" SCNd64, &start)`.
fn parse_start(line: &[u8]) -> Option<i64> {
    parse_int_prefix(String::from_utf8_lossy(line).strip_prefix("START=")?)
}

/// `sscanf(line, "END=%" SCNd64, &end)`.
fn parse_end(line: &[u8]) -> Option<i64> {
    parse_int_prefix(String::from_utf8_lossy(line).strip_prefix("END=")?)
}

/// Port of `read_chapter()`: parse `TIMEBASE=`, `START=` and `END=` lines and
/// build the chapter. Missing timestamps are logged and defaulted exactly like
/// FFmpeg: a missing start reuses the previous chapter's end (or 0), a missing
/// end becomes `AV_NOPTS_VALUE`.
fn read_chapter(cursor: &mut Cursor<'_>, id: usize, last_chapter_end: Option<i64>) -> Chapter {
    let mut time_base = DEFAULT_CHAPTER_TIME_BASE;
    let mut line = read_plain_line(cursor);
    if let Some(tb) = parse_timebase(&line) {
        time_base = tb;
        line = read_plain_line(cursor);
    }
    let start = match parse_start(&line) {
        Some(start) => {
            line = read_plain_line(cursor);
            start
        }
        None => {
            error!(
                "Expected chapter start timestamp, found {}.",
                String::from_utf8_lossy(&line)
            );
            match last_chapter_end {
                Some(end) if end != NOPTS_VALUE => end,
                _ => 0,
            }
        }
    };
    let end = match parse_end(&line) {
        Some(end) => end,
        None => {
            error!(
                "Expected chapter end timestamp, found {}.",
                String::from_utf8_lossy(&line)
            );
            NOPTS_VALUE
        }
    };
    Chapter::new(id as i64, time_base, start, end)
}

/// Port of `unescape()`: drop each backslash and keep the escaped byte.
fn unescape(buf: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(buf.len());
    let mut pos = 0usize;
    while pos < buf.len() {
        if buf[pos] == b'\\' {
            pos += 1;
        }
        if pos < buf.len() {
            out.push(buf[pos]);
            pos += 1;
        }
    }
    out
}

/// Port of `read_tag()`: split at the first unescaped `=`, unescape key and
/// value and store them (an existing key keeps its position, like
/// `av_dict_set()`).
fn read_tag(line: &[u8], metadata: &mut Metadata) {
    // read_tag() walks a C string: an embedded NUL ends it.
    let line = match line.iter().position(|&b| b == 0) {
        Some(nul) => &line[..nul],
        None => line,
    };
    let mut pos = 0usize;
    loop {
        if pos >= line.len() {
            return;
        }
        if line[pos] == b'=' {
            break;
        }
        if line[pos] == b'\\' {
            pos += 1;
        }
        if pos < line.len() {
            pos += 1;
            continue;
        }
        return;
    }
    let key = unescape(&line[..pos]);
    let value = unescape(&line[pos + 1..]);
    metadata.set(
        String::from_utf8_lossy(&key).into_owned(),
        String::from_utf8_lossy(&value).into_owned(),
    );
}

struct FfMetadataDemuxerFactory;

impl DemuxerFactory for FfMetadataDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "ffmetadata",
            long_name: "FFmpeg metadata in text",
            extensions: "ffmeta",
            mime_types: "",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        if data.buf.starts_with(ID_STRING) {
            PROBE_SCORE_MAX
        } else {
            0
        }
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(FfMetadataDemuxer::new()))
    }
}

inventory::submit!(&FfMetadataDemuxerFactory as &dyn DemuxerFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_format::io::IoContext;
    use std::io::SeekFrom;

    /// In-memory input over a metadata text.
    struct MemIo {
        data: Vec<u8>,
        pos: usize,
    }

    impl IoContext for MemIo {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            let n = (self.data.len() - self.pos).min(buf.len());
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }

        fn write(&mut self, _buf: &[u8]) -> Result<usize> {
            unreachable!("read-only test I/O")
        }

        fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
            let new_pos = match pos {
                SeekFrom::Start(p) => p as i64,
                SeekFrom::End(off) => self.data.len() as i64 + off,
                SeekFrom::Current(off) => self.pos as i64 + off,
            };
            self.pos = new_pos.max(0) as usize;
            Ok(self.pos as u64)
        }

        fn tell(&mut self) -> Result<u64> {
            Ok(self.pos as u64)
        }

        fn size(&mut self) -> Result<u64> {
            Ok(self.data.len() as u64)
        }

        fn is_seekable(&self) -> bool {
            true
        }
    }

    fn parse(text: &str) -> DemuxerHeader {
        let io = MemIo {
            data: text.as_bytes().to_vec(),
            pos: 0,
        };
        let mut io = BufferedIo::new(Box::new(io));
        FfMetadataDemuxer::new().read_header(&mut io).unwrap()
    }

    #[test]
    fn reads_global_stream_and_chapter_metadata() {
        let header = parse(
            ";FFMETADATA1\n\
             title=My movie\n\
             comment=hello world\n\
             [STREAM]\n\
             language=eng\n\
             handler_name=VideoHandler\n\
             [STREAM]\n\
             language=fra\n\
             [CHAPTER]\n\
             TIMEBASE=1/1000\n\
             START=0\n\
             END=1500\n\
             title=Intro\n\
             [CHAPTER]\n\
             TIMEBASE=1/1000\n\
             START=1500\n\
             END=3000\n\
             title=Main\n",
        );
        assert_eq!(header.metadata.get("title"), Some("My movie"));
        assert_eq!(header.metadata.get("comment"), Some("hello world"));
        assert_eq!(header.streams.len(), 2);
        assert_eq!(header.streams[0].metadata.get("language"), Some("eng"));
        assert_eq!(
            header.streams[0].metadata.get("handler_name"),
            Some("VideoHandler")
        );
        assert_eq!(header.streams[1].metadata.get("language"), Some("fra"));
        assert_eq!(header.streams[0].codec_params.codec_id, CodecId::Ffmetadata);
        assert_eq!(header.streams[0].codec_params.media_type, MediaType::Data);

        assert_eq!(header.chapters.len(), 2);
        assert_eq!(header.chapters[0].id, 0);
        assert_eq!(header.chapters[0].time_base, Rational::new(1, 1000));
        assert_eq!(header.chapters[0].start, 0);
        assert_eq!(header.chapters[0].end, 1500);
        assert_eq!(header.chapters[0].title(), Some("Intro"));
        assert_eq!(header.chapters[1].id, 1);
        assert_eq!(header.chapters[1].start, 1500);
        assert_eq!(header.chapters[1].end, 3000);
        // duration is the last chapter end in AV_TIME_BASE units.
        assert_eq!(header.duration, 3_000_000);
        assert_eq!(header.start_time, 0);
    }

    #[test]
    fn unescapes_values_and_skips_comments() {
        let header = parse(
            ";FFMETADATA1\n\
             # a comment line\n\
             ; another comment\n\
             title=one\\=two\\;three\\#four\\\\five\n\
             multiline=first\\\n\
             second\n\
             empty=\n",
        );
        assert_eq!(
            header.metadata.get("title"),
            Some("one=two;three#four\\five")
        );
        assert_eq!(header.metadata.get("multiline"), Some("first\nsecond"));
        assert_eq!(header.metadata.get("empty"), Some(""));
    }

    #[test]
    fn escaped_equals_is_not_a_separator() {
        let header = parse(";FFMETADATA1\nkey\\=with\\=equals=value\n");
        assert_eq!(header.metadata.get("key=with=equals"), Some("value"));
    }

    #[test]
    fn chapter_defaults_match_ffmpeg() {
        // Missing START reuses the previous chapter's end; missing END is
        // AV_NOPTS_VALUE; a missing TIMEBASE defaults to 1/1e9.
        let header = parse(
            ";FFMETADATA1\n\
             [CHAPTER]\n\
             TIMEBASE=1/1000\n\
             START=10\n\
             END=20\n\
             [CHAPTER]\n\
             END=40\n\
             [CHAPTER]\n\
             START=50\n",
        );
        assert_eq!(header.chapters[1].start, 20);
        assert_eq!(header.chapters[1].end, 40);
        assert_eq!(header.chapters[1].time_base, DEFAULT_CHAPTER_TIME_BASE);
        assert_eq!(header.chapters[2].end, NOPTS_VALUE);
        // FFmpeg initializes `tb` per chapter: no TIMEBASE line means 1/1e9,
        // never the previous chapter's time base.
        assert_eq!(header.chapters[2].time_base, DEFAULT_CHAPTER_TIME_BASE);
    }

    #[test]
    fn crlf_and_lone_cr_lines_are_split() {
        let header = parse(";FFMETADATA1\r\ntitle=crlf\rartist=cr\n");
        assert_eq!(header.metadata.get("title"), Some("crlf"));
        assert_eq!(header.metadata.get("artist"), Some("cr"));
    }

    #[test]
    fn probe_requires_the_header() {
        let factory = FfMetadataDemuxerFactory;
        let yes = b";FFMETADATA1\ntitle=x\n";
        assert_eq!(
            factory.probe(&ProbeData {
                filename: "meta.txt",
                buf: &yes[..]
            }),
            PROBE_SCORE_MAX
        );
        let no = b"title=x\n";
        assert_eq!(
            factory.probe(&ProbeData {
                filename: "meta.txt",
                buf: &no[..]
            }),
            0
        );
    }
}
