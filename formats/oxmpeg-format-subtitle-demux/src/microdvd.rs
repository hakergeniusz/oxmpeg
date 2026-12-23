//! MicroDVD (`.sub`) demuxer, translated from FFmpeg's
//! `libavformat/microdvddec.c`.
//!
//! A MicroDVD file is a list of `{start_frame}{end_frame}text` events. Frame
//! numbers become timestamps through the movie frame rate, carried in the
//! stream time base as `den/num` (FFmpeg's `avpriv_set_pts_info(st, 64,
//! pts_info.den, pts_info.num)`): the file's own `{1}{1}<fps>` header when the
//! first lines carry one, otherwise the `subfps` demuxer option, otherwise
//! FFmpeg's 23.976 (2997/125) default.
//!
//! The text is converted to plain text here - `|` becomes a newline and
//! MicroDVD `{...}` style tags are dropped - which is the job of FFmpeg's
//! MicroDVD decoder (`libavcodec/microdvddec.c`). oxmpeg has no MicroDVD
//! decoder, so the demuxer does the text conversion and exposes the events as
//! SubRip text (`CodecId::SubSrt`), which the existing text subtitle decoders
//! understand.

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::rational::{Rational, reduce};
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, ProbeData, SeekFlags, Stream,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;
use tracing::warn;

use crate::queue::{RawEvent, SubtitleQueue};
use crate::text::{Lines, decode_file, read_all as read_all_text};

/// FFmpeg's default frame rate for MicroDVD, 23.976 (`{2997, 125}`).
const DEFAULT_FRAME_RATE: Rational = Rational::new(2997, 125);

/// The UTF-8 BOM FFmpeg skips at the start of every line.
const UTF8_BOM: char = '\u{feff}';

/// MicroDVD demuxer, a port of FFmpeg's `MicroDVDContext`.
pub struct MicroDvdDemuxer {
    queue: SubtitleQueue,
    /// `subfps` demuxer option: fallback frame rate when the file has no
    /// frame rate header.
    subfps: Option<Rational>,
    time_base: Rational,
    duration: i64,
}

impl MicroDvdDemuxer {
    pub fn new() -> Self {
        Self {
            queue: SubtitleQueue::empty(),
            subfps: None,
            time_base: DEFAULT_FRAME_RATE.invert(),
            duration: 0,
        }
    }

    /// Parse the whole file into the packet queue, like
    /// `microdvd_read_header()`.
    fn read_all(&mut self, io: &mut BufferedIo) -> Result<Vec<u8>> {
        let mut frame_rate = DEFAULT_FRAME_RATE;
        let mut has_real_fps = false;
        let mut extradata = Vec::new();
        let mut events = Vec::new();
        let mut i = 0usize;
        let text = decode_file(&read_all_text(io)?);

        for (pos, line) in Lines::new(&text) {
            // Byte offset of the line, like avio_tell() in microdvd_read_header().
            let pos = pos as i64;
            let mut line = line;
            if let Some(rest) = line.strip_prefix(UTF8_BOM) {
                line = rest;
            }
            if line.is_empty() {
                continue;
            }

            if i < 3 {
                i += 1;
                if let Some((frame, fps)) = parse_fps_header(line)
                    && frame <= 1
                    && fps > 3.0
                    && fps < 100.0
                {
                    frame_rate = double_to_rational(fps, 100_000);
                    has_real_fps = true;
                    continue;
                }
                // `{DEFAULT}{}` carries default style tags for the decoder.
                if extradata.is_empty()
                    && let Some(tags) = line.strip_prefix("{DEFAULT}{}")
                    && !tags.is_empty()
                {
                    extradata = tags.as_bytes().to_vec();
                    continue;
                }
            }

            // SKIP_FRAME_ID twice, then the event text starts.
            let Some(text) = after_frame_ids(line) else {
                warn!(line = %line, "Invalid MicroDVD event");
                continue;
            };
            if text.is_empty() {
                continue;
            }
            let Some(pts) = get_pts(line) else {
                continue;
            };
            let converted = convert_text(text);
            if converted.is_empty() {
                // A tag-only event produces no cue without a MicroDVD
                // decoder, so it is not queued.
                continue;
            }
            events.push(RawEvent {
                pos,
                pts,
                duration: get_duration(line).unwrap_or(-1),
                data: converted.into_bytes(),
                side_data: Vec::new(),
            });
        }

        // The file's own frame rate header wins over the option.
        if !has_real_fps && let Some(subfps) = self.subfps {
            frame_rate = subfps;
        }
        self.time_base = frame_rate.invert();
        self.duration = events
            .iter()
            .map(|event| event.pts + event.duration.max(0))
            .max()
            .unwrap_or(0);
        self.queue = SubtitleQueue::from_events(events, false);
        Ok(extradata)
    }
}

impl Default for MicroDvdDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

/// Parse a `strtol()`-style signed integer: optional whitespace, optional
/// sign, digits. Returns the value and the remaining text.
fn parse_int(text: &str) -> Option<(i64, &str)> {
    let text = text.trim_start();
    let bytes = text.as_bytes();
    let mut end = 0;
    if matches!(bytes.first(), Some(b'+') | Some(b'-')) {
        end = 1;
    }
    let digits_start = end;
    while bytes.get(end).is_some_and(u8::is_ascii_digit) {
        end += 1;
    }
    if end == digits_start {
        return None;
    }
    text[..end].parse().ok().map(|value| (value, &text[end..]))
}

/// Parse a `scanf("%lf")`-style floating point prefix.
fn parse_double(text: &str) -> Option<f64> {
    let text = text.trim_start();
    let bytes = text.as_bytes();
    let mut end = 0;
    if matches!(bytes.first(), Some(b'+') | Some(b'-')) {
        end = 1;
    }
    let mut digits = 0;
    while bytes.get(end).is_some_and(u8::is_ascii_digit) {
        end += 1;
        digits += 1;
    }
    if bytes.get(end) == Some(&b'.') {
        end += 1;
        while bytes.get(end).is_some_and(u8::is_ascii_digit) {
            end += 1;
            digits += 1;
        }
    }
    if digits == 0 {
        return None;
    }
    // Exponent.
    if matches!(bytes.get(end), Some(b'e') | Some(b'E')) {
        let mut exp_end = end + 1;
        if matches!(bytes.get(exp_end), Some(b'+') | Some(b'-')) {
            exp_end += 1;
        }
        let exp_digits = exp_end;
        while bytes.get(exp_end).is_some_and(u8::is_ascii_digit) {
            exp_end += 1;
        }
        if exp_end > exp_digits {
            end = exp_end;
        }
    }
    text[..end].parse().ok()
}

/// `sscanf(line, "{%d}{}%6lf")` or `sscanf(line, "{%d}{%*d}%6lf")`: the
/// leading frame number and the frame rate.
fn parse_fps_header(line: &str) -> Option<(i64, f64)> {
    let rest = line.strip_prefix('{')?;
    let (frame, rest) = parse_int(rest)?;
    let rest = rest.strip_prefix('}')?;
    let rest = rest.strip_prefix('{')?;
    let rest = if let Some(rest) = rest.strip_prefix('}') {
        rest
    } else {
        let (_, rest) = parse_int(rest)?;
        rest.strip_prefix('}')?
    };
    // %6lf: at most 6 characters of the conversion.
    let field: String = rest.chars().take(6).collect();
    Some((frame, parse_double(&field)?))
}

/// The text after the second `}` (the two `SKIP_FRAME_ID` steps).
fn after_frame_ids(line: &str) -> Option<&str> {
    let first = line.find('}')?;
    let second = line[first + 1..].find('}')?;
    Some(&line[first + 1 + second + 1..])
}

/// `get_pts()`: `sscanf(buf, "{%d}{%c", &frame, &c) == 2`.
fn get_pts(line: &str) -> Option<i64> {
    let rest = line.strip_prefix('{')?;
    let (frame, rest) = parse_int(rest)?;
    let rest = rest.strip_prefix('}')?;
    let rest = rest.strip_prefix('{')?;
    rest.chars().next()?;
    Some(frame)
}

/// `get_duration()`: `sscanf(buf, "{%d}{%d}", &start, &end) == 2`. Like
/// `sscanf`, the trailing `}` is not required once both numbers are read.
fn get_duration(line: &str) -> Option<i64> {
    let rest = line.strip_prefix('{')?;
    let (start, rest) = parse_int(rest)?;
    let rest = rest.strip_prefix('}')?;
    let rest = rest.strip_prefix('{')?;
    let (end, _) = parse_int(rest)?;
    Some(end - start)
}

/// Whether a line matches one of the probe patterns
/// (`{%d}{}%c`, `{%d}{%d}%c` or `{DEFAULT}{}%c`).
fn probe_line(line: &str) -> bool {
    if let Some(rest) = line.strip_prefix("{DEFAULT}{}") {
        return !rest.is_empty();
    }
    let Some(rest) = line.strip_prefix('{') else {
        return false;
    };
    let Some((_, rest)) = parse_int(rest) else {
        return false;
    };
    let Some(rest) = rest.strip_prefix('}') else {
        return false;
    };
    let Some(rest) = rest.strip_prefix('{') else {
        return false;
    };
    if let Some(rest) = rest.strip_prefix('}') {
        return !rest.is_empty();
    }
    let Some((_, rest)) = parse_int(rest) else {
        return false;
    };
    let Some(rest) = rest.strip_prefix('}') else {
        return false;
    };
    !rest.is_empty()
}

/// MicroDVD tag keys FFmpeg recognizes (`MICRODVD_TAGS`, case-insensitive).
fn is_tag_key(c: char) -> bool {
    matches!(
        c.to_ascii_lowercase(),
        'c' | 'f' | 's' | 'h' | 'y' | 'p' | 'o'
    )
}

/// Strip one leading `{key:...}` tag, returning the text after it. Mirrors the
/// per-tag parsing in `microdvd_load_tags()`; `None` means "not a valid tag",
/// in which case the caller copies the text literally.
fn strip_one_tag(text: &str) -> Option<&str> {
    let rest = text.strip_prefix('{')?;
    let mut chars = rest.chars();
    let key = chars.next()?.to_ascii_lowercase();
    if !is_tag_key(key) || chars.next()? != ':' {
        return None;
    }
    let rest = &rest[2..];
    match key {
        // {y:...} / {Y:...}: style letters, up to the closing brace (256 max).
        'y' => {
            let end = rest.char_indices().take(257).find(|(_, c)| *c == '}');
            end.map(|(index, _)| &rest[index + 1..])
        }
        // {c:...}: [$#]hex
        'c' => {
            let trimmed = rest.trim_start_matches(['$', '#']);
            let hex_len = trimmed
                .find(|c: char| !c.is_ascii_hexdigit())
                .unwrap_or(trimmed.len());
            trimmed[hex_len..].strip_prefix('}')?;
            Some(&trimmed[hex_len + 1..])
        }
        // {f:...} and {h:...}: arbitrary text up to the closing brace.
        'f' | 'h' => rest.find('}').map(|index| &rest[index + 1..]),
        // {s:...}: decimal size
        's' => {
            let (_, after) = parse_int(rest)?;
            after.strip_prefix('}')
        }
        // {p:...}: a single position character.
        'p' => {
            let mut chars = rest.char_indices();
            let (_, _) = chars.next()?;
            let (index, _) = chars.next()?;
            rest[index..].strip_prefix('}')
        }
        // {o:...}: row,column coordinates.
        'o' => {
            let (_, rest) = parse_int(rest)?;
            let rest = rest.strip_prefix(',')?;
            let (_, rest) = parse_int(rest)?;
            rest.strip_prefix('}')
        }
        _ => None,
    }
}

/// Convert one MicroDVD text run to plain text: leading style tags (and the
/// non-persistent italic `/` marker) are dropped, `|` becomes a newline.
///
/// Mirrors the outer loop of `microdvd_decode_frame()`: tags are only parsed
/// at the start of a run (after a `|` or the start of the packet); unknown
/// `{...}` sequences stay as literal text.
fn convert_text(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while !rest.is_empty() {
        // check_for_italic_slash_marker()
        if let Some(stripped) = rest.strip_prefix('/') {
            rest = stripped;
        }
        while let Some(stripped) = strip_one_tag(rest) {
            rest = stripped;
            if let Some(stripped) = rest.strip_prefix('/') {
                rest = stripped;
            }
        }
        let end = rest.find('|').unwrap_or(rest.len());
        out.push_str(&rest[..end]);
        if end < rest.len() {
            out.push('\n');
            rest = &rest[end + 1..];
        } else {
            rest = "";
        }
    }
    out
}

/// `av_d2q()`: the best rational approximation of `value` with a denominator
/// of at most `max`.
fn double_to_rational(value: f64, max: i64) -> Rational {
    if !value.is_finite() || value.abs() > i32::MAX as f64 + 3.0 {
        return Rational::new(if value < 0.0 { -1 } else { 1 }, 0);
    }
    // frexp(): value = mantissa * 2^exp with mantissa in [0.5, 1).
    let exp = value.abs().log2().floor() as i32 + 1;
    let exponent = (exp - 1).max(0);
    let den: i64 = 1 << (61 - exponent);
    let num = (value * den as f64).round() as i64;
    let (num, den, _) = reduce(num, den, max);
    Rational::new(num, den)
}

/// Parse a `subfps` option value: a plain number (`25`, `23.976`) or a ratio
/// (`30000/1001`), like FFmpeg's `AV_OPT_TYPE_RATIONAL`.
fn parse_frame_rate(value: &str) -> Option<Rational> {
    let value = value.trim();
    if let Some((num, den)) = value.split_once('/') {
        let num: i64 = num.trim().parse().ok()?;
        let den: i64 = den.trim().parse().ok()?;
        if num <= 0 || den <= 0 {
            return None;
        }
        let (num, den, _) = reduce(num, den, 100_000);
        Some(Rational::new(num, den))
    } else {
        let fps: f64 = value.parse().ok()?;
        if !fps.is_finite() || fps <= 0.0 {
            return None;
        }
        Some(double_to_rational(fps, 100_000))
    }
}

impl Demuxer for MicroDvdDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        let extradata = self.read_all(io)?;
        let mut params = CodecParameters::new(CodecId::SubSrt, MediaType::Subtitle);
        params.extradata = extradata;
        let mut stream = Stream::new(0, params);
        stream.time_base = self.time_base;
        stream.duration = self.duration;
        let duration_us = oxmpeg_core::rational::rescale_q(
            self.duration,
            self.time_base,
            Rational::new(1, 1_000_000),
        );
        Ok(DemuxerHeader {
            streams: vec![stream],
            metadata: oxmpeg_core::metadata::Metadata::new(),
            duration: duration_us,
            start_time: 0,
            chapters: Vec::new(),
            programs: Vec::new(),
        })
    }

    fn read_packet(&mut self, _io: &mut BufferedIo) -> Result<Packet> {
        self.queue.next_packet().ok_or(Error::Eof)
    }

    fn seek(
        &mut self,
        _io: &mut BufferedIo,
        stream_index: usize,
        timestamp: i64,
        flags: SeekFlags,
    ) -> Result<()> {
        if stream_index != 0 {
            return Err(Error::StreamNotFound);
        }
        if self.queue.seek(
            timestamp,
            flags.contains(SeekFlags::BACKWARD),
            flags.contains(SeekFlags::FRAME),
        ) {
            Ok(())
        } else {
            Err(Error::Other("seek target out of range".into()))
        }
    }

    fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            // FFmpeg's MicroDVD AVOption.
            "subfps" => {
                self.subfps = Some(parse_frame_rate(value).ok_or_else(|| {
                    Error::InvalidArgument
                        .with_context(format!("invalid MicroDVD frame rate '{value}'"))
                })?);
                Ok(())
            }
            _ => Err(Error::InvalidArgument),
        }
    }
}

/// `ff_microdvd_demuxer` registration.
struct MicroDvdDemuxerFactory;

impl DemuxerFactory for MicroDvdDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "microdvd",
            long_name: "MicroDVD subtitle format",
            extensions: "sub",
            mime_types: "",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        // microdvd_probe(): the first three lines must be MicroDVD events.
        let text = String::from_utf8_lossy(data.buf);
        let mut buf: &str = &text;
        if let Some(rest) = buf.strip_prefix(UTF8_BOM) {
            buf = rest;
        }
        for _ in 0..3 {
            let end = buf.find(['\r', '\n']).unwrap_or(buf.len());
            if !probe_line(&buf[..end]) {
                return 0;
            }
            // ff_subtitles_next_line(): skip the line and its terminator.
            buf = &buf[end..];
            while let Some(rest) = buf.strip_prefix('\r') {
                buf = rest;
            }
            if let Some(rest) = buf.strip_prefix('\n') {
                buf = rest;
            }
        }
        oxmpeg_format::demuxer::PROBE_SCORE_MAX
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(MicroDvdDemuxer::new()))
    }
}

inventory::submit!(&MicroDvdDemuxerFactory as &dyn DemuxerFactory);

#[cfg(test)]
mod tests {
    use std::io::SeekFrom;

    use oxmpeg_core::error::Error as CoreError;
    use oxmpeg_format::io::IoContext;

    use super::*;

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
            Err(CoreError::InvalidData)
        }
        fn seek(&mut self, _pos: SeekFrom) -> Result<u64> {
            Err(CoreError::InvalidData)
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

    fn demux(input: &str, options: &[(&str, &str)]) -> (DemuxerHeader, Vec<Packet>) {
        let mut io = BufferedIo::new(Box::new(MemoryIo {
            data: input.as_bytes().to_vec(),
            pos: 0,
        }));
        let mut demuxer = MicroDvdDemuxer::new();
        for (key, value) in options {
            demuxer.set_option(key, value).unwrap();
        }
        let header = demuxer.read_header(&mut io).unwrap();
        let mut packets = Vec::new();
        while let Ok(packet) = demuxer.read_packet(&mut io) {
            packets.push(packet);
        }
        (header, packets)
    }

    #[test]
    fn probes_microdvd_and_rejects_other_text() {
        let probe = |data: &[u8]| {
            MicroDvdDemuxerFactory.probe(&ProbeData {
                filename: "in.sub",
                buf: data,
            })
        };
        assert_eq!(
            probe(b"{1}{1}23.976\n{100}{200}Hello\n{250}{300}World\n"),
            oxmpeg_format::demuxer::PROBE_SCORE_MAX
        );
        assert_eq!(
            probe(b"\xEF\xBB\xBF{0}{}{y:i}Hi\n{DEFAULT}{}{y:b}x\n{1}{2}y\n"),
            oxmpeg_format::demuxer::PROBE_SCORE_MAX
        );
        assert_eq!(probe(b"1\n00:00:01,000 --> 00:00:02,000\nHi\n"), 0);
        assert_eq!(probe(b"[Script Info]\nTitle: x\n"), 0);
        assert_eq!(probe(b""), 0);
        // Only two lines: FFmpeg's probe needs three.
        assert_eq!(probe(b"{1}{1}25\n{10}{20}Hi\n"), 0);
    }

    #[test]
    fn parses_frame_rate_headers() {
        assert_eq!(parse_fps_header("{1}{1}23.976"), Some((1, 23.976)));
        assert_eq!(parse_fps_header("{0}{}25"), Some((0, 25.0)));
        assert_eq!(parse_fps_header("{2}{1}30"), Some((2, 30.0)));
        assert_eq!(parse_fps_header("{1}{1}"), None);
        assert_eq!(parse_fps_header("1 00:00:01,000"), None);
    }

    #[test]
    fn frame_rate_header_sets_the_time_base() {
        let (header, _) = demux("{1}{1}25\n{100}{200}Hello\n", &[]);
        assert_eq!(header.streams[0].time_base, Rational::new(1, 25));
        let (header, _) = demux("{100}{200}Hello\n{250}{300}World\n{400}{450}!}\n", &[]);
        assert_eq!(header.streams[0].time_base, Rational::new(125, 2997));
    }

    #[test]
    fn subfps_option_is_the_fallback_frame_rate() {
        let input = "{100}{200}Hello\n{250}{300}World\n{400}{450}!}\n";
        let (header, _) = demux(input, &[("subfps", "30")]);
        assert_eq!(header.streams[0].time_base, Rational::new(1, 30));
        // A frame rate header in the file wins over -subfps.
        let (header, _) = demux("{1}{1}25\n{100}{200}Hello\n", &[("subfps", "30")]);
        assert_eq!(header.streams[0].time_base, Rational::new(1, 25));
        // Invalid values are rejected, like av_opt_set().
        assert!(parse_frame_rate("nope").is_none());
        assert_eq!(
            parse_frame_rate("30000/1001"),
            Some(Rational::new(30000, 1001))
        );
    }

    #[test]
    fn demuxes_events_with_pts_and_duration() {
        let (_, packets) = demux(
            "{1}{1}25\n{100}{200}Hello|World\n{250}{300}{y:i}Italic\n",
            &[],
        );
        assert_eq!(packets.len(), 2);
        assert_eq!((packets[0].pts, packets[0].duration), (100, 100));
        assert_eq!(packets[0].data.data(), b"Hello\nWorld");
        assert_eq!((packets[1].pts, packets[1].duration), (250, 50));
        assert_eq!(packets[1].data.data(), b"Italic");
    }

    #[test]
    fn fills_missing_durations_from_the_next_event() {
        let (_, packets) = demux("{1}{1}25\n{100}{}First\n{400}{}Second\n", &[]);
        assert_eq!(packets.len(), 2);
        assert_eq!(packets[0].duration, 300);
        assert_eq!(packets[1].duration, -1);
    }

    #[test]
    fn default_tags_become_extradata() {
        // `{DEFAULT}{}` on one of the first three lines carries style tags
        // for the decoder, like microdvd_read_header().
        let (header, _) = demux("{DEFAULT}{}{y:b}\n{1}{1}25\n{10}{20}Hi\n", &[]);
        assert_eq!(header.streams[0].codec_params.extradata, b"{y:b}");
    }

    #[test]
    fn converts_microdvd_tags_and_line_breaks() {
        assert_eq!(convert_text("plain"), "plain");
        assert_eq!(convert_text("a|b|c"), "a\nb\nc");
        assert_eq!(convert_text("{y:i}styled"), "styled");
        assert_eq!(convert_text("{Y:bu}{c:$0000ff}red"), "red");
        assert_eq!(convert_text("{p:1}{o:10,20}pos"), "pos");
        // Tags are only parsed at the start of a run, like FFmpeg's decoder.
        assert_eq!(convert_text("{f:Arial}font{s:12}size"), "font{s:12}size");
        assert_eq!(convert_text("{f:Arial}font|{s:12}size"), "font\nsize");
        assert_eq!(convert_text("{unknown}kept"), "{unknown}kept");
        assert_eq!(convert_text("/italic"), "italic");
        assert_eq!(convert_text("a|/b"), "a\nb");
        assert_eq!(convert_text("{y:i"), "{y:i");
    }
}
