//! TTML (Timed Text Markup Language) demuxer.
//!
//! TTML is an XML document: `<tt><body><div><p begin="..." end="...">` with
//! inline `<span>` styling, `<br/>` line breaks and XML entities. FFmpeg only
//! ships a TTML muxer (`libavformat/ttmlenc.c`) and encoder
//! (`libavcodec/ttmlenc.c`), so this demuxer follows the W3C specification
//! (<https://www.w3.org/TR/ttml1/>, <https://www.w3.org/TR/ttml2/>) instead of
//! a C implementation.
//!
//! Each `<p>` paragraph becomes one text packet: the XML markup is stripped
//! to plain text (`<br/>` stays a newline), and the paragraph timing becomes
//! the packet pts/duration in a millisecond time base, matching the TTML
//! muxer's `avpriv_set_pts_info(st, 64, 1, 1000)`.
//!
//! Time expressions cover the spec's clock time (`hh:mm:ss.mmm`,
//! `hh:mm:ss:ff` frames) and offset time (`1.5h`, `10m`, `10s`, `250ms`, `5f`,
//! `20t`). Frames and ticks use the document's `ttp:frameRate` /
//! `ttp:tickRate` (defaults 30 and 1). Timing attributes are inherited from
//! enclosing elements with `par` time-container semantics: a child's
//! `begin`/`end` is relative to the parent's begin.

use std::collections::VecDeque;

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::rational::Rational;
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, ProbeData, SeekFlags, Stream,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;

/// Milliseconds time base, as set by the TTML muxer in `ttmlenc.c`.
const MS_TIME_BASE: Rational = Rational::new(1, 1000);

/// Default frame rate of TTML documents (`ttp:frameRate`).
const DEFAULT_FRAME_RATE: f64 = 30.0;
/// Default tick rate of TTML documents (`ttp:tickRate`).
const DEFAULT_TICK_RATE: f64 = 1.0;

/// One element of the parsed XML document.
#[derive(Debug, Clone, PartialEq)]
struct XmlElement {
    name: String,
    attrs: Vec<(String, String)>,
    children: Vec<XmlContent>,
}

#[derive(Debug, Clone, PartialEq)]
enum XmlContent {
    Element(XmlElement),
    Text(String),
}

impl XmlElement {
    /// Attribute value by local name (namespace prefixes are ignored),
    /// matching TTML attributes such as `begin`, `ttp:frameRate` or
    /// `xml:space`.
    fn attr(&self, local: &str) -> Option<&str> {
        self.attrs
            .iter()
            .find(|(name, _)| local_name(name) == local)
            .map(|(_, value)| value.as_str())
    }
}

/// The local part of a possibly prefixed XML name: `ttp:frameRate` ->
/// `frameRate`.
fn local_name(name: &str) -> &str {
    name.rsplit(':').next().unwrap_or(name)
}

/// Find the `>` ending a tag, ignoring `>` inside quoted attribute values.
fn find_tag_end(input: &str) -> Option<usize> {
    let mut quote: Option<char> = None;
    for (i, c) in input.char_indices() {
        match quote {
            Some(q) => {
                if c == q {
                    quote = None;
                }
            }
            None => match c {
                '"' | '\'' => quote = Some(c),
                '>' => return Some(i),
                _ => {}
            },
        }
    }
    None
}

/// Split the inside of a start tag into its name and attributes.
fn parse_tag(tag: &str) -> (String, Vec<(String, String)>) {
    let tag = tag.trim();
    let name_end = tag.find(|c: char| c.is_whitespace()).unwrap_or(tag.len());
    let name = tag[..name_end].to_string();
    let mut attrs = Vec::new();
    let mut rest = tag[name_end..].trim_start();
    while !rest.is_empty() {
        let key_end = rest
            .find(|c: char| c.is_whitespace() || c == '=')
            .unwrap_or(rest.len());
        let key = rest[..key_end].to_string();
        rest = rest[key_end..].trim_start();
        let Some(value_part) = rest.strip_prefix('=') else {
            // Malformed attribute without a value: keep it as an empty one.
            attrs.push((key, String::new()));
            continue;
        };
        let value_part = value_part.trim_start();
        let (value, consumed) = if let Some(quote) = value_part.chars().next()
            && (quote == '"' || quote == '\'')
        {
            match value_part[1..].find(quote) {
                Some(end) => (&value_part[1..1 + end], end + 2),
                None => (&value_part[1..], value_part.len()),
            }
        } else {
            let end = value_part
                .find(|c: char| c.is_whitespace())
                .unwrap_or(value_part.len());
            (&value_part[..end], end)
        };
        attrs.push((key, decode_entities(value)));
        rest = value_part[consumed..].trim_start();
    }
    (name, attrs)
}

/// Parse an XML document into one root element. Returns `None` for input
/// that is not well-formed enough for our purposes (mismatched or unclosed
/// tags).
fn parse_xml(input: &str) -> Option<XmlElement> {
    let input = input.strip_prefix('\u{feff}').unwrap_or(input);
    let mut rest = input;
    let mut stack: Vec<XmlElement> = Vec::new();
    let mut root: Option<XmlElement> = None;

    let push = |element: XmlElement, stack: &mut Vec<XmlElement>, root: &mut Option<XmlElement>| {
        match stack.last_mut() {
            Some(parent) => parent.children.push(XmlContent::Element(element)),
            None => {
                if root.is_some() {
                    return false;
                }
                *root = Some(element);
            }
        }
        true
    };

    loop {
        let Some(pos) = rest.find('<') else {
            let text = rest;
            if let Some(top) = stack.last_mut() {
                top.children.push(XmlContent::Text(decode_entities(text)));
            }
            break;
        };
        if pos > 0 {
            let text = &rest[..pos];
            if let Some(top) = stack.last_mut() {
                top.children.push(XmlContent::Text(decode_entities(text)));
            }
        }
        rest = &rest[pos..];

        if let Some(after) = rest.strip_prefix("<!--") {
            let end = after.find("-->")?;
            rest = &after[end + 3..];
        } else if let Some(after) = rest.strip_prefix("<![CDATA[") {
            let end = after.find("]]>")?;
            if let Some(top) = stack.last_mut() {
                top.children
                    .push(XmlContent::Text(after[..end].to_string()));
            }
            rest = &after[end + 3..];
        } else if rest.starts_with("<?") {
            let end = rest.find("?>")?;
            rest = &rest[end + 2..];
        } else if rest.starts_with("<!") {
            // DOCTYPE and friends: skip to the closing '>', past an internal
            // subset in brackets.
            let mut depth = 0i32;
            let mut end = None;
            for (i, c) in rest.char_indices().skip(2) {
                match c {
                    '[' => depth += 1,
                    ']' => depth -= 1,
                    '>' if depth == 0 => {
                        end = Some(i);
                        break;
                    }
                    _ => {}
                }
            }
            rest = &rest[end? + 1..];
        } else {
            let end = find_tag_end(rest)?;
            let tag = &rest[1..end];
            rest = &rest[end + 1..];
            if let Some(closing) = tag.strip_prefix('/') {
                let name = closing.trim();
                let element = stack.pop()?;
                if !element.name.eq_ignore_ascii_case(name) {
                    return None;
                }
                if !push(element, &mut stack, &mut root) {
                    return None;
                }
            } else {
                let self_closing = tag.trim_end().ends_with('/');
                let tag = tag.trim_end().trim_end_matches('/');
                let (name, attrs) = parse_tag(tag);
                let element = XmlElement {
                    name,
                    attrs,
                    children: Vec::new(),
                };
                if self_closing {
                    if !push(element, &mut stack, &mut root) {
                        return None;
                    }
                } else {
                    stack.push(element);
                }
            }
        }
    }
    if !stack.is_empty() {
        return None;
    }
    root
}

/// Decode the XML entities TTML documents use (`&amp;`, `&#35;`, ...).
/// Unknown entities are kept literally.
fn decode_entities(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(pos) = rest.find('&') {
        out.push_str(&rest[..pos]);
        let after = &rest[pos + 1..];
        let Some(end) = after.find(';') else {
            out.push_str(&rest[pos..]);
            return out;
        };
        let entity = &after[..end];
        let decoded = match entity {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            _ => {
                let number = entity.strip_prefix('#').map(|digits| {
                    if let Some(hex) = digits
                        .strip_prefix('x')
                        .or_else(|| digits.strip_prefix('X'))
                    {
                        u32::from_str_radix(hex, 16).ok()
                    } else {
                        digits.parse::<u32>().ok()
                    }
                });
                number.flatten().and_then(char::from_u32)
            }
        };
        match decoded {
            Some(c) => out.push(c),
            None => out.push_str(&rest[pos..pos + end + 2]),
        }
        rest = &after[end + 1..];
    }
    out.push_str(rest);
    out
}

/// Effective timing and layout parameters inherited down the document.
#[derive(Debug, Clone, Copy)]
struct TimingContext {
    frame_rate: f64,
    tick_rate: f64,
    /// Absolute begin of the enclosing time container, in milliseconds.
    begin: i64,
    /// Absolute end of the enclosing time container, when it declares one.
    end: Option<i64>,
}

/// Parse a TTML time expression into milliseconds.
///
/// Clock time is `hh:mm:ss` with an optional `.fraction` or `:frames`
/// suffix; offset time is a number followed by `h`, `m`, `s`, `ms`, `f` or
/// `t`.
fn parse_time_expression(expr: &str, frame_rate: f64, tick_rate: f64) -> Option<i64> {
    let expr = expr.trim();
    if expr.is_empty() {
        return None;
    }
    if expr.contains(':') {
        let parts: Vec<&str> = expr.split(':').collect();
        let (hours, minutes, seconds, frames) = match parts.as_slice() {
            [h, m, s] => (*h, *m, *s, None),
            [h, m, s, f] => (*h, *m, *s, Some(*f)),
            // Be lenient with the hours-less form `mm:ss`.
            [m, s] => ("0", *m, *s, None),
            _ => return None,
        };
        let hours: i64 = hours.trim().parse().ok()?;
        let minutes: i64 = minutes.trim().parse().ok()?;
        let (secs, fraction) = match seconds.split_once('.') {
            Some((whole, fraction)) => (whole, Some(fraction)),
            None => (seconds, None),
        };
        let seconds: i64 = secs.trim().parse().ok()?;
        let mut millis = ((hours * 60 + minutes) * 60 + seconds) * 1000;
        if let Some(fraction) = fraction {
            // Fractional seconds: pad/truncate to milliseconds.
            let digits: String = fraction.chars().take(3).collect();
            let value: i64 = format!("{digits:0<3}").parse().ok()?;
            millis += value;
        }
        if let Some(frames) = frames {
            let frames: i64 = frames.trim().parse().ok()?;
            millis += (frames as f64 * 1000.0 / frame_rate).round() as i64;
        }
        Some(millis)
    } else {
        let split = expr
            .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == '+'))
            .unwrap_or(expr.len());
        let (number, unit) = expr.split_at(split);
        let value: f64 = number.parse().ok()?;
        let scale = match unit.trim() {
            "h" => 3_600_000.0,
            "m" => 60_000.0,
            "s" => 1_000.0,
            "ms" => 1.0,
            "f" => 1_000.0 / frame_rate,
            "t" => 1_000.0 / tick_rate,
            _ => return None,
        };
        Some((value * scale).round() as i64)
    }
}

/// Collect the visible text of a paragraph: nested markup is stripped,
/// `<br/>` becomes a newline and metadata/animation elements are skipped.
fn collect_text(element: &XmlElement, out: &mut String, preserve: bool) {
    let preserve = preserve
        || element
            .attr("space")
            .map(|value| value == "preserve")
            .unwrap_or(false);
    for child in &element.children {
        match child {
            XmlContent::Text(text) => out.push_str(text),
            XmlContent::Element(child) => match local_name(&child.name) {
                "br" => out.push('\n'),
                "metadata" | "set" | "animate" | "animateColor" | "animateMotion"
                | "animateTransform" => {}
                _ => collect_text(child, out, preserve),
            },
        }
    }
}

/// XML whitespace handling: with the default `xml:space="default"` runs of
/// whitespace collapse to one space and lines are trimmed; `preserve` keeps
/// the text as written.
fn normalize_text(text: &str, preserve: bool) -> String {
    if preserve {
        return text.trim_matches('\n').to_string();
    }
    let mut lines: Vec<String> = text
        .split('\n')
        .map(|line| line.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect();
    while lines.first().is_some_and(|line| line.is_empty()) {
        lines.remove(0);
    }
    while lines.last().is_some_and(|line| line.is_empty()) {
        lines.pop();
    }
    lines.join("\n")
}

/// A paragraph before its implicit end is resolved against its neighbours.
struct Cue {
    begin: i64,
    end: Option<i64>,
    text: String,
}

/// Walk the document, resolving inherited timing and collecting paragraphs.
fn collect_cues(element: &XmlElement, ctx: TimingContext, cues: &mut Vec<Cue>) {
    // <head> holds styling and metadata only, never timed text.
    if local_name(&element.name) == "head" {
        return;
    }

    let begin_local = element
        .attr("begin")
        .and_then(|expr| parse_time_expression(expr, ctx.frame_rate, ctx.tick_rate));
    let begin = ctx.begin + begin_local.unwrap_or(0);

    let end = if let Some(expr) = element.attr("end") {
        parse_time_expression(expr, ctx.frame_rate, ctx.tick_rate).map(|end| ctx.begin + end)
    } else if let Some(expr) = element.attr("dur") {
        parse_time_expression(expr, ctx.frame_rate, ctx.tick_rate).map(|duration| begin + duration)
    } else {
        ctx.end
    };

    let child_ctx = TimingContext { begin, end, ..ctx };

    if local_name(&element.name) == "p" {
        let mut text = String::new();
        collect_text(element, &mut text, false);
        let preserve = element
            .attr("space")
            .map(|value| value == "preserve")
            .unwrap_or(false);
        let text = normalize_text(&text, preserve);
        if !text.is_empty() {
            cues.push(Cue { begin, end, text });
        }
        return;
    }

    for child in &element.children {
        if let XmlContent::Element(child) = child {
            collect_cues(child, child_ctx, cues);
        }
    }
}

/// Whether the buffer's root element is TTML's `<tt>` (optionally a
/// namespaced `<tt:tt>`), after the prolog.
fn looks_like_ttml(data: &[u8]) -> bool {
    let text = String::from_utf8_lossy(data);
    let mut rest = text.trim_start_matches('\u{feff}').trim_start();
    loop {
        if let Some(after) = rest.strip_prefix("<?") {
            match after.find("?>") {
                Some(end) => rest = after[end + 2..].trim_start(),
                None => return false,
            }
        } else if let Some(after) = rest.strip_prefix("<!--") {
            match after.find("-->") {
                Some(end) => rest = after[end + 3..].trim_start(),
                None => return false,
            }
        } else if rest.starts_with("<!") {
            match rest.find('>') {
                Some(end) => rest = rest[end + 1..].trim_start(),
                None => return false,
            }
        } else {
            break;
        }
    }
    let Some(after) = rest.strip_prefix('<') else {
        return false;
    };
    let name_end = after
        .find(|c: char| c.is_whitespace() || c == '>' || c == '/')
        .unwrap_or(after.len());
    local_name(&after[..name_end]) == "tt"
}

/// TTML demuxer.
pub struct TtmlDemuxer {
    packets: VecDeque<Packet>,
    duration: i64,
}

impl TtmlDemuxer {
    pub fn new() -> Self {
        Self {
            packets: VecDeque::new(),
            duration: 0,
        }
    }

    /// Parse the whole document into one packet per paragraph.
    fn read_all(&mut self, io: &mut BufferedIo) -> Result<()> {
        let mut data = Vec::new();
        loop {
            let chunk = io.read_up_to(64 * 1024)?;
            if chunk.is_empty() {
                break;
            }
            data.extend_from_slice(&chunk);
        }
        let text = String::from_utf8_lossy(&data);
        let root = parse_xml(&text).ok_or(Error::InvalidData)?;

        let frame_rate_multiplier = root
            .attr("frameRateMultiplier")
            .and_then(|value| {
                let mut parts = value.split_whitespace();
                let numerator: f64 = parts.next()?.parse().ok()?;
                let denominator: f64 = parts.next().unwrap_or("1").parse().ok()?;
                if denominator == 0.0 {
                    None
                } else {
                    Some(numerator / denominator)
                }
            })
            .unwrap_or(1.0);
        let frame_rate = root
            .attr("frameRate")
            .and_then(|value| value.parse::<f64>().ok())
            .filter(|value| *value > 0.0)
            .unwrap_or(DEFAULT_FRAME_RATE)
            * frame_rate_multiplier;
        let tick_rate = root
            .attr("tickRate")
            .and_then(|value| value.parse::<f64>().ok())
            .filter(|value| *value > 0.0)
            .unwrap_or(DEFAULT_TICK_RATE);

        let ctx = TimingContext {
            frame_rate,
            tick_rate,
            begin: 0,
            end: None,
        };
        let mut cues = Vec::new();
        collect_cues(&root, ctx, &mut cues);

        // Paragraphs without an explicit end inherit the next cue's begin
        // (TTML's implicit duration for a par container).
        for i in 0..cues.len() {
            if cues[i].end.is_none() {
                let next_begin = cues[i + 1..]
                    .iter()
                    .map(|cue| cue.begin)
                    .find(|begin| *begin > cues[i].begin);
                cues[i].end = next_begin;
            }
        }

        for cue in cues {
            let duration = cue
                .end
                .unwrap_or(cue.begin)
                .saturating_sub(cue.begin)
                .max(0);
            let mut packet = Packet::from_slice(cue.text.as_bytes());
            packet.stream_index = 0;
            packet.pts = cue.begin;
            packet.dts = cue.begin;
            packet.duration = duration;
            packet.flags = PacketFlags::KEY;
            self.duration = self.duration.max(cue.begin + duration);
            self.packets.push_back(packet);
        }
        Ok(())
    }
}

impl Default for TtmlDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl Demuxer for TtmlDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        self.read_all(io)?;
        let params = CodecParameters::new(CodecId::SubTtml, MediaType::Subtitle);
        let mut stream = Stream::new(0, params);
        stream.time_base = MS_TIME_BASE;
        stream.duration = self.duration;
        Ok(DemuxerHeader {
            streams: vec![stream],
            metadata: oxmpeg_core::metadata::Metadata::new(),
            duration: self.duration * 1000, // AV_TIME_BASE units
            start_time: 0,
            chapters: Vec::new(),
            programs: Vec::new(),
        })
    }

    fn read_packet(&mut self, _io: &mut BufferedIo) -> Result<Packet> {
        self.packets.pop_front().ok_or(Error::Eof)
    }

    fn seek(
        &mut self,
        _io: &mut BufferedIo,
        stream_index: usize,
        timestamp: i64,
        _flags: SeekFlags,
    ) -> Result<()> {
        if stream_index != 0 {
            return Err(Error::StreamNotFound);
        }
        while let Some(front) = self.packets.front() {
            if front.pts + front.duration.max(0) <= timestamp {
                self.packets.pop_front();
            } else {
                break;
            }
        }
        Ok(())
    }
}

/// `ff_ttml_demuxer` registration.
struct TtmlDemuxerFactory;

impl DemuxerFactory for TtmlDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "ttml",
            long_name: "TTML subtitle",
            extensions: "ttml,dfxp",
            mime_types: "application/ttml+xml",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        if looks_like_ttml(data.buf) {
            return oxmpeg_format::demuxer::PROBE_SCORE_MAX;
        }
        let filename = data.filename.to_ascii_lowercase();
        if (filename.ends_with(".ttml") || filename.ends_with(".dfxp"))
            && String::from_utf8_lossy(data.buf)
                .trim_start()
                .starts_with('<')
        {
            return oxmpeg_format::demuxer::PROBE_SCORE_EXTENSION;
        }
        0
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(TtmlDemuxer::new()))
    }
}

inventory::submit!(&TtmlDemuxerFactory as &dyn DemuxerFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::MemoryIo;
    use oxmpeg_format::io::IoContext;

    fn demux(input: &str) -> (DemuxerHeader, Vec<Packet>) {
        let mut io = BufferedIo::new(Box::new(MemoryIo {
            data: input.as_bytes().to_vec(),
            pos: 0,
        }));
        let mut demuxer = TtmlDemuxer::new();
        let header = demuxer.read_header(&mut io).unwrap();
        let mut packets = Vec::new();
        while let Ok(packet) = demuxer.read_packet(&mut io) {
            packets.push(packet);
        }
        (header, packets)
    }

    const FIXTURE: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<tt xmlns="http://www.w3.org/ns/ttml"
    xmlns:tts="http://www.w3.org/ns/ttml#styling"
    xmlns:ttp="http://www.w3.org/ns/ttml#parameter"
    ttp:frameRate="25">
  <head>
    <metadata><title>Fixture</title></metadata>
    <styling><style xml:id="s1" tts:color="white"/></styling>
  </head>
  <body>
    <div>
      <p begin="00:00:01.000" end="00:00:03.500">Hello &amp; welcome</p>
      <p begin="4.5s" dur="2s">Second <span tts:fontStyle="italic">cue</span><br/>line two</p>
      <p begin="00:00:10:05" end="00:00:11:00">Frame time &#35;3</p>
    </div>
    <div begin="20s">
      <p begin="1s" end="2s">Nested timing</p>
    </div>
  </body>
</tt>
"#;

    #[test]
    fn demuxes_paragraphs_with_inherited_timing() {
        let (header, packets) = demux(FIXTURE);
        assert_eq!(header.streams.len(), 1);
        assert_eq!(header.streams[0].codec_params.codec_id, CodecId::SubTtml);
        assert_eq!(header.streams[0].time_base, MS_TIME_BASE);
        assert_eq!(header.duration, 22_000_000);

        let cues: Vec<(i64, i64, &str)> = packets
            .iter()
            .map(|packet| {
                (
                    packet.pts,
                    packet.duration,
                    std::str::from_utf8(packet.data.data()).unwrap(),
                )
            })
            .collect();
        assert_eq!(
            cues,
            vec![
                (1_000, 2_500, "Hello & welcome"),
                (4_500, 2_000, "Second cue\nline two"),
                // 25 fps: frame 5 is 200 ms.
                (10_200, 800, "Frame time #3"),
                (21_000, 1_000, "Nested timing"),
            ]
        );
    }

    #[test]
    fn implicit_end_uses_the_next_begin() {
        let input = r#"<tt><body><div>
            <p begin="1s">first</p>
            <p begin="3s" end="4s">second</p>
        </div></body></tt>"#;
        let (_, packets) = demux(input);
        assert_eq!(packets.len(), 2);
        assert_eq!((packets[0].pts, packets[0].duration), (1_000, 2_000));
        assert_eq!((packets[1].pts, packets[1].duration), (3_000, 1_000));
    }

    #[test]
    fn parses_clock_and_offset_time_expressions() {
        assert_eq!(
            parse_time_expression("00:00:01.000", 30.0, 1.0),
            Some(1_000)
        );
        assert_eq!(
            parse_time_expression("01:02:03.004", 30.0, 1.0),
            Some(3_723_004)
        );
        assert_eq!(
            parse_time_expression("00:00:10:15", 30.0, 1.0),
            Some(10_500)
        );
        assert_eq!(parse_time_expression("1.5s", 30.0, 1.0), Some(1_500));
        assert_eq!(parse_time_expression("250ms", 30.0, 1.0), Some(250));
        assert_eq!(parse_time_expression("2m", 30.0, 1.0), Some(120_000));
        assert_eq!(parse_time_expression("1h", 30.0, 1.0), Some(3_600_000));
        assert_eq!(parse_time_expression("15f", 30.0, 1.0), Some(500));
        assert_eq!(parse_time_expression("20t", 30.0, 2.0), Some(10_000));
        assert_eq!(parse_time_expression("nonsense", 30.0, 1.0), None);
    }

    #[test]
    fn probe_recognizes_ttml_roots_and_extensions() {
        let factory = TtmlDemuxerFactory;
        let xml = br#"<?xml version="1.0"?><tt xmlns="http://www.w3.org/ns/ttml"></tt>"#;
        assert_eq!(
            factory.probe(&ProbeData {
                filename: "subs.bin",
                buf: xml,
            }),
            oxmpeg_format::demuxer::PROBE_SCORE_MAX
        );
        assert_eq!(
            factory.probe(&ProbeData {
                filename: "subs.ttml",
                buf: b"<tt></tt>",
            }),
            oxmpeg_format::demuxer::PROBE_SCORE_MAX
        );
        assert_eq!(
            factory.probe(&ProbeData {
                filename: "subs.dfxp",
                buf: b"  <tt",
            }),
            oxmpeg_format::demuxer::PROBE_SCORE_MAX
        );
        assert_eq!(
            factory.probe(&ProbeData {
                filename: "subs.ttml",
                buf: b"not xml",
            }),
            0
        );
        assert_eq!(
            factory.probe(&ProbeData {
                filename: "subs.srt",
                buf: b"1\n00:00:01,000 --> 00:00:02,000\nHi\n",
            }),
            0
        );
    }

    #[test]
    fn rejects_malformed_documents() {
        let mut io = BufferedIo::new(Box::new(MemoryIo {
            data: b"<tt><body><p begin=\"1s\">unclosed".to_vec(),
            pos: 0,
        }));
        let mut demuxer = TtmlDemuxer::new();
        assert!(demuxer.read_header(&mut io).is_err());
    }

    /// Sanity check that the fixture path through `MemoryIo` is a real
    /// `IoContext` implementation.
    fn _assert_memory_io_is_io_context() {
        fn assert_impl<T: IoContext>() {}
        assert_impl::<MemoryIo>();
    }
}
