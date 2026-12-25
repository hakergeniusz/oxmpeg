//! WebVTT muxer, translated from FFmpeg's `libavformat/webvttenc.c`.
//!
//! On top of FFmpeg's output (a `WEBVTT` header and one cue per packet) this
//! muxer keeps WebVTT structure FFmpeg drops: `STYLE` blocks carried as
//! `webvtt_style` metadata, and cue settings derived from the subtitle
//! position rectangle side data. A raw `-->` inside cue text is escaped as
//! `--&gt;`, since a WebVTT cue payload must not contain that sequence.

use std::borrow::Cow;

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::packet::{Packet, PacketSideDataType};
use oxmpeg_core::rational::Rational;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;
use tracing::warn;

use crate::{MS_TIME_BASE, read_i32, rescale_duration, rescale_ts, side_data};

/// WebVTT muxer, a port of FFmpeg's webvtt muxer.
#[derive(Debug)]
pub struct WebVttMuxer {
    /// Time base of the incoming packets.
    time_base: Rational,
    /// Reference canvas for position side data, `(width, height)`; zero
    /// entries mean unknown.
    canvas: (u32, u32),
    /// `STYLE` block contents written between the header and the cues.
    styles: Vec<String>,
}

impl WebVttMuxer {
    /// Create a WebVTT muxer.
    pub fn new() -> Self {
        Self {
            time_base: MS_TIME_BASE,
            canvas: (0, 0),
            styles: Vec::new(),
        }
    }

    /// Queue each `STYLE` block in `style` unless it is already queued.
    ///
    /// `webvtt_style` metadata carries every block joined by a blank line
    /// (the demuxer's encoding). A blank line ends a WebVTT block, so it
    /// cannot occur inside a `STYLE` block's CSS and unambiguously separates
    /// blocks while preserving multi-line CSS. A single-newline-joined value
    /// from an external source stays one valid `STYLE` block.
    fn add_style(&mut self, style: &str) {
        let normalized = style.replace("\r\n", "\n");
        for block in normalized.split("\n\n").map(str::trim) {
            if !block.is_empty() && !self.styles.iter().any(|s| s == block) {
                self.styles.push(block.to_string());
            }
        }
    }
}

impl Default for WebVttMuxer {
    fn default() -> Self {
        Self::new()
    }
}

/// `webvtt_write_time()`: `HH:` is only printed when the hour is non-zero.
fn write_time(out: &mut String, mut millisec: i64) {
    let mut sec = millisec / 1000;
    millisec -= 1000 * sec;
    let mut min = sec / 60;
    sec -= 60 * min;
    let hour = min / 60;
    min -= 60 * hour;

    if hour > 0 {
        out.push_str(&format!("{hour:02}:"));
    }
    out.push_str(&format!("{min:02}:{sec:02}.{millisec:03}"));
}

/// FFmpeg prints side data with `%.*s`, which stops at the first NUL.
fn c_string(data: &[u8]) -> &[u8] {
    match data.iter().position(|&b| b == 0) {
        Some(nul) => &data[..nul],
        None => data,
    }
}

/// `value` as a rounded percentage of `total`, clamped to `0..=100`.
fn percent(value: i64, total: u32) -> i64 {
    if total == 0 {
        return 0;
    }
    let total = i64::from(total);
    let value = value.clamp(0, total);
    (value * 100 + total / 2) / total
}

/// Map FFmpeg's subtitle position rectangle (`x1, y1, x2, y2`, `-1` when
/// unset) to WebVTT cue settings.
///
/// `position` is the anchor the `align` setting refers to: the left edge for
/// `align:start`, the right edge for `align:end` and the center otherwise.
/// `line` is the top of the rectangle, matching WebVTT's default
/// `line-align:start`.
fn position_settings(packet: &Packet, canvas: (u32, u32)) -> Option<String> {
    let (width, height) = canvas;
    if width == 0 || height == 0 {
        return None;
    }
    let position = side_data(packet, PacketSideDataType::SubtitlePosition)?;
    if position.data.len() != 16 {
        return None;
    }
    let x1 = i64::from(read_i32(&position.data, 0));
    let y1 = i64::from(read_i32(&position.data, 4));
    let x2 = i64::from(read_i32(&position.data, 8));
    // Offset 12 (the rectangle bottom) has no cue-setting equivalent.

    let horizontal = match (x1 >= 0, x2 >= 0) {
        (true, true) => {
            let center = (x1 + x2) / 2;
            let width = i64::from(width);
            Some(if center * 3 < width {
                ("start", x1)
            } else if center * 3 > width * 2 {
                ("end", x2)
            } else {
                ("center", center)
            })
        }
        (true, false) => Some(("start", x1)),
        (false, true) => Some(("end", x2)),
        (false, false) => None,
    };
    // Only the rectangle top maps to `line` (whose default align is start).
    // The bottom would place the cue below the rectangle, so it is not used
    // as a fallback.
    let line = (y1 >= 0).then_some(y1);

    let mut settings = Vec::new();
    if let Some((align, _)) = horizontal {
        settings.push(format!("align:{align}"));
    }
    if let Some(line) = line {
        settings.push(format!("line:{}%", percent(line, height)));
    }
    if let Some((_, anchor)) = horizontal {
        settings.push(format!("position:{}%", percent(anchor, width)));
    }
    if settings.is_empty() {
        None
    } else {
        Some(settings.join(" "))
    }
}

/// Escape `-->` in cue text as `--&gt;`.
///
/// WebVTT forbids the raw sequence inside a cue payload, and `&gt;` is the
/// character reference a WebVTT parser turns back into `>`.
fn escape_cue_text(data: &[u8]) -> Cow<'_, [u8]> {
    if !data.windows(3).any(|window| window == b"-->") {
        return Cow::Borrowed(data);
    }
    let mut out = Vec::with_capacity(data.len() + 8);
    let mut i = 0;
    while i < data.len() {
        if data[i..].starts_with(b"-->") {
            out.extend_from_slice(b"--&gt;");
            i += 3;
        } else {
            out.push(data[i]);
            i += 1;
        }
    }
    Cow::Owned(out)
}

/// Parse a `WIDTHxHEIGHT` canvas option. A zero dimension is rejected: it
/// would silently disable the position-derived cue settings.
fn parse_canvas(value: &str) -> Option<(u32, u32)> {
    let (width, height) = value.split_once(['x', 'X'])?;
    let width: u32 = width.trim().parse().ok()?;
    let height: u32 = height.trim().parse().ok()?;
    (width > 0 && height > 0).then_some((width, height))
}

impl Muxer for WebVttMuxer {
    fn write_header(&mut self, io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        // avpriv_set_pts_info(s, 64, 1, 1000)
        if let Some(stream) = streams.first() {
            self.time_base = stream.time_base;
        }
        // Style metadata belongs to the subtitle stream, which need not be
        // the first stream when a video stream precedes it.
        for stream in streams {
            if let Some(style) = stream.metadata.get("webvtt_style") {
                self.add_style(style);
            }
        }
        if self.canvas == (0, 0) {
            // Subtitle streams rarely carry dimensions, so take the canvas
            // from the first stream that has both (normally the video
            // stream the position rectangle refers to).
            self.canvas = streams
                .iter()
                .map(|stream| (stream.codec_params.width, stream.codec_params.height))
                .find(|&(width, height)| width != 0 && height != 0)
                .unwrap_or((0, 0));
        }
        io.write_bytes(b"WEBVTT\n")?;
        for style in &self.styles {
            io.write_bytes(b"\nSTYLE\n")?;
            io.write_bytes(style.as_bytes())?;
            if !style.ends_with('\n') {
                io.write_bytes(b"\n")?;
            }
        }
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        io.write_bytes(b"\n")?;

        if let Some(id) = side_data(packet, PacketSideDataType::WebvttIdentifier) {
            let id = c_string(&id.data);
            if !id.is_empty() {
                io.write_bytes(id)?;
                io.write_bytes(b"\n")?;
            }
        }

        let start = rescale_ts(packet.pts, self.time_base, MS_TIME_BASE);
        let duration = rescale_duration(packet.duration, self.time_base, MS_TIME_BASE);
        let end = start.wrapping_add(duration);

        let mut times = String::new();
        write_time(&mut times, start);
        times.push_str(" --> ");
        write_time(&mut times, end);
        io.write_bytes(times.as_bytes())?;

        let explicit = side_data(packet, PacketSideDataType::WebvttSettings)
            .map(|settings| c_string(&settings.data))
            .filter(|settings| !settings.is_empty());
        let generated = position_settings(packet, self.canvas);
        if let Some(settings) = explicit {
            io.write_bytes(b" ")?;
            io.write_bytes(settings)?;
        } else if let Some(settings) = generated {
            io.write_bytes(b" ")?;
            io.write_bytes(settings.as_bytes())?;
        }

        io.write_bytes(b"\n")?;
        io.write_bytes(&escape_cue_text(packet.data.data()))?;
        io.write_bytes(b"\n")
    }

    fn write_trailer(&mut self, _io: &mut BufferedIo) -> Result<()> {
        Ok(())
    }

    fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            "canvas" => {
                self.canvas = parse_canvas(value).ok_or(Error::InvalidArgument)?;
                Ok(())
            }
            _ => {
                warn!(key, "unknown WebVTT muxer option");
                Ok(())
            }
        }
    }

    fn set_metadata(&mut self, key: &str, value: &str) -> Result<()> {
        if key.eq_ignore_ascii_case("webvtt_style") {
            self.add_style(value);
        }
        Ok(())
    }
}

/// `ff_webvtt_muxer` registration.
struct WebVttMuxerFactory;

impl MuxerFactory for WebVttMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "webvtt",
            long_name: "WebVTT subtitle",
            extensions: "vtt",
            mime_types: "text/vtt",
            flags: OutputFormatFlags::VARIABLE_FPS.union(OutputFormatFlags::TS_NONSTRICT),
            audio_codec: CodecId::None,
            video_codec: CodecId::None,
            subtitle_codec: CodecId::SubWebvtt,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(WebVttMuxer::new()))
    }
}

inventory::submit!(&WebVttMuxerFactory as &dyn MuxerFactory);

#[cfg(test)]
mod tests {
    use oxmpeg_core::packet::PacketSideData;
    use oxmpeg_core::rational::Rational;

    use crate::test_support::{mux, subtitle_packet, subtitle_stream};

    use super::*;

    fn stream() -> Stream {
        subtitle_stream(CodecId::SubWebvtt, Rational::new(1, 1000), &[])
    }

    /// A stream with a reference canvas, as a video stream would provide.
    fn canvas_stream(width: u32, height: u32) -> Stream {
        let mut stream = stream();
        stream.codec_params.width = width;
        stream.codec_params.height = height;
        stream
    }

    fn position_packet(values: [i32; 4]) -> Packet {
        let mut packet = subtitle_packet(b"pos", 0, 1000);
        let data = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        packet.side_data.push(PacketSideData {
            data_type: PacketSideDataType::SubtitlePosition,
            data,
        });
        packet
    }

    #[test]
    fn header_only() {
        let out = mux(&mut WebVttMuxer::new(), &[stream()], &[]);
        assert_eq!(out, b"WEBVTT\n");
    }

    #[test]
    fn writes_cues_with_identifier_and_settings() {
        let mut first = subtitle_packet(b"Hello", 1000, 2000);
        first.side_data.push(PacketSideData {
            data_type: PacketSideDataType::WebvttIdentifier,
            data: b"cue-1".to_vec(),
        });
        let mut second = subtitle_packet(b"World", 4500, 1750);
        second.side_data.push(PacketSideData {
            data_type: PacketSideDataType::WebvttSettings,
            data: b"align:start position:10%".to_vec(),
        });
        let out = mux(&mut WebVttMuxer::new(), &[stream()], &[first, second]);
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "WEBVTT\n\ncue-1\n00:01.000 --> 00:03.000\nHello\n\
             \n00:04.500 --> 00:06.250 align:start position:10%\nWorld\n"
        );
    }

    #[test]
    fn prints_hours_only_when_non_zero() {
        let mut out = String::new();
        write_time(&mut out, 3_600_000 + 61_500);
        assert_eq!(out, "01:01:01.500");
        out.clear();
        write_time(&mut out, 61_500);
        assert_eq!(out, "01:01.500");
        out.clear();
        write_time(&mut out, 0);
        assert_eq!(out, "00:00.000");
    }

    #[test]
    fn rescales_from_the_stream_time_base() {
        let stream = subtitle_stream(CodecId::SubWebvtt, Rational::new(1, 90_000), &[]);
        let packets = [subtitle_packet(b"x", 90_000, 45_000)];
        let out = mux(&mut WebVttMuxer::new(), &[stream], &packets);
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "WEBVTT\n\n00:01.000 --> 00:01.500\nx\n"
        );
    }

    #[test]
    fn position_side_data_becomes_cue_settings() {
        // Left edge, near the bottom: align:start anchors position at x1.
        let out = mux(
            &mut WebVttMuxer::new(),
            &[canvas_stream(1000, 1000)],
            &[position_packet([100, 600, 500, 700])],
        );
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "WEBVTT\n\n00:00.000 --> 00:01.000 align:start line:60% position:10%\npos\n"
        );
    }

    #[test]
    fn position_alignment_follows_the_rectangle_center() {
        let mux_one = |values| {
            let out = mux(
                &mut WebVttMuxer::new(),
                &[canvas_stream(1000, 1000)],
                &[position_packet(values)],
            );
            String::from_utf8(out).unwrap()
        };
        // Center at 500 -> align:center, position at the center.
        assert!(mux_one([400, 600, 600, 700]).contains("align:center line:60% position:50%"));
        // Center at 900 -> align:end, position at the right edge.
        assert!(mux_one([800, 600, 1000, 700]).contains("align:end line:60% position:100%"));
    }

    #[test]
    fn position_with_partial_rectangle() {
        // Only x1/y1 present: left edge and top line.
        let out = mux(
            &mut WebVttMuxer::new(),
            &[canvas_stream(1000, 500)],
            &[position_packet([250, 125, -1, -1])],
        );
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "WEBVTT\n\n00:00.000 --> 00:01.000 align:start line:25% position:25%\npos\n"
        );
    }

    #[test]
    fn rectangle_bottom_does_not_become_the_line_top() {
        // y2 alone would put the cue below the rectangle, so no line is set.
        let out = mux(
            &mut WebVttMuxer::new(),
            &[canvas_stream(1000, 1000)],
            &[position_packet([100, -1, 500, 700])],
        );
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "WEBVTT\n\n00:00.000 --> 00:01.000 align:start position:10%\npos\n"
        );
    }

    #[test]
    fn canvas_comes_from_the_first_sized_stream() {
        // The subtitle stream is first and has no dimensions; the canvas must
        // still come from the following stream.
        let out = mux(
            &mut WebVttMuxer::new(),
            &[stream(), canvas_stream(1000, 500)],
            &[position_packet([250, 125, -1, -1])],
        );
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "WEBVTT\n\n00:00.000 --> 00:01.000 align:start line:25% position:25%\npos\n"
        );
    }

    #[test]
    fn position_is_ignored_without_a_canvas_or_valid_data() {
        // No canvas on the stream.
        let out = mux(
            &mut WebVttMuxer::new(),
            &[stream()],
            &[position_packet([0, 0, 10, 10])],
        );
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "WEBVTT\n\n00:00.000 --> 00:01.000\npos\n"
        );

        // Truncated position side data.
        let mut packet = subtitle_packet(b"pos", 0, 1000);
        packet.side_data.push(PacketSideData {
            data_type: PacketSideDataType::SubtitlePosition,
            data: vec![0; 8],
        });
        let out = mux(
            &mut WebVttMuxer::new(),
            &[canvas_stream(1000, 1000)],
            &[packet],
        );
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "WEBVTT\n\n00:00.000 --> 00:01.000\npos\n"
        );
    }

    #[test]
    fn explicit_settings_win_over_position() {
        let mut packet = position_packet([100, 600, 500, 700]);
        packet.side_data.push(PacketSideData {
            data_type: PacketSideDataType::WebvttSettings,
            data: b"align:end".to_vec(),
        });
        let out = mux(
            &mut WebVttMuxer::new(),
            &[canvas_stream(1000, 1000)],
            &[packet],
        );
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "WEBVTT\n\n00:00.000 --> 00:01.000 align:end\npos\n"
        );
    }

    #[test]
    fn canvas_option_overrides_the_stream_size() {
        let mut muxer = WebVttMuxer::new();
        muxer.set_option("canvas", "200x100").unwrap();
        let out = mux(
            &mut muxer,
            &[canvas_stream(1000, 1000)],
            &[position_packet([50, 25, 50, 50])],
        );
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "WEBVTT\n\n00:00.000 --> 00:01.000 align:start line:25% position:25%\npos\n"
        );
        assert!(parse_canvas("nope").is_none());
        assert!(parse_canvas("0x100").is_none());
        assert!(parse_canvas("100x0").is_none());
        assert_eq!(parse_canvas("200x100"), Some((200, 100)));
    }

    #[test]
    fn percent_is_clamped_and_safe_for_a_zero_total() {
        assert_eq!(percent(-5, 10), 0);
        assert_eq!(percent(5, 10), 50);
        assert_eq!(percent(50, 10), 100);
        assert_eq!(percent(5, 0), 0);
    }

    #[test]
    fn escapes_arrow_inside_cue_text() {
        let packets = [
            subtitle_packet(b"a --> b", 0, 1000),
            subtitle_packet(b"no arrow", 1000, 1000),
        ];
        let out = mux(&mut WebVttMuxer::new(), &[stream()], &packets);
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "WEBVTT\n\n00:00.000 --> 00:01.000\na --&gt; b\n\
             \n00:01.000 --> 00:02.000\nno arrow\n"
        );
    }

    #[test]
    fn style_blocks_from_stream_and_container_metadata() {
        let mut stream = stream();
        stream.metadata.set("webvtt_style", "::cue { color: red }");
        let mut muxer = WebVttMuxer::new();
        muxer
            .set_metadata("webvtt_style", "::cue(b) { font-weight: bold }")
            .unwrap();
        let out = mux(&mut muxer, &[stream], &[subtitle_packet(b"x", 0, 1000)]);
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "WEBVTT\n\nSTYLE\n::cue(b) { font-weight: bold }\n\
             \nSTYLE\n::cue { color: red }\n\
             \n00:00.000 --> 00:01.000\nx\n"
        );
    }

    #[test]
    fn multiline_css_and_styles_on_a_later_stream() {
        let mut subtitle = stream();
        subtitle.metadata.set(
            "webvtt_style",
            "::cue {\r\n  color: red;\r\n  background: black;\r\n}\r\n\r\n\
             ::cue(b) { font-weight: bold }",
        );
        let out = mux(
            &mut WebVttMuxer::new(),
            &[canvas_stream(1000, 1000), subtitle],
            &[subtitle_packet(b"x", 0, 1000)],
        );
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "WEBVTT\n\nSTYLE\n::cue {\n  color: red;\n  background: black;\n}\n\n\
             STYLE\n::cue(b) { font-weight: bold }\n\
             \n00:00.000 --> 00:01.000\nx\n"
        );
    }

    #[test]
    fn factory_is_registered() {
        let factory = oxmpeg_format::registry::find_muxer_by_name("webvtt").expect("webvtt muxer");
        let desc = factory.descriptor();
        assert_eq!(desc.subtitle_codec, CodecId::SubWebvtt);
        assert_eq!(desc.audio_codec, CodecId::None);
        assert_eq!(desc.video_codec, CodecId::None);
        assert_eq!(
            oxmpeg_format::registry::guess_muxer_by_extension("vtt").map(|f| f.descriptor().name),
            Some("webvtt")
        );
    }
}
