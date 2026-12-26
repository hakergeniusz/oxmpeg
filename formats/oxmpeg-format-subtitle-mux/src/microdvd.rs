//! MicroDVD (`.sub`) muxer.
//!
//! FFmpeg has no MicroDVD encoder (`microdvddec.c` is decode-only), so this
//! writer is the inverse of the MicroDVD decoder/demuxer pair:
//! `{start_frame}{end_frame}text` lines, where the frame numbers follow from
//! the stream frame rate, line breaks become `|`, and italic cues get a
//! `{y:i}` style prefix.
//!
//! The frame rate is the stream's own when its time base is a frame time base
//! (`1/fps`, as the MicroDVD demuxer produces), overridden by the `subfps`
//! option (`-subfps`), and falling back to FFmpeg's 23.976 (2997/125) default.
//! The first line of the output repeats the rate as a `{1}{1}<fps>` header so
//! the file demuxes back at the same rate.

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::rational::{Rational, reduce, rescale_q};
use oxmpeg_core::timestamp::NOPTS_VALUE;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;
use tracing::warn;

/// FFmpeg's default frame rate for MicroDVD, 23.976 (`{2997, 125}`), the same
/// default the demuxer uses.
pub const DEFAULT_FRAME_RATE: Rational = Rational::new(2997, 125);

/// MicroDVD muxer: writes text cues as frame-numbered events.
#[derive(Debug)]
pub struct MicroDvdMuxer {
    /// Time base of the incoming packets.
    time_base: Rational,
    /// Frame rate from the `subfps` option; overrides the stream frame rate.
    subfps: Option<Rational>,
    /// Frame rate used to convert timestamps to frame numbers.
    frame_rate: Rational,
    /// Options applied through `set_option()`, for introspection.
    options: Vec<(String, String)>,
}

impl MicroDvdMuxer {
    /// Create a MicroDVD muxer.
    pub fn new() -> Self {
        Self {
            time_base: DEFAULT_FRAME_RATE.invert(),
            subfps: None,
            frame_rate: DEFAULT_FRAME_RATE,
            options: Vec::new(),
        }
    }
}

impl Default for MicroDvdMuxer {
    fn default() -> Self {
        Self::new()
    }
}

/// `av_d2q()`: the best rational approximation of `value` with a denominator
/// of at most `max`.
fn double_to_rational(value: f64, max: i64) -> Rational {
    if !value.is_finite() || value.abs() > i32::MAX as f64 + 3.0 {
        return Rational::new(if value < 0.0 { -1 } else { 1 }, 0);
    }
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

/// A plausible frame rate derived from a stream time base, if any.
///
/// Frame-based subtitle streams (the MicroDVD demuxer) carry `1/fps`; the
/// microsecond time base of a decoded subtitle pipeline is not a frame rate
/// and is rejected, leaving the `subfps` option or the default in charge.
fn frame_rate_from_time_base(time_base: Rational) -> Option<Rational> {
    if time_base.num <= 0 || time_base.den <= 0 {
        return None;
    }
    let fps = time_base.invert();
    let value = fps.to_f64();
    (value > 3.0 && value < 1000.0).then_some(fps)
}

/// Update the italic state for one ASS override block (`{\i1}`, `{\i0}`,
/// `{\i}`); blocks without an italic tag leave it unchanged.
fn italic_in_ass_block(block: &str, italic: &mut bool) {
    for (pos, _) in block.match_indices("\\i") {
        let after = &block[pos + 2..];
        match after.chars().next() {
            Some('0') => *italic = false,
            // `\iclip` and friends are different tags, not italic toggles.
            Some(c) if c.is_ascii_alphabetic() => {}
            _ => *italic = true,
        }
    }
}

/// Convert cue text to MicroDVD: strip ASS override blocks and HTML italic
/// tags, turn line breaks into `|`, and report whether the cue carried italic
/// styling at any point.
fn convert_text(text: &str) -> (String, bool) {
    let mut out = String::with_capacity(text.len());
    let mut italic = false;
    let mut seen_italic = false;
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        if c == '{'
            && let Some(end) = rest.find('}')
        {
            let block = &rest[1..end];
            if block.starts_with('\\') {
                italic_in_ass_block(block, &mut italic);
                seen_italic |= italic;
                rest = &rest[end + 1..];
                continue;
            }
        }
        if c == '<'
            && let Some(end) = rest.find('>')
        {
            let tag = rest[1..end].trim().to_ascii_lowercase();
            match tag.as_str() {
                "i" => {
                    italic = true;
                    seen_italic = true;
                    rest = &rest[end + 1..];
                    continue;
                }
                "/i" => {
                    italic = false;
                    rest = &rest[end + 1..];
                    continue;
                }
                _ => {}
            }
        }
        match c {
            '\r' => {
                out.push('|');
                rest = &rest[1..];
                if let Some(stripped) = rest.strip_prefix('\n') {
                    rest = stripped;
                }
                continue;
            }
            '\n' => out.push('|'),
            _ => out.push(c),
        }
        rest = &rest[c.len_utf8()..];
    }
    if seen_italic {
        out.insert_str(0, "{y:i}");
    }
    (out, seen_italic)
}

impl Muxer for MicroDvdMuxer {
    fn write_header(&mut self, io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        let stream = streams.first().ok_or(Error::StreamNotFound)?;
        let codec_id = stream.codec_params.codec_id;
        if stream.codec_params.media_type != MediaType::Subtitle
            || !matches!(
                codec_id,
                CodecId::SubText | CodecId::SubSrt | CodecId::SubWebvtt | CodecId::SubSsa
            )
        {
            warn!(codec = codec_id.name(), "Unsupported subtitles codec");
            return Err(Error::InvalidArgument);
        }
        self.time_base = stream.time_base;
        self.frame_rate = self
            .subfps
            .or_else(|| frame_rate_from_time_base(stream.time_base))
            .unwrap_or(DEFAULT_FRAME_RATE);

        // Self-describing frame rate header, read back by the demuxer's
        // `{1}{1}<fps>` detection (it only accepts 3 < fps < 100).
        let fps = self.frame_rate.to_f64();
        if fps > 3.0 && fps < 100.0 {
            io.write_bytes(format!("{{1}}{{1}}{fps:.3}\n").as_bytes())?;
        }
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        if packet.pts == NOPTS_VALUE {
            warn!("Insufficient timestamps in MicroDVD event");
            return Ok(());
        }
        let frame_time_base = self.frame_rate.invert();
        let start = rescale_q(packet.pts, self.time_base, frame_time_base);

        let mut line = format!("{{{start}}}");
        if packet.duration < 0 {
            // Unknown end: `{start}{}text`, filled in by the demuxer from the
            // next event when possible.
            line.push_str("{}");
        } else {
            let end = rescale_q(
                packet.pts.wrapping_add(packet.duration),
                self.time_base,
                frame_time_base,
            )
            .max(start);
            line.push_str(&format!("{{{end}}}"));
        }

        let text = String::from_utf8_lossy(packet.data.data());
        let (text, _italic) = convert_text(&text);
        line.push_str(&text);
        line.push('\n');
        io.write_bytes(line.as_bytes())
    }

    fn write_trailer(&mut self, _io: &mut BufferedIo) -> Result<()> {
        Ok(())
    }

    fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            "subfps" => {
                self.subfps = Some(parse_frame_rate(value).ok_or_else(|| {
                    Error::InvalidArgument
                        .with_context(format!("invalid MicroDVD frame rate '{value}'"))
                })?);
                self.options.retain(|(k, _)| k != key);
                self.options.push((key.to_string(), value.to_string()));
                Ok(())
            }
            _ => {
                warn!(key, "unknown MicroDVD muxer option");
                Ok(())
            }
        }
    }

    fn options(&self) -> &[(String, String)] {
        &self.options
    }
}

/// `ff_microdvd_muxer` registration.
struct MicroDvdMuxerFactory;

impl MuxerFactory for MicroDvdMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "microdvd",
            long_name: "MicroDVD subtitle",
            extensions: "sub",
            mime_types: "",
            flags: OutputFormatFlags::VARIABLE_FPS.union(OutputFormatFlags::TS_NONSTRICT),
            audio_codec: CodecId::None,
            video_codec: CodecId::None,
            // The MicroDVD demuxer hands its events out as SubRip text, and
            // that is the text codec the CLI can encode here.
            subtitle_codec: CodecId::SubSrt,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(MicroDvdMuxer::new()))
    }
}

inventory::submit!(&MicroDvdMuxerFactory as &dyn MuxerFactory);

#[cfg(test)]
mod tests {
    use oxmpeg_core::rational::Rational;

    use crate::test_support::{mux, subtitle_packet, subtitle_stream};

    use super::*;

    fn stream(time_base: Rational) -> Stream {
        subtitle_stream(CodecId::SubSrt, time_base, &[])
    }

    #[test]
    fn writes_frame_numbered_events() {
        let packets = [
            subtitle_packet(b"Hello", 25, 25),
            subtitle_packet(b"World,\nline two", 75, 50),
        ];
        let out = mux(
            &mut MicroDvdMuxer::new(),
            &[stream(Rational::new(1, 25))],
            &packets,
        );
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "{1}{1}25.000\n{25}{50}Hello\n{75}{125}World,|line two\n"
        );
    }

    #[test]
    fn subfps_option_overrides_the_stream_frame_rate() {
        let mut muxer = MicroDvdMuxer::new();
        muxer.set_option("subfps", "30000/1001").unwrap();
        assert_eq!(
            muxer.options(),
            [("subfps".to_string(), "30000/1001".to_string())]
        );
        let packets = [subtitle_packet(b"x", 1000, 1000)];
        let out = mux(&mut muxer, &[stream(Rational::new(1, 1000))], &packets);
        // 1 s at 29.97 fps is frame 30.
        assert_eq!(String::from_utf8(out).unwrap(), "{1}{1}29.970\n{30}{60}x\n");
    }

    #[test]
    fn default_frame_rate_when_the_time_base_is_not_a_frame_rate() {
        // The microsecond time base of a decoded subtitle pipeline is not a
        // frame rate, so the 23.976 default applies.
        let packets = [subtitle_packet(b"x", 1_000_000, 1_000_000)];
        let out = mux(
            &mut MicroDvdMuxer::new(),
            &[stream(Rational::new(1, 1_000_000))],
            &packets,
        );
        assert_eq!(String::from_utf8(out).unwrap(), "{1}{1}23.976\n{24}{48}x\n");
    }

    #[test]
    fn negative_duration_writes_an_empty_end_frame() {
        let packets = [subtitle_packet(b"open", 50, -1)];
        let out = mux(
            &mut MicroDvdMuxer::new(),
            &[stream(Rational::new(1, 25))],
            &packets,
        );
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "{1}{1}25.000\n{50}{}open\n"
        );
    }

    #[test]
    fn skips_events_without_a_timestamp() {
        let packets = [
            subtitle_packet(b"lost", NOPTS_VALUE, 25),
            subtitle_packet(b"kept", 25, 25),
        ];
        let out = mux(
            &mut MicroDvdMuxer::new(),
            &[stream(Rational::new(1, 25))],
            &packets,
        );
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "{1}{1}25.000\n{25}{50}kept\n"
        );
    }

    #[test]
    fn converts_italics_and_line_breaks() {
        assert_eq!(convert_text("plain"), ("plain".to_string(), false));
        assert_eq!(convert_text("a\nb\r\nc"), ("a|b|c".to_string(), false));
        assert_eq!(
            convert_text("{\\i1}styled{\\i0}"),
            ("{y:i}styled".to_string(), true)
        );
        assert_eq!(convert_text("<i>html</i>"), ("{y:i}html".to_string(), true));
        assert_eq!(
            convert_text("{\\i1}a\\Nb"),
            ("{y:i}a\\Nb".to_string(), true)
        );
        // `\iclip` is not an italic toggle and stays stripped with the block.
        assert_eq!(convert_text("{\\iclip(1,2)}x"), ("x".to_string(), false));
        // Unknown brace groups are literal text.
        assert_eq!(convert_text("{unknown}"), ("{unknown}".to_string(), false));
    }

    #[test]
    fn rejects_non_subtitle_codec() {
        use crate::test_support::MemoryIo;

        let (memory, _) = MemoryIo::new();
        let mut io = BufferedIo::new(Box::new(memory));
        let stream = subtitle_stream(CodecId::H264, Rational::new(1, 25), &[]);
        assert!(
            MicroDvdMuxer::new()
                .write_header(&mut io, &[stream])
                .is_err()
        );
    }

    #[test]
    fn factory_is_registered() {
        let factory =
            oxmpeg_format::registry::find_muxer_by_name("microdvd").expect("microdvd muxer");
        let desc = factory.descriptor();
        assert_eq!(desc.subtitle_codec, CodecId::SubSrt);
        assert_eq!(desc.audio_codec, CodecId::None);
        assert_eq!(desc.video_codec, CodecId::None);
        assert_eq!(
            oxmpeg_format::registry::guess_muxer_by_extension("sub").map(|f| f.descriptor().name),
            Some("microdvd")
        );
    }
}
