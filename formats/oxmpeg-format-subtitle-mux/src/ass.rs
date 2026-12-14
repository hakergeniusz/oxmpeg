//! SSA/ASS muxer, translated from FFmpeg's `libavformat/assenc.c`.

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::packet::Packet;
use oxmpeg_core::rational::Rational;
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
use oxmpeg_format::registry::MuxerFactory;
use tracing::{debug, warn};

use crate::{CS_TIME_BASE, rescale_duration, rescale_ts};

/// One cached dialogue line, mirroring FFmpeg's `DialogueLine`.
#[derive(Debug)]
struct DialogueLine {
    readorder: i64,
    line: Vec<u8>,
}

/// SSA/ASS muxer, a port of FFmpeg's `ASSContext`.
#[derive(Debug)]
pub struct AssMuxer {
    /// Next ReadOrder the writer is waiting for.
    expected_readorder: i64,
    /// Dialogue lines ordered by ReadOrder, FFmpeg's `dialogue_cache` list.
    dialogue_cache: Vec<DialogueLine>,
    /// SSA (v4) mode, selected when the header has no `[V4+ Styles]`.
    ssa_mode: bool,
    /// Write events as they arrive instead of waiting for contiguous
    /// ReadOrders (`-ignore_readorder 1`).
    ignore_readorder: bool,
    /// Header lines after the `[Events]` Format line, written at the end.
    trailer: Vec<u8>,
    /// Time base of the incoming packets.
    time_base: Rational,
    /// Options applied through `set_option()`, for introspection.
    options: Vec<(String, String)>,
}

impl AssMuxer {
    /// Create an SSA/ASS muxer.
    pub fn new() -> Self {
        Self {
            expected_readorder: 0,
            dialogue_cache: Vec::new(),
            ssa_mode: false,
            ignore_readorder: false,
            trailer: Vec::new(),
            time_base: CS_TIME_BASE,
            options: Vec::new(),
        }
    }

    /// Insert a dialogue into the ReadOrder-ordered cache. The C code walks a
    /// linked list from `last_added_dialogue`; since the list is always
    /// sorted, that is equivalent to a stable upper-bound insertion.
    fn insert_dialogue(&mut self, dialogue: DialogueLine) {
        let pos = self
            .dialogue_cache
            .partition_point(|d| d.readorder <= dialogue.readorder);
        self.dialogue_cache.insert(pos, dialogue);
    }

    /// `purge_dialogues()`: write every dialogue whose ReadOrder is the
    /// expected one (or all of them with `force`).
    fn purge_dialogues(&mut self, io: &mut BufferedIo, force: bool) -> Result<()> {
        let mut written = 0usize;
        while let Some(dialogue) = self.dialogue_cache.first() {
            if !force && dialogue.readorder != self.expected_readorder {
                break;
            }
            if dialogue.readorder != self.expected_readorder {
                warn!(
                    expected = self.expected_readorder,
                    found = dialogue.readorder,
                    "ReadOrder gap found"
                );
                self.expected_readorder = dialogue.readorder;
            }
            io.write_bytes(b"Dialogue: ")?;
            io.write_bytes(&dialogue.line)?;
            io.write_bytes(b"\n")?;
            self.dialogue_cache.remove(0);
            self.expected_readorder += 1;
            written += 1;
        }
        if written > 1 {
            debug!(
                written,
                cached = self.dialogue_cache.len(),
                waiting_for = self.expected_readorder,
                "wrote ASS lines"
            );
        }
        Ok(())
    }
}

impl Default for AssMuxer {
    fn default() -> Self {
        Self::new()
    }
}

/// C `strstr()` over bytes.
fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// C `strtol(p, &end, 10)`: the parsed value plus how many bytes were
/// consumed (0 when no digits follow the optional whitespace and sign).
fn parse_long(bytes: &[u8]) -> (i64, usize) {
    let mut i = 0;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c) {
        i += 1;
    }
    let mut negative = false;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        negative = bytes[i] == b'-';
        i += 1;
    }
    let digits_start = i;
    let mut value: i64 = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        value = value
            .saturating_mul(10)
            .saturating_add(i64::from(bytes[i] - b'0'));
        i += 1;
    }
    if i == digits_start {
        (0, 0)
    } else {
        (if negative { -value } else { value }, i)
    }
}

/// `ffio_write_lines()`: write each line terminated by `\n`, dropping any
/// `\r` and the `\n` of a CRLF pair.
fn write_lines(io: &mut BufferedIo, buf: &[u8]) -> Result<()> {
    let mut rest = buf;
    while !rest.is_empty() {
        let mut len = 0;
        let mut last = 0u8;
        while len < rest.len() {
            last = rest[len];
            if last == b'\r' || last == b'\n' {
                break;
            }
            len += 1;
        }
        io.write_bytes(&rest[..len])?;
        io.write_bytes(b"\n")?;
        rest = &rest[(len + 1).min(rest.len())..];
        if !rest.is_empty() && last == b'\r' && rest[0] == b'\n' {
            rest = &rest[1..];
        }
    }
    Ok(())
}

/// Parse an AVOption boolean the way `av_opt_set_bool()` does.
fn parse_bool(value: &str) -> Option<bool> {
    match value {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

impl Muxer for AssMuxer {
    fn write_header(&mut self, io: &mut BufferedIo, streams: &[Stream]) -> Result<()> {
        let stream = streams.first().ok_or(Error::StreamNotFound)?;
        // avpriv_set_pts_info(s->streams[0], 64, 1, 100)
        self.time_base = stream.time_base;

        let extradata = &stream.codec_params.extradata;
        if !extradata.is_empty() {
            let mut header_size = extradata.len();
            if let Some(events) = find_subslice(extradata, b"\n[Events]")
                && let Some(format) = find_subslice(&extradata[events..], b"Format:")
            {
                let format = events + format;
                if let Some(newline) = extradata[format..].iter().position(|&b| b == b'\n') {
                    let trailer = format + newline + 1;
                    header_size = trailer;
                    self.trailer = extradata[trailer..].to_vec();
                }
            }

            write_lines(io, &extradata[..header_size])?;

            self.ssa_mode = find_subslice(extradata, b"\n[V4+ Styles]").is_none();
            if find_subslice(extradata, b"\n[Events]").is_none() {
                let format = if self.ssa_mode { "Marked" } else { "Layer" };
                let line = format!(
                    "[Events]\nFormat: {format}, Start, End, Style, Name, MarginL, \
                     MarginR, MarginV, Effect, Text\n"
                );
                io.write_bytes(line.as_bytes())?;
            }
        }
        Ok(())
    }

    fn write_packet(&mut self, io: &mut BufferedIo, packet: &Packet) -> Result<()> {
        let raw = packet.data.data();
        // av_strndup(): the C code works on a NUL-terminated copy.
        let text = match raw.iter().position(|&b| b == 0) {
            Some(nul) => &raw[..nul],
            None => raw,
        };

        let start = rescale_ts(packet.pts, self.time_base, CS_TIME_BASE);
        let duration = rescale_duration(packet.duration, self.time_base, CS_TIME_BASE);
        let end = start.wrapping_add(duration);

        let (readorder, mut pos) = parse_long(text);
        if readorder < self.expected_readorder {
            warn!(
                readorder,
                expected = self.expected_readorder,
                "Unexpected ReadOrder"
            );
        }
        if pos < text.len() && text[pos] == b',' {
            pos += 1;
        }
        if self.ssa_mode && text[pos..].starts_with(b"Marked=") {
            pos += 7;
        }
        let (layer, used) = parse_long(&text[pos..]);
        pos += used;
        if pos < text.len() && text[pos] == b',' {
            pos += 1;
        }

        let mut hh1 = start / 360_000;
        let mut mm1 = (start / 6_000) % 60;
        let mut ss1 = (start / 100) % 60;
        let mut ms1 = start % 100;
        let mut hh2 = end / 360_000;
        let mut mm2 = (end / 6_000) % 60;
        let mut ss2 = (end / 100) % 60;
        let mut ms2 = end % 100;
        if hh1 > 9 {
            hh1 = 9;
            mm1 = 59;
            ss1 = 59;
            ms1 = 99;
        }
        if hh2 > 9 {
            hh2 = 9;
            mm2 = 59;
            ss2 = 59;
            ms2 = 99;
        }

        let payload = &text[pos..];
        let text_len = payload.len()
            - payload
                .iter()
                .rev()
                .take_while(|&&b| b == b'\r' || b == b'\n')
                .count();

        let mut line = Vec::new();
        if self.ssa_mode {
            line.extend_from_slice(b"Marked=");
        }
        line.extend_from_slice(layer.to_string().as_bytes());
        line.extend_from_slice(
            format!(",{hh1}:{mm1:02}:{ss1:02}.{ms1:02},{hh2}:{mm2:02}:{ss2:02}.{ms2:02},")
                .as_bytes(),
        );
        line.extend_from_slice(&payload[..text_len]);

        self.insert_dialogue(DialogueLine { readorder, line });
        self.purge_dialogues(io, self.ignore_readorder)
    }

    fn write_trailer(&mut self, io: &mut BufferedIo) -> Result<()> {
        self.purge_dialogues(io, true)?;
        if !self.trailer.is_empty() {
            write_lines(io, &self.trailer)?;
        }
        Ok(())
    }

    fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            "ignore_readorder" => {
                self.ignore_readorder = parse_bool(value).ok_or(Error::InvalidArgument)?;
                self.options.retain(|(k, _)| k != key);
                self.options.push((key.to_string(), value.to_string()));
                Ok(())
            }
            _ => {
                warn!(key, "unknown ASS muxer option");
                Ok(())
            }
        }
    }

    fn options(&self) -> &[(String, String)] {
        &self.options
    }
}

/// `ff_ass_muxer` registration.
struct AssMuxerFactory;

impl MuxerFactory for AssMuxerFactory {
    fn descriptor(&self) -> &OutputFormatDescriptor {
        static DESC: OutputFormatDescriptor = OutputFormatDescriptor {
            name: "ass",
            long_name: "SSA (SubStation Alpha) subtitle",
            extensions: "ass,ssa",
            mime_types: "text/x-ass",
            flags: OutputFormatFlags::GLOBALHEADER
                .union(OutputFormatFlags::NOTIMESTAMPS)
                .union(OutputFormatFlags::TS_NONSTRICT),
            audio_codec: CodecId::None,
            video_codec: CodecId::None,
            subtitle_codec: CodecId::SubSsa,
        };
        &DESC
    }

    fn create(&self) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(AssMuxer::new()))
    }
}

inventory::submit!(&AssMuxerFactory as &dyn MuxerFactory);

#[cfg(test)]
mod tests {
    use oxmpeg_core::rational::Rational;

    use crate::test_support::{mux, subtitle_packet, subtitle_stream};

    use super::*;

    const HEADER: &[u8] = b"[Script Info]\nTitle: Test\nScriptType: v4.00+\n\n\
[V4+ Styles]\nFormat: Name, Fontname\nStyle: Default,Arial\n\n\
[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n";

    fn stream(extradata: &[u8], time_base: Rational) -> Stream {
        subtitle_stream(CodecId::SubSsa, time_base, extradata)
    }

    fn cs() -> Rational {
        Rational::new(1, 100)
    }

    #[test]
    fn writes_header_and_dialogue() {
        let packets = [subtitle_packet(b"0,0,Default,,0,0,0,,Hello", 100, 200)];
        let out = mux(&mut AssMuxer::new(), &[stream(HEADER, cs())], &packets);
        let mut expected = HEADER.to_vec();
        expected.extend_from_slice(b"Dialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,Hello\n");
        assert_eq!(out, expected);
    }

    #[test]
    fn rescales_milliseconds_to_centiseconds() {
        let packets = [subtitle_packet(b"0,0,Default,,0,0,0,,x", 1500, 2500)];
        let out = mux(
            &mut AssMuxer::new(),
            &[stream(b"", Rational::new(1, 1000))],
            &packets,
        );
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "Dialogue: 0,0:00:01.50,0:00:04.00,Default,,0,0,0,,x\n"
        );
    }

    #[test]
    fn orders_dialogues_by_readorder() {
        let packets = [
            subtitle_packet(b"2,0,Default,,0,0,0,,third", 200, 100),
            subtitle_packet(b"0,0,Default,,0,0,0,,first", 0, 100),
            subtitle_packet(b"1,0,Default,,0,0,0,,second", 100, 100),
        ];
        let out = mux(&mut AssMuxer::new(), &[stream(HEADER, cs())], &packets);
        let text = String::from_utf8(out).unwrap();
        let first = text.find("first").unwrap();
        let second = text.find("second").unwrap();
        let third = text.find("third").unwrap();
        assert!(first < second && second < third, "{text}");
    }

    #[test]
    fn flushes_a_readorder_gap_in_the_trailer() {
        let packets = [subtitle_packet(b"5,0,Default,,0,0,0,,late", 0, 100)];
        let out = mux(&mut AssMuxer::new(), &[stream(HEADER, cs())], &packets);
        let text = String::from_utf8(out).unwrap();
        assert!(text.ends_with("Dialogue: 0,0:00:00.00,0:00:01.00,Default,,0,0,0,,late\n"));
    }

    #[test]
    fn ignore_readorder_writes_immediately() {
        let mut muxer = AssMuxer::new();
        muxer.set_option("ignore_readorder", "1").unwrap();
        let packets = [
            subtitle_packet(b"1,0,Default,,0,0,0,,one", 0, 100),
            subtitle_packet(b"0,0,Default,,0,0,0,,zero", 100, 100),
        ];
        let out = mux(&mut muxer, &[stream(HEADER, cs())], &packets);
        let text = String::from_utf8(out).unwrap();
        assert!(
            text.find("one").unwrap() < text.find("zero").unwrap(),
            "{text}"
        );
    }

    #[test]
    fn ssa_mode_prefixes_marked() {
        let header = b"[Script Info]\nScriptType: v4.00\n\n[Events]\nFormat: Marked, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n";
        let packets = [subtitle_packet(b"0,Marked=0,Default,,0,0,0,,x", 0, 100)];
        let out = mux(&mut AssMuxer::new(), &[stream(header, cs())], &packets);
        let text = String::from_utf8(out).unwrap();
        assert!(
            text.ends_with("Dialogue: Marked=0,0:00:00.00,0:00:01.00,Default,,0,0,0,,x\n"),
            "{text}"
        );
    }

    #[test]
    fn adds_default_events_header_when_missing() {
        let packets = [subtitle_packet(b"0,0,Default,,0,0,0,,x", 0, 100)];
        let out = mux(
            &mut AssMuxer::new(),
            &[stream(b"[Script Info]\n", cs())],
            &packets,
        );
        let text = String::from_utf8(out).unwrap();
        assert!(
            text.starts_with(
                "[Script Info]\n[Events]\nFormat: Marked, Start, End, Style, Name, \
                 MarginL, MarginR, MarginV, Effect, Text\n"
            ),
            "{text}"
        );
    }

    #[test]
    fn writes_trailer_lines_after_dialogues() {
        let header = b"[Script Info]\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\nComment: after\n";
        let packets = [subtitle_packet(b"0,0,Default,,0,0,0,,x", 0, 100)];
        let out = mux(&mut AssMuxer::new(), &[stream(header, cs())], &packets);
        let text = String::from_utf8(out).unwrap();
        assert!(
            text.ends_with(
                "Dialogue: Marked=0,0:00:00.00,0:00:01.00,Default,,0,0,0,,x\nComment: after\n"
            ),
            "{text}"
        );
    }

    #[test]
    fn clamps_hours_above_nine() {
        // 10 hours in centiseconds.
        let packets = [subtitle_packet(b"0,0,Default,,0,0,0,,x", 3_600_000, 100)];
        let out = mux(&mut AssMuxer::new(), &[stream(b"", cs())], &packets);
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "Dialogue: 0,9:59:59.99,9:59:59.99,Default,,0,0,0,,x\n"
        );
    }

    #[test]
    fn no_header_without_extradata() {
        let packets = [subtitle_packet(b"0,0,Default,,0,0,0,,x", 0, 100)];
        let out = mux(&mut AssMuxer::new(), &[stream(b"", cs())], &packets);
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "Dialogue: 0,0:00:00.00,0:00:01.00,Default,,0,0,0,,x\n"
        );
    }

    #[test]
    fn write_lines_normalizes_line_endings() {
        let (memory, shared) = crate::test_support::MemoryIo::new();
        let mut io = BufferedIo::new(Box::new(memory));
        write_lines(&mut io, b"a\r\nb\rc\n").unwrap();
        io.flush().unwrap();
        assert_eq!(&*shared.lock().unwrap(), b"a\nb\nc\n");
    }

    #[test]
    fn parse_long_matches_strtol() {
        assert_eq!(parse_long(b"42,rest"), (42, 2));
        assert_eq!(parse_long(b"  -7x"), (-7, 4));
        assert_eq!(parse_long(b"abc"), (0, 0));
        assert_eq!(parse_long(b"+"), (0, 0));
    }

    #[test]
    fn factory_is_registered() {
        let factory = oxmpeg_format::registry::find_muxer_by_name("ass").expect("ass muxer");
        let desc = factory.descriptor();
        assert_eq!(desc.subtitle_codec, CodecId::SubSsa);
        assert_eq!(desc.audio_codec, CodecId::None);
        assert_eq!(desc.video_codec, CodecId::None);
        assert_eq!(
            oxmpeg_format::registry::guess_muxer_by_extension("ssa").map(|f| f.descriptor().name),
            Some("ass")
        );
    }
}
