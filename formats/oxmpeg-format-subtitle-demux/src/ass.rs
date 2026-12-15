//! SSA/ASS demuxer, translated from FFmpeg's `libavformat/assdec.c`.

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Result;
use oxmpeg_core::packet::Packet;
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, PROBE_SCORE_MAX, ProbeData,
    SeekFlags,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;
use tracing::trace;

use crate::{
    CS_TIME_BASE, Scanner, SubtitleQueue, atoi, decode_text_bytes, demuxer_header, read_all_text,
    subtitle_packet, subtitle_stream,
};

/// Parse an ASS timestamp `h:mm:ss.cc` with the `sscanf` pattern
/// `%d:%d:%d%*c%d` from `read_dialogue` (the separator before the
/// centiseconds is any single byte). Returns centiseconds.
fn parse_ass_ts(s: &mut Scanner<'_>) -> Option<i64> {
    let hh = s.int()?;
    if !s.chr(b':') {
        return None;
    }
    let mm = s.int()?;
    if !s.chr(b':') {
        return None;
    }
    let ss = s.int()?;
    // %*c: exactly one separator byte (usually '.').
    if s.pos >= s.bytes.len() {
        return None;
    }
    s.pos += 1;
    let cs = s.int()?;
    Some((hh * 3600 + mm * 60 + ss) * 100 + cs)
}

/// `read_dialogue()`: parse one `Dialogue:` line. On success returns
/// `(start_cs, duration_cs, layer, pos)` where `pos` is the byte
/// offset just past the comma following the end timestamp (the C
/// `%n` count), so the caller can take the style/text remainder from
/// there. Events with `duration <= 0` fail like the C code: they are
/// treated as header lines, not packets.
fn read_dialogue(line: &[u8]) -> Option<(i64, i64, i64, usize)> {
    // sscanf literal "Dialogue:" then a whitespace directive, then
    // %*[^,] for the layer field.
    let after = line.strip_prefix(b"Dialogue:")?;
    let mut s = Scanner::new(after);
    s.skip_ws();
    // Layer field: at least one non-comma byte (a scanset conversion
    // that matches nothing fails the whole sscanf).
    let field_start = s.pos;
    while s.pos < s.bytes.len() && s.bytes[s.pos] != b',' {
        s.pos += 1;
    }
    if s.pos == field_start || !s.chr(b',') {
        return None;
    }
    // C takes the layer from a fixed offset: `atoi(p + 10)`, ten bytes
    // into "Dialogue: " (9 chars plus one). It is only a coincidence when
    // that lines up with the scanset field, and old SSA files with
    // "Marked=1" yield 0 there. Reproduce the offset, not the field.
    let layer = if line.len() > 10 {
        atoi(&line[10..])
    } else {
        0
    };
    let start = parse_ass_ts(&mut s)?;
    if !s.chr(b',') {
        return None;
    }
    let end = parse_ass_ts(&mut s)?;
    if !s.chr(b',') {
        return None;
    }
    let duration = end - start;
    if duration <= 0 {
        return None;
    }
    // Convert the offset in `after` back to an offset in `line`.
    Some((start, duration, layer, line.len() - after.len() + s.pos))
}

/// ASS demuxer state: the parsed packet queue.
#[derive(Debug, Default)]
pub struct AssDemuxer {
    queue: SubtitleQueue,
}

impl AssDemuxer {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Demuxer for AssDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        let data = read_all_text(io)?;
        let mut queue = SubtitleQueue::new();
        let mut header: Vec<u8> = Vec::new();
        let mut readorder: u32 = 0;

        // Iterate raw lines *with* terminators (get_line): dialogue
        // lines become packets, every other line is appended to the
        // header verbatim (including blank lines).
        let mut offset = 0usize;
        while offset < data.len() {
            let line_end = match data[offset..].iter().position(|b| *b == b'\n') {
                Some(i) => offset + i + 1,
                None => data.len(),
            };
            let raw = &data[offset..line_end];
            let mut text = raw;
            if text.last() == Some(&b'\n') {
                text = &text[..text.len() - 1];
            }
            if text.last() == Some(&b'\r') {
                text = &text[..text.len() - 1];
            }

            match read_dialogue(text) {
                Some((start, duration, layer, pos)) => {
                    let mut payload = format!("{readorder},{layer},").into_bytes();
                    payload.extend_from_slice(&text[pos..]);
                    readorder += 1;
                    queue.push(subtitle_packet(&payload, start, duration, offset as i64));
                }
                None => header.extend_from_slice(raw),
            }
            offset = line_end;
        }

        // ass_read_header sets keep_duplicates = 1.
        queue.finalize(true);
        trace!(packets = queue.packets().len(), "ASS header parsed");
        self.queue = queue;
        let stream = subtitle_stream(CodecId::SubSsa, CS_TIME_BASE, &header);
        Ok(demuxer_header(stream, &self.queue, CS_TIME_BASE))
    }

    fn read_packet(&mut self, _io: &mut BufferedIo) -> Result<Packet> {
        self.queue.read_packet()
    }

    fn seek(
        &mut self,
        _io: &mut BufferedIo,
        _stream_index: usize,
        timestamp: i64,
        flags: SeekFlags,
    ) -> Result<()> {
        self.queue.seek(timestamp, flags)
    }
}

/// `ff_ass_demuxer` registration.
struct AssDemuxerFactory;

impl DemuxerFactory for AssDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "ass",
            long_name: "SSA (SubStation Alpha) subtitle",
            extensions: "ass,ssa",
            mime_types: "text/x-ass",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        // ass_probe(): skip leading CR/LF, then "[Script Info]".
        let decoded = decode_text_bytes(data.buf);
        let mut start = 0;
        while start < decoded.len() && (decoded[start] == b'\r' || decoded[start] == b'\n') {
            start += 1;
        }
        if decoded[start..].starts_with(b"[Script Info]") {
            PROBE_SCORE_MAX
        } else {
            0
        }
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(AssDemuxer::new()))
    }
}

inventory::submit!(&AssDemuxerFactory as &dyn DemuxerFactory);

#[cfg(test)]
mod tests {
    use oxmpeg_core::media_type::MediaType;
    use oxmpeg_format::registry::find_demuxer_by_name;

    use super::*;
    use crate::test_support::demux_all;

    const INPUT: &[u8] = b"[Script Info]\nTitle: Test\nScriptType: v4.00+\n\n[V4+ Styles]\nFormat: Name, Fontname\nStyle: Default,Arial\n\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\nDialogue: 0,0:00:01.00,0:00:03.50,Default,,0,0,0,,Hello Oxmpeg\\Nsecond line\nDialogue: 1,0:00:05.25,0:00:07.00,Default,Bob,0,0,0,,Second cue\nComment: 0,0:00:09.00,0:00:10.00,Default,,0,0,0,,hidden\n";

    #[test]
    fn parses_dialogues_and_keeps_header_as_extradata() {
        let (header, packets) = demux_all(&mut AssDemuxer::new(), INPUT);
        let stream = &header.streams[0];
        assert_eq!(stream.codec_params.codec_id, CodecId::SubSsa);
        assert_eq!(stream.codec_params.media_type, MediaType::Subtitle);
        assert_eq!(stream.time_base, CS_TIME_BASE);
        assert_eq!(stream.codec_params.time_base, CS_TIME_BASE);
        // Every non-dialogue line, in order, verbatim.
        let expected_header = b"[Script Info]\nTitle: Test\nScriptType: v4.00+\n\n[V4+ Styles]\nFormat: Name, Fontname\nStyle: Default,Arial\n\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\nComment: 0,0:00:09.00,0:00:10.00,Default,,0,0,0,,hidden\n";
        assert_eq!(stream.codec_params.extradata, expected_header);
        assert_eq!(packets.len(), 2);
        assert_eq!(packets[0].pts, 100);
        assert_eq!(packets[0].duration, 250);
        assert_eq!(
            packets[0].data.data(),
            b"0,0,Default,,0,0,0,,Hello Oxmpeg\\Nsecond line"
        );
        assert_eq!(packets[1].pts, 525);
        assert_eq!(packets[1].duration, 175);
        assert_eq!(packets[1].data.data(), b"1,1,Default,Bob,0,0,0,,Second cue");
    }

    #[test]
    fn zero_duration_dialogue_goes_to_header() {
        let input = b"[Script Info]\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\nDialogue: 0,0:00:01.00,0:00:01.00,Default,,0,0,0,,hidden\nDialogue: 0,0:00:02.00,0:00:03.00,Default,,0,0,0,,shown\n";
        let (header, packets) = demux_all(&mut AssDemuxer::new(), input);
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].data.data(), b"0,0,Default,,0,0,0,,shown");
        assert!(
            String::from_utf8_lossy(&header.streams[0].codec_params.extradata)
                .contains("Dialogue: 0,0:00:01.00,0:00:01.00")
        );
    }

    #[test]
    fn marked_ssa_layer_becomes_zero() {
        let input = b"[Script Info]\nDialogue: Marked=1,0:00:01.00,0:00:02.00,Default,,0,0,0,,hi\n";
        let (_, packets) = demux_all(&mut AssDemuxer::new(), input);
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].data.data(), b"0,0,Default,,0,0,0,,hi");
    }

    #[test]
    fn probe_matches_ffmpeg_ass_probe() {
        let factory = find_demuxer_by_name("ass").expect("ass demuxer");
        for (buf, expected) in [
            (&b"[Script Info]\nTitle: x\n"[..], PROBE_SCORE_MAX),
            (&b"\n\r[Script Info]\n"[..], PROBE_SCORE_MAX),
            (&b"[Other]\n"[..], 0),
        ] {
            let data = ProbeData {
                filename: "in.ass",
                buf,
            };
            assert_eq!(factory.probe(&data), expected, "{buf:?}");
        }
        assert_eq!(factory.descriptor().name, "ass");
    }
}
