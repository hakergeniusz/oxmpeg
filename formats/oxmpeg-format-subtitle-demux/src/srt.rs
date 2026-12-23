//! SubRip (SRT) demuxer, translated from FFmpeg's `libavformat/srtdec.c`.

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::{Packet, PacketSideData, PacketSideDataType};
use oxmpeg_core::timestamp::NOPTS_VALUE;
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, PROBE_SCORE_MAX, ProbeData,
    SeekFlags, Stream,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;

use crate::MS_TIME_BASE;
use crate::queue::{RawEvent, SubtitleQueue};
use crate::text::{
    Lines, decode_file, has_extension, parse_int, parse_ms_timestamp, read_all, skip_whitespace,
};

/// SubRip demuxer, a port of FFmpeg's `SRTContext`.
pub struct SrtDemuxer {
    queue: SubtitleQueue,
}

impl SrtDemuxer {
    pub fn new() -> Self {
        Self {
            queue: SubtitleQueue::from_events(Vec::new(), false),
        }
    }

    /// Parse a decoded SRT document into the event queue
    /// (`srt_read_header()` after `ff_text_init_avio()`).
    fn parse(&mut self, text: &str) {
        let mut events = Vec::new();
        let mut buf = String::new();
        let mut line_cache = String::new();
        let mut has_event_info = false;
        let mut ei = EventInfo::empty();

        for (pos, line) in Lines::new(text) {
            if line.is_empty() {
                continue;
            }
            match get_event_info(line) {
                None => {
                    if !has_event_info {
                        continue;
                    }
                    if !line_cache.is_empty() {
                        // A cached line followed by a new line means the
                        // cached line was actually part of the payload.
                        buf.push_str(&line_cache);
                        buf.push('\n');
                        line_cache.clear();
                    }
                    // Lines starting with a number are probably an event
                    // index, but that cannot be known yet, so cache them.
                    match parse_int(line.as_bytes(), 0) {
                        Some((value, _)) if value >= 0 => line_cache.push_str(line),
                        _ => {
                            buf.push_str(line);
                            buf.push('\n');
                        }
                    }
                }
                Some(tmp) => {
                    if has_event_info {
                        // Insert the cached line only when the payload is
                        // empty and the cached line is not a standalone
                        // number.
                        let standalone = is_standalone_number(&line_cache);
                        let append_cache = buf.is_empty() && !standalone;
                        add_event(&mut events, &mut buf, &mut line_cache, &ei, append_cache);
                    } else {
                        has_event_info = true;
                    }
                    ei = EventInfo {
                        pos: pos as i64,
                        ..tmp
                    };
                }
            }
        }

        // The last event is force-flushed: a trailing number is more likely
        // genuine payload (a copyright date) than an index of a missing event.
        if has_event_info {
            add_event(&mut events, &mut buf, &mut line_cache, &ei, true);
        }

        self.queue = SubtitleQueue::from_events(events, false);
    }
}

impl Default for SrtDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

/// `struct event_info` from srtdec.c.
struct EventInfo {
    /// -1 when the position trailer is absent.
    x1: i32,
    x2: i32,
    y1: i32,
    y2: i32,
    /// -1 when unknown.
    duration: i64,
    pts: i64,
    pos: i64,
}

impl EventInfo {
    fn empty() -> Self {
        Self {
            x1: -1,
            x2: -1,
            y1: -1,
            y2: -1,
            duration: -1,
            pts: NOPTS_VALUE,
            pos: -1,
        }
    }
}

/// `get_event_info()`: parse `HH:MM:SS,mmm --> HH:MM:SS,mmm` plus the
/// optional `X1:.. X2:.. Y1:.. Y2:..` trailer. The two timestamps are
/// required; the position fields are best-effort like `sscanf`.
fn get_event_info(line: &str) -> Option<EventInfo> {
    let bytes = line.as_bytes();
    let (start, i) = parse_ms_timestamp(bytes, 0)?;
    let i = skip_whitespace(bytes, i);
    if !bytes.get(i..).is_some_and(|rest| rest.starts_with(b"-->")) {
        return None;
    }
    let (end, i) = parse_ms_timestamp(bytes, i + 3)?;

    let mut ei = EventInfo::empty();
    ei.pts = start;
    ei.duration = end - start;
    parse_position(bytes, i, &mut ei);
    Some(ei)
}

/// The `%*[ ]X1:%d X2:%d Y1:%d Y2:%d` part of the `sscanf`: each field is
/// assigned until the first mismatch, the rest stay -1.
fn parse_position(bytes: &[u8], mut i: usize, ei: &mut EventInfo) {
    let fields: [(&[u8], usize); 4] = [(b"X1:", 0), (b"X2:", 1), (b"Y1:", 2), (b"Y2:", 3)];
    for (name, field) in fields {
        i = skip_whitespace(bytes, i);
        if !bytes.get(i..).is_some_and(|rest| rest.starts_with(name)) {
            return;
        }
        i += name.len();
        let Some((value, next)) = parse_int(bytes, i) else {
            return;
        };
        i = next;
        // C's %d overflows into an int; clamp instead of wrapping.
        let value = i32::try_from(value).unwrap_or(if value < 0 { i32::MIN } else { i32::MAX });
        match field {
            0 => ei.x1 = value,
            1 => ei.x2 = value,
            2 => ei.y1 = value,
            _ => ei.y2 = value,
        }
    }
}

/// Whether `cache` is a standalone number for strtol(): digits (with an
/// optional sign and leading whitespace) and nothing else, non-negative.
fn is_standalone_number(cache: &str) -> bool {
    let bytes = cache.as_bytes();
    match parse_int(bytes, 0) {
        Some((value, end)) => value >= 0 && end == bytes.len(),
        None => bytes.iter().all(|b| b.is_ascii_whitespace()),
    }
}

/// `add_event()`: flush the cached line into the payload when asked, trim
/// trailing line breaks, and queue the event with its position side data.
fn add_event(
    events: &mut Vec<RawEvent>,
    buf: &mut String,
    line_cache: &mut String,
    ei: &EventInfo,
    append_cache: bool,
) {
    if append_cache && !line_cache.is_empty() {
        buf.push_str(line_cache);
        buf.push('\n');
    }
    line_cache.clear();

    while buf.ends_with('\n') {
        buf.pop();
    }

    if buf.is_empty() {
        return;
    }

    let mut side_data = Vec::new();
    if ei.x1 != -1 {
        let mut data = [0u8; 16];
        data[0..4].copy_from_slice(&ei.x1.to_le_bytes());
        data[4..8].copy_from_slice(&ei.y1.to_le_bytes());
        data[8..12].copy_from_slice(&ei.x2.to_le_bytes());
        data[12..16].copy_from_slice(&ei.y2.to_le_bytes());
        side_data.push(PacketSideData {
            data_type: PacketSideDataType::SubtitlePosition,
            data: data.to_vec(),
        });
    }

    events.push(RawEvent {
        pos: ei.pos,
        pts: ei.pts,
        duration: ei.duration,
        data: buf.clone().into_bytes(),
        side_data,
    });
    buf.clear();
}

impl Demuxer for SrtDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        let text = decode_file(&read_all(io)?);
        self.parse(&text);

        let params = CodecParameters::new(CodecId::SubSrt, MediaType::Subtitle);
        let mut stream = Stream::new(0, params);
        stream.time_base = MS_TIME_BASE;

        Ok(DemuxerHeader {
            streams: vec![stream],
            metadata: Metadata::new(),
            duration: 0,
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
        _stream_index: usize,
        timestamp: i64,
        flags: SeekFlags,
    ) -> Result<()> {
        if self.queue.seek(
            timestamp,
            flags.contains(SeekFlags::BACKWARD),
            flags.contains(SeekFlags::FRAME),
        ) {
            Ok(())
        } else {
            Err(Error::InvalidArgument)
        }
    }
}

/// `srt_probe()`: the first non-empty line is a number and the second looks
/// like an SRT timestamp line.
pub(crate) fn probe_bytes(bytes: &[u8]) -> bool {
    let text = decode_file(bytes);
    let mut lines = Lines::new(&text).map(|(_, line)| line);
    let first = loop {
        match lines.next() {
            Some("") => continue,
            other => break other,
        }
    };
    let Some(first) = first else {
        return false;
    };
    match parse_int(first.as_bytes(), 0) {
        Some((value, _)) if value >= 0 => {}
        _ => return false,
    }
    let Some(second) = lines.next() else {
        return false;
    };
    looks_like_timestamp_line(second)
}

fn looks_like_timestamp_line(line: &str) -> bool {
    let bytes = line.as_bytes();
    // The first char must be a digit, or a digit after a single '-'.
    let rest = if bytes.first() == Some(&b'-') {
        &bytes[1..]
    } else {
        bytes
    };
    match rest.first() {
        Some(c) if c.is_ascii_digit() => {}
        _ => return false,
    }
    // strstr(buf, " --> ") must succeed.
    let Some(arrow) = line.find(" --> ") else {
        return false;
    };
    // sscanf("%*d:%*d:%*d%*1[,.]%*d --> %*d:%*d:%*d%*1[,.]%d") == 1.
    parse_ms_timestamp(bytes, 0).is_some()
        && parse_ms_timestamp(bytes, arrow + " --> ".len()).is_some()
}

struct SrtDemuxerFactory;

impl DemuxerFactory for SrtDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "srt",
            long_name: "SubRip subtitle",
            extensions: "srt",
            mime_types: "application/x-subrip",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        if probe_bytes(data.buf) {
            PROBE_SCORE_MAX
        } else if has_extension(data.filename, &[".srt"]) {
            // FFmpeg's generic probe gives a matching extension score 1.
            1
        } else {
            0
        }
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(SrtDemuxer::new()))
    }
}

inventory::submit!(&SrtDemuxerFactory as &dyn DemuxerFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_format::io::IoContext;
    use std::io::SeekFrom;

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
        fn write(&mut self, buf: &[u8]) -> Result<usize> {
            self.data.extend_from_slice(buf);
            Ok(buf.len())
        }
        fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
            self.pos = match pos {
                SeekFrom::Start(p) => p as usize,
                SeekFrom::Current(_) | SeekFrom::End(_) => return Err(Error::InvalidData),
            };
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

    fn demux(data: &[u8]) -> (Vec<Stream>, Vec<Packet>) {
        let mut io = BufferedIo::new(Box::new(MemIo {
            data: data.to_vec(),
            pos: 0,
        }));
        let mut dmx = SrtDemuxer::new();
        let header = dmx.read_header(&mut io).unwrap();
        let mut packets = Vec::new();
        loop {
            match dmx.read_packet(&mut io) {
                Ok(p) => packets.push(p),
                Err(Error::Eof) => break,
                Err(e) => panic!("read_packet: {e}"),
            }
        }
        (header.streams, packets)
    }

    #[test]
    fn stream_is_subrip_in_milliseconds() {
        let (streams, _) = demux(b"1\n00:00:01,000 --> 00:00:02,000\nx\n");
        assert_eq!(streams.len(), 1);
        assert_eq!(streams[0].codec_params.codec_id, CodecId::SubSrt);
        assert_eq!(streams[0].codec_params.media_type, MediaType::Subtitle);
        assert_eq!(streams[0].time_base, MS_TIME_BASE);
    }

    #[test]
    fn events_carry_pts_duration_and_multiline_payload() {
        let data = b"\n\n1\n00:00:01,000 --> 00:00:03,000\nHello\nWorld\n\n\
                     2\n00:00:04,500 --> 00:00:06,000\nSecond\n";
        let (_, packets) = demux(data);
        assert_eq!(packets.len(), 2);
        assert_eq!(packets[0].pts, 1000);
        assert_eq!(packets[0].duration, 2000);
        assert_eq!(packets[0].data.data(), b"Hello\nWorld");
        assert_eq!(packets[1].pts, 4500);
        assert_eq!(packets[1].duration, 1500);
        assert_eq!(packets[1].data.data(), b"Second");
        // The position is the timestamp line's byte offset.
        assert_eq!(packets[0].pos, 4);
    }

    #[test]
    fn event_index_is_not_payload_but_a_leading_number_is_cached() {
        let data = b"1\n00:00:01,000 --> 00:00:02,000\n7\npayload\n";
        let (_, packets) = demux(data);
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].data.data(), b"7\npayload");
    }

    #[test]
    fn position_trailer_becomes_side_data() {
        let data = b"1\n00:00:01,000 --> 00:00:02,000  X1:001 X2:002 Y1:003 Y2:004\nx\n";
        let (_, packets) = demux(data);
        assert_eq!(packets.len(), 1);
        let side = &packets[0].side_data[0];
        assert_eq!(side.data_type, PacketSideDataType::SubtitlePosition);
        let values: Vec<i32> = side
            .data
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(values, vec![1, 3, 2, 4]);
    }

    #[test]
    fn zero_length_cue_keeps_its_duration() {
        // The SRT header reader always computes duration = end - start, so a
        // cue with identical timestamps stays at 0 instead of being filled.
        let data = b"1\n00:00:01,000 --> 00:00:01,000\nA\n\n\
                     2\n00:00:05,000 --> 00:00:06,000\nB\n";
        let (_, packets) = demux(data);
        assert_eq!(packets[0].duration, 0);
    }

    #[test]
    fn probe_requires_index_and_timestamp_lines() {
        assert!(probe_bytes(b"1\n00:00:01,000 --> 00:00:02,000\nx\n"));
        assert!(probe_bytes(b"\n\n42\n-00:00:01.000 --> 00:00:02.000\nx\n"));
        assert!(!probe_bytes(b"00:00:01,000 --> 00:00:02,000\nx\n"));
        assert!(!probe_bytes(b"1\nnot a timestamp\n"));
    }

    #[test]
    fn factory_registers_the_srt_demuxer() {
        let factory =
            oxmpeg_format::registry::find_demuxer_by_name("srt").expect("srt demuxer registered");
        assert_eq!(factory.descriptor().extensions, "srt");
        let probe = ProbeData {
            filename: "x.srt",
            buf: b"1\n00:00:01,000 --> 00:00:02,000\nx\n",
        };
        assert_eq!(factory.probe(&probe), PROBE_SCORE_MAX);
        let extension_only = ProbeData {
            filename: "x.srt",
            buf: b"garbage",
        };
        assert_eq!(factory.probe(&extension_only), 1);
    }

    fn srt_document(payload: &[u8]) -> Vec<u8> {
        let mut doc = b"1\n00:00:01,000 --> 00:00:02,000\n".to_vec();
        doc.extend_from_slice(payload);
        doc.push(b'\n');
        doc
    }

    fn first_cue(data: &[u8]) -> Vec<u8> {
        let (_, packets) = demux(data);
        assert_eq!(packets.len(), 1);
        packets[0].data.data().to_vec()
    }

    fn utf16_document(text: &str, big_endian: bool) -> Vec<u8> {
        let mut out = if big_endian {
            vec![0xFE, 0xFF]
        } else {
            vec![0xFF, 0xFE]
        };
        for unit in text.encode_utf16() {
            let bytes = if big_endian {
                unit.to_be_bytes()
            } else {
                unit.to_le_bytes()
            };
            out.extend_from_slice(&bytes);
        }
        out
    }

    #[test]
    fn cue_text_is_decoded_from_supported_charsets() {
        let cue = "Zażółć gęślą jaźń";
        let expected = cue.as_bytes();

        // Plain UTF-8.
        assert_eq!(first_cue(&srt_document(cue.as_bytes())), expected);

        // UTF-8 with BOM.
        let mut utf8_bom = vec![0xEF, 0xBB, 0xBF];
        utf8_bom.extend_from_slice(&srt_document(cue.as_bytes()));
        assert_eq!(first_cue(&utf8_bom), expected);

        // UTF-16 LE and BE, BOM included: both are converted to UTF-8.
        let document = String::from_utf8(srt_document(cue.as_bytes())).unwrap();
        assert_eq!(first_cue(&utf16_document(&document, false)), expected);
        assert_eq!(first_cue(&utf16_document(&document, true)), expected);

        // Latin-1: "Café déjà vu" (é = 0xE9, à = 0xE0).
        assert_eq!(
            first_cue(&srt_document(b"Caf\xE9 d\xE9j\xE0 vu")),
            "Café déjà vu".as_bytes()
        );

        // CP1250 (Windows-1250): the Polish cue again, one byte per character.
        assert_eq!(
            first_cue(&srt_document(
                b"Za\xBF\xF3\xB3\xE6 g\xEA\x9Cl\xB9 ja\x9F\xF1"
            )),
            expected
        );
    }
}
