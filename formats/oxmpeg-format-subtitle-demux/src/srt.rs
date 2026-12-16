//! SubRip (SRT) demuxer, translated from FFmpeg's `libavformat/srtdec.c`.

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Result;
use oxmpeg_core::packet::{Packet, PacketSideData, PacketSideDataType};
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, PROBE_SCORE_MAX, ProbeData,
    SeekFlags,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;
use tracing::trace;

use crate::{
    MS_TIME_BASE, Scanner, SubtitleQueue, decode_text_bytes, demuxer_header, line_str,
    parse_long_prefix, read_all_text, split_lines_capped, subtitle_packet, subtitle_stream,
};

/// Timing/position information of one SRT event (`struct event_info`).
#[derive(Debug, Clone, Copy)]
struct EventInfo {
    x1: i32,
    x2: i32,
    y1: i32,
    y2: i32,
    duration: i64,
    pts: i64,
    pos: i64,
}

impl EventInfo {
    fn new() -> Self {
        Self {
            x1: -1,
            x2: -1,
            y1: -1,
            y2: -1,
            duration: -1,
            pts: i64::MIN,
            pos: -1,
        }
    }
}

/// `get_event_info()`: parse
/// `hh:mm:ss[,.]ms --> hh:mm:ss[,.]ms [X1:n X2:n Y1:n Y2:n]` with the
/// same `sscanf` pattern as the C code. Returns `None` when fewer
/// than the 8 timestamp conversions succeed.
fn get_event_info(line: &[u8]) -> Option<EventInfo> {
    let mut ei = EventInfo::new();
    let mut s = Scanner::new(line);
    let hh1 = s.int()?;
    if !s.chr(b':') {
        return None;
    }
    let mm1 = s.int()?;
    if !s.chr(b':') {
        return None;
    }
    let ss1 = s.int()?;
    if !s.one_of(b",.") {
        return None;
    }
    let ms1 = s.int()?;
    s.skip_ws();
    if !s.remaining().starts_with(b"-->") {
        return None;
    }
    s.pos += 3;
    let hh2 = s.int()?;
    if !s.chr(b':') {
        return None;
    }
    let mm2 = s.int()?;
    if !s.chr(b':') {
        return None;
    }
    let ss2 = s.int()?;
    if !s.one_of(b",.") {
        return None;
    }
    let ms2 = s.int()?;

    // Optional "%*[ ]X1:%d X2:%d Y1:%d Y2:%d" tail. sscanf assigns each
    // conversion as it succeeds and stops at the first failure, so a parsed
    // X1 survives a malformed X2 (the C struct fields keep -1 for the rest).
    {
        let mut t = s;
        t.skip_ws();
        fn assign(label: &[u8], slot: &mut i32, t: &mut Scanner<'_>) -> bool {
            if !t.remaining().starts_with(label) {
                return false;
            }
            t.pos += label.len();
            match t.int() {
                Some(value) => {
                    *slot = value as i32;
                    t.skip_ws();
                    true
                }
                None => false,
            }
        }
        // Each conversion is independent: a failure stops the chain but
        // keeps the fields assigned so far, like sscanf.
        let _ = assign(b"X1:", &mut ei.x1, &mut t)
            && assign(b"X2:", &mut ei.x2, &mut t)
            && assign(b"Y1:", &mut ei.y1, &mut t)
            && assign(b"Y2:", &mut ei.y2, &mut t);
    }

    let start = (hh1 * 3600 + mm1 * 60 + ss1) * 1000 + ms1;
    let end = (hh2 * 3600 + mm2 * 60 + ss2) * 1000 + ms2;
    ei.duration = end - start;
    ei.pts = start;
    Some(ei)
}

/// `add_event()`: flush the accumulated payload (plus the cached line
/// when `append_cache`) as one packet for `ei`.
fn add_event(
    queue: &mut SubtitleQueue,
    buf: &mut Vec<u8>,
    line_cache: &mut Vec<u8>,
    ei: &EventInfo,
    append_cache: bool,
) {
    if append_cache && !line_cache.is_empty() {
        buf.extend_from_slice(line_cache);
        buf.push(b'\n');
    }
    line_cache.clear();
    while buf.last() == Some(&b'\n') {
        buf.pop();
    }
    if !buf.is_empty() {
        let mut packet = subtitle_packet(buf, ei.pts, ei.duration, ei.pos);
        if ei.x1 != -1 {
            let mut data = Vec::with_capacity(16);
            for value in [ei.x1, ei.y1, ei.x2, ei.y2] {
                data.extend_from_slice(&value.to_le_bytes());
            }
            packet.side_data.push(PacketSideData {
                data_type: PacketSideDataType::SubtitlePosition,
                data,
            });
        }
        queue.push(packet);
        buf.clear();
    }
}

/// Whether `line_cache` is a standalone non-negative number (the C
/// check that decides whether a cached line is an event index rather
/// than payload text).
fn is_standalone_number(line_cache: &[u8]) -> bool {
    match parse_long_prefix(line_cache) {
        // An empty cache counts as standalone in C (strtol leaves the
        // end pointer on the terminating NUL); appending it would be a
        // no-op either way.
        None => line_cache.is_empty(),
        Some((value, consumed)) => value >= 0 && consumed == line_cache.len(),
    }
}

/// SubRip demuxer state: the parsed packet queue.
#[derive(Debug, Default)]
pub struct SrtDemuxer {
    queue: SubtitleQueue,
}

impl SrtDemuxer {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Demuxer for SrtDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        let data = read_all_text(io)?;
        // srt_read_header() reads through a 4096-byte line buffer.
        let lines = split_lines_capped(&data, 4095);
        let mut queue = SubtitleQueue::new();

        let mut buf: Vec<u8> = Vec::new();
        let mut line_cache: Vec<u8> = Vec::new();
        let mut has_event_info = false;
        let mut ei = EventInfo::new();

        for line in &lines {
            if line.text.is_empty() {
                continue;
            }
            match get_event_info(line.text) {
                None => {
                    if !has_event_info {
                        continue;
                    }
                    if !line_cache.is_empty() {
                        buf.extend_from_slice(&line_cache);
                        buf.push(b'\n');
                        line_cache.clear();
                    }
                    // Lines starting with a number are cached: they may
                    // be the next event's index, not payload.
                    match parse_long_prefix(line.text) {
                        Some((value, _)) if value >= 0 => {
                            line_cache = line.text.to_vec();
                        }
                        _ => {
                            buf.extend_from_slice(line.text);
                            buf.push(b'\n');
                        }
                    }
                }
                Some(mut tmp_ei) => {
                    if has_event_info {
                        let append_cache = buf.is_empty() && !is_standalone_number(&line_cache);
                        add_event(&mut queue, &mut buf, &mut line_cache, &ei, append_cache);
                    } else {
                        has_event_info = true;
                    }
                    tmp_ei.pos = line.pos;
                    ei = tmp_ei;
                }
            }
        }
        if has_event_info {
            add_event(&mut queue, &mut buf, &mut line_cache, &ei, true);
        }

        queue.finalize(false);
        trace!(packets = queue.packets().len(), "SRT header parsed");
        self.queue = queue;
        let stream = subtitle_stream(CodecId::SubSrt, MS_TIME_BASE, &[]);
        Ok(demuxer_header(stream, &self.queue, MS_TIME_BASE))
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

/// `ff_srt_demuxer` registration.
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
        // srt_probe(): first non-empty line must start with a
        // non-negative number, the next line must carry a timestamp.
        let decoded = decode_text_bytes(data.buf);
        // srt_probe() uses a 64-byte line buffer.
        let lines = split_lines_capped(&decoded, 63);
        let mut lines = lines.iter();
        let first = loop {
            match lines.next() {
                Some(line) if line.text.is_empty() => continue,
                Some(line) => break Some(line),
                None => break None,
            }
        };
        let Some(first) = first else {
            return 0;
        };
        match parse_long_prefix(first.text) {
            Some((value, _)) if value >= 0 => {}
            _ => return 0,
        }
        let Some(second) = lines.next() else {
            return 0;
        };
        let text = line_str(second.text);
        let trimmed = text.strip_prefix('-').unwrap_or(&text);
        let looks_like_ts = trimmed.chars().next().is_some_and(|c| c.is_ascii_digit())
            && text.contains(" --> ")
            && get_event_info(second.text).is_some();
        if looks_like_ts { PROBE_SCORE_MAX } else { 0 }
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(SrtDemuxer::new()))
    }
}

inventory::submit!(&SrtDemuxerFactory as &dyn DemuxerFactory);

#[cfg(test)]
mod tests {
    use oxmpeg_core::media_type::MediaType;
    use oxmpeg_core::packet::PacketSideDataType;
    use oxmpeg_format::registry::find_demuxer_by_name;

    use super::*;
    use crate::atoi;
    use crate::test_support::demux_all;

    const INPUT: &[u8] = b"1\n00:00:01,000 --> 00:00:03,500\nHello Oxmpeg\nsecond line\n\n2\n00:00:05,250 --> 00:00:07,000\nSecond cue\n\n3\n01:02:03,004 --> 01:02:05,006\nLate cue\n";

    #[test]
    fn parses_events_with_millisecond_timestamps() {
        let (header, packets) = demux_all(&mut SrtDemuxer::new(), INPUT);
        assert_eq!(header.streams.len(), 1);
        let stream = &header.streams[0];
        assert_eq!(stream.codec_params.codec_id, CodecId::SubSrt);
        assert_eq!(stream.codec_params.media_type, MediaType::Subtitle);
        assert_eq!(stream.time_base, MS_TIME_BASE);
        assert_eq!(stream.codec_params.time_base, MS_TIME_BASE);
        assert_eq!(packets.len(), 3);
        assert_eq!(packets[0].pts, 1000);
        assert_eq!(packets[0].duration, 2500);
        assert_eq!(packets[0].data.data(), b"Hello Oxmpeg\nsecond line");
        assert_eq!(packets[1].pts, 5250);
        assert_eq!(packets[1].duration, 1750);
        assert_eq!(packets[2].pts, 3_723_004);
        assert_eq!(packets[2].duration, 2002);
        assert_eq!(packets[2].data.data(), b"Late cue");
    }

    #[test]
    fn parses_position_side_data() {
        let input = b"1\n00:00:01,000 --> 00:00:02,000  X1:001 X2:030 Y1:002 Y2:040\npos\n";
        let (_, packets) = demux_all(&mut SrtDemuxer::new(), input);
        assert_eq!(packets.len(), 1);
        let sd = &packets[0].side_data[0];
        assert_eq!(sd.data_type, PacketSideDataType::SubtitlePosition);
        let read = |off: usize| i32::from_le_bytes(sd.data[off..off + 4].try_into().unwrap());
        assert_eq!((read(0), read(4), read(8), read(12)), (1, 2, 30, 40));
    }

    #[test]
    fn crlf_and_bom_input_parses() {
        let mut input = vec![0xEF, 0xBB, 0xBF];
        input.extend_from_slice(b"1\r\n00:00:01,000 --> 00:00:02,000\r\nHello\r\n");
        let (_, packets) = demux_all(&mut SrtDemuxer::new(), &input);
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].data.data(), b"Hello");
    }

    #[test]
    fn events_are_sorted_by_timestamp() {
        // ff_subtitles_queue_finalize() qsorts by pts (SUB_SORT_TS_POS), so
        // out-of-order events come out in timestamp order.
        let input =
            b"2\n00:00:05,000 --> 00:00:06,000\nlate\n\n1\n00:00:01,000 --> 00:00:02,000\nearly\n";
        let (_, packets) = demux_all(&mut SrtDemuxer::new(), input);
        assert_eq!(packets.len(), 2);
        assert_eq!(packets[0].pts, 1000);
        assert_eq!(packets[0].data.data(), b"early");
        assert_eq!(packets[1].pts, 5000);
        assert_eq!(packets[1].data.data(), b"late");
    }

    #[test]
    fn numeric_payload_line_is_kept_for_last_event() {
        // A trailing standalone number after the last event is payload
        // (a year), not the index of a missing event.
        let input = b"1\n00:00:01,000 --> 00:00:02,000\nCopyright\n2026\n";
        let (_, packets) = demux_all(&mut SrtDemuxer::new(), input);
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].data.data(), b"Copyright\n2026");
    }

    #[test]
    fn atoi_helper_matches_strtol_shape() {
        assert_eq!(atoi(b"42"), 42);
        assert_eq!(atoi(b"-7x"), -7);
        assert_eq!(atoi(b"x"), 0);
    }

    #[test]
    fn probe_matches_ffmpeg_srt_probe() {
        let factory = find_demuxer_by_name("srt").expect("srt demuxer");
        let good = ProbeData {
            filename: "in.srt",
            buf: INPUT,
        };
        assert_eq!(factory.probe(&good), PROBE_SCORE_MAX);
        let bad = ProbeData {
            filename: "in.txt",
            buf: b"hello\nworld\n",
        };
        assert_eq!(factory.probe(&bad), 0);
        assert_eq!(factory.descriptor().name, "srt");
    }

    #[test]
    fn seek_rewinds_to_covering_cue() {
        let mut demuxer = SrtDemuxer::new();
        let mut io = oxmpeg_format::io::BufferedIo::new(Box::new(
            crate::test_support::MemoryIo::new(INPUT.to_vec()),
        ));
        demuxer.read_header(&mut io).unwrap();
        demuxer.seek(&mut io, 0, 0, SeekFlags::empty()).unwrap();
        let first = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(first.pts, 1000);
        demuxer.seek(&mut io, 0, 6000, SeekFlags::empty()).unwrap();
        let pkt = demuxer.read_packet(&mut io).unwrap();
        assert_eq!(pkt.pts, 5250);
    }
}
