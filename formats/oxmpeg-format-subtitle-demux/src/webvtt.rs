//! WebVTT demuxer, translated from FFmpeg's `libavformat/webvttdec.c`.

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
    MS_TIME_BASE, Scanner, SubtitleQueue, decode_text_bytes, demuxer_header, read_all_text,
    subtitle_packet, subtitle_stream,
};

/// `read_ts()`: parse `hh:mm:ss.ms` or `mm:ss.ms` to milliseconds.
/// The millisecond field is used unscaled, exactly like the C
/// `sscanf` version (valid WebVTT always carries three digits).
fn read_ts(bytes: &[u8]) -> Option<i64> {
    let mut s = Scanner::new(bytes);
    let first = s.uint()?;
    if !s.chr(b':') {
        return None;
    }
    let second = s.uint()?;
    if s.chr(b':') {
        // hh:mm:ss.ms (first=hh, second=mm)
        let ss = s.uint()?;
        if !s.chr(b'.') {
            return None;
        }
        let ms = s.uint()?;
        Some((first * 3600 + second * 60 + ss) * 1000 + ms)
    } else if s.chr(b'.') {
        // mm:ss.ms (first=mm, second=ss)
        let ms = s.uint()?;
        Some((first * 60 + second) * 1000 + ms)
    } else {
        None
    }
}

/// C `strstr()` over bytes.
fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    find(haystack, needle).is_some()
}

fn is_eol(c: u8) -> bool {
    c == b'\r' || c == b'\n'
}

/// One chunk per `ff_subtitles_read_text_chunk()` call: leading line
/// breaks are skipped, the chunk ends at a blank line (two line breaks),
/// and pending trailing line breaks are not part of the chunk. A lone
/// `\r` counts as a line break only once a `\n` follows it, exactly
/// like the C reader's `last_was_cr` bookkeeping. Returned ranges index
/// into `data`, so internal `\r\n` separators survive untouched; the
/// third value is the reader position afterwards (FFmpeg's
/// `avio_tell()` used as the packet position).
fn text_chunks(data: &[u8]) -> Vec<(usize, usize, usize)> {
    let mut chunks = Vec::new();
    let mut pos = 0usize;
    loop {
        let mut start: Option<usize> = None;
        let mut eol_start = 0usize;
        let mut eol_len = 0usize;
        let mut nb_eol = 0usize;
        let mut last_was_cr = false;
        let mut n = 0usize;
        while pos < data.len() {
            let c = data[pos];
            pos += 1;
            if c == 0 {
                break;
            }
            if n == 0 && is_eol(c) {
                continue;
            }
            if is_eol(c) {
                nb_eol += usize::from(c == b'\n' || last_was_cr);
                if nb_eol == 2 {
                    break;
                }
                if eol_len == 0 {
                    eol_start = pos - 1;
                }
                eol_len += 1;
                // The C reader flushes at most four buffered EOL bytes.
                if eol_len == 4 {
                    break;
                }
                last_was_cr = c == b'\r';
                continue;
            }
            // A data byte flushes the buffered line break(s) into the chunk.
            if eol_len > 0 {
                eol_len = 0;
                nb_eol = 0;
            }
            if start.is_none() {
                start = Some(pos - 1);
            }
            n += 1;
        }
        let end = if eol_len > 0 { eol_start } else { pos };
        match start {
            Some(s) => chunks.push((s, end, pos)),
            None => break,
        }
    }
    chunks
}

/// WebVTT demuxer state: the parsed packet queue.
#[derive(Debug, Default)]
pub struct WebVttDemuxer {
    queue: SubtitleQueue,
}

impl WebVttDemuxer {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Demuxer for WebVttDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        let data = read_all_text(io)?;
        let mut queue = SubtitleQueue::new();

        // FFmpeg reads blank-line separated chunks
        // (ff_subtitles_read_chunk); each chunk is a header block, a
        // STYLE/REGION/NOTE block, or one cue. A chunk keeps its
        // original line endings, so the payload of CRLF input keeps
        // `\r\n` between lines exactly like the C demuxer.
        for (chunk_start, chunk_end, chunk_pos) in text_chunks(&data) {
            let p = &data[chunk_start..chunk_end];
            // FFmpeg takes the packet position from avio_tell() after the
            // chunk was read, not from its start.
            let pos = chunk_pos as i64;

            // Header chunk: WEBVTT (a BOM was already stripped by the
            // text reader) or X-TIMESTAMP-MAP without any cue.
            if p.starts_with(b"WEBVTT")
                || (p.starts_with(b"X-TIMESTAMP-MAP=") && !contains(p, b"-->"))
            {
                // timestamp_map is off by default, so the map is not
                // parsed and its offset is not applied.
                continue;
            }
            if p.starts_with(b"STYLE") || p.starts_with(b"REGION") || p.starts_with(b"NOTE") {
                continue;
            }

            // Optional cue identifier (can be a number like in SRT):
            // the first line, unless it already holds the timing arrow.
            let mut q = p;
            let identifier = {
                let line_len = q
                    .iter()
                    .position(|&b| b == b'\n' || b == b'\r')
                    .unwrap_or(q.len());
                if contains(&q[..line_len], b"-->") {
                    None
                } else {
                    let id = &q[..line_len];
                    q = &q[line_len..];
                    if q.first() == Some(&b'\r') {
                        q = &q[1..];
                    }
                    if q.first() == Some(&b'\n') {
                        q = &q[1..];
                    }
                    Some(id)
                }
            };

            let Some(ts_start) = read_ts(q) else {
                break;
            };
            let Some(arrow) = find(q, b"-->") else {
                break;
            };
            let mut after = &q[arrow + 3..];
            while after.first().is_some_and(|b| *b == b' ' || *b == b'\t') {
                after = &after[1..];
            }
            let Some(ts_end) = read_ts(after) else {
                break;
            };

            // Optional cue settings: after the end timestamp token, up
            // to the end of the timing line.
            let token_len = after
                .iter()
                .position(|b| matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
                .unwrap_or(after.len());
            let mut rest = &after[token_len..];
            while rest.first().is_some_and(|b| *b == b' ' || *b == b'\t') {
                rest = &rest[1..];
            }
            let settings_len = rest
                .iter()
                .position(|b| *b == b'\n' || *b == b'\r')
                .unwrap_or(rest.len());
            let settings = &rest[..settings_len];
            let mut payload = &rest[settings_len..];
            if payload.first() == Some(&b'\r') {
                payload = &payload[1..];
            }
            if payload.first() == Some(&b'\n') {
                payload = &payload[1..];
            }

            let mut packet = subtitle_packet(payload, ts_start, ts_end - ts_start, pos);
            if let Some(id) = identifier
                && !id.is_empty()
            {
                packet.side_data.push(PacketSideData {
                    data_type: PacketSideDataType::WebvttIdentifier,
                    data: id.to_vec(),
                });
            }
            if !settings.is_empty() {
                packet.side_data.push(PacketSideData {
                    data_type: PacketSideDataType::WebvttSettings,
                    data: settings.to_vec(),
                });
            }
            queue.push(packet);
        }

        queue.finalize(false);
        trace!(packets = queue.packets().len(), "WebVTT header parsed");
        self.queue = queue;
        let stream = subtitle_stream(CodecId::SubWebvtt, MS_TIME_BASE, &[]);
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

/// `ff_webvtt_demuxer` registration.
struct WebVttDemuxerFactory;

impl DemuxerFactory for WebVttDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "webvtt",
            long_name: "WebVTT subtitle",
            extensions: "vtt,webvtt",
            mime_types: "text/vtt",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        // webvtt_probe(): optional UTF-8 BOM, then "WEBVTT" followed
        // by NUL or one of "\n\r\t ".
        let decoded = decode_text_bytes(data.buf);
        let Some(rest) = decoded.strip_prefix(b"WEBVTT") else {
            return 0;
        };
        match rest.first() {
            None => PROBE_SCORE_MAX,
            Some(b) if *b == 0 || matches!(b, b'\n' | b'\r' | b'\t' | b' ') => PROBE_SCORE_MAX,
            _ => 0,
        }
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(WebVttDemuxer::new()))
    }
}

inventory::submit!(&WebVttDemuxerFactory as &dyn DemuxerFactory);

#[cfg(test)]
mod tests {
    use oxmpeg_core::error::Error;
    use oxmpeg_core::media_type::MediaType;
    use oxmpeg_core::packet::PacketSideDataType;
    use oxmpeg_format::registry::find_demuxer_by_name;

    use super::*;
    use crate::test_support::demux_all;

    const INPUT: &[u8] = b"WEBVTT\n\ncue-1\n00:00:01.000 --> 00:00:03.500 align:start position:10%\nHello Oxmpeg\nsecond line\n\n00:00:05.250 --> 00:00:07.000\nSecond cue\n";

    fn side_data(packet: &Packet, kind: PacketSideDataType) -> Option<&[u8]> {
        packet
            .side_data
            .iter()
            .find(|sd| sd.data_type == kind)
            .map(|sd| sd.data.as_slice())
    }

    #[test]
    fn parses_cues_with_identifier_and_settings() {
        let (header, packets) = demux_all(&mut WebVttDemuxer::new(), INPUT);
        let stream = &header.streams[0];
        assert_eq!(stream.codec_params.codec_id, CodecId::SubWebvtt);
        assert_eq!(stream.codec_params.media_type, MediaType::Subtitle);
        assert_eq!(stream.time_base, MS_TIME_BASE);
        assert_eq!(stream.codec_params.time_base, MS_TIME_BASE);
        assert_eq!(packets.len(), 2);
        assert_eq!(packets[0].pts, 1000);
        assert_eq!(packets[0].duration, 2500);
        assert_eq!(packets[0].data.data(), b"Hello Oxmpeg\nsecond line");
        assert_eq!(
            side_data(&packets[0], PacketSideDataType::WebvttIdentifier),
            Some(&b"cue-1"[..])
        );
        assert_eq!(
            side_data(&packets[0], PacketSideDataType::WebvttSettings),
            Some(&b"align:start position:10%"[..])
        );
        assert_eq!(packets[1].pts, 5250);
        assert_eq!(packets[1].data.data(), b"Second cue");
        assert!(packets[1].side_data.is_empty());
    }

    #[test]
    fn short_timestamps_and_skipped_blocks() {
        let input = b"WEBVTT\n\nSTYLE\n::cue { color: white }\n\nNOTE a comment\nmore comment\n\n00:01.500 --> 00:03.000\nHi\n";
        let (_, packets) = demux_all(&mut WebVttDemuxer::new(), input);
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].pts, 1500);
        assert_eq!(packets[0].duration, 1500);
    }

    #[test]
    fn probe_matches_ffmpeg_webvtt_probe() {
        let factory = find_demuxer_by_name("webvtt").expect("webvtt demuxer");
        for (buf, expected) in [
            (
                &b"WEBVTT\n\n00:01.000 --> 00:02.000\nHi\n"[..],
                PROBE_SCORE_MAX,
            ),
            (&b"\xEF\xBB\xBFWEBVTT\n"[..], PROBE_SCORE_MAX),
            (&b"WEBVTTX\n"[..], 0),
            (&b"WEBVT\n"[..], 0),
        ] {
            let data = ProbeData {
                filename: "in.vtt",
                buf,
            };
            assert_eq!(factory.probe(&data), expected, "{buf:?}");
        }
    }

    #[test]
    fn crlf_payload_keeps_line_endings() {
        // ff_subtitles_read_chunk keeps the line endings inside a chunk, so
        // the C demuxer's payload for CRLF input is "Hello\r\nsecond line".
        let input = b"WEBVTT\r\n\r\n00:00:01.000 --> 00:00:02.000\r\nHello\r\nsecond line\r\n";
        let (_, packets) = demux_all(&mut WebVttDemuxer::new(), input);
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].data.data(), b"Hello\r\nsecond line");
    }

    #[test]
    fn empty_cue_and_missing_final_newline() {
        let input = b"WEBVTT\n\n00:00:01.000 --> 00:00:02.000\n\n00:00:03.000 --> 00:00:04.000";
        let (_, packets) = demux_all(&mut WebVttDemuxer::new(), input);
        assert_eq!(packets.len(), 2);
        assert!(packets[0].data.data().is_empty());
        assert_eq!(packets[0].pts, 1000);
        assert_eq!(packets[1].pts, 3000);
        assert_eq!(packets[1].duration, 1000);
    }

    #[test]
    fn read_ts_forms() {
        assert_eq!(read_ts(b"01:02:03.004"), Some(3_723_004));
        assert_eq!(read_ts(b"02:03.004"), Some(123_004));
        assert_eq!(read_ts(b"00:00:01.000 --> x"), Some(1000));
        assert_eq!(read_ts(b"bogus"), None);
    }

    #[test]
    fn demuxer_factory_is_registered() {
        let factory = find_demuxer_by_name("webvtt").expect("webvtt demuxer");
        assert_eq!(factory.descriptor().name, "webvtt");
        assert!(
            factory
                .descriptor()
                .extensions
                .split(',')
                .any(|e| e == "vtt")
        );
        let err = WebVttDemuxer::new().queue.read_packet();
        assert_eq!(err.unwrap_err(), Error::Eof);
    }
}
