//! WebVTT demuxer, translated from FFmpeg's `libavformat/webvttdec.c`.

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::{Packet, PacketSideData, PacketSideDataType};
use oxmpeg_core::rational::rescale_q;
use oxmpeg_core::timestamp::NOPTS_VALUE;
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, PROBE_SCORE_MAX, ProbeData,
    SeekFlags, Stream,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;

use crate::MS_TIME_BASE;
use crate::queue::{RawEvent, SubtitleQueue};
use crate::text::{chunks, decode_file, has_extension, parse_vtt_timestamp, read_all};

/// WebVTT demuxer, a port of FFmpeg's `WebVTTContext`.
pub struct WebVttDemuxer {
    queue: SubtitleQueue,
    /// `STYLE` block contents, exposed as `webvtt_style` stream metadata so
    /// a WebVTT to WebVTT remux keeps the styling. FFmpeg drops them.
    styles: Vec<String>,
}

impl WebVttDemuxer {
    pub fn new() -> Self {
        Self {
            queue: SubtitleQueue::from_events(Vec::new(), false),
            styles: Vec::new(),
        }
    }

    /// `read_ts()`: WebVTT timestamp to milliseconds, or `NOPTS_VALUE`.
    fn read_ts(s: &str) -> i64 {
        parse_vtt_timestamp(s).unwrap_or(NOPTS_VALUE)
    }

    /// Parse a decoded WebVTT document (`webvtt_read_header()`).
    fn parse(&mut self, text: &str) {
        self.styles.clear();
        let mut events = Vec::new();
        // The X-TIMESTAMP-MAP option (and its 90 kHz time base) is not
        // exposed; with the default timestamp_map=0 the offset is zero.
        let ts_offset = 0i64;
        let time_base = MS_TIME_BASE;

        for chunk in chunks(text) {
            let cue = chunk.text;
            if cue.is_empty() {
                break;
            }

            // Header chunk: "WEBVTT...", or a bare X-TIMESTAMP-MAP line.
            if cue.starts_with("WEBVTT")
                || (cue.starts_with("X-TIMESTAMP-MAP=") && !cue.contains("-->"))
            {
                continue;
            }
            // The keyword is the whole first line (plus optional trailing
            // spaces/tabs): a cue identifier like "STYLE1" is not a STYLE
            // block.
            if cue
                .lines()
                .next()
                .is_some_and(|line| line.trim_end_matches([' ', '\t']) == "STYLE")
            {
                // Keep the CSS after the "STYLE" keyword line, preserving
                // indentation on its first line.
                if let Some(style) = cue.split_once('\n').map(|(_, rest)| rest.trim_end())
                    && !style.is_empty()
                {
                    self.styles.push(style.to_string());
                }
                continue;
            }
            if cue.starts_with("REGION") || cue.starts_with("NOTE") {
                continue;
            }

            let bytes = cue.as_bytes();
            let mut p = 0usize;

            // Optional cue identifier (may be a number like in SRT, or a
            // chaptering id). It is absent when the first line is the
            // timestamp line.
            let first_line_len = cue.find(['\r', '\n']).unwrap_or(cue.len());
            let mut identifier = "";
            if !cue[..first_line_len].contains("-->") {
                identifier = &cue[..first_line_len];
                p = first_line_len;
                if bytes.get(p) == Some(&b'\r') {
                    p += 1;
                }
                if bytes.get(p) == Some(&b'\n') {
                    p += 1;
                }
            }

            // Cue timestamps.
            let ts_start = Self::read_ts(&cue[p..]);
            if ts_start == NOPTS_VALUE {
                break;
            }
            let Some(arrow) = cue[p..].find("-->") else {
                break;
            };
            // strstr() + 2, then the do/while that skips the '>' itself.
            p += arrow + 3;
            while matches!(bytes.get(p), Some(b' ' | b'\t')) {
                p += 1;
            }
            let ts_end = Self::read_ts(&cue[p..]);
            if ts_end == NOPTS_VALUE {
                break;
            }

            // Optional cue settings: skip the end timestamp, then take the
            // line's remaining text.
            while p < bytes.len() && !matches!(bytes[p], b'\n' | b'\r' | b'\t' | b' ') {
                p += 1;
            }
            while matches!(bytes.get(p), Some(b'\t' | b' ')) {
                p += 1;
            }
            let settings_start = p;
            while p < bytes.len() && !matches!(bytes[p], b'\r' | b'\n') {
                p += 1;
            }
            let settings = &cue[settings_start..p];
            if bytes.get(p) == Some(&b'\r') {
                p += 1;
            }
            if bytes.get(p) == Some(&b'\n') {
                p += 1;
            }

            let payload = &cue[p..];
            let mut side_data = Vec::new();
            if !identifier.is_empty() {
                side_data.push(PacketSideData {
                    data_type: PacketSideDataType::WebvttIdentifier,
                    data: identifier.as_bytes().to_vec(),
                });
            }
            if !settings.is_empty() {
                side_data.push(PacketSideData {
                    data_type: PacketSideDataType::WebvttSettings,
                    data: settings.as_bytes().to_vec(),
                });
            }

            events.push(RawEvent {
                pos: chunk.end as i64,
                pts: rescale_q(ts_start, MS_TIME_BASE, time_base) + ts_offset,
                duration: rescale_q(ts_end - ts_start, MS_TIME_BASE, time_base),
                data: payload.as_bytes().to_vec(),
                side_data,
            });
        }

        self.queue = SubtitleQueue::from_events(events, false);
    }
}

impl Default for WebVttDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl Demuxer for WebVttDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        let text = decode_file(&read_all(io)?);
        self.parse(&text);

        let params = CodecParameters::new(CodecId::SubWebvtt, MediaType::Subtitle);
        let mut stream = Stream::new(0, params);
        stream.time_base = MS_TIME_BASE;
        if !self.styles.is_empty() {
            // Join with a blank line, which ends a WebVTT block and therefore
            // cannot occur inside a `STYLE` block's CSS. Single newlines in
            // multi-line CSS stay intact, and the muxer splits on the blank
            // line to emit one `STYLE` block per original block.
            stream
                .metadata
                .set("webvtt_style", self.styles.join("\n\n"));
        }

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

/// `webvtt_probe()`: a UTF-8 BOM (already stripped by decoding) followed by
/// "WEBVTT" and a delimiter or NUL.
pub(crate) fn probe_bytes(bytes: &[u8]) -> bool {
    let bytes = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    bytes.starts_with(b"WEBVTT")
        && bytes
            .get(6)
            .is_none_or(|&b| matches!(b, 0 | b'\n' | b'\r' | b'\t' | b' '))
}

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
        if probe_bytes(data.buf) {
            PROBE_SCORE_MAX
        } else if has_extension(data.filename, &[".vtt", ".webvtt"]) {
            // FFmpeg's generic probe gives a matching extension score 1.
            1
        } else {
            0
        }
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(WebVttDemuxer::new()))
    }
}

inventory::submit!(&WebVttDemuxerFactory as &dyn DemuxerFactory);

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
        let mut dmx = WebVttDemuxer::new();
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
    fn stream_is_webvtt_in_milliseconds() {
        let (streams, _) = demux(b"WEBVTT\n\n00:01.000 --> 00:02.000\nx\n");
        assert_eq!(streams.len(), 1);
        assert_eq!(streams[0].codec_params.codec_id, CodecId::SubWebvtt);
        assert_eq!(streams[0].time_base, MS_TIME_BASE);
    }

    #[test]
    fn cues_carry_pts_duration_identifier_and_settings() {
        let data = b"WEBVTT\n\nNOTE a comment\n\n\
                     cue-1\n00:00:01.000 --> 00:00:03.000 align:start position:10%\nHello\n\n\
                     00:04.500 --> 00:06.000\nSecond\nline\n";
        let (_, packets) = demux(data);
        assert_eq!(packets.len(), 2);
        assert_eq!(packets[0].pts, 1000);
        assert_eq!(packets[0].duration, 2000);
        assert_eq!(packets[0].data.data(), b"Hello");
        assert_eq!(
            packets[0].side_data[0].data_type,
            PacketSideDataType::WebvttIdentifier
        );
        assert_eq!(packets[0].side_data[0].data, b"cue-1");
        assert_eq!(
            packets[0].side_data[1].data_type,
            PacketSideDataType::WebvttSettings
        );
        assert_eq!(packets[0].side_data[1].data, b"align:start position:10%");
        assert_eq!(packets[1].pts, 4500);
        assert_eq!(packets[1].duration, 1500);
        assert_eq!(packets[1].data.data(), b"Second\nline");
        assert!(packets[1].side_data.is_empty());
    }

    #[test]
    fn style_blocks_become_metadata_and_region_chunks_are_skipped() {
        let data = b"WEBVTT\n\nSTYLE\n::cue { color: red }\n\n\
                     REGION\nid:r1\n\n00:01.000 --> 00:02.000\nx\n";
        let (streams, packets) = demux(data);
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].data.data(), b"x");
        assert_eq!(
            streams[0].metadata.get("webvtt_style"),
            Some("::cue { color: red }")
        );
    }

    #[test]
    fn style_keyword_accepts_trailing_spaces_and_tabs() {
        let data = b"WEBVTT\n\nSTYLE \t\n::cue { color: red }\n\n\
                     00:01.000 --> 00:02.000\nx\n\n\
                     00:03.000 --> 00:04.000\ny\n";
        let (streams, packets) = demux(data);
        assert_eq!(
            streams[0].metadata.get("webvtt_style"),
            Some("::cue { color: red }")
        );
        assert_eq!(packets.len(), 2);
        assert_eq!(packets[0].data.data(), b"x");
        assert_eq!(packets[1].data.data(), b"y");
    }

    #[test]
    fn cue_identifier_starting_with_style_is_not_a_style_block() {
        let data = b"WEBVTT\n\nSTYLE1\n00:01.000 --> 00:02.000\nx\n";
        let (streams, packets) = demux(data);
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].data.data(), b"x");
        assert_eq!(packets[0].side_data[0].data, b"STYLE1");
        assert!(streams[0].metadata.get("webvtt_style").is_none());
    }

    #[test]
    fn reparsing_does_not_accumulate_styles() {
        let mut dmx = WebVttDemuxer::new();
        dmx.parse("WEBVTT\n\nSTYLE\n::cue { color: red }\n\n00:01.000 --> 00:02.000\nx\n");
        assert_eq!(dmx.styles, ["::cue { color: red }"]);
        dmx.parse("WEBVTT\n\n00:03.000 --> 00:04.000\ny\n");
        assert!(dmx.styles.is_empty());
    }

    #[test]
    fn probe_accepts_bom_and_delimiter() {
        assert!(probe_bytes(b"WEBVTT\n"));
        assert!(probe_bytes(b"WEBVTT"));
        assert!(probe_bytes(b"\xEF\xBB\xBFWEBVTT\tX-TIMESTAMP-MAP=LOCAL:0"));
        assert!(!probe_bytes(b"WEBVTTX"));
        assert!(!probe_bytes(b"WEBVTTX\n"));
        assert!(!probe_bytes(b"WEBVT"));
    }

    #[test]
    fn factory_registers_the_webvtt_demuxer() {
        let factory =
            oxmpeg_format::registry::find_demuxer_by_name("webvtt").expect("webvtt demuxer");
        assert_eq!(factory.descriptor().extensions, "vtt,webvtt");
        let probe = ProbeData {
            filename: "x.vtt",
            buf: b"WEBVTT\n",
        };
        assert_eq!(factory.probe(&probe), PROBE_SCORE_MAX);
    }
}
