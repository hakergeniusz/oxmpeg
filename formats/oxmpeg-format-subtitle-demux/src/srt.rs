//! SubRip (SRT) demuxer, translated from FFmpeg's `libavformat/srtdec.c`.

use std::collections::VecDeque;

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags, PacketSideData, PacketSideDataType};
use oxmpeg_core::rational::Rational;
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, ProbeData, SeekFlags, Stream,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;

use crate::{parse_timing_line, read_line};

/// Time base of the SubRip demuxer's packets (`avpriv_set_pts_info(st, 64, 1,
/// 1000)` in srtdec.c).
const MS_TIME_BASE: Rational = Rational::new(1, 1000);

/// One parsed event while the file is read.
struct EventInfo {
    pts: i64,
    duration: i64,
    position: [i32; 4],
}

/// SubRip demuxer, a port of FFmpeg's `SRTContext`.
pub struct SrtDemuxer {
    packets: VecDeque<Packet>,
    duration: i64,
}

impl SrtDemuxer {
    pub fn new() -> Self {
        Self {
            packets: VecDeque::new(),
            duration: 0,
        }
    }

    /// Parse the whole file into packets, like `srt_read_header()`.
    fn read_all(&mut self, io: &mut BufferedIo) -> Result<()> {
        let mut buf = String::new();
        let mut line_cache: Option<String> = None;
        let mut has_event_info = false;
        let mut ei = EventInfo {
            pts: 0,
            duration: 0,
            position: [-1; 4],
        };

        while let Some(line) = read_line(io)? {
            if line.is_empty() {
                continue;
            }
            match parse_timing_line(&line) {
                Some((start, end, position)) => {
                    let tmp = EventInfo {
                        pts: start,
                        duration: end - start,
                        position,
                    };
                    if has_event_info {
                        // The cached line belongs to the payload only when
                        // the payload is empty and the cache is not a
                        // standalone event number.
                        let standalone_number = line_cache
                            .as_deref()
                            .map(|cached| {
                                let trimmed = cached.trim();
                                !trimmed.is_empty() && trimmed.chars().all(|c| c.is_ascii_digit())
                            })
                            .unwrap_or(false);
                        let append_cache = buf.is_empty() && !standalone_number;
                        self.add_event(&mut buf, line_cache.take(), &ei, append_cache);
                    } else {
                        has_event_info = true;
                    }
                    ei = tmp;
                }
                None => {
                    if !has_event_info {
                        continue;
                    }
                    if let Some(cached) = line_cache.take() {
                        buf.push_str(&cached);
                        buf.push('\n');
                    }
                    // A line starting with a number is probably the next
                    // event's index; cache it until the timing line decides.
                    if starts_with_number(&line) {
                        line_cache = Some(line);
                    } else {
                        buf.push_str(&line);
                        buf.push('\n');
                    }
                }
            }
        }
        if has_event_info {
            // At end of file a trailing number is more likely genuine text
            // than the index of an inexistent event, so force the cache.
            self.add_event(&mut buf, line_cache.take(), &ei, true);
        }
        Ok(())
    }

    fn add_event(
        &mut self,
        buf: &mut String,
        cache: Option<String>,
        ei: &EventInfo,
        append_cache: bool,
    ) {
        if append_cache
            && let Some(cached) = &cache
            && !cached.is_empty()
        {
            buf.push_str(cached);
            buf.push('\n');
        }
        while buf.ends_with('\n') {
            buf.pop();
        }
        if buf.is_empty() {
            return;
        }
        let mut packet = Packet::from_slice(buf.as_bytes());
        buf.clear();
        packet.stream_index = 0;
        packet.pts = ei.pts;
        packet.dts = ei.pts;
        packet.duration = ei.duration.max(0);
        packet.flags = PacketFlags::KEY;
        if ei.position[0] != -1 {
            let mut data = Vec::with_capacity(16);
            for value in ei.position {
                data.extend_from_slice(&value.to_le_bytes());
            }
            packet.side_data.push(PacketSideData {
                data_type: PacketSideDataType::SubtitlePosition,
                data,
            });
        }
        self.duration = self.duration.max(ei.pts + ei.duration.max(0));
        self.packets.push_back(packet);
    }
}

impl Default for SrtDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

fn starts_with_number(line: &str) -> bool {
    let trimmed = line.trim_start();
    let mut chars = trimmed.chars();
    match chars.next() {
        Some(c) if c.is_ascii_digit() => true,
        Some('-') => chars.next().map(|c| c.is_ascii_digit()).unwrap_or(false),
        _ => false,
    }
}

impl Demuxer for SrtDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        self.read_all(io)?;
        // One SubRip stream; FFmpeg's srt demuxer also sets time base 1/1000.
        // Only the stream time base is set (like the Matroska demuxer): the
        // subtitle decoder's CodecParameters stay unset because the CLI has
        // already rescaled packets to microseconds by then.
        let params = CodecParameters::new(CodecId::SubSrt, MediaType::Subtitle);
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
        // The whole file is already queued: drop events that end before the
        // target, like the FFmpeg subtitles queue seek.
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
        let text = String::from_utf8_lossy(data.buf);
        let mut lines = text.lines().skip_while(|line| line.trim().is_empty());
        let Some(first) = lines.next() else {
            return 0;
        };
        // The first non-empty line is an event index: a non-negative number,
        // possibly followed by garbage (srtdec.c deliberately does not check
        // more).
        if !first.trim_start().starts_with(|c: char| c.is_ascii_digit()) {
            return 0;
        }
        let Some(second) = lines.next() else {
            return 0;
        };
        if parse_timing_line(second).is_none() {
            return 0;
        }
        oxmpeg_format::demuxer::PROBE_SCORE_MAX
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(SrtDemuxer::new()))
    }
}

inventory::submit!(&SrtDemuxerFactory as &dyn DemuxerFactory);

#[cfg(test)]
mod tests {
    use oxmpeg_format::demuxer::PROBE_SCORE_MAX;

    use super::*;

    fn probe(data: &[u8]) -> i32 {
        SrtDemuxerFactory.probe(&ProbeData {
            filename: "in.srt",
            buf: data,
        })
    }

    #[test]
    fn probe_accepts_srt() {
        assert_eq!(
            probe(b"1\n00:00:01,000 --> 00:00:02,500\nHello\n"),
            PROBE_SCORE_MAX
        );
    }

    #[test]
    fn probe_rejects_other_text() {
        assert_eq!(
            probe(b"WEBVTT\n\n00:00:01.000 --> 00:00:02.500\nHello\n"),
            0
        );
        assert_eq!(probe(b"[Script Info]\nTitle: x\n"), 0);
        assert_eq!(probe(b""), 0);
    }
}
