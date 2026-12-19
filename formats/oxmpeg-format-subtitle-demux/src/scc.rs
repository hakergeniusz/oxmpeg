//! Scenarist Closed Captions (SCC) demuxer, translated from FFmpeg's
//! `libavformat/sccdec.c`.
//!
//! SCC files carry EIA-608 caption data: a `Scenarist_SCC V1.0` header, then
//! lines of `hh:mm:ss:ff` timecode and space-separated 16-bit words in hex.
//! FFmpeg's demuxer repackages the words into `0xfc`-prefixed caption triples
//! and leaves the text to the EIA-608 decoder (`libavcodec/ccaption_dec.c`).
//! oxmpeg has no EIA-608 decoder, so this demuxer decodes the pairs itself
//! (see [`crate::cea608`]) and exposes plain-text SubRip packets instead.
//!
//! One packet is emitted per caption event: the text displayed from the
//! moment it was shown (end of caption, erase, carriage return) until the
//! next display command. Timestamps are milliseconds, like FFmpeg's
//! `avpriv_set_pts_info(st, 64, 1, 1000)`.

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::rational::Rational;
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, ProbeData, SeekFlags, Stream,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;

use crate::cea608::{Cea608Decoder, FlushKind, Step};
use crate::queue::{RawEvent, SubtitleQueue};
use crate::text::{decode_file, read_all as read_all_text};

/// Time base of the SCC demuxer (`avpriv_set_pts_info(st, 64, 1, 1000)`).
const MS_TIME_BASE: Rational = Rational::new(1, 1000);

/// The 18-byte file signature checked by `scc_probe()`.
const SCC_SIGNATURE: &[u8] = b"Scenarist_SCC V1.0";

/// SCC demuxer, a port of FFmpeg's `SCCContext`.
pub struct SccDemuxer {
    queue: SubtitleQueue,
    duration: i64,
}

impl SccDemuxer {
    pub fn new() -> Self {
        Self {
            queue: SubtitleQueue::empty(),
            duration: 0,
        }
    }

    /// Parse the whole file, mirroring `scc_read_header()` plus the EIA-608
    /// text decoding.
    fn read_all(&mut self, io: &mut BufferedIo) -> Result<()> {
        let text = decode_file(&read_all_text(io)?);
        let mut decoder = Cea608Decoder::new();
        let mut events = Vec::new();
        // Start of the caption currently displayed, if any.
        let mut active_since: Option<i64> = None;
        let mut last_ts = 0i64;

        for (pos, line) in lines_with_pos(&text) {
            // scc_read_header(): short lines and lines without a timecode
            // are skipped.
            if line.len() <= 13 {
                continue;
            }
            let Some(ts) = parse_timecode(line) else {
                continue;
            };
            last_ts = ts;
            // `lline += 12`: the 11-character timecode and its separator.
            let Some(data) = line.get(12..) else {
                continue;
            };
            for token in data.split(' ').filter(|token| !token.is_empty()) {
                let bytes = token.as_bytes();
                if bytes.len() < 4 {
                    break;
                }
                // sccdec.c's convert(): two hex digits per caption byte.
                let o1 = convert(bytes[1]) | (convert(bytes[0]) << 4);
                let o2 = convert(bytes[3]) | (convert(bytes[2]) << 4);
                match decoder.process(o1, o2) {
                    Step::Nothing => {}
                    Step::WroteActive => {
                        active_since.get_or_insert(ts);
                    }
                    Step::Flushed { kind, captured } => {
                        // Close the interval that was displayed until now.
                        if let Some(start) = active_since.take()
                            && let Some(caption) = captured
                        {
                            events.push(RawEvent {
                                pos,
                                pts: start,
                                duration: ts - start,
                                data: caption.into_bytes(),
                                side_data: Vec::new(),
                            });
                        }
                        // End of caption and carriage return display a new
                        // screen from this instant on (the pop-on caption or
                        // the rolled-up window); erase leaves nothing.
                        if matches!(kind, FlushKind::EndOfCaption | FlushKind::CarriageReturn) {
                            active_since = Some(ts);
                        }
                    }
                }
            }
        }

        // A caption still displayed at end of file runs until the last
        // timestamp in the file (zero when the file ends where it started).
        if let Some(start) = active_since
            && let Some(caption) = decoder.capture()
        {
            events.push(RawEvent {
                pos: i64::MAX,
                pts: start,
                duration: (last_ts - start).max(0),
                data: caption.into_bytes(),
                side_data: Vec::new(),
            });
        }

        self.duration = events
            .iter()
            .map(|event| event.pts + event.duration.max(0))
            .max()
            .unwrap_or(0);
        self.queue = SubtitleQueue::from_events(events, false);
        Ok(())
    }
}

impl Default for SccDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

/// Split decoded text into lines while keeping each line's byte offset.
///
/// Handles LF, CRLF and lone CR like `ff_subtitles_read_line()`.
fn lines_with_pos(text: &str) -> Vec<(i64, &str)> {
    let bytes = text.as_bytes();
    let mut lines = Vec::new();
    let mut start = 0;
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\n' || bytes[i] == b'\r' {
            lines.push((start as i64, &text[start..i]));
            if bytes[i] == b'\r' && bytes.get(i + 1) == Some(&b'\n') {
                i += 1;
            }
            start = i + 1;
        }
        i += 1;
    }
    if start < bytes.len() {
        lines.push((start as i64, &text[start..]));
    }
    lines
}

/// Parse a `sscanf("%d")`-style signed integer.
fn parse_int(text: &str) -> Option<(i64, &str)> {
    let text = text.trim_start();
    let bytes = text.as_bytes();
    let mut end = 0;
    if matches!(bytes.first(), Some(b'+') | Some(b'-')) {
        end = 1;
    }
    let digits = end;
    while bytes.get(end).is_some_and(u8::is_ascii_digit) {
        end += 1;
    }
    if end == digits {
        return None;
    }
    text[..end].parse().ok().map(|value| (value, &text[end..]))
}

/// `av_sscanf(line, "%d:%d:%d%*[:;]%d", &hh, &mm, &ss, &fs)` in milliseconds
/// (`fs * 33` for the frames field, as in FFmpeg).
fn parse_timecode(line: &str) -> Option<i64> {
    let (hh, rest) = parse_int(line)?;
    let rest = rest.strip_prefix(':')?;
    let (mm, rest) = parse_int(rest)?;
    let rest = rest.strip_prefix(':')?;
    let (ss, rest) = parse_int(rest)?;
    let rest = rest.strip_prefix(':').or_else(|| rest.strip_prefix(';'))?;
    let (fs, _) = parse_int(rest)?;
    Some((hh * 3600 + mm * 60 + ss) * 1000 + fs * 33)
}

/// sccdec.c's `convert()`: one hex digit.
fn convert(x: u8) -> u8 {
    if x >= b'a' {
        x.wrapping_sub(b'a' - 10)
    } else if x >= b'A' {
        x.wrapping_sub(b'A' - 10)
    } else {
        x.wrapping_sub(b'0')
    }
}

impl Demuxer for SccDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        self.read_all(io)?;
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
        self.queue.next_packet().ok_or(Error::Eof)
    }

    fn seek(
        &mut self,
        _io: &mut BufferedIo,
        stream_index: usize,
        timestamp: i64,
        flags: SeekFlags,
    ) -> Result<()> {
        if stream_index != 0 {
            return Err(Error::StreamNotFound);
        }
        if self.queue.seek(
            timestamp,
            flags.contains(SeekFlags::BACKWARD),
            flags.contains(SeekFlags::FRAME),
        ) {
            Ok(())
        } else {
            Err(Error::Other("seek target out of range".into()))
        }
    }
}

/// `ff_scc_demuxer` registration.
struct SccDemuxerFactory;

impl DemuxerFactory for SccDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "scc",
            long_name: "Scenarist Closed Captions",
            extensions: "scc",
            mime_types: "",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        // scc_probe(): skip leading line breaks, then check the signature.
        let mut buf = data.buf;
        while buf.first() == Some(&b'\r') || buf.first() == Some(&b'\n') {
            buf = &buf[1..];
        }
        if buf.starts_with(SCC_SIGNATURE) {
            oxmpeg_format::demuxer::PROBE_SCORE_MAX
        } else {
            0
        }
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(SccDemuxer::new()))
    }
}

inventory::submit!(&SccDemuxerFactory as &dyn DemuxerFactory);

#[cfg(test)]
mod tests {
    use std::io::SeekFrom;

    use oxmpeg_core::error::Error as CoreError;
    use oxmpeg_format::io::IoContext;

    use super::*;

    struct MemoryIo {
        data: Vec<u8>,
        pos: usize,
    }

    impl IoContext for MemoryIo {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            let n = (self.data.len() - self.pos).min(buf.len());
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
        fn write(&mut self, _buf: &[u8]) -> Result<usize> {
            Err(CoreError::InvalidData)
        }
        fn seek(&mut self, _pos: SeekFrom) -> Result<u64> {
            Err(CoreError::InvalidData)
        }
        fn tell(&mut self) -> Result<u64> {
            Ok(self.pos as u64)
        }
        fn size(&mut self) -> Result<u64> {
            Ok(self.data.len() as u64)
        }
        fn is_seekable(&self) -> bool {
            false
        }
    }

    fn demux(input: &str) -> (DemuxerHeader, Vec<Packet>) {
        let mut io = BufferedIo::new(Box::new(MemoryIo {
            data: input.as_bytes().to_vec(),
            pos: 0,
        }));
        let mut demuxer = SccDemuxer::new();
        let header = demuxer.read_header(&mut io).unwrap();
        let mut packets = Vec::new();
        while let Ok(packet) = demuxer.read_packet(&mut io) {
            packets.push(packet);
        }
        (header, packets)
    }

    /// A pop-on caption line: RCL, PAC to row 15, text, EOC.
    const CAPTION_ONE: &str =
        "00:00:01:00\t9420 9420 94ae 94ae 94d0 94d0 c8e5 ecec ef2c 20f7 eff2 ec64 a120 942f";
    const ERASE_ONE: &str = "00:00:03:12\t942c 942c";

    #[test]
    fn demuxes_decoded_caption_text() {
        let input = format!("Scenarist_SCC V1.0\r\n\r\n{CAPTION_ONE}\r\n\r\n{ERASE_ONE}\r\n");
        let (header, packets) = demux(&input);
        assert_eq!(header.streams[0].codec_params.codec_id, CodecId::SubSrt);
        assert_eq!(header.streams[0].time_base, MS_TIME_BASE);
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].data.data(), b"Hello, world!");
        assert_eq!(packets[0].pts, 1_000);
        // Erased at 00:00:03:12 = 3 s + 12 * 33 ms.
        assert_eq!(packets[0].duration, 3_396 - 1_000);
        assert_eq!(header.streams[0].duration, 3_396);
    }

    #[test]
    fn a_caption_runs_until_the_next_one_starts() {
        let second = "00:00:05:00\t9420 9420 94ae 94ae 94d0 94d0 d3e5 e3ef 6e64 942f";
        let input = format!(
            "Scenarist_SCC V1.0\r\n\r\n{CAPTION_ONE}\r\n\r\n{second}\r\n\r\n00:00:07:00\t942c 942c\r\n"
        );
        let (_, packets) = demux(&input);
        assert_eq!(packets.len(), 2);
        assert_eq!(packets[0].data.data(), b"Hello, world!");
        assert_eq!((packets[0].pts, packets[0].duration), (1_000, 4_000));
        assert_eq!(packets[1].data.data(), b"Second");
        assert_eq!((packets[1].pts, packets[1].duration), (5_000, 2_000));
    }

    #[test]
    fn roll_up_captions_advance_on_carriage_return() {
        // Roll-up mode, PAC to the last row, then one line of text per
        // carriage return.
        let input = "Scenarist_SCC V1.0\r\n\r\n\
00:00:01:00\t9425 9425 94d0 94ad\r\n\r\n\
00:00:02:00\tece9 6ee5 20ef 6ee5 94ad\r\n\r\n\
00:00:03:00\tece9 6ee5 20f4 f7ef 94ad\r\n\r\n\
00:00:04:00\t942c 942c\r\n";
        let (_, packets) = demux(input);
        let texts: Vec<&[u8]> = packets.iter().map(|packet| packet.data.data()).collect();
        assert_eq!(
            texts,
            vec![
                b"line one".as_slice(),
                b"line one\nline two".as_slice(),
                b"line two".as_slice(),
            ]
        );
        // Matches FFmpeg's SCC -> SRT output for the same fixture.
        assert_eq!((packets[0].pts, packets[0].duration), (1_000, 1_000));
        assert_eq!((packets[1].pts, packets[1].duration), (2_000, 1_000));
        assert_eq!((packets[2].pts, packets[2].duration), (3_000, 1_000));
    }

    #[test]
    fn parses_timecodes() {
        assert_eq!(parse_timecode("00:00:01:00\t9420"), Some(1_000));
        assert_eq!(
            parse_timecode("01:02:03;04\t9420"),
            Some((3723) * 1000 + 132)
        );
        assert_eq!(parse_timecode("not a timecode"), None);
    }

    #[test]
    fn splits_lines_with_byte_offsets() {
        let lines = lines_with_pos("a\r\nb\rc\n");
        assert_eq!(lines, vec![(0, "a"), (3, "b"), (5, "c")]);
    }

    #[test]
    fn probe_recognizes_the_signature() {
        let factory = SccDemuxerFactory;
        assert_eq!(
            factory.probe(&ProbeData {
                filename: "subs.scc",
                buf: b"\r\nScenarist_SCC V1.0\r\n\r\n00:00:01:00\t9420\r\n",
            }),
            oxmpeg_format::demuxer::PROBE_SCORE_MAX
        );
        assert_eq!(
            factory.probe(&ProbeData {
                filename: "subs.scc",
                buf: b"1\n00:00:01,000 --> 00:00:02,000\nHi\n",
            }),
            0
        );
    }
}
