#![forbid(unsafe_code)]
//! Raw text subtitle demuxers: SubRip (SRT), WebVTT and ASS/SSA.
//!
//! Translated from FFmpeg's `libavformat/srtdec.c`,
//! `libavformat/webvttdec.c` and `libavformat/assdec.c`. Like the FFmpeg
//! demuxers, each one parses the whole file in `read_header()` into a
//! subtitle queue (`ff_subtitles_queue_*` in `subtitles.c`) and then
//! hands out packets one by one.
//!
//! Packet shapes follow FFmpeg's demuxers exactly, so packets can go
//! straight into the matching raw muxers (`oxmpeg-format-subtitle-mux`)
//! or, with the container adaptations the CLI applies, into Matroska:
//!
//! - SRT (`subrip`, time base 1/1000): payload is the bare cue text.
//!   X1/X2/Y1/Y2 positions become `SubtitlePosition` side data.
//! - WebVTT (`webvtt`, time base 1/1000): payload is the bare cue text;
//!   the cue identifier and settings travel as `WebvttIdentifier` /
//!   `WebvttSettings` side data.
//! - ASS (`ass`, time base 1/100): payload is
//!   `<readorder>,<layer>,<style,...,text>` with timing in the packet
//!   timestamps; every non-dialogue line is kept verbatim as the
//!   stream extradata (the ASS header).
//!
//! Every demuxer registers through `inventory` and probes by content,
//! mirroring the FFmpeg `read_probe` functions. Text decoding matches
//! `ff_text_init_*`: a UTF-8 BOM is stripped and UTF-16LE/BE input
//! (detected by BOM) is transcoded to UTF-8.

mod ass;
mod srt;
mod webvtt;

pub use ass::AssDemuxer;
pub use srt::SrtDemuxer;
pub use webvtt::WebVttDemuxer;

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::rational::Rational;
use oxmpeg_format::demuxer::{DemuxerHeader, SeekFlags, Stream};
use oxmpeg_format::io::BufferedIo;

/// Time base of the SubRip and WebVTT demuxers: milliseconds.
pub(crate) const MS_TIME_BASE: Rational = Rational::new(1, 1000);

/// Time base of the ASS demuxer: centiseconds.
pub(crate) const CS_TIME_BASE: Rational = Rational::new(1, 100);

/// Decode raw subtitle file bytes the way FFmpeg's text reader does:
/// strip a UTF-8 BOM, transcode UTF-16LE/BE (by BOM) to UTF-8, and pass
/// everything else through unchanged.
pub(crate) fn decode_text_bytes(bytes: &[u8]) -> Vec<u8> {
    if let Some(rest) = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
        return rest.to_vec();
    }
    let le = bytes.starts_with(&[0xFF, 0xFE]);
    let be = bytes.starts_with(&[0xFE, 0xFF]);
    if !le && !be {
        return bytes.to_vec();
    }
    let body = &bytes[2..];
    let mut units: Vec<u16> = Vec::with_capacity(body.len() / 2);
    let mut i = 0;
    while i + 1 < body.len() {
        let unit = if le {
            u16::from_le_bytes([body[i], body[i + 1]])
        } else {
            u16::from_be_bytes([body[i], body[i + 1]])
        };
        units.push(unit);
        i += 2;
    }
    String::from_utf16_lossy(&units).into_bytes()
}

/// Read the rest of `io` (the whole subtitle file) and decode it with
/// [`decode_text_bytes`].
pub(crate) fn read_all_text(io: &mut BufferedIo) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    loop {
        let chunk = io.read_up_to(8192)?;
        if chunk.is_empty() {
            break;
        }
        data.extend_from_slice(&chunk);
    }
    Ok(decode_text_bytes(&data))
}

/// One line of a subtitle file: the line without its terminator (and
/// without a trailing `\r`), plus the byte offset where the line
/// starts in the decoded input.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TextLine<'a> {
    pub text: &'a [u8],
    pub pos: i64,
}

/// Split `data` the way `ff_subtitles_read_line(tr, buf, max + 1)` does:
/// a line ends at `\r` or `\n`, all following `\r` bytes and one `\n`
/// are consumed, and a line longer than `max` bytes is cut at `max`
/// bytes (the remainder becomes the next line). Used by the SubRip
/// demuxer, whose C reader has a 4096-byte line buffer.
pub(crate) fn split_lines_capped(data: &[u8], max: usize) -> Vec<TextLine<'_>> {
    let mut lines = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        let start = pos;
        let mut end = pos;
        while end - start < max && end < data.len() {
            if data[end] == b'\r' || data[end] == b'\n' {
                break;
            }
            end += 1;
        }
        let mut next = end;
        while next < data.len() && data[next] == b'\r' {
            next += 1;
        }
        if next < data.len() && data[next] == b'\n' {
            next += 1;
        }
        lines.push(TextLine {
            text: &data[start..end],
            pos: start as i64,
        });
        // A line cut by the length limit did not reach a terminator; the
        // C reader leaves the remainder for the next call.
        pos = next.max(end);
        if pos == start {
            pos += 1;
        }
    }
    lines
}

/// Lossy view of a line for timestamp/keyword parsing. Payloads are
/// always kept as the original bytes; this is only for matching.
pub(crate) fn line_str(line: &[u8]) -> String {
    String::from_utf8_lossy(line).into_owned()
}

/// `strtol(s, &end, 10)` over bytes: skip leading whitespace, take an
/// optional sign and decimal digits. Returns the value and the number
/// of bytes consumed, or `None` when no digit follows.
pub(crate) fn parse_long_prefix(bytes: &[u8]) -> Option<(i64, usize)> {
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
        None
    } else {
        Some((if negative { -value } else { value }, i))
    }
}

/// `atoi(s)`: like [`parse_long_prefix`] but 0 when there are no digits.
pub(crate) fn atoi(bytes: &[u8]) -> i64 {
    parse_long_prefix(bytes).map_or(0, |(v, _)| v)
}

/// Minimal `sscanf`-style cursor over a line, for the timestamp
/// patterns the FFmpeg demuxers parse with `%d`/`%u` conversions.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Scanner<'a> {
    pub bytes: &'a [u8],
    pub pos: usize,
}

impl<'a> Scanner<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    /// `%d`/`%u`: skip whitespace, then parse an optionally signed
    /// decimal integer. Fails when no digit is present.
    pub fn int(&mut self) -> Option<i64> {
        let (value, consumed) = parse_long_prefix(&self.bytes[self.pos..])?;
        self.pos += consumed;
        Some(value)
    }

    /// An unsigned `%u` conversion: a leading `-` wraps like C, which
    /// only differs from [`Scanner::int`] for negative input that the
    /// valid formats never contain.
    pub fn uint(&mut self) -> Option<i64> {
        self.int()
    }

    /// A literal byte in the format string (matches exactly; unlike a
    /// whitespace directive it does not skip input whitespace).
    pub fn chr(&mut self, expected: u8) -> bool {
        if self.pos < self.bytes.len() && self.bytes[self.pos] == expected {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    /// `%*1[,.]`: consume exactly one byte from the set.
    pub fn one_of(&mut self, set: &[u8]) -> bool {
        if self.pos < self.bytes.len() && set.contains(&self.bytes[self.pos]) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    /// A whitespace directive in the format string: skip zero or more
    /// whitespace bytes.
    pub fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(
                self.bytes[self.pos],
                b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c
            )
        {
            self.pos += 1;
        }
    }

    pub fn remaining(&self) -> &'a [u8] {
        &self.bytes[self.pos..]
    }
}

/// The subtitle packet queue (`FFDemuxSubtitlesQueue`): packets are
/// collected during header parsing, finalized once, then handed out
/// in file order. `finalize` fills negative durations from the next
/// packet and drops consecutive duplicates unless duplicates are
/// kept (ASS sets `keep_duplicates = 1` in FFmpeg).
#[derive(Debug, Default)]
pub(crate) struct SubtitleQueue {
    packets: Vec<Packet>,
    index: usize,
}

impl SubtitleQueue {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, packet: Packet) {
        self.packets.push(packet);
    }

    pub fn packets(&self) -> &[Packet] {
        &self.packets
    }

    pub fn finalize(&mut self, keep_duplicates: bool) {
        // ff_subtitles_queue_finalize() qsorts by pts and then file position
        // (SUB_SORT_TS_POS is the default order) before filling durations.
        self.packets.sort_by_key(|packet| (packet.pts, packet.pos));
        for i in 0..self.packets.len() {
            if self.packets[i].duration < 0
                && let Some(next) = self.packets.get(i + 1)
            {
                // The C code compares the unsigned difference against
                // INT64_MAX and only then subtracts.
                let delta = (next.pts as u64).wrapping_sub(self.packets[i].pts as u64);
                if delta <= i64::MAX as u64 {
                    self.packets[i].duration = next.pts.wrapping_sub(self.packets[i].pts);
                }
            }
        }
        if !keep_duplicates {
            let mut deduped: Vec<Packet> = Vec::with_capacity(self.packets.len());
            for packet in self.packets.drain(..) {
                let dup = deduped.last().is_some_and(|last: &Packet| {
                    packet.pts == last.pts
                        && packet.duration == last.duration
                        && packet.data.data() == last.data.data()
                });
                if !dup {
                    deduped.push(packet);
                }
            }
            self.packets = deduped;
        }
    }

    /// Next packet in file order, or `Error::Eof` past the end
    /// (`ff_subtitles_queue_read_packet`).
    pub fn read_packet(&mut self) -> Result<Packet> {
        let packet = self.packets.get(self.index).cloned().ok_or(Error::Eof)?;
        self.index += 1;
        Ok(packet)
    }

    /// Seek to the cue at or before `timestamp` (in stream time-base
    /// units), backing up over overlapping earlier cues like
    /// `ff_subtitles_queue_seek`.
    pub fn seek(&mut self, timestamp: i64, flags: SeekFlags) -> Result<()> {
        if self.packets.is_empty() {
            return Err(Error::InvalidData);
        }
        if flags.contains(SeekFlags::BYTE) {
            return Err(Error::InvalidData);
        }
        if flags.contains(SeekFlags::FRAME) {
            let idx = usize::try_from(timestamp).map_err(|_| Error::InvalidData)?;
            if idx >= self.packets.len() {
                return Err(Error::InvalidData);
            }
            self.index = idx;
            return Ok(());
        }
        // `search_sub_ts`: last packet with pts <= timestamp.
        let count_le = self.packets.partition_point(|p| p.pts <= timestamp);
        let mut idx = count_le.saturating_sub(1);
        let selected = self.packets[idx].pts;
        while idx > 0 {
            let prev = &self.packets[idx - 1];
            if prev.duration > 0 && prev.pts > selected.saturating_sub(prev.duration) {
                idx -= 1;
            } else {
                break;
            }
        }
        self.index = idx;
        Ok(())
    }
}

/// Build the single subtitle stream of these demuxers. Both the
/// stream and its codec parameters carry the time base: decoders in
/// `oxmpeg-codec` take their packet timestamp base from
/// `CodecParameters.time_base`, so leaving it unset would make them
/// read millisecond/centisecond timestamps as microseconds.
pub(crate) fn subtitle_stream(codec_id: CodecId, time_base: Rational, extradata: &[u8]) -> Stream {
    let mut params = CodecParameters::new(codec_id, MediaType::Subtitle);
    params.extradata = extradata.to_vec();
    params.time_base = time_base;
    let mut stream = Stream::new(0, params);
    stream.time_base = time_base;
    stream
}

/// Header result shared by all three demuxers: one subtitle stream,
/// duration from the last cue end converted to microseconds
/// (`AV_TIME_BASE` units, the `DemuxerHeader::duration` convention).
pub(crate) fn demuxer_header(stream: Stream, queue: &SubtitleQueue, tb: Rational) -> DemuxerHeader {
    let duration_us = queue
        .packets()
        .last()
        .map(|last| {
            let end = last.pts.saturating_add(last.duration.max(0));
            oxmpeg_core::rational::rescale_q(end, tb, Rational::new(1, 1_000_000))
        })
        .unwrap_or(0);
    let mut stream = stream;
    if let Some(last) = queue.packets().last() {
        stream.duration = last.pts.saturating_add(last.duration.max(0));
        stream.nb_frames = queue.packets().len() as i64;
    }
    DemuxerHeader {
        streams: vec![stream],
        metadata: Default::default(),
        duration: duration_us,
        start_time: 0,
        chapters: Vec::new(),
        programs: Vec::new(),
    }
}

/// A demuxed subtitle packet: keyframe flag set (the FFmpeg subtitle
/// queue marks every packet `AV_PKT_FLAG_KEY`), `dts == pts`.
pub(crate) fn subtitle_packet(data: &[u8], pts: i64, duration: i64, pos: i64) -> Packet {
    let mut packet = Packet::from_slice(data);
    packet.pts = pts;
    packet.dts = pts;
    packet.duration = duration;
    packet.pos = pos;
    packet.stream_index = 0;
    packet.flags = PacketFlags::KEY;
    packet
}

#[cfg(test)]
pub(crate) mod test_support {
    use std::io::SeekFrom;
    use std::sync::Arc;

    use oxmpeg_core::error::{Error, Result};
    use oxmpeg_core::packet::Packet;
    use oxmpeg_format::demuxer::Demuxer;
    use oxmpeg_format::io::{BufferedIo, IoContext};

    /// In-memory input over a fixed byte slice.
    pub struct MemoryIo {
        data: Arc<Vec<u8>>,
        pos: usize,
    }

    impl MemoryIo {
        pub fn new(data: Vec<u8>) -> Self {
            Self {
                data: Arc::new(data),
                pos: 0,
            }
        }
    }

    impl IoContext for MemoryIo {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
            let remaining = self.data.len().saturating_sub(self.pos);
            let n = buf.len().min(remaining);
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }

        fn write(&mut self, _buf: &[u8]) -> Result<usize> {
            Err(Error::InvalidData)
        }

        fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
            let new_pos = match pos {
                SeekFrom::Start(p) => p as i64,
                SeekFrom::End(off) => self.data.len() as i64 + off,
                SeekFrom::Current(off) => self.pos as i64 + off,
            };
            self.pos = new_pos.max(0) as usize;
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

    /// Run a demuxer over `bytes` to EOF, returning its header plus
    /// every packet.
    pub fn demux_all(
        demuxer: &mut dyn Demuxer,
        bytes: &[u8],
    ) -> (oxmpeg_format::demuxer::DemuxerHeader, Vec<Packet>) {
        let mut io = BufferedIo::new(Box::new(MemoryIo::new(bytes.to_vec())));
        let header = demuxer.read_header(&mut io).unwrap();
        let mut packets = Vec::new();
        loop {
            match demuxer.read_packet(&mut io) {
                Ok(packet) => packets.push(packet),
                Err(Error::Eof) => break,
                Err(e) => panic!("read_packet: {e:?}"),
            }
        }
        (header, packets)
    }
}
#[cfg(test)]
mod tests {
    use super::split_lines_capped;

    fn texts(data: &[u8], max: usize) -> Vec<Vec<u8>> {
        split_lines_capped(data, max)
            .iter()
            .map(|line| line.text.to_vec())
            .collect()
    }

    #[test]
    fn capped_line_split_matches_ffmpeg_reader() {
        // Short lines: \n separated, trailing \r dropped, no extra empty line.
        assert_eq!(
            texts(b"a\r\nb\nc", 10),
            vec![b"a".to_vec(), b"b".to_vec(), b"c".to_vec()]
        );
        // A line longer than the cap is cut; the rest becomes the next line.
        assert_eq!(texts(b"abcdef", 3), vec![b"abc".to_vec(), b"def".to_vec()]);
        // A lone \r terminates a line like the C reader.
        assert_eq!(texts(b"x\ry", 10), vec![b"x".to_vec(), b"y".to_vec()]);
        // Empty lines between terminators are kept.
        assert_eq!(
            texts(b"a\n\nb\n", 10),
            vec![b"a".to_vec(), b"".to_vec(), b"b".to_vec()]
        );
    }
}
