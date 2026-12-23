//! EBU STL (Subtitling exchange format) demuxer.
//!
//! EBU Tech 3264 is a binary exchange format: a 1024-byte General Subtitle
//! Information (GSI) block followed by 128-byte Text and Timing Information
//! (TTI) blocks. The GSI carries the Disk Format Code (frame rate), the
//! Display Standard Code and the Character Code Table; each TTI carries a
//! time code in/out, a comment flag and a 112-byte text field in the GSI's
//! character table.
//!
//! FFmpeg's `libavformat/stldec.c` is the unrelated Spruce *text* format, so
//! there is no C demuxer to translate: this parser follows the EBU
//! specification directly. Packets are plain text and the stream time base
//! is `1 / frame rate` (25 or 30 fps), which keeps the frame-accurate time
//! codes exact instead of rounding them to milliseconds.
//!
//! The text field is decoded with the GSI's Character Code Table: ISO 6937-2
//! (the EBU Latin table, with combining diacritics) or ISO 8859-1 as the
//! fallback for the tables this demuxer does not translate. EBU control
//! codes (`0x80`-`0x85`, the fill byte `0x8F` and the other C1 codes) are
//! stripped, and `0x8A` becomes a line break like in the teletext display.

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::rational::Rational;
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, PROBE_SCORE_MAX, ProbeData,
    SeekFlags, Stream,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;

use crate::queue::{RawEvent, SubtitleQueue};
use crate::text::{has_extension, read_all};

/// Size of the GSI block.
pub const GSI_SIZE: usize = 1024;

/// Size of one TTI block.
pub const TTI_SIZE: usize = 128;

/// Size of the text field inside a TTI block.
const TEXT_FIELD_SIZE: usize = 112;

/// Disk Format Code offset inside the GSI block.
const GSI_DFC: usize = 3;
/// Display Standard Code offset inside the GSI block.
const GSI_DSC: usize = 11;
/// Character Code Table offset inside the GSI block.
const GSI_CCT: usize = 12;

/// Frame rate assumed when the Disk Format Code has no valid rate.
const DEFAULT_FRAME_RATE: u32 = 25;

/// Time base denominator is the frame rate; the numerator is one frame.
const AV_TIME_BASE: i64 = 1_000_000;

/// EBU STL demuxer: one GSI block, then TTI blocks grouped into subtitles.
pub struct StlDemuxer {
    queue: SubtitleQueue,
}

impl StlDemuxer {
    pub fn new() -> Self {
        Self {
            queue: SubtitleQueue::from_events(Vec::new(), false),
        }
    }

    /// Parse the GSI block and every TTI block into the packet queue.
    ///
    /// Returns the end of the last subtitle in frames (the largest TCO), for
    /// the stream duration.
    fn parse(&mut self, data: &[u8], gsi: &Gsi) -> i64 {
        let mut events = Vec::new();
        let mut last_end = 0i64;
        // Extension blocks of one subtitle share SGN/SN and TCI; a new key
        // or a new TCI starts the next subtitle even without an EBN 0xFF.
        let mut pending: Option<Pending> = None;

        for (index, block) in data[GSI_SIZE..].chunks_exact(TTI_SIZE).enumerate() {
            let pos = (GSI_SIZE + index * TTI_SIZE) as i64;
            let tti = Tti::parse(block, gsi.frame_rate);

            // 0xFE is a user-data block; comment TTIs carry no subtitle.
            if tti.ebn == 0xFE || tti.comment {
                continue;
            }
            last_end = last_end.max(tti.tco);

            if pending
                .as_ref()
                .is_some_and(|p| p.sgn != tti.sgn || p.sn != tti.sn || p.pts != tti.tci)
                && let Some(p) = pending.take()
            {
                p.finish(gsi, &mut events);
            }

            {
                let p = pending.get_or_insert_with(|| Pending::new(pos, &tti));
                p.text.extend_from_slice(tti.text);
            }

            // EBN 0xFF marks the last extension block of a subtitle.
            if tti.ebn == 0xFF
                && let Some(p) = pending.take()
            {
                p.finish(gsi, &mut events);
            }
        }

        if let Some(p) = pending.take() {
            p.finish(gsi, &mut events);
        }

        self.queue = SubtitleQueue::from_events(events, false);
        last_end
    }
}

impl Default for StlDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl Demuxer for StlDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        let data = read_all(io)?;
        if data.len() < GSI_SIZE {
            return Err(Error::InvalidData);
        }
        let gsi = Gsi::parse(&data[..GSI_SIZE]);
        let end_frames = self.parse(&data, &gsi);

        let params = CodecParameters::new(CodecId::SubText, MediaType::Subtitle);
        let mut stream = Stream::new(0, params);
        stream.time_base = Rational::new(1, gsi.frame_rate as i32);

        let mut metadata = Metadata::new();
        metadata.set("display_standard", gsi.display_standard_name());
        metadata.set("character_code_table", gsi.charset.name());

        Ok(DemuxerHeader {
            streams: vec![stream],
            metadata,
            // DemuxerHeader times are in AV_TIME_BASE units.
            duration: end_frames * AV_TIME_BASE / i64::from(gsi.frame_rate),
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

/// One subtitle being assembled from its TTI extension blocks.
struct Pending {
    sgn: u8,
    sn: u16,
    pos: i64,
    pts: i64,
    tco: i64,
    text: Vec<u8>,
}

impl Pending {
    fn new(pos: i64, tti: &Tti<'_>) -> Self {
        Self {
            sgn: tti.sgn,
            sn: tti.sn,
            pos,
            pts: tti.tci,
            tco: tti.tco,
            text: Vec::with_capacity(TEXT_FIELD_SIZE),
        }
    }

    /// Decode the text and queue the event. A TCO that does not advance
    /// leaves the duration unset, so the queue fills it from the next event.
    fn finish(self, gsi: &Gsi, events: &mut Vec<RawEvent>) {
        let decoded = decode_text(&self.text, gsi.charset);
        let text = decoded.trim_end();
        if text.is_empty() {
            return;
        }
        let duration = if self.tco > self.pts {
            self.tco - self.pts
        } else {
            -1
        };
        events.push(RawEvent {
            pos: self.pos,
            pts: self.pts,
            duration,
            data: text.as_bytes().to_vec(),
            side_data: Vec::new(),
        });
    }
}

/// General Subtitle Information: the fields this demuxer uses.
struct Gsi {
    /// Frames per second, from the Disk Format Code (`STL25.01`).
    frame_rate: u32,
    /// Display Standard Code: open subtitling or teletext level 1/2.
    display_standard: u8,
    /// Character table of the TTI text fields.
    charset: Charset,
}

impl Gsi {
    fn parse(block: &[u8]) -> Self {
        Self {
            frame_rate: parse_frame_rate(block.get(GSI_DFC..GSI_DFC + 8).unwrap_or_default()),
            display_standard: block.get(GSI_DSC).copied().unwrap_or(b'0'),
            charset: Charset::from_cct(block.get(GSI_CCT..GSI_CCT + 2).unwrap_or_default()),
        }
    }

    fn display_standard_name(&self) -> &'static str {
        match self.display_standard {
            b'0' => "open_subtitling",
            b'1' => "teletext_level_1",
            b'2' => "teletext_level_2",
            _ => "unknown",
        }
    }
}

/// Character code table of the text field (GSI `CCT`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Charset {
    /// ISO 6937-2 (`CCT` "00"): the EBU Latin table with combining marks.
    Iso6937,
    /// ISO 8859-1, the fallback for tables this demuxer does not translate.
    Latin1,
}

impl Charset {
    fn from_cct(cct: &[u8]) -> Self {
        if cct.starts_with(b"00") {
            Self::Iso6937
        } else {
            Self::Latin1
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Iso6937 => "ISO 6937",
            Self::Latin1 => "ISO 8859-1",
        }
    }
}

/// One Text and Timing Information block.
struct Tti<'a> {
    /// Subtitle group number.
    sgn: u8,
    /// Subtitle number inside the group.
    sn: u16,
    /// Extension block number; 0xFE is user data, 0xFF the last block.
    ebn: u8,
    /// Time code in, in frames.
    tci: i64,
    /// Time code out, in frames.
    tco: i64,
    /// Comment flag: the block is a comment, not a subtitle.
    comment: bool,
    /// Text field, 112 bytes in the GSI character table.
    text: &'a [u8],
}

impl<'a> Tti<'a> {
    fn parse(block: &'a [u8], frame_rate: u32) -> Self {
        Self {
            sgn: block.first().copied().unwrap_or(0),
            sn: u16::from_be_bytes([
                block.get(1).copied().unwrap_or(0),
                block.get(2).copied().unwrap_or(0),
            ]),
            ebn: block.get(3).copied().unwrap_or(0),
            tci: read_timecode(block.get(5..9).unwrap_or_default(), frame_rate),
            tco: read_timecode(block.get(9..13).unwrap_or_default(), frame_rate),
            comment: block.get(15).is_some_and(|&flags| flags & 0x01 != 0),
            text: block.get(16..16 + TEXT_FIELD_SIZE).unwrap_or_default(),
        }
    }
}

/// Frame rate from the Disk Format Code (`STL25.01` / `STL30.01`).
fn parse_frame_rate(dfc: &[u8]) -> u32 {
    let (Some(&tens), Some(&units)) = (dfc.get(3), dfc.get(4)) else {
        return DEFAULT_FRAME_RATE;
    };
    if !tens.is_ascii_digit() || !units.is_ascii_digit() {
        return DEFAULT_FRAME_RATE;
    }
    let rate = u32::from(tens - b'0') * 10 + u32::from(units - b'0');
    if rate > 0 { rate } else { DEFAULT_FRAME_RATE }
}

/// Time code in frames from four binary bytes (`hh mm ss ff`).
fn read_timecode(tc: &[u8], frame_rate: u32) -> i64 {
    let byte = |i: usize| i64::from(tc.get(i).copied().unwrap_or(0));
    let seconds = (byte(0) * 60 + byte(1)) * 60 + byte(2);
    seconds * i64::from(frame_rate) + byte(3)
}

/// Decode a text field into plain text.
///
/// C1 control bytes are dropped (`0x8A` becomes a line break), and the rest
/// goes through the character table. ISO 6937 accented characters come out
/// as a base letter plus its combining mark (NFD), which is the same text in
/// a normalized form.
fn decode_text(field: &[u8], charset: Charset) -> String {
    let mut out = String::with_capacity(field.len());
    let mut pending: Option<(char, char)> = None;

    for &byte in field {
        match byte {
            // NUL pads the text field after the payload.
            0x00 => {}
            // New line in the teletext text field.
            0x8A => {
                out.push('\n');
                pending = None;
            }
            // EBU control codes (0x80-0x85 and the other C1 codes), the
            // fill byte 0x8F and stray C0/DEL controls carry no text.
            0x01..=0x1F | 0x7F | 0x80..=0x9F => pending = None,
            0x20..=0x7E => push_char(&mut out, &mut pending, char::from(byte)),
            0xA0..=0xFF => match charset {
                Charset::Latin1 => push_char(&mut out, &mut pending, char::from(byte)),
                Charset::Iso6937 => {
                    if let Some(diacritic) = iso6937_diacritic(byte) {
                        pending = Some(diacritic);
                    } else if let Some(&c) = ISO6937_HIGH.get(usize::from(byte - 0xA0))
                        && c != '\0'
                    {
                        push_char(&mut out, &mut pending, c);
                    }
                }
            },
        }
    }
    out
}

/// Append a base character, applying a pending ISO 6937 diacritic.
fn push_char(out: &mut String, pending: &mut Option<(char, char)>, c: char) {
    match pending.take() {
        // A mark on a space is the spacing (standalone) diacritic.
        Some((_, spacing)) if c == ' ' => out.push(spacing),
        Some((combining, _)) => {
            out.push(c);
            out.push(combining);
        }
        None => out.push(c),
    }
}

/// ISO 6937 diacritic byte to (combining mark, spacing form).
/// 0xC0, 0xC9 and 0xCC are reserved.
fn iso6937_diacritic(byte: u8) -> Option<(char, char)> {
    Some(match byte {
        0xC1 => ('\u{300}', '`'),       // grave
        0xC2 => ('\u{301}', '\u{B4}'),  // acute
        0xC3 => ('\u{302}', '^'),       // circumflex
        0xC4 => ('\u{303}', '~'),       // tilde
        0xC5 => ('\u{304}', '\u{AF}'),  // macron
        0xC6 => ('\u{306}', '\u{2D8}'), // breve
        0xC7 => ('\u{307}', '\u{2D9}'), // dot above
        0xC8 => ('\u{308}', '\u{A8}'),  // diaeresis
        0xCA => ('\u{30A}', '\u{2DA}'), // ring above
        0xCB => ('\u{327}', '\u{B8}'),  // cedilla
        0xCD => ('\u{30B}', '\u{2DD}'), // double acute
        0xCE => ('\u{328}', '\u{2DB}'), // ogonek
        0xCF => ('\u{30C}', '\u{2C7}'), // caron
        _ => return None,
    })
}

/// ISO 6937-2 characters for bytes `0xA0..=0xFF` (index = byte - 0xA0).
///
/// NUL marks a reserved code, and `0xC1`-`0xCF` are diacritics handled by
/// [`iso6937_diacritic()`]. The table matches the ISO 6937 converter shipped
/// with glibc.
const ISO6937_HIGH: [char; 96] = [
    /* 0xA0 */ '\u{A0}', '\u{A1}', '\u{A2}', '\u{A3}', '\0', '\u{A5}', /* 0xA6 */ '\0',
    '\u{A7}', '\u{A4}', '\u{2018}', '\u{201C}', '\u{AB}', /* 0xAC */ '\u{2190}', '\u{2191}',
    '\u{2192}', '\u{2193}', '\u{B0}', '\u{B1}', /* 0xB2 */ '\u{B2}', '\u{B3}', '\u{D7}',
    '\u{B5}', '\u{B6}', '\u{B7}', /* 0xB8 */ '\u{F7}', '\u{2019}', '\u{201D}', '\u{BB}',
    '\u{BC}', '\u{BD}', /* 0xBE */ '\u{BE}', '\u{BF}', '\0', '\0', '\0', '\0',
    /* 0xC4 */ '\0', '\0', '\0', '\0', '\0', '\0', /* 0xCA */ '\0', '\0', '\0', '\0',
    '\0', '\0', /* 0xD0 */ '\u{2014}', '\u{B9}', '\u{AE}', '\u{A9}', '\u{2122}', '\u{266A}',
    /* 0xD6 */ '\u{AC}', '\u{A6}', '\0', '\0', '\0', '\0', /* 0xDC */ '\u{215B}',
    '\u{215C}', '\u{215D}', '\u{215E}', '\u{2126}', '\u{C6}', /* 0xE2 */ '\u{D0}', '\u{AA}',
    '\u{126}', '\0', '\u{132}', '\u{13F}', /* 0xE8 */ '\u{141}', '\u{D8}', '\u{152}',
    '\u{BA}', '\u{DE}', '\u{166}', /* 0xEE */ '\u{14A}', '\u{149}', '\u{138}', '\u{E6}',
    '\u{111}', '\u{F0}', /* 0xF4 */ '\u{127}', '\u{131}', '\u{133}', '\u{140}', '\u{142}',
    '\u{F8}', /* 0xFA */ '\u{153}', '\u{DF}', '\u{FE}', '\u{167}', '\u{14B}', '\u{AD}',
];

/// Binary magic of an EBU STL file: a GSI block whose Disk Format Code is
/// `STL<rate>.01`, with a plausible code page number, display standard and
/// character code table.
pub(crate) fn probe_bytes(bytes: &[u8]) -> bool {
    let Some(gsi) = bytes.get(..GSI_SIZE) else {
        return false;
    };
    let dfc = &gsi[GSI_DFC..GSI_DFC + 8];
    dfc.starts_with(b"STL")
        && dfc
            .get(3..5)
            .is_some_and(|digits| digits.iter().all(u8::is_ascii_digit))
        && gsi[..3].iter().all(|b| b.is_ascii_digit() || *b == b' ')
        && matches!(gsi[GSI_DSC], b'0'..=b'2')
        && gsi[GSI_CCT..GSI_CCT + 2].iter().all(u8::is_ascii_digit)
}

struct StlDemuxerFactory;

impl DemuxerFactory for StlDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "stl",
            long_name: "EBU STL subtitle",
            extensions: "stl",
            mime_types: "",
            flags: InputFormatFlags::empty(),
            priority: 100,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        if probe_bytes(data.buf) {
            PROBE_SCORE_MAX
        } else if has_extension(data.filename, &[".stl"]) {
            // FFmpeg's generic probe gives a matching extension score 1.
            1
        } else {
            0
        }
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(StlDemuxer::new()))
    }
}

inventory::submit!(&StlDemuxerFactory as &dyn DemuxerFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::MemoryIo;

    /// GSI block with a frame rate, character table and display standard.
    fn gsi_block(frame_rate: u8, cct: &[u8; 2]) -> Vec<u8> {
        let mut gsi = vec![b' '; GSI_SIZE];
        gsi[0..3].copy_from_slice(b"850");
        gsi[3..11].copy_from_slice(format!("STL{frame_rate:02}.01").as_bytes());
        gsi[11] = b'1'; // teletext level 1
        gsi[12..14].copy_from_slice(cct);
        gsi[14..16].copy_from_slice(b"0F");
        gsi
    }

    /// One TTI block, text padded with the EBU fill byte.
    fn tti_block(sn: u16, ebn: u8, tci: [u8; 4], tco: [u8; 4], text: &[u8]) -> Vec<u8> {
        let mut tti = vec![0u8; TTI_SIZE];
        tti[1..3].copy_from_slice(&sn.to_be_bytes());
        tti[3] = ebn;
        tti[5..9].copy_from_slice(&tci);
        tti[9..13].copy_from_slice(&tco);
        tti[13] = 20; // vertical position
        tti[16..16 + text.len()].copy_from_slice(text);
        tti[16 + text.len()..].fill(0x8F);
        tti
    }

    fn stl_file(gsi: Vec<u8>, blocks: &[Vec<u8>]) -> Vec<u8> {
        let mut data = gsi;
        for block in blocks {
            data.extend_from_slice(block);
        }
        data
    }

    fn demux(data: &[u8]) -> Result<(DemuxerHeader, Vec<Packet>)> {
        let mut io = BufferedIo::new(Box::new(MemoryIo {
            data: data.to_vec(),
            pos: 0,
        }));
        let mut demuxer = StlDemuxer::new();
        let header = demuxer.read_header(&mut io)?;
        let mut packets = Vec::new();
        loop {
            match demuxer.read_packet(&mut io) {
                Ok(packet) => packets.push(packet),
                Err(Error::Eof) => break,
                Err(e) => return Err(e),
            }
        }
        Ok((header, packets))
    }

    fn cues(packets: &[Packet]) -> Vec<(i64, i64, &str)> {
        packets
            .iter()
            .map(|packet| {
                (
                    packet.pts,
                    packet.duration,
                    std::str::from_utf8(packet.data.data()).unwrap(),
                )
            })
            .collect()
    }

    #[test]
    fn two_captions_with_pts_duration_and_text() {
        let data = stl_file(
            gsi_block(25, b"00"),
            &[
                tti_block(1, 0xFF, [0, 0, 1, 0], [0, 0, 3, 0], b"Hello"),
                tti_block(
                    2,
                    0xFF,
                    [0, 0, 4, 0],
                    [0, 0, 5, 12],
                    // 0x8A is a line break, 0x80/0x85 are control codes.
                    b"World\x8A\x80line\x85 two",
                ),
            ],
        );
        let (header, packets) = demux(&data).unwrap();

        assert_eq!(header.streams.len(), 1);
        assert_eq!(header.streams[0].codec_params.codec_id, CodecId::SubText);
        assert_eq!(
            header.streams[0].codec_params.media_type,
            MediaType::Subtitle
        );
        assert_eq!(header.streams[0].time_base, Rational::new(1, 25));
        assert_eq!(
            header.metadata.get("display_standard"),
            Some("teletext_level_1")
        );
        assert_eq!(
            header.metadata.get("character_code_table"),
            Some("ISO 6937")
        );
        // 137 frames at 25 fps.
        assert_eq!(header.duration, 5_480_000);

        assert_eq!(
            cues(&packets),
            vec![(25, 50, "Hello"), (100, 37, "World\nline two")]
        );
    }

    #[test]
    fn thirty_fps_time_base() {
        let data = stl_file(
            gsi_block(30, b"00"),
            &[tti_block(1, 0xFF, [0, 0, 2, 15], [0, 0, 3, 0], b"x")],
        );
        let (header, packets) = demux(&data).unwrap();
        assert_eq!(header.streams[0].time_base, Rational::new(1, 30));
        assert_eq!(cues(&packets), vec![(75, 15, "x")]);
    }

    #[test]
    fn extension_blocks_are_joined() {
        let data = stl_file(
            gsi_block(25, b"00"),
            &[
                // Same subtitle, split over two TTI blocks.
                tti_block(7, 0, [0, 0, 1, 0], [0, 0, 2, 0], b"Hello "),
                tti_block(7, 0xFF, [0, 0, 1, 0], [0, 0, 2, 0], b"World"),
            ],
        );
        let (_, packets) = demux(&data).unwrap();
        assert_eq!(cues(&packets), vec![(25, 25, "Hello World")]);
    }

    #[test]
    fn missing_tco_takes_duration_from_the_next_event() {
        let data = stl_file(
            gsi_block(25, b"00"),
            &[
                // Zero-length TCO: the queue fills from the next TCI.
                tti_block(1, 0xFF, [0, 0, 1, 0], [0, 0, 1, 0], b"first"),
                tti_block(2, 0xFF, [0, 0, 3, 0], [0, 0, 4, 0], b"second"),
            ],
        );
        let (_, packets) = demux(&data).unwrap();
        assert_eq!(cues(&packets), vec![(25, 50, "first"), (75, 25, "second")]);
    }

    #[test]
    fn comments_user_data_and_empty_text_are_skipped() {
        let mut comment = tti_block(1, 0xFF, [0, 0, 1, 0], [0, 0, 2, 0], b"note");
        comment[15] = 1; // comment flag
        let data = stl_file(
            gsi_block(25, b"00"),
            &[
                tti_block(1, 0xFF, [0, 0, 1, 0], [0, 0, 2, 0], b"kept"),
                comment,
                tti_block(2, 0xFE, [0, 0, 3, 0], [0, 0, 4, 0], b"user data"),
                tti_block(3, 0xFF, [0, 0, 5, 0], [0, 0, 6, 0], b""),
            ],
        );
        let (_, packets) = demux(&data).unwrap();
        assert_eq!(cues(&packets), vec![(25, 25, "kept")]);
    }

    #[test]
    fn repeated_subtitle_number_starts_a_new_event_on_new_tci() {
        let data = stl_file(
            gsi_block(25, b"00"),
            &[
                tti_block(0, 0, [0, 0, 1, 0], [0, 0, 2, 0], b"one"),
                tti_block(0, 0, [0, 0, 3, 0], [0, 0, 4, 0], b"two"),
            ],
        );
        let (_, packets) = demux(&data).unwrap();
        assert_eq!(cues(&packets), vec![(25, 25, "one"), (75, 25, "two")]);
    }

    #[test]
    fn iso6937_decodes_special_characters_and_diacritics() {
        // 0xA4 is reserved, 0xE9 is Ø, 0xC2 0x41 is A with acute.
        let text = [0xC2, b'A', 0xC8, b'o', 0xE9, 0xA4, 0xFF];
        assert_eq!(
            decode_text(&text, Charset::Iso6937),
            "A\u{301}o\u{308}Ø\u{AD}"
        );
        // A diacritic followed by a space is the spacing mark.
        assert_eq!(decode_text(&[0xC2, b' '], Charset::Iso6937), "\u{B4}");
    }

    #[test]
    fn latin1_table_decodes_high_bytes_directly() {
        assert_eq!(
            decode_text(&[b'c', b'a', b'f', 0xE9], Charset::Latin1),
            "café"
        );
    }

    #[test]
    fn probe_accepts_ebu_stl_magic_only() {
        let gsi = gsi_block(25, b"00");
        assert!(probe_bytes(&stl_file(gsi.clone(), &[])));

        // Too short.
        assert!(!probe_bytes(&gsi[..GSI_SIZE - 1]));
        // Wrong Disk Format Code.
        let mut bad = gsi.clone();
        bad[3..11].copy_from_slice(b"STLxx.01");
        assert!(!probe_bytes(&stl_file(bad, &[])));
        // Text file (FFmpeg's Spruce STL looks like this).
        assert!(!probe_bytes(b"00:00:01:00 , 00:00:02:00 , Hello\n"));
    }

    #[test]
    fn descriptor_falls_back_to_the_extension() {
        let factory = StlDemuxerFactory;
        let data = b"not an ebu stl file";
        assert_eq!(
            factory.probe(&ProbeData {
                filename: "subs.stl",
                buf: data,
            }),
            1
        );
        assert_eq!(
            factory.probe(&ProbeData {
                filename: "subs.bin",
                buf: data,
            }),
            0
        );
        assert_eq!(factory.descriptor().name, "stl");
        assert_eq!(factory.descriptor().extensions, "stl");
    }

    #[test]
    fn short_input_is_rejected() {
        assert!(matches!(demux(b"short"), Err(Error::InvalidData)));
    }
}
