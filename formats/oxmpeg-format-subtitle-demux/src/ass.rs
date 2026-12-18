//! SSA/ASS demuxer, translated from FFmpeg's `libavformat/assdec.c`.

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::Packet;
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, PROBE_SCORE_MAX, ProbeData,
    SeekFlags, Stream,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;

use crate::CS_TIME_BASE;
use crate::queue::{RawEvent, SubtitleQueue};
use crate::text::{decode_file, has_extension, parse_int, read_all};

/// SSA/ASS demuxer, a port of FFmpeg's `ASSContext`.
pub struct AssDemuxer {
    queue: SubtitleQueue,
    /// Header text, handed to the stream as extradata.
    header: Vec<u8>,
}

impl AssDemuxer {
    pub fn new() -> Self {
        Self {
            queue: SubtitleQueue::from_events(Vec::new(), true),
            header: Vec::new(),
        }
    }

    /// Parse a decoded ASS document (`ass_read_header()`).
    ///
    /// Every line is either a dialogue (queued, with its read order and
    /// layer prepended) or header text (kept verbatim, including line
    /// breaks, and exposed as extradata).
    fn parse(&mut self, text: &str) {
        let mut events = Vec::new();
        let mut header = String::new();
        let mut readorder: u32 = 0;
        let mut offset = 0usize;

        // get_line(): a line ends at '\n' (kept) or at EOF; '\r' is data.
        for line in text.split_inclusive('\n') {
            let pos = offset as i64;
            offset += line.len();
            match read_dialogue(line, &mut readorder) {
                Some((start, duration, payload)) => events.push(RawEvent {
                    pos,
                    pts: start,
                    duration,
                    data: payload.into_bytes(),
                    side_data: Vec::new(),
                }),
                None => header.push_str(line),
            }
        }

        self.header = header.into_bytes();
        // keep_duplicates = 1: ASS tracks may legitimately repeat a line.
        self.queue = SubtitleQueue::from_events(events, true);
    }
}

impl Default for AssDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

/// Parse the fixed part of a `Dialogue:` line:
/// `Dialogue: <readorder>,<layer>,HH:MM:SS.cc,HH:MM:SS.cc,<rest>`.
///
/// Returns the start (centiseconds), duration and the payload
/// `"<readorder>,<layer>,<rest>"` with trailing line breaks stripped.
/// Non-positive durations are treated as non-events (returned as header
/// lines by the caller), like FFmpeg's `read_dialogue()`.
fn read_dialogue(line: &str, readorder: &mut u32) -> Option<(i64, i64, String)> {
    let bytes = line.as_bytes();
    bytes.strip_prefix(b"Dialogue:")?;

    // The space in sscanf's "Dialogue: %*[^,],%d..." format matches any run
    // of whitespace.
    let mut base = "Dialogue:".len();
    while bytes.get(base).is_some_and(|b| b.is_ascii_whitespace()) {
        base += 1;
    }

    // %*[^,],: at least one non-comma char, then the comma.
    let field = &bytes[base..];
    let comma = field.iter().position(|&b| b == b',')?;
    if comma == 0 {
        return None;
    }
    let mut i = base + comma + 1;

    let int = |i: &mut usize| -> Option<i64> {
        let (value, next) = parse_int(bytes, *i)?;
        *i = next;
        Some(value)
    };
    let expect = |i: &mut usize, byte: u8| -> Option<()> {
        if bytes.get(*i) == Some(&byte) {
            *i += 1;
            Some(())
        } else {
            None
        }
    };
    let skip_one = |i: &mut usize| -> Option<()> {
        if *i < bytes.len() {
            *i += 1;
            Some(())
        } else {
            None
        }
    };

    let hh1 = int(&mut i)?;
    expect(&mut i, b':')?;
    let mm1 = int(&mut i)?;
    expect(&mut i, b':')?;
    let ss1 = int(&mut i)?;
    skip_one(&mut i)?;
    let ms1 = int(&mut i)?;
    expect(&mut i, b',')?;
    let hh2 = int(&mut i)?;
    expect(&mut i, b':')?;
    let mm2 = int(&mut i)?;
    expect(&mut i, b':')?;
    let ss2 = int(&mut i)?;
    skip_one(&mut i)?;
    let ms2 = int(&mut i)?;
    expect(&mut i, b',')?;

    let start = (hh1 * 3600 + mm1 * 60 + ss1) * 100 + ms1;
    let end = (hh2 * 3600 + mm2 * 60 + ss2) * 100 + ms2;
    let duration = end - start;
    if duration <= 0 {
        return None;
    }

    // atoi(p + 10): the layer field, or 0 for the old "Marked=N" form.
    let layer = match parse_int(bytes, "Dialogue: ".len()) {
        Some((value, _)) => {
            i32::try_from(value).unwrap_or(if value < 0 { i32::MIN } else { i32::MAX })
        }
        None => 0,
    };

    let mut payload = format!("{},{},{}", *readorder, layer, &line[i..]);
    *readorder += 1;
    while payload.ends_with('\r') || payload.ends_with('\n') {
        payload.pop();
    }
    Some((start, duration, payload))
}

impl Demuxer for AssDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        let text = decode_file(&read_all(io)?);
        self.parse(&text);

        let mut params = CodecParameters::new(CodecId::SubSsa, MediaType::Subtitle);
        params.extradata = self.header.clone();
        let mut stream = Stream::new(0, params);
        stream.time_base = CS_TIME_BASE;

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

/// `ass_probe()`: after leading line breaks the input starts with
/// "[Script Info]".
pub(crate) fn probe_bytes(bytes: &[u8]) -> bool {
    let text = decode_file(bytes);
    let rest = text.trim_start_matches(['\r', '\n']);
    rest.as_bytes().starts_with(b"[Script Info]")
}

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
        if probe_bytes(data.buf) {
            PROBE_SCORE_MAX
        } else if has_extension(data.filename, &[".ass", ".ssa"]) {
            // FFmpeg's generic probe gives a matching extension score 1.
            1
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

    const SAMPLE: &[u8] = b"[Script Info]\nTitle: Test\n\n[Events]\n\
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n\
Dialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,Hello\n\
Comment: not an event\n\
Dialogue: 0,0:00:04.50,0:00:06.00,Default,,0,0,0,,Second\n";

    fn demux(data: &[u8]) -> (Vec<Stream>, Vec<Packet>) {
        let mut io = BufferedIo::new(Box::new(MemIo {
            data: data.to_vec(),
            pos: 0,
        }));
        let mut dmx = AssDemuxer::new();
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
    fn stream_carries_header_extradata() {
        let (streams, _) = demux(SAMPLE);
        assert_eq!(streams.len(), 1);
        assert_eq!(streams[0].codec_params.codec_id, CodecId::SubSsa);
        assert_eq!(streams[0].time_base, CS_TIME_BASE);
        let extradata = String::from_utf8_lossy(&streams[0].codec_params.extradata);
        assert!(extradata.starts_with("[Script Info]\nTitle: Test\n"));
        assert!(extradata.contains("Format: Layer, Start"));
        assert!(extradata.contains("Comment: not an event"));
        assert!(!extradata.contains("Dialogue:"));
    }

    #[test]
    fn dialogues_become_packets_with_centisecond_timestamps() {
        let (_, packets) = demux(SAMPLE);
        assert_eq!(packets.len(), 2);
        assert_eq!(packets[0].pts, 100);
        assert_eq!(packets[0].duration, 200);
        assert_eq!(packets[0].data.data(), b"0,0,Default,,0,0,0,,Hello");
        assert_eq!(packets[1].pts, 450);
        assert_eq!(packets[1].duration, 150);
        assert_eq!(packets[1].data.data(), b"1,0,Default,,0,0,0,,Second");
    }

    #[test]
    fn non_positive_durations_stay_in_the_header() {
        let data = b"[Script Info]\nDialogue: 0,0:00:02.00,0:00:01.00,Default,,0,0,0,,hidden\n\
[Events]\nDialogue: 0,0:00:03.00,0:00:04.00,Default,,0,0,0,,shown\n";
        let (streams, packets) = demux(data);
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].data.data(), b"0,0,Default,,0,0,0,,shown");
        let extradata = String::from_utf8_lossy(&streams[0].codec_params.extradata);
        assert!(extradata.contains("Dialogue: 0,0:00:02.00,0:00:01.00"));
    }

    #[test]
    fn marked_layer_form_parses() {
        let data = b"[Script Info]\nDialogue: Marked=0,0:00:01.00,0:00:02.00,Default,,0,0,0,,x\n";
        let (_, packets) = demux(data);
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].data.data(), b"0,0,Default,,0,0,0,,x");
    }

    #[test]
    fn probe_requires_script_info() {
        assert!(probe_bytes(b"[Script Info]\nTitle: x\n"));
        assert!(probe_bytes(b"\r\n\n[Script Info]\n"));
        assert!(!probe_bytes(b"[Events]\n"));
        assert!(!probe_bytes(b"WEBVTT\n"));
    }

    #[test]
    fn factory_registers_the_ass_demuxer() {
        let factory = oxmpeg_format::registry::find_demuxer_by_name("ass").expect("ass demuxer");
        assert_eq!(factory.descriptor().extensions, "ass,ssa");
        let probe = ProbeData {
            filename: "x.ass",
            buf: b"[Script Info]\n",
        };
        assert_eq!(factory.probe(&probe), PROBE_SCORE_MAX);
    }
}
