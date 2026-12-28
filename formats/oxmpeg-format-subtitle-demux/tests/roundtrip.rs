const TTML: &[u8] = br#"<?xml version="1.0" encoding="utf-8"?>
<tt xmlns="http://www.w3.org/ns/ttml"><body><div>
<p begin="00:00:01.000" end="00:00:03.000">Hello & welcome</p>
<p begin="00:00:04.500" end="00:00:06.000">Second<br/>line</p>
</div></body></tt>
"#;

use oxmpeg_core::error::{Error, Result};
use oxmpeg_format::demuxer::{Demuxer, Stream};
use oxmpeg_format::io::{BufferedIo, IoContext};
use oxmpeg_format::muxer::Muxer;
use oxmpeg_format_subtitle_demux::{SrtDemuxer, TtmlDemuxer, WebVttDemuxer};
use oxmpeg_format_subtitle_mux::{TtmlMuxer, WebVttMuxer};
use oxmpeg_core::packet::{Packet, PacketSideDataType};

/// In-memory I/O for both directions.
struct MemIo {
    shared: std::sync::Arc<std::sync::Mutex<Vec<u8>>>,
    pos: usize,
}

impl MemIo {
    fn reader(data: &[u8]) -> Self {
        Self {
            shared: std::sync::Arc::new(std::sync::Mutex::new(data.to_vec())),
            pos: 0,
        }
    }

    fn writer() -> (Self, std::sync::Arc<std::sync::Mutex<Vec<u8>>>) {
        let shared = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        (
            Self {
                shared: std::sync::Arc::clone(&shared),
                pos: 0,
            },
            shared,
        )
    }
}

impl IoContext for MemIo {
    fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
        let shared = self.shared.lock().unwrap();
        let remaining = shared.len().saturating_sub(self.pos);
        let n = buf.len().min(remaining);
        buf[..n].copy_from_slice(&shared[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }

    fn write(&mut self, buf: &[u8]) -> Result<usize> {
        let mut shared = self.shared.lock().unwrap();
        let end = self.pos + buf.len();
        if end > shared.len() {
            shared.resize(end, 0);
        }
        shared[self.pos..end].copy_from_slice(buf);
        self.pos = end;
        Ok(buf.len())
    }

    fn seek(&mut self, pos: std::io::SeekFrom) -> Result<u64> {
        let shared = self.shared.lock().unwrap();
        self.pos = match pos {
            std::io::SeekFrom::Start(p) => p as usize,
            std::io::SeekFrom::End(off) => (shared.len() as i64 + off).max(0) as usize,
            std::io::SeekFrom::Current(off) => (self.pos as i64 + off).max(0) as usize,
        };
        Ok(self.pos as u64)
    }

    fn tell(&mut self) -> Result<u64> {
        Ok(self.pos as u64)
    }

    fn size(&mut self) -> Result<u64> {
        Ok(self.shared.lock().unwrap().len() as u64)
    }

    fn is_seekable(&self) -> bool {
        true
    }
}

/// Demux everything from `data`.
fn demux(demuxer: &mut dyn Demuxer, data: &[u8]) -> (Vec<Stream>, Vec<Packet>) {
    let mut io = BufferedIo::new(Box::new(MemIo::reader(data)));
    let header = demuxer.read_header(&mut io).expect("read_header");
    let mut packets = Vec::new();
    loop {
        match demuxer.read_packet(&mut io) {
            Ok(packet) => packets.push(packet),
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet: {e}"),
        }
    }
    (header.streams, packets)
}

/// Mux `packets` and return the written bytes.
fn mux(muxer: &mut dyn Muxer, streams: &[Stream], packets: &[Packet]) -> Vec<u8> {
    let (memory, shared) = MemIo::writer();
    let mut io = BufferedIo::new(Box::new(memory));
    muxer.write_header(&mut io, streams).expect("write_header");
    for packet in packets {
        muxer.write_packet(&mut io, packet).expect("write_packet");
    }
    muxer.write_trailer(&mut io).expect("write_trailer");
    io.flush().unwrap();
    shared.lock().unwrap().clone()
}

/// (pts, duration, payload) of every packet.
fn cues(packets: &[Packet]) -> Vec<(i64, i64, Vec<u8>)> {
    packets
        .iter()
        .map(|p| (p.pts, p.duration, p.data.data().to_vec()))
        .collect()
}

#[test]
fn ttml_demux_mux_demux_roundtrip() {
    let (streams, packets) = demux(&mut TtmlDemuxer::new(), TTML);
    assert_eq!(
        cues(&packets),
        vec![
            (1000, 2000, b"Hello & welcome".to_vec()),
            (4500, 1500, b"Second\nline".to_vec()),
        ]
    );

    let muxed = mux(&mut TtmlMuxer::new(), &streams, &packets);
    let text = std::str::from_utf8(&muxed).expect("TTML output is UTF-8");
    assert!(text.starts_with("<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<tt\n"));
    assert!(text.ends_with("</tt>\n"));

    let (streams2, packets2) = demux(&mut TtmlDemuxer::new(), &muxed);
    assert_eq!(streams2[0].time_base, streams[0].time_base);
    assert_eq!(cues(&packets2), cues(&packets));
}

/// A WebVTT file with a STYLE block: the styling must survive a remux.
const WEBVTT_STYLE: &[u8] = b"WEBVTT\n\nSTYLE\n::cue { color: red }\n\n\
00:00:01.000 --> 00:00:02.000\nHello\n";

#[test]
fn webvtt_style_blocks_survive_remux() {
    let (streams, packets) = demux(&mut WebVttDemuxer::new(), WEBVTT_STYLE);
    assert_eq!(
        streams[0].metadata.get("webvtt_style"),
        Some("::cue { color: red }")
    );

    let muxed = mux(&mut WebVttMuxer::new(), &streams, &packets);
    assert!(
        String::from_utf8_lossy(&muxed).starts_with("WEBVTT\n\nSTYLE\n::cue { color: red }\n"),
        "{}",
        String::from_utf8_lossy(&muxed)
    );

    let (streams2, packets2) = demux(&mut WebVttDemuxer::new(), &muxed);
    assert_eq!(
        streams2[0].metadata.get("webvtt_style"),
        Some("::cue { color: red }")
    );
    assert_eq!(cues(&packets2), cues(&packets));
}

/// SubRip with FFmpeg's `X1:.. X2:.. Y1:.. Y2:..` position trailer.
const SRT_POSITION: &[u8] =
    b"1\n00:00:01,000 --> 00:00:03,000  X1:100 X2:500 Y1:600 Y2:700\nBoxed\n";

#[test]
fn srt_positions_become_webvtt_cue_settings() {
    let (mut streams, packets) = demux(&mut SrtDemuxer::new(), SRT_POSITION);
    assert_eq!(
        packets[0].side_data[0].data_type,
        PacketSideDataType::SubtitlePosition
    );

    // The position rectangle is in pixels, so mapping it to WebVTT
    // percentages needs the reference canvas (normally the video size).
    streams[0].codec_params.width = 1000;
    streams[0].codec_params.height = 1000;

    let muxed = mux(&mut WebVttMuxer::new(), &streams, &packets);
    assert_eq!(
        String::from_utf8_lossy(&muxed),
        "WEBVTT\n\n00:01.000 --> 00:03.000 align:start line:60% position:10%\nBoxed\n"
    );

    // Parse the settings back from the remuxed WebVTT.
    let (_, packets2) = demux(&mut WebVttDemuxer::new(), &muxed);
    assert_eq!(packets2[0].side_data.len(), 1);
    assert_eq!(
        packets2[0].side_data[0].data_type,
        PacketSideDataType::WebvttSettings
    );
    assert_eq!(
        packets2[0].side_data[0].data,
        b"align:start line:60% position:10%"
    );
}