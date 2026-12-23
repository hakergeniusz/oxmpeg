//! Demux -> mux -> demux roundtrip tests for the MicroDVD and SCC demuxers.
//!
//! Each fixture is demuxed, its packets are written back as SubRip with the
//! matching muxer, and the result is demuxed again: the cue text must survive
//! and the millisecond timestamps must match the original stream rescaled to
//! milliseconds.

use std::io::SeekFrom;
use std::sync::{Arc, Mutex};

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Result;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_format::demuxer::{Demuxer, DemuxerHeader, Stream};
use oxmpeg_format::io::{BufferedIo, IoContext};
use oxmpeg_format::muxer::Muxer;
use oxmpeg_format_subtitle_demux::{MicroDvdDemuxer, SccDemuxer, SrtDemuxer};
use oxmpeg_format_subtitle_mux::SrtMuxer;

/// In-memory I/O for both directions.
struct MemIo {
    shared: Arc<Mutex<Vec<u8>>>,
    pos: usize,
}

impl MemIo {
    fn reader(data: &[u8]) -> Self {
        Self {
            shared: Arc::new(Mutex::new(data.to_vec())),
            pos: 0,
        }
    }

    fn writer() -> (Self, Arc<Mutex<Vec<u8>>>) {
        let shared = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                shared: Arc::clone(&shared),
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

    fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
        let shared = self.shared.lock().unwrap();
        self.pos = match pos {
            SeekFrom::Start(p) => p as usize,
            SeekFrom::End(off) => (shared.len() as i64 + off).max(0) as usize,
            SeekFrom::Current(off) => (self.pos as i64 + off).max(0) as usize,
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

fn fixture(name: &str) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn demux(demuxer: &mut dyn Demuxer, data: &[u8]) -> (DemuxerHeader, Vec<Packet>) {
    let mut io = BufferedIo::new(Box::new(MemIo::reader(data)));
    let header = demuxer.read_header(&mut io).unwrap();
    let mut packets = Vec::new();
    while let Ok(packet) = demuxer.read_packet(&mut io) {
        packets.push(packet);
    }
    (header, packets)
}

fn microdvd() -> (DemuxerHeader, Vec<Packet>) {
    demux(&mut MicroDvdDemuxer::new(), &fixture("sample.sub"))
}

fn scc() -> (DemuxerHeader, Vec<Packet>) {
    demux(&mut SccDemuxer::new(), &fixture("captions.scc"))
}

/// Mux `packets` as SubRip and return the written document.
fn mux_srt(stream: &Stream, packets: &[Packet]) -> Vec<u8> {
    let (io, written) = MemIo::writer();
    let mut output = BufferedIo::new(Box::new(io));
    let mut muxer = SrtMuxer::new();
    muxer
        .write_header(&mut output, std::slice::from_ref(stream))
        .unwrap();
    for packet in packets {
        muxer.write_packet(&mut output, packet).unwrap();
    }
    muxer.write_trailer(&mut output).unwrap();
    output.flush().unwrap();
    written.lock().unwrap().clone()
}

#[test]
fn microdvd_fixture_parses() {
    let (header, packets) = microdvd();
    assert_eq!(header.streams.len(), 1);
    let stream = &header.streams[0];
    assert_eq!(stream.codec_params.codec_id, CodecId::SubSrt);
    assert_eq!(stream.codec_params.media_type, MediaType::Subtitle);
    // Frame rate header {1}{1}25.000.
    assert_eq!(
        stream.time_base,
        oxmpeg_core::rational::Rational::new(1, 25)
    );

    assert_eq!(packets.len(), 3);
    let texts: Vec<&[u8]> = packets.iter().map(|packet| packet.data.data()).collect();
    assert_eq!(
        texts,
        vec![
            b"Hello\nWorld".as_slice(),
            b"Italic line".as_slice(),
            b"Blue\ntext".as_slice(),
        ]
    );
    assert_eq!(packets[0].pts, 25);
    assert_eq!(packets[0].duration, 25);
    assert_eq!(packets[1].pts, 75);
    assert_eq!(packets[2].pts, 125);
    // Last event ends at frame 150 = 6 s at 25 fps.
    assert_eq!(header.duration, 6_000_000);
}

#[test]
fn microdvd_roundtrips_through_srt() {
    let (header, packets) = microdvd();
    let document = mux_srt(&header.streams[0], &packets);
    let (srt_header, srt_packets) = demux(&mut SrtDemuxer::new(), &document);
    assert_eq!(
        srt_header.streams[0].time_base,
        oxmpeg_core::rational::Rational::new(1, 1000)
    );
    assert_eq!(srt_packets.len(), packets.len());
    let texts: Vec<&[u8]> = srt_packets
        .iter()
        .map(|packet| packet.data.data())
        .collect();
    assert_eq!(
        texts,
        vec![
            b"Hello\nWorld".as_slice(),
            b"Italic line".as_slice(),
            b"Blue\ntext".as_slice(),
        ]
    );
    // 25 fps: frame n is exactly n * 40 ms.
    assert_eq!(srt_packets[0].pts, 1_000);
    assert_eq!(srt_packets[0].duration, 1_000);
    assert_eq!(srt_packets[1].pts, 3_000);
    assert_eq!(srt_packets[2].pts, 5_000);
}

#[test]
fn scc_fixture_parses() {
    let (header, packets) = scc();
    let stream = &header.streams[0];
    assert_eq!(stream.codec_params.codec_id, CodecId::SubSrt);
    assert_eq!(
        stream.time_base,
        oxmpeg_core::rational::Rational::new(1, 1000)
    );
    assert_eq!(packets.len(), 2);
    assert_eq!(packets[0].data.data(), b"Hello, world!");
    assert_eq!((packets[0].pts, packets[0].duration), (1_000, 2_396));
    assert_eq!(packets[1].data.data(), b"Second line");
    assert_eq!((packets[1].pts, packets[1].duration), (5_000, 2_000));
    assert_eq!(header.duration, 7_000_000);
}

#[test]
fn scc_roundtrips_through_srt() {
    let (header, packets) = scc();
    let document = mux_srt(&header.streams[0], &packets);
    let (_, srt_packets) = demux(&mut SrtDemuxer::new(), &document);
    assert_eq!(srt_packets.len(), 2);
    assert_eq!(srt_packets[0].data.data(), b"Hello, world!");
    assert_eq!(
        (srt_packets[0].pts, srt_packets[0].duration),
        (1_000, 2_396)
    );
    assert_eq!(srt_packets[1].data.data(), b"Second line");
    assert_eq!(
        (srt_packets[1].pts, srt_packets[1].duration),
        (5_000, 2_000)
    );
}
