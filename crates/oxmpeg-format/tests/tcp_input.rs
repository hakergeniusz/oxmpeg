//! End-to-end: a demuxer registered in this test binary reads a media stream
//! served over TCP through [`InputContext`].
//!
//! The server is a plain `std::net::TcpListener` thread, so the test needs no
//! external process. The format is a toy container: `TPK1`, a little-endian
//! u32 payload length, then the payload split into small packets.

use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener};
use std::thread;

use oxmpeg_codec::decoder::CodecParameters;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::metadata::Metadata;
use oxmpeg_core::packet::Packet;
use oxmpeg_format::context::InputContext;
use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, InputFormatDescriptor, InputFormatFlags, ProbeData, SeekFlags, Stream,
};
use oxmpeg_format::io::BufferedIo;
use oxmpeg_format::registry::DemuxerFactory;

const MAGIC: &[u8; 4] = b"TPK1";
const PACKET_SIZE: usize = 7;

#[derive(Default)]
struct TestDemuxer {
    remaining: u64,
}

impl Demuxer for TestDemuxer {
    fn read_header(&mut self, io: &mut BufferedIo) -> Result<DemuxerHeader> {
        let mut magic = [0u8; 4];
        io.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(Error::InvalidData);
        }
        self.remaining = u64::from(io.read_u32le()?);
        let params = CodecParameters::new(CodecId::None, MediaType::Data);
        Ok(DemuxerHeader {
            streams: vec![Stream::new(0, params)],
            metadata: Metadata::new(),
            duration: 0,
            start_time: 0,
            chapters: Vec::new(),
            programs: Vec::new(),
        })
    }

    fn read_packet(&mut self, io: &mut BufferedIo) -> Result<Packet> {
        if self.remaining == 0 {
            return Err(Error::Eof);
        }
        let len = (self.remaining as usize).min(PACKET_SIZE);
        let data = io.read_bytes(len)?;
        self.remaining -= len as u64;
        Ok(Packet::from_slice(&data))
    }

    fn seek(
        &mut self,
        _io: &mut BufferedIo,
        _stream_index: usize,
        _timestamp: i64,
        _flags: SeekFlags,
    ) -> Result<()> {
        Err(Error::PatchwelcomeNotImplemented)
    }
}

struct TestDemuxerFactory;

impl DemuxerFactory for TestDemuxerFactory {
    fn descriptor(&self) -> &InputFormatDescriptor {
        static DESC: InputFormatDescriptor = InputFormatDescriptor {
            name: "tcp_test",
            long_name: "TCP end-to-end test format",
            extensions: "",
            mime_types: "",
            flags: InputFormatFlags::empty(),
            priority: 0,
        };
        &DESC
    }

    fn probe(&self, data: &ProbeData<'_>) -> i32 {
        if data.buf.starts_with(MAGIC) { 50 } else { 0 }
    }

    fn create(&self) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(TestDemuxer::default()))
    }
}

inventory::submit!(&TestDemuxerFactory as &dyn DemuxerFactory);

/// Serve `served` once over TCP and return the address it listens on.
fn serve_once(served: Vec<u8>) -> (std::net::SocketAddr, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        stream.write_all(&served).unwrap();
        // Half-close so the client observes EOF after the payload.
        stream.shutdown(Shutdown::Write).unwrap();
        let mut sink = [0u8; 64];
        while let Ok(n) = stream.read(&mut sink) {
            if n == 0 {
                break;
            }
        }
    });
    (addr, server)
}

#[test]
fn demuxes_a_stream_served_over_tcp() {
    let payload: Vec<u8> = (0..1000u32).map(|i| (i * 7) as u8).collect();
    let mut served = MAGIC.to_vec();
    served.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    served.extend_from_slice(&payload);

    let (addr, server) = serve_once(served);
    let mut input = InputContext::open(&format!("tcp://{addr}")).unwrap();
    assert_eq!(input.streams.len(), 1);

    let mut demuxed = Vec::new();
    loop {
        match input.read_packet() {
            Ok(packet) => demuxed.extend_from_slice(packet.data.data()),
            Err(Error::Eof) => break,
            Err(error) => panic!("unexpected demux error: {error:?}"),
        }
    }
    assert_eq!(demuxed, payload);
    drop(input);
    server.join().unwrap();
}
