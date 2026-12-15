//! End-to-end: a real WAV file served over TCP is demuxed through
//! [`InputContext`], exercising probe, header parsing and packet reads on a
//! non-seekable protocol.

use std::io::Write;
use std::net::{Shutdown, TcpListener};
use std::thread;

use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_format::context::InputContext;

// Force the WAV demuxer's inventory registration into this test binary.
use oxmpeg_format_wav as _;

const SAMPLE_RATE: u32 = 8000;

/// Build a PCM s16 mono WAV file around `samples`.
fn wav(samples: &[i16]) -> Vec<u8> {
    let data: Vec<u8> = samples
        .iter()
        .flat_map(|sample| sample.to_le_bytes())
        .collect();
    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    out.extend_from_slice(&(SAMPLE_RATE * 2).to_le_bytes()); // byte rate
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&data);
    out
}

/// Serve `served` once over TCP and return the address it listens on.
fn serve_once(served: Vec<u8>) -> std::net::SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        stream.write_all(&served).unwrap();
        // Half-close so the client observes EOF after the payload.
        stream.shutdown(Shutdown::Write).unwrap();
    });
    addr
}

#[test]
fn demuxes_a_wav_stream_served_over_tcp() {
    let samples: Vec<i16> = (0..1600).map(|i| (i * 37) as i16).collect();
    let addr = serve_once(wav(&samples));

    let mut input = InputContext::open(&format!("tcp://{addr}")).unwrap();
    assert_eq!(input.streams.len(), 1);
    let params = &input.streams[0].codec_params;
    assert_eq!(params.codec_id, CodecId::PcmS16le);
    assert_eq!(params.sample_rate, SAMPLE_RATE);
    assert_eq!(params.channel_layout.nb_channels, 1);

    let expected: Vec<u8> = samples
        .iter()
        .flat_map(|sample| sample.to_le_bytes())
        .collect();
    let mut demuxed = Vec::new();
    loop {
        match input.read_packet() {
            Ok(packet) => demuxed.extend_from_slice(packet.data.data()),
            Err(Error::Eof) => break,
            Err(error) => panic!("unexpected demux error: {error:?}"),
        }
    }
    assert_eq!(demuxed, expected);
}
