//! Conformance tests for the WavPack muxer (`oxmpeg-format-wv`).
//!
//! The fixture is a small 5.1 8 kHz 16-bit file produced by the official
//! `wavpack` encoder, so one demuxed packet assembles several `wvpk` blocks:
//!
//! ```text
//! ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=8000:duration=0.25" \
//!        -ac 6 -c:a pcm_s16le tone51.wav
//! wavpack -y tone51.wav -o wv_51_8k.wv
//! ```
//!
//! Tests cover factory registration, a demux -> mux -> demux round trip
//! (packets and decoded PCM), the APE tag written on close, and an
//! FFmpeg decode of the remuxed file.

mod common;

// Link both registrations into the test binary.
use oxmpeg_codec_wavpack as _;
use oxmpeg_format_wv as _;

use std::process::Command;

use common::{TempDir, require_interop_ffmpeg};
use oxmpeg_codec::decoder::DecoderBuilder;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::FrameData;
use oxmpeg_core::packet::Packet;
use oxmpeg_format::context::{InputContext, OutputContext};
use oxmpeg_format::demuxer::Stream;
use oxmpeg_format::registry::{find_muxer_by_name, guess_muxer_by_extension};

const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/data/wv_51_8k.wv");

/// Demux a file through the public input context and return its packets.
fn demux(path: &str) -> (Vec<Stream>, Vec<Packet>) {
    let mut input = InputContext::open(path).unwrap();
    let streams = input.streams.clone();
    let mut packets = Vec::new();
    loop {
        match input.read_packet() {
            Ok(packet) => packets.push(packet),
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet: {e:?}"),
        }
    }
    (streams, packets)
}

/// Mux packets into `path` through the public output context.
fn mux(path: &str, streams: &[Stream], packets: &[Packet], metadata: &[(&str, &str)]) {
    let metadata: Vec<(String, String)> = metadata
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect();
    let mut out = OutputContext::create_with_options(path, "wv", streams, &[], &metadata).unwrap();
    for packet in packets {
        out.write_packet(packet).unwrap();
    }
    out.finish().unwrap();
}

/// Decode every packet with the native WavPack decoder, returning the
/// interleaved PCM bytes.
fn decode_pcm(streams: &[Stream], packets: &[Packet]) -> Vec<u8> {
    let mut decoder = DecoderBuilder::new(streams[0].codec_params.clone())
        .open()
        .expect("open wavpack decoder");
    let mut out = Vec::new();
    for packet in packets {
        decoder.send_packet(Some(packet)).expect("send packet");
        while let Ok(frame) = decoder.receive_frame() {
            let FrameData::Audio(audio) = frame.data else {
                panic!("not audio");
            };
            let n = audio.nb_samples as usize;
            let bytes = audio.format.bytes_per_sample();
            let planes: Vec<Vec<u8>> = audio
                .planes
                .iter()
                .map(|p| p.buffer.data()[p.offset..p.offset + n * bytes].to_vec())
                .collect();
            for i in 0..n {
                for plane in &planes {
                    out.extend_from_slice(&plane[i * bytes..(i + 1) * bytes]);
                }
            }
        }
    }
    out
}

/// Decode `path` with the FFmpeg CLI to raw 16-bit PCM.
fn ffmpeg_pcm(path: &str) -> Vec<u8> {
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-i", path, "-f", "s16le", "-"])
        .output()
        .expect("run ffmpeg");
    assert!(
        output.status.success(),
        "ffmpeg failed on {path}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

#[test]
fn muxer_is_registered() {
    let factory = find_muxer_by_name("wv").expect("wv muxer not registered");
    let desc = factory.descriptor();
    assert_eq!(desc.name, "wv");
    assert_eq!(desc.extensions, "wv");
    assert_eq!(desc.mime_types, "audio/x-wavpack");
    assert_eq!(desc.audio_codec, CodecId::WavPack);
    assert_eq!(
        guess_muxer_by_extension("wv").map(|f| f.descriptor().name),
        Some("wv")
    );
    assert!(factory.create().is_ok());
}

/// Demux the fixture, remux it, demux the result: same packet count, same
/// packet payloads and timestamps, and bit-exact decoded PCM. With an
/// already-correct `total_samples` field the remuxed file is byte-identical.
#[test]
fn remux_roundtrip_is_bit_exact() {
    let (streams, packets) = demux(FIXTURE);
    assert!(packets.len() > 1, "fixture should carry several packets");

    let tmp = TempDir::new("wv_mux_roundtrip");
    let path = tmp.path("oxmpeg_wv_remux.wv");
    mux(&path, &streams, &packets, &[]);

    let (remuxed_streams, remuxed) = demux(&path);
    assert_eq!(remuxed.len(), packets.len());
    for (a, b) in packets.iter().zip(&remuxed) {
        assert_eq!(a.data.data(), b.data.data());
        assert_eq!(a.pts, b.pts);
        assert_eq!(a.duration, b.duration);
    }

    let pcm = decode_pcm(&streams, &packets);
    assert!(!pcm.is_empty());
    assert_eq!(decode_pcm(&remuxed_streams, &remuxed), pcm);

    let original = std::fs::read(FIXTURE).unwrap();
    let written = std::fs::read(&path).unwrap();
    assert_eq!(
        written, original,
        "remux of an untagged file must be byte-identical"
    );
}

/// `-metadata` entries are appended as an APE tag on close; the tag must not
/// become audio packets and must survive a second mux (the demuxer stops at
/// the tag).
#[test]
fn metadata_is_written_as_ape_tag() {
    let (streams, packets) = demux(FIXTURE);
    let tmp = TempDir::new("wv_mux_metadata");
    let path = tmp.path("oxmpeg_wv_tagged.wv");
    mux(
        &path,
        &streams,
        &packets,
        &[("title", "Tone"), ("artist", "Ox")],
    );

    let bytes = std::fs::read(&path).unwrap();
    let tag_start = bytes.len() - (32 + (4 + 4 + 5 + 1 + 4) + (4 + 4 + 6 + 1 + 2) + 32);
    assert_eq!(&bytes[tag_start..tag_start + 8], b"APETAGEX");
    assert_eq!(
        &bytes[tag_start + 20..tag_start + 24],
        &((1u32 << 31) | (1u32 << 29)).to_le_bytes()
    );

    let (_, tagged_packets) = demux(&path);
    assert_eq!(tagged_packets.len(), packets.len());

    // A second remux drops nothing from the audio stream.
    let path2 = tmp.path("oxmpeg_wv_tagged2.wv");
    mux(&path2, &streams, &tagged_packets, &[]);
    let (_, packets2) = demux(&path2);
    assert_eq!(packets2.len(), packets.len());
    for (a, b) in packets.iter().zip(&packets2) {
        assert_eq!(a.data.data(), b.data.data());
    }
}

/// FFmpeg must decode the remuxed file exactly like the original.
#[test]
fn ffmpeg_decodes_remuxed_file() {
    if !require_interop_ffmpeg("ffmpeg") {
        eprintln!("Skipping: ffmpeg not available");
        return;
    }
    let (streams, packets) = demux(FIXTURE);
    let tmp = TempDir::new("wv_mux_ffmpeg");
    let path = tmp.path("oxmpeg_wv_ffmpeg.wv");
    mux(&path, &streams, &packets, &[]);

    let reference = ffmpeg_pcm(FIXTURE);
    assert!(!reference.is_empty());
    assert_eq!(ffmpeg_pcm(&path), reference);
}
