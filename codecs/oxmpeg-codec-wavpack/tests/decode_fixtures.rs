//! End-to-end regression tests: demux a committed `.wv` fixture and decode
//! it, comparing the interleaved PCM with FFmpeg's reference output.
//!
//! Fixtures were generated from deterministic WAV files (see the test
//! comment in the PR description) with:
//!
//! ```text
//! ffmpeg -i fx_mono16.wav   -c:a wavpack fx_mono16.wv
//! ffmpeg -i fx_mono16.wv    -f s16le fx_mono16.s16le
//! ffmpeg -i fx_stereo24.wav -c:a wavpack fx_stereo24.wv
//! ffmpeg -i fx_stereo24.wv  -f s32le fx_stereo24.s32le
//! ```

use oxmpeg_codec::decoder::DecoderBuilder;
use oxmpeg_codec_wavpack as _;
use oxmpeg_core::frame::FrameData;
use oxmpeg_format::demuxer::Demuxer;
use oxmpeg_format::io::{BufferedIo, FileIo};
use oxmpeg_format_wv::WvDemuxer;

fn fixture(name: &str) -> String {
    format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
}

/// Demux and decode a file, returning `(sample_rate, channels, interleaved
/// PCM bytes)`.
fn decode(name: &str) -> (u32, usize, Vec<u8>) {
    let mut io = BufferedIo::new(Box::new(
        FileIo::open(&fixture(name)).expect("open fixture"),
    ));
    let mut dmx = WvDemuxer::new();
    let header = dmx.read_header(&mut io).expect("read header");
    let params = header.streams[0].codec_params.clone();
    let mut dec = DecoderBuilder::new(params).open().expect("open decoder");

    let mut out = Vec::new();
    let mut sample_rate = 0;
    let mut channels = 0;
    loop {
        let pkt = match dmx.read_packet(&mut io) {
            Ok(p) => p,
            Err(_) => break,
        };
        dec.send_packet(Some(&pkt)).expect("send packet");
        while let Ok(frame) = dec.receive_frame() {
            let FrameData::Audio(audio) = frame.data else {
                panic!("not audio");
            };
            sample_rate = audio.sample_rate;
            channels = audio.planes.len();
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
    (sample_rate, channels, out)
}

#[test]
fn decodes_mono16_fixture_bit_exact() {
    let (rate, channels, pcm) = decode("fx_mono16.wv");
    assert_eq!(rate, 8000);
    assert_eq!(channels, 1);
    assert!(pcm.len() == 2000 * 2, "unexpected pcm length {}", pcm.len());
    let expected = std::fs::read(fixture("fx_mono16.s16le")).unwrap();
    assert_eq!(pcm, expected);
}

#[test]
fn decodes_stereo24_fixture_bit_exact() {
    let (rate, channels, pcm) = decode("fx_stereo24.wv");
    assert_eq!(rate, 44100);
    assert_eq!(channels, 2);
    assert!(
        pcm.len() == 1000 * 2 * 4,
        "unexpected pcm length {}",
        pcm.len()
    );
    let expected = std::fs::read(fixture("fx_stereo24.s32le")).unwrap();
    assert_eq!(pcm, expected);
}

#[test]
fn demuxer_reports_stream_parameters() {
    let mut io = BufferedIo::new(Box::new(FileIo::open(&fixture("fx_mono16.wv")).unwrap()));
    let mut dmx = WvDemuxer::new();
    let header = dmx.read_header(&mut io).unwrap();
    assert_eq!(header.streams.len(), 1);
    let params = &header.streams[0].codec_params;
    assert_eq!(params.codec_id, oxmpeg_core::codec_id::CodecId::WavPack);
    assert_eq!(params.sample_rate, 8000);
    assert_eq!(params.channel_layout.nb_channels, 1);
    assert_eq!(params.bits_per_coded_sample, 16);
    // Version 0x410 is stored as little-endian extradata.
    assert_eq!(params.extradata, vec![0x10, 0x04]);
    assert_eq!(header.duration, 2000);

    let pkt = dmx.read_packet(&mut io).unwrap();
    assert_eq!(pkt.pts, 0);
    // The encoder splits the stream into several blocks per frame.
    assert!(pkt.duration > 0 && pkt.duration <= 2000);
    // One block: 32-byte header plus payload.
    assert!(pkt.size() > 32);
}
