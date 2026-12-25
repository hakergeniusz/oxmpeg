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
//! wavpack -b5.8 short16.wav   -o fx_hyb16.wv      # hybrid, lossy (no .wvc)
//! ffmpeg  -i fx_hyb16.wv       -f s16le fx_hyb16.s16le
//! wavpack -b4 short24.wav     -o fx_hyb24.wv
//! ffmpeg  -i fx_hyb24.wv       -f s32le fx_hyb24.s32le
//! wavpack short_f32.wav       -o fx_flt32.wv
//! ffmpeg  -i fx_flt32.wv       -f f32le fx_flt32.f32le
//! ffmpeg -i short_f32.wav -c:a wavpack fx_flt32_ff.wv
//! ffmpeg -i fx_flt32_ff.wv     -f f32le fx_flt32_ff.f32le
//! wavpack -b4 short51.wav     -o fx_hyb51.wv       # 5.1, multiblock
//! ffmpeg  -i fx_hyb51.wv       -f s16le fx_hyb51.s16le
//! wavpack -b4 short32.wav     -o fx_hyb32.wv       # 32-bit hybrid
//! ffmpeg  -i fx_hyb32.wv       -f s32le fx_hyb32.s32le
//! wavpack -c4 short16.wav     -o fx_hybc16.wv      # hybrid lossless encode;
//! ffmpeg  -i fx_hybc16.wv      -f s16le fx_hybc16.s16le   # .wvc not committed
//! wavpack short_f32_mono.wav  -o fx_flt32_mono.wv
//! ffmpeg  -i fx_flt32_mono.wv  -f f32le fx_flt32_mono.f32le
//! ```
//!
//! DSD fixtures are a sigma-delta modulated tone, written as DSF and encoded
//! with `wavpack`, and the `.dsd` references are FFmpeg's raw
//! `AV_SAMPLE_FMT_DSD` output from a harness built against the reference tree
//! (`request_sample_fmt = AV_SAMPLE_FMT_DSD`, one byte per sample and channel,
//! interleaved). The `.wv` files exercise the copy (`fx_dsd_copy`), fast
//! (`fx_dsd_mono`) and fast+high (`fx_dsd_mixed`) DSD coding modes.
//!
//! The hybrid references are FFmpeg's lossy decode of the `.wv` alone, so
//! they pin our output to FFmpeg's, not to the original waveform.

use oxmpeg_codec::decoder::DecoderBuilder;
use oxmpeg_codec_wavpack as _;
use oxmpeg_core::SampleFormat;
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
fn decodes_hybrid_16_fixture_like_ffmpeg() {
    let (rate, channels, pcm) = decode("fx_hyb16.wv");
    assert_eq!(rate, 44100);
    assert_eq!(channels, 2);
    assert_eq!(pcm, std::fs::read(fixture("fx_hyb16.s16le")).unwrap());
}

#[test]
fn decodes_hybrid_24_mono_fixture_like_ffmpeg() {
    let (rate, channels, pcm) = decode("fx_hyb24.wv");
    assert_eq!(rate, 44100);
    assert_eq!(channels, 1);
    assert_eq!(pcm, std::fs::read(fixture("fx_hyb24.s32le")).unwrap());
}

#[test]
fn decodes_float_fixture() {
    let (rate, channels, pcm) = decode("fx_flt32.wv");
    assert_eq!(rate, 44100);
    assert_eq!(channels, 2);
    assert_eq!(pcm, std::fs::read(fixture("fx_flt32.f32le")).unwrap());
}

#[test]
fn decodes_ffmpeg_encoded_float_fixture() {
    let (rate, channels, pcm) = decode("fx_flt32_ff.wv");
    assert_eq!(rate, 44100);
    assert_eq!(channels, 2);
    assert_eq!(pcm, std::fs::read(fixture("fx_flt32_ff.f32le")).unwrap());
}

#[test]
fn decodes_hybrid_multichannel_fixture_like_ffmpeg() {
    let (rate, channels, pcm) = decode("fx_hyb51.wv");
    assert_eq!(rate, 44100);
    assert_eq!(channels, 6);
    assert_eq!(pcm, std::fs::read(fixture("fx_hyb51.s16le")).unwrap());
}

#[test]
fn decodes_hybrid_32bit_fixture_like_ffmpeg() {
    let (rate, channels, pcm) = decode("fx_hyb32.wv");
    assert_eq!(rate, 44100);
    assert_eq!(channels, 2);
    assert_eq!(pcm, std::fs::read(fixture("fx_hyb32.s32le")).unwrap());
}

#[test]
fn decodes_hybrid_correction_mode_wv_without_wvc_like_ffmpeg() {
    // The .wvc correction file is deliberately not committed: the .wv alone
    // is the lossy stream FFmpeg (and this decoder) can decode.
    let (rate, channels, pcm) = decode("fx_hybc16.wv");
    assert_eq!(rate, 44100);
    assert_eq!(channels, 2);
    assert_eq!(pcm, std::fs::read(fixture("fx_hybc16.s16le")).unwrap());
}

#[test]
fn decodes_float_mono_fixture() {
    let (rate, channels, pcm) = decode("fx_flt32_mono.wv");
    assert_eq!(rate, 44100);
    assert_eq!(channels, 1);
    assert_eq!(pcm, std::fs::read(fixture("fx_flt32_mono.f32le")).unwrap());
}

/// Demux and decode a DSD fixture, returning `(sample_rate, channels,
/// interleaved DSD bytes)`. DSD is exposed as a single packed U8 plane, so
/// the channel count comes from the frame's channel layout.
fn decode_dsd(name: &str) -> (u32, usize, Vec<u8>) {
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
            assert_eq!(audio.format, SampleFormat::U8, "DSD must be packed U8");
            assert_eq!(audio.planes.len(), 1, "DSD must be a single packed plane");
            sample_rate = audio.sample_rate;
            channels = audio.channel_layout.nb_channels.max(0) as usize;
            let n = audio.nb_samples as usize;
            let plane = &audio.planes[0];
            out.extend_from_slice(&plane.buffer.data()[plane.offset..plane.offset + n * channels]);
        }
    }
    (sample_rate, channels, out)
}

#[test]
fn decodes_dsd_mono_fixture_like_ffmpeg() {
    let (rate, channels, dsd) = decode_dsd("fx_dsd_mono.wv");
    assert_eq!(rate, 352800); // DSD byte rate (DSD64)
    assert_eq!(channels, 1);
    assert_eq!(dsd, std::fs::read(fixture("fx_dsd_mono.dsd")).unwrap());
}

#[test]
fn decodes_dsd_copy_mode_fixture_like_ffmpeg() {
    let (rate, channels, dsd) = decode_dsd("fx_dsd_copy.wv");
    assert_eq!(rate, 352800);
    assert_eq!(channels, 2);
    assert_eq!(dsd, std::fs::read(fixture("fx_dsd_copy.dsd")).unwrap());
}

#[test]
fn decodes_dsd_fast_and_high_modes_like_ffmpeg() {
    let (rate, channels, dsd) = decode_dsd("fx_dsd_mixed.wv");
    assert_eq!(rate, 352800);
    assert_eq!(channels, 2);
    assert_eq!(dsd, std::fs::read(fixture("fx_dsd_mixed.dsd")).unwrap());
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
