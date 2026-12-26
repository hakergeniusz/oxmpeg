//! End-to-end parity with FFmpeg's AAC-LC decoder.
//!
//! Fixtures are raw ADTS streams plus the reference PCM decoded by FFmpeg 8.0
//! (see `tools/gen_fixtures.sh`).  The decoder's IMDCT accumulates in f64 and
//! FFmpeg's FFT runs in f32, so samples differ by float rounding only; the
//! measured SNR is ~139 dB and the tolerance below is 1e-6.

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_codec_aac::AacDecoder;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::frame::FrameData;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;

/// Split an ADTS byte stream into frames and decode them, returning
/// interleaved f32 PCM plus the number of channels.
fn decode_adts(data: &[u8]) -> (Vec<f32>, usize) {
    let params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
    let mut dec = AacDecoder::from_params(&params).expect("open decoder");
    let mut out = Vec::new();
    let mut channels = 0;
    let mut pos = 0;
    while pos + 7 <= data.len() {
        assert_eq!(data[pos], 0xff, "ADTS sync");
        let len = (((data[pos + 3] & 0x03) as usize) << 11)
            | ((data[pos + 4] as usize) << 3)
            | ((data[pos + 5] as usize) >> 5);
        assert!(len >= 7 && pos + len <= data.len(), "bad ADTS length");
        let pkt = Packet::from_slice(&data[pos..pos + len]);
        dec.send_packet(Some(&pkt)).expect("decode packet");
        while let Ok(frame) = dec.receive_frame() {
            let FrameData::Audio(audio) = &frame.data else {
                panic!("expected audio frame");
            };
            assert_eq!(audio.nb_samples, 1024);
            assert_eq!(audio.format, oxmpeg_core::sample_format::SampleFormat::Fltp);
            channels = audio.planes.len();
            for i in 0..audio.nb_samples as usize {
                for plane in &audio.planes {
                    let b = &plane.buffer.data()[plane.offset + i * 4..plane.offset + i * 4 + 4];
                    out.push(f32::from_ne_bytes(b.try_into().unwrap()));
                }
            }
        }
        pos += len;
    }
    (out, channels)
}

fn reference(data: &[u8]) -> Vec<f32> {
    data.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn check(name: &str, adts: &[u8], ref_f32: &[u8], want_channels: usize) {
    let (got, channels) = decode_adts(adts);
    let want = reference(ref_f32);
    assert_eq!(channels, want_channels, "{name}: channel count");
    assert_eq!(got.len(), want.len(), "{name}: sample count");

    let mut max_delta = 0.0f64;
    let mut signal = 0.0f64;
    let mut noise = 0.0f64;
    for (&a, &b) in got.iter().zip(&want) {
        let d = a as f64 - b as f64;
        max_delta = max_delta.max(d.abs());
        noise += d * d;
        signal += (b as f64) * (b as f64);
    }
    let snr = 10.0 * (signal / noise).log10();
    eprintln!("{name}: max delta {max_delta:.3e}, SNR {snr:.2} dB");
    assert!(max_delta < 1e-6, "{name}: max delta {max_delta}");
    assert!(snr > 100.0, "{name}: SNR {snr}");
}

#[test]
fn mono_lc_matches_ffmpeg() {
    check(
        "mono",
        include_bytes!("fixtures/aac_lc_mono.aac"),
        include_bytes!("fixtures/aac_lc_mono.f32"),
        1,
    );
}

#[test]
fn stereo_lc_matches_ffmpeg() {
    check(
        "stereo",
        include_bytes!("fixtures/aac_lc_stereo.aac"),
        include_bytes!("fixtures/aac_lc_stereo.f32"),
        2,
    );
}

/// A coupling channel element (CCE) feeding a CPE: the stream carries a PCE
/// with a coupling channel and one CCE per frame (synthetic stream from the
/// coupling encoder experiment). Exercises CCE spectral decode, per-band
/// gains and the dependent-coupling application.
#[test]
fn cce_coupling_matches_ffmpeg() {
    check(
        "cce",
        include_bytes!("fixtures/cce_coupled.aac"),
        include_bytes!("fixtures/cce_coupled.f32"),
        2,
    );
}
