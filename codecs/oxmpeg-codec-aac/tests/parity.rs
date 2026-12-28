//! End-to-end parity with FFmpeg's AAC-LC decoder.
//!
//! Fixtures are raw ADTS streams plus the reference PCM decoded by FFmpeg 8.0
//! (see `tools/gen_fixtures.sh`).  The decoder's IMDCT accumulates in f64 and
//! FFmpeg's FFT runs in f32, so samples differ by float rounding only; the
//! measured SNR is ~139 dB and the tolerance below is 1e-6.

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_codec_aac::AacDecoder;
use oxmpeg_core::channel_layout::Channel;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::frame::FrameData;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::sample_format::SampleFormat;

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

/// Native order of the AAC-LC 5.1 output planes (chan_config 6): FL, FR, FC,
/// LFE, BL, BR. Matches `ChannelLayout::surround_5_1()` (`standard_name == "5.1"`).
const WANT_51: [Channel; 6] = [
    Channel::FrontLeft,
    Channel::FrontRight,
    Channel::FrontCenter,
    Channel::LowFrequency,
    Channel::BackLeft,
    Channel::BackRight,
];

/// Split an ADTS byte stream into frames and decode them, returning the
/// interleaved f32 PCM plus the per-frame channel count and layout order.
fn decode_adts_51(data: &[u8]) -> (Vec<f32>, usize, Vec<Channel>, usize) {
    let params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
    let mut dec = AacDecoder::from_params(&params).expect("open decoder");
    let mut out = Vec::new();
    let mut planes = 0;
    let mut order = Vec::new();
    let mut frames = 0;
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
            assert_eq!(audio.nb_samples, 1024, "AAC-LC frame length");
            assert_eq!(audio.format, SampleFormat::Fltp);
            planes = audio.planes.len();
            order = audio.channel_layout.channels.clone();
            frames += 1;
            for i in 0..audio.nb_samples as usize {
                for plane in &audio.planes {
                    let b = &plane.buffer.data()[plane.offset + i * 4..plane.offset + i * 4 + 4];
                    out.push(f32::from_ne_bytes(b.try_into().unwrap()));
                }
            }
        }
        pos += len;
    }
    (out, planes, order, frames)
}

#[test]
fn aac_lc_51_matches_ffmpeg() {
    let (got, planes, order, frames) = decode_adts_51(include_bytes!("fixtures/aac_lc_51.aac"));
    let want: Vec<f32> = include_bytes!("fixtures/aac_lc_51.f32")
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();

    assert_eq!(planes, 6, "six output planes");
    assert_eq!(order.as_slice(), WANT_51, "5.1 native channel order");
    assert!(frames > 0, "decoded {frames} frames");
    assert_eq!(got.len(), want.len(), "sample count");

    // Per-channel SNR vs FFmpeg, in native order.
    for ch in 0..6 {
        let mut signal = 0.0f64;
        let mut noise = 0.0f64;
        let mut max_delta = 0.0f64;
        for (i, (&a, &b)) in got.iter().zip(&want).enumerate() {
            if i % 6 != ch {
                continue;
            }
            let d = a as f64 - b as f64;
            max_delta = max_delta.max(d.abs());
            noise += d * d;
            signal += (b as f64) * (b as f64);
        }
        let snr = 10.0 * (signal / noise).log10();
        eprintln!("AAC-LC 5.1 ch{ch} max delta {max_delta:.3e}, SNR {snr:.2} dB");
        assert!(max_delta < 1e-6, "ch{ch} max delta {max_delta}");
        assert!(snr > 100.0, "ch{ch} SNR {snr:.2} dB");
    }
}

/// A raw AudioSpecificConfig extradata carrying AAC-LC 5.1 (AOT=2,
/// 48 kHz, chan_config=6) must be accepted by `from_params` and configure a
/// 5.1 layout without `PatchwelcomeNotImplemented` or `InvalidData`.
#[test]
fn audio_specific_config_51_accepted() {
    // AudioSpecificConfig: audioObjectType=2 (AAC LC),
    // samplingFrequencyIndex=3 (48000 Hz), channelConfiguration=6 (5.1),
    // frameLengthFlag=0, dependsOnCoreCoder=0, extensionFlag=0.
    let extradata = [0x11u8, 0xB0];
    let mut params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
    params.extradata = extradata.to_vec();
    params.sample_rate = 48000;

    let dec = AacDecoder::from_params(&params).expect("5.1 AudioSpecificConfig accepted");
    assert_eq!(dec.layout().nb_channels, 6, "5.1 channel count");
    assert_eq!(
        dec.layout().channels.as_slice(),
        WANT_51,
        "5.1 native channel order"
    );
}
