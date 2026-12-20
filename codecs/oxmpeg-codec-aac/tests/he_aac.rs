//! HE-AAC (SBR/PS) end-to-end tests against local samples.
//!
//! The samples and their FFmpeg reference decodes are not part of the
//! repository; each test self-skips when they are absent.  The Nero sample
//! paths can be overridden with `AAC_SBR_SAMPLE` and `AAC_SBR_REFERENCE`
//! (interleaved f32le).  The FATE tests read `<name>.aac` / `<name>.f32` from
//! the FATE sample cache: the ADTS stream is the mp4 track copied with
//! `ffmpeg -c:a copy -f adts` and the reference is
//! `ffmpeg -i <name>.aac -c:a pcm_f32le -f f32le`.
//!
//! Reference decode (FFmpeg, same build flags as the crate's parity
//! fixtures):
//!   ffmpeg -i ct_nero-heaac.mp4 -c:a pcm_f32le -f wav ref.wav

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_codec_aac::AacDecoder;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::frame::FrameData;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;

const DEFAULT_SAMPLE: &str = "/var/cache/zstd5/aac-sbr/samples/sample.aac";
const DEFAULT_REFERENCE: &str = "/var/cache/zstd5/aac-sbr/samples/ref_adts.f32";
const FATE_DIR: &str = "/var/cache/zstd5/aac-sbr/fate";

fn snr_db(got: &[f32], want: &[f32]) -> f64 {
    let mut signal = 0.0f64;
    let mut noise = 0.0f64;
    for (&a, &b) in got.iter().zip(want) {
        noise += (a as f64 - b as f64) * (a as f64 - b as f64);
        signal += (b as f64) * (b as f64);
    }
    10.0 * (signal / noise).log10()
}

fn decode_adts(data: &[u8]) -> (Vec<f32>, usize, u32, usize) {
    let params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
    let mut dec = AacDecoder::from_params(&params).expect("open decoder");
    let mut out = Vec::new();
    let mut channels = 0;
    let mut sample_rate = 0;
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
            assert_eq!(audio.nb_samples, 2048, "SBR doubles the frame length");
            channels = audio.planes.len();
            sample_rate = audio.sample_rate;
            frames += 1;
            for i in 0..audio.nb_samples as usize {
                for plane in &audio.planes {
                    let b = &plane.buffer.data()[plane.offset + i * 4..plane.offset + i * 4 + 4];
                    let v = f32::from_ne_bytes(b.try_into().unwrap());
                    assert!(v.is_finite(), "non-finite sample");
                    out.push(v);
                }
            }
        }
        pos += len;
    }
    (out, channels, sample_rate, frames)
}

#[test]
fn he_aac_sample_decodes_and_matches_ffmpeg() {
    let sample_path =
        std::env::var("AAC_SBR_SAMPLE").unwrap_or_else(|_| DEFAULT_SAMPLE.to_string());
    let Ok(adts) = std::fs::read(&sample_path) else {
        eprintln!("skipping: no HE-AAC sample at {sample_path}");
        return;
    };
    let (got, channels, sample_rate, frames) = decode_adts(&adts);
    assert_eq!(channels, 2);
    assert_eq!(sample_rate, 44100, "SBR doubles the 22050 Hz core rate");
    assert!(frames > 400, "decoded {frames} frames");

    let reference_path =
        std::env::var("AAC_SBR_REFERENCE").unwrap_or_else(|_| DEFAULT_REFERENCE.to_string());
    let Ok(ref_bytes) = std::fs::read(&reference_path) else {
        eprintln!("no reference decode at {reference_path}; structural checks only");
        return;
    };
    let want: Vec<f32> = ref_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(got.len(), want.len(), "sample count");

    let snr = snr_db(&got, &want);
    eprintln!("HE-AAC SNR vs FFmpeg: {snr:.2} dB");
    // Measured 135.2 dB overall, lowband 137.0 / highband 120.7, after the
    // QMF window-sign fix (812594b); the floor catches gross regressions.
    assert!(snr > 15.0, "SNR {snr:.2} dB");
}

/// Decode a FATE HE-AAC sample from the local FATE cache and, when its FFmpeg
/// reference decode is present, require a high SNR against it.
fn check_fate_sample(name: &str, sample_rate: u32) {
    let sample_path = format!("{FATE_DIR}/{name}.aac");
    let Ok(adts) = std::fs::read(&sample_path) else {
        eprintln!("skipping: no FATE sample at {sample_path}");
        return;
    };
    let (got, channels, rate, frames) = decode_adts(&adts);
    assert_eq!(channels, 2, "{name}: stereo output");
    assert_eq!(rate, sample_rate, "{name}: SBR doubles the core rate");
    assert!(frames > 100, "{name}: decoded {frames} frames");

    let reference_path = format!("{FATE_DIR}/{name}.f32");
    let Ok(ref_bytes) = std::fs::read(&reference_path) else {
        eprintln!("no reference decode at {reference_path}; structural checks only");
        return;
    };
    let want: Vec<f32> = ref_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(got.len(), want.len(), "{name}: sample count");
    let snr = snr_db(&got, &want);
    eprintln!("{name} HE-AAC SNR vs FFmpeg: {snr:.2} dB");
    // Measured 132.3 dB (SBR) and 134.5 dB (SBR+PS); 80 dB still catches a
    // broken QMF bank or envelope path.
    assert!(snr > 80.0, "{name}: SNR {snr:.2} dB");
}

#[test]
fn fate_he_aac_sbr_sample_matches_ffmpeg() {
    check_fate_sample("cm48", 48_000);
}

#[test]
fn fate_he_aac_ps_sample_matches_ffmpeg() {
    check_fate_sample("ps04", 32_000);
}
