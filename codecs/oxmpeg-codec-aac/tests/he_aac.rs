//! HE-AAC (SBR) end-to-end test against the local Nero HE-AAC sample.
//!
//! The sample and its FFmpeg reference decode are not part of the repository;
//! the test self-skips when they are absent.  Paths can be overridden with
//! `AAC_SBR_SAMPLE` and `AAC_SBR_REFERENCE` (interleaved f32le).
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

    let mut signal = 0.0f64;
    let mut noise = 0.0f64;
    for (&a, &b) in got.iter().zip(&want) {
        noise += (a as f64 - b as f64) * (a as f64 - b as f64);
        signal += (b as f64) * (b as f64);
    }
    let snr = 10.0 * (signal / noise).log10();
    eprintln!("HE-AAC SNR vs FFmpeg: {snr:.2} dB");
    // Measured 135.2 dB overall, lowband 137.0 / highband 120.7, after the
    // QMF window-sign fix (812594b); the floor catches gross regressions.
    assert!(snr > 15.0, "SNR {snr:.2} dB");
}
