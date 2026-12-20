//! HE-AAC (SBR) 5.1 end-to-end test against the FATE sample.
//!
//! The sample and its FFmpeg reference decode are not part of the repository;
//! the test self-skips when they are absent.  Paths can be overridden with
//! `AAC_SBR_51_SAMPLE` and `AAC_SBR_51_REFERENCE` (interleaved f32le).
//!
//! Sample (FATE `aac/al_sbr_cm_48_5.1.mp4`, extracted to ADTS):
//!   ffmpeg -i al_sbr_cm_48_5.1.mp4 -c copy -f adts 51.aac
//! Reference decode (same build flags as the crate's parity fixtures):
//!   ffmpeg -i al_sbr_cm_48_5.1.mp4 -c:a pcm_f32le -f f32le ref_51.f32

use oxmpeg_codec::decoder::{CodecParameters, Decoder};
use oxmpeg_codec_aac::AacDecoder;
use oxmpeg_core::channel_layout::Channel;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::frame::FrameData;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;

const DEFAULT_SAMPLE: &str = "/var/cache/zstd5/aac-sbr-51/samples/51.aac";
const DEFAULT_REFERENCE: &str = "/var/cache/zstd5/aac-sbr-51/samples/ref_51.f32";

/// Native order of the output planes.  The stream's PCE declares two front
/// CPEs, so FFmpeg (`ff_aac_channel_map`) maps the second pair to FLC/FRC even
/// though the content is nominally 5.1; we must match that, not the tags.
const WANT_CHANNELS: [Channel; 6] = [
    Channel::FrontLeft,
    Channel::FrontRight,
    Channel::FrontCenter,
    Channel::LowFrequency,
    Channel::FrontLeftOfCenter,
    Channel::FrontRightOfCenter,
];

fn decode_adts(data: &[u8]) -> (Vec<f32>, usize, Vec<Channel>, usize) {
    let params = CodecParameters::new(CodecId::Aac, MediaType::Audio);
    let mut dec = AacDecoder::from_params(&params).expect("open decoder");
    let mut out = Vec::new();
    let mut channels = 0;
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
            assert_eq!(audio.nb_samples, 2048, "SBR doubles the frame length");
            assert_eq!(audio.sample_rate, 48000, "SBR doubles the 24 kHz core");
            channels = audio.planes.len();
            order = audio.channel_layout.channels.clone();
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
    (out, channels, order, frames)
}

#[test]
fn he_aac_51_decodes_and_matches_ffmpeg() {
    let sample_path =
        std::env::var("AAC_SBR_51_SAMPLE").unwrap_or_else(|_| DEFAULT_SAMPLE.to_string());
    let Ok(adts) = std::fs::read(&sample_path) else {
        eprintln!("skipping: no HE-AAC 5.1 sample at {sample_path}");
        return;
    };
    let (got, channels, order, frames) = decode_adts(&adts);
    assert_eq!(channels, 6);
    assert_eq!(order, WANT_CHANNELS, "5.1 native channel order");
    assert!(frames > 700, "decoded {frames} frames");

    let reference_path =
        std::env::var("AAC_SBR_51_REFERENCE").unwrap_or_else(|_| DEFAULT_REFERENCE.to_string());
    let Ok(ref_bytes) = std::fs::read(&reference_path) else {
        eprintln!("no reference decode at {reference_path}; structural checks only");
        return;
    };
    let want: Vec<f32> = ref_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(got.len(), want.len(), "sample count");

    // Per-channel SNR, in native order.
    for ch in 0..6 {
        let mut signal = 0.0f64;
        let mut noise = 0.0f64;
        for (i, (&a, &b)) in got.iter().zip(&want).enumerate() {
            if i % 6 != ch {
                continue;
            }
            noise += (a as f64 - b as f64) * (a as f64 - b as f64);
            signal += (b as f64) * (b as f64);
        }
        let snr = 10.0 * (signal / noise).log10();
        eprintln!("HE-AAC 5.1 ch{ch} SNR vs FFmpeg: {snr:.2} dB");
        // Measured per-channel SNR is above 100 dB; the floor catches gross
        // regressions while tolerating different FFmpeg builds.
        assert!(snr > 15.0, "ch{ch} SNR {snr:.2} dB");
    }
}
