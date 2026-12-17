//! End-to-end parity gate against FFmpeg's native Vorbis decoder.
//!
//! Generates deterministic mono/stereo signals, encodes them with the system
//! `ffmpeg` (the native `vorbis` encoder and `libvorbis`), decodes the
//! `.ogg` in-process through the native Ogg demuxer and this crate's
//! decoder, and compares the result with `ffmpeg -i in.ogg -f f32le -`.
//!
//! Vorbis is a float codec and this decoder uses a different FFT inside the
//! IMDCT, so bit-exactness is not expected; the gate asserts measured SNR
//! and max-delta floors.

use std::process::Command;

use oxmpeg_codec::decoder::DecoderBuilder;
use oxmpeg_core::error::Error;
use oxmpeg_format::context::InputContext;

// Link the registrations this gate exercises: native Ogg demuxer and the
// native Vorbis decoder.
use oxmpeg_codec_vorbis as _;
use oxmpeg_format_ogg as _;

const SAMPLE_RATE: u32 = 44_100;
const DURATION_S: f64 = 2.0;

fn synth_samples(channels: u32) -> Vec<f32> {
    let n = (SAMPLE_RATE as f64 * DURATION_S) as usize;
    let mut state: u32 = 0x1234_5678;
    let mut next_noise = move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f64 / 16_777_216.0 * 2.0 - 1.0
    };
    let mut out = Vec::with_capacity(n * channels as usize);
    for i in 0..n {
        let t = i as f64 / SAMPLE_RATE as f64;
        for ch in 0..channels {
            let base = if ch == 0 { 220.0 } else { 330.0 };
            let v = 0.55 * (2.0 * std::f64::consts::PI * base * t).sin()
                + 0.25 * (2.0 * std::f64::consts::PI * (base * 2.5) * t).sin()
                + 0.1 * (2.0 * std::f64::consts::PI * (300.0 + 900.0 * t) * t).sin();
            out.push((v + 0.05 * next_noise()).clamp(-0.95, 0.95) as f32);
        }
    }
    out
}

fn write_wav_s16(path: &str, samples: &[f32], channels: u32) {
    let mut data: Vec<u8> = Vec::with_capacity(samples.len() * 2);
    for s in samples {
        let v = (s * 32767.0).round().clamp(-32767.0, 32767.0) as i16;
        data.extend_from_slice(&v.to_le_bytes());
    }
    let byte_rate = SAMPLE_RATE * channels * 2;
    let mut wav: Vec<u8> = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&((36 + data.len()) as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&(channels as u16).to_le_bytes());
    wav.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&(2 * channels as u16).to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
    wav.extend_from_slice(&data);
    std::fs::write(path, wav).expect("write wav");
}

fn ffmpeg_encode(wav: &str, ogg: &str, encoder: &str, bitrate: &str) -> bool {
    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-y", "-v", "error", "-i", wav, "-c:a", encoder, "-b:a", bitrate,
    ]);
    if encoder == "vorbis" {
        // The native encoder is experimental.
        cmd.arg("-strict").arg("-2");
    }
    cmd.arg(ogg);
    match cmd.output() {
        Ok(o) if o.status.success() => true,
        Ok(o) => {
            eprintln!("encode failed: {}", String::from_utf8_lossy(&o.stderr));
            false
        }
        Err(e) => {
            eprintln!("ffmpeg unavailable: {e}");
            false
        }
    }
}

fn ffmpeg_decode_f32(path: &str) -> Option<Vec<f32>> {
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-i", path, "-f", "f32le", "-"])
        .output()
        .ok()?;
    if !output.status.success() {
        eprintln!(
            "ffmpeg decode failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        return None;
    }
    Some(
        output
            .stdout
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    )
}

/// Decode through the native Ogg demuxer and the native Vorbis decoder,
/// returning interleaved f32 samples.
fn oxmpeg_decode_f32(path: &str) -> Vec<f32> {
    let mut ctx = InputContext::open(path).expect("demux open");
    let params = ctx.streams[0].codec_params.clone();
    let mut decoder = DecoderBuilder::new(params).open().expect("vorbis decoder");

    let mut out: Vec<f32> = Vec::new();
    let drain = |decoder: &mut Box<dyn oxmpeg_codec::decoder::Decoder>, out: &mut Vec<f32>| loop {
        match decoder.receive_frame() {
            Ok(frame) => {
                if let Some(audio) = frame.audio() {
                    let planes: Vec<Vec<f32>> = audio
                        .planes
                        .iter()
                        .map(|p| {
                            p.buffer
                                .data()
                                .chunks_exact(4)
                                .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                                .collect()
                        })
                        .collect();
                    for i in 0..audio.nb_samples as usize {
                        for plane in &planes {
                            out.push(plane[i]);
                        }
                    }
                }
            }
            Err(Error::Again | Error::Eof) => break,
            Err(e) => panic!("decode error: {e}"),
        }
    };
    loop {
        match ctx.read_packet() {
            Ok(packet) => {
                decoder.send_packet(Some(&packet)).expect("send packet");
                drain(&mut decoder, &mut out);
            }
            Err(Error::Eof) => break,
            Err(e) => panic!("demux error: {e}"),
        }
    }
    decoder.send_packet(None).expect("flush");
    drain(&mut decoder, &mut out);
    out
}

fn snr_and_max(reference: &[f32], test: &[f32]) -> (f64, f64) {
    let n = reference.len().min(test.len());
    let mut sig = 0.0f64;
    let mut noise = 0.0f64;
    let mut max_err = 0.0f64;
    for i in 0..n {
        let r = reference[i] as f64;
        let e = (reference[i] - test[i]) as f64;
        sig += r * r;
        noise += e * e;
        max_err = max_err.max(e.abs());
    }
    let snr = if noise == 0.0 {
        f64::INFINITY
    } else if sig == 0.0 {
        0.0
    } else {
        10.0 * (sig / noise).log10()
    };
    (snr, max_err)
}

fn run_case(name: &str, channels: u32, encoder: &str, bitrate: &str, min_snr: f64, max_delta: f64) {
    let dir = std::env::temp_dir().join(format!("vorbis-parity-{name}"));
    std::fs::create_dir_all(&dir).unwrap();
    let wav = dir.join("src.wav").to_string_lossy().into_owned();
    let ogg = dir.join("test.ogg").to_string_lossy().into_owned();

    let samples = synth_samples(channels);
    write_wav_s16(&wav, &samples, channels);
    if !ffmpeg_encode(&wav, &ogg, encoder, bitrate) {
        eprintln!("SKIP {name}: ffmpeg encode unavailable");
        return;
    }
    let reference = ffmpeg_decode_f32(&ogg).expect("ffmpeg reference decode");
    let got = oxmpeg_decode_f32(&ogg);

    let len_diff = got.len() as i64 - reference.len() as i64;
    let (snr, max_err) = snr_and_max(&reference, &got);
    eprintln!(
        "{name}: channels={channels} ref={} got={} len_diff={len_diff} SNR={snr:.2} dB max={max_err:.3e}",
        reference.len(),
        got.len()
    );
    assert_eq!(
        len_diff, 0,
        "{name}: sample count mismatch vs ffmpeg (diff {len_diff})"
    );
    assert!(
        snr >= min_snr,
        "{name}: SNR {snr:.2} dB below floor {min_snr}"
    );
    assert!(
        max_err <= max_delta,
        "{name}: max delta {max_err:.3e} above {max_delta:.3e}"
    );
}

// Measured on 2026-12-17 against system ffmpeg n9.1:
//   mono_libvorbis:   SNR 138.80 dB, max delta 2.980e-7
//   stereo_libvorbis: SNR 138.97 dB, max delta 2.980e-7
//   stereo_native:    SNR 138.96 dB, max delta 2.980e-7
// Floors are the measured SNR minus 10 dB and 10x the measured max delta.
#[test]
fn vorbis_parity_mono_libvorbis() {
    run_case("mono_libvorbis", 1, "libvorbis", "64k", 128.0, 3e-6);
}

#[test]
fn vorbis_parity_stereo_libvorbis() {
    run_case("stereo_libvorbis", 2, "libvorbis", "128k", 128.0, 3e-6);
}

#[test]
fn vorbis_parity_stereo_native_encoder() {
    run_case("stereo_native", 2, "vorbis", "128k", 128.0, 3e-6);
}

#[test]
fn vorbis_parity_stereo_high_quality() {
    // Higher quality uses the large blocks more often (larger IMDCTs and
    // the long-window overlap paths).
    run_case("stereo_hq_libvorbis", 2, "libvorbis", "500k", 128.0, 3e-6);
}
