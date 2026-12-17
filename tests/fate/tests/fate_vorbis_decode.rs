//! Vorbis decode gate: Symphonia adapter parity vs FFmpeg's native decoder.
//!
//! Oxmpeg has no native Vorbis decoder (there is no vorbis crate under
//! `codecs/`). Vorbis decoding goes through the `oxmpeg-symphonia` adapter:
//! the native Ogg demuxer (`oxmpeg-format-ogg`, priority 100, name `ogg`)
//! feeds packets to the `vorbis_symphonia` decoder (priority 50), which
//! wraps Symphonia 0.5's Vorbis decoder. This gate therefore documents
//! *adapter* parity against FFmpeg's native Vorbis decoder, not native
//! Oxmpeg parity.
//!
//! Vorbis is a float codec, so bit-exactness is not expected. The gate
//! asserts measured floors instead: per-case SNR and max absolute sample
//! delta (floors set from the measured values noted on each case, minus a
//! small margin - never loosened silently; update the numbers and this
//! comment together when they change).
//!
//! The vectors are generated at test time with the system `ffmpeg`
//! (native `vorbis` encoder where it supports the channel count, otherwise
//! `libvorbis`) from a deterministic synthetic WAV, so the gate never
//! passes vacuously on a machine without the FATE vorbis samples.
//! FATE-sample coverage remains in `fate_symphonia.rs`; these generated
//! cases cover mono/stereo at several bitrates.
//!
//! Known divergence: FFmpeg trims decoded output to the end granulepos,
//! the adapter does not, so Oxmpeg output can carry a short excess tail
//! (measured 52 frames for libvorbis-encoded files, 820 for
//! native-encoded). SNR/max-delta below are computed over the shared
//! prefix.

mod common;

use std::process::Command;

// Link the registrations this gate exercises: native Ogg demuxer and the
// Symphonia adapter (Vorbis decoder).
use oxmpeg_format_ogg as _;
use oxmpeg_symphonia as _;

use common::TempDir;

const SAMPLE_RATE: u32 = 44_100;
/// Upper bound on the untrimmed tail described in `vorbis_decode_adapter_parity`.
const MAX_EXCESS_FRAMES: usize = 2048;
const DURATION_S: f64 = 3.0;

/// One generated encode case and its measured parity floors.
struct Case {
    name: &'static str,
    channels: u32,
    /// ffmpeg encoder name (`vorbis` = FFmpeg native, `libvorbis`).
    encoder: &'static str,
    bitrate: &'static str,
    /// Native encoder needs `-strict -2`; FFmpeg's native Vorbis encoder
    /// only supports stereo, so mono cases use libvorbis.
    strict2: bool,
    /// Measured SNR floor in dB (measured value minus margin, see below).
    min_snr_db: f64,
    /// Measured max |delta| ceiling (measured value plus headroom).
    max_delta: f64,
}

// Floors are measured values minus margin, from system ffmpeg n9.1
// (`-f f32le` reference decode) vs Oxmpeg in-process decode of the same
// generated bitstreams (deterministic signal below), 2026-12-14:
//   mono64_libvorbis:    SNR 137.94 dB, max delta 2.980e-7
//   stereo96_libvorbis:  SNR 137.94 dB, max delta 2.980e-7
//   stereo256_libvorbis: SNR 137.85 dB, max delta 2.980e-7
//   stereo128_native:    SNR 138.04 dB, max delta 2.980e-7
// SNR floors are the measured SNR minus 10 dB (rounded down); delta
// ceilings are 10x the measured max. A CLI cross-check on an independent
// Python-generated signal landed in the same band (137.80-137.93 dB,
// max delta <= 3.576e-7). Do not loosen these without re-measuring.
const CASES: &[Case] = &[
    Case {
        name: "mono64_libvorbis",
        channels: 1,
        encoder: "libvorbis",
        bitrate: "64k",
        strict2: false,
        min_snr_db: 127.0,
        max_delta: 3.0e-6,
    },
    Case {
        name: "stereo96_libvorbis",
        channels: 2,
        encoder: "libvorbis",
        bitrate: "96k",
        strict2: false,
        min_snr_db: 127.0,
        max_delta: 3.0e-6,
    },
    Case {
        name: "stereo256_libvorbis",
        channels: 2,
        encoder: "libvorbis",
        bitrate: "256k",
        strict2: false,
        min_snr_db: 127.0,
        max_delta: 3.0e-6,
    },
    Case {
        name: "stereo128_native",
        channels: 2,
        encoder: "vorbis",
        bitrate: "128k",
        strict2: true,
        min_snr_db: 128.0,
        max_delta: 3.0e-6,
    },
];

/// Deterministic synthetic signal: per-channel sine mixes for the first
/// two seconds, a 200->2000 Hz sweep in the last second, plus low-level
/// LCG noise.
fn synth_samples(channels: u32) -> Vec<f32> {
    let n = (SAMPLE_RATE as f64 * DURATION_S) as usize;
    let freqs_left: &[f64] = if channels == 1 {
        &[220.0, 440.0, 880.0, 1760.0]
    } else {
        &[196.0, 392.0, 784.0]
    };
    let freqs_right: &[f64] = &[262.0, 523.0, 1046.0, 2093.0];
    let mut state: u32 = 0x1234_5678;
    let mut next_noise = move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f64 / 16_777_216.0 * 2.0 - 1.0
    };
    let mut out = Vec::with_capacity(n * channels as usize);
    for i in 0..n {
        let t = i as f64 / SAMPLE_RATE as f64;
        for ch in 0..channels {
            let fs: &[f64] = if ch == 0 { freqs_left } else { freqs_right };
            let v = if t < 2.0 {
                fs.iter()
                    .map(|f| (2.0 * std::f64::consts::PI * f * t).sin())
                    .sum::<f64>()
                    / fs.len() as f64
                    * 0.7
            } else {
                let ts = t - 2.0;
                // Phase integral of 200 + 1800*ts Hz.
                let phase = 2.0 * std::f64::consts::PI * (200.0 * ts + 900.0 * ts * ts);
                0.6 * phase.sin()
            };
            let v = v + 0.08 * next_noise();
            out.push(v.clamp(-0.95, 0.95) as f32);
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
    std::fs::write(path, wav).expect("write synthetic wav");
}

fn ffmpeg_encode(case: &Case, wav: &str, ogg: &str) -> bool {
    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-y",
        "-v",
        "error",
        "-i",
        wav,
        "-c:a",
        case.encoder,
        "-b:a",
        case.bitrate,
    ]);
    if case.strict2 {
        cmd.arg("-strict").arg("-2");
    }
    cmd.arg(ogg);
    match cmd.output() {
        Ok(o) if o.status.success() => true,
        Ok(o) => {
            eprintln!(
                "encode {} failed: {}",
                case.name,
                String::from_utf8_lossy(&o.stderr)
            );
            false
        }
        Err(e) => {
            eprintln!("ffmpeg unavailable: {e}");
            false
        }
    }
}

fn ffmpeg_decode_f32(path: &str, channels: u32) -> Option<Vec<f32>> {
    let output = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-i",
            path,
            "-f",
            "f32le",
            "-ar",
            &SAMPLE_RATE.to_string(),
            "-ac",
            &channels.to_string(),
            "-",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        eprintln!(
            "ffmpeg decode failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        return None;
    }
    Some(bytes_to_f32(&output.stdout))
}

fn bytes_to_f32(data: &[u8]) -> Vec<f32> {
    data.chunks_exact(4)
        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Decode through Oxmpeg exactly as the CLI pipeline does for .ogg input:
/// probed demuxer -> decoder chosen by registry -> packed f32 frames.
/// Returns (interleaved f32 samples, sample_format name, channels, rate).
fn oxmpeg_decode_f32(path: &str) -> (Vec<f32>, String, u32, u32) {
    use oxmpeg_codec::decoder::DecoderBuilder;
    use oxmpeg_core::error::Error;
    use oxmpeg_format::context::InputContext;

    let mut ctx = InputContext::open(path).unwrap_or_else(|e| panic!("demux open {path}: {e}"));
    let params = ctx.streams[0].codec_params.clone();
    let mut decoder = DecoderBuilder::new(params).open().expect("vorbis decoder");

    let mut pcm: Vec<u8> = Vec::new();
    let mut fmt_name = String::new();
    let mut channels = 0u32;
    let mut rate = 0u32;
    let mut drain = |decoder: &mut Box<dyn oxmpeg_codec::decoder::Decoder>, done: bool| loop {
        match decoder.receive_frame() {
            Ok(frame) => {
                if let Some(audio) = frame.audio() {
                    fmt_name = format!("{:?}", audio.format);
                    channels = audio.channel_layout.nb_channels as u32;
                    rate = audio.sample_rate;
                    for plane in &audio.planes {
                        pcm.extend_from_slice(plane.buffer.data());
                    }
                }
            }
            Err(Error::Again) if !done => break,
            Err(Error::Eof | Error::Again) => break,
            Err(e) => panic!("decode error: {e}"),
        }
    };
    loop {
        match ctx.read_packet() {
            Ok(packet) => {
                decoder.send_packet(Some(&packet)).expect("send packet");
                drain(&mut decoder, false);
            }
            Err(Error::Eof) => break,
            Err(e) => panic!("demux error: {e}"),
        }
    }
    decoder.send_packet(None).expect("send flush");
    drain(&mut decoder, true);
    (bytes_to_f32(&pcm), fmt_name, channels, rate)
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

#[test]
fn vorbis_decoder_is_symphonia_adapter() {
    use oxmpeg_codec::registry;
    use oxmpeg_core::codec_id::CodecId;
    let factory = registry::find_decoder(CodecId::Vorbis).expect("no Vorbis decoder registered");
    let desc = factory.descriptor();
    assert_eq!(
        desc.name, "vorbis_symphonia",
        "Vorbis must come from the Symphonia adapter (no native decoder exists)"
    );
    assert_eq!(desc.priority, 50);
}

#[test]
fn vorbis_decode_adapter_parity() {
    // The measured SNR/max-delta floors below were taken with FFmpeg 9.1.
    common::require_interop_ffmpeg("ffmpeg");
    let dir = TempDir::new("vorbis-decode");
    let mut checked = 0usize;
    for case in CASES {
        let samples = synth_samples(case.channels);
        let wav = dir.path(&format!("{}_src.wav", case.name));
        let ogg = dir.path(&format!("{}.ogg", case.name));
        write_wav_s16(&wav, &samples, case.channels);
        if !ffmpeg_encode(case, &wav, &ogg) {
            eprintln!("SKIP case {}: ffmpeg encode unavailable/failed", case.name);
            continue;
        }
        // The probed demuxer for the generated .ogg must be the native
        // Ogg demuxer, which is what feeds the adapter decoder in the
        // normal pipeline.
        {
            use oxmpeg_format::demuxer::ProbeData;
            use oxmpeg_format::registry;
            let bytes = std::fs::read(&ogg).expect("read ogg");
            let probe = ProbeData {
                filename: &ogg,
                buf: &bytes[..bytes.len().min(4096)],
            };
            let factory = registry::probe(&probe).expect("no demuxer probed for generated ogg");
            assert_eq!(
                factory.descriptor().name,
                "ogg",
                "expected native ogg demuxer on probe"
            );
            assert_eq!(factory.descriptor().priority, 100);
        }
        let (ox, fmt, channels, rate) = oxmpeg_decode_f32(&ogg);
        assert_eq!(fmt, "Flt", "adapter must deliver packed f32, got {fmt}");
        assert_eq!(channels, case.channels, "{}: channel count", case.name);
        assert_eq!(rate, SAMPLE_RATE, "{}: sample rate", case.name);
        let Some(reference) = ffmpeg_decode_f32(&ogg, case.channels) else {
            eprintln!("SKIP case {}: ffmpeg decode unavailable", case.name);
            continue;
        };
        // FFmpeg trims the final packet to the end granulepos; the
        // adapter emits the whole last decoded packet, so Oxmpeg may
        // carry a bounded tail of excess frames with no counterpart in
        // the reference. Measured excess on the generated cases:
        // 52 frames (libvorbis) and 820 frames (native encoder). The
        // shared prefix must match at the floors below, Oxmpeg must not
        // be short, and the excess must stay within one maximum-size
        // Vorbis block (2048 samples at 44.1 kHz).
        let excess_frames = (ox.len() / case.channels as usize)
            .saturating_sub(reference.len() / case.channels as usize);
        assert!(
            ox.len() >= reference.len(),
            "{}: oxmpeg shorter than ffmpeg (oxmpeg={} ffmpeg={} samples)",
            case.name,
            ox.len(),
            reference.len()
        );
        assert!(
            excess_frames <= MAX_EXCESS_FRAMES,
            "{}: excess tail {excess_frames} frames above bound {MAX_EXCESS_FRAMES}",
            case.name
        );
        let (snr, max_delta) = snr_and_max(&reference, &ox);
        eprintln!(
            "{}: SNR={snr:.2} dB max_delta={max_delta:.3e} samples={} excess_frames={excess_frames}",
            case.name,
            reference.len()
        );
        assert!(
            snr >= case.min_snr_db,
            "{}: SNR {snr:.2} dB below floor {:.2} dB",
            case.name,
            case.min_snr_db
        );
        assert!(
            max_delta <= case.max_delta,
            "{}: max delta {max_delta:.3e} above ceiling {:.3e}",
            case.name,
            case.max_delta
        );
        checked += 1;
    }
    oxmpeg_fate::skip_if_no_samples!(checked, "generated Vorbis");
}
