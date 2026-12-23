//! CLI Vorbis E2E gate: WAV -> oxmpeg-cli -c:a vorbis -f ogg -> native decode.
//!
//! The Vorbis encoder adapter is registered in the CLI binary; this test runs
//! the real binary end to end and checks the produced Ogg stream decodes back
//! to the source signal with the native Vorbis decoder. The native decoder's
//! output is also compared sample-for-sample against FFmpeg's reference decode
//! of the same stream (sample count, SNR and max delta).

use std::process::Command;

use oxmpeg_codec::decoder::DecoderBuilder;
use oxmpeg_core::error::Error;
use oxmpeg_format::context::InputContext;

// Keep the native registrations linked into the test binary. The native
// Vorbis decoder (priority 100) must win over the Symphonia adapter (50).
use oxmpeg_codec_pcm as _;
use oxmpeg_codec_vorbis as _;
use oxmpeg_format_ogg as _;
use oxmpeg_format_wav as _;
use oxmpeg_symphonia as _;

const SAMPLE_RATE: u32 = 44_100;
const CHANNELS: usize = 2;
const SECONDS: usize = 2;

fn tmp_dir() -> std::path::PathBuf {
    let dir = std::env::temp_dir().join("oxmpeg-cli-vorbis-encode");
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Deterministic stereo chirp (200 Hz -> 2 kHz) with a second harmonic.
fn source_samples() -> Vec<i16> {
    let n = SAMPLE_RATE as usize * SECONDS;
    let mut out = Vec::with_capacity(n * CHANNELS);
    let mut phase = 0.0f64;
    for i in 0..n {
        let t = i as f64 / SAMPLE_RATE as f64;
        let freq = 200.0 + 1800.0 * t / SECONDS as f64;
        phase += 2.0 * std::f64::consts::PI * freq / SAMPLE_RATE as f64;
        let envelope = 0.5 + 0.5 * (2.0 * std::f64::consts::PI * t / SECONDS as f64).sin();
        let left = (envelope * (0.4 * phase.sin() + 0.15 * (2.0 * phase).sin())) as f32;
        let right = (envelope * (0.4 * (phase + 0.3).sin() + 0.15 * (2.0 * phase).sin())) as f32;
        out.push((left * 32767.0) as i16);
        out.push((right * 32767.0) as i16);
    }
    out
}

fn write_wav(path: &std::path::Path, samples: &[i16]) {
    let data_len = (samples.len() * 2) as u32;
    let mut bytes = Vec::with_capacity(44 + data_len as usize);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes()); // PCM
    bytes.extend_from_slice(&(CHANNELS as u16).to_le_bytes());
    bytes.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    bytes.extend_from_slice(&(SAMPLE_RATE * CHANNELS as u32 * 2).to_le_bytes());
    bytes.extend_from_slice(&((CHANNELS as u16) * 2).to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_len.to_le_bytes());
    for s in samples {
        bytes.extend_from_slice(&s.to_le_bytes());
    }
    std::fs::write(path, bytes).unwrap();
}

/// Convert one decoded audio frame into interleaved f32 samples.
fn frame_to_f32(audio: &oxmpeg_core::frame::AudioFrameData) -> Vec<f32> {
    use oxmpeg_core::sample_format::SampleFormat;
    let channels = audio.channel_layout.nb_channels.max(1) as usize;
    let nb_samples = audio.nb_samples as usize;
    let plane_bytes = |index: usize| -> &[u8] {
        let plane = &audio.planes[index];
        &plane.buffer.data()[plane.offset..]
    };
    match audio.format {
        SampleFormat::S16 => plane_bytes(0)
            .chunks_exact(2)
            .take(nb_samples * channels)
            .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
            .collect(),
        SampleFormat::Flt => plane_bytes(0)
            .chunks_exact(4)
            .take(nb_samples * channels)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        SampleFormat::Fltp => {
            // Planar float: one plane per channel, interleave afterwards.
            let mut out = vec![0.0f32; nb_samples * channels];
            for (ch, plane) in audio.planes.iter().take(channels).enumerate() {
                let bytes = &plane.buffer.data()[plane.offset..];
                for (i, sample) in bytes.chunks_exact(4).take(nb_samples).enumerate() {
                    out[i * channels + ch] =
                        f32::from_le_bytes([sample[0], sample[1], sample[2], sample[3]]);
                }
            }
            out
        }
        other => panic!("unsupported decoded sample format {other:?}"),
    }
}

/// Decode every packet of `path` and return interleaved f32 samples.
fn decode_to_f32(path: &str) -> Vec<f32> {
    let mut ctx = InputContext::open(path).unwrap();
    let params = ctx.streams[0].codec_params.clone();
    let mut decoder = DecoderBuilder::new(params).open().unwrap();
    let mut out = Vec::new();
    let mut drain = |decoder: &mut dyn oxmpeg_codec::decoder::Decoder| loop {
        match decoder.receive_frame() {
            Ok(frame) => {
                if let Some(audio) = frame.audio() {
                    out.extend(frame_to_f32(audio));
                }
            }
            Err(Error::Again | Error::Eof) => break,
            Err(e) => panic!("decode error: {e}"),
        }
    };
    loop {
        match ctx.read_packet() {
            Ok(pkt) => {
                decoder.send_packet(Some(&pkt)).unwrap();
                drain(&mut *decoder);
            }
            Err(Error::Eof) => break,
            Err(e) => panic!("demux error: {e}"),
        }
    }
    decoder.send_packet(None).unwrap();
    drain(&mut *decoder);
    out
}

/// Decode with FFmpeg to interleaved f32 at the source rate/layout.
fn ffmpeg_decode_f32(path: &str) -> Vec<f32> {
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
            &CHANNELS.to_string(),
            "-",
        ])
        .output()
        .expect("run ffmpeg reference decode");
    assert!(
        output.status.success(),
        "ffmpeg decode failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output
        .stdout
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Signal-to-noise ratio and max absolute error of `test` against `reference`.
fn snr_and_max(reference: &[f32], test: &[f32]) -> (f64, f64) {
    let n = reference.len().min(test.len());
    let mut signal = 0.0f64;
    let mut noise = 0.0f64;
    let mut max_err = 0.0f64;
    for i in 0..n {
        let r = reference[i] as f64;
        let t = test[i] as f64;
        signal += r * r;
        noise += (r - t) * (r - t);
        max_err = max_err.max((r - t).abs());
    }
    let snr = if noise == 0.0 {
        f64::INFINITY
    } else if signal == 0.0 {
        0.0
    } else {
        10.0 * (signal / noise).log10()
    };
    (snr, max_err)
}

#[test]
fn test_cli_encodes_wav_to_ogg_vorbis() {
    use oxmpeg_codec::registry;
    use oxmpeg_core::codec_id::CodecId;

    // The native decoder must be the one selected for Vorbis, not the
    // Symphonia adapter (priority 100 vs 50).
    let factory = registry::find_decoder(CodecId::Vorbis).expect("Vorbis decoder registered");
    assert_eq!(
        factory.descriptor().name,
        "vorbis",
        "native Vorbis decoder must win over the adapter"
    );
    assert_eq!(factory.descriptor().priority, 100);

    let dir = tmp_dir();
    let wav = dir.join("in.wav");
    let ogg = dir.join("out.ogg");
    let samples = source_samples();
    write_wav(&wav, &samples);

    let output = Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
        .args([
            "-y",
            "-i",
            wav.to_str().unwrap(),
            "-c:a",
            "vorbis",
            "-f",
            "ogg",
            ogg.to_str().unwrap(),
        ])
        .output()
        .expect("run oxmpeg-cli");
    assert!(
        output.status.success(),
        "oxmpeg-cli failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let bytes = std::fs::read(&ogg).unwrap();
    assert!(bytes.starts_with(b"OggS"), "output is not an Ogg stream");
    assert!(bytes.len() > 1000, "Ogg output suspiciously small");

    let decoded = decode_to_f32(ogg.to_str().unwrap());
    let source: Vec<f32> = samples.iter().map(|s| *s as f32 / 32768.0).collect();
    assert!(!decoded.is_empty(), "decoded no samples");
    assert!(
        decoded.len() + CHANNELS * 128 >= source.len(),
        "decoded stream shorter than source: decoded={} source={}",
        decoded.len(),
        source.len()
    );

    // The lossy encode must still resemble the source (measured 39.46 dB with
    // the native decoder; keep a wide margin).
    const SOURCE_SNR_FLOOR_DB: f64 = 25.0;
    let (source_snr, _) = snr_and_max(&source, &decoded);
    eprintln!("CLI vorbis encode: source vs native SNR={source_snr:.2} dB");
    assert!(
        source_snr > SOURCE_SNR_FLOOR_DB,
        "CLI Vorbis encode SNR too low: {source_snr:.2} dB (floor {SOURCE_SNR_FLOOR_DB} dB)"
    );

    // Native decoder vs FFmpeg on the same stream: both trim to the end
    // granulepos, so the sample counts must match exactly. Vorbis is float
    // and the IMDCT FFT differs, so bit-exactness is not expected; assert
    // measured SNR/max-delta floors instead.
    let reference = ffmpeg_decode_f32(ogg.to_str().unwrap());
    assert_eq!(
        decoded.len(),
        reference.len(),
        "native decoder sample count differs from ffmpeg (native={} ffmpeg={})",
        decoded.len(),
        reference.len()
    );
    let (snr, max_err) = snr_and_max(&reference, &decoded);
    eprintln!("native vs ffmpeg: SNR={snr:.2} dB max_delta={max_err:.3e}");
    const FFMPEG_SNR_FLOOR_DB: f64 = 120.0;
    const FFMPEG_MAX_DELTA: f64 = 1.0e-5;
    assert!(
        snr > FFMPEG_SNR_FLOOR_DB,
        "native vs ffmpeg SNR too low: {snr:.2} dB (floor {FFMPEG_SNR_FLOOR_DB} dB)"
    );
    assert!(
        max_err < FFMPEG_MAX_DELTA,
        "native vs ffmpeg max delta too high: {max_err:.3e} (ceiling {FFMPEG_MAX_DELTA:.1e})"
    );
}
