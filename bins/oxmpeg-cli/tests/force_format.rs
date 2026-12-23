//! `-f` format forcing through the real CLI binary.
//!
//! A named demuxer must be used even when probing would pick another one (or
//! none), and a named muxer must be used even when the output has no
//! extension. Mirrors FFmpeg's `av_find_input_format()` / `av_guess_format()`
//! by name. Each media case remuxes the same file twice (auto-detected vs
//! forced) and compares the muxed bytes, so the demuxed packets must match.

use std::path::PathBuf;
use std::process::{Command, Output};

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
        .args(args)
        .output()
        .expect("spawn oxmpeg-cli")
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("oxmpeg-force-format-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create test temp dir");
        Self(dir)
    }

    fn path(&self, name: &str) -> String {
        self.0.join(name).to_string_lossy().into_owned()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// 16-bit mono PCM WAV with a square wave.
fn wav_bytes() -> Vec<u8> {
    const SAMPLE_RATE: u32 = 8000;
    const SAMPLES: usize = 800;
    let mut data = Vec::with_capacity(SAMPLES * 2);
    for i in 0..SAMPLES {
        let sample: i16 = if (i / 16) % 2 == 0 { 8000 } else { -8000 };
        data.extend_from_slice(&sample.to_le_bytes());
    }

    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    wav.extend_from_slice(&(SAMPLE_RATE * 2).to_le_bytes()); // byte rate
    wav.extend_from_slice(&2u16.to_le_bytes()); // block align
    wav.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
    wav.extend_from_slice(&data);
    wav
}

/// Two SubRip cues.
fn srt_text() -> &'static str {
    "1\n00:00:00,000 --> 00:00:01,000\nHello\n\n2\n00:00:02,000 --> 00:00:03,500\nWorld\n"
}

/// MPEG-1 Layer III frames: `0xFFFB9000` is 128 kbit/s at 44100 Hz, stereo.
fn mp3_bytes(frames: usize) -> Vec<u8> {
    const FRAME_SIZE: usize = 144 * 128_000 / 44_100;
    let mut data = Vec::with_capacity(FRAME_SIZE * frames);
    for _ in 0..frames {
        let mut frame = vec![0u8; FRAME_SIZE];
        frame[..4].copy_from_slice(&0xFFFB_9000u32.to_be_bytes());
        data.extend(frame);
    }
    data
}

/// Remux `input` to `output` with stream copy, optionally forcing the input
/// demuxer, and return the muxed bytes.
fn remux(forced: Option<&str>, input: &str, output_format: &str, output: &str) -> Vec<u8> {
    let mut args = vec!["-hide_banner", "-y"];
    if let Some(name) = forced {
        args.extend(["-f", name]);
    }
    args.extend(["-i", input, "-c", "copy", "-f", output_format, output]);
    let out = run(&args);
    assert!(
        out.status.success(),
        "remux failed (forced={forced:?}): {}",
        stderr(&out)
    );
    std::fs::read(output).expect("read remuxed output")
}

/// Remux `bytes` twice, once auto-detected and once with `-f demuxer`, and
/// require identical output.
fn assert_forced_matches_auto(tag: &str, bytes: &[u8], demuxer: &str, muxer: &str) {
    let dir = TempDir::new(tag);
    let input = dir.path("input.bin");
    std::fs::write(&input, bytes).expect("write input");

    let auto = remux(None, &input, muxer, &dir.path("auto.out"));
    let forced = remux(Some(demuxer), &input, muxer, &dir.path("forced.out"));
    assert!(!auto.is_empty(), "{tag}: empty auto-detected output");
    assert_eq!(
        auto, forced,
        "{tag}: `-f {demuxer}` output differs from the auto-detected output"
    );
}

#[test]
fn forcing_wav_input_matches_auto_detection() {
    assert_forced_matches_auto("wav", &wav_bytes(), "wav", "wav");
}

#[test]
fn forcing_mp3_input_matches_auto_detection() {
    assert_forced_matches_auto("mp3", &mp3_bytes(4), "mp3", "mp3");
}

#[test]
fn forcing_srt_input_matches_auto_detection() {
    assert_forced_matches_auto("srt", srt_text().as_bytes(), "srt", "srt");
}

/// FFmpeg matches format names case-insensitively (`av_match_name`).
#[test]
fn format_names_are_case_insensitive() {
    let dir = TempDir::new("case");
    let input = dir.path("input.bin");
    std::fs::write(&input, wav_bytes()).expect("write input");

    let lower = remux(Some("wav"), &input, "wav", &dir.path("lower.out"));
    let upper = remux(Some("WAV"), &input, "WAV", &dir.path("upper.out"));
    assert_eq!(lower, upper, "`-f WAV` differs from `-f wav`");
}

/// The output `-f` names the muxer even when the output path has no
/// extension to guess from.
#[test]
fn output_format_selects_muxer_without_extension() {
    let dir = TempDir::new("no-extension");
    let input = dir.path("input.bin");
    std::fs::write(&input, wav_bytes()).expect("write input");
    let output = dir.path("output_without_extension");

    let out = run(&[
        "-hide_banner",
        "-y",
        "-i",
        &input,
        "-c",
        "copy",
        "-f",
        "wav",
        &output,
    ]);
    assert!(out.status.success(), "mux failed: {}", stderr(&out));
    let bytes = std::fs::read(&output).expect("read output");
    assert!(
        bytes.starts_with(b"RIFF"),
        "output is not a WAV file: {:?}",
        &bytes[..bytes.len().min(4)]
    );
}

/// The wav demuxer lists `w64` among its extensions; forcing `-f wav` on a
/// Wave64 file must select it by name instead of the w64 demuxer.
#[test]
fn wav_demuxer_can_be_forced_on_wave64() {
    let dir = TempDir::new("w64");
    let wav = dir.path("input.wav");
    std::fs::write(&wav, wav_bytes()).expect("write wav");
    let w64 = dir.path("input.w64");
    let out = run(&[
        "-hide_banner",
        "-y",
        "-i",
        &wav,
        "-c",
        "copy",
        "-f",
        "w64",
        &w64,
    ]);
    assert!(out.status.success(), "w64 mux failed: {}", stderr(&out));

    let forced = remux(Some("wav"), &w64, "wav", &dir.path("forced.wav"));
    assert!(!forced.is_empty(), "empty output from forced wav demuxer");
}

/// An unknown demuxer name is rejected up front with FFmpeg's message, not a
/// probe failure or a panic.
#[test]
fn unknown_input_format_is_a_clean_error() {
    let dir = TempDir::new("unknown-input");
    let input = dir.path("input.wav");
    std::fs::write(&input, wav_bytes()).expect("write input");

    let out = run(&[
        "-hide_banner",
        "-f",
        "no_such_format",
        "-i",
        &input,
        &dir.path("out.wav"),
    ]);
    assert_eq!(out.status.code(), Some(1), "stderr: {}", stderr(&out));
    let err = stderr(&out);
    assert!(
        err.contains("Unknown input format: 'no_such_format'"),
        "missing FFmpeg-style message: {err}"
    );
    assert!(!err.contains("panicked"), "cli panicked: {err}");
}

/// An unknown muxer name is a clean error too.
#[test]
fn unknown_output_format_is_a_clean_error() {
    let dir = TempDir::new("unknown-output");
    let input = dir.path("input.wav");
    std::fs::write(&input, wav_bytes()).expect("write input");

    let out = run(&[
        "-hide_banner",
        "-i",
        &input,
        "-c",
        "copy",
        "-f",
        "no_such_format",
        &dir.path("out.bin"),
    ]);
    assert_eq!(out.status.code(), Some(1), "stderr: {}", stderr(&out));
    let err = stderr(&out);
    assert!(
        err.contains("Muxer not found") || err.contains("no_such_format"),
        "unclear error: {err}"
    );
    assert!(!err.contains("panicked"), "cli panicked: {err}");
}

/// Forcing a demuxer that cannot parse the data fails with an error that
/// names the format, not a panic.
#[test]
fn wrong_forced_input_format_fails() {
    let dir = TempDir::new("wrong-input");
    let input = dir.path("input.wav");
    std::fs::write(&input, wav_bytes()).expect("write input");

    let out = run(&[
        "-hide_banner",
        "-f",
        "mp3",
        "-i",
        &input,
        &dir.path("out.wav"),
    ]);
    assert_eq!(out.status.code(), Some(1), "stderr: {}", stderr(&out));
    let err = stderr(&out);
    assert!(err.to_lowercase().contains("mp3"), "unclear error: {err}");
    assert!(!err.contains("panicked"), "cli panicked: {err}");
}
