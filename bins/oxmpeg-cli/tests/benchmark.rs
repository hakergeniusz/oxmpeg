//! `-benchmark` and `-benchmark_all` report lines.
//!
//! The report is printed to stderr when the CLI exits, so the tests spawn the
//! real binary and transcode a small WAV file.

use std::path::PathBuf;
use std::process::{Command, Output};

/// 16-bit mono PCM WAV with a square wave.
fn wav_bytes() -> Vec<u8> {
    const SAMPLE_RATE: u32 = 8000;
    const SAMPLES: usize = 8000;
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

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("oxmpeg-bench-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Transcode one small WAV file with the extra flags, returning the process
/// output and cleaning up the temporary directory.
fn run_wav(tag: &str, extra: &[&str]) -> Output {
    let dir = temp_dir(tag);
    let input = dir.join("in.wav");
    std::fs::write(&input, wav_bytes()).unwrap();
    let output = dir.join("out.wav");
    let result = Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
        .args(["-hide_banner", "-i", input.to_str().unwrap(), "-y"])
        .args(extra)
        .arg(&output)
        .output()
        .expect("spawn oxmpeg-cli");
    std::fs::remove_dir_all(&dir).unwrap();
    result
}

/// Check the shape of `bench: utime=<f>s stime=<f>s rtime=<f>s`.
fn assert_summary_line(line: &str) {
    let rest = line
        .strip_prefix("bench: utime=")
        .unwrap_or_else(|| panic!("bad bench prefix: {line}"));
    let (utime, rest) = rest
        .split_once("s stime=")
        .unwrap_or_else(|| panic!("missing stime: {line}"));
    let (stime, rest) = rest
        .split_once("s rtime=")
        .unwrap_or_else(|| panic!("missing rtime: {line}"));
    let rtime = rest
        .strip_suffix('s')
        .unwrap_or_else(|| panic!("missing rtime suffix: {line}"));
    for value in [utime, stime, rtime] {
        value
            .parse::<f64>()
            .unwrap_or_else(|_| panic!("not a number: {value:?} in {line}"));
    }
}

#[test]
fn benchmark_prints_summary_line() {
    let out = run_wav("summary", &["-benchmark"]);
    assert!(
        out.status.success(),
        "transcode failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    let line = stderr
        .lines()
        .find(|line| line.starts_with("bench: utime="))
        .unwrap_or_else(|| panic!("no bench line in stderr: {stderr}"));
    assert_summary_line(line);
}

#[test]
fn benchmark_is_absent_without_the_flag() {
    let out = run_wav("default", &[]);
    assert!(
        out.status.success(),
        "transcode failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !stderr.contains("bench:"),
        "unexpected bench output: {stderr}"
    );
}

#[test]
fn benchmark_all_prints_each_stage() {
    let out = run_wav("all", &["-benchmark_all"]);
    assert!(
        out.status.success(),
        "transcode failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    for op in ["demuxing", "decoding", "encoding", "muxing"] {
        let prefix = format!("bench: {op} utime=");
        let line = stderr
            .lines()
            .find(|line| line.starts_with(&prefix))
            .unwrap_or_else(|| panic!("missing {op} line in stderr: {stderr}"));
        let value = line[prefix.len()..].strip_suffix('s').unwrap();
        value
            .parse::<f64>()
            .unwrap_or_else(|_| panic!("not a number: {value:?} in {line}"));
    }
}
