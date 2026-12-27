//! `-stats` / `-stats_period` interaction through the `oxmpeg-cli` binary.
//!
//! The progress line goes to stderr and `-stats_period` (FFmpeg's option,
//! default 0.5 s) throttles it. A 10 s PCM WAV fixture is ~215 packets, so
//! the 50-packet checkpoints are deterministic:
//! - no `-stats`: nothing is printed,
//! - `-stats_period 0`: every checkpoint prints (several lines),
//! - `-stats_period 5`: only the final report prints (at most 2 lines),
//! - default 0.5 s: a fast run prints the final report at most twice.

use std::path::{Path, PathBuf};
use std::process::Command;

const RATE: u32 = 44100;
const SECONDS: usize = 10;
const SAMPLES: usize = RATE as usize * SECONDS;

/// 16-bit PCM WAV: 10 s of a deterministic waveform, mono, 44.1 kHz.
fn write_wav_fixture(path: &Path) {
    let data_len = (SAMPLES * 2) as u32;
    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&RATE.to_le_bytes());
    out.extend_from_slice(&(RATE * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    let mut state = 0x1234_5678u32;
    for _ in 0..SAMPLES {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        out.extend_from_slice(&((state >> 16) as i16).to_le_bytes());
    }
    std::fs::write(path, out).unwrap();
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("oxmpeg-cli-stats-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Transcode the fixture with `extra` options and return stderr.
fn run_cli(dir: &Path, extra: &[&str]) -> String {
    let input = dir.join("in.wav");
    let output = dir.join("out.wav");
    let out = Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
        .args(["-hide_banner", "-y"])
        .args(extra)
        .arg("-i")
        .arg(&input)
        .arg(&output)
        .output()
        .expect("spawn oxmpeg-cli");
    assert!(
        out.status.success(),
        "oxmpeg-cli {extra:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// Number of `-stats` progress lines (they all start with `frame=`).
fn progress_lines(stderr: &str) -> usize {
    stderr
        .lines()
        .filter(|line| line.starts_with("frame="))
        .count()
}

#[test]
fn stats_period_throttles_progress_output() {
    let dir = temp_dir("throttle");
    write_wav_fixture(&dir.join("in.wav"));

    // Without -stats nothing is printed, whatever the period.
    assert_eq!(progress_lines(&run_cli(&dir, &[])), 0);
    assert_eq!(progress_lines(&run_cli(&dir, &["-stats_period", "0"])), 0);

    // A zero period reports at every 50-packet checkpoint: several lines.
    let zero = progress_lines(&run_cli(&dir, &["-stats", "-stats_period", "0"]));
    assert!(zero > 2, "expected several lines, got {zero}");

    // A 5 s period suppresses every checkpoint: only the final report.
    let slow = progress_lines(&run_cli(&dir, &["-stats", "-stats_period", "5"]));
    assert!(slow <= 2, "expected at most 2 lines, got {slow}");

    // The default 0.5 s period never prints more than one checkpoint plus
    // the final report for this short, fast fixture.
    let default = progress_lines(&run_cli(&dir, &["-stats"]));
    assert!(
        (1..=2).contains(&default),
        "expected 1-2 lines, got {default}"
    );
}
