//! End-to-end stdin/stdout tests for the pipe protocol.
//!
//! The CLI is spawned as a real process, so stdin/stdout are actual pipes:
//! `cat in.wav | oxmpeg-cli -i - -f wav -`.

use std::io::Write;
use std::process::{Command, Output, Stdio};

/// 16-bit mono PCM WAV with a square wave, long enough to span several
/// internal I/O buffers (so non-seekable buffering is exercised).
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

fn run(args: &[&str], stdin: Option<&[u8]>) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn oxmpeg-cli");
    if let Some(data) = stdin {
        child.stdin.as_mut().unwrap().write_all(data).unwrap();
    }
    drop(child.stdin.take()); // send EOF
    child.wait_with_output().expect("wait for oxmpeg-cli")
}

fn temp_input(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("oxmpeg-pipe-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("in.wav");
    std::fs::write(&path, wav_bytes()).unwrap();
    path
}

/// The same remux through stdin/stdout produces exactly the bytes the file
/// operation produces, and logs stay on stderr.
#[test]
fn stdin_and_stdout_match_the_file_operation() {
    let wav = wav_bytes();
    let input = temp_input("compare");

    let from_file = run(
        &[
            "-hide_banner",
            "-i",
            input.to_str().unwrap(),
            "-c",
            "copy",
            "-f",
            "wav",
            "-",
        ],
        None,
    );
    let from_pipe = run(
        &[
            "-hide_banner",
            "-i",
            "pipe:0",
            "-c",
            "copy",
            "-f",
            "wav",
            "pipe:1",
        ],
        Some(&wav),
    );

    assert!(
        from_file.status.success(),
        "file run failed: {}",
        String::from_utf8_lossy(&from_file.stderr)
    );
    assert!(
        from_pipe.status.success(),
        "pipe run failed: {}",
        String::from_utf8_lossy(&from_pipe.stderr)
    );
    assert_eq!(
        from_file.stdout, from_pipe.stdout,
        "stdin/stdout output differs from the file operation"
    );
    assert!(from_pipe.stdout.starts_with(b"RIFF"));

    // Logs go to stderr, never into the streamed output.
    assert!(
        !from_pipe.stdout.windows(7).any(|w| w == b"Output:"),
        "log text leaked into stdout"
    );
    assert!(
        String::from_utf8_lossy(&from_pipe.stderr).contains("Output: pipe:1"),
        "missing output log on stderr: {}",
        String::from_utf8_lossy(&from_pipe.stderr)
    );

    std::fs::remove_dir_all(input.parent().unwrap()).unwrap();
}

/// `-` as `-i` reads stdin in probe mode and reports the detected format.
#[test]
fn dash_reads_stdin_in_probe_mode() {
    let wav = wav_bytes();
    let out = run(&["-hide_banner", "-i", "-"], Some(&wav));

    assert!(
        out.status.success(),
        "probe failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("Input #0, wav, from '-'"),
        "stderr: {stderr}"
    );
    assert!(stderr.contains("Audio: pcm_s16le"), "stderr: {stderr}");
    assert!(out.stdout.is_empty(), "probe must not write to stdout");
}
