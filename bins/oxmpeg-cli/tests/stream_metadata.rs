//! End-to-end coverage for `-metadata[:stream_specifier] key=value`.
//!
//! Each case muxes one audio and one subtitle stream with distinct
//! language/title metadata into a container, demuxes it again with the
//! Oxmpeg format layer and, when ffprobe is installed, cross-checks the tags
//! with FFmpeg's own reader.

use std::path::{Path, PathBuf};
use std::process::Command;

use oxmpeg_format::context::InputContext;
// Force both demuxers into this test binary's inventory registry.
use oxmpeg_format_mp4 as _;
use oxmpeg_format_webm as _;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "oxmpeg-cli-stream-metadata-{}-{tag}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run_cli(args: &[&str]) {
    let out = Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
        .args(args)
        .output()
        .expect("spawn oxmpeg-cli");
    assert!(
        out.status.success(),
        "oxmpeg-cli {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// 16-bit mono PCM WAV fixture: 0.1 s of a sine at `rate`.
fn write_wav(path: &Path, rate: u32) {
    let samples: Vec<i16> = (0..rate / 10)
        .map(|i| {
            let phase = 2.0 * std::f64::consts::PI * 440.0 * i as f64 / rate as f64;
            (8000.0 * phase.sin()) as i16
        })
        .collect();
    let data_len = (samples.len() * 2) as u32;
    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for sample in &samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    std::fs::write(path, out).unwrap();
}

fn write_srt(path: &Path) {
    std::fs::write(
        path,
        "1\n00:00:00,000 --> 00:00:01,000\nHello, world!\n\n\
         2\n00:00:01,000 --> 00:00:02,000\nSecond cue\n\n",
    )
    .unwrap();
}

/// Run ffprobe and return its output, or `None` when it is not installed.
fn ffprobe(path: &Path, entries: &str) -> Option<String> {
    let out = match Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            entries,
            "-of",
            "default=nw=1",
            path.to_str().unwrap(),
        ])
        .output()
    {
        Ok(out) => out,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(e) => panic!("run ffprobe: {e}"),
    };
    assert!(
        out.status.success(),
        "ffprobe rejected {}: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// One stream's `TAG:key=value` lines, as ffprobe prints them.
fn tag_lines(probe: &str, needle: &str) -> Vec<String> {
    probe
        .lines()
        .filter(|line| line.starts_with(needle))
        .map(str::to_string)
        .collect()
}

#[test]
fn matroska_stream_metadata_round_trip() {
    let dir = temp_dir("mkv");
    let wav = dir.join("in.wav");
    let srt = dir.join("in.srt");
    let out = dir.join("out.mkv");
    write_wav(&wav, 8000);
    write_srt(&srt);

    run_cli(&[
        "-v",
        "error",
        "-y",
        "-i",
        wav.to_str().unwrap(),
        "-i",
        srt.to_str().unwrap(),
        "-map",
        "0:a",
        "-map",
        "1:s",
        "-c:a",
        "copy",
        "-c:s",
        "srt",
        "-metadata:s:a:0",
        "language=eng",
        "-metadata:s:a:0",
        "title=English audio",
        "-metadata:s:s:0",
        "language=fra",
        "-metadata:s:s:0",
        "title=French subs",
        "-metadata",
        "title=Global title",
        out.to_str().unwrap(),
    ]);

    let input = InputContext::open(out.to_str().unwrap()).unwrap();
    assert_eq!(input.streams.len(), 2);
    assert_eq!(input.streams[0].metadata.get("language"), Some("eng"));
    assert_eq!(
        input.streams[0].metadata.get("title"),
        Some("English audio")
    );
    assert_eq!(input.streams[1].metadata.get("language"), Some("fra"));
    assert_eq!(input.streams[1].metadata.get("title"), Some("French subs"));
    assert_eq!(input.metadata.get("title"), Some("Global title"));

    if let Some(probe) = ffprobe(&out, "format_tags:stream_tags=language,title") {
        let lines = tag_lines(&probe, "TAG:");
        for expected in [
            "TAG:language=eng",
            "TAG:title=English audio",
            "TAG:language=fra",
            "TAG:title=French subs",
            "TAG:title=Global title",
        ] {
            assert!(
                lines.iter().any(|line| line == expected),
                "ffprobe output missing {expected:?}: {probe}"
            );
        }
    }
}

#[test]
fn mp4_stream_metadata_round_trip() {
    let dir = temp_dir("mp4");
    let wav = dir.join("in.wav");
    let srt = dir.join("in.srt");
    let out = dir.join("out.mp4");
    // 44.1 kHz: the AAC encoder rejects 8 kHz input.
    write_wav(&wav, 44_100);
    write_srt(&srt);

    run_cli(&[
        "-v",
        "error",
        "-y",
        "-i",
        wav.to_str().unwrap(),
        "-i",
        srt.to_str().unwrap(),
        "-map",
        "0:a",
        "-map",
        "1:s",
        "-c:a",
        "aac",
        "-c:s",
        "copy",
        "-metadata:s:a:0",
        "language=eng",
        "-metadata:s:a:0",
        "title=English audio",
        "-metadata:s:s:0",
        "language=fra",
        "-metadata:s:s:0",
        "title=French subs",
        "-metadata",
        "title=Global title",
        out.to_str().unwrap(),
    ]);

    let input = InputContext::open(out.to_str().unwrap()).unwrap();
    assert_eq!(input.streams.len(), 2);
    assert_eq!(input.streams[0].metadata.get("language"), Some("eng"));
    assert_eq!(
        input.streams[0].metadata.get("title"),
        Some("English audio")
    );
    assert_eq!(input.streams[1].metadata.get("language"), Some("fra"));
    assert_eq!(input.streams[1].metadata.get("title"), Some("French subs"));
    assert_eq!(input.metadata.get("title"), Some("Global title"));

    // ffprobe reads the mdhd language field for MP4 tracks and the iTunes
    // ilst for the container title. (It does not surface the track-level
    // `udta/name` title atom, even for FFmpeg's own output.)
    if let Some(probe) = ffprobe(&out, "format_tags:stream_tags=language,title") {
        let lines = tag_lines(&probe, "TAG:");
        for expected in [
            "TAG:language=eng",
            "TAG:language=fra",
            "TAG:title=Global title",
        ] {
            assert!(
                lines.iter().any(|line| line == expected),
                "ffprobe output missing {expected:?}: {probe}"
            );
        }
    }
}
