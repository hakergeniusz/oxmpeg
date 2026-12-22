//! End-to-end `-map_metadata` / `-map_chapters` coverage through the CLI.
//!
//! FLAC fixtures are produced by the CLI itself (FLAC round-trips global
//! metadata), chaptered Matroska fixtures by the system `ffmpeg`, and the
//! results are read back with `ffprobe`. Tests that need `ffmpeg` or
//! `ffprobe` skip when it is not installed, like the other container tests.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_program(name: &str) -> Option<String> {
    let output = Command::new("sh")
        .args(["-c", &format!("command -v {name}")])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
    (!path.is_empty()).then_some(path)
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("oxmpeg-cli-metadata-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run_cli(args: &[&str]) -> std::process::Output {
    let out = Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
        .args(args)
        .output()
        .expect("spawn oxmpeg-cli");
    assert!(
        out.status.success(),
        "oxmpeg-cli {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    out
}

/// 0.1 s of 16-bit mono 8 kHz PCM in a RIFF/WAVE file.
fn write_wav_fixture(path: &Path) {
    const RATE: u32 = 8000;
    const SAMPLES: usize = 800;
    let data_len = (SAMPLES * 2) as u32;
    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&RATE.to_le_bytes());
    out.extend_from_slice(&(RATE * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for i in 0..SAMPLES {
        let sample = if (i / 16) % 2 == 0 { 8000i16 } else { -8000 };
        out.extend_from_slice(&sample.to_le_bytes());
    }
    std::fs::write(path, out).unwrap();
}

/// Format (`stream == false`) or first-stream tags reported by ffprobe,
/// keyed case-insensitively like FFmpeg's metadata dictionary.
fn ffprobe_tags(ffprobe: &str, path: &Path, stream: bool) -> BTreeMap<String, String> {
    let entries = if stream { "stream_tags" } else { "format_tags" };
    let output = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-show_entries",
            entries,
            "-of",
            "default=nw=1",
        ])
        .arg(path)
        .output()
        .expect("run ffprobe");
    assert!(
        output.status.success(),
        "ffprobe failed on {}: {}",
        path.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    let mut tags = BTreeMap::new();
    for line in String::from_utf8_lossy(&output.stdout).lines() {
        if let Some(entry) = line.strip_prefix("TAG:")
            && let Some((key, value)) = entry.split_once('=')
        {
            tags.insert(key.to_ascii_lowercase(), value.to_string());
        }
    }
    tags
}

/// Chapter titles reported by ffprobe, in file order.
fn ffprobe_chapter_titles(ffprobe: &str, path: &Path) -> Vec<String> {
    let output = Command::new(ffprobe)
        .args(["-v", "error", "-show_chapters", "-of", "csv"])
        .arg(path)
        .output()
        .expect("run ffprobe");
    assert!(
        output.status.success(),
        "ffprobe failed on {}: {}",
        path.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter(|line| line.starts_with("chapter,"))
        .map(|line| line.rsplit(',').next().unwrap_or("").to_string())
        .collect()
}

/// Create a FLAC file carrying global tags with the CLI itself.
fn make_tagged_flac(flac: &Path, wav: &Path, tags: &[(&str, &str)]) {
    let mut args: Vec<String> = vec![
        "-v".into(),
        "error".into(),
        "-i".into(),
        wav.to_str().unwrap().into(),
    ];
    for (key, value) in tags {
        args.push("-metadata".into());
        args.push(format!("{key}={value}"));
    }
    args.extend([
        "-c:a".to_string(),
        "flac".to_string(),
        "-y".to_string(),
        flac.to_str().unwrap().to_string(),
    ]);
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    run_cli(&refs);
}

#[test]
fn map_metadata_global_from_second_input() {
    let dir = temp_dir("map-global");
    let wav = dir.join("in.wav");
    write_wav_fixture(&wav);
    let first = dir.join("first.flac");
    let second = dir.join("second.flac");
    make_tagged_flac(&first, &wav, &[("title", "Alpha"), ("artist", "First")]);
    make_tagged_flac(&second, &wav, &[("title", "Beta"), ("album", "Second")]);

    let Some(ffprobe) = find_program("ffprobe") else {
        return;
    };
    // Sanity: the fixtures really carry the tags.
    assert_eq!(
        ffprobe_tags(&ffprobe, &first, false).get("title"),
        Some(&"Alpha".to_string())
    );

    let out = dir.join("out.flac");
    run_cli(&[
        "-v",
        "error",
        "-i",
        first.to_str().unwrap(),
        "-i",
        second.to_str().unwrap(),
        "-map",
        "0:a",
        "-map_metadata",
        "1",
        "-c:a",
        "copy",
        "-y",
        out.to_str().unwrap(),
    ]);
    let tags = ffprobe_tags(&ffprobe, &out, false);
    assert_eq!(tags.get("title").map(String::as_str), Some("Beta"));
    assert_eq!(tags.get("album").map(String::as_str), Some("Second"));
    assert_eq!(tags.get("artist"), None, "input 0 tag leaked: {tags:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn map_metadata_minus_one_strips_tags() {
    let dir = temp_dir("strip");
    let wav = dir.join("in.wav");
    write_wav_fixture(&wav);
    let source = dir.join("source.flac");
    make_tagged_flac(&source, &wav, &[("title", "Alpha"), ("artist", "First")]);

    let Some(ffprobe) = find_program("ffprobe") else {
        return;
    };
    let out = dir.join("out.flac");
    run_cli(&[
        "-v",
        "error",
        "-i",
        source.to_str().unwrap(),
        "-map_metadata",
        "-1",
        "-c:a",
        "copy",
        "-y",
        out.to_str().unwrap(),
    ]);
    let tags = ffprobe_tags(&ffprobe, &out, false);
    assert_eq!(tags.get("title"), None, "tags survived -1: {tags:?}");
    assert_eq!(tags.get("artist"), None, "tags survived -1: {tags:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn metadata_override_wins_over_map_metadata() {
    let dir = temp_dir("override");
    let wav = dir.join("in.wav");
    write_wav_fixture(&wav);
    let first = dir.join("first.flac");
    let second = dir.join("second.flac");
    make_tagged_flac(&first, &wav, &[("title", "Alpha")]);
    make_tagged_flac(&second, &wav, &[("title", "Beta"), ("album", "Second")]);

    let Some(ffprobe) = find_program("ffprobe") else {
        return;
    };
    let out = dir.join("out.flac");
    run_cli(&[
        "-v",
        "error",
        "-i",
        first.to_str().unwrap(),
        "-i",
        second.to_str().unwrap(),
        "-map",
        "0:a",
        "-map_metadata",
        "1",
        "-metadata",
        "title=Gamma",
        "-c:a",
        "copy",
        "-y",
        out.to_str().unwrap(),
    ]);
    let tags = ffprobe_tags(&ffprobe, &out, false);
    assert_eq!(tags.get("title").map(String::as_str), Some("Gamma"));
    assert_eq!(tags.get("album").map(String::as_str), Some("Second"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Write a 2 s Matroska fixture with one chapter and a stream tag.
fn make_chaptered_mkv(ffmpeg: &str, dir: &Path, name: &str, chapter_title: &str) -> PathBuf {
    let meta = dir.join(format!("{name}.txt"));
    std::fs::write(
        &meta,
        format!(
            ";FFMETADATA1\n\
             [CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=1000\ntitle={chapter_title}\n"
        ),
    )
    .unwrap();
    let path = dir.join(name);
    let status = Command::new(ffmpeg)
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=mono",
            "-f",
            "ffmetadata",
            "-i",
            meta.to_str().unwrap(),
            "-map",
            "0:a",
            "-map_chapters",
            "1",
            "-t",
            "2",
            "-c:a",
            "flac",
        ])
        .arg(&path)
        .status()
        .expect("run ffmpeg");
    assert!(
        status.success(),
        "ffmpeg failed to write {}",
        path.display()
    );
    path
}

#[test]
fn map_chapters_selects_the_input() {
    let Some(ffmpeg) = find_program("ffmpeg") else {
        return;
    };
    let Some(ffprobe) = find_program("ffprobe") else {
        return;
    };
    let dir = temp_dir("chapters");
    let first = make_chaptered_mkv(&ffmpeg, &dir, "first.mkv", "IntroA");
    let second = make_chaptered_mkv(&ffmpeg, &dir, "second.mkv", "IntroB");

    let out = dir.join("mapped.mkv");
    run_cli(&[
        "-v",
        "error",
        "-i",
        first.to_str().unwrap(),
        "-i",
        second.to_str().unwrap(),
        "-map",
        "0:a",
        "-map_chapters",
        "1",
        "-c:a",
        "copy",
        "-y",
        out.to_str().unwrap(),
    ]);
    assert_eq!(
        ffprobe_chapter_titles(&ffprobe, &out),
        vec!["IntroB".to_string()]
    );

    let dropped = dir.join("dropped.mkv");
    run_cli(&[
        "-v",
        "error",
        "-i",
        first.to_str().unwrap(),
        "-i",
        second.to_str().unwrap(),
        "-map",
        "0:a",
        "-map_chapters",
        "-1",
        "-c:a",
        "copy",
        "-y",
        dropped.to_str().unwrap(),
    ]);
    assert!(
        ffprobe_chapter_titles(&ffprobe, &dropped).is_empty(),
        "-map_chapters -1 kept chapters"
    );

    // -metadata:c:0 overrides the copied chapter title.
    let renamed = dir.join("renamed.mkv");
    run_cli(&[
        "-v",
        "error",
        "-i",
        first.to_str().unwrap(),
        "-metadata:c:0",
        "title=Renamed",
        "-c:a",
        "copy",
        "-y",
        renamed.to_str().unwrap(),
    ]);
    assert_eq!(
        ffprobe_chapter_titles(&ffprobe, &renamed),
        vec!["Renamed".to_string()]
    );
    let _ = std::fs::remove_dir_all(&dir);
}
