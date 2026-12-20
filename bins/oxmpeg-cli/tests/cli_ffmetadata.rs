//! End-to-end CLI coverage for the `ffmetadata` demuxer and muxer.
//!
//! Exercises the metadata-only output path (`-f ffmetadata` with no streams),
//! importing metadata/chapters with `-map_metadata` into real containers, and
//! verifies that FFmpeg's own `ffmetadata` parser accepts what Oxmpeg exports
//! (skipped when ffmpeg/ffprobe are not installed).

use std::path::{Path, PathBuf};
use std::process::Command;

const META: &str = "\
;FFMETADATA1
title=Roundtrip
comment=a\\; b\\#c\\=d\\\\e
[CHAPTER]
TIMEBASE=1/1000
START=0
END=1000
title=One
[CHAPTER]
TIMEBASE=1/1000
START=1000
END=2500
title=Two
";

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "oxmpeg-cli-ffmetadata-{}-{tag}",
        std::process::id()
    ));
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

/// 16-bit PCM WAV fixture: `samples` frames of a square wave.
fn write_wav_fixture(path: &Path, rate: u32, channels: u16, samples: usize) {
    let data_len = (samples * channels as usize * 2) as u32;
    let block_align = channels * 2;
    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * block_align as u32).to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for i in 0..samples {
        let sample: i16 = if (i / 16) % 2 == 0 { 8000 } else { -8000 };
        for _ in 0..channels {
            out.extend_from_slice(&sample.to_le_bytes());
        }
    }
    std::fs::write(path, out).unwrap();
}

fn find_program(name: &str) -> Option<String> {
    let output = Command::new("sh")
        .args(["-c", &format!("command -v {name}")])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if path.is_empty() { None } else { Some(path) }
}

#[test]
fn ffmetadata_export_is_a_canonical_rewrite() {
    let dir = temp_dir("export");
    let input = dir.join("in.txt");
    std::fs::write(&input, META).unwrap();
    let output = dir.join("out.txt");
    run_cli(&[
        "-y",
        "-i",
        input.to_str().unwrap(),
        "-f",
        "ffmetadata",
        output.to_str().unwrap(),
    ]);
    assert_eq!(std::fs::read_to_string(&output).unwrap(), META);
}

#[test]
fn map_metadata_imports_tags_into_aiff() {
    let dir = temp_dir("import-tags");
    let meta = dir.join("tags.txt");
    std::fs::write(
        &meta,
        ";FFMETADATA1\ntitle=Imported Title\nauthor=Someone\ncomment=Hello\n",
    )
    .unwrap();
    let wav = dir.join("in.wav");
    write_wav_fixture(&wav, 8000, 1, 400);
    let aiff = dir.join("out.aiff");
    run_cli(&[
        "-y",
        "-i",
        meta.to_str().unwrap(),
        "-i",
        wav.to_str().unwrap(),
        "-map",
        "1",
        "-map_metadata",
        "0",
        "-c:a",
        "pcm_s16be",
        aiff.to_str().unwrap(),
    ]);

    let exported = dir.join("exported.txt");
    run_cli(&[
        "-y",
        "-i",
        aiff.to_str().unwrap(),
        "-f",
        "ffmetadata",
        exported.to_str().unwrap(),
    ]);
    let text = std::fs::read_to_string(&exported).unwrap();
    assert!(text.starts_with(";FFMETADATA1\n"), "{text}");
    assert!(text.contains("title=Imported Title\n"), "{text}");
    assert!(text.contains("author=Someone\n"), "{text}");
    assert!(text.contains("comment=Hello\n"), "{text}");
}

#[test]
fn map_metadata_can_select_a_later_input() {
    // FFmpeg semantics: -map_metadata N reads metadata from input N.
    // Here the metadata file is the second input, so N is 1.
    let dir = temp_dir("import-second");
    let meta = dir.join("tags.txt");
    std::fs::write(&meta, ";FFMETADATA1\ntitle=Second Input\n").unwrap();
    let wav = dir.join("in.wav");
    write_wav_fixture(&wav, 8000, 1, 400);
    let aiff = dir.join("out.aiff");
    run_cli(&[
        "-y",
        "-i",
        wav.to_str().unwrap(),
        "-i",
        meta.to_str().unwrap(),
        "-map",
        "0",
        "-map_metadata",
        "1",
        "-c:a",
        "pcm_s16be",
        aiff.to_str().unwrap(),
    ]);
    let exported = dir.join("exported.txt");
    run_cli(&[
        "-y",
        "-i",
        aiff.to_str().unwrap(),
        "-f",
        "ffmetadata",
        exported.to_str().unwrap(),
    ]);
    let text = std::fs::read_to_string(&exported).unwrap();
    assert!(text.contains("title=Second Input\n"), "{text}");
}

#[test]
fn map_metadata_minus_one_disables_the_copy() {
    let dir = temp_dir("import-disable");
    let meta = dir.join("tags.txt");
    std::fs::write(&meta, ";FFMETADATA1\ntitle=Not Copied\n").unwrap();
    let wav = dir.join("in.wav");
    write_wav_fixture(&wav, 8000, 1, 400);
    let aiff = dir.join("out.aiff");
    run_cli(&[
        "-y",
        "-i",
        meta.to_str().unwrap(),
        "-i",
        wav.to_str().unwrap(),
        "-map",
        "1",
        "-map_metadata",
        "-1",
        "-c:a",
        "pcm_s16be",
        aiff.to_str().unwrap(),
    ]);
    let exported = dir.join("exported.txt");
    run_cli(&[
        "-y",
        "-i",
        aiff.to_str().unwrap(),
        "-f",
        "ffmetadata",
        exported.to_str().unwrap(),
    ]);
    let text = std::fs::read_to_string(&exported).unwrap();
    assert!(!text.contains("Not Copied"), "{text}");
}

#[test]
fn chapters_import_into_mp4_and_export_back() {
    let dir = temp_dir("chapters");
    let meta = dir.join("chapters.txt");
    std::fs::write(
        &meta,
        ";FFMETADATA1\n\
         [CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=1000\ntitle=Intro\n\
         [CHAPTER]\nTIMEBASE=1/1000\nSTART=1000\nEND=2500\ntitle=Main\n",
    )
    .unwrap();
    // The AAC encoder only supports 44.1 kHz; stereo keeps the MP4 muxer happy.
    let wav = dir.join("in.wav");
    write_wav_fixture(&wav, 44_100, 2, 4410);
    let mp4 = dir.join("out.mp4");
    run_cli(&[
        "-y",
        "-i",
        meta.to_str().unwrap(),
        "-i",
        wav.to_str().unwrap(),
        "-map",
        "1",
        "-c:a",
        "aac",
        mp4.to_str().unwrap(),
    ]);

    let exported = dir.join("exported.txt");
    run_cli(&[
        "-y",
        "-i",
        mp4.to_str().unwrap(),
        "-f",
        "ffmetadata",
        exported.to_str().unwrap(),
    ]);
    let text = std::fs::read_to_string(&exported).unwrap();
    assert_eq!(text.matches("[CHAPTER]").count(), 2, "{text}");
    assert!(text.contains("title=Intro\n"), "{text}");
    assert!(text.contains("title=Main\n"), "{text}");
    let first = text.find("title=Intro").unwrap();
    let second = text.find("title=Main").unwrap();
    assert!(first < second, "chapters keep container order: {text}");
}

#[test]
fn ffmpeg_reads_exported_ffmetadata() {
    let dir = temp_dir("ffmpeg-read");
    let input = dir.join("in.txt");
    std::fs::write(&input, META).unwrap();
    let output = dir.join("out.txt");
    run_cli(&[
        "-y",
        "-i",
        input.to_str().unwrap(),
        "-f",
        "ffmetadata",
        output.to_str().unwrap(),
    ]);

    if let Some(ffprobe) = find_program("ffprobe") {
        let probe = Command::new(ffprobe)
            .args([
                "-v",
                "error",
                "-f",
                "ffmetadata",
                "-show_entries",
                "format_tags=title",
                "-show_chapters",
                "-of",
                "default=nw=1:nk=1",
                output.to_str().unwrap(),
            ])
            .output()
            .expect("run ffprobe");
        assert!(
            probe.status.success(),
            "ffprobe rejected the exported file: {}",
            String::from_utf8_lossy(&probe.stderr)
        );
        let text = String::from_utf8_lossy(&probe.stdout);
        assert!(text.contains("Roundtrip"), "ffprobe tags: {text}");
        assert!(text.contains("One"), "ffprobe chapters: {text}");
        assert!(text.contains("Two"), "ffprobe chapters: {text}");
    }

    if let Some(ffmpeg) = find_program("ffmpeg") {
        // ffmetadata -> ffmetadata: the null muxer rejects a stream-less
        // input, while the ffmetadata muxer is AVFMT_NOSTREAMS.
        let read = Command::new(ffmpeg)
            .args([
                "-v",
                "error",
                "-f",
                "ffmetadata",
                "-i",
                output.to_str().unwrap(),
                "-f",
                "ffmetadata",
                "-",
            ])
            .output()
            .expect("run ffmpeg");
        assert!(
            read.status.success(),
            "ffmpeg rejected the exported file: {}",
            String::from_utf8_lossy(&read.stderr)
        );
        let rewritten = String::from_utf8_lossy(&read.stdout);
        assert!(rewritten.contains("title=Roundtrip"), "{rewritten}");
        assert!(rewritten.contains("title=One"), "{rewritten}");
    }
}
