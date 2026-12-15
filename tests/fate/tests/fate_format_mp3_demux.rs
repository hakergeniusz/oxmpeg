//! FATE conformance tests for `oxmpeg-format-mp3-demux`.
//!
//! Covers registration/probing and packet-level parity against FFmpeg:
//! MP3 files (generated with ffmpeg, or a FATE sample when available) are
//! demuxed through `oxmpeg-framecrc` and the per-packet size, Adler-32 and
//! PTS are compared with `ffmpeg -c copy -f framecrc` / `ffprobe`.
//!
//! Samples come from $FATE_SUITE (read-only). Tests skip when the suite and
//! ffmpeg are unavailable.

use std::path::{Path, PathBuf};
use std::process::Command;

// Ensure the demuxer registration is linked into the test binary.
use oxmpeg_format_mp3_demux as _;

use oxmpeg_format::demuxer::ProbeData;
use oxmpeg_format::registry::{find_demuxer_by_name, probe};

fn fate_suite_dir() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("FATE_SUITE") {
        let p = PathBuf::from(dir);
        if p.is_dir() {
            return Some(p);
        }
    }
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()?
        .parent()?
        .join("fate-suite");
    p.is_dir().then_some(p)
}

fn sample(rel: &str) -> Option<PathBuf> {
    let path = fate_suite_dir()?.join(rel);
    path.exists().then_some(path)
}

fn ffmpeg() -> Option<String> {
    let output = Command::new("sh")
        .args(["-c", "command -v ffmpeg"])
        .output()
        .ok()?;
    let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
    (!path.is_empty()).then_some(path)
}

fn ffprobe() -> Option<String> {
    let output = Command::new("sh")
        .args(["-c", "command -v ffprobe"])
        .output()
        .ok()?;
    let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
    (!path.is_empty()).then_some(path)
}

fn generate(ffmpeg: &str, out: &Path, extra: &[&str]) {
    let mut cmd = Command::new(ffmpeg);
    cmd.args([
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=44100:duration=1",
    ]);
    cmd.args(extra).arg(out);
    let output = cmd.output().expect("run ffmpeg");
    assert!(
        output.status.success(),
        "ffmpeg failed for {}: {}",
        out.display(),
        String::from_utf8_lossy(&output.stderr)
    );
}

/// One framecrc data line.
#[derive(Debug, PartialEq, Eq)]
struct FramecrcLine {
    dts: i64,
    pts: i64,
    duration: i64,
    size: usize,
    crc: String,
}

fn parse_framecrc(text: &str) -> Vec<FramecrcLine> {
    text.lines()
        .filter(|line| !line.starts_with('#') && !line.trim().is_empty())
        .map(|line| {
            let f: Vec<&str> = line.split(',').map(str::trim).collect();
            FramecrcLine {
                dts: f[1].parse().unwrap(),
                pts: f[2].parse().unwrap(),
                duration: f[3].parse().unwrap(),
                size: f[4].parse().unwrap(),
                crc: f[5].to_string(),
            }
        })
        .collect()
}

fn ffmpeg_framecrc(ffmpeg: &str, path: &Path) -> Vec<FramecrcLine> {
    let output = Command::new(ffmpeg)
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-c", "copy", "-f", "framecrc", "-"])
        .output()
        .expect("run ffmpeg");
    assert!(
        output.status.success(),
        "ffmpeg failed on {}",
        path.display()
    );
    parse_framecrc(&String::from_utf8_lossy(&output.stdout))
}

/// Packet PTS as the demuxer itself reports them (before the CLI's gapless
/// timestamp shift), one per frame.
fn ffprobe_pts(ffprobe: &str, path: &Path) -> Vec<i64> {
    let output = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "packet=pts",
            "-of",
            "csv=p=0",
        ])
        .arg(path)
        .output()
        .expect("run ffprobe");
    assert!(
        output.status.success(),
        "ffprobe failed on {}",
        path.display()
    );
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.trim().trim_end_matches(',').parse().unwrap())
        .collect()
}

fn oxmpeg_framecrc(path: &Path) -> Vec<FramecrcLine> {
    let bin = std::env::var("CARGO_BIN_EXE_oxmpeg-framecrc").expect("oxmpeg-framecrc binary path");
    let output = Command::new(bin)
        .arg(path)
        .output()
        .expect("run oxmpeg-framecrc");
    assert!(
        output.status.success(),
        "oxmpeg-framecrc failed on {}: {}",
        path.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    parse_framecrc(&String::from_utf8_lossy(&output.stdout))
}

fn assert_framecrc_parity(path: &Path) {
    let Some(ffmpeg) = ffmpeg() else {
        eprintln!("SKIP: ffmpeg not available");
        return;
    };
    let ours = oxmpeg_framecrc(path);
    let reference = ffmpeg_framecrc(&ffmpeg, path);
    assert_eq!(
        ours.len(),
        reference.len(),
        "{}: packet count (oxmpeg {} vs ffmpeg {})",
        path.display(),
        ours.len(),
        reference.len()
    );
    for (i, (ours, reference)) in ours.iter().zip(&reference).enumerate() {
        assert_eq!(
            ours.size,
            reference.size,
            "{}: packet {i} size",
            path.display()
        );
        assert_eq!(
            ours.crc,
            reference.crc,
            "{}: packet {i} crc",
            path.display()
        );
        assert_eq!(
            ours.duration,
            reference.duration,
            "{}: packet {i} duration",
            path.display()
        );
    }
    // Our PTS is the demuxer's 0-based timeline; the ffmpeg CLI shifts it by
    // the encoder delay when muxing. The shift must be constant.
    if let Some(ffprobe) = ffprobe() {
        let pts = ffprobe_pts(&ffprobe, path);
        assert_eq!(
            pts.len(),
            ours.len(),
            "{}: ffprobe packet count",
            path.display()
        );
        for (i, (ours, pts)) in ours.iter().zip(&pts).enumerate() {
            assert_eq!(ours.pts, *pts, "{}: packet {i} pts", path.display());
        }
        let shift = pts[0] - reference[0].pts;
        for (i, (pts, reference)) in pts.iter().zip(&reference).enumerate() {
            assert_eq!(
                *pts - reference.pts,
                shift,
                "{}: packet {i} gapless shift",
                path.display()
            );
        }
    }
}

#[test]
fn mp3_demuxer_is_registered_and_probes_native() {
    let factory = find_demuxer_by_name("mp3").expect("native mp3 demuxer not registered");
    assert_eq!(factory.descriptor().priority, 40);
    // Two MPEG1 layer 3 frames (128 kbit/s, 44100 Hz): the probe confirms a
    // frame chain and must beat the symphonia adapter (priority 50).
    let mut buf = Vec::new();
    for _ in 0..2 {
        buf.extend_from_slice(&[0xFF, 0xFB, 0x90, 0x00]);
        buf.extend(std::iter::repeat_n(0u8, 417 - 4));
    }
    let data = ProbeData {
        filename: "test.mp3",
        buf: &buf,
    };
    let probed = probe(&data).expect("no demuxer matched a frame chain");
    assert_eq!(probed.descriptor().name, "mp3");
}

#[test]
fn demux_matches_ffmpeg_framecrc() {
    let Some(ffmpeg) = ffmpeg() else {
        eprintln!("SKIP: ffmpeg not available");
        return;
    };
    let dir = std::env::temp_dir().join(format!("oxmpeg-fate-mp3-demux-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    let variants: &[(&str, &[&str])] = &[
        ("plain.mp3", &["-c:a", "libmp3lame", "-b:a", "128k"]),
        (
            "id3v2.mp3",
            &[
                "-c:a",
                "libmp3lame",
                "-b:a",
                "128k",
                "-metadata",
                "title=Title",
                "-metadata",
                "artist=Artist",
                "-id3v2_version",
                "4",
                "-write_id3v1",
                "0",
            ],
        ),
        (
            "id3v1.mp3",
            &[
                "-c:a",
                "libmp3lame",
                "-b:a",
                "128k",
                "-id3v2_version",
                "0",
                "-write_id3v1",
                "1",
            ],
        ),
        (
            "both.mp3",
            &[
                "-c:a",
                "libmp3lame",
                "-b:a",
                "128k",
                "-metadata",
                "album=Album",
                "-id3v2_version",
                "4",
                "-write_id3v1",
                "1",
            ],
        ),
        ("vbr.mp3", &["-c:a", "libmp3lame", "-q:a", "4"]),
        (
            "mpeg2.mp3",
            &[
                "-c:a",
                "libmp3lame",
                "-b:a",
                "64k",
                "-ac",
                "1",
                "-ar",
                "22050",
            ],
        ),
    ];
    for (name, extra) in variants {
        let path = dir.join(name);
        generate(&ffmpeg, &path, extra);
        assert_framecrc_parity(&path);
    }
    if let Some(path) = sample("audiomatch/square3.mp3") {
        assert_framecrc_parity(&path);
    }
    let _ = std::fs::remove_dir_all(&dir);
}
