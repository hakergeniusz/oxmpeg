//! Conformance tests for `oxmpeg-format-flac`.
//!
//! There are no FLAC samples in the local FATE suite, so the sample is
//! generated with FFmpeg (`-c:a flac`) from the bitexact audiogen WAV.
//! Checks:
//! 1. our demuxed packet stream matches `ffmpeg -c copy -f framecrc`,
//! 2. our muxed output is reported by ffprobe as FLAC with the exact duration,
//! 3. demux -> remux -> decode matches the original decode (MD5).

use std::path::{Path, PathBuf};
use std::process::Command;

use oxmpeg_core::error::Error;
use oxmpeg_format::context::{InputContext, OutputContext};
use oxmpeg_format::demuxer::ProbeData;
use oxmpeg_format::registry::probe;

// Ensure the native FLAC demuxer/muxer registrations are linked in.
use oxmpeg_format_flac as _;

/// One framecrc record: `(pts, duration, size, checksum)` for stream 0.
type Frame = (i64, i64, usize, u32);

fn tmp_dir() -> PathBuf {
    let dir = std::env::temp_dir().join("oxmpeg-fate-flac");
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn ffmpeg_available() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn audiogen() -> &'static str {
    env!("CARGO_BIN_EXE_oxmpeg-audiogen")
}

/// FFmpeg's non-standard Adler-32 (`av_adler32_update` starts with s1=s2=0).
fn ffmpeg_adler32(data: &[u8]) -> u32 {
    let mut hasher = adler2::Adler32::from_checksum(0);
    hasher.write_slice(data);
    hasher.checksum()
}

fn parse_ts(s: &str) -> Option<i64> {
    let s = s.trim();
    if s == "-" {
        Some(i64::MIN)
    } else {
        s.parse().ok()
    }
}

fn ffmpeg_framecrc(path: &Path) -> Option<Vec<Frame>> {
    let output = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-i",
            path.to_str().unwrap(),
            "-map",
            "0:a:0",
            "-c",
            "copy",
            "-f",
            "framecrc",
            "-",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        eprintln!(
            "ffmpeg framecrc failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        return None;
    }
    let mut frames = Vec::new();
    for line in String::from_utf8_lossy(&output.stdout).lines() {
        if !line.starts_with(|c: char| c.is_ascii_digit()) {
            continue;
        }
        let f: Vec<&str> = line.split(',').map(str::trim).collect();
        if f.len() < 6 {
            continue;
        }
        frames.push((
            parse_ts(f[2])?,
            parse_ts(f[3])?,
            f[4].parse().ok()?,
            u32::from_str_radix(f[5].trim_start_matches("0x"), 16).ok()?,
        ));
    }
    Some(frames)
}

fn oxmpeg_framecrc(path: &Path) -> Vec<Frame> {
    let mut ctx = InputContext::open(path.to_str().unwrap())
        .unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let mut frames = Vec::new();
    loop {
        match ctx.read_packet() {
            Ok(pkt) => frames.push((
                pkt.pts,
                pkt.duration,
                pkt.data.size(),
                ffmpeg_adler32(pkt.data.data()),
            )),
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet: {e}"),
        }
    }
    frames
}

/// Demux with oxmpeg and remux with the native FLAC muxer.
fn remux(src: &Path, dst: &Path) {
    let mut input = InputContext::open(src.to_str().unwrap()).unwrap();
    let mut stream = input.streams[0].clone();
    for (key, value) in input.metadata.iter() {
        stream.metadata.set(key, value);
    }
    let mut output = OutputContext::create(dst.to_str().unwrap(), "flac", &[stream]).unwrap();
    loop {
        match input.read_packet() {
            Ok(packet) => output.write_packet(&packet).unwrap(),
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet: {e}"),
        }
    }
    output.finish().unwrap();
}

/// MD5 of the decoded PCM, as reported by `ffmpeg -f md5`.
fn decode_md5(path: &Path) -> String {
    let output = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-i",
            path.to_str().unwrap(),
            "-map",
            "0:a:0",
            "-f",
            "md5",
            "-",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "ffmpeg decode failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).trim().to_string()
}

fn ffprobe_entries(path: &Path, entries: &str) -> String {
    let output = Command::new("ffprobe")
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
        .unwrap();
    assert!(output.status.success(), "ffprobe failed");
    String::from_utf8_lossy(&output.stdout).trim().to_string()
}

#[test]
fn flac_demux_mux_roundtrip_matches_ffmpeg() {
    if !ffmpeg_available() {
        eprintln!("SKIP: ffmpeg unavailable");
        return;
    }
    let dir = tmp_dir();
    let wav = dir.join("audiogen.wav");
    let flac = dir.join("ffmpeg.flac");
    let remuxed = dir.join("remuxed.flac");

    let status = Command::new(audiogen())
        .arg(wav.to_str().unwrap())
        .arg("44100")
        .arg("2")
        .status()
        .expect("audiogen");
    assert!(status.success());
    let output = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-y",
            "-i",
            wav.to_str().unwrap(),
            "-c:a",
            "flac",
            flac.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "ffmpeg flac encode failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    // The native demuxer must win probe selection.
    let probe_buf = std::fs::read(&flac).unwrap();
    let probe_data = ProbeData {
        filename: flac.to_str().unwrap(),
        buf: &probe_buf,
    };
    let factory = probe(&probe_data).expect("FLAC probe matches");
    assert_eq!(factory.descriptor().name, "flac");

    // (a) packet stream matches FFmpeg's demuxer.
    let ffmpeg_frames = ffmpeg_framecrc(&flac).expect("ffmpeg framecrc");
    let oxmpeg_frames = oxmpeg_framecrc(&flac);
    assert_eq!(
        oxmpeg_frames.len(),
        ffmpeg_frames.len(),
        "packet count differs"
    );
    for (i, (ours, ff)) in oxmpeg_frames.iter().zip(ffmpeg_frames.iter()).enumerate() {
        assert_eq!(ours, ff, "packet {i} differs");
    }

    // (b) our muxed output is a valid FLAC file with the exact duration.
    remux(&flac, &remuxed);
    let info = ffprobe_entries(&remuxed, "stream=codec_name:format=duration");
    let mut codec = None;
    let mut duration = None;
    for line in info.lines() {
        if let Some(v) = line.strip_prefix("codec_name=") {
            codec = Some(v.to_string());
        } else if let Some(v) = line.strip_prefix("duration=") {
            duration = v.parse::<f64>().ok();
        }
    }
    assert_eq!(codec.as_deref(), Some("flac"));
    let duration = duration.expect("ffprobe duration");
    // oxmpeg-audiogen writes 6 seconds of audio.
    assert!(
        (duration - 6.0).abs() < 0.01,
        "duration {duration} is not 6 s"
    );

    // (c) roundtrip: remuxed file decodes to identical PCM.
    assert_eq!(
        decode_md5(&flac),
        decode_md5(&remuxed),
        "decoded PCM differs after remux"
    );
}
