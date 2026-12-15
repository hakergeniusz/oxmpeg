//! FATE-style conformance tests for the raw AC-3 / E-AC-3 demuxer and muxer.
//!
//! Generates AC-3 and E-AC-3 with FFmpeg's own encoders, then checks that
//! oxmpeg's demuxer produces exactly the syncframe packets FFmpeg's AC-3
//! parser hands to the framecrc muxer (per-packet Adler-32), and that
//! remuxing those packets reproduces the original file byte for byte.
//!
//! There are no AC-3 samples in the FATE suite, so the input is generated;
//! the test skips when ffmpeg is not installed.

use std::path::{Path, PathBuf};
use std::process::Command;

// Ensure the format registrations are linked into the test binary.
use oxmpeg_format_ac3 as _;

use oxmpeg_format::context::{InputContext, OutputContext};
use oxmpeg_format::registry::{find_demuxer_by_name, find_muxer_by_name};

fn ffmpeg_available() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .output()
        .is_ok_and(|o| o.status.success())
}

/// Scratch directory under `TMPDIR`, removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!("oxmpeg-fate-ac3-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn generate(path: &Path, codec: &str) {
    let status = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=1",
            "-ac",
            "2",
            "-c:a",
            codec,
            "-b:a",
            "192k",
        ])
        .arg(path)
        .status()
        .expect("run ffmpeg");
    assert!(
        status.success(),
        "ffmpeg failed to generate {}",
        path.display()
    );
}

fn adler32(data: &[u8]) -> u32 {
    let mut hasher = adler2::Adler32::from_checksum(0);
    hasher.write_slice(data);
    hasher.checksum()
}

/// Packet checksums from `ffmpeg -c copy -f framecrc`, in stream order.
fn ffmpeg_crcs(path: &Path) -> Vec<u32> {
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-c", "copy", "-f", "framecrc", "-"])
        .output()
        .expect("run ffmpeg framecrc");
    assert!(
        output.status.success(),
        "ffmpeg failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter(|line| !line.starts_with('#') && !line.trim().is_empty())
        .map(|line| {
            let field = line
                .split(',')
                .nth(5)
                .expect("framecrc checksum field")
                .trim();
            u32::from_str_radix(field.trim_start_matches("0x"), 16).expect("hex checksum")
        })
        .collect()
}

/// Packet checksums from oxmpeg's demuxer.
fn oxmpeg_crcs(path: &Path) -> Vec<u32> {
    let mut ctx = InputContext::open(path.to_str().unwrap()).unwrap();
    let mut crcs = Vec::new();
    while let Ok(packet) = ctx.read_packet() {
        crcs.push(adler32(packet.data.data()));
    }
    crcs
}

fn check_raw(name: &str, codec: &str, demuxer: &str, muxer: &str) {
    if !ffmpeg_available() {
        eprintln!("SKIP: ffmpeg not available");
        return;
    }
    assert!(find_demuxer_by_name(demuxer).is_some(), "missing demuxer");
    assert!(find_muxer_by_name(muxer).is_some(), "missing muxer");

    let dir = TempDir::new();
    let source = dir.path(&format!("{name}.{demuxer}"));
    generate(&source, codec);

    let reference = ffmpeg_crcs(&source);
    assert!(!reference.is_empty(), "ffmpeg demuxed no packets");
    assert_eq!(oxmpeg_crcs(&source), reference, "packet checksums differ");

    // Remux: passthrough means the output must equal the input bytes.
    let mut input = InputContext::open(source.to_str().unwrap()).unwrap();
    let streams = input.streams.clone();
    let mut packets = Vec::new();
    while let Ok(packet) = input.read_packet() {
        packets.push(packet);
    }
    let remuxed = dir.path(&format!("{name}-remuxed.{muxer}"));
    let mut output = OutputContext::create(remuxed.to_str().unwrap(), muxer, &streams).unwrap();
    for packet in &packets {
        output.write_packet(packet).unwrap();
    }
    output.finish().unwrap();
    assert_eq!(
        std::fs::read(&remuxed).unwrap(),
        std::fs::read(&source).unwrap(),
        "remuxed file differs from the source"
    );
}

#[test]
fn ac3_raw_demux_matches_ffmpeg() {
    check_raw("ac3", "ac3", "ac3", "ac3");
}

#[test]
fn eac3_raw_demux_matches_ffmpeg() {
    check_raw("eac3", "eac3", "eac3", "eac3");
}
