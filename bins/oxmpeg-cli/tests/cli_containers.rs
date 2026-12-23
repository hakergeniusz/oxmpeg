//! End-to-end CLI coverage for the newer audio containers.
//!
//! Each case writes a tiny PCM WAV fixture, transcodes it through the
//! `oxmpeg-cli` binary into the container, checks the container with
//! `ffprobe` when it is installed, transcodes it back to WAV and compares the
//! PCM payload with the source.
//!
//! Only containers merged into `main` are covered here. AU, VOC, CAF,
//! WavPack and TTA still live on unmerged branches and get a case once their
//! format crates land.

use std::path::{Path, PathBuf};
use std::process::Command;

/// Sony Wave64 RIFF GUID (`riff` + 2E91CF11-A5D6-28DB-04C1-0000).
const W64_GUID_RIFF: [u8; 16] = [
    b'r', b'i', b'f', b'f', 0x2E, 0x91, 0xCF, 0x11, 0xA5, 0xD6, 0x28, 0xDB, 0x04, 0xC1, 0x00, 0x00,
];

/// 16-bit PCM WAV fixture: 0.05 s of a square wave, mono, 8 kHz.
fn write_wav_fixture(path: &Path) -> Vec<i16> {
    const RATE: u32 = 8000;
    const SAMPLES: usize = 400;
    let samples: Vec<i16> = (0..SAMPLES)
        .map(|i| if (i / 16) % 2 == 0 { 8000 } else { -8000 })
        .collect();

    let data_len = (samples.len() * 2) as u32;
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
    for sample in &samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    std::fs::write(path, out).unwrap();
    samples
}

/// PCM payload of the first `data` chunk of a WAV file.
fn wav_pcm(bytes: &[u8]) -> Vec<u8> {
    assert_eq!(&bytes[0..4], b"RIFF", "not a RIFF file");
    assert_eq!(&bytes[8..12], b"WAVE", "not a WAVE file");
    let mut i = 12;
    while i + 8 <= bytes.len() {
        let id = &bytes[i..i + 4];
        let len = u32::from_le_bytes(bytes[i + 4..i + 8].try_into().unwrap()) as usize;
        if id == b"data" {
            return bytes[i + 8..i + 8 + len].to_vec();
        }
        i += 8 + len + (len & 1);
    }
    panic!("no data chunk in WAV file");
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "oxmpeg-cli-containers-{}-{tag}",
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

/// ffprobe accepts the container and reports 16-bit PCM. Skips when ffprobe
/// is not installed.
fn assert_ffprobe_pcm(container: &Path) {
    let probe = match Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_name",
            "-of",
            "default=nw=1:nk=1",
            container.to_str().unwrap(),
        ])
        .output()
    {
        Ok(probe) => probe,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
        Err(e) => panic!("run ffprobe: {e}"),
    };
    assert!(
        probe.status.success(),
        "ffprobe rejected {}: {}",
        container.display(),
        String::from_utf8_lossy(&probe.stderr)
    );
    let codec = String::from_utf8_lossy(&probe.stdout);
    assert_eq!(codec.trim(), "pcm_s16le", "ffprobe codec: {codec}");
}

#[test]
fn cli_w64_round_trip_preserves_pcm() {
    let dir = temp_dir("w64");
    let source = dir.join("in.wav");
    let container = dir.join("out.w64");
    let decoded = dir.join("back.wav");
    let samples = write_wav_fixture(&source);

    run_cli(&[
        "-v",
        "error",
        "-i",
        source.to_str().unwrap(),
        "-c:a",
        "pcm_s16le",
        "-y",
        container.to_str().unwrap(),
    ]);

    // Wave64 header: `riff` GUID + size + `wave` GUID.
    let bytes = std::fs::read(&container).unwrap();
    assert_eq!(&bytes[0..16], &W64_GUID_RIFF, "missing Wave64 RIFF GUID");
    assert_eq!(&bytes[24..28], b"wave", "missing Wave64 WAVE GUID marker");

    assert_ffprobe_pcm(&container);

    run_cli(&[
        "-v",
        "error",
        "-i",
        container.to_str().unwrap(),
        "-c:a",
        "pcm_s16le",
        "-y",
        decoded.to_str().unwrap(),
    ]);

    let expected: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    assert_eq!(wav_pcm(&std::fs::read(&decoded).unwrap()), expected);
    let _ = std::fs::remove_dir_all(&dir);
}
