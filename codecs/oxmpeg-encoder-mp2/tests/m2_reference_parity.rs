//! M2 gate: byte-identical parity with FFmpeg's `mp2fixed` reference encoder.
//!
//! The port follows the reference's fixed-point variant, so for the same S16
//! input the MPEG audio frames must match byte for byte.  Skipped when no
//! `ffmpeg` binary (or no `mp2fixed` encoder) is available.

mod common;

use std::process::Command;

use common::{FRAME, concat, encode, find_program, fixture};

/// Run the reference encoder over raw S16 input; `None` when it is not
/// available in this ffmpeg build.
fn ffmpeg_encode(
    ffmpeg: &str,
    input: &[i16],
    channels: usize,
    rate: u32,
    bitrate: i64,
    tag: &str,
) -> Option<Vec<u8>> {
    let dir = std::env::temp_dir().join(format!("oxmpeg-mp2-parity-{tag}"));
    std::fs::create_dir_all(&dir).unwrap();
    let raw = dir.join("in.raw");
    let out = dir.join("out.mp2");
    let bytes: Vec<u8> = input.iter().flat_map(|s| s.to_le_bytes()).collect();
    std::fs::write(&raw, &bytes).unwrap();
    let status = Command::new(ffmpeg)
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-f", "s16le", "-ar", &rate.to_string()])
        .args(["-ac", &channels.to_string(), "-i"])
        .arg(&raw)
        .args(["-c:a", "mp2fixed", "-b:a", &bitrate.to_string()])
        .args(["-f", "mp2"])
        .arg(&out)
        .status()
        .expect("run ffmpeg");
    let result = if status.success() {
        Some(std::fs::read(&out).unwrap())
    } else {
        None
    };
    let _ = std::fs::remove_dir_all(&dir);
    result
}

#[test]
fn byte_identical_to_ffmpeg_mp2fixed() {
    let Some(ffmpeg) = find_program("ffmpeg") else {
        eprintln!("ffmpeg not found; skipping reference parity");
        return;
    };
    // (channels, sample rate, bitrate): every sample rate with a legal
    // Layer II bitrate, both channel counts on the MPEG-1 rates.
    let cases: &[(usize, u32, i64)] = &[
        (1, 44_100, 128_000),
        (2, 44_100, 192_000),
        (2, 44_100, 64_000),
        (1, 48_000, 96_000),
        (2, 48_000, 384_000),
        (1, 32_000, 128_000),
        (2, 22_050, 64_000),
        (1, 24_000, 128_000),
        (2, 16_000, 64_000),
    ];
    let mut compared = 0;
    for &(channels, rate, bitrate) in cases {
        // 20 frames exercise the padding accumulation phase too.
        let input = fixture(channels, 20 * FRAME, rate, 1, 0x1234_5678);
        let ours = concat(&encode(&input, channels, rate, bitrate));
        let tag = format!("{channels}-{rate}-{bitrate}");
        let Some(theirs) = ffmpeg_encode(&ffmpeg, &input, channels, rate, bitrate, &tag) else {
            eprintln!("ffmpeg has no mp2fixed encoder; skipping");
            return;
        };
        assert_eq!(
            ours, theirs,
            "bitstream mismatch for ch={channels} rate={rate} bitrate={bitrate}"
        );
        compared += 1;
    }
    assert_eq!(compared, cases.len());
}
