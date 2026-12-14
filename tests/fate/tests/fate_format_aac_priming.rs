//! Conformance test for AAC priming trim in MP4.
//!
//! FFmpeg's mov demuxer turns the edit list into AV_PKT_DATA_SKIP_SAMPLES
//! (priming + discard padding) and the generic decode layer applies it. The
//! oxmpeg MP4 demuxer maps the edit list onto packet trim fields, which the
//! native AAC decoder honours. The decoded sample count must match FFmpeg's.

mod common;

use oxmpeg_codec_aac as _;
use oxmpeg_format_mp4 as _;

use std::path::Path;
use std::process::Command;

use common::TempDir;
use oxmpeg_codec::decoder::DecoderBuilder;
use oxmpeg_core::error::Error;
use oxmpeg_format::context::InputContext;

fn find_program(name: &str) -> Option<String> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate.to_string_lossy().into_owned());
        }
    }
    None
}

fn generate(ffmpeg: &str, path: &str) {
    let status = Command::new(ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000",
            "-t",
            "1",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            path,
        ])
        .status()
        .expect("run ffmpeg");
    assert!(status.success(), "ffmpeg failed to generate {path}");
}

fn oxmpeg_decoded_samples(path: &Path) -> (u64, u64, u64) {
    let mut input = InputContext::open(path.to_str().unwrap()).unwrap();
    let params = input.stream(0).unwrap().codec_params.clone();
    let mut decoder = DecoderBuilder::new(params).open().unwrap();

    let (mut samples, mut trim_start, mut trim_end) = (0u64, 0u64, 0u64);
    loop {
        match input.read_packet() {
            Ok(pkt) => {
                trim_start += u64::from(pkt.trim_start);
                trim_end += u64::from(pkt.trim_end);
                decoder.send_packet(Some(&pkt)).unwrap();
                while let Ok(frame) = decoder.receive_frame() {
                    samples += u64::from(frame.audio().unwrap().nb_samples);
                }
            }
            Err(Error::Eof) => break,
            Err(e) => panic!("reading {}: {e}", path.display()),
        }
    }
    decoder.send_packet(None).unwrap();
    while let Ok(frame) = decoder.receive_frame() {
        samples += u64::from(frame.audio().unwrap().nb_samples);
    }
    (samples, trim_start, trim_end)
}

fn ffmpeg_decoded_samples(ffmpeg: &str, path: &Path) -> u64 {
    let output = Command::new(ffmpeg)
        .args([
            "-v",
            "error",
            "-i",
            path.to_str().unwrap(),
            "-f",
            "s16le",
            "-",
        ])
        .output()
        .expect("run ffmpeg decode");
    assert!(output.status.success(), "ffmpeg decode failed");
    // Mono 16-bit output.
    output.stdout.len() as u64 / 2
}

#[test]
fn aac_mp4_priming_is_trimmed() {
    let Some(ffmpeg) = find_program("ffmpeg") else {
        eprintln!("ffmpeg not found; skipping aac_mp4_priming_is_trimmed");
        return;
    };
    let tmp = TempDir::new("aac_priming");
    let path = tmp.path("aac.mp4");
    generate(&ffmpeg, &path);

    let (samples, trim_start, trim_end) = oxmpeg_decoded_samples(Path::new(&path));

    // The edit list must be visible as packet trims: AAC priming is 1024
    // samples, and the last frame carries some padding.
    assert_eq!(trim_start, 1024, "priming trim from the edit list");
    assert!(trim_end > 0, "padding trim from the edit list");

    let reference = ffmpeg_decoded_samples(&ffmpeg, Path::new(&path));
    let diff = samples.abs_diff(reference);
    assert!(
        diff <= 1024,
        "decoded {samples} samples, FFmpeg {reference} (diff {diff} > one AAC frame)"
    );
}
