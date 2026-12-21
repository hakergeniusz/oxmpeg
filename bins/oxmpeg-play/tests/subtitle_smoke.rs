//! Headless smoke tests: the player pipeline demuxes, decodes and draws
//! subtitles from small Matroska files without opening a window or an audio
//! device.
//!
//! `subtitles.mkv` carries SubRip text on a 64x48 H.264 clip;
//! `bitmap_subtitles.mkv` is the same clip with a PGS bitmap track instead
//! (two 64x48 display sets: a red box at 0s and a green box at 1.5s, muxed
//! from a hand-built `.sup` with ffmpeg).

use std::path::Path;
use std::process::Command;

fn run_sub_test(fixture: &str) -> String {
    run_sub_test_with_args(fixture, &[])
}

/// Run `--sub-test` with extra display options and return stderr.
fn run_sub_test_with_args(fixture: &str, args: &[&str]) -> String {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(fixture);
    assert!(fixture.exists(), "missing fixture {}", fixture.display());

    let output = Command::new(env!("CARGO_BIN_EXE_oxmpeg-play"))
        .arg(&fixture)
        .arg("--sub-test")
        .args(args)
        .output()
        .expect("spawn oxmpeg-play");

    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(
        output.status.success(),
        "oxmpeg-play --sub-test failed: {}\nstdout: {}\nstderr: {stderr}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
    );
    assert!(
        stderr.contains("sub-test: cues="),
        "missing sub-test summary in stderr: {stderr}"
    );
    stderr
}

/// Value of `key=<number>` in the sub-test summary line.
fn summary_value(stderr: &str, key: &str) -> u64 {
    let summary = stderr
        .lines()
        .find(|line| line.contains("sub-test: cues="))
        .unwrap_or_else(|| panic!("no summary line in {stderr}"));
    let field = summary
        .split_whitespace()
        .find_map(|field| field.strip_prefix(key))
        .unwrap_or_else(|| panic!("no {key} field in {summary}"));
    field
        .trim_start_matches('=')
        .parse()
        .unwrap_or_else(|_| panic!("bad {key} value in {summary}"))
}

#[test]
fn player_processes_mkv_with_text_subtitles_headless() {
    let stderr = run_sub_test("subtitles.mkv");
    assert!(summary_value(&stderr, "cues") > 0);
    assert!(summary_value(&stderr, "text") > 0);
}

#[test]
fn player_draws_bitmap_subtitles_headless() {
    let stderr = run_sub_test("bitmap_subtitles.mkv");
    assert_eq!(
        summary_value(&stderr, "bitmap"),
        2,
        "both PGS display sets must decode: {stderr}"
    );
    assert!(
        summary_value(&stderr, "frames_with_subtitles") > 0,
        "bitmap overlays must be drawn onto video frames: {stderr}"
    );
}

#[test]
fn sub_display_options_are_accepted_headless() {
    let stderr = run_sub_test_with_args(
        "subtitles.mkv",
        &[
            "--sub-font-scale",
            "2",
            "--sub-color",
            "#FF0000",
            "--sub-position",
            "top",
            "--sub-delay",
            "200",
        ],
    );
    assert!(summary_value(&stderr, "cues") > 0);
}

#[test]
fn out_of_range_sub_font_scale_is_rejected() {
    let output = Command::new(env!("CARGO_BIN_EXE_oxmpeg-play"))
        .args(["unused.mkv", "--sub-font-scale", "9"])
        .output()
        .expect("spawn oxmpeg-play");
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("between 0.5 and 3"),
        "missing range error: {stderr}"
    );
}
