//! Headless chapter tests: the player lists container chapters, resolves
//! `--chapter N` to the chapter start, and a next-chapter seek lands on that
//! timestamp.
//!
//! The two-chapter fixture is muxed at test time from the committed
//! `subtitles.mkv` H.264 stream (64x48, 10 fps, keyframes at every second)
//! into an MP4 with chapters "Intro" at 0s and "Next" at 1s, using the MP4
//! chapter support (`chpl` + QuickTime chapter track).

use std::path::{Path, PathBuf};
use std::process::Command;

// Register the demuxers/muxers used to build the fixture and read it back.
use oxmpeg_format_matroska_mux as _;
use oxmpeg_format_mp4 as _;
use oxmpeg_format_webm as _;

use oxmpeg_core::rational::Rational;
use oxmpeg_format::context::{InputContext, OutputContext};
use oxmpeg_format::demuxer::Chapter;

/// Remux the video stream of `subtitles.mkv` into a 2-chapter MP4.
fn two_chapter_fixture() -> PathBuf {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/subtitles.mkv");
    let out_path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("chapters_2.mp4");
    if out_path.exists() {
        return out_path;
    }

    let mut input = InputContext::open(source.to_str().unwrap()).expect("open subtitles.mkv");
    let video = input
        .streams
        .iter()
        .find(|s| s.codec_params.media_type == oxmpeg_core::MediaType::Video)
        .expect("subtitles.mkv has a video stream")
        .clone();

    let mut out = OutputContext::create(
        out_path.to_str().unwrap(),
        "mp4",
        std::slice::from_ref(&video),
    )
    .expect("create MP4 output");
    let mut intro = Chapter::new(0, Rational::new(1, 1000), 0, 1000);
    intro.set_title("Intro");
    let mut next = Chapter::new(1, Rational::new(1, 1000), 1000, 2000);
    next.set_title("Next");
    out.set_chapters(&[intro, next]).expect("set chapters");

    while let Ok(packet) = input.read_packet() {
        if packet.stream_index == video.index {
            out.write_packet(&packet).expect("write video packet");
        }
    }
    out.finish().expect("finish MP4");
    out_path
}

/// Run the player binary headlessly and return (success, stderr).
fn run_player(args: &[&str]) -> (bool, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_oxmpeg-play"))
        .args(args)
        .output()
        .expect("spawn oxmpeg-play");
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

#[test]
fn chapter_test_lists_chapters_with_titles() {
    let fixture = two_chapter_fixture();
    let (ok, stderr) = run_player(&[fixture.to_str().unwrap(), "--chapter-test"]);
    assert!(ok, "chapter-test failed: {stderr}");
    assert!(
        stderr.contains("chapter-test: count=2"),
        "expected two chapters: {stderr}"
    );
    assert!(
        stderr.contains("chapter-test: [0] start=0.000 title=Intro"),
        "missing first chapter: {stderr}"
    );
    assert!(
        stderr.contains("chapter-test: [1] start=1.000 title=Next"),
        "missing second chapter: {stderr}"
    );
}

#[test]
fn chapter_option_resolves_to_the_chapter_start() {
    let fixture = two_chapter_fixture();
    let (ok, stderr) = run_player(&[
        fixture.to_str().unwrap(),
        "--chapter-test",
        "--chapter",
        "1",
    ]);
    assert!(ok, "chapter-test --chapter 1 failed: {stderr}");
    assert!(
        stderr.contains("chapter-test: chapter[1] target=1.000 title=Next"),
        "chapter 1 must resolve to its start timestamp: {stderr}"
    );
}

#[test]
fn chapter_option_past_the_end_is_rejected() {
    let fixture = two_chapter_fixture();
    let (ok, stderr) = run_player(&[
        fixture.to_str().unwrap(),
        "--chapter-test",
        "--chapter",
        "9",
    ]);
    assert!(!ok, "chapter 9 must fail on a 2-chapter input");
    assert!(
        stderr.contains("chapter 9 not found (input has 2 chapters)"),
        "missing out-of-range error: {stderr}"
    );
}

#[test]
fn next_chapter_seek_lands_on_the_chapter_start() {
    let fixture = two_chapter_fixture();
    let (ok, stderr) = run_player(&[
        fixture.to_str().unwrap(),
        "--seek-test",
        "--seek-chapter",
        "1",
        "--seek-tolerance",
        "0.5",
    ]);
    assert!(ok, "seek-test to chapter 1 failed: {stderr}");
    assert!(
        stderr.contains("seek-test: PASS (2 epochs)"),
        "expected the start and chapter[1] epochs: {stderr}"
    );
    assert!(
        stderr.contains("seek-test: case=chapter[1]"),
        "missing chapter epoch report: {stderr}"
    );

    let report = stderr
        .lines()
        .find(|line| line.contains("case=chapter[1]"))
        .expect("chapter epoch report");
    let field = |key: &str| -> f64 {
        let rest = report
            .split_once(key)
            .unwrap_or_else(|| panic!("no {key} in {report}"))
            .1;
        rest.split_whitespace()
            .next()
            .unwrap_or_else(|| panic!("no value for {key} in {report}"))
            .trim_end_matches('s')
            .parse()
            .unwrap_or_else(|_| panic!("bad {key} value in {report}"))
    };
    let target = field("target=");
    let first = field("first_pts=");
    assert!(
        (target - 1.0).abs() < 1e-6,
        "chapter 1 starts at 1.0s, got {target}"
    );
    assert!(
        (first - target).abs() <= 0.5,
        "next-chapter seek landed at {first}, expected the chapter start {target}"
    );
}

#[test]
fn input_without_chapters_lists_none() {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/subtitles.mkv");
    let (ok, stderr) = run_player(&[source.to_str().unwrap(), "--chapter-test"]);
    assert!(ok, "chapter-test on an unchaptered input failed: {stderr}");
    assert!(
        stderr.contains("chapter-test: count=0"),
        "expected no chapters: {stderr}"
    );
}
