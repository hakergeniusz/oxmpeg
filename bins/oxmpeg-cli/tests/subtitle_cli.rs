//! End-to-end subtitle tests for the oxmpeg CLI: text subtitle demuxers,
//! `-map 0:s`, `-c:s copy` and text transcoding through the real binary.
//!
//! Every test drives `oxmpeg-cli` as a subprocess. Checks against the system
//! `ffmpeg` only run when it is installed, so the suite still passes in a
//! minimal CI image.

use std::path::PathBuf;
use std::process::{Command, Output};

const SRT_INPUT: &str = "1\n00:00:01,000 --> 00:00:03,000\nHello\n\n\
2\n00:00:04,500 --> 00:00:06,250\nWorld,\nline two\n";

/// `ffmpeg -i in.srt -c:s copy out.srt`
const SRT_CANONICAL: &str = "1\n00:00:01,000 --> 00:00:03,000\nHello\n\n\
2\n00:00:04,500 --> 00:00:06,250\nWorld,\nline two\n\n";

const VTT_INPUT: &str = "WEBVTT\n\n00:00:01.000 --> 00:00:03.000\nHello\n\n\
cue-two\n00:00:04.500 --> 00:00:06.250 align:start position:10%\nWorld,\nline two\n";

/// `ffmpeg -i in.vtt -c:s copy out.vtt`
const VTT_CANONICAL: &str = "WEBVTT\n\n00:01.000 --> 00:03.000\nHello\n\n\
cue-two\n00:04.500 --> 00:06.250 align:start position:10%\nWorld,\nline two\n";

/// ASS input with a header and two dialogues.
const ASS_INPUT: &str = "[Script Info]\n; A comment\nTitle: Test\nScriptType: v4.00+\n\n\
[V4+ Styles]\n\
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n\
Style: Default,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,10,10,10,1\n\n\
[Events]\n\
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n\
Dialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,Hello\n\
Dialogue: 1,0:00:04.50,0:00:06.25,Default,Bob,0,0,0,,{\\i1}World{\\i0},\\Nline two\n";

/// A unique temporary directory for one test, removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("oxmpeg-cli-subtitle-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create test dir");
        Self(dir)
    }

    fn path(&self, name: &str) -> String {
        self.0.join(name).to_string_lossy().into_owned()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_oxmpeg-cli")
}

fn run(args: &[&str]) -> Output {
    Command::new(bin())
        .args(args)
        .output()
        .expect("run oxmpeg-cli")
}

fn run_ok(args: &[&str]) {
    let out = run(args);
    assert!(
        out.status.success(),
        "oxmpeg-cli {args:?} failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn stderr_of(args: &[&str]) -> String {
    let out = run(args);
    assert!(
        !out.status.success(),
        "oxmpeg-cli {args:?} unexpectedly succeeded"
    );
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn ffmpeg_available() -> bool {
    Command::new("ffmpeg").arg("-version").output().is_ok()
}

fn read(path: &str) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"))
}

#[test]
fn srt_copy_roundtrip_is_canonical() {
    let tmp = TempDir::new("srt_copy");
    let input = tmp.path("in.srt");
    let output = tmp.path("out.srt");
    std::fs::write(&input, SRT_INPUT).unwrap();
    run_ok(&["-y", "-i", &input, "-c:s", "copy", &output]);
    assert_eq!(read(&output), SRT_CANONICAL);

    if ffmpeg_available() {
        let ff_out = tmp.path("ff.srt");
        let status = Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-y", "-i", &input])
            .args(["-c:s", "copy", &ff_out])
            .status()
            .unwrap();
        assert!(status.success());
        assert_eq!(read(&output), read(&ff_out), "oxmpeg vs ffmpeg SRT remux");
    }
}

#[test]
fn vtt_and_ass_copy_roundtrips_are_canonical() {
    let tmp = TempDir::new("vtt_ass_copy");

    let vtt_in = tmp.path("in.vtt");
    let vtt_out = tmp.path("out.vtt");
    std::fs::write(&vtt_in, VTT_INPUT).unwrap();
    run_ok(&["-y", "-i", &vtt_in, "-c:s", "copy", &vtt_out]);
    assert_eq!(read(&vtt_out), VTT_CANONICAL);

    let ass_in = tmp.path("in.ass");
    let ass_out = tmp.path("out.ass");
    std::fs::write(&ass_in, ASS_INPUT).unwrap();
    run_ok(&["-y", "-i", &ass_in, "-c:s", "copy", &ass_out]);
    assert_eq!(read(&ass_out), ASS_INPUT);
}

#[test]
fn srt_to_mkv_copy_and_back() {
    let tmp = TempDir::new("srt_mkv");
    let input = tmp.path("in.srt");
    let mkv = tmp.path("mid.mkv");
    let back = tmp.path("back.srt");
    std::fs::write(&input, SRT_INPUT).unwrap();
    run_ok(&["-y", "-i", &input, "-c:s", "copy", &mkv]);
    run_ok(&["-y", "-i", &mkv, "-map", "0:s:0", "-c:s", "copy", &back]);
    assert_eq!(read(&back), SRT_CANONICAL);

    // ffmpeg must be able to read the subtitle track we wrote.
    if ffmpeg_available() {
        let ff_back = tmp.path("ff_back.srt");
        let status = Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-y", "-i", &mkv])
            .args(["-map", "0:s:0", "-c:s", "copy", &ff_back])
            .status()
            .unwrap();
        assert!(
            status.success(),
            "ffmpeg could not extract oxmpeg's MKV subtitle"
        );
        assert_eq!(read(&ff_back), SRT_CANONICAL);
    }
}

#[test]
fn srt_to_vtt_transcode_keeps_timestamps() {
    let tmp = TempDir::new("srt_vtt");
    let input = tmp.path("in.srt");
    let output = tmp.path("out.vtt");
    std::fs::write(&input, SRT_INPUT).unwrap();
    run_ok(&["-y", "-i", &input, "-c:s", "webvtt", &output]);
    let text = read(&output);
    assert!(text.starts_with("WEBVTT\n"), "webvtt header: {text:?}");
    // Millisecond timestamps, not microseconds: the 1000x mistake would show
    // up as 00:00:01.000 -> 00:16:40.000.
    assert!(text.contains("00:01.000 --> 00:03.000"), "{text:?}");
    assert!(text.contains("00:04.500 --> 00:06.250"), "{text:?}");
    assert!(text.contains("Hello"), "{text:?}");
    assert!(text.contains("World,"), "{text:?}");
    assert!(text.contains("line two"), "{text:?}");
}

#[test]
fn vtt_to_srt_transcode_keeps_timestamps() {
    let tmp = TempDir::new("vtt_srt");
    let input = tmp.path("in.vtt");
    let output = tmp.path("out.srt");
    std::fs::write(&input, VTT_INPUT).unwrap();
    run_ok(&["-y", "-i", &input, "-c:s", "srt", &output]);
    let text = read(&output);
    assert!(text.contains("00:00:01,000 --> 00:00:03,000"), "{text:?}");
    assert!(text.contains("00:00:04,500 --> 00:00:06,250"), "{text:?}");
    assert!(text.contains("Hello"), "{text:?}");
}

#[test]
fn ass_to_srt_transcode_keeps_timestamps() {
    let tmp = TempDir::new("ass_srt");
    let input = tmp.path("in.ass");
    let output = tmp.path("out.srt");
    std::fs::write(&input, ASS_INPUT).unwrap();
    run_ok(&["-y", "-i", &input, "-c:s", "srt", &output]);
    let text = read(&output);
    assert!(text.contains("00:00:01,000 --> 00:00:03,000"), "{text:?}");
    assert!(text.contains("00:00:04,500 --> 00:00:06,250"), "{text:?}");
    assert!(text.contains("Hello"), "{text:?}");
}

#[test]
fn default_selection_transcodes_a_single_subtitle_input() {
    let tmp = TempDir::new("sub_default");
    let input = tmp.path("in.srt");
    let mkv = tmp.path("out.mkv");
    let ext = tmp.path("ext.ass");
    std::fs::write(&input, SRT_INPUT).unwrap();
    // No -map and no -c:s: the subtitle is auto-selected and transcoded to
    // Matroska's default subtitle codec (ASS).
    run_ok(&["-y", "-i", &input, &mkv]);
    run_ok(&["-y", "-i", &mkv, "-map", "0:s:0", "-c:s", "copy", &ext]);
    let text = read(&ext);
    assert!(text.contains("[Events]"), "{text:?}");
    assert!(text.contains("Dialogue:"), "{text:?}");
    assert!(text.contains("Hello"), "{text:?}");
}

#[test]
fn subtitle_mapping_errors_are_clean() {
    let tmp = TempDir::new("sub_errors");
    let input = tmp.path("in.srt");
    std::fs::write(&input, SRT_INPUT).unwrap();
    let out = tmp.path("out.mkv");

    // Only one subtitle stream exists.
    let err = stderr_of(&["-y", "-i", &input, "-map", "0:s:1", &out]);
    assert!(err.contains("matches no streams"), "{err}");

    // -sn disables the stream the map asks for.
    let err = stderr_of(&["-y", "-i", &input, "-sn", "-map", "0:s:0", &out]);
    assert!(err.contains("disabled with -sn"), "{err}");

    // MP4 has no subtitle sample entry yet: a clean error, not a panic.
    let mp4 = tmp.path("out.mp4");
    let err = stderr_of(&["-y", "-i", &input, "-c:s", "copy", &mp4]);
    assert!(err.contains("does not support subtitle streams"), "{err}");
    assert!(!err.contains("panicked"), "{err}");
}
