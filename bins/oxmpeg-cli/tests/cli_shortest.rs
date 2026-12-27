//! End-to-end `-shortest` coverage for `oxmpeg-cli`.
//!
//! Each case builds a 0.8 s video + 0.4 s audio fixture with the CLI itself,
//! muxes it with and without `-shortest`, and reads the output duration back
//! from the Matroska Segment Info. FFmpeg's `-shortest` stops the output when
//! the shortest output stream ends, so the muxed duration must drop to ~0.4 s;
//! without it the 0.8 s video keeps the container at ~0.8 s.

use std::path::{Path, PathBuf};
use std::process::Command;

fn temp_dir(tag: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("oxmpeg-cli-shortest-{}-{tag}", std::process::id()));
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
        "oxmpeg-cli {args:?} failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    out
}

/// Duration of a Matroska file in microseconds, read from the Segment Info.
/// The CLI's probe mode does not report container duration, so the test
/// parses the EBML directly: Duration is a float in TimestampScale units
/// (1 ms by default).
fn mkv_duration_us(path: &Path) -> i64 {
    const SEGMENT: u64 = 0x1853_8067;
    const INFO: u64 = 0x1549_a966;
    const TIMESTAMP_SCALE: u64 = 0x002a_d7b1;
    const DURATION: u64 = 0x4489;

    let data = std::fs::read(path).unwrap();
    let (seg_start, seg_end) = find_ebml(&data, 0, data.len(), SEGMENT, &[SEGMENT])
        .unwrap_or_else(|| panic!("no Segment in {}", path.display()));
    let (info_start, info_end) =
        find_ebml(&data, seg_start, seg_end, INFO, &[INFO]).expect("no Segment Info");

    let (mut scale_ns, mut duration) = (1_000_000u64, None);
    let mut pos = info_start;
    while let Some((id, start, end)) = next_ebml(&data, &mut pos, info_end) {
        match id {
            TIMESTAMP_SCALE => scale_ns = read_uint(&data[start..end]),
            DURATION => duration = Some(read_float(&data[start..end])),
            _ => {}
        }
    }
    let duration = duration.expect("no Duration element");
    (duration * scale_ns as f64 / 1_000.0).round() as i64
}

/// Finds the first `target` element, descending into the `containers` masters.
fn find_ebml(
    data: &[u8],
    start: usize,
    end: usize,
    target: u64,
    containers: &[u64],
) -> Option<(usize, usize)> {
    let mut pos = start;
    while let Some((id, child_start, child_end)) = next_ebml(data, &mut pos, end) {
        if id == target {
            return Some((child_start, child_end));
        }
        if containers.contains(&id)
            && let Some(found) = find_ebml(data, child_start, child_end, target, containers)
        {
            return Some(found);
        }
    }
    None
}

/// Next EBML element as (id, content start, content end).
fn next_ebml(data: &[u8], pos: &mut usize, end: usize) -> Option<(u64, usize, usize)> {
    if *pos >= end {
        return None;
    }
    let first = data[*pos];
    let id_len = first.leading_zeros() as usize + 1;
    let mut id = 0u64;
    for _ in 0..id_len {
        id = (id << 8) | data[*pos] as u64;
        *pos += 1;
    }
    let first = data[*pos];
    let size_len = first.leading_zeros() as usize + 1;
    let mut size = (first as u64) & (0xFF >> size_len);
    *pos += 1;
    for _ in 1..size_len {
        size = (size << 8) | data[*pos] as u64;
        *pos += 1;
    }
    let content_start = *pos;
    // All bits set means "unknown size": the element runs to its parent's end.
    let unknown = size == (1u64 << (7 * size_len)) - 1;
    let content_end = if unknown {
        end
    } else {
        (content_start + size as usize).min(end)
    };
    *pos = content_end;
    Some((id, content_start, content_end))
}

fn read_uint(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0u64, |acc, &b| (acc << 8) | b as u64)
}

fn read_float(bytes: &[u8]) -> f64 {
    match bytes.len() {
        4 => f32::from_be_bytes(bytes.try_into().unwrap()) as f64,
        8 => f64::from_be_bytes(bytes.try_into().unwrap()),
        other => panic!("unexpected float size {other}"),
    }
}

/// 0.8 s of 64x48 yuv420p: the H.264 elementary demuxer runs at 25 fps (the
/// encoder writes no VUI timing info), so 20 frames make a 0.8 s track.
///
/// Kept small on purpose: the debug-mode h264 encode is single-threaded and
/// dominates the test runtime, and these tests run under nextest's 60 s
/// per-test timeout while the whole workspace competes for cores on CI.
fn write_yuv_video(path: &Path) {
    const W: usize = 64;
    const H: usize = 48;
    const FRAMES: usize = 20;
    let mut data = Vec::new();
    for frame in 0..FRAMES {
        let luma = (frame * 8) as u8;
        for y in 0..H {
            for x in 0..W {
                data.push(luma.wrapping_add((x + y) as u8));
            }
        }
        data.extend(std::iter::repeat_n(128u8, W * H / 2));
    }
    std::fs::write(path, data).unwrap();
}

/// 0.4 s of 8 kHz mono 16-bit PCM.
fn write_wav_audio(path: &Path) {
    const RATE: u32 = 8000;
    const SAMPLES: usize = RATE as usize * 4 / 10;
    let mut out = Vec::new();
    let data_len = (SAMPLES * 2) as u32;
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
    for i in 0..SAMPLES {
        let sample =
            (((i as f64) * 440.0 * 2.0 * std::f64::consts::PI / RATE as f64).sin() * 8000.0) as i16;
        out.extend_from_slice(&sample.to_le_bytes());
    }
    std::fs::write(path, out).unwrap();
}

/// Fixture paths: a 3 s video-only Matroska, a 1 s WAV, and a Matroska with
/// both (a 3 s container holding a 1 s audio track).
struct Fixture {
    video: PathBuf,
    audio: PathBuf,
    combined: PathBuf,
}

fn build_fixture(tag: &str) -> Fixture {
    let dir = temp_dir(tag);
    let yuv = dir.join("video.yuv");
    let h264 = dir.join("video.h264");
    let wav = dir.join("audio.wav");
    let video = dir.join("video.mkv");
    let combined = dir.join("combined.mkv");
    write_yuv_video(&yuv);
    write_wav_audio(&wav);

    run_cli(&[
        "-hide_banner",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "-s",
        "64x48",
        "-framerate",
        "25",
        "-i",
        yuv.to_str().unwrap(),
        "-c:v",
        "h264",
        "-y",
        h264.to_str().unwrap(),
    ]);
    run_cli(&[
        "-hide_banner",
        "-i",
        h264.to_str().unwrap(),
        "-c:v",
        "copy",
        "-y",
        video.to_str().unwrap(),
    ]);
    run_cli(&[
        "-hide_banner",
        "-i",
        h264.to_str().unwrap(),
        "-i",
        wav.to_str().unwrap(),
        "-c:v",
        "copy",
        "-c:a",
        "copy",
        "-y",
        combined.to_str().unwrap(),
    ]);

    Fixture {
        video,
        audio: wav,
        combined,
    }
}

/// Mux one input to Matroska with optional `-shortest` and return the output
/// duration.
fn mux(inputs: &[&Path], shortest: bool, extra: &[&str], tag: &str) -> i64 {
    let dir = temp_dir(tag);
    let out = dir.join("out.mkv");
    let mut args: Vec<String> = vec!["-hide_banner".into()];
    for input in inputs {
        args.push("-i".into());
        args.push(input.to_str().unwrap().into());
    }
    args.extend(["-c", "copy", "-y"].map(Into::into));
    args.extend(extra.iter().map(|s| (*s).to_string()));
    if shortest {
        args.push("-shortest".into());
    }
    args.push(out.to_str().unwrap().into());
    let borrowed: Vec<&str> = args.iter().map(String::as_str).collect();
    run_cli(&borrowed);
    mkv_duration_us(&out)
}

#[test]
fn shortest_cuts_a_long_video_to_the_short_audio() {
    let fixture = build_fixture("single");
    let full = mux(&[&fixture.combined], false, &[], "single-full");
    assert_duration_near(full, 800_000, "without -shortest");
    let cut = mux(&[&fixture.combined], true, &[], "single-cut");
    assert_duration_near(cut, 400_000, "with -shortest");
}

#[test]
fn shortest_applies_across_multiple_inputs() {
    let fixture = build_fixture("multi");
    let full = mux(&[&fixture.video, &fixture.audio], false, &[], "multi-full");
    assert_duration_near(full, 800_000, "without -shortest");
    let cut = mux(&[&fixture.video, &fixture.audio], true, &[], "multi-cut");
    assert_duration_near(cut, 400_000, "with -shortest");
}

#[test]
fn shortest_is_a_noop_for_a_single_stream() {
    let fixture = build_fixture("single-stream");
    let full = mux(&[&fixture.video], false, &[], "solo-full");
    let cut = mux(&[&fixture.video], true, &[], "solo-cut");
    assert_duration_near(full, 800_000, "single stream");
    assert_duration_near(cut, 800_000, "single stream with -shortest");
}

#[test]
fn earlier_t_wins_over_shortest() {
    let fixture = build_fixture("t-interaction");
    // -t 0.2 is earlier than the 0.4 s audio: -t wins.
    let cut = mux(&[&fixture.combined], true, &["-t", "0.2"], "t-shorter");
    assert_duration_near(cut, 200_000, "-t 0.2 with -shortest");
    // -t 0.6 is later than the 0.4 s audio: -shortest wins.
    let cut = mux(&[&fixture.combined], true, &["-t", "0.6"], "t-longer");
    assert_duration_near(cut, 400_000, "-t 0.6 with -shortest");
}

fn assert_duration_near(actual_us: i64, expected_us: i64, what: &str) {
    let tolerance = 150_000;
    assert!(
        (actual_us - expected_us).abs() <= tolerance,
        "{what}: duration {actual_us} us is not within {tolerance} us of {expected_us} us"
    );
}

fn ffmpeg_available() -> bool {
    Command::new("ffmpeg").arg("-version").output().is_ok()
        && Command::new("ffprobe").arg("-version").output().is_ok()
}

/// Duration of a file as ffprobe sees it, in microseconds.
fn ffprobe_duration_us(path: &Path) -> i64 {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=nw=1:nk=1",
        ])
        .arg(path)
        .output()
        .expect("spawn ffprobe");
    assert!(
        out.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let secs: f64 = String::from_utf8_lossy(&out.stdout).trim().parse().unwrap();
    (secs * 1_000_000.0).round() as i64
}

/// `-shortest` must land on the same output duration as FFmpeg's for the same
/// command. Skipped when the system FFmpeg is not installed.
#[test]
fn shortest_output_matches_ffmpeg() {
    if !ffmpeg_available() {
        return;
    }
    let fixture = build_fixture("ffmpeg-parity");
    let dir = temp_dir("ffmpeg-parity-out");
    let ff_out = dir.join("ffmpeg.mkv");
    let status = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y", "-i"])
        .arg(&fixture.combined)
        .args(["-c", "copy", "-shortest"])
        .arg(&ff_out)
        .status()
        .expect("spawn ffmpeg");
    assert!(status.success(), "ffmpeg -shortest failed");

    let ours = mux(&[&fixture.combined], true, &[], "ffmpeg-parity-ours");
    let reference = ffprobe_duration_us(&ff_out);
    assert_duration_near(ours, reference, "-shortest against ffmpeg");
}
