//! End-to-end cover-art (attached picture) coverage for `oxmpeg-cli`.
//!
//! Creates a small MP4 plus a JPEG cover with system ffmpeg (skipping when it
//! is not installed), embeds the cover with
//! `-i cover.jpg -map 1 -c:v:1 copy -disposition:v:1 attached_pic` (motion
//! MJPEG is not auto-tagged; the explicit disposition selects cover-art
//! handling), checks the `covr` atom and ffprobe's attached-pic disposition,
//! then reads the cover back through the CLI and remuxes it byte-for-byte.

use std::path::PathBuf;
use std::process::Command;

fn find_program(name: &str) -> Option<String> {
    let output = Command::new("sh")
        .args(["-c", &format!("command -v {name}")])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if path.is_empty() { None } else { Some(path) }
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("oxmpeg-cover-{}-{tag}", std::process::id()));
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

/// Image bytes of the first `data` box inside the `covr` atom.
fn covr_image(mp4: &[u8]) -> Option<Vec<u8>> {
    let pos = mp4.windows(4).position(|w| w == b"covr")?;
    let start = pos - 4;
    let size = u32::from_be_bytes(mp4[start..pos].try_into().unwrap()) as usize;
    let covr = &mp4[pos + 4..start + size];
    let dpos = covr.windows(4).position(|w| w == b"data")?;
    let dstart = dpos - 4;
    let dsize = u32::from_be_bytes(covr[dstart..dpos].try_into().unwrap()) as usize;
    // data box: 4-byte type + 4-byte locale, then the image.
    Some(covr[dpos + 4 + 8..dstart + dsize].to_vec())
}

#[test]
fn embed_jpeg_cover_and_read_it_back() {
    let Some(ffmpeg) = find_program("ffmpeg") else {
        eprintln!("ffmpeg not found; skipping embed_jpeg_cover_and_read_it_back");
        return;
    };
    let dir = temp_dir("embed");
    let in_mp4 = dir.join("in.mp4");
    let cover = dir.join("cover.jpg");
    let out_mp4 = dir.join("out.mp4");
    let cover_only = dir.join("cover_only.mp4");

    // Source with one video and one audio track.
    let status = Command::new(&ffmpeg)
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=0.4:size=64x48:rate=10",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
        ])
        .arg(&in_mp4)
        .status()
        .expect("spawn ffmpeg");
    if !status.success() {
        eprintln!("ffmpeg cannot encode the fixture; skipping");
        return;
    }
    let status = Command::new(&ffmpeg)
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=32x32",
            "-frames:v",
            "1",
        ])
        .arg(&cover)
        .status()
        .expect("spawn ffmpeg");
    assert!(status.success(), "ffmpeg failed to write the cover");

    // Embed the cover as the second video stream, copied verbatim. MJPEG is
    // not auto-tagged (a .mjpeg file may hold a movie), so the cover-art
    // disposition is requested explicitly.
    run_cli(&[
        "-y",
        "-hide_banner",
        "-i",
        in_mp4.to_str().unwrap(),
        "-i",
        cover.to_str().unwrap(),
        "-map",
        "0",
        "-map",
        "1",
        "-c",
        "copy",
        "-c:v:1",
        "copy",
        "-disposition:v:1",
        "attached_pic",
        out_mp4.to_str().unwrap(),
    ]);

    let expected_cover = std::fs::read(&cover).unwrap();
    let muxed = std::fs::read(&out_mp4).unwrap();
    assert_eq!(
        covr_image(&muxed).as_deref(),
        Some(expected_cover.as_slice()),
        "covr must store the JPEG verbatim"
    );

    // ffprobe agrees the second video stream is cover art.
    if let Some(ffprobe) = find_program("ffprobe") {
        let probe = Command::new(ffprobe)
            .args([
                "-v",
                "error",
                "-show_streams",
                "-of",
                "json",
                out_mp4.to_str().unwrap(),
            ])
            .output()
            .expect("run ffprobe");
        assert!(probe.status.success(), "ffprobe failed");
        let text = String::from_utf8_lossy(&probe.stdout);
        assert!(text.contains("\"attached_pic\": 1"), "{text}");
    }

    // Reading back through oxmpeg shows the attached-picture disposition.
    let probe = run_cli(&["-hide_banner", "-i", out_mp4.to_str().unwrap()]);
    let stderr = String::from_utf8_lossy(&probe.stderr);
    assert!(stderr.contains("(attached pic)"), "{stderr}");

    // Remux only the cover: the disposition is copied and stays a covr atom.
    run_cli(&[
        "-y",
        "-hide_banner",
        "-i",
        out_mp4.to_str().unwrap(),
        "-map",
        "0:v:1",
        "-c",
        "copy",
        cover_only.to_str().unwrap(),
    ]);
    let remuxed = std::fs::read(&cover_only).unwrap();
    assert_eq!(
        covr_image(&remuxed).as_deref(),
        Some(expected_cover.as_slice()),
        "cover must survive a demux/remux round trip"
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// A still PNG copied verbatim is the one input that is unambiguously a
/// single picture, so it is auto-tagged as cover art without an explicit
/// `-disposition`.
#[test]
fn png_cover_is_auto_tagged() {
    let Some(ffmpeg) = find_program("ffmpeg") else {
        eprintln!("ffmpeg not found; skipping png_cover_is_auto_tagged");
        return;
    };
    let dir = temp_dir("png-auto");
    let cover = dir.join("cover.png");
    let out_mp4 = dir.join("out.mp4");

    let status = Command::new(&ffmpeg)
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=32x32",
            "-frames:v",
            "1",
        ])
        .arg(&cover)
        .status()
        .expect("spawn ffmpeg");
    assert!(status.success(), "ffmpeg failed to write the cover");

    run_cli(&[
        "-y",
        "-hide_banner",
        "-i",
        cover.to_str().unwrap(),
        "-c",
        "copy",
        out_mp4.to_str().unwrap(),
    ]);

    let muxed = std::fs::read(&out_mp4).unwrap();
    let expected = std::fs::read(&cover).unwrap();
    assert_eq!(
        covr_image(&muxed).as_deref(),
        Some(expected.as_slice()),
        "a copied still PNG must be written as a covr atom"
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// A motion MJPEG file holds a movie, not a cover image: copying it must
/// not tag the stream as attached_pic.
#[test]
fn motion_mjpeg_is_not_auto_tagged() {
    let Some(ffmpeg) = find_program("ffmpeg") else {
        eprintln!("ffmpeg not found; skipping motion_mjpeg_is_not_auto_tagged");
        return;
    };
    let dir = temp_dir("mjpeg-noauto");
    let motion = dir.join("motion.mjpeg");
    let out_mkv = dir.join("out.mkv");

    let status = Command::new(&ffmpeg)
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=0.4:size=64x48:rate=10",
            "-c:v",
            "mjpeg",
        ])
        .arg(&motion)
        .status()
        .expect("spawn ffmpeg");
    assert!(status.success(), "ffmpeg failed to write the mjpeg file");

    run_cli(&[
        "-y",
        "-hide_banner",
        "-i",
        motion.to_str().unwrap(),
        "-c",
        "copy",
        out_mkv.to_str().unwrap(),
    ]);

    // The oxmpeg probe prints "(attached pic)" next to attached-picture
    // streams; the remuxed motion MJPEG must stay an ordinary video track.
    let probe = run_cli(&["-hide_banner", "-i", out_mkv.to_str().unwrap()]);
    let stderr = String::from_utf8_lossy(&probe.stderr);
    assert!(
        !stderr.contains("(attached pic)"),
        "motion MJPEG must not be auto-tagged as attached_pic:\n{stderr}"
    );
    assert!(
        stderr.contains("Video"),
        "expected a video stream in the remuxed file:\n{stderr}"
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// A cover embedded in an Matroska file survives an mkv -> mkv remux: the
/// attached picture is read back as a stream with the attached_pic
/// disposition and written again as an AttachedFile holding the same bytes.
#[test]
fn cover_survives_mkv_remux() {
    let Some(ffmpeg) = find_program("ffmpeg") else {
        eprintln!("ffmpeg not found; skipping cover_survives_mkv_remux");
        return;
    };
    let dir = temp_dir("mkv-remux");
    let base_mp4 = dir.join("base.mp4");
    let cover = dir.join("cover.jpg");
    let covered_mp4 = dir.join("covered.mp4");
    let covered = dir.join("covered.mkv");
    let remuxed = dir.join("remuxed.mkv");

    let status = Command::new(&ffmpeg)
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=0.4:size=64x48:rate=10",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(&base_mp4)
        .status()
        .expect("spawn ffmpeg");
    assert!(status.success(), "ffmpeg failed to create the base video");
    let status = Command::new(&ffmpeg)
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=32x32",
            "-frames:v",
            "1",
        ])
        .arg(&cover)
        .status()
        .expect("spawn ffmpeg");
    assert!(status.success(), "ffmpeg failed to write the cover");

    // Embed the cover as an attached picture in an mp4 first (that is the
    // interchange form matroska readers can consume).
    run_cli(&[
        "-y",
        "-hide_banner",
        "-i",
        base_mp4.to_str().unwrap(),
        "-i",
        cover.to_str().unwrap(),
        "-map",
        "0",
        "-map",
        "1",
        "-c",
        "copy",
        "-disposition:v:1",
        "attached_pic",
        covered_mp4.to_str().unwrap(),
    ]);

    // mp4 -> matroska: the covr atom becomes an AttachedFile. The CLI maps
    // the first stream of each type per input, so the main video (stream
    // 0:v:0) and the cover (stream 0:v:1) are addressed through two input
    // instances of the same file.
    run_cli(&[
        "-y",
        "-hide_banner",
        "-i",
        covered_mp4.to_str().unwrap(),
        "-i",
        covered_mp4.to_str().unwrap(),
        "-map",
        "0:v:0",
        "-map",
        "1:v:1",
        "-c",
        "copy",
        covered.to_str().unwrap(),
    ]);
    let cover_bytes = std::fs::read(&cover).unwrap();
    let covered_bytes = std::fs::read(&covered).unwrap();
    assert!(
        covered_bytes
            .windows(cover_bytes.len())
            .any(|w| w == cover_bytes),
        "the cover must be stored in the matroska file"
    );

    // mkv -> mkv: the AttachedFile must survive the remux untouched.
    run_cli(&[
        "-y",
        "-hide_banner",
        "-i",
        covered.to_str().unwrap(),
        "-i",
        covered.to_str().unwrap(),
        "-map",
        "0:v:0",
        "-map",
        "1:v:1",
        "-c",
        "copy",
        remuxed.to_str().unwrap(),
    ]);
    let remuxed_bytes = std::fs::read(&remuxed).unwrap();
    assert!(
        remuxed_bytes
            .windows(cover_bytes.len())
            .any(|w| w == cover_bytes),
        "the cover must survive an mkv-to-mkv remux byte-for-byte"
    );

    // Both files probe as carrying an attached picture.
    for path in [&covered, &remuxed] {
        let probe = run_cli(&["-hide_banner", "-i", path.to_str().unwrap()]);
        let stderr = String::from_utf8_lossy(&probe.stderr);
        assert!(
            stderr.contains("(attached pic)"),
            "expected an attached picture in {path:?}:\n{stderr}"
        );
    }

    std::fs::remove_dir_all(&dir).ok();
}

/// `-disposition:a` must reach the audio stream (it used to be silently
/// dropped outside the video branch). ffprobe reads the flag from the
/// TrackFlagForced element written by the matroska muxer.
#[test]
fn audio_disposition_is_written() {
    let Some(ffmpeg) = find_program("ffmpeg") else {
        eprintln!("ffmpeg not found; skipping audio_disposition_is_written");
        return;
    };
    let Some(ffprobe) = find_program("ffprobe") else {
        eprintln!("ffprobe not found; skipping audio_disposition_is_written");
        return;
    };
    let dir = temp_dir("disp-a");
    let wav = dir.join("in.wav");
    let out_mkv = dir.join("out.mkv");
    let plain_mkv = dir.join("plain.mkv");

    let status = Command::new(&ffmpeg)
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.2",
            "-c:a",
            "pcm_s16le",
        ])
        .arg(&wav)
        .status()
        .expect("spawn ffmpeg");
    assert!(status.success(), "ffmpeg failed to write the wav");

    run_cli(&[
        "-y",
        "-hide_banner",
        "-i",
        wav.to_str().unwrap(),
        "-c:a",
        "copy",
        "-disposition:a",
        "forced",
        out_mkv.to_str().unwrap(),
    ]);

    let probe = Command::new(&ffprobe)
        .args(["-v", "error", "-show_streams", out_mkv.to_str().unwrap()])
        .output()
        .expect("run ffprobe");
    let text = String::from_utf8_lossy(&probe.stdout);
    assert!(
        text.contains("DISPOSITION:forced=1"),
        "expected DISPOSITION:forced=1 in ffprobe output:\n{text}"
    );

    // Without the option the flag stays clear.
    run_cli(&[
        "-y",
        "-hide_banner",
        "-i",
        wav.to_str().unwrap(),
        "-c:a",
        "copy",
        plain_mkv.to_str().unwrap(),
    ]);
    let probe = Command::new(&ffprobe)
        .args(["-v", "error", "-show_streams", plain_mkv.to_str().unwrap()])
        .output()
        .expect("run ffprobe");
    let text = String::from_utf8_lossy(&probe.stdout);
    assert!(
        text.contains("DISPOSITION:forced=0"),
        "expected DISPOSITION:forced=0 in ffprobe output:\n{text}"
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// `-disposition:s forced` parses and is applied to subtitle streams too;
/// an invalid value is rejected with an error instead of being dropped.
#[test]
fn subtitle_disposition_parses_and_applies() {
    let dir = temp_dir("disp-s");
    let srt = dir.join("in.srt");
    std::fs::write(&srt, "1\n00:00:00,000 --> 00:00:01,000\nhello\n\n").unwrap();
    let out_mkv = dir.join("out.mkv");

    run_cli(&[
        "-y",
        "-hide_banner",
        "-i",
        srt.to_str().unwrap(),
        "-c:s",
        "copy",
        "-disposition:s",
        "forced",
        out_mkv.to_str().unwrap(),
    ]);

    if let Some(ffprobe) = find_program("ffprobe") {
        let probe = Command::new(&ffprobe)
            .args(["-v", "error", "-show_streams", out_mkv.to_str().unwrap()])
            .output()
            .expect("run ffprobe");
        let text = String::from_utf8_lossy(&probe.stdout);
        assert!(
            text.contains("DISPOSITION:forced=1"),
            "expected DISPOSITION:forced=1 in ffprobe output:\n{text}"
        );
    }

    // A bogus disposition value must fail loudly.
    let out = Command::new(env!("CARGO_BIN_EXE_oxmpeg-cli"))
        .args([
            "-y",
            "-hide_banner",
            "-i",
            srt.to_str().unwrap(),
            "-c:s",
            "copy",
            "-disposition:s",
            "bogus_disposition",
            out_mkv.to_str().unwrap(),
        ])
        .output()
        .expect("spawn oxmpeg-cli");
    assert!(
        !out.status.success(),
        "an unknown disposition must fail the command"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("disposition"),
        "error should mention the disposition:\n{stderr}"
    );

    std::fs::remove_dir_all(&dir).ok();
}
