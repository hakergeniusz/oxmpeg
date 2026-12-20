//! End-to-end cover-art (attached picture) coverage for `oxmpeg-cli`.
//!
//! Creates a small MP4 plus a JPEG cover with system ffmpeg (skipping when it
//! is not installed), embeds the cover with `-i cover.jpg -map 1 -c:v:1 copy`,
//! checks the `covr` atom and ffprobe's attached-pic disposition, then reads
//! the cover back through the CLI and remuxes it byte-for-byte.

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

    // Embed the cover as the second video stream, copied verbatim.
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
