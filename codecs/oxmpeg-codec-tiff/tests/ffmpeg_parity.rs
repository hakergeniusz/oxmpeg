//! FFmpeg parity tests for the TIFF decoder.
//!
//! For every supported pixel layout the test:
//! 1. renders a deterministic source image with FFmpeg into a PNG,
//! 2. converts it to TIFF with FFmpeg's TIFF encoder for each compression
//!    mode (raw, PackBits, LZW, Deflate),
//! 3. decodes the TIFF with this crate,
//! 4. decodes the same TIFF with FFmpeg into rawvideo in the matching pixel
//!    format and compares the planes byte for byte (TIFF is lossless).
//!
//! The test is skipped when ffmpeg is not installed.

use std::path::{Path, PathBuf};
use std::process::Command;

use oxmpeg_codec_tiff::decode_tiff;
use oxmpeg_core::frame::{Frame, FrameData, VideoFrameData};
use oxmpeg_core::pixel_format::PixelFormat;

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;

fn tmp_dir() -> PathBuf {
    let dir = std::env::temp_dir().join("oxmpeg-tiff-parity");
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn ffmpeg_available() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn run_ffmpeg(args: &[&str]) -> bool {
    let output = match Command::new("ffmpeg")
        .arg("-v")
        .arg("error")
        .arg("-y")
        .args(args)
        .output()
    {
        Ok(output) => output,
        Err(_) => return false,
    };
    if !output.status.success() {
        eprintln!(
            "ffmpeg {:?} failed:\n{}",
            args,
            String::from_utf8_lossy(&output.stderr)
        );
    }
    output.status.success()
}

fn video(frame: &Frame) -> &VideoFrameData {
    match &frame.data {
        FrameData::Video(v) => v,
        _ => panic!("expected a video frame"),
    }
}

/// FFmpeg pixel format name matching an oxmpeg output format.
fn ffmpeg_pix_fmt(format: PixelFormat) -> &'static str {
    match format {
        PixelFormat::MonoBlack => "monob",
        PixelFormat::Pal8 => "pal8",
        PixelFormat::Gray8 => "gray",
        PixelFormat::Gray16le => "gray16le",
        PixelFormat::Gray16be => "gray16be",
        PixelFormat::Ya8 => "ya8",
        PixelFormat::Ya16le => "ya16le",
        PixelFormat::Ya16be => "ya16be",
        PixelFormat::Rgb24 => "rgb24",
        PixelFormat::Rgba => "rgba",
        PixelFormat::Rgb48le => "rgb48le",
        PixelFormat::Rgb48be => "rgb48be",
        PixelFormat::Rgba64le => "rgba64le",
        PixelFormat::Rgba64be => "rgba64be",
        other => panic!("no ffmpeg pixel format for {other:?}"),
    }
}

/// Bytes per rawvideo row written by FFmpeg for `format` at WIDTH.
fn ffmpeg_row_bytes(format: PixelFormat) -> usize {
    let w = WIDTH as usize;
    match format {
        PixelFormat::MonoBlack => w.div_ceil(8),
        PixelFormat::Pal8 | PixelFormat::Gray8 => w,
        PixelFormat::Ya8 | PixelFormat::Gray16le | PixelFormat::Gray16be => w * 2,
        PixelFormat::Ya16le | PixelFormat::Ya16be => w * 4,
        PixelFormat::Rgb24 => w * 3,
        PixelFormat::Rgba => w * 4,
        PixelFormat::Rgb48le | PixelFormat::Rgb48be => w * 6,
        PixelFormat::Rgba64le | PixelFormat::Rgba64be => w * 8,
        other => panic!("no row size for {other:?}"),
    }
}

fn check_frames_equal(our: &VideoFrameData, theirs: &[u8], case: &str) {
    let plane = &our.planes[0];
    let data = &plane.buffer.data()[plane.offset..];
    let row_bytes = ffmpeg_row_bytes(our.format);
    // rawvideo for PAL8 appends the 256-entry palette after the index plane.
    let palette_len = if our.format == PixelFormat::Pal8 {
        256 * 4
    } else {
        0
    };
    assert_eq!(
        theirs.len(),
        row_bytes * HEIGHT as usize + palette_len,
        "{case}: ffmpeg rawvideo size"
    );
    for y in 0..HEIGHT as usize {
        let ours = &data[y * plane.linesize..][..row_bytes];
        let ff = &theirs[y * row_bytes..][..row_bytes];
        assert_eq!(
            ours, ff,
            "{case}: row {y} differs (format {:?})",
            our.format
        );
    }
    if palette_len != 0 {
        let pal_plane = &our.planes[1];
        let ours = &pal_plane.buffer.data()[pal_plane.offset..][..palette_len];
        let ff = &theirs[row_bytes * HEIGHT as usize..];
        assert_eq!(ours, ff, "{case}: palette differs");
    }
}

fn ffmpeg_decode_raw(tiff: &Path, format: PixelFormat, out: &Path) -> Vec<u8> {
    let pix_fmt = ffmpeg_pix_fmt(format);
    let ok = run_ffmpeg(&[
        "-i",
        tiff.to_str().unwrap(),
        "-pix_fmt",
        pix_fmt,
        "-f",
        "rawvideo",
        out.to_str().unwrap(),
    ]);
    assert!(ok, "ffmpeg failed to decode {}", tiff.display());
    std::fs::read(out).unwrap()
}

/// One source layout: FFmpeg format used to render the PNG, and the
/// expected oxmpeg output format.
struct Case {
    name: &'static str,
    src_fmt: &'static str,
    expected: PixelFormat,
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            name: "gray8",
            src_fmt: "gray",
            expected: PixelFormat::Gray8,
        },
        Case {
            name: "rgb24",
            src_fmt: "rgb24",
            expected: PixelFormat::Rgb24,
        },
        Case {
            name: "rgba",
            src_fmt: "rgba",
            expected: PixelFormat::Rgba,
        },
        Case {
            name: "gray16le",
            src_fmt: "gray16le",
            expected: PixelFormat::Gray16le,
        },
        Case {
            name: "rgb48le",
            src_fmt: "rgb48le",
            expected: PixelFormat::Rgb48le,
        },
        Case {
            name: "ya8",
            src_fmt: "ya8",
            expected: PixelFormat::Ya8,
        },
        Case {
            name: "monow",
            src_fmt: "monow",
            expected: PixelFormat::MonoBlack,
        },
        Case {
            name: "pal8",
            src_fmt: "pal8",
            expected: PixelFormat::Pal8,
        },
        Case {
            name: "ya16le",
            src_fmt: "ya16le",
            expected: PixelFormat::Ya16le,
        },
        Case {
            name: "rgba64le",
            src_fmt: "rgba64le",
            expected: PixelFormat::Rgba64le,
        },
    ]
}

#[test]
fn decodes_ffmpeg_tiffs_bit_exactly() {
    if !ffmpeg_available() {
        eprintln!("ffmpeg not installed, skipping TIFF parity test");
        return;
    }
    let dir = tmp_dir();
    let src = dir.join("src.png");
    let tiff = dir.join("out.tiff");
    let raw = dir.join("out.raw");
    let compressions = ["raw", "packbits", "lzw", "deflate"];
    let mut checked = 0;
    for case in cases() {
        let source = format!(
            "testsrc2=size={WIDTH}x{HEIGHT}:rate=1,format={}",
            case.src_fmt
        );
        let ok = run_ffmpeg(&[
            "-f",
            "lavfi",
            "-i",
            &source,
            "-frames:v",
            "1",
            src.to_str().unwrap(),
        ]);
        assert!(ok, "{}: failed to render the source PNG", case.name);
        for compr in compressions {
            let ok = run_ffmpeg(&[
                "-i",
                src.to_str().unwrap(),
                "-compression_algo",
                compr,
                tiff.to_str().unwrap(),
            ]);
            assert!(ok, "{}: ffmpeg failed to encode TIFF ({compr})", case.name);
            let data = std::fs::read(&tiff).unwrap();
            let frame = decode_tiff(&data)
                .unwrap_or_else(|e| panic!("{}: decode failed ({compr}): {e}", case.name));
            let v = video(&frame);
            assert_eq!(
                v.format, case.expected,
                "{}: unexpected output format",
                case.name
            );
            let theirs = ffmpeg_decode_raw(&tiff, v.format, &raw);
            check_frames_equal(v, &theirs, &format!("{} ({compr})", case.name));
            checked += 1;
        }
    }
    assert!(checked >= 4, "expected to check several combinations");
}
