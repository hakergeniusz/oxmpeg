//! FFmpeg parity tests for the TIFF decoder.
//!
//! For every supported pixel layout the test:
//! 1. renders a deterministic source image (a PNG for packed layouts, the
//!    raw YUV frame itself for subsampled ones),
//! 2. converts it to TIFF with FFmpeg's TIFF encoder for each compression
//!    mode (raw, PackBits, LZW, Deflate) - or with ImageMagick for the
//!    separated (CMYK) photometric, which FFmpeg cannot encode,
//! 3. decodes the TIFF with this crate,
//! 4. decodes the same TIFF with FFmpeg into rawvideo in the matching pixel
//!    format and compares the planes byte for byte (TIFF is lossless).
//!
//! The test is skipped when ffmpeg is not installed (and the CMYK part also
//! needs ImageMagick).

use std::path::{Path, PathBuf};
use std::process::Command;

use oxmpeg_codec_tiff::decode_tiff;
use oxmpeg_core::frame::{Frame, FrameData, VideoFrameData};
use oxmpeg_core::pixel_format::PixelFormat;

const WIDTH: u32 = 63;
const HEIGHT: u32 = 45;

fn tmp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("oxmpeg-tiff-parity").join(name);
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

fn magick_available() -> bool {
    Command::new("magick")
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
        PixelFormat::Rgbx => "rgb0",
        PixelFormat::Rgb48le => "rgb48le",
        PixelFormat::Rgb48be => "rgb48be",
        PixelFormat::Rgba64le => "rgba64le",
        PixelFormat::Rgba64be => "rgba64be",
        PixelFormat::Yuv444p => "yuv444p",
        PixelFormat::Yuv422p => "yuv422p",
        PixelFormat::Yuv411p => "yuv411p",
        PixelFormat::Yuv440p => "yuv440p",
        PixelFormat::Yuv420p => "yuv420p",
        PixelFormat::Yuv410p => "yuv410p",
        other => panic!("no ffmpeg pixel format for {other:?}"),
    }
}

/// Per-plane (bytes per rawvideo row, rows) written by FFmpeg for `format`
/// at `width` x `height`; rawvideo packs the planes back to back.
fn ffmpeg_plane_layout(format: PixelFormat, width: u32, height: u32) -> Vec<(usize, usize)> {
    let w = width as usize;
    let h = height as usize;
    match format {
        PixelFormat::Yuv444p => vec![(w, h), (w, h), (w, h)],
        PixelFormat::Yuv422p => vec![(w, h), (w.div_ceil(2), h), (w.div_ceil(2), h)],
        PixelFormat::Yuv411p => vec![(w, h), (w.div_ceil(4), h), (w.div_ceil(4), h)],
        PixelFormat::Yuv440p => vec![(w, h), (w, h.div_ceil(2)), (w, h.div_ceil(2))],
        PixelFormat::Yuv420p => vec![
            (w, h),
            (w.div_ceil(2), h.div_ceil(2)),
            (w.div_ceil(2), h.div_ceil(2)),
        ],
        PixelFormat::Yuv410p => vec![
            (w, h),
            (w.div_ceil(4), h.div_ceil(4)),
            (w.div_ceil(4), h.div_ceil(4)),
        ],
        _ => vec![(ffmpeg_row_bytes(format, width), h)],
    }
}

/// Bytes per rawvideo row written by FFmpeg for a packed `format`.
fn ffmpeg_row_bytes(format: PixelFormat, width: u32) -> usize {
    let w = width as usize;
    match format {
        PixelFormat::MonoBlack => w.div_ceil(8),
        PixelFormat::Pal8 | PixelFormat::Gray8 => w,
        PixelFormat::Ya8 | PixelFormat::Gray16le | PixelFormat::Gray16be => w * 2,
        PixelFormat::Ya16le | PixelFormat::Ya16be => w * 4,
        PixelFormat::Rgb24 => w * 3,
        PixelFormat::Rgba | PixelFormat::Rgbx => w * 4,
        PixelFormat::Rgb48le | PixelFormat::Rgb48be => w * 6,
        PixelFormat::Rgba64le | PixelFormat::Rgba64be => w * 8,
        other => panic!("no row size for {other:?}"),
    }
}

fn check_frames_equal(our: &VideoFrameData, theirs: &[u8], case: &str) {
    let layout = ffmpeg_plane_layout(our.format, our.width, our.height);
    // rawvideo for PAL8 appends the 256-entry palette after the index plane.
    let palette_len = if our.format == PixelFormat::Pal8 {
        256 * 4
    } else {
        0
    };
    let expected_len: usize =
        layout.iter().map(|(row, rows)| row * rows).sum::<usize>() + palette_len;
    assert_eq!(theirs.len(), expected_len, "{case}: ffmpeg rawvideo size");
    assert_eq!(
        our.planes.len(),
        layout.len() + usize::from(palette_len != 0),
        "{case}: plane count"
    );
    let mut off = 0;
    for (i, (row_bytes, rows)) in layout.iter().enumerate() {
        let plane = &our.planes[i];
        let data = &plane.buffer.data()[plane.offset..];
        for y in 0..*rows {
            let ours = &data[y * plane.linesize..][..*row_bytes];
            let ff = &theirs[off + y * row_bytes..][..*row_bytes];
            assert_eq!(
                ours, ff,
                "{case}: plane {i} row {y} differs (format {:?})",
                our.format
            );
        }
        off += row_bytes * rows;
    }
    if palette_len != 0 {
        let pal_plane = &our.planes[1];
        let ours = &pal_plane.buffer.data()[pal_plane.offset..][..palette_len];
        let ff = &theirs[off..];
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

/// One source layout: FFmpeg format used to render the source, and the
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

/// YCbCr layouts: the source is already YUV, so encode the TIFF straight
/// from lavfi instead of going through a PNG.
fn yuv_cases() -> Vec<Case> {
    vec![
        Case {
            name: "yuv444p",
            src_fmt: "yuv444p",
            expected: PixelFormat::Yuv444p,
        },
        Case {
            name: "yuv422p",
            src_fmt: "yuv422p",
            expected: PixelFormat::Yuv422p,
        },
        Case {
            name: "yuv411p",
            src_fmt: "yuv411p",
            expected: PixelFormat::Yuv411p,
        },
        Case {
            name: "yuv440p",
            src_fmt: "yuv440p",
            expected: PixelFormat::Yuv440p,
        },
        Case {
            name: "yuv420p",
            src_fmt: "yuv420p",
            expected: PixelFormat::Yuv420p,
        },
        Case {
            name: "yuv410p",
            src_fmt: "yuv410p",
            expected: PixelFormat::Yuv410p,
        },
    ]
}

fn check_one(tiff: &Path, raw: &Path, case: &Case, label: &str, checked: &mut usize) {
    let data = std::fs::read(tiff).unwrap();
    let frame = decode_tiff(&data)
        .unwrap_or_else(|e| panic!("{}: decode failed ({label}): {e}", case.name));
    let v = video(&frame);
    assert_eq!(
        v.format, case.expected,
        "{}: unexpected output format",
        case.name
    );
    let theirs = ffmpeg_decode_raw(tiff, v.format, raw);
    check_frames_equal(v, &theirs, &format!("{} ({label})", case.name));
    *checked += 1;
}

#[test]
fn decodes_ffmpeg_tiffs_bit_exactly() {
    if !ffmpeg_available() {
        eprintln!("ffmpeg not installed, skipping TIFF parity test");
        return;
    }
    let dir = tmp_dir("packed");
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
            check_one(&tiff, &raw, &case, compr, &mut checked);
        }
    }
    for case in yuv_cases() {
        let source = format!(
            "testsrc2=size={WIDTH}x{HEIGHT}:rate=1,format={}",
            case.src_fmt
        );
        for compr in compressions {
            let ok = run_ffmpeg(&[
                "-f",
                "lavfi",
                "-i",
                &source,
                "-frames:v",
                "1",
                "-compression_algo",
                compr,
                tiff.to_str().unwrap(),
            ]);
            assert!(
                ok,
                "{}: ffmpeg failed to encode YCbCr TIFF ({compr})",
                case.name
            );
            check_one(&tiff, &raw, &case, compr, &mut checked);
        }
    }
    assert!(checked >= 4, "expected to check several combinations");
}

/// Separated (CMYK) photometric: FFmpeg's TIFF encoder cannot write it, so
/// ImageMagick produces the file and FFmpeg only decodes the reference.
#[test]
fn decodes_ffmpeg_cmyk_tiffs_bit_exactly() {
    if !ffmpeg_available() || !magick_available() {
        eprintln!("ffmpeg or ImageMagick not installed, skipping CMYK parity test");
        return;
    }
    let dir = tmp_dir("cmyk");
    let src = dir.join("src.png");
    let tiff = dir.join("cmyk.tiff");
    let raw = dir.join("cmyk.raw");
    let ok = run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        &format!("testsrc2=size={WIDTH}x{HEIGHT}:rate=1,format=rgb24"),
        "-frames:v",
        "1",
        src.to_str().unwrap(),
    ]);
    assert!(ok, "failed to render the source PNG");

    let cases = [
        ("cmyk8", vec!["-colorspace", "CMYK"], PixelFormat::Rgbx),
        (
            "cmyk16be",
            vec!["-colorspace", "CMYK", "-depth", "16", "-endian", "MSB"],
            PixelFormat::Rgba64be,
        ),
    ];
    let mut checked = 0;
    for (name, args, expected) in cases {
        let mut cmd = Command::new("magick");
        cmd.arg(src.to_str().unwrap())
            .args(&args)
            .arg(tiff.to_str().unwrap());
        let out = cmd.output().expect("run magick");
        assert!(
            out.status.success(),
            "{name}: magick failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let data = std::fs::read(&tiff).unwrap();
        let frame = decode_tiff(&data).unwrap_or_else(|e| panic!("{name}: decode failed: {e}"));
        let v = video(&frame);
        assert_eq!(v.format, expected, "{name}: unexpected output format");
        let theirs = ffmpeg_decode_raw(&tiff, v.format, &raw);
        check_frames_equal(v, &theirs, name);
        checked += 1;
    }
    assert_eq!(checked, 2);
}

fn tiffcp_available() -> bool {
    Command::new("tiffcp")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// CCITT fax compressions: FFmpeg's TIFF encoder cannot write them, so
/// libtiff's `tiffcp` recompresses a monochrome TIFF and FFmpeg decodes the
/// reference.
#[test]
fn decodes_ffmpeg_fax_tiffs_bit_exactly() {
    if !ffmpeg_available() || !tiffcp_available() {
        eprintln!("ffmpeg or libtiff not installed, skipping fax parity test");
        return;
    }
    let dir = tmp_dir("fax");
    let mono = dir.join("mono.tif");
    let fax = dir.join("fax.tif");
    let raw = dir.join("fax.raw");
    let ok = run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        &format!("testsrc2=size={WIDTH}x{HEIGHT}:rate=1,format=monow"),
        "-frames:v",
        "1",
        mono.to_str().unwrap(),
    ]);
    assert!(ok, "failed to render the monochrome TIFF");
    let mut checked = 0;
    let variants: [(&str, &[&str]); 4] = [
        ("g3-1d", &["-c", "g3"]),
        ("g3-2d", &["-c", "g3:2d"]),
        ("g4", &["-c", "g4"]),
        ("g4-lsb2msb", &["-c", "g4", "-f", "lsb2msb"]),
    ];
    for (label, args) in variants {
        let out = Command::new("tiffcp")
            .args(args)
            .arg(&mono)
            .arg(&fax)
            .output()
            .expect("run tiffcp");
        assert!(
            out.status.success(),
            "{label}: tiffcp failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let data = std::fs::read(&fax).unwrap();
        let frame = decode_tiff(&data).unwrap_or_else(|e| panic!("{label}: decode failed: {e}"));
        let v = video(&frame);
        assert_eq!(v.format, PixelFormat::MonoBlack, "{label}: format");
        let theirs = ffmpeg_decode_raw(&fax, v.format, &raw);
        check_frames_equal(v, &theirs, label);
        checked += 1;
    }
    assert_eq!(checked, 4);
}
