//! Conformance tests for the `hue` filter in `oxmpeg-filter-hue`.
//!
//! Two layers of verification:
//! 1. The filter is discoverable through the `FilterFactory` registry and its
//!    descriptor matches FFmpeg's `ff_vf_hue`.
//! 2. Synthetic frames are processed and the resulting plane bytes are
//!    compared against hardcoded golden bytes and, when installed, against
//!    system FFmpeg's `-vf hue` on equivalent raw input. The comparison is
//!    bit-exact, so an FFmpeg framecrc over the same frames matches too.

use std::path::PathBuf;
use std::process::Command;

use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_filter_hue::{FilterFormat, FormatsConfig, RegisteredFilter as Filter, registry};

fn tmp_dir() -> PathBuf {
    let dir = std::env::temp_dir().join("oxmpeg-fate-hue");
    std::fs::create_dir_all(&dir).expect("create tmp dir");
    dir
}

/// Build a video frame from tightly packed plane data. Each tuple is
/// `(plane bytes, linesize)`.
fn frame_from_raw(
    format: PixelFormat,
    width: u32,
    height: u32,
    planes: &[(&[u8], usize)],
) -> Frame {
    let mut frame = Frame::new_video(width, height, format);
    let video = frame.video_mut().unwrap();
    for &(data, linesize) in planes {
        video.planes.push(FramePlane {
            buffer: Buffer::from_slice(data),
            offset: 0,
            linesize,
        });
    }
    frame
}

/// Concatenate the plane data of a frame in plane order (tightly packed in
/// these tests).
fn raw_from_frame(frame: &Frame) -> Vec<u8> {
    let mut out = Vec::new();
    for plane in &frame.video().unwrap().planes {
        out.extend_from_slice(plane.buffer.data());
    }
    out
}

fn registered_filter(options: &[(&str, &str)]) -> Box<dyn Filter> {
    let factory = registry::find_filter_by_name("hue").expect("hue filter is not registered");
    let mut filter = factory
        .create_with_options(options)
        .expect("failed to create hue filter");
    filter.activate().expect("activate failed");
    filter
}

fn run(options: &[(&str, &str)], frame: Frame) -> Frame {
    let mut filter = registered_filter(options);
    let mut out = filter.filter_frame(frame).expect("hue filter_frame failed");
    assert_eq!(out.len(), 1, "hue must emit exactly one frame");
    out.remove(0)
}

/// Run FFmpeg's hue on `raw` and return the tight plane bytes.
/// Returns `None` when FFmpeg is not installed or rejects the request.
fn ffmpeg_hue(
    pix_fmt: &str,
    width: u32,
    height: u32,
    raw: &[u8],
    filter: &str,
    tag: &str,
) -> Option<Vec<u8>> {
    let dir = tmp_dir();
    let input = dir.join(format!("{tag}_in.raw"));
    let output = dir.join(format!("{tag}_out.raw"));
    std::fs::write(&input, raw).ok()?;

    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            pix_fmt,
            "-s",
            &format!("{width}x{height}"),
            "-i",
            input.to_str().unwrap(),
            "-vf",
            filter,
            "-f",
            "rawvideo",
            "-pix_fmt",
            pix_fmt,
            output.to_str().unwrap(),
        ])
        .status()
        .ok()?;
    if !status.success() {
        return None;
    }
    std::fs::read(&output).ok()
}

/// 4x2 yuv420p input shared by the golden tests.
const Y: [u8; 8] = [10, 20, 30, 40, 50, 60, 70, 80];
const U: [u8; 2] = [100, 150];
const V: [u8; 2] = [200, 50];

fn small_frame() -> Frame {
    frame_from_raw(PixelFormat::Yuv420p, 4, 2, &[(&Y, 4), (&U, 2), (&V, 2)])
}

#[test]
fn hue_registered_descriptor_matches_ffmpeg() {
    let factory = registry::find_filter_by_name("hue").expect("hue filter is not registered");
    let desc = factory.descriptor();
    assert_eq!(desc.name, "hue");
    assert_eq!(
        desc.description,
        "Adjust the hue and saturation of the input video."
    );
    assert_eq!(desc.inputs.len(), 1);
    assert_eq!(desc.inputs[0].name, "default");
    assert_eq!(desc.outputs.len(), 1);
    assert_eq!(desc.outputs[0].name, "default");
}

#[test]
fn hue_identity_is_bitexact() {
    let out = run(&[], small_frame());
    assert_eq!(
        raw_from_frame(&out),
        [Y.as_slice(), U.as_slice(), V.as_slice()].concat()
    );
}

#[test]
fn hue_known_transforms_golden() {
    // FFmpeg h=90:s=1.5: chroma rotated by 90 degrees, scaled by 1.5.
    let out = run(&[("h", "90"), ("s", "1.5")], small_frame());
    assert_eq!(
        raw_from_frame(&out),
        vec![10, 20, 30, 40, 50, 60, 70, 80, 0x14, 0xf5, 0x56, 0xa1]
    );

    // FFmpeg h=45:s=2:b=0.5: rotation plus brightness.
    let out = run(&[("h", "45"), ("s", "2"), ("b", "0.5")], small_frame());
    assert_eq!(
        raw_from_frame(&out),
        vec![22, 32, 42, 52, 62, 72, 82, 92, 0x00, 0xff, 0xbe, 0x31]
    );

    // FFmpeg H=1.2:s=0.5: radians instead of degrees.
    let out = run(&[("H", "1.2"), ("s", "0.5")], small_frame());
    assert_eq!(
        raw_from_frame(&out),
        vec![10, 20, 30, 40, 50, 60, 70, 80, 0x59, 0xa8, 0x80, 0x7c]
    );
}

#[test]
fn hue_yuv420p_bitexact_vs_ffmpeg() {
    let input: Vec<u8> = (0..24u32).map(|i| ((i * 37 + 11) % 256) as u8).collect();
    for (tag, options, filter) in [
        ("h90s15", &[("h", "90"), ("s", "1.5")][..], "hue=h=90:s=1.5"),
        (
            "h45s2b05",
            &[("h", "45"), ("s", "2"), ("b", "0.5")][..],
            "hue=h=45:s=2:b=0.5",
        ),
        (
            "H12s05",
            &[("H", "1.2"), ("s", "0.5")][..],
            "hue=H=1.2:s=0.5",
        ),
        ("h180", &[("h", "180")][..], "hue=h=180"),
    ] {
        let frame = frame_from_raw(
            PixelFormat::Yuv420p,
            4,
            2,
            &[(&input[0..8], 4), (&input[8..10], 2), (&input[10..12], 2)],
        );
        let got = raw_from_frame(&run(options, frame));
        // Only the bytes of this one 4x2 frame: the full `input` is two frames.
        if let Some(reference) = ffmpeg_hue("yuv420p", 4, 2, &input[..12], filter, tag) {
            assert_eq!(got, reference, "hue {filter} differs from FFmpeg");
        }
    }
}

#[test]
fn hue_yuv422p_and_yuv444p_bitexact_vs_ffmpeg() {
    // 4x2 yuv422p: 8 Y bytes, 4 U, 4 V.
    let input422: Vec<u8> = (0..16u32).map(|i| ((i * 53 + 7) % 256) as u8).collect();
    let frame = frame_from_raw(
        PixelFormat::Yuv422p,
        4,
        2,
        &[
            (&input422[0..8], 4),
            (&input422[8..12], 2),
            (&input422[12..16], 2),
        ],
    );
    let got = raw_from_frame(&run(&[("h", "30"), ("s", "1.25")], frame));
    if let Some(reference) = ffmpeg_hue("yuv422p", 4, 2, &input422, "hue=h=30:s=1.25", "422") {
        assert_eq!(got, reference, "hue yuv422p differs from FFmpeg");
    }

    // 4x2 yuv444p: 8 bytes per plane.
    let input444: Vec<u8> = (0..24u32).map(|i| ((i * 29 + 3) % 256) as u8).collect();
    let frame = frame_from_raw(
        PixelFormat::Yuv444p,
        4,
        2,
        &[
            (&input444[0..8], 4),
            (&input444[8..16], 4),
            (&input444[16..24], 4),
        ],
    );
    let got = raw_from_frame(&run(&[("h", "300"), ("s", "0.75")], frame));
    if let Some(reference) = ffmpeg_hue("yuv444p", 4, 2, &input444, "hue=h=300:s=0.75", "444") {
        assert_eq!(got, reference, "hue yuv444p differs from FFmpeg");
    }
}

#[test]
fn hue_query_formats_matches_ffmpeg_filter() {
    let filter = registered_filter(&[]);
    let mut cfg = FormatsConfig::from_descriptor(filter.descriptor());
    filter.query_formats(&mut cfg).unwrap();

    for accepted in [
        PixelFormat::Yuv420p,
        PixelFormat::Yuv422p,
        PixelFormat::Yuv444p,
    ] {
        assert!(cfg.inputs[0].accepts(FilterFormat::Pixel(accepted)));
        assert!(cfg.outputs[0].accepts(FilterFormat::Pixel(accepted)));
    }
    for rejected in [
        PixelFormat::Rgb24,
        PixelFormat::Gray8,
        PixelFormat::Yuv420p10le,
    ] {
        assert!(!cfg.outputs[0].accepts(FilterFormat::Pixel(rejected)));
    }
}

#[test]
fn hue_factory_rejects_unknown_options() {
    let factory = registry::find_filter_by_name("hue").unwrap();
    assert!(factory.create_with_options(&[]).is_ok());
    assert!(factory.create_with_options(&[("h", "90")]).is_ok());
    assert!(factory.create_with_options(&[("nope", "1")]).is_err());
    assert!(
        factory
            .create_with_options(&[("h", "90"), ("H", "1")])
            .is_err()
    );
}
