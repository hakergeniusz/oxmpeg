//! Conformance tests for the `eq` filter in `oxmpeg-filter-hue`.
//!
//! The golden bytes and the optional FFmpeg comparison are bit-exact, so an
//! FFmpeg framecrc over the same frames matches too.

use std::path::PathBuf;
use std::process::Command;

use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_filter_hue::{FilterFormat, FormatsConfig, RegisteredFilter as Filter, registry};

fn tmp_dir() -> PathBuf {
    let dir = std::env::temp_dir().join("oxmpeg-fate-eq");
    std::fs::create_dir_all(&dir).expect("create tmp dir");
    dir
}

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

fn raw_from_frame(frame: &Frame) -> Vec<u8> {
    let mut out = Vec::new();
    for plane in &frame.video().unwrap().planes {
        out.extend_from_slice(plane.buffer.data());
    }
    out
}

fn registered_filter(options: &[(&str, &str)]) -> Box<dyn Filter> {
    let factory = registry::find_filter_by_name("eq").expect("eq filter is not registered");
    let mut filter = factory
        .create_with_options(options)
        .expect("failed to create eq filter");
    filter.activate().expect("activate failed");
    filter
}

fn run(options: &[(&str, &str)], frame: Frame) -> Frame {
    let mut filter = registered_filter(options);
    let mut out = filter.filter_frame(frame).expect("eq filter_frame failed");
    assert_eq!(out.len(), 1, "eq must emit exactly one frame");
    out.remove(0)
}

fn ffmpeg_eq(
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

const Y: [u8; 8] = [10, 20, 30, 40, 50, 60, 70, 80];
const U: [u8; 2] = [100, 150];
const V: [u8; 2] = [200, 50];

fn small_frame() -> Frame {
    frame_from_raw(PixelFormat::Yuv420p, 4, 2, &[(&Y, 4), (&U, 2), (&V, 2)])
}

#[test]
fn eq_registered_descriptor_matches_ffmpeg() {
    let factory = registry::find_filter_by_name("eq").expect("eq filter is not registered");
    let desc = factory.descriptor();
    assert_eq!(desc.name, "eq");
    assert_eq!(
        desc.description,
        "Adjust brightness, contrast, gamma, and saturation."
    );
    assert_eq!(desc.inputs.len(), 1);
    assert_eq!(desc.inputs[0].name, "default");
    assert_eq!(desc.outputs.len(), 1);
    assert_eq!(desc.outputs[0].name, "default");
}

#[test]
fn eq_identity_is_bitexact() {
    let out = run(&[], small_frame());
    assert_eq!(
        raw_from_frame(&out),
        [Y.as_slice(), U.as_slice(), V.as_slice()].concat()
    );
}

#[test]
fn eq_known_transforms_golden() {
    // contrast=2:brightness=0.3 uses FFmpeg's integer process_c path for luma.
    let out = run(&[("contrast", "2"), ("brightness", "0.3")], small_frame());
    assert_eq!(
        raw_from_frame(&out),
        vec![0, 0, 8, 28, 48, 68, 88, 108, 0x64, 0x96, 0xc8, 0x32]
    );

    // gamma=2.2:saturation=1.5 uses the double LUT for all three planes.
    let out = run(&[("gamma", "2.2"), ("saturation", "1.5")], small_frame());
    assert_eq!(
        raw_from_frame(&out),
        vec![58, 80, 96, 110, 122, 132, 142, 151, 0x55, 0xa0, 0xeb, 0x0a]
    );

    // saturation=0 maps chroma through process_c with contrast 0 -> 127.
    let out = run(&[("saturation", "0")], small_frame());
    assert_eq!(
        raw_from_frame(&out),
        vec![10, 20, 30, 40, 50, 60, 70, 80, 127, 127, 127, 127]
    );
}

#[test]
fn eq_yuv420p_bitexact_vs_ffmpeg() {
    let input: Vec<u8> = (0..24u32).map(|i| ((i * 37 + 11) % 256) as u8).collect();
    for (tag, options, filter) in [
        (
            "c2b03",
            &[("contrast", "2"), ("brightness", "0.3")][..],
            "eq=contrast=2:brightness=0.3",
        ),
        (
            "g22s15",
            &[("gamma", "2.2"), ("saturation", "1.5")][..],
            "eq=gamma=2.2:saturation=1.5",
        ),
        ("s0", &[("saturation", "0")][..], "eq=saturation=0"),
        ("c05", &[("contrast", "0.5")][..], "eq=contrast=0.5"),
        (
            "rgb_gamma",
            &[
                ("gamma_r", "2"),
                ("gamma_g", "0.5"),
                ("gamma_b", "1.5"),
                ("gamma_weight", "0.8"),
            ][..],
            "eq=gamma_r=2:gamma_g=0.5:gamma_b=1.5:gamma_weight=0.8",
        ),
    ] {
        let frame = frame_from_raw(
            PixelFormat::Yuv420p,
            4,
            2,
            &[(&input[0..8], 4), (&input[8..10], 2), (&input[10..12], 2)],
        );
        let got = raw_from_frame(&run(options, frame));
        // Only the bytes of this one 4x2 frame: the full `input` is two frames.
        if let Some(reference) = ffmpeg_eq("yuv420p", 4, 2, &input[..12], filter, tag) {
            assert_eq!(got, reference, "eq {filter} differs from FFmpeg");
        }
    }
}

#[test]
fn eq_yuv422p_yuv444p_gray8_bitexact_vs_ffmpeg() {
    // 4x2 yuv422p.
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
    let got = raw_from_frame(&run(&[("contrast", "1.7"), ("saturation", "2")], frame));
    if let Some(reference) = ffmpeg_eq(
        "yuv422p",
        4,
        2,
        &input422,
        "eq=contrast=1.7:saturation=2",
        "422",
    ) {
        assert_eq!(got, reference, "eq yuv422p differs from FFmpeg");
    }

    // 4x2 yuv444p.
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
    let got = raw_from_frame(&run(&[("gamma", "0.6")], frame));
    if let Some(reference) = ffmpeg_eq("yuv444p", 4, 2, &input444, "eq=gamma=0.6", "444") {
        assert_eq!(got, reference, "eq yuv444p differs from FFmpeg");
    }

    // 8x1 gray8.
    let input_gray: Vec<u8> = (0..8u32).map(|i| (i * 31) as u8).collect();
    let frame = frame_from_raw(PixelFormat::Gray8, 8, 1, &[(&input_gray, 8)]);
    let got = raw_from_frame(&run(&[("contrast", "1.5"), ("brightness", "-0.2")], frame));
    if let Some(reference) = ffmpeg_eq(
        "gray",
        8,
        1,
        &input_gray,
        "eq=contrast=1.5:brightness=-0.2",
        "gray",
    ) {
        assert_eq!(got, reference, "eq gray8 differs from FFmpeg");
    }
}

#[test]
fn eq_query_formats_matches_ffmpeg_filter() {
    let filter = registered_filter(&[]);
    let mut cfg = FormatsConfig::from_descriptor(filter.descriptor());
    filter.query_formats(&mut cfg).unwrap();

    for accepted in [
        PixelFormat::Gray8,
        PixelFormat::Yuv420p,
        PixelFormat::Yuv422p,
        PixelFormat::Yuv444p,
    ] {
        assert!(cfg.inputs[0].accepts(FilterFormat::Pixel(accepted)));
        assert!(cfg.outputs[0].accepts(FilterFormat::Pixel(accepted)));
    }
    for rejected in [
        PixelFormat::Rgb24,
        PixelFormat::Yuv420p10le,
        PixelFormat::Nv12,
    ] {
        assert!(!cfg.outputs[0].accepts(FilterFormat::Pixel(rejected)));
    }
}

#[test]
fn eq_factory_rejects_unknown_options() {
    let factory = registry::find_filter_by_name("eq").unwrap();
    assert!(factory.create_with_options(&[]).is_ok());
    assert!(factory.create_with_options(&[("contrast", "2")]).is_ok());
    assert!(factory.create_with_options(&[("nope", "1")]).is_err());
    assert!(factory.create_with_options(&[("contrast", "x")]).is_err());
}
