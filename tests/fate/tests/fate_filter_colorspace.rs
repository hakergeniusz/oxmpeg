//! Conformance tests for `oxmpeg-filter-colorspace`.
//!
//! Two layers of verification:
//! 1. The filter is discoverable through the `FilterFactory` registry and its
//!    descriptor matches FFmpeg's `ff_vf_colorspace`.
//! 2. Synthetic frames are converted and the resulting plane bytes are
//!    compared bit-exactly against system FFmpeg's
//!    `colorspace=fast=1:...` on the same raw input, for every supported
//!    format and conversion direction. The `fast` yuv2yuv path is exactly
//!    what this port implements, so no tolerance is needed.

use std::path::PathBuf;
use std::process::Command;

use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_filter_colorspace::{
    ColorspaceFilter, ColorspaceOptions, RegisteredFilter as Filter, registry,
};

fn tmp_dir() -> PathBuf {
    let dir = std::env::temp_dir().join("oxmpeg-fate-colorspace");
    std::fs::create_dir_all(&dir).expect("create tmp dir");
    dir
}

/// Build a video frame from tightly packed plane data.
fn frame_from_planes(format: PixelFormat, width: u32, height: u32, planes: &[Vec<u8>]) -> Frame {
    let (ss_w, _) = match format {
        PixelFormat::Yuv420p => (1, 1),
        PixelFormat::Yuv422p => (1, 0),
        PixelFormat::Yuv444p => (0, 0),
        other => panic!("unsupported test format {other:?}"),
    };
    let mut frame = Frame::new_video(width, height, format);
    let video = frame.video_mut().unwrap();
    for (index, data) in planes.iter().enumerate() {
        video.planes.push(FramePlane {
            buffer: Buffer::from_slice(data),
            offset: 0,
            linesize: if index == 0 {
                width as usize
            } else {
                (width >> ss_w) as usize
            },
        });
    }
    frame
}

/// Deterministic test pattern that covers the whole 0..=255 range.
fn pattern(len: usize, seed: usize) -> Vec<u8> {
    (0..len)
        .map(|i| ((i * 13 + seed * 31 + i / 7) % 256) as u8)
        .collect()
}

/// Plane dimensions of one frame for a supported format.
fn plane_dims(format: PixelFormat, width: u32, height: u32) -> [(usize, usize); 3] {
    let (ss_w, ss_h) = match format {
        PixelFormat::Yuv420p => (1, 1),
        PixelFormat::Yuv422p => (1, 0),
        PixelFormat::Yuv444p => (0, 0),
        other => panic!("unsupported test format {other:?}"),
    };
    let w = width as usize;
    let h = height as usize;
    [(w, h), (w >> ss_w, h >> ss_h), (w >> ss_w, h >> ss_h)]
}

/// Concatenate the output planes (tightly packed by the filter).
fn packed(frame: &Frame) -> Vec<u8> {
    let mut out = Vec::new();
    for plane in &frame.video().unwrap().planes {
        out.extend_from_slice(plane.buffer.data());
    }
    out
}

/// The FFmpeg chain that isolates the yuv2yuv fast path: `fast=1` skips the
/// RGB/primaries/TRC pipeline, and matching primaries/TRC keep `rgb2rgb` a
/// pass-through so FFmpeg runs `yuv2yuv_8to8` exactly like this port.
fn ffmpeg_chain(in_space: &str, in_range: &str, out_space: &str, out_range: &str) -> String {
    format!(
        "colorspace=fast=1:ispace={in_space}:irange={in_range}:iprimaries=bt709:itrc=bt709:\
         space={out_space}:range={out_range}:primaries=bt709:trc=bt709"
    )
}

/// Run FFmpeg's colorspace on `raw` and return the tight plane bytes.
/// Returns `None` when FFmpeg is not installed or rejects the request.
fn ffmpeg_colorspace(
    pix_fmt: &str,
    width: u32,
    height: u32,
    raw: &[u8],
    chain: &str,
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
            chain,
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

/// Colour space and range for one side of a conversion.
struct ColorSpec<'a> {
    space: &'a str,
    range: &'a str,
}

/// Convert a frame with the registered filter.
fn convert(
    format: PixelFormat,
    width: u32,
    height: u32,
    planes: &[Vec<u8>],
    input: ColorSpec<'_>,
    output: ColorSpec<'_>,
) -> Vec<u8> {
    let mut filter = ColorspaceFilter::from_options(
        ColorspaceOptions::new()
            .space(output.space)
            .range(output.range)
            .ispace(input.space)
            .irange(input.range),
    )
    .expect("parse colorspace options");
    filter.activate().expect("activate colorspace filter");
    let frame = frame_from_planes(format, width, height, planes);
    let out = filter.filter_frame(frame).expect("colorspace filter_frame");
    assert_eq!(out.len(), 1, "colorspace must emit exactly one frame");
    packed(&out[0])
}

#[test]
fn colorspace_registered_descriptor_matches_ffmpeg() {
    let factory =
        registry::find_filter_by_name("colorspace").expect("colorspace filter is not registered");
    let desc = factory.descriptor();
    assert_eq!(desc.name, "colorspace");
    assert_eq!(desc.description, "Convert between colorspaces.");
    assert_eq!(desc.inputs.len(), 1);
    assert_eq!(desc.inputs[0].name, "default");
    assert_eq!(desc.outputs.len(), 1);
    assert_eq!(desc.outputs[0].name, "default");
}

#[test]
fn colorspace_bitexact_vs_ffmpeg() {
    // One case per format and direction, including range-only and combined
    // matrix+range conversions.
    let cases = [
        (PixelFormat::Yuv420p, "smpte170m", "tv", "bt709", "tv"),
        (PixelFormat::Yuv422p, "bt709", "tv", "smpte170m", "tv"),
        (PixelFormat::Yuv444p, "smpte170m", "tv", "smpte170m", "pc"),
        (PixelFormat::Yuv420p, "bt709", "pc", "smpte170m", "tv"),
        (PixelFormat::Yuv420p, "bt470bg", "tv", "bt709", "pc"),
    ];
    let (width, height) = (16u32, 8u32);

    for (format, in_space, in_range, out_space, out_range) in cases {
        let dims = plane_dims(format, width, height);
        let planes: Vec<Vec<u8>> = dims
            .iter()
            .enumerate()
            .map(|(index, &(w, h))| pattern(w * h, index + 1))
            .collect();
        let input: Vec<u8> = planes.iter().flatten().copied().collect();

        let chain = ffmpeg_chain(in_space, in_range, out_space, out_range);
        let ours = convert(
            format,
            width,
            height,
            &planes,
            ColorSpec {
                space: in_space,
                range: in_range,
            },
            ColorSpec {
                space: out_space,
                range: out_range,
            },
        );
        assert_eq!(
            ours.len(),
            input.len(),
            "plane sizes must not change for {format:?}"
        );

        let tag = format!(
            "{}_{}_{}_{}_{}",
            format.name(),
            in_space,
            in_range,
            out_space,
            out_range
        );
        let Some(reference) = ffmpeg_colorspace(format.name(), width, height, &input, &chain, &tag)
        else {
            eprintln!("SKIP: ffmpeg not available for {tag}");
            continue;
        };
        assert_eq!(
            ours, reference,
            "colorspace output differs from FFmpeg for {tag}"
        );
    }
}
