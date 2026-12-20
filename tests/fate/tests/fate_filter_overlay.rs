//! Registration and FFmpeg-parity test for `oxmpeg-filter-overlay`.
//!
//! The blend is compared against FFmpeg's own `overlay` filter output:
//! three deterministic 16x16 yuv420p main frames overlaid with three 8x8
//! yuva420p frames at (5, 3). The expected per-frame Adler-32 checksums are
//! the framecrc output of
//!
//! ```text
//! ffmpeg -cpuflags 0 -f rawvideo -pix_fmt yuv420p -s 16x16 -r 25 -i main.yuv \
//!        -f rawvideo -pix_fmt yuva420p -s 8x8 -r 25 -i overlay.yuv \
//!        -filter_complex '[0:v][1:v]overlay=5:3' -pix_fmt yuv420p -f framecrc -
//! 0, 0, 0, 1, 384, 0x4777a2e9
//! 0, 1, 1, 1, 384, 0xad5db130
//! 0, 2, 2, 1, 384, 0x5595b3b9
//! ```
//!
//! `-cpuflags 0` selects FFmpeg's portable C path (`blend_plane_8_8bits`);
//! the x86 SIMD row functions agree with it on these frames.
//! (5, 3) is aligned to (4, 2) by `normalize_xy()` for 4:2:0, as in FFmpeg.
//!
//! where each main frame is `Y=(x*7+y*13+n*31)&255`, `U=(x*5+y*11+n*17)&255`,
//! `V=(x*3+y*9+n*23)&255` and each overlay frame is
//! `Y=(x*17+y*19+n*29)&255`, `U=128`, `V=64`, `A=(x*21+y*23+n*37)&255`.

use oxmpeg_core::Buffer;
use oxmpeg_core::PixelFormat;
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_filter_overlay::registry::{create_filter_with_options, filters, find_filter_by_name};
use oxmpeg_filter_overlay::{FilterFormat, FormatsConfig};

const MAIN_W: usize = 16;
const MAIN_H: usize = 16;
const OV_W: usize = 8;
const OV_H: usize = 8;
const FRAMES: usize = 3;
const X: i32 = 5;
const Y: i32 = 3;

/// FFmpeg's framecrc checksum: Adler-32 with s1 = s2 = 0 (not the standard
/// init of 1), matching `av_adler32_update(0, ...)`.
fn adler32(data: &[u8]) -> u32 {
    let (mut s1, mut s2) = (0u32, 0u32);
    for &byte in data {
        s1 = (s1 + byte as u32) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    (s2 << 16) | s1
}

fn plane(width: usize, height: usize, value: impl Fn(usize, usize) -> u8) -> FramePlane {
    let mut data = Vec::with_capacity(width * height);
    for row in 0..height {
        for col in 0..width {
            data.push(value(col, row));
        }
    }
    FramePlane {
        buffer: Buffer::from_slice(&data),
        offset: 0,
        linesize: width,
    }
}

fn main_frame(n: usize) -> Frame {
    let mut frame = Frame::new_video(MAIN_W as u32, MAIN_H as u32, PixelFormat::Yuv420p);
    let video = frame.video_mut().unwrap();
    video.planes = vec![
        plane(MAIN_W, MAIN_H, |x, y| {
            ((x * 7 + y * 13 + n * 31) & 255) as u8
        }),
        plane(MAIN_W / 2, MAIN_H / 2, |x, y| {
            ((x * 5 + y * 11 + n * 17) & 255) as u8
        }),
        plane(MAIN_W / 2, MAIN_H / 2, |x, y| {
            ((x * 3 + y * 9 + n * 23) & 255) as u8
        }),
    ];
    frame.pts = n as i64;
    frame
}

fn overlay_frame(n: usize) -> Frame {
    let mut frame = Frame::new_video(OV_W as u32, OV_H as u32, PixelFormat::Yuva420p);
    let video = frame.video_mut().unwrap();
    video.planes = vec![
        plane(OV_W, OV_H, |x, y| ((x * 17 + y * 19 + n * 29) & 255) as u8),
        plane(OV_W / 2, OV_H / 2, |_, _| 128),
        plane(OV_W / 2, OV_H / 2, |_, _| 64),
        plane(OV_W, OV_H, |x, y| ((x * 21 + y * 23 + n * 37) & 255) as u8),
    ];
    frame
}

/// Packed Y+U+V bytes of a yuv420p frame, like FFmpeg's rawvideo output.
fn packed_yuv(frame: &Frame) -> Vec<u8> {
    let video = frame.video().unwrap();
    let mut raw = Vec::new();
    for (index, plane) in video.planes.iter().take(3).enumerate() {
        let (width, height) = if index == 0 {
            (video.width as usize, video.height as usize)
        } else {
            (video.width as usize / 2, video.height as usize / 2)
        };
        for row in 0..height {
            let start = plane.offset + row * plane.linesize;
            raw.extend_from_slice(&plane.buffer.data()[start..start + width]);
        }
    }
    raw
}

#[test]
fn overlay_filter_is_registered_with_two_inputs() {
    let factory = find_filter_by_name("overlay").expect("overlay filter was not registered");
    let desc = factory.descriptor();
    assert_eq!(desc.name, "overlay");
    assert_eq!(
        desc.description,
        "Overlay a video source on top of the input."
    );
    assert_eq!(desc.inputs.len(), 2);
    assert_eq!(desc.inputs[0].name, "main");
    assert_eq!(desc.inputs[1].name, "overlay");
    assert_eq!(desc.inputs[0].media_type, MediaType::Video);
    assert_eq!(desc.outputs.len(), 1);
    assert!(filters().any(|f| f.descriptor().name == "overlay"));
}

#[test]
fn overlay_query_formats_has_main_and_overlay_lists() {
    let filter = find_filter_by_name("overlay").unwrap().create().unwrap();
    let mut cfg = FormatsConfig::from_descriptor(filter.descriptor());
    filter.query_formats(&mut cfg).unwrap();
    assert_eq!(cfg.inputs.len(), 2);
    assert!(
        cfg.inputs[0].accepts(FilterFormat::Pixel(PixelFormat::Yuv420p)),
        "main pad must accept yuv420p"
    );
    assert!(
        cfg.inputs[0].accepts(FilterFormat::Pixel(PixelFormat::Yuvj420p)),
        "main pad must accept yuvj420p"
    );
    assert!(
        cfg.inputs[1].accepts(FilterFormat::Pixel(PixelFormat::Yuva420p)),
        "overlay pad must accept yuva420p"
    );
    assert!(
        cfg.inputs[1].accepts(FilterFormat::Pixel(PixelFormat::Yuv420p)),
        "overlay pad accepts yuv420p with derived alpha"
    );
    assert!(!cfg.inputs[0].accepts(FilterFormat::Pixel(PixelFormat::Rgb24)));
}

#[test]
fn overlay_matches_ffmpeg_framecrc() {
    // Expected framecrc checksums of FFmpeg's overlay output, see the module docs.
    const EXPECTED: [u32; FRAMES] = [0x4777_a2e9, 0xad5d_b130, 0x5595_b3b9];

    let overlay_name = "overlay";
    let mut filter = create_filter_with_options(
        overlay_name,
        &[("x", &X.to_string()), ("y", &Y.to_string())],
    )
    .expect("failed to create overlay filter");
    filter.activate().unwrap();

    for (n, expected) in EXPECTED.iter().enumerate() {
        let mut inputs = vec![Some(main_frame(n)), Some(overlay_frame(n))];
        let out = filter.filter_frames(&mut inputs).unwrap();
        assert_eq!(out.len(), 1, "frame {n}: expected one output");
        let raw = packed_yuv(&out[0]);
        assert_eq!(raw.len(), 384, "frame {n}: framecrc frame size");
        assert_eq!(
            adler32(&raw),
            *expected,
            "frame {n}: checksum differs from FFmpeg's overlay output"
        );
    }
}

#[test]
fn overlay_keeps_pixels_outside_the_region() {
    let mut filter = create_filter_with_options("overlay", &[("x", "5"), ("y", "3")]).unwrap();
    filter.activate().unwrap();
    let main = main_frame(0);
    let main_video = main.video().unwrap().clone();
    let mut inputs = vec![Some(main), Some(overlay_frame(0))];
    let out = filter.filter_frames(&mut inputs).unwrap().remove(0);
    let out_video = out.video().unwrap();

    // normalize_xy() aligns (5, 3) down to the 4:2:0 chroma grid: (4, 2).
    let (x, y) = (X & !1, Y & !1);
    for row in 0..MAIN_H {
        for col in 0..MAIN_W {
            let inside = (y as usize..y as usize + OV_H).contains(&row)
                && (x as usize..x as usize + OV_W).contains(&col);
            if inside {
                continue;
            }
            assert_eq!(
                out_video.planes[0].buffer.data()[row * out_video.planes[0].linesize + col],
                main_video.planes[0].buffer.data()[row * main_video.planes[0].linesize + col],
                "luma at {row},{col} changed outside the overlay"
            );
        }
    }
}
