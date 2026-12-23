//! Registration conformance test for `oxmpeg-filter-fade`.
//!
//! Verifies that the `fade` filter is submitted to the frozen filter registry
//! and that a factory-created instance implements the whole `Filter` contract
//! (descriptor, activate, filter_frame) on a synthetic video frame.

use oxmpeg_core::PixelFormat;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_filter_fade::registry::{create_filter_with_options, filters, find_filter_by_name};
use oxmpeg_filter_fade::{FilterFormat, FormatsConfig};

/// 4x4 4:2:0 frame whose luma is 100 and chroma is 200.
fn yuv420p_frame() -> Frame {
    let mut frame = Frame::new_video(4, 4, PixelFormat::Yuv420p);
    let video = frame.video_mut().unwrap();
    for (size, linesize, fill) in [(16, 4, 100u8), (4, 2, 200), (4, 2, 200)] {
        video.planes.push(FramePlane {
            buffer: Buffer::from_slice(&vec![fill; size]),
            offset: 0,
            linesize,
        });
    }
    frame
}

#[test]
fn fade_filter_is_registered() {
    let factory = find_filter_by_name("fade").expect("fade filter was not registered");
    let desc = factory.descriptor();
    assert_eq!(desc.name, "fade");
    assert_eq!(desc.description, "Fade in/out input video.");
    assert_eq!(desc.inputs.len(), 1);
    assert_eq!(desc.inputs[0].name, "default");
    assert_eq!(desc.inputs[0].media_type, MediaType::Video);
    assert_eq!(desc.outputs.len(), 1);
    assert_eq!(desc.outputs[0].media_type, MediaType::Video);

    assert!(filters().any(|f| f.descriptor().name == "fade"));
}

#[test]
fn registered_factory_produces_a_working_fade_filter() {
    let factory = find_filter_by_name("fade").expect("fade filter was not registered");
    let mut filter = factory.create().expect("failed to create fade filter");
    assert_eq!(filter.descriptor().name, "fade");

    filter.activate().expect("activate failed");

    // Defaults fade in over 25 frames from frame 0: the first frame becomes
    // black (16 / 128 for 4:2:0 studio-range luma).
    let out = filter
        .filter_frame(yuv420p_frame())
        .expect("filter_frame failed");
    assert_eq!(out.len(), 1);
    let video = out[0].video().expect("expected a video frame");
    assert_eq!(video.format, PixelFormat::Yuv420p);
    let luma = &video.planes[0];
    assert_eq!(
        luma.buffer.data()[luma.offset],
        16,
        "first faded frame should be black"
    );
    let chroma = &video.planes[1];
    assert_eq!(chroma.buffer.data()[chroma.offset], 128);
}

#[test]
fn fade_query_formats_mirrors_ffmpeg_pixel_list() {
    let filter = find_filter_by_name("fade").unwrap().create().unwrap();
    let mut cfg = FormatsConfig::from_descriptor(filter.descriptor());
    filter.query_formats(&mut cfg).unwrap();

    assert!(cfg.inputs[0].accepts(FilterFormat::Pixel(PixelFormat::Yuv420p)));
    assert!(cfg.inputs[0].accepts(FilterFormat::Pixel(PixelFormat::Yuv444p10le)));
    assert!(cfg.outputs[0].accepts(FilterFormat::Pixel(PixelFormat::Yuva420p)));
    // Not in FFmpeg's fade pixel list (or not representable here).
    for rejected in [
        PixelFormat::None,
        PixelFormat::Gray8,
        PixelFormat::MonoWhite,
        PixelFormat::Rgb24,
        PixelFormat::Yuv420p10be,
    ] {
        assert!(!cfg.outputs[0].accepts(FilterFormat::Pixel(rejected)));
    }
    assert_eq!(cfg.inputs[0].formats, cfg.outputs[0].formats);
}

#[test]
fn fade_factory_options_reach_the_filter() {
    let mut filter = create_filter_with_options(
        "fade",
        &[("type", "out"), ("start_frame", "0"), ("nb_frames", "2")],
    )
    .unwrap();
    filter.activate().unwrap();

    // Fade out starts at full intensity: frame 0 is untouched.
    let out = filter.filter_frame(yuv420p_frame()).unwrap().remove(0);
    let video = out.video().unwrap();
    let luma = &video.planes[0];
    assert_eq!(luma.buffer.data()[luma.offset], 100);

    // Unknown options and out-of-range values are rejected like av_opt_set().
    assert!(create_filter_with_options("fade", &[("bogus", "1")]).is_err());
    assert!(create_filter_with_options("fade", &[("nb_frames", "0")]).is_err());
}
