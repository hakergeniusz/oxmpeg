//! Conformance / registration tests for `oxmpeg-filter-graph`.
//!
//! Verifies that the graph crate's built-in source, sink and identity filters
//! are visible through the shared `oxmpeg_filter` registry and that a graph
//! built entirely from registry factories transports frames end to end.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use oxmpeg_codec::registry;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::Frame;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_fate::fate_sample;
use oxmpeg_filter_graph::{
    Filter, FilterDescriptor, FilterFlags, FilterFormat, FilterFormats, FilterGeometry,
    FilterLinkConfig, FilterPadDescriptor, FilterPadDirection, FormatsConfig, Graph, filters,
    find_filter_by_name,
};
use oxmpeg_format::context::InputContext;

// Link the registrations used by the tests.
use oxmpeg_codec_h264 as _;
use oxmpeg_filter_crop as _;
use oxmpeg_filter_format as _;
use oxmpeg_filter_pad as _;
use oxmpeg_format_h264 as _;

const VIDEO_CFG: FilterLinkConfig = FilterLinkConfig {
    media_type: MediaType::Video,
    time_base: Rational::new(1, 25),
};

#[test]
fn graph_builtin_filters_registered() {
    for name in [
        "buffer",
        "abuffer",
        "buffersink",
        "abuffersink",
        "null",
        "anull",
        "scale",
        "aresample",
    ] {
        let factory = find_filter_by_name(name)
            .unwrap_or_else(|| panic!("'{name}' filter was not registered by oxmpeg-filter-graph"));
        assert_eq!(factory.descriptor().name, name);
    }
}

#[test]
fn graph_filters_iterator_contains_builtins() {
    let names: Vec<&str> = filters().map(|f| f.descriptor().name).collect();
    for expected in ["buffer", "buffersink", "null"] {
        assert!(
            names.contains(&expected),
            "filters() missing registered filter '{expected}'"
        );
    }
}

#[test]
fn graph_processes_frame_through_registry_filters() {
    let mut graph = Graph::new();
    let src = graph.add_node_by_name("src", "buffer").unwrap();
    let null = graph.add_node_by_name("null", "null").unwrap();
    let sink = graph.add_node_by_name("sink", "buffersink").unwrap();
    graph.link(src, 0, null, 0, VIDEO_CFG).unwrap();
    graph.link(null, 0, sink, 0, VIDEO_CFG).unwrap();

    let mut frame = Frame::new_video(16, 16, PixelFormat::Yuv420p);
    frame.pts = 123;
    let out = graph.process(frame).unwrap();

    assert_eq!(out.len(), 1);
    assert_eq!(out[0].pts, 123);
    let video = out[0].video().expect("expected a video frame");
    assert_eq!(video.width, 16);
    assert_eq!(video.height, 16);
    assert_eq!(video.format, PixelFormat::Yuv420p);
}

// ---------------------------------------------------------------------------
// Format negotiation and EOF flush driven by the graph
// ---------------------------------------------------------------------------

static TAIL_INPUTS: [FilterPadDescriptor; 1] = [FilterPadDescriptor {
    name: "in",
    media_type: MediaType::Video,
    direction: FilterPadDirection::Input,
}];
static NO_OUTPUTS: [FilterPadDescriptor; 0] = [];
static TAIL_DESCRIPTOR: FilterDescriptor = FilterDescriptor {
    name: "tail_sink",
    description: "Test sink with a delayed tail frame.",
    inputs: &TAIL_INPUTS,
    outputs: &NO_OUTPUTS,
    flags: FilterFlags::empty(),
};

/// Test-only sink that restricts its input format and emits one delayed
/// frame from `Filter::flush()` at end of stream.
struct TailSink {
    queries: Arc<AtomicUsize>,
    flushes: Arc<AtomicUsize>,
}

impl Filter for TailSink {
    fn descriptor(&self) -> &FilterDescriptor {
        &TAIL_DESCRIPTOR
    }

    fn activate(&mut self) -> Result<()> {
        Ok(())
    }

    fn query_formats(&self, cfg: &mut FormatsConfig) -> Result<()> {
        self.queries.fetch_add(1, Ordering::SeqCst);
        cfg.set_common_pixel_formats(&[PixelFormat::Yuv420p]);
        Ok(())
    }

    fn filter_frame(&mut self, frame: Frame) -> Result<Vec<Frame>> {
        Ok(vec![frame])
    }

    fn flush(&mut self) -> Result<Vec<Frame>> {
        let call = self.flushes.fetch_add(1, Ordering::SeqCst) + 1;
        if call > 1 {
            return Ok(Vec::new());
        }
        let mut frame = Frame::new_video(16, 16, PixelFormat::Yuv420p);
        frame.pts = 999;
        Ok(vec![frame])
    }
}

#[test]
fn graph_config_runs_query_formats_and_narrows_links() {
    let mut graph = Graph::new();
    let src = graph.add_node_by_name("src", "buffer").unwrap();
    let null = graph.add_node_by_name("null", "null").unwrap();
    let sink = graph.add_node_by_name("sink", "buffersink").unwrap();
    let first = graph.link(src, 0, null, 0, VIDEO_CFG).unwrap();
    graph.link(null, 0, sink, 0, VIDEO_CFG).unwrap();

    // node configs exist as soon as nodes are added; negotiations do not.
    assert!(graph.node_formats(null).is_some());
    assert!(graph.link_formats(first).is_none());

    graph.config().unwrap();
    assert!(graph.is_active());
    assert!(graph.node_formats(null).unwrap().inputs[0].formats.is_any());
    assert!(graph.link_formats(first).unwrap().is_any());
    assert!(graph.node_formats(999).is_none());
    assert!(graph.link_formats(999).is_none());
    assert!(
        graph
            .link_formats(first)
            .unwrap()
            .contains(FilterFormat::Pixel(PixelFormat::Yuv420p))
    );
}

#[test]
fn graph_config_negotiates_restricted_formats() {
    let mut graph = Graph::new();
    let src = graph.add_node_by_name("src", "buffer").unwrap();
    let queries = Arc::new(AtomicUsize::new(0));
    let flushes = Arc::new(AtomicUsize::new(0));
    let sink = graph
        .add_node(
            "sink",
            Box::new(TailSink {
                queries: queries.clone(),
                flushes: flushes.clone(),
            }),
        )
        .unwrap();
    let link = graph.link(src, 0, sink, 0, VIDEO_CFG).unwrap();

    graph.config().unwrap();
    assert_eq!(queries.load(Ordering::SeqCst), 1);
    assert_eq!(
        graph.link_formats(link),
        Some(&FilterFormats::from_pixels([PixelFormat::Yuv420p]))
    );

    let mut frame = Frame::new_video(16, 16, PixelFormat::Yuv420p);
    frame.pts = 42;
    graph.push(src, frame).unwrap();
    graph.close().unwrap();
    let pts: Vec<i64> = graph.drain().iter().map(|frame| frame.pts).collect();
    assert_eq!(pts, vec![42, 999], "close() must drain the filter tail");
    assert_eq!(flushes.load(Ordering::SeqCst), 1);
}

// ---------------------------------------------------------------------------
// End-to-end: decode a real file, auto-convert, compare with ffmpeg
// ---------------------------------------------------------------------------

/// Decode the first frame of a sample with the registered decoder.
fn decode_first_frame(path: &std::path::Path) -> Frame {
    let mut input = InputContext::open(path.to_str().unwrap()).expect("open sample");
    let params = input.streams[0].codec_params.clone();
    let factory = registry::find_decoder(params.codec_id).expect("decoder for sample");
    let mut decoder = factory.create(params).expect("create decoder");
    loop {
        match input.read_packet() {
            Ok(packet) => {
                decoder.send_packet(Some(&packet)).expect("send packet");
                match decoder.receive_frame() {
                    Ok(frame) => return frame,
                    Err(Error::Again) => {}
                    Err(e) => panic!("receive_frame: {e:?}"),
                }
            }
            Err(Error::Eof) => panic!("sample produced no frame"),
            Err(e) => panic!("read_packet: {e:?}"),
        }
    }
}

/// Run ffmpeg on the sample through the equivalent `format=rgb24` graph.
fn ffmpeg_rgb24(path: &std::path::Path) -> Option<Vec<u8>> {
    let output = std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args([
            "-frames:v",
            "1",
            "-vf",
            "format=rgb24",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        eprintln!("ffmpeg failed: {}", String::from_utf8_lossy(&output.stderr));
        return None;
    }
    Some(output.stdout)
}

/// Pack the visible pixels of a single-plane frame, dropping row padding.
fn visible_plane_bytes(frame: &Frame, row_len: usize) -> Vec<u8> {
    let video = frame.video().expect("video frame");
    assert_eq!(video.planes.len(), 1, "expected one packed plane");
    let plane = &video.planes[0];
    let data = plane.buffer.data();
    let mut out = Vec::with_capacity(row_len * video.height as usize);
    for row in 0..video.height as usize {
        let start = plane.offset + row * plane.linesize;
        out.extend_from_slice(&data[start..start + row_len]);
    }
    out
}

fn mean_abs_diff(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len(), "frame sizes differ");
    let sum: u64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| (*x as i32 - *y as i32).unsigned_abs() as u64)
        .sum();
    sum as f64 / a.len() as f64
}

#[test]
fn graph_auto_converts_decoded_frame_like_ffmpeg() {
    let Some(path) = fate_sample("h264-conformance/BA1_Sony_D.jsv") else {
        eprintln!("SKIP: h264-conformance/BA1_Sony_D.jsv not available");
        return;
    };
    let frame = decode_first_frame(&path);
    let (src_width, src_height, src_format) = {
        let video = frame.video().expect("decoded video frame");
        (video.width, video.height, video.format)
    };
    assert_eq!(src_format, PixelFormat::Yuv420p);

    // Same graph as `ffmpeg -vf format=rgb24`: the buffer source is
    // configured with the decoded frame's pixel format, the format filter
    // requests rgb24, and the graph must insert scale.
    let mut graph = Graph::new();
    let src = graph
        .add_node_with_options("src", "buffer", &[("pix_fmt", "yuv420p")])
        .unwrap();
    let fmt = graph
        .add_node_with_options("fmt", "format", &[("pix_fmts", "rgb24")])
        .unwrap();
    let sink = graph.add_node_by_name("sink", "buffersink").unwrap();
    graph.link(src, 0, fmt, 0, VIDEO_CFG).unwrap();
    graph.link(fmt, 0, sink, 0, VIDEO_CFG).unwrap();
    graph.config().unwrap();

    let scale = graph
        .nodes()
        .iter()
        .position(|node| node.filter_name == "scale")
        .expect("scale converter not inserted");
    assert_eq!(graph.nodes()[scale].instance_name, "auto_scale_0");

    let out = graph.process(frame).unwrap();
    assert_eq!(out.len(), 1);
    let rgb = out[0].video().expect("rgb video frame");
    assert_eq!(rgb.format, PixelFormat::Rgb24);
    assert_eq!((rgb.width, rgb.height), (src_width, src_height));
    let ours = visible_plane_bytes(&out[0], rgb.width as usize * 3);

    // Compare content with ffmpeg doing the same conversion. swscale and dcv
    // are not bit-exact, so compare the average error instead.
    let Some(reference) = ffmpeg_rgb24(&path) else {
        eprintln!("SKIP: ffmpeg not available for the content comparison");
        return;
    };
    let mae = mean_abs_diff(&ours, &reference);
    assert!(
        mae < 8.0,
        "mean absolute pixel difference vs ffmpeg is {mae} (expected < 8)"
    );
    eprintln!("auto scale yuv420p -> rgb24 mean abs diff vs ffmpeg: {mae:.3}");
}

/// Run ffmpeg on the sample through `chain`, returning raw yuv420p output.
fn ffmpeg_yuv420p(path: &std::path::Path, chain: &str) -> Option<Vec<u8>> {
    let output = std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args([
            "-frames:v",
            "1",
            "-vf",
            chain,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        eprintln!("ffmpeg failed: {}", String::from_utf8_lossy(&output.stderr));
        return None;
    }
    Some(output.stdout)
}

/// Pack the visible pixels of one frame plane, dropping row padding.
fn plane_bytes(frame: &Frame, plane: usize, row_len: usize, rows: usize) -> Vec<u8> {
    let video = frame.video().expect("video frame");
    let plane = &video.planes[plane];
    let data = plane.buffer.data();
    let mut out = Vec::with_capacity(row_len * rows);
    for row in 0..rows {
        let start = plane.offset + row * plane.linesize;
        out.extend_from_slice(&data[start..start + row_len]);
    }
    out
}

#[test]
fn graph_round_trips_format_through_the_encoder_constraint() {
    let Some(path) = fate_sample("h264-conformance/BA1_Sony_D.jsv") else {
        eprintln!("SKIP: h264-conformance/BA1_Sony_D.jsv not available");
        return;
    };
    let frame = decode_first_frame(&path);
    let (width, height) = {
        let video = frame.video().expect("decoded video frame");
        (video.width, video.height)
    };

    // The graph the CLI builds for `-vf format=rgb24` with an encoder that
    // only takes yuv420p: buffer(yuv420p) -> format(rgb24) ->
    // format(yuv420p, encoder) -> sink. Negotiation inserts two scales.
    let mut graph = Graph::new();
    let src = graph
        .add_node_with_options("src", "buffer", &[("pix_fmt", "yuv420p")])
        .unwrap();
    let fmt = graph
        .add_node_with_options("f0", "format", &[("pix_fmts", "rgb24")])
        .unwrap();
    let sink_fmt = graph
        .add_node_with_options("sink_fmt", "format", &[("pix_fmts", "yuv420p")])
        .unwrap();
    let sink = graph.add_node_by_name("sink", "buffersink").unwrap();
    graph.link(src, 0, fmt, 0, VIDEO_CFG).unwrap();
    graph.link(fmt, 0, sink_fmt, 0, VIDEO_CFG).unwrap();
    graph.link(sink_fmt, 0, sink, 0, VIDEO_CFG).unwrap();
    graph.config().unwrap();

    let scales = graph
        .nodes()
        .iter()
        .filter(|node| node.filter_name == "scale")
        .count();
    assert_eq!(scales, 2, "expected yuv420p -> rgb24 -> yuv420p scales");

    let out = graph.process(frame).unwrap();
    assert_eq!(out.len(), 1);
    let video = out[0].video().expect("video frame");
    assert_eq!(video.format, PixelFormat::Yuv420p);

    let Some(reference) = ffmpeg_yuv420p(&path, "format=rgb24,format=yuv420p") else {
        eprintln!("SKIP: ffmpeg not available for the content comparison");
        return;
    };
    let w = width as usize;
    let h = height as usize;
    let mut ours = plane_bytes(&out[0], 0, w, h);
    ours.extend(plane_bytes(&out[0], 1, w.div_ceil(2), h.div_ceil(2)));
    ours.extend(plane_bytes(&out[0], 2, w.div_ceil(2), h.div_ceil(2)));
    let mae = mean_abs_diff(&ours, &reference);
    eprintln!("round trip yuv420p -> rgb24 -> yuv420p mean abs diff vs ffmpeg: {mae:.3}");
    assert!(
        mae < 8.0,
        "mean absolute pixel difference vs ffmpeg is {mae} (expected < 8)"
    );
}

// ---------------------------------------------------------------------------
// End-to-end: geometry negotiation inserts a scaler
// ---------------------------------------------------------------------------

static GEOMETRY_SINK_INPUTS: [FilterPadDescriptor; 1] = [FilterPadDescriptor {
    name: "in",
    media_type: MediaType::Video,
    direction: FilterPadDirection::Input,
}];
static NO_OUTPUT_PADS: [FilterPadDescriptor; 0] = [];
static GEOMETRY_SINK_DESCRIPTOR: FilterDescriptor = FilterDescriptor {
    name: "geometry_sink",
    description: "Test sink that only accepts a fixed frame size.",
    inputs: &GEOMETRY_SINK_INPUTS,
    outputs: &NO_OUTPUT_PADS,
    flags: FilterFlags::empty(),
};

/// Test-only sink that requires an exact frame geometry, like an encoder or
/// hardware filter with fixed dimensions.
struct GeometrySink {
    geometry: FilterGeometry,
}

impl Filter for GeometrySink {
    fn descriptor(&self) -> &FilterDescriptor {
        &GEOMETRY_SINK_DESCRIPTOR
    }

    fn activate(&mut self) -> Result<()> {
        Ok(())
    }

    fn query_formats(&self, cfg: &mut FormatsConfig) -> Result<()> {
        cfg.set_common_geometry(self.geometry);
        Ok(())
    }

    fn filter_frame(&mut self, frame: Frame) -> Result<Vec<Frame>> {
        Ok(vec![frame])
    }
}

#[test]
fn graph_auto_scales_geometry_like_ffmpeg() {
    let Some(path) = fate_sample("h264-conformance/BA1_Sony_D.jsv") else {
        eprintln!("SKIP: h264-conformance/BA1_Sony_D.jsv not available");
        return;
    };
    let frame = decode_first_frame(&path);
    let (width, height) = {
        let video = frame.video().expect("decoded video frame");
        (video.width, video.height)
    };
    // Keep both dimensions even so yuv420p chroma stays exact.
    let dst_w = (width / 2) & !1;
    let dst_h = (height / 2) & !1;
    assert!(dst_w > 0 && dst_h > 0);

    // buffer(yuv420p, WxH) -> format(rgb24) -> format(yuv420p) -> sink(W/2xH/2):
    // the sink fixes the geometry and the graph must insert a scaler, on top
    // of the two format conversions of the rgb24 round trip.
    let mut graph = Graph::new();
    let src = graph
        .add_node_with_options(
            "src",
            "buffer",
            &[
                ("pix_fmt", "yuv420p"),
                ("video_size", &format!("{width}x{height}")),
            ],
        )
        .unwrap();
    let rgb = graph
        .add_node_with_options("rgb", "format", &[("pix_fmts", "rgb24")])
        .unwrap();
    let fmt = graph
        .add_node_with_options("fmt", "format", &[("pix_fmts", "yuv420p")])
        .unwrap();
    let sink = graph
        .add_node(
            "sink",
            Box::new(GeometrySink {
                geometry: FilterGeometry::new(dst_w, dst_h),
            }),
        )
        .unwrap();
    graph.link(src, 0, rgb, 0, VIDEO_CFG).unwrap();
    graph.link(rgb, 0, fmt, 0, VIDEO_CFG).unwrap();
    graph.link(fmt, 0, sink, 0, VIDEO_CFG).unwrap();
    graph.config().unwrap();

    // The scaler inserted for the geometry mismatch targets the sink size.
    assert!(
        graph.nodes().iter().enumerate().any(|(id, node)| {
            node.filter_name == "scale"
                && graph.node_formats(id).unwrap().outputs[0].geometry.width == Some(dst_w)
        }),
        "expected an auto scaler targeting {dst_w}x{dst_h}"
    );

    let out = graph.process(frame).unwrap();
    assert_eq!(out.len(), 1);
    let video = out[0].video().expect("scaled video frame");
    assert_eq!((video.width, video.height), (dst_w, dst_h));

    let Some(reference) = ffmpeg_yuv420p(
        &path,
        &format!("format=rgb24,format=yuv420p,scale={dst_w}:{dst_h}"),
    ) else {
        eprintln!("SKIP: ffmpeg not available for the content comparison");
        return;
    };
    let w = dst_w as usize;
    let h = dst_h as usize;
    let mut ours = plane_bytes(&out[0], 0, w, h);
    ours.extend(plane_bytes(&out[0], 1, w.div_ceil(2), h.div_ceil(2)));
    ours.extend(plane_bytes(&out[0], 2, w.div_ceil(2), h.div_ceil(2)));
    let mae = mean_abs_diff(&ours, &reference);
    eprintln!(
        "auto geometry scale {width}x{height} -> {dst_w}x{dst_h} mean abs diff vs ffmpeg: {mae:.3}"
    );
    assert!(
        mae < 8.0,
        "mean absolute pixel difference vs ffmpeg is {mae} (expected < 8)"
    );
}

/// Run a `-vf` chain built from a real filter (crop/pad) plus the encoder-sized
/// sink the CLI always adds, and compare the result with ffmpeg.
///
/// The CLI builds `buffer(decoded size) -> <chain> -> scale(format) ->
/// buffersink(encoder size)`: a chain filter that changes the size must
/// propagate its geometry so the graph inserts the scaler back to the encoder
/// size. The reference chain is the same filters followed by the same
/// `scale` back to the original size.
fn check_resize_chain_against_ffmpeg(chain: &str, reference_chain: &str) {
    let Some(path) = fate_sample("h264-conformance/BA1_Sony_D.jsv") else {
        eprintln!("SKIP: h264-conformance/BA1_Sony_D.jsv not available");
        return;
    };
    let frame = decode_first_frame(&path);
    let (width, height) = {
        let video = frame.video().expect("decoded video frame");
        (video.width, video.height)
    };
    let size = format!("{width}x{height}");

    // Same graph as the CLI: the sink stands for the encoder and fixes the
    // frame size, so a chain that resizes needs a scaler back to it.
    let mut graph = Graph::new();
    let src = graph
        .add_node_with_options(
            "src",
            "buffer",
            &[("pix_fmt", "yuv420p"), ("video_size", &size)],
        )
        .unwrap();
    let mut prev = src;
    for (n, spec) in chain.split(',').enumerate() {
        let (name, args) = spec.split_once('=').unwrap_or((spec, ""));
        let options: Vec<(&str, &str)> = args
            .split(':')
            .filter(|arg| !arg.is_empty())
            .map(|arg| arg.split_once('=').unwrap_or((arg, "")))
            .collect();
        let node = graph
            .add_node_with_options(format!("f{n}"), name, &options)
            .unwrap();
        graph.link(prev, 0, node, 0, VIDEO_CFG).unwrap();
        prev = node;
    }
    let fmt = graph
        .add_node_with_options("fmt", "scale", &[("format", "yuv420p")])
        .unwrap();
    graph.link(prev, 0, fmt, 0, VIDEO_CFG).unwrap();
    let sink = graph
        .add_node_with_options("sink", "buffersink", &[("video_size", &size)])
        .unwrap();
    graph.link(fmt, 0, sink, 0, VIDEO_CFG).unwrap();
    graph.config().unwrap();

    assert!(
        graph
            .nodes()
            .iter()
            .any(|node| node.instance_name.starts_with("auto_scale")),
        "the resized chain must negotiate a scaler back to the sink size"
    );

    let out = graph.process(frame).unwrap();
    assert_eq!(out.len(), 1);
    let video = out[0].video().expect("video frame");
    assert_eq!((video.width, video.height), (width, height));

    let Some(reference) = ffmpeg_yuv420p(&path, reference_chain) else {
        eprintln!("SKIP: ffmpeg not available for the content comparison");
        return;
    };
    let w = width as usize;
    let h = height as usize;
    let mut ours = plane_bytes(&out[0], 0, w, h);
    ours.extend(plane_bytes(&out[0], 1, w.div_ceil(2), h.div_ceil(2)));
    ours.extend(plane_bytes(&out[0], 2, w.div_ceil(2), h.div_ceil(2)));
    let mae = mean_abs_diff(&ours, &reference);
    eprintln!("{chain} mean abs diff vs ffmpeg: {mae:.3}");
    assert!(
        mae < 8.0,
        "mean absolute pixel difference vs ffmpeg is {mae} (expected < 8)"
    );
}

#[test]
fn graph_crop_chain_matches_ffmpeg() {
    let Some(path) = fate_sample("h264-conformance/BA1_Sony_D.jsv") else {
        eprintln!("SKIP: h264-conformance/BA1_Sony_D.jsv not available");
        return;
    };
    let frame = decode_first_frame(&path);
    let (width, height) = {
        let video = frame.video().expect("decoded video frame");
        (video.width, video.height)
    };
    // Even crop rectangle, like the CLI's `crop=W:H` on a 4:2:0 stream.
    let crop_w = (width / 2) & !1;
    let crop_h = (height / 2) & !1;
    check_resize_chain_against_ffmpeg(
        &format!("crop=w={crop_w}:h={crop_h}"),
        &format!("crop={crop_w}:{crop_h},format=yuv420p,scale={width}:{height}"),
    );
}

#[test]
fn graph_pad_chain_matches_ffmpeg() {
    let Some(path) = fate_sample("h264-conformance/BA1_Sony_D.jsv") else {
        eprintln!("SKIP: h264-conformance/BA1_Sony_D.jsv not available");
        return;
    };
    let frame = decode_first_frame(&path);
    let (width, height) = {
        let video = frame.video().expect("decoded video frame");
        (video.width, video.height)
    };
    let pad_w = width + 32;
    let pad_h = height + 16;
    check_resize_chain_against_ffmpeg(
        &format!("pad=w={pad_w}:h={pad_h}"),
        &format!("pad={pad_w}:{pad_h},format=yuv420p,scale={width}:{height}"),
    );
}
