//! Unit tests for the functional graph, using a local dummy `Filter`
//! implementation (concurrent filter crates are not visible from this
//! worktree).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::error::Error;
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_filter::formats::{FilterFormat, FilterFormats, FilterGeometry, FormatsConfig};
use oxmpeg_filter::graph::FilterLinkConfig;

use crate::{Graph, filters, find_filter_by_name};

// ---------------------------------------------------------------------------
// Local dummy filter
// ---------------------------------------------------------------------------

#[derive(Default)]
struct DummyState {
    activated: AtomicBool,
    calls: AtomicUsize,
    query_formats_calls: AtomicUsize,
    flush_calls: AtomicUsize,
    tail_emitted: AtomicBool,
}

#[derive(Clone)]
struct DummyFilter {
    desc: &'static oxmpeg_filter::FilterDescriptor,
    tag: &'static str,
    state: Arc<DummyState>,
    multiply: usize,
    drop_frames: bool,
    formats: Option<FilterFormats>,
    geometry: Option<FilterGeometry>,
    tail: Option<i64>,
}

impl DummyFilter {
    fn new(desc: &'static oxmpeg_filter::FilterDescriptor, tag: &'static str) -> Self {
        Self {
            desc,
            tag,
            state: Arc::new(DummyState::default()),
            multiply: 1,
            drop_frames: false,
            formats: None,
            geometry: None,
            tail: None,
        }
    }

    fn with_multiply(mut self, n: usize) -> Self {
        self.multiply = n;
        self
    }

    fn dropping(mut self) -> Self {
        self.drop_frames = true;
        self
    }

    /// Restrict the formats advertised by `query_formats()`.
    fn with_formats(mut self, formats: &'static [PixelFormat]) -> Self {
        self.formats = Some(FilterFormats::from_pixels(formats.iter().copied()));
        self
    }

    /// Restrict the audio sample formats advertised by `query_formats()`.
    fn with_sample_formats(mut self, formats: &'static [SampleFormat]) -> Self {
        self.formats = Some(FilterFormats::from_samples(formats.iter().copied()));
        self
    }

    /// Require a frame geometry on every pad, like a sink that only takes a
    /// fixed size or a source that produces one.
    fn with_geometry(mut self, geometry: FilterGeometry) -> Self {
        self.geometry = Some(geometry);
        self
    }

    /// Emit one tail frame at EOS from `flush()`.
    fn with_tail(mut self, pts: i64) -> Self {
        self.tail = Some(pts);
        self
    }
}

impl oxmpeg_filter::Filter for DummyFilter {
    fn descriptor(&self) -> &oxmpeg_filter::FilterDescriptor {
        self.desc
    }

    fn activate(&mut self) -> oxmpeg_core::error::Result<()> {
        self.state.activated.store(true, Ordering::SeqCst);
        Ok(())
    }

    fn query_formats(&self, cfg: &mut FormatsConfig) -> oxmpeg_core::error::Result<()> {
        self.state
            .query_formats_calls
            .fetch_add(1, Ordering::SeqCst);
        if let Some(formats) = &self.formats {
            cfg.set_common_formats(formats.clone());
        }
        if let Some(geometry) = self.geometry {
            cfg.set_common_geometry(geometry);
        }
        Ok(())
    }

    fn filter_frame(&mut self, frame: Frame) -> oxmpeg_core::error::Result<Vec<Frame>> {
        self.state.calls.fetch_add(1, Ordering::SeqCst);
        if self.drop_frames {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        for _ in 0..self.multiply {
            let mut frame = frame.clone();
            let prev = frame.metadata.get("chain").unwrap_or("").to_owned();
            frame.metadata.set("chain", format!("{prev}{}", self.tag));
            out.push(frame);
        }
        Ok(out)
    }

    fn flush(&mut self) -> oxmpeg_core::error::Result<Vec<Frame>> {
        self.state.flush_calls.fetch_add(1, Ordering::SeqCst);
        let Some(pts) = self.tail else {
            return Ok(Vec::new());
        };
        if self.state.tail_emitted.swap(true, Ordering::SeqCst) {
            return Ok(Vec::new());
        }
        let mut frame = video_frame(pts);
        frame.metadata.set("chain", self.tag);
        Ok(vec![frame])
    }
}

use oxmpeg_filter::{FilterDescriptor, FilterFlags, FilterPadDescriptor, FilterPadDirection};

const fn pad(
    name: &'static str,
    media_type: MediaType,
    direction: FilterPadDirection,
) -> FilterPadDescriptor {
    FilterPadDescriptor {
        name,
        media_type,
        direction,
    }
}

static DUMMY_V1O1: FilterDescriptor = FilterDescriptor {
    name: "dummy",
    description: "One video input, one video output",
    inputs: &[pad("in", MediaType::Video, FilterPadDirection::Input)],
    outputs: &[pad("out", MediaType::Video, FilterPadDirection::Output)],
    flags: FilterFlags::empty(),
};
static DUMMY_V0O1: FilterDescriptor = FilterDescriptor {
    name: "dummy_source",
    description: "Video source",
    inputs: &[],
    outputs: &[pad("out", MediaType::Video, FilterPadDirection::Output)],
    flags: FilterFlags::empty(),
};
static DUMMY_V1O0: FilterDescriptor = FilterDescriptor {
    name: "dummy_sink",
    description: "Video sink",
    inputs: &[pad("in", MediaType::Video, FilterPadDirection::Input)],
    outputs: &[],
    flags: FilterFlags::empty(),
};
static DUMMY_V1O2: FilterDescriptor = FilterDescriptor {
    name: "dummy_fanout",
    description: "One video input, two video outputs",
    inputs: &[pad("in", MediaType::Video, FilterPadDirection::Input)],
    outputs: &[
        pad("out0", MediaType::Video, FilterPadDirection::Output),
        pad("out1", MediaType::Video, FilterPadDirection::Output),
    ],
    flags: FilterFlags::empty(),
};
static DUMMY_A0O1: FilterDescriptor = FilterDescriptor {
    name: "dummy_audio_source",
    description: "Audio source",
    inputs: &[],
    outputs: &[pad("out", MediaType::Audio, FilterPadDirection::Output)],
    flags: FilterFlags::empty(),
};
static DUMMY_A1O0: FilterDescriptor = FilterDescriptor {
    name: "dummy_audio_sink",
    description: "Audio sink",
    inputs: &[pad("in", MediaType::Audio, FilterPadDirection::Input)],
    outputs: &[],
    flags: FilterFlags::empty(),
};
const VIDEO_CFG: FilterLinkConfig = FilterLinkConfig {
    media_type: MediaType::Video,
    time_base: Rational::new(1, 25),
};
const AUDIO_CFG: FilterLinkConfig = FilterLinkConfig {
    media_type: MediaType::Audio,
    time_base: Rational::new(1, 48000),
};

fn video_frame(pts: i64) -> Frame {
    let mut frame = Frame::new_video(16, 16, PixelFormat::Yuv420p);
    frame.pts = pts;
    frame
}

fn audio_frame(pts: i64) -> Frame {
    let mut frame = Frame::new_audio(
        1024,
        SampleFormat::S16,
        48000,
        oxmpeg_core::channel_layout::ChannelLayout::mono(),
    );
    frame.pts = pts;
    frame
}

fn chain_config() -> Graph {
    let mut g = Graph::new();
    let src = g
        .add_node("src", Box::new(DummyFilter::new(&DUMMY_V0O1, "S")))
        .unwrap();
    let a = g
        .add_node("a", Box::new(DummyFilter::new(&DUMMY_V1O1, "A")))
        .unwrap();
    let b = g
        .add_node("b", Box::new(DummyFilter::new(&DUMMY_V1O1, "B")))
        .unwrap();
    let sink = g
        .add_node("sink", Box::new(DummyFilter::new(&DUMMY_V1O0, "K")))
        .unwrap();
    g.link(src, 0, a, 0, VIDEO_CFG).unwrap();
    g.link(a, 0, b, 0, VIDEO_CFG).unwrap();
    g.link(b, 0, sink, 0, VIDEO_CFG).unwrap();
    g
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

#[test]
fn builtin_filters_are_registered_by_name() {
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
            .unwrap_or_else(|| panic!("'{name}' filter was not registered"));
        assert_eq!(factory.descriptor().name, name);
    }
    assert!(find_filter_by_name("no_such_filter").is_none());
}

#[test]
fn filters_iterator_exposes_builtins() {
    let names: Vec<&str> = filters().map(|f| f.descriptor().name).collect();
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
        assert!(names.contains(&name), "'{name}' missing from filters()");
    }
    assert!(Graph::nb_registered_filters() >= names.len());
}

#[test]
fn factory_creates_filter_with_expected_pads() {
    let buffer = find_filter_by_name("buffer").unwrap();
    let d = buffer.descriptor();
    assert!(d.inputs.is_empty());
    assert_eq!(d.outputs.len(), 1);
    assert_eq!(d.outputs[0].media_type, MediaType::Video);

    let sink = find_filter_by_name("abuffersink").unwrap();
    let d = sink.descriptor();
    assert_eq!(d.inputs.len(), 1);
    assert_eq!(d.inputs[0].media_type, MediaType::Audio);
    assert!(d.outputs.is_empty());

    let instance = buffer.create().unwrap();
    assert_eq!(instance.descriptor().name, "buffer");
}

// ---------------------------------------------------------------------------
// Node registry and linking / validation
// ---------------------------------------------------------------------------

#[test]
fn add_node_by_name_uses_registry_and_rejects_duplicates() {
    let mut g = Graph::new();
    let id = g.add_node_by_name("in", "buffer").unwrap();
    assert_eq!(g.nb_nodes(), 1);
    assert_eq!(g.nodes()[id].filter_name, "buffer");
    assert_eq!(g.node_id_by_name("in"), Some(id));
    assert_eq!(g.node_id_by_name("missing"), None);

    let err = g.add_node_by_name("in", "buffer").unwrap_err();
    assert!(matches!(err, Error::Other(_)));

    let err = g.add_node_by_name("x", "does_not_exist").unwrap_err();
    assert!(matches!(err, Error::Other(_)));
}

#[test]
fn link_rejects_out_of_range_pads() {
    let mut g = Graph::new();
    let src = g.add_node_by_name("in", "buffer").unwrap();
    let sink = g.add_node_by_name("out", "buffersink").unwrap();
    assert!(matches!(
        g.link(src, 1, sink, 0, VIDEO_CFG),
        Err(Error::Other(_))
    ));
    assert!(matches!(
        g.link(src, 0, sink, 1, VIDEO_CFG),
        Err(Error::Other(_))
    ));
    assert!(matches!(
        g.link(99, 0, sink, 0, VIDEO_CFG),
        Err(Error::Other(_))
    ));
}

#[test]
fn link_rejects_media_type_mismatch() {
    let mut g = Graph::new();
    let src = g.add_node_by_name("in", "buffer").unwrap();
    let sink = g.add_node_by_name("out", "abuffersink").unwrap();
    let err = g.link(src, 0, sink, 0, VIDEO_CFG).unwrap_err();
    assert!(err.to_string().contains("media type mismatch"));

    let err = g
        .link(
            src,
            0,
            sink,
            0,
            FilterLinkConfig {
                media_type: MediaType::Audio,
                time_base: VIDEO_CFG.time_base,
            },
        )
        .unwrap_err();
    assert!(err.to_string().contains("media type mismatch"));
}

#[test]
fn link_rejects_reused_pads() {
    let mut g = Graph::new();
    let src = g.add_node_by_name("in", "null").unwrap();
    let a = g.add_node_by_name("a", "null").unwrap();
    let b = g.add_node_by_name("b", "null").unwrap();
    g.link(src, 0, a, 0, VIDEO_CFG).unwrap();
    assert!(g.link(src, 0, b, 0, VIDEO_CFG).is_err());
    assert!(g.link(src, 0, a, 0, VIDEO_CFG).is_err());
}

#[test]
fn link_rejects_cycles() {
    let mut g = Graph::new();
    let a = g.add_node_by_name("a", "null").unwrap();
    let b = g.add_node_by_name("b", "null").unwrap();
    g.link(a, 0, b, 0, VIDEO_CFG).unwrap();
    assert!(matches!(
        g.link(b, 0, a, 0, VIDEO_CFG),
        Err(Error::Other(_))
    ));
    let c = g.add_node_by_name("c", "null").unwrap();
    assert!(matches!(
        g.link(c, 0, c, 0, VIDEO_CFG),
        Err(Error::Other(_))
    ));
}

#[test]
fn link_by_names_works() {
    let mut g = Graph::new();
    g.add_node_by_name("in", "buffer").unwrap();
    g.add_node_by_name("out", "buffersink").unwrap();
    let id = g.link_by_names("in", 0, "out", 0, VIDEO_CFG).unwrap();
    assert_eq!(g.nb_links(), 1);
    assert_eq!(g.links()[id].src_node, 0);
    assert_eq!(g.links()[id].dst_node, 1);
}

#[test]
fn validate_detects_unconnected_pads() {
    let mut g = Graph::new();
    let a = g.add_node_by_name("a", "null").unwrap();
    assert!(g.validate().is_err());
    let b = g.add_node_by_name("b", "null").unwrap();
    g.link(a, 0, b, 0, VIDEO_CFG).unwrap();
    // a's input and b's output are still unconnected.
    let err = g.validate().unwrap_err();
    assert!(err.to_string().contains("not connected"));

    let src = g.add_node_by_name("src", "buffer").unwrap();
    g.link(src, 0, a, 0, VIDEO_CFG).unwrap();
    let sink = g.add_node_by_name("sink", "buffersink").unwrap();
    g.link(b, 0, sink, 0, VIDEO_CFG).unwrap();
    assert!(g.validate().is_ok());
    assert!(g.config().is_ok());
}

// ---------------------------------------------------------------------------
// Activation and processing
// ---------------------------------------------------------------------------

#[test]
fn config_activates_every_filter() {
    let mut g = Graph::new();
    let mut states = Vec::new();
    for (name, desc, tag) in [
        ("src", &DUMMY_V0O1, "S"),
        ("a", &DUMMY_V1O1, "A"),
        ("sink", &DUMMY_V1O0, "K"),
    ] {
        let filter = DummyFilter::new(desc, tag);
        states.push(filter.state.clone());
        g.add_node(name, Box::new(filter)).unwrap();
    }
    let src = g.node_id_by_name("src").unwrap();
    let a = g.node_id_by_name("a").unwrap();
    let sink = g.node_id_by_name("sink").unwrap();
    g.link(src, 0, a, 0, VIDEO_CFG).unwrap();
    g.link(a, 0, sink, 0, VIDEO_CFG).unwrap();

    assert!(!g.is_active());
    assert!(states.iter().all(|s| !s.activated.load(Ordering::SeqCst)));
    g.config().unwrap();
    assert!(g.is_active());
    assert!(states.iter().all(|s| s.activated.load(Ordering::SeqCst)));
}

#[test]
fn push_run_pull_passes_frames_through_registry_filters() {
    let mut g = Graph::new();
    let src = g.add_node_by_name("in", "buffer").unwrap();
    let nul = g.add_node_by_name("nul", "null").unwrap();
    let sink = g.add_node_by_name("out", "buffersink").unwrap();
    g.link(src, 0, nul, 0, VIDEO_CFG).unwrap();
    g.link(nul, 0, sink, 0, VIDEO_CFG).unwrap();

    g.push(src, video_frame(42)).unwrap();
    assert_eq!(g.output_len(), 0);
    // source -> null -> sink: three filter_frame calls.
    assert_eq!(g.run().unwrap(), 3);
    assert_eq!(g.output_len(), 1);
    assert_eq!(g.pull().unwrap().pts, 42);
    assert_eq!(g.pull().unwrap_err(), Error::Again);
}

#[test]
fn process_applies_dummy_filters_in_chain_order() {
    let mut g = chain_config();
    let frames = g.process(video_frame(7)).unwrap();
    assert_eq!(frames.len(), 1);
    assert_eq!(frames[0].pts, 7);
    assert_eq!(frames[0].metadata.get("chain"), Some("SABK"));
}

#[test]
fn fifo_order_is_preserved() {
    let mut g = chain_config();
    let src = g.node_id_by_name("src").unwrap();
    for pts in [10, 20, 30] {
        g.push(src, video_frame(pts)).unwrap();
    }
    g.run().unwrap();
    let pts: Vec<i64> = g.drain().iter().map(|f| f.pts).collect();
    assert_eq!(pts, vec![10, 20, 30]);
}

#[test]
fn dropping_filter_removes_frames() {
    let mut g = Graph::new();
    let src = g
        .add_node("src", Box::new(DummyFilter::new(&DUMMY_V0O1, "S")))
        .unwrap();
    let drop = g
        .add_node(
            "drop",
            Box::new(DummyFilter::new(&DUMMY_V1O1, "D").dropping()),
        )
        .unwrap();
    let sink = g
        .add_node("sink", Box::new(DummyFilter::new(&DUMMY_V1O0, "K")))
        .unwrap();
    g.link(src, 0, drop, 0, VIDEO_CFG).unwrap();
    g.link(drop, 0, sink, 0, VIDEO_CFG).unwrap();
    let frames = g.process(video_frame(1)).unwrap();
    assert!(frames.is_empty());
}

#[test]
fn duplicating_filter_produces_multiple_frames() {
    let mut g = Graph::new();
    let src = g
        .add_node("src", Box::new(DummyFilter::new(&DUMMY_V0O1, "S")))
        .unwrap();
    let dup = g
        .add_node(
            "dup",
            Box::new(DummyFilter::new(&DUMMY_V1O1, "D").with_multiply(3)),
        )
        .unwrap();
    let sink = g
        .add_node("sink", Box::new(DummyFilter::new(&DUMMY_V1O0, "K")))
        .unwrap();
    g.link(src, 0, dup, 0, VIDEO_CFG).unwrap();
    g.link(dup, 0, sink, 0, VIDEO_CFG).unwrap();
    let frames = g.process(video_frame(5)).unwrap();
    assert_eq!(frames.len(), 3);
    assert!(frames.iter().all(|f| f.pts == 5));
}

#[test]
fn fanout_routes_frames_to_multiple_sinks() {
    let mut g = Graph::new();
    let src = g
        .add_node("src", Box::new(DummyFilter::new(&DUMMY_V0O1, "S")))
        .unwrap();
    let fan = g
        .add_node(
            "fan",
            Box::new(DummyFilter::new(&DUMMY_V1O2, "F").with_multiply(2)),
        )
        .unwrap();
    let sink_a = g
        .add_node("a", Box::new(DummyFilter::new(&DUMMY_V1O0, "A")))
        .unwrap();
    let sink_b = g
        .add_node("b", Box::new(DummyFilter::new(&DUMMY_V1O0, "B")))
        .unwrap();
    g.link(src, 0, fan, 0, VIDEO_CFG).unwrap();
    g.link(fan, 0, sink_a, 0, VIDEO_CFG).unwrap();
    g.link(fan, 1, sink_b, 0, VIDEO_CFG).unwrap();
    g.push(src, video_frame(11)).unwrap();
    g.run().unwrap();
    let frames = g.drain();
    assert_eq!(frames.len(), 2);
    let chains: Vec<&str> = frames
        .iter()
        .map(|f| f.metadata.get("chain").unwrap_or(""))
        .collect();
    assert!(chains.contains(&"SFA"));
    assert!(chains.contains(&"SFB"));
}

#[test]
fn push_rejects_non_source_and_wrong_media_type() {
    let mut g = chain_config();
    let a = g.node_id_by_name("a").unwrap();
    assert!(g.push(a, video_frame(0)).is_err());

    let err = g
        .push(g.node_id_by_name("src").unwrap(), audio_frame(0))
        .unwrap_err();
    assert!(err.to_string().contains("media type mismatch"));
}

#[test]
fn audio_graph_processes_audio_frames() {
    let mut g = Graph::new();
    let src = g.add_node_by_name("in", "abuffer").unwrap();
    let nul = g.add_node_by_name("nul", "anull").unwrap();
    let sink = g.add_node_by_name("out", "abuffersink").unwrap();
    g.link(src, 0, nul, 0, AUDIO_CFG).unwrap();
    g.link(nul, 0, sink, 0, AUDIO_CFG).unwrap();
    let frames = g.process(audio_frame(99)).unwrap();
    assert_eq!(frames.len(), 1);
    assert!(frames[0].is_audio());
    assert_eq!(frames[0].pts, 99);
}

#[test]
fn close_turns_empty_pull_into_eof() {
    let mut g = chain_config();
    let src = g.node_id_by_name("src").unwrap();
    g.push(src, video_frame(1)).unwrap();
    g.close().unwrap();
    assert_eq!(g.pull().unwrap().pts, 1);
    assert_eq!(g.pull().unwrap_err(), Error::Eof);
    assert!(g.is_eof());
}

#[test]
fn process_requires_exactly_one_source() {
    let mut g = Graph::new();
    assert!(g.process(video_frame(0)).is_err());
    let a = g
        .add_node("a", Box::new(DummyFilter::new(&DUMMY_V0O1, "A")))
        .unwrap();
    let b = g
        .add_node("b", Box::new(DummyFilter::new(&DUMMY_V0O1, "B")))
        .unwrap();
    let sink = g
        .add_node("sink", Box::new(DummyFilter::new(&DUMMY_V1O0, "K")))
        .unwrap();
    g.link(a, 0, sink, 0, VIDEO_CFG).unwrap();
    let _ = b;
    assert!(g.process(video_frame(0)).is_err());
}

// ---------------------------------------------------------------------------
// Format negotiation and EOF flush
// ---------------------------------------------------------------------------

#[test]
fn config_drives_query_formats_on_every_node() {
    let mut g = Graph::new();
    let mut states = Vec::new();
    for (name, desc, tag) in [
        ("src", &DUMMY_V0O1, "S"),
        ("a", &DUMMY_V1O1, "A"),
        ("sink", &DUMMY_V1O0, "K"),
    ] {
        let filter = DummyFilter::new(desc, tag);
        states.push(filter.state.clone());
        g.add_node(name, Box::new(filter)).unwrap();
    }
    let src = g.node_id_by_name("src").unwrap();
    let a = g.node_id_by_name("a").unwrap();
    let sink = g.node_id_by_name("sink").unwrap();
    let first = g.link(src, 0, a, 0, VIDEO_CFG).unwrap();
    let second = g.link(a, 0, sink, 0, VIDEO_CFG).unwrap();

    assert!(
        states
            .iter()
            .all(|s| s.query_formats_calls.load(Ordering::SeqCst) == 0)
    );
    g.config().unwrap();
    assert!(
        states
            .iter()
            .all(|s| s.query_formats_calls.load(Ordering::SeqCst) == 1)
    );

    // Default query_formats() leaves every pad unrestricted; the intersection
    // of two unrestricted lists is still unrestricted.
    assert!(g.node_formats(a).unwrap().inputs[0].formats.is_any());
    assert!(g.link_formats(first).unwrap().is_any());
    assert!(g.link_formats(second).unwrap().is_any());
}

#[test]
fn config_narrows_link_formats_to_intersection() {
    let mut g = Graph::new();
    let src = g
        .add_node(
            "src",
            Box::new(
                DummyFilter::new(&DUMMY_V0O1, "S")
                    .with_formats(&[PixelFormat::Yuv420p, PixelFormat::Nv12]),
            ),
        )
        .unwrap();
    let mid = g
        .add_node(
            "mid",
            Box::new(DummyFilter::new(&DUMMY_V1O1, "M").with_formats(&[PixelFormat::Nv12])),
        )
        .unwrap();
    let sink = g
        .add_node("sink", Box::new(DummyFilter::new(&DUMMY_V1O0, "K")))
        .unwrap();
    let link = g.link(src, 0, mid, 0, VIDEO_CFG).unwrap();
    g.link(mid, 0, sink, 0, VIDEO_CFG).unwrap();

    g.config().unwrap();
    let nv12 = FilterFormats::from_pixels([PixelFormat::Nv12]);
    assert_eq!(g.link_formats(link), Some(&nv12));
    assert_eq!(g.node_formats(src).unwrap().outputs[0].formats, nv12);
    assert_eq!(g.node_formats(mid).unwrap().inputs[0].formats, nv12);
    // The unlinked input/output pads keep their own configured lists.
    assert_eq!(
        g.node_formats(src).unwrap().outputs[0].formats,
        FilterFormats::from_pixels([PixelFormat::Nv12])
    );
    assert_eq!(g.node_formats(sink).unwrap().inputs[0].formats, nv12);
    assert!(
        g.link_formats(link)
            .unwrap()
            .contains(FilterFormat::Pixel(PixelFormat::Nv12))
    );
    assert!(
        !g.link_formats(link)
            .unwrap()
            .contains(FilterFormat::Pixel(PixelFormat::Yuv420p))
    );
}

#[test]
fn config_fails_when_linked_pads_have_no_common_format() {
    let mut g = Graph::new();
    let src = g
        .add_node(
            "src",
            Box::new(DummyFilter::new(&DUMMY_V0O1, "S").with_formats(&[PixelFormat::Yuv420p])),
        )
        .unwrap();
    // Gray8 has no oxmpeg-scale/dcp mapping, so negotiation cannot fall back
    // to an auto-inserted converter.
    let sink = g
        .add_node(
            "sink",
            Box::new(DummyFilter::new(&DUMMY_V1O0, "K").with_formats(&[PixelFormat::Gray8])),
        )
        .unwrap();
    g.link(src, 0, sink, 0, VIDEO_CFG).unwrap();
    let err = g.config().unwrap_err();
    assert!(err.to_string().contains("impossible to convert"), "{err}");
    // The failed negotiation must not leave a half-inserted converter that
    // silently passes unconverted frames.
    assert_eq!(g.nb_nodes(), 2);
}

#[test]
fn close_flushes_filter_tails_to_the_graph_sink() {
    let mut g = Graph::new();
    let src = g
        .add_node("src", Box::new(DummyFilter::new(&DUMMY_V0O1, "S")))
        .unwrap();
    let sink_filter = DummyFilter::new(&DUMMY_V1O0, "K").with_tail(99);
    let sink_state = sink_filter.state.clone();
    let sink = g.add_node("sink", Box::new(sink_filter)).unwrap();
    g.link(src, 0, sink, 0, VIDEO_CFG).unwrap();
    g.config().unwrap();

    g.push(src, video_frame(1)).unwrap();
    g.close().unwrap();
    let frames = g.drain();
    assert_eq!(
        frames.iter().map(|f| f.pts).collect::<Vec<_>>(),
        vec![1, 99]
    );
    assert_eq!(sink_state.flush_calls.load(Ordering::SeqCst), 1);

    assert_eq!(g.flush().unwrap(), 0, "second flush emits no tail");
    assert_eq!(sink_state.flush_calls.load(Ordering::SeqCst), 2);
    assert!(g.drain().is_empty());
    let _ = sink;
}

// ---------------------------------------------------------------------------
// Automatic format conversion
// ---------------------------------------------------------------------------

fn yuv420p_frame(pts: i64) -> Frame {
    let mut frame = Frame::new_video(16, 16, PixelFormat::Yuv420p);
    frame.pts = pts;
    let y: Vec<u8> = (0..16 * 16).map(|i| (i * 3) as u8).collect();
    let u = vec![96u8; 8 * 8];
    let v = vec![160u8; 8 * 8];
    if let Some(video) = frame.video_mut() {
        video.planes = vec![
            FramePlane {
                buffer: Buffer::from_slice(&y),
                offset: 0,
                linesize: 16,
            },
            FramePlane {
                buffer: Buffer::from_slice(&u),
                offset: 0,
                linesize: 8,
            },
            FramePlane {
                buffer: Buffer::from_slice(&v),
                offset: 0,
                linesize: 8,
            },
        ];
    }
    frame
}

fn s16_stereo_frame(pts: i64, nb_samples: u32, sample_rate: u32) -> Frame {
    let mut frame = Frame::new_audio(
        nb_samples,
        SampleFormat::S16,
        sample_rate,
        ChannelLayout::stereo(),
    );
    frame.pts = pts;
    let mut data = Vec::with_capacity(nb_samples as usize * 4);
    for i in 0..nb_samples as i32 {
        for channel in 0..2i32 {
            let value = ((i * 7 + channel * 1000) % 20000 - 10000) as i16;
            data.extend_from_slice(&value.to_ne_bytes());
        }
    }
    if let Some(audio) = frame.audio_mut() {
        audio.planes.push(FramePlane {
            buffer: Buffer::from_slice(&data),
            offset: 0,
            linesize: data.len(),
        });
    }
    frame
}

#[test]
fn config_inserts_scale_for_incompatible_pixel_formats() {
    let mut g = Graph::new();
    let src = g
        .add_node(
            "src",
            Box::new(DummyFilter::new(&DUMMY_V0O1, "S").with_formats(&[PixelFormat::Yuv420p])),
        )
        .unwrap();
    let sink = g
        .add_node(
            "sink",
            Box::new(DummyFilter::new(&DUMMY_V1O0, "K").with_formats(&[PixelFormat::Rgb24])),
        )
        .unwrap();
    g.link(src, 0, sink, 0, VIDEO_CFG).unwrap();

    g.config().unwrap();
    assert_eq!(g.nb_nodes(), 3, "one scale converter must be inserted");
    let conv = g
        .nodes()
        .iter()
        .position(|node| node.filter_name == "scale")
        .expect("scale converter not inserted");
    assert_eq!(g.nodes()[conv].instance_name, "auto_scale_0");
    let in_link = g.nodes()[conv].input_links[0];
    let out_link = g.nodes()[conv].output_links[0];
    assert_eq!(
        g.link_formats(in_link),
        Some(&FilterFormats::from_pixels([PixelFormat::Yuv420p]))
    );
    assert_eq!(
        g.link_formats(out_link),
        Some(&FilterFormats::from_pixels([PixelFormat::Rgb24]))
    );

    let out = g.process(yuv420p_frame(7)).unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].pts, 7, "conversion must preserve frame metadata");
    let video = out[0].video().unwrap();
    assert_eq!(video.format, PixelFormat::Rgb24);
    assert_eq!((video.width, video.height), (16, 16));
    assert!(!video.planes.is_empty());
}

#[test]
fn config_inserts_aresample_for_incompatible_sample_formats() {
    let mut g = Graph::new();
    let src = g
        .add_node(
            "src",
            Box::new(DummyFilter::new(&DUMMY_A0O1, "S").with_sample_formats(&[SampleFormat::S16])),
        )
        .unwrap();
    let sink = g
        .add_node(
            "sink",
            Box::new(DummyFilter::new(&DUMMY_A1O0, "K").with_sample_formats(&[SampleFormat::Fltp])),
        )
        .unwrap();
    g.link(src, 0, sink, 0, AUDIO_CFG).unwrap();

    g.config().unwrap();
    let conv = g
        .nodes()
        .iter()
        .position(|node| node.filter_name == "aresample")
        .expect("aresample converter not inserted");
    assert_eq!(g.nodes()[conv].instance_name, "auto_aresample_0");

    let out = g.process(s16_stereo_frame(3, 1024, 48000)).unwrap();
    assert_eq!(out.len(), 1);
    let audio = out[0].audio().unwrap();
    assert_eq!(audio.format, SampleFormat::Fltp);
    assert_eq!(audio.nb_samples, 1024);
    assert_eq!(audio.sample_rate, 48000);
    assert_eq!(audio.planes.len(), 2, "Fltp is planar stereo");
    // First input frame: channel 0 sample 0 = -10000 -> -10000/32768.
    let first = f32::from_ne_bytes([
        audio.planes[0].buffer.data()[0],
        audio.planes[0].buffer.data()[1],
        audio.planes[0].buffer.data()[2],
        audio.planes[0].buffer.data()[3],
    ]);
    assert!((first - (-10000.0 / 32768.0)).abs() < 1e-6, "{first}");
}

#[test]
fn config_resamples_audio_to_the_link_time_base() {
    let mut g = Graph::new();
    let src = g
        .add_node(
            "src",
            Box::new(DummyFilter::new(&DUMMY_A0O1, "S").with_sample_formats(&[SampleFormat::S16])),
        )
        .unwrap();
    let sink = g
        .add_node(
            "sink",
            Box::new(DummyFilter::new(&DUMMY_A1O0, "K").with_sample_formats(&[SampleFormat::Fltp])),
        )
        .unwrap();
    g.link(
        src,
        0,
        sink,
        0,
        FilterLinkConfig {
            media_type: MediaType::Audio,
            time_base: Rational::new(1, 48000),
        },
    )
    .unwrap();

    g.config().unwrap();
    let out = g.process(s16_stereo_frame(5, 2048, 44100)).unwrap();
    assert_eq!(out.len(), 1);
    let audio = out[0].audio().unwrap();
    assert_eq!(audio.format, SampleFormat::Fltp);
    assert_eq!(audio.sample_rate, 48000);
    // Two rubato chunks of 1024 frames at 44100 -> 48000.
    let expected = 2048 * 48000 / 44100;
    assert!(
        (audio.nb_samples as i64 - expected as i64).abs() <= 8,
        "resampled {} samples, expected about {expected}",
        audio.nb_samples
    );
}

#[test]
fn rate_conversion_buffers_short_frames_and_flushes_the_tail() {
    let mut g = Graph::new();
    let src = g
        .add_node(
            "src",
            Box::new(DummyFilter::new(&DUMMY_A0O1, "S").with_sample_formats(&[SampleFormat::S16])),
        )
        .unwrap();
    let sink = g
        .add_node(
            "sink",
            Box::new(DummyFilter::new(&DUMMY_A1O0, "K").with_sample_formats(&[SampleFormat::Fltp])),
        )
        .unwrap();
    g.link(
        src,
        0,
        sink,
        0,
        FilterLinkConfig {
            media_type: MediaType::Audio,
            time_base: Rational::new(1, 48000),
        },
    )
    .unwrap();
    g.config().unwrap();

    // Fewer than one rubato chunk: buffered, not emitted yet.
    assert!(
        g.process(s16_stereo_frame(0, 512, 44100))
            .unwrap()
            .is_empty()
    );
    g.close().unwrap();
    let frames = g.drain();
    assert_eq!(frames.len(), 1);
    let audio = frames[0].audio().unwrap();
    assert_eq!(audio.format, SampleFormat::Fltp);
    assert_eq!(audio.sample_rate, 48000);
    let expected = 512 * 48000 / 44100;
    assert!(
        (audio.nb_samples as i64 - expected as i64).abs() <= 8,
        "flushed {} samples, expected about {expected}",
        audio.nb_samples
    );
}

#[test]
fn disabling_auto_convert_fails_negotiation() {
    let mut g = Graph::new();
    let src = g
        .add_node(
            "src",
            Box::new(DummyFilter::new(&DUMMY_V0O1, "S").with_formats(&[PixelFormat::Yuv420p])),
        )
        .unwrap();
    let sink = g
        .add_node(
            "sink",
            Box::new(DummyFilter::new(&DUMMY_V1O0, "K").with_formats(&[PixelFormat::Rgb24])),
        )
        .unwrap();
    g.link(src, 0, sink, 0, VIDEO_CFG).unwrap();
    g.set_auto_convert(false);
    let err = g.config().unwrap_err();
    assert!(
        err.to_string().contains("automatic conversion is disabled"),
        "{err}"
    );
    assert_eq!(g.nb_nodes(), 2);
}

#[test]
fn intersecting_formats_do_not_insert_a_converter() {
    let mut g = Graph::new();
    let src = g
        .add_node(
            "src",
            Box::new(
                DummyFilter::new(&DUMMY_V0O1, "S")
                    .with_formats(&[PixelFormat::Yuv420p, PixelFormat::Nv12]),
            ),
        )
        .unwrap();
    let sink = g
        .add_node(
            "sink",
            Box::new(DummyFilter::new(&DUMMY_V1O0, "K").with_formats(&[PixelFormat::Nv12])),
        )
        .unwrap();
    g.link(src, 0, sink, 0, VIDEO_CFG).unwrap();

    g.config().unwrap();
    assert_eq!(g.nb_nodes(), 2);
    assert_eq!(
        g.link_formats(0),
        Some(&FilterFormats::from_pixels([PixelFormat::Nv12]))
    );
}

#[test]
fn converter_instance_names_increment_across_links() {
    let mut g = Graph::new();
    let first_src = g
        .add_node(
            "src1",
            Box::new(DummyFilter::new(&DUMMY_V0O1, "S").with_formats(&[PixelFormat::Yuv420p])),
        )
        .unwrap();
    let first_sink = g
        .add_node(
            "sink1",
            Box::new(DummyFilter::new(&DUMMY_V1O0, "K").with_formats(&[PixelFormat::Rgb24])),
        )
        .unwrap();
    let second_src = g
        .add_node(
            "src2",
            Box::new(DummyFilter::new(&DUMMY_V0O1, "S").with_formats(&[PixelFormat::Nv12])),
        )
        .unwrap();
    let second_sink = g
        .add_node(
            "sink2",
            Box::new(DummyFilter::new(&DUMMY_V1O0, "K").with_formats(&[PixelFormat::Bgra])),
        )
        .unwrap();
    g.link(first_src, 0, first_sink, 0, VIDEO_CFG).unwrap();
    g.link(second_src, 0, second_sink, 0, VIDEO_CFG).unwrap();

    g.config().unwrap();
    let names: Vec<&str> = g
        .nodes()
        .iter()
        .map(|node| node.instance_name.as_str())
        .collect();
    assert!(names.contains(&"auto_scale_0"), "{names:?}");
    assert!(names.contains(&"auto_scale_1"), "{names:?}");
}

/// `width`x`height` yuv420p frame with a luma gradient and neutral chroma.
fn solid_yuv420p_frame(width: u32, height: u32, pts: i64) -> Frame {
    let mut frame = Frame::new_video(width, height, PixelFormat::Yuv420p);
    frame.pts = pts;
    let chroma_w = width.div_ceil(2) as usize;
    let chroma_h = height.div_ceil(2) as usize;
    let y: Vec<u8> = (0..width as usize * height as usize)
        .map(|i| (i * 3) as u8)
        .collect();
    let u = vec![96u8; chroma_w * chroma_h];
    let v = vec![160u8; chroma_w * chroma_h];
    if let Some(video) = frame.video_mut() {
        video.planes = vec![
            FramePlane {
                buffer: Buffer::from_slice(&y),
                offset: 0,
                linesize: width as usize,
            },
            FramePlane {
                buffer: Buffer::from_slice(&u),
                offset: 0,
                linesize: chroma_w,
            },
            FramePlane {
                buffer: Buffer::from_slice(&v),
                offset: 0,
                linesize: chroma_w,
            },
        ];
    }
    frame
}

#[test]
fn geometry_mismatch_inserts_scale_with_the_target_size() {
    let mut g = Graph::new();
    let src = g
        .add_node(
            "src",
            Box::new(
                DummyFilter::new(&DUMMY_V0O1, "S").with_geometry(FilterGeometry::new(352, 288)),
            ),
        )
        .unwrap();
    let sink = g
        .add_node(
            "sink",
            Box::new(
                DummyFilter::new(&DUMMY_V1O0, "K").with_geometry(FilterGeometry::new(176, 144)),
            ),
        )
        .unwrap();
    let link = g.link(src, 0, sink, 0, VIDEO_CFG).unwrap();

    g.config().unwrap();
    assert_eq!(g.nb_nodes(), 3, "one auto scale must be inserted");
    let scale = g
        .nodes()
        .iter()
        .position(|node| node.filter_name == "scale")
        .expect("scale converter not inserted");
    assert_eq!(g.nodes()[scale].instance_name, "auto_scale_0");
    assert_eq!(
        g.node_formats(scale).unwrap().outputs[0].geometry,
        FilterGeometry::new(176, 144),
        "the scaler must target the sink size"
    );
    assert_eq!(
        g.link_geometry(link),
        Some(&FilterGeometry::new(352, 288)),
        "source link keeps the source size"
    );
    assert_eq!(
        g.link_geometry(1),
        Some(&FilterGeometry::new(176, 144)),
        "sink link carries the sink size"
    );

    let out = g.process(solid_yuv420p_frame(352, 288, 7)).unwrap();
    assert_eq!(out.len(), 1);
    let video = out[0].video().unwrap();
    assert_eq!((video.width, video.height), (176, 144));
    assert_eq!(out[0].pts, 7);
}

#[test]
fn matching_geometry_does_not_insert_a_converter() {
    let mut g = Graph::new();
    let src = g
        .add_node(
            "src",
            Box::new(
                DummyFilter::new(&DUMMY_V0O1, "S").with_geometry(FilterGeometry::new(352, 288)),
            ),
        )
        .unwrap();
    let sink = g
        .add_node(
            "sink",
            Box::new(
                DummyFilter::new(&DUMMY_V1O0, "K").with_geometry(FilterGeometry::new(352, 288)),
            ),
        )
        .unwrap();
    let link = g.link(src, 0, sink, 0, VIDEO_CFG).unwrap();

    g.config().unwrap();
    assert_eq!(g.nb_nodes(), 2, "matching geometry needs no converter");
    assert_eq!(g.link_geometry(link), Some(&FilterGeometry::new(352, 288)));
}

#[test]
fn explicit_scale_geometry_is_not_duplicated() {
    let mut g = Graph::new();
    let src = g
        .add_node(
            "src",
            Box::new(
                DummyFilter::new(&DUMMY_V0O1, "S").with_geometry(FilterGeometry::new(352, 288)),
            ),
        )
        .unwrap();
    // A user-written scale already produces the size the sink wants.
    let scale = g
        .add_node_with_options(
            "user_scale",
            "scale",
            &[("w", "176"), ("h", "144"), ("format", "yuv420p")],
        )
        .unwrap();
    let sink = g
        .add_node(
            "sink",
            Box::new(
                DummyFilter::new(&DUMMY_V1O0, "K").with_geometry(FilterGeometry::new(176, 144)),
            ),
        )
        .unwrap();
    g.link(src, 0, scale, 0, VIDEO_CFG).unwrap();
    g.link(scale, 0, sink, 0, VIDEO_CFG).unwrap();

    g.config().unwrap();
    assert_eq!(g.nb_nodes(), 3, "no converter next to the explicit scale");
    assert!(
        !g.nodes()
            .iter()
            .any(|node| node.instance_name.starts_with("auto_scale")),
        "an explicit scale must not be duplicated"
    );

    let out = g.process(solid_yuv420p_frame(352, 288, 0)).unwrap();
    assert_eq!(out.len(), 1);
    let video = out[0].video().unwrap();
    assert_eq!((video.width, video.height), (176, 144));
    assert_eq!(video.format, PixelFormat::Yuv420p);
}

#[test]
fn geometry_propagates_through_pass_through_filters() {
    let mut g = Graph::new();
    let src = g
        .add_node(
            "src",
            Box::new(
                DummyFilter::new(&DUMMY_V0O1, "S").with_geometry(FilterGeometry::new(352, 288)),
            ),
        )
        .unwrap();
    let null = g
        .add_node("null", Box::new(DummyFilter::new(&DUMMY_V1O1, "N")))
        .unwrap();
    let sink = g
        .add_node(
            "sink",
            Box::new(
                DummyFilter::new(&DUMMY_V1O0, "K").with_geometry(FilterGeometry::new(176, 144)),
            ),
        )
        .unwrap();
    g.link(src, 0, null, 0, VIDEO_CFG).unwrap();
    g.link(null, 0, sink, 0, VIDEO_CFG).unwrap();

    g.config().unwrap();
    assert_eq!(g.nb_nodes(), 4, "one auto scale between null and the sink");
    assert_eq!(
        g.node_formats(sink).unwrap().inputs[0].geometry,
        FilterGeometry::new(176, 144)
    );
    let out = g.process(solid_yuv420p_frame(352, 288, 1)).unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(
        (
            out[0].video().unwrap().width,
            out[0].video().unwrap().height
        ),
        (176, 144)
    );
}

#[test]
fn auto_scale_recomputes_sar_to_preserve_dar() {
    // vf_scale.c config_props(): sar_out = sar_in * (in_w/in_h) / (out_w/out_h).
    let mut g = Graph::new();
    let src = g
        .add_node_with_options(
            "src",
            "buffer",
            &[
                ("pix_fmt", "yuv420p"),
                ("video_size", "352x288"),
                ("sar", "2:1"),
            ],
        )
        .unwrap();
    let sink = g
        .add_node_with_options("sink", "buffersink", &[("video_size", "176x288")])
        .unwrap();
    let in_link = g.link(src, 0, sink, 0, VIDEO_CFG).unwrap();

    g.config().unwrap();
    assert_eq!(g.nb_nodes(), 3, "one auto scale must be inserted");
    assert_eq!(
        g.link_geometry(in_link),
        Some(&FilterGeometry {
            width: Some(352),
            height: Some(288),
            sample_aspect_ratio: Some(Rational::new(2, 1)),
        }),
        "source link keeps the source SAR"
    );
    // 2/1 * (352/288) / (176/288) = 4/1.
    assert_eq!(
        g.link_geometry(1),
        Some(&FilterGeometry {
            width: Some(176),
            height: Some(288),
            sample_aspect_ratio: Some(Rational::new(4, 1)),
        }),
        "the scaler preserves the display aspect ratio"
    );

    let mut frame = solid_yuv420p_frame(352, 288, 3);
    frame.video_mut().unwrap().sample_aspect_ratio = Rational::new(2, 1);
    let out = g.process(frame).unwrap();
    assert_eq!(out.len(), 1);
    let video = out[0].video().unwrap();
    assert_eq!((video.width, video.height), (176, 288));
    assert_eq!(video.sample_aspect_ratio, Rational::new(4, 1));
}

#[test]
fn format_only_scale_keeps_geometry_and_sar() {
    let mut g = Graph::new();
    let src = g
        .add_node_with_options(
            "src",
            "buffer",
            &[
                ("pix_fmt", "yuv420p"),
                ("video_size", "352x288"),
                ("sar", "2:1"),
            ],
        )
        .unwrap();
    // rgb24 forces a scale for the format change; no size is involved.
    let conv = g
        .add_node(
            "conv",
            Box::new(DummyFilter::new(&DUMMY_V1O1, "D").with_formats(&[PixelFormat::Rgb24])),
        )
        .unwrap();
    let sink = g.add_node_by_name("sink", "buffersink").unwrap();
    g.link(src, 0, conv, 0, VIDEO_CFG).unwrap();
    g.link(conv, 0, sink, 0, VIDEO_CFG).unwrap();

    g.config().unwrap();
    let scale = g
        .nodes()
        .iter()
        .position(|node| node.filter_name == "scale")
        .expect("scale converter not inserted");
    // Unset w/h keep the input size; equal sizes keep the SAR.
    assert_eq!(
        g.node_formats(scale).unwrap().outputs[0].geometry,
        FilterGeometry {
            width: Some(352),
            height: Some(288),
            sample_aspect_ratio: Some(Rational::new(2, 1)),
        }
    );

    let mut frame = solid_yuv420p_frame(352, 288, 4);
    frame.video_mut().unwrap().sample_aspect_ratio = Rational::new(2, 1);
    let out = g.process(frame).unwrap();
    let video = out[0].video().unwrap();
    assert_eq!((video.width, video.height), (352, 288));
    assert_eq!(video.sample_aspect_ratio, Rational::new(2, 1));
}

#[test]
fn explicit_downstream_sar_wins_over_recomputation() {
    let mut g = Graph::new();
    let src = g
        .add_node_with_options(
            "src",
            "buffer",
            &[
                ("pix_fmt", "yuv420p"),
                ("video_size", "352x288"),
                ("sar", "2:1"),
            ],
        )
        .unwrap();
    // The downstream end fixes the SAR to 3:1, contradicting the 2:1 source,
    // so a scale is inserted with an explicitly negotiated target SAR.
    let conv = g
        .add_node(
            "conv",
            Box::new(
                DummyFilter::new(&DUMMY_V1O1, "D")
                    .with_formats(&[PixelFormat::Rgb24])
                    .with_geometry(FilterGeometry {
                        width: None,
                        height: None,
                        sample_aspect_ratio: Some(Rational::new(3, 1)),
                    }),
            ),
        )
        .unwrap();
    let sink = g.add_node_by_name("sink", "buffersink").unwrap();
    g.link(src, 0, conv, 0, VIDEO_CFG).unwrap();
    g.link(conv, 0, sink, 0, VIDEO_CFG).unwrap();

    g.config().unwrap();
    let mut frame = solid_yuv420p_frame(352, 288, 5);
    frame.video_mut().unwrap().sample_aspect_ratio = Rational::new(2, 1);
    let out = g.process(frame).unwrap();
    assert_eq!(
        out[0].video().unwrap().sample_aspect_ratio,
        Rational::new(3, 1),
        "an explicitly negotiated SAR must not be recomputed"
    );
}

// ---------------------------------------------------------------------------
// Buffer source options (libavfilter/buffersrc.c)
// ---------------------------------------------------------------------------
#[test]
fn buffer_source_options_restrict_negotiation() {
    let mut g = Graph::new();
    let src = g
        .add_node_with_options("src", "buffer", &[("pix_fmt", "yuv420p")])
        .unwrap();
    let sink = g
        .add_node(
            "sink",
            Box::new(DummyFilter::new(&DUMMY_V1O0, "K").with_formats(&[PixelFormat::Rgb24])),
        )
        .unwrap();
    g.link(src, 0, sink, 0, VIDEO_CFG).unwrap();

    g.config().unwrap();
    // The source advertises yuv420p and the sink wants rgb24: the merger
    // inserts a scale converter.
    let scale = g
        .nodes()
        .iter()
        .position(|node| node.filter_name == "scale")
        .expect("scale converter not inserted");
    assert_eq!(g.nodes()[scale].instance_name, "auto_scale_0");

    let out = g.process(yuv420p_frame(3)).unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].video().unwrap().format, PixelFormat::Rgb24);
    assert_eq!(out[0].pts, 3);
}

#[test]
fn buffer_source_advertises_video_size_and_sar() {
    let mut g = Graph::new();
    let src = g
        .add_node_with_options(
            "src",
            "buffer",
            &[
                ("pix_fmt", "yuv420p"),
                ("video_size", "352x288"),
                ("sar", "2:1"),
            ],
        )
        .unwrap();
    let sink = g.add_node_by_name("sink", "buffersink").unwrap();
    g.link(src, 0, sink, 0, VIDEO_CFG).unwrap();

    g.config().unwrap();
    assert_eq!(
        g.node_formats(src).unwrap().outputs[0].geometry,
        FilterGeometry {
            width: Some(352),
            height: Some(288),
            sample_aspect_ratio: Some(Rational::new(2, 1)),
        }
    );
    assert_eq!(
        g.link_geometry(0),
        Some(&FilterGeometry {
            width: Some(352),
            height: Some(288),
            sample_aspect_ratio: Some(Rational::new(2, 1)),
        })
    );
}

#[test]
fn buffer_source_without_options_stays_unrestricted() {
    let mut g = Graph::new();
    let src = g.add_node_by_name("src", "buffer").unwrap();
    let sink = g
        .add_node(
            "sink",
            Box::new(DummyFilter::new(&DUMMY_V1O0, "K").with_formats(&[PixelFormat::Nv12])),
        )
        .unwrap();
    g.link(src, 0, sink, 0, VIDEO_CFG).unwrap();
    g.config().unwrap();

    assert_eq!(
        g.nb_nodes(),
        2,
        "no converter expected for an unlimited source"
    );
    assert_eq!(
        g.link_formats(0),
        Some(&FilterFormats::from_pixels([PixelFormat::Nv12]))
    );
}

#[test]
fn buffer_source_options_are_validated() {
    let factory = find_filter_by_name("buffer").unwrap();
    assert!(factory.create_with_options(&[("bogus", "1")]).is_err());
    assert!(
        factory
            .create_with_options(&[("pix_fmt", "not_a_format")])
            .is_err()
    );
    // Options FFmpeg's buffersrc accepts but this graph does not negotiate.
    assert!(
        factory
            .create_with_options(&[("time_base", "1/25"), ("video_size", "16x16")])
            .is_ok()
    );
}

#[test]
fn abuffer_source_options_restrict_negotiation() {
    let mut g = Graph::new();
    let src = g
        .add_node_with_options("src", "abuffer", &[("sample_fmt", "s16")])
        .unwrap();
    let sink = g
        .add_node(
            "sink",
            Box::new(DummyFilter::new(&DUMMY_A1O0, "K").with_sample_formats(&[SampleFormat::Fltp])),
        )
        .unwrap();
    g.link(src, 0, sink, 0, AUDIO_CFG).unwrap();

    g.config().unwrap();
    assert!(g.nodes().iter().any(|node| node.filter_name == "aresample"));
    let out = g.process(s16_stereo_frame(5, 1024, 48000)).unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].audio().unwrap().format, SampleFormat::Fltp);
}

// ---------------------------------------------------------------------------
// aresample timestamps and options
// ---------------------------------------------------------------------------

#[test]
fn resampling_rescales_pts_and_duration() {
    let mut g = Graph::new();
    let src = g
        .add_node(
            "src",
            Box::new(DummyFilter::new(&DUMMY_A0O1, "S").with_sample_formats(&[SampleFormat::S16])),
        )
        .unwrap();
    let sink = g
        .add_node(
            "sink",
            Box::new(DummyFilter::new(&DUMMY_A1O0, "K").with_sample_formats(&[SampleFormat::Fltp])),
        )
        .unwrap();
    g.link(
        src,
        0,
        sink,
        0,
        FilterLinkConfig {
            media_type: MediaType::Audio,
            time_base: Rational::new(1, 48000),
        },
    )
    .unwrap();
    g.config().unwrap();

    let mut frame = s16_stereo_frame(4410, 2048, 44100);
    frame.duration = 2048;
    let out = g.process(frame).unwrap();
    assert_eq!(out.len(), 1);
    // 4410 samples at 44100 Hz is 100 ms, i.e. 4800 samples at 48000 Hz.
    assert!(
        (out[0].pts - 4800).abs() <= 1,
        "pts {} not rescaled to the output rate",
        out[0].pts
    );
    let expected =
        oxmpeg_core::rational::rescale_q(2048, Rational::new(1, 44100), Rational::new(1, 48000));
    assert!(
        (out[0].duration - expected).abs() <= 1,
        "duration {} not rescaled to the output rate",
        out[0].duration
    );
}

#[test]
fn aresample_factory_parses_osr_and_osf() {
    let factory = find_filter_by_name("aresample").unwrap();
    let filter = factory
        .create_with_options(&[("osr", "8000"), ("osf", "fltp")])
        .unwrap();
    let mut cfg = FormatsConfig::from_descriptor(filter.descriptor());
    filter.query_formats(&mut cfg).unwrap();
    assert_eq!(
        cfg.outputs[0].formats,
        FilterFormats::from_samples([SampleFormat::Fltp])
    );
    assert!(factory.create_with_options(&[("osr", "nope")]).is_err());
}

#[test]
fn scale_factory_parses_format_option() {
    let factory = find_filter_by_name("scale").unwrap();
    let filter = factory.create_with_options(&[("format", "rgb24")]).unwrap();
    let mut cfg = FormatsConfig::from_descriptor(filter.descriptor());
    filter.query_formats(&mut cfg).unwrap();
    assert_eq!(
        cfg.outputs[0].formats,
        FilterFormats::from_pixels([PixelFormat::Rgb24])
    );
    assert!(factory.create_with_options(&[("format", "bogus")]).is_err());
    assert!(factory.create_with_options(&[("bogus", "1")]).is_err());
}

/// Odd-width 4:2:2 JPEG YUV resized to a smaller odd size and converted to
/// packed RGBA (the JPEG -> WebP path: JPEG decodes to Yuvj422p, the graph
/// resizes, and the WebP encoder takes RGBA).
#[test]
fn odd_width_yuvj422p_resizes_and_converts_to_rgba() {
    let mut g = Graph::new();
    let src = g
        .add_node(
            "src",
            Box::new(
                DummyFilter::new(&DUMMY_V0O1, "S")
                    .with_formats(&[PixelFormat::Yuvj422p])
                    .with_geometry(FilterGeometry::new(5, 4)),
            ),
        )
        .unwrap();
    let sink = g
        .add_node(
            "sink",
            Box::new(
                DummyFilter::new(&DUMMY_V1O0, "K")
                    .with_formats(&[PixelFormat::Rgba])
                    .with_geometry(FilterGeometry::new(3, 2)),
            ),
        )
        .unwrap();
    g.link(src, 0, sink, 0, VIDEO_CFG).unwrap();
    g.config().unwrap();

    let mut frame = Frame::new_video(5, 4, PixelFormat::Yuvj422p);
    frame.pts = 7;
    let w = 5usize;
    let h = 4usize;
    let cw = w.div_ceil(2);
    let y: Vec<u8> = (0..w * h).map(|i| (80 + (i * 5) % 120) as u8).collect();
    let u = vec![96u8; cw * h];
    let v = vec![160u8; cw * h];
    if let Some(video) = frame.video_mut() {
        video.color_range = oxmpeg_core::frame::ColorRange::Jpeg;
        video.planes = vec![
            FramePlane {
                buffer: Buffer::from_slice(&y),
                offset: 0,
                linesize: w,
            },
            FramePlane {
                buffer: Buffer::from_slice(&u),
                offset: 0,
                linesize: cw,
            },
            FramePlane {
                buffer: Buffer::from_slice(&v),
                offset: 0,
                linesize: cw,
            },
        ];
    }

    let out = g.process(frame).unwrap();
    assert_eq!(out.len(), 1);
    let video = out[0].video().unwrap();
    assert_eq!(video.format, PixelFormat::Rgba);
    assert_eq!((video.width, video.height), (3, 2));
    assert_eq!(out[0].pts, 7);
    let data = video.planes[0].buffer.data();
    assert!(data.len() >= 3 * 2 * 4);
    for px in 0..(3 * 2) {
        assert_eq!(data[px * 4 + 3], 255, "alpha pixel {px}");
    }
}

/// Even-dimension 4:2:2 JPEG YUV resized to another even size with `Yuvj422p`
/// output (JPEG -> JPEG with `-s`): must stay in 4:2:2 instead of routing via
/// `Yuv420p` (which has no path back to `Yuvj422p` and loses vertical chroma).
#[test]
fn even_size_yuvj422p_resizes_to_yuvj422p_without_420_roundtrip() {
    let mut g = Graph::new();
    let src = g
        .add_node(
            "src",
            Box::new(
                DummyFilter::new(&DUMMY_V0O1, "S")
                    .with_formats(&[PixelFormat::Yuvj422p])
                    .with_geometry(FilterGeometry::new(16, 16)),
            ),
        )
        .unwrap();
    let sink = g
        .add_node(
            "sink",
            Box::new(
                DummyFilter::new(&DUMMY_V1O0, "K")
                    .with_formats(&[PixelFormat::Yuvj422p])
                    .with_geometry(FilterGeometry::new(12, 12)),
            ),
        )
        .unwrap();
    g.link(src, 0, sink, 0, VIDEO_CFG).unwrap();
    g.config().unwrap();

    let (w, h, cw) = (16usize, 16usize, 8usize);
    let y = vec![128u8; w * h];
    let u: Vec<u8> = (0..cw * h).map(|i| (40 + (i / cw) * 12) as u8).collect();
    let v: Vec<u8> = (0..cw * h).map(|i| (220 - (i / cw) * 10) as u8).collect();
    let mut frame = Frame::new_video(16, 16, PixelFormat::Yuvj422p);
    if let Some(video) = frame.video_mut() {
        video.color_range = oxmpeg_core::frame::ColorRange::Jpeg;
        video.planes = vec![
            FramePlane {
                buffer: Buffer::from_slice(&y),
                offset: 0,
                linesize: w,
            },
            FramePlane {
                buffer: Buffer::from_slice(&u),
                offset: 0,
                linesize: cw,
            },
            FramePlane {
                buffer: Buffer::from_slice(&v),
                offset: 0,
                linesize: cw,
            },
        ];
    }

    let out = g
        .process(frame)
        .expect("even 4:2:2 -> 4:2:2 resize must succeed");
    assert_eq!(out.len(), 1);
    let video = out[0].video().unwrap();
    assert_eq!(video.format, PixelFormat::Yuvj422p);
    assert_eq!((video.width, video.height), (12, 12));
    assert_eq!(video.color_range, oxmpeg_core::frame::ColorRange::Jpeg);
    // 4:2:2 chroma has full output height (12 rows of 6 samples), not 4:2:0's 6 rows.
    assert_eq!(video.planes[1].linesize, 6);
    assert_eq!(video.planes[2].linesize, 6);
    let u_out = &video.planes[1].buffer.data()[..6 * 12];
    for row in 1..12 {
        assert!(
            u_out[row * 6] > u_out[(row - 1) * 6],
            "vertical chroma ramp must stay monotonic (no 4:2:0 row pairing): row {row}"
        );
    }
}

/// Even-dimension 4:2:2 JPEG YUV resized and converted to RGBA (JPEG -> WebP)
/// must not discard vertical chroma resolution via a `Yuv420p` intermediate.
#[test]
fn even_size_yuvj422p_resizes_to_rgba_preserving_vertical_chroma() {
    let mut g = Graph::new();
    let src = g
        .add_node(
            "src",
            Box::new(
                DummyFilter::new(&DUMMY_V0O1, "S")
                    .with_formats(&[PixelFormat::Yuvj422p])
                    .with_geometry(FilterGeometry::new(16, 16)),
            ),
        )
        .unwrap();
    let sink = g
        .add_node(
            "sink",
            Box::new(
                DummyFilter::new(&DUMMY_V1O0, "K")
                    .with_formats(&[PixelFormat::Rgba])
                    .with_geometry(FilterGeometry::new(12, 12)),
            ),
        )
        .unwrap();
    g.link(src, 0, sink, 0, VIDEO_CFG).unwrap();
    g.config().unwrap();

    let (w, h, cw) = (16usize, 16usize, 8usize);
    let y = vec![128u8; w * h];
    let u: Vec<u8> = (0..cw * h)
        .map(|i| if (i / cw) % 2 == 0 { 40 } else { 216 })
        .collect();
    let v: Vec<u8> = (0..cw * h)
        .map(|i| if (i / cw) % 2 == 0 { 216 } else { 40 })
        .collect();
    let mut frame = Frame::new_video(16, 16, PixelFormat::Yuvj422p);
    if let Some(video) = frame.video_mut() {
        video.color_range = oxmpeg_core::frame::ColorRange::Jpeg;
        video.planes = vec![
            FramePlane {
                buffer: Buffer::from_slice(&y),
                offset: 0,
                linesize: w,
            },
            FramePlane {
                buffer: Buffer::from_slice(&u),
                offset: 0,
                linesize: cw,
            },
            FramePlane {
                buffer: Buffer::from_slice(&v),
                offset: 0,
                linesize: cw,
            },
        ];
    }

    let out = g
        .process(frame)
        .expect("even 4:2:2 -> RGBA resize must succeed");
    assert_eq!(out.len(), 1);
    let video = out[0].video().unwrap();
    assert_eq!(video.format, PixelFormat::Rgba);
    assert_eq!((video.width, video.height), (12, 12));
    let stride = video.planes[0].linesize;
    let data = video.planes[0].buffer.data();
    let row_means: Vec<f64> = (0..12)
        .map(|row| {
            let r = &data[row * stride..row * stride + 12 * 4];
            r.chunks_exact(4).map(|px| px[0] as f64).sum::<f64>() / 12.0
        })
        .collect();
    let mean_adjacent_diff: f64 = row_means
        .windows(2)
        .map(|p| (p[0] - p[1]).abs())
        .sum::<f64>()
        / (row_means.len() - 1) as f64;
    assert!(
        mean_adjacent_diff > 100.0,
        "vertical chroma alternation lost to 4:2:0 subsampling: mean adjacent row R diff {mean_adjacent_diff:.3}"
    );
}

/// Limited-range 4:4:4 YUV must resize directly (not via 4:2:0 round-trip).
/// Alternating chroma rows survive 4:4:4 direct resize but would be averaged by
/// a Yuv420p intermediate. Also confirms limited-range format/range are preserved.
#[test]
fn limited_range_yuv444p_resizes_without_420_roundtrip() {
    fn build_graph(dst_w: u32, dst_h: u32) -> Graph {
        let mut g = Graph::new();
        let src = g
            .add_node(
                "src",
                Box::new(
                    DummyFilter::new(&DUMMY_V0O1, "S")
                        .with_formats(&[PixelFormat::Yuv444p])
                        .with_geometry(FilterGeometry::new(16, 16)),
                ),
            )
            .unwrap();
        let sink = g
            .add_node(
                "sink",
                Box::new(
                    DummyFilter::new(&DUMMY_V1O0, "K")
                        .with_formats(&[PixelFormat::Yuv444p])
                        .with_geometry(FilterGeometry::new(dst_w, dst_h)),
                ),
            )
            .unwrap();
        g.link(src, 0, sink, 0, VIDEO_CFG).unwrap();
        g.config().unwrap();
        g
    }

    fn make_frame() -> Frame {
        let (w, h) = (16usize, 16usize);
        let y = vec![128u8; w * h];
        // Alternating chroma rows: 4:2:0 vertical subsampling would average
        // these to ~120 and destroy the row-to-row alternation.
        let mut u = vec![0u8; w * h];
        let mut v = vec![0u8; w * h];
        for row in 0..h {
            let (u_val, v_val) = if row % 2 == 0 {
                (40u8, 200u8)
            } else {
                (200u8, 40u8)
            };
            for col in 0..w {
                u[row * w + col] = u_val;
                v[row * w + col] = v_val;
            }
        }
        let mut frame = Frame::new_video(16, 16, PixelFormat::Yuv444p);
        if let Some(video) = frame.video_mut() {
            video.color_range = oxmpeg_core::frame::ColorRange::Mpeg;
            video.planes = vec![
                FramePlane {
                    buffer: Buffer::from_slice(&y),
                    offset: 0,
                    linesize: w,
                },
                FramePlane {
                    buffer: Buffer::from_slice(&u),
                    offset: 0,
                    linesize: w,
                },
                FramePlane {
                    buffer: Buffer::from_slice(&v),
                    offset: 0,
                    linesize: w,
                },
            ];
        }
        frame
    }

    // Same-size "resize" (16x16 -> 16x16) must preserve alternating rows.
    let out = build_graph(16, 16)
        .process(make_frame())
        .expect("same-size Yuv444p resize");
    assert_eq!(out.len(), 1);
    let video = out[0].video().unwrap();
    assert_eq!(video.format, PixelFormat::Yuv444p);
    assert_eq!((video.width, video.height), (16, 16));
    assert_eq!(video.color_range, oxmpeg_core::frame::ColorRange::Mpeg);
    assert_eq!(video.planes[1].linesize, 16);
    let u_out = video.planes[1].buffer.data();
    let row0_mean: f64 = u_out[0..16].iter().map(|&b| b as f64).sum::<f64>() / 16.0;
    let row1_mean: f64 = u_out[16..32].iter().map(|&b| b as f64).sum::<f64>() / 16.0;
    assert!(
        row0_mean < 80.0,
        "row0 U averaged toward 120 (4:2:0 round-trip?): {row0_mean}"
    );
    assert!(
        row1_mean > 160.0,
        "row1 U averaged toward 120 (4:2:0 round-trip?): {row1_mean}"
    );

    // Actual resize (16x16 -> 12x12) must also preserve alternation and format.
    let out = build_graph(12, 12)
        .process(make_frame())
        .expect("Yuv444p resize");
    assert_eq!(out.len(), 1);
    let video = out[0].video().unwrap();
    assert_eq!(video.format, PixelFormat::Yuv444p);
    assert_eq!((video.width, video.height), (12, 12));
    assert_eq!(video.color_range, oxmpeg_core::frame::ColorRange::Mpeg);
    assert_eq!(video.planes[1].linesize, 12);
    let u_out = video.planes[1].buffer.data();
    let row_means: Vec<f64> = (0..12)
        .map(|row| {
            u_out[row * 12..row * 12 + 12]
                .iter()
                .map(|&b| b as f64)
                .sum::<f64>()
                / 12.0
        })
        .collect();
    let mean_adjacent_diff: f64 = row_means
        .windows(2)
        .map(|p| (p[0] - p[1]).abs())
        .sum::<f64>()
        / (row_means.len() - 1) as f64;
    assert!(
        mean_adjacent_diff > 40.0,
        "vertical chroma alternation lost to 4:2:0 subsampling: mean adjacent row U diff {mean_adjacent_diff:.3}, rows={row_means:?}"
    );
}

/// Even-dimension 4:4:4 JPEG YUV resized to another even size with `Yuvj444p`
/// output (JPEG -> JPEG with `-s`): must stay in 4:4:4 instead of routing via
/// `Yuv420p` (which has no path back to `Yuvj444p` and loses chroma resolution).
#[test]
fn even_size_yuvj444p_resizes_to_yuvj444p_without_420_roundtrip() {
    let mut g = Graph::new();
    let src = g
        .add_node(
            "src",
            Box::new(
                DummyFilter::new(&DUMMY_V0O1, "S")
                    .with_formats(&[PixelFormat::Yuvj444p])
                    .with_geometry(FilterGeometry::new(16, 16)),
            ),
        )
        .unwrap();
    let sink = g
        .add_node(
            "sink",
            Box::new(
                DummyFilter::new(&DUMMY_V1O0, "K")
                    .with_formats(&[PixelFormat::Yuvj444p])
                    .with_geometry(FilterGeometry::new(12, 12)),
            ),
        )
        .unwrap();
    g.link(src, 0, sink, 0, VIDEO_CFG).unwrap();
    g.config().unwrap();

    let (w, h) = (16usize, 16usize);
    let y = vec![128u8; w * h];
    let u: Vec<u8> = (0..w * h).map(|i| (40 + (i / w) * 12) as u8).collect();
    let v: Vec<u8> = (0..w * h).map(|i| (220 - (i / w) * 10) as u8).collect();
    let mut frame = Frame::new_video(16, 16, PixelFormat::Yuvj444p);
    if let Some(video) = frame.video_mut() {
        video.color_range = oxmpeg_core::frame::ColorRange::Jpeg;
        video.planes = vec![
            FramePlane {
                buffer: Buffer::from_slice(&y),
                offset: 0,
                linesize: w,
            },
            FramePlane {
                buffer: Buffer::from_slice(&u),
                offset: 0,
                linesize: w,
            },
            FramePlane {
                buffer: Buffer::from_slice(&v),
                offset: 0,
                linesize: w,
            },
        ];
    }

    let out = g
        .process(frame)
        .expect("even 4:4:4 -> 4:4:4 resize must succeed");
    assert_eq!(out.len(), 1);
    let video = out[0].video().unwrap();
    assert_eq!(video.format, PixelFormat::Yuvj444p);
    assert_eq!((video.width, video.height), (12, 12));
    assert_eq!(video.color_range, oxmpeg_core::frame::ColorRange::Jpeg);
    // 4:4:4 chroma keeps full resolution (12x12), not 4:2:0's 6x6.
    assert_eq!(video.planes[1].linesize, 12);
    assert_eq!(video.planes[2].linesize, 12);
    let u_out = &video.planes[1].buffer.data()[..12 * 12];
    for row in 1..12 {
        assert!(
            u_out[row * 12] > u_out[(row - 1) * 12],
            "vertical chroma ramp must stay monotonic (no 4:2:0 row pairing): row {row}"
        );
    }
}

/// Even-dimension 4:4:4 JPEG YUV resized and converted to RGBA must not
/// discard chroma resolution via a `Yuv420p` intermediate.
#[test]
fn even_size_yuvj444p_resizes_to_rgba_preserving_vertical_chroma() {
    let mut g = Graph::new();
    let src = g
        .add_node(
            "src",
            Box::new(
                DummyFilter::new(&DUMMY_V0O1, "S")
                    .with_formats(&[PixelFormat::Yuvj444p])
                    .with_geometry(FilterGeometry::new(16, 16)),
            ),
        )
        .unwrap();
    let sink = g
        .add_node(
            "sink",
            Box::new(
                DummyFilter::new(&DUMMY_V1O0, "K")
                    .with_formats(&[PixelFormat::Rgba])
                    .with_geometry(FilterGeometry::new(16, 16)),
            ),
        )
        .unwrap();
    g.link(src, 0, sink, 0, VIDEO_CFG).unwrap();
    g.config().unwrap();

    let (w, h) = (16usize, 16usize);
    let y = vec![128u8; w * h];
    let u = vec![128u8; w * h];
    // Vertical chroma ramp: row 0 = V 40, row 15 = V 220.
    let v: Vec<u8> = (0..w * h).map(|i| (40 + (i / w) * 12) as u8).collect();
    let mut frame = Frame::new_video(16, 16, PixelFormat::Yuvj444p);
    if let Some(video) = frame.video_mut() {
        video.color_range = oxmpeg_core::frame::ColorRange::Jpeg;
        video.planes = vec![
            FramePlane {
                buffer: Buffer::from_slice(&y),
                offset: 0,
                linesize: w,
            },
            FramePlane {
                buffer: Buffer::from_slice(&u),
                offset: 0,
                linesize: w,
            },
            FramePlane {
                buffer: Buffer::from_slice(&v),
                offset: 0,
                linesize: w,
            },
        ];
    }

    let out = g
        .process(frame)
        .expect("even 4:4:4 -> RGBA resize must succeed");
    assert_eq!(out.len(), 1);
    let video = out[0].video().unwrap();
    assert_eq!(video.format, PixelFormat::Rgba);
    assert_eq!((video.width, video.height), (16, 16));
    let rgba = &video.planes[0].buffer.data();
    let mut row_means = [0.0f64; 16];
    for (row, slot) in row_means.iter_mut().enumerate() {
        let mut sum = 0u64;
        for col in 0..16 {
            sum += rgba[(row * 16 + col) * 4] as u64;
        }
        *slot = sum as f64 / 16.0;
    }
    let mean_adjacent_diff: f64 = row_means
        .windows(2)
        .map(|p| (p[0] - p[1]).abs())
        .sum::<f64>()
        / (row_means.len() - 1) as f64;
    assert!(
        mean_adjacent_diff > 8.0,
        "vertical chroma gradient lost to 4:2:0 subsampling: mean adjacent row R diff {mean_adjacent_diff:.3}"
    );
}

/// Even-dimension Yuvj420p resized to Yuvj420p (JPEG -> JPEG with `-s`): the
/// Yuvj420p <-> Yuv420p path is a format-tag noop (same I420 layout) so the
/// normal 4:2:0 scaler must work without InvalidArgument.
#[test]
fn even_size_yuvj420p_resizes_to_yuvj420p() {
    let mut g = Graph::new();
    let src = g
        .add_node(
            "src",
            Box::new(
                DummyFilter::new(&DUMMY_V0O1, "S")
                    .with_formats(&[PixelFormat::Yuvj420p])
                    .with_geometry(FilterGeometry::new(16, 16)),
            ),
        )
        .unwrap();
    let sink = g
        .add_node(
            "sink",
            Box::new(
                DummyFilter::new(&DUMMY_V1O0, "K")
                    .with_formats(&[PixelFormat::Yuvj420p])
                    .with_geometry(FilterGeometry::new(8, 8)),
            ),
        )
        .unwrap();
    g.link(src, 0, sink, 0, VIDEO_CFG).unwrap();
    g.config().unwrap();

    let mut frame = Frame::new_video(16, 16, PixelFormat::Yuvj420p);
    if let Some(video) = frame.video_mut() {
        video.color_range = oxmpeg_core::frame::ColorRange::Jpeg;
        video.planes = vec![
            FramePlane {
                buffer: Buffer::from_slice(&[200u8; 16 * 16]),
                offset: 0,
                linesize: 16,
            },
            FramePlane {
                buffer: Buffer::from_slice(&[100u8; 8 * 8]),
                offset: 0,
                linesize: 8,
            },
            FramePlane {
                buffer: Buffer::from_slice(&[150u8; 8 * 8]),
                offset: 0,
                linesize: 8,
            },
        ];
    }

    let out = g
        .process(frame)
        .expect("even Yuvj420p -> Yuvj420p resize must succeed");
    assert_eq!(out.len(), 1);
    let video = out[0].video().unwrap();
    assert_eq!(video.format, PixelFormat::Yuvj420p);
    assert_eq!((video.width, video.height), (8, 8));
    assert_eq!(video.color_range, oxmpeg_core::frame::ColorRange::Jpeg);
}
