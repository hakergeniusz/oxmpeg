//! Built-in source/sink/identity filters registered by the graph crate.
//!
//! FFmpeg defines its frame-injection and frame-collection filters in
//! `libavfilter/buffersrc.c` (`buffer` / `abuffer`) and
//! `libavfilter/buffersink.c` (`buffersink` / `abuffersink`). Oxmpeg's
//! `Filter` trait has no pull/request mechanism, so these filters are
//! pass-through nodes: the graph feeds source nodes at [`crate::Graph::push`]
//! and collects the frames returned by sink nodes at [`crate::Graph::pull`].
//!
//! `null` / `anull` are the standard pass-through filters used to build
//! chains in tests and as placeholders in graphs.

use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::Frame;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_filter::registry::FilterFactory;
use oxmpeg_filter::{
    Filter, FilterDescriptor, FilterFlags, FilterFormat, FilterFormats, FilterPadDescriptor,
    FilterPadDirection, FormatsConfig,
};

static VIDEO_IN: [FilterPadDescriptor; 1] = [FilterPadDescriptor {
    name: "in",
    media_type: MediaType::Video,
    direction: FilterPadDirection::Input,
}];
static VIDEO_OUT: [FilterPadDescriptor; 1] = [FilterPadDescriptor {
    name: "out",
    media_type: MediaType::Video,
    direction: FilterPadDirection::Output,
}];
static AUDIO_IN: [FilterPadDescriptor; 1] = [FilterPadDescriptor {
    name: "in",
    media_type: MediaType::Audio,
    direction: FilterPadDirection::Input,
}];
static AUDIO_OUT: [FilterPadDescriptor; 1] = [FilterPadDescriptor {
    name: "out",
    media_type: MediaType::Audio,
    direction: FilterPadDirection::Output,
}];
static NO_PADS: [FilterPadDescriptor; 0] = [];

static BUFFER_DESC: FilterDescriptor = FilterDescriptor {
    name: "buffer",
    description: "Buffer video frames, and make them available to a filter graph.",
    inputs: &NO_PADS,
    outputs: &VIDEO_OUT,
    flags: FilterFlags::empty(),
};
static ABUFFER_DESC: FilterDescriptor = FilterDescriptor {
    name: "abuffer",
    description: "Buffer audio frames, and make them available to a filter graph.",
    inputs: &NO_PADS,
    outputs: &AUDIO_OUT,
    flags: FilterFlags::empty(),
};
static BUFFERSINK_DESC: FilterDescriptor = FilterDescriptor {
    name: "buffersink",
    description: "Buffer video frames, and make them available to an application.",
    inputs: &VIDEO_IN,
    outputs: &NO_PADS,
    flags: FilterFlags::empty(),
};
static ABUFFERSINK_DESC: FilterDescriptor = FilterDescriptor {
    name: "abuffersink",
    description: "Buffer audio frames, and make them available to an application.",
    inputs: &AUDIO_IN,
    outputs: &NO_PADS,
    flags: FilterFlags::empty(),
};
static NULL_DESC: FilterDescriptor = FilterDescriptor {
    name: "null",
    description: "Pass the source unchanged to the output.",
    inputs: &VIDEO_IN,
    outputs: &VIDEO_OUT,
    flags: FilterFlags::empty(),
};
static ANULL_DESC: FilterDescriptor = FilterDescriptor {
    name: "anull",
    description: "Pass the source unchanged to the output.",
    inputs: &AUDIO_IN,
    outputs: &AUDIO_OUT,
    flags: FilterFlags::empty(),
};

/// A pass-through filter used for all six built-in registrations.
#[derive(Debug)]
pub struct PassThrough {
    desc: &'static FilterDescriptor,
    /// Number of frames seen by this instance (useful for tracing/tests).
    pub frames_forwarded: usize,
}

impl PassThrough {
    fn new(desc: &'static FilterDescriptor) -> Self {
        Self {
            desc,
            frames_forwarded: 0,
        }
    }
}

impl Filter for PassThrough {
    fn descriptor(&self) -> &FilterDescriptor {
        self.desc
    }

    fn activate(&mut self) -> Result<()> {
        Ok(())
    }

    fn filter_frame(&mut self, frame: Frame) -> Result<Vec<Frame>> {
        self.frames_forwarded += 1;
        Ok(vec![frame])
    }
}

macro_rules! builtin_filter {
    ($factory:ident, $desc:ident) => {
        struct $factory;

        impl FilterFactory for $factory {
            fn descriptor(&self) -> &FilterDescriptor {
                &$desc
            }

            fn create(&self) -> Result<Box<dyn Filter>> {
                Ok(Box::new(PassThrough::new(&$desc)))
            }
        }

        inventory::submit!(&$factory as &dyn FilterFactory);
    };
}

/// Source buffer (`buffer` / `abuffer`), mirroring `libavfilter/buffersrc.c`.
///
/// Frames are injected by the graph at [`crate::Graph::push`], so this filter
/// never pulls anything; its job is format negotiation. Like FFmpeg's
/// buffersrc, its output pad advertises exactly the format of the input
/// stream, which is what lets the graph insert a converter between it and a
/// filter that wants a different format.
#[derive(Debug)]
pub struct SourceBuffer {
    desc: &'static FilterDescriptor,
    /// `pix_fmt` (video) or `sample_fmt` (audio) from the buffer options.
    format: Option<FilterFormat>,
}

impl SourceBuffer {
    /// A source buffer for `desc` that advertises `format` on its output pad.
    pub fn new(desc: &'static FilterDescriptor, format: Option<FilterFormat>) -> Self {
        Self { desc, format }
    }
}

impl Filter for SourceBuffer {
    fn descriptor(&self) -> &FilterDescriptor {
        self.desc
    }

    fn activate(&mut self) -> Result<()> {
        Ok(())
    }

    fn query_formats(&self, cfg: &mut FormatsConfig) -> Result<()> {
        // FFmpeg buffersrc.c query_formats(): ff_add_format(&formats, c->format)
        // then ff_set_common_formats(), i.e. the output pad supports exactly
        // the configured input format.
        if let Some(format) = self.format {
            cfg.outputs[0].formats = FilterFormats::List(vec![format]);
        }
        Ok(())
    }

    fn filter_frame(&mut self, frame: Frame) -> Result<Vec<Frame>> {
        Ok(vec![frame])
    }
}

struct BufferFactory;

impl FilterFactory for BufferFactory {
    fn descriptor(&self) -> &FilterDescriptor {
        &BUFFER_DESC
    }

    fn create(&self) -> Result<Box<dyn Filter>> {
        Ok(Box::new(SourceBuffer::new(&BUFFER_DESC, None)))
    }

    /// Options of FFmpeg's `buffer` source (`libavfilter/buffersrc.c`
    /// `buffer_options`): `pix_fmt`, `video_size`, `time_base`, ...
    fn create_with_options(&self, options: &[(&str, &str)]) -> Result<Box<dyn Filter>> {
        let mut format = None;
        for (key, value) in options {
            match *key {
                "pix_fmt" => {
                    let pixel = PixelFormat::from_name(value)
                        .ok_or_else(|| Error::Other(format!("Invalid pixel format '{value}'")))?;
                    format = Some(FilterFormat::Pixel(pixel));
                }
                // Accepted like FFmpeg's buffersrc, but oxmpeg negotiates no
                // geometry and the link config already carries the time base.
                "video_size" | "time_base" | "pixel_aspect" | "frame_rate" => {}
                other => {
                    return Err(Error::Other(format!(
                        "Unrecognized buffer source option '{other}'"
                    )));
                }
            }
        }
        Ok(Box::new(SourceBuffer::new(&BUFFER_DESC, format)))
    }
}

inventory::submit!(&BufferFactory as &dyn FilterFactory);

struct AudioBufferFactory;

impl FilterFactory for AudioBufferFactory {
    fn descriptor(&self) -> &FilterDescriptor {
        &ABUFFER_DESC
    }

    fn create(&self) -> Result<Box<dyn Filter>> {
        Ok(Box::new(SourceBuffer::new(&ABUFFER_DESC, None)))
    }

    /// Options of FFmpeg's `abuffer` source: `sample_fmt`, `sample_rate`,
    /// `channel_layout`, `channels`, `time_base`.
    fn create_with_options(&self, options: &[(&str, &str)]) -> Result<Box<dyn Filter>> {
        let mut format = None;
        for (key, value) in options {
            match *key {
                "sample_fmt" => {
                    let sample = SampleFormat::from_name(value)
                        .ok_or_else(|| Error::Other(format!("Invalid sample format '{value}'")))?;
                    format = Some(FilterFormat::Sample(sample));
                }
                // Accepted like FFmpeg's abuffer: the sample rate is carried
                // by the link time base (1/sample_rate) and channel layouts
                // have no negotiation lists or converter yet.
                "sample_rate" | "channel_layout" | "channels" | "time_base" => {}
                other => {
                    return Err(Error::Other(format!(
                        "Unrecognized abuffer source option '{other}'"
                    )));
                }
            }
        }
        Ok(Box::new(SourceBuffer::new(&ABUFFER_DESC, format)))
    }
}

inventory::submit!(&AudioBufferFactory as &dyn FilterFactory);

builtin_filter!(BufferSinkFactory, BUFFERSINK_DESC);
builtin_filter!(AudioBufferSinkFactory, ABUFFERSINK_DESC);
builtin_filter!(NullFactory, NULL_DESC);
builtin_filter!(AudioNullFactory, ANULL_DESC);
