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
use oxmpeg_core::rational::Rational;
use oxmpeg_core::sample_format::SampleFormat;
use oxmpeg_filter::registry::FilterFactory;
use oxmpeg_filter::{
    Filter, FilterDescriptor, FilterFlags, FilterFormat, FilterFormats, FilterGeometry,
    FilterPadDescriptor, FilterPadDirection, FormatsConfig,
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
    /// `video_size` / `width` / `height` / `sar` from the buffer options.
    geometry: FilterGeometry,
}

impl SourceBuffer {
    /// A source buffer for `desc` that advertises `format` on its output pad.
    pub fn new(desc: &'static FilterDescriptor, format: Option<FilterFormat>) -> Self {
        Self {
            desc,
            format,
            geometry: FilterGeometry::any(),
        }
    }

    /// Advertise a frame geometry on the output pad.
    pub fn with_geometry(mut self, geometry: FilterGeometry) -> Self {
        self.geometry = geometry;
        self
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
        cfg.outputs[0].geometry = self.geometry;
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
    /// `buffer_options`): `pix_fmt`, `video_size`/`width`/`height`,
    /// `sar`/`pixel_aspect`, `time_base`, ...
    fn create_with_options(&self, options: &[(&str, &str)]) -> Result<Box<dyn Filter>> {
        let mut format = None;
        let mut geometry = FilterGeometry::any();
        for (key, value) in options {
            match *key {
                "pix_fmt" => {
                    let pixel = PixelFormat::from_name(value)
                        .ok_or_else(|| Error::Other(format!("Invalid pixel format '{value}'")))?;
                    format = Some(FilterFormat::Pixel(pixel));
                }
                "video_size" => {
                    let (width, height) = parse_video_size(value)?;
                    geometry.width = Some(width);
                    geometry.height = Some(height);
                }
                "width" => geometry.width = Some(parse_dimension(value, "width")?),
                "height" => geometry.height = Some(parse_dimension(value, "height")?),
                "sar" | "pixel_aspect" => {
                    geometry.sample_aspect_ratio = Some(parse_aspect_ratio(value)?);
                }
                // The link config already carries the time base and frame rate.
                "time_base" | "frame_rate" => {}
                other => {
                    return Err(Error::Other(format!(
                        "Unrecognized buffer source option '{other}'"
                    )));
                }
            }
        }
        Ok(Box::new(
            SourceBuffer::new(&BUFFER_DESC, format).with_geometry(geometry),
        ))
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

/// Sink buffer (`buffersink`), mirroring `libavfilter/buffersink.c`.
///
/// Frames are collected by the graph at [`crate::Graph::pull`], so the filter
/// only takes part in format negotiation. FFmpeg's buffersink exposes the
/// supported format lists as options; oxmpeg additionally accepts
/// `video_size` so the application (the CLI's encoder) can state the frame
/// size it requires, which lets the graph insert a scaler when a filter chain
/// changes dimensions.
#[derive(Debug)]
pub struct SinkBuffer {
    desc: &'static FilterDescriptor,
    geometry: FilterGeometry,
}

impl SinkBuffer {
    /// A sink buffer for `desc` that accepts any geometry.
    pub fn new(desc: &'static FilterDescriptor) -> Self {
        Self {
            desc,
            geometry: FilterGeometry::any(),
        }
    }

    /// Require a frame geometry on the input pad.
    pub fn with_geometry(mut self, geometry: FilterGeometry) -> Self {
        self.geometry = geometry;
        self
    }
}

impl Filter for SinkBuffer {
    fn descriptor(&self) -> &FilterDescriptor {
        self.desc
    }

    fn activate(&mut self) -> Result<()> {
        Ok(())
    }

    fn query_formats(&self, cfg: &mut FormatsConfig) -> Result<()> {
        if let Some(pad) = cfg.inputs.first_mut() {
            pad.geometry = pad.geometry.or(self.geometry);
        }
        Ok(())
    }

    fn filter_frame(&mut self, frame: Frame) -> Result<Vec<Frame>> {
        Ok(vec![frame])
    }
}

struct BufferSinkFactory;

impl FilterFactory for BufferSinkFactory {
    fn descriptor(&self) -> &FilterDescriptor {
        &BUFFERSINK_DESC
    }

    fn create(&self) -> Result<Box<dyn Filter>> {
        Ok(Box::new(SinkBuffer::new(&BUFFERSINK_DESC)))
    }

    /// Options of FFmpeg's `buffersink` (`libavfilter/buffersink.c`
    /// `buffersink_options`) plus the oxmpeg-specific `video_size`.
    fn create_with_options(&self, options: &[(&str, &str)]) -> Result<Box<dyn Filter>> {
        let mut geometry = FilterGeometry::any();
        for (key, value) in options {
            match *key {
                "video_size" => {
                    let (width, height) = parse_video_size(value)?;
                    geometry.width = Some(width);
                    geometry.height = Some(height);
                }
                "width" => geometry.width = Some(parse_dimension(value, "width")?),
                "height" => geometry.height = Some(parse_dimension(value, "height")?),
                "sar" | "pixel_aspect" => {
                    geometry.sample_aspect_ratio = Some(parse_aspect_ratio(value)?);
                }
                // FFmpeg's buffersink format-list options; negotiation derives
                // the accepted formats from the linked filters here.
                "pixel_formats" | "colorspaces" | "colorranges" | "chromalocations"
                | "alphamodes" => {}
                other => {
                    return Err(Error::Other(format!(
                        "Unrecognized buffer sink option '{other}'"
                    )));
                }
            }
        }
        Ok(Box::new(
            SinkBuffer::new(&BUFFERSINK_DESC).with_geometry(geometry),
        ))
    }
}

inventory::submit!(&BufferSinkFactory as &dyn FilterFactory);

builtin_filter!(AudioBufferSinkFactory, ABUFFERSINK_DESC);
builtin_filter!(NullFactory, NULL_DESC);
builtin_filter!(AudioNullFactory, ANULL_DESC);

/// Parse FFmpeg's `WxH` image-size syntax (`av_parse_video_size`).
fn parse_video_size(value: &str) -> Result<(u32, u32)> {
    let (width, height) = value
        .split_once(['x', 'X'])
        .ok_or_else(|| Error::Other(format!("Invalid video size '{value}'")))?;
    Ok((
        parse_dimension(width, "width")?,
        parse_dimension(height, "height")?,
    ))
}

/// Parse one positive dimension component.
fn parse_dimension(value: &str, name: &str) -> Result<u32> {
    value
        .trim()
        .parse::<u32>()
        .ok()
        .filter(|&dimension| dimension > 0)
        .ok_or_else(|| Error::Other(format!("Invalid {name} '{value}'")))
}

/// Parse an FFmpeg rational: `num:den`, `num/den` or a plain integer.
fn parse_aspect_ratio(value: &str) -> Result<Rational> {
    let (num, den) = match value.split_once([':', '/']) {
        Some((num, den)) => (num, den),
        None => (value, "1"),
    };
    let invalid = || Error::Other(format!("Invalid sample aspect ratio '{value}'"));
    let num = num.trim().parse::<i32>().map_err(|_| invalid())?;
    let den = den.trim().parse::<i32>().map_err(|_| invalid())?;
    if num <= 0 || den <= 0 {
        return Err(invalid());
    }
    Ok(Rational::new(num, den))
}
