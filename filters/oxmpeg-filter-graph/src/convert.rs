//! Conversion filters that graph negotiation inserts automatically.
//!
//! FFmpeg's `query_formats()` inserts the filter named by the negotiation
//! merger (`AVFilterFormatsMerger.conversion_filter`) whenever two linked
//! filters have no common format: `scale` for pixel formats, `aresample` for
//! sample formats, sample rates and channel layouts (libavfilter/formats.c).
//! This module implements the two converters under those same names so
//! [`crate::Graph::config`] can do the same insertion.
//!
//! Reuse from the rest of the workspace:
//! - video pixel conversion goes through `oxmpeg-scale` (the
//!   `dcv-color-primitives` wrapper, libswscale's counterpart);
//! - audio sample-format conversion uses
//!   [`oxmpeg_core::sample_format::convert_samples`] (swresample semantics) and
//!   sample-rate conversion uses `oxmpeg-resample` (rubato).
//!
//! Every conversion filter has exactly one input and one output pad of its
//! media type. Options are not parsed from strings: the graph constructs the
//! instances with the negotiated target, like FFmpeg's auto-inserted filters
//! receive their options from the graph's `scale_sws_opts`/`aresample_swr_opts`.

use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{AudioFrameData, Frame, FrameData, FramePlane, VideoFrameData};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;
use oxmpeg_core::sample_format::{SampleFormat, convert_samples};
use oxmpeg_filter::formats::{FilterFormats, FilterGeometry, FormatsConfig};
use oxmpeg_filter::registry::FilterFactory;
use oxmpeg_filter::{
    Filter, FilterDescriptor, FilterFlags, FilterPadDescriptor, FilterPadDirection,
};
use oxmpeg_resample::{Quality, Resampler};

static VIDEO_IN: [FilterPadDescriptor; 1] = [FilterPadDescriptor {
    name: "default",
    media_type: MediaType::Video,
    direction: FilterPadDirection::Input,
}];
static VIDEO_OUT: [FilterPadDescriptor; 1] = [FilterPadDescriptor {
    name: "default",
    media_type: MediaType::Video,
    direction: FilterPadDirection::Output,
}];
static AUDIO_IN: [FilterPadDescriptor; 1] = [FilterPadDescriptor {
    name: "default",
    media_type: MediaType::Audio,
    direction: FilterPadDirection::Input,
}];
static AUDIO_OUT: [FilterPadDescriptor; 1] = [FilterPadDescriptor {
    name: "default",
    media_type: MediaType::Audio,
    direction: FilterPadDirection::Output,
}];

/// FFmpeg: `scale` in libavfilter/vf_scale.c.
static SCALE_DESC: FilterDescriptor = FilterDescriptor {
    name: "scale",
    description: "Scale the input video size and/or convert the image format.",
    inputs: &VIDEO_IN,
    outputs: &VIDEO_OUT,
    flags: FilterFlags::empty(),
};

/// FFmpeg: `aresample` in libavfilter/af_aresample.c.
static ARESAMPLE_DESC: FilterDescriptor = FilterDescriptor {
    name: "aresample",
    description: "Resample audio data.",
    inputs: &AUDIO_IN,
    outputs: &AUDIO_OUT,
    flags: FilterFlags::empty(),
};

/// Sample formats representable by oxmpeg; all of them convert through
/// [`convert_samples`].
const ALL_SAMPLE_FORMATS: &[SampleFormat] = &[
    SampleFormat::U8,
    SampleFormat::S16,
    SampleFormat::S32,
    SampleFormat::Flt,
    SampleFormat::Dbl,
    SampleFormat::U8p,
    SampleFormat::S16p,
    SampleFormat::S32p,
    SampleFormat::Fltp,
    SampleFormat::Dblp,
    SampleFormat::S64,
    SampleFormat::S64p,
];

/// Pixel formats the graph's `scale` converter can convert between, in
/// preference order.
const CONVERTIBLE_PIXEL_FORMATS: &[PixelFormat] = &[
    PixelFormat::Yuv420p,
    // Full-range JPEG YUV shares the I420/I422/I444 layout with its limited
    // counterpart; the range lives in `VideoFrameData::color_range` and is
    // applied by `oxmpeg-scale`'s dcp color space selection.
    PixelFormat::Yuvj420p,
    PixelFormat::Yuv422p,
    PixelFormat::Yuvj422p,
    PixelFormat::Yuv444p,
    PixelFormat::Yuvj444p,
    PixelFormat::Nv12,
    PixelFormat::Rgb24,
    PixelFormat::Bgr24,
    PixelFormat::Rgba,
    PixelFormat::Bgra,
    PixelFormat::Argb,
];

/// Whether the graph's `scale` converter can turn `src` into `dst`.
///
/// Used by callers that need to pick a downstream pixel format the conversion
/// backend can actually produce (dcp has no YUV -> ARGB converter, for
/// example, even when a decoder or encoder lists ARGB).
pub fn can_convert_pixel_format(src: PixelFormat, dst: PixelFormat) -> bool {
    oxmpeg_scale::conversion_path(src, dst).is_some()
}

pub(crate) fn supported_pixel_formats() -> Vec<PixelFormat> {
    CONVERTIBLE_PIXEL_FORMATS
        .iter()
        .copied()
        .filter(|&format| {
            CONVERTIBLE_PIXEL_FORMATS
                .iter()
                .any(|&other| oxmpeg_scale::conversion_path(format, other).is_some())
        })
        .collect()
}

/// Pixel formats a frame may arrive in when the output is `dst`.
pub(crate) fn convertible_to(dst: PixelFormat) -> Vec<PixelFormat> {
    let mut formats: Vec<PixelFormat> = supported_pixel_formats()
        .into_iter()
        .filter(|&src| oxmpeg_scale::conversion_path(src, dst).is_some())
        .collect();
    if !formats.contains(&dst) {
        formats.push(dst);
    }
    formats
}

/// Pick the (input, output) pixel format pair for an auto-inserted `scale`.
///
/// Prefers the first format of the source list that can reach the first
/// format of the destination list, mirroring FFmpeg's habit of keeping the
/// upstream preference when picking a format.
pub(crate) fn choose_pixel_conversion(
    src: &FilterFormats,
    dst: &FilterFormats,
) -> Option<(PixelFormat, PixelFormat)> {
    let src_list = if src.is_any() {
        supported_pixel_formats()
    } else {
        src.to_pixels()
    };
    let dst_list = if dst.is_any() {
        supported_pixel_formats()
    } else {
        dst.to_pixels()
    };
    for &in_fmt in &src_list {
        for &out_fmt in &dst_list {
            if oxmpeg_scale::conversion_path(in_fmt, out_fmt).is_some() {
                return Some((in_fmt, out_fmt));
            }
        }
    }
    None
}

/// Pick the output sample format for an auto-inserted `aresample`.
pub(crate) fn choose_sample_format(dst: &FilterFormats) -> Option<SampleFormat> {
    if dst.is_any() {
        Some(SampleFormat::S16)
    } else {
        dst.to_samples().first().copied()
    }
}

/// Sample rate implied by an audio link's time base.
///
/// FFmpeg audio links always have `time_base == 1/sample_rate`
/// (`avfilter_graph_config_links`), so the destination link's time base is
/// the sample rate the rest of the graph expects. Links with a non-audio-style
/// time base (numerator != 1 or an implausibly small denominator) carry no
/// hint.
pub(crate) fn sample_rate_hint(media_type: MediaType, num: i32, den: i32) -> Option<u32> {
    if media_type != MediaType::Audio || num != 1 {
        return None;
    }
    let rate = u32::try_from(den).ok()?;
    (rate >= 1000).then_some(rate)
}

// ---------------------------------------------------------------------------
// scale
// ---------------------------------------------------------------------------

/// Video converter, the filter auto-inserted for pixel formats and geometry.
///
/// Pixel format conversion goes through `oxmpeg-scale` (the
/// `dcv-color-primitives` wrapper). Geometry scaling reuses the
/// swscale-compatible bicubic scaler in `oxmpeg-filter-scale`, which only
/// handles 8-bit planar YUV 4:2:0; a frame of another format that needs
/// resizing is converted to yuv420p first and back to the negotiated format
/// afterwards, so the scaler's limited format support never silently drops
/// the resize.
pub(crate) struct ScaleFilter {
    dst_format: Option<PixelFormat>,
    dst_width: Option<u32>,
    dst_height: Option<u32>,
    dst_sar: Option<Rational>,
}

impl ScaleFilter {
    pub(crate) fn new(
        dst_format: Option<PixelFormat>,
        dst_width: Option<u32>,
        dst_height: Option<u32>,
        dst_sar: Option<Rational>,
    ) -> Self {
        Self {
            dst_format,
            dst_width,
            dst_height,
            dst_sar,
        }
    }

    /// Output SAR of a resize, from `vf_scale.c` `config_props()`:
    ///
    /// ```c
    /// if (scale->reset_sar)
    ///     outlink->sample_aspect_ratio = (AVRational){1, 1};
    /// else if (inlink0->sample_aspect_ratio.num) {
    ///     AVRational q = av_div_q((AVRational){inlink0->w, inlink0->h}, (AVRational){outlink->w, outlink->h});
    ///     outlink->sample_aspect_ratio = av_mul_q(q, inlink0->sample_aspect_ratio);
    /// } else
    ///     outlink->sample_aspect_ratio = inlink0->sample_aspect_ratio;
    /// ```
    ///
    /// i.e. the display aspect ratio is preserved: `sar_out = sar_in *
    /// in_w * out_h / (in_h * out_w)`. `None` is returned while a dimension is
    /// still unknown; an input SAR of 0 is kept unchanged like FFmpeg does.
    fn output_sar(
        sar: Option<Rational>,
        in_w: Option<u32>,
        in_h: Option<u32>,
        out_w: Option<u32>,
        out_h: Option<u32>,
    ) -> Option<Rational> {
        let sar = sar?;
        let (in_w, in_h, out_w, out_h) = (in_w?, in_h?, out_w?, out_h?);
        if sar.num <= 0 || sar.den <= 0 || in_w == 0 || in_h == 0 || out_w == 0 || out_h == 0 {
            return Some(sar);
        }
        // av_reduce(&sar.num, &sar.den, sar.num * out_h * in_w, sar.den * out_w * in_h, INT_MAX)
        let (num, den, _) = oxmpeg_core::rational::reduce(
            sar.num as i64 * out_h as i64 * in_w as i64,
            sar.den as i64 * out_w as i64 * in_h as i64,
            i32::MAX as i64,
        );
        Some(Rational::new(num, den))
    }
}

impl Filter for ScaleFilter {
    fn descriptor(&self) -> &FilterDescriptor {
        &SCALE_DESC
    }

    fn activate(&mut self) -> Result<()> {
        Ok(())
    }

    fn query_formats(&self, cfg: &mut FormatsConfig) -> Result<()> {
        match self.dst_format {
            Some(dst) => {
                cfg.inputs[0].formats = FilterFormats::from_pixels(convertible_to(dst));
                cfg.outputs[0].formats = FilterFormats::from_pixels([dst]);
            }
            None => {
                let formats = supported_pixel_formats();
                cfg.inputs[0].formats = FilterFormats::from_pixels(formats.iter().copied());
                cfg.outputs[0].formats = FilterFormats::from_pixels(formats);
            }
        }
        // The input accepts any geometry; the output is whatever the
        // negotiation asked this instance to produce.
        cfg.outputs[0].geometry = FilterGeometry {
            width: self.dst_width,
            height: self.dst_height,
            sample_aspect_ratio: self.dst_sar,
        };
        Ok(())
    }

    fn transform_geometry(&self, input: FilterGeometry) -> FilterGeometry {
        // vf_scale.c config_props(): unset w/h default to the input size, and
        // the output SAR is the DAR-preserving recomputation unless the graph
        // explicitly negotiated a target SAR (FFmpeg's reset_sar case).
        let width = self.dst_width.or(input.width);
        let height = self.dst_height.or(input.height);
        FilterGeometry {
            width,
            height,
            sample_aspect_ratio: match self.dst_sar {
                Some(sar) => Some(sar),
                None => Self::output_sar(
                    input.sample_aspect_ratio,
                    input.width,
                    input.height,
                    width,
                    height,
                ),
            },
        }
    }

    fn filter_frame(&mut self, frame: Frame) -> Result<Vec<Frame>> {
        let mut frame = frame;
        let (in_w, in_h, in_sar) = {
            let video = frame.video().ok_or(Error::InvalidData)?;
            (video.width, video.height, video.sample_aspect_ratio)
        };

        // Resize first, in yuv420p (the only format the swscale port scales),
        // then convert to the negotiated format. Packed formats that cannot
        // reach yuv420p (e.g. RGBA coming out of a format-converting scale)
        // use the packed bilinear fallback instead of failing negotiation.
        let target = match (self.dst_width, self.dst_height) {
            (None, None) => None,
            (width, height) => Some((width.unwrap_or(in_w), height.unwrap_or(in_h))),
        };
        if let Some((target_w, target_h)) = target
            && (target_w, target_h) != (in_w, in_h)
        {
            let source_format = frame.video().ok_or(Error::InvalidData)?.format;
            let odd_dims = !in_w.is_multiple_of(2)
                || !in_h.is_multiple_of(2)
                || !target_w.is_multiple_of(2)
                || !target_h.is_multiple_of(2);
            let can_use_420 =
                !odd_dims && can_convert_pixel_format(source_format, PixelFormat::Yuv420p);
            if matches!(source_format, PixelFormat::Yuvj422p | PixelFormat::Yuv422p) {
                // Scale all 4:2:2 frames directly, not just odd dimensions.
                // The 4:2:0 intermediate rejects odd dimensions, subsamples
                // vertical chroma on even dimensions, and loses chroma on the
                // way back. Scaling the 4:2:2 planes directly (clamping the
                // unpaired chroma column on odd widths) keeps 4:2:2 chroma
                // intact before converting to `back`.
                frame = scale_planar_422_bilinear(&frame, target_w, target_h)?;
                let back = self.dst_format.unwrap_or(source_format);
                if back != source_format {
                    frame = oxmpeg_scale::convert_frame(&frame, back)?;
                }
            } else if matches!(source_format, PixelFormat::Yuvj444p | PixelFormat::Yuv444p) {
                // Scale 4:4:4 frames directly. The 4:2:0 intermediate subsamples
                // full-resolution chroma and loses chroma on the way back, so
                // even-dimension 4:4:4 resizes must stay in 4:4:4.
                frame = scale_planar_444_bilinear(&frame, target_w, target_h)?;
                let back = self.dst_format.unwrap_or(source_format);
                if back != source_format {
                    frame = oxmpeg_scale::convert_frame(&frame, back)?;
                }
            } else if source_format != PixelFormat::Yuv420p && can_use_420 {
                frame = oxmpeg_scale::convert_frame(&frame, PixelFormat::Yuv420p)?;
                frame = oxmpeg_filter_scale::scale_frame(&frame, target_w, target_h)?;
                let back = self.dst_format.unwrap_or(source_format);
                frame = oxmpeg_scale::convert_frame(&frame, back)?;
            } else if source_format != PixelFormat::Yuv420p {
                let packed = matches!(
                    source_format,
                    PixelFormat::Rgb24
                        | PixelFormat::Bgr24
                        | PixelFormat::Rgba
                        | PixelFormat::Bgra
                        | PixelFormat::Argb
                );
                if packed {
                    frame = scale_packed_bilinear(&frame, target_w, target_h)?;
                } else {
                    // Planar YUV with no 4:2:0 route: convert to a packed RGB
                    // hub, resize there, then convert to the negotiated output.
                    let back = self.dst_format.unwrap_or(source_format);
                    let hub = pick_packed_hub(source_format, back)?;
                    frame = oxmpeg_scale::convert_frame(&frame, hub)?;
                    frame = scale_packed_bilinear(&frame, target_w, target_h)?;
                    if back != hub {
                        frame = oxmpeg_scale::convert_frame(&frame, back)?;
                    }
                }
            } else {
                frame = oxmpeg_filter_scale::scale_frame(&frame, target_w, target_h)?;
            }
        }

        if let Some(dst) = self.dst_format {
            let video = frame.video().ok_or(Error::InvalidData)?;
            if video.format != dst {
                frame = oxmpeg_scale::convert_frame(&frame, dst)?;
            }
        }

        let (out_w, out_h) = {
            let video = frame.video().ok_or(Error::InvalidData)?;
            (video.width, video.height)
        };
        // vf_scale.c filter_frame(): av_reduce(&out->sar.num, &out->sar.den,
        // in->sar.num * outlink->h * link->w, in->sar.den * outlink->w * link->h, INT_MAX)
        // with `link` the input link. An explicitly negotiated SAR wins.
        let sar = self.dst_sar.or_else(|| {
            Self::output_sar(
                Some(in_sar),
                Some(in_w),
                Some(in_h),
                Some(out_w),
                Some(out_h),
            )
        });
        if let Some(sar) = sar
            && let Some(video) = frame.video_mut()
        {
            video.sample_aspect_ratio = sar;
        }
        Ok(vec![frame])
    }
}

/// Pick a packed RGB format that can be resized by [`scale_packed_bilinear`]
/// and that bridges `src -> hub -> dst`.
fn pick_packed_hub(src: PixelFormat, dst: PixelFormat) -> Result<PixelFormat> {
    const HUBS: [PixelFormat; 5] = [
        PixelFormat::Rgba,
        PixelFormat::Bgra,
        PixelFormat::Argb,
        PixelFormat::Rgb24,
        PixelFormat::Bgr24,
    ];
    if HUBS.contains(&dst) && oxmpeg_scale::conversion_path(src, dst).is_some() {
        return Ok(dst);
    }
    for hub in HUBS {
        if oxmpeg_scale::conversion_path(src, hub).is_some()
            && (hub == dst || oxmpeg_scale::conversion_path(hub, dst).is_some())
        {
            return Ok(hub);
        }
    }
    Err(Error::InvalidArgument)
}

/// Bilinear resize for planar 4:2:2 YUV (full-range JPEG or limited-range).
///
/// The swscale port in `oxmpeg-filter-scale` only handles planar 8-bit
/// yuv420p, and the 4:2:0 intermediate rejects odd dimensions. 4:2:2 frames
/// (notably odd-width JPEG decodes) are resized per plane here so the frame
/// stays in 4:2:2 without a lossy 4:2:0 round trip.
fn scale_planar_422_bilinear(frame: &Frame, dst_w: u32, dst_h: u32) -> Result<Frame> {
    let video = frame.video().ok_or(Error::InvalidData)?;
    if !matches!(video.format, PixelFormat::Yuvj422p | PixelFormat::Yuv422p)
        || video.planes.len() < 3
    {
        return Err(Error::InvalidArgument);
    }
    let src_w = video.width as usize;
    let src_h = video.height as usize;
    let out_w = dst_w as usize;
    let out_h = dst_h as usize;
    if src_w == 0 || src_h == 0 || out_w == 0 || out_h == 0 {
        return Err(Error::InvalidData);
    }
    let src_cw = src_w.div_ceil(2);
    let dst_cw = out_w.div_ceil(2);

    let read_plane = |plane: &FramePlane, w: usize, h: usize| -> Result<Vec<u8>> {
        let data = plane.buffer.data();
        let offset = plane.offset;
        if offset > data.len() {
            return Err(Error::InvalidData);
        }
        let src = &data[offset..];
        let stride = plane.linesize;
        let min_len = (h - 1) * stride + w;
        if stride < w || src.len() < min_len {
            return Err(Error::InvalidData);
        }
        let mut out = Vec::with_capacity(w * h);
        for row in 0..h {
            out.extend_from_slice(&src[row * stride..row * stride + w]);
        }
        Ok(out)
    };

    let scale_plane = |src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize| -> Vec<u8> {
        let mut out = vec![0u8; dw * dh];
        let x_scale = sw as f64 / dw as f64;
        let y_scale = sh as f64 / dh as f64;
        for dy in 0..dh {
            let sy = ((dy as f64 + 0.5) * y_scale - 0.5).clamp(0.0, (sh - 1) as f64);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let wy = sy - y0 as f64;
            for dx in 0..dw {
                let sx = ((dx as f64 + 0.5) * x_scale - 0.5).clamp(0.0, (sw - 1) as f64);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(sw - 1);
                let wx = sx - x0 as f64;
                let p00 = src[y0 * sw + x0] as f64;
                let p01 = src[y0 * sw + x1] as f64;
                let p10 = src[y1 * sw + x0] as f64;
                let p11 = src[y1 * sw + x1] as f64;
                let top = p00 * (1.0 - wx) + p01 * wx;
                let bottom = p10 * (1.0 - wx) + p11 * wx;
                out[dy * dw + dx] =
                    (top * (1.0 - wy) + bottom * wy).round().clamp(0.0, 255.0) as u8;
            }
        }
        out
    };

    let y = read_plane(&video.planes[0], src_w, src_h)?;
    let u = read_plane(&video.planes[1], src_cw, src_h)?;
    let v = read_plane(&video.planes[2], src_cw, src_h)?;
    let dy = scale_plane(&y, src_w, src_h, out_w, out_h);
    let du = scale_plane(&u, src_cw, src_h, dst_cw, out_h);
    let dv = scale_plane(&v, src_cw, src_h, dst_cw, out_h);

    let dst_video = VideoFrameData {
        planes: vec![
            FramePlane {
                buffer: Buffer::from_slice(&dy),
                offset: 0,
                linesize: out_w,
            },
            FramePlane {
                buffer: Buffer::from_slice(&du),
                offset: 0,
                linesize: dst_cw,
            },
            FramePlane {
                buffer: Buffer::from_slice(&dv),
                offset: 0,
                linesize: dst_cw,
            },
        ],
        width: dst_w,
        height: dst_h,
        format: video.format,
        picture_type: video.picture_type,
        color_range: video.color_range,
        color_space: video.color_space,
        color_primaries: video.color_primaries,
        color_trc: video.color_trc,
        chroma_location: video.chroma_location,
        sample_aspect_ratio: video.sample_aspect_ratio,
        crop_top: video.crop_top,
        crop_bottom: video.crop_bottom,
        crop_left: video.crop_left,
        crop_right: video.crop_right,
    };
    let mut result = frame.clone();
    result.data = FrameData::Video(dst_video);
    Ok(result)
}

/// Bilinear resize for planar 4:4:4 YUV (full-range JPEG or limited-range).
///
/// Same bilinear kernel as [`scale_planar_422_bilinear`], but chroma is
/// full-resolution (same dimensions as luma). Scaling stays in 4:4:4 to
/// avoid the 4:2:0 intermediate, which would both lose vertical chroma
/// resolution and fail to convert back.
fn scale_planar_444_bilinear(frame: &Frame, dst_w: u32, dst_h: u32) -> Result<Frame> {
    let video = frame.video().ok_or(Error::InvalidData)?;
    if !matches!(video.format, PixelFormat::Yuvj444p | PixelFormat::Yuv444p)
        || video.planes.len() < 3
    {
        return Err(Error::InvalidArgument);
    }
    let src_w = video.width as usize;
    let src_h = video.height as usize;
    let out_w = dst_w as usize;
    let out_h = dst_h as usize;
    if src_w == 0 || src_h == 0 || out_w == 0 || out_h == 0 {
        return Err(Error::InvalidData);
    }

    let read_plane = |plane: &FramePlane, w: usize, h: usize| -> Result<Vec<u8>> {
        let data = plane.buffer.data();
        let offset = plane.offset;
        if offset > data.len() {
            return Err(Error::InvalidData);
        }
        let src = &data[offset..];
        let stride = plane.linesize;
        let min_len = (h - 1) * stride + w;
        if stride < w || src.len() < min_len {
            return Err(Error::InvalidData);
        }
        let mut out = Vec::with_capacity(w * h);
        for row in 0..h {
            out.extend_from_slice(&src[row * stride..row * stride + w]);
        }
        Ok(out)
    };

    let scale_plane = |src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize| -> Vec<u8> {
        let mut out = vec![0u8; dw * dh];
        let x_scale = sw as f64 / dw as f64;
        let y_scale = sh as f64 / dh as f64;
        for dy in 0..dh {
            let sy = ((dy as f64 + 0.5) * y_scale - 0.5).clamp(0.0, (sh - 1) as f64);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let wy = sy - y0 as f64;
            for dx in 0..dw {
                let sx = ((dx as f64 + 0.5) * x_scale - 0.5).clamp(0.0, (sw - 1) as f64);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(sw - 1);
                let wx = sx - x0 as f64;
                let p00 = src[y0 * sw + x0] as f64;
                let p01 = src[y0 * sw + x1] as f64;
                let p10 = src[y1 * sw + x0] as f64;
                let p11 = src[y1 * sw + x1] as f64;
                let top = p00 * (1.0 - wx) + p01 * wx;
                let bottom = p10 * (1.0 - wx) + p11 * wx;
                out[dy * dw + dx] =
                    (top * (1.0 - wy) + bottom * wy).round().clamp(0.0, 255.0) as u8;
            }
        }
        out
    };

    let y = read_plane(&video.planes[0], src_w, src_h)?;
    let u = read_plane(&video.planes[1], src_w, src_h)?;
    let v = read_plane(&video.planes[2], src_w, src_h)?;
    let dy = scale_plane(&y, src_w, src_h, out_w, out_h);
    let du = scale_plane(&u, src_w, src_h, out_w, out_h);
    let dv = scale_plane(&v, src_w, src_h, out_w, out_h);

    let dst_video = VideoFrameData {
        planes: vec![
            FramePlane {
                buffer: Buffer::from_slice(&dy),
                offset: 0,
                linesize: out_w,
            },
            FramePlane {
                buffer: Buffer::from_slice(&du),
                offset: 0,
                linesize: out_w,
            },
            FramePlane {
                buffer: Buffer::from_slice(&dv),
                offset: 0,
                linesize: out_w,
            },
        ],
        width: dst_w,
        height: dst_h,
        format: video.format,
        picture_type: video.picture_type,
        color_range: video.color_range,
        color_space: video.color_space,
        color_primaries: video.color_primaries,
        color_trc: video.color_trc,
        chroma_location: video.chroma_location,
        sample_aspect_ratio: video.sample_aspect_ratio,
        crop_top: video.crop_top,
        crop_bottom: video.crop_bottom,
        crop_left: video.crop_left,
        crop_right: video.crop_right,
    };
    let mut result = frame.clone();
    result.data = FrameData::Video(dst_video);
    Ok(result)
}

/// Bilinear resize fallback for packed 3/4-byte pixel formats.
///
/// The swscale port in `oxmpeg-filter-scale` only handles planar 8-bit
/// yuv420p. Frames already converted to packed RGB(A) (for instance by an
/// explicit `scale=format=rgba` feeding an auto-inserted scaler) cannot reach
/// yuv420p through `oxmpeg-scale`, so they are resized directly here.
/// Pixel values are interpolated per channel with edge clamping; this path is
/// not intended to be bit-exact with swscale's bicubic RGB path.
fn scale_packed_bilinear(frame: &Frame, dst_w: u32, dst_h: u32) -> Result<Frame> {
    let video = frame.video().ok_or(Error::InvalidData)?;
    let bytes_per_pixel = match video.format {
        PixelFormat::Rgb24 | PixelFormat::Bgr24 => 3usize,
        PixelFormat::Rgba | PixelFormat::Bgra | PixelFormat::Argb => 4usize,
        _ => return Err(Error::InvalidArgument),
    };
    let src_w = video.width as usize;
    let src_h = video.height as usize;
    let out_w = dst_w as usize;
    let out_h = dst_h as usize;
    if video.planes.is_empty() || src_w == 0 || src_h == 0 || out_w == 0 || out_h == 0 {
        return Err(Error::InvalidData);
    }
    let data = video.planes[0].buffer.data();
    let offset = video.planes[0].offset;
    if offset >= data.len() {
        return Err(Error::InvalidData);
    }
    let src = &data[offset..];
    let stride = video.planes[0].linesize;
    let min_len = (src_h - 1) * stride + src_w * bytes_per_pixel;
    if stride < src_w * bytes_per_pixel || src.len() < min_len {
        return Err(Error::InvalidData);
    }
    let mut out = vec![0u8; out_w * out_h * bytes_per_pixel];
    let x_scale = src_w as f64 / out_w as f64;
    let y_scale = src_h as f64 / out_h as f64;
    for dy in 0..out_h {
        let sy = ((dy as f64 + 0.5) * y_scale - 0.5).clamp(0.0, (src_h - 1) as f64);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = sy - y0 as f64;
        for dx in 0..out_w {
            let sx = ((dx as f64 + 0.5) * x_scale - 0.5).clamp(0.0, (src_w - 1) as f64);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = sx - x0 as f64;
            for ch in 0..bytes_per_pixel {
                let p00 = src[y0 * stride + x0 * bytes_per_pixel + ch] as f64;
                let p01 = src[y0 * stride + x1 * bytes_per_pixel + ch] as f64;
                let p10 = src[y1 * stride + x0 * bytes_per_pixel + ch] as f64;
                let p11 = src[y1 * stride + x1 * bytes_per_pixel + ch] as f64;
                let top = p00 * (1.0 - wx) + p01 * wx;
                let bottom = p10 * (1.0 - wx) + p11 * wx;
                out[(dy * out_w + dx) * bytes_per_pixel + ch] =
                    (top * (1.0 - wy) + bottom * wy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    let dst_video = VideoFrameData {
        planes: vec![FramePlane {
            buffer: Buffer::from_slice(&out),
            offset: 0,
            linesize: out_w * bytes_per_pixel,
        }],
        width: dst_w,
        height: dst_h,
        format: video.format,
        picture_type: video.picture_type,
        color_range: video.color_range,
        color_space: video.color_space,
        color_primaries: video.color_primaries,
        color_trc: video.color_trc,
        chroma_location: video.chroma_location,
        sample_aspect_ratio: video.sample_aspect_ratio,
        crop_top: video.crop_top,
        crop_bottom: video.crop_bottom,
        crop_left: video.crop_left,
        crop_right: video.crop_right,
    };
    let mut result = frame.clone();
    result.data = FrameData::Video(dst_video);
    Ok(result)
}

// ---------------------------------------------------------------------------
// aresample
// ---------------------------------------------------------------------------

/// Audio converter, the filter auto-inserted for sample formats, sample rates
/// and channel layouts.
///
/// Sample-rate conversion uses `oxmpeg-resample`; timestamps are rescaled to
/// the output rate and channel-layout conversion is not implemented yet.
pub(crate) struct AResampleFilter {
    dst_format: Option<SampleFormat>,
    /// Sample rate expected downstream, from the destination link's time base.
    dst_rate: Option<u32>,
    resampler: Option<Resampler>,
    /// Format/layout/rate of the last input, used to emit the resampler tail.
    last_input: Option<AudioTailInfo>,
}

#[derive(Clone)]
struct AudioTailInfo {
    format: SampleFormat,
    sample_rate: u32,
    channels: usize,
    pts: i64,
}

impl AResampleFilter {
    pub(crate) fn new(dst_format: Option<SampleFormat>, dst_rate: Option<u32>) -> Self {
        Self {
            dst_format,
            dst_rate,
            resampler: None,
            last_input: None,
        }
    }

    fn resample(&mut self, frame: &Frame, dst_rate: u32) -> Result<Option<Frame>> {
        let audio = frame.audio().ok_or(Error::InvalidData)?;
        let in_rate = audio.sample_rate;
        let channels = channel_count(audio);
        let interleaved = read_interleaved_f32(audio)?;
        self.last_input = Some(AudioTailInfo {
            format: audio.format,
            sample_rate: in_rate,
            channels,
            pts: frame.pts,
        });
        let resampler = match &mut self.resampler {
            Some(resampler)
                if resampler.from_rate() == in_rate && resampler.to_rate() == dst_rate =>
            {
                resampler
            }
            _ => self.resampler.insert(Resampler::new(
                in_rate,
                dst_rate,
                channels,
                Quality::Normal,
            )?),
        };
        let out = resampler.process(&interleaved)?;
        if out.is_empty() {
            // rubato buffers until a full chunk is available; the tail is
            // emitted by `flush()`.
            return Ok(None);
        }
        let mut converted = frame.clone();
        let planes = write_interleaved_f32(&out, audio.format, channels);
        let nb_samples = u32::try_from(out.len() / channels).map_err(|_| Error::InvalidData)?;
        let mut data = audio.clone();
        data.planes = planes;
        data.nb_samples = nb_samples;
        data.sample_rate = dst_rate;
        converted.data = FrameData::Audio(data);
        // The frame now holds `dst_rate` samples per second, so its timestamps
        // must move to the new time base, like FFmpeg's aresample does with
        // av_rescale_q(pts, in_link->time_base, out_link->time_base).
        converted.pts = rescale_rate(frame.pts, in_rate, dst_rate);
        converted.duration = rescale_rate(frame.duration, in_rate, dst_rate);
        Ok(Some(converted))
    }
}

/// Rescale a timestamp expressed in samples of `from_rate` to `to_rate`.
///
/// `NOPTS_VALUE` and zero durations stay untouched; the same rate is identity.
fn rescale_rate(ts: i64, from_rate: u32, to_rate: u32) -> i64 {
    if ts == oxmpeg_core::timestamp::NOPTS_VALUE
        || from_rate == 0
        || to_rate == 0
        || from_rate == to_rate
    {
        return ts;
    }
    oxmpeg_core::rational::rescale_q(
        ts,
        oxmpeg_core::rational::Rational::new(1, i32::try_from(from_rate).unwrap_or(i32::MAX)),
        oxmpeg_core::rational::Rational::new(1, i32::try_from(to_rate).unwrap_or(i32::MAX)),
    )
}

impl Filter for AResampleFilter {
    fn descriptor(&self) -> &FilterDescriptor {
        &ARESAMPLE_DESC
    }

    fn activate(&mut self) -> Result<()> {
        Ok(())
    }

    fn query_formats(&self, cfg: &mut FormatsConfig) -> Result<()> {
        let all = FilterFormats::from_samples(ALL_SAMPLE_FORMATS.iter().copied());
        cfg.inputs[0].formats = all.clone();
        cfg.outputs[0].formats = match self.dst_format {
            Some(dst) => FilterFormats::from_samples([dst]),
            None => all,
        };
        Ok(())
    }

    fn filter_frame(&mut self, frame: Frame) -> Result<Vec<Frame>> {
        if !frame.is_audio() {
            return Err(Error::InvalidData);
        }
        let mut current = frame;
        if let Some(rate) = self.dst_rate {
            let in_rate = current.audio().ok_or(Error::InvalidData)?.sample_rate;
            if in_rate != rate {
                match self.resample(&current, rate)? {
                    Some(resampled) => current = resampled,
                    // The frame was consumed into the resampler's input
                    // buffer; its samples come out through `flush()`.
                    None => return Ok(Vec::new()),
                }
            }
        }
        let Some(dst) = self.dst_format else {
            return Ok(vec![current]);
        };
        let audio = current.audio().ok_or(Error::InvalidData)?;
        if audio.format == dst {
            return Ok(vec![current]);
        }
        Ok(vec![convert_audio_format(&current, dst)?])
    }

    fn flush(&mut self) -> Result<Vec<Frame>> {
        let Some(resampler) = &mut self.resampler else {
            return Ok(Vec::new());
        };
        let tail = resampler.flush()?;
        let Some(info) = self.last_input.clone() else {
            return Ok(Vec::new());
        };
        if tail.is_empty() {
            return Ok(Vec::new());
        }
        let mut frame = Frame::new_audio(
            0,
            info.format,
            info.sample_rate,
            oxmpeg_core::channel_layout::ChannelLayout::unspec(info.channels as i32),
        );
        frame.pts = rescale_rate(info.pts, info.sample_rate, resampler.to_rate());
        let planes = write_interleaved_f32(&tail, info.format, info.channels);
        let nb_samples =
            u32::try_from(tail.len() / info.channels).map_err(|_| Error::InvalidData)?;
        if let Some(audio) = frame.audio_mut() {
            audio.planes = planes;
            audio.nb_samples = nb_samples;
            audio.sample_rate = resampler.to_rate();
        }
        // The tail is routed downstream like any other frame, so it must
        // already be in the format negotiated on this converter's output pad.
        if let Some(dst) = self.dst_format
            && frame.audio().is_some_and(|audio| audio.format != dst)
        {
            frame = convert_audio_format(&frame, dst)?;
        }
        Ok(vec![frame])
    }
}

/// Number of channels of an audio frame.
fn channel_count(audio: &AudioFrameData) -> usize {
    if audio.channel_layout.nb_channels > 0 {
        return audio.channel_layout.nb_channels as usize;
    }
    if audio.format.is_planar() {
        audio.planes.len().max(1)
    } else {
        1
    }
}

/// Byte slice of one audio plane, honoring the plane offset and stride.
fn plane_bytes(plane: &FramePlane, len: usize) -> Result<&[u8]> {
    let start = plane.offset;
    let end = start.checked_add(len).ok_or(Error::InvalidData)?;
    plane
        .buffer
        .data()
        .get(start..end)
        .ok_or(Error::InvalidData)
}

/// Read one packed sample as normalized f32, matching the normalization used
/// by `oxmpeg_core::sample_format::convert_samples`.
fn read_sample_f32(bytes: &[u8], format: SampleFormat) -> f32 {
    let packed = format.packed();
    match packed {
        SampleFormat::U8 => (bytes[0] as i8) as f32 / 128.0,
        SampleFormat::S16 => i16::from_ne_bytes([bytes[0], bytes[1]]) as f32 / 32768.0,
        SampleFormat::S32 => {
            i32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f32 / 2147483648.0
        }
        SampleFormat::S64 => {
            i64::from_ne_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]) as f32
                / 9223372036854775808.0
        }
        SampleFormat::Flt => f32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        SampleFormat::Dbl => f64::from_ne_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]) as f32,
        _ => 0.0,
    }
}

/// Append one normalized f32 sample in the target format, matching the
/// rounding of `oxmpeg_core::sample_format`'s float writer.
fn push_sample_f32(value: f32, format: SampleFormat, out: &mut Vec<u8>) {
    let value = value as f64;
    match format.packed() {
        SampleFormat::U8 => out.push((value * 128.0 + 128.0).round().clamp(0.0, 255.0) as u8),
        SampleFormat::S16 => out.extend_from_slice(
            &((value * 32768.0).round().clamp(-32768.0, 32767.0) as i16).to_ne_bytes(),
        ),
        SampleFormat::S32 => out.extend_from_slice(
            &((value * 2147483648.0)
                .round()
                .clamp(-2147483648.0, 2147483647.0) as i32)
                .to_ne_bytes(),
        ),
        SampleFormat::S64 => {
            let x = (value * 9223372036854775808.0).round();
            out.extend_from_slice(
                &(x.clamp(-9223372036854775808.0, 9223372036854775807.0) as i64).to_ne_bytes(),
            );
        }
        SampleFormat::Flt => out.extend_from_slice(&(value as f32).to_ne_bytes()),
        SampleFormat::Dbl => out.extend_from_slice(&value.to_ne_bytes()),
        _ => {}
    }
}

/// Deinterleave a frame into interleaved f32 samples.
fn read_interleaved_f32(audio: &AudioFrameData) -> Result<Vec<f32>> {
    let format = audio.format;
    let bytes = format.bytes_per_sample();
    if bytes == 0 {
        return Err(Error::InvalidArgument);
    }
    let channels = channel_count(audio);
    let nb_samples = audio.nb_samples as usize;
    let mut out = Vec::with_capacity(nb_samples * channels);
    for sample in 0..nb_samples {
        for channel in 0..channels {
            let plane_index = if format.is_planar() { channel } else { 0 };
            let plane = audio.planes.get(plane_index).ok_or(Error::InvalidData)?;
            let sample_index = if format.is_planar() {
                sample
            } else {
                sample * channels + channel
            };
            let offset = sample_index * bytes;
            let data = plane_bytes(plane, offset + bytes)?;
            out.push(read_sample_f32(&data[offset..], format));
        }
    }
    Ok(out)
}

/// Build planes for interleaved f32 samples in the target format.
fn write_interleaved_f32(
    samples: &[f32],
    format: SampleFormat,
    channels: usize,
) -> Vec<FramePlane> {
    let bytes = format.bytes_per_sample();
    let nb_samples = samples.len() / channels;
    if format.is_planar() {
        (0..channels)
            .map(|channel| {
                let mut data = Vec::with_capacity(nb_samples * bytes);
                for sample in 0..nb_samples {
                    push_sample_f32(samples[sample * channels + channel], format, &mut data);
                }
                FramePlane {
                    buffer: Buffer::from_slice(&data),
                    offset: 0,
                    linesize: data.len(),
                }
            })
            .collect()
    } else {
        let mut data = Vec::with_capacity(samples.len() * bytes);
        for &sample in samples {
            push_sample_f32(sample, format, &mut data);
        }
        vec![FramePlane {
            buffer: Buffer::from_slice(&data),
            offset: 0,
            linesize: data.len(),
        }]
    }
}

/// Convert an audio frame's sample format (and only that) using
/// [`convert_samples`], including planar <-> packed layout changes.
fn convert_audio_format(frame: &Frame, dst: SampleFormat) -> Result<Frame> {
    let audio = frame.audio().ok_or(Error::InvalidData)?;
    let src = audio.format;
    let channels = channel_count(audio);
    let nb_samples = audio.nb_samples as usize;
    let in_bytes = src.bytes_per_sample();
    let out_bytes = dst.bytes_per_sample();
    if in_bytes == 0 || out_bytes == 0 {
        return Err(Error::InvalidArgument);
    }

    let planes: Vec<FramePlane> = if src.is_planar() == dst.is_planar() {
        let per_plane = if src.is_planar() {
            nb_samples * in_bytes
        } else {
            nb_samples * channels * in_bytes
        };
        audio
            .planes
            .iter()
            .map(|plane| {
                let converted = convert_samples(plane_bytes(plane, per_plane)?, src, dst);
                Ok(FramePlane {
                    buffer: Buffer::from_slice(&converted),
                    offset: 0,
                    linesize: converted.len(),
                })
            })
            .collect::<Result<_>>()?
    } else if src.is_planar() {
        // planar -> packed: convert each channel, then interleave.
        let per_plane = nb_samples * in_bytes;
        let converted: Vec<Vec<u8>> = audio
            .planes
            .iter()
            .map(|plane| Ok(convert_samples(plane_bytes(plane, per_plane)?, src, dst)))
            .collect::<Result<_>>()?;
        let mut data = vec![0u8; nb_samples * channels * out_bytes];
        for sample in 0..nb_samples {
            for channel in 0..channels {
                let offset = (sample * channels + channel) * out_bytes;
                data[offset..offset + out_bytes].copy_from_slice(
                    &converted[channel][sample * out_bytes..(sample + 1) * out_bytes],
                );
            }
        }
        vec![FramePlane {
            buffer: Buffer::from_slice(&data),
            offset: 0,
            linesize: data.len(),
        }]
    } else {
        // packed -> planar: convert once, then deinterleave.
        let plane = audio.planes.first().ok_or(Error::InvalidData)?;
        let converted = convert_samples(
            plane_bytes(plane, nb_samples * channels * in_bytes)?,
            src,
            dst,
        );
        (0..channels)
            .map(|channel| {
                let mut data = Vec::with_capacity(nb_samples * out_bytes);
                for sample in 0..nb_samples {
                    let offset = (sample * channels + channel) * out_bytes;
                    data.extend_from_slice(&converted[offset..offset + out_bytes]);
                }
                FramePlane {
                    buffer: Buffer::from_slice(&data),
                    offset: 0,
                    linesize: data.len(),
                }
            })
            .collect()
    };

    let mut out = frame.clone();
    let mut data = audio.clone();
    data.planes = planes;
    data.format = dst;
    out.data = FrameData::Audio(data);
    Ok(out)
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

struct ScaleFactory;

impl FilterFactory for ScaleFactory {
    fn descriptor(&self) -> &FilterDescriptor {
        &SCALE_DESC
    }

    fn create(&self) -> Result<Box<dyn Filter>> {
        Ok(Box::new(ScaleFilter::new(None, None, None, None)))
    }

    /// Options of FFmpeg's `scale` (`libavfilter/vf_scale.c`): `format` is
    /// the output pixel format, `w`/`h` the output size. The CLI appends
    /// `format` to pin the encoder format.
    fn create_with_options(&self, options: &[(&str, &str)]) -> Result<Box<dyn Filter>> {
        let mut dst_format = None;
        let mut dst_width = None;
        let mut dst_height = None;
        for (key, value) in options {
            match *key {
                "format" | "pix_fmt" | "pix_fmts" => {
                    dst_format = Some(PixelFormat::from_name(value).ok_or_else(|| {
                        Error::Other(format!("Invalid pixel format '{value}' for scale"))
                    })?);
                }
                "w" | "width" => {
                    dst_width =
                        Some(value.parse::<u32>().map_err(|_| {
                            Error::Other(format!("Invalid width '{value}' for scale"))
                        })?);
                }
                "h" | "height" => {
                    dst_height = Some(value.parse::<u32>().map_err(|_| {
                        Error::Other(format!("Invalid height '{value}' for scale"))
                    })?);
                }
                other => {
                    return Err(Error::Other(format!("Unrecognized scale option '{other}'")));
                }
            }
        }
        Ok(Box::new(ScaleFilter::new(
            dst_format, dst_width, dst_height, None,
        )))
    }
}

inventory::submit!(&ScaleFactory as &dyn FilterFactory);

struct AResampleFactory;

impl FilterFactory for AResampleFactory {
    fn descriptor(&self) -> &FilterDescriptor {
        &ARESAMPLE_DESC
    }

    fn create(&self) -> Result<Box<dyn Filter>> {
        Ok(Box::new(AResampleFilter::new(None, None)))
    }

    /// Options of FFmpeg's `aresample` (`libavfilter/af_aresample.c`): `osr`
    /// selects the output sample rate, `osf` the output sample format.
    fn create_with_options(&self, options: &[(&str, &str)]) -> Result<Box<dyn Filter>> {
        let mut dst_format = None;
        let mut dst_rate = None;
        for (key, value) in options {
            match *key {
                "osr" | "out_sample_rate" => {
                    dst_rate = Some(value.parse::<u32>().map_err(|_| {
                        Error::Other(format!("Invalid sample rate '{value}' for aresample"))
                    })?);
                }
                "osf" | "out_sample_fmt" => {
                    dst_format = Some(SampleFormat::from_name(value).ok_or_else(|| {
                        Error::Other(format!("Invalid sample format '{value}' for aresample"))
                    })?);
                }
                other => {
                    return Err(Error::Other(format!(
                        "Unrecognized aresample option '{other}'"
                    )));
                }
            }
        }
        Ok(Box::new(AResampleFilter::new(dst_format, dst_rate)))
    }
}

inventory::submit!(&AResampleFactory as &dyn FilterFactory);
