#![forbid(unsafe_code)]
//! `hue` and `eq` video filters, ported from FFmpeg's
//! `libavfilter/vf_hue.c` and `libavfilter/vf_eq.c`.
//!
//! Both filters keep the C implementations' integer LUT approach so the
//! output bytes match FFmpeg's:
//!
//! - [`Hue`] rotates the (U, V) chroma vector with the angle built from
//!   `lrint(sin(hue) * (1 << 16) * saturation)` /
//!   `lrint(cos(hue) * (1 << 16) * saturation)` and applies a 256x256 U/V
//!   pair LUT; brightness is a 256-entry luma LUT.
//! - [`Eq`] builds per-plane 256-entry LUTs from contrast/brightness/gamma
//!   (double math, truncated to 8 bits) and uses FFmpeg's integer
//!   `process_c` approximation whenever `gamma == 1` and `|contrast| < 7.9`.
//!
//! Options are constant numbers: FFmpeg's per-frame expression evaluation
//! (`t`, `n`, ...) is not implemented, so non-constant expressions are
//! rejected by the factories.

mod eq;

pub use eq::Eq;

// Re-exported so the FATE harness can reach the registry and format
// negotiation without adding a direct `oxmpeg-filter` dependency.
pub use oxmpeg_filter::Filter as RegisteredFilter;
pub use oxmpeg_filter::formats::{FilterFormat, FilterFormats, FormatsConfig, PadFormats};
pub use oxmpeg_filter::registry;
pub use oxmpeg_filter::registry::FilterFactory as RegisteredFilterFactory;

use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::Frame;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_filter::registry::FilterFactory;
use oxmpeg_filter::{
    Filter, FilterDescriptor, FilterFlags, FilterPadDescriptor, FilterPadDirection,
};

/// FFmpeg's `SAT_MIN_VAL` / `SAT_MAX_VAL` in `vf_hue.c`.
const SAT_MIN_VAL: f32 = -10.0;
const SAT_MAX_VAL: f32 = 10.0;

/// Geometry of the 8-bit planar formats handled by the two filters.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FormatInfo {
    /// log2_chroma_w: chroma width is luma width >> hsub.
    pub hsub: u32,
    /// log2_chroma_h: chroma height is luma height >> vsub.
    pub vsub: u32,
    /// Number of frame planes / pixel-format components.
    pub nb_components: usize,
}

/// Descriptor values used by `vf_hue.c` (`hsub`/`vsub`) and `vf_eq.c`
/// (`nb_components`).
///
/// `hue` advertises the three formats requested for this port
/// (`yuv420p`, `yuv422p`, `yuv444p`); `eq` additionally advertises
/// `gray8`, matching `pixel_fmts_eq` in `vf_eq.c`.
pub(crate) fn format_info(format: PixelFormat) -> Option<FormatInfo> {
    match format {
        PixelFormat::Yuv420p => Some(FormatInfo {
            hsub: 1,
            vsub: 1,
            nb_components: 3,
        }),
        PixelFormat::Yuv422p => Some(FormatInfo {
            hsub: 1,
            vsub: 0,
            nb_components: 3,
        }),
        PixelFormat::Yuv444p => Some(FormatInfo {
            hsub: 0,
            vsub: 0,
            nb_components: 3,
        }),
        PixelFormat::Gray8 => Some(FormatInfo {
            hsub: 0,
            vsub: 0,
            nb_components: 1,
        }),
        _ => None,
    }
}

/// `AV_CEIL_RSHIFT(a, b)`: ceil(a / 2^b) for non-negative a and small b.
pub(crate) fn ceil_rshift(value: usize, shift: u32) -> usize {
    (value + ((1usize << shift) - 1)) >> shift
}

/// Byte range of one row inside a plane buffer, with overflow checks.
pub(crate) fn row_range(
    offset: usize,
    linesize: usize,
    row: usize,
    width: usize,
) -> Result<std::ops::Range<usize>> {
    let start = offset
        .checked_add(row.checked_mul(linesize).ok_or(Error::InvalidData)?)
        .ok_or(Error::InvalidData)?;
    let end = start.checked_add(width).ok_or(Error::InvalidData)?;
    Ok(start..end)
}

/// `av_clip_uint8()` from `libavutil/common.h`.
pub(crate) fn av_clip_uint8(a: i32) -> u8 {
    if a & !255 != 0 {
        ((!a) >> 31) as u8
    } else {
        a as u8
    }
}

/// `av_clipf()` from `libavutil/common.h`: NaN passes through unchanged.
pub(crate) fn av_clipf(a: f64, amin: f64, amax: f64) -> f64 {
    // FFmpeg's av_clipf takes and returns `float`, so values round through
    // f32. That rounding is visible downstream (e.g. eq's brightness -0.2
    // becomes -0.2000000029, and (int)(100 * b + 100) is then 79, not 80).
    let a = a as f32;
    let amin = amin as f32;
    let amax = amax as f32;
    let clipped = if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    };
    clipped as f64
}

/// Parse a constant numeric option. FFmpeg's options are expression strings;
/// this port accepts the subset that is a plain number.
pub(crate) fn parse_f64_option(value: &str) -> Result<f64> {
    value
        .trim()
        .parse::<f64>()
        .map_err(|_| Error::InvalidArgument)
}

/// C `lrint()` on the default round-to-nearest-even mode.
fn lrint(x: f64) -> i32 {
    x.round_ties_even() as i32
}

// ---------------------------------------------------------------------------
// Descriptor / registration
// ---------------------------------------------------------------------------

static HUE_INPUTS: &[FilterPadDescriptor] = &[FilterPadDescriptor {
    name: "default",
    media_type: MediaType::Video,
    direction: FilterPadDirection::Input,
}];

static HUE_OUTPUTS: &[FilterPadDescriptor] = &[FilterPadDescriptor {
    name: "default",
    media_type: MediaType::Video,
    direction: FilterPadDirection::Output,
}];

static HUE_DESCRIPTOR: FilterDescriptor = FilterDescriptor {
    name: "hue",
    description: "Adjust the hue and saturation of the input video.",
    inputs: HUE_INPUTS,
    outputs: HUE_OUTPUTS,
    flags: FilterFlags::SUPPORT_TIMELINE_GENERIC,
};

/// `pix_fmts[]` from `vf_hue.c`, limited to the 8-bit planar formats this
/// port implements.
const HUE_SUPPORTED_FORMATS: &[PixelFormat] = &[
    PixelFormat::Yuv444p,
    PixelFormat::Yuv422p,
    PixelFormat::Yuv420p,
];

// ---------------------------------------------------------------------------
// Hue filter
// ---------------------------------------------------------------------------

/// The FFmpeg `hue` video filter.
#[derive(Debug)]
pub struct Hue {
    /// `h` option: hue angle in degrees (f32 like `HueContext::hue_deg`).
    hue_degrees: Option<f32>,
    /// `H` option: hue angle in radians (f32 like `HueContext::hue`).
    hue_radians: Option<f32>,
    /// `s` option.
    saturation: f32,
    /// `b` option.
    brightness: f32,
    hue_sin: i32,
    hue_cos: i32,
    lut_l: [u8; 256],
    lut_u: [u8; 256 * 256],
    lut_v: [u8; 256 * 256],
}

impl Hue {
    /// Create the filter with FFmpeg's defaults (`h=0`, `s=1`, `b=0`).
    pub fn new() -> Self {
        let mut hue = Self {
            hue_degrees: None,
            hue_radians: None,
            saturation: 1.0,
            brightness: 0.0,
            hue_sin: 0,
            hue_cos: 1 << 16,
            lut_l: [0; 256],
            lut_u: [0; 256 * 256],
            lut_v: [0; 256 * 256],
        };
        hue.update_luts();
        hue
    }

    /// Create the filter from FFmpeg option names (`h`, `s`, `H`, `b`).
    ///
    /// Like `av_opt_set()`, unknown names are rejected, and `init()` rejects
    /// specifying both `h` and `H`.
    pub fn with_options(options: &[(&str, &str)]) -> Result<Self> {
        let mut hue = Self::new();
        for &(key, value) in options {
            let value = parse_f64_option(value)? as f32;
            match key {
                "h" => hue.hue_degrees = Some(value),
                "s" => hue.saturation = value,
                "H" => hue.hue_radians = Some(value),
                "b" => hue.brightness = value,
                _ => return Err(Error::InvalidArgument),
            }
        }
        if hue.hue_degrees.is_some() && hue.hue_radians.is_some() {
            // "H and h options are incompatible and cannot be specified at
            // the same time" (vf_hue.c init()).
            return Err(Error::InvalidArgument);
        }
        hue.update_luts();
        Ok(hue)
    }

    /// Radians of the configured hue angle, computed exactly like
    /// `filter_frame()`: degrees are converted through a double expression
    /// and stored back into a float; `H` is already a float.
    fn hue_radians(&self) -> f32 {
        match (self.hue_degrees, self.hue_radians) {
            (Some(degrees), _) => (degrees as f64 * std::f64::consts::PI / 180.0) as f32,
            (None, Some(radians)) => radians,
            (None, None) => 0.0,
        }
    }

    /// Per-frame clamping, `compute_sin_and_cos()` and LUT creation. The
    /// options are constant, so this is done once when the filter is built.
    fn update_luts(&mut self) {
        // saturation uses av_clip() (an int function!) in the C source, so an
        // out-of-range value is truncated to int before being clamped.
        if self.saturation < SAT_MIN_VAL || self.saturation > SAT_MAX_VAL {
            self.saturation =
                (self.saturation as i32).clamp(SAT_MIN_VAL as i32, SAT_MAX_VAL as i32) as f32;
        }
        // brightness uses av_clipf(), which does not truncate.
        if self.brightness < -10.0 || self.brightness > 10.0 {
            self.brightness = av_clipf(self.brightness as f64, -10.0, 10.0) as f32;
        }

        let hue = self.hue_radians() as f64;
        let saturation = self.saturation as f64;
        self.hue_sin = lrint(hue.sin() * (1 << 16) as f64 * saturation);
        self.hue_cos = lrint(hue.cos() * (1 << 16) as f64 * saturation);

        self.create_luma_lut();
        self.create_chrominance_lut();
    }

    /// `create_luma_lut()`: `lut_l[i] = av_clip_uint8(i + b * 25.5)`, with the
    /// double-to-int conversion truncating toward zero.
    fn create_luma_lut(&mut self) {
        let b = self.brightness as f64;
        for (i, entry) in self.lut_l.iter_mut().enumerate() {
            *entry = av_clip_uint8((i as f64 + b * 25.5) as i32);
        }
    }

    /// `create_chrominance_lut()`: rotate the normalized (U, V) vector.
    fn create_chrominance_lut(&mut self) {
        let c = self.hue_cos;
        let s = self.hue_sin;
        for i in 0..256i32 {
            for j in 0..256i32 {
                // Normalize the components from range [16;240] to [-112;112].
                let u = i - 128;
                let v = j - 128;
                // (c * u) - (s * v), de-normalized and scaled back by >> 16.
                let new_u = c
                    .wrapping_mul(u)
                    .wrapping_sub(s.wrapping_mul(v))
                    .wrapping_add(1 << 15)
                    .wrapping_add(128 << 16)
                    >> 16;
                let new_v = s
                    .wrapping_mul(u)
                    .wrapping_add(c.wrapping_mul(v))
                    .wrapping_add(1 << 15)
                    .wrapping_add(128 << 16)
                    >> 16;
                let index = (i * 256 + j) as usize;
                self.lut_u[index] = av_clip_uint8(new_u);
                self.lut_v[index] = av_clip_uint8(new_v);
            }
        }
    }

    /// Apply the hue LUTs to one frame in place (`filter_frame()`).
    fn apply(&self, mut out: Frame) -> Result<Frame> {
        let (width, height, format) = {
            let video = out.video().ok_or(Error::InvalidData)?;
            (video.width as usize, video.height as usize, video.format)
        };
        let info = format_info(format).ok_or(Error::InvalidData)?;
        let chroma_w = ceil_rshift(width, info.hsub);
        let chroma_h = ceil_rshift(height, info.vsub);

        // Chroma: both planes are read together and written together, so
        // split the plane vector to hold two mutable borrows at once.
        {
            let video = out.video_mut().ok_or(Error::Bug)?;
            if video.planes.len() < 3 {
                return Err(Error::InvalidData);
            }
            let (head, tail) = video.planes.split_at_mut(2);
            let u_plane = &mut head[1];
            let v_plane = &mut tail[0];
            u_plane.buffer.make_writable();
            v_plane.buffer.make_writable();
            let u_offset = u_plane.offset;
            let v_offset = v_plane.offset;
            let u_linesize = u_plane.linesize;
            let v_linesize = v_plane.linesize;
            let u_buf = u_plane.buffer.data_mut();
            let v_buf = v_plane.buffer.data_mut();

            for row in 0..chroma_h {
                let u_row = u_buf
                    .get_mut(row_range(u_offset, u_linesize, row, chroma_w)?)
                    .ok_or(Error::InvalidData)?;
                let v_row = v_buf
                    .get_mut(row_range(v_offset, v_linesize, row, chroma_w)?)
                    .ok_or(Error::InvalidData)?;
                for x in 0..chroma_w {
                    let u = u_row[x];
                    let v = v_row[x];
                    let index = ((u as usize) << 8) | v as usize;
                    u_row[x] = self.lut_u[index];
                    v_row[x] = self.lut_v[index];
                }
            }
        }

        // Luma is only touched when brightness is non-zero, matching
        // `if (hue->brightness) apply_luma_lut(...)`.
        if self.brightness != 0.0 {
            let video = out.video_mut().ok_or(Error::Bug)?;
            let plane = video.planes.first_mut().ok_or(Error::InvalidData)?;
            plane.buffer.make_writable();
            let offset = plane.offset;
            let linesize = plane.linesize;
            let buf = plane.buffer.data_mut();
            for row in 0..height {
                let row = buf
                    .get_mut(row_range(offset, linesize, row, width)?)
                    .ok_or(Error::InvalidData)?;
                for pixel in row {
                    *pixel = self.lut_l[*pixel as usize];
                }
            }
        }

        Ok(out)
    }
}

impl Default for Hue {
    fn default() -> Self {
        Self::new()
    }
}

impl Filter for Hue {
    fn descriptor(&self) -> &FilterDescriptor {
        &HUE_DESCRIPTOR
    }

    fn activate(&mut self) -> Result<()> {
        Ok(())
    }

    fn query_formats(&self, cfg: &mut oxmpeg_filter::FormatsConfig) -> Result<()> {
        cfg.set_common_pixel_formats(HUE_SUPPORTED_FORMATS);
        Ok(())
    }

    fn filter_frame(&mut self, frame: Frame) -> Result<Vec<Frame>> {
        Ok(vec![self.apply(frame)?])
    }
}

struct HueFactory;

impl FilterFactory for HueFactory {
    fn descriptor(&self) -> &FilterDescriptor {
        &HUE_DESCRIPTOR
    }

    fn create(&self) -> Result<Box<dyn Filter>> {
        Ok(Box::new(Hue::new()))
    }

    fn create_with_options(&self, options: &[(&str, &str)]) -> Result<Box<dyn Filter>> {
        Ok(Box::new(Hue::with_options(options)?))
    }
}

inventory::submit!(&HueFactory as &dyn FilterFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_core::buffer::Buffer;
    use oxmpeg_core::frame::FramePlane;

    fn make_frame(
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

    fn plane(frame: &Frame, index: usize) -> Vec<u8> {
        let plane = &frame.video().unwrap().planes[index];
        plane.buffer.data()[plane.offset..].to_vec()
    }

    fn run(options: &[(&str, &str)], frame: Frame) -> Frame {
        let mut filter = Hue::with_options(options).unwrap();
        filter.activate().unwrap();
        let mut out = filter.filter_frame(frame).unwrap();
        assert_eq!(out.len(), 1);
        out.remove(0)
    }

    fn yuv420p_frame(y: &[u8], u: &[u8], v: &[u8]) -> Frame {
        make_frame(PixelFormat::Yuv420p, 4, 2, &[(y, 4), (u, 2), (v, 2)])
    }

    #[test]
    fn descriptor_matches_ffmpeg() {
        let filter = Hue::new();
        let desc = filter.descriptor();
        assert_eq!(desc.name, "hue");
        assert_eq!(
            desc.description,
            "Adjust the hue and saturation of the input video."
        );
        assert_eq!(desc.inputs.len(), 1);
        assert_eq!(desc.outputs.len(), 1);
        assert_eq!(desc.flags, FilterFlags::SUPPORT_TIMELINE_GENERIC);
    }

    #[test]
    fn identity_is_byte_identical() {
        let frame = yuv420p_frame(&[0, 1, 2, 3, 4, 5, 6, 7], &[0, 128], &[255, 64]);
        let out = run(&[], frame);
        assert_eq!(plane(&out, 0), vec![0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(plane(&out, 1), vec![0, 128]);
        assert_eq!(plane(&out, 2), vec![255, 64]);
    }

    #[test]
    fn saturation_zero_sets_neutral_chroma() {
        let frame = yuv420p_frame(&[10, 20, 30, 40, 50, 60, 70, 80], &[0, 255], &[0, 255]);
        let out = run(&[("s", "0")], frame);
        assert_eq!(plane(&out, 0), vec![10, 20, 30, 40, 50, 60, 70, 80]);
        assert_eq!(plane(&out, 1), vec![128, 128]);
        assert_eq!(plane(&out, 2), vec![128, 128]);
    }

    #[test]
    fn brightness_offsets_luma_by_25_for_one() {
        let frame = yuv420p_frame(&[0, 1, 128, 255, 0, 0, 0, 0], &[128, 128], &[128, 128]);
        let out = run(&[("b", "1")], frame);
        // (int)(i + 25.5) truncates: 0 -> 25, 255 -> 255 (clipped).
        assert_eq!(plane(&out, 0), vec![25, 26, 153, 255, 25, 25, 25, 25]);
        assert_eq!(plane(&out, 1), vec![128, 128]);
        assert_eq!(plane(&out, 2), vec![128, 128]);
    }

    #[test]
    fn h_and_capital_h_are_incompatible() {
        assert!(Hue::with_options(&[("h", "90"), ("H", "1.0")]).is_err());
    }

    #[test]
    fn factory_rejects_unknown_options() {
        assert!(HueFactory.create_with_options(&[]).is_ok());
        assert!(HueFactory.create_with_options(&[("h", "90")]).is_ok());
        assert!(HueFactory.create_with_options(&[("nope", "1")]).is_err());
    }
}
