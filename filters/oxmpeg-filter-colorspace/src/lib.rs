#![forbid(unsafe_code)]
//! Port of FFmpeg's `libavfilter/vf_colorspace.c` for the 8-bit YUV-to-YUV path.
//!
//! FFmpeg's `colorspace` filter converts between YUV matrices, ranges,
//! primaries and transfer characteristics, going through an RGB (and, for
//! primaries, XYZ) intermediate. This port implements the subset oxmpeg needs
//! first: BT.601 <-> BT.709 matrix conversion and limited ("tv") <-> full
//! ("pc") range conversion for 8-bit `yuv420p`, `yuv422p` and `yuv444p`.
//!
//! The conversion is exactly FFmpeg's `yuv2yuv` fast path
//! (`yuv2yuv_fastmode` in `vf_colorspace.c`, `yuv2yuv_8to8` in
//! `colorspacedsp_yuv2yuv_template.c`):
//!
//! 1. The luma coefficients are the rational values from
//!    `libavutil/csp.c`: BT.601 is `(0.299, 0.587, 0.114)` (shared by
//!    `smpte170m` and `bt470bg`), BT.709 is `(0.2126, 0.7152, 0.0722)`.
//!    These are the coefficients of H.264 Annex E's Y'CbCr equations, also
//!    tabulated in libswscale's `ff_yuv2rgb_coeffs[]` (`yuv2rgb.c`).
//! 2. `ff_fill_rgb2yuv_table()` builds the YUV->RGB matrix, which is inverted
//!    for the input side; the output side reuses the forward matrix.
//! 3. Matrix and range scaling factors are folded into 14-bit fixed-point
//!    coefficients (`yuv2yuv_coeffs`), with 8-bit range sizes of 219/224 for
//!    limited and 255/255 for full range.
//! 4. Each sample is converted with the integer arithmetic of
//!    `yuv2yuv_8to8`: `dst = av_clip_pixel((coeff * (src - offset) + ... +
//!    round) >> 14)`.
//!
//! This matches `ffmpeg -vf colorspace=fast=1:...` bit for bit for the
//! supported inputs.
//!
//! LGPL-2.1-or-later - same licence as FFmpeg.

use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{ColorRange, ColorSpace, Frame, FrameData, FramePlane, VideoFrameData};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::{ColorPrimaries, ColorTransferCharacteristic};
use oxmpeg_filter::{
    Filter, FilterDescriptor, FilterFlags, FilterPadDescriptor, FilterPadDirection, FormatsConfig,
    registry::FilterFactory,
};

// Re-exported so that `oxmpeg-fate` (which does not depend on `oxmpeg-filter`
// directly) can drive the filter through the trait and inspect registrations.
pub use oxmpeg_filter::Filter as RegisteredFilter;
pub use oxmpeg_filter::registry;

// ---------------------------------------------------------------------------
// Descriptor
// ---------------------------------------------------------------------------

// FFmpeg:
// static const AVFilterPad inputs[] = {
//     {
//         .name         = "default",
//         .type         = AVMEDIA_TYPE_VIDEO,
//         .filter_frame = filter_frame,
//     },
// };
static INPUT_PADS: &[FilterPadDescriptor] = &[FilterPadDescriptor {
    name: "default",
    media_type: MediaType::Video,
    direction: FilterPadDirection::Input,
}];

// FFmpeg:
// static const AVFilterPad outputs[] = {
//     {
//         .name         = "default",
//         .type         = AVMEDIA_TYPE_VIDEO,
//         .config_props = config_props,
//     },
// };
static OUTPUT_PADS: &[FilterPadDescriptor] = &[FilterPadDescriptor {
    name: "default",
    media_type: MediaType::Video,
    direction: FilterPadDirection::Output,
}];

// FFmpeg:
// .p.name   = "colorspace",
// .p.description = NULL_IF_CONFIG_SMALL("Convert between colorspaces."),
// .p.flags  = AVFILTER_FLAG_SUPPORT_TIMELINE_GENERIC | AVFILTER_FLAG_SLICE_THREADS,
pub(crate) static COLORSPACE_DESCRIPTOR: FilterDescriptor = FilterDescriptor {
    name: "colorspace",
    description: "Convert between colorspaces.",
    inputs: INPUT_PADS,
    outputs: OUTPUT_PADS,
    flags: FilterFlags::SUPPORT_TIMELINE_GENERIC.union(FilterFlags::SLICE_THREADS),
};

/// Pixel formats supported by this port: 8-bit planar YUV with 4:2:0, 4:2:2
/// or 4:4:4 subsampling (FFmpeg's `query_formats()` list, restricted to the
/// 8-bit formats oxmpeg's filter framework can carry).
pub const SUPPORTED_FORMATS: &[PixelFormat] = &[
    PixelFormat::Yuv420p,
    PixelFormat::Yuv422p,
    PixelFormat::Yuv444p,
];

// ---------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------

/// Options of the `colorspace` filter supported by this port, using FFmpeg's
/// AVOption names.
///
/// FFmpeg also has `all`, `primaries`, `trc`, `format`, `fast`, `dither`,
/// `wpadapt`, `clipgamut` and the `i*` input variants. This port only converts
/// the YUV matrix and range, so those options are rejected rather than
/// silently ignored.
#[derive(Debug, Clone, Default)]
pub struct ColorspaceOptions {
    /// Output colorspace (`space`), e.g. `bt709`, `smpte170m`, `bt470bg`.
    pub space: Option<String>,
    /// Output color range (`range`): `tv`/`mpeg` or `pc`/`jpeg`.
    pub range: Option<String>,
    /// Input colorspace override (`ispace`).
    pub ispace: Option<String>,
    /// Input color range override (`irange`).
    pub irange: Option<String>,
}

impl ColorspaceOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn space(mut self, value: impl Into<String>) -> Self {
        self.space = Some(value.into());
        self
    }

    pub fn range(mut self, value: impl Into<String>) -> Self {
        self.range = Some(value.into());
        self
    }

    pub fn ispace(mut self, value: impl Into<String>) -> Self {
        self.ispace = Some(value.into());
        self
    }

    pub fn irange(mut self, value: impl Into<String>) -> Self {
        self.irange = Some(value.into());
        self
    }
}

/// Parse a FFmpeg `space`/`ispace` option name.
///
/// Only the matrices this port converts are accepted; FFmpeg's other
/// `AVColorSpace` values (`fcc`, `smpte240m`, `ycgco`, `bt2020nc`, ...) are
/// rejected instead of producing a wrong conversion.
fn parse_space(name: &str) -> Result<ColorSpace> {
    match name {
        "bt709" => Ok(ColorSpace::Bt709),
        "smpte170m" => Ok(ColorSpace::Smpte170m),
        "bt470bg" => Ok(ColorSpace::Bt470bg),
        _ => Err(Error::InvalidArgument),
    }
}

/// Parse a FFmpeg `range`/`irange` option name.
fn parse_range(name: &str) -> Result<ColorRange> {
    match name {
        "tv" | "mpeg" => Ok(ColorRange::Mpeg),
        "pc" | "jpeg" => Ok(ColorRange::Jpeg),
        _ => Err(Error::InvalidArgument),
    }
}

// ---------------------------------------------------------------------------
// Coefficient tables
// ---------------------------------------------------------------------------

/// FFmpeg's `AVR(d)` macro from `libavutil/csp.c`: `{ (int)(d * 100000 +
/// 0.5), 100000 }`, evaluated as a double.
fn avr(value: f64) -> f64 {
    let scaled = (value * 100000.0 + 0.5) as i64;
    scaled as f64 / 100000.0
}

/// FFmpeg's `luma_coefficients[]` entries for the supported color spaces
/// (`(cr, cg, cb)` from `libavutil/csp.c`). These are the H.264 Annex E
/// Y'CbCr coefficients.
pub fn luma_coefficients(space: ColorSpace) -> Option<[f64; 3]> {
    match space {
        ColorSpace::Bt709 => Some([avr(0.2126), avr(0.7152), avr(0.0722)]),
        // AVCOL_SPC_SMPTE170M and AVCOL_SPC_BT470BG share BT.601 coefficients.
        ColorSpace::Smpte170m | ColorSpace::Bt470bg => Some([avr(0.299), avr(0.587), avr(0.114)]),
        _ => None,
    }
}

/// Port of `ff_fill_rgb2yuv_table()` (`libavfilter/colorspace.c`).
pub fn fill_rgb2yuv_table(coeffs: [f64; 3]) -> [[f64; 3]; 3] {
    let [cr, cg, cb] = coeffs;
    let mut rgb2yuv = [[0.0f64; 3]; 3];

    rgb2yuv[0][0] = cr;
    rgb2yuv[0][1] = cg;
    rgb2yuv[0][2] = cb;
    let bscale = 0.5 / (cb - 1.0);
    let rscale = 0.5 / (cr - 1.0);
    rgb2yuv[1][0] = bscale * cr;
    rgb2yuv[1][1] = bscale * cg;
    rgb2yuv[1][2] = 0.5;
    rgb2yuv[2][0] = 0.5;
    rgb2yuv[2][1] = rscale * cg;
    rgb2yuv[2][2] = rscale * cb;
    rgb2yuv
}

/// Port of `ff_matrix_invert_3x3()` (`libavfilter/colorspace.c`), keeping the
/// C expression order so the doubles round identically.
pub fn matrix_invert_3x3(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let (m00, m01, m02) = (m[0][0], m[0][1], m[0][2]);
    let (m10, m11, m12) = (m[1][0], m[1][1], m[1][2]);
    let (m20, m21, m22) = (m[2][0], m[2][1], m[2][2]);
    let mut out = [[0.0f64; 3]; 3];

    out[0][0] = m11 * m22 - m21 * m12;
    out[0][1] = -(m01 * m22 - m21 * m02);
    out[0][2] = m01 * m12 - m11 * m02;
    out[1][0] = -(m10 * m22 - m20 * m12);
    out[1][1] = m00 * m22 - m20 * m02;
    out[1][2] = -(m00 * m12 - m10 * m02);
    out[2][0] = m10 * m21 - m20 * m11;
    out[2][1] = -(m00 * m21 - m20 * m01);
    out[2][2] = m00 * m11 - m10 * m01;

    let mut det = m00 * out[0][0] + m10 * out[0][1] + m20 * out[0][2];
    det = 1.0 / det;
    for row in &mut out {
        for value in row {
            *value *= det;
        }
    }
    out
}

/// Port of `ff_matrix_mul_3x3()`: `dst = src2 * src1` (note the C argument
/// order: the second matrix is applied first).
pub fn matrix_mul_3x3(src1: &[[f64; 3]; 3], src2: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut dst = [[0.0f64; 3]; 3];
    for m in 0..3 {
        for n in 0..3 {
            dst[m][n] = src2[m][0] * src1[0][n] + src2[m][1] * src1[1][n] + src2[m][2] * src1[2][n];
        }
    }
    dst
}

/// FFmpeg's `get_range_off()` for 8-bit samples: `(offset, y_range, uv_range)`.
pub fn range_off(range: ColorRange) -> Option<(i32, i32, i32)> {
    match range {
        ColorRange::Mpeg => Some((16, 219, 224)),
        ColorRange::Jpeg => Some((0, 255, 255)),
        ColorRange::Unspecified => None,
    }
}

/// 14-bit fixed-point coefficients and offsets of one YUV->YUV conversion,
/// mirroring FFmpeg's `yuv2yuv_coeffs` / `yuv_offset` in the fast path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Coeffs {
    /// `yuv2yuv_coeffs[m][n]`, stored as `int16_t` like FFmpeg.
    pub c: [[i32; 3]; 3],
    /// `yuv_offset[0][0]`: input luma offset (16 for limited, 0 for full).
    pub y_off_in: i32,
    /// `yuv_offset[1][0] << 14`: output luma offset, pre-shifted.
    pub y_off_out: i32,
    /// `rnd + (128 << 14)`: chroma rounding plus output bias.
    pub uv_off_out: i32,
}

/// Shift of the fixed-point coefficients (`sh` in `yuv2yuv_8to8`).
pub const SH: i32 = 14;
/// Rounding term (`rnd = 1 << (sh - 1)`).
pub const RND: i32 = 1 << (SH - 1);

/// FFmpeg's `lrint()`: round to nearest, ties to even.
fn lrint(value: f64) -> i64 {
    value.round_ties_even() as i64
}

/// Build the conversion coefficients exactly like `create_filtergraph()` does
/// for the `yuv2yuv_fastmode` path in `vf_colorspace.c`.
///
/// Returns `None` for a color space or range this port cannot convert.
pub fn conversion_coeffs(
    in_space: ColorSpace,
    in_range: ColorRange,
    out_space: ColorSpace,
    out_range: ColorRange,
) -> Option<Coeffs> {
    let in_luma = luma_coefficients(in_space)?;
    let out_luma = luma_coefficients(out_space)?;
    let (y_off_in, in_y_rng, in_uv_rng) = range_off(in_range)?;
    let (y_off_out, out_y_rng, out_uv_rng) = range_off(out_range)?;

    // Input side: YUV -> RGB.
    let rgb2yuv = fill_rgb2yuv_table(in_luma);
    let yuv2rgb = matrix_invert_3x3(&rgb2yuv);

    // Output side: RGB -> YUV.
    let rgb2yuv = fill_rgb2yuv_table(out_luma);

    let yuv2yuv = matrix_mul_3x3(&yuv2rgb, &rgb2yuv);

    let mut c = [[0i32; 3]; 3];
    for m in 0..3 {
        let out_rng = if m == 0 { out_y_rng } else { out_uv_rng };
        for n in 0..3 {
            let in_rng = if n == 0 { in_y_rng } else { in_uv_rng };
            // FFmpeg: lrint(16384 * yuv2yuv[m][n] * out_rng * (1 << idepth) /
            //             (in_rng * (1 << odepth)))
            let value = lrint(16384.0 * yuv2yuv[m][n] * f64::from(out_rng) / f64::from(in_rng));
            // The C code stores into int16_t.
            c[m][n] = i32::from(value as i16);
        }
    }
    debug_assert_eq!(c[1][0], 0);
    debug_assert_eq!(c[2][0], 0);

    Some(Coeffs {
        c,
        y_off_in,
        y_off_out: y_off_out << SH,
        uv_off_out: RND + (128 << SH),
    })
}

// ---------------------------------------------------------------------------
// Pixel conversion
// ---------------------------------------------------------------------------

/// FFmpeg's `av_clip_uint8()`.
#[inline]
fn clip_u8(value: i32) -> u8 {
    value.clamp(0, 255) as u8
}

/// FFmpeg's `log2_chroma_w` / `log2_chroma_h` for the supported formats.
fn subsampling(format: PixelFormat) -> Option<(u32, u32)> {
    match format {
        PixelFormat::Yuv420p => Some((1, 1)),
        PixelFormat::Yuv422p => Some((1, 0)),
        PixelFormat::Yuv444p => Some((0, 0)),
        _ => None,
    }
}

/// One row of a plane, honouring the plane offset and linesize.
fn plane_row(plane: &FramePlane, row: usize, len: usize) -> Result<&[u8]> {
    let start = plane
        .offset
        .checked_add(row.checked_mul(plane.linesize).ok_or(Error::InvalidData)?)
        .ok_or(Error::InvalidData)?;
    let end = start.checked_add(len).ok_or(Error::InvalidData)?;
    plane
        .buffer
        .data()
        .get(start..end)
        .ok_or(Error::InvalidData)
}

/// Convert one 8-bit YUV frame with the given coefficients.
///
/// The output planes are tightly packed (`linesize == plane width`) and keep
/// the input frame's timestamps and metadata.
pub fn convert_frame(
    frame: &Frame,
    coeffs: &Coeffs,
    out_space: ColorSpace,
    out_range: ColorRange,
) -> Result<Frame> {
    let video = frame.video().ok_or(Error::InvalidArgument)?;
    let (ss_w, ss_h) = subsampling(video.format).ok_or(Error::InvalidArgument)?;
    if video.planes.len() < 3 {
        return Err(Error::InvalidData);
    }
    // FFmpeg config_props(): if (inlink->w % 2 || inlink->h % 2) error.
    if video.width % 2 != 0 || video.height % 2 != 0 {
        return Err(Error::InvalidArgument);
    }

    let width = video.width as usize;
    let height = video.height as usize;
    let chroma_width = width >> ss_w;
    let chroma_height = height >> ss_h;

    let [src_y, src_u, src_v] = [&video.planes[0], &video.planes[1], &video.planes[2]];

    let cyy = coeffs.c[0][0];
    let cyu = coeffs.c[0][1];
    let cyv = coeffs.c[0][2];
    let cuu = coeffs.c[1][1];
    let cuv = coeffs.c[1][2];
    let cvu = coeffs.c[2][1];
    let cvv = coeffs.c[2][2];

    let mut dst_y = vec![0u8; width * height];
    let mut dst_u = vec![0u8; chroma_width * chroma_height];
    let mut dst_v = vec![0u8; chroma_width * chroma_height];

    // Luma: every sample uses the chroma sample of its subsampled position.
    for row in 0..height {
        let y_row = plane_row(src_y, row, width)?;
        let u_row = plane_row(src_u, row >> ss_h, chroma_width)?;
        let v_row = plane_row(src_v, row >> ss_h, chroma_width)?;
        let out = &mut dst_y[row * width..(row + 1) * width];
        for col in 0..width {
            let u = i32::from(u_row[col >> ss_w]) - 128;
            let v = i32::from(v_row[col >> ss_w]) - 128;
            let uv_val = cyu * u + cyv * v + RND + coeffs.y_off_out;
            let y = i32::from(y_row[col]) - coeffs.y_off_in;
            out[col] = clip_u8((cyy * y + uv_val) >> SH);
        }
    }

    // Chroma: independent of luma.
    for row in 0..chroma_height {
        let u_row = plane_row(src_u, row, chroma_width)?;
        let v_row = plane_row(src_v, row, chroma_width)?;
        let out_u = &mut dst_u[row * chroma_width..(row + 1) * chroma_width];
        let out_v = &mut dst_v[row * chroma_width..(row + 1) * chroma_width];
        for col in 0..chroma_width {
            let u = i32::from(u_row[col]) - 128;
            let v = i32::from(v_row[col]) - 128;
            out_u[col] = clip_u8((u * cuu + v * cuv + coeffs.uv_off_out) >> SH);
            out_v[col] = clip_u8((u * cvu + v * cvv + coeffs.uv_off_out) >> SH);
        }
    }

    let plane = |buf: Vec<u8>, linesize: usize| FramePlane {
        buffer: Buffer::from_slice(&buf),
        offset: 0,
        linesize,
    };

    let mut out = frame.clone();
    out.data = FrameData::Video(VideoFrameData {
        planes: vec![
            plane(dst_y, width),
            plane(dst_u, chroma_width),
            plane(dst_v, chroma_width),
        ],
        width: video.width,
        height: video.height,
        format: video.format,
        picture_type: video.picture_type,
        // FFmpeg filter_frame(): out->colorspace = s->out_csp;
        // out->color_range = user_rng unspecified ? in->color_range : user_rng.
        color_range: out_range,
        color_space: out_space,
        // FFmpeg filter_frame() assigns default_prm[user_all] /
        // default_trc[user_all]; with `all` unset both are unspecified. This
        // port never converts primaries or transfer characteristics.
        color_primaries: ColorPrimaries::Unspecified,
        color_trc: ColorTransferCharacteristic::Unspecified,
        chroma_location: video.chroma_location,
        sample_aspect_ratio: video.sample_aspect_ratio,
        crop_top: video.crop_top,
        crop_bottom: video.crop_bottom,
        crop_left: video.crop_left,
        crop_right: video.crop_right,
    });
    Ok(out)
}

// ---------------------------------------------------------------------------
// The filter
// ---------------------------------------------------------------------------

/// The `colorspace` filter instance.
#[derive(Debug, Clone)]
pub struct ColorspaceFilter {
    options: ColorspaceOptions,
    /// Parsed `space`: required output matrix.
    space: Option<ColorSpace>,
    /// Parsed `range`: output range, or the input frame's when unset.
    range: Option<ColorRange>,
    /// Parsed `ispace`: input matrix override.
    ispace: Option<ColorSpace>,
    /// Parsed `irange`: input range override.
    irange: Option<ColorRange>,
    activated: bool,
}

impl ColorspaceFilter {
    /// Construct a `colorspace` filter with no options.
    ///
    /// Like FFmpeg's default instance, it is only usable once an output
    /// colorspace is configured; [`Filter::activate`] reports the missing
    /// option.
    pub fn new() -> Self {
        Self::from_options(ColorspaceOptions::new()).expect("empty colorspace options always parse")
    }

    /// Construct a `colorspace` filter from FFmpeg-style option strings.
    pub fn from_options(options: ColorspaceOptions) -> Result<Self> {
        let space = options.space.as_deref().map(parse_space).transpose()?;
        let range = options.range.as_deref().map(parse_range).transpose()?;
        let ispace = options.ispace.as_deref().map(parse_space).transpose()?;
        let irange = options.irange.as_deref().map(parse_range).transpose()?;
        Ok(Self {
            options,
            space,
            range,
            ispace,
            irange,
            activated: false,
        })
    }

    pub fn options(&self) -> &ColorspaceOptions {
        &self.options
    }

    pub fn is_activated(&self) -> bool {
        self.activated
    }

    /// Input colorspace for a frame: the `ispace` override, else the frame's
    /// own metadata. Unsupported values are an error, as in FFmpeg's
    /// `av_csp_luma_coeffs_from_avcsp()` failure path.
    fn input_space(&self, frame: &Frame) -> Result<ColorSpace> {
        let video = frame.video().ok_or(Error::InvalidArgument)?;
        let space = self.ispace.unwrap_or(video.color_space);
        if luma_coefficients(space).is_some() {
            Ok(space)
        } else {
            Err(Error::InvalidArgument)
        }
    }

    /// Input range: the `irange` override, else the frame's metadata.
    ///
    /// FFmpeg's `get_range_off()` warns and assumes tv/mpeg when the range is
    /// unspecified.
    fn input_range(&self, frame: &Frame) -> Result<ColorRange> {
        let video = frame.video().ok_or(Error::InvalidArgument)?;
        let range = self.irange.unwrap_or(video.color_range);
        match range {
            ColorRange::Mpeg => Ok(ColorRange::Mpeg),
            ColorRange::Jpeg => Ok(ColorRange::Jpeg),
            // get_range_off(): "Input range not set, assuming tv/mpeg".
            ColorRange::Unspecified => Ok(ColorRange::Mpeg),
        }
    }
}

impl Default for ColorspaceFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl Filter for ColorspaceFilter {
    fn descriptor(&self) -> &FilterDescriptor {
        &COLORSPACE_DESCRIPTOR
    }

    fn activate(&mut self) -> Result<()> {
        // FFmpeg init(): out_csp must resolve to a supported colorspace.
        if self.space.is_none() {
            return Err(Error::InvalidArgument);
        }
        self.activated = true;
        Ok(())
    }

    fn query_formats(&self, cfg: &mut FormatsConfig) -> Result<()> {
        // FFmpeg query_formats(): ff_set_common_formats2(ctx, cfg_in, cfg_out,
        // formats) with the planar YUV list.
        cfg.set_common_pixel_formats(SUPPORTED_FORMATS);
        Ok(())
    }

    fn filter_frame(&mut self, frame: Frame) -> Result<Vec<Frame>> {
        let out_space = self.space.ok_or(Error::InvalidArgument)?;
        let in_space = self.input_space(&frame)?;
        let in_range = self.input_range(&frame)?;
        // FFmpeg: out->color_range = user_rng unspecified ? in->color_range
        // : user_rng. The metadata keeps an unspecified range; the conversion
        // itself treats it as tv, like get_range_off().
        let out_range_meta = self.range.unwrap_or_else(|| {
            frame
                .video()
                .map(|video| video.color_range)
                .unwrap_or(ColorRange::Unspecified)
        });
        let out_range = match out_range_meta {
            ColorRange::Unspecified => ColorRange::Mpeg,
            range => range,
        };
        let coeffs = conversion_coeffs(in_space, in_range, out_space, out_range)
            .ok_or(Error::InvalidArgument)?;
        Ok(vec![convert_frame(
            &frame,
            &coeffs,
            out_space,
            out_range_meta,
        )?])
    }
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

struct ColorspaceFilterFactory;

impl FilterFactory for ColorspaceFilterFactory {
    fn descriptor(&self) -> &FilterDescriptor {
        &COLORSPACE_DESCRIPTOR
    }

    // No options: FFmpeg's default instance, unusable until `space` is set.
    fn create(&self) -> Result<Box<dyn Filter>> {
        Ok(Box::new(ColorspaceFilter::new()))
    }

    // FFmpeg applies the private options with av_opt_set() before
    // avfilter_graph_config(); map the four supported AVOption names.
    fn create_with_options(&self, options: &[(&str, &str)]) -> Result<Box<dyn Filter>> {
        let mut parsed = ColorspaceOptions::new();
        for &(key, value) in options {
            match key {
                "space" => parsed.space = Some(value.to_string()),
                "range" => parsed.range = Some(value.to_string()),
                "ispace" => parsed.ispace = Some(value.to_string()),
                "irange" => parsed.irange = Some(value.to_string()),
                // av_opt_set() rejects unknown option names; the remaining
                // FFmpeg options are not implemented by this port.
                _ => return Err(Error::InvalidArgument),
            }
        }
        Ok(Box::new(ColorspaceFilter::from_options(parsed)?))
    }
}

inventory::submit!(&ColorspaceFilterFactory as &dyn FilterFactory);

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_filter::FilterFormat;

    const BT601: ColorSpace = ColorSpace::Smpte170m;
    const BT709: ColorSpace = ColorSpace::Bt709;

    fn frame_from_planes(
        format: PixelFormat,
        width: u32,
        height: u32,
        planes: &[Vec<u8>],
    ) -> Frame {
        let (ss_w, _) = subsampling(format).unwrap_or((0, 0));
        let mut frame = Frame::new_video(width, height, format);
        let video = frame.video_mut().unwrap();
        for (index, data) in planes.iter().enumerate() {
            let linesize = if format == PixelFormat::Rgb24 {
                width as usize * 3
            } else if index == 0 {
                width as usize
            } else {
                (width >> ss_w) as usize
            };
            video.planes.push(FramePlane {
                buffer: Buffer::from_slice(data),
                offset: 0,
                linesize,
            });
        }
        frame
    }

    fn packed(frame: &Frame) -> Vec<u8> {
        let mut out = Vec::new();
        for plane in &frame.video().unwrap().planes {
            out.extend_from_slice(plane.buffer.data());
        }
        out
    }

    #[test]
    fn descriptor_matches_ffmpeg() {
        let factory = ColorspaceFilterFactory;
        let desc = factory.descriptor();
        assert_eq!(desc.name, "colorspace");
        assert_eq!(desc.description, "Convert between colorspaces.");
        assert_eq!(
            desc.flags,
            FilterFlags::SUPPORT_TIMELINE_GENERIC | FilterFlags::SLICE_THREADS
        );
        assert_eq!(desc.inputs.len(), 1);
        assert_eq!(desc.inputs[0].name, "default");
        assert_eq!(desc.inputs[0].media_type, MediaType::Video);
        assert_eq!(desc.inputs[0].direction, FilterPadDirection::Input);
        assert_eq!(desc.outputs.len(), 1);
        assert_eq!(desc.outputs[0].direction, FilterPadDirection::Output);
    }

    #[test]
    fn option_parsing() {
        let filter = ColorspaceFilter::from_options(
            ColorspaceOptions::new()
                .space("bt709")
                .range("tv")
                .ispace("smpte170m")
                .irange("pc"),
        )
        .unwrap();
        assert_eq!(filter.space, Some(BT709));
        assert_eq!(filter.range, Some(ColorRange::Mpeg));
        assert_eq!(filter.ispace, Some(BT601));
        assert_eq!(filter.irange, Some(ColorRange::Jpeg));

        assert_eq!(parse_space("bt470bg").unwrap(), ColorSpace::Bt470bg);
        assert_eq!(
            luma_coefficients(ColorSpace::Bt470bg),
            luma_coefficients(BT601)
        );
        assert_eq!(parse_range("mpeg").unwrap(), ColorRange::Mpeg);
        assert_eq!(parse_range("jpeg").unwrap(), ColorRange::Jpeg);
        assert_eq!(parse_space("bt601"), Err(Error::InvalidArgument));
        assert_eq!(parse_space("bt2020nc"), Err(Error::InvalidArgument));
        assert_eq!(parse_range("limited"), Err(Error::InvalidArgument));
    }

    #[test]
    fn factory_rejects_unsupported_options() {
        let factory = ColorspaceFilterFactory;
        assert!(factory.create_with_options(&[("space", "bt709")]).is_ok());
        assert!(factory.create_with_options(&[("all", "bt709")]).is_err());
        assert!(factory.create_with_options(&[("fast", "1")]).is_err());
        assert!(
            factory
                .create_with_options(&[("space", "bt2020nc")])
                .is_err()
        );
    }

    #[test]
    fn activate_requires_output_space() {
        let mut filter = ColorspaceFilter::new();
        assert_eq!(filter.activate(), Err(Error::InvalidArgument));

        let mut filter =
            ColorspaceFilter::from_options(ColorspaceOptions::new().space("bt709")).unwrap();
        filter.activate().unwrap();
        assert!(filter.is_activated());
    }

    #[test]
    fn identity_conversion_is_diagonal() {
        let coeffs = conversion_coeffs(BT601, ColorRange::Mpeg, BT601, ColorRange::Mpeg).unwrap();
        assert_eq!(coeffs.c[0][0], 16384);
        assert_eq!(coeffs.c[1][1], 16384);
        assert_eq!(coeffs.c[2][2], 16384);
        assert_eq!(coeffs.c[0][1], 0);
        assert_eq!(coeffs.c[0][2], 0);
        assert_eq!(coeffs.c[1][0], 0);
        assert_eq!(coeffs.c[2][0], 0);
        assert_eq!(coeffs.y_off_in, 16);
        assert_eq!(coeffs.y_off_out, 16 << 14);
        assert_eq!(coeffs.uv_off_out, (1 << 13) + (128 << 14));
    }

    #[test]
    fn range_conversion_endpoints() {
        // Limited -> full for BT.601: the tv endpoints map to the full range.
        let coeffs = conversion_coeffs(BT601, ColorRange::Mpeg, BT601, ColorRange::Jpeg).unwrap();
        let frame = frame_from_planes(
            PixelFormat::Yuv444p,
            2,
            2,
            &[vec![16, 235, 16, 235], vec![128; 4], vec![128; 4]],
        );
        let out = convert_frame(&frame, &coeffs, BT601, ColorRange::Jpeg).unwrap();
        assert_eq!(
            packed(&out),
            vec![0, 255, 0, 255, 128, 128, 128, 128, 128, 128, 128, 128]
        );
    }

    #[test]
    fn matrix_conversion_neutral_chroma_stays_neutral() {
        // Gray input has U = V = 128; a pure matrix change must keep it gray.
        let coeffs = conversion_coeffs(BT601, ColorRange::Mpeg, BT709, ColorRange::Mpeg).unwrap();
        let frame = frame_from_planes(
            PixelFormat::Yuv444p,
            2,
            2,
            &[vec![16, 128, 235, 64], vec![128; 4], vec![128; 4]],
        );
        let out = convert_frame(&frame, &coeffs, BT709, ColorRange::Mpeg).unwrap();
        let data = packed(&out);
        assert_eq!(&data[..4], &[16, 128, 235, 64]);
        assert_eq!(&data[4..], &[128; 8]);
    }

    #[test]
    fn plane_math_yuv420p_known_values() {
        // 4x2 yuv420p: every chroma sample covers a 2x2 luma block.
        let frame = frame_from_planes(
            PixelFormat::Yuv420p,
            4,
            2,
            &[
                vec![16, 32, 64, 96, 128, 160, 192, 235],
                vec![64, 192],
                vec![192, 64],
            ],
        );
        let coeffs = conversion_coeffs(BT601, ColorRange::Mpeg, BT709, ColorRange::Mpeg).unwrap();
        let out = convert_frame(&frame, &coeffs, BT709, ColorRange::Mpeg).unwrap();
        let video = out.video().unwrap();
        assert_eq!(video.planes.len(), 3);
        assert_eq!(video.planes[0].linesize, 4);
        assert_eq!(video.planes[1].linesize, 2);
        assert_eq!(video.planes[1].buffer.data().len(), 2);
        assert_eq!(video.format, PixelFormat::Yuv420p);
        assert_eq!(video.color_space, BT709);
        assert_eq!(video.color_range, ColorRange::Mpeg);
        assert_eq!(video.color_primaries, ColorPrimaries::Unspecified);
        assert_eq!(video.color_trc, ColorTransferCharacteristic::Unspecified);
        // Golden bytes captured from FFmpeg n9.1:
        //   colorspace=fast=1:ispace=smpte170m:irange=tv:iprimaries=bt709:
        //     itrc=bt709:space=bt709:range=tv:primaries=bt709:trc=bt709
        // on this exact input (and independently reproduced from the
        // integer coefficient math before being hardcoded).
        assert_eq!(
            packed(&out),
            vec![10, 26, 70, 102, 122, 154, 198, 241, 70, 186, 189, 67]
        );
    }

    #[test]
    fn plane_sizes_per_format() {
        for (format, cw, ch) in [
            (PixelFormat::Yuv420p, 2, 1),
            (PixelFormat::Yuv422p, 2, 2),
            (PixelFormat::Yuv444p, 4, 2),
        ] {
            let frame = frame_from_planes(
                format,
                4,
                2,
                &[vec![128; 4 * 2], vec![128; cw * ch], vec![128; cw * ch]],
            );
            let coeffs =
                conversion_coeffs(BT601, ColorRange::Mpeg, BT709, ColorRange::Mpeg).unwrap();
            let out = convert_frame(&frame, &coeffs, BT709, ColorRange::Mpeg).unwrap();
            let video = out.video().unwrap();
            assert_eq!(video.planes[0].buffer.data().len(), 4 * 2, "{format:?}");
            assert_eq!(video.planes[1].buffer.data().len(), cw * ch, "{format:?}");
            assert_eq!(video.planes[2].buffer.data().len(), cw * ch, "{format:?}");
            assert_eq!(video.planes[1].linesize, cw, "{format:?}");
        }
    }

    #[test]
    fn odd_dimensions_rejected() {
        let frame = frame_from_planes(
            PixelFormat::Yuv444p,
            3,
            1,
            &[vec![0; 3], vec![0; 3], vec![0; 3]],
        );
        let coeffs = conversion_coeffs(BT601, ColorRange::Mpeg, BT709, ColorRange::Mpeg).unwrap();
        assert_eq!(
            convert_frame(&frame, &coeffs, BT709, ColorRange::Mpeg).unwrap_err(),
            Error::InvalidArgument
        );
    }

    #[test]
    fn unsupported_format_rejected() {
        let frame = frame_from_planes(PixelFormat::Rgb24, 2, 2, &[vec![0; 2 * 2 * 3]]);
        let coeffs = conversion_coeffs(BT601, ColorRange::Mpeg, BT709, ColorRange::Mpeg).unwrap();
        assert_eq!(
            convert_frame(&frame, &coeffs, BT709, ColorRange::Mpeg).unwrap_err(),
            Error::InvalidArgument
        );
    }

    #[test]
    fn filter_frame_uses_frame_metadata() {
        let mut frame = frame_from_planes(
            PixelFormat::Yuv444p,
            2,
            2,
            &[vec![16, 235, 16, 235], vec![128; 4], vec![128; 4]],
        );
        {
            let video = frame.video_mut().unwrap();
            video.color_space = BT601;
            video.color_range = ColorRange::Mpeg;
        }
        let mut filter =
            ColorspaceFilter::from_options(ColorspaceOptions::new().space("bt709")).unwrap();
        filter.activate().unwrap();
        let out = filter.filter_frame(frame).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].video().unwrap().color_space, BT709);
        assert_eq!(out[0].video().unwrap().color_range, ColorRange::Mpeg);
    }

    #[test]
    fn filter_frame_rejects_unknown_input_space() {
        let frame = frame_from_planes(
            PixelFormat::Yuv444p,
            2,
            2,
            &[vec![16, 235, 16, 235], vec![128; 4], vec![128; 4]],
        );
        let mut filter =
            ColorspaceFilter::from_options(ColorspaceOptions::new().space("bt709")).unwrap();
        filter.activate().unwrap();
        assert_eq!(
            filter.filter_frame(frame).unwrap_err(),
            Error::InvalidArgument
        );
    }

    #[test]
    fn query_formats_restricts_to_planar_yuv() {
        let filter = ColorspaceFilter::new();
        let mut cfg = FormatsConfig::from_descriptor(filter.descriptor());
        filter.query_formats(&mut cfg).unwrap();
        let expected = oxmpeg_filter::FilterFormats::from_pixels(SUPPORTED_FORMATS.to_vec());
        assert_eq!(cfg.inputs[0].formats, expected);
        assert_eq!(cfg.outputs[0].formats, expected);
        assert!(cfg.inputs[0].accepts(FilterFormat::Pixel(PixelFormat::Yuv420p)));
        assert!(!cfg.inputs[0].accepts(FilterFormat::Pixel(PixelFormat::Rgb24)));
    }

    #[test]
    fn registration_is_discoverable() {
        let factory = oxmpeg_filter::registry::find_filter_by_name("colorspace")
            .expect("colorspace filter not registered");
        assert_eq!(factory.descriptor().name, "colorspace");
        assert!(factory.create().is_ok());
    }
}
