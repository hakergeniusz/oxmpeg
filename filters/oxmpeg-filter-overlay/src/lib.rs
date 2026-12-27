#![forbid(unsafe_code)]
//! Video overlay filter, ported from FFmpeg's `libavfilter/vf_overlay.c`.
//!
//! The second input is blended on top of the first at `(x, y)`. For the 8-bit
//! YUV 4:2:0 path this is FFmpeg's `blend_slice_yuv420_ps` (opaque main input,
//! straight-alpha overlay): every plane is
//!
//! ```text
//! dst = FAST_DIV255(dst * (255 - alpha) + src * alpha)
//! ```
//!
//! where `alpha` is read from the overlay's alpha plane and averaged over the
//! chroma subsampling grid exactly like `blend_plane_8_8bits`. Area outside
//! the overlay rectangle (and outside the frame, for partially visible or
//! negative positions) is left untouched.
//!
//! Supported formats: `yuv420p`/`yuvj420p` main input; `yuv420p`, `yuvj420p`
//! and `yuva420p` overlay input. FFmpeg's overlay input pad only accepts
//! formats with an alpha plane, so a plain `yuv420p` overlay is normally
//! converted to `yuva420p` first (alpha = 255). This port accepts it directly:
//! `alpha=const` (the default) uses 255, matching that conversion, and
//! `alpha=luma` uses the overlay luma as alpha.
//!
//! Like FFmpeg's dual-input framesync, the main input drives the output: each
//! main frame is paired with the next overlay frame, and `repeatlast` (the
//! default) repeats the last overlay frame once the overlay input is drained.

use std::collections::VecDeque;

use oxmpeg_core::Error;
use oxmpeg_core::Result;
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_filter::FilterDescriptor;
use oxmpeg_filter::FilterFlags;
use oxmpeg_filter::FilterPadDescriptor;
use oxmpeg_filter::FilterPadDirection;
use oxmpeg_filter::registry::FilterFactory;

// Re-exported so the registration FATE test can reach the frozen filter
// registry and format negotiation without adding a direct `oxmpeg-filter`
// dependency to the harness.
pub use oxmpeg_filter::Filter;
pub use oxmpeg_filter::formats::{
    FilterFormat, FilterFormats, FilterGeometry, FormatsConfig, PadFormats,
};
pub use oxmpeg_filter::registry;

// ---------------------------------------------------------------------------
// Descriptor / registration
// ---------------------------------------------------------------------------

static OVERLAY_INPUTS: &[FilterPadDescriptor] = &[
    FilterPadDescriptor {
        name: "main",
        media_type: MediaType::Video,
        direction: FilterPadDirection::Input,
    },
    FilterPadDescriptor {
        name: "overlay",
        media_type: MediaType::Video,
        direction: FilterPadDirection::Input,
    },
];

static OVERLAY_OUTPUTS: &[FilterPadDescriptor] = &[FilterPadDescriptor {
    name: "default",
    media_type: MediaType::Video,
    direction: FilterPadDirection::Output,
}];

static OVERLAY_DESCRIPTOR: FilterDescriptor = FilterDescriptor {
    name: "overlay",
    description: "Overlay a video source on top of the input.",
    inputs: OVERLAY_INPUTS,
    outputs: OVERLAY_OUTPUTS,
    flags: FilterFlags::empty(),
};

/// Main input formats handled by the 8-bit 4:2:0 blend.
const MAIN_FORMATS: &[PixelFormat] = &[PixelFormat::Yuv420p, PixelFormat::Yuvj420p];

/// Overlay input formats: the planar 8-bit 4:2:0 formats, with or without an
/// alpha plane.
const OVERLAY_FORMATS: &[PixelFormat] = &[
    PixelFormat::Yuv420p,
    PixelFormat::Yuvj420p,
    PixelFormat::Yuva420p,
];

// ---------------------------------------------------------------------------
// Blend math (vf_overlay.c)
// ---------------------------------------------------------------------------

/// Divide by 255 and round to nearest (vf_overlay.c `FAST_DIV255`).
fn fast_div255(x: u32) -> u32 {
    ((x + 128) * 257) >> 16
}

/// `AV_CEIL_RSHIFT` for a non-negative dimension.
fn ceil_shift(value: u32, shift: u8) -> u32 {
    (value + (1 << shift) - 1) >> shift
}

/// Chroma subsampling of one plane of a 4:2:0 image, as `(hsub, vsub)`.
fn plane_subsampling(plane: usize) -> (u8, u8) {
    match plane {
        0 => (0, 0),
        1 | 2 => (1, 1),
        // Alpha plane of yuva420p: full resolution.
        _ => (0, 0),
    }
}

/// Where the blend reads the overlay's alpha for one pixel.
enum AlphaSource<'a> {
    /// An alpha (or luma) plane with its own line size.
    Plane { data: &'a [u8], linesize: usize },
    /// A constant alpha for every pixel.
    Constant(u8),
}

impl AlphaSource<'_> {
    fn get(&self, row: usize, col: usize) -> u8 {
        match *self {
            Self::Plane { data, linesize } => data
                .get(row.saturating_mul(linesize).saturating_add(col))
                .copied()
                .unwrap_or(0),
            Self::Constant(value) => value,
        }
    }
}

/// Byte view of a frame plane, starting at the plane's offset.
fn plane_data(plane: &FramePlane) -> &[u8] {
    &plane.buffer.data()[plane.offset.min(plane.buffer.data().len())..]
}

/// Blend one plane of the overlay into the main frame.
///
/// Direct port of `blend_plane_8_8bits` (vf_overlay.c) for the
/// straight-alpha overlay / opaque main case: the destination rectangle is
/// clipped against both frames, and the overlay alpha is averaged over the
/// chroma subsampling grid.
// The twelve arguments mirror `blend_plane_8_8bits`'s parameter list one to
// one (vf_overlay.c); packing them into a struct would diverge from the port.
#[allow(clippy::too_many_arguments)]
fn blend_plane(
    dst: &mut [u8],
    dst_linesize: usize,
    dst_w: u32,
    dst_h: u32,
    src: &[u8],
    src_linesize: usize,
    src_w: u32,
    src_h: u32,
    alpha: &AlphaSource<'_>,
    hsub: u8,
    vsub: u8,
    x: i32,
    y: i32,
) {
    let src_wp = ceil_shift(src_w, hsub) as i32;
    let src_hp = ceil_shift(src_h, vsub) as i32;
    let dst_wp = ceil_shift(dst_w, hsub) as i32;
    let dst_hp = ceil_shift(dst_h, vsub) as i32;
    let yp = y >> vsub;
    let xp = x >> hsub;

    // jmin = FFMAX(-yp, 0), jmax = FFMIN3(-yp + dst_hp, FFMIN(src_hp, dst_hp), yp + src_hp)
    // Saturating arithmetic keeps extreme x/y values from overflowing (the C
    // code relies on int wraparound here).
    let neg_yp = yp.saturating_neg();
    let jmin = neg_yp.max(0);
    let jmax = neg_yp
        .saturating_add(dst_hp)
        .min(src_hp.min(dst_hp))
        .min(yp.saturating_add(src_hp));
    // kmin = FFMAX(-xp, 0), kmax = FFMIN(-xp + dst_wp, src_wp)
    let neg_xp = xp.saturating_neg();
    let kmin = neg_xp.max(0);
    let kmax = neg_xp.saturating_add(dst_wp).min(src_wp);

    for j in jmin..jmin.saturating_add(jmax) {
        let alpha_row = ((j as u32) << vsub) as usize;
        for k in kmin..kmax {
            let alpha_col = ((k as u32) << hsub) as usize;
            let a0 = alpha.get(alpha_row, alpha_col);
            // Average alpha for the color components, like the C code: the
            // chroma planes sample the (full-resolution) alpha plane with
            // 2x2 blocks when both dimensions are subsampled. The C source
            // reads the *immediate* neighbouring samples (`a[1]`,
            // `a + linesize[3]`), not the next subsampled position.
            let alpha_value: u32 = if hsub != 0 && vsub != 0 && j + 1 < src_hp && k + 1 < src_wp {
                let n0 = alpha.get(alpha_row + 1, alpha_col) as u32;
                let a1 = alpha.get(alpha_row, alpha_col + 1) as u32;
                let n1 = alpha.get(alpha_row + 1, alpha_col + 1) as u32;
                (a0 as u32 + n0 + a1 + n1) >> 2
            } else if hsub != 0 || vsub != 0 {
                let alpha_h = if hsub != 0 && k + 1 < src_wp {
                    let a1 = alpha.get(alpha_row, alpha_col + 1) as u32;
                    (a0 as u32 + a1) >> 1
                } else {
                    a0 as u32
                };
                let alpha_v = if vsub != 0 && j + 1 < src_hp {
                    let n0 = alpha.get(alpha_row + 1, alpha_col) as u32;
                    (a0 as u32 + n0) >> 1
                } else {
                    a0 as u32
                };
                (alpha_v + alpha_h) >> 1
            } else {
                a0 as u32
            };

            let d_index = (yp + j) as usize * dst_linesize + (xp + k) as usize;
            let s_index = j as usize * src_linesize + k as usize;
            let (Some(d), Some(&s)) = (dst.get_mut(d_index), src.get(s_index)) else {
                continue;
            };
            *d = fast_div255(*d as u32 * (255 - alpha_value) + s as u32 * alpha_value) as u8;
        }
    }
}

/// Alpha origin for overlay formats without an alpha plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlphaMode {
    /// Constant alpha 255, what FFmpeg's conversion to yuva420p produces.
    Constant,
    /// Use the overlay luma as alpha.
    Luma,
}

/// Action once the overlay input has no more frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EofAction {
    /// Repeat the last overlay frame (FFmpeg's default).
    Repeat,
    /// Pass the main frame through unblended.
    Pass,
}

// ---------------------------------------------------------------------------
// Overlay filter
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub struct Overlay {
    x: i32,
    y: i32,
    alpha_mode: AlphaMode,
    eof_action: EofAction,
    repeatlast: bool,
    /// Main frames waiting for a matching overlay frame.
    main_queue: VecDeque<Frame>,
    /// Overlay frames waiting for a main frame.
    overlay_queue: VecDeque<Frame>,
    /// Most recently paired overlay frame, repeated at EOF.
    last_overlay: Option<Frame>,
    active: bool,
}

impl Overlay {
    /// Create an overlay filter at the FFmpeg defaults: position (0, 0),
    /// constant alpha, repeating the last overlay frame.
    pub fn new() -> Self {
        Self {
            x: 0,
            y: 0,
            alpha_mode: AlphaMode::Constant,
            eof_action: EofAction::Repeat,
            repeatlast: true,
            main_queue: VecDeque::new(),
            overlay_queue: VecDeque::new(),
            last_overlay: None,
            active: false,
        }
    }

    /// Create an overlay filter at position `(x, y)`.
    pub fn with_position(x: i32, y: i32) -> Self {
        Self {
            x,
            y,
            ..Self::new()
        }
    }

    /// Choose where alpha comes from for overlay formats without an alpha
    /// plane.
    pub fn with_alpha_mode(mut self, mode: AlphaMode) -> Self {
        self.alpha_mode = mode;
        self
    }

    /// Whether `activate()` has been called.
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Blend one overlay frame onto one main frame.
    ///
    /// Port of the `blend_slice_yuv420_pp` path: the main frame is modified in
    /// place and keeps its timestamps and metadata.
    fn blend_frame(&self, mut main: Frame, overlay: &Frame) -> Result<Frame> {
        let (dst_w, dst_h, dst_format) = {
            let video = main.video().ok_or(Error::InvalidData)?;
            (video.width, video.height, video.format)
        };
        let (src_w, src_h, src_format) = {
            let video = overlay.video().ok_or(Error::InvalidData)?;
            (video.width, video.height, video.format)
        };
        if !MAIN_FORMATS.contains(&dst_format) || !OVERLAY_FORMATS.contains(&src_format) {
            return Err(Error::InvalidData);
        }

        let overlay_video = overlay.video().ok_or(Error::InvalidData)?;
        let alpha_plane = (src_format == PixelFormat::Yuva420p).then_some(3);

        // vf_overlay.c normalize_xy(): x and y are aligned down to the main
        // format's chroma subsampling grid (4:2:0 here).
        let (hsub_main, vsub_main) = (1u8, 1u8);
        let x = self.x & !((1i32 << hsub_main) - 1);
        let y = self.y & !((1i32 << vsub_main) - 1);

        for plane_index in 0..3 {
            let (hsub, vsub) = plane_subsampling(plane_index);
            let src_plane = overlay_video
                .planes
                .get(plane_index)
                .ok_or(Error::InvalidData)?;
            let src = plane_data(src_plane);
            let src_linesize = src_plane.linesize;

            let alpha = match alpha_plane {
                Some(index) => {
                    let plane = overlay_video.planes.get(index).ok_or(Error::InvalidData)?;
                    AlphaSource::Plane {
                        data: plane_data(plane),
                        linesize: plane.linesize,
                    }
                }
                None => match self.alpha_mode {
                    AlphaMode::Luma => {
                        let plane = overlay_video.planes.first().ok_or(Error::InvalidData)?;
                        AlphaSource::Plane {
                            data: plane_data(plane),
                            linesize: plane.linesize,
                        }
                    }
                    AlphaMode::Constant => AlphaSource::Constant(255),
                },
            };

            let main_video = main.video_mut().ok_or(Error::Bug)?;
            let dst_plane = main_video
                .planes
                .get_mut(plane_index)
                .ok_or(Error::InvalidData)?;
            dst_plane.buffer.make_writable();
            let dst_linesize = dst_plane.linesize;
            // Clamped like `plane_data`: a truncated plane must not panic.
            let data_len = dst_plane.buffer.data().len();
            let dst = &mut dst_plane.buffer.data_mut()[dst_plane.offset.min(data_len)..];

            blend_plane(
                dst,
                dst_linesize,
                dst_w,
                dst_h,
                src,
                src_linesize,
                src_w,
                src_h,
                &alpha,
                hsub,
                vsub,
                x,
                y,
            );
        }

        Ok(main)
    }

    /// ff_framesync_configure() (framesync.c:141): `repeatlast=0` and
    /// `eof_action=pass` describe the same secondary-EOF policy, so either
    /// option forces both.
    fn normalize_eof_policy(&mut self) {
        if !self.repeatlast || self.eof_action == EofAction::Pass {
            self.repeatlast = false;
            self.eof_action = EofAction::Pass;
        }
    }

    /// Pair queued main and overlay frames (framesync dualinput).
    fn drain_pairs(&mut self) -> Result<Vec<Frame>> {
        self.normalize_eof_policy();
        let mut out = Vec::new();
        while let Some(main) = self.main_queue.pop_front() {
            let overlay = match self.overlay_queue.pop_front() {
                Some(overlay) => {
                    self.last_overlay = Some(overlay.clone());
                    overlay
                }
                None => match (&self.last_overlay, self.repeatlast) {
                    (Some(last), true) => last.clone(),
                    _ => match self.eof_action {
                        // No overlay frame has ever arrived and none is
                        // buffered: keep the main frame for a later round.
                        EofAction::Repeat => {
                            self.main_queue.push_front(main);
                            break;
                        }
                        EofAction::Pass => {
                            out.push(main);
                            continue;
                        }
                    },
                },
            };
            out.push(self.blend_frame(main, &overlay)?);
        }
        Ok(out)
    }
}

impl Default for Overlay {
    fn default() -> Self {
        Self::new()
    }
}

impl oxmpeg_filter::Filter for Overlay {
    fn descriptor(&self) -> &FilterDescriptor {
        &OVERLAY_DESCRIPTOR
    }

    fn activate(&mut self) -> Result<()> {
        self.active = true;
        Ok(())
    }

    fn query_formats(&self, cfg: &mut FormatsConfig) -> Result<()> {
        // vf_overlay.c query_formats(): main and output share one list, the
        // overlay pad gets its own.
        if let Some(pad) = cfg.inputs.first_mut() {
            pad.formats = FilterFormats::from_pixels(MAIN_FORMATS.iter().copied());
        }
        if let Some(pad) = cfg.inputs.get_mut(1) {
            pad.formats = FilterFormats::from_pixels(OVERLAY_FORMATS.iter().copied());
        }
        if let Some(pad) = cfg.outputs.first_mut() {
            pad.formats = FilterFormats::from_pixels(MAIN_FORMATS.iter().copied());
        }
        Ok(())
    }

    fn filter_frame(&mut self, frame: Frame) -> Result<Vec<Frame>> {
        // Single-input use is not meaningful for overlay, but a chain that
        // feeds only the main pad must not lose the frame: treat it as the
        // main input and let `drain_pairs` hold it.
        self.main_queue.push_back(frame);
        self.drain_pairs()
    }

    fn filter_frames(&mut self, frames: &mut [Option<Frame>]) -> Result<Vec<Frame>> {
        if let Some(frame) = frames.first_mut().and_then(Option::take) {
            self.main_queue.push_back(frame);
        }
        if let Some(frame) = frames.get_mut(1).and_then(Option::take) {
            self.overlay_queue.push_back(frame);
        }
        self.drain_pairs()
    }

    fn flush(&mut self) -> Result<Vec<Frame>> {
        // Pair whatever is still matchable, then emit the remainder the way
        // framesync does at end of stream: a main frame without an overlay
        // partner passes through unblended (vf_overlay.c do_blend():
        // `if (!second) return ff_filter_frame(..., mainpic)`), and an
        // overlay frame without a main partner is dropped.
        let mut out = self.drain_pairs()?;
        out.extend(self.main_queue.drain(..));
        self.overlay_queue.clear();
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Options / registration
// ---------------------------------------------------------------------------

fn parse_int(value: &str) -> Result<i32> {
    value
        .trim()
        .parse::<i32>()
        .map_err(|_| Error::InvalidArgument)
}

fn parse_bool(value: &str) -> Result<bool> {
    match value {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => Err(Error::InvalidArgument),
    }
}

struct OverlayFactory;

impl FilterFactory for OverlayFactory {
    fn descriptor(&self) -> &FilterDescriptor {
        &OVERLAY_DESCRIPTOR
    }

    fn create(&self) -> Result<Box<dyn oxmpeg_filter::Filter>> {
        Ok(Box::new(Overlay::new()))
    }

    fn create_with_options(
        &self,
        options: &[(&str, &str)],
    ) -> Result<Box<dyn oxmpeg_filter::Filter>> {
        let mut filter = Overlay::new();
        for &(key, value) in options {
            match key {
                // Positional `overlay=x:y` arguments arrive as pad-order
                // indices from the CLI parser.
                "x" | "0" => filter.x = parse_int(value)?,
                "y" | "1" => filter.y = parse_int(value)?,
                "alpha" => {
                    filter.alpha_mode = match value {
                        "const" | "constant" | "auto" => AlphaMode::Constant,
                        "luma" => AlphaMode::Luma,
                        _ => return Err(Error::InvalidArgument),
                    }
                }
                "repeatlast" => filter.repeatlast = parse_bool(value)?,
                "eof_action" => {
                    filter.eof_action = match value {
                        "repeat" => EofAction::Repeat,
                        "pass" => EofAction::Pass,
                        _ => return Err(Error::InvalidArgument),
                    }
                }
                "format" => match value {
                    "yuv420" | "yuv420p" | "auto" => {}
                    _ => return Err(Error::InvalidArgument),
                },
                _ => return Err(Error::InvalidArgument),
            }
        }
        Ok(Box::new(filter))
    }
}

inventory::submit!(&OverlayFactory as &dyn FilterFactory);

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_core::Buffer;
    use oxmpeg_core::frame::{FrameData, VideoFrameData};
    use oxmpeg_filter::Filter;

    fn frame_from_planes(w: u32, h: u32, format: PixelFormat, specs: &[(usize, usize)]) -> Frame {
        let planes: Vec<FramePlane> = specs
            .iter()
            .map(|&(linesize, rows)| FramePlane {
                buffer: Buffer::new(linesize * rows),
                offset: 0,
                linesize,
            })
            .collect();
        let mut frame = Frame::new_video(w, h, format);
        frame.data = FrameData::Video(VideoFrameData {
            planes,
            width: w,
            height: h,
            format,
            picture_type: oxmpeg_core::frame::PictureType::None,
            color_range: oxmpeg_core::frame::ColorRange::Unspecified,
            color_space: oxmpeg_core::frame::ColorSpace::Unspecified,
            color_primaries: oxmpeg_core::ColorPrimaries::Unspecified,
            color_trc: oxmpeg_core::ColorTransferCharacteristic::Unspecified,
            chroma_location: oxmpeg_core::ChromaLocation::Unspecified,
            sample_aspect_ratio: oxmpeg_core::rational::Rational::new(1, 1),
            crop_top: 0,
            crop_bottom: 0,
            crop_left: 0,
            crop_right: 0,
        });
        frame
    }

    fn fill_plane(frame: &mut Frame, plane: usize, value: u8) {
        let video = frame.video_mut().unwrap();
        let p = &mut video.planes[plane];
        p.buffer.make_writable();
        for byte in p.buffer.data_mut() {
            *byte = value;
        }
    }

    fn get(frame: &Frame, plane: usize, row: usize, col: usize) -> u8 {
        let video = frame.video().unwrap();
        let p = &video.planes[plane];
        p.buffer.data()[p.offset + row * p.linesize + col]
    }

    fn yuv420p_frame(w: u32, h: u32, luma: u8, chroma: u8) -> Frame {
        let mut frame = frame_from_planes(
            w,
            h,
            PixelFormat::Yuv420p,
            &[
                (w as usize, h as usize),
                (w as usize / 2, h as usize / 2),
                (w as usize / 2, h as usize / 2),
            ],
        );
        for plane in 0..3 {
            fill_plane(&mut frame, plane, if plane == 0 { luma } else { chroma });
        }
        frame
    }

    fn yuva420p_frame(w: u32, h: u32, luma: u8, alpha: u8) -> Frame {
        let mut frame = frame_from_planes(
            w,
            h,
            PixelFormat::Yuva420p,
            &[
                (w as usize, h as usize),
                (w as usize / 2, h as usize / 2),
                (w as usize / 2, h as usize / 2),
                (w as usize, h as usize),
            ],
        );
        for plane in 0..4 {
            fill_plane(
                &mut frame,
                plane,
                match plane {
                    0 => luma,
                    3 => alpha,
                    _ => 128,
                },
            );
        }
        frame
    }

    fn run(filter: &mut Overlay, main: Frame, overlay: Frame) -> Vec<Frame> {
        filter.activate().unwrap();
        let mut inputs = vec![Some(main), Some(overlay)];
        filter.filter_frames(&mut inputs).unwrap()
    }

    #[test]
    fn descriptor_has_two_inputs() {
        let overlay = Overlay::new();
        assert_eq!(overlay.descriptor().name, "overlay");
        assert_eq!(overlay.descriptor().inputs.len(), 2);
        assert_eq!(overlay.descriptor().inputs[0].name, "main");
        assert_eq!(overlay.descriptor().inputs[1].name, "overlay");
        assert_eq!(overlay.descriptor().outputs.len(), 1);
        assert!(!overlay.is_active());
        let mut overlay = overlay;
        overlay.activate().unwrap();
        assert!(overlay.is_active());
    }

    #[test]
    fn opaque_overlay_replaces_the_region_and_leaves_the_rest() {
        let main = yuv420p_frame(8, 8, 100, 50);
        let overlay = yuva420p_frame(4, 4, 200, 255);
        let mut filter = Overlay::with_position(2, 2);
        let out = run(&mut filter, main.clone(), overlay);
        assert_eq!(out.len(), 1);
        let out = &out[0];
        for row in 0..8 {
            for col in 0..8 {
                let inside = (2..6).contains(&row) && (2..6).contains(&col);
                let expected = if inside { 200 } else { get(&main, 0, row, col) };
                assert_eq!(get(out, 0, row, col), expected, "luma at {row},{col}");
            }
        }
        // Chroma region is 2x2 at (1,1).
        for row in 0..4 {
            for col in 0..4 {
                let inside = (1..3).contains(&row) && (1..3).contains(&col);
                let expected = if inside { 128 } else { get(&main, 1, row, col) };
                assert_eq!(get(out, 1, row, col), expected, "chroma at {row},{col}");
            }
        }
        // Timestamps and size come from the main input.
        assert_eq!(out.pts, main.pts);
        assert_eq!(out.video().unwrap().width, 8);
    }

    #[test]
    fn position_is_aligned_to_the_chroma_grid() {
        // vf_overlay.c normalize_xy(): for 4:2:0, (5, 3) blends at (4, 2).
        let main = yuv420p_frame(8, 8, 100, 50);
        let overlay = yuva420p_frame(8, 8, 200, 255);
        let mut filter = Overlay::with_position(5, 3);
        let out = run(&mut filter, main, overlay);
        assert_eq!(get(&out[0], 0, 2, 4), 200, "first aligned overlay pixel");
        assert_eq!(get(&out[0], 0, 1, 4), 100, "row above the aligned region");
        assert_eq!(
            get(&out[0], 0, 2, 3),
            100,
            "column left of the aligned region"
        );
    }

    #[test]
    fn half_alpha_blends() {
        let main = yuv420p_frame(4, 4, 100, 100);
        let overlay = yuva420p_frame(4, 4, 200, 128);
        let mut filter = Overlay::new();
        let out = run(&mut filter, main, overlay);
        let expected = fast_div255(100 * (255 - 128) + 200 * 128) as u8;
        for row in 0..4 {
            for col in 0..4 {
                assert_eq!(get(&out[0], 0, row, col), expected, "luma at {row},{col}");
            }
        }
    }

    #[test]
    fn zero_alpha_keeps_main() {
        let main = yuv420p_frame(4, 4, 100, 100);
        let overlay = yuva420p_frame(4, 4, 200, 0);
        let mut filter = Overlay::new();
        let out = run(&mut filter, main.clone(), overlay);
        for row in 0..4 {
            for col in 0..4 {
                assert_eq!(get(&out[0], 0, row, col), get(&main, 0, row, col));
            }
        }
    }

    #[test]
    fn negative_position_clips_to_the_frame() {
        let main = yuv420p_frame(8, 8, 10, 20);
        let overlay = yuva420p_frame(4, 4, 200, 255);
        let mut filter = Overlay::with_position(-2, -2);
        let out = run(&mut filter, main.clone(), overlay);
        let out = &out[0];
        // Overlay rows/cols 2..4 land on main 0..2.
        for row in 0..8 {
            for col in 0..8 {
                let inside = row < 2 && col < 2;
                let expected = if inside { 200 } else { get(&main, 0, row, col) };
                assert_eq!(get(out, 0, row, col), expected, "luma at {row},{col}");
            }
        }
    }

    #[test]
    fn overlay_outside_the_frame_changes_nothing() {
        let main = yuv420p_frame(4, 4, 10, 20);
        let overlay = yuva420p_frame(4, 4, 200, 255);
        let mut filter = Overlay::with_position(100, 100);
        let out = run(&mut filter, main.clone(), overlay);
        for row in 0..4 {
            for col in 0..4 {
                assert_eq!(get(&out[0], 0, row, col), get(&main, 0, row, col));
            }
        }
    }

    #[test]
    fn luma_alpha_uses_overlay_luma() {
        let main = yuv420p_frame(4, 4, 100, 100);
        let overlay = yuv420p_frame(4, 4, 200, 100);
        let mut filter = Overlay::new().with_alpha_mode(AlphaMode::Luma);
        let out = run(&mut filter, main, overlay);
        let expected = fast_div255(100 * (255 - 200) + 200 * 200) as u8;
        assert_eq!(get(&out[0], 0, 0, 0), expected);
    }

    #[test]
    fn repeatlast_repeats_the_last_overlay_frame() {
        let mut filter = Overlay::new();
        filter.activate().unwrap();
        let main = yuv420p_frame(4, 4, 100, 100);
        let overlay = yuva420p_frame(4, 4, 200, 255);

        let mut inputs = vec![Some(main.clone()), Some(overlay)];
        let first = filter.filter_frames(&mut inputs).unwrap();
        assert_eq!(first.len(), 1);
        assert_eq!(get(&first[0], 0, 0, 0), 200);

        // No overlay frame this round: the last one is repeated.
        let mut inputs = vec![Some(main.clone()), None];
        let second = filter.filter_frames(&mut inputs).unwrap();
        assert_eq!(second.len(), 1);
        assert_eq!(get(&second[0], 0, 0, 0), 200);
    }

    #[test]
    fn main_frame_waits_for_the_first_overlay_frame() {
        let mut filter = Overlay::new();
        filter.activate().unwrap();
        let main = yuv420p_frame(4, 4, 100, 100);
        let overlay = yuva420p_frame(4, 4, 200, 255);

        let mut inputs = vec![Some(main), None];
        assert!(filter.filter_frames(&mut inputs).unwrap().is_empty());

        let mut inputs = vec![None, Some(overlay)];
        let out = filter.filter_frames(&mut inputs).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(get(&out[0], 0, 0, 0), 200);
    }

    #[test]
    fn eof_action_pass_forwards_main() {
        let mut filter = Overlay::new();
        filter.eof_action = EofAction::Pass;
        filter.activate().unwrap();
        let main = yuv420p_frame(4, 4, 100, 100);
        let mut inputs = vec![Some(main.clone()), None];
        let out = filter.filter_frames(&mut inputs).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(get(&out[0], 0, 0, 0), get(&main, 0, 0, 0));
    }

    /// Drive a filter built through the registry, so the option parsing path
    /// is covered end to end.
    fn run_paired_then_unpaired(options: &[(&str, &str)]) -> (u8, u8) {
        use oxmpeg_filter::registry::create_filter_with_options;

        let mut filter = create_filter_with_options("overlay", options).unwrap();
        filter.activate().unwrap();
        let overlay = yuva420p_frame(4, 4, 200, 255);
        let mut inputs = vec![Some(yuv420p_frame(4, 4, 100, 100)), Some(overlay)];
        let paired = filter.filter_frames(&mut inputs).unwrap();
        assert_eq!(paired.len(), 1);

        // No overlay frame this round: with the pass policy the main frame
        // must go out unblended even though a last overlay frame exists.
        let main = yuv420p_frame(4, 4, 100, 100);
        let mut inputs = vec![Some(main), None];
        let unpaired = filter.filter_frames(&mut inputs).unwrap();
        assert_eq!(unpaired.len(), 1);
        (get(&paired[0], 0, 0, 0), get(&unpaired[0], 0, 0, 0))
    }

    #[test]
    fn eof_action_pass_overrides_repeatlast() {
        // ff_framesync_configure() (framesync.c:141): eof_action=pass forces
        // repeatlast=0, so the frame after the last overlay is not blended
        // with it again.
        let (paired, unpaired) = run_paired_then_unpaired(&[("eof_action", "pass")]);
        assert_eq!(paired, 200);
        assert_eq!(
            unpaired, 100,
            "eof_action=pass must not repeat the last overlay"
        );
    }

    #[test]
    fn repeatlast_zero_stops_repeating_the_last_overlay_frame() {
        let (paired, unpaired) = run_paired_then_unpaired(&[("repeatlast", "0")]);
        assert_eq!(paired, 200);
        assert_eq!(
            unpaired, 100,
            "repeatlast=0 must not repeat the last overlay"
        );
    }

    #[test]
    fn flush_emits_main_frames_that_never_paired_unblended() {
        // The main frames are held until the first overlay frame arrives; at
        // EOF none can come, so flush() passes them through unblended like
        // do_blend() with a NULL second frame (vf_overlay.c:858).
        let mut filter = Overlay::new();
        filter.activate().unwrap();
        let main = yuv420p_frame(4, 4, 100, 100);
        let mut inputs = vec![Some(main.clone()), None];
        assert!(filter.filter_frames(&mut inputs).unwrap().is_empty());
        let mut inputs = vec![Some(yuv420p_frame(4, 4, 100, 100)), None];
        assert!(filter.filter_frames(&mut inputs).unwrap().is_empty());

        let out = filter.flush().unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(get(&out[0], 0, 0, 0), get(&main, 0, 0, 0));
        assert_eq!(out[0].pts, main.pts);
        // Flushing again produces nothing.
        assert!(filter.flush().unwrap().is_empty());
    }

    #[test]
    fn flush_drops_surplus_overlay_frames() {
        // An overlay frame without a main partner is never emitted; at EOF
        // it is dropped (framesync never produces output from a secondary
        // frame alone) and repeated flushes stay empty.
        let mut filter = Overlay::new();
        filter.activate().unwrap();
        let mut inputs = vec![
            Some(yuv420p_frame(4, 4, 100, 100)),
            Some(yuva420p_frame(4, 4, 200, 255)),
        ];
        assert_eq!(filter.filter_frames(&mut inputs).unwrap().len(), 1);
        let mut inputs = vec![None, Some(yuva420p_frame(4, 4, 200, 255))];
        assert!(filter.filter_frames(&mut inputs).unwrap().is_empty());

        assert!(filter.flush().unwrap().is_empty());
        assert!(filter.flush().unwrap().is_empty());
    }

    #[test]
    fn rejects_unsupported_formats() {
        let main = yuv420p_frame(4, 4, 100, 100);
        let overlay = frame_from_planes(4, 4, PixelFormat::Rgb24, &[(12, 4)]);
        let mut filter = Overlay::new();
        filter.activate().unwrap();
        let mut inputs = vec![Some(main), Some(overlay)];
        assert!(filter.filter_frames(&mut inputs).is_err());
    }

    #[test]
    fn factory_parses_positional_and_named_options() {
        use oxmpeg_filter::registry::create_filter_with_options;

        let filter = create_filter_with_options("overlay", &[("x", "10"), ("y", "20")]);
        assert!(filter.is_ok());

        let filter =
            create_filter_with_options("overlay", &[("0", "10"), ("1", "20"), ("alpha", "luma")]);
        assert!(filter.is_ok());

        assert!(create_filter_with_options("overlay", &[("bogus", "1")]).is_err());
        assert!(create_filter_with_options("overlay", &[("x", "wide")]).is_err());
    }

    #[test]
    fn query_formats_constrains_both_inputs() {
        let filter = Overlay::new();
        let mut cfg = FormatsConfig::from_descriptor(filter.descriptor());
        filter.query_formats(&mut cfg).unwrap();
        assert_eq!(cfg.inputs.len(), 2);
        assert_eq!(
            cfg.inputs[0].formats,
            FilterFormats::from_pixels(MAIN_FORMATS.iter().copied())
        );
        assert_eq!(
            cfg.inputs[1].formats,
            FilterFormats::from_pixels(OVERLAY_FORMATS.iter().copied())
        );
        assert_eq!(
            cfg.outputs[0].formats,
            FilterFormats::from_pixels(MAIN_FORMATS.iter().copied())
        );
    }
}
