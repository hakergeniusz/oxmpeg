#![forbid(unsafe_code)]
//! Video fade filter, ported from FFmpeg's `libavfilter/vf_fade.c`.
//!
//! The filter blends every picture sample toward a target color (black by
//! default) over a frame range (`start_frame`/`nb_frames`) or a time range
//! (`start_time`/`duration`). Only the planar YUV formats in
//! [`SUPPORTED_FORMATS`] are advertised: they are the subset of FFmpeg's
//! `pix_fmts` list that Oxmpeg can represent and that this port implements.
//! Packed RGB input is not implemented, so `color` only accepts black (the
//! only color FFmpeg's YUV path fades toward).
//!
//! The per-sample arithmetic is a literal transcription of the C helpers,
//! including their unsigned and wrapping 32-bit integer semantics.

use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::{Rational, rescale_q};
use oxmpeg_filter::registry::FilterFactory;
use oxmpeg_filter::{
    Filter, FilterDescriptor, FilterFlags, FilterPadDescriptor, FilterPadDirection,
};

// Re-exported so the FATE harness can reach the frozen filter registry and
// format negotiation without adding a direct `oxmpeg-filter` dependency.
pub use oxmpeg_filter::Filter as RegisteredFilter;
pub use oxmpeg_filter::formats::{FilterFormat, FilterFormats, FormatsConfig, PadFormats};
pub use oxmpeg_filter::registry;

// ---------------------------------------------------------------------------
// Descriptor / registration
// ---------------------------------------------------------------------------

static FADE_INPUTS: &[FilterPadDescriptor] = &[FilterPadDescriptor {
    name: "default",
    media_type: MediaType::Video,
    direction: FilterPadDirection::Input,
}];

static FADE_OUTPUTS: &[FilterPadDescriptor] = &[FilterPadDescriptor {
    name: "default",
    media_type: MediaType::Video,
    direction: FilterPadDirection::Output,
}];

static FADE_DESCRIPTOR: FilterDescriptor = FilterDescriptor {
    name: "fade",
    description: "Fade in/out input video.",
    inputs: FADE_INPUTS,
    outputs: FADE_OUTPUTS,
    // vf_fade.c declares AVFILTER_FLAG_SLICE_THREADS |
    // AVFILTER_FLAG_SUPPORT_TIMELINE_GENERIC.
    flags: FilterFlags::SLICE_THREADS.union(FilterFlags::SUPPORT_TIMELINE_GENERIC),
};

// ---------------------------------------------------------------------------
// Pixel-format properties (libavutil/pixdesc.c equivalents)
// ---------------------------------------------------------------------------

/// Properties of a supported pixel format, as read by `config_input()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FormatInfo {
    /// log2_chroma_w: chroma width is luma width >> hsub.
    hsub: u32,
    /// log2_chroma_h: chroma height is luma height >> vsub.
    vsub: u32,
    /// Component depth in bits (8 for 8-bit formats, 9..16 for planar 16-bit
    /// containers).
    depth: u32,
    /// Bytes per component in the frame data (1 or 2).
    bytes_per_sample: usize,
    /// The format has an alpha plane (AV_PIX_FMT_FLAG_ALPHA).
    has_alpha: bool,
    /// The format appears in `studio_level_pix_fmts`, so the non-alpha
    /// components are faded around the CCIR601/709 black level 16 instead of 0.
    studio_level: bool,
}

impl FormatInfo {
    const fn new(
        hsub: u32,
        vsub: u32,
        depth: u32,
        bytes_per_sample: usize,
        has_alpha: bool,
        studio_level: bool,
    ) -> Self {
        Self {
            hsub,
            vsub,
            depth,
            bytes_per_sample,
            has_alpha,
            studio_level,
        }
    }
}

/// Descriptor values used by `vf_fade.c`. `None` means the format is not in
/// FFmpeg's `pix_fmts` list or has no Oxmpeg representation.
fn format_info(format: PixelFormat) -> Option<FormatInfo> {
    let info = match format {
        // 8-bit planar YUV (studio-level, not full-range).
        PixelFormat::Yuv420p => FormatInfo::new(1, 1, 8, 1, false, true),
        PixelFormat::Yuv422p => FormatInfo::new(1, 0, 8, 1, false, true),
        PixelFormat::Yuv444p => FormatInfo::new(0, 0, 8, 1, false, true),
        PixelFormat::Yuv440p => FormatInfo::new(0, 1, 8, 1, false, true),
        PixelFormat::Yuv410p => FormatInfo::new(2, 2, 8, 1, false, true),
        PixelFormat::Yuv411p => FormatInfo::new(2, 0, 8, 1, false, true),
        // Full-range JPEG variants are not in studio_level_pix_fmts.
        PixelFormat::Yuvj420p => FormatInfo::new(1, 1, 8, 1, false, false),
        PixelFormat::Yuvj422p => FormatInfo::new(1, 0, 8, 1, false, false),
        PixelFormat::Yuvj444p => FormatInfo::new(0, 0, 8, 1, false, false),
        // 8-bit 4:2:0 with a full-resolution alpha plane.
        PixelFormat::Yuva420p => FormatInfo::new(1, 1, 8, 1, true, false),
        // 9-bit planar (HEVC), stored in 16-bit containers.
        PixelFormat::Yuv420p9le => FormatInfo::new(1, 1, 9, 2, false, true),
        PixelFormat::Yuv422p9le => FormatInfo::new(1, 0, 9, 2, false, true),
        PixelFormat::Yuv444p9le => FormatInfo::new(0, 0, 9, 2, false, true),
        // 10-bit planar.
        PixelFormat::Yuv420p10le => FormatInfo::new(1, 1, 10, 2, false, true),
        PixelFormat::Yuv422p10le => FormatInfo::new(1, 0, 10, 2, false, true),
        PixelFormat::Yuv444p10le => FormatInfo::new(0, 0, 10, 2, false, true),
        // 12-bit planar.
        PixelFormat::Yuv420p12le => FormatInfo::new(1, 1, 12, 2, false, true),
        PixelFormat::Yuv422p12le => FormatInfo::new(1, 0, 12, 2, false, true),
        PixelFormat::Yuv444p12le => FormatInfo::new(0, 0, 12, 2, false, true),
        PixelFormat::Yuv440p12le => FormatInfo::new(0, 1, 12, 2, false, true),
        // 16-bit planar.
        PixelFormat::Yuv420p16le => FormatInfo::new(1, 1, 16, 2, false, true),
        _ => return None,
    };
    Some(info)
}

/// Formats advertised by `query_formats()`.
///
/// FFmpeg's `pix_fmts` list (for a black fade without `alpha`) restricted to
/// the formats Oxmpeg can represent: planar YUV in native (little-endian)
/// sample order. Packed RGB formats and the big-endian variants are omitted;
/// the latter is exactly what a little-endian FFmpeg build does, because its
/// list uses the native-endian `AV_PIX_FMT_YUV420P10` spellings.
const SUPPORTED_FORMATS: &[PixelFormat] = &[
    PixelFormat::Yuv420p,
    PixelFormat::Yuv422p,
    PixelFormat::Yuv444p,
    PixelFormat::Yuv410p,
    PixelFormat::Yuv411p,
    PixelFormat::Yuv440p,
    PixelFormat::Yuvj420p,
    PixelFormat::Yuvj422p,
    PixelFormat::Yuvj444p,
    PixelFormat::Yuva420p,
    PixelFormat::Yuv420p9le,
    PixelFormat::Yuv422p9le,
    PixelFormat::Yuv444p9le,
    PixelFormat::Yuv420p10le,
    PixelFormat::Yuv422p10le,
    PixelFormat::Yuv444p10le,
    PixelFormat::Yuv420p12le,
    PixelFormat::Yuv422p12le,
    PixelFormat::Yuv444p12le,
    PixelFormat::Yuv440p12le,
    PixelFormat::Yuv420p16le,
];

// ---------------------------------------------------------------------------
// FFmpeg helpers
// ---------------------------------------------------------------------------

/// `AV_TIME_BASE_Q`, the time base of the `start_time`/`duration` options.
const AV_TIME_BASE_Q: Rational = Rational::new(1, 1_000_000);

const UINT16_MAX: i32 = 0xFFFF;

/// `av_clip_uint16()`: clamp to `[0, 0xFFFF]`.
fn clip_uint16(a: i32) -> u16 {
    if a & !0xFFFF != 0 {
        (((!a) >> 31) & 0xFFFF) as u16
    } else {
        a as u16
    }
}

// ---------------------------------------------------------------------------
// Fade filter
// ---------------------------------------------------------------------------

/// Fade direction (FFmpeg's `type` option).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FadeDirection {
    /// Fade from the target color to the picture.
    In,
    /// Fade from the picture to the target color.
    Out,
}

/// FFmpeg's `fade_state`: whether the fade has not started, is running, or
/// has finished.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FadeState {
    Waiting,
    Fading,
    Done,
}

/// The FFmpeg `fade` video filter.
#[derive(Debug, Clone)]
pub struct Fade {
    direction: FadeDirection,
    /// Frame index at which the fade starts (FFmpeg `start_frame`).
    start_frame: i64,
    /// Number of frames over which the fade runs (FFmpeg `nb_frames`).
    nb_frames: i64,
    /// Fade the alpha plane instead of the color planes (FFmpeg `alpha`).
    alpha: bool,
    /// Start time in `AV_TIME_BASE` units (FFmpeg `start_time`).
    start_time: i64,
    /// Duration in `AV_TIME_BASE` units (FFmpeg `duration`).
    duration: i64,
    /// Fade target color, RGBA (FFmpeg `color`).
    color: [u8; 4],

    // Runtime state, mirroring the rest of FFmpeg's FadeContext.
    factor: i32,
    fade_per_frame: i32,
    start_time_pts: u64,
    duration_pts: u64,
    fade_state: FadeState,
    /// Number of frames consumed before the current one
    /// (`FilterLink.frame_count_out` in FFmpeg).
    frame_index: i64,
    configured: bool,
    info: Option<FormatInfo>,
    black_level: u32,
    black_level_scaled: u32,
}

impl Fade {
    /// Create a filter with FFmpeg's defaults: fade in over 25 frames from
    /// frame 0, fading to black and ignoring alpha.
    pub fn new() -> Self {
        Self {
            direction: FadeDirection::In,
            start_frame: 0,
            nb_frames: 25,
            alpha: false,
            start_time: 0,
            duration: 0,
            color: [0, 0, 0, 255],
            factor: 0,
            fade_per_frame: 0,
            start_time_pts: 0,
            duration_pts: 0,
            fade_state: FadeState::Waiting,
            frame_index: 0,
            configured: false,
            info: None,
            black_level: 0,
            black_level_scaled: 0,
        }
    }

    /// Set the fade direction.
    pub fn with_direction(mut self, direction: FadeDirection) -> Self {
        self.direction = direction;
        self
    }

    /// Set the first frame the fade applies to.
    pub fn with_start_frame(mut self, start_frame: i64) -> Self {
        self.start_frame = start_frame;
        self
    }

    /// Set the number of frames the fade runs over.
    pub fn with_nb_frames(mut self, nb_frames: i64) -> Self {
        self.nb_frames = nb_frames;
        self
    }

    /// Fade the alpha plane instead of the color planes.
    pub fn with_alpha(mut self, alpha: bool) -> Self {
        self.alpha = alpha;
        self
    }

    /// Set the start time in `AV_TIME_BASE` units (microseconds).
    pub fn with_start_time(mut self, start_time: i64) -> Self {
        self.start_time = start_time;
        self
    }

    /// Set the duration in `AV_TIME_BASE` units (microseconds).
    pub fn with_duration(mut self, duration: i64) -> Self {
        self.duration = duration;
        self
    }

    /// Whether `activate()` has run.
    pub fn is_configured(&self) -> bool {
        self.configured
    }

    /// Apply one `av_opt_set()`-style option. Unknown names are rejected like
    /// the AVOption table does.
    fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            "type" | "t" => {
                self.direction = match value {
                    "in" | "0" => FadeDirection::In,
                    "out" | "1" => FadeDirection::Out,
                    _ => return Err(Error::InvalidArgument),
                }
            }
            "start_frame" | "s" => self.start_frame = parse_int(value)? as i64,
            "nb_frames" | "n" => {
                let nb_frames = parse_int(value)?;
                // AVOption range: 1..INT_MAX (a zero divisor would crash init()).
                if nb_frames < 1 {
                    return Err(Error::InvalidArgument);
                }
                self.nb_frames = nb_frames as i64;
            }
            "alpha" => self.alpha = parse_bool(value)?,
            "start_time" | "st" => self.start_time = parse_duration(value)?,
            "duration" | "d" => self.duration = parse_duration(value)?,
            "color" | "c" => {
                let color = parse_color(value)?;
                // Only the black fade is implemented: FFmpeg switches to its
                // packed-RGB paths for any other color, which this port does
                // not advertise.
                if color != [0, 0, 0, 255] {
                    return Err(Error::InvalidArgument);
                }
                self.color = color;
            }
            _ => return Err(Error::InvalidArgument),
        }
        Ok(())
    }

    /// `config_input()`: resolve the format properties and the time-based
    /// options against the frame time base. Runs once, on the first frame.
    fn configure(&mut self, frame: &Frame) -> Result<()> {
        let video = frame.video().ok_or(Error::InvalidArgument)?;
        let info = format_info(video.format).ok_or(Error::InvalidArgument)?;
        // s->alpha &= !!(pixdesc->flags & AV_PIX_FMT_FLAG_ALPHA);
        self.alpha &= info.has_alpha;

        if self.duration != 0 {
            self.duration_pts = rescale_q(self.duration, AV_TIME_BASE_Q, frame.time_base) as u64;
        }
        if self.start_time != 0 {
            self.start_time_pts =
                rescale_q(self.start_time, AV_TIME_BASE_Q, frame.time_base) as u64;
        }

        // Studio-level black for non-alpha YUV components.
        self.black_level = if info.studio_level && !self.alpha {
            16 << (info.depth - 8)
        } else {
            0
        };
        // 32768 = 1 << 15 is the rounding half of the 16 fractional bits.
        self.black_level_scaled = (self.black_level << 16) + 32768;

        self.info = Some(info);
        self.configured = true;
        Ok(())
    }

    /// `filter_frame()`: advance the fade state machine, then blend the frame.
    fn fade_frame(&mut self, mut frame: Frame) -> Result<Frame> {
        if !self.configured {
            self.configure(&frame)?;
        }
        let info = self.info.ok_or(Error::Bug)?;
        // In the C comparisons the signed pts is converted to the uint64_t
        // type of start_time_pts/duration_pts.
        let pts = frame.pts as u64;

        if self.fade_state == FadeState::Waiting {
            self.factor = 0;
            if pts >= self.start_time_pts && self.frame_index >= self.start_frame {
                self.fade_state = FadeState::Fading;
                // Save the start time in case the fade is frame-triggered but
                // time-based, and vice versa.
                if self.start_time_pts == 0 && self.start_frame != 0 {
                    self.start_time_pts = pts;
                }
                if self.start_time_pts != 0 && self.start_frame == 0 {
                    self.start_frame = self.frame_index;
                }
            }
        }
        if self.fade_state == FadeState::Fading {
            if self.duration_pts == 0 {
                // Fading based on frame count.
                self.factor =
                    ((self.frame_index - self.start_frame) * self.fade_per_frame as i64) as i32;
                if self.frame_index > self.start_frame + self.nb_frames {
                    self.fade_state = FadeState::Done;
                }
            } else {
                // Fading based on duration, in unsigned 64-bit arithmetic.
                let diff = pts.wrapping_sub(self.start_time_pts);
                // duration_pts is non-zero in this branch (it comes from a
                // non-zero duration option).
                self.factor = diff
                    .wrapping_mul(UINT16_MAX as u64)
                    .checked_div(self.duration_pts)
                    .ok_or(Error::Bug)? as i32;
                if pts > self.start_time_pts.wrapping_add(self.duration_pts) {
                    self.fade_state = FadeState::Done;
                }
            }
        }
        if self.fade_state == FadeState::Done {
            self.factor = UINT16_MAX;
        }

        self.factor = clip_uint16(self.factor) as i32;

        // Invert the factor when fading out.
        if self.direction == FadeDirection::Out {
            self.factor = UINT16_MAX - self.factor;
        }

        if self.factor < UINT16_MAX {
            self.apply(&mut frame, info)?;
        }

        self.frame_index += 1;
        Ok(frame)
    }

    /// `filter_slice_luma()` / `filter_slice_chroma()` / `filter_slice_alpha()`
    /// for every plane of the frame.
    fn apply(&self, frame: &mut Frame, info: FormatInfo) -> Result<()> {
        let factor = self.factor;
        let video = frame.video_mut().ok_or(Error::InvalidData)?;
        let width = video.width as usize;
        let height = video.height as usize;

        if self.alpha {
            // filter_slice_alpha(): only the alpha plane is faded, using the
            // luma formula (A == 3 for planar formats).
            let plane = video.planes.get_mut(3).ok_or(Error::InvalidData)?;
            return fade_luma_plane(
                plane,
                width,
                height,
                info.bytes_per_sample,
                factor,
                self.black_level,
                self.black_level_scaled,
            );
        }

        // filter_slice_luma(): plane 0 (plus the two RGB planes for planar
        // RGB, which this port does not advertise).
        let plane = video.planes.get_mut(0).ok_or(Error::InvalidData)?;
        fade_luma_plane(
            plane,
            width,
            height,
            info.bytes_per_sample,
            factor,
            self.black_level,
            self.black_level_scaled,
        )?;

        // filter_slice_chroma(): planes 1 and 2 for non-RGB formats.
        let chroma_width = width.div_ceil(1usize << info.hsub);
        let chroma_height = height.div_ceil(1usize << info.vsub);
        for index in 1..3 {
            if let Some(plane) = video.planes.get_mut(index) {
                fade_chroma_plane(
                    plane,
                    chroma_width,
                    chroma_height,
                    info.bytes_per_sample,
                    info.depth,
                    factor,
                )?;
            }
        }
        Ok(())
    }
}

impl Default for Fade {
    fn default() -> Self {
        Self::new()
    }
}

impl Filter for Fade {
    fn descriptor(&self) -> &FilterDescriptor {
        &FADE_DESCRIPTOR
    }

    fn activate(&mut self) -> Result<()> {
        // vf_fade.c init(). The per-frame increment is computed from the
        // frame count before a duration switches fading to the time path.
        if self.nb_frames < 1 {
            return Err(Error::InvalidArgument);
        }
        self.fade_per_frame = (1 << 16) / self.nb_frames as i32;
        self.fade_state = FadeState::Waiting;
        if self.duration != 0 {
            // Mostly to clean up logging in C.
            self.nb_frames = 0;
        }
        Ok(())
    }

    fn query_formats(&self, cfg: &mut FormatsConfig) -> Result<()> {
        // FFmpeg: ff_set_pixel_formats_from_list2(ctx, cfg_in, cfg_out,
        // pixel_fmts) - the same list for both pads, no conversion.
        cfg.set_common_pixel_formats(SUPPORTED_FORMATS);
        Ok(())
    }

    fn filter_frame(&mut self, frame: Frame) -> Result<Vec<Frame>> {
        Ok(vec![self.fade_frame(frame)?])
    }
}

// ---------------------------------------------------------------------------
// Per-plane blending (the filter_slice_* helpers)
// ---------------------------------------------------------------------------

/// Blend one plane using the luma/alpha formula.
///
/// 8-bit:  `((*p - black_level) * factor + black_level_scaled) >> 16`
/// 16-bit: the same on `uint16_t` samples. Both are unsigned 32-bit
/// arithmetic in C, hence the wrapping operations.
fn fade_luma_plane(
    plane: &mut FramePlane,
    width: usize,
    height: usize,
    bytes_per_sample: usize,
    factor: i32,
    black_level: u32,
    black_level_scaled: u32,
) -> Result<()> {
    let offset = plane.offset;
    let linesize = plane.linesize;
    let row_bytes = width
        .checked_mul(bytes_per_sample)
        .ok_or(Error::InvalidData)?;
    plane.buffer.make_writable();
    let data = plane.buffer.data_mut();

    for row in 0..height {
        let start = offset
            .checked_add(row.checked_mul(linesize).ok_or(Error::InvalidData)?)
            .ok_or(Error::InvalidData)?;
        let end = start.checked_add(row_bytes).ok_or(Error::InvalidData)?;
        let samples = data.get_mut(start..end).ok_or(Error::InvalidData)?;
        if bytes_per_sample == 1 {
            for sample in samples.iter_mut() {
                *sample = ((*sample as u32)
                    .wrapping_sub(black_level)
                    .wrapping_mul(factor as u32)
                    .wrapping_add(black_level_scaled)
                    >> 16) as u8;
            }
        } else {
            for sample in samples.chunks_exact_mut(2) {
                let value = u16::from_le_bytes([sample[0], sample[1]]);
                let value = ((value as u32)
                    .wrapping_sub(black_level)
                    .wrapping_mul(factor as u32)
                    .wrapping_add(black_level_scaled)
                    >> 16) as u16;
                sample.copy_from_slice(&value.to_le_bytes());
            }
        }
    }
    Ok(())
}

/// Blend one chroma plane around the neutral value 128 (8-bit) or
/// `1 << (depth - 1)`.
///
/// 8-bit:  `((*p - 128) * factor + 8421367) >> 16`
/// 16-bit: `((*p - mid) * factor + add) >> 16`, `add = ((mid << 1) + 1) << 15`
fn fade_chroma_plane(
    plane: &mut FramePlane,
    width: usize,
    height: usize,
    bytes_per_sample: usize,
    depth: u32,
    factor: i32,
) -> Result<()> {
    let offset = plane.offset;
    let linesize = plane.linesize;
    let row_bytes = width
        .checked_mul(bytes_per_sample)
        .ok_or(Error::InvalidData)?;
    plane.buffer.make_writable();
    let data = plane.buffer.data_mut();

    let mid = 1i32 << (depth - 1);
    // 8421367 is the 8-bit constant ((128 << 1) + 1) << 15 (with the C
    // source's off-by-nine value); the 16-bit add wraps for depth 16 exactly
    // like the C `int` shift.
    let add = ((mid << 1) + 1) << 15;

    for row in 0..height {
        let start = offset
            .checked_add(row.checked_mul(linesize).ok_or(Error::InvalidData)?)
            .ok_or(Error::InvalidData)?;
        let end = start.checked_add(row_bytes).ok_or(Error::InvalidData)?;
        let samples = data.get_mut(start..end).ok_or(Error::InvalidData)?;
        if bytes_per_sample == 1 {
            for sample in samples.iter_mut() {
                *sample = (((*sample as i32 - 128) * factor + 8421367) >> 16) as u8;
            }
        } else {
            for sample in samples.chunks_exact_mut(2) {
                let value = u16::from_le_bytes([sample[0], sample[1]]) as i32;
                let value = (value - mid).wrapping_mul(factor).wrapping_add(add) >> 16;
                sample.copy_from_slice(&(value as u16).to_le_bytes());
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Option parsing (AVOption equivalents)
// ---------------------------------------------------------------------------

fn parse_int(value: &str) -> Result<i32> {
    value
        .trim()
        .parse::<i32>()
        .map_err(|_| Error::InvalidArgument)
}

/// FFmpeg's `AV_OPT_TYPE_BOOL` accepts numeric and symbolic values.
fn parse_bool(value: &str) -> Result<bool> {
    match value {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => Err(Error::InvalidArgument),
    }
}

/// `AV_OPT_TYPE_DURATION`: seconds by default, with `us`/`ms`/`s` suffixes,
/// returned in microseconds (`AV_TIME_BASE` units).
fn parse_duration(value: &str) -> Result<i64> {
    let value = value.trim();
    let (number, scale) = if let Some(number) = value.strip_suffix("ms") {
        (number, 1_000.0)
    } else if let Some(number) = value.strip_suffix("us") {
        (number, 1.0)
    } else if let Some(number) = value.strip_suffix('s') {
        (number, 1_000_000.0)
    } else {
        (value, 1_000_000.0)
    };
    let seconds: f64 = number.trim().parse().map_err(|_| Error::InvalidArgument)?;
    if !seconds.is_finite() || seconds < 0.0 {
        return Err(Error::InvalidArgument);
    }
    Ok((seconds * scale).round() as i64)
}

/// Parse the color subset FFmpeg's `AV_OPT_TYPE_COLOR` accepts that this port
/// uses: `black`, or a `#`/`0x` hex RGB(A) value.
fn parse_color(value: &str) -> Result<[u8; 4]> {
    let value = value.trim();
    if value == "black" {
        return Ok([0, 0, 0, 255]);
    }
    let hex = value
        .strip_prefix('#')
        .or_else(|| value.strip_prefix("0x"))
        .ok_or(Error::InvalidArgument)?;
    let parse = |s: &str| u8::from_str_radix(s, 16).map_err(|_| Error::InvalidArgument);
    match hex.len() {
        6 => Ok([
            parse(&hex[0..2])?,
            parse(&hex[2..4])?,
            parse(&hex[4..6])?,
            255,
        ]),
        8 => Ok([
            parse(&hex[0..2])?,
            parse(&hex[2..4])?,
            parse(&hex[4..6])?,
            parse(&hex[6..8])?,
        ]),
        _ => Err(Error::InvalidArgument),
    }
}

// ---------------------------------------------------------------------------
// Factory
// ---------------------------------------------------------------------------

struct FadeFactory;

impl FilterFactory for FadeFactory {
    fn descriptor(&self) -> &FilterDescriptor {
        &FADE_DESCRIPTOR
    }

    fn create(&self) -> Result<Box<dyn Filter>> {
        Ok(Box::new(Fade::new()))
    }

    // FFmpeg applies the private options with av_opt_set() before
    // avfilter_graph_config(); unknown names are rejected.
    fn create_with_options(&self, options: &[(&str, &str)]) -> Result<Box<dyn Filter>> {
        let mut filter = Fade::new();
        for &(key, value) in options {
            filter.set_option(key, value)?;
        }
        Ok(Box::new(filter))
    }
}

inventory::submit!(&FadeFactory as &dyn FilterFactory);

// ---------------------------------------------------------------------------
// Unit tests (synthetic frames, exact pixel output)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_core::buffer::Buffer;

    /// Build a planar YUV frame: `planes` is one `(plane_row_bytes,
    /// plane_height, linesize, fill)` per plane, where `fill` is the sample
    /// value written to every position of that plane. Row padding between
    /// `plane_row_bytes` and `linesize` stays zero.
    fn make_frame(
        w: u32,
        h: u32,
        format: PixelFormat,
        planes: &[(usize, usize, usize, u16)],
    ) -> Frame {
        let bytes_per_sample = format_info(format)
            .map(|info| info.bytes_per_sample)
            .unwrap_or(1);
        let mut frame = Frame::new_video(w, h, format);
        frame.time_base = Rational::new(1, 25);
        frame.pts = 0;
        let video = frame.video_mut().unwrap();
        for &(row_bytes, ph, linesize, fill) in planes {
            let mut row = vec![0u8; row_bytes];
            if bytes_per_sample == 1 {
                row.fill(fill as u8);
            } else {
                for chunk in row.chunks_exact_mut(2) {
                    chunk.copy_from_slice(&fill.to_le_bytes());
                }
            }
            let mut data = vec![0u8; ph * linesize];
            for r in 0..ph {
                data[r * linesize..r * linesize + row_bytes].copy_from_slice(&row);
            }
            video.planes.push(FramePlane {
                buffer: Buffer::from_slice(&data),
                offset: 0,
                linesize,
            });
        }
        frame
    }

    fn run(filter: &mut Fade, frame: Frame) -> Frame {
        let mut out = filter.filter_frame(frame).unwrap();
        assert_eq!(out.len(), 1);
        out.remove(0)
    }

    fn sample8(frame: &Frame, plane: usize, row: usize, col: usize) -> u8 {
        let video = frame.video().unwrap();
        let p = &video.planes[plane];
        p.buffer.data()[p.offset + row * p.linesize + col]
    }

    fn sample16(frame: &Frame, plane: usize, row: usize, col: usize) -> u16 {
        let video = frame.video().unwrap();
        let p = &video.planes[plane];
        let index = p.offset + row * p.linesize + col * 2;
        u16::from_le_bytes([p.buffer.data()[index], p.buffer.data()[index + 1]])
    }

    #[test]
    fn descriptor_and_activation() {
        let mut fade = Fade::new();
        assert_eq!(fade.descriptor().name, "fade");
        assert_eq!(fade.descriptor().description, "Fade in/out input video.");
        assert_eq!(fade.descriptor().inputs.len(), 1);
        assert_eq!(fade.descriptor().inputs[0].media_type, MediaType::Video);
        assert_eq!(fade.descriptor().outputs.len(), 1);
        assert!(!fade.is_configured());
        fade.activate().unwrap();
        // Configuring happens lazily on the first frame.
        assert!(!fade.is_configured());
    }

    #[test]
    fn query_formats_mirrors_ffmpeg_fade_list() {
        let filter = Fade::new();
        let mut cfg = FormatsConfig::from_descriptor(filter.descriptor());
        filter.query_formats(&mut cfg).unwrap();

        let expected = FilterFormats::from_pixels(SUPPORTED_FORMATS.iter().copied());
        assert_eq!(cfg.inputs.len(), 1);
        assert_eq!(cfg.outputs.len(), 1);
        assert_eq!(cfg.inputs[0].formats, expected);
        assert_eq!(cfg.outputs[0].formats, expected);
        for format in [
            PixelFormat::Yuv420p,
            PixelFormat::Yuv422p,
            PixelFormat::Yuv444p,
            PixelFormat::Yuva420p,
            PixelFormat::Yuv420p10le,
            PixelFormat::Yuv440p12le,
        ] {
            assert!(cfg.inputs[0].accepts(FilterFormat::Pixel(format)));
        }
        for format in [
            PixelFormat::None,
            PixelFormat::MonoWhite,
            PixelFormat::Yuyv422,
            PixelFormat::Rgb24,
            PixelFormat::Yuv420p10be,
            PixelFormat::Gray8,
        ] {
            assert!(!cfg.inputs[0].accepts(FilterFormat::Pixel(format)));
        }
    }

    #[test]
    fn format_info_covers_subsampling_and_depth() {
        let f = format_info(PixelFormat::Yuv420p).unwrap();
        assert_eq!((f.hsub, f.vsub, f.depth, f.bytes_per_sample), (1, 1, 8, 1));
        assert!(f.studio_level && !f.has_alpha);

        let f = format_info(PixelFormat::Yuv422p10le).unwrap();
        assert_eq!((f.hsub, f.vsub, f.depth, f.bytes_per_sample), (1, 0, 10, 2));

        let f = format_info(PixelFormat::Yuv444p12le).unwrap();
        assert_eq!((f.hsub, f.vsub, f.depth, f.bytes_per_sample), (0, 0, 12, 2));

        let f = format_info(PixelFormat::Yuv440p12le).unwrap();
        assert_eq!((f.hsub, f.vsub, f.depth, f.bytes_per_sample), (0, 1, 12, 2));

        let f = format_info(PixelFormat::Yuvj420p).unwrap();
        assert!(!f.studio_level);

        assert!(format_info(PixelFormat::Yuv440p10le).is_none());
    }

    #[test]
    fn yuv420p_fade_in_frame_based_matches_c_arithmetic() {
        // 4x4 4:2:0, luma linesize 6 (2 bytes of padding), luma 100, chroma 200.
        let mut fade = Fade::new()
            .with_direction(FadeDirection::In)
            .with_start_frame(0)
            .with_nb_frames(2);
        fade.activate().unwrap();
        assert_eq!(fade.fade_per_frame, 32768);

        // Frame 0: factor 0 blends everything toward black (16 / 128).
        let frame = make_frame(
            4,
            4,
            PixelFormat::Yuv420p,
            &[(4, 4, 6, 100), (2, 2, 4, 200), (2, 2, 4, 200)],
        );
        let out = run(&mut fade, frame);
        assert_eq!(sample8(&out, 0, 0, 0), 16);
        assert_eq!(sample8(&out, 0, 3, 3), 16);
        assert_eq!(sample8(&out, 1, 1, 1), 128);
        assert_eq!(sample8(&out, 2, 0, 0), 128);
        // Row padding is outside the plane width and stays untouched.
        assert_eq!(sample8(&out, 0, 0, 4), 0);

        // Frame 1: factor 32768, half way back to the source.
        let frame = make_frame(
            4,
            4,
            PixelFormat::Yuv420p,
            &[(4, 4, 6, 100), (2, 2, 4, 200), (2, 2, 4, 200)],
        );
        let out = run(&mut fade, frame);
        assert_eq!(sample8(&out, 0, 0, 0), 58);
        assert_eq!(sample8(&out, 1, 0, 0), 164);

        // Frame 2: factor 65536 clips to 0xFFFF, so the frame passes through.
        let frame = make_frame(
            4,
            4,
            PixelFormat::Yuv420p,
            &[(4, 4, 6, 100), (2, 2, 4, 200), (2, 2, 4, 200)],
        );
        let out = run(&mut fade, frame);
        assert_eq!(sample8(&out, 0, 0, 0), 100);
        assert_eq!(sample8(&out, 1, 0, 0), 200);
    }

    #[test]
    fn yuv420p_fade_out_starts_transparent_to_the_effect() {
        let mut fade = Fade::new()
            .with_direction(FadeDirection::Out)
            .with_start_frame(0)
            .with_nb_frames(2);
        fade.activate().unwrap();

        // Frame 0: factor 0 is inverted to 0xFFFF, so nothing is blended.
        let frame = make_frame(
            2,
            2,
            PixelFormat::Yuv420p,
            &[(2, 2, 2, 100), (1, 1, 1, 200), (1, 1, 1, 200)],
        );
        let out = run(&mut fade, frame);
        assert_eq!(sample8(&out, 0, 0, 0), 100);

        // Frame 1: factor 32768 is inverted to 32767.
        let frame = make_frame(
            2,
            2,
            PixelFormat::Yuv420p,
            &[(2, 2, 2, 100), (1, 1, 1, 200), (1, 1, 1, 200)],
        );
        let out = run(&mut fade, frame);
        assert_eq!(sample8(&out, 0, 0, 0), 58);
        assert_eq!(sample8(&out, 1, 0, 0), 164);

        // Frame 2: factor 0xFFFF is inverted to 0, fully black.
        let frame = make_frame(
            2,
            2,
            PixelFormat::Yuv420p,
            &[(2, 2, 2, 100), (1, 1, 1, 200), (1, 1, 1, 200)],
        );
        let out = run(&mut fade, frame);
        assert_eq!(sample8(&out, 0, 0, 0), 16);
        assert_eq!(sample8(&out, 1, 0, 0), 128);
    }

    #[test]
    fn yuv422p10_fades_16bit_chroma_with_full_chroma_height() {
        // 8x4 4:2:2 10-bit: chroma is 4x4 (vsub == 0).
        let mut fade = Fade::new().with_start_frame(0).with_nb_frames(2);
        fade.activate().unwrap();

        let frame = make_frame(
            8,
            4,
            PixelFormat::Yuv422p10le,
            &[(16, 4, 16, 512), (8, 4, 8, 300), (8, 4, 8, 300)],
        );
        let out = run(&mut fade, frame);
        // Frame 0: luma to 64 (16 << 2), chroma stays neutral 512.
        assert_eq!(sample16(&out, 0, 0, 0), 64);
        assert_eq!(sample16(&out, 1, 0, 0), 512);
        assert_eq!(sample16(&out, 1, 3, 3), 512);

        let frame = make_frame(
            8,
            4,
            PixelFormat::Yuv422p10le,
            &[(16, 4, 16, 512), (8, 4, 8, 300), (8, 4, 8, 300)],
        );
        let out = run(&mut fade, frame);
        // Frame 1: ((300 - 512) * 32768 + 33587200) >> 16 == 406.
        assert_eq!(sample16(&out, 1, 3, 3), 406);
    }

    #[test]
    fn alpha_option_fades_only_the_alpha_plane() {
        let mut fade = Fade::new()
            .with_start_frame(0)
            .with_nb_frames(2)
            .with_alpha(true);
        fade.activate().unwrap();

        let frame = make_frame(
            4,
            4,
            PixelFormat::Yuva420p,
            &[
                (4, 4, 4, 100),
                (2, 2, 2, 200),
                (2, 2, 2, 200),
                (4, 4, 4, 200),
            ],
        );
        let out = run(&mut fade, frame);
        // Alpha uses the luma formula with black_level 0: 200 * 0 + 32768
        // >> 16 == 0, while the color planes are untouched.
        assert_eq!(sample8(&out, 3, 0, 0), 0);
        assert_eq!(sample8(&out, 0, 0, 0), 100);
        assert_eq!(sample8(&out, 1, 0, 0), 200);

        let frame = make_frame(
            4,
            4,
            PixelFormat::Yuva420p,
            &[
                (4, 4, 4, 100),
                (2, 2, 2, 200),
                (2, 2, 2, 200),
                (4, 4, 4, 200),
            ],
        );
        let out = run(&mut fade, frame);
        // (200 * 32768 + 32768) >> 16 == 100.
        assert_eq!(sample8(&out, 3, 0, 0), 100);
    }

    #[test]
    fn time_based_fade_uses_rescaled_timestamps() {
        // time_base 1/25: 1 second is 25 ticks.
        let mut fade = Fade::new()
            .with_start_time(1_000_000)
            .with_duration(1_000_000);
        fade.activate().unwrap();
        assert_eq!(fade.nb_frames, 0);

        let frame_at = |pts: i64| {
            let mut frame = make_frame(
                2,
                2,
                PixelFormat::Yuv420p,
                &[(2, 2, 2, 100), (1, 1, 1, 200), (1, 1, 1, 200)],
            );
            frame.pts = pts;
            frame
        };

        // Before the start: factor 0.
        let out = run(&mut fade, frame_at(24));
        assert_eq!(sample8(&out, 0, 0, 0), 16);
        // First frame of the fade: (25 - 25) * 65535 / 25 == 0.
        let out = run(&mut fade, frame_at(25));
        assert_eq!(sample8(&out, 0, 0, 0), 16);
        // Mid-fade: 12 * 65535 / 25 == 31456.
        let out = run(&mut fade, frame_at(37));
        assert_eq!(sample8(&out, 0, 0, 0), 56);
        // End: factor 65535, no blending.
        let out = run(&mut fade, frame_at(50));
        assert_eq!(sample8(&out, 0, 0, 0), 100);
    }

    #[test]
    fn audio_frames_are_rejected() {
        let mut fade = Fade::new();
        fade.activate().unwrap();
        let frame = Frame::new_audio(
            0,
            oxmpeg_core::SampleFormat::S16,
            44100,
            oxmpeg_core::ChannelLayout::mono(),
        );
        assert!(fade.filter_frame(frame).is_err());
    }

    #[test]
    fn factory_options_reach_the_fade_filter() {
        let mut filter = registry::create_filter_with_options(
            "fade",
            &[("type", "out"), ("start_frame", "2"), ("nb_frames", "4")],
        )
        .unwrap();
        filter.activate().unwrap();

        let frame = make_frame(
            2,
            2,
            PixelFormat::Yuv420p,
            &[(2, 2, 2, 100), (1, 1, 1, 200), (1, 1, 1, 200)],
        );
        let out = filter.filter_frame(frame).unwrap().remove(0);
        // Frame 0 is before start_frame: factor 0 inverted to 0xFFFF.
        assert_eq!(sample8(&out, 0, 0, 0), 100);

        // Aliases and symbolic values are accepted.
        assert!(
            registry::create_filter_with_options(
                "fade",
                &[("t", "in"), ("s", "0"), ("n", "3"), ("alpha", "true")]
            )
            .is_ok()
        );
        assert!(registry::create_filter_with_options("fade", &[("n", "0")]).is_err());
        assert!(registry::create_filter_with_options("fade", &[("color", "red")]).is_err());
        assert!(registry::create_filter_with_options("fade", &[("bogus", "1")]).is_err());
    }

    #[test]
    fn clip_uint16_matches_av_clip_uint16() {
        assert_eq!(clip_uint16(-1), 0);
        assert_eq!(clip_uint16(0), 0);
        assert_eq!(clip_uint16(0x8000), 0x8000);
        assert_eq!(clip_uint16(0xFFFF), 0xFFFF);
        assert_eq!(clip_uint16(0x10000), 0xFFFF);
        assert_eq!(clip_uint16(0x12345), 0xFFFF);
    }
}
