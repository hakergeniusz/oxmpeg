//! JPEG XL frame header prefix parsing.
//!
//! This ports the non-entropy part of FFmpeg's parse_frame_header
//! (libavcodec/jpegxl_parser.c): all_default, frame type, encoding, flags,
//! upsampling, group size shift, pass count, crop rectangle, blend modes,
//! duration/timecode presence, last-frame flag, frame name, and the
//! restoration-filter / EPF bundles (skipped).
//!
//! Parsing deliberately stops at the permuted-TOC bit. Everything from
//! there on (permuted TOC, group TOC entries, and the frame payload itself)
//! is entropy-coded data and belongs to milestone M2 (ANS), see SPEC.md.

use crate::bitstream::BitReader;
use crate::error::{JxlError, Result};
use crate::header::{ImageMetadata, jxl_u32, jxl_u64, skip_extensions};

/// Frame type (FFmpeg FFJXLFrameType), stored as the raw 2-bit value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameType {
    /// Regular frame (0)
    Regular,
    /// LF frame (1)
    Lf,
    /// Reference-only frame (2)
    ReferenceOnly,
    /// Skip progressive frame (3)
    SkipProgressive,
}

impl FrameType {
    fn from_raw(v: u32) -> Self {
        match v {
            1 => Self::Lf,
            2 => Self::ReferenceOnly,
            3 => Self::SkipProgressive,
            _ => Self::Regular,
        }
    }
}

/// Frame encoding (FFmpeg FFJXLFrameEncoding).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameEncoding {
    /// VarDCT (0)
    VarDct,
    /// Modular (1)
    Modular,
}

/// Crop rectangle read from the frame header (`have_crop`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Crop {
    /// Signed x0 (unpack_signed of the raw U32).
    pub x0: i64,
    /// Signed y0.
    pub y0: i64,
    /// Crop width.
    pub width: u32,
    /// Crop height.
    pub height: u32,
    /// FFmpeg full_frame test against the coded size.
    pub full_frame: bool,
}

/// Frame header fields parsed up to (but not including) the TOC.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameHeaderPrefix {
    /// True when the frame header is the all-default form.
    pub all_default: bool,
    /// Frame type.
    pub frame_type: FrameType,
    /// VarDCT or modular encoding.
    pub encoding: FrameEncoding,
    /// Raw 64-bit frame flags (noise=1, patches=2, splines=16, use_lf=32,
    /// skip_adaptive_lf_smooth=128 in FFmpeg's JXL_FLAG_* defines).
    pub flags: u64,
    /// Upsampling factor (1 in the all-default form).
    pub upsampling: u32,
    /// Group size shift: 1 by default, or the modular group_size_shift.
    pub group_size_shift: u32,
    /// Number of passes when type is not reference-only (1 by default).
    pub num_passes: u32,
    /// LF level for LF frames (0 otherwise).
    pub lf_level: u32,
    /// Crop rectangle, if have_crop was set.
    pub crop: Option<Crop>,
    /// Effective frame width after crop, upsampling and LF division
    /// (FFmpeg width after its div_ceil chain in parse_frame_header).
    pub effective_width: u32,
    /// Effective frame height after crop, upsampling and LF division.
    pub effective_height: u32,
    /// Duration in timebase units (animated regular frames only, else 0).
    pub duration: u32,
    /// This frame is the last frame of the codestream.
    pub is_last: bool,
    /// Absolute bit position in the codestream where parsing stopped
    /// (at the permuted-TOC bit).
    pub bits_before_toc: u64,
}

fn unpack_signed(x: u32) -> i64 {
    // FFmpeg: (((x) & 1 ? -(x)-1 : (x))/2) with int32 arithmetic.
    let x = x as i32;
    let v = if x & 1 != 0 { -x.wrapping_sub(1) } else { x };
    (v / 2) as i64
}

fn div_ceil_u32(x: u32, y: u32) -> Result<u32> {
    if y == 0 {
        return Err(JxlError::InvalidData("division by zero in frame size"));
    }
    let v = (x as u64).div_ceil(y as u64);
    u32::try_from(v).map_err(|_| JxlError::InvalidData("frame size overflow"))
}

/// Parse the frame header prefix starting at the reader's current position.
/// The reader must be positioned at the first frame (i.e. the image header
/// has been consumed and no ICC profile intervenes).
pub(crate) fn parse_frame_header_prefix(
    br: &mut BitReader<'_>,
    meta: &ImageMetadata,
) -> Result<FrameHeaderPrefix> {
    let all_default = br.get_bits1()? != 0;

    let mut frame_type = FrameType::Regular;
    let mut encoding = FrameEncoding::VarDct;
    let mut flags: u64 = 0;
    let mut upsampling: u32 = 1;
    let mut group_size_shift: u32 = 1;
    let mut num_passes: u32 = 1;
    let mut lf_level: u32 = 0;
    let mut crop: Option<Crop> = None;
    let mut width: u32 = meta.coded_width;
    let mut height: u32 = meta.coded_height;
    let mut duration: u32 = 0;
    let mut is_last = true;

    if !all_default {
        frame_type = FrameType::from_raw(br.get_bits(2)?);
        encoding = if br.get_bits1()? != 0 {
            FrameEncoding::Modular
        } else {
            FrameEncoding::VarDct
        };
        flags = jxl_u64(br)?;
        let use_lf_frame = flags & 32 != 0; // JXL_FLAG_USE_LF_FRAME

        let do_y_cb_cr = if !meta.xyb_encoded {
            br.get_bits1()? != 0
        } else {
            false
        };
        if !use_lf_frame {
            if do_y_cb_cr {
                br.skip_bits(6)?; // jpeg upsampling
            }
            upsampling = jxl_u32(br, [1, 2, 4, 8], [0, 0, 0, 0])?;
            br.skip_bits(2 * meta.num_extra_channels() as u64)?;
        }

        if matches!(encoding, FrameEncoding::Modular) {
            group_size_shift = br.get_bits(2)?;
        } else if meta.xyb_encoded {
            br.skip_bits(6)?; // xqm and bqm scales
        }

        let mut have_crop = false;
        if !matches!(frame_type, FrameType::ReferenceOnly) {
            num_passes = jxl_u32(br, [1, 2, 3, 4], [0, 0, 0, 3])?;
            if num_passes != 1 {
                let num_ds = jxl_u32(br, [0, 1, 2, 3], [0, 0, 0, 1])?;
                br.skip_bits(2 * (num_passes as u64 - 1))?;
                br.skip_bits(2 * num_ds as u64)?;
                for _ in 0..num_ds {
                    let _ = jxl_u32(br, [0, 1, 2, 0], [0, 0, 0, 3])?;
                }
            }
        }

        if matches!(frame_type, FrameType::Lf) {
            lf_level = 1 + br.get_bits(2)?;
        } else {
            have_crop = br.get_bits1()? != 0;
        }

        let mut full_frame = true;
        if have_crop {
            let (x0, y0) = if !matches!(frame_type, FrameType::ReferenceOnly) {
                let ux0 = jxl_u32(br, [0, 256, 2304, 18688], [8, 11, 14, 30])?;
                let uy0 = jxl_u32(br, [0, 256, 2304, 18688], [8, 11, 14, 30])?;
                (unpack_signed(ux0), unpack_signed(uy0))
            } else {
                (0, 0)
            };
            width = jxl_u32(br, [0, 256, 2304, 18688], [8, 11, 14, 30])?;
            height = jxl_u32(br, [0, 256, 2304, 18688], [8, 11, 14, 30])?;
            full_frame = x0 <= 0
                && y0 <= 0
                && (width as i64 + x0) >= meta.coded_width as i64
                && (height as i64 + y0) >= meta.coded_height as i64;
            crop = Some(Crop {
                x0,
                y0,
                width,
                height,
                full_frame,
            });
        }

        let mut resets_canvas = true;
        let mut save_as_ref: u32 = 0;
        if matches!(frame_type, FrameType::Regular | FrameType::SkipProgressive) {
            for i in 0..=meta.num_extra_channels() {
                let mode = jxl_u32(br, [0, 1, 2, 3], [0, 0, 0, 2])?;
                let has_extra = meta.num_extra_channels() > 0;
                // Blend modes: 0 replace, 1 add, 2 blend, 3 muladd, and the
                // extended mul value read through the same U32 table.
                if has_extra && (mode == 2 || mode == 3) {
                    let _ = jxl_u32(br, [0, 1, 2, 3], [0, 0, 0, 2])?;
                }
                if has_extra && (mode == 2 || mode == 3 || mode == 4) {
                    br.skip_bits(1)?;
                }
                if i == 0 {
                    resets_canvas = mode == 0 && full_frame;
                }
                if !resets_canvas {
                    br.skip_bits(2)?;
                }
            }
            if meta.animation.is_some() {
                duration = jxl_u32(br, [0, 1, 0, 0], [0, 0, 8, 32])?;
            }
            if meta.animation.is_some_and(|a| a.have_timecodes) {
                br.skip_bits(32)?;
            }
            is_last = br.get_bits1()? != 0;
        } else {
            is_last = false;
        }

        if !matches!(frame_type, FrameType::Lf) && !is_last {
            save_as_ref = br.get_bits(2)?;
        }
        if matches!(frame_type, FrameType::ReferenceOnly)
            || (resets_canvas
                && !is_last
                && (duration != 0 || save_as_ref != 0)
                && !matches!(frame_type, FrameType::Lf))
        {
            br.skip_bits(1)?; // save before colour transform
        }
        let name_len = 8 * jxl_u32(br, [0, 0, 16, 48], [0, 4, 5, 10])? as u64;
        if br.bits_left() < name_len {
            return Err(JxlError::Truncated);
        }
        br.skip_bits(name_len)?;
    }

    if !all_default {
        let restd = br.get_bits1()? != 0;
        let mut gab = true;
        if !restd {
            gab = br.get_bits1()? != 0;
        }
        if gab && !restd && br.get_bits1()? != 0 {
            br.skip_bits(16 * 6)?; // custom gab
        }
        if !restd {
            let epf = br.get_bits(2)?;
            if epf != 0 {
                if matches!(encoding, FrameEncoding::VarDct) && br.get_bits1()? != 0 {
                    br.skip_bits(16 * 8)?; // custom epf sharpness
                }
                if br.get_bits1()? != 0 {
                    br.skip_bits(3 * 16 + 32)?; // custom epf weight
                }
                if br.get_bits1()? != 0 {
                    if matches!(encoding, FrameEncoding::VarDct) {
                        br.skip_bits(16)?;
                    }
                    br.skip_bits(16 * 3)?; // custom epf sigma
                }
                if matches!(encoding, FrameEncoding::Modular) {
                    br.skip_bits(16)?;
                }
            }
            skip_extensions(br, false)?;
        }
        skip_extensions(br, false)?;
    }

    let effective_width = div_ceil_u32(div_ceil_u32(width, upsampling)?, 1u32 << (3 * lf_level))?;
    let effective_height = div_ceil_u32(div_ceil_u32(height, upsampling)?, 1u32 << (3 * lf_level))?;

    Ok(FrameHeaderPrefix {
        all_default,
        frame_type,
        encoding,
        flags,
        upsampling,
        group_size_shift,
        num_passes,
        lf_level,
        crop,
        effective_width,
        effective_height,
        duration,
        is_last,
        bits_before_toc: br.bit_pos(),
    })
}
