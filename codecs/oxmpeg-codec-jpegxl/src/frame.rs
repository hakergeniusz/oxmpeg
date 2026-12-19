//! JPEG XL frame header prefix parsing.
//!
//! This ports the non-entropy part of FFmpeg's parse_frame_header
//! (libavcodec/jpegxl_parser.c): all_default, frame type, encoding, flags,
//! upsampling, group size shift, pass count, crop rectangle, blend modes,
//! duration/timecode presence, last-frame flag, frame name, and the
//! restoration-filter / EPF bundles (skipped).
//!
//! The TOC that follows is parsed in M2a: the permuted-TOC flag and its
//! entropy-coded Lehmer sequence (via the entropy decoder ported from the
//! same FFmpeg file), then one size entry per group, all byte-aligned. The
//! frame payload itself is still skipped as opaque bytes; no pixel decoding
//! exists yet, see SPEC.md.

use crate::bitstream::BitReader;
use crate::entropy::{EntropyDecoder, toc_context};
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

/// Restoration / EPF loop-filter bundle (libjxl LoopFilter fields). Values
/// are the defaults from libjxl's field encodings when a field is not present
/// in the stream; f32 fields make this struct PartialEq-only.
#[derive(Debug, Clone, PartialEq)]
pub struct LoopFilterInfo {
    /// True when the loop-filter bundle used its all-default form.
    pub all_default: bool,
    /// Gaborish convolution enabled.
    pub gab: bool,
    /// Gaborish weights were explicitly coded.
    pub gab_custom: bool,
    /// [x_weight1, x_weight2, y_weight1, y_weight2, b_weight1, b_weight2].
    pub gab_weights: [f32; 6],
    /// EPF stage count (2 in the all-default form).
    pub epf_iters: u32,
    /// EPF sharpness LUT was explicitly coded (VarDCT only).
    pub epf_sharp_custom: bool,
    /// Sharpness LUT entries (8).
    pub epf_sharp_lut: [f32; 8],
    /// EPF weight parameters were explicitly coded.
    pub epf_weight_custom: bool,
    /// Per-channel scales [X, Y, B] plus pass1/pass2 zero-flush thresholds.
    pub epf_channel_scale: [f32; 3],
    pub epf_pass1_zeroflush: f32,
    pub epf_pass2_zeroflush: f32,
    /// EPF sigma parameters were explicitly coded.
    pub epf_sigma_custom: bool,
    /// Sigma quantizer multiplier (VarDCT only).
    pub epf_quant_mul: f32,
    pub epf_pass0_sigma_scale: f32,
    pub epf_pass2_sigma_scale: f32,
    pub epf_border_sad_mul: f32,
    /// Sigma scale for modular frames (modular only).
    pub epf_sigma_for_modular: f32,
}

impl Default for LoopFilterInfo {
    fn default() -> Self {
        // Defaults are the ones libjxl stamps into LoopFilter::VisitFields
        // (gab on, epf 2 stages, weights and thresholds as coded there).
        Self {
            all_default: true,
            gab: true,
            gab_custom: false,
            // libjxl defaults, 1.1 * {0.104699568, 0.055680538}, rounded to
            // their f32 values per channel.
            gab_weights: [
                0.115169525,
                0.061248593,
                0.115169525,
                0.061248593,
                0.115169525,
                0.061248593,
            ],
            epf_iters: 2,
            epf_sharp_custom: false,
            epf_sharp_lut: [
                0.0,
                1.0 / 7.0,
                2.0 / 7.0,
                3.0 / 7.0,
                4.0 / 7.0,
                5.0 / 7.0,
                6.0 / 7.0,
                1.0,
            ],
            epf_weight_custom: false,
            epf_channel_scale: [40.0, 5.0, 3.5],
            epf_pass1_zeroflush: 0.45,
            epf_pass2_zeroflush: 0.6,
            epf_sigma_custom: false,
            epf_quant_mul: 0.46,
            epf_pass0_sigma_scale: 0.9,
            epf_pass2_sigma_scale: 6.5,
            epf_border_sad_mul: 2.0 / 3.0,
            epf_sigma_for_modular: 1.0,
        }
    }
}

/// Frame header fields parsed up to (but not including) the TOC.
#[derive(Debug, Clone, PartialEq)]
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
    /// The frame header's YCbCr alternate colour-transform bit, read when
    /// the image header said the colour channels are not XYB-encoded
    /// (false in the all-default form).
    pub do_y_cb_cr: bool,
    /// Extra-channel upsampling factors as read (the 2-bit U32 choices
    /// mapped through [1, 2, 4, 8]); empty when the frame header is
    /// all-default or a DC frame is in use.
    pub extra_channel_upsampling: Vec<u32>,
    /// Per-pass 2-bit shift values for passes before the last pass;
    /// empty for a single pass.
    pub pass_shifts: Vec<u32>,
    /// (downsampling factor, last pass) pairs from the passes bundle;
    /// empty for a single pass.
    pub pass_downsampling: Vec<(u32, u32)>,
    /// VarDCT XYB quantizer-matrix scales (3 bits each, defaults 3 and 2);
    /// both 2 when the frame is not VarDCT-XYB (libjxl's no-op default).
    pub x_qm_scale: u32,
    pub b_qm_scale: u32,
    /// YCbCr chroma-subsampling channel modes (2 bits per channel, JPEG
    /// channel order); all zero when the frame is not YCbCr.
    pub ycbcr_chroma_modes: [u32; 3],
    /// Restoration filter / EPF parameters.
    pub loop_filter: LoopFilterInfo,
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
    let mut do_y_cb_cr = false;
    let mut extra_channel_upsampling: Vec<u32> = Vec::new();
    let mut pass_shifts: Vec<u32> = Vec::new();
    let mut pass_downsampling: Vec<(u32, u32)> = Vec::new();
    let mut x_qm_scale: u32 = 2;
    let mut b_qm_scale: u32 = 2;
    let mut ycbcr_chroma_modes: [u32; 3] = [0; 3];
    let mut loop_filter = LoopFilterInfo::default();

    if !all_default {
        frame_type = FrameType::from_raw(br.get_bits(2)?);
        encoding = if br.get_bits1()? != 0 {
            FrameEncoding::Modular
        } else {
            FrameEncoding::VarDct
        };
        flags = jxl_u64(br)?;
        let use_lf_frame = flags & 32 != 0; // JXL_FLAG_USE_LF_FRAME

        do_y_cb_cr = if !meta.xyb_encoded {
            br.get_bits1()? != 0
        } else {
            false
        };
        if !use_lf_frame {
            if do_y_cb_cr {
                // YCbCr chroma subsampling: three 2-bit channel modes.
                for mode in ycbcr_chroma_modes.iter_mut() {
                    *mode = br.get_bits(2)?;
                }
            }
            upsampling = jxl_u32(br, [1, 2, 4, 8], [0, 0, 0, 0])?;
            for _ in 0..meta.num_extra_channels() {
                let choice = br.get_bits(2)?;
                extra_channel_upsampling.push([1, 2, 4, 8][choice as usize]);
            }
        }

        if matches!(encoding, FrameEncoding::Modular) {
            group_size_shift = br.get_bits(2)?;
        } else if meta.xyb_encoded {
            x_qm_scale = br.get_bits(3)?;
            b_qm_scale = br.get_bits(3)?;
        }

        let mut have_crop = false;
        if !matches!(frame_type, FrameType::ReferenceOnly) {
            num_passes = jxl_u32(br, [1, 2, 3, 4], [0, 0, 0, 3])?;
            if num_passes != 1 {
                let num_ds = jxl_u32(br, [0, 1, 2, 3], [0, 0, 0, 1])?;
                for _ in 0..num_passes - 1 {
                    pass_shifts.push(br.get_bits(2)?);
                }
                let mut downsamples = Vec::new();
                for _ in 0..num_ds {
                    let choice = br.get_bits(2)?;
                    downsamples.push([1, 2, 4, 8][choice as usize]);
                }
                for ds in downsamples {
                    let last_pass = jxl_u32(br, [0, 1, 2, 0], [0, 0, 0, 3])?;
                    pass_downsampling.push((ds, last_pass));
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
        // LoopFilter bundle: first bit is its all-default flag (FFmpeg's
        // `restd`); when set, every field keeps the libjxl default above.
        let lf_all_default = br.get_bits1()? != 0;
        loop_filter.all_default = lf_all_default;
        if !lf_all_default {
            loop_filter.gab = br.get_bits1()? != 0;
            if loop_filter.gab && br.get_bits1()? != 0 {
                loop_filter.gab_custom = true;
                for w in loop_filter.gab_weights.iter_mut() {
                    *w = br.get_f16()?;
                }
                // libjxl rejects weight pairs whose unnormalized kernel
                // would vanish: |1 + 4*(w1+w2)| near zero, per channel.
                for pair in 0..3 {
                    let s =
                        loop_filter.gab_weights[2 * pair] + loop_filter.gab_weights[2 * pair + 1];
                    if (1.0f32 + 4.0 * s).abs() < 1e-8 {
                        return Err(JxlError::InvalidData(
                            "gaborish weights lead to near-zero kernel",
                        ));
                    }
                }
            }
            loop_filter.epf_iters = br.get_bits(2)?;
            if loop_filter.epf_iters != 0 {
                if matches!(encoding, FrameEncoding::VarDct) && br.get_bits1()? != 0 {
                    loop_filter.epf_sharp_custom = true;
                    for v in loop_filter.epf_sharp_lut.iter_mut() {
                        *v = br.get_f16()?;
                    }
                }
                if br.get_bits1()? != 0 {
                    loop_filter.epf_weight_custom = true;
                    for v in loop_filter.epf_channel_scale.iter_mut() {
                        *v = br.get_f16()?;
                    }
                    loop_filter.epf_pass1_zeroflush = br.get_f16()?;
                    loop_filter.epf_pass2_zeroflush = br.get_f16()?;
                }
                if br.get_bits1()? != 0 {
                    loop_filter.epf_sigma_custom = true;
                    if matches!(encoding, FrameEncoding::VarDct) {
                        loop_filter.epf_quant_mul = br.get_f16()?;
                    }
                    loop_filter.epf_pass0_sigma_scale = br.get_f16()?;
                    loop_filter.epf_pass2_sigma_scale = br.get_f16()?;
                    loop_filter.epf_border_sad_mul = br.get_f16()?;
                }
                if matches!(encoding, FrameEncoding::Modular) {
                    loop_filter.epf_sigma_for_modular = br.get_f16()?;
                    if loop_filter.epf_sigma_for_modular < 1e-8 {
                        return Err(JxlError::InvalidData("EPF sigma for modular is too small"));
                    }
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
        do_y_cb_cr,
        extra_channel_upsampling,
        pass_shifts,
        pass_downsampling,
        x_qm_scale,
        b_qm_scale,
        ycbcr_chroma_modes,
        loop_filter,
    })
}

/// One frame's table of contents.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Toc {
    /// True when a permutation was entropy-coded before the size entries.
    pub permuted: bool,
    /// Lehmer-coded permutation values as decoded, in read order (empty when
    /// not permuted). FFmpeg consumes them for their side effect only; they
    /// are kept here for diagnostics and tests.
    pub permutation: Vec<u32>,
    /// Size in bytes of each TOC entry, in TOC order.
    pub entries: Vec<u32>,
    /// Total body size described by the TOC, in bits.
    pub body_length: u64,
}

impl Toc {
    /// Logical section index for each file-order TOC entry (identity when
    /// not permuted). This is the Lehmer decoding libjxl applies to the
    /// stored permutation codes (zero-filled past the coded length), as
    /// already used by the modular decoder.
    pub fn logical_indices(&self) -> Result<Vec<usize>> {
        let n = self.entries.len();
        let mut logical_of_file: Vec<usize> = (0..n).collect();
        if self.permuted {
            let mut available: Vec<u32> = (0..n as u32).collect();
            let mut perm = vec![0u32; n];
            for (i, slot) in perm.iter_mut().enumerate() {
                let code = self.permutation.get(i).copied().unwrap_or(0) as usize;
                if code >= available.len() {
                    return Err(JxlError::InvalidData("invalid TOC permutation"));
                }
                *slot = available.remove(code);
            }
            for (i, &p) in perm.iter().enumerate() {
                logical_of_file[p as usize] = i;
            }
        }
        Ok(logical_of_file)
    }
}

/// A complete frame header: prefix fields plus the TOC.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameHeader {
    /// Fields parsed up to the permuted-TOC bit.
    pub prefix: FrameHeaderPrefix,
    /// Table of contents.
    pub toc: Toc,
    /// Total frame length in bits, from the first bit of the frame header
    /// through the end of the body (FFmpeg frame.total_length).
    pub total_length: u64,
    /// Absolute bit position of the first bit of this frame header.
    pub start_bit: u64,
    /// Absolute bit position of the first body (section) byte, i.e. the
    /// byte-aligned position right after the TOC size entries.
    pub body_start_bit: u64,
}

/// Parse a full frame header starting at the reader's current position:
/// the M1 prefix, then the permuted-TOC flag and its entropy-coded Lehmer
/// sequence, then the group size entries (FFmpeg parse_frame_header).
pub(crate) fn parse_frame_header(
    br: &mut BitReader<'_>,
    meta: &ImageMetadata,
) -> Result<FrameHeader> {
    let start = br.bit_pos();
    let prefix = parse_frame_header_prefix(br, meta)?;

    let group_dim = 128u64 << prefix.group_size_shift;
    let lf_group_dim = group_dim << 3;
    let width = u64::from(prefix.effective_width);
    let height = u64::from(prefix.effective_height);
    let num_groups = width.div_ceil(group_dim) * height.div_ceil(group_dim);
    let num_lf_groups = width.div_ceil(lf_group_dim) * height.div_ceil(lf_group_dim);
    let num_passes = u64::from(prefix.num_passes);
    let toc_count = if num_groups == 1 && num_passes == 1 {
        1
    } else {
        2 + num_lf_groups + num_groups * num_passes
    };
    if toc_count > u32::MAX as u64 {
        return Err(JxlError::InvalidData("TOC entry count overflow"));
    }
    let toc_count = toc_count as u32;

    // Each TOC entry takes at least 12 bits.
    if u64::from(toc_count) * 12 > br.bits_left() {
        return Err(JxlError::Truncated);
    }

    let permuted = br.get_bits1()? != 0;
    let mut permutation = Vec::new();
    if permuted {
        // Parser sanity check against a frame larger than the image.
        if width > u64::from(meta.coded_width) * 8 || height > u64::from(meta.coded_height) * 8 {
            return Err(JxlError::InvalidData("frame exceeds 8x the coded size"));
        }
        let mut dec = EntropyDecoder::init(br, 8)?;
        let end = dec.read_symbol(br, toc_context(toc_count))?;
        if end > toc_count {
            return Err(JxlError::InvalidData("TOC permutation length out of range"));
        }
        for _ in 0..end {
            let context = toc_context(permutation.last().copied().unwrap_or(0));
            permutation.push(dec.read_symbol(br, context)?);
        }
    }
    br.align_to_byte();

    let mut entries = Vec::with_capacity(toc_count as usize);
    let mut body_length: u64 = 0;
    for _ in 0..toc_count {
        let size = jxl_u32(br, [0, 1024, 17408, 4211712], [10, 14, 22, 30])?;
        body_length = body_length
            .checked_add(8 * u64::from(size))
            .ok_or(JxlError::InvalidData("frame body length overflow"))?;
        entries.push(size);
    }
    br.align_to_byte();

    Ok(FrameHeader {
        prefix,
        toc: Toc {
            permuted,
            permutation,
            entries,
            body_length,
        },
        total_length: body_length + (br.bit_pos() - start),
        start_bit: start,
        body_start_bit: br.bit_pos(),
    })
}
