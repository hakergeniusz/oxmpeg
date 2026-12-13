//! Residual dequantisation, inverse transform and reconstruction.
//!
//! FFmpeg reference: `libavcodec/hevc/cabac.c`
//! (`ff_hevc_hls_residual_coding`, QP/scaling-list block) and
//! `libavcodec/hevc/dsp_template.c` (`add_residual`).

use oxmpeg_codec_hevc_cabac::{Cabac, ResidualInfo, ResidualParams, ScanType};
use oxmpeg_codec_hevc_dsp as dsp;
use oxmpeg_codec_hevc_ps::{Pps, ScalingList, Sps};
use oxmpeg_core::Result;

use crate::picture::Picture;
use crate::tables::{chroma_qp, scale_for_qp};

/// Inputs to [`decode_residual`] that depend on SPS/PPS/CU state.
pub struct ResidualCtx<'a> {
    pub sps: &'a Sps,
    pub pps: &'a Pps,
    pub slice_cb_qp_offset: i32,
    pub slice_cr_qp_offset: i32,
    pub cu_qp_offset_cb: i32,
    pub cu_qp_offset_cr: i32,
    pub cu_transquant_bypass: bool,
    /// `qp_y` for the current CU.
    pub qp_y: i32,
    pub is_intra: bool,
    /// Luma intra prediction mode (needed for RDPCM / scan selection).
    pub intra_pred_mode: u8,
    pub intra_pred_mode_c: u8,
}

/// Decode, dequantise, inverse-transform and add one residual block.
///
/// `x0`/`y0` are luma coordinates; `c_idx` selects the plane. `coeffs` is a
/// scratch buffer of at least `1 << (2 * log2_trafo_size)` i32 entries.
///
/// `luma_out`, when `Some`, receives the post-inverse-transform luma
/// residual (row-major, `1 << (2 * log2_trafo_size)` entries). FFmpeg keeps
/// this in `lc->edge_emu_buffer` and reuses it for the cross-component
/// (CCLM) prediction of the chroma planes.
///
/// `cross`, when `Some((res_scale_val, luma_residual))`, adds the
/// cross-component contribution `(res_scale_val * luma_residual[i]) >> 3`
/// to each coefficient after the inverse transform and before the residual
/// is added to the pixels (FFmpeg adds it inside
/// `ff_hevc_hls_residual_coding`). `luma_residual` is read linearly; for a
/// chroma TU smaller than the luma TU only the leading `size * size`
/// entries are used, matching FFmpeg's linear `coeffs_y[i]` indexing.
#[allow(clippy::too_many_arguments)] // mirrors FFmpeg's ff_hevc_hls_residual_coding
pub fn decode_residual(
    cabac: &mut Cabac<'_>,
    ctx: &ResidualCtx<'_>,
    picture: &mut Picture,
    x0: usize,
    y0: usize,
    log2_trafo_size: u32,
    scan_idx: ScanType,
    c_idx: usize,
    coeffs: &mut [i32],
    luma_out: Option<&mut Vec<i16>>,
    cross: Option<(i32, &[i16])>,
) -> Result<()> {
    let sps = ctx.sps;
    let pps = ctx.pps;
    let bit_depth = if c_idx == 0 {
        sps.bit_depth as u8
    } else {
        sps.bit_depth_chroma as u8
    };
    let size = 1usize << log2_trafo_size;

    // FFmpeg `pred_mode_intra` (`ff_hevc_hls_residual_coding`, cabac.c:1151):
    // the luma intra prediction mode for plane 0, the chroma mode for the
    // chroma planes. The implicit-RDPCM sign-hiding exception and the RDPCM
    // direction are both derived from this per-plane mode.
    let pred_mode_intra = if c_idx == 0 {
        ctx.intra_pred_mode
    } else {
        ctx.intra_pred_mode_c
    };

    let params = ResidualParams {
        c_idx,
        log2_trafo_size,
        scan_idx,
        transform_skip_enabled: pps.transform_skip_enabled_flag,
        log2_max_transform_skip_block_size: pps.log2_max_transform_skip_block_size,
        cu_transquant_bypass: ctx.cu_transquant_bypass,
        is_intra: ctx.is_intra,
        transform_skip_context_enabled: sps.range_ext.transform_skip_context_enabled,
        sign_data_hiding_enabled: pps.sign_data_hiding_flag,
        persistent_rice_adaptation_enabled: sps.range_ext.persistent_rice_adaptation_enabled,
        implicit_rdpcm_active: sps.range_ext.implicit_rdpcm_enabled
            && ctx.is_intra
            && (pred_mode_intra == 10 || pred_mode_intra == 26),
        explicit_rdpcm_enabled: sps.range_ext.explicit_rdpcm_enabled,
    };

    let info: ResidualInfo = crate::coefficients::decode_coefficients(cabac, &params, coeffs)?;

    // ---- QP / scaling-list dequantisation (cabac.c 1120-1189, 1542-1558) ----
    let (shift, add, scale, use_scaling) = if ctx.cu_transquant_bypass {
        (0i32, 0i32, 0i32, false)
    } else {
        let qp = if c_idx == 0 {
            ctx.qp_y + sps.qp_bd_offset as i32
        } else {
            let offset = if c_idx == 1 {
                pps.cb_qp_offset + ctx.slice_cb_qp_offset + ctx.cu_qp_offset_cb
            } else {
                pps.cr_qp_offset + ctx.slice_cr_qp_offset + ctx.cu_qp_offset_cr
            };
            chroma_qp(ctx.qp_y, offset, sps.chroma_format_idc, sps.qp_bd_offset)
        };
        let scale = scale_for_qp(qp).unwrap_or(0);
        let shift = (bit_depth as i32) + log2_trafo_size as i32 - 5;
        let add = 1i32 << (shift - 1);
        let use_scaling =
            sps.scaling_list_enabled && !(info.transform_skip_flag != 0 && log2_trafo_size > 2);
        (shift, add, scale, use_scaling)
    };

    let sl: Option<&ScalingList> = if use_scaling {
        Some(if pps.scaling_list_data_present_flag {
            &pps.scaling_list
        } else {
            &sps.scaling_list
        })
    } else {
        None
    };

    let size_id = (log2_trafo_size - 2) as usize;
    let matrix_id = usize::from(!ctx.is_intra) * 3 + c_idx;

    if !ctx.cu_transquant_bypass {
        if let Some(list) = sl {
            let dc_scale = if log2_trafo_size >= 4 {
                list.sl_dc[(log2_trafo_size - 4) as usize][matrix_id]
            } else {
                16
            };
            for y in 0..size {
                for x in 0..size {
                    let i = y * size + x;
                    if coeffs[i] == 0 {
                        continue;
                    }
                    let mut scale_m = dc_scale;
                    if y != 0 || x != 0 || log2_trafo_size < 4 {
                        let pos = match log2_trafo_size {
                            3 => (y << 3) + x,
                            4 => ((y >> 1) << 3) + (x >> 1),
                            5 => ((y >> 2) << 3) + (x >> 2),
                            _ => (y << 2) + x,
                        };
                        if size_id < 4 {
                            scale_m = list.sl[size_id][matrix_id][pos.min(63)];
                        }
                    }
                    let level = (i64::from(coeffs[i]) * i64::from(scale) * i64::from(scale_m)
                        + i64::from(add))
                        >> shift;
                    coeffs[i] = level.clamp(-32768, 32767) as i32;
                }
            }
        } else {
            // No scaling list: the per-coefficient matrix entry is always 16,
            // so fold it into the QP scale and do a single multiply.
            let combined = i64::from(scale) * 16;
            let add64 = i64::from(add);
            for c in coeffs.iter_mut().take(size * size) {
                if *c == 0 {
                    continue;
                }
                *c = ((i64::from(*c) * combined + add64) >> shift).clamp(-32768, 32767) as i32;
            }
        }
    }

    // ---- inverse transform ----
    // The largest HEVC transform block is 32x32, so a fixed stack buffer covers
    // every size and avoids one heap allocation per residual block.
    let mut transformed_buf = [0i16; 1024];
    let transformed = &mut transformed_buf[..size * size];
    for (t, &v) in transformed.iter_mut().zip(coeffs.iter()) {
        *t = v as i16;
    }
    if ctx.cu_transquant_bypass {
        if info.explicit_rdpcm_flag != 0
            || (sps.range_ext.implicit_rdpcm_enabled
                && ctx.is_intra
                && (pred_mode_intra == 10 || pred_mode_intra == 26))
        {
            let mode = if sps.range_ext.implicit_rdpcm_enabled {
                u8::from(pred_mode_intra == 26)
            } else {
                info.explicit_rdpcm_dir_flag as u8
            };
            dsp::transform::transform_rdpcm(transformed, log2_trafo_size as u8, mode)
                .map_err(|e| oxmpeg_core::Error::Other(e.to_string()))?;
        }
    } else if info.transform_skip_flag != 0 {
        // FFmpeg `transform_skip_rotation` (dsp_template.c, transform-skip
        // branch): intra 4x4 transform-skip residuals are rotated by 90
        // degrees before dequantization when the SPS enables it.
        if sps.range_ext.transform_skip_rotation_enabled && log2_trafo_size == 2 && ctx.is_intra {
            for i in 0..8 {
                transformed.swap(i, 15 - i);
            }
        }
        dsp::transform::dequant(transformed, log2_trafo_size as u8, bit_depth)
            .map_err(|e| oxmpeg_core::Error::Other(e.to_string()))?;
        if info.explicit_rdpcm_flag != 0
            || (sps.range_ext.implicit_rdpcm_enabled
                && ctx.is_intra
                && (pred_mode_intra == 10 || pred_mode_intra == 26))
        {
            let mode = if info.explicit_rdpcm_flag != 0 {
                info.explicit_rdpcm_dir_flag as u8
            } else {
                u8::from(pred_mode_intra == 26)
            };
            dsp::transform::transform_rdpcm(transformed, log2_trafo_size as u8, mode)
                .map_err(|e| oxmpeg_core::Error::Other(e.to_string()))?;
        }
    } else if ctx.is_intra && c_idx == 0 && log2_trafo_size == 2 {
        dsp::transform::transform_4x4_luma(transformed, bit_depth)
            .map_err(|e| oxmpeg_core::Error::Other(e.to_string()))?;
    } else if info.max_xy == 0 {
        dsp::transform::idct_dc(transformed, log2_trafo_size as u8, bit_depth)
            .map_err(|e| oxmpeg_core::Error::Other(e.to_string()))?;
    } else {
        dsp::transform::idct(
            transformed,
            log2_trafo_size as u8,
            info.col_limit.max(0) as usize,
            bit_depth,
        )
        .map_err(|e| oxmpeg_core::Error::Other(e.to_string()))?;
    }

    // FFmpeg `ff_hevc_hls_residual_coding`: after the inverse transform, the
    // cross-component (CCLM) contribution of the luma residual is added to
    // the (chroma) residual coefficients. `lc->tu.cross_pf` is always false
    // during the luma call itself, so this never runs for c_idx == 0.
    if let Some((res_scale, luma)) = cross {
        let n = size * size;
        for i in 0..n {
            transformed[i] =
                (i32::from(transformed[i]) + ((res_scale * i32::from(luma[i])) >> 3)) as i16;
        }
    }
    if let Some(out) = luma_out {
        out.clear();
        out.extend_from_slice(transformed);
    }

    // ---- add residual (FFmpeg's FUNC(add_residual)) ----
    let (px, py) = if c_idx == 0 {
        (x0, y0)
    } else {
        (x0 >> sps.hshift[1], y0 >> sps.vshift[1])
    };
    let max = ((1u32 << bit_depth) - 1) as i32;
    let stride = picture.stride[c_idx];
    let base = picture.index(c_idx, px, py);
    let plane = &mut picture.planes[c_idx];
    for j in 0..size {
        let row = base + j * stride;
        let dst = &mut plane[row..row + size];
        let res = &transformed[j * size..(j + 1) * size];
        for (d, &r) in dst.iter_mut().zip(res) {
            *d = (i32::from(*d) + i32::from(r)).clamp(0, max) as u16;
        }
    }
    Ok(())
}

/// Add the cross-component (CCLM) residual to a chroma plane when no
/// chroma residual was coded for the TU (`cbf == 0`). FFmpeg's
/// `hls_transform_unit` handles this case inline: it forms
/// `coeffs[i] = (res_scale_val * coeffs_y[i]) >> 3` from the luma residual
/// (`lc->edge_emu_buffer`) and calls `add_residual` directly.
///
/// `x0`/`y0` are the luma-plane coordinates passed to the chroma residual
/// decode (i.e. already offset by the per-TU-loop `i * size_c`); they are
/// shifted into chroma-plane coordinates here. `luma` is read linearly; for
/// a chroma TU smaller than the luma TU only the leading `size * size`
/// entries are used, matching FFmpeg's linear `coeffs_y[i]` indexing.
#[allow(clippy::too_many_arguments)] // mirrors the hls_transform_unit call site
pub fn add_scaled_luma_residual(
    picture: &mut Picture,
    sps: &Sps,
    x0: usize,
    y0: usize,
    log2_trafo_size: u32,
    c_idx: usize,
    res_scale: i32,
    luma: &[i16],
) {
    let size = 1usize << log2_trafo_size;
    let bit_depth = sps.bit_depth_chroma;
    let max = ((1u32 << bit_depth) - 1) as i32;
    let px = x0 >> sps.hshift[c_idx];
    let py = y0 >> sps.vshift[c_idx];
    for j in 0..size {
        for i in 0..size {
            let v = (res_scale * i32::from(luma[j * size + i])) >> 3;
            let pidx = picture.index(c_idx, px + i, py + j);
            let cur = i32::from(picture.planes[c_idx][pidx]);
            picture.planes[c_idx][pidx] = (cur + v).clamp(0, max) as u16;
        }
    }
}
