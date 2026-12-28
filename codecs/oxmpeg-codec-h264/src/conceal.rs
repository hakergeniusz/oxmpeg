#![allow(unsafe_code)] // reads joined reference pictures through SharedPicture::data()

/*
 * Macroblock-level error concealment for damaged slices.
 * Mirrors FFmpeg's default error-resilience behavior (`error_resilience.c` as
 * wired up by `h264dec.c` `decode_nal_units`): every macroblock that no slice
 * covered is reconstructed from a reference picture, and pictures without a
 * usable reference fall back to spatial (DC) prediction from already decoded
 * neighbors.
 *
 * FFmpeg fills missing MBs in `ff_er_frame_end()` by guessing a motion vector
 * per damaged MB and calling `h264_er_decode_mb()`, which simply runs the
 * normal inter reconstruction against `ref_list[0][0]`. Oxmpeg does the same:
 * it guesses a motion vector from already-decoded neighbor MBs (FF_EC_GUESS_MVS
 * path) or copies the co-located MB of the first L0 reference at zero MV.
 * When no reference is available (e.g. a damaged IDR) FFmpeg switches to
 * intra concealment (`put_dc`); Oxmpeg fills the MB with the DC average of its
 * decoded top/left neighbors.
 *
 * The pass is controlled by the same option as FFmpeg: `error_concealment`
 * (default 3, `FF_EC_GUESS_MVS | FF_EC_DEBLOCK`).
 */

use crate::direct;
use crate::mb::FrameDecodeContext;
use crate::mc;
use crate::shared_picture::RefPic;
use crate::slice::SliceHeader;

/* -------------------------------------------------------------------------- */
/* FFmpeg constants */
/* -------------------------------------------------------------------------- */

/// FFmpeg `FF_EC_GUESS_MVS`: enable motion vector guessing during concealment.
pub const FF_EC_GUESS_MVS: i64 = 1;
/// FFmpeg `FF_EC_DEBLOCK`: enable the error-resilience block filter.
pub const FF_EC_DEBLOCK: i64 = 2;
/// FFmpeg default `error_concealment` (`options_table.h`: `.i64 = 3`).
pub const DEFAULT_ERROR_CONCEALMENT: i64 = FF_EC_GUESS_MVS | FF_EC_DEBLOCK;
/// FFmpeg `AV_EF_EXPLODE`: abort decoding on minor error detection
/// (`err_detect` flag 8).
pub const AV_EF_EXPLODE: i64 = 8;
/// Sentinelled `slice_table` entry for an MB no slice covered
/// (`FrameDecodeContext::new` initializes every entry to `u16::MAX`).
pub const UNDECODED_MB: u16 = u16::MAX;

/* -------------------------------------------------------------------------- */
/* Chroma plane dimensions */
/* -------------------------------------------------------------------------- */

/// Chroma MB dimensions for a chroma format: (width, height), (0, 0) for
/// monochrome.
fn chroma_dims(chroma_format_idc: u8) -> (usize, usize) {
    match chroma_format_idc {
        1 => (8, 8),
        2 => (8, 16),
        3 => (16, 16),
        _ => (0, 0),
    }
}

/* -------------------------------------------------------------------------- */
/* Main concealment entry point */
/* -------------------------------------------------------------------------- */

/// Fill every MB that no slice decoded.
///
/// `ref_pic` is the first L0 reference of the picture (FFmpeg's
/// `ref_list[0][0]`, or L1 for a B picture without L0). `ref_identity` is that
/// reference's encoded deblock identity (`dpb_idx * 4 + parity`), if known.
/// `error_concealment` controls whether to use motion vector guessing (FF_EC_GUESS_MVS).
/// FFmpeg skips error resilience for field pictures (`!FIELD_PICTURE(h)` in
/// `h264dec.c`), so this does too.
pub fn conceal_missing_mbs(
    fdc: &mut FrameDecodeContext,
    ref_pic: Option<&RefPic>,
    ref_identity: Option<i32>,
    hdr: &SliceHeader,
    error_concealment: bool,
) {
    if hdr.field_pic_flag {
        return;
    }
    let total = (fdc.mb_width * fdc.mb_height) as usize;
    if total == 0 || fdc.slice_table.len() < total {
        return;
    }
    if !fdc.slice_table[..total].contains(&UNDECODED_MB) {
        return;
    }

    // A reference is usable when it is a full frame with the same geometry and
    // sample format (FFmpeg drops last_pic/next_pic on mismatch).
    let frame_ref = ref_pic.filter(|r| {
        if r.parity != 3 {
            return false;
        }
        // SAFETY: reference pictures are joined before this frame is
        // dispatched (`join_oldest_in_flight` for every reference frame), so
        // the whole picture is complete and all rows are published.
        let p = unsafe { r.data() };
        p.width == fdc.pic.width
            && p.height == fdc.pic.height
            && p.chroma_format_idc == fdc.pic.chroma_format_idc
            && p.bit_depth == fdc.pic.bit_depth
    });

    let qp = hdr.slice_qp as u8;
    let identity = ref_identity.unwrap_or_else(|| frame_ref.map_or(i32::MIN, |r| r.poc));

    let use_guess_mv = error_concealment;

    // Determine chroma plane dimensions upfront.
    let (_cw, _ch) = chroma_dims(fdc.pic.chroma_format_idc);

    for mb_idx in 0..total {
        if fdc.slice_table[mb_idx] != UNDECODED_MB {
            continue;
        }
        let mb_x = (mb_idx as u32) % fdc.mb_width;
        let mb_y = (mb_idx as u32) / fdc.mb_width;
        match frame_ref {
            Some(r) => {
                if use_guess_mv {
                    guess_mv(fdc, r, mb_x, mb_y);
                } else {
                    copy_colocated_mb(fdc, r, mb_x, mb_y);
                }
                mark_concealed_mb(fdc, mb_idx, mb_x, mb_y, qp, true, identity);
            }
            None => fill_dc_mb(fdc, mb_x, mb_y),
        }
    }
}

/* -------------------------------------------------------------------------- */
/* Motion-vector guessing (FFmpeg `guess_mv`) */
/* -------------------------------------------------------------------------- */

/// Guess a motion vector for a damaged macroblock, mirroring FFmpeg's
/// `guess_mv()` in `error_resilience.c`.
///
/// The function:
/// 1. Predicts MVs from already-decoded neighboring MBs (left, top)
/// 2. Applies motion compensation using the predicted MV
fn guess_mv(fdc: &mut FrameDecodeContext, ref_pic: &RefPic, mb_x: u32, mb_y: u32) {
    // SAFETY: reference picture data is valid and complete at this point.
    let ref_buf = unsafe { ref_pic.data() };

    // --- Neighbor-based MV prediction (core of FFmpeg's guess_mv) ---
    // Gather motion vectors from already-decoded neighbors (left, top).
    // In oxmpeg, already-decoded MBs have their MVs stored in mv_ctx; damaged
    // MBs (still UNDECODED_MB in slice_table) haven't been processed yet, so
    // we only consider neighbors that have been decoded in earlier slices.
    let mb_idx = (mb_y * fdc.mb_width + mb_x) as usize;
    let left_mb_idx = if mb_x > 0 { mb_idx - 1 } else { usize::MAX };
    let top_mb_idx = if mb_y > 0 {
        mb_idx - fdc.mb_width as usize
    } else {
        usize::MAX
    };

    // Collect neighbor MVs: from left and top blocks
    let mut neighbor_mvs: Vec<[i16; 2]> = Vec::new();

    // Left neighbor
    if mb_x > 0 && left_mb_idx < fdc.mb_info.len() && fdc.slice_table[left_mb_idx] != UNDECODED_MB {
        // SAFETY: left_mb_idx is validated above; mv_ctx.mv stores per-4x4-block MVs
        let left_mv = fdc.mv_ctx.mv[left_mb_idx * 16]; // first 4x4 block as representative
        neighbor_mvs.push(left_mv);
    }

    // Top neighbor
    if mb_y > 0 && top_mb_idx < fdc.mb_info.len() && fdc.slice_table[top_mb_idx] != UNDECODED_MB {
        let top_mv = fdc.mv_ctx.mv[top_mb_idx * 16]; // first 4x4 block as representative
        neighbor_mvs.push(top_mv);
    }

    // Pick the best MV from neighbors (median of available neighbors).
    // FFmpeg's guess_mv uses up to 4 neighbors (left, right, top, bottom) and
    // picks the median. Here we use just left+top since right/bottom aren't
    // available yet during forward decode.
    let best_mv = if !neighbor_mvs.is_empty() {
        let mut sorted = neighbor_mvs.clone();
        sorted.sort_by(|a, b| a[0].cmp(&b[0]).then_with(|| a[1].cmp(&b[1])));
        sorted[sorted.len() / 2]
    } else {
        // No neighbors available - use zero MV (same as copy_colocated_mb)
        [0i16; 2]
    };

    // Apply motion compensation using the guessed MV.
    // mc_block handles luma and chroma planes at 4x4 granularity; for a full
    // 16x16 MB we call it once with the full block dimensions.
    let mut scratch = mc::McScratch::new();
    mc::mc_block(
        &mut fdc.pic,
        ref_buf,
        best_mv,
        mb_x,
        mb_y,
        0,
        0,
        16,
        16,
        &mut scratch,
    );
}

/* -------------------------------------------------------------------------- */
/* Copy the co-located MB (zero MV) from `r` into the current picture. */
/* -------------------------------------------------------------------------- */

fn copy_colocated_mb(fdc: &mut FrameDecodeContext, r: &RefPic, mb_x: u32, mb_y: u32) {
    // SAFETY: see `conceal_missing_mbs`; the reference picture is complete.
    let src = unsafe { r.data() };

    // Use mc_block with zero MV to copy the co-located MB. This handles both
    // luma and chroma planes via its internal dispatch.
    let mut scratch = mc::McScratch::new();
    mc::mc_block(
        &mut fdc.pic,
        src,
        [0i16; 2],
        mb_x,
        mb_y,
        0,
        0,
        16,
        16,
        &mut scratch,
    );
}

/* -------------------------------------------------------------------------- */
/* Spatial concealment (FFmpeg `put_dc`) */
/* -------------------------------------------------------------------------- */

/// Spatial concealment: fill the MB with the DC average of its decoded top and
/// left neighbors (FFmpeg's `put_dc`), or a neutral value when no neighbor is
/// available.
fn fill_dc_mb(fdc: &mut FrameDecodeContext, mb_x: u32, mb_y: u32) {
    let mb_idx = (mb_y * fdc.mb_width + mb_x) as usize;
    let has_top = mb_y > 0 && fdc.slice_table[mb_idx - fdc.mb_width as usize] != UNDECODED_MB;
    let has_left = mb_x > 0 && fdc.slice_table[mb_idx - 1] != UNDECODED_MB;
    let (cw, ch) = chroma_dims(fdc.pic.chroma_format_idc);
    let high_depth = !fdc.pic.y16.is_empty();
    let neutral16 = 1u16 << (fdc.pic.bit_depth - 1);

    // Convert to usize for indexing
    let mx = mb_x as usize;
    let my = mb_y as usize;
    let stride = fdc.pic.y_stride;

    // Read top edge row (16 pixels)
    let mut top_sum: u64 = 0;
    let mut top_count = 0u32;
    if has_top && mb_y > 0 {
        let top_row_off = (my - 1) * stride + mx;
        for k in 0..16usize {
            // SAFETY: we're reading within bounds of the picture
            let val = if high_depth && !fdc.pic.y16.is_empty() {
                fdc.pic.y16[top_row_off + k] as u64
            } else {
                fdc.pic.y[top_row_off + k] as u64
            };
            top_sum += val;
        }
        top_count = 16;
    }

    // Read left edge column (16 pixels)
    let mut left_sum: u64 = 0;
    let mut left_count = 0u32;
    if has_left && mb_x > 0 {
        let left_col_off = my * stride + (mx - 1);
        for row in 0..16usize {
            let val = if high_depth && !fdc.pic.y16.is_empty() {
                fdc.pic.y16[left_col_off + row * stride] as u64
            } else {
                fdc.pic.y[left_col_off + row * stride] as u64
            };
            left_sum += val;
        }
        left_count = 16;
    }

    // Calculate DC value
    let dc_val = if top_count > 0 || left_count > 0 {
        ((top_sum + left_sum) / u64::from(top_count + left_count)) as u16
    } else {
        neutral16
    };

    // Fill luma plane
    {
        let dst_off = my * stride + mx;
        for j in 0..16usize {
            for i in 0..16usize {
                let offset = dst_off + j * stride + i;
                if high_depth {
                    fdc.pic.y16[offset] = dc_val;
                } else {
                    fdc.pic.y[offset] = dc_val as u8;
                }
            }
        }
    }

    // Fill chroma planes if applicable
    if cw > 0 && ch > 0 {
        let cstride = fdc.pic.uv_stride;
        let cx = mx * cw;
        let cy = my * ch;

        // Chroma U plane
        {
            let dst_off = cy * cstride + cx;
            let fill_val = (dc_val >> 1) as u8;
            for j in 0..ch {
                for i in 0..cw {
                    fdc.pic.u[dst_off + j * cstride + i] = fill_val;
                }
            }
        }

        // Chroma V plane
        {
            let dst_off = cy * cstride + cx;
            let fill_val = (dc_val >> 1) as u8;
            for j in 0..ch {
                for i in 0..cw {
                    fdc.pic.v[dst_off + j * cstride + i] = fill_val;
                }
            }
        }
    }

    // Fill high-depth planes if applicable
    if high_depth {
        let dst_off = my * stride + mx;
        for j in 0..16usize {
            for i in 0..16usize {
                fdc.pic.y16[dst_off + j * stride + i] = dc_val;
            }
        }
        if cw > 0 && ch > 0 {
            let cstride = fdc.pic.uv_stride;
            let cx = mx * cw;
            let cy = my * ch;
            let cc_dst_off = cy * cstride + cx;
            let fill_u16_val = dc_val;
            for j in 0..ch {
                for i in 0..cw {
                    fdc.pic.u16[cc_dst_off + j * cstride + i] = fill_u16_val;
                    fdc.pic.v16[cc_dst_off + j * cstride + i] = fill_u16_val;
                }
            }
        }
    }
}

/* -------------------------------------------------------------------------- */
/* Record concealed MB state */
/* -------------------------------------------------------------------------- */

/// Record a concealed MB in the per-picture state: deblock info, motion
/// context and slice table.
fn mark_concealed_mb(
    fdc: &mut FrameDecodeContext,
    mb_idx: usize,
    mb_x: u32,
    mb_y: u32,
    qp: u8,
    from_ref: bool,
    ref_identity: i32,
) {
    fdc.slice_table[mb_idx] = fdc.current_slice;
    fdc.mb_field_flag[mb_idx] = false;
    fdc.mb_kind[mb_idx] = if from_ref {
        direct::MBK_16X16
    } else {
        direct::MBK_INTRA
    };

    let ref_idx = if from_ref { 0 } else { -1 };
    for blk in 0..16 {
        fdc.mv_ctx
            .set_raw(mb_x, mb_y, blk, [0, 0], ref_idx, ref_idx);
        fdc.mv_ctx.set_l1_raw(mb_x, mb_y, blk, [0, 0], -1, -1);
    }

    let identity = if from_ref { ref_identity } else { i32::MIN };
    fdc.mb_info[mb_idx] = crate::deblock::MbDeblockInfo {
        is_intra: !from_ref,
        qp,
        list_count: 1,
        non_zero_count: [0; 48],
        ref_poc: [identity; 16],
        mv: [[0; 2]; 16],
        ref_poc_l1: [i32::MIN; 16],
        mv_l1: [[0; 2]; 16],
        transform_8x8: false,
        cbp: 0,
        is_cabac: false,
        mb_field: false,
    };
}
