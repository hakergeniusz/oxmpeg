#![deny(unsafe_op_in_unsafe_fn)]
#![allow(unsafe_code)] // verified FFmpeg-derived SIMD/FFI/tile-threading kernels
// H.264 macroblock decode orchestrator.
//
// Decodes a single macroblock by calling CAVLC, dequant, intra prediction,
// and IDCT in the correct order. Handles I_4x4, I_16x16, and I_PCM macroblocks.
//
// Reference: FFmpeg libavcodec/h264_mb.c, h264_slice.c

use std::sync::{Arc, Mutex};

use oxmpeg_codec::bitstream::BitReadBE;
use oxmpeg_core::error::Result;
use tracing::{debug, trace};

use crate::cavlc::{Macroblock, NeighborContext, decode_mb_cavlc};
use crate::deblock::{MbDeblockInfo, PictureBuffer, SliceDeblockParams};
use crate::dequant::{self, Dequant4Table, Dequant8Table};
use crate::direct;
use crate::idct;
use crate::intra_pred;
use crate::mc;
use crate::mvpred::{self, MvContext};
use crate::pps::Pps;
use crate::shared_picture::{BufferPool, PicHandle, PictureFormat, RefPic};
use crate::slice::{SliceHeader, SliceType};
use crate::sp;
use crate::sps::Sps;

// ---------------------------------------------------------------------------
// Per-MB pixel checksum for pipeline-stage tracing
// ---------------------------------------------------------------------------

/// Compute a quick sum of all pixel values in an MB-sized block of a plane.
/// Used for per-MB reconstruction checksums to compare against FFmpeg.
/// Uses (offset, stride) for MBAFF field-mode compatibility.
fn mb_plane_sum(plane: &[u8], offset: usize, stride: usize, size: u32) -> u32 {
    let mut sum = 0u32;
    for dy in 0..size as usize {
        let row_start = offset + dy * stride;
        for dx in 0..size as usize {
            sum = sum.wrapping_add(plane[row_start + dx] as u32);
        }
    }
    sum
}

// ---------------------------------------------------------------------------
// Block scanning order
// ---------------------------------------------------------------------------

/// Maps 4x4 block index (0..15) to (blk_x, blk_y) within the macroblock.
/// Blocks are scanned in raster order within 8x8 blocks:
///   Block 0..3  = top-left 8x8
///   Block 4..7  = top-right 8x8
///   Block 8..11 = bottom-left 8x8
///   Block 12..15 = bottom-right 8x8
pub(crate) const BLOCK_INDEX_TO_XY: [(u32, u32); 16] = [
    (0, 0),
    (1, 0),
    (0, 1),
    (1, 1),
    (2, 0),
    (3, 0),
    (2, 1),
    (3, 1),
    (0, 2),
    (1, 2),
    (0, 3),
    (1, 3),
    (2, 2),
    (3, 2),
    (2, 3),
    (3, 3),
];

/// Maps block index (0..15) to a raster-order index (row-major 4x4 grid)
/// for neighbor context lookups.
/// raster_idx = blk_y * 4 + blk_x
#[inline]
pub(crate) fn block_to_raster(block: usize) -> usize {
    let (bx, by) = BLOCK_INDEX_TO_XY[block];
    (by * 4 + bx) as usize
}

// ---------------------------------------------------------------------------
// MBAFF neighbor indices
// ---------------------------------------------------------------------------

/// Pre-computed MBAFF neighbor MB indices for context derivation.
///
/// Matches FFmpeg's `fill_decode_neighbors()` output: `left_mb_xy[LTOP]`,
/// `left_mb_xy[LBOT]`, and `top_mb_xy`. For non-MBAFF (progressive) frames,
/// these are just `mb_idx - 1` / `mb_idx - mb_width`. For MBAFF with mixed
/// field/frame pairs, the indices are adjusted per spec Table 6-4.
///
/// `None` means the neighbor is unavailable (out of bounds or different slice).
///
/// Reference: FFmpeg h264_mvpred.h:487-574 (`fill_decode_neighbors`).
#[derive(Clone, Debug)]
pub struct MbaffNeighbors {
    /// Left neighbor MB index (LTOP). Used by most left-context lookups.
    pub left_idx: Option<usize>,
    /// Left neighbor MB index (LBOT). May differ from `left_idx` when
    /// the current MB is field-mode and the left pair has different mode.
    pub left_idx_bot: Option<usize>,
    /// Top neighbor MB index.
    pub top_idx: Option<usize>,
    /// Left block remapping option (0-3) for MBAFF field/frame mode mismatch.
    ///
    /// Selects which sub-blocks of the left neighbor MB are used for NNZ,
    /// CBP, and intra4x4 mode context. See FFmpeg `left_block_options[4][32]`
    /// in h264_mvpred.h:491-496.
    ///
    /// - 0: default (same mode or non-MBAFF)
    /// - 1: bottom pair, curr frame, left field
    /// - 2: top pair, curr frame, left field
    /// - 3: curr field, left frame
    pub left_block_option: u8,
}

/// FFmpeg `fill_decode_caches` sample availability for an intra MB.
///
/// Returns `(top_available, left_mask)`. `left_mask` keeps FFmpeg's
/// per-4x4-block-row bits: `0x8000` row 0, `0x2000` row 1, `0x80` row 2,
/// `0x20` row 3. Chroma and I_16x16 test rows 0 and 2 through `0x8080`.
///
/// The MBAFF case is why a single availability boolean is not enough: when
/// the left pair is coded in the other field/frame mode, a field-coded MB
/// takes its rows 0-1 left context from the pair's top MB and rows 2-3 from
/// the bottom MB (h264_mvpred.h:609-631), so FFmpeg can use samples that a
/// whole-MB flag drops.
fn intra_sample_avail(
    ctx: &FrameDecodeContext,
    nb: &MbaffNeighbors,
    constrained: bool,
) -> (bool, u16) {
    let mb_width = ctx.mb_width as usize;
    let intra_ok = |idx: usize| -> bool {
        idx < ctx.mb_info.len() && (!constrained || ctx.mb_info[idx].is_intra)
    };

    let top = nb.top_idx.is_some_and(intra_ok);

    let Some(ltop) = nb.left_idx else {
        return (top, 0);
    };
    if !ctx.is_mbaff {
        return (top, if intra_ok(ltop) { 0xFFFF } else { 0x5F5F });
    }
    let left_field = ctx.mb_field_flag.get(ltop).copied().unwrap_or(false);
    if left_field != ctx.mb_field {
        if ctx.mb_field {
            // Current field, left frame: rows 0-1 read the left pair's top
            // MB, rows 2-3 its bottom MB (h264_mvpred.h:611-617).
            let mut mask = 0xFFFF;
            if !intra_ok(ltop) {
                mask &= 0x5FFF;
            }
            if let Some(lbot) = nb.left_idx_bot
                && !intra_ok(lbot)
            {
                mask &= 0xFF5F;
            }
            (top, mask)
        } else {
            // Current frame, left field: FFmpeg requires both MBs of the
            // left pair to be intra (h264_mvpred.h:620-626).
            let below = ltop + mb_width;
            let below_ok = below < ctx.mb_info.len()
                && ctx.slice_table[below] == ctx.current_slice
                && (!constrained || ctx.mb_info[below].is_intra);
            (
                top,
                if intra_ok(ltop) && below_ok {
                    0xFFFF
                } else {
                    0x5F5F
                },
            )
        }
    } else if intra_ok(ltop) {
        (top, 0xFFFF)
    } else {
        (top, 0x5F5F)
    }
}

/// Compute MBAFF-aware neighbor MB indices for context derivation.
///
/// For progressive (`!is_mbaff`), returns simple indices.
/// For MBAFF, adjusts based on current/neighbor field/frame mode.
///
/// Reference: FFmpeg h264_mvpred.h:487-574 (`fill_decode_neighbors`).
#[allow(clippy::too_many_arguments)] // mirrors FFmpeg fill_decode_neighbors parameter set
pub fn compute_mbaff_neighbors(
    mb_x: u32,
    mb_y: u32,
    mb_width: u32,
    is_mbaff: bool,
    curr_field: bool,
    mb_field_flags: &[bool],
    slice_table: &[u16],
    current_slice: u16,
) -> MbaffNeighbors {
    let mb_idx = (mb_y * mb_width + mb_x) as usize;
    let mb_stride = mb_width as usize;

    if !is_mbaff {
        // Progressive: simple indices with slice boundary check
        let left = if mb_x > 0 {
            let li = mb_idx - 1;
            if slice_table[li] == current_slice {
                Some(li)
            } else {
                None
            }
        } else {
            None
        };
        // Field pictures address the MB row above in the same field, which is
        // two frame MB rows up (FFmpeg h264_mvpred.h top_xy = mb_xy - (mb_stride << MB_FIELD)).
        let top_stride = if curr_field { 2 * mb_stride } else { mb_stride };
        let top = if mb_idx >= top_stride {
            let ti = mb_idx - top_stride;
            if slice_table[ti] == current_slice {
                Some(ti)
            } else {
                None
            }
        } else {
            None
        };
        return MbaffNeighbors {
            left_idx: left,
            left_idx_bot: left,
            top_idx: top,
            left_block_option: 0,
        };
    }

    // --- MBAFF ---
    // Default: same as progressive but top uses field-adjusted stride
    // FFmpeg: top_xy = mb_xy - (mb_stride << MB_FIELD)
    let top_stride = if curr_field { 2 * mb_stride } else { mb_stride };
    let mut top_xy = if mb_idx >= top_stride {
        mb_idx - top_stride
    } else {
        usize::MAX
    };

    let mut left_xy_top = if mb_x > 0 { mb_idx - 1 } else { usize::MAX };
    let mut left_xy_bot = left_xy_top;
    let mut left_block_option = 0u8;

    if mb_x > 0 {
        let left_is_field = mb_field_flags.get(mb_idx - 1).copied().unwrap_or(false);
        let mode_mismatch = left_is_field != curr_field;

        if mb_y & 1 == 1 {
            // Bottom of pair
            if mode_mismatch {
                // Left = top of left pair
                let top_of_left = if mb_idx > mb_stride {
                    mb_idx - mb_stride - 1
                } else {
                    usize::MAX
                };
                left_xy_top = top_of_left;
                left_xy_bot = top_of_left;
                if curr_field && top_of_left != usize::MAX {
                    // Current is field: LBOT = bottom of left pair
                    left_xy_bot = top_of_left + mb_stride;
                    left_block_option = 3;
                } else {
                    left_block_option = 1;
                }
            }
        } else if mode_mismatch {
            // Top of pair
            if curr_field {
                // Current field, left frame: LBOT = bottom of left pair
                left_xy_bot = left_xy_top + mb_stride;
                left_block_option = 3;
            } else {
                // Current frame, left field: no index change
                left_block_option = 2;
            }
        }
    }

    // Top adjustment for top-of-pair field-mode current
    if curr_field && mb_y & 1 == 0 && top_xy != usize::MAX && top_xy < mb_field_flags.len() {
        // If above neighbor pair is frame-mode, adjust top to bottom of above pair
        let above_is_field = mb_field_flags.get(top_xy).copied().unwrap_or(false);
        if !above_is_field {
            top_xy += mb_stride;
        }
    }

    // Apply slice boundary checks
    let left_top = if left_xy_top != usize::MAX
        && left_xy_top < slice_table.len()
        && slice_table[left_xy_top] == current_slice
    {
        Some(left_xy_top)
    } else {
        None
    };
    let left_bot = if left_xy_bot != usize::MAX
        && left_xy_bot < slice_table.len()
        && slice_table[left_xy_bot] == current_slice
    {
        Some(left_xy_bot)
    } else {
        None
    };
    let top = if top_xy != usize::MAX
        && top_xy < slice_table.len()
        && slice_table[top_xy] == current_slice
    {
        Some(top_xy)
    } else {
        None
    };

    MbaffNeighbors {
        left_idx: left_top,
        left_idx_bot: left_bot,
        top_idx: top,
        left_block_option,
    }
}

/// Compute MBAFF-aware neighbor indices for CABAC skip context.
///
/// The skip function uses DIFFERENT neighbor logic from `fill_decode_neighbors`:
/// it works at the pair level and has its own field/frame adjustment.
///
/// Reference: FFmpeg h264_cabac.c:1336-1371 (`decode_cabac_mb_skip`).
#[allow(clippy::too_many_arguments)] // mirrors FFmpeg decode_cabac_mb_skip parameter set
pub fn mbaff_skip_neighbors(
    mb_x: u32,
    mb_y: u32,
    mb_width: u32,
    is_mbaff: bool,
    curr_field: bool,
    mb_field_flags: &[bool],
    slice_table: &[u16],
    current_slice: u16,
) -> (Option<usize>, Option<usize>) {
    let mb_stride = mb_width as usize;

    if !is_mbaff {
        let mb_idx = (mb_y * mb_width + mb_x) as usize;
        let left = if mb_x > 0 {
            let li = mb_idx - 1;
            if slice_table[li] == current_slice {
                Some(li)
            } else {
                None
            }
        } else {
            None
        };
        // Same field-aware top as compute_mbaff_neighbors.
        let top_stride = if curr_field { 2 * mb_stride } else { mb_stride };
        let top = if mb_idx >= top_stride {
            let ti = mb_idx - top_stride;
            if slice_table[ti] == current_slice {
                Some(ti)
            } else {
                None
            }
        } else {
            None
        };
        return (left, top);
    }

    // MBAFF skip: mb_xy = mb_x + (mb_y & ~1) * mb_stride (top of pair)
    let pair_top_xy = mb_x as usize + ((mb_y & !1) as usize) * mb_stride;

    // Left (mba_xy): starts at top of left pair
    let mba = if mb_x > 0 {
        let mut mba_xy = pair_top_xy - 1;
        if mb_y & 1 == 1 {
            // Bottom MB: if left is same slice and same field/frame mode, go to bottom
            if mba_xy < slice_table.len()
                && slice_table[mba_xy] == current_slice
                && curr_field == mb_field_flags.get(mba_xy).copied().unwrap_or(false)
            {
                mba_xy += mb_stride;
            }
        }
        if mba_xy < slice_table.len() && slice_table[mba_xy] == current_slice {
            Some(mba_xy)
        } else {
            None
        }
    } else {
        None
    };

    // Top (mbb_xy)
    let mbb = if curr_field {
        // Field mode: mbb = pair_top - stride (= bottom of above pair)
        if pair_top_xy >= mb_stride {
            let mut mbb_xy = pair_top_xy - mb_stride;
            // If top of current pair and above is field-mode, go to top of above pair
            if mb_y & 1 == 0
                && mbb_xy < slice_table.len()
                && slice_table[mbb_xy] == current_slice
                && mb_field_flags.get(mbb_xy).copied().unwrap_or(false)
                && mbb_xy >= mb_stride
            {
                mbb_xy -= mb_stride;
            }
            if mbb_xy < slice_table.len() && slice_table[mbb_xy] == current_slice {
                Some(mbb_xy)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        // Frame mode: mbb = mb_x + (mb_y - 1) * stride
        if mb_y > 0 {
            let mbb_xy = mb_x as usize + (mb_y as usize - 1) * mb_stride;
            if mbb_xy < slice_table.len() && slice_table[mbb_xy] == current_slice {
                Some(mbb_xy)
            } else {
                None
            }
        } else {
            None
        }
    };

    (mba, mbb)
}

// ---------------------------------------------------------------------------
// Frame-level decode context
// ---------------------------------------------------------------------------

/// Colocated picture data from L1[0], used by B-slice direct prediction.
///
/// Mirrors the fields of FFmpeg's `H264Picture` that `h264_direct.c` reads:
/// per-4x4 motion vectors, 8x8 reference indices (raw and frame-domain),
/// per-MB type classification, and the reference POC tables.
#[derive(Default, Clone)]
pub struct ColPic {
    /// Effective POC of the L1[0] reference entry.
    pub poc: i32,
    /// Top/bottom field POCs of the colocated picture.
    pub field_poc: [i32; 2],
    /// frame_num of the colocated picture.
    pub frame_num: u32,
    /// True when the colocated picture is an MBAFF frame.
    pub mbaff: bool,
    /// True when the colocated picture was coded as separate fields
    /// (FFmpeg H264Picture.field_picture).
    pub field_picture: bool,
    /// Parity of the L1[0] list entry: 1 top, 2 bottom, 3 frame.
    pub reference: u8,
    /// True when L1[0] is a long-term reference.
    pub long_ref: bool,
    /// Per-4x4 L0 motion vectors (FFmpeg `motion_val[0]` layout).
    pub mv_l0: Vec<[i16; 2]>,
    /// Per-4x4 L1 motion vectors.
    pub mv_l1: Vec<[i16; 2]>,
    /// Per-4x4 L0 reference indices (frame domain).
    pub ref_l0: Vec<i8>,
    /// Per-4x4 L1 reference indices (frame domain).
    pub ref_l1: Vec<i8>,
    /// Per-8x8 raw L0 reference indices (FFmpeg `ref_index[0]` layout).
    pub raw_l0: Vec<i8>,
    /// Per-8x8 raw L1 reference indices.
    pub raw_l1: Vec<i8>,
    /// Per-MB intra flag.
    pub mb_intra: Vec<bool>,
    /// Per-MB field (interlaced) flag.
    pub mb_field: Vec<bool>,
    /// Per-MB classification bits (`direct::MBK_*`).
    pub mb_kind: Vec<u8>,
    /// Encoded L0 reference POCs: `4 * frame_num + (reference & 3)`.
    pub ref_enc_l0: Vec<i32>,
    /// Encoded L1 reference POCs.
    pub ref_enc_l1: Vec<i32>,
    /// Per-field encoded L0 reference POCs (FFmpeg ref_poc[field][0]).
    pub ref_enc_field_l0: [Vec<i32>; 2],
    /// Per-field encoded L1 reference POCs.
    pub ref_enc_field_l1: [Vec<i32>; 2],
}

/// Per-slice direct-mode state, mirroring FFmpeg's `H264SliceContext` fields
/// consumed by `h264_direct.c`.
#[derive(Clone)]
pub struct DirectCtx {
    /// Current picture top/bottom field POCs.
    pub cur_field_poc: [i32; 2],
    /// Current picture structure: 1 top field, 2 bottom field, 3 frame.
    pub picture_structure: u8,
    /// Field of the colocated picture chosen for a frame current MB.
    pub col_parity: usize,
    /// Row offset for colocated field/frame mismatch.
    pub col_fieldoff: isize,
    /// Map from colocated refs to current L0 refs (frame view).
    pub map_col_to_list0: [[i32; 48]; 2],
    /// Map from colocated refs to current L0 refs (field view, per field).
    pub map_col_to_list0_field: [[[i32; 48]; 2]; 2],
    /// Temporal distance scale factor per current L0 ref.
    pub dist_scale_factor: [i32; 32],
    /// Temporal distance scale factor per field view.
    pub dist_scale_factor_field: [[i32; 32]; 2],
    /// Frame POCs of the current L0 references.
    pub l0_poc: Vec<i32>,
    /// Field POCs of the current L0 references.
    pub l0_field_poc: Vec<[i32; 2]>,
    /// Encoded current L0 refs: `4 * frame_num + (reference & 3)`.
    pub l0_enc: Vec<i32>,
    /// Encoded current L0 field entries (`[16 + 2*i + r]` layout).
    pub l0_enc_field: Vec<i32>,
    /// True when the current L0 ref is a long-term reference.
    pub l0_long: Vec<bool>,
}

impl Default for DirectCtx {
    fn default() -> Self {
        Self {
            cur_field_poc: [0; 2],
            picture_structure: 3,
            col_parity: 1,
            col_fieldoff: 0,
            map_col_to_list0: [[0; 48]; 2],
            map_col_to_list0_field: [[[0; 48]; 2]; 2],
            dist_scale_factor: [0; 32],
            dist_scale_factor_field: [[0; 32]; 2],
            l0_poc: Vec::new(),
            l0_field_poc: Vec::new(),
            l0_enc: Vec::new(),
            l0_enc_field: Vec::new(),
            l0_long: Vec::new(),
        }
    }
}
/// Frame-level decode context.
pub struct FrameDecodeContext {
    pub pic: PicHandle,
    pub mb_info: Vec<MbDeblockInfo>,
    pub neighbor_ctx: NeighborContext,
    /// Current QP (starts from PPS init_qp + slice_qp_delta, modified per-MB).
    pub qp: u8,
    /// Per-plane chroma QP for the current MB (computed by `apply_macroblock`).
    /// Cached here so the high-depth reconstruction pass can apply chroma
    /// residual after motion compensation without re-parsing the PPS.
    pub chroma_qp: [u8; 2],
    pub mb_width: u32,
    pub mb_height: u32,
    /// Pre-computed dequantization tables.
    pub dequant4: Dequant4Table,
    /// Pre-computed 8x8 dequantization tables (High profile).
    pub dequant8: Dequant8Table,
    /// Per-MB transform_size_8x8_flag for deblocking edge selection.
    pub transform_8x8: Vec<bool>,
    /// Per-MB interlace flag for MBAFF. True if the MB was decoded in field mode.
    /// Used for neighbor lookups across field/frame pair boundaries.
    pub mb_field_flag: Vec<bool>,
    /// Motion vector context for inter prediction across MBs.
    pub mv_ctx: MvContext,
    /// Per-MB slice number for cross-slice neighbor availability.
    /// H.264 spec requires neighbors from different slices to be unavailable.
    pub slice_table: Vec<u16>,
    /// Current slice number (incremented per slice within a frame).
    pub current_slice: u16,
    /// Colocated picture data from L1[0], for B-slice direct prediction.
    pub col: ColPic,
    /// Per-slice direct-mode state (maps, scale factors, field views).
    pub dct: DirectCtx,
    /// Per-MB classification bits for this picture (stored into the DPB for
    /// later use as colocated picture). See `direct::MBK_*`.
    pub mb_kind: Vec<u8>,
    /// Per-8x8 raw reference indices for this picture (4 per MB, L0/L1).
    /// Raw = FFmpeg's field-domain `ref_index` values for MBAFF field MBs.
    pub mb_raw_l0: Vec<i8>,
    pub mb_raw_l1: Vec<i8>,
    /// Classification of the last direct-mode MB (from `direct::pred_direct`).
    pub direct_mb_kind: u8,
    /// PPS constrained_intra_pred flag: inter neighbor pixels unavailable for intra prediction.
    pub constrained_intra_pred: bool,
    /// SPS direct_8x8_inference_flag: when false, spatial direct uses 4x4 col blocks.
    pub direct_8x8_inference_flag: bool,
    /// Current frame's L0 ref POCs (for temporal direct dist_scale_factor).
    pub cur_l0_ref_poc: Vec<i32>,
    /// Current frame's L0 reference identities for deblocking:
    /// DPB slot * 4 + field parity (1 top, 2 bottom, 3 frame). Matches
    /// FFmpeg's ref2frm value, which distinguishes the two fields of a pair
    /// even though they share a DPB slot.
    pub cur_l0_ref_dpb: Vec<usize>,
    /// Current frame's L1 ref POCs (for implicit weighted bipred).
    pub cur_l1_ref_poc: Vec<i32>,
    /// Current frame's L1 reference identities for deblocking:
    /// DPB slot * 4 + field parity (see cur_l0_ref_dpb).
    pub cur_l1_ref_dpb: Vec<usize>,
    /// Current picture POC (for temporal direct dist_scale_factor).
    pub cur_poc: i32,
    /// Current slice parity: 0 = top field, 1 = bottom field, 2 = frame.
    pub field_parity: u8,
    /// Field POC of the colocated L1[0] field (FFmpeg ref_list[1][0].poc).
    pub col_field_poc: i32,
    /// Colocated picture reference POCs per field parity and list.
    pub col_ref_field_poc_l0: [Vec<i32>; 2],
    pub col_ref_field_poc_l1: [Vec<i32>; 2],
    /// Row offset to the colocated MB for the current field parity
    /// (FFmpeg H264SliceContext.col_fieldoff).
    pub col_fieldoff: i32,
    /// Field POCs of the L0 reference entries (FFmpeg ref_list[0][i].poc).
    pub cur_l0_ref_field_poc: Vec<i32>,
    /// FFmpeg dist_scale_factor per L0 reference.
    pub dist_scale_factor: Vec<i32>,
    /// FFmpeg map_col_to_list0[list][ref] mapping col ref_idx to current L0.
    pub map_col_to_list0: [Vec<i32>; 2],
    /// Field POCs of the current picture (FFmpeg H264Picture.field_poc;
    /// i32::MAX = field not decoded yet).
    pub cur_field_poc: [i32; 2],
    /// Per-field reference POCs of the current picture's slices, accumulated
    /// across the field pair (FFmpeg H264Picture.ref_poc[field][list]).
    pub cur_ref_poc_field_l0: [Vec<i32>; 2],
    pub cur_ref_poc_field_l1: [Vec<i32>; 2],
    /// Per-field encoded reference POCs of the current picture's slices
    /// (FFmpeg H264Picture.ref_poc[field][list], 4 * frame_num + (reference & 3)).
    pub cur_ref_enc_field_l0: [Vec<i32>; 2],
    pub cur_ref_enc_field_l1: [Vec<i32>; 2],
    /// Pre-computed implicit weights for weighted_bipred_idc=2.
    /// `implicit_weight[ref0][ref1][field]` = w0 weight for the biweight
    /// formula (w1 = 64 - w0, log2_denom = 5, offset = 0), mirroring FFmpeg's
    /// `H264SliceContext.pwt.implicit_weight[48][48][2]`. For MBAFF pictures
    /// refs 16 + 2*i + p are the p-th field of reference i, and `field` is the
    /// current MB parity (`mb_y & 1`); field-coded MBs address the table with
    /// `(16 + raw) ^ (mb_y & 1)` (h264_mb_template.c:83-90, h264_mb.c:425).
    pub implicit_weight: Vec<Vec<[i32; 2]>>,
    /// Previous macroblock's qscale_diff (used by CABAC to select mb_qp_delta context).
    pub last_qscale_diff: i32,
    /// Per-slice deblocking filter parameters.
    /// Indexed by slice number (fdc.current_slice).
    pub slice_deblock_params: Vec<SliceDeblockParams>,
    /// True if chroma planes exist (chroma_format_idc != 0).
    /// When false (monochrome), chroma bitstream data is absent and U/V planes are 128-filled.
    pub decode_chroma: bool,
    /// FFmpeg's `decode_chroma` entropy flag: true only for 4:2:0/4:2:2.
    /// In 4:4:4 the chroma syntax is coded with the luma residual syntax
    /// (decode_luma_residual for p=1,2), so this is false there.
    pub entropy_chroma: bool,
    /// True if the SPS has frame_mbs_only_flag=false (MBAFF capable).
    /// Used by `compute_mbaff_neighbors` to decide neighbor addressing.
    pub is_mbaff: bool,
    /// True when the picture uses FMO. Disables the row-order inline
    /// deblock/publish path; the frame is deblocked in raster order at the end.
    pub fmo_active: bool,
    /// MBAFF field-coded MB flag. When true, this MB is part of a field-coded pair:
    /// stride is doubled (writes to every other row), and the bottom field (mb_y & 1 == 1)
    /// starts one row below the pair's top-left corner.
    /// Set by the decoder loop before calling apply_macroblock/decode_macroblock.
    pub mb_field: bool,
    /// Structure (1 = top, 2 = bottom) of the first field of a PAFF picture
    /// being decoded, or 0 for a frame picture / lone field. Slices of the
    /// first field decode first; the second field's first slice flushes the
    /// first field's last row (FFmpeg h264_slice_init order).
    pub paff_first_structure: u8,
    /// Pre-allocated scratch buffers for motion compensation (eliminates per-call heap allocs).
    pub mc_scratch: mc::McScratch,
    /// Pre-allocated scratch buffer for bi-prediction luma L1 (max 16x16 = 256 bytes).
    pub bi_scratch_y: [u8; 256],
    /// Pre-allocated scratch buffer for bi-prediction chroma-U L1 (max 8x8 = 64 bytes).
    pub bi_scratch_u: [u8; 128],
    /// Pre-allocated scratch buffer for bi-prediction chroma-V L1 (max 8x8 = 64 bytes).
    pub bi_scratch_v: [u8; 128],
    /// When true, inline deblocking is suppressed during decode.
    /// Used by the multi-slice parallel decode path, which runs a serial
    /// deblock pass after all slices complete (FFmpeg's `postpone_filter` model).
    pub postpone_deblock: bool,
}

impl FrameDecodeContext {
    /// Create a new frame decode context for the given SPS and PPS.
    /// If `buffer_pool` is provided, acquires the PictureBuffer from it
    /// (reusing a previous allocation when possible).
    pub fn new(sps: &Sps, pps: &Pps, buffer_pool: Option<&Arc<Mutex<BufferPool>>>) -> Self {
        let mb_width = sps.mb_width;
        let mb_height = sps.mb_height;
        let width = mb_width * 16;
        let height = mb_height * 16;

        let decode_chroma = sps.chroma_format_idc != 0;
        let entropy_chroma = matches!(sps.chroma_format_idc, 1 | 2);
        // Monochrome: fill U/V with 128 (mid-gray). FFmpeg outputs monochrome as
        // yuv420p with U/V=128, not gray8. Chroma prediction/MC on 128-filled planes
        // naturally produces 128, so no additional guards needed in reconstruction.
        let uv_fill = if decode_chroma { 0u8 } else { 128u8 };
        let bit_depth = sps.bit_depth_luma;
        let chroma_format_idc = sps.chroma_format_idc;
        let (shift_w, shift_h) = match chroma_format_idc {
            1 => (1, 1),
            2 => (1, 0),
            3 => (0, 0),
            _ => (1, 1),
        };
        let uv_stride = (width >> shift_w) as usize;
        let uv_height = (height >> shift_h) as usize;
        let uv_fill16 = if bit_depth > 8 {
            1u16 << (bit_depth - 1)
        } else {
            u16::from(uv_fill)
        };

        let pic = if let Some(pool) = buffer_pool {
            let buf = pool.lock().unwrap().acquire(PictureFormat {
                width,
                height,
                mb_width,
                mb_height,
                uv_fill,
                bit_depth,
                chroma_format_idc,
            });
            PicHandle::new_pooled(buf, pool)
        } else {
            let y_stride = width as usize;
            let (y16, u16, v16) = if bit_depth > 8 {
                (
                    vec![0u16; y_stride * height as usize],
                    vec![uv_fill16; uv_stride * uv_height],
                    vec![uv_fill16; uv_stride * uv_height],
                )
            } else {
                (Vec::new(), Vec::new(), Vec::new())
            };
            PicHandle::new(PictureBuffer {
                y: vec![0u8; y_stride * height as usize],
                u: vec![uv_fill; uv_stride * uv_height],
                v: vec![uv_fill; uv_stride * uv_height],
                y16,
                u16,
                v16,
                y_stride,
                uv_stride,
                width,
                height,
                mb_width,
                mb_height,
                bit_depth,
                chroma_format_idc,
            })
        };

        let total_mbs = (mb_width * mb_height) as usize;

        // Log dequant table checksums for diagnosing scaling matrix issues
        debug!(
            dq4_intra_y_sum = pps.scaling_matrix4[0]
                .iter()
                .map(|&x| x as u32)
                .sum::<u32>(),
            dq4_inter_y_sum = pps.scaling_matrix4[3]
                .iter()
                .map(|&x| x as u32)
                .sum::<u32>(),
            dq8_intra_y_sum = pps.scaling_matrix8[0]
                .iter()
                .map(|&x| x as u32)
                .sum::<u32>(),
            dq8_inter_y_sum = pps.scaling_matrix8[3]
                .iter()
                .map(|&x| x as u32)
                .sum::<u32>(),
            scaling_present = pps.scaling_matrix_present,
            "DEQUANT_TABLES"
        );

        Self {
            pic,
            mb_info: vec![MbDeblockInfo::default(); total_mbs],
            neighbor_ctx: NeighborContext::new(mb_width),
            qp: 0,
            chroma_qp: [0, 0],
            mb_width,
            mb_height,
            dequant4: Dequant4Table::new(
                &pps.scaling_matrix4,
                sps.bit_depth_luma,
                sps.transform_bypass,
            ),
            dequant8: Dequant8Table::new(
                &pps.scaling_matrix8,
                sps.bit_depth_luma,
                sps.transform_bypass,
            ),
            transform_8x8: vec![false; total_mbs],
            mb_field_flag: vec![false; total_mbs],
            mv_ctx: MvContext::new(mb_width, mb_height),
            slice_table: vec![u16::MAX; total_mbs],
            current_slice: 0,
            col: ColPic::default(),
            dct: DirectCtx::default(),
            mb_kind: vec![0u8; total_mbs],
            mb_raw_l0: vec![-1i8; total_mbs * 4],
            mb_raw_l1: vec![-1i8; total_mbs * 4],
            direct_mb_kind: 0,
            constrained_intra_pred: pps.constrained_intra_pred,
            direct_8x8_inference_flag: sps.direct_8x8_inference_flag,
            cur_l0_ref_poc: Vec::new(),
            cur_l0_ref_dpb: Vec::new(),
            cur_l1_ref_poc: Vec::new(),
            cur_l1_ref_dpb: Vec::new(),
            cur_poc: 0,
            field_parity: 2,
            col_field_poc: 0,
            col_ref_field_poc_l0: [Vec::new(), Vec::new()],
            col_ref_field_poc_l1: [Vec::new(), Vec::new()],
            col_fieldoff: 0,
            cur_l0_ref_field_poc: Vec::new(),
            dist_scale_factor: Vec::new(),
            map_col_to_list0: [Vec::new(), Vec::new()],
            cur_field_poc: [i32::MAX, i32::MAX],
            cur_ref_poc_field_l0: [Vec::new(), Vec::new()],
            cur_ref_poc_field_l1: [Vec::new(), Vec::new()],
            cur_ref_enc_field_l0: [Vec::new(), Vec::new()],
            cur_ref_enc_field_l1: [Vec::new(), Vec::new()],
            implicit_weight: Vec::new(),
            last_qscale_diff: 0,
            slice_deblock_params: Vec::new(),
            decode_chroma,
            entropy_chroma,
            is_mbaff: !sps.frame_mbs_only_flag && sps.mb_aff,
            fmo_active: false,
            mb_field: false,
            paff_first_structure: 0,
            mc_scratch: mc::McScratch::new(),
            bi_scratch_y: [0u8; 256],
            bi_scratch_u: [0u8; 128],
            bi_scratch_v: [0u8; 128],
            postpone_deblock: false,
        }
    }

    /// Compute implicit weights for weighted_bipred_idc=2.
    ///
    /// Mirrors FFmpeg's `implicit_weight_table()` (h264_slice.c:695-760).
    /// For each (ref0, ref1) pair, computes w0 from POC distances:
    ///   td = clip(-128, 127, POC[ref1] - POC[ref0])
    ///   tb = clip(-128, 127, POC[current] - POC[ref0])
    ///   dist_scale_factor = (tb * ((16384 + abs(td)/2) / td) + 32) >> 8
    ///   w0 = 64 - dist_scale_factor  (if in range [-64, 128])
    ///
    /// `ref0_field_poc`/`ref1_field_poc` are the parent pictures' field POCs for
    /// each reference list entry; they are only used for MBAFF, where the table
    /// gets per-field entries indexed `16 + 2*i + p` (FFmpeg's
    /// `h264_fill_mbaff_ref_list` field views) computed from the current
    /// field's POC.
    pub fn compute_implicit_weights(
        &mut self,
        ref0_field_poc: &[[i32; 2]],
        ref1_field_poc: &[[i32; 2]],
    ) {
        let cur_poc = self.cur_poc;
        let ref_count0 = self.cur_l0_ref_poc.len();
        let ref_count1 = self.cur_l1_ref_poc.len();
        // FFmpeg FRAME_MBAFF(h): frame picture with MB-adaptive frame/field
        // coding. Only then are the per-field tables built.
        let frame_mbaff = self.is_mbaff;

        // Early exit: single ref on each list with symmetric POC → no
        // weighting. FFmpeg skips this shortcut for MBAFF: the frame POCs can
        // be symmetric while the field POCs (and thus the field weights) are
        // not.
        if !frame_mbaff
            && ref_count0 == 1
            && ref_count1 == 1
            && self.cur_l0_ref_poc[0] as i64 + self.cur_l1_ref_poc[0] as i64 == 2 * cur_poc as i64
        {
            self.implicit_weight = vec![vec![[32, 32]; ref_count1]; ref_count0];
            return;
        }

        // FFmpeg sizes the table [48][48][2]. Entries not covered by a table
        // init keep the neutral weight 32; a valid ref index never addresses
        // them.
        let (n0, n1) = if frame_mbaff {
            (16 + 2 * ref_count0, 16 + 2 * ref_count1)
        } else {
            (ref_count0, ref_count1)
        };
        let mut weights = vec![vec![[32i32; 2]; n1]; n0];

        let weight = |cur: i32, poc0: i32, poc1: i32| -> i32 {
            let td = (poc1 - poc0).clamp(-128, 127);
            if td == 0 {
                return 32;
            }
            let tb = (cur - poc0).clamp(-128, 127);
            let tx = (16384 + (td.abs() >> 1)) / td;
            let dist_scale_factor = (tb * tx + 32) >> 8;
            if (-64..=128).contains(&dist_scale_factor) {
                64 - dist_scale_factor
            } else {
                32
            }
        };

        // Frame table (FFmpeg field == -1): frame POCs, current picture POC.
        for (r0, &poc0) in self.cur_l0_ref_poc.iter().enumerate() {
            for (r1, &poc1) in self.cur_l1_ref_poc.iter().enumerate() {
                let w = weight(cur_poc, poc0, poc1);
                weights[r0][r1] = [w, w];
            }
        }

        // Per-field tables (FFmpeg field == 0/1): field POCs of each
        // reference, current field POC.
        if frame_mbaff {
            for field in 0..2usize {
                let cur_field_poc = self.dct.cur_field_poc[field];
                for r0 in 0..2 * ref_count0 {
                    let poc0 = ref0_field_poc.get(r0 >> 1).map_or(0, |p| p[r0 & 1]);
                    for r1 in 0..2 * ref_count1 {
                        let poc1 = ref1_field_poc.get(r1 >> 1).map_or(0, |p| p[r1 & 1]);
                        weights[16 + r0][16 + r1][field] = weight(cur_field_poc, poc0, poc1);
                    }
                }
            }
        }

        trace!(
            cur_poc,
            l0 = ?self.cur_l0_ref_poc,
            l1 = ?self.cur_l1_ref_poc,
            field_poc0 = ?ref0_field_poc,
            field_poc1 = ?ref1_field_poc,
            weights = ?weights,
            "implicit weight table"
        );
        self.implicit_weight = weights;
    }
}

// ---------------------------------------------------------------------------
// Deblock info helper
// ---------------------------------------------------------------------------

/// Finalize a skip/direct MB: update slice table, neighbor context, and deblock info.
///
/// Called at the end of `decode_skip_mb` and `decode_b_skip_mb` after MC is applied.
/// Skip MBs have no residual and no intra prediction, so non_zero_count is all zeros.
/// Inter MBs make neighbors unavailable under constrained_intra_pred.
#[inline]
fn finalize_skip_mb(ctx: &mut FrameDecodeContext, mb_x: u32, mb_y: u32, is_b_slice: bool) {
    let mb_idx = (mb_y * ctx.mb_width + mb_x) as usize;
    ctx.slice_table[mb_idx] = ctx.current_slice;
    ctx.mb_field_flag[mb_idx] = ctx.mb_field;
    // Colocated classification for later direct prediction. B skips use the
    // partition type derived by the direct call; P skips are always 16x16
    // (FFmpeg MB_TYPE_16x16 | P0L0 | P1L0 | SKIP).
    ctx.mb_kind[mb_idx] = (if is_b_slice {
        ctx.direct_mb_kind
    } else {
        direct::MBK_16X16
    }) | if ctx.mb_field || ctx.dct.picture_structure != 3 {
        direct::MBK_INTERLACED
    } else {
        0
    };
    trace!(
        mb_x,
        mb_y,
        poc = ctx.cur_poc,
        kind = ctx.mb_kind[mb_idx],
        "MB_KIND_SKIP"
    );

    let nz = [0u8; 48];
    let modes = if ctx.constrained_intra_pred {
        [-1i8; 16] // unavailable for constrained intra prediction
    } else {
        [2i8; 16] // DC_PRED for inter MBs
    };
    ctx.neighbor_ctx
        .update_after_mb(mb_x, &nz, &modes, ctx.pic.chroma_format_idc);
    ctx.neighbor_ctx.left_available = true;
    let qp = ctx.qp;
    store_deblock_info(ctx, mb_idx, false, is_b_slice, qp, [0; 48], 0, false);
}

/// Deblock reference identity of one 4x4 block, mirroring FFmpeg's ref2frm
/// value `4 * frame_id + (reference & 3)`.
///
/// `entry` is the DPB entry encoded the same way (`dpb * 4 + parity`). For
/// frame-coded MBs the entry parity is the reference picture parity (3 for a
/// frame, 1/2 for a field). Field-coded MBAFF MBs address the field views
/// `ref_list[16 + 2*i + p]` selected by `(16 + raw_ref) ^ (mb_y & 1)`, whose
/// `reference` is always the field parity `p + 1`; using the parent frame
/// parity would make the two fields of one frame compare equal and drop
/// boundary strengths FFmpeg computes as 1.
fn deblock_ref_id(entry: usize, raw: i8, mb_idx: usize, ctx: &FrameDecodeContext) -> i32 {
    let frame_id = entry / 4;
    let parent_parity = entry % 4;
    let parity = if ctx.mb_field && ctx.is_mbaff {
        // FFmpeg ref2frm for MBAFF indexes ref_list[16 + raw] (h264_slice.c:
        // 2068-2071): field views always carry reference TOP/BOTTOM (1/2), so
        // the identity is 4 * frame_id + (raw & 1) + 1. The (16 + ref) ^
        // (mb_y & 1) view selection happens later in hl_motion and never
        // reaches ref_index, which is written before the remap.
        let _ = mb_idx;
        1 + (raw as usize & 1)
    } else {
        parent_parity
    };
    (frame_id * 4 + parity) as i32
}

/// Store `MbDeblockInfo` for the deblocking filter after decoding a macroblock.
///
/// Copies the current MV and ref_idx from `mv_ctx` into `mb_info[mb_idx]`,
/// converting list-relative ref_idx to picture POC for identity comparison.
/// Called from `apply_macroblock` and `finalize_skip_mb`.
/// `is_b_slice`: true for B-slice MBs (copies L1 data for two-permutation BS check).
#[allow(clippy::too_many_arguments)] // all parameters are logically required
#[inline]
fn store_deblock_info(
    ctx: &mut FrameDecodeContext,
    mb_idx: usize,
    is_intra: bool,
    is_b_slice: bool,
    qp: u8,
    non_zero_count: [u8; 48],
    cbp: u8,
    is_cabac: bool,
) {
    let mb_idx_base = mb_idx * 16;
    let mut deblock_mv = [[0i16; 2]; 16];
    let mut deblock_ref_poc = [i32::MIN; 16];
    let mut deblock_mv_l1 = [[0i16; 2]; 16];
    let mut deblock_ref_poc_l1 = [i32::MIN; 16];
    if !is_intra && mb_idx_base + 16 <= ctx.mv_ctx.mv.len() {
        deblock_mv.copy_from_slice(&ctx.mv_ctx.mv[mb_idx_base..mb_idx_base + 16]);
        // Convert ref_idx to a global reference identity for deblocking:
        // DPB slot * 4 + field parity, mirroring FFmpeg's ref2frm value
        // (4 * frame_id + (reference & 3)). The DPB slot alone is not enough:
        // a field picture's list contains the top and bottom field of the same
        // frame as distinct entries, and FFmpeg's bS treats them as different.
        for (blk, id) in deblock_ref_poc.iter_mut().enumerate() {
            let ri = ctx.mv_ctx.ref_idx[mb_idx_base + blk];
            let raw = ctx.mv_ctx.raw_ref_l0(mb_idx_base + blk);
            *id = if ri >= 0 {
                ctx.cur_l0_ref_dpb
                    .get(ri as usize)
                    .map(|&v| deblock_ref_id(v, raw, mb_idx, ctx))
                    .unwrap_or(i32::MIN)
            } else {
                i32::MIN
            };
        }
        if is_b_slice {
            deblock_mv_l1.copy_from_slice(&ctx.mv_ctx.mv_l1[mb_idx_base..mb_idx_base + 16]);
            for (blk, id) in deblock_ref_poc_l1.iter_mut().enumerate() {
                let ri = ctx.mv_ctx.ref_idx_l1[mb_idx_base + blk];
                let raw = ctx.mv_ctx.raw_ref_l1(mb_idx_base + blk);
                *id = if ri >= 0 {
                    ctx.cur_l1_ref_dpb
                        .get(ri as usize)
                        .map(|&v| deblock_ref_id(v, raw, mb_idx, ctx))
                        .unwrap_or(i32::MIN)
                } else {
                    i32::MIN
                };
            }
        }
    }
    ctx.mb_info[mb_idx] = MbDeblockInfo {
        is_intra,
        qp,
        list_count: if is_b_slice { 2 } else { 1 },
        non_zero_count,
        ref_poc: deblock_ref_poc,
        mv: deblock_mv,
        ref_poc_l1: deblock_ref_poc_l1,
        mv_l1: deblock_mv_l1,
        transform_8x8: ctx.transform_8x8[mb_idx],
        cbp,
        is_cabac,
        mb_field: ctx.mb_field,
    };
}

// ---------------------------------------------------------------------------
// Pixel access helpers
// ---------------------------------------------------------------------------

/// Get the offset and stride for a 4x4 luma block within the picture buffer.
///
/// In MBAFF field mode (`mb_field=true`), the stride is doubled and the
/// bottom field (mb_y & 1 == 1) starts one frame-row below the pair's top-left.
/// Reference: FFmpeg h264_mb_template.c:65-96 (MB_FIELD linesize adjustment).
#[inline]
pub(crate) fn luma_block_offset(
    pic: &PictureBuffer,
    mb_x: u32,
    mb_y: u32,
    blk_x: u32,
    blk_y: u32,
    mb_field: bool,
) -> (usize, usize) {
    let x = (mb_x * 16 + blk_x * 4) as usize;
    let stride = pic.y_stride;
    if mb_field {
        let pair_base_y = ((mb_y & !1) * 16) as usize;
        let field_offset = if mb_y & 1 == 1 { stride } else { 0 };
        let y_in_mb = (blk_y * 4) as usize;
        (
            pair_base_y * stride + field_offset + y_in_mb * stride * 2 + x,
            stride * 2,
        )
    } else {
        let y = (mb_y * 16 + blk_y * 4) as usize;
        (y * stride + x, stride)
    }
}

/// Get the offset and stride for a 4x4 chroma block within the picture buffer.
///
/// Same MBAFF field-mode adjustment as `luma_block_offset` but for chroma planes.
#[inline]
pub(crate) fn chroma_block_offset(
    pic: &PictureBuffer,
    mb_x: u32,
    mb_y: u32,
    blk_x: u32,
    blk_y: u32,
    mb_field: bool,
) -> (usize, usize) {
    let x = (mb_x * 8 + blk_x * 4) as usize;
    let stride = pic.uv_stride;
    // 4:2:2 has full chroma height: 16 rows per macroblock instead of 8.
    let mb_rows = if pic.chroma_format_idc == 2 { 16 } else { 8 };
    if mb_field {
        let pair_base_y = ((mb_y & !1) * mb_rows) as usize;
        let field_offset = if mb_y & 1 == 1 { stride } else { 0 };
        let y_in_mb = (blk_y * 4) as usize;
        (
            pair_base_y * stride + field_offset + y_in_mb * stride * 2 + x,
            stride * 2,
        )
    } else {
        let y = (mb_y * mb_rows + blk_y * 4) as usize;
        (y * stride + x, stride)
    }
}

/// Get the offset and stride for the top-left of a luma MB.
#[inline]
pub(crate) fn luma_mb_offset(
    pic: &PictureBuffer,
    mb_x: u32,
    mb_y: u32,
    mb_field: bool,
) -> (usize, usize) {
    luma_block_offset(pic, mb_x, mb_y, 0, 0, mb_field)
}

/// Get the offset and stride for the top-left of a chroma MB.
#[inline]
fn chroma_mb_offset(pic: &PictureBuffer, mb_x: u32, mb_y: u32, mb_field: bool) -> (usize, usize) {
    chroma_block_offset(pic, mb_x, mb_y, 0, 0, mb_field)
}

/// Select the u8 sample plane: 0 = Y, 1 = Cb, 2 = Cr.
/// In 4:4:4 all three planes have luma geometry and are reconstructed alike.
#[inline]
fn plane8(pic: &PictureBuffer, p: usize) -> &[u8] {
    match p {
        0 => &pic.y,
        1 => &pic.u,
        _ => &pic.v,
    }
}

#[inline]
fn plane8_mut(pic: &mut PictureBuffer, p: usize) -> &mut [u8] {
    match p {
        0 => &mut pic.y,
        1 => &mut pic.u,
        _ => &mut pic.v,
    }
}

/// Gather the top 4 neighbor pixels for a 4x4 luma block.
/// Returns up to 8 values (4 top + 4 top-right for diagonal modes).
///
/// Uses offset/stride addressing for MBAFF field-mode compatibility.
/// `offset` is the block's top-left position in the luma buffer.
/// `stride` is the field-adjusted stride (doubled in field mode).
#[inline]
fn gather_top_luma(
    plane: &[u8],
    offset: usize,
    stride: usize,
    has_top: bool,
    has_top_right: bool,
) -> [u8; 8] {
    let mut top = [128u8; 8];
    if has_top && offset >= stride {
        let row_above = offset - stride;
        top[..4].copy_from_slice(&plane[row_above..row_above + 4]);
        if has_top_right {
            top[4..8].copy_from_slice(&plane[row_above + 4..row_above + 8]);
        } else {
            let v = top[3];
            top[4..8].fill(v);
        }
    }
    top
}

/// Gather the left 4 neighbor pixels for a 4x4 luma block.
///
/// Uses offset/stride addressing. `offset` is the block's top-left.
#[inline]
fn gather_left_luma(plane: &[u8], offset: usize, stride: usize, has_left: bool) -> [u8; 4] {
    let mut left = [128u8; 4];
    if has_left {
        for (i, l) in left.iter_mut().enumerate() {
            *l = plane[offset + i * stride - 1];
        }
    }
    left
}

/// Gather N pixels from the row above a block.
///
/// Uses offset/stride addressing for MBAFF field-mode compatibility.
/// `offset` is the block's top-left position in the plane buffer.
/// Returns `[128; N]` if no row above (offset < stride).
#[inline]
fn gather_top<const N: usize>(plane: &[u8], offset: usize, stride: usize) -> [u8; N] {
    let mut top = [128u8; N];
    if offset >= stride {
        let row_above = offset - stride;
        top.copy_from_slice(&plane[row_above..row_above + N]);
    }
    top
}

/// Gather N pixels from the column left of a block.
///
/// Uses offset/stride addressing for MBAFF field-mode compatibility.
/// `offset` is the block's top-left position in the plane buffer.
/// Returns `[128; N]` if `has_left` is false.
#[inline]
fn gather_left<const N: usize>(
    plane: &[u8],
    offset: usize,
    stride: usize,
    has_left: bool,
) -> [u8; N] {
    let mut left = [128u8; N];
    if has_left {
        for (i, l) in left.iter_mut().enumerate() {
            *l = plane[offset + i * stride - 1];
        }
    }
    left
}

// ---------------------------------------------------------------------------
// Chroma decode helper
// ---------------------------------------------------------------------------

/// Decode chroma planes (U and V) for an intra macroblock.
#[allow(clippy::too_many_arguments)] // H.264 decode requires all these parameters
///
/// Applies chroma intra prediction, then chroma DC Hadamard + dequant,
/// then AC dequant + IDCT for each 4x4 chroma block.
fn decode_chroma(
    ctx: &mut FrameDecodeContext,
    mb: &mut Macroblock,
    mb_x: u32,
    mb_y: u32,
    chroma_qp: [u8; 2],
    has_top: bool,
    left_mask: u16,
) {
    let cbp_chroma = (mb.cbp >> 4) & 3;
    let chroma422 = ctx.pic.chroma_format_idc == 2;
    let max_qp = 51 + ctx.pic.qp_bd_offset();
    // FFmpeg h264_mb_template.c: 4:2:2 chroma dequant uses `chroma_qp + 3`.
    let c_qps = chroma_qp.map(|qp| {
        if chroma422 {
            (qp as i32 + 3).min(max_qp) as u8
        } else {
            qp
        }
    });

    // Top-left chroma sample comes from the above-left MB (same rule as luma).
    let (above_left_row, has_above_left_row) = if ctx.mb_field {
        (mb_y.saturating_sub(2), mb_y >= 2)
    } else {
        (mb_y.saturating_sub(1), mb_y > 0)
    };
    let above_left_idx = if mb_x > 0 {
        (above_left_row * ctx.mb_width + mb_x - 1) as usize
    } else {
        usize::MAX
    };
    let has_above_left = has_above_left_row
        && mb_x > 0
        && above_left_idx < ctx.slice_table.len()
        && ctx.slice_table[above_left_idx] == ctx.current_slice
        && (!ctx.constrained_intra_pred || ctx.mb_info[above_left_idx].is_intra);

    for (plane_idx, &c_qp) in c_qps.iter().enumerate() {
        // Compute field-aware offset before borrowing plane data mutably
        let (offset, c_stride) = chroma_mb_offset(&ctx.pic, mb_x, mb_y, ctx.mb_field);

        // Select the correct chroma plane
        let plane_data = if plane_idx == 0 {
            &mut ctx.pic.u as &mut Vec<u8>
        } else {
            &mut ctx.pic.v as &mut Vec<u8>
        };
        let top: [u8; 8] = gather_top(plane_data, offset, c_stride);
        if chroma422 {
            let has_left = left_mask & 0x8080 == 0x8080;
            let left: [u8; 16] = gather_left(plane_data, offset, c_stride, has_left);
            let top_left = if has_above_left && offset >= c_stride {
                plane_data[offset - c_stride - 1]
            } else {
                128
            };
            intra_pred::predict_chroma_8x16(
                &mut plane_data[offset..],
                c_stride,
                mb.chroma_pred_mode,
                &top,
                &left,
                top_left,
                has_top,
                has_left,
            );
        } else {
            // FFmpeg checks the chroma mode against the sample-availability
            // masks and substitutes DC variants (h264_cabac.c:2100-2104),
            // including the MBAFF "mad cow" modes. The prediction itself
            // always reads the neighbour samples; the checked mode decides
            // which of them it may use.
            let mode =
                intra_pred::check_intra_pred_mode(has_top, left_mask, mb.chroma_pred_mode, true);
            let left_any = left_mask != 0;
            let left: [u8; 8] = gather_left(plane_data, offset, c_stride, left_any);
            let top_left = if has_above_left && offset >= c_stride {
                plane_data[offset - c_stride - 1]
            } else {
                128
            };
            intra_pred::predict_chroma_8x8_checked(
                &mut plane_data[offset..],
                c_stride,
                mode,
                &top,
                &left,
                top_left,
            );
        }

        if cbp_chroma > 0 {
            // Chroma DC: inverse Hadamard + dequant (i32 output to avoid i16 overflow)
            // FFmpeg uses list 1+plane for intra (1=Cb, 2=Cr)
            let dc_cqm = 1 + plane_idx;
            let qmul = dequant::dc_dequant_scale(&ctx.dequant4, dc_cqm, c_qp);
            let mut chroma_dc_out = [0i32; 8];
            let num_blocks = if chroma422 { 8 } else { 4 };
            if chroma422 {
                idct::chroma422_dc_dequant_idct(&mut chroma_dc_out, &mb.chroma_dc[plane_idx], qmul);
            } else {
                let dc_in: [i16; 4] = mb.chroma_dc[plane_idx][..4].try_into().unwrap();
                let mut dc420 = [0i32; 4];
                idct::chroma_dc_dequant_idct(&mut dc420, &dc_in, qmul);
                chroma_dc_out[..4].copy_from_slice(&dc420);
            }

            // For each 4x4 chroma block
            for (blk_idx, &dc_val) in chroma_dc_out.iter().enumerate().take(num_blocks) {
                let blk_x = (blk_idx & 1) as u32;
                let blk_y = (blk_idx >> 1) as u32;

                let (c_offset, c_stride) =
                    chroma_block_offset(&ctx.pic, mb_x, mb_y, blk_x, blk_y, ctx.mb_field);
                let plane_data = if plane_idx == 0 {
                    &mut ctx.pic.u
                } else {
                    &mut ctx.pic.v
                };

                if cbp_chroma >= 2 {
                    // AC coefficients present — combine DC into coeffs[0] and
                    // process everything through a single IDCT pass (matching
                    // FFmpeg, which applies one +32 rounding bias for DC+AC).
                    mb.chroma_ac[plane_idx][blk_idx][0] = dc_val as i16;
                    // FFmpeg h264_cavlc.c:1158 / h264_cabac.c use the raw
                    // `chroma_qp` for AC dequantization. The +3 adjustment in
                    // `c_qp` applies only to the chroma DC Hadamard
                    // (h264_mb_template.c:229-234).
                    dequant::dequant_4x4(
                        &mut mb.chroma_ac[plane_idx][blk_idx],
                        &ctx.dequant4.coeffs[1 + plane_idx][chroma_qp[plane_idx] as usize],
                    );
                    // dequant_4x4 scaled [0] by the AC dequant factor, but
                    // DC was already fully dequantized by the Hadamard. Restore it.
                    mb.chroma_ac[plane_idx][blk_idx][0] = dc_val as i16;
                    idct::idct4x4_add(
                        &mut plane_data[c_offset..],
                        c_stride,
                        &mut mb.chroma_ac[plane_idx][blk_idx],
                    );
                } else {
                    // DC-only: apply directly with rounding.
                    let dc_add = (dc_val + 32) >> 6;
                    for j in 0..4 {
                        for i in 0..4 {
                            let idx = c_offset + j * c_stride + i;
                            plane_data[idx] = (plane_data[idx] as i32 + dc_add).clamp(0, 255) as u8;
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Main macroblock decode function
// ---------------------------------------------------------------------------

/// Decode one macroblock at position (mb_x, mb_y).
///
/// Reads syntax elements from the bitstream via CAVLC, applies dequantization,
/// intra prediction, and IDCT to produce decoded pixels in the picture buffer.
///
/// `ref_pics` contains the decoded reference picture buffers for inter prediction
/// (list 0). Index into this slice corresponds to ref_idx values from CAVLC.
#[allow(clippy::too_many_arguments)] // H.264 MB decode requires all these parameters
#[tracing::instrument(skip_all, fields(mb_x, mb_y))]
pub fn decode_macroblock(
    ctx: &mut FrameDecodeContext,
    br: &mut BitReadBE,
    slice_hdr: &SliceHeader,
    _sps: &Sps,
    pps: &Pps,
    mb_x: u32,
    mb_y: u32,
    ref_pics: &[RefPic],
    ref_pics_l1: &[RefPic],
) -> Result<Macroblock> {
    // 1. Parse macroblock syntax via CAVLC
    // MBAFF field MBs index the field views, so the effective reference
    // count is doubled (FFmpeg h264_cavlc.c:866 ref_count << MB_MBAFF).
    let mbaff = ctx.mb_field && ctx.field_parity == 2;
    let num_ref_l0 = if mbaff {
        slice_hdr.num_ref_idx_l0_active << 1
    } else {
        slice_hdr.num_ref_idx_l0_active
    };
    let num_ref_l1 = if mbaff {
        slice_hdr.num_ref_idx_l1_active << 1
    } else {
        slice_hdr.num_ref_idx_l1_active
    };
    let mut mb = decode_mb_cavlc(
        br,
        slice_hdr.slice_type,
        pps,
        &ctx.neighbor_ctx,
        mb_x,
        mb_y,
        ctx.mb_width,
        num_ref_l0,
        num_ref_l1,
        ctx.direct_8x8_inference_flag,
        ctx.entropy_chroma,
        ctx.mb_field,
        mbaff,
        _sps.chroma_format_idc,
    )?;

    // 2. Apply entropy-agnostic processing
    apply_macroblock(
        ctx,
        &mut mb,
        slice_hdr,
        pps,
        mb_x,
        mb_y,
        ref_pics,
        ref_pics_l1,
    )?;
    Ok(mb)
}

/// Apply entropy-agnostic macroblock processing.
///
/// Takes a parsed `Macroblock` (from either CAVLC or CABAC) and applies:
/// QP update, dequantization, IDCT, intra prediction, motion compensation,
/// neighbor context update, and deblock info storage.
///
/// This function is the shared backend for both CAVLC and CABAC decode paths.
#[allow(clippy::too_many_arguments)]
pub fn apply_macroblock(
    ctx: &mut FrameDecodeContext,
    mb: &mut Macroblock,
    slice_hdr: &SliceHeader,
    pps: &Pps,
    mb_x: u32,
    mb_y: u32,
    ref_pics: &[RefPic],
    ref_pics_l1: &[RefPic],
) -> Result<()> {
    let mb_idx = (mb_y * ctx.mb_width + mb_x) as usize;

    // Per-MB field coding drives field-aware neighbour addressing and the
    // frame/field MV rescale in the MV predictor (FFmpeg MB_FIELD(sl)).
    ctx.mv_ctx.field_top = ctx.mb_field;
    ctx.mv_ctx.is_mbaff = ctx.is_mbaff;

    // Update QP with mb_qp_delta
    // I_PCM: QP=0 for deblocking table, but running QP stays unchanged
    // (FFmpeg h264_cavlc.c: sl->qscale is NOT modified for I_PCM).
    if mb.mb_qp_delta != 0 {
        // QP wraps at `max_qp + 1` (51 + qp_bd_offset + 1), not at 52.
        // Reference: FFmpeg h264_cabac.c:2409-2414 and h264_cavlc.c.
        let range = 52 + 6 * (pps.bit_depth_luma as i32 - 8);
        ctx.qp = ((ctx.qp as i32 + mb.mb_qp_delta).rem_euclid(range)) as u8;
    }
    ctx.last_qscale_diff = mb.mb_qp_delta;
    let qp = if mb.is_pcm { 0 } else { ctx.qp };

    // Compute per-plane chroma QP (Cb uses offset[0], Cr uses offset[1]).
    // `Pps::chroma_qp` applies both the PPS offset and the bit-depth-dependent
    // H.264 Table 8-15 mapping; geometry (4:2:0/4:2:2/4:4:4) only decides how
    // many chroma blocks are decoded, not how their QP is computed.
    let c_qp = [pps.chroma_qp(0, qp as i32), pps.chroma_qp(1, qp as i32)];
    ctx.chroma_qp = c_qp;

    // Check neighbor availability with slice boundary awareness.
    // H.264 spec: neighbors from different slices are unavailable.
    // For MBAFF, use adjusted neighbor indices from fill_decode_neighbors logic.
    let nb = compute_mbaff_neighbors(
        mb_x,
        mb_y,
        ctx.mb_width,
        ctx.is_mbaff,
        ctx.mb_field,
        &ctx.mb_field_flag,
        &ctx.slice_table,
        ctx.current_slice,
    );
    // FFmpeg fill_decode_caches sample availability: per-block-row left mask
    // (MBAFF mixed field/frame pairs can keep the bottom half available) and
    // a single top availability bit.
    let (has_top, left_mask) = intra_sample_avail(ctx, &nb, ctx.constrained_intra_pred);
    // Chroma / I_16x16 test the combined 0x8080 mask (block rows 0 and 2).
    let has_left = left_mask & 0x8080 == 0x8080;
    // FFmpeg topright_samples_available (h264_mvpred.h:636-639): 0xEEEA when
    // the top row is available, 0x26EA otherwise, and 0xFBFF cleared when the
    // top-right MB is not intra. One bit per 4x4 block, tested as
    // (mask << scan_idx) & 0x8000.
    let topright_mask: u16 = {
        let mb_idx = (mb_y * ctx.mb_width + mb_x) as usize;
        let stride = ctx.mb_width as usize;
        let top_stride = if ctx.mb_field { 2 * stride } else { stride };
        let mut m: u16 = if has_top { 0xEEEA } else { 0x26EA };
        // FFmpeg topright_xy = top_xy + 1 with top_xy taken before the MBAFF
        // top adjustment; the top MB of a field pair then steps one row down
        // when that MB is frame-coded (h264_mvpred.h:529-537). There is no
        // column guard: the index wraps into the next MB row like FFmpeg.
        if mb_idx >= top_stride && mb_x + 1 < ctx.mb_width {
            let mut tr = mb_idx - top_stride + 1;
            if ctx.is_mbaff
                && mb_y & 1 == 0
                && ctx.mb_field
                && tr < ctx.mb_field_flag.len()
                && !ctx.mb_field_flag[tr]
            {
                tr += stride;
            }
            let ok = tr < ctx.mb_info.len()
                && ctx.slice_table[tr] == ctx.current_slice
                && (!ctx.constrained_intra_pred || ctx.mb_info[tr].is_intra);
            if !ok {
                m &= 0xFBFF;
            }
        } else {
            // No top row, or the rightmost column: FFmpeg's topright_xy lands
            // in the padding column, whose mb_type is always 0.
            m &= 0xFBFF;
        }
        m
    };

    trace!(
        mb_x,
        mb_y,
        qp,
        mb_type = mb.mb_type,
        cbp = mb.cbp,
        is_intra4x4 = mb.is_intra4x4,
        is_intra16x16 = mb.is_intra16x16,
        t8x8 = mb.transform_size_8x8_flag,
        "decoded MB"
    );
    trace!(
        mb_x,
        mb_y,
        mb_field = ctx.mb_field,
        has_top,
        has_left,
        left_block_option = nb.left_block_option,
        "INTRA_RECON_START"
    );

    // Decode based on macroblock type
    if mb.is_pcm {
        // I_PCM: raw samples already in the entropy coder output
        // Copy luma samples (16x16) with field-aware addressing
        let (luma_base, luma_stride) = luma_mb_offset(&ctx.pic, mb_x, mb_y, ctx.mb_field);
        for y in 0..16u32 {
            for x in 0..16u32 {
                let blk = ((y / 4) * 4 + (x / 4)) as usize;
                let sub_y = (y % 4) as usize;
                let sub_x = (x % 4) as usize;
                ctx.pic.y[luma_base + y as usize * luma_stride + x as usize] =
                    mb.luma_coeffs[blk][sub_y * 4 + sub_x] as u8;
            }
        }
        // 4:4:4: Cb/Cr are full 16x16 luma-style planes.
        if ctx.pic.chroma_format_idc == 3 {
            for p in 1..3usize {
                let plane = if p == 1 {
                    &mut ctx.pic.u
                } else {
                    &mut ctx.pic.v
                };
                for y in 0..16u32 {
                    for x in 0..16u32 {
                        let blk = ((y / 4) * 4 + (x / 4)) as usize;
                        let sub_y = (y % 4) as usize;
                        let sub_x = (x % 4) as usize;
                        plane[luma_base + y as usize * luma_stride + x as usize] =
                            mb.luma_coeffs[p * 16 + blk][sub_y * 4 + sub_x] as u8;
                    }
                }
            }
        } else if ctx.decode_chroma {
            // Copy chroma samples (8x8 each) — skip for monochrome (U/V stay 128).
            let (chroma_base, chroma_stride) = chroma_mb_offset(&ctx.pic, mb_x, mb_y, ctx.mb_field);
            // 4:2:0 has 8x8 chroma planes, 4:2:2 has 8x16.
            let chroma_rows = if ctx.pic.chroma_format_idc == 2 {
                16
            } else {
                8
            };
            for plane_idx in 0..2usize {
                let plane = if plane_idx == 0 {
                    &mut ctx.pic.u
                } else {
                    &mut ctx.pic.v
                };
                for y in 0..chroma_rows {
                    for x in 0..8u32 {
                        let blk = ((y / 4) * 2 + (x / 4)) as usize;
                        let sub_y = (y % 4) as usize;
                        let sub_x = (x % 4) as usize;
                        plane[chroma_base + y as usize * chroma_stride + x as usize] =
                            mb.chroma_ac[plane_idx][blk][sub_y * 4 + sub_x] as u8;
                    }
                }
            }
        } // if ctx.decode_chroma
    } else if ctx.pic.is_high_depth() && mb.is_intra {
        // FFmpeg's complex decoder reconstructs into uint16_t planes for
        // BIT_DEPTH > 8. The generic intra_pred/idct kernels work on u16.
        crate::hires::decode_intra_mb_hires(ctx, mb, mb_x, mb_y, qp, c_qp, has_top, has_left);
    } else if mb.is_intra4x4 {
        if mb.transform_size_8x8_flag {
            decode_intra8x8(ctx, mb, mb_x, mb_y, qp, c_qp, has_top, left_mask);
        } else {
            decode_intra4x4(
                ctx,
                mb,
                mb_x,
                mb_y,
                qp,
                c_qp,
                has_top,
                left_mask,
                topright_mask,
            );
        }
    } else if mb.is_intra16x16 {
        decode_intra16x16(ctx, mb, mb_x, mb_y, qp, c_qp, has_top, left_mask);
    }

    // Intra MBs: set MV context to ref=-1 (LIST_NOT_USED), mv=[0,0].
    // Without this, the initialization value of -2 (PART_NOT_AVAILABLE) remains,
    // which causes spatial direct prediction to compute wrong ref_idx when an
    // intra MB is a neighbor (unsigned min treats -2 as 254, not 255).
    // Reference: FFmpeg fill_decode_caches sets LIST_NOT_USED for intra neighbors.
    if mb.is_intra {
        for blk in 0..16 {
            ctx.mv_ctx.set(mb_x, mb_y, blk, [0, 0], -1);
            ctx.mv_ctx.set_l1(mb_x, mb_y, blk, [0, 0], -1);
        }
    }

    if !mb.is_intra {
        // Inter macroblock (P or B)
        decode_inter_mb(
            ctx,
            mb,
            slice_hdr,
            mb_x,
            mb_y,
            qp,
            c_qp,
            ref_pics,
            ref_pics_l1,
        );
    }

    // Update neighbor context
    // Build intra4x4 mode array for neighbor tracking.
    // For I_4x4 MBs: pass the decoded modes.
    // For other MBs (I_16x16, I_PCM, inter): pass 2 (DC_PRED).
    //
    // H.264 spec 8.3.1.1: when a neighbor is not Intra_4x4, its prediction
    // mode is inferred as DC_PRED (2). FFmpeg's fill_decode_caches uses
    // `2 - 3 * !(type & type_mask)` which yields 2 for all non-I_4x4 types
    // (both intra-16x16 and inter).  Previously we stored -1 for inter MBs,
    // which made the "unavailable" path fire and always predicted DC_PRED=2
    // — correct in isolation, but wrong when min(left, top) would yield a
    // smaller predicted mode (e.g., min(2, 1) = 1 ≠ 2).
    let intra4x4_modes: [i8; 16] = if mb.is_intra4x4 {
        let mut modes = [-1i8; 16];
        for (i, mode) in modes.iter_mut().enumerate() {
            *mode = mb.intra4x4_pred_mode[i] as i8;
        }
        modes
    } else if ctx.constrained_intra_pred && !mb.is_intra {
        [-1i8; 16] // unavailable for constrained intra prediction
    } else {
        [2i8; 16] // DC_PRED for I_16x16, I_PCM, and inter MBs
    };
    ctx.slice_table[mb_idx] = ctx.current_slice;
    ctx.transform_8x8[mb_idx] = mb.transform_size_8x8_flag;
    ctx.mb_field_flag[mb_idx] = ctx.mb_field;
    // Colocated classification for later direct prediction, matching the
    // MB_TYPE_* bits FFmpeg stores in cur_pic.mb_type.
    let part = if mb.is_intra {
        direct::MBK_INTRA
    } else if slice_hdr.slice_type.is_b() {
        match mb.b_part_size {
            0 => direct::MBK_16X16,
            1 => direct::MBK_16X8,
            2 => direct::MBK_8X16,
            _ => direct::MBK_8X8,
        }
    } else {
        match mb.mb_type {
            0 => direct::MBK_16X16,
            1 => direct::MBK_16X8,
            2 => direct::MBK_8X16,
            _ => direct::MBK_8X8,
        }
    };
    let uses_direct = mb.is_direct
        || (slice_hdr.slice_type.is_b() && mb.b_part_size == 3 && mb.sub_mb_type.contains(&0));
    ctx.mb_kind[mb_idx] = if uses_direct {
        ctx.direct_mb_kind
    } else {
        part
    } | if ctx.mb_field || ctx.dct.picture_structure != 3 {
        direct::MBK_INTERLACED
    } else {
        0
    };
    if !uses_direct {
        // Raw reference indices in FFmpeg's ref_index domain.
        // FFmpeg stores one entry per 8x8 block (write_back_motion_list),
        // replicated across the partition, while Oxmpeg keeps one entry per
        // partition. Expand so colocated direct prediction sees FFmpeg's
        // layout (16x8 -> [p0,p0,p1,p1], 8x16 -> [p0,p1,p0,p1]).
        let part_size = if slice_hdr.slice_type.is_b() {
            mb.b_part_size as u32
        } else {
            mb.mb_type
        };
        let raw8 = |raw: [i8; 4]| -> [i8; 4] {
            match part_size {
                0 => [raw[0]; 4],
                1 => [raw[0], raw[0], raw[1], raw[1]],
                2 => [raw[0], raw[1], raw[0], raw[1]],
                _ => raw,
            }
        };
        let raw_l0 = raw8(mb.ref_idx_raw_l0);
        let raw_l1 = raw8(mb.ref_idx_raw_l1);
        for k in 0..4 {
            ctx.mb_raw_l0[mb_idx * 4 + k] = raw_l0[k];
            ctx.mb_raw_l1[mb_idx * 4 + k] = raw_l1[k];
        }
    }
    trace!(
        mb_x,
        mb_y,
        poc = ctx.cur_poc,
        kind = ctx.mb_kind[mb_idx],
        uses_direct,
        part,
        "MB_KIND"
    );

    ctx.neighbor_ctx.update_after_mb(
        mb_x,
        &mb.non_zero_count,
        &intra4x4_modes,
        ctx.pic.chroma_format_idc,
    );
    ctx.neighbor_ctx.left_available = true;

    // Per-MB pipeline-stage checksum for diffing against FFmpeg.
    // Captures reconstruction state BEFORE deblocking. Compare with FFmpeg via:
    //   scripts/mb_recon_compare.py <file> --frame N
    // To enable: RUST_LOG=oxmpeg_codec_h264::mb=trace (appears as MB_RECON lines).
    {
        let (y_off, y_stride) = luma_mb_offset(&ctx.pic, mb_x, mb_y, ctx.mb_field);
        let (uv_off, uv_stride) = chroma_mb_offset(&ctx.pic, mb_x, mb_y, ctx.mb_field);
        let y_sum = mb_plane_sum(&ctx.pic.y, y_off, y_stride, 16);
        let u_sum = mb_plane_sum(&ctx.pic.u, uv_off, uv_stride, 8);
        let v_sum = mb_plane_sum(&ctx.pic.v, uv_off, uv_stride, 8);
        trace!(
            mb_x,
            mb_y,
            mb_type = mb.mb_type,
            qp,
            cbp = mb.cbp,
            t8x8 = mb.transform_size_8x8_flag,
            is_intra = mb.is_intra,
            y_sum,
            u_sum,
            v_sum,
            "MB_RECON"
        );
        trace!(
            mb_x,
            mb_y,
            y_row0 = ?&ctx.pic.y[y_off..y_off + 16],
            y_row1 = ?&ctx.pic.y[y_off + y_stride..y_off + y_stride + 16],
            y_row2 = ?&ctx.pic.y[y_off + 2 * y_stride..y_off + 2 * y_stride + 16],
            y_row3 = ?&ctx.pic.y[y_off + 3 * y_stride..y_off + 3 * y_stride + 16],
            "INTRA_FINAL_ROWS"
        );
    }

    // Store MbDeblockInfo for the deblocking filter.
    // For CAVLC 8x8 DCT, compute CBP from NNZ sums (matching FFmpeg's cbp_table
    // bits 12-15 = !!nnz_sum per 8x8 block) rather than bitstream CBP.
    // A block can be "coded" in CBP but have all-zero coefficients.
    let is_cabac = pps.entropy_coding_mode_flag;
    let deblock_cbp = if ctx.transform_8x8[mb_idx] && !is_cabac {
        // First raster position of each 8x8 block holds the NNZ sum after
        // CAVLC broadcast (cavlc.rs: nnz[r0] += nnz[r1] + nnz[r2] + nnz[r3]).
        const FIRST_RASTER: [usize; 4] = [0, 2, 8, 10];
        let mut cbp: u8 = 0;
        for (i, &r0) in FIRST_RASTER.iter().enumerate() {
            if mb.non_zero_count[r0] > 0 {
                cbp |= 1 << i;
            }
        }
        cbp
    } else {
        (mb.cbp & 0x0F) as u8
    };
    store_deblock_info(
        ctx,
        mb_idx,
        mb.is_intra,
        slice_hdr.slice_type.is_b(),
        qp,
        mb.non_zero_count,
        deblock_cbp,
        is_cabac,
    );

    Ok(())
}

// ---------------------------------------------------------------------------
// Inter MB decode (P-slice)
// ---------------------------------------------------------------------------

/// Decode an inter macroblock: compute MV from prediction + MVD, apply motion
/// compensation to get a prediction block, then add the dequantized/IDCT residual.
///
/// Handles P_L0_16x16, P_L0_L0_16x8, P_L0_L0_8x16, P_8x8, and P_SKIP.
/// P_SKIP is signalled by mb_type == u32::MAX from the caller (mb_skip_run handling).
#[allow(clippy::too_many_arguments)] // H.264 decode requires all these parameters
fn decode_inter_mb(
    ctx: &mut FrameDecodeContext,
    mb: &mut Macroblock,
    slice_hdr: &SliceHeader,
    mb_x: u32,
    mb_y: u32,
    qp: u8,
    chroma_qp: [u8; 2],
    ref_pics: &[RefPic],
    ref_pics_l1: &[RefPic],
) {
    // Dispatch B-frame inter MBs to dedicated handler
    if slice_hdr.slice_type.is_b() {
        decode_b_inter_mb(
            ctx,
            mb,
            slice_hdr,
            mb_x,
            mb_y,
            qp,
            chroma_qp,
            ref_pics,
            ref_pics_l1,
        );
        return;
    }

    if ref_pics.is_empty() {
        // No reference frames available — fill with gray and return.
        fill_mb_gray(ctx, mb_x, mb_y);
        // Still need to set MV context for neighbor prediction
        for blk in 0..16 {
            ctx.mv_ctx.set(mb_x, mb_y, blk, [0, 0], 0);
        }
        return;
    }

    trace!(mb_x, mb_y, mb_type = mb.mb_type, "inter MB");

    // SP/SI inter MBs use the SP reconstruction (JM `smb`), where the
    // prediction is requantized at QP_S instead of just adding the residual.
    let sp_smb = is_sp_smb(ctx, slice_hdr, mb);

    match mb.mb_type {
        0 => {
            // P_L0_16x16: one 16x16 partition
            let ref_idx = mb.ref_idx_l0[0].max(0) as usize;
            let n = ctx.mv_ctx.get_neighbors_slice(
                mb_x,
                mb_y,
                0,
                0,
                4,
                Some(&ctx.slice_table),
                ctx.current_slice,
            );
            trace!(
                mb_x, mb_y,
                mv_a = ?n.mv_a, ref_a = n.ref_a, a_avail = n.a_avail,
                mv_b = ?n.mv_b, ref_b = n.ref_b, b_avail = n.b_avail,
                mv_c = ?n.mv_c, ref_c = n.ref_c, c_avail = n.c_avail,
                ref_idx, "16x16 neighbors"
            );
            let mvp = mvpred::predict_mv(
                n.mv_a,
                n.mv_b,
                n.mv_c,
                n.ref_a,
                n.ref_b,
                n.ref_c,
                mb.ref_idx_raw_l0[0].max(0),
                n.a_avail,
                n.b_avail,
                n.c_avail,
            );
            let mv = [
                mvp[0].wrapping_add(mb.mvd_l0[0][0]),
                mvp[1].wrapping_add(mb.mvd_l0[0][1]),
            ];
            trace!(mb_x, mb_y, mvp = ?mvp, mvd = ?mb.mvd_l0[0], mv = ?mv, "16x16 MV");

            let ref_pic = &ref_pics[ref_idx.min(ref_pics.len() - 1)];
            trace!(
                mb_x,
                mb_y,
                ref_idx,
                ref_pics_len = ref_pics.len(),
                ref_parity = ref_pic.parity,
                ref_poc = ref_pic.poc,
                "16x16 ref"
            );
            apply_mc_partition(
                ctx,
                ref_pic,
                mb_x,
                mb_y,
                0,
                0,
                16,
                16,
                mv,
                (mb.ref_idx_raw_l0[0] & 1) as u8,
            );
            if slice_hdr.use_weight || slice_hdr.use_weight_chroma {
                apply_weight_p(ctx, slice_hdr, mb_x, mb_y, 0, 0, 16, 16, ref_idx);
            }

            // Fill MV context for all 16 4x4 blocks
            for blk in 0..16 {
                ctx.mv_ctx.set_raw(
                    mb_x,
                    mb_y,
                    blk,
                    mv,
                    ref_idx as i8,
                    mb.ref_idx_raw_l0[0].max(0),
                );
            }
        }
        1 => {
            // P_L0_L0_16x8: two 16x8 partitions
            for part in 0..2u32 {
                let ref_idx = mb.ref_idx_l0[part as usize].max(0) as usize;
                let blk_y = part * 2; // 0 for top, 2 for bottom
                let n = ctx.mv_ctx.get_neighbors_slice(
                    mb_x,
                    mb_y,
                    0,
                    blk_y,
                    4,
                    Some(&ctx.slice_table),
                    ctx.current_slice,
                );
                trace!(mb_x, mb_y, part, ref_idx, blk_y,
                    mv_a = ?n.mv_a, ref_a = n.ref_a, a_avail = n.a_avail,
                    mv_b = ?n.mv_b, ref_b = n.ref_b, b_avail = n.b_avail,
                    mv_c = ?n.mv_c, ref_c = n.ref_c, c_avail = n.c_avail,
                    ref_pics_len = ref_pics.len(),
                    "16x8 neighbors");
                let mvp = mvpred::predict_mv_16x8(
                    n.mv_a,
                    n.mv_b,
                    n.mv_c,
                    n.ref_a,
                    n.ref_b,
                    n.ref_c,
                    mb.ref_idx_raw_l0[part as usize].max(0),
                    n.a_avail,
                    n.b_avail,
                    n.c_avail,
                    part == 0,
                );
                let mv = [
                    mvp[0].wrapping_add(mb.mvd_l0[part as usize][0]),
                    mvp[1].wrapping_add(mb.mvd_l0[part as usize][1]),
                ];

                trace!(mb_x, mb_y, part, mvp = ?mvp, mvd = ?mb.mvd_l0[part as usize], mv = ?mv, ref_idx, "16x8 MV");

                let ref_pic = &ref_pics[ref_idx.min(ref_pics.len() - 1)];
                apply_mc_partition(
                    ctx,
                    ref_pic,
                    mb_x,
                    mb_y,
                    0,
                    blk_y * 4,
                    16,
                    8,
                    mv,
                    (mb.ref_idx_raw_l0[part as usize] & 1) as u8,
                );
                if slice_hdr.use_weight || slice_hdr.use_weight_chroma {
                    apply_weight_p(ctx, slice_hdr, mb_x, mb_y, 0, blk_y * 4, 16, 8, ref_idx);
                }

                // Fill MV context for the 8 4x4 blocks in this partition
                for by in blk_y..blk_y + 2 {
                    for bx in 0..4u32 {
                        let blk_idx = (bx + by * 4) as usize;
                        ctx.mv_ctx.set_raw(
                            mb_x,
                            mb_y,
                            blk_idx,
                            mv,
                            ref_idx as i8,
                            mb.ref_idx_raw_l0[part as usize].max(0),
                        );
                    }
                }
            }
        }
        2 => {
            // P_L0_L0_8x16: two 8x16 partitions
            for part in 0..2u32 {
                let ref_idx = mb.ref_idx_l0[part as usize].max(0) as usize;
                let blk_x = part * 2; // 0 for left, 2 for right
                let n = ctx.mv_ctx.get_neighbors_slice(
                    mb_x,
                    mb_y,
                    blk_x,
                    0,
                    2,
                    Some(&ctx.slice_table),
                    ctx.current_slice,
                );
                let mvp = mvpred::predict_mv_8x16(
                    n.mv_a,
                    n.mv_b,
                    n.mv_c,
                    n.ref_a,
                    n.ref_b,
                    n.ref_c,
                    mb.ref_idx_raw_l0[part as usize].max(0),
                    n.a_avail,
                    n.b_avail,
                    n.c_avail,
                    part == 0,
                );
                let mv = [
                    mvp[0].wrapping_add(mb.mvd_l0[part as usize][0]),
                    mvp[1].wrapping_add(mb.mvd_l0[part as usize][1]),
                ];

                let ref_pic = &ref_pics[ref_idx.min(ref_pics.len() - 1)];
                apply_mc_partition(
                    ctx,
                    ref_pic,
                    mb_x,
                    mb_y,
                    blk_x * 4,
                    0,
                    8,
                    16,
                    mv,
                    (mb.ref_idx_raw_l0[part as usize] & 1) as u8,
                );
                if slice_hdr.use_weight || slice_hdr.use_weight_chroma {
                    apply_weight_p(ctx, slice_hdr, mb_x, mb_y, blk_x * 4, 0, 8, 16, ref_idx);
                }

                // Fill MV context for the 8 4x4 blocks in this partition
                for by in 0..4u32 {
                    for bx in blk_x..blk_x + 2 {
                        let blk_idx = (bx + by * 4) as usize;
                        ctx.mv_ctx.set_raw(
                            mb_x,
                            mb_y,
                            blk_idx,
                            mv,
                            ref_idx as i8,
                            mb.ref_idx_raw_l0[part as usize].max(0),
                        );
                    }
                }
            }
        }
        3 | 4 => {
            // P_8x8 / P_8x8ref0: four 8x8 sub-partitions
            // Each sub-partition may be further divided (8x4, 4x8, 4x4).
            // For simplicity, we handle 8x8 sub-partition type (sub_mb_type == 0)
            // and treat 8x4, 4x8, 4x4 sub-partitions as 8x8 with the same MV.
            for i8x8 in 0..4usize {
                let ref_idx = mb.ref_idx_l0[i8x8].max(0) as usize;
                let part_x = (i8x8 % 2) as u32 * 2; // 0 or 2 in 4x4 block units
                let part_y = (i8x8 / 2) as u32 * 2; // 0 or 2

                let sub_type = mb.sub_mb_type[i8x8];
                trace!(mb_x, mb_y, i8x8, sub_type, ref_idx, "P_8x8 sub");

                match sub_type {
                    0 => {
                        // 8x8 sub-partition
                        let n = ctx.mv_ctx.get_neighbors_slice(
                            mb_x,
                            mb_y,
                            part_x,
                            part_y,
                            2,
                            Some(&ctx.slice_table),
                            ctx.current_slice,
                        );
                        trace!(
                            mb_x, mb_y, i8x8, part_x, part_y,
                            mv_a = ?n.mv_a, ref_a = n.ref_a, a_avail = n.a_avail,
                            mv_b = ?n.mv_b, ref_b = n.ref_b, b_avail = n.b_avail,
                            mv_c = ?n.mv_c, ref_c = n.ref_c, c_avail = n.c_avail,
                            ref_idx, "P_8x8 neighbors"
                        );
                        let mvp = mvpred::predict_mv(
                            n.mv_a,
                            n.mv_b,
                            n.mv_c,
                            n.ref_a,
                            n.ref_b,
                            n.ref_c,
                            mb.ref_idx_raw_l0[i8x8].max(0),
                            n.a_avail,
                            n.b_avail,
                            n.c_avail,
                        );
                        let mvd_idx = i8x8 * 4;
                        let mv = [
                            mvp[0].wrapping_add(mb.mvd_l0[mvd_idx][0]),
                            mvp[1].wrapping_add(mb.mvd_l0[mvd_idx][1]),
                        ];
                        trace!(mb_x, mb_y, i8x8, mvp = ?mvp, mvd = ?mb.mvd_l0[mvd_idx], mv = ?mv, "P_8x8 MV");

                        let ref_pic = &ref_pics[ref_idx.min(ref_pics.len() - 1)];
                        apply_mc_partition(
                            ctx,
                            ref_pic,
                            mb_x,
                            mb_y,
                            part_x * 4,
                            part_y * 4,
                            8,
                            8,
                            mv,
                            (mb.ref_idx_raw_l0[i8x8] & 1) as u8,
                        );
                        if slice_hdr.use_weight || slice_hdr.use_weight_chroma {
                            apply_weight_p(
                                ctx,
                                slice_hdr,
                                mb_x,
                                mb_y,
                                part_x * 4,
                                part_y * 4,
                                8,
                                8,
                                ref_idx,
                            );
                        }

                        for by in part_y..part_y + 2 {
                            for bx in part_x..part_x + 2 {
                                ctx.mv_ctx.set_raw(
                                    mb_x,
                                    mb_y,
                                    (bx + by * 4) as usize,
                                    mv,
                                    ref_idx as i8,
                                    mb.ref_idx_raw_l0[i8x8].max(0),
                                );
                            }
                        }
                    }
                    1 => {
                        // 8x4 sub-partition: two 8x4 blocks
                        for sub in 0..2u32 {
                            let sub_y = part_y + sub;
                            let n = ctx.mv_ctx.get_neighbors_slice(
                                mb_x,
                                mb_y,
                                part_x,
                                sub_y,
                                2,
                                Some(&ctx.slice_table),
                                ctx.current_slice,
                            );
                            let mvp = mvpred::predict_mv(
                                n.mv_a,
                                n.mv_b,
                                n.mv_c,
                                n.ref_a,
                                n.ref_b,
                                n.ref_c,
                                mb.ref_idx_raw_l0[i8x8].max(0),
                                n.a_avail,
                                n.b_avail,
                                n.c_avail,
                            );
                            let mvd_idx = i8x8 * 4 + sub as usize;
                            let mv = [
                                mvp[0].wrapping_add(mb.mvd_l0[mvd_idx][0]),
                                mvp[1].wrapping_add(mb.mvd_l0[mvd_idx][1]),
                            ];
                            trace!(mb_x, mb_y, i8x8, sub, part_x, sub_y,
                                mv_a = ?n.mv_a, ref_a = n.ref_a, a_avail = n.a_avail,
                                mv_b = ?n.mv_b, ref_b = n.ref_b, b_avail = n.b_avail,
                                mv_c = ?n.mv_c, ref_c = n.ref_c, c_avail = n.c_avail,
                                mvp = ?mvp, mvd = ?mb.mvd_l0[mvd_idx], mv = ?mv, "P_8x4 MV");

                            let ref_pic = &ref_pics[ref_idx.min(ref_pics.len() - 1)];
                            apply_mc_partition(
                                ctx,
                                ref_pic,
                                mb_x,
                                mb_y,
                                part_x * 4,
                                sub_y * 4,
                                8,
                                4,
                                mv,
                                (mb.ref_idx_raw_l0[i8x8] & 1) as u8,
                            );
                            if slice_hdr.use_weight || slice_hdr.use_weight_chroma {
                                apply_weight_p(
                                    ctx,
                                    slice_hdr,
                                    mb_x,
                                    mb_y,
                                    part_x * 4,
                                    sub_y * 4,
                                    8,
                                    4,
                                    ref_idx,
                                );
                            }

                            for bx in part_x..part_x + 2 {
                                ctx.mv_ctx.set_raw(
                                    mb_x,
                                    mb_y,
                                    (bx + sub_y * 4) as usize,
                                    mv,
                                    ref_idx as i8,
                                    mb.ref_idx_raw_l0[i8x8].max(0),
                                );
                            }
                        }
                    }
                    2 => {
                        // 4x8 sub-partition: two 4x8 blocks
                        for sub in 0..2u32 {
                            let sub_x = part_x + sub;
                            let n = ctx.mv_ctx.get_neighbors_slice(
                                mb_x,
                                mb_y,
                                sub_x,
                                part_y,
                                1,
                                Some(&ctx.slice_table),
                                ctx.current_slice,
                            );
                            let mvp = mvpred::predict_mv(
                                n.mv_a,
                                n.mv_b,
                                n.mv_c,
                                n.ref_a,
                                n.ref_b,
                                n.ref_c,
                                mb.ref_idx_raw_l0[i8x8].max(0),
                                n.a_avail,
                                n.b_avail,
                                n.c_avail,
                            );
                            let mvd_idx = i8x8 * 4 + sub as usize;
                            let mv = [
                                mvp[0].wrapping_add(mb.mvd_l0[mvd_idx][0]),
                                mvp[1].wrapping_add(mb.mvd_l0[mvd_idx][1]),
                            ];
                            trace!(mb_x, mb_y, i8x8, sub, sub_x, part_y,
                                mv_a = ?n.mv_a, ref_a = n.ref_a, a_avail = n.a_avail,
                                mv_b = ?n.mv_b, ref_b = n.ref_b, b_avail = n.b_avail,
                                mv_c = ?n.mv_c, ref_c = n.ref_c, c_avail = n.c_avail,
                                mvp = ?mvp, mvd = ?mb.mvd_l0[mvd_idx], mv = ?mv, "P_4x8 MV");

                            let ref_pic = &ref_pics[ref_idx.min(ref_pics.len() - 1)];
                            apply_mc_partition(
                                ctx,
                                ref_pic,
                                mb_x,
                                mb_y,
                                sub_x * 4,
                                part_y * 4,
                                4,
                                8,
                                mv,
                                (mb.ref_idx_raw_l0[i8x8] & 1) as u8,
                            );
                            if slice_hdr.use_weight || slice_hdr.use_weight_chroma {
                                apply_weight_p(
                                    ctx,
                                    slice_hdr,
                                    mb_x,
                                    mb_y,
                                    sub_x * 4,
                                    part_y * 4,
                                    4,
                                    8,
                                    ref_idx,
                                );
                            }

                            for by in part_y..part_y + 2 {
                                ctx.mv_ctx.set_raw(
                                    mb_x,
                                    mb_y,
                                    (sub_x + by * 4) as usize,
                                    mv,
                                    ref_idx as i8,
                                    mb.ref_idx_raw_l0[i8x8].max(0),
                                );
                            }
                        }
                    }
                    3 => {
                        // 4x4 sub-partition: four 4x4 blocks
                        for sub in 0..4u32 {
                            let sub_x = part_x + (sub % 2);
                            let sub_y = part_y + (sub / 2);
                            let n = ctx.mv_ctx.get_neighbors_slice(
                                mb_x,
                                mb_y,
                                sub_x,
                                sub_y,
                                1,
                                Some(&ctx.slice_table),
                                ctx.current_slice,
                            );
                            let mvp = mvpred::predict_mv(
                                n.mv_a,
                                n.mv_b,
                                n.mv_c,
                                n.ref_a,
                                n.ref_b,
                                n.ref_c,
                                mb.ref_idx_raw_l0[i8x8].max(0),
                                n.a_avail,
                                n.b_avail,
                                n.c_avail,
                            );
                            let mvd_idx = i8x8 * 4 + sub as usize;
                            let mv = [
                                mvp[0].wrapping_add(mb.mvd_l0[mvd_idx][0]),
                                mvp[1].wrapping_add(mb.mvd_l0[mvd_idx][1]),
                            ];

                            let ref_pic = &ref_pics[ref_idx.min(ref_pics.len() - 1)];
                            apply_mc_partition(
                                ctx,
                                ref_pic,
                                mb_x,
                                mb_y,
                                sub_x * 4,
                                sub_y * 4,
                                4,
                                4,
                                mv,
                                (mb.ref_idx_raw_l0[i8x8] & 1) as u8,
                            );
                            if slice_hdr.use_weight || slice_hdr.use_weight_chroma {
                                apply_weight_p(
                                    ctx,
                                    slice_hdr,
                                    mb_x,
                                    mb_y,
                                    sub_x * 4,
                                    sub_y * 4,
                                    4,
                                    4,
                                    ref_idx,
                                );
                            }

                            ctx.mv_ctx.set_raw(
                                mb_x,
                                mb_y,
                                (sub_x + sub_y * 4) as usize,
                                mv,
                                ref_idx as i8,
                                mb.ref_idx_raw_l0[i8x8].max(0),
                            );
                        }
                    }
                    _ => {
                        // Invalid sub_mb_type — fill gray
                        fill_mb_gray(ctx, mb_x, mb_y);
                    }
                }
            }
        }
        _ => {
            // Unknown inter mb_type — fill gray
            fill_mb_gray(ctx, mb_x, mb_y);
            for blk in 0..16 {
                ctx.mv_ctx.set(mb_x, mb_y, blk, [0, 0], 0);
            }
        }
    }

    {
        let (luma_off, _stride) = luma_mb_offset(&ctx.pic, mb_x, mb_y, ctx.mb_field);
        let mut mc_row0 = [0u8; 16];
        mc_row0.copy_from_slice(&ctx.pic.y[luma_off..luma_off + 16]);
        trace!(mb_x, mb_y, row0 = ?mc_row0, "inter MC luma");
    }

    // Add residual on top of the motion-compensated prediction.
    // SP/SI inter MBs reconstruct through the SP process instead (8.5.2).
    let cbp_luma = mb.cbp & 0x0F;
    if sp_smb {
        reconstruct_sp_luma_mb(ctx, &mb.luma_coeffs[..16], slice_hdr, mb_x, mb_y, qp);
    } else if cbp_luma != 0 {
        if mb.transform_size_8x8_flag {
            // 8x8 transform inter residual (High profile)
            for (i8x8, &(bx, by)) in BLOCK_8X8_OFFSET.iter().enumerate() {
                if cbp_luma & (1 << i8x8) != 0 {
                    let cqm = 3; // inter
                    let dequant_table = &ctx.dequant8.coeffs[cqm][qp as usize];
                    dequant::dequant_8x8(&mut mb.luma_8x8_coeffs[i8x8], dequant_table);
                    trace!(
                        mb_x,
                        mb_y,
                        block_idx = i8x8,
                        qp,
                        cqm,
                        coeff_sum = mb.luma_8x8_coeffs[i8x8]
                            .iter()
                            .map(|&c| c.unsigned_abs() as u32)
                            .sum::<u32>(),
                        dc = mb.luma_8x8_coeffs[i8x8][0],
                        "DEQUANT"
                    );
                    // bx/by are pixel offsets within MB (0 or 8)
                    let blk_x_4 = bx / 4; // 0 or 2 in 4x4-block units
                    let blk_y_4 = by / 4;
                    let (offset, field_stride) =
                        luma_block_offset(&ctx.pic, mb_x, mb_y, blk_x_4, blk_y_4, ctx.mb_field);
                    idct::idct8x8_add_keep(
                        &mut ctx.pic.y[offset..],
                        field_stride,
                        &mb.luma_8x8_coeffs[i8x8],
                    );
                    {
                        let mut post_sum = 0u32;
                        for dy in 0..8usize {
                            for dx in 0..8usize {
                                post_sum = post_sum.wrapping_add(
                                    ctx.pic.y[offset + dy * field_stride + dx] as u32,
                                );
                            }
                        }
                        trace!(mb_x, mb_y, i8x8, post_sum, "POST_IDCT_8X8");
                    }
                }
            }
        } else {
            let dq_table = &ctx.dequant4.coeffs[3][qp as usize]; // inter Y
            for (block, &(blk_x, blk_y)) in BLOCK_INDEX_TO_XY.iter().enumerate() {
                let group_8x8 = (blk_y / 2) * 2 + (blk_x / 2);
                if cbp_luma & (1 << group_8x8) != 0 {
                    let raster_idx = block_to_raster(block);
                    // Keep full-precision coefficients for the u16 path:
                    // high-depth dequantized values can exceed i16.
                    dequant::dequant_4x4_wide(
                        &mut mb.luma_coeffs32[raster_idx],
                        &mb.luma_coeffs[raster_idx],
                        dq_table,
                    );
                    dequant::dequant_4x4(&mut mb.luma_coeffs[raster_idx], dq_table);
                    trace!(
                        mb_x,
                        mb_y,
                        block_idx = block,
                        qp,
                        coeff_sum = mb.luma_coeffs[raster_idx]
                            .iter()
                            .map(|&c| c.unsigned_abs() as u32)
                            .sum::<u32>(),
                        dc = mb.luma_coeffs[raster_idx][0],
                        "DEQUANT"
                    );
                    let (offset, stride) =
                        luma_block_offset(&ctx.pic, mb_x, mb_y, blk_x, blk_y, ctx.mb_field);
                    idct::idct4x4_add_keep(
                        &mut ctx.pic.y[offset..],
                        stride,
                        &mb.luma_coeffs[raster_idx],
                    );
                }
            }
        }
    }

    dequant_extra_444_planes(ctx, mb, chroma_qp);
    add_444_planes_residual(ctx, mb, mb_x, mb_y, chroma_qp);

    {
        let (luma_off, _stride) = luma_mb_offset(&ctx.pic, mb_x, mb_y, ctx.mb_field);
        let mut final_row0 = [0u8; 16];
        final_row0.copy_from_slice(&ctx.pic.y[luma_off..luma_off + 16]);
        trace!(mb_x, mb_y, row0 = ?final_row0, "inter final luma");
    }

    // Decode chroma for inter MB (same as intra, but prediction is from MC)
    if sp_smb {
        reconstruct_sp_chroma_mb(ctx, mb, slice_hdr, mb_x, mb_y, qp);
    } else {
        decode_chroma_inter(ctx, mb, mb_x, mb_y, chroma_qp);
    }
}

/// True when this MB uses the SP/SI reconstruction (JM `smb`): an inter MB
/// in an SP or SI slice. Only 8-bit 4:2:0 and the 4x4 transform are
/// implemented; everything else stays on the normal decode path.
fn is_sp_smb(ctx: &FrameDecodeContext, slice_hdr: &SliceHeader, mb: &Macroblock) -> bool {
    matches!(slice_hdr.slice_type, SliceType::SP | SliceType::SI)
        && !mb.is_intra
        && !mb.transform_size_8x8_flag
        && ctx.pic.bit_depth == 8
        && ctx.pic.chroma_format_idc == 1
}

/// SP/SI luma reconstruction: requantize the prediction at QP_S, add the
/// residual levels, dequantize at QP_S and inverse transform (JM itrans_sp).
fn reconstruct_sp_luma_mb(
    ctx: &mut FrameDecodeContext,
    levels: &[[i16; 16]],
    slice_hdr: &SliceHeader,
    mb_x: u32,
    mb_y: u32,
    qp: u8,
) {
    let (luma_off, stride) = luma_mb_offset(&ctx.pic, mb_x, mb_y, ctx.mb_field);
    let mut out = [0u8; 256];
    sp::reconstruct_sp_luma(
        &ctx.pic.y[luma_off..],
        stride,
        levels,
        qp,
        slice_hdr.slice_qs.clamp(0, 51) as u8,
        slice_hdr.sp_for_switch_flag,
        &mut out,
        16,
    );
    for y in 0..16 {
        let dst = luma_off + y * stride;
        ctx.pic.y[dst..dst + 16].copy_from_slice(&out[y * 16..y * 16 + 16]);
    }
}

/// SP/SI chroma reconstruction (JM itrans_sp_cr + itrans4x4).
fn reconstruct_sp_chroma_mb(
    ctx: &mut FrameDecodeContext,
    mb: &Macroblock,
    slice_hdr: &SliceHeader,
    mb_x: u32,
    mb_y: u32,
    qp: u8,
) {
    let si = slice_hdr.slice_type == SliceType::SI;
    for plane in 0..2usize {
        let (c_off, c_stride) = chroma_mb_offset(&ctx.pic, mb_x, mb_y, ctx.mb_field);
        let dc: [i16; 4] = mb.chroma_dc[plane][..4].try_into().unwrap();
        let ac: [[i16; 16]; 4] = mb.chroma_ac[plane][..4].try_into().unwrap();
        let mut out = [0u8; 64];
        {
            let pred = if plane == 0 { &ctx.pic.u } else { &ctx.pic.v };
            sp::reconstruct_sp_chroma(
                &pred[c_off..],
                c_stride,
                &dc,
                &ac,
                qp,
                slice_hdr.slice_qs.clamp(0, 51) as u8,
                slice_hdr.sp_for_switch_flag,
                si,
                &mut out,
                8,
            );
        }
        let dst_plane = if plane == 0 {
            &mut ctx.pic.u
        } else {
            &mut ctx.pic.v
        };
        for y in 0..8 {
            let dst = c_off + y * c_stride;
            dst_plane[dst..dst + 8].copy_from_slice(&out[y * 8..y * 8 + 8]);
        }
    }
}

/// Effective parity (1 top, 2 bottom, 3 frame) of the reference field a
/// partition addresses.
///
/// FFmpeg keeps both frame entries and field views in `ref_list`: field
/// pictures carry parity through `pic_as_field()`, and MBAFF field MBs select
/// the field view `ref_list[16 + 2*i + p]` via `(16 + ref) ^ (mb_y & 1)`
/// (h264_refs.c:39-53,268-290; h264_mb_template.c:83-90). `LIST` is 0 or 1.
#[inline]
fn field_view_parity(ctx: &FrameDecodeContext, ref_pic: &RefPic, mb_y: u32, raw_parity: u8) -> u8 {
    if !ctx.mb_field || ref_pic.is_field() {
        return ref_pic.parity;
    }
    // MBAFF field MB over a frame entry: the bitstream index is a field index
    // (2*frame + p) and the selected view flips with the MB parity.
    if raw_parity != 0xFF {
        return 1 + ((raw_parity ^ (mb_y as u8)) & 1);
    }
    ref_pic.parity
}

/// Index into `FrameDecodeContext::implicit_weight` for one reference entry.
///
/// FFmpeg remaps references of field-coded MBAFF MBs to the field view
/// `(16 + ref) ^ (mb_y & 1)` (h264_mb_template.c:83-90) before looking up the
/// implicit weight; other MBs keep the list index. `raw` is the own-domain
/// (`ref_cache`) reference index, which equals the frame index outside field
/// MBs.
#[inline]
pub(crate) fn implicit_weight_ref_index(ctx: &FrameDecodeContext, raw: u8, mb_y: u32) -> usize {
    if ctx.mb_field && ctx.is_mbaff {
        16 + ((raw as usize) ^ (mb_y as usize & 1))
    } else {
        raw as usize
    }
}

/// Raw FFmpeg `ref_cache` index for 4x4 block `i4` of a direct prediction.
///
/// `DirectMb::blocks` stores references in Oxmpeg's frame domain, while the
/// MBAFF field view is selected by the raw field index `2 * frame + parity`
/// (h264_mb_template.c:83-90). `raw_l0`/`raw_l1` keep the captured 8x8 raw
/// indices; -1 means the list is not used.
#[inline]
fn direct_raw_idx(d: &direct::DirectMb, i4: usize, list: usize) -> i8 {
    let g = ((i4 % 4) >> 1) + ((i4 / 4) >> 1) * 2;
    let r = if list == 0 { d.raw_l0[g] } else { d.raw_l1[g] };
    if r < 0 { -1 } else { r }
}

/// Apply motion compensation for one partition block.
///
/// Copies the motion-compensated luma and chroma prediction from `ref_pic` into
/// the destination picture buffer at (mb_x*16 + px_offset_x, mb_y*16 + px_offset_y).
#[allow(clippy::too_many_arguments)]
fn apply_mc_partition(
    ctx: &mut FrameDecodeContext,
    ref_pic: &RefPic,
    mb_x: u32,
    mb_y: u32,
    px_offset_x: u32,
    px_offset_y: u32,
    block_w: usize,
    block_h: usize,
    mv: [i16; 2],
    raw_parity: u8,
) {
    // FFmpeg addresses the reference through a field view whenever the
    // current MB is field-coded, not only when the reference itself is a
    // field: sl->mb_linesize = sl->linesize * 2 under MB_FIELD
    // (h264_mb_template.c:65-66, h264_slice.c:2595-2605), and mc_part_std
    // shifts the reference row by (mb_y >> MB_FIELD) (h264_mb.c:337-343).
    // The reference data pointer carries the selected field's offset
    // (h264_refs.c pic_as_field / h264_fill_mbaff_ref_list).
    let field_view = ctx.mb_field;
    // Parity (1 top, 2 bottom, 3 frame) of the reference field actually
    // addressed. True field entries carry it; MBAFF field MBs select
    // ref_list[16 + 2*i + p] through (16 + ref) ^ (mb_y & 1)
    // (h264_mb_template.c:83-90), so p = (raw ^ mb_y) & 1.
    let view_parity = field_view_parity(ctx, ref_pic, mb_y, raw_parity);
    let ref_mb_y = if field_view { mb_y / 2 } else { mb_y };
    let dst_y = (ref_mb_y * 16 + px_offset_y) as i32;
    let mvy = mv[1] as i32;

    // Compute the highest reference pixel row needed.
    // MV is quarter-pel; 6-tap luma filter reads 2 pixels above + 3 below.
    let ref_y_bottom = dst_y + (mvy >> 2) + block_h as i32 + 3;
    let needed_mb_row = (ref_y_bottom.max(0) as u32 / 16).min(ref_pic.mb_height() - 1);

    // A bottom field may reference the already-decoded top field of the same
    // picture. Its row progress counter tracks the current field, so waiting
    // here would deadlock (FFmpeg h264_mb.c:60-70 skips the same check).
    let self_field_ref = Arc::ptr_eq(&ref_pic.pic, ctx.pic.shared()) && ref_pic.is_field();
    if !self_field_ref {
        ref_pic.wait_for_mb_row(needed_mb_row as i32);
    }

    // SAFETY: the top field of a self-reference is complete before the bottom
    // field starts; all other rows are guaranteed by wait_for_row.
    let rp = unsafe { ref_pic.data() };
    let field_luma_offset = if field_view && view_parity == 2 {
        rp.y_stride
    } else {
        0
    };
    let ref_luma_stride = if field_view {
        rp.y_stride * 2
    } else {
        rp.y_stride
    };
    let ref_luma_height = if field_view { rp.height / 2 } else { rp.height };

    // Compute field-aware destination offset and stride.
    // In field mode, the dst stride is doubled and the offset is adjusted for bottom field.
    // The reference picture is always frame-mode (full-frame stride), so ref addressing is unchanged.
    let mb_field = ctx.mb_field;
    let (luma_mb_off, luma_dst_stride) = luma_mb_offset(&ctx.pic, mb_x, mb_y, mb_field);
    let luma_offset = luma_mb_off + px_offset_y as usize * luma_dst_stride + px_offset_x as usize;

    let dst_x = (mb_x * 16 + px_offset_x) as i32;

    // Quarter-pixel MV components
    let mvx = mv[0] as i32;

    // Luma: quarter-pixel precision
    let luma_ref_x = dst_x + (mvx >> 2);
    let luma_ref_y = dst_y + (mvy >> 2);
    let luma_dx = (mvx & 3) as u8;
    let luma_dy = (mvy & 3) as u8;

    mc::mc_luma(
        &mut ctx.pic.y[luma_offset..],
        luma_dst_stride,
        &rp.y[field_luma_offset..],
        ref_luma_stride,
        luma_ref_x,
        luma_ref_y,
        luma_dx,
        luma_dy,
        block_w,
        block_h,
        rp.width,
        ref_luma_height,
        &mut ctx.mc_scratch,
    );

    if ctx.pic.chroma_format_idc == 3 {
        // 4:4:4: Cb/Cr have luma geometry and are predicted with the same
        // qpel luma MC (FFmpeg mc_dir_part, chroma_idc == 3).
        for p in 1..3usize {
            mc::mc_luma(
                &mut plane8_mut(&mut ctx.pic, p)[luma_offset..],
                luma_dst_stride,
                &plane8(rp, p)[field_luma_offset..],
                ref_luma_stride,
                luma_ref_x,
                luma_ref_y,
                luma_dx,
                luma_dy,
                block_w,
                block_h,
                rp.width,
                ref_luma_height,
                &mut ctx.mc_scratch,
            );
        }
        return;
    }

    // Chroma: eighth-pixel precision (MV divided by 2 with rounding)
    let chroma422 = ctx.pic.chroma_format_idc == 2;
    let chroma_w = block_w / 2;
    let chroma_h = if chroma422 { block_h } else { block_h / 2 };
    if chroma_w == 0 || chroma_h == 0 {
        return; // Partitions smaller than 4 pixels wide don't have separate chroma
    }

    let (chroma_mb_off, chroma_dst_stride) = chroma_mb_offset(&ctx.pic, mb_x, mb_y, mb_field);
    // 4:2:2 chroma has full vertical resolution: destination rows use luma
    // units (FFmpeg h264_mb.c mc_part_std: yuv422 adds 2*y_offset).
    let chroma_y_off = if chroma422 {
        px_offset_y
    } else {
        px_offset_y / 2
    };
    let chroma_offset =
        chroma_mb_off + chroma_y_off as usize * chroma_dst_stride + (px_offset_x / 2) as usize;

    // For MV-based reference lookup, use field coordinates for field refs.
    let chroma_dst_x = (mb_x * 8 + px_offset_x / 2) as i32;
    let chroma_dst_y = if chroma422 {
        (ref_mb_y * 16 + px_offset_y) as i32
    } else {
        (ref_mb_y * 8 + px_offset_y / 2) as i32
    };

    let cmvx = mvx;
    // FFmpeg h264_mb.c: for 4:2:0 field MBs the chroma MV is offset when
    // predicting from a field of opposite parity (reference is the ref
    // picture's field mask: 1 top, 2 bottom, 3 frame).
    let mut cmvy = mvy;
    if !chroma422 && ctx.mb_field && ctx.pic.chroma_format_idc == 1 {
        cmvy += 2 * ((mb_y & 1) as i32 - (view_parity as i32 - 1));
    }
    let chroma_ref_x = chroma_dst_x + (cmvx >> 3);
    // 4:2:2 chroma vertical MV is quarter-pel (ysh=2), not eighth-pel;
    // the fractional part is `(my << 1) & 7` in FFmpeg mc_dir_part.
    let chroma_ref_y = if chroma422 {
        chroma_dst_y + (cmvy >> 2)
    } else {
        chroma_dst_y + (cmvy >> 3)
    };
    let chroma_dx = (cmvx & 7) as u8;
    let chroma_dy = if chroma422 {
        ((cmvy << 1) & 7) as u8
    } else {
        (cmvy & 7) as u8
    };

    let field_chroma_offset = if field_view && view_parity == 2 {
        rp.uv_stride
    } else {
        0
    };
    let ref_chroma_stride = if field_view {
        rp.uv_stride * 2
    } else {
        rp.uv_stride
    };
    trace!(
        mb_x, mb_y, mb_field, field_view,
        mv = ?mv,
        ref_parity = ref_pic.parity, view_parity, ref_mb_y,
        px_off_x = px_offset_x, px_off_y = px_offset_y,
        luma_src_off = field_luma_offset as i64 + luma_ref_y as i64 * ref_luma_stride as i64 + luma_ref_x as i64,
        ref_luma_stride, luma_ref_x, luma_ref_y,
        luma_dst_off = luma_offset, luma_dst_stride,
        chroma_src_off = field_chroma_offset as i64 + chroma_ref_y as i64 * ref_chroma_stride as i64 + chroma_ref_x as i64,
        ref_chroma_stride, chroma_ref_x, chroma_ref_y,
        chroma_dst_off = chroma_offset, chroma_dst_stride, cmvy,
        "MC_SRC"
    );
    let ref_chroma_height = if field_view && !chroma422 {
        rp.height / 4
    } else if chroma422 && !field_view {
        rp.height
    } else {
        rp.height / 2
    };
    mc::mc_chroma(
        &mut ctx.pic.u[chroma_offset..],
        chroma_dst_stride,
        &rp.u[field_chroma_offset..],
        ref_chroma_stride,
        chroma_ref_x,
        chroma_ref_y,
        chroma_dx,
        chroma_dy,
        chroma_w,
        chroma_h,
        rp.width / 2,
        ref_chroma_height,
    );

    mc::mc_chroma(
        &mut ctx.pic.v[chroma_offset..],
        chroma_dst_stride,
        &rp.v[field_chroma_offset..],
        ref_chroma_stride,
        chroma_ref_x,
        chroma_ref_y,
        chroma_dx,
        chroma_dy,
        chroma_w,
        chroma_h,
        rp.width / 2,
        ref_chroma_height,
    );
}

/// Decode a P_SKIP macroblock.
///
/// P_SKIP macroblocks have no residual, no QP delta, and no bitstream data.
/// The motion vector is derived from neighbors (A=left, B=top, C=top-right).
/// QP carries forward from the previous macroblock.
///
/// Reference: ITU-T H.264 Section 7.4.5, 8.4.1.1
pub fn decode_skip_mb(
    ctx: &mut FrameDecodeContext,
    slice_hdr: &SliceHeader,
    mb_x: u32,
    mb_y: u32,
    ref_pics: &[RefPic],
    _ref_pics_l1: &[RefPic],
) {
    // Neighbour geometry and MAP_F2F depend on the current MB's field flag;
    // skip MBs bypass decode_macroblock, which sets it for parsed MBs.
    ctx.mv_ctx.field_top = ctx.mb_field;
    if ref_pics.is_empty() {
        fill_mb_gray(ctx, mb_x, mb_y);
        for blk in 0..16 {
            ctx.mv_ctx.set(mb_x, mb_y, blk, [0, 0], 0);
        }
    } else {
        // Compute skip MV from neighbors
        let n = ctx.mv_ctx.get_neighbors_slice(
            mb_x,
            mb_y,
            0,
            0,
            4,
            Some(&ctx.slice_table),
            ctx.current_slice,
        );
        trace!(
            mb_x, mb_y,
            mv_a = ?n.mv_a, ref_a = n.ref_a, a_avail = n.a_avail,
            mv_b = ?n.mv_b, ref_b = n.ref_b, b_avail = n.b_avail,
            mv_c = ?n.mv_c, ref_c = n.ref_c, c_avail = n.c_avail,
            "P_SKIP neighbors"
        );
        let mv = mvpred::predict_mv_skip_full(
            n.mv_a, n.mv_b, n.mv_c, n.ref_a, n.ref_b, n.ref_c, n.a_avail, n.b_avail, n.c_avail,
        );
        trace!(mb_x, mb_y, mv = ?mv, "P_SKIP MV");

        // Apply motion compensation from ref_pics[0]
        apply_mc_partition(ctx, &ref_pics[0], mb_x, mb_y, 0, 0, 16, 16, mv, 0);
        if slice_hdr.use_weight || slice_hdr.use_weight_chroma {
            apply_weight_p(ctx, slice_hdr, mb_x, mb_y, 0, 0, 16, 16, 0);
        }

        // Fill MV context for all 16 4x4 blocks
        for blk in 0..16 {
            ctx.mv_ctx.set(mb_x, mb_y, blk, mv, 0);
        }
    }

    // SP/SI skip MBs also go through the SP requantization (JM mb_pred_sp_skip).
    if matches!(slice_hdr.slice_type, SliceType::SP | SliceType::SI)
        && ctx.pic.bit_depth == 8
        && ctx.pic.chroma_format_idc == 1
    {
        reconstruct_sp_luma_mb(ctx, &[[0i16; 16]; 16], slice_hdr, mb_x, mb_y, ctx.qp);
        reconstruct_sp_chroma_zero(ctx, slice_hdr, mb_x, mb_y);
    }

    // Record slice ownership, update neighbor context, and store deblock info.
    finalize_skip_mb(ctx, mb_x, mb_y, false);
}

/// SP/SI chroma reconstruction for a skip MB (zero residual).
fn reconstruct_sp_chroma_zero(
    ctx: &mut FrameDecodeContext,
    slice_hdr: &SliceHeader,
    mb_x: u32,
    mb_y: u32,
) {
    let si = slice_hdr.slice_type == SliceType::SI;
    for plane in 0..2usize {
        let (c_off, c_stride) = chroma_mb_offset(&ctx.pic, mb_x, mb_y, ctx.mb_field);
        let mut out = [0u8; 64];
        {
            let pred = if plane == 0 { &ctx.pic.u } else { &ctx.pic.v };
            sp::reconstruct_sp_chroma(
                &pred[c_off..],
                c_stride,
                &[0i16; 4],
                &[[0i16; 16]; 4],
                slice_hdr.slice_qp.clamp(0, 51) as u8,
                slice_hdr.slice_qs.clamp(0, 51) as u8,
                slice_hdr.sp_for_switch_flag,
                si,
                &mut out,
                8,
            );
        }
        let dst_plane = if plane == 0 {
            &mut ctx.pic.u
        } else {
            &mut ctx.pic.v
        };
        for y in 0..8 {
            let dst = c_off + y * c_stride;
            dst_plane[dst..dst + 8].copy_from_slice(&out[y * 8..y * 8 + 8]);
        }
    }
}

/// Decode a B_Skip macroblock (direct prediction, no residual).
///
/// B_Skip uses direct prediction (spatial or temporal based on slice header)
/// for both L0 and L1 MVs, then averages the two MC predictions.
pub fn decode_b_skip_mb(
    ctx: &mut FrameDecodeContext,
    slice_hdr: &SliceHeader,
    mb_x: u32,
    mb_y: u32,
    ref_pics: &[RefPic],
    ref_pics_l1: &[RefPic],
) {
    // Direct modes read neighbours through MvContext; keep its field flag in
    // sync with this MB like decode_macroblock does for parsed MBs.
    ctx.mv_ctx.field_top = ctx.mb_field;
    if ref_pics.is_empty() || ref_pics_l1.is_empty() {
        fill_mb_gray(ctx, mb_x, mb_y);
        for blk in 0..16 {
            ctx.mv_ctx.set(mb_x, mb_y, blk, [0, 0], 0);
            ctx.mv_ctx.set_l1(mb_x, mb_y, blk, [0, 0], 0);
        }
    } else {
        // Compute direct MVs per 4x4 block
        let direct = direct::pred_direct(
            ctx,
            mb_x,
            mb_y,
            slice_hdr.direct_spatial_mv_pred_flag,
            false,
            [true; 4],
        );
        ctx.direct_mb_kind = direct.mb_kind;
        let mb_idx = (mb_y * ctx.mb_width + mb_x) as usize;
        ctx.mb_raw_l0[mb_idx * 4..mb_idx * 4 + 4].copy_from_slice(&direct.raw_l0);
        ctx.mb_raw_l1[mb_idx * 4..mb_idx * 4 + 4].copy_from_slice(&direct.raw_l1);

        trace!(mb_x, mb_y, direct_spatial = slice_hdr.direct_spatial_mv_pred_flag, direct = ?direct, "B skip direct");
        for (i4, &(mv_l0, ref_l0, mv_l1, ref_l1)) in direct.blocks.iter().enumerate() {
            let bx = (i4 % 4) as u32;
            let by = (i4 / 4) as u32;
            let use_l0 = ref_l0 >= 0;
            let use_l1 = ref_l1 >= 0;
            let px_x = bx * 4;
            let px_y = by * 4;
            let raw_l0 = direct_raw_idx(&direct, i4, 0);
            let raw_l1 = direct_raw_idx(&direct, i4, 1);

            if use_l0 && use_l1 {
                apply_mc_bi_partition(
                    ctx,
                    ref_pics,
                    ref_pics_l1,
                    mb_x,
                    mb_y,
                    px_x,
                    px_y,
                    4,
                    4,
                    mv_l0,
                    ref_l0,
                    mv_l1,
                    ref_l1,
                    raw_l0.max(0) as u8,
                    raw_l1.max(0) as u8,
                    slice_hdr,
                );
            } else if use_l0 {
                let ref_pic = &ref_pics[(ref_l0 as usize).min(ref_pics.len() - 1)];
                apply_mc_partition(
                    ctx,
                    ref_pic,
                    mb_x,
                    mb_y,
                    px_x,
                    px_y,
                    4,
                    4,
                    mv_l0,
                    raw_l0.max(0) as u8,
                );
                if slice_hdr.use_weight || slice_hdr.use_weight_chroma {
                    apply_weight_list(
                        ctx,
                        slice_hdr,
                        mb_x,
                        mb_y,
                        px_x,
                        px_y,
                        4,
                        4,
                        ref_l0.max(0) as usize,
                        0,
                    );
                }
            } else if use_l1 {
                let ref_pic = &ref_pics_l1[(ref_l1 as usize).min(ref_pics_l1.len() - 1)];
                apply_mc_partition(
                    ctx,
                    ref_pic,
                    mb_x,
                    mb_y,
                    px_x,
                    px_y,
                    4,
                    4,
                    mv_l1,
                    raw_l1.max(0) as u8,
                );
                if slice_hdr.use_weight || slice_hdr.use_weight_chroma {
                    apply_weight_list(
                        ctx,
                        slice_hdr,
                        mb_x,
                        mb_y,
                        px_x,
                        px_y,
                        4,
                        4,
                        ref_l1.max(0) as usize,
                        1,
                    );
                }
            }

            ctx.mv_ctx.set_raw(mb_x, mb_y, i4, mv_l0, ref_l0, raw_l0);
            ctx.mv_ctx.set_l1_raw(mb_x, mb_y, i4, mv_l1, ref_l1, raw_l1);
        }
    }

    // Record slice ownership, update neighbor context, and store deblock info.
    finalize_skip_mb(ctx, mb_x, mb_y, true);
}

/// Decode a B-frame inter macroblock.
///
/// Handles all B-frame partition types: B_Direct_16x16, B_L0/L1/Bi 16x16,
/// B_L0/L1/Bi 16x8/8x16, and B_8x8.
#[allow(clippy::too_many_arguments)]
fn decode_b_inter_mb(
    ctx: &mut FrameDecodeContext,
    mb: &mut Macroblock,
    slice_hdr: &SliceHeader,
    mb_x: u32,
    mb_y: u32,
    qp: u8,
    chroma_qp: [u8; 2],
    ref_pics: &[RefPic],
    ref_pics_l1: &[RefPic],
) {
    if ref_pics.is_empty() && ref_pics_l1.is_empty() {
        fill_mb_gray(ctx, mb_x, mb_y);
        for blk in 0..16 {
            ctx.mv_ctx.set(mb_x, mb_y, blk, [0, 0], 0);
            ctx.mv_ctx.set_l1(mb_x, mb_y, blk, [0, 0], 0);
        }
        add_b_residual(ctx, mb, mb_x, mb_y, qp, chroma_qp);
        return;
    }

    if mb.is_direct {
        // B_Direct_16x16: dispatch based on direct_spatial_mv_pred_flag
        let direct = direct::pred_direct(
            ctx,
            mb_x,
            mb_y,
            slice_hdr.direct_spatial_mv_pred_flag,
            false,
            [true; 4],
        );
        ctx.direct_mb_kind = direct.mb_kind;
        let mb_idx = (mb_y * ctx.mb_width + mb_x) as usize;
        ctx.mb_raw_l0[mb_idx * 4..mb_idx * 4 + 4].copy_from_slice(&direct.raw_l0);
        ctx.mb_raw_l1[mb_idx * 4..mb_idx * 4 + 4].copy_from_slice(&direct.raw_l1);

        // Apply MC per 4x4 block. Adjacent blocks with identical MVs could be
        // coalesced into larger partitions, but for correctness (especially
        // when direct_8x8_inference_flag=0) we apply per-4x4.
        for (i4, &(mv_l0, ref_l0, mv_l1, ref_l1)) in direct.blocks.iter().enumerate() {
            let bx = (i4 % 4) as u32;
            let by = (i4 / 4) as u32;
            let use_l0 = ref_l0 >= 0 && !ref_pics.is_empty();
            let use_l1 = ref_l1 >= 0 && !ref_pics_l1.is_empty();
            let px_x = bx * 4;
            let px_y = by * 4;
            let raw_l0 = direct_raw_idx(&direct, i4, 0);
            let raw_l1 = direct_raw_idx(&direct, i4, 1);

            if use_l0 && use_l1 {
                apply_mc_bi_partition(
                    ctx,
                    ref_pics,
                    ref_pics_l1,
                    mb_x,
                    mb_y,
                    px_x,
                    px_y,
                    4,
                    4,
                    mv_l0,
                    ref_l0,
                    mv_l1,
                    ref_l1,
                    raw_l0.max(0) as u8,
                    raw_l1.max(0) as u8,
                    slice_hdr,
                );
            } else if use_l0 {
                let ref_pic = &ref_pics[(ref_l0 as usize).min(ref_pics.len() - 1)];
                apply_mc_partition(
                    ctx,
                    ref_pic,
                    mb_x,
                    mb_y,
                    px_x,
                    px_y,
                    4,
                    4,
                    mv_l0,
                    raw_l0.max(0) as u8,
                );
                if slice_hdr.use_weight || slice_hdr.use_weight_chroma {
                    apply_weight_list(
                        ctx,
                        slice_hdr,
                        mb_x,
                        mb_y,
                        px_x,
                        px_y,
                        4,
                        4,
                        ref_l0.max(0) as usize,
                        0,
                    );
                }
            } else if use_l1 {
                let ref_pic = &ref_pics_l1[(ref_l1 as usize).min(ref_pics_l1.len() - 1)];
                apply_mc_partition(
                    ctx,
                    ref_pic,
                    mb_x,
                    mb_y,
                    px_x,
                    px_y,
                    4,
                    4,
                    mv_l1,
                    raw_l1.max(0) as u8,
                );
                if slice_hdr.use_weight || slice_hdr.use_weight_chroma {
                    apply_weight_list(
                        ctx,
                        slice_hdr,
                        mb_x,
                        mb_y,
                        px_x,
                        px_y,
                        4,
                        4,
                        ref_l1.max(0) as usize,
                        1,
                    );
                }
            }

            ctx.mv_ctx.set_raw(mb_x, mb_y, i4, mv_l0, ref_l0, raw_l0);
            ctx.mv_ctx.set_l1_raw(mb_x, mb_y, i4, mv_l1, ref_l1, raw_l1);
        }
    } else if mb.mb_type == 22 {
        // B_8x8: per-8x8-partition decode with sub_mb_type
        decode_b_8x8_mb(ctx, mb, slice_hdr, mb_x, mb_y, ref_pics, ref_pics_l1);
    } else {
        // Non-direct B-frame partitions (16x16, 16x8, 8x16)
        let part_size = mb.b_part_size;
        let part_count = mb.partition_count.min(2) as usize;

        for part in 0..part_count {
            let uses_l0 = mb.b_list_flags[part][0];
            let uses_l1 = mb.b_list_flags[part][1];
            let ref_l0 = if uses_l0 {
                mb.ref_idx_l0[part].max(0)
            } else {
                -1
            };
            let ref_l1 = if uses_l1 {
                mb.ref_idx_l1[part].max(0)
            } else {
                -1
            };
            // MV prediction matches against neighbor refs in the MB's own
            // (raw) domain: FFmpeg compares `ref_idx` with the MAP_F2F-mapped
            // `ref_cache`. MC below still uses the frame-domain ref_l0/ref_l1.
            let pred_raw_l0 = if uses_l0 {
                mb.ref_idx_raw_l0[part].max(0)
            } else {
                -1
            };
            let pred_raw_l1 = if uses_l1 {
                mb.ref_idx_raw_l1[part].max(0)
            } else {
                -1
            };

            // Compute partition geometry
            let (blk_x, blk_y, pw, ph) = match part_size {
                0 => (0u32, 0u32, 16usize, 16usize), // 16x16
                1 => (0, part as u32 * 2, 16, 8),    // 16x8
                2 => (part as u32 * 2, 0, 8, 16),    // 8x16
                _ => (0, 0, 16, 16),
            };

            let part_width_4x4 = (pw / 4) as u32;

            // Compute L0 MV
            let mv_l0 = if uses_l0 {
                let n = ctx.mv_ctx.get_neighbors_slice(
                    mb_x,
                    mb_y,
                    blk_x,
                    blk_y,
                    part_width_4x4,
                    Some(&ctx.slice_table),
                    ctx.current_slice,
                );
                let mvp = match part_size {
                    1 => mvpred::predict_mv_16x8(
                        n.mv_a,
                        n.mv_b,
                        n.mv_c,
                        n.ref_a,
                        n.ref_b,
                        n.ref_c,
                        pred_raw_l0,
                        n.a_avail,
                        n.b_avail,
                        n.c_avail,
                        part == 0,
                    ),
                    2 => mvpred::predict_mv_8x16(
                        n.mv_a,
                        n.mv_b,
                        n.mv_c,
                        n.ref_a,
                        n.ref_b,
                        n.ref_c,
                        pred_raw_l0,
                        n.a_avail,
                        n.b_avail,
                        n.c_avail,
                        part == 0,
                    ),
                    _ => mvpred::predict_mv(
                        n.mv_a,
                        n.mv_b,
                        n.mv_c,
                        n.ref_a,
                        n.ref_b,
                        n.ref_c,
                        pred_raw_l0,
                        n.a_avail,
                        n.b_avail,
                        n.c_avail,
                    ),
                };
                trace!(mb_x, mb_y, part, list = 0, ref_idx = pred_raw_l0, mvp = ?mvp, mvd = ?mb.mvd_l0[part], mv_a = ?n.mv_a, ref_a = n.ref_a, a_avail = n.a_avail, mv_b = ?n.mv_b, ref_b = n.ref_b, b_avail = n.b_avail, mv_c = ?n.mv_c, ref_c = n.ref_c, c_avail = n.c_avail, "B part MV");
                [
                    mvp[0].wrapping_add(mb.mvd_l0[part][0]),
                    mvp[1].wrapping_add(mb.mvd_l0[part][1]),
                ]
            } else {
                [0, 0]
            };

            // Store L0 MV context before computing L1 (so L1 neighbors can see it).
            // Keep the raw FFmpeg ref_cache index beside the frame index; MBAFF
            // field MBs number references per field (h264_mvpred.h MAP_F2F).
            let blk_h_4x4 = (ph / 4) as u32;
            let raw_l0 = mb.ref_idx_raw_l0[part];
            for by in blk_y..blk_y + blk_h_4x4 {
                for bx in blk_x..blk_x + part_width_4x4 {
                    ctx.mv_ctx
                        .set_raw(mb_x, mb_y, (bx + by * 4) as usize, mv_l0, ref_l0, raw_l0);
                }
            }

            // Compute L1 MV using L1 neighbor context
            let mv_l1 = if uses_l1 {
                let n = ctx.mv_ctx.get_neighbors_list(
                    mb_x,
                    mb_y,
                    blk_x,
                    blk_y,
                    part_width_4x4,
                    Some(&ctx.slice_table),
                    ctx.current_slice,
                    1,
                );
                let mvp = match part_size {
                    1 => mvpred::predict_mv_16x8(
                        n.mv_a,
                        n.mv_b,
                        n.mv_c,
                        n.ref_a,
                        n.ref_b,
                        n.ref_c,
                        pred_raw_l1,
                        n.a_avail,
                        n.b_avail,
                        n.c_avail,
                        part == 0,
                    ),
                    2 => mvpred::predict_mv_8x16(
                        n.mv_a,
                        n.mv_b,
                        n.mv_c,
                        n.ref_a,
                        n.ref_b,
                        n.ref_c,
                        pred_raw_l1,
                        n.a_avail,
                        n.b_avail,
                        n.c_avail,
                        part == 0,
                    ),
                    _ => mvpred::predict_mv(
                        n.mv_a,
                        n.mv_b,
                        n.mv_c,
                        n.ref_a,
                        n.ref_b,
                        n.ref_c,
                        pred_raw_l1,
                        n.a_avail,
                        n.b_avail,
                        n.c_avail,
                    ),
                };
                trace!(mb_x, mb_y, part, list = 1, ref_idx = pred_raw_l1, mvp = ?mvp, mvd = ?mb.mvd_l1[part], mv_a = ?n.mv_a, ref_a = n.ref_a, a_avail = n.a_avail, mv_b = ?n.mv_b, ref_b = n.ref_b, b_avail = n.b_avail, mv_c = ?n.mv_c, ref_c = n.ref_c, c_avail = n.c_avail, "B part MV");
                [
                    mvp[0].wrapping_add(mb.mvd_l1[part][0]),
                    mvp[1].wrapping_add(mb.mvd_l1[part][1]),
                ]
            } else {
                [0, 0]
            };

            // Store L1 MV context with the raw field index.
            let raw_l1 = mb.ref_idx_raw_l1[part];
            for by in blk_y..blk_y + blk_h_4x4 {
                for bx in blk_x..blk_x + part_width_4x4 {
                    ctx.mv_ctx.set_l1_raw(
                        mb_x,
                        mb_y,
                        (bx + by * 4) as usize,
                        mv_l1,
                        ref_l1,
                        raw_l1,
                    );
                }
            }

            // Apply motion compensation
            let px_x = blk_x * 4;
            let px_y = blk_y * 4;

            if uses_l0 && uses_l1 && !ref_pics.is_empty() && !ref_pics_l1.is_empty() {
                apply_mc_bi_partition(
                    ctx,
                    ref_pics,
                    ref_pics_l1,
                    mb_x,
                    mb_y,
                    px_x,
                    px_y,
                    pw,
                    ph,
                    mv_l0,
                    ref_l0,
                    mv_l1,
                    ref_l1,
                    mb.ref_idx_raw_l0[part].max(0) as u8,
                    mb.ref_idx_raw_l1[part].max(0) as u8,
                    slice_hdr,
                );
            } else if uses_l0 && !ref_pics.is_empty() {
                let ref_pic = &ref_pics[(ref_l0 as usize).min(ref_pics.len() - 1)];
                apply_mc_partition(
                    ctx,
                    ref_pic,
                    mb_x,
                    mb_y,
                    px_x,
                    px_y,
                    pw,
                    ph,
                    mv_l0,
                    mb.ref_idx_raw_l0[part].max(0) as u8,
                );
                if slice_hdr.use_weight || slice_hdr.use_weight_chroma {
                    apply_weight_list(
                        ctx,
                        slice_hdr,
                        mb_x,
                        mb_y,
                        px_x,
                        px_y,
                        pw,
                        ph,
                        ref_l0.max(0) as usize,
                        0,
                    );
                }
            } else if uses_l1 && !ref_pics_l1.is_empty() {
                let ref_pic = &ref_pics_l1[(ref_l1 as usize).min(ref_pics_l1.len() - 1)];
                apply_mc_partition(
                    ctx,
                    ref_pic,
                    mb_x,
                    mb_y,
                    px_x,
                    px_y,
                    pw,
                    ph,
                    mv_l1,
                    mb.ref_idx_raw_l1[part].max(0) as u8,
                );
                if slice_hdr.use_weight || slice_hdr.use_weight_chroma {
                    apply_weight_list(
                        ctx,
                        slice_hdr,
                        mb_x,
                        mb_y,
                        px_x,
                        px_y,
                        pw,
                        ph,
                        ref_l1.max(0) as usize,
                        1,
                    );
                }
            }
        }
    }

    // Add residual
    add_b_residual(ctx, mb, mb_x, mb_y, qp, chroma_qp);
}

/// Decode a B_8x8 macroblock: each 8x8 partition has its own sub_mb_type.
///
/// Sub-partition types: B_Direct_8x8 (0) uses spatial direct prediction;
/// B_L0_8x8 (1), B_L1_8x8 (2), B_Bi_8x8 (3) use explicit MC;
/// Sub-types 4-12 have smaller sub-partitions (8x4, 4x8, 4x4) but are
/// handled as 8x8 with the first sub-partition's MV for simplicity.
///
/// Reference: FFmpeg h264_mb.c hl_decode_mb_predict_luma B_8x8 path
#[allow(clippy::too_many_arguments)]
fn decode_b_8x8_mb(
    ctx: &mut FrameDecodeContext,
    mb: &mut Macroblock,
    slice_hdr: &SliceHeader,
    mb_x: u32,
    mb_y: u32,
    ref_pics: &[RefPic],
    ref_pics_l1: &[RefPic],
) {
    use crate::tables::B_SUB_MB_TYPE_INFO;

    // 8x8 partition layout: [0]=(0,0), [1]=(2,0), [2]=(0,2), [3]=(2,2) in 4x4-block units
    const PART_XY: [(u32, u32); 4] = [(0, 0), (2, 0), (0, 2), (2, 2)];

    // Pre-compute direct prediction for all 4 8x8 blocks (needed if any
    // sub_mb_type is B_Direct_8x8). Neighbor computation is MB-level so the
    // results are valid for all partitions.
    let has_direct = mb.sub_mb_type.contains(&0);
    let sub_direct = [
        mb.sub_mb_type[0] == 0,
        mb.sub_mb_type[1] == 0,
        mb.sub_mb_type[2] == 0,
        mb.sub_mb_type[3] == 0,
    ];
    let direct = if has_direct {
        let d = direct::pred_direct(
            ctx,
            mb_x,
            mb_y,
            slice_hdr.direct_spatial_mv_pred_flag,
            true,
            sub_direct,
        );
        ctx.direct_mb_kind = d.mb_kind;
        let mb_idx = (mb_y * ctx.mb_width + mb_x) as usize;
        ctx.mb_raw_l0[mb_idx * 4..mb_idx * 4 + 4].copy_from_slice(&d.raw_l0);
        ctx.mb_raw_l1[mb_idx * 4..mb_idx * 4 + 4].copy_from_slice(&d.raw_l1);
        Some(d)
    } else {
        None
    };

    for (part, &(blk_x, blk_y)) in PART_XY.iter().enumerate() {
        let sub_type = mb.sub_mb_type[part];

        if sub_type == 0 {
            // B_Direct_8x8: per-4x4 spatial direct result
            let d = direct.as_ref().unwrap();
            for by in blk_y..blk_y + 2 {
                for bx in blk_x..blk_x + 2 {
                    let i4 = (bx + by * 4) as usize;
                    let (mv_l0, ref_l0, mv_l1, ref_l1) = d.blocks[i4];
                    let raw_l0 = direct_raw_idx(d, i4, 0);
                    let raw_l1 = direct_raw_idx(d, i4, 1);
                    let use_l0 = ref_l0 >= 0 && !ref_pics.is_empty();
                    let use_l1 = ref_l1 >= 0 && !ref_pics_l1.is_empty();
                    let px_x = bx * 4;
                    let px_y = by * 4;

                    if use_l0 && use_l1 {
                        apply_mc_bi_partition(
                            ctx,
                            ref_pics,
                            ref_pics_l1,
                            mb_x,
                            mb_y,
                            px_x,
                            px_y,
                            4,
                            4,
                            mv_l0,
                            ref_l0,
                            mv_l1,
                            ref_l1,
                            raw_l0.max(0) as u8,
                            raw_l1.max(0) as u8,
                            slice_hdr,
                        );
                    } else if use_l0 {
                        let ref_pic = &ref_pics[(ref_l0 as usize).min(ref_pics.len() - 1)];
                        apply_mc_partition(
                            ctx,
                            ref_pic,
                            mb_x,
                            mb_y,
                            px_x,
                            px_y,
                            4,
                            4,
                            mv_l0,
                            raw_l0.max(0) as u8,
                        );
                        if slice_hdr.use_weight || slice_hdr.use_weight_chroma {
                            apply_weight_list(
                                ctx,
                                slice_hdr,
                                mb_x,
                                mb_y,
                                px_x,
                                px_y,
                                4,
                                4,
                                ref_l0.max(0) as usize,
                                0,
                            );
                        }
                    } else if use_l1 {
                        let ref_pic = &ref_pics_l1[(ref_l1 as usize).min(ref_pics_l1.len() - 1)];
                        apply_mc_partition(
                            ctx,
                            ref_pic,
                            mb_x,
                            mb_y,
                            px_x,
                            px_y,
                            4,
                            4,
                            mv_l1,
                            raw_l1.max(0) as u8,
                        );
                        if slice_hdr.use_weight || slice_hdr.use_weight_chroma {
                            apply_weight_list(
                                ctx,
                                slice_hdr,
                                mb_x,
                                mb_y,
                                px_x,
                                px_y,
                                4,
                                4,
                                ref_l1.max(0) as usize,
                                1,
                            );
                        }
                    }

                    ctx.mv_ctx.set_raw(mb_x, mb_y, i4, mv_l0, ref_l0, raw_l0);
                    ctx.mv_ctx.set_l1_raw(mb_x, mb_y, i4, mv_l1, ref_l1, raw_l1);
                }
            }
        } else {
            // Non-direct 8x8 sub-partition with per-sub-partition MC.
            // Sub-partition layout: 0→8x8, 1→8x4, 2→4x8, 3→4x4
            // Colocated raw refs: non-direct groups keep their parsed indices.
            let midx = (mb_y * ctx.mb_width + mb_x) as usize;
            ctx.mb_raw_l0[midx * 4 + part] = mb.ref_idx_raw_l0[part];
            ctx.mb_raw_l1[midx * 4 + part] = mb.ref_idx_raw_l1[part];
            let info = &B_SUB_MB_TYPE_INFO[sub_type as usize];
            let sub_count = info.0 as usize;
            let part_size = info.1;
            let uses_l0 = info.2;
            let uses_l1 = info.3;
            let ref_l0 = if uses_l0 {
                mb.ref_idx_l0[part].max(0)
            } else {
                -1
            };
            let ref_l1 = if uses_l1 {
                mb.ref_idx_l1[part].max(0)
            } else {
                -1
            };
            // Prediction matches in the MB's own (raw) ref domain, like
            // FFmpeg's `ref_idx` vs MAP_F2F-mapped `ref_cache`.
            let pred_raw_l0 = if uses_l0 {
                mb.ref_idx_raw_l0[part].max(0)
            } else {
                -1
            };
            let pred_raw_l1 = if uses_l1 {
                mb.ref_idx_raw_l1[part].max(0)
            } else {
                -1
            };

            // Sub-partition geometry: (dx, dy, w, h) in 4x4-block units
            let sub_parts: &[(u32, u32, u32, u32)] = match part_size {
                1 => &[(0, 0, 2, 1), (0, 1, 2, 1)], // 8x4
                2 => &[(0, 0, 1, 2), (1, 0, 1, 2)], // 4x8
                3 => &[(0, 0, 1, 1), (1, 0, 1, 1), (0, 1, 1, 1), (1, 1, 1, 1)], // 4x4
                _ => &[(0, 0, 2, 2)],               // 8x8
            };

            for (j, &(sdx, sdy, sw, sh)) in sub_parts.iter().enumerate().take(sub_count) {
                let sub_blk_x = blk_x + sdx;
                let sub_blk_y = blk_y + sdy;
                let pw = (sw * 4) as usize;
                let ph = (sh * 4) as usize;
                let mvd_idx = part * 4 + j;

                // Compute L0 MV
                let mv_l0 = if uses_l0 {
                    let n = ctx.mv_ctx.get_neighbors_slice(
                        mb_x,
                        mb_y,
                        sub_blk_x,
                        sub_blk_y,
                        sw,
                        Some(&ctx.slice_table),
                        ctx.current_slice,
                    );
                    let mvp = mvpred::predict_mv(
                        n.mv_a,
                        n.mv_b,
                        n.mv_c,
                        n.ref_a,
                        n.ref_b,
                        n.ref_c,
                        pred_raw_l0,
                        n.a_avail,
                        n.b_avail,
                        n.c_avail,
                    );
                    trace!(
                        mb_x,
                        mb_y,
                        part,
                        j,
                        list = 0,
                        sub_blk_x,
                        sub_blk_y,
                        sw,
                        a_mv_x = n.mv_a[0],
                        a_mv_y = n.mv_a[1],
                        a_ref = n.ref_a,
                        a_avail = n.a_avail,
                        b_mv_x = n.mv_b[0],
                        b_mv_y = n.mv_b[1],
                        b_ref = n.ref_b,
                        b_avail = n.b_avail,
                        c_mv_x = n.mv_c[0],
                        c_mv_y = n.mv_c[1],
                        c_ref = n.ref_c,
                        c_avail = n.c_avail,
                        mvp_x = mvp[0],
                        mvp_y = mvp[1],
                        "B_8x8 neighbors"
                    );
                    [
                        mvp[0].wrapping_add(mb.mvd_l0[mvd_idx][0]),
                        mvp[1].wrapping_add(mb.mvd_l0[mvd_idx][1]),
                    ]
                } else {
                    [0, 0]
                };

                // Store L0 context with the raw field index alongside.
                let raw_l0 = mb.ref_idx_raw_l0[part];
                for by in sub_blk_y..sub_blk_y + sh {
                    for bx in sub_blk_x..sub_blk_x + sw {
                        ctx.mv_ctx.set_raw(
                            mb_x,
                            mb_y,
                            (bx + by * 4) as usize,
                            mv_l0,
                            ref_l0,
                            raw_l0,
                        );
                    }
                }

                // Compute L1 MV
                let mv_l1 = if uses_l1 {
                    let n = ctx.mv_ctx.get_neighbors_list(
                        mb_x,
                        mb_y,
                        sub_blk_x,
                        sub_blk_y,
                        sw,
                        Some(&ctx.slice_table),
                        ctx.current_slice,
                        1,
                    );
                    let mvp = mvpred::predict_mv(
                        n.mv_a,
                        n.mv_b,
                        n.mv_c,
                        n.ref_a,
                        n.ref_b,
                        n.ref_c,
                        pred_raw_l1,
                        n.a_avail,
                        n.b_avail,
                        n.c_avail,
                    );
                    trace!(
                        mb_x,
                        mb_y,
                        part,
                        j,
                        list = 1,
                        sub_blk_x,
                        sub_blk_y,
                        sw,
                        a_mv_x = n.mv_a[0],
                        a_mv_y = n.mv_a[1],
                        a_ref = n.ref_a,
                        a_avail = n.a_avail,
                        b_mv_x = n.mv_b[0],
                        b_mv_y = n.mv_b[1],
                        b_ref = n.ref_b,
                        b_avail = n.b_avail,
                        c_mv_x = n.mv_c[0],
                        c_mv_y = n.mv_c[1],
                        c_ref = n.ref_c,
                        c_avail = n.c_avail,
                        mvp_x = mvp[0],
                        mvp_y = mvp[1],
                        "B_8x8 neighbors"
                    );
                    [
                        mvp[0].wrapping_add(mb.mvd_l1[mvd_idx][0]),
                        mvp[1].wrapping_add(mb.mvd_l1[mvd_idx][1]),
                    ]
                } else {
                    [0, 0]
                };

                // Store L1 context with the raw field index alongside.
                let raw_l1 = mb.ref_idx_raw_l1[part];
                for by in sub_blk_y..sub_blk_y + sh {
                    for bx in sub_blk_x..sub_blk_x + sw {
                        ctx.mv_ctx.set_l1_raw(
                            mb_x,
                            mb_y,
                            (bx + by * 4) as usize,
                            mv_l1,
                            ref_l1,
                            raw_l1,
                        );
                    }
                }

                trace!(
                    mb_x,
                    mb_y,
                    part,
                    j,
                    sub_type,
                    sub_blk_x,
                    sub_blk_y,
                    mv_l0_x = mv_l0[0],
                    mv_l0_y = mv_l0[1],
                    ref_l0,
                    mv_l1_x = mv_l1[0],
                    mv_l1_y = mv_l1[1],
                    ref_l1,
                    mvd_l0_x = mb.mvd_l0[mvd_idx][0],
                    mvd_l0_y = mb.mvd_l0[mvd_idx][1],
                    mvd_l1_x = mb.mvd_l1[mvd_idx][0],
                    mvd_l1_y = mb.mvd_l1[mvd_idx][1],
                    "B_8x8 sub-partition MV"
                );

                // Apply MC at sub-partition size
                let px_x = sub_blk_x * 4;
                let px_y = sub_blk_y * 4;
                if uses_l0 && uses_l1 && !ref_pics.is_empty() && !ref_pics_l1.is_empty() {
                    apply_mc_bi_partition(
                        ctx,
                        ref_pics,
                        ref_pics_l1,
                        mb_x,
                        mb_y,
                        px_x,
                        px_y,
                        pw,
                        ph,
                        mv_l0,
                        ref_l0,
                        mv_l1,
                        ref_l1,
                        mb.ref_idx_raw_l0[part].max(0) as u8,
                        mb.ref_idx_raw_l1[part].max(0) as u8,
                        slice_hdr,
                    );
                } else if uses_l0 && !ref_pics.is_empty() {
                    let ref_pic = &ref_pics[(ref_l0 as usize).min(ref_pics.len() - 1)];
                    apply_mc_partition(
                        ctx,
                        ref_pic,
                        mb_x,
                        mb_y,
                        px_x,
                        px_y,
                        pw,
                        ph,
                        mv_l0,
                        mb.ref_idx_raw_l0[part].max(0) as u8,
                    );
                    if slice_hdr.use_weight || slice_hdr.use_weight_chroma {
                        apply_weight_list(
                            ctx,
                            slice_hdr,
                            mb_x,
                            mb_y,
                            px_x,
                            px_y,
                            pw,
                            ph,
                            ref_l0.max(0) as usize,
                            0,
                        );
                    }
                } else if uses_l1 && !ref_pics_l1.is_empty() {
                    let ref_pic = &ref_pics_l1[(ref_l1 as usize).min(ref_pics_l1.len() - 1)];
                    apply_mc_partition(
                        ctx,
                        ref_pic,
                        mb_x,
                        mb_y,
                        px_x,
                        px_y,
                        pw,
                        ph,
                        mv_l1,
                        mb.ref_idx_raw_l1[part].max(0) as u8,
                    );
                    if slice_hdr.use_weight || slice_hdr.use_weight_chroma {
                        apply_weight_list(
                            ctx,
                            slice_hdr,
                            mb_x,
                            mb_y,
                            px_x,
                            px_y,
                            pw,
                            ph,
                            ref_l1.max(0) as usize,
                            1,
                        );
                    }
                }
            }
        }
    }
}

/// Dequantize the Cb/Cr residual of a 4:4:4 macroblock.
///
/// In 4:4:4 the chroma planes are coded with the luma residual syntax and
/// reconstructed like luma with `qscale = chroma_qp[p-1]` and dequant table
/// `[p]` (intra) or `[3+p]` (inter). The high-depth reconstruction in
/// `hires.rs` reuses these dequantized coefficients, so the generic 8-bit
/// pass must fill them even though it writes only the u8 luma plane.
fn dequant_extra_444_planes(ctx: &mut FrameDecodeContext, mb: &mut Macroblock, chroma_qp: [u8; 2]) {
    if ctx.pic.chroma_format_idc != 3 {
        return;
    }
    let cbp_luma = mb.cbp & 0x0F;
    if cbp_luma == 0 {
        return;
    }
    for p in 1..3usize {
        let qp = chroma_qp[p - 1] as usize;
        if mb.transform_size_8x8_flag {
            // cqm = 3 + p for inter Cb/Cr 8x8 (FFmpeg dequant8_coeff[cqm]).
            let table = &ctx.dequant8.coeffs[3 + p][qp];
            for i8x8 in 0..4 {
                if cbp_luma & (1 << i8x8) != 0 {
                    dequant::dequant_8x8(&mut mb.luma_8x8_coeffs[p * 4 + i8x8], table);
                }
            }
        } else {
            let table = &ctx.dequant4.coeffs[3 + p][qp];
            for (block, &(blk_x, blk_y)) in BLOCK_INDEX_TO_XY.iter().enumerate() {
                let group_8x8 = (blk_y / 2) * 2 + (blk_x / 2);
                if cbp_luma & (1 << group_8x8) != 0 {
                    let raster_idx = block_to_raster(block);
                    dequant::dequant_4x4_wide(
                        &mut mb.luma_coeffs32[p * 16 + raster_idx],
                        &mb.luma_coeffs[p * 16 + raster_idx],
                        table,
                    );
                }
            }
        }
    }
}

/// Apply the Cb/Cr residual of a 4:4:4 macroblock to the u8 chroma planes.
///
/// Mirrors the luma residual path for planes 1 and 2: inter dequant table
/// `[3+p]` at `chroma_qp[p-1]`, then the 4x4 or 8x8 IDCT into the
/// full-resolution chroma plane. Coefficients are copied before dequantizing
/// so the arrays the high-depth path reuses stay untouched.
fn add_444_planes_residual(
    ctx: &mut FrameDecodeContext,
    mb: &mut Macroblock,
    mb_x: u32,
    mb_y: u32,
    chroma_qp: [u8; 2],
) {
    if ctx.pic.chroma_format_idc != 3 {
        return;
    }
    let cbp_luma = mb.cbp & 0x0F;
    if cbp_luma == 0 {
        return;
    }
    for p in 1..3usize {
        let qp = chroma_qp[p - 1] as usize;
        if mb.transform_size_8x8_flag {
            for (i8x8, &(bx, by)) in BLOCK_8X8_OFFSET.iter().enumerate() {
                if cbp_luma & (1 << i8x8) == 0 {
                    continue;
                }
                let mut c = mb.luma_8x8_coeffs[p * 4 + i8x8];
                dequant::dequant_8x8(&mut c, &ctx.dequant8.coeffs[3 + p][qp]);
                let (offset, stride) =
                    luma_block_offset(&ctx.pic, mb_x, mb_y, bx / 4, by / 4, ctx.mb_field);
                idct::idct8x8_add(&mut plane8_mut(&mut ctx.pic, p)[offset..], stride, &mut c);
            }
        } else {
            for (block, &(blk_x, blk_y)) in BLOCK_INDEX_TO_XY.iter().enumerate() {
                let group = (blk_y / 2) * 2 + (blk_x / 2);
                if cbp_luma & (1 << group) == 0 {
                    continue;
                }
                let raster = block_to_raster(block);
                let mut c = mb.luma_coeffs[p * 16 + raster];
                dequant::dequant_4x4(&mut c, &ctx.dequant4.coeffs[3 + p][qp]);
                let (offset, stride) =
                    luma_block_offset(&ctx.pic, mb_x, mb_y, blk_x, blk_y, ctx.mb_field);
                idct::idct4x4_add(&mut plane8_mut(&mut ctx.pic, p)[offset..], stride, &mut c);
            }
        }
    }
}

/// Add residual coefficients on top of B-frame MC prediction.
#[allow(clippy::too_many_arguments)]
fn add_b_residual(
    ctx: &mut FrameDecodeContext,
    mb: &mut Macroblock,
    mb_x: u32,
    mb_y: u32,
    qp: u8,
    chroma_qp: [u8; 2],
) {
    let cbp_luma = mb.cbp & 0x0F;
    if cbp_luma != 0 {
        if mb.transform_size_8x8_flag {
            // 8x8 transform inter residual (High profile)
            for (i8x8, &(bx, by)) in BLOCK_8X8_OFFSET.iter().enumerate() {
                if cbp_luma & (1 << i8x8) != 0 {
                    let cqm = 3; // inter
                    let dequant_table = &ctx.dequant8.coeffs[cqm][qp as usize];
                    dequant::dequant_8x8(&mut mb.luma_8x8_coeffs[i8x8], dequant_table);
                    trace!(
                        mb_x,
                        mb_y,
                        block_idx = i8x8,
                        qp,
                        cqm,
                        coeff_sum = mb.luma_8x8_coeffs[i8x8]
                            .iter()
                            .map(|&c| c.unsigned_abs() as u32)
                            .sum::<u32>(),
                        dc = mb.luma_8x8_coeffs[i8x8][0],
                        "DEQUANT"
                    );
                    // bx/by are pixel offsets within MB (0 or 8)
                    let blk_x_4 = bx / 4; // 0 or 2 in 4x4-block units
                    let blk_y_4 = by / 4;
                    let (offset, field_stride) =
                        luma_block_offset(&ctx.pic, mb_x, mb_y, blk_x_4, blk_y_4, ctx.mb_field);
                    idct::idct8x8_add_keep(
                        &mut ctx.pic.y[offset..],
                        field_stride,
                        &mb.luma_8x8_coeffs[i8x8],
                    );
                    {
                        let mut post_sum = 0u32;
                        for dy in 0..8usize {
                            for dx in 0..8usize {
                                post_sum = post_sum.wrapping_add(
                                    ctx.pic.y[offset + dy * field_stride + dx] as u32,
                                );
                            }
                        }
                        trace!(mb_x, mb_y, i8x8, post_sum, "POST_IDCT_8X8");
                    }
                }
            }
        } else {
            let dq_table = &ctx.dequant4.coeffs[3][qp as usize]; // inter Y
            for (block, &(blk_x, blk_y)) in BLOCK_INDEX_TO_XY.iter().enumerate() {
                let group_8x8 = (blk_y / 2) * 2 + (blk_x / 2);
                if cbp_luma & (1 << group_8x8) != 0 {
                    let raster_idx = block_to_raster(block);
                    // Keep full-precision coefficients for the u16 path:
                    // high-depth dequantized values can exceed i16.
                    dequant::dequant_4x4_wide(
                        &mut mb.luma_coeffs32[raster_idx],
                        &mb.luma_coeffs[raster_idx],
                        dq_table,
                    );
                    dequant::dequant_4x4(&mut mb.luma_coeffs[raster_idx], dq_table);
                    trace!(
                        mb_x,
                        mb_y,
                        block_idx = block,
                        qp,
                        coeff_sum = mb.luma_coeffs[raster_idx]
                            .iter()
                            .map(|&c| c.unsigned_abs() as u32)
                            .sum::<u32>(),
                        dc = mb.luma_coeffs[raster_idx][0],
                        "DEQUANT"
                    );
                    let (offset, stride) =
                        luma_block_offset(&ctx.pic, mb_x, mb_y, blk_x, blk_y, ctx.mb_field);
                    idct::idct4x4_add_keep(
                        &mut ctx.pic.y[offset..],
                        stride,
                        &mb.luma_coeffs[raster_idx],
                    );
                }
            }
        }
    }
    dequant_extra_444_planes(ctx, mb, chroma_qp);
    add_444_planes_residual(ctx, mb, mb_x, mb_y, chroma_qp);
    decode_chroma_inter(ctx, mb, mb_x, mb_y, chroma_qp);
}

/// Apply weighted prediction for a P-slice partition (luma + chroma).
#[allow(clippy::too_many_arguments)]
fn apply_weight_p(
    ctx: &mut FrameDecodeContext,
    hdr: &SliceHeader,
    mb_x: u32,
    mb_y: u32,
    px_x: u32,
    px_y: u32,
    pw: usize,
    ph: usize,
    ref_idx: usize,
) {
    apply_weight_list(ctx, hdr, mb_x, mb_y, px_x, px_y, pw, ph, ref_idx, 0);
}

/// Apply uni-directional weighted prediction for a specific list (0=L0, 1=L1).
///
/// Called for P-slice weighted pred (list=0) and B-slice uni-directional
/// weighted pred (B_L0 uses list=0, B_L1 uses list=1).
#[allow(clippy::too_many_arguments)]
fn apply_weight_list(
    ctx: &mut FrameDecodeContext,
    hdr: &SliceHeader,
    mb_x: u32,
    mb_y: u32,
    px_x: u32,
    px_y: u32,
    pw: usize,
    ph: usize,
    ref_idx: usize,
    list: u8,
) {
    let luma_weights = if list == 0 {
        &hdr.luma_weight_l0
    } else {
        &hdr.luma_weight_l1
    };
    let chroma_weights = if list == 0 {
        &hdr.chroma_weight_l0
    } else {
        &hdr.chroma_weight_l1
    };

    // Field-aware destination offsets
    let (luma_mb_off, luma_stride) = luma_mb_offset(&ctx.pic, mb_x, mb_y, ctx.mb_field);
    let luma_off = luma_mb_off + px_y as usize * luma_stride + px_x as usize;

    if ctx.pic.chroma_format_idc == 3 {
        // 4:4:4: Cb/Cr use luma geometry but the chroma weight table.
        // FFmpeg reassigns chroma_weight_op = luma_weight_op in
        // mc_part_weighted when chroma_idc == 3, so the weight width follows
        // the partition width exactly (h264_mb.c:388-393).
        for p in 0..3usize {
            let (w, o, denom) = if p == 0 {
                if !hdr.use_weight {
                    continue;
                }
                let (w, o) = if ref_idx < luma_weights.len() {
                    luma_weights[ref_idx]
                } else {
                    (1i32 << hdr.luma_log2_weight_denom, 0i32)
                };
                (w, o, hdr.luma_log2_weight_denom)
            } else {
                if !hdr.use_weight_chroma {
                    continue;
                }
                let (w, o) = if ref_idx < chroma_weights.len() {
                    chroma_weights[ref_idx][p - 1]
                } else {
                    (1i32 << hdr.chroma_log2_weight_denom, 0i32)
                };
                (w, o, hdr.chroma_log2_weight_denom)
            };
            apply_weight_uni_at(
                plane8_mut(&mut ctx.pic, p),
                luma_off,
                luma_stride,
                pw,
                ph,
                denom,
                w,
                o,
            );
        }
        return;
    }

    // Luma — fall back to default weight (1<<denom, 0) when ref_idx exceeds
    // the parsed weight table.
    if hdr.use_weight {
        let (w, o) = if ref_idx < luma_weights.len() {
            luma_weights[ref_idx]
        } else {
            (1i32 << hdr.luma_log2_weight_denom, 0i32)
        };
        trace!(
            ref_idx,
            list,
            luma_weight = w,
            luma_offset = o,
            denom = hdr.luma_log2_weight_denom,
            "weighted pred luma"
        );
        apply_weight_uni_at(
            &mut ctx.pic.y,
            luma_off,
            luma_stride,
            pw,
            ph,
            hdr.luma_log2_weight_denom,
            w,
            o,
        );
    }

    // Chroma — same default fallback for chroma weights.
    if hdr.use_weight_chroma {
        let (chroma_mb_off, chroma_stride) = chroma_mb_offset(&ctx.pic, mb_x, mb_y, ctx.mb_field);
        let chroma_off = chroma_mb_off + (px_y / 2) as usize * chroma_stride + (px_x / 2) as usize;
        let cw = pw / 2;
        let ch = ph / 2;
        let cw_entry = if ref_idx < chroma_weights.len() {
            chroma_weights[ref_idx]
        } else {
            [
                (1i32 << hdr.chroma_log2_weight_denom, 0i32),
                (1i32 << hdr.chroma_log2_weight_denom, 0i32),
            ]
        };
        // Cb
        apply_weight_uni_at(
            &mut ctx.pic.u,
            chroma_off,
            chroma_stride,
            cw,
            ch,
            hdr.chroma_log2_weight_denom,
            cw_entry[0].0,
            cw_entry[0].1,
        );
        // Cr
        apply_weight_uni_at(
            &mut ctx.pic.v,
            chroma_off,
            chroma_stride,
            cw,
            ch,
            hdr.chroma_log2_weight_denom,
            cw_entry[1].0,
            cw_entry[1].1,
        );
    }
}

/// Apply uni-directional weighted prediction to pixels already written by MC.
///
/// Uses offset-based addressing for MBAFF field-mode compatibility.
/// `base_offset` is the top-left of the block in the buffer, `stride` is field-adjusted.
///
/// For each pixel: `clip((pixel * weight + offset_scaled) >> log2_denom)`
///
/// Reference: FFmpeg h264dsp_template.c:30-61
#[allow(clippy::too_many_arguments)]
fn apply_weight_uni_at(
    buf: &mut [u8],
    base_offset: usize,
    stride: usize,
    w: usize,
    h: usize,
    log2_denom: u32,
    weight: i32,
    offset: i32,
) {
    let offset_scaled = if log2_denom > 0 {
        (offset << log2_denom) + (1 << (log2_denom - 1))
    } else {
        offset
    };
    for row in 0..h {
        let base = base_offset + row * stride;
        for col in 0..w {
            let idx = base + col;
            if idx < buf.len() {
                let val = (buf[idx] as i32 * weight + offset_scaled) >> log2_denom;
                buf[idx] = val.clamp(0, 255) as u8;
            }
        }
    }
}

/// Apply bidirectional motion compensation: MC from both L0 and L1, then average.
///
/// Bi-directional MC with optional weighted prediction.
///
/// Unweighted (weighted_bipred_idc == 0):
///   result[i] = (L0[i] + L1[i] + 1) >> 1
///
/// Explicit weighted (weighted_bipred_idc == 1):
///   result[i] = clip((L0[i]*w0 + L1[i]*w1 + offset) >> (denom+1))
///
/// Reference: FFmpeg h264dsp_template.c:63-92, h264_mb.c:406-456
#[allow(clippy::too_many_arguments)]
fn apply_mc_bi_partition(
    ctx: &mut FrameDecodeContext,
    ref_pics: &[RefPic],
    ref_pics_l1: &[RefPic],
    mb_x: u32,
    mb_y: u32,
    px_offset_x: u32,
    px_offset_y: u32,
    block_w: usize,
    block_h: usize,
    mv_l0: [i16; 2],
    ref_idx_l0: i8,
    mv_l1: [i16; 2],
    ref_idx_l1: i8,
    raw_l0: u8,
    raw_l1: u8,
    slice_hdr: &SliceHeader,
) {
    let ref_l0 = &ref_pics[(ref_idx_l0.max(0) as usize).min(ref_pics.len() - 1)];
    let ref_l1 = &ref_pics_l1[(ref_idx_l1.max(0) as usize).min(ref_pics_l1.len() - 1)];

    // Await L1 reference progress (L0 is awaited inside apply_mc_partition).
    // A field reference is addressed in field rows: doubled stride, bottom
    // field one linesize in, and the MB row halved (FFmpeg pic_as_field()).
    let field_view_l1 = ctx.mb_field && (ref_l1.is_field() || ctx.is_mbaff);
    // Parity (1 top, 2 bottom, 3 frame) of the reference field addressed by L1.
    let view_parity_l1 = field_view_parity(ctx, ref_l1, mb_y, raw_l1);
    let ref_mb_y_l1 = if field_view_l1 { mb_y / 2 } else { mb_y };
    let dst_y_l1 = (ref_mb_y_l1 * 16 + px_offset_y) as i32;
    let mvy_l1 = mv_l1[1] as i32;
    let ref_y_bottom_l1 = dst_y_l1 + (mvy_l1 >> 2) + block_h as i32 + 3;
    let needed_row_l1 = (ref_y_bottom_l1.max(0) as u32 / 16).min(ref_l1.mb_height() - 1);
    let self_field_ref_l1 = Arc::ptr_eq(&ref_l1.pic, ctx.pic.shared()) && ref_l1.is_field();
    if !self_field_ref_l1 {
        ref_l1.wait_for_mb_row(needed_row_l1 as i32);
    }

    // SAFETY: wait_for_row guarantees the needed rows are published.
    let rp_l1 = unsafe { ref_l1.data() };
    let field_luma_offset_l1 = if field_view_l1 && view_parity_l1 == 2 {
        rp_l1.y_stride
    } else {
        0
    };
    let ref_luma_stride_l1 = if field_view_l1 {
        rp_l1.y_stride * 2
    } else {
        rp_l1.y_stride
    };
    let ref_luma_height_l1 = if field_view_l1 {
        rp_l1.height / 2
    } else {
        rp_l1.height
    };

    // MC L0 into destination
    apply_mc_partition(
        ctx,
        ref_l0,
        mb_x,
        mb_y,
        px_offset_x,
        px_offset_y,
        block_w,
        block_h,
        mv_l0,
        raw_l0,
    );

    // MC L1 into temp buffers, then average with destination.
    // Reference coordinates are field-relative for field MBs; destination
    // offsets stay field-aware.
    let dst_x = (mb_x * 16 + px_offset_x) as i32;
    let mb_field = ctx.mb_field;

    // L1 prediction + combine, per luma-style plane: 3 planes in 4:4:4,
    // luma only otherwise (FFmpeg mc_part_weighted with chroma_idc == 3
    // reuses the luma geometry for Cb/Cr with the chroma weight tables).
    let mvx1 = mv_l1[0] as i32;
    let mvy1 = mv_l1[1] as i32;
    let l1_ref_x = dst_x + (mvx1 >> 2);
    let l1_ref_y = dst_y_l1 + (mvy1 >> 2);
    let l1_dx = (mvx1 & 3) as u8;
    let l1_dy = (mvy1 & 3) as u8;

    // Average or weighted-average (field-aware destination stride)
    let (luma_mb_off, luma_dst_stride) = luma_mb_offset(&ctx.pic, mb_x, mb_y, mb_field);
    let luma_offset = luma_mb_off + px_offset_y as usize * luma_dst_stride + px_offset_x as usize;
    let l0_idx = ref_idx_l0.max(0) as usize;
    let l1_idx = ref_idx_l1.max(0) as usize;
    // Implicit weights live in FFmpeg's field-view domain: field-coded MBAFF
    // MBs remap refs as `(16 + ref) ^ (mb_y & 1)` and select the per-field
    // table with `mb_y & 1` (h264_mb_template.c:83-90, h264_mb.c:425).
    let implicit_field = if ctx.mb_field && ctx.is_mbaff {
        (mb_y as usize) & 1
    } else {
        0
    };
    let implicit_w0 = if slice_hdr.weighted_bipred_idc == 2 {
        let iw0 = implicit_weight_ref_index(ctx, raw_l0, mb_y);
        let iw1 = implicit_weight_ref_index(ctx, raw_l1, mb_y);
        ctx.implicit_weight
            .get(iw0)
            .and_then(|row| row.get(iw1))
            .map(|w| w[implicit_field])
    } else {
        None
    };

    let plane_count = if ctx.pic.chroma_format_idc == 3 { 3 } else { 1 };
    for p in 0..plane_count {
        let tmp_y = &mut ctx.bi_scratch_y[..block_w * block_h];
        tmp_y.fill(0);
        mc::mc_luma(
            tmp_y,
            block_w,
            &plane8(rp_l1, p)[field_luma_offset_l1..],
            ref_luma_stride_l1,
            l1_ref_x,
            l1_ref_y,
            l1_dx,
            l1_dy,
            block_w,
            block_h,
            rp_l1.width,
            ref_luma_height_l1,
            &mut ctx.mc_scratch,
        );

        let dst = plane8_mut(&mut ctx.pic, p);
        if let Some(w0) = implicit_w0 {
            let w1 = 64 - w0;
            biweight_pixels(
                &mut dst[luma_offset..],
                luma_dst_stride,
                tmp_y,
                block_w,
                block_w,
                block_h,
                5,
                w0,
                w1,
                0,
            );
        } else if if p == 0 {
            slice_hdr.use_weight
                && l0_idx < slice_hdr.luma_weight_l0.len()
                && l1_idx < slice_hdr.luma_weight_l1.len()
        } else {
            slice_hdr.use_weight_chroma
                && l0_idx < slice_hdr.chroma_weight_l0.len()
                && l1_idx < slice_hdr.chroma_weight_l1.len()
        } {
            let (w0, o0, w1, o1, denom) = if p == 0 {
                let (w0, o0) = slice_hdr.luma_weight_l0[l0_idx];
                let (w1, o1) = slice_hdr.luma_weight_l1[l1_idx];
                (w0, o0, w1, o1, slice_hdr.luma_log2_weight_denom)
            } else {
                let (w0, o0) = slice_hdr.chroma_weight_l0[l0_idx][p - 1];
                let (w1, o1) = slice_hdr.chroma_weight_l1[l1_idx][p - 1];
                (w0, o0, w1, o1, slice_hdr.chroma_log2_weight_denom)
            };
            biweight_pixels(
                &mut dst[luma_offset..],
                luma_dst_stride,
                tmp_y,
                block_w,
                block_w,
                block_h,
                denom,
                w0,
                w1,
                o0 + o1,
            );
        } else {
            mc::avg_pixels_inplace(
                &mut dst[luma_offset..],
                luma_dst_stride,
                tmp_y,
                block_w,
                block_w,
                block_h,
            );
        }
    }

    if ctx.pic.chroma_format_idc == 3 {
        return;
    }

    // Chroma L1
    let chroma422 = ctx.pic.chroma_format_idc == 2;
    let chroma_w = block_w / 2;
    let chroma_h = if chroma422 { block_h } else { block_h / 2 };
    if chroma_w == 0 || chroma_h == 0 {
        return;
    }

    // Frame/field-mode coordinates for reference lookup
    let chroma_dst_x = (mb_x * 8 + px_offset_x / 2) as i32;
    let chroma_dst_y = if chroma422 {
        (ref_mb_y_l1 * 16 + px_offset_y) as i32
    } else {
        (ref_mb_y_l1 * 8 + px_offset_y / 2) as i32
    };
    // See apply_mc: 4:2:2 chroma uses quarter-pel vertical precision, and
    // 4:2:0 field MBs offset the chroma MV by the field-parity mismatch.
    let mut cmvy1 = mvy1;
    if !chroma422 && ctx.mb_field && ctx.pic.chroma_format_idc == 1 {
        cmvy1 += 2 * ((mb_y & 1) as i32 - (view_parity_l1 as i32 - 1));
    }
    let chroma_ref_x = chroma_dst_x + (mvx1 >> 3);
    let chroma_ref_y = if chroma422 {
        chroma_dst_y + (cmvy1 >> 2)
    } else {
        chroma_dst_y + (cmvy1 >> 3)
    };
    let chroma_dx = (mvx1 & 7) as u8;
    let chroma_dy = if chroma422 {
        ((cmvy1 << 1) & 7) as u8
    } else {
        (cmvy1 & 7) as u8
    };

    // Field-aware destination offset
    let (chroma_mb_off, chroma_dst_stride) = chroma_mb_offset(&ctx.pic, mb_x, mb_y, mb_field);
    let chroma_y_off = if chroma422 {
        px_offset_y
    } else {
        px_offset_y / 2
    };
    let chroma_off =
        chroma_mb_off + chroma_y_off as usize * chroma_dst_stride + (px_offset_x / 2) as usize;

    let chroma_pic_w = rp_l1.width / 2;
    let field_chroma_offset_l1 = if field_view_l1 && view_parity_l1 == 2 {
        rp_l1.uv_stride
    } else {
        0
    };
    let ref_chroma_stride_l1 = if field_view_l1 {
        rp_l1.uv_stride * 2
    } else {
        rp_l1.uv_stride
    };
    let chroma_pic_h = if field_view_l1 && !chroma422 {
        rp_l1.height / 4
    } else if chroma422 && !field_view_l1 {
        rp_l1.height
    } else {
        rp_l1.height / 2
    };

    // Check if weighted bi-prediction is needed (requires temp buffers)
    let use_implicit_weight = implicit_w0.is_some();
    let use_explicit_weight = slice_hdr.use_weight_chroma
        && l0_idx < slice_hdr.chroma_weight_l0.len()
        && l1_idx < slice_hdr.chroma_weight_l1.len();

    if use_implicit_weight || use_explicit_weight {
        // Weighted path: L1 MC into scratch buffers, then biweight with dst
        let chroma_pix = chroma_w * chroma_h;
        let tmp_u = &mut ctx.bi_scratch_u[..chroma_pix];
        tmp_u.fill(0);
        mc::mc_chroma(
            tmp_u,
            chroma_w,
            &rp_l1.u[field_chroma_offset_l1..],
            ref_chroma_stride_l1,
            chroma_ref_x,
            chroma_ref_y,
            chroma_dx,
            chroma_dy,
            chroma_w,
            chroma_h,
            chroma_pic_w,
            chroma_pic_h,
        );
        let tmp_v = &mut ctx.bi_scratch_v[..chroma_pix];
        tmp_v.fill(0);
        mc::mc_chroma(
            tmp_v,
            chroma_w,
            &rp_l1.v[field_chroma_offset_l1..],
            ref_chroma_stride_l1,
            chroma_ref_x,
            chroma_ref_y,
            chroma_dx,
            chroma_dy,
            chroma_w,
            chroma_h,
            chroma_pic_w,
            chroma_pic_h,
        );

        if let Some(w0) = implicit_w0 {
            let w1 = 64 - w0;
            biweight_pixels(
                &mut ctx.pic.u[chroma_off..],
                chroma_dst_stride,
                tmp_u,
                chroma_w,
                chroma_w,
                chroma_h,
                5,
                w0,
                w1,
                0,
            );
            biweight_pixels(
                &mut ctx.pic.v[chroma_off..],
                chroma_dst_stride,
                tmp_v,
                chroma_w,
                chroma_w,
                chroma_h,
                5,
                w0,
                w1,
                0,
            );
        } else {
            let cw0 = slice_hdr.chroma_weight_l0[l0_idx];
            let cw1 = slice_hdr.chroma_weight_l1[l1_idx];
            let denom = slice_hdr.chroma_log2_weight_denom;
            biweight_pixels(
                &mut ctx.pic.u[chroma_off..],
                chroma_dst_stride,
                tmp_u,
                chroma_w,
                chroma_w,
                chroma_h,
                denom,
                cw0[0].0,
                cw1[0].0,
                cw0[0].1 + cw1[0].1,
            );
            biweight_pixels(
                &mut ctx.pic.v[chroma_off..],
                chroma_dst_stride,
                tmp_v,
                chroma_w,
                chroma_w,
                chroma_h,
                denom,
                cw0[1].0,
                cw1[1].0,
                cw0[1].1 + cw1[1].1,
            );
        }
    } else {
        // Unweighted: L1 MC + avg directly into dst (avoids temp buffers)
        mc::mc_chroma_avg(
            &mut ctx.pic.u[chroma_off..],
            chroma_dst_stride,
            &rp_l1.u[field_chroma_offset_l1..],
            ref_chroma_stride_l1,
            chroma_ref_x,
            chroma_ref_y,
            chroma_dx,
            chroma_dy,
            chroma_w,
            chroma_h,
            chroma_pic_w,
            chroma_pic_h,
        );
        mc::mc_chroma_avg(
            &mut ctx.pic.v[chroma_off..],
            chroma_dst_stride,
            &rp_l1.v[field_chroma_offset_l1..],
            ref_chroma_stride_l1,
            chroma_ref_x,
            chroma_ref_y,
            chroma_dx,
            chroma_dy,
            chroma_w,
            chroma_h,
            chroma_pic_w,
            chroma_pic_h,
        );
    }
}

/// Apply weighted bi-prediction to pixels.
///
/// FFmpeg formula: clip((dst * w0 + src * w1 + offset) >> (denom + 1))
/// where offset = ((o0 + o1 + 1) | 1) << denom
///
/// Reference: FFmpeg h264dsp_template.c:63-92
#[allow(clippy::too_many_arguments)]
fn biweight_pixels(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    log2_denom: u32,
    weight0: i32,
    weight1: i32,
    offset_sum: i32,
) {
    let offset = ((offset_sum + 1) | 1) << log2_denom;
    let shift = log2_denom + 1;
    for row in 0..h {
        let d_off = row * dst_stride;
        let s_off = row * src_stride;
        for col in 0..w {
            let val =
                (dst[d_off + col] as i32 * weight0 + src[s_off + col] as i32 * weight1 + offset)
                    >> shift;
            dst[d_off + col] = val.clamp(0, 255) as u8;
        }
    }
}

/// Fill a macroblock with gray (128) for all planes.
///
/// Used when no reference frame is available for inter prediction.
fn fill_mb_gray(ctx: &mut FrameDecodeContext, mb_x: u32, mb_y: u32) {
    // Luma
    let (luma_base, luma_stride) = luma_mb_offset(&ctx.pic, mb_x, mb_y, ctx.mb_field);
    for y in 0..16 {
        let offset = luma_base + y * luma_stride;
        ctx.pic.y[offset..offset + 16].fill(128);
    }
    if ctx.pic.chroma_format_idc == 3 {
        // 4:4:4 chroma has luma geometry.
        for p in 1..3usize {
            let plane = plane8_mut(&mut ctx.pic, p);
            for y in 0..16 {
                let offset = luma_base + y * luma_stride;
                plane[offset..offset + 16].fill(128);
            }
        }
        return;
    }
    // Chroma
    let (chroma_base, chroma_stride) = chroma_mb_offset(&ctx.pic, mb_x, mb_y, ctx.mb_field);
    for y in 0..8 {
        let uv_offset = chroma_base + y * chroma_stride;
        ctx.pic.u[uv_offset..uv_offset + 8].fill(128);
        ctx.pic.v[uv_offset..uv_offset + 8].fill(128);
    }
}

/// Decode chroma for an inter macroblock.
///
/// For inter MBs, the chroma prediction comes from motion compensation (already
/// applied). We only need to add the residual (chroma DC + AC coefficients).
#[allow(clippy::too_many_arguments)]
fn decode_chroma_inter(
    ctx: &mut FrameDecodeContext,
    mb: &mut Macroblock,
    mb_x: u32,
    mb_y: u32,
    chroma_qp: [u8; 2],
) {
    let cbp_chroma = (mb.cbp >> 4) & 3;
    if ctx.pic.chroma_format_idc == 3 {
        // 4:4:4 chroma is reconstructed through the luma-style plane path.
        return;
    }
    let chroma422 = ctx.pic.chroma_format_idc == 2;
    let max_qp = 51 + ctx.pic.qp_bd_offset();
    let c_qps = chroma_qp.map(|qp| {
        if chroma422 {
            (qp as i32 + 3).min(max_qp) as u8
        } else {
            qp
        }
    });

    if cbp_chroma > 0 {
        for (plane_idx, &c_qp) in c_qps.iter().enumerate() {
            // Chroma DC: inverse Hadamard + dequant (i32 output to avoid i16 overflow)
            // FFmpeg uses list 4+plane for inter (4=Cb, 5=Cr)
            let dc_cqm = 4 + plane_idx;
            let qmul = dequant::dc_dequant_scale(&ctx.dequant4, dc_cqm, c_qp);
            let mut chroma_dc_out = [0i32; 8];
            let num_blocks = if chroma422 { 8 } else { 4 };
            if chroma422 {
                idct::chroma422_dc_dequant_idct(&mut chroma_dc_out, &mb.chroma_dc[plane_idx], qmul);
            } else {
                let dc_in: [i16; 4] = mb.chroma_dc[plane_idx][..4].try_into().unwrap();
                let mut dc420 = [0i32; 4];
                idct::chroma_dc_dequant_idct(&mut dc420, &dc_in, qmul);
                chroma_dc_out[..4].copy_from_slice(&dc420);
            }

            {
                let plane_name = if plane_idx == 0 { "U" } else { "V" };
                trace!(mb_x, mb_y, plane = plane_name,
                    dc_in = ?mb.chroma_dc[plane_idx], dc_out = ?chroma_dc_out,
                    qmul, c_qp, "inter chroma DC");
            }

            for (blk_idx, &dc_val) in chroma_dc_out.iter().enumerate().take(num_blocks) {
                let blk_x = (blk_idx & 1) as u32;
                let blk_y = (blk_idx >> 1) as u32;

                let (c_offset, c_stride) =
                    chroma_block_offset(&ctx.pic, mb_x, mb_y, blk_x, blk_y, ctx.mb_field);
                let plane_data = if plane_idx == 0 {
                    &mut ctx.pic.u
                } else {
                    &mut ctx.pic.v
                };

                if cbp_chroma >= 2 {
                    // AC present: combine DC into coeffs[0] for single IDCT pass
                    let ac_cqm = 4 + plane_idx; // inter: 4=Cb, 5=Cr
                    mb.chroma_ac[plane_idx][blk_idx][0] = dc_val as i16;
                    // FFmpeg: chroma AC dequant uses `chroma_qp` (no +3);
                    // only the DC Hadamard uses `chroma_qp + 3` for 4:2:2.
                    dequant::dequant_4x4(
                        &mut mb.chroma_ac[plane_idx][blk_idx],
                        &ctx.dequant4.coeffs[ac_cqm][chroma_qp[plane_idx] as usize],
                    );
                    mb.chroma_ac[plane_idx][blk_idx][0] = dc_val as i16;
                    idct::idct4x4_add_keep(
                        &mut plane_data[c_offset..],
                        c_stride,
                        &mb.chroma_ac[plane_idx][blk_idx],
                    );
                } else {
                    // DC-only
                    let dc_add = (dc_val + 32) >> 6;
                    {
                        let plane_name = if plane_idx == 0 { "U" } else { "V" };
                        // Stack array avoids a per-macroblock heap allocation while
                        // keeping the trace output identical to the Vec<u8> form.
                        let mc_row0: [u8; 4] = core::array::from_fn(|i| plane_data[c_offset + i]);
                        trace!(mb_x, mb_y, plane = plane_name, blk_x, blk_y,
                            dc_val, dc_add, mc_pred_row0 = ?mc_row0, "inter chroma DC-add");
                    }
                    for j in 0..4 {
                        for i in 0..4 {
                            let idx = c_offset + j * c_stride + i;
                            plane_data[idx] = (plane_data[idx] as i32 + dc_add).clamp(0, 255) as u8;
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// I_8x8 decode (High profile)
// ---------------------------------------------------------------------------

/// Maps 8x8 block index (0..3) to top-left pixel offset within the macroblock.
pub(crate) const BLOCK_8X8_OFFSET: [(u32, u32); 4] = [(0, 0), (8, 0), (0, 8), (8, 8)];

/// Decode an intra 8x8 macroblock (High profile, transform_size_8x8_flag=1).
#[allow(clippy::too_many_arguments)]
fn decode_intra8x8(
    ctx: &mut FrameDecodeContext,
    mb: &mut Macroblock,
    mb_x: u32,
    mb_y: u32,
    qp: u8,
    chroma_qp: [u8; 2],
    has_top: bool,
    left_mask: u16,
) {
    let has_left = left_mask & 0x8080 == 0x8080;
    decode_intra8x8_plane(ctx, mb, mb_x, mb_y, qp, 0, has_top, has_left);
    if ctx.pic.chroma_format_idc == 3 {
        // 4:4:4: Cb/Cr share the luma geometry and prediction modes; each
        // plane is reconstructed like luma with its own QP and dequant table
        // (FFmpeg hl_decode_mb_444 loops p over all three planes).
        for p in 1..3 {
            decode_intra8x8_plane(ctx, mb, mb_x, mb_y, chroma_qp[p - 1], p, has_top, has_left);
        }
    } else {
        decode_chroma(ctx, mb, mb_x, mb_y, chroma_qp, has_top, left_mask);
    }
}

#[allow(clippy::too_many_arguments)] // H.264 decode requires all these parameters
fn decode_intra8x8_plane(
    ctx: &mut FrameDecodeContext,
    mb: &mut Macroblock,
    mb_x: u32,
    mb_y: u32,
    qp: u8,
    p: usize,
    has_top: bool,
    has_left: bool,
) {
    let cbp_luma = mb.cbp & 0x0F;

    for i8x8 in 0..4usize {
        let (bx, by) = BLOCK_8X8_OFFSET[i8x8];
        // Compute field-aware offset and stride for this 8x8 block.
        // bx/by are pixel offsets (0 or 8) → convert to 4x4-block units.
        let blk_x_4 = bx / 4; // 0 or 2
        let blk_y_4 = by / 4;
        let (offset, stride) =
            luma_block_offset(&ctx.pic, mb_x, mb_y, blk_x_4, blk_y_4, ctx.mb_field);

        // Neighbor availability for this 8x8 block
        let block_has_top = by > 0 || has_top;
        let block_has_left = bx > 0 || has_left;
        // Top-left sample availability follows FFmpeg's `topleft_samples_available`:
        // it is the bottom-right pixel of the above-left MB, so it can be
        // available even when the MB directly above is not (e.g. a slice
        // boundary above this MB). For blocks inside the MB it is always
        // available; for the top-right block it lives in the MB above; for the
        // top-left block it belongs to the above-left MB.
        // In field mode (MBAFF field MBs and pure PAFF field pictures) the
        // row above in field coordinates is two MB rows up in the frame, not
        // one (FFmpeg h264_mvpred.h: `top_xy = mb_xy - (mb_stride <<
        // MB_FIELD)`). A bottom-field MB in the first pair row therefore has
        // no above-left sample at all. Using mb_y-1 here made
        // `has_top_left` true with a fallback top_left of 128, which
        // corrupted the filtered left sample for the top-left 8x8 block and
        // shifted its prediction by +1 per row.
        let (above_left_row, has_above_left_row) = if ctx.mb_field {
            (mb_y.saturating_sub(2), mb_y >= 2)
        } else {
            (mb_y.saturating_sub(1), mb_y > 0)
        };
        let above_left_idx = if mb_x > 0 {
            (above_left_row * ctx.mb_width + mb_x - 1) as usize
        } else {
            usize::MAX
        };
        let has_above_left = has_above_left_row
            && mb_x > 0
            && above_left_idx < ctx.slice_table.len()
            && ctx.slice_table[above_left_idx] == ctx.current_slice
            && (!ctx.constrained_intra_pred || ctx.mb_info[above_left_idx].is_intra);
        let block_has_top_left = if by > 0 {
            bx > 0 || has_left
        } else if bx > 0 {
            has_top
        } else {
            has_above_left
        };
        let block_has_top_right = if by > 0 {
            // Within the MB: top-right 8x8 block is available if bx==0
            bx == 0
        } else if has_top {
            // First row: depends on neighbor MB availability
            if bx == 0 {
                true // top[8..15] from this MB or right part of top MB
            } else {
                // Top-right of the right 8x8 block = top-right MB.
                // Must check slice_table to ensure the above-right MB has
                // been decoded. In field mode (MBAFF field MBs and pure PAFF
                // field pictures), the above row is from the previous pair
                // row (mb_y-2), not mb_y-1.
                let tr_y_opt = if ctx.mb_field {
                    if mb_y >= 2 { Some(mb_y - 2) } else { None }
                } else if mb_y > 0 {
                    Some(mb_y - 1)
                } else {
                    None
                };
                if mb_x + 1 < ctx.mb_width
                    && let Some(tr_y) = tr_y_opt
                {
                    let tr_idx = (tr_y * ctx.mb_width + mb_x + 1) as usize;
                    let decoded = ctx.slice_table[tr_idx] == ctx.current_slice;
                    if decoded && ctx.constrained_intra_pred {
                        ctx.mb_info[tr_idx].is_intra
                    } else {
                        decoded
                    }
                } else {
                    false
                }
            }
        } else {
            false
        };

        // Gather reference samples using offset/stride (field-mode aware)
        // Top: 16 samples (8 top + 8 top-right, replicated if unavailable)
        let mut top = [128u8; 16];
        if block_has_top && offset >= stride {
            let row_above = offset - stride;
            let src = plane8(&ctx.pic, p);
            top[..8].copy_from_slice(&src[row_above..row_above + 8]);
            if block_has_top_right {
                top[8..16].copy_from_slice(&src[row_above + 8..row_above + 16]);
            } else {
                let v = top[7];
                top[8..16].fill(v);
            }
        }

        // Left: 8 samples
        let mut left = [128u8; 8];
        if block_has_left {
            let src = plane8(&ctx.pic, p);
            for (i, lv) in left.iter_mut().enumerate() {
                *lv = src[offset + i * stride - 1];
            }
        }

        // Top-left: 1 sample
        let top_left = if block_has_top_left && offset >= stride {
            plane8(&ctx.pic, p)[offset - stride - 1]
        } else {
            128
        };

        // Get prediction mode — stored per 8x8 block (first 4x4 sub-block within each)
        let raster_for_mode = SCAN_TO_RASTER[i8x8 * 4];
        let mode = mb.intra4x4_pred_mode[raster_for_mode];

        // Apply 8x8 intra prediction (filtering is done inside predict_8x8l)
        intra_pred::predict_8x8l(
            &mut plane8_mut(&mut ctx.pic, p)[offset..],
            stride,
            mode,
            &top,
            &left,
            top_left,
            block_has_top,
            block_has_left,
            block_has_top_left,
            block_has_top_right,
        );
        // Prediction checksum (before residual addition)
        {
            let plane = plane8(&ctx.pic, p);
            let mut pred_sum = 0u32;
            for dy in 0..8usize {
                for dx in 0..8usize {
                    pred_sum = pred_sum.wrapping_add(plane[offset + dy * stride + dx] as u32);
                }
            }
            trace!(mb_x, mb_y, plane = p, i8x8, mode, pred_sum, "INTRA8x8_PRED");
        }

        // Dequant and IDCT residual if CBP indicates this 8x8 block is coded
        if cbp_luma & (1 << i8x8) != 0 {
            // CQM index: p for intra (FFmpeg dequant8_coeff[cqm], cqm = p in 444)
            let cqm = p; // intra
            let dequant_table = &ctx.dequant8.coeffs[cqm][qp as usize];
            dequant::dequant_8x8(&mut mb.luma_8x8_coeffs[p * 4 + i8x8], dequant_table);
            trace!(
                mb_x,
                mb_y,
                plane = p,
                block_idx = i8x8,
                qp,
                cqm,
                coeff_sum = mb.luma_8x8_coeffs[p * 4 + i8x8]
                    .iter()
                    .map(|&c| c.unsigned_abs() as u32)
                    .sum::<u32>(),
                dc = mb.luma_8x8_coeffs[p * 4 + i8x8][0],
                "DEQUANT"
            );
            idct::idct8x8_add(
                &mut plane8_mut(&mut ctx.pic, p)[offset..],
                stride,
                &mut mb.luma_8x8_coeffs[p * 4 + i8x8],
            );
            // Post-IDCT pixel checksum for this 8x8 block
            {
                let plane = plane8(&ctx.pic, p);
                let mut post_sum = 0u32;
                for dy in 0..8usize {
                    for dx in 0..8usize {
                        post_sum = post_sum.wrapping_add(plane[offset + dy * stride + dx] as u32);
                    }
                }
                trace!(mb_x, mb_y, plane = p, i8x8, post_sum, "POST_IDCT_8X8");
            }
        }
    }
}

// Scan-to-raster mapping constant (re-exported from cavlc.rs for local use)
const SCAN_TO_RASTER: [usize; 16] = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];

// ---------------------------------------------------------------------------
// I_4x4 decode
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)] // H.264 decode requires all these parameters
fn decode_intra4x4(
    ctx: &mut FrameDecodeContext,
    mb: &mut Macroblock,
    mb_x: u32,
    mb_y: u32,
    qp: u8,
    chroma_qp: [u8; 2],
    has_top: bool,
    left_mask: u16,
    topright_mask: u16,
) {
    decode_intra4x4_plane(
        ctx,
        mb,
        mb_x,
        mb_y,
        qp,
        0,
        has_top,
        left_mask,
        topright_mask,
    );
    if ctx.pic.chroma_format_idc == 3 {
        // 4:4:4: Cb/Cr share the luma geometry and prediction modes; each
        // plane is reconstructed like luma with its own QP and dequant table
        // (FFmpeg hl_decode_mb_444 loops p over all three planes).
        for p in 1..3 {
            decode_intra4x4_plane(
                ctx,
                mb,
                mb_x,
                mb_y,
                chroma_qp[p - 1],
                p,
                has_top,
                left_mask,
                topright_mask,
            );
        }
    } else {
        decode_chroma(ctx, mb, mb_x, mb_y, chroma_qp, has_top, left_mask);
    }
}

#[allow(clippy::too_many_arguments)] // H.264 decode requires all these parameters
fn decode_intra4x4_plane(
    ctx: &mut FrameDecodeContext,
    mb: &mut Macroblock,
    mb_x: u32,
    mb_y: u32,
    qp: u8,
    p: usize,
    has_top: bool,
    left_mask: u16,
    topright_mask: u16,
) {
    let cbp_luma = mb.cbp & 0x0F;
    // FFmpeg check_intra4x4_pred_mode tests one mask bit per 4x4 block row
    // (h264_parse.c:159-179): rows 0-1 come from the left pair's top MB,
    // rows 2-3 from its bottom MB.
    let left_rows: [bool; 4] = [0x8000u16, 0x2000, 0x80, 0x20].map(|m| left_mask & m != 0);

    // Top-left sample availability follows FFmpeg's topleft_samples_available:
    // the sample is the bottom-right pixel of the above-left MB, so it can be
    // available even when the MB directly above is not (e.g. a slice boundary
    // above this MB). Only the above-left MB matters for the MB-corner block;
    // inner blocks are inside the MB, top-edge blocks come from the top MB,
    // and left-edge blocks come from the left MB.
    // In field mode (MBAFF field MBs and pure PAFF field pictures) the row
    // above in field coordinates is two MB rows up in the frame, not one
    // (FFmpeg h264_mvpred.h: `top_xy = mb_xy - (mb_stride << MB_FIELD)`).
    let (above_left_row, has_above_left_row) = if ctx.mb_field {
        (mb_y.saturating_sub(2), mb_y >= 2)
    } else {
        (mb_y.saturating_sub(1), mb_y > 0)
    };
    let above_left_idx = if mb_x > 0 {
        (above_left_row * ctx.mb_width + mb_x - 1) as usize
    } else {
        usize::MAX
    };
    let has_above_left = has_above_left_row
        && mb_x > 0
        && above_left_idx < ctx.slice_table.len()
        && ctx.slice_table[above_left_idx] == ctx.current_slice
        && (!ctx.constrained_intra_pred || ctx.mb_info[above_left_idx].is_intra);

    // Raw neighbor pixels from frame buffer for MBAFF debugging.
    // Dumps the 16-pixel top row, left column, and top-left at MB-level
    // before any per-block gather. Compare with FFmpeg via ffmpeg_recon_extract.py.
    {
        let (mb_off, mb_str) = luma_mb_offset(&ctx.pic, mb_x, mb_y, ctx.mb_field);
        let plane = plane8(&ctx.pic, p);
        let raw_top: [u8; 16] = if mb_off >= mb_str {
            let row = mb_off - mb_str;
            let mut t = [0u8; 16];
            t.copy_from_slice(&plane[row..row + 16]);
            t
        } else {
            [0u8; 16]
        };
        let raw_left: [u8; 16] = if left_rows.iter().any(|&b| b) {
            let mut l = [128u8; 16];
            for (i, lv) in l.iter_mut().enumerate() {
                *lv = plane[mb_off + i * mb_str - 1];
            }
            l
        } else {
            [128u8; 16]
        };
        let raw_tl = if has_above_left && mb_off >= mb_str {
            plane[mb_off - mb_str - 1]
        } else {
            128
        };
        trace!(
            mb_x, mb_y,
            plane = p,
            offset = mb_off, stride = mb_str,
            top_row = ?raw_top,
            left_col = ?raw_left,
            top_left = raw_tl,
            "INTRA_RAW_NEIGHBORS"
        );
    }

    // Decode each of the 16 4x4 luma blocks in block scan order
    for (block, &(blk_x, blk_y)) in BLOCK_INDEX_TO_XY.iter().enumerate() {
        let (offset, stride) = luma_block_offset(&ctx.pic, mb_x, mb_y, blk_x, blk_y, ctx.mb_field);

        // Determine neighbor availability for this 4x4 block.
        // The left column availability is per 4x4 block row: FFmpeg's
        // check_intra4x4_pred_mode masks are 0x8000/0x2000 (rows 0-1, from the
        // left pair's top MB) and 0x80/0x20 (rows 2-3, from its bottom MB).
        let block_has_top = blk_y > 0 || has_top;
        let block_has_left = blk_x > 0 || left_rows[blk_y as usize];
        // Top-left sample availability (FFmpeg h264_mvpred.h:599-636, bit
        // 15 of topleft_samples_available for the top-left block). The
        // top-left sample is the bottom-right pixel of the above-left MB, so
        // it is available whenever that MB is available and (if constrained)
        // intra - independent of top-MB availability. Inner blocks use an
        // in-MB sample; top-edge blocks use the top MB; left-edge blocks use
        // the left MB row above the block.
        let block_has_top_left = if blk_y > 0 {
            if blk_x > 0 {
                true
            } else {
                left_rows[blk_y as usize - 1]
            }
        } else if blk_x > 0 {
            has_top
        } else {
            has_above_left
        };

        // Top-right availability: FFmpeg's topright_samples_available bit
        // field, one bit per block tested with the scan-order block index
        // (`(mask << i) & 0x8000`, h264_mb.c:678).
        let block_has_top_right = ((topright_mask as u32) << block) & 0x8000 != 0;

        // Gather neighbor pixels using offset/stride (field-mode aware)
        let src = plane8(&ctx.pic, p);
        let top = gather_top_luma(src, offset, stride, block_has_top, block_has_top_right);
        let left = gather_left_luma(src, offset, stride, block_has_left);
        let top_left = if block_has_top_left && offset >= stride {
            plane8(&ctx.pic, p)[offset - stride - 1]
        } else {
            128
        };

        // Apply intra 4x4 prediction (modes stored in raster order)
        let raster_for_mode = block_to_raster(block);
        let mode = mb.intra4x4_pred_mode[raster_for_mode];
        intra_pred::predict_4x4(
            &mut plane8_mut(&mut ctx.pic, p)[offset..],
            stride,
            mode,
            &top,
            &left,
            top_left,
            block_has_top,
            block_has_left,
            block_has_top_right,
        );

        {
            let plane = plane8(&ctx.pic, p);
            let mut pred = [0u8; 16];
            for r in 0..4 {
                let off = offset + r * stride;
                pred[r * 4..r * 4 + 4].copy_from_slice(&plane[off..off + 4]);
            }
            trace!(mb_x, mb_y, plane = p, blk_x, blk_y, pred = ?pred, "intra4x4 prediction");
        }

        // Dequant and IDCT residual if CBP indicates this 8x8 group is coded
        let group_8x8 = (blk_y / 2) * 2 + (blk_x / 2);
        if cbp_luma & (1 << group_8x8) != 0 {
            let raster_idx = block_to_raster(block);

            {
                trace!(mb_x, mb_y, plane = p, blk_x, blk_y, coeffs = ?mb.luma_coeffs[p * 16 + raster_idx], "intra4x4 pre-dequant");
            }

            dequant::dequant_4x4(
                &mut mb.luma_coeffs[p * 16 + raster_idx],
                &ctx.dequant4.coeffs[p][qp as usize],
            ); // intra plane p

            {
                trace!(mb_x, mb_y, plane = p, blk_x, blk_y, coeffs = ?mb.luma_coeffs[p * 16 + raster_idx], "intra4x4 post-dequant");
            }

            let (offset, stride) =
                luma_block_offset(&ctx.pic, mb_x, mb_y, blk_x, blk_y, ctx.mb_field);
            idct::idct4x4_add(
                &mut plane8_mut(&mut ctx.pic, p)[offset..],
                stride,
                &mut mb.luma_coeffs[p * 16 + raster_idx],
            );

            {
                let plane = plane8(&ctx.pic, p);
                let mut final_px = [0u8; 16];
                for r in 0..4 {
                    let off = offset + r * stride;
                    final_px[r * 4..r * 4 + 4].copy_from_slice(&plane[off..off + 4]);
                }
                trace!(mb_x, mb_y, plane = p, blk_x, blk_y, pixels = ?final_px, "intra4x4 post-IDCT");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// I_16x16 decode
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)] // H.264 decode requires all these parameters
fn decode_intra16x16(
    ctx: &mut FrameDecodeContext,
    mb: &mut Macroblock,
    mb_x: u32,
    mb_y: u32,
    qp: u8,
    chroma_qp: [u8; 2],
    has_top: bool,
    left_mask: u16,
) {
    // FFmpeg check_intra_pred_mode for I_16x16 tests the combined 0x8080 mask.
    let has_left = left_mask & 0x8080 == 0x8080;
    decode_intra16x16_plane(ctx, mb, mb_x, mb_y, qp, 0, has_top, has_left);
    if ctx.pic.chroma_format_idc == 3 {
        // 4:4:4: Cb/Cr share the luma geometry and prediction modes; each
        // plane is reconstructed like luma with its own QP and dequant table
        // (FFmpeg hl_decode_mb_444 loops p over all three planes).
        for p in 1..3 {
            decode_intra16x16_plane(ctx, mb, mb_x, mb_y, chroma_qp[p - 1], p, has_top, has_left);
        }
    } else {
        decode_chroma(ctx, mb, mb_x, mb_y, chroma_qp, has_top, left_mask);
    }
}

#[allow(clippy::too_many_arguments)] // H.264 decode requires all these parameters
fn decode_intra16x16_plane(
    ctx: &mut FrameDecodeContext,
    mb: &mut Macroblock,
    mb_x: u32,
    mb_y: u32,
    qp: u8,
    p: usize,
    has_top: bool,
    has_left: bool,
) {
    // Apply 16x16 intra prediction
    let (offset, stride) = luma_mb_offset(&ctx.pic, mb_x, mb_y, ctx.mb_field);

    // Top-left sample availability follows FFmpeg's topleft_samples_available:
    // the sample is the bottom-right pixel of the above-left MB, so it can be
    // available even when the MB directly above is not (e.g. a slice boundary
    // above this MB). In field mode the row above is two MB rows up.
    let (above_left_row, has_above_left_row) = if ctx.mb_field {
        (mb_y.saturating_sub(2), mb_y >= 2)
    } else {
        (mb_y.saturating_sub(1), mb_y > 0)
    };
    let above_left_idx = if mb_x > 0 {
        (above_left_row * ctx.mb_width + mb_x - 1) as usize
    } else {
        usize::MAX
    };
    let has_above_left = has_above_left_row
        && mb_x > 0
        && above_left_idx < ctx.slice_table.len()
        && ctx.slice_table[above_left_idx] == ctx.current_slice
        && (!ctx.constrained_intra_pred || ctx.mb_info[above_left_idx].is_intra);

    // Raw neighbor pixels from frame buffer for MBAFF debugging
    {
        let plane = plane8(&ctx.pic, p);
        let raw_top: [u8; 16] = if offset >= stride {
            let row = offset - stride;
            let mut t = [0u8; 16];
            t.copy_from_slice(&plane[row..row + 16]);
            t
        } else {
            [0u8; 16]
        };
        let raw_left: [u8; 16] = if has_left {
            let mut l = [128u8; 16];
            for (i, lv) in l.iter_mut().enumerate() {
                *lv = plane[offset + i * stride - 1];
            }
            l
        } else {
            [128u8; 16]
        };
        let raw_tl = if has_above_left && offset >= stride {
            plane[offset - stride - 1]
        } else {
            128
        };
        trace!(
            mb_x, mb_y,
            plane = p,
            offset, stride,
            top_row = ?raw_top,
            left_col = ?raw_left,
            top_left = raw_tl,
            "INTRA_RAW_NEIGHBORS"
        );
    }

    let src = plane8(&ctx.pic, p);
    let top: [u8; 16] = gather_top(src, offset, stride);
    let left: [u8; 16] = gather_left(src, offset, stride, has_left);
    let top_left = if has_above_left && offset >= stride {
        src[offset - stride - 1]
    } else {
        128
    };
    intra_pred::predict_16x16(
        &mut plane8_mut(&mut ctx.pic, p)[offset..],
        stride,
        mb.intra16x16_mode,
        &top,
        &left,
        top_left,
        has_top,
        has_left,
    );

    {
        let plane = plane8(&ctx.pic, p);
        let mut pred_row0 = [0u8; 16];
        pred_row0.copy_from_slice(&plane[offset..offset + 16]);
        trace!(mb_x, mb_y, plane = p, mode = mb.intra16x16_mode, row0 = ?pred_row0, "intra16x16 prediction");
    }

    // Luma DC: inverse Hadamard + dequant (i32 output to avoid i16 overflow)
    let qmul = dequant::dc_dequant_scale(&ctx.dequant4, p, qp);
    let mut luma_dc_out = [0i32; 16];
    idct::luma_dc_dequant_idct(&mut luma_dc_out, &mb.luma_dc[p], qmul);

    {
        trace!(mb_x, mb_y, plane = p, dc_out = ?luma_dc_out, "intra16x16 luma DC Hadamard");
    }

    let cbp_luma = mb.cbp & 0x0F;

    // For each 4x4 luma block: combine DC from Hadamard with AC coefficients.
    for (block, &(blk_x, blk_y)) in BLOCK_INDEX_TO_XY.iter().enumerate() {
        let raster_idx = block_to_raster(block);

        let group_8x8 = (blk_y / 2) * 2 + (blk_x / 2);
        let (offset, stride) = luma_block_offset(&ctx.pic, mb_x, mb_y, blk_x, blk_y, ctx.mb_field);

        if cbp_luma & (1 << group_8x8) != 0 {
            // AC present: combine DC into coeffs[0] for single IDCT pass
            // (avoids double +32 rounding bias from separate DC add + IDCT).
            // Dequant all 16 positions using pre-computed table, then restore
            // DC from Hadamard (which was already fully dequantized).
            mb.luma_coeffs[p * 16 + raster_idx][0] = luma_dc_out[block] as i16;
            dequant::dequant_4x4(
                &mut mb.luma_coeffs[p * 16 + raster_idx],
                &ctx.dequant4.coeffs[p][qp as usize],
            ); // intra plane p
            mb.luma_coeffs[p * 16 + raster_idx][0] = luma_dc_out[block] as i16;
            idct::idct4x4_add(
                &mut plane8_mut(&mut ctx.pic, p)[offset..],
                stride,
                &mut mb.luma_coeffs[p * 16 + raster_idx],
            );
        } else {
            // DC-only: apply with rounding
            let dc_add = (luma_dc_out[block] + 32) >> 6;
            let plane = plane8_mut(&mut ctx.pic, p);
            for j in 0..4 {
                for i in 0..4 {
                    let idx = offset + j * stride + i;
                    plane[idx] = (plane[idx] as i32 + dc_add).clamp(0, 255) as u8;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intra_pred::INTRA_4X4_DIAG_DOWN_RIGHT;

    /// Minimal 4:2:0 8-bit frame context (mirrors `direct::tests::test_fdc`).
    fn test_fdc(mb_width: u32, mb_height: u32) -> FrameDecodeContext {
        let sps = Sps {
            mb_width,
            mb_height,
            chroma_format_idc: 1,
            ..Sps::default()
        };
        let pps = Pps {
            pps_id: 0,
            sps_id: 0,
            bit_depth_luma: 8,
            entropy_coding_mode_flag: false,
            bottom_field_pic_order_in_frame_present: false,
            num_slice_groups: 1,
            fmo: Default::default(),
            num_ref_idx_l0_default_active: 1,
            num_ref_idx_l1_default_active: 1,
            weighted_pred_flag: false,
            weighted_bipred_idc: 0,
            pic_init_qp: 26,
            pic_init_qs: 26,
            chroma_qp_index_offset: [0, 0],
            chroma_qp_table: [crate::tables::CHROMA_QP_TABLE; 2].map(|row| {
                let mut table = [0u8; crate::tables::QP_MAX_NUM + 1];
                table[..row.len()].copy_from_slice(&row);
                table
            }),
            deblocking_filter_parameters_present: true,
            constrained_intra_pred: false,
            redundant_pic_cnt_present: false,
            transform_8x8_mode: false,
            scaling_matrix4: [[16; 16]; 6],
            scaling_matrix8: [[16; 64]; 6],
            scaling_matrix_present: false,
        };
        FrameDecodeContext::new(&sps, &pps, None)
    }

    // Regression test for issue #391: the intra 4x4 top-left sample must come
    // from the above-left MB (real reconstructed pixel) whenever that MB is
    // available/intra, even when the MB directly above is in another slice and
    // therefore unavailable. FFmpeg gates this on `topleft_samples_available`
    // bit 15, which is cleared only by constrained_intra_pred on the above-left
    // MB, not by top-MB unavailability (h264_mvpred.h:599-636).
    //
    // Setup: a 2x2 MB picture. Current MB at (1,1); its top MB (1,0) is in a
    // different slice (has_top=false), but its above-left MB (0,0) is in the
    // current slice and intra. For the top-left 4x4 block (blk 0), the top-left
    // prediction sample is the above-left MB's bottom-right pixel (plane[495]).
    // With DIAG_DOWN_RIGHT, dst[0,0] = avg3(left[0], top_left, top[0]); top and
    // left are all-128 (no top/left), so with top_left=200 we expect
    // avg3(128,200,128)=164. The old code returned 128.
    #[test]
    fn intra4x4_topleft_uses_above_left_mb_not_128_at_slice_boundary() {
        let mb_width = 2u32;
        let mb_height = 2u32;
        let mut ctx = test_fdc(mb_width, mb_height);

        // Mark the above-left MB (0,0) as decoded in the current slice.
        ctx.slice_table[0] = ctx.current_slice;
        ctx.mb_info[0].is_intra = true;

        // Plane: width = mb_width*16 = 32, stride = 32.
        // Above-left MB (0,0) spans rows 0-15, cols 0-15; its bottom-right
        // pixel is at row 15, col 15 = 15*32+15 = 495.
        let y = plane8_mut(&mut ctx.pic, 0);
        y[495] = 200;

        let mut mb = Macroblock {
            cbp: 0, // prediction only, no residual/IDCT
            intra4x4_pred_mode: [
                INTRA_4X4_DIAG_DOWN_RIGHT,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            ],
            ..Default::default()
        };

        // Current MB at (1,1); top MB in another slice (has_top=false),
        // no left neighbor (left_mask=0).
        decode_intra4x4_plane(&mut ctx, &mut mb, 1, 1, 26, 0, false, 0, 0);

        // Block 0 offset = luma_block_offset(mb_x=1, mb_y=1, 0, 0, false)
        // = (16*32 + 16) = 528, stride 32; top-left sample read from
        // plane[528 - 32 - 1] = plane[495] = 200.
        let got = plane8(&ctx.pic, 0)[528];
        assert_eq!(
            got, 164,
            "top-left sample should be the above-left MB pixel (200 -> 164), not the 128 fallback"
        );
    }
}
