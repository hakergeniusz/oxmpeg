//! B-slice direct mode prediction.
//!
//! Faithful port of FFmpeg `libavcodec/h264_direct.c`:
//! `ff_h264_direct_ref_list_init`, `ff_h264_direct_dist_scale_factor`,
//! `fill_colmap`, `pred_spatial_direct_motion` and `pred_temp_direct_motion`.
//!
//! Oxmpeg stores per-4x4 motion data in a flat `mb_addr * 16 + blk` layout,
//! which is exactly FFmpeg's `motion_val` layout (`b_stride = 4 * mb_width`).
//! Reference indices are kept at 8x8 granularity (`mb_addr * 4 + raster 8x8`)
//! to match FFmpeg's `ref_index` arrays, including the raw (field-domain)
//! indices needed by MBAFF direct prediction.

use crate::mb::{ColPic, DirectCtx, FrameDecodeContext};

// Per-MB classification bits, a compact subset of FFmpeg's MB_TYPE_* flags.
pub const MBK_INTRA: u8 = 1 << 0;
pub const MBK_INTERLACED: u8 = 1 << 1;
pub const MBK_16X16: u8 = 1 << 2;
pub const MBK_16X8: u8 = 1 << 3;
pub const MBK_8X16: u8 = 1 << 4;
pub const MBK_8X8: u8 = 1 << 5;
pub const MBK_16X16_OR_INTRA: u8 = MBK_16X16 | MBK_INTRA;

/// Per-4x4 direct prediction result: (mv L0, ref L0, mv L1, ref L1).
pub type DirectBlock = ([i16; 2], i8, [i16; 2], i8);

/// Result of direct prediction for one macroblock.
#[derive(Debug)]
pub struct DirectMb {
    pub blocks: [DirectBlock; 16],
    /// Derived macroblock classification (FFmpeg's `*mb_type` subset).
    pub mb_kind: u8,
    /// Raw (FFmpeg field-domain) reference indices per 8x8, L0/L1.
    pub raw_l0: [i8; 4],
    pub raw_l1: [i8; 4],
}

#[inline]
fn mid_pred(a: i16, b: i16, c: i16) -> i16 {
    let (a, b, c) = (a as i32, b as i32, c as i32);
    (a + b + c - a.min(b).min(c) - a.max(b).max(c)) as i16
}

/// Bounds-safe `map_col_to_list0[...]` read. Valid streams stay in range; the
/// clamp only replaces FFmpeg's out-of-bounds read on malformed input.
#[inline]
fn map_ref(map: &[i32; 48], ref_idx: i8, ref_offset: usize) -> i32 {
    if ref_idx < 0 {
        return 0;
    }
    map[(ref_idx as usize + ref_offset).min(47)]
}

/// Bounds-safe `dist_scale_factor[...]` read.
#[inline]
fn scale_at(dsf: &[i32; 32], ref_idx: i32) -> i32 {
    dsf.get(ref_idx.max(0) as usize).copied().unwrap_or(256)
}

/// Fill the 2x2 4x4 blocks of 8x8 partition `i8` with one (mv, ref) pair per list.
#[inline]
fn fill_2x2(
    out: &mut [DirectBlock; 16],
    i8_idx: usize,
    mv0: [i16; 2],
    r0: i8,
    mv1: [i16; 2],
    r1: i8,
) {
    let x8 = i8_idx & 1;
    let y8 = i8_idx >> 1;
    for dy in 0..2 {
        for dx in 0..2 {
            out[(y8 * 2 + dy) * 4 + x8 * 2 + dx] = (mv0, r0, mv1, r1);
        }
    }
}

/// Virtual view of the colocated picture used by h264_direct.c.
///
/// `base_mb` is the (possibly pair-adjusted) colocated MB address,
/// `b8` the 8x8 row stride (2 normally, `2 + 4 * mb_stride` for the field
/// view of a frame) and `b4` the 4x4 row stride (4*mb_width normally, times 6
/// for the field view), mirroring the local variables of FFmpeg's
/// `pred_spatial_direct_motion` / `pred_temp_direct_motion`.
struct ColView<'a> {
    col: &'a ColPic,
    w: usize,
    base_mb: usize,
    /// FFmpeg's `b8_stride`: 8x8 row step used on the padded `ref_index`
    /// array (2 normally, 0 for the field-row remap, `2 + 4 * mb_stride`
    /// for the field view of a frame).
    b8: usize,
    b4: usize,
    /// FFmpeg's `l1ref0 += 2` for odd pair rows when `b8_stride == 0`.
    ref_off: usize,
    /// FFmpeg's `l1mv0 += 2 * b4_stride` for odd pair rows when `b8_stride == 0`.
    mv_y4_off: usize,
}

impl ColView<'_> {
    /// Read a raw reference index in FFmpeg's 8x8 domain.
    ///
    /// FFmpeg indexes `ref_index` from the *padded* MB address
    /// (`&ref_index[4 * mb_xy]` with `mb_xy = mb_x + mb_y * mb_stride`,
    /// `mb_stride = mb_width + 1`), so the flat index is decomposed with the
    /// padded row width before mapping back to a real MB.
    fn ref_at(&self, list: usize, x8: usize, y8: usize) -> i8 {
        let o8 = x8 + y8 * self.b8 + self.ref_off;
        let mb_x = self.base_mb % self.w;
        let mb_y = self.base_mb / self.w;
        let padded_w = 4 * (self.w + 1);
        let within = 4 * mb_x + o8;
        let row = mb_y + within / padded_w;
        let rem = within % padded_w;
        let target = row * self.w + rem / 4;
        let blk = rem % 4;
        let raw = if list == 0 {
            &self.col.raw_l0
        } else {
            &self.col.raw_l1
        };
        if raw.is_empty() {
            // Fall back to the per-4x4 (frame-domain) indices: 8x8 `blk`
            // within the MB maps to its top-left 4x4 block.
            let idx = target * 16 + 8 * (blk >> 1) + 2 * (blk & 1);
            let refs = if list == 0 {
                &self.col.ref_l0
            } else {
                &self.col.ref_l1
            };
            refs.get(idx).copied().unwrap_or(-1)
        } else {
            raw.get(target * 4 + blk).copied().unwrap_or(-1)
        }
    }

    /// Read a motion vector in FFmpeg's 4x4 domain.
    ///
    /// FFmpeg does pointer arithmetic on the flat `motion_val` array:
    /// `motion_val[list][mb2b_xy[mb_xy] + x4 + y4 * b4_stride]` where
    /// `mb2b_xy = 4 * mb_x + 16 * mb_width * mb_y` and `b4_stride` is the
    /// 4x4 row stride, multiplied by 6 in the field view of a frame
    /// (h264_direct.c:318/541). The flat index is then interpreted with the
    /// array's natural row stride of `4 * mb_width`. Oxmpeg stores the same
    /// data as `mb_addr * 16 + blk`, so convert through the flat index.
    fn mv_at(&self, list: usize, x4: usize, y4: usize) -> [i16; 2] {
        let base = 4 * (self.base_mb % self.w) + 16 * self.w * (self.base_mb / self.w);
        let f = base + x4 + (y4 + self.mv_y4_off) * self.b4;
        let stride = 4 * self.w;
        let row = f / stride;
        let col = f % stride;
        let mb = (row / 4) * self.w + col / 4;
        let blk = (row % 4) * 4 + col % 4;
        let mvs = if list == 0 {
            &self.col.mv_l0
        } else {
            &self.col.mv_l1
        };
        mvs.get(mb * 16 + blk).copied().unwrap_or([0, 0])
    }
}

/// Colocated MB classification for MB address `mb_xy` (with bounds clamp).
fn base_kind_at(ctx: &FrameDecodeContext, mb_xy: usize) -> u8 {
    ctx.col.mb_kind.get(mb_xy).copied().unwrap_or_else(|| {
        let intra = ctx.col.mb_intra.get(mb_xy).copied().unwrap_or(true);
        let field = ctx.col.mb_field.get(mb_xy).copied().unwrap_or(false);
        let mut k = if intra { MBK_INTRA } else { MBK_16X16 };
        if field {
            k |= MBK_INTERLACED;
        }
        k
    })
}

/// Decode-order direct prediction entry point (FFmpeg `ff_h264_pred_direct_motion`).
///
/// `is_b8x8` is true for a B_8x8 macroblock; `sub_direct[i]` marks which 8x8
/// sub-partitions use B_Direct_8x8 (ignored when `!is_b8x8`).
pub fn pred_direct(
    ctx: &FrameDecodeContext,
    mb_x: u32,
    mb_y: u32,
    spatial: bool,
    is_b8x8: bool,
    sub_direct: [bool; 4],
) -> DirectMb {
    let mut r = if spatial {
        pred_spatial_direct_motion(ctx, mb_x, mb_y, is_b8x8, sub_direct)
    } else {
        pred_temp_direct_motion(ctx, mb_x, mb_y, is_b8x8, sub_direct)
    };
    // Capture the raw 8x8 reference indices exactly as FFmpeg's ref_cache
    // holds them (field indices for MBAFF field MBs).
    for g in 0..4 {
        let top = (g >> 1) * 8 + (g & 1) * 2;
        r.raw_l0[g] = r.blocks[top].1;
        r.raw_l1[g] = r.blocks[top].3;
    }
    // Oxmpeg keeps frame references in `ref_pics`; a field index j addresses
    // frame j >> 1 (MBAFF field MBs only, matching `ref_to_frame` in CABAC).
    if ctx.is_mbaff && ctx.mb_field && CONVERT_FIELD_REFS {
        for b in r.blocks.iter_mut() {
            if b.1 >= 0 {
                b.1 >>= 1;
            }
            if b.3 >= 0 {
                b.3 >>= 1;
            }
        }
    }
    tracing::trace!(
        mb_x,
        mb_y,
        spatial,
        is_b8x8,
        sub_direct = ?sub_direct,
        col_mbaff = ctx.col.mbaff,
        col_parity = ctx.dct.col_parity,
        col_fieldoff = ctx.dct.col_fieldoff,
        col_poc = ctx.col.poc,
        cur_poc = ctx.cur_poc,
        mb_kind = r.mb_kind,
        col_kind = ctx
            .col
            .mb_kind
            .get((mb_y as usize) * ctx.mb_width as usize + mb_x as usize)
            .copied(),
        col_intra = ctx
            .col
            .mb_intra
            .get((mb_y as usize) * ctx.mb_width as usize + mb_x as usize)
            .copied(),
        blocks = ?r.blocks,
        "DIRECT"
    );
    r
}

/// Setup shared by both direct modes: colocated MB addressing and
/// `mb_type_col`.
///
/// Returns the view, the two colocated MB type rows, and whether FFmpeg's
/// `single_col` label path was taken (it applies the partition-type logic).
fn setup_col_view<'a>(
    ctx: &'a FrameDecodeContext,
    mb_x: u32,
    mb_y: u32,
    cur_interlaced: bool,
) -> (ColView<'a>, [u8; 2], bool) {
    let w = ctx.mb_width as usize;
    let mut mb_y = mb_y as usize;
    let orig_mb_y = mb_y;
    let mut mb_xy = mb_y * w + mb_x as usize;
    let mut b8 = 2usize;
    let mut b4 = 4 * w;
    let mut ref_off = 0usize;
    let mut mv_y4_off = 0usize;
    let col_field = MBK_INTERLACED;
    let mut mb_type_col = [0u8; 2];

    let col = &ctx.col;
    // FFmpeg h264_direct.c:286 tests H264Picture.field_picture of the
    // colocated picture, not the parity of the selected list entry: an
    // MBAFF frame referenced through a single-field entry is still a frame.
    let col_pic_field = col.field_picture;
    let base_kind = base_kind_at(ctx, mb_xy);
    let col_mb_interlaced = base_kind & MBK_INTERLACED != 0;

    let single_col = if col_pic_field || col_mb_interlaced {
        // AFL/AFR/FR/FL -> AFL/FL
        if !cur_interlaced {
            // AFR/FR -> AFL/FL
            mb_y = (mb_y & !1) + ctx.dct.col_parity;
            mb_xy = mb_y * w + mb_x as usize;
            b8 = 0;
        } else {
            let off = ctx.dct.col_fieldoff;
            mb_xy = (mb_xy as isize + w as isize * off) as usize;
        }
        // FFmpeg checks sl->mb_y (the current MB row), not the col row.
        if b8 == 0 && orig_mb_y & 1 != 0 {
            ref_off = 2;
            mv_y4_off = 2;
        }
        mb_type_col[0] = base_kind_at(ctx, mb_xy) | col_field;
        mb_type_col[1] = mb_type_col[0];
        true
    } else if cur_interlaced {
        // AFL/FL -> AFR/FR
        mb_y &= !1;
        mb_xy = mb_y * w + mb_x as usize;
        mb_type_col[0] = base_kind_at(ctx, mb_xy);
        mb_type_col[1] = base_kind_at(ctx, mb_xy + w);
        b8 = 2 + 4 * (w + 1);
        b4 *= 6;
        let i0 = mb_type_col[0] & MBK_INTERLACED != 0;
        let i1 = mb_type_col[1] & MBK_INTERLACED != 0;
        if i0 != i1 {
            mb_type_col[0] &= !MBK_INTERLACED;
            mb_type_col[1] &= !MBK_INTERLACED;
        }
        false
    } else {
        // AFR/FR -> AFR/FR
        mb_type_col[0] = base_kind;
        mb_type_col[1] = base_kind;
        true
    };

    (
        ColView {
            col,
            w,
            base_mb: mb_xy,
            b8,
            b4,
            ref_off,
            mv_y4_off,
        },
        mb_type_col,
        single_col,
    )
}

/// Derive the direct MB partition type (FFmpeg h264_direct.c:335-357, 596-640).
///
/// Returns `(is_16x16, sub_8x8)` where `sub_8x8` is `IS_SUB_8X8(sub_mb_type)`
/// (false only for `direct_8x8_inference_flag == 0` with a colocated MB that
/// does not force an 8x8 partition).
fn derive_partition(
    ctx: &FrameDecodeContext,
    is_b8x8: bool,
    mb_type_col0: u8,
    single_col: bool,
) -> (bool, bool) {
    let mut is_16x16 = false;
    let mut sub_8x8 = true;
    if single_col {
        if !is_b8x8 && mb_type_col0 & MBK_16X16_OR_INTRA != 0 {
            is_16x16 = true;
        } else if !is_b8x8 && mb_type_col0 & (MBK_16X8 | MBK_8X16) != 0 {
            // FFmpeg keeps the colocated 16x8/8x16 partition.
        } else if !ctx.direct_8x8_inference_flag {
            sub_8x8 = false; // B_SUB_4x4
        }
    }
    (is_16x16, sub_8x8)
}

/// FFmpeg `pred_spatial_direct_motion` (h264_direct.c:199-484).
fn pred_spatial_direct_motion(
    ctx: &FrameDecodeContext,
    mb_x: u32,
    mb_y: u32,
    is_b8x8: bool,
    sub_direct: [bool; 4],
) -> DirectMb {
    let mut out = [([0i16; 2], -1i8, [0i16; 2], -1i8); 16];
    let mut ref_idx = [-1i8; 2];
    let mut mv = [[0i16; 2]; 2];

    // ref = min(neighbors), then MV of the matching ref (FFmpeg 224-267).
    for list in 0..2u8 {
        let n = ctx.mv_ctx.get_neighbors_list(
            mb_x,
            mb_y,
            0,
            0,
            4,
            Some(&ctx.slice_table),
            ctx.current_slice,
            list,
        );
        let left_ref = if n.a_avail { n.ref_a } else { -2 };
        let top_ref = if n.b_avail { n.ref_b } else { -2 };
        let refc = if n.c_avail { n.ref_c } else { -2 };

        let r = (left_ref as u8).min(top_ref as u8).min(refc as u8) as i8;
        ref_idx[list as usize] = r;
        if r >= 0 {
            mv[list as usize] = mvpred_median(&n, r);
        } else {
            ref_idx[list as usize] = -1;
        }
    }
    if ref_idx[0] < 0 && ref_idx[1] < 0 {
        ref_idx[0] = 0;
        ref_idx[1] = 0;
    }

    let cur_interlaced = ctx.mb_field || ctx.dct.picture_structure != 3;

    // FFmpeg 275-284: both MVs zero and not B_8x8 -> whole MB uses the same
    // refs, MV 0. B_8x8 still needs the per-8x8 col_zero handling below.
    if !is_b8x8 && mv[0] == [0, 0] && mv[1] == [0, 0] {
        let kind = MBK_16X16 | if cur_interlaced { MBK_INTERLACED } else { 0 };
        for b in out.iter_mut() {
            *b = ([0, 0], ref_idx[0], [0, 0], ref_idx[1]);
        }
        return DirectMb {
            blocks: out,
            mb_kind: kind,
            raw_l0: [-1; 4],
            raw_l1: [-1; 4],
        };
    }

    let (col, mb_type_col, single_col) = setup_col_view(ctx, mb_x, mb_y, cur_interlaced);

    // FFmpeg 335-357: partition-type bookkeeping for the derived mb_type.
    let (is_16x16, sub_8x8) = derive_partition(ctx, is_b8x8, mb_type_col[0], single_col);
    let mut kind = if is_16x16 { MBK_16X16 } else { MBK_8X8 };
    if cur_interlaced {
        kind |= MBK_INTERLACED;
    }

    if cur_interlaced != (mb_type_col[0] & MBK_INTERLACED != 0) {
        // FFmpeg 362-395: interlacing mismatch between current MB and col MB.
        let mut n = 0;
        for i8_idx in 0..4 {
            if is_b8x8 && !sub_direct[i8_idx] {
                continue;
            }
            let x8 = i8_idx & 1;
            let y8 = i8_idx >> 1;
            let xy4 = x8 * 3 + y8 * col.b4;

            if mb_type_col[y8] & MBK_INTRA == 0
                && !ctx.col.long_ref
                && ((col.ref_at(0, x8, y8) == 0
                    && col.mv_at(0, xy4, 0)[0].abs() <= 1
                    && col.mv_at(0, xy4, 0)[1].abs() <= 1)
                    || (col.ref_at(0, x8, y8) < 0
                        && col.ref_at(1, x8, y8) == 0
                        && col.mv_at(1, xy4, 0)[0].abs() <= 1
                        && col.mv_at(1, xy4, 0)[1].abs() <= 1))
            {
                let mut a = [0i16; 2];
                let mut b = [0i16; 2];
                if ref_idx[0] > 0 {
                    a = mv[0];
                }
                if ref_idx[1] > 0 {
                    b = mv[1];
                }
                fill_2x2(&mut out, i8_idx, a, ref_idx[0], b, ref_idx[1]);
                n += 1;
            } else {
                fill_2x2(&mut out, i8_idx, mv[0], ref_idx[0], mv[1], ref_idx[1]);
            }
        }
        if !is_b8x8 && n & 3 == 0 {
            kind = MBK_16X16 | (kind & MBK_INTERLACED);
        }
        DirectMb {
            blocks: out,
            mb_kind: kind,
            raw_l0: [-1; 4],
            raw_l1: [-1; 4],
        }
    } else if is_16x16 {
        // FFmpeg 396-438: IS_16X16(*mb_type)
        let mut a = mv[0];
        let mut b = mv[1];
        if mb_type_col[0] & MBK_INTRA == 0
            && !ctx.col.long_ref
            && ((col.ref_at(0, 0, 0) == 0
                && col.mv_at(0, 0, 0)[0].abs() <= 1
                && col.mv_at(0, 0, 0)[1].abs() <= 1)
                || (col.ref_at(0, 0, 0) < 0
                    && col.ref_at(1, 0, 0) == 0
                    && col.mv_at(1, 0, 0)[0].abs() <= 1
                    && col.mv_at(1, 0, 0)[1].abs() <= 1
                    && X264_BUILD_GT_33))
        {
            a = [0, 0];
            b = [0, 0];
            if ref_idx[0] > 0 {
                a = mv[0];
            }
            if ref_idx[1] > 0 {
                b = mv[1];
            }
        }
        for blk in out.iter_mut() {
            *blk = (a, ref_idx[0], b, ref_idx[1]);
        }
        DirectMb {
            blocks: out,
            mb_kind: kind,
            raw_l0: [-1; 4],
            raw_l1: [-1; 4],
        }
    } else {
        // FFmpeg 439-483: per-8x8.
        let mut n = 0;
        for i8_idx in 0..4 {
            if is_b8x8 && !sub_direct[i8_idx] {
                continue;
            }
            let x8 = i8_idx & 1;
            let y8 = i8_idx >> 1;

            fill_2x2(&mut out, i8_idx, mv[0], ref_idx[0], mv[1], ref_idx[1]);

            // col_zero_flag (FFmpeg 448-478).
            if mb_type_col[0] & MBK_INTRA == 0
                && !ctx.col.long_ref
                && (col.ref_at(0, x8, y8) == 0
                    || (col.ref_at(0, x8, y8) < 0
                        && col.ref_at(1, x8, y8) == 0
                        && X264_BUILD_GT_33))
            {
                let l1mv = if col.ref_at(0, x8, y8) == 0 { 0 } else { 1 };
                if sub_8x8 {
                    let m = col.mv_at(l1mv, x8 * 3, y8 * 3);
                    if m[0].abs() <= 1 && m[1].abs() <= 1 {
                        if ref_idx[0] == 0 {
                            for dy in 0..2 {
                                for dx in 0..2 {
                                    out[(y8 * 2 + dy) * 4 + x8 * 2 + dx].0 = [0, 0];
                                }
                            }
                        }
                        if ref_idx[1] == 0 {
                            for dy in 0..2 {
                                for dx in 0..2 {
                                    out[(y8 * 2 + dy) * 4 + x8 * 2 + dx].2 = [0, 0];
                                }
                            }
                        }
                        n += 4;
                    }
                } else {
                    // B_SUB_4x4: col_zero_flag per 4x4 (h264_direct.c:476-489).
                    let mut m = 0;
                    for i4 in 0..4usize {
                        let mv_col = col.mv_at(l1mv, x8 * 2 + (i4 & 1), y8 * 2 + (i4 >> 1));
                        if mv_col[0].abs() <= 1 && mv_col[1].abs() <= 1 {
                            let idx = (y8 * 2 + (i4 >> 1)) * 4 + x8 * 2 + (i4 & 1);
                            if ref_idx[0] == 0 {
                                out[idx].0 = [0, 0];
                            }
                            if ref_idx[1] == 0 {
                                out[idx].2 = [0, 0];
                            }
                            m += 1;
                        }
                    }
                    n += m;
                }
            }
        }
        if !is_b8x8 && n & 15 == 0 {
            kind = MBK_16X16 | if cur_interlaced { MBK_INTERLACED } else { 0 };
        }
        DirectMb {
            blocks: out,
            mb_kind: kind,
            raw_l0: [-1; 4],
            raw_l1: [-1; 4],
        }
    }
}

/// FFmpeg `pred_temp_direct_motion` (h264_direct.c:486-735).
fn pred_temp_direct_motion(
    ctx: &FrameDecodeContext,
    mb_x: u32,
    mb_y: u32,
    is_b8x8: bool,
    sub_direct: [bool; 4],
) -> DirectMb {
    let mut out = [([0i16; 2], 0i8, [0i16; 2], 0i8); 16];
    let cur_interlaced = ctx.mb_field || ctx.dct.picture_structure != 3;
    let mut kind = MBK_16X16 | if cur_interlaced { MBK_INTERLACED } else { 0 };

    if ctx.col.mv_l0.is_empty() {
        return DirectMb {
            blocks: out,
            mb_kind: kind,
            raw_l0: [-1; 4],
            raw_l1: [-1; 4],
        };
    }

    let (col, mb_type_col, single_col) = setup_col_view(ctx, mb_x, mb_y, cur_interlaced);

    // FFmpeg 596-640: derive *mb_type and sub_mb_type.
    let (is_16x16, sub_8x8) = derive_partition(ctx, is_b8x8, mb_type_col[0], single_col);
    kind = if is_16x16 { MBK_16X16 } else { MBK_8X8 };
    if cur_interlaced {
        kind |= MBK_INTERLACED;
    }

    // FFmpeg 641-660: select the map/scale-factor set for MBAFF field MBs.
    let (map0, map1, dsf) = if ctx.is_mbaff && cur_interlaced {
        let field = (mb_y & 1) as usize;
        (
            &ctx.dct.map_col_to_list0_field[field][0],
            &ctx.dct.map_col_to_list0_field[field][1],
            &ctx.dct.dist_scale_factor_field[field],
        )
    } else {
        (
            &ctx.dct.map_col_to_list0[0],
            &ctx.dct.map_col_to_list0[1],
            &ctx.dct.dist_scale_factor,
        )
    };
    let ref_offset = if ctx.col.mbaff && mb_type_col[0] & MBK_INTERLACED != 0 {
        16
    } else {
        0
    };

    if cur_interlaced != (mb_type_col[0] & MBK_INTERLACED != 0) {
        // FFmpeg 661-699: interlacing mismatch.
        let y_shift = if cur_interlaced { 0 } else { 2 };
        for i8_idx in 0..4 {
            if is_b8x8 && !sub_direct[i8_idx] {
                continue;
            }
            let x8 = i8_idx & 1;
            let y8 = i8_idx >> 1;

            if mb_type_col[y8] & MBK_INTRA != 0 {
                fill_2x2(&mut out, i8_idx, [0, 0], 0, [0, 0], 0);
                continue;
            }

            let (ref0, l1mv) = if col.ref_at(0, x8, y8) >= 0 {
                (map_ref(map0, col.ref_at(0, x8, y8), ref_offset), 0)
            } else {
                (map_ref(map1, col.ref_at(1, x8, y8), ref_offset), 1)
            };
            let scale = scale_at(dsf, ref0);
            let mv_col = col.mv_at(l1mv, x8 * 3, y8);
            let my_col = (mv_col[1] as i32 * (1 << y_shift)) / 2;
            let mx = (scale * mv_col[0] as i32 + 128) >> 8;
            let my = (scale * my_col + 128) >> 8;
            fill_2x2(
                &mut out,
                i8_idx,
                [mx as i16, my as i16],
                ref0 as i8,
                [
                    (mx - mv_col[0] as i32) as i16,
                    // FFmpeg subtracts the field-scaled `my_col`, not the raw
                    // vertical colocated MV (h264_direct.c:655).
                    (my - my_col) as i16,
                ],
                0,
            );
        }
        return DirectMb {
            blocks: out,
            mb_kind: kind,
            raw_l0: [-1; 4],
            raw_l1: [-1; 4],
        };
    }

    // FFmpeg 700-735: one-to-one mv scaling.
    if is_16x16 {
        let (r, mv0, mv1) = if mb_type_col[0] & MBK_INTRA != 0 {
            (0i8, [0i16; 2], [0i16; 2])
        } else {
            let (ref0, list) = if col.ref_at(0, 0, 0) >= 0 {
                (map_ref(map0, col.ref_at(0, 0, 0), ref_offset), 0)
            } else {
                (map_ref(map1, col.ref_at(1, 0, 0), ref_offset), 1)
            };
            let scale = scale_at(dsf, ref0);
            let mv_col = col.mv_at(list, 0, 0);
            let ml0 = [
                ((scale * mv_col[0] as i32 + 128) >> 8) as i16,
                ((scale * mv_col[1] as i32 + 128) >> 8) as i16,
            ];
            (ref0 as i8, ml0, [ml0[0] - mv_col[0], ml0[1] - mv_col[1]])
        };
        for blk in out.iter_mut() {
            *blk = (mv0, r, mv1, 0);
        }
    } else {
        for i8_idx in 0..4 {
            if is_b8x8 && !sub_direct[i8_idx] {
                continue;
            }
            let x8 = i8_idx & 1;
            let y8 = i8_idx >> 1;

            if mb_type_col[0] & MBK_INTRA != 0 {
                fill_2x2(&mut out, i8_idx, [0, 0], 0, [0, 0], 0);
                continue;
            }

            let (ref0, l1mv) = if col.ref_at(0, x8, y8) >= 0 {
                (map_ref(map0, col.ref_at(0, x8, y8), ref_offset), 0)
            } else {
                (map_ref(map1, col.ref_at(1, x8, y8), ref_offset), 1)
            };
            let scale = scale_at(dsf, ref0);

            if sub_8x8 {
                let mv_col = col.mv_at(l1mv, x8 * 3, y8 * 3);
                let mx = (scale * mv_col[0] as i32 + 128) >> 8;
                let my = (scale * mv_col[1] as i32 + 128) >> 8;
                fill_2x2(
                    &mut out,
                    i8_idx,
                    [mx as i16, my as i16],
                    ref0 as i8,
                    [
                        (mx - mv_col[0] as i32) as i16,
                        (my - mv_col[1] as i32) as i16,
                    ],
                    0,
                );
            } else {
                for i4 in 0..4usize {
                    let mv_col = col.mv_at(l1mv, x8 * 2 + (i4 & 1), y8 * 2 + (i4 >> 1));
                    let mx = (scale * mv_col[0] as i32 + 128) >> 8;
                    let my = (scale * mv_col[1] as i32 + 128) >> 8;
                    let idx = (y8 * 2 + (i4 >> 1)) * 4 + x8 * 2 + (i4 & 1);
                    out[idx] = (
                        [mx as i16, my as i16],
                        ref0 as i8,
                        [
                            (mx - mv_col[0] as i32) as i16,
                            (my - mv_col[1] as i32) as i16,
                        ],
                        0,
                    );
                }
            }
        }
    }
    DirectMb {
        blocks: out,
        mb_kind: kind,
        raw_l0: [-1; 4],
        raw_l1: [-1; 4],
    }
}

/// FFmpeg's x264_build default: no x264 SEI means the field holds -1, which
/// compares as `> 33` in the unsigned check at h264_direct.c:426/461.
const X264_BUILD_GT_33: bool = true;

// Convert MBAFF field-domain refs to frame indices for MC: ref_pics holds
// one entry per frame, while the direct maps work in FFmpeg's raw field domain.
const CONVERT_FIELD_REFS: bool = true;

/// Median prediction of the matching reference (h264_direct.c:245-266).
fn mvpred_median(n: &crate::mvpred::NeighborInfo, r: i8) -> [i16; 2] {
    let match_count = (n.ref_a == r) as i32 + (n.ref_b == r) as i32 + (n.ref_c == r) as i32;
    if match_count > 1 {
        [
            mid_pred(n.mv_a[0], n.mv_b[0], n.mv_c[0]),
            mid_pred(n.mv_a[1], n.mv_b[1], n.mv_c[1]),
        ]
    } else if n.ref_a == r {
        n.mv_a
    } else if n.ref_b == r {
        n.mv_b
    } else {
        n.mv_c
    }
}

// ---------------------------------------------------------------------------
// Reference-list init: col_parity, col_fieldoff, ref maps and scale factors
// ---------------------------------------------------------------------------

/// `av_clip_int8` for an i64 value.
#[inline]
fn clip_int8(v: i64) -> i32 {
    v.clamp(-128, 127) as i32
}

/// `av_clip_intp2(v, 10)`.
#[inline]
fn clip_intp2_10(v: i32) -> i32 {
    v.clamp(-(1 << 10), (1 << 10) - 1)
}

/// FFmpeg `get_scale_factor` (h264_direct.c:32-55).
fn get_scale_factor(poc: i32, poc1: i32, poc0: i32, long_ref: bool) -> i32 {
    let pocdiff = poc1 as i64 - poc0 as i64;
    let td = clip_int8(pocdiff);
    if td == 0 || long_ref {
        256
    } else {
        let pocdiff0 = poc as i64 - poc0 as i64;
        let tb = clip_int8(pocdiff0);
        let tx = (16384 + (td.abs() >> 1)) / td;
        clip_intp2_10((tb * tx + 32) >> 6)
    }
}

/// FFmpeg `fill_colmap` (h264_direct.c:81-118).
#[allow(clippy::too_many_arguments)]
fn fill_colmap(
    map: &mut [i32; 48],
    list: usize,
    field: usize,
    colfield: usize,
    mbafi: bool,
    col: &ColPic,
    l0_enc: &[i32],
    l0_enc_field: &[i32],
    picture_structure: u8,
) {
    let start = if mbafi { 16 } else { 0 };
    let end = if mbafi {
        16 + 2 * l0_enc.len()
    } else {
        l0_enc.len()
    };
    let interl = mbafi || picture_structure != 3;

    map.fill(0);

    // FFmpeg indexes ref1->ref_poc[colfield][list]: the colocated picture
    // stores one encoded list per field (H264Picture.ref_poc[field][list]).
    let field_pocs = if list == 0 {
        &col.ref_enc_field_l0[colfield]
    } else {
        &col.ref_enc_field_l1[colfield]
    };
    let ref_pocs = if field_pocs.is_empty() {
        if list == 0 {
            &col.ref_enc_l0
        } else {
            &col.ref_enc_l1
        }
    } else {
        field_pocs
    };
    for rfield in 0..2usize {
        for old_ref in 0..ref_pocs.len() {
            let mut poc = ref_pocs[old_ref];
            if !interl {
                poc |= 3;
            } else if (poc & 3) == 3 {
                poc = (poc & !3) + rfield as i32 + 1;
            }
            for j in start..end {
                let cur_enc = if mbafi {
                    l0_enc_field[j - 16]
                } else {
                    l0_enc[j]
                };

                if cur_enc == poc {
                    let cur_ref = if mbafi { (j - 16) ^ field } else { j };
                    if col.mbaff {
                        map[2 * old_ref + (rfield ^ field) + 16] = cur_ref as i32;
                    }
                    if rfield == field || !interl {
                        map[old_ref] = cur_ref as i32;
                    }
                    break;
                }
            }
        }
    }
}

/// FFmpeg `ff_h264_direct_ref_list_init` + `ff_h264_direct_dist_scale_factor`
/// (h264_direct.c:120-169, 57-79).
///
/// `frame_mbaff` is FRAME_MBAFF(h), `ref_count0/1` the slice's reference
/// counts. `dct.l0_enc`, `dct.l0_enc_field`, `dct.l0_field_poc` and
/// `dct.l0_long` must be filled by the caller from the current L0 list.
#[allow(clippy::too_many_arguments)] // mirrors FFmpeg's H264SliceContext state
pub fn init_direct_ref(
    col: &ColPic,
    dct: &mut DirectCtx,
    frame_mbaff: bool,
    slice_is_b: bool,
    direct_spatial: bool,
    cur_poc: i32,
    ref_count0: usize,
    ref_count1: usize,
) {
    dct.col_fieldoff = 0;
    dct.col_parity = 1;

    let mut ref1sidx = (col.reference & 1) as usize ^ 1;
    let mut sidx = (dct.picture_structure & 1) as usize ^ 1;

    if dct.picture_structure == 3 {
        let col_poc = col.field_poc;
        if col_poc[0] == i32::MAX && col_poc[1] == i32::MAX {
            dct.col_parity = 1;
        } else {
            dct.col_parity = if (col_poc[0] - cur_poc).abs() >= (col_poc[1] - cur_poc).abs() {
                1
            } else {
                0
            };
        }
        ref1sidx = dct.col_parity;
        sidx = dct.col_parity;
    } else if (dct.picture_structure & col.reference) == 0 && !col.mbaff {
        dct.col_fieldoff = 2 * col.reference as isize - 3;
    }

    if ref_count1 == 0 {
        return;
    }

    if slice_is_b && !direct_spatial {
        // ff_h264_direct_dist_scale_factor: field variants for MBAFF first.
        if frame_mbaff {
            for field in 0..2usize {
                let cur_field_poc = dct.cur_field_poc[field];
                let col_field_poc = col.field_poc[field];
                for i in 0..2 * ref_count0 {
                    let poc0 = dct.l0_field_poc.get(i >> 1).map(|p| p[i & 1]).unwrap_or(0);
                    let long = dct.l0_long.get(i >> 1).copied().unwrap_or(false);
                    dct.dist_scale_factor_field[field][i ^ field] =
                        get_scale_factor(cur_field_poc, col_field_poc, poc0, long);
                }
            }
        }
        for i in 0..ref_count0 {
            let poc0 = dct.l0_poc.get(i).copied().unwrap_or(0);
            let long = dct.l0_long.get(i).copied().unwrap_or(false);
            dct.dist_scale_factor[i] = get_scale_factor(cur_poc, col.poc, poc0, long);
        }
    }

    tracing::trace!(
        l0_poc = ?&dct.l0_poc[..dct.l0_poc.len().min(6)],
        l0_enc = ?&dct.l0_enc[..dct.l0_enc.len().min(6)],
        col_poc = col.poc,
        col_field_poc = ?col.field_poc,
        cur_poc,
        col_parity = dct.col_parity,
        picture_structure = dct.picture_structure,
        dsf = ?&dct.dist_scale_factor[..4],
        "DIRECT_INIT"
    );

    if !slice_is_b || direct_spatial {
        return;
    }

    for list in 0..2usize {
        let picture_structure = dct.picture_structure;
        fill_colmap(
            &mut dct.map_col_to_list0[list],
            list,
            sidx,
            ref1sidx,
            false,
            col,
            &dct.l0_enc,
            &dct.l0_enc_field,
            picture_structure,
        );
        if frame_mbaff {
            for field in 0..2usize {
                fill_colmap(
                    &mut dct.map_col_to_list0_field[field][list],
                    list,
                    field,
                    field,
                    true,
                    col,
                    &dct.l0_enc,
                    &dct.l0_enc_field,
                    picture_structure,
                );
            }
        }
    }
}
