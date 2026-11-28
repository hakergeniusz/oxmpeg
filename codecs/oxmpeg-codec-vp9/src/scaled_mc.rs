// VP9 scaled motion compensation (reference frame dimensions differ from the
// current frame). Translated from FFmpeg's vp9recon.c (mc_luma_scaled,
// mc_chroma_scaled), vp9dsp_template.c (do_scaled_8tap_c, do_scaled_bilin_c)
// and the SCALED==1 branch of vp9_mc_template.c (inter_pred_scaled).
//
// LGPL-2.1-or-later - same licence as FFmpeg.

use std::sync::Arc;

use crate::block::BlockInfo;
use crate::data::{BWH_TAB, VP9_SUBPEL_FILTERS};
use crate::mc::{McSample, avg_block, mc_chroma, mc_luma, rounded_div_mv_x4};
use crate::recon::PlaneSample;
use crate::refs::RefFrame;
use crate::types::BlockSize;

/// Motion-vector scaling for one reference slot (FFmpeg `mvscale`/`mvstep`).
#[derive(Clone, Copy)]
pub struct RefScale {
    pub scale: [u16; 2],
    pub step: [u8; 2],
    /// Current frame luma dimensions.
    pub cur_w: usize,
    pub cur_h: usize,
    /// Current frame size in 8x8 coding units.
    pub cols: usize,
    pub rows: usize,
    /// Sub-block position and size in the current frame's pixel grid.
    pub px: usize,
    pub py: usize,
    pub pw: usize,
    pub ph: usize,
}

#[inline]
fn scale_mv(n: i32, scale: u16) -> i32 {
    ((n as i64 * scale as i64) >> 14) as i32
}

#[inline]
fn clip(v: i32, lo: i32, hi: i32) -> i32 {
    v.clamp(lo, hi)
}

#[inline]
fn filter_8tap<P: Sample8>(src: &[P], x: isize, stride: isize, f: &[i16; 8]) -> P {
    let mut sum = 64i32;
    for i in 0..8 {
        let idx = (x + (i as isize - 3) * stride) as usize;
        sum += f[i] as i32 * src[idx].to_i32();
    }
    P::from_i32((sum >> 7).clamp(0, 255))
}

#[inline]
fn filter_bilin<P: Sample8>(src: &[P], x: isize, m: i32, stride: isize) -> P {
    let a = src[x as usize].to_i32();
    let b = src[(x + stride) as usize].to_i32();
    P::from_i32(a + ((m * (b - a) + 8) >> 4))
}

/// Small helper trait so the scaled kernels can share the sample conversions.
trait Sample8: McSample + PlaneSample {}

impl<T: McSample + PlaneSample> Sample8 for T {}

/// FFmpeg's `do_scaled_8tap_c` for 8-bit samples. `src_base` starts at the
/// reference sample three rows above and three columns left of the block.
#[allow(clippy::too_many_arguments)]
fn do_scaled_8tap<P: Sample8>(
    dst: &mut [P],
    dst_stride: usize,
    src_base: &[P],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    dx: u8,
    dy: u8,
    filter_idx: usize,
) {
    let tmp_h = (((h - 1) * dy as usize + my as usize) >> 4) + 8;
    let mut tmp = vec![P::from_i32(0); 64 * 135];
    let mut src_row = 0usize;
    for t in 0..tmp_h {
        let mut imx = mx;
        let mut ioff = 0i32;
        for x in 0..w {
            tmp[t * 64 + x] = filter_8tap(
                src_base,
                src_row as isize + ioff as isize + 3,
                1,
                &VP9_SUBPEL_FILTERS[filter_idx][imx as usize],
            );
            imx += dx as i32;
            ioff += imx >> 4;
            imx &= 15;
        }
        src_row += src_stride;
    }

    let mut my = my;
    let mut tmp_row = 3usize;
    for y in 0..h {
        let f = &VP9_SUBPEL_FILTERS[filter_idx][my as usize];
        for x in 0..w {
            dst[y * dst_stride + x] = filter_8tap(&tmp, (tmp_row * 64 + x) as isize, 64, f);
        }
        my += dy as i32;
        tmp_row += (my >> 4) as usize;
        my &= 15;
    }
}

/// FFmpeg's `do_scaled_bilin_c` for 8-bit samples.
#[allow(clippy::too_many_arguments)]
fn do_scaled_bilin<P: Sample8>(
    dst: &mut [P],
    dst_stride: usize,
    src_base: &[P],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    dx: u8,
    dy: u8,
) {
    let tmp_h = (((h - 1) * dy as usize + my as usize) >> 4) + 2;
    let mut tmp = vec![P::from_i32(0); 64 * 129];
    let mut src_row = 0usize;
    for t in 0..tmp_h {
        let mut imx = mx;
        let mut ioff = 0i32;
        for x in 0..w {
            tmp[t * 64 + x] = filter_bilin(src_base, src_row as isize + ioff as isize, imx, 1);
            imx += dx as i32;
            ioff += imx >> 4;
            imx &= 15;
        }
        src_row += src_stride;
    }

    let mut my = my;
    let mut tmp_row = 0usize;
    for y in 0..h {
        for x in 0..w {
            dst[y * dst_stride + x] = filter_bilin(&tmp, (tmp_row * 64 + x) as isize, my, 64);
        }
        my += dy as i32;
        tmp_row += (my >> 4) as usize;
        my &= 15;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn scaled_filter<P: Sample8>(
    dst: &mut [P],
    dst_stride: usize,
    src_base: &[P],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    dx: u8,
    dy: u8,
    filter_idx: u8,
) {
    if filter_idx == 3 {
        do_scaled_bilin(dst, dst_stride, src_base, src_stride, w, h, mx, my, dx, dy);
    } else {
        do_scaled_8tap(
            dst,
            dst_stride,
            src_base,
            src_stride,
            w,
            h,
            mx,
            my,
            dx,
            dy,
            filter_idx as usize,
        );
    }
}

/// Emulated edge buffer stride used by FFmpeg's scaled MC path.
const EMU_STRIDE: usize = 288;

#[allow(clippy::too_many_arguments)]
fn scaled_luma<P: McSample + PlaneSample>(
    dst: &mut [P],
    dst_stride: usize,
    ref_plane: &[P],
    ref_stride: usize,
    ref_w: usize,
    ref_h: usize,
    row_px: usize,
    col_px: usize,
    mv: &[i16; 2],
    bw: usize,
    bh: usize,
    filter_idx: u8,
    bit_depth: u8,
    emu_buf: &mut [P],
    sc: Option<&RefScale>,
) {
    if sc.is_none_or(|s| ref_w == s.cur_w && ref_h == s.cur_h) {
        mc_luma(
            dst, dst_stride, ref_plane, ref_stride, ref_w, ref_h, row_px, col_px, mv, bw, bh,
            filter_idx, bit_depth, emu_buf,
        );
        return;
    }
    let sc = sc.expect("checked above");

    let x = col_px as i32;
    let y = row_px as i32;
    let mvx = clip(
        mv[0] as i32,
        -(x + sc.pw as i32 - sc.px as i32 + 4) * 8,
        (sc.cols as i32 * 8 - x + sc.px as i32 + 3) * 8,
    );
    let mvy = clip(
        mv[1] as i32,
        -(y + sc.ph as i32 - sc.py as i32 + 4) * 8,
        (sc.rows as i32 * 8 - y + sc.py as i32 + 3) * 8,
    );
    let mut mx = (scale_mv(mvx * 2, sc.scale[0]) + scale_mv(x * 16, sc.scale[0])) as i64;
    let mut my = (scale_mv(mvy * 2, sc.scale[1]) + scale_mv(y * 16, sc.scale[1])) as i64;
    let ref_x = mx >> 4;
    let ref_y = my >> 4;
    mx &= 15;
    my &= 15;
    let refbw_m1 = (((bw - 1) * sc.step[0] as usize) + mx as usize) >> 4;
    let refbh_m1 = (((bh - 1) * sc.step[1] as usize) + my as usize) >> 4;

    let need_emu = ref_x < 3
        || ref_y < 3
        || ref_x + 4 >= ref_w as i64 - refbw_m1 as i64
        || ref_y + 5 >= ref_h as i64 - refbh_m1 as i64;
    let mut off = if need_emu {
        0
    } else {
        ref_y as usize * ref_stride + ref_x as usize
    };
    let mut stride = ref_stride;
    let mut base = ref_plane;
    if need_emu {
        let emu_w = refbw_m1 + 8;
        let emu_h = refbh_m1 + 8;
        // FFmpeg passes ref - 3*stride - 3 to emulated_edge_mc; that pointer
        // may precede the allocation because the helper clamps coordinates.
        // Use the plane origin in that case.
        let start = off.saturating_sub(3 * ref_stride + 3);
        let emu_src = &ref_plane[start..];
        emu_edge(
            emu_buf,
            EMU_STRIDE,
            emu_src,
            ref_stride,
            emu_w,
            emu_h,
            ref_x as isize - 3,
            ref_y as isize - 3,
            ref_w,
            ref_h,
        );
        base = &emu_buf[..];
        off = 3 * EMU_STRIDE + 3;
        stride = EMU_STRIDE;
    }
    // FFmpeg's do_scaled_8tap_c subtracts three source rows before filtering.
    let filter_off = if filter_idx == 3 {
        off
    } else {
        off - 3 * stride - 3
    };
    scaled_filter(
        &mut dst[..(bh - 1) * dst_stride + bw],
        dst_stride,
        &base[filter_off..],
        stride,
        bw,
        bh,
        mx as i32,
        my as i32,
        sc.step[0],
        sc.step[1],
        filter_idx,
    );
}

#[allow(clippy::too_many_arguments)]
fn scaled_chroma<P: McSample + PlaneSample>(
    dst_u: &mut [P],
    dst_v: &mut [P],
    dst_stride: usize,
    ref_u: &[P],
    ref_v: &[P],
    ref_stride: usize,
    ref_w: usize,
    ref_h: usize,
    row_px: usize,
    col_px: usize,
    mv: &[i16; 2],
    bw: usize,
    bh: usize,
    filter_idx: u8,
    bit_depth: u8,
    ss_h: bool,
    ss_v: bool,
    emu_buf: &mut [P],
    sc: Option<&RefScale>,
) {
    if sc.is_none_or(|s| {
        ref_w == s.cur_w.div_ceil(1 << ss_h as usize)
            && ref_h == s.cur_h.div_ceil(1 << ss_v as usize)
    }) {
        mc_chroma(
            dst_u, dst_v, dst_stride, ref_u, ref_v, ref_stride, ref_w, ref_h, row_px, col_px, mv,
            bw, bh, filter_idx, bit_depth, ss_h, ss_v, emu_buf,
        );
        return;
    }
    let sc = sc.expect("checked above");

    let x = col_px as i32;
    let y = row_px as i32;
    let mut mx: i64;
    let mut my: i64;
    if ss_h {
        let mvx = clip(
            mv[0] as i32,
            -(x + sc.pw as i32 - sc.px as i32 + 4) * 16,
            (sc.cols as i32 * 4 - x + sc.px as i32 + 3) * 16,
        );
        mx = scale_mv(mvx, sc.scale[0]) as i64
            + (scale_mv(x * 16, sc.scale[0]) as i64 & !15)
            + (scale_mv(x * 32, sc.scale[0]) as i64 & 15);
    } else {
        let mvx = clip(
            mv[0] as i32,
            -(x + sc.pw as i32 - sc.px as i32 + 4) * 8,
            (sc.cols as i32 * 8 - x + sc.px as i32 + 3) * 8,
        );
        mx = (scale_mv(mvx * 2, sc.scale[0]) + scale_mv(x * 16, sc.scale[0])) as i64;
    }
    if ss_v {
        let mvy = clip(
            mv[1] as i32,
            -(y + sc.ph as i32 - sc.py as i32 + 4) * 16,
            (sc.rows as i32 * 4 - y + sc.py as i32 + 3) * 16,
        );
        my = scale_mv(mvy, sc.scale[1]) as i64
            + (scale_mv(y * 16, sc.scale[1]) as i64 & !15)
            + (scale_mv(y * 32, sc.scale[1]) as i64 & 15);
    } else {
        let mvy = clip(
            mv[1] as i32,
            -(y + sc.ph as i32 - sc.py as i32 + 4) * 8,
            (sc.rows as i32 * 8 - y + sc.py as i32 + 3) * 8,
        );
        my = (scale_mv(mvy * 2, sc.scale[1]) + scale_mv(y * 16, sc.scale[1])) as i64;
    }
    let ref_x = mx >> 4;
    let ref_y = my >> 4;
    mx &= 15;
    my &= 15;
    let refbw_m1 = (((bw - 1) * sc.step[0] as usize) + mx as usize) >> 4;
    let refbh_m1 = (((bh - 1) * sc.step[1] as usize) + my as usize) >> 4;

    let need_emu = ref_x < 3
        || ref_y < 3
        || ref_x + 4 >= ref_w as i64 - refbw_m1 as i64
        || ref_y + 5 >= ref_h as i64 - refbh_m1 as i64;
    let src_off = if need_emu {
        0
    } else {
        ref_y as usize * ref_stride + ref_x as usize
    };
    let off = if need_emu {
        3 * EMU_STRIDE + 3
    } else {
        src_off
    };
    let stride = if need_emu { EMU_STRIDE } else { ref_stride };
    let filter_off = if filter_idx == 3 {
        off
    } else {
        off - 3 * stride - 3
    };

    // FFmpeg emulates and filters U before it emulates V; both planes share
    // one edge buffer, so the V emulation must not overwrite U's data first.
    if need_emu {
        let emu_w = refbw_m1 + 8;
        let emu_h = refbh_m1 + 8;
        let start_u = src_off.saturating_sub(3 * ref_stride + 3);
        emu_edge(
            emu_buf,
            EMU_STRIDE,
            &ref_u[start_u..],
            ref_stride,
            emu_w,
            emu_h,
            ref_x as isize - 3,
            ref_y as isize - 3,
            ref_w,
            ref_h,
        );
        scaled_filter(
            &mut dst_u[..(bh - 1) * dst_stride + bw],
            dst_stride,
            &emu_buf[filter_off..],
            stride,
            bw,
            bh,
            mx as i32,
            my as i32,
            sc.step[0],
            sc.step[1],
            filter_idx,
        );
        let start_v = src_off.saturating_sub(3 * ref_stride + 3);
        emu_edge(
            emu_buf,
            EMU_STRIDE,
            &ref_v[start_v..],
            ref_stride,
            emu_w,
            emu_h,
            ref_x as isize - 3,
            ref_y as isize - 3,
            ref_w,
            ref_h,
        );
        scaled_filter(
            &mut dst_v[..(bh - 1) * dst_stride + bw],
            dst_stride,
            &emu_buf[filter_off..],
            stride,
            bw,
            bh,
            mx as i32,
            my as i32,
            sc.step[0],
            sc.step[1],
            filter_idx,
        );
    } else {
        scaled_filter(
            &mut dst_u[..(bh - 1) * dst_stride + bw],
            dst_stride,
            &ref_u[filter_off..],
            stride,
            bw,
            bh,
            mx as i32,
            my as i32,
            sc.step[0],
            sc.step[1],
            filter_idx,
        );
        scaled_filter(
            &mut dst_v[..(bh - 1) * dst_stride + bw],
            dst_stride,
            &ref_v[filter_off..],
            stride,
            bw,
            bh,
            mx as i32,
            my as i32,
            sc.step[0],
            sc.step[1],
            filter_idx,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn emu_edge<P: Sample8>(
    dst: &mut [P],
    dst_stride: usize,
    src: &[P],
    src_stride: usize,
    block_w: usize,
    block_h: usize,
    src_x: isize,
    src_y: isize,
    frame_w: usize,
    frame_h: usize,
) {
    for y in 0..block_h {
        let sy = (src_y + y as isize).clamp(0, frame_h as isize - 1) as usize;
        for x in 0..block_w {
            let sx = (src_x + x as isize).clamp(0, frame_w as isize - 1) as usize;
            dst[y * dst_stride + x] = src[sy * src_stride + sx];
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn ref_scale(
    mvscale: &[[u16; 2]; 3],
    mvstep: &[[u8; 2]; 3],
    cur_w: usize,
    cur_h: usize,
    cols: usize,
    rows: usize,
    ri: usize,
    px: usize,
    py: usize,
    pw: usize,
    ph: usize,
) -> Option<RefScale> {
    if mvscale[ri][0] == 0 && mvscale[ri][1] == 0 {
        return None;
    }
    Some(RefScale {
        scale: mvscale[ri],
        step: mvstep[ri],
        cur_w,
        cur_h,
        cols,
        rows,
        px,
        py,
        pw,
        ph,
    })
}

/// Scaled variant of `mc::inter_pred`, mirroring the SCALED==1 branch of
/// FFmpeg's `vp9_mc_template.c`. Sub-8x8 blocks always use four 4x4 luma
/// sub-blocks in this path (matching FFmpeg/libvpx).
#[allow(clippy::too_many_arguments)]
pub fn inter_pred_scaled<P: McSample + PlaneSample>(
    y: &mut [P],
    u: &mut [P],
    v: &mut [P],
    y_stride: usize,
    uv_stride: usize,
    block: &BlockInfo,
    ref_slots: &[Option<Arc<RefFrame>>; 8],
    ref_idx: &[u8; 3],
    ss_h: bool,
    ss_v: bool,
    bit_depth: u8,
    mvscale: &[[u16; 2]; 3],
    mvstep: &[[u8; 2]; 3],
    cur_w: usize,
    cur_h: usize,
) {
    let bs = block.bs as usize;
    let bw4 = BWH_TAB[0][bs][0] as usize;
    let bh4 = BWH_TAB[0][bs][1] as usize;
    let bw = bw4 * 4;
    let bh = bh4 * 4;
    let col_px = block.col * 4;
    let row_px = block.row * 4;
    let cols = (cur_w + 7) >> 3;
    let rows = (cur_h + 7) >> 3;
    let uv_bw = BWH_TAB[ss_h as usize][bs][0] as usize * 4;
    let uv_bh = BWH_TAB[ss_v as usize][bs][1] as usize * 4;
    let uv_col = col_px >> ss_h as usize;
    let uv_row = row_px >> ss_v as usize;
    let filter = block.filter;

    let mut emu_buf = vec![P::from_i32(0); EMU_STRIDE * 160];
    let sub = bs > BlockSize::Bs8x8 as usize;

    for ri in 0..=if block.comp { 1 } else { 0 } {
        let slot = ref_idx[block.ref_frame[ri] as usize] as usize;
        let rf = match &ref_slots[slot] {
            Some(r) => r,
            None => return,
        };
        let sc = |px: usize, py: usize, pw: usize, ph: usize| {
            ref_scale(
                mvscale,
                mvstep,
                cur_w,
                cur_h,
                cols,
                rows,
                block.ref_frame[ri] as usize,
                px,
                py,
                pw,
                ph,
            )
        };
        let ref_y = P::plane_slice(&rf.fb.y).expect("reference luma plane sample type");
        let ref_u = P::plane_slice(&rf.fb.u).expect("reference U plane sample type");
        let ref_v = P::plane_slice(&rf.fb.v).expect("reference V plane sample type");
        let ref_uv_w = (rf.width as usize).div_ceil(1 << ss_h as usize);
        let ref_uv_h = (rf.height as usize).div_ceil(1 << ss_v as usize);

        // Destination for ref1 is a block-relative scratch buffer; ref0
        // writes at the block's absolute position in the frame.
        let (y_base, uv_base) = if ri == 0 {
            (row_px * y_stride + col_px, uv_row * uv_stride + uv_col)
        } else {
            (0, 0)
        };
        let mut tmp_y = vec![P::from_i32(0); y_stride * bh];
        let mut tmp_u = vec![P::from_i32(0); uv_stride * uv_bh];
        let mut tmp_v = vec![P::from_i32(0); uv_stride * uv_bh];
        let dy: &mut [P] = if ri == 0 { &mut y[..] } else { &mut tmp_y[..] };
        let du: &mut [P] = if ri == 0 { &mut u[..] } else { &mut tmp_u[..] };
        let dv: &mut [P] = if ri == 0 { &mut v[..] } else { &mut tmp_v[..] };

        if sub {
            // FFmpeg's scaled path always uses four 4x4 luma sub-blocks.
            for m in 0..4 {
                let sx = (m & 1) * 4;
                let sy = (m >> 1) * 4;
                let mv = block.mv[m][ri];
                let off = y_base + sy * y_stride + sx;
                scaled_luma(
                    &mut dy[off..],
                    y_stride,
                    ref_y,
                    rf.fb.y_stride,
                    rf.width as usize,
                    rf.height as usize,
                    row_px + sy,
                    col_px + sx,
                    &mv,
                    4,
                    4,
                    filter,
                    bit_depth,
                    &mut emu_buf,
                    sc(sx, sy, 8, 8).as_ref(),
                );
            }
            // libvpx averages all four luma MVs for 4:2:0 chroma.
            if ss_h && ss_v {
                let mv = rounded_div_mv_x4(
                    block.mv[0][ri],
                    block.mv[1][ri],
                    block.mv[2][ri],
                    block.mv[3][ri],
                );
                let off = uv_base;
                scaled_chroma(
                    &mut du[off..],
                    &mut dv[off..],
                    uv_stride,
                    ref_u,
                    ref_v,
                    rf.fb.uv_stride,
                    ref_uv_w,
                    ref_uv_h,
                    uv_row,
                    uv_col,
                    &mv,
                    4,
                    4,
                    filter,
                    bit_depth,
                    ss_h,
                    ss_v,
                    &mut emu_buf,
                    sc(0, 0, 4, 4).as_ref(),
                );
            } else {
                for m in 0..4 {
                    let sx = (m & 1) * (4 >> ss_h as usize);
                    let sy = (m >> 1) * (4 >> ss_v as usize);
                    let cw = 4 >> ss_h as usize;
                    let ch = 4 >> ss_v as usize;
                    let off = uv_base + sy * uv_stride + sx;
                    scaled_chroma(
                        &mut du[off..],
                        &mut dv[off..],
                        uv_stride,
                        ref_u,
                        ref_v,
                        rf.fb.uv_stride,
                        ref_uv_w,
                        ref_uv_h,
                        uv_row + sy,
                        uv_col + sx,
                        &block.mv[m][ri],
                        cw,
                        ch,
                        filter,
                        bit_depth,
                        ss_h,
                        ss_v,
                        &mut emu_buf,
                        sc(sx, sy, 4, 4).as_ref(),
                    );
                }
            }
        } else {
            scaled_luma(
                &mut dy[y_base..],
                y_stride,
                ref_y,
                rf.fb.y_stride,
                rf.width as usize,
                rf.height as usize,
                row_px,
                col_px,
                &block.mv[0][ri],
                bw,
                bh,
                filter,
                bit_depth,
                &mut emu_buf,
                sc(0, 0, bw, bh).as_ref(),
            );
            scaled_chroma(
                &mut du[uv_base..],
                &mut dv[uv_base..],
                uv_stride,
                ref_u,
                ref_v,
                rf.fb.uv_stride,
                ref_uv_w,
                ref_uv_h,
                uv_row,
                uv_col,
                &block.mv[0][ri],
                uv_bw,
                uv_bh,
                filter,
                bit_depth,
                ss_h,
                ss_v,
                &mut emu_buf,
                sc(0, 0, uv_bw, uv_bh).as_ref(),
            );
        }

        if ri == 1 {
            avg_block(&mut y[y_base..], y_stride, &tmp_y, y_stride, bw, bh);
            avg_block(
                &mut u[uv_base..],
                uv_stride,
                &tmp_u,
                uv_stride,
                uv_bw,
                uv_bh,
            );
            avg_block(
                &mut v[uv_base..],
                uv_stride,
                &tmp_v,
                uv_stride,
                uv_bw,
                uv_bh,
            );
        }
    }
}
