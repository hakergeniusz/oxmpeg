//! Inter prediction for the VP9 encoder: motion compensation from the
//! reference frame, MV syntax writing and an MV search.
//!
//! The motion-compensation calls are the decoder's own `mc_luma` / `mc_chroma`
//! kernels, and the MV prediction is the decoder's `find_ref_mvs`, so the
//! closed loop can never drift from what a decoder will do with the emitted
//! bitstream.

use oxmpeg_codec_vp9::data::{BWH_TAB, MV_CLASS_TREE, MV_FP_TREE, MV_JOINT_TREE};
use oxmpeg_codec_vp9::mc::{mc_chroma, mc_luma};
use oxmpeg_codec_vp9::prob::CountContext;
use oxmpeg_codec_vp9::types::{BlockSize, MvCompProbs, ProbContext};

use crate::bool_encoder::BoolEncoder;
use crate::residual::{ReconFrame, SourceFrame};
use crate::tile::tree_path;

/// Largest block edge in pixels (64x64 superblock).
const MAX_BLOCK_PX: usize = 64;
/// Stride of the scratch buffers used by the MV search.
const SCRATCH_STRIDE: usize = 64;
/// Edge-emulation buffer size the decoder's MC kernels expect.
const EMU_LEN: usize = 160 * 80;

/// Write `target` through `tree` with one probability per tree node.
fn write_tree(be: &mut BoolEncoder, tree: &[[i8; 2]], target: i8, probs: &[u8]) {
    for (node, bit) in tree_path(tree, target) {
        be.put(bit, probs[node]);
    }
}

/// Write one MV component difference `r` (`mv - pmv`, wrapping) exactly as
/// `read_mv_component` would read it back.
///
/// The decoder codes `n = |r| - 1`: class 0 covers 0..15 with a class0 bit, a
/// 3-valued fractional tree and the high-precision bit; class `c` covers
/// `[8 << c, 8 << (c + 1))` with `c` magnitude bits, the same fractional tree
/// and the high-precision bit.
fn write_mv_component(
    be: &mut BoolEncoder,
    r: i16,
    p: &MvCompProbs,
    hp: bool,
    mut counts: Option<&mut oxmpeg_codec_vp9::prob::MvCompCounts>,
) {
    let sign = r < 0;
    let mag = i32::from(r).unsigned_abs();
    let n = mag - 1;
    be.put(sign, p.sign);
    if let Some(c) = counts.as_deref_mut() {
        c.sign[usize::from(sign)] += 1;
    }
    if n < 16 {
        write_tree(be, &MV_CLASS_TREE, 0, &p.classes);
        if let Some(c) = counts.as_deref_mut() {
            c.classes[0] += 1;
        }
        let class0 = n >> 3;
        be.put(class0 != 0, p.class0);
        if let Some(c) = counts.as_deref_mut() {
            c.class0[class0 as usize] += 1;
        }
        let fp = ((n >> 1) & 3) as i8;
        write_tree(be, &MV_FP_TREE, fp, &p.class0_fp[class0 as usize]);
        if let Some(c) = counts.as_deref_mut() {
            c.class0_fp[class0 as usize][fp as usize] += 1;
        }
        if hp {
            let bit = n & 1 != 0;
            be.put(bit, p.class0_hp);
            if let Some(c) = counts.as_deref_mut() {
                c.class0_hp[usize::from(bit)] += 1;
            }
        } else if let Some(c) = counts.as_deref_mut() {
            // Matches the decoder (and libvpx): the inferred hp bit counts as 1.
            c.class0_hp[1] += 1;
        }
    } else {
        let c = (31 - n.leading_zeros()) as usize - 3;
        write_tree(be, &MV_CLASS_TREE, c as i8, &p.classes);
        if let Some(cn) = counts.as_deref_mut() {
            cn.classes[c] += 1;
        }
        // The decoder assembles `bits << 3 | fp << 1 | hp`; split n the same
        // way so it reads back exactly.
        let mantissa = n - (8 << c);
        let mag_bits = mantissa >> 3;
        for m in 0..c {
            let bit = (mag_bits >> m) & 1 != 0;
            be.put(bit, p.bits[m]);
            if let Some(cn) = counts.as_deref_mut() {
                cn.bits[m][usize::from(bit)] += 1;
            }
        }
        let fp = ((mantissa >> 1) & 3) as i8;
        write_tree(be, &MV_FP_TREE, fp, &p.fp);
        if let Some(cn) = counts.as_deref_mut() {
            cn.fp[fp as usize] += 1;
        }
        if hp {
            let bit = mantissa & 1 != 0;
            be.put(bit, p.hp);
            if let Some(cn) = counts.as_deref_mut() {
                cn.hp[usize::from(bit)] += 1;
            }
        } else if let Some(cn) = counts {
            cn.hp[1] += 1;
        }
    }
}

/// Whether the decoder codes MV components at high precision for this
/// prediction: only when enabled and both predicted components are small
/// (`hp0` in `fill_mv`). Otherwise the prediction is rounded and the hp bits
/// are inferred, so the writer must omit them too.
pub(crate) fn hp_for_pmv(high_precision_mv: bool, pmv: [i16; 2]) -> bool {
    high_precision_mv && pmv[0].abs() < 64 && pmv[1].abs() < 64
}

/// Write a NEWMV block's MV difference: the joint tree, then one component per
/// non-zero axis (vertical first, matching the decoder).
pub(crate) fn write_mv(
    be: &mut BoolEncoder,
    mv: [i16; 2],
    pmv: [i16; 2],
    prob: &ProbContext,
    high_precision_mv: bool,
    mut counts: Option<&mut CountContext>,
) {
    let hp = hp_for_pmv(high_precision_mv, pmv);
    let rx = mv[0].wrapping_sub(pmv[0]);
    let ry = mv[1].wrapping_sub(pmv[1]);
    // Joint value bits: 1 = horizontal (x) non-zero, 2 = vertical (y).
    let joint = u8::from(rx != 0) | (u8::from(ry != 0) << 1);
    write_tree(be, &MV_JOINT_TREE, joint as i8, &prob.mv_joint);
    if let Some(c) = counts.as_deref_mut() {
        c.mv_joint[joint as usize] += 1;
    }
    if ry != 0 {
        let mc = counts.as_deref_mut().map(|c| &mut c.mv_comp[0]);
        write_mv_component(be, ry, &prob.mv_comp[0], hp, mc);
    }
    if rx != 0 {
        let mc = counts.map(|c| &mut c.mv_comp[1]);
        write_mv_component(be, rx, &prob.mv_comp[1], hp, mc);
    }
}

/// Nudge a target MV so every non-zero component difference is representable
/// when the hp bit is inferred: the decoder forces the low bit of `n` to 1, so
/// `|r| = n + 1` is always even. Without this the decoder would reconstruct a
/// different MV than the search chose.
pub(crate) fn adjust_mv_for_hp(mv: [i16; 2], pmv: [i16; 2], high_precision_mv: bool) -> [i16; 2] {
    if hp_for_pmv(high_precision_mv, pmv) {
        return mv;
    }
    let mut out = mv;
    for k in 0..2 {
        let r = out[k].wrapping_sub(pmv[k]);
        if r != 0 && r & 1 != 0 {
            out[k] = out[k].wrapping_add(if r > 0 { -1 } else { 1 });
        }
    }
    out
}

/// Round an MV component to the nearest even value (half-pel) the way the
/// decoder's `round_mv_comp` does when high precision is off or the MV is
/// large.
pub(crate) fn round_mv_comp(v: i16) -> i16 {
    if v & 1 != 0 {
        if v < 0 { v + 1 } else { v - 1 }
    } else {
        v
    }
}

/// Block extent in pixels for the MC kernels: the full block, not clipped at
/// the frame edge (the kernels emulate the edges themselves).
fn block_px(bs: BlockSize) -> (usize, usize) {
    (
        BWH_TAB[0][bs as usize][0] as usize * 4,
        BWH_TAB[0][bs as usize][1] as usize * 4,
    )
}

/// Motion-compensate one block from `reference` into `recon` at its frame
/// position, luma and chroma, single reference.
// The arguments are the block geometry, the two frames and the filter - the
// same set the decoder's MC call takes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_block(
    recon: &mut ReconFrame,
    reference: &ReconFrame,
    src: &SourceFrame<'_>,
    row: usize,
    col: usize,
    bs: BlockSize,
    mv: [i16; 2],
    filter: u8,
) {
    let (bw, bh) = block_px(bs);
    let col_px = col * 4;
    let row_px = row * 4;
    let mut emu = vec![0u8; EMU_LEN];

    let off = row_px * recon.y.stride + col_px;
    mc_luma(
        &mut recon.y.data[off..],
        recon.y.stride,
        &reference.y.data,
        reference.y.stride,
        src.width,
        src.height,
        row_px,
        col_px,
        &mv,
        bw,
        bh,
        filter,
        8,
        &mut emu,
    );

    let uv_bw = BWH_TAB[1][bs as usize][0] as usize * 4;
    let uv_bh = BWH_TAB[1][bs as usize][1] as usize * 4;
    let uv_col = col_px >> 1;
    let uv_row = row_px >> 1;
    let uv_off = uv_row * recon.u.stride + uv_col;
    mc_chroma(
        &mut recon.u.data[uv_off..],
        &mut recon.v.data[uv_off..],
        recon.u.stride,
        &reference.u.data,
        &reference.v.data,
        reference.u.stride,
        src.uv_width,
        src.uv_height,
        uv_row,
        uv_col,
        &mv,
        uv_bw,
        uv_bh,
        filter,
        8,
        true,
        true,
        &mut emu,
    );
}

/// Squared error of the luma prediction for `mv` against the visible part of
/// the source block.
fn luma_sse(
    reference: &ReconFrame,
    src: &SourceFrame<'_>,
    row: usize,
    col: usize,
    bs: BlockSize,
    mv: [i16; 2],
) -> u64 {
    let (bw, bh) = block_px(bs);
    let col_px = col * 4;
    let row_px = row * 4;
    let mut emu = vec![0u8; EMU_LEN];
    let mut pred = vec![0u8; SCRATCH_STRIDE * MAX_BLOCK_PX];
    mc_luma(
        &mut pred,
        SCRATCH_STRIDE,
        &reference.y.data,
        reference.y.stride,
        src.width,
        src.height,
        row_px,
        col_px,
        &mv,
        bw,
        bh,
        1, // 8-tap regular
        8,
        &mut emu,
    );

    let w = bw.min(src.width.saturating_sub(col_px));
    let h = bh.min(src.height.saturating_sub(row_px));
    let mut sse = 0u64;
    for y in 0..h {
        let p = &pred[y * SCRATCH_STRIDE..y * SCRATCH_STRIDE + w];
        let s = &src.y[(row_px + y) * src.y_stride + col_px..][..w];
        for (&a, &b) in p.iter().zip(s) {
            let d = i32::from(a) - i32::from(b);
            sse += (d * d) as u64;
        }
    }
    sse
}

/// Search an MV around `center` (1/8-pel units) minimising luma prediction
/// SSE: integer-pel square search, then quarter, half and eighth-pel
/// refinement with a repeat-until-no-improvement descent.
pub(crate) fn search_mv(
    reference: &ReconFrame,
    src: &SourceFrame<'_>,
    row: usize,
    col: usize,
    bs: BlockSize,
    center: [i16; 2],
) -> [i16; 2] {
    let mut best = center;
    let mut best_sse = luma_sse(reference, src, row, col, bs, best);
    for step in [8i16, 4, 2, 1] {
        loop {
            let mut improved = false;
            for dy in [-step, 0, step] {
                for dx in [-step, 0, step] {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let cand = [best[0].saturating_add(dx), best[1].saturating_add(dy)];
                    let sse = luma_sse(reference, src, row, col, bs, cand);
                    if sse < best_sse {
                        best_sse = sse;
                        best = cand;
                        improved = true;
                    }
                }
            }
            if !improved {
                break;
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_codec_vp9::bool_decoder::BoolDecoder;
    use oxmpeg_codec_vp9::header::default_prob_context;
    use oxmpeg_codec_vp9::mvs::read_mv_component;
    use oxmpeg_codec_vp9::prob::MvCompCounts;

    /// Every MV component the writer can emit must read back exactly.
    #[test]
    fn mv_components_roundtrip_through_the_decoder() {
        let probs = default_prob_context();
        let mut values: Vec<i16> = Vec::new();
        for n in 1..=400i32 {
            values.push(n as i16);
            values.push(-(n as i16));
        }
        for hp in [true, false] {
            let mut be = BoolEncoder::new();
            let mut coded = Vec::new();
            for &r in &values {
                // With hp off only even magnitudes are representable.
                if !hp && r.unsigned_abs() & 1 != 0 {
                    continue;
                }
                write_mv_component(&mut be, r, &probs.mv_comp[0], hp, None);
                coded.push(r);
            }
            let data = be.finish();
            let mut bd = BoolDecoder::new(&data).expect("stream");
            assert!(!bd.get_prob(128), "marker bit");
            let mut counts = MvCompCounts::default();
            for &r in &coded {
                let got = read_mv_component(&mut bd, &probs.mv_comp[0], &mut counts, hp);
                assert_eq!(got, r, "hp={hp}");
            }
        }
    }

    /// A full NEWMV pair (joint tree plus both components) roundtrips when the
    /// hp bit is coded, and the hp-less form only codes odd differences.
    #[test]
    fn mv_pairs_roundtrip_through_the_decoder() {
        let probs = default_prob_context();
        for (mv, pmv) in [
            ([80i16, -64], [74i16, -54]),
            ([74, -54], [74, -54]),
            ([-9, 33], [3, 3]),
            ([130, -130], [0, 0]),
        ] {
            let hp = hp_for_pmv(true, pmv);
            let mv = adjust_mv_for_hp(mv, pmv, true);
            let mut be = BoolEncoder::new();
            write_mv(&mut be, mv, pmv, &probs, true, None);
            let data = be.finish();
            let mut bd = BoolDecoder::new(&data).expect("stream");
            assert!(!bd.get_prob(128), "marker bit");
            let mut counts_y = MvCompCounts::default();
            let mut counts_x = MvCompCounts::default();
            let j = bd.get_tree(&MV_JOINT_TREE, &probs.mv_joint) as usize;
            let mut got = pmv;
            if j >= 2 {
                got[1] = got[1].wrapping_add(read_mv_component(
                    &mut bd,
                    &probs.mv_comp[0],
                    &mut counts_y,
                    hp,
                ));
            }
            if j & 1 != 0 {
                got[0] = got[0].wrapping_add(read_mv_component(
                    &mut bd,
                    &probs.mv_comp[1],
                    &mut counts_x,
                    hp,
                ));
            }
            assert_eq!(got, mv, "mv={mv:?} pmv={pmv:?} hp={hp}");
        }
    }
}
