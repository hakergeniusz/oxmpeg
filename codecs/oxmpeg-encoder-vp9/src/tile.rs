//! VP9 tile writer: the superblock loop for an intra keyframe.
//!
//! Mirrors the keyframe path of `decode_sb` / `decode_block` in
//! `oxmpeg-codec-vp9/src/block.rs`, including the above-row / left-column
//! neighbour context bookkeeping and the partition rules at the frame edges,
//! so the decoder derives exactly the probabilities used here.
//!
//! Superblocks are coded with 4x4 transforms. Every partition node is searched
//! (NONE / H / V / SPLIT where the decoder allows them) with a Lagrangian
//! cost of reconstructed SSE plus ideal entropy bits; the chosen plan is then
//! re-coded exactly. A leaf block's luma and chroma intra modes are searched
//! over all ten bitstream modes, and the residual is transformed, quantised
//! and reconstructed in a closed loop.

use oxmpeg_codec_vp9::context::{AboveContext, LeftContext};
use oxmpeg_codec_vp9::data::{
    BWH_TAB, DEFAULT_COEF_PROBS, INTRA_TXFM_TYPE, INTRAMODE_TREE, KF_PARTITION_PROBS,
    KF_UV_MODE_PROBS, KF_Y_MODE_PROBS,
};
use oxmpeg_codec_vp9::header::default_prob_context;
use oxmpeg_codec_vp9::quant::get_ac_quant;
use oxmpeg_codec_vp9::types::{BlockPartition, BlockSize, IntraMode};

use crate::bool_encoder::BoolEncoder;
use crate::coeff::{scan_4x4, write_coeffs_block};
use crate::residual::{ReconFrame, SourceFrame, choose_luma_mode, choose_uv_mode, process_block};

/// Per-block-size partition context values written by `update_ctx`.
///
/// Mirrors `LEFT_PARTITION_CTX` / `ABOVE_PARTITION_CTX` in block.rs
/// (vp9block.c `left_ctx` / `above_ctx`).
const LEFT_PARTITION_CTX: [u8; 13] = [
    0x0, 0x8, 0x0, 0x8, 0xc, 0x8, 0xc, 0xe, 0xc, 0xe, 0xf, 0xe, 0xf,
];
const ABOVE_PARTITION_CTX: [u8; 13] = [
    0x0, 0x0, 0x8, 0x8, 0x8, 0xc, 0xc, 0xc, 0xe, 0xe, 0xe, 0xf, 0xf,
];

/// Result of coding one tile.
pub(crate) struct TileResult {
    /// Tile payload (boolean-coded).
    pub data: Vec<u8>,
    /// Reconstructed reference frame the encoder predicted from. Only the
    /// closed-loop test reads it; the bitstream path ignores it.
    #[cfg_attr(not(test), allow(dead_code))]
    pub recon: ReconFrame,
}

/// Mutable per-frame coding state carried through the partition recursion.
#[derive(Clone)]
struct TileState {
    be: BoolEncoder,
    above: AboveContext,
    left: LeftContext,
    recon: ReconFrame,
}

/// Immutable frame parameters shared by every block.
struct FrameParams<'a> {
    src: SourceFrame<'a>,
    qp: u8,
    cols_4x4: usize,
    rows_4x4: usize,
    skip_probs: [u8; 3],
    /// Distortion per bit for the partition search (`0.85 * ac_q^2`).
    lambda: f64,
}

/// Write the tile bitstream for one keyframe.
pub(crate) fn write_tile(width: u32, height: u32, qp: u8, src: &SourceFrame<'_>) -> TileResult {
    // Same geometry as `TileDecodeContext::new` in the decoder.
    let cols_4x4 = width.div_ceil(8) as usize * 2;
    let rows_4x4 = height.div_ceil(8) as usize * 2;
    let sb_cols = cols_4x4.div_ceil(16);
    let sb_rows = rows_4x4.div_ceil(16);

    let mut above = AboveContext::new(cols_4x4, sb_cols);
    above.reset(true);
    let mut st = TileState {
        // `BoolEncoder::new` writes the priming bit, which is the tile marker.
        be: BoolEncoder::new(),
        above,
        left: LeftContext::new(),
        recon: ReconFrame::new(width, height),
    };
    let fp = FrameParams {
        src: *src,
        qp,
        cols_4x4,
        rows_4x4,
        // Keyframes keep the default probability context; only the skip
        // probabilities are read in the tile for a skipped block.
        skip_probs: default_prob_context().skip,
        lambda: 0.85 * f64::from(get_ac_quant(qp, 0, 8)).powi(2),
    };

    for sb_row in 0..sb_rows {
        st.left.reset(true);
        for sb_col in 0..sb_cols {
            let base = st.clone();
            let (plan, _) = plan_sb(&mut st, &fp, sb_row * 16, sb_col * 16, 0);
            // The search ran with cheap block coding; re-code the chosen
            // plan for real so every leaf gets the full mode search.
            st = base;
            emit_sb(&mut st, &fp, sb_row * 16, sb_col * 16, 0, &plan);
        }
    }
    TileResult {
        data: st.be.finish(),
        recon: st.recon,
    }
}

/// Walk `tree` from the root to `target` and return
/// `(tree node, branch bit)` pairs along the path.
///
/// The node index matters: probability tables are indexed by tree node, and
/// some paths skip nodes (HOR_UP visits 0,1,2,3,6,7,8).
fn tree_path(tree: &[[i8; 2]], target: i8) -> Vec<(usize, bool)> {
    fn walk(tree: &[[i8; 2]], node: usize, target: i8, path: &mut Vec<(usize, bool)>) -> bool {
        for branch in 0..2 {
            let next = tree[node][branch];
            path.push((node, branch == 1));
            if next == -target {
                return true;
            }
            if next > 0 && walk(tree, next as usize, target, path) {
                return true;
            }
            path.pop();
        }
        false
    }
    let mut path = Vec::new();
    assert!(
        walk(tree, 0, target, &mut path),
        "mode {target} not in tree"
    );
    path
}

/// Write one intra mode through `tree` using `probs` per tree node.
fn write_intra_mode(be: &mut BoolEncoder, mode: IntraMode, probs: &[u8; 9]) {
    for (node, bit) in tree_path(&INTRAMODE_TREE, mode as i8) {
        be.put(bit, probs[node]);
    }
}

/// Derive the block size from partition level and partition type
/// (`bl * 3 + bp` in vp9block.c).
fn bs_from_bl_bp(bl: usize, bp: usize) -> BlockSize {
    BlockSize::try_from((bl * 3 + bp) as u8).expect("valid block size")
}

/// Accumulated cost of coding a subtree: distortion plus entropy bits.
#[derive(Clone, Copy, Default)]
struct Cost {
    /// Sum of squared errors over reconstructed pixels.
    sse: u64,
    /// Ideal entropy bits (`BoolEncoder::bits` delta).
    bits: f64,
}

impl Cost {
    /// Lagrangian rate-distortion cost.
    fn rd(self, lambda: f64) -> f64 {
        self.sse as f64 + lambda * self.bits
    }

    /// Sum of two costs.
    fn merge(self, other: Self) -> Self {
        Self {
            sse: self.sse + other.sse,
            bits: self.bits + other.bits,
        }
    }
}

/// Partition structure chosen for one subtree.
enum Plan {
    /// Leaf blocks coded with this partition type (NONE, H or V).
    Blocks(BlockPartition),
    /// Sub-blocks, in decoder coding order.
    Split(Vec<Plan>),
}

/// Partition context index and probability table for one node.
///
/// Mirrors the context derivation at the top of `decode_sb`.
fn partition_p(st: &TileState, row: usize, col: usize, bl: usize) -> (usize, [u8; 3]) {
    let row7 = (row >> 1) & 7;
    let above_bit = if col < st.above.partition.len() {
        (st.above.partition[col] >> (3 - bl as u8)) & 1
    } else {
        0
    };
    let left_bit = (st.left.partition[row7] >> (3 - bl as u8)) & 1;
    let c = (above_bit | (left_bit << 1)) as usize;
    (c, KF_PARTITION_PROBS[bl][c])
}

/// Write the partition tree bits for a fully-inside node.
fn write_partition(be: &mut BoolEncoder, p: &[u8; 3], bp: BlockPartition) {
    match bp {
        BlockPartition::None => be.put(false, p[0]),
        BlockPartition::H => {
            be.put(true, p[0]);
            be.put(false, p[1]);
        }
        BlockPartition::V => {
            be.put(true, p[0]);
            be.put(true, p[1]);
            be.put(false, p[2]);
        }
        BlockPartition::Split => {
            be.put(true, p[0]);
            be.put(true, p[1]);
            be.put(true, p[2]);
        }
    }
}

/// Code the leaf blocks of a H/V/NONE partition and return the cost.
fn write_partition_blocks(
    st: &mut TileState,
    fp: &FrameParams<'_>,
    row: usize,
    col: usize,
    bl: usize,
    bp: BlockPartition,
    cheap: bool,
) -> Cost {
    let hbs = 8 >> bl;
    let bs = bs_from_bl_bp(bl, bp as usize);
    let mut cost = write_block(st, fp, row, col, bs, cheap);
    // At a row/column overhang the decoder codes only the half block that
    // still intersects the frame.
    if bp == BlockPartition::H && row + hbs < fp.rows_4x4 {
        cost = cost.merge(write_block(st, fp, row + hbs, col, bs, cheap));
    } else if bp == BlockPartition::V && col + hbs < fp.cols_4x4 {
        cost = cost.merge(write_block(st, fp, row, col + hbs, bs, cheap));
    }
    cost
}

/// Search one node of the partition tree and commit the cheapest choice to
/// `st`, returning the plan and its (approximate) cost.
///
/// `bl` is the block level (0 = 64x64). At frame edges the decoder drops
/// branches that cannot fit, so the search follows the same path and only
/// considers partitions the decoder can read.
fn plan_sb(
    st: &mut TileState,
    fp: &FrameParams<'_>,
    row: usize,
    col: usize,
    bl: usize,
) -> (Plan, Cost) {
    let hbs = 8 >> bl;
    let (_, p) = partition_p(st, row, col, bl);
    let cols = fp.cols_4x4;
    let rows = fp.rows_4x4;

    if bl == 3 {
        // 8x8 is the leaf level: always a full partition tree, always NONE.
        st.be.put(false, p[0]);
        let cost = write_block(st, fp, row, col, bs_from_bl_bp(bl, 0), true);
        return (Plan::Blocks(BlockPartition::None), cost);
    }

    // Candidate partitions and the child coordinates each one covers.
    let (candidates, split_children): (Vec<BlockPartition>, Vec<(usize, usize)>) =
        if col + hbs < cols && row + hbs < rows {
            (
                vec![
                    BlockPartition::None,
                    BlockPartition::H,
                    BlockPartition::V,
                    BlockPartition::Split,
                ],
                vec![
                    (row, col),
                    (row, col + hbs),
                    (row + hbs, col),
                    (row + hbs, col + hbs),
                ],
            )
        } else if col + hbs < cols {
            (
                vec![BlockPartition::H, BlockPartition::Split],
                vec![(row, col), (row, col + hbs)],
            )
        } else if row + hbs < rows {
            (
                vec![BlockPartition::V, BlockPartition::Split],
                vec![(row, col), (row + hbs, col)],
            )
        } else {
            // Corner: SPLIT is forced and only the top-left child exists.
            let (plan, cost) = plan_sb(st, fp, row, col, bl + 1);
            return (Plan::Split(vec![plan]), cost);
        };

    let mut best: Option<(Plan, Cost, TileState)> = None;
    for bp in candidates {
        let mut trial = st.clone();
        // Edge overhang nodes read a single bit (p[1] or p[2]), not the tree.
        if col + hbs < cols && row + hbs < rows {
            write_partition(&mut trial.be, &p, bp);
        } else if col + hbs < cols {
            trial.be.put(bp == BlockPartition::Split, p[1]);
        } else {
            trial.be.put(bp == BlockPartition::Split, p[2]);
        }
        let (plan, cost) = if bp == BlockPartition::Split {
            let mut total = Cost::default();
            let mut plans = Vec::with_capacity(split_children.len());
            for &(r, c) in &split_children {
                let (plan, child) = plan_sb(&mut trial, fp, r, c, bl + 1);
                plans.push(plan);
                total = total.merge(child);
            }
            (Plan::Split(plans), total)
        } else {
            let cost = write_partition_blocks(&mut trial, fp, row, col, bl, bp, true);
            (Plan::Blocks(bp), cost)
        };
        let better = match &best {
            None => true,
            Some((_, incumbent, _)) => cost.rd(fp.lambda) < incumbent.rd(fp.lambda),
        };
        if better {
            best = Some((plan, cost, trial));
        }
    }
    let (plan, cost, state) = best.expect("at least one partition candidate");
    *st = state;
    (plan, cost)
}

/// Emit a chosen partition plan, coding every leaf with the full mode search.
fn emit_sb(
    st: &mut TileState,
    fp: &FrameParams<'_>,
    row: usize,
    col: usize,
    bl: usize,
    plan: &Plan,
) -> Cost {
    let hbs = 8 >> bl;
    let (_, p) = partition_p(st, row, col, bl);
    let cols = fp.cols_4x4;
    let rows = fp.rows_4x4;

    if bl == 3 {
        st.be.put(false, p[0]);
        return write_block(st, fp, row, col, bs_from_bl_bp(bl, 0), false);
    }

    match plan {
        Plan::Blocks(bp) => {
            if col + hbs < cols && row + hbs < rows {
                write_partition(&mut st.be, &p, *bp);
            } else if col + hbs < cols {
                st.be.put(false, p[1]);
            } else {
                st.be.put(false, p[2]);
            }
            write_partition_blocks(st, fp, row, col, bl, *bp, false)
        }
        Plan::Split(children) => {
            if col + hbs < cols && row + hbs < rows {
                write_partition(&mut st.be, &p, BlockPartition::Split);
            } else if col + hbs < cols {
                st.be.put(true, p[1]);
            } else if row + hbs < rows {
                st.be.put(true, p[2]);
            }
            // Corner nodes write no partition bit at all.
            let coords: Vec<(usize, usize)> = if col + hbs < cols && row + hbs < rows {
                vec![
                    (row, col),
                    (row, col + hbs),
                    (row + hbs, col),
                    (row + hbs, col + hbs),
                ]
            } else if col + hbs < cols {
                vec![(row, col), (row, col + hbs)]
            } else if row + hbs < rows {
                vec![(row, col), (row + hbs, col)]
            } else {
                vec![(row, col)]
            };
            let mut total = Cost::default();
            for (child, &(r, c)) in children.iter().zip(&coords) {
                total = total.merge(emit_sb(st, fp, r, c, bl + 1, child));
            }
            total
        }
    }
}

/// Zero the coefficient neighbour context for a skipped block.
///
/// Mirrors `zero_nnz_ctx` in block.rs (`SPLAT_ZERO_YUV` in vp9block.c) for
/// 4:2:0.
fn zero_nnz_ctx(st: &mut TileState, bs: BlockSize, col: usize, row: usize) {
    let w4 = BWH_TAB[1][bs as usize][0] as usize; // 8x8 units
    let h4 = BWH_TAB[1][bs as usize][1] as usize;

    let base_a = col;
    let end_a = (base_a + w4 * 2).min(st.above.coef[0].len());
    if base_a < end_a {
        st.above.coef[0][base_a..end_a].fill(0);
    }

    let base_l = row & 15;
    let end_l = (base_l + h4 * 2).min(16);
    if base_l < end_l {
        st.left.coef[0][base_l..end_l].fill(0);
    }

    let uv_col = col >> 1;
    let uv_row = (row & 15) >> 1;
    for pl in 1..3usize {
        let end_ua = (uv_col + w4).min(st.above.coef[pl].len());
        if uv_col < end_ua {
            st.above.coef[pl][uv_col..end_ua].fill(0);
        }
        let end_ul = (uv_row + h4).min(16);
        if uv_row < end_ul {
            st.left.coef[pl][uv_row..end_ul].fill(0);
        }
    }
}

/// Neighbour-context bookkeeping shared by the luma and chroma token loops.
struct NnzCtx<'a> {
    above: &'a mut [u8],
    left: &'a mut [u8],
}

impl NnzCtx<'_> {
    /// Initial neighbour context for coefficient 0 of the next block.
    fn nnz(&self, x_off: usize, y_off: usize) -> usize {
        usize::from(self.above[x_off]) + usize::from(self.left[y_off])
    }

    /// Record whether the coded block had any non-zero coefficient.
    fn update(&mut self, x_off: usize, y_off: usize, nonzero: bool) {
        let v = u8::from(nonzero);
        self.above[x_off] = v;
        self.left[y_off] = v;
    }
}

/// Write one block's luma coefficient blocks.
fn write_coef_luma(
    st: &mut TileState,
    coefs: &[[i32; 16]],
    mode: IntraMode,
    col: usize,
    row: usize,
    end_x: usize,
    end_y: usize,
) {
    let p = &DEFAULT_COEF_PROBS[0][0][0];
    let (scan, nb) = scan_4x4(INTRA_TXFM_TYPE[mode as usize] as usize);

    let above_base = col;
    let left_base = row & 15;
    let above_len = end_x.min(st.above.coef[0].len().saturating_sub(above_base));
    let left_len = end_y.min(16 - left_base.min(16));
    let mut ctx = NnzCtx {
        above: &mut st.above.coef[0][above_base..above_base + above_len],
        left: &mut st.left.coef[0][left_base..left_base + left_len],
    };

    for y_off in 0..end_y {
        for x_off in 0..end_x {
            let idx = y_off * end_x + x_off;
            let nnz = ctx.nnz(x_off, y_off);
            let eob = write_coeffs_block(&mut st.be, &coefs[idx], p, nnz, scan, nb);
            ctx.update(x_off, y_off, eob > 0);
        }
    }
}

/// Write one chroma plane's coefficient blocks.
fn write_coef_chroma(
    st: &mut TileState,
    plane: usize,
    coefs: &[[i32; 16]],
    col: usize,
    row: usize,
    end_x: usize,
    end_y: usize,
) {
    let p = &DEFAULT_COEF_PROBS[0][1][0];
    let (scan, nb) = scan_4x4(0);

    let above_base = col >> 1;
    let left_base = (row & 15) >> 1;
    let above_len = end_x.min(st.above.coef[plane].len().saturating_sub(above_base));
    let left_len = end_y.min(16 - left_base.min(16));
    let mut ctx = NnzCtx {
        above: &mut st.above.coef[plane][above_base..above_base + above_len],
        left: &mut st.left.coef[plane][left_base..left_base + left_len],
    };

    for y_off in 0..end_y {
        for x_off in 0..end_x {
            let idx = y_off * end_x + x_off;
            let nnz = ctx.nnz(x_off, y_off);
            let eob = write_coeffs_block(&mut st.be, &coefs[idx], p, nnz, scan, nb);
            ctx.update(x_off, y_off, eob > 0);
        }
    }
}

/// Code one leaf block: skip flag, modes, coefficients and context updates.
///
/// With `cheap` the mode search only ranks predictions; otherwise the best
/// few modes are fully coded and compared by reconstructed SSE. Returns the
/// block's distortion and written bits.
fn write_block(
    st: &mut TileState,
    fp: &FrameParams<'_>,
    row: usize,
    col: usize,
    bs: BlockSize,
    cheap: bool,
) -> Cost {
    let bits_before = st.be.bits();
    let row7 = (row >> 1) & 7;
    let end_x = (BWH_TAB[1][bs as usize][0] as usize * 2).min(fp.cols_4x4.saturating_sub(col));
    let end_y = (BWH_TAB[1][bs as usize][1] as usize * 2).min(fp.rows_4x4.saturating_sub(row));

    // --- residual first: the skip flag says whether anything was coded ---
    let (mode, uv_mode) = if end_x == 0 || end_y == 0 {
        (IntraMode::DcPred, IntraMode::DcPred)
    } else {
        // Luma first: the chroma mode's probability context depends on it.
        let mode = choose_luma_mode(&mut st.recon, &fp.src, row, col, bs, fp.qp, !cheap);
        let uv_mode = choose_uv_mode(&mut st.recon, &fp.src, row, col, bs, fp.qp, !cheap);
        (mode, uv_mode)
    };
    let (coefs, sse) = process_block(
        &mut st.recon,
        &fp.src,
        row,
        col,
        bs,
        mode,
        uv_mode,
        fp.qp,
        true,
    );
    let skip = coefs.is_empty();

    // --- skip flag ---
    let skip_c = (usize::from(st.left.skip[row7])
        + usize::from(st.above.skip.get(col).copied().unwrap_or(0)))
    .min(2);
    st.be.put(skip, fp.skip_probs[skip_c]);

    // --- intra modes ---
    let a = (st.above.y_mode.get(col * 2).copied().unwrap_or(2) as usize).min(9);
    let l = (st.left.y_mode[row7 * 2] as usize).min(9);
    write_intra_mode(&mut st.be, mode, &KF_Y_MODE_PROBS[a][l]);
    let last_y = (mode as usize).min(9);
    write_intra_mode(&mut st.be, uv_mode, &KF_UV_MODE_PROBS[last_y]);

    // --- update_mode_ctx (non-sub-8x8 path) ---
    let mode_val = mode as u8;
    let bw = BWH_TAB[0][bs as usize][0] as usize; // 4x4 units
    let bh = BWH_TAB[1][bs as usize][1] as usize; // 8x8 units
    let base_a = col * 2;
    let end_a = (base_a + bw * 2).min(st.above.y_mode.len());
    if base_a < end_a {
        st.above.y_mode[base_a..end_a].fill(mode_val);
    }
    let base_l = row7 * 2;
    let end_l = (base_l + bh * 2).min(st.left.y_mode.len());
    st.left.y_mode[base_l..end_l].fill(mode_val);

    // --- coefficients ---
    if skip {
        zero_nnz_ctx(st, bs, col, row);
    } else {
        write_coef_luma(st, &coefs.y, mode, col, row, end_x, end_y);
        write_coef_chroma(st, 1, &coefs.u, col, row, end_x >> 1, end_y >> 1);
        write_coef_chroma(st, 2, &coefs.v, col, row, end_x >> 1, end_y >> 1);
    }

    // --- update_ctx (keyframe subset) ---
    let w4 = BWH_TAB[1][bs as usize][0] as usize * 2;
    let h4 = BWH_TAB[1][bs as usize][1] as usize;
    let above_part = ABOVE_PARTITION_CTX[bs as usize];
    let left_part = LEFT_PARTITION_CTX[bs as usize];
    for i in 0..w4 {
        let c = col + i;
        if c < st.above.skip.len() {
            st.above.skip[c] = u8::from(skip);
        }
        if c < st.above.tx_size.len() {
            st.above.tx_size[c] = 0; // TX_4X4
        }
        if c < st.above.partition.len() {
            st.above.partition[c] = above_part;
        }
    }
    for i in 0..h4 {
        let r = row7 + i;
        if r < 8 {
            st.left.skip[r] = u8::from(skip);
            st.left.tx_size[r] = 0;
            st.left.partition[r] = left_part;
        }
    }

    Cost {
        sse,
        bits: st.be.bits() - bits_before,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_codec::decoder::{CodecParameters, Decoder};
    use oxmpeg_codec_vp9::decoder::Vp9Decoder;
    use oxmpeg_core::codec_id::CodecId;
    use oxmpeg_core::media_type::MediaType;
    use oxmpeg_core::packet::Packet;

    /// Deterministic gradient frame: the same pattern the M0 test used.
    fn gradient(width: usize, height: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let uv_w = width.div_ceil(2);
        let uv_h = height.div_ceil(2);
        let make = |w: usize, h: usize| {
            let mut data = Vec::with_capacity(w * h);
            for y in 0..h {
                for x in 0..w {
                    data.push(((x + y) & 0xff) as u8);
                }
            }
            data
        };
        (make(width, height), make(uv_w, uv_h), make(uv_w, uv_h))
    }

    fn source<'a>(y: &'a [u8], u: &'a [u8], v: &'a [u8], w: usize, h: usize) -> SourceFrame<'a> {
        SourceFrame {
            y,
            u,
            v,
            y_stride: w,
            u_stride: w.div_ceil(2),
            v_stride: w.div_ceil(2),
            width: w,
            height: h,
            uv_width: w.div_ceil(2),
            uv_height: h.div_ceil(2),
        }
    }

    /// Decode the frame the tile belongs to.
    fn decode_frame(width: u32, height: u32, qp: u8, tile: &[u8]) -> oxmpeg_core::frame::Frame {
        let compressed = crate::header::write_compressed_header();
        let mut data =
            crate::header::write_uncompressed_header(width, height, compressed.len() as u16, qp);
        data.extend_from_slice(&compressed);
        data.extend_from_slice(tile);

        let params = CodecParameters::new(CodecId::Vp9, MediaType::Video);
        let mut dec = Vp9Decoder::new(params).unwrap();
        let mut packet = Packet::from_slice(&data);
        packet.pts = 0;
        dec.send_packet(Some(&packet)).unwrap();
        dec.send_packet(None).unwrap();
        dec.receive_frame().unwrap()
    }

    /// The encoder's reference reconstruction must equal the decoder's output
    /// for the bitstream it wrote - the definition of a closed loop. Covers
    /// full superblocks, a partial bottom row (320x240), partial columns and
    /// the forced-split corner (322x242, 65x65).
    #[test]
    fn closed_loop_reconstruction_matches_decoder() {
        for (width, height) in [(320usize, 240usize), (322, 242), (65, 65), (96, 96)] {
            let (y, u, v) = gradient(width, height);
            let src = source(&y, &u, &v, width, height);
            let qp = 60u8;
            let tile = write_tile(width as u32, height as u32, qp, &src);
            let frame = decode_frame(width as u32, height as u32, qp, &tile.data);
            let video = frame.video().unwrap();

            let uv_w = width.div_ceil(2);
            let uv_h = height.div_ceil(2);
            for (index, pw, ph) in [(0usize, width, height), (1, uv_w, uv_h), (2, uv_w, uv_h)] {
                let plane = &video.planes[index];
                let (recon, stride) = match index {
                    0 => (&tile.recon.y, tile.recon.y.stride),
                    1 => (&tile.recon.u, tile.recon.u.stride),
                    _ => (&tile.recon.v, tile.recon.v.stride),
                };
                for row in 0..ph {
                    for x in 0..pw {
                        let dec = plane.buffer.data()[plane.offset + row * plane.linesize + x];
                        let enc = recon.data[row * stride + x];
                        assert_eq!(
                            dec, enc,
                            "{width}x{height} plane {index} mismatch at ({x}, {row}): decoder {dec}, encoder {enc}"
                        );
                    }
                }
            }
        }
    }
}
