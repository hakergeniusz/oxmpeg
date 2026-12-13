//! VP9 tile writer: the superblock loop for an intra keyframe.
//!
//! Mirrors the keyframe path of `decode_sb` / `decode_block` in
//! `oxmpeg-codec-vp9/src/block.rs`, including the above-row / left-column
//! neighbour context bookkeeping and the partition rules at the frame edges,
//! so the decoder derives exactly the probabilities used here.
//!
//! Superblocks are coded with 4x4 transforms. Every partition node is searched
//! (NONE / H / V / SPLIT where the decoder allows them) with a Lagrangian
//! cost of reconstructed SSE plus the actual boolean-coder output bits; the
//! chosen plan is then re-coded exactly. A leaf block's luma and chroma intra
//! modes are searched over all ten bitstream modes, each candidate fully
//! coded and scored by the same SSE-plus-real-bits cost, and the residual is
//! transformed, quantised and reconstructed in a closed loop.

use oxmpeg_codec_vp9::block::BlockInfo;
use oxmpeg_codec_vp9::context::{AboveContext, LeftContext};
use oxmpeg_codec_vp9::data::{
    BWH_TAB, DEFAULT_COEF_PROBS, INTRA_TXFM_TYPE, INTRAMODE_TREE, KF_PARTITION_PROBS,
    KF_UV_MODE_PROBS, KF_Y_MODE_PROBS,
};
use oxmpeg_codec_vp9::header::{FrameHeader, default_prob_context};
use oxmpeg_codec_vp9::loopfilter::loop_filter_frame;
use oxmpeg_codec_vp9::quant::get_ac_quant;
use oxmpeg_codec_vp9::recon::{FrameBuffer, Plane};
use oxmpeg_codec_vp9::types::{BlockPartition, BlockSize, IntraMode, TxSize};

use crate::bool_encoder::BoolEncoder;
use crate::coeff::{band_counts, scan_y, write_coeffs_block};
use crate::residual::{
    PlaneBuf, ReconFrame, SbCoeffs, SourceFrame, choose_luma_mode, choose_uv_mode, process_block,
    rank_luma_modes, rank_uv_modes, restore, snapshot, uv_tx_size,
};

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
    /// Reconstructed reference frame after the loop filter (the decoder's
    /// output frame). Only the closed-loop test reads it; the bitstream path
    /// ignores it.
    #[cfg_attr(not(test), allow(dead_code))]
    pub recon: ReconFrame,
    /// Loop filter level written in the frame header.
    pub filter_level: u8,
}

/// Minimal per-block record needed by the loop filter masks.
///
/// The decoder's `BlockInfo` carries modes, motion vectors and coefficients
/// for reconstruction; the filter only reads the geometry, transform sizes
/// and the skip flag.
#[derive(Clone, Copy)]
struct BlockRec {
    row: usize,
    col: usize,
    bs: BlockSize,
    tx_size: TxSize,
    uv_tx_size: TxSize,
    skip: bool,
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
    /// Whether the frame header selects transform sizes per block.
    tx_select: bool,
    tx8p: [u8; 2],
    tx16p: [[u8; 2]; 2],
    tx32p: [[u8; 3]; 2],
    /// Distortion per bit for the partition and mode searches
    /// (`0.85 * ac_q^2`).
    lambda: f64,
    /// Lambda scale (percent) for the transform-size decision.
    tx_lambda_pct: u32,
}

/// Maximum transform size per block size, indexed by `BlockSize`
/// (`MAX_TX_FOR_BS` in block.rs).
const MAX_TX_FOR_BS: [u8; 13] = [3, 3, 3, 3, 2, 2, 2, 1, 1, 1, 0, 0, 0];

/// Transform sizes the RD search tries for a block: 4x4 always, 8x8 when the
/// block is at least 8x8. Larger sizes need the 16x16/32x32 trees wired up.
fn tx_candidates(bs: BlockSize) -> Vec<TxSize> {
    let max_tx = MAX_TX_FOR_BS[bs as usize];
    let mut out = vec![TxSize::Tx4x4];
    if max_tx >= 1 {
        out.push(TxSize::Tx8x8);
    }
    out
}

/// Transform-size context, mirroring `decode_tx_size` in block.rs.
fn tx_size_ctx(
    above: &AboveContext,
    left: &LeftContext,
    row: usize,
    col: usize,
    max_tx: u8,
) -> usize {
    let row7 = (row >> 1) & 7;
    let have_a = row > 0;
    let have_l = col > 0; // one tile: tile_col_start is 0
    if have_a {
        if have_l {
            let a_tx = if above.skip.get(col).copied().unwrap_or(0) != 0 {
                max_tx
            } else {
                above.tx_size.get(col).copied().unwrap_or(0)
            };
            let l_tx = if left.skip[row7] != 0 {
                max_tx
            } else {
                left.tx_size[row7]
            };
            usize::from(a_tx + l_tx > max_tx)
        } else {
            let a_skip = above.skip.get(col).copied().unwrap_or(0) != 0;
            if a_skip {
                1
            } else {
                usize::from(above.tx_size.get(col).copied().unwrap_or(0) * 2 > max_tx)
            }
        }
    } else if have_l {
        let l_skip = left.skip[row7] != 0;
        if l_skip {
            1
        } else {
            usize::from(left.tx_size[row7] * 2 > max_tx)
        }
    } else {
        1
    }
}

/// Write the per-block transform-size symbol, walking the same tree as
/// `decode_tx_size`. Only 4x4 and 8x8 are ever chosen by the search today, so
/// larger trees are walked down their zero path.
#[allow(clippy::too_many_arguments)]
fn write_tx_size(
    be: &mut BoolEncoder,
    tx8p: [u8; 2],
    tx16p: [[u8; 2]; 2],
    tx32p: [[u8; 3]; 2],
    c: usize,
    max_tx: u8,
    tx: TxSize,
) {
    let t = tx as u8;
    match max_tx {
        1 => be.put(t == 1, tx8p[c]),
        2 => {
            be.put(t != 0, tx16p[c][0]);
            if t != 0 {
                be.put(t == 2, tx16p[c][1]);
            }
        }
        3 => {
            be.put(t != 0, tx32p[c][0]);
            if t != 0 {
                be.put(t != 1, tx32p[c][1]);
                if t != 1 {
                    be.put(t == 3, tx32p[c][2]);
                }
            }
        }
        _ => {}
    }
}

/// Write the tile bitstream for one keyframe.
pub(crate) fn write_tile(
    width: u32,
    height: u32,
    qp: u8,
    src: &SourceFrame<'_>,
    tx_select: bool,
    tx_lambda_pct: u32,
) -> TileResult {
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
    let probs = default_prob_context();
    let fp = FrameParams {
        src: *src,
        qp,
        cols_4x4,
        rows_4x4,
        // Keyframes keep the default probability context; only the skip
        // probabilities are read in the tile for a skipped block.
        skip_probs: probs.skip,
        tx_select,
        tx8p: probs.tx8p,
        tx16p: probs.tx16p,
        tx32p: probs.tx32p,
        lambda: 0.85 * f64::from(get_ac_quant(qp, 0, 8)).powi(2),
        tx_lambda_pct,
    };

    let mut blocks: Vec<BlockRec> = Vec::new();
    for sb_row in 0..sb_rows {
        st.left.reset(true);
        for sb_col in 0..sb_cols {
            let base = st.clone();
            let (plan, _) = plan_sb(&mut st, &fp, sb_row * 16, sb_col * 16, 0);
            // The search ran with cheap block coding; re-code the chosen
            // plan for real so every leaf gets the full mode search.
            st = base;
            emit_sb(
                &mut st,
                &fp,
                sb_row * 16,
                sb_col * 16,
                0,
                &plan,
                &mut blocks,
            );
        }
    }
    let filter_level = choose_filter_level(&st.recon, &fp.src, &blocks);
    if filter_level > 0 {
        st.recon = filter_recon(&st.recon, &blocks, filter_level, width, height);
    }
    TileResult {
        data: st.be.finish(),
        recon: st.recon,
        filter_level,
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

/// Accumulated cost of coding a subtree: distortion plus rate.
#[derive(Clone, Copy, Default)]
struct Cost {
    /// Sum of squared errors over reconstructed pixels.
    sse: u64,
    /// Boolean-coder output bits (`BoolEncoder::output_bits` delta): the
    /// real coded length, not the ideal entropy estimate.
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
#[allow(clippy::too_many_arguments)]
fn write_partition_blocks(
    st: &mut TileState,
    fp: &FrameParams<'_>,
    row: usize,
    col: usize,
    bl: usize,
    bp: BlockPartition,
    cheap: bool,
    mut blocks: Option<&mut Vec<BlockRec>>,
) -> Cost {
    let hbs = 8 >> bl;
    let bs = bs_from_bl_bp(bl, bp as usize);
    let mut cost = write_block(st, fp, row, col, bs, cheap, blocks.as_deref_mut());
    // At a row/column overhang the decoder codes only the half block that
    // still intersects the frame.
    if bp == BlockPartition::H && row + hbs < fp.rows_4x4 {
        cost = cost.merge(write_block(st, fp, row + hbs, col, bs, cheap, blocks));
    } else if bp == BlockPartition::V && col + hbs < fp.cols_4x4 {
        cost = cost.merge(write_block(st, fp, row, col + hbs, bs, cheap, blocks));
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
        let cost = write_block(st, fp, row, col, bs_from_bl_bp(bl, 0), true, None);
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
        let bits_before = trial.be.output_bits();
        // Edge overhang nodes read a single bit (p[1] or p[2]), not the tree.
        if col + hbs < cols && row + hbs < rows {
            write_partition(&mut trial.be, &p, bp);
        } else if col + hbs < cols {
            trial.be.put(bp == BlockPartition::Split, p[1]);
        } else {
            trial.be.put(bp == BlockPartition::Split, p[2]);
        }
        let (plan, mut cost) = if bp == BlockPartition::Split {
            let mut total = Cost::default();
            let mut plans = Vec::with_capacity(split_children.len());
            for &(r, c) in &split_children {
                let (plan, child) = plan_sb(&mut trial, fp, r, c, bl + 1);
                plans.push(plan);
                total = total.merge(child);
            }
            (Plan::Split(plans), total)
        } else {
            let cost = write_partition_blocks(&mut trial, fp, row, col, bl, bp, true, None);
            (Plan::Blocks(bp), cost)
        };
        // Charge the partition tree symbols to this candidate: the child
        // costs only cover the leaf blocks.
        cost.bits = trial.be.output_bits() - bits_before;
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
    blocks: &mut Vec<BlockRec>,
) -> Cost {
    let hbs = 8 >> bl;
    let (_, p) = partition_p(st, row, col, bl);
    let cols = fp.cols_4x4;
    let rows = fp.rows_4x4;

    if bl == 3 {
        st.be.put(false, p[0]);
        return write_block(st, fp, row, col, bs_from_bl_bp(bl, 0), false, Some(blocks));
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
            write_partition_blocks(st, fp, row, col, bl, *bp, false, Some(blocks))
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
                total = total.merge(emit_sb(st, fp, r, c, bl + 1, child, blocks));
            }
            total
        }
    }
}

/// Zero the coefficient neighbour context for a skipped block.
///
/// Mirrors `zero_nnz_ctx` in block.rs (`SPLAT_ZERO_YUV` in vp9block.c) for
/// 4:2:0.
fn zero_nnz_ctx(
    above: &mut AboveContext,
    left: &mut LeftContext,
    bs: BlockSize,
    col: usize,
    row: usize,
) {
    let w4 = BWH_TAB[1][bs as usize][0] as usize; // 8x8 units
    let h4 = BWH_TAB[1][bs as usize][1] as usize;

    let base_a = col;
    let end_a = (base_a + w4 * 2).min(above.coef[0].len());
    if base_a < end_a {
        above.coef[0][base_a..end_a].fill(0);
    }

    let base_l = row & 15;
    let end_l = (base_l + h4 * 2).min(16);
    if base_l < end_l {
        left.coef[0][base_l..end_l].fill(0);
    }

    let uv_col = col >> 1;
    let uv_row = (row & 15) >> 1;
    for pl in 1..3usize {
        let end_ua = (uv_col + w4).min(above.coef[pl].len());
        if uv_col < end_ua {
            above.coef[pl][uv_col..end_ua].fill(0);
        }
        let end_ul = (uv_row + h4).min(16);
        if uv_row < end_ul {
            left.coef[pl][uv_row..end_ul].fill(0);
        }
    }
}

/// Neighbour-context bookkeeping shared by the luma and chroma token loops.
struct NnzCtx<'a> {
    above: &'a mut [u8],
    left: &'a mut [u8],
    /// Transform width/height in 4x4 units (1 for 4x4, 2 for 8x8).
    step: usize,
}

impl NnzCtx<'_> {
    /// Initial neighbour context for coefficient 0 of the next block.
    fn nnz(&self, x_off: usize, y_off: usize) -> usize {
        usize::from(self.above[x_off]) + usize::from(self.left[y_off])
    }

    /// Record whether the coded block had any non-zero coefficient,
    /// splatting the value over the transform's width/height.
    fn update(&mut self, x_off: usize, y_off: usize, nonzero: bool) {
        let v = u8::from(nonzero);
        for k in 0..self.step {
            if x_off + k < self.above.len() {
                self.above[x_off + k] = v;
            }
            if y_off + k < self.left.len() {
                self.left[y_off + k] = v;
            }
        }
    }
}

/// OR-reduce neighbour context entries in groups of `step`.
///
/// Mirrors `merge_ctx` in the decoder (`MERGE` in vp9block.c): for step 2
/// each pair collapses into its even entry.
fn merge_ctx(ctx: &mut [u8], end: usize, step: usize) {
    if step < 2 {
        return;
    }
    let mut n = 0;
    while n < end {
        let hi = (n + step).min(ctx.len());
        let any = ctx[n..hi].iter().any(|&x| x != 0);
        ctx[n] = u8::from(any);
        n += step;
    }
}

/// Write one block's luma coefficient blocks at `tx_size` into `be`,
/// updating the luma neighbour context in `above` / `left`.
// The arguments mirror the decoder's separate coder and neighbour-context
// state; bundling them into a struct would obscure that correspondence.
#[allow(clippy::too_many_arguments)]
fn write_coef_luma(
    be: &mut BoolEncoder,
    above: &mut AboveContext,
    left: &mut LeftContext,
    coefs: &[Vec<i32>],
    mode: IntraMode,
    col: usize,
    row: usize,
    end_x: usize,
    end_y: usize,
    tx_size: TxSize,
) {
    let tx_step = 1usize << (tx_size as usize);
    let p = &DEFAULT_COEF_PROBS[tx_size as usize][0][0];
    let (scan, nb) = scan_y(tx_size, INTRA_TXFM_TYPE[mode as usize] as usize);
    let bc = band_counts(tx_size);

    let above_base = col;
    let left_base = row & 15;
    let above_len = end_x.min(above.coef[0].len().saturating_sub(above_base));
    let left_len = end_y.min(16 - left_base.min(16));
    let mut above_ctx = above.coef[0][above_base..above_base + above_len].to_vec();
    let mut left_ctx = left.coef[0][left_base..left_base + left_len].to_vec();
    merge_ctx(&mut above_ctx, end_x, tx_step);
    merge_ctx(&mut left_ctx, end_y, tx_step);

    {
        let mut ctx = NnzCtx {
            above: &mut above_ctx,
            left: &mut left_ctx,
            step: tx_step,
        };
        let blocks_per_row = end_x.div_ceil(tx_step);
        for (bi, y_off) in (0..end_y).step_by(tx_step).enumerate() {
            for (bj, x_off) in (0..end_x).step_by(tx_step).enumerate() {
                let idx = bi * blocks_per_row + bj;
                let nnz = ctx.nnz(x_off, y_off);
                let eob = write_coeffs_block(be, &coefs[idx], p, nnz, scan, nb, &bc);
                ctx.update(x_off, y_off, eob > 0);
            }
        }
    }
    above.coef[0][above_base..above_base + above_len].copy_from_slice(&above_ctx);
    left.coef[0][left_base..left_base + left_len].copy_from_slice(&left_ctx);
}

/// Write one chroma plane's coefficient blocks at `uv_tx` into `be`,
/// updating that plane's neighbour context.
// See `write_coef_luma`.
#[allow(clippy::too_many_arguments)]
fn write_coef_chroma(
    be: &mut BoolEncoder,
    above: &mut AboveContext,
    left: &mut LeftContext,
    plane: usize,
    coefs: &[Vec<i32>],
    col: usize,
    row: usize,
    end_x: usize,
    end_y: usize,
    uv_tx: TxSize,
) {
    let tx_step = 1usize << (uv_tx as usize);
    let p = &DEFAULT_COEF_PROBS[uv_tx as usize][1][0];
    let (scan, nb) = scan_y(uv_tx, 0 /* DCT_DCT */);
    let bc = band_counts(uv_tx);

    let above_base = col >> 1;
    let left_base = (row & 15) >> 1;
    let above_len = end_x.min(above.coef[plane].len().saturating_sub(above_base));
    let left_len = end_y.min(16 - left_base.min(16));
    let mut above_ctx = above.coef[plane][above_base..above_base + above_len].to_vec();
    let mut left_ctx = left.coef[plane][left_base..left_base + left_len].to_vec();
    merge_ctx(&mut above_ctx, end_x, tx_step);
    merge_ctx(&mut left_ctx, end_y, tx_step);

    {
        let mut ctx = NnzCtx {
            above: &mut above_ctx,
            left: &mut left_ctx,
            step: tx_step,
        };
        let blocks_per_row = end_x.div_ceil(tx_step);
        for (bi, y_off) in (0..end_y).step_by(tx_step).enumerate() {
            for (bj, x_off) in (0..end_x).step_by(tx_step).enumerate() {
                let idx = bi * blocks_per_row + bj;
                let nnz = ctx.nnz(x_off, y_off);
                let eob = write_coeffs_block(be, &coefs[idx], p, nnz, scan, nb, &bc);
                ctx.update(x_off, y_off, eob > 0);
            }
        }
    }
    above.coef[plane][above_base..above_base + above_len].copy_from_slice(&above_ctx);
    left.coef[plane][left_base..left_base + left_len].copy_from_slice(&left_ctx);
}

/// Luma modes fully coded in the RD mode search. The whole bitstream list
/// is searched: at equal rate this beat every pruned subset measured.
const LUMA_TRIALS: usize = 10;
/// Chroma modes fully coded in the RD mode search.
const UV_TRIALS: usize = 10;

/// Code one leaf block: skip flag, modes, coefficients and context updates.
///
/// With `cheap` the mode search only ranks predictions and codes the best
/// pair once with a 4x4 transform. Otherwise the joint (luma, chroma, tx)
/// search in `rd_search_block` compares fully coded candidates by a
/// Lagrangian cost of reconstructed SSE plus the actual boolean-coder output
/// bits, and the winner is coded for real. Returns the block's distortion and
/// coded bits.
fn write_block(
    st: &mut TileState,
    fp: &FrameParams<'_>,
    row: usize,
    col: usize,
    bs: BlockSize,
    cheap: bool,
    blocks: Option<&mut Vec<BlockRec>>,
) -> Cost {
    let bits_before = st.be.output_bits();
    let end_x = (BWH_TAB[1][bs as usize][0] as usize * 2).min(fp.cols_4x4.saturating_sub(col));
    let end_y = (BWH_TAB[1][bs as usize][1] as usize * 2).min(fp.rows_4x4.saturating_sub(row));

    // --- residual first: the skip flag says whether anything was coded ---
    let (mode, uv_mode, coefs, sse, tx_size) = if end_x == 0 || end_y == 0 {
        let mode = IntraMode::DcPred;
        let (coefs, sse) = process_block(
            &mut st.recon,
            &fp.src,
            row,
            col,
            bs,
            mode,
            mode,
            fp.qp,
            true,
            TxSize::Tx4x4,
        );
        (mode, mode, coefs, sse, TxSize::Tx4x4)
    } else if cheap {
        // Rank-only decision: code the best prediction-SSE modes once.
        let tx = TxSize::Tx4x4;
        let mode = choose_luma_mode(&mut st.recon, &fp.src, row, col, bs, fp.qp, false, tx);
        let uv_mode = choose_uv_mode(
            &mut st.recon,
            &fp.src,
            row,
            col,
            bs,
            fp.qp,
            false,
            uv_tx_size(bs, tx, true, true),
        );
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
            tx,
        );
        (mode, uv_mode, coefs, sse, tx)
    } else {
        rd_search_block(st, fp, row, col, bs, end_x, end_y)
    };

    if let Some(blocks) = blocks {
        blocks.push(BlockRec {
            row,
            col,
            bs,
            tx_size,
            uv_tx_size: uv_tx_size(bs, tx_size, true, true),
            skip: coefs.is_empty(),
        });
    }

    write_block_syntax(
        &mut st.be,
        &mut st.above,
        &mut st.left,
        fp.skip_probs,
        fp.tx_select,
        fp.tx8p,
        fp.tx16p,
        fp.tx32p,
        &coefs,
        mode,
        uv_mode,
        row,
        col,
        bs,
        end_x,
        end_y,
        tx_size,
    );

    Cost {
        sse,
        bits: st.be.output_bits() - bits_before,
    }
}

/// Joint luma/chroma mode and transform-size search for one block under a
/// Lagrangian cost of reconstructed SSE plus the real coded bits.
///
/// Candidates are ranked by prediction SSE, then every (luma, chroma, tx)
/// combination is fully coded (prediction, transform, quantisation,
/// reconstruction and token writing) and scored. `tx_lambda_pct` scales the
/// lambda of this search, so the transform-size decision can be tuned without
/// touching the partition search. Returns the winning modes and transform
/// size with their committed residual; the reconstruction is left at the
/// winner.
fn rd_search_block(
    st: &mut TileState,
    fp: &FrameParams<'_>,
    row: usize,
    col: usize,
    bs: BlockSize,
    end_x: usize,
    end_y: usize,
) -> (IntraMode, IntraMode, SbCoeffs, u64, TxSize) {
    let y_ranked = rank_luma_modes(&mut st.recon, &fp.src, row, col, bs, TxSize::Tx4x4);
    let uv_ranked = rank_uv_modes(&mut st.recon, &fp.src, row, col, bs);

    let x0 = col * 4;
    let y0 = row * 4;
    let w = end_x * 4;
    let h = end_y * 4;
    let uv_x0 = (col >> 1) * 4;
    let uv_y0 = (row >> 1) * 4;
    let uv_w = (end_x >> 1) * 4;
    let uv_h = (end_y >> 1) * 4;
    let snap_y = snapshot(&st.recon.y, x0, y0, w, h);
    let snap_u = snapshot(&st.recon.u, uv_x0, uv_y0, uv_w, uv_h);
    let snap_v = snapshot(&st.recon.v, uv_x0, uv_y0, uv_w, uv_h);

    let tx_candidates = if fp.tx_select {
        tx_candidates(bs)
    } else {
        vec![TxSize::Tx4x4]
    };
    let lambda = fp.lambda * f64::from(fp.tx_lambda_pct) / 100.0;
    let mut best: Option<(f64, IntraMode, IntraMode, TxSize)> = None;
    for &(_, y_mode) in y_ranked.iter().take(LUMA_TRIALS) {
        for &(_, uv_mode) in uv_ranked.iter().take(UV_TRIALS) {
            for &tx in &tx_candidates {
                restore(&mut st.recon.y, x0, y0, w, h, &snap_y);
                restore(&mut st.recon.u, uv_x0, uv_y0, uv_w, uv_h, &snap_u);
                restore(&mut st.recon.v, uv_x0, uv_y0, uv_w, uv_h, &snap_v);
                let (coefs, sse) = process_block(
                    &mut st.recon,
                    &fp.src,
                    row,
                    col,
                    bs,
                    y_mode,
                    uv_mode,
                    fp.qp,
                    true,
                    tx,
                );
                let bits = syntax_bits(
                    st, fp, &coefs, y_mode, uv_mode, row, col, bs, end_x, end_y, tx,
                );
                let rd = sse as f64 + lambda * bits;
                if best.is_none_or(|(incumbent, _, _, _)| rd < incumbent) {
                    best = Some((rd, y_mode, uv_mode, tx));
                }
            }
        }
    }
    let (_, mode, uv_mode, tx) = best.expect("ranked candidate lists are non-empty");

    restore(&mut st.recon.y, x0, y0, w, h, &snap_y);
    restore(&mut st.recon.u, uv_x0, uv_y0, uv_w, uv_h, &snap_u);
    restore(&mut st.recon.v, uv_x0, uv_y0, uv_w, uv_h, &snap_v);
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
        tx,
    );
    (mode, uv_mode, coefs, sse, tx)
}

/// Actual coded bits of one block's syntax (skip flag, modes, tokens),
/// measured by coding it into a scratch copy of the current coder state.
#[allow(clippy::too_many_arguments)]
fn syntax_bits(
    st: &TileState,
    fp: &FrameParams<'_>,
    coefs: &SbCoeffs,
    mode: IntraMode,
    uv_mode: IntraMode,
    row: usize,
    col: usize,
    bs: BlockSize,
    end_x: usize,
    end_y: usize,
    tx_size: TxSize,
) -> f64 {
    let mut be = st.be.clone();
    let mut above = st.above.clone();
    let mut left = st.left.clone();
    let before = be.output_bits();
    write_block_syntax(
        &mut be,
        &mut above,
        &mut left,
        fp.skip_probs,
        fp.tx_select,
        fp.tx8p,
        fp.tx16p,
        fp.tx32p,
        coefs,
        mode,
        uv_mode,
        row,
        col,
        bs,
        end_x,
        end_y,
        tx_size,
    );
    be.output_bits() - before
}

/// Write one block's syntax and update the neighbour contexts.
#[allow(clippy::too_many_arguments)]
fn write_block_syntax(
    be: &mut BoolEncoder,
    above: &mut AboveContext,
    left: &mut LeftContext,
    skip_probs: [u8; 3],
    tx_select: bool,
    tx8p: [u8; 2],
    tx16p: [[u8; 2]; 2],
    tx32p: [[u8; 3]; 2],
    coefs: &SbCoeffs,
    mode: IntraMode,
    uv_mode: IntraMode,
    row: usize,
    col: usize,
    bs: BlockSize,
    end_x: usize,
    end_y: usize,
    tx_size: TxSize,
) {
    let row7 = (row >> 1) & 7;
    let skip = coefs.is_empty();

    // --- skip flag ---
    let skip_c = (usize::from(left.skip[row7])
        + usize::from(above.skip.get(col).copied().unwrap_or(0)))
    .min(2);
    be.put(skip, skip_probs[skip_c]);

    // --- transform size ---
    if tx_select {
        let max_tx = MAX_TX_FOR_BS[bs as usize];
        if max_tx > 0 {
            let c = tx_size_ctx(above, left, row, col, max_tx);
            write_tx_size(be, tx8p, tx16p, tx32p, c, max_tx, tx_size);
        }
    }

    // --- intra modes ---
    let a = (above.y_mode.get(col * 2).copied().unwrap_or(2) as usize).min(9);
    let l = (left.y_mode[row7 * 2] as usize).min(9);
    write_intra_mode(be, mode, &KF_Y_MODE_PROBS[a][l]);
    let last_y = (mode as usize).min(9);
    write_intra_mode(be, uv_mode, &KF_UV_MODE_PROBS[last_y]);

    // --- update_mode_ctx (non-sub-8x8 path) ---
    let mode_val = mode as u8;
    let bw = BWH_TAB[0][bs as usize][0] as usize; // 4x4 units
    let bh = BWH_TAB[1][bs as usize][1] as usize; // 8x8 units
    let base_a = col * 2;
    let end_a = (base_a + bw * 2).min(above.y_mode.len());
    if base_a < end_a {
        above.y_mode[base_a..end_a].fill(mode_val);
    }
    let base_l = row7 * 2;
    let end_l = (base_l + bh * 2).min(left.y_mode.len());
    left.y_mode[base_l..end_l].fill(mode_val);

    // --- coefficients ---
    if skip {
        zero_nnz_ctx(above, left, bs, col, row);
    } else {
        write_coef_luma(
            be, above, left, &coefs.y, mode, col, row, end_x, end_y, tx_size,
        );
        let uv_tx = uv_tx_size(bs, tx_size, true, true);
        write_coef_chroma(
            be,
            above,
            left,
            1,
            &coefs.u,
            col,
            row,
            end_x >> 1,
            end_y >> 1,
            uv_tx,
        );
        write_coef_chroma(
            be,
            above,
            left,
            2,
            &coefs.v,
            col,
            row,
            end_x >> 1,
            end_y >> 1,
            uv_tx,
        );
    }

    // --- update_ctx (keyframe subset) ---
    let w4 = BWH_TAB[1][bs as usize][0] as usize * 2;
    let h4 = BWH_TAB[1][bs as usize][1] as usize;
    let above_part = ABOVE_PARTITION_CTX[bs as usize];
    let left_part = LEFT_PARTITION_CTX[bs as usize];
    for i in 0..w4 {
        let c = col + i;
        if c < above.skip.len() {
            above.skip[c] = u8::from(skip);
        }
        if c < above.tx_size.len() {
            above.tx_size[c] = tx_size as u8;
        }
        if c < above.partition.len() {
            above.partition[c] = above_part;
        }
    }
    for i in 0..h4 {
        let r = row7 + i;
        if r < 8 {
            left.skip[r] = u8::from(skip);
            left.tx_size[r] = tx_size as u8;
            left.partition[r] = left_part;
        }
    }
}

/// Decoder-shaped view of the reconstructed planes for the loop filter.
fn frame_buffer(recon: &ReconFrame, width: u32, height: u32) -> FrameBuffer {
    FrameBuffer {
        y: Plane::U8(recon.y.data.clone()),
        u: Plane::U8(recon.u.data.clone()),
        v: Plane::U8(recon.v.data.clone()),
        y_stride: recon.y.stride,
        uv_stride: recon.u.stride,
        width,
        height,
        bit_depth: 8,
    }
}

/// Decoder block records for the filter masks.
fn block_infos(blocks: &[BlockRec]) -> Vec<BlockInfo> {
    blocks
        .iter()
        .map(|b| BlockInfo {
            row: b.row,
            col: b.col,
            bs: b.bs,
            tx_size: b.tx_size,
            uv_tx_size: b.uv_tx_size,
            y_mode: [IntraMode::DcPred; 4],
            uv_mode: IntraMode::DcPred,
            skip: b.skip,
            segment_id: 0,
            tile_col_start: 0,
            is_inter: false,
            comp: false,
            ref_frame: [-1, -1],
            inter_mode: [0; 4],
            mv: [[[0; 2]; 2]; 4],
            filter: 0,
            coefs_y: Vec::new(),
            coefs_u: Vec::new(),
            coefs_v: Vec::new(),
        })
        .collect()
}

/// Synthetic header carrying just what the loop filter reads: geometry,
/// bit depth and one uniform filter level (no segmentation, no deltas).
fn filter_header(width: u32, height: u32, level: u8) -> FrameHeader {
    let mut h = FrameHeader {
        width,
        height,
        subsampling_x: true,
        subsampling_y: true,
        bit_depth: 8,
        filter_level: level,
        sharpness_level: 0,
        ..FrameHeader::default()
    };
    for feat in &mut h.segmentation.feat {
        feat.lflvl = [[level; 2]; 4];
    }
    h
}

/// Squared error between a padded plane and the visible part of a source
/// plane.
fn plane_sse(
    recon: &[u8],
    recon_stride: usize,
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
) -> u64 {
    let mut sse = 0u64;
    for row in 0..h {
        let r = &recon[row * recon_stride..row * recon_stride + w];
        let s = &src[row * src_stride..row * src_stride + w];
        for (&a, &b) in r.iter().zip(s) {
            let d = i32::from(a) - i32::from(b);
            sse += (d * d) as u64;
        }
    }
    sse
}

/// Squared error of a (possibly filtered) frame buffer against the source.
fn fb_sse(fb: &FrameBuffer, src: &SourceFrame<'_>) -> u64 {
    let uv_w = src.uv_width;
    let uv_h = src.uv_height;
    plane_sse(
        fb.y.as_u8(),
        fb.y_stride,
        src.y,
        src.y_stride,
        src.width,
        src.height,
    ) + plane_sse(fb.u.as_u8(), fb.uv_stride, src.u, src.u_stride, uv_w, uv_h)
        + plane_sse(fb.v.as_u8(), fb.uv_stride, src.v, src.v_stride, uv_w, uv_h)
}

/// Pick the loop filter level that minimises reconstruction error.
///
/// The level costs a fixed 6 bits in the header whatever its value, so the
/// rate is constant and the RD choice is the level with the lowest SSE
/// against the source. Every keyframe is independent, so the filtered frame
/// is never a prediction reference; for inter frames this would need the
/// reference-feedback term too.
fn choose_filter_level(recon: &ReconFrame, src: &SourceFrame<'_>, blocks: &[BlockRec]) -> u8 {
    let infos = block_infos(blocks);
    let width = src.width as u32;
    let height = src.height as u32;
    let mut best_sse = u64::MAX;
    let mut best_level = 0u8;
    for level in 0..=63u8 {
        let mut fb = frame_buffer(recon, width, height);
        if level > 0 {
            loop_filter_frame(&mut fb, &infos, &filter_header(width, height, level));
        }
        let sse = fb_sse(&fb, src);
        if sse < best_sse {
            best_sse = sse;
            best_level = level;
        }
    }
    best_level
}

/// Apply the decoder's loop filter to the reconstructed frame, returning the
/// filtered frame (the decoder's output).
fn filter_recon(
    recon: &ReconFrame,
    blocks: &[BlockRec],
    level: u8,
    width: u32,
    height: u32,
) -> ReconFrame {
    let infos = block_infos(blocks);
    let mut fb = frame_buffer(recon, width, height);
    loop_filter_frame(&mut fb, &infos, &filter_header(width, height, level));
    let take = |p: Plane| match p {
        Plane::U8(d) => d,
        Plane::U16(_) => unreachable!("8-bit encoder"),
    };
    ReconFrame {
        y: PlaneBuf {
            data: take(fb.y),
            stride: fb.y_stride,
        },
        u: PlaneBuf {
            data: take(fb.u),
            stride: fb.uv_stride,
        },
        v: PlaneBuf {
            data: take(fb.v),
            stride: fb.uv_stride,
        },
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
    fn decode_frame(
        width: u32,
        height: u32,
        qp: u8,
        tile: &[u8],
        filter_level: u8,
    ) -> oxmpeg_core::frame::Frame {
        let compressed = crate::header::write_compressed_header(true);
        let mut data = crate::header::write_uncompressed_header(
            width,
            height,
            compressed.len() as u16,
            qp,
            filter_level,
        );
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
            let tile = write_tile(width as u32, height as u32, qp, &src, true, 100);
            let frame = decode_frame(
                width as u32,
                height as u32,
                qp,
                &tile.data,
                tile.filter_level,
            );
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
