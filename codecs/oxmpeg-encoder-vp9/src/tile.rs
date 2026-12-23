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
    BWH_TAB, INTER_MODE_CTX_LUT, INTER_MODE_CTX_OFF, INTER_MODE_TREE, INTRA_TXFM_TYPE,
    INTRAMODE_TREE, KF_PARTITION_PROBS, KF_UV_MODE_PROBS, KF_Y_MODE_PROBS, SIZE_GROUP,
};
use oxmpeg_codec_vp9::header::FrameHeader;
use oxmpeg_codec_vp9::loopfilter::loop_filter_frame;
use oxmpeg_codec_vp9::mvs::{MvSearchCtx, find_ref_mvs};
use oxmpeg_codec_vp9::prob::{CoefProbArray, CountContext};
use oxmpeg_codec_vp9::quant::{get_ac_quant, get_dc_quant};
use oxmpeg_codec_vp9::recon::{FrameBuffer, Plane};
use oxmpeg_codec_vp9::refs::MvRefPair;
use oxmpeg_codec_vp9::types::{BlockPartition, BlockSize, IntraMode, ProbContext, TxSize};

use crate::bool_encoder::BoolEncoder;
use crate::coeff::{band_counts, scan_y, write_coeffs_block};
use crate::inter::{adjust_mv_for_hp, round_mv_comp, search_mv, write_mv};
use crate::residual::{
    PlaneBuf, ReconFrame, SbCoeffs, SourceFrame, choose_luma_mode, choose_uv_mode, process_block,
    process_block_inter, rank_luma_modes, rank_uv_modes, restore, snapshot, uv_tx_size,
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
    /// Reconstructed frame after the loop filter (the decoder's output
    /// frame), which is the reference for the next inter frame.
    pub recon: ReconFrame,
    /// Per-4x4 MV grid of this frame, the next frame's temporal predictor.
    pub mv_grid: Vec<MvRefPair>,
    /// Loop filter level written in the frame header.
    pub filter_level: u8,
    /// Symbol counts of this frame, fed to probability adaptation.
    pub counts: CountContext,
}

/// Reference state for coding an inter frame.
pub(crate) struct InterFrame<'a> {
    /// Filtered reconstruction of the previous frame (LAST reference).
    pub reference: &'a ReconFrame,
    /// Long-term past reconstruction (GOLDEN reference), when available.
    pub golden: Option<&'a ReconFrame>,
    /// Previous frame's MV grid, used for temporal MV prediction.
    pub prev_mv_grid: Option<&'a [MvRefPair]>,
    /// Previous frame's column count in 4x4 units.
    pub prev_cols_4x4: usize,
}

/// Copy of the inter-frame reference state carried through the tile state.
#[derive(Clone, Copy)]
struct InterCtx<'a> {
    reference: &'a ReconFrame,
    golden: Option<&'a ReconFrame>,
    prev_mv_grid: Option<&'a [MvRefPair]>,
    prev_cols_4x4: usize,
}

/// Minimal per-block record needed by the loop filter masks.
///
/// The decoder's `BlockInfo` carries modes, motion vectors and coefficients
/// for reconstruction; the filter only reads the geometry, transform sizes,
/// the skip flag and (for per-block level selection) the reference/mode.
#[derive(Clone, Copy)]
struct BlockRec {
    row: usize,
    col: usize,
    bs: BlockSize,
    tx_size: TxSize,
    uv_tx_size: TxSize,
    skip: bool,
    is_inter: bool,
    ref_frame: i8,
    inter_mode: u8,
}

/// Mutable per-frame coding state carried through the partition recursion.
#[derive(Clone)]
struct TileState<'a> {
    be: BoolEncoder,
    above: AboveContext,
    left: LeftContext,
    recon: ReconFrame,
    /// Per-4x4 MV grid of this frame (written as blocks are coded).
    mv_grid: Vec<MvRefPair>,
    /// Inter-frame reference state; `None` on keyframes.
    inter: Option<InterCtx<'a>>,
    /// Symbol counts of the final (committed) syntax, for adaptation.
    counts: CountContext,
}

/// Immutable frame parameters shared by every block.
struct FrameParams<'a> {
    src: SourceFrame<'a>,
    qp: u8,
    cols_4x4: usize,
    rows_4x4: usize,
    /// Whether this frame is an intra keyframe.
    is_keyframe: bool,
    /// Frame-level probabilities (the saved context for this frame).
    prob: ProbContext,
    /// Coefficient probabilities (the saved context for this frame).
    coef: CoefProbArray,
    /// Reference sign bias for display order; all false for a single forward
    /// reference.
    sign_bias: [bool; 3],
    /// Whether MVs use the high-precision (1/8 pel) coding.
    high_precision_mv: bool,
    /// Interpolation filter index passed to the MC kernels (1 = 8-tap
    /// regular, matching the header's fixed filter).
    filter: u8,
    skip_probs: [u8; 3],
    /// Whether the frame header selects transform sizes per block.
    tx_select: bool,
    tx8p: [u8; 2],
    tx16p: [[u8; 2]; 2],
    tx32p: [[u8; 3]; 2],
    /// Distortion per bit for the partition and mode searches.
    lambda: f64,
    /// Lambda scale (percent) for the transform-size decision.
    tx_lambda_pct: u32,
    /// Force the 64x64 root to split into 32x32 quadrants (the `sb_size = 32`
    /// option). VP9 has no superblock-size field in the bitstream, so this is
    /// the closest legal 32x32-superblock emulation: the tile grid is still
    /// 64x64, but no block larger than 32x32 is coded.
    force_sb32: bool,
    /// Whether the partition planner uses the exact RD block search for each
    /// candidate cost (instead of the cheap prediction-SSE ranking).
    part_rd: u64,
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
    counts: Option<&mut CountContext>,
) {
    let t = tx as u8;
    match max_tx {
        1 => {
            be.put(t == 1, tx8p[c]);
            if let Some(cn) = counts {
                cn.tx8p[c][t as usize] += 1;
            }
        }
        2 => {
            be.put(t != 0, tx16p[c][0]);
            if t != 0 {
                be.put(t == 2, tx16p[c][1]);
            }
            if let Some(cn) = counts {
                cn.tx16p[c][t as usize] += 1;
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
            if let Some(cn) = counts {
                cn.tx32p[c][t as usize] += 1;
            }
        }
        _ => {}
    }
}

/// Distortion-per-bit weight for the partition and mode searches.
///
/// `mode == 0` keeps the legacy heuristic `0.85 * ac_quant(qp)^2`.
///
/// `mode == 1` applies libvpx's lambda scaled to this encoder's units.
/// libvpx computes `rdmult = dc_quant^2 * (factor + 0.001 * qindex)` with
/// `factor` 4.35 for key frames, 4.25 for golden-frame refreshes and 4.15
/// otherwise, then compares candidates with
/// `RDCOST = rate_512 * rdmult / 2^9 + dist * 2^7`, where `rate_512` is the
/// cost in units of 1/512 bit and `dist = 16 * SSE`. Rearranged to
/// `SSE + rate * lambda` that is `lambda = rdmult / (16 * 2^7)`. Golden frames
/// use the inter factor here; the encoder never refreshes golden outside a
/// small fraction of frames and the difference is 2.4%.
fn rd_lambda_sse_per_bit(qp: u8, is_keyframe: bool, mode: u64) -> f64 {
    if mode == 1 {
        let q = f64::from(get_dc_quant(qp, 0, 8));
        let factor = if is_keyframe { 4.35 } else { 4.15 };
        (q * q * (factor + 0.001 * f64::from(qp))) / 2048.0
    } else {
        0.85 * f64::from(get_ac_quant(qp, 0, 8)).powi(2)
    }
}

/// Write the tile bitstream for one frame.
///
/// `inter` selects the frame type: `None` writes an intra keyframe, `Some`
/// writes an inter frame that predicts from the previous reconstruction.
// Port of the decoder's tile entry (geometry, source, options, reference
// state, probability contexts): bundling them would obscure the mapping.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_tile(
    width: u32,
    height: u32,
    qp: u8,
    src: &SourceFrame<'_>,
    tx_select: bool,
    tx_lambda_pct: u32,
    sb_size: u32,
    rd_lambda: u64,
    part_rd: u64,
    inter: Option<&InterFrame<'_>>,
    prob: &ProbContext,
    coef: &CoefProbArray,
) -> TileResult {
    // Same geometry as `TileDecodeContext::new` in the decoder.
    let cols_4x4 = width.div_ceil(8) as usize * 2;
    let rows_4x4 = height.div_ceil(8) as usize * 2;
    let sb_cols = cols_4x4.div_ceil(16);
    let sb_rows = rows_4x4.div_ceil(16);
    let is_keyframe = inter.is_none();

    let mut above = AboveContext::new(cols_4x4, sb_cols);
    above.reset(is_keyframe);
    let probs = prob.clone();
    let mut st = TileState {
        // `BoolEncoder::new` writes the priming bit, which is the tile marker.
        be: BoolEncoder::new(),
        above,
        left: LeftContext::new(),
        recon: ReconFrame::new(width, height),
        mv_grid: vec![MvRefPair::default(); rows_4x4 * cols_4x4],
        inter: inter.map(|i| InterCtx {
            reference: i.reference,
            golden: i.golden,
            prev_mv_grid: i.prev_mv_grid,
            prev_cols_4x4: i.prev_cols_4x4,
        }),
        counts: CountContext::default(),
    };
    let fp = FrameParams {
        src: *src,
        qp,
        cols_4x4,
        rows_4x4,
        is_keyframe,
        prob: probs.clone(),
        coef: *coef,
        sign_bias: [false; 3],
        high_precision_mv: true,
        filter: 1,
        skip_probs: probs.skip,
        tx_select,
        tx8p: probs.tx8p,
        tx16p: probs.tx16p,
        tx32p: probs.tx32p,
        lambda: rd_lambda_sse_per_bit(qp, is_keyframe, rd_lambda),
        tx_lambda_pct,
        force_sb32: sb_size == 32,
        part_rd,
    };

    let mut blocks: Vec<BlockRec> = Vec::new();
    for sb_row in 0..sb_rows {
        st.left.reset(is_keyframe);
        for sb_col in 0..sb_cols {
            let base = st.clone();
            let (plan, _) = plan_sb(&mut st, &fp, sb_row * 16, sb_col * 16, 0);
            // The search may have run with cheap block coding; re-code the
            // chosen plan for real so every leaf gets the full mode search.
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
        mv_grid: st.mv_grid,
        filter_level,
        counts: st.counts,
    }
}

/// Walk `tree` from the root to `target` and return
/// `(tree node, branch bit)` pairs along the path.
///
/// The node index matters: probability tables are indexed by tree node, and
/// some paths skip nodes (HOR_UP visits 0,1,2,3,6,7,8).
pub(crate) fn tree_path(tree: &[[i8; 2]], target: i8) -> Vec<(usize, bool)> {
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
fn partition_p(
    st: &TileState<'_>,
    fp: &FrameParams<'_>,
    row: usize,
    col: usize,
    bl: usize,
) -> (usize, [u8; 3]) {
    let row7 = (row >> 1) & 7;
    let above_bit = if col < st.above.partition.len() {
        (st.above.partition[col] >> (3 - bl as u8)) & 1
    } else {
        0
    };
    let left_bit = (st.left.partition[row7] >> (3 - bl as u8)) & 1;
    let c = (above_bit | (left_bit << 1)) as usize;
    let p = if fp.is_keyframe {
        KF_PARTITION_PROBS[bl][c]
    } else {
        fp.prob.partition[bl][above_bit as usize][left_bit as usize]
    };
    (c, p)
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
    st: &mut TileState<'_>,
    fp: &FrameParams<'_>,
    row: usize,
    col: usize,
    bl: usize,
    bp: BlockPartition,
    cheap: bool,
    record: bool,
    mut blocks: Option<&mut Vec<BlockRec>>,
) -> Cost {
    let hbs = 8 >> bl;
    let bs = bs_from_bl_bp(bl, bp as usize);
    let mut cost = write_block(st, fp, row, col, bs, cheap, record, blocks.as_deref_mut());
    // At a row/column overhang the decoder codes only the half block that
    // still intersects the frame.
    if bp == BlockPartition::H && row + hbs < fp.rows_4x4 {
        cost = cost.merge(write_block(
            st,
            fp,
            row + hbs,
            col,
            bs,
            cheap,
            record,
            blocks,
        ));
    } else if bp == BlockPartition::V && col + hbs < fp.cols_4x4 {
        cost = cost.merge(write_block(
            st,
            fp,
            row,
            col + hbs,
            bs,
            cheap,
            record,
            blocks,
        ));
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
    st: &mut TileState<'_>,
    fp: &FrameParams<'_>,
    row: usize,
    col: usize,
    bl: usize,
) -> (Plan, Cost) {
    let hbs = 8 >> bl;
    let (_, p) = partition_p(st, fp, row, col, bl);
    let cols = fp.cols_4x4;
    let rows = fp.rows_4x4;

    if bl == 3 {
        // 8x8 is the leaf level: always a full partition tree, always NONE.
        st.be.put(false, p[0]);
        let cost = write_block(
            st,
            fp,
            row,
            col,
            bs_from_bl_bp(bl, 0),
            fp.part_rd == 0,
            false,
            None,
        );
        return (Plan::Blocks(BlockPartition::None), cost);
    }

    if bl == 0 && fp.force_sb32 {
        // Forced 32x32 root: code SPLIT and search each quadrant the decoder
        // can read at this position, never considering a 64x64 or 64x32/32x64
        // block.
        let bits_before = st.be.output_bits();
        let coords: Vec<(usize, usize)> = if col + hbs < cols && row + hbs < rows {
            write_partition(&mut st.be, &p, BlockPartition::Split);
            vec![
                (row, col),
                (row, col + hbs),
                (row + hbs, col),
                (row + hbs, col + hbs),
            ]
        } else if col + hbs < cols {
            st.be.put(true, p[1]);
            vec![(row, col), (row, col + hbs)]
        } else if row + hbs < rows {
            st.be.put(true, p[2]);
            vec![(row, col), (row + hbs, col)]
        } else {
            // Corner: SPLIT is forced and only the top-left child exists.
            let (plan, cost) = plan_sb(st, fp, row, col, bl + 1);
            return (Plan::Split(vec![plan]), cost);
        };
        let mut total = Cost::default();
        let mut plans = Vec::with_capacity(coords.len());
        for (r, c) in coords {
            let (plan, child) = plan_sb(st, fp, r, c, bl + 1);
            plans.push(plan);
            total = total.merge(child);
        }
        total.bits = st.be.output_bits() - bits_before;
        return (Plan::Split(plans), total);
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

    let mut best: Option<(Plan, Cost, TileState<'_>)> = None;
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
            let cost = write_partition_blocks(
                &mut trial,
                fp,
                row,
                col,
                bl,
                bp,
                fp.part_rd == 0,
                false,
                None,
            );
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
    st: &mut TileState<'_>,
    fp: &FrameParams<'_>,
    row: usize,
    col: usize,
    bl: usize,
    plan: &Plan,
    blocks: &mut Vec<BlockRec>,
) -> Cost {
    let hbs = 8 >> bl;
    let (c, p) = partition_p(st, fp, row, col, bl);
    let cols = fp.cols_4x4;
    let rows = fp.rows_4x4;

    if bl == 3 {
        st.be.put(false, p[0]);
        // The decoder records the 8x8 leaf's NONE partition.
        st.counts.partition[0][bl][c][0] += 1;
        return write_block(
            st,
            fp,
            row,
            col,
            bs_from_bl_bp(bl, 0),
            false,
            true,
            Some(blocks),
        );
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
            // At an overhang the decoder still records the partition type it
            // derived from the single bit (H or V).
            st.counts.partition[0][bl][c][*bp as usize] += 1;
            write_partition_blocks(st, fp, row, col, bl, *bp, false, true, Some(blocks))
        }
        Plan::Split(children) => {
            if col + hbs < cols && row + hbs < rows {
                write_partition(&mut st.be, &p, BlockPartition::Split);
            } else if col + hbs < cols {
                st.be.put(true, p[1]);
            } else if row + hbs < rows {
                st.be.put(true, p[2]);
            }
            // Corner nodes write no partition bit, but the decoder records
            // the forced split all the same.
            st.counts.partition[0][bl][c][BlockPartition::Split as usize] += 1;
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
    coef: &CoefProbArray,
    mode: IntraMode,
    is_inter: bool,
    col: usize,
    row: usize,
    end_x: usize,
    end_y: usize,
    tx_size: TxSize,
    mut counts: Option<&mut CountContext>,
) {
    let tx_step = 1usize << (tx_size as usize);
    let p = &coef[tx_size as usize][0][usize::from(is_inter)];
    let ci = [tx_size as usize, 0, usize::from(is_inter)];
    // Inter blocks always use the DCT_DCT scan.
    let tx_type = if is_inter {
        0
    } else {
        INTRA_TXFM_TYPE[mode as usize] as usize
    };
    let (scan, nb) = scan_y(tx_size, tx_type);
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
                let eob = write_coeffs_block(
                    be,
                    &coefs[idx],
                    p,
                    nnz,
                    scan,
                    nb,
                    &bc,
                    counts.as_deref_mut(),
                    ci,
                );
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
    coef: &CoefProbArray,
    is_inter: bool,
    col: usize,
    row: usize,
    end_x: usize,
    end_y: usize,
    uv_tx: TxSize,
    mut counts: Option<&mut CountContext>,
) {
    let tx_step = 1usize << (uv_tx as usize);
    let p = &coef[uv_tx as usize][1][usize::from(is_inter)];
    let ci = [uv_tx as usize, 1, usize::from(is_inter)];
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
                let eob = write_coeffs_block(
                    be,
                    &coefs[idx],
                    p,
                    nnz,
                    scan,
                    nb,
                    &bc,
                    counts.as_deref_mut(),
                    ci,
                );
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

/// One block's committed coding decision.
struct CodedBlock {
    kind: CodedKind,
    coefs: SbCoeffs,
    sse: u64,
    tx_size: TxSize,
}

/// Intra or inter coding of one block.
#[derive(Clone, Copy)]
enum CodedKind {
    Intra {
        y: IntraMode,
        uv: IntraMode,
    },
    /// Inter block: reference index (0 = LAST, 1 = GOLDEN), inter mode and MV.
    Inter {
        ref_idx: u8,
        mode: u8,
        mv: [i16; 2],
    },
}

/// Inter mode values as they appear in `INTER_MODE_TREE` (vp9shared.h).
const NEARESTMV: u8 = 10;
const ZEROMV: u8 = 12;
const NEWMV: u8 = 13;

/// Code one leaf block: skip flag, modes, coefficients and context updates.
///
/// With `cheap` the mode search only ranks predictions and codes the best
/// pair once with a 4x4 transform. Otherwise the joint (luma, chroma, tx)
/// search in `rd_search_block` compares fully coded candidates by a
/// Lagrangian cost of reconstructed SSE plus the actual boolean-coder output
/// bits, and the winner is coded for real. On inter frames the intra winner
/// competes with the inter candidates (ZEROMV, NEARESTMV and, in the full
/// search, NEWMV with a searched MV). Returns the block's distortion and
/// coded bits.
// Mirrors the decoder's block path (state, frame params, position, size,
// search flags, output records).
#[allow(clippy::too_many_arguments)]
fn write_block(
    st: &mut TileState<'_>,
    fp: &FrameParams<'_>,
    row: usize,
    col: usize,
    bs: BlockSize,
    cheap: bool,
    record: bool,
    blocks: Option<&mut Vec<BlockRec>>,
) -> Cost {
    let bits_before = st.be.output_bits();
    let end_x = (BWH_TAB[1][bs as usize][0] as usize * 2).min(fp.cols_4x4.saturating_sub(col));
    let end_y = (BWH_TAB[1][bs as usize][1] as usize * 2).min(fp.rows_4x4.saturating_sub(row));

    let coded = if end_x == 0 || end_y == 0 {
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
        CodedBlock {
            kind: CodedKind::Intra { y: mode, uv: mode },
            coefs,
            sse,
            tx_size: TxSize::Tx4x4,
        }
    } else if fp.is_keyframe {
        let (y, uv, coefs, sse, tx) = if cheap {
            cheap_intra(st, fp, row, col, bs)
        } else {
            rd_search_block(st, fp, row, col, bs, end_x, end_y)
        };
        CodedBlock {
            kind: CodedKind::Intra { y, uv },
            coefs,
            sse,
            tx_size: tx,
        }
    } else {
        rd_search_inter_frame(st, fp, row, col, bs, end_x, end_y, cheap)
    };
    // Skipped inter blocks code no tx size: the decoder derives it (max_tx
    // under TX_MODE_SELECT) and stores that in the above/left tx context.
    let mut coded = coded;
    if !fp.is_keyframe && matches!(coded.kind, CodedKind::Inter { .. }) && coded.coefs.is_empty() {
        coded.tx_size = if fp.tx_select {
            TxSize::try_from(MAX_TX_FOR_BS[bs as usize]).unwrap_or(TxSize::Tx4x4)
        } else {
            TxSize::Tx4x4
        };
    }

    if let Some(blocks) = blocks {
        blocks.push(BlockRec {
            row,
            col,
            bs,
            tx_size: coded.tx_size,
            uv_tx_size: uv_tx_size(bs, coded.tx_size, true, true),
            skip: coded.coefs.is_empty(),
            is_inter: matches!(coded.kind, CodedKind::Inter { .. }),
            ref_frame: match coded.kind {
                CodedKind::Inter { ref_idx, .. } => ref_idx as i8,
                CodedKind::Intra { .. } => -1,
            },
            inter_mode: match coded.kind {
                CodedKind::Inter { mode, .. } => mode,
                CodedKind::Intra { .. } => 0,
            },
        });
    }

    write_block_bits(
        &mut st.be,
        &mut st.above,
        &mut st.left,
        &st.mv_grid,
        st.inter,
        fp,
        coded.kind,
        &coded.coefs,
        coded.tx_size,
        row,
        col,
        bs,
        end_x,
        end_y,
        if record { Some(&mut st.counts) } else { None },
    );
    commit_block_contexts(
        &mut st.above,
        &mut st.left,
        &mut st.mv_grid,
        fp,
        &coded,
        row,
        col,
        bs,
    );

    Cost {
        sse: coded.sse,
        bits: st.be.output_bits() - bits_before,
    }
}

/// Cheap intra decision: rank by prediction SSE, then code the best pair.
fn cheap_intra(
    st: &mut TileState<'_>,
    fp: &FrameParams<'_>,
    row: usize,
    col: usize,
    bs: BlockSize,
) -> (IntraMode, IntraMode, SbCoeffs, u64, TxSize) {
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
}

/// Per-block RD search on an inter frame: the intra winner competes with the
/// inter candidates of the single LAST reference.
#[allow(clippy::too_many_arguments)]
fn rd_search_inter_frame(
    st: &mut TileState<'_>,
    fp: &FrameParams<'_>,
    row: usize,
    col: usize,
    bs: BlockSize,
    end_x: usize,
    end_y: usize,
    cheap: bool,
) -> CodedBlock {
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
    let restore_all = |recon: &mut ReconFrame| {
        restore(&mut recon.y, x0, y0, w, h, &snap_y);
        restore(&mut recon.u, uv_x0, uv_y0, uv_w, uv_h, &snap_u);
        restore(&mut recon.v, uv_x0, uv_y0, uv_w, uv_h, &snap_v);
    };

    let (kind, coefs, sse, tx) = if cheap {
        let (y, uv, coefs, sse, tx) = cheap_intra(st, fp, row, col, bs);
        (CodedKind::Intra { y, uv }, coefs, sse, tx)
    } else {
        let (y, uv, coefs, sse, tx) = rd_search_block(st, fp, row, col, bs, end_x, end_y);
        (CodedKind::Intra { y, uv }, coefs, sse, tx)
    };
    let lambda = fp.lambda;
    let mut best = CodedBlock {
        kind,
        coefs,
        sse,
        tx_size: tx,
    };
    let mut best_rd = best.sse as f64
        + lambda
            * syntax_bits(
                st,
                fp,
                best.kind,
                &best.coefs,
                best.tx_size,
                row,
                col,
                bs,
                end_x,
                end_y,
            );

    if let Some(inter) = st.inter {
        // LAST always, GOLDEN when a long-term reference is available.
        let mut refs: Vec<(u8, &ReconFrame)> = vec![(0, inter.reference)];
        if let Some(golden) = inter.golden {
            refs.push((1, golden));
        }
        for (ref_idx, reference) in refs {
            let pmv = predicted_mv(
                fp,
                Some(inter),
                &st.mv_grid,
                &st.above,
                &st.left,
                row,
                col,
                bs,
                ref_idx,
            );
            let mut candidates: Vec<(u8, [i16; 2])> = vec![(ZEROMV, [0, 0]), (NEARESTMV, pmv)];
            if !cheap {
                let searched = adjust_mv_for_hp(
                    search_mv(reference, &fp.src, row, col, bs, pmv),
                    pmv,
                    fp.high_precision_mv,
                );
                if searched != pmv && searched != [0, 0] {
                    candidates.push((NEWMV, searched));
                }
            }
            for (mode, mv) in candidates {
                restore_all(&mut st.recon);
                let (coefs, sse) = process_block_inter(
                    &mut st.recon,
                    &fp.src,
                    reference,
                    row,
                    col,
                    bs,
                    mv,
                    fp.qp,
                    TxSize::Tx4x4,
                    fp.filter,
                );
                let kind = CodedKind::Inter { ref_idx, mode, mv };
                let bits = syntax_bits(
                    st,
                    fp,
                    kind,
                    &coefs,
                    TxSize::Tx4x4,
                    row,
                    col,
                    bs,
                    end_x,
                    end_y,
                );
                let rd = sse as f64 + lambda * bits;
                if rd < best_rd {
                    best_rd = rd;
                    best = CodedBlock {
                        kind,
                        coefs,
                        sse,
                        tx_size: TxSize::Tx4x4,
                    };
                }
            }
        }
    }

    // Re-code the winner so the committed reconstruction matches the syntax
    // that will be written.
    restore_all(&mut st.recon);
    match best.kind {
        CodedKind::Intra { y, uv } => {
            let (coefs, sse) = process_block(
                &mut st.recon,
                &fp.src,
                row,
                col,
                bs,
                y,
                uv,
                fp.qp,
                true,
                best.tx_size,
            );
            best.coefs = coefs;
            best.sse = sse;
        }
        CodedKind::Inter { ref_idx, mv, .. } => {
            let inter = st.inter.expect("inter candidate on an inter frame");
            let reference = if ref_idx == 1 {
                inter.golden.expect("golden reference on a golden block")
            } else {
                inter.reference
            };
            let (coefs, sse) = process_block_inter(
                &mut st.recon,
                &fp.src,
                reference,
                row,
                col,
                bs,
                mv,
                fp.qp,
                TxSize::Tx4x4,
                fp.filter,
            );
            best.coefs = coefs;
            best.sse = sse;
        }
    }
    best
}

/// Predicted MV for the LAST reference, exactly as `fill_mv` computes it for
/// NEARESTMV / NEWMV on a >= 8x8 block: `find_ref_mvs` with the nearest
/// index, then the half-pel rounding applied when high precision is off or
/// the MV is large.
#[allow(clippy::too_many_arguments)]
fn predicted_mv(
    fp: &FrameParams<'_>,
    inter: Option<InterCtx<'_>>,
    grid: &[MvRefPair],
    above: &AboveContext,
    left: &LeftContext,
    row: usize,
    col: usize,
    bs: BlockSize,
    ref_idx: u8,
) -> [i16; 2] {
    let Some(inter) = inter else {
        return [0, 0];
    };
    let row7 = (row >> 1) & 7;
    let bw4 = BWH_TAB[1][bs as usize][0] as i32 * 2;
    let bh4 = BWH_TAB[1][bs as usize][1] as i32 * 2;
    let clamp16 = |v: i32| v.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
    let ctx = MvSearchCtx {
        min_mv: [
            clamp16(-(128 + col as i32 * 32)),
            clamp16(-(128 + row as i32 * 32)),
        ],
        max_mv: [
            clamp16(128 + (fp.cols_4x4 as i32 - col as i32 - bw4) * 32),
            clamp16(128 + (fp.rows_4x4 as i32 - row as i32 - bh4) * 32),
        ],
        tile_col_start: 0,
        cols_4x4: fp.cols_4x4,
        rows_4x4: fp.rows_4x4,
        sign_bias: fp.sign_bias,
    };
    let mut pmv = [0i16; 2];
    find_ref_mvs(
        &ctx,
        grid,
        inter.prev_mv_grid,
        inter.prev_cols_4x4,
        &above.mv,
        &left.mv,
        &mut pmv,
        ref_idx as i8,
        0,  // z
        0,  // idx: nearest
        -1, // sb: block level
        row,
        col,
        row7,
        bs,
        &[[[0i16; 2]; 2]; 4],
        inter.prev_mv_grid.is_some(),
    );
    // fill_mv rounds the prediction when high precision is off or the MV is
    // too large.
    let hp = fp.high_precision_mv && pmv[0].abs() < 64 && pmv[1].abs() < 64;
    if hp {
        pmv
    } else {
        [round_mv_comp(pmv[0]), round_mv_comp(pmv[1])]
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
    st: &mut TileState<'_>,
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
                    st,
                    fp,
                    CodedKind::Intra {
                        y: y_mode,
                        uv: uv_mode,
                    },
                    &coefs,
                    tx,
                    row,
                    col,
                    bs,
                    end_x,
                    end_y,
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

/// Actual coded bits of one block's syntax (skip flag, modes, tokens, MV),
/// measured by coding it into a scratch copy of the current context.
#[allow(clippy::too_many_arguments)]
fn syntax_bits(
    st: &TileState<'_>,
    fp: &FrameParams<'_>,
    kind: CodedKind,
    coefs: &SbCoeffs,
    tx_size: TxSize,
    row: usize,
    col: usize,
    bs: BlockSize,
    end_x: usize,
    end_y: usize,
) -> f64 {
    let mut be = st.be.clone();
    let mut above = st.above.clone();
    let mut left = st.left.clone();
    let before = be.output_bits();
    write_block_bits(
        &mut be,
        &mut above,
        &mut left,
        &st.mv_grid,
        st.inter,
        fp,
        kind,
        coefs,
        tx_size,
        row,
        col,
        bs,
        end_x,
        end_y,
        None,
    );
    be.output_bits() - before
}

/// Write one block's syntax bits (everything the decoder reads for it).
///
/// `grid` is the current MV grid, read for MV prediction; context updates are
/// not applied here (see `commit_block_contexts`), so the same function
/// scores candidates on scratch copies and writes the winner for real.
#[allow(clippy::too_many_arguments)]
// `counts` is reborrowed (`as_deref_mut`) for every plane of the block: it is
// used again after each call, so it must not be moved.
#[allow(clippy::needless_option_as_deref)]
fn write_block_bits(
    be: &mut BoolEncoder,
    above: &mut AboveContext,
    left: &mut LeftContext,
    grid: &[MvRefPair],
    inter: Option<InterCtx<'_>>,
    fp: &FrameParams<'_>,
    kind: CodedKind,
    coefs: &SbCoeffs,
    tx_size: TxSize,
    row: usize,
    col: usize,
    bs: BlockSize,
    end_x: usize,
    end_y: usize,
    mut counts: Option<&mut CountContext>,
) {
    let row7 = (row >> 1) & 7;
    let skip = coefs.is_empty();
    let is_intra = matches!(kind, CodedKind::Intra { .. });

    // --- skip flag ---
    let skip_c = (usize::from(left.skip[row7])
        + usize::from(above.skip.get(col).copied().unwrap_or(0)))
    .min(2);
    be.put(skip, fp.skip_probs[skip_c]);
    if let Some(cn) = counts.as_deref_mut() {
        cn.skip[skip_c][usize::from(skip)] += 1;
    }

    // --- intra/inter flag (inter frames only) ---
    if !fp.is_keyframe {
        let have_a = row > 0;
        let have_l = col > 0;
        let c = if have_a && have_l {
            let ai = above.intra.get(col).copied().unwrap_or(1) as usize;
            let li = left.intra[row7] as usize;
            let s = ai + li;
            s + usize::from(s == 2)
        } else if have_a {
            2 * above.intra.get(col).copied().unwrap_or(1) as usize
        } else if have_l {
            2 * left.intra[row7] as usize
        } else {
            0
        };
        be.put(!is_intra, fp.prob.intra[c.min(3)]);
        if let Some(cn) = counts.as_deref_mut() {
            cn.intra[c.min(3)][usize::from(!is_intra)] += 1;
        }
    }

    // --- transform size ---
    if fp.tx_select {
        let max_tx = MAX_TX_FOR_BS[bs as usize];
        // The decoder only reads a tx size for intra blocks or coded inter
        // residuals.
        if max_tx > 0 && (is_intra || !skip) {
            let c = tx_size_ctx(above, left, row, col, max_tx);
            write_tx_size(
                be,
                fp.tx8p,
                fp.tx16p,
                fp.tx32p,
                c,
                max_tx,
                tx_size,
                counts.as_deref_mut(),
            );
        }
    }

    // --- modes ---
    match kind {
        CodedKind::Intra { y, uv } => {
            if fp.is_keyframe {
                let a = (above.y_mode.get(col * 2).copied().unwrap_or(2) as usize).min(9);
                let l = (left.y_mode[row7 * 2] as usize).min(9);
                write_intra_mode(be, y, &KF_Y_MODE_PROBS[a][l]);
                let last_y = (y as usize).min(9);
                write_intra_mode(be, uv, &KF_UV_MODE_PROBS[last_y]);
            } else {
                let sz = SIZE_GROUP[bs as usize] as usize;
                write_intra_mode(be, y, &fp.prob.y_mode[sz]);
                let last_y = (y as usize).min(9);
                write_intra_mode(be, uv, &fp.prob.uv_mode[last_y]);
                if let Some(cn) = counts.as_deref_mut() {
                    cn.y_mode[sz][y as usize] += 1;
                    cn.uv_mode[last_y][uv as usize] += 1;
                }
            }
        }
        CodedKind::Inter { ref_idx, mode, mv } => {
            let c0 = single_ref_ctx_0(above, left, col, row7, row > 0, col > 0, 0);
            let is_last = ref_idx == 0;
            // First bit: 0 = LAST, 1 = GOLDEN or ALTREF.
            be.put(!is_last, fp.prob.single_ref[c0][0]);
            if let Some(cn) = counts.as_deref_mut() {
                cn.single_ref[c0][0][usize::from(!is_last)] += 1;
            }
            if !is_last {
                // Second bit: 0 = GOLDEN, 1 = ALTREF (only GOLDEN is used).
                let c2 = single_ref_ctx_1(above, left, col, row7, row > 0, col > 0, 0);
                be.put(false, fp.prob.single_ref[c2][1]);
                if let Some(cn) = counts.as_deref_mut() {
                    cn.single_ref[c2][1][0] += 1;
                }
            }
            let c = inter_mode_ctx(above, left, row7, col, bs);
            for (node, bit) in tree_path(&INTER_MODE_TREE, mode as i8) {
                be.put(bit, fp.prob.mv_mode[c][node]);
            }
            if let Some(cn) = counts.as_deref_mut() {
                cn.mv_mode[c][(mode - 10) as usize] += 1;
            }
            if mode == NEWMV {
                let pmv = predicted_mv(fp, inter, grid, above, left, row, col, bs, ref_idx);
                write_mv(
                    be,
                    mv,
                    pmv,
                    &fp.prob,
                    fp.high_precision_mv,
                    counts.as_deref_mut(),
                );
            }
        }
    }

    // --- coefficients ---
    if skip {
        zero_nnz_ctx(above, left, bs, col, row);
    } else {
        let is_inter = !is_intra;
        let y_mode = match kind {
            CodedKind::Intra { y, .. } => y,
            CodedKind::Inter { .. } => IntraMode::DcPred,
        };
        write_coef_luma(
            be,
            above,
            left,
            &coefs.y,
            &fp.coef,
            y_mode,
            is_inter,
            col,
            row,
            end_x,
            end_y,
            tx_size,
            counts.as_deref_mut(),
        );
        let uv_tx = uv_tx_size(bs, tx_size, true, true);
        write_coef_chroma(
            be,
            above,
            left,
            1,
            &coefs.u,
            &fp.coef,
            is_inter,
            col,
            row,
            end_x >> 1,
            end_y >> 1,
            uv_tx,
            counts.as_deref_mut(),
        );
        write_coef_chroma(
            be,
            above,
            left,
            2,
            &coefs.v,
            &fp.coef,
            is_inter,
            col,
            row,
            end_x >> 1,
            end_y >> 1,
            uv_tx,
            counts.as_deref_mut(),
        );
    }
}

/// Apply one block's context updates, mirroring the decoder's `SET_CTXS` and
/// MV-context bookkeeping.
// Contexts, grid and block record: the decoder's update path takes the same
// state, so bundling it would obscure the correspondence.
#[allow(clippy::too_many_arguments)]
fn commit_block_contexts(
    above: &mut AboveContext,
    left: &mut LeftContext,
    grid: &mut [MvRefPair],
    fp: &FrameParams<'_>,
    block: &CodedBlock,
    row: usize,
    col: usize,
    bs: BlockSize,
) {
    let row7 = (row >> 1) & 7;
    let skip = block.coefs.is_empty();
    let is_inter = matches!(block.kind, CodedKind::Inter { .. });
    let mode_ctx_val = match block.kind {
        // For >= 8x8 intra blocks all four y modes are equal.
        CodedKind::Intra { y, .. } => y as u8,
        CodedKind::Inter { mode, .. } => mode,
    };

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
            above.tx_size[c] = block.tx_size as u8;
        }
        if c < above.partition.len() {
            above.partition[c] = above_part;
        }
    }
    for i in 0..h4 {
        let r = row7 + i;
        if r < 8 {
            left.skip[r] = u8::from(skip);
            left.tx_size[r] = block.tx_size as u8;
            left.partition[r] = left_part;
        }
    }

    if fp.is_keyframe {
        // Keyframe mode context: 2 entries per 4x4 column / row.
        let bw = BWH_TAB[0][bs as usize][0] as usize;
        let bh = BWH_TAB[1][bs as usize][1] as usize;
        let base_a = col * 2;
        let end_a = (base_a + bw * 2).min(above.y_mode.len());
        if base_a < end_a {
            above.y_mode[base_a..end_a].fill(mode_ctx_val);
        }
        let base_l = row7 * 2;
        let end_l = (base_l + bh * 2).min(left.y_mode.len());
        if base_l < end_l {
            left.y_mode[base_l..end_l].fill(mode_ctx_val);
        }
        return;
    }

    // Inter-frame context: 1 entry per 4x4 for intra/comp/ref, 1 per 8x8 for
    // the mode context.
    let ref_idx = match block.kind {
        CodedKind::Inter { ref_idx, .. } => ref_idx,
        CodedKind::Intra { .. } => 0,
    };
    for i in 0..w4 {
        let c = col + i;
        if c < above.intra.len() {
            above.intra[c] = u8::from(!is_inter);
        }
        if c < above.comp.len() {
            above.comp[c] = 0;
        }
        if is_inter && c < above.ref_frame.len() {
            above.ref_frame[c] = ref_idx;
        }
    }
    let bw = BWH_TAB[1][bs as usize][0] as usize;
    let col8 = col / 2;
    for i in 0..bw {
        let c = col8 + i;
        if c < above.y_mode.len() {
            above.y_mode[c] = mode_ctx_val;
        }
    }
    for i in 0..h4 {
        let r = row7 + i;
        if r < 8 {
            left.intra[r] = u8::from(!is_inter);
            left.comp[r] = 0;
            if is_inter {
                left.ref_frame[r] = ref_idx;
            }
            left.y_mode[r] = mode_ctx_val;
        }
    }

    update_mv_ctx(above, left, grid, fp, block, row, col, bs, row7);
}

/// Update the above/left MV context and this frame's MV grid after coding an
/// inter block, mirroring the decoder's `update_mv_ctx`.
#[allow(clippy::too_many_arguments)]
fn update_mv_ctx(
    above: &mut AboveContext,
    left: &mut LeftContext,
    grid: &mut [MvRefPair],
    fp: &FrameParams<'_>,
    block: &CodedBlock,
    row: usize,
    col: usize,
    bs: BlockSize,
    row7: usize,
) {
    let is_intra = matches!(block.kind, CodedKind::Intra { .. });
    let (mv, ref_idx) = match block.kind {
        CodedKind::Inter { mv, ref_idx, .. } => (mv, ref_idx),
        CodedKind::Intra { .. } => ([0, 0], 0),
    };
    let w4 = BWH_TAB[1][bs as usize][0] as usize;
    let h4 = BWH_TAB[1][bs as usize][1] as usize;

    if !is_intra {
        for n in 0..w4 * 4 {
            let idx = col * 2 + n;
            if idx < above.mv.len() {
                above.mv[idx] = [mv, [0, 0]];
            }
        }
        for n in 0..h4 * 2 {
            let idx = row7 * 2 + n;
            if idx < left.mv.len() {
                left.mv[idx] = [mv, [0, 0]];
            }
        }
    }

    let grid_w4 = BWH_TAB[0][bs as usize][0] as usize;
    let grid_h4 = BWH_TAB[0][bs as usize][1] as usize;
    for y in 0..grid_h4 {
        let gr = row + y;
        for x in 0..grid_w4 {
            let gc = col + x;
            if gc >= fp.cols_4x4 || gr >= fp.rows_4x4 {
                continue;
            }
            let idx = gr * fp.cols_4x4 + gc;
            if idx < grid.len() {
                grid[idx] = if is_intra {
                    MvRefPair::default()
                } else {
                    MvRefPair {
                        mv: [mv, [0, 0]],
                        ref_frame: [ref_idx as i8, -1],
                    }
                };
            }
        }
    }
}

/// First single-reference context, mirroring FFmpeg vp9block.c:446-500.
fn single_ref_ctx_0(
    above: &AboveContext,
    left: &LeftContext,
    col: usize,
    row7: usize,
    have_a: bool,
    have_l: bool,
    fcr: u8,
) -> usize {
    if have_a && above.intra.get(col).copied().unwrap_or(1) == 0 {
        if have_l && left.intra[row7] == 0 {
            let lc = left.comp[row7] != 0;
            let ac = above.comp.get(col).copied().unwrap_or(0) != 0;
            if lc {
                if ac {
                    1 + usize::from(
                        fcr == 0
                            || left.ref_frame[row7] == 0
                            || above.ref_frame.get(col).copied().unwrap_or(0) == 0,
                    )
                } else {
                    let ar = above.ref_frame.get(col).copied().unwrap_or(0);
                    3 * usize::from(ar == 0) + usize::from(fcr == 0 || left.ref_frame[row7] == 0)
                }
            } else if ac {
                let lr = left.ref_frame[row7];
                3 * usize::from(lr == 0)
                    + usize::from(fcr == 0 || above.ref_frame.get(col).copied().unwrap_or(0) == 0)
            } else {
                let lr = left.ref_frame[row7];
                let ar = above.ref_frame.get(col).copied().unwrap_or(0);
                2 * usize::from(lr == 0) + 2 * usize::from(ar == 0)
            }
        } else {
            let ai = above.intra.get(col).copied().unwrap_or(1) != 0;
            if ai {
                2
            } else {
                let ac = above.comp.get(col).copied().unwrap_or(0) != 0;
                if ac {
                    1 + usize::from(fcr == 0 || above.ref_frame.get(col).copied().unwrap_or(0) == 0)
                } else {
                    4 * usize::from(above.ref_frame.get(col).copied().unwrap_or(0) == 0)
                }
            }
        }
    } else if have_l && left.intra[row7] == 0 {
        let lc = left.comp[row7] != 0;
        if lc {
            1 + usize::from(fcr == 0 || left.ref_frame[row7] == 0)
        } else {
            4 * usize::from(left.ref_frame[row7] == 0)
        }
    } else {
        2
    }
}

/// Single-reference context for the second reference bit (GOLDEN vs
/// ALTREF), mirroring FFmpeg vp9block.c:500-573. `fcr` is `fix_comp_ref`
/// (0 when compound prediction is not allowed, as in these bitstreams).
fn single_ref_ctx_1(
    above: &AboveContext,
    left: &LeftContext,
    col: usize,
    row7: usize,
    have_a: bool,
    have_l: bool,
    fcr: u8,
) -> usize {
    if have_a {
        if have_l {
            let ai = above.intra.get(col).copied().unwrap_or(1) != 0;
            let li = left.intra[row7] != 0;
            if li {
                if ai {
                    return 2;
                }
                let ac = above.comp.get(col).copied().unwrap_or(0) != 0;
                if ac {
                    return 1 + 2
                        * (fcr == 1 || above.ref_frame.get(col).copied().unwrap_or(0) == 1)
                            as usize;
                }
                let ar = above.ref_frame.get(col).copied().unwrap_or(0);
                return if ar == 0 { 3 } else { 4 * (ar == 1) as usize };
            } else if ai {
                let lc = left.comp[row7] != 0;
                if lc {
                    return 1 + 2 * (fcr == 1 || left.ref_frame[row7] == 1) as usize;
                }
                let lr = left.ref_frame[row7];
                return if lr == 0 { 3 } else { 4 * (lr == 1) as usize };
            }
            let ac = above.comp.get(col).copied().unwrap_or(0) != 0;
            let lc = left.comp[row7] != 0;
            let lr = left.ref_frame[row7];
            let ar = above.ref_frame.get(col).copied().unwrap_or(0);
            if ac {
                if lc {
                    if lr == ar {
                        3 * (fcr == 1 || lr == 1) as usize
                    } else {
                        2
                    }
                } else if lr == 0 {
                    1 + 2 * (fcr == 1 || ar == 1) as usize
                } else {
                    3 * (lr == 1) as usize + (fcr == 1 || ar == 1) as usize
                }
            } else if lc {
                if ar == 0 {
                    1 + 2 * (fcr == 1 || lr == 1) as usize
                } else {
                    3 * (ar == 1) as usize + (fcr == 1 || lr == 1) as usize
                }
            } else if ar == 0 {
                if lr == 0 { 3 } else { 4 * (lr == 1) as usize }
            } else if lr == 0 {
                4 * (ar == 1) as usize
            } else {
                2 * (lr == 1) as usize + 2 * (ar == 1) as usize
            }
        } else {
            let ai = above.intra.get(col).copied().unwrap_or(1) != 0;
            let ac = above.comp.get(col).copied().unwrap_or(0) != 0;
            let ar = above.ref_frame.get(col).copied().unwrap_or(0);
            if ai || (!ac && ar == 0) {
                2
            } else if ac {
                3 * (fcr == 1 || ar == 1) as usize
            } else {
                4 * (ar == 1) as usize
            }
        }
    } else if have_l {
        let li = left.intra[row7] != 0;
        let lc = left.comp[row7] != 0;
        let lr = left.ref_frame[row7];
        if li || (!lc && lr == 0) {
            2
        } else if lc {
            3 * (fcr == 1 || lr == 1) as usize
        } else {
            4 * (lr == 1) as usize
        }
    } else {
        2
    }
}

/// Inter-mode tree context, mirroring `INTER_MODE_CTX_LUT` indexing in the
/// decoder: the above/left mode entries at this block plus a size-dependent
/// offset, clamped to the table.
fn inter_mode_ctx(
    above: &AboveContext,
    left: &LeftContext,
    row7: usize,
    col: usize,
    bs: BlockSize,
) -> usize {
    let off = INTER_MODE_CTX_OFF[bs as usize] as usize;
    let a = above.y_mode.get(col / 2 + off).copied().unwrap_or(10) as usize;
    let l = left.y_mode.get(row7 + off).copied().unwrap_or(10) as usize;
    INTER_MODE_CTX_LUT[a.min(13)][l.min(13)] as usize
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
            is_inter: b.is_inter,
            comp: false,
            ref_frame: [b.ref_frame, -1],
            inter_mode: [b.inter_mode; 4],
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
    use oxmpeg_codec_vp9::header::default_prob_context;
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
            false,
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
            check_closed_loop(width, height, true, 64, 0);
        }
    }

    /// The same closed-loop check with the partition planner running the exact
    /// RD block search.
    #[test]
    fn closed_loop_reconstruction_matches_decoder_with_rd_planning() {
        for (width, height) in [(65usize, 65usize), (96, 96)] {
            check_closed_loop(width, height, true, 64, 1);
        }
    }

    /// Encode one gradient frame with the given search options, decode it and
    /// compare the encoder's closed-loop reference against the decoder output.
    fn check_closed_loop(width: usize, height: usize, tx_select: bool, sb_size: u32, part_rd: u64) {
        let (y, u, v) = gradient(width, height);
        let src = source(&y, &u, &v, width, height);
        let qp = 60u8;
        let tile = write_tile(
            width as u32,
            height as u32,
            qp,
            &src,
            tx_select,
            100,
            sb_size,
            0,
            part_rd,
            None,
            &default_prob_context(),
            &oxmpeg_codec_vp9::data::DEFAULT_COEF_PROBS,
        );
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
                        "{width}x{height} plane {index} mismatch at ({x}, {row}): decoder {dec}, encoder {enc} (tx_select {tx_select}, part_rd {part_rd})"
                    );
                }
            }
        }
    }

    /// `sb_size = 32` forces the 64x64 root to SPLIT: every superblock codes
    /// SPLIT at block level 0 and no other partition type.
    #[test]
    fn sb_size_32_forces_root_split() {
        let (width, height) = (320usize, 240usize);
        let (y, u, v) = gradient(width, height);
        let src = source(&y, &u, &v, width, height);
        let tile = write_tile(
            width as u32,
            height as u32,
            60,
            &src,
            true,
            100,
            32,
            0,
            0,
            None,
            &default_prob_context(),
            &oxmpeg_codec_vp9::data::DEFAULT_COEF_PROBS,
        );
        let level0 = &tile.counts.partition[0][0];
        let split: u32 = level0
            .iter()
            .map(|c| c[BlockPartition::Split as usize])
            .sum();
        let other: u32 = level0
            .iter()
            .flat_map(|c| {
                c.iter()
                    .enumerate()
                    .filter(|(i, _)| *i != BlockPartition::Split as usize)
                    .map(|(_, n)| *n)
            })
            .sum();
        let superblocks = width.div_ceil(64) * height.div_ceil(64);
        assert_eq!(split, superblocks as u32);
        assert_eq!(other, 0);
    }
}
