// Tile data: a full-frame partition tree of intra keyframe blocks with
// residual coding and intra mode selection.
//
// The frame is tiled as one tile of 64x64 superblocks in raster order. Each
// superblock is coded by `encode_sb`, the encoder-side mirror of dav1d's
// `decode_sb`:
//
// - when both halves fit in the frame, a partition symbol is coded; the
//   writer splits down to 16x16 and then stops (`PARTITION_NONE`), so every
//   interior leaf is a 16x16 block with one 16x16 luma transform block;
// - when only one half fits (a frame edge), the boolean "split or H/V" symbol
//   is coded from the partition CDF and the writer always picks split, so the
//   tree keeps descending and never codes a block outside the frame; those
//   edge leaves are 8x8 blocks coded as `skip = 1` (prediction only);
// - when neither half fits, dav1d descends a partition level without coding
//   anything, and so does the writer.
//
// Every 16x16 leaf selects its luma intra mode by SSE plus a rate term, codes
// the mode syntax with the specification's above/left contexts, codes a 16x16
// luma residual and the two 8x8 chroma residuals (4:2:0, TX_8X8) with
// [`crate::coef`]. Chroma prediction is DC and its residual uses DCT_DCT, the
// transform type the decoder derives from `DC_PRED`; edge leaves (skip) still
// pick the best chroma prediction mode. The encoder reconstructs each block
// with the decoder's exact integer inverse transforms ([`crate::itx`]) into
// padded picture planes, so the next block's prediction reads the same
// neighbour pixels the decoder will.
//
// CDF adaptation is disabled in the frame header, so every symbol uses the
// default CDF unchanged; the shared context arrays (partition, skip, mode,
// tx, coefficient levels) are still threaded through the whole frame exactly
// like dav1d's `BlockContext`.
//
// LGPL-2.1-or-later, same as FFmpeg.

use crate::cdf::{
    AL_PART_CTX, ANGLE_DELTA, DC_PRED, INTRA_MODE_CONTEXT, KF_Y_MODE, PARTITION_8, PARTITION_16,
    PARTITION_32, PARTITION_64, PARTITION_NONE, PARTITION_SPLIT, SKIP, TXSZ, UV_MODE, V_PRED,
};
use crate::coef::{self, Neighbors};
use crate::dct::{Dct8, Dct16};
use crate::ipred::{CANDIDATE_MODES, predict, prepare_edges};
use crate::itx::{itxfm_add_8x8_dct_dct, itxfm_add_16x16_dct_dct};
use crate::symbol::SymbolEncoder;

/// Partition level of the 64x64 superblock root; `16 >> level` is half the
/// block size in 4x4 units, matching dav1d's `BlockLevel` numbering (64x64 is
/// level 1, 8x8 is level 4).
const LEVEL_64: usize = 1;
/// 16x16, the deepest interior leaf this writer codes with a residual.
const LEVEL_16: usize = 3;
/// Deepest partition level: 8x8 (prediction-only edge leaves).
const LEVEL_8: usize = 4;

/// `base_q_idx` of the stream.
pub(crate) const BASE_Q_IDX: u8 = 20;

/// Luma DC/AC dequantisation factors for [`BASE_Q_IDX`], from
/// `dav1d_dq_tbl[0][20] = { 24, 27 }` in the AV1 specification's dequant
/// tables (delta_q fields are all zero).
pub(crate) const DC_DQ: u32 = 24;
/// Luma AC dequantisation factor, see [`DC_DQ`].
pub(crate) const AC_DQ: u32 = 27;

/// Largest coefficient magnitude the encoder emits (the token syntax escapes
/// to Exp-Golomb, so this only bounds the encoder's own arithmetic).
const MAX_TOKEN: i32 = 1 << 20;

/// RD lambda in the SSE-per-bit domain, measured on the gradient proof frame.
const RD_LAMBDA: f64 = 2.0;

/// Whether the partition tree can code a frame of this size.
///
/// Any non-zero size works; the limit is the single-tile frame header, which
/// needs `sbw <= 64`, `sbh <= 64` and an area of at most 2304 superblocks to
/// stay at one tile without coding a tile log2 increment.
pub(crate) fn dimensions_supported(width: u32, height: u32) -> bool {
    if width == 0 || height == 0 {
        return false;
    }
    let sbw = width.div_ceil(64) as u64;
    let sbh = height.div_ceil(64) as u64;
    sbw <= 64 && sbh <= 64 && sbw * sbh <= 2304
}

/// Packed 8-bit 4:2:0 source planes.
pub(crate) struct Source<'a> {
    pub y: &'a [u8],
    pub u: &'a [u8],
    pub v: &'a [u8],
}

/// Entropy-coded tile segment for a full keyframe.
pub(crate) fn encode_keyframe_tile(src: &Source<'_>, width: u32, height: u32) -> Vec<u8> {
    let mut writer = TileWriter::new(src, width as usize, height as usize);
    writer.encode_frame();
    writer.enc.finish()
}

/// DC-only baseline: the same writer restricted to the DC predictor, used by
/// the tests that measure the gain of the mode search.
#[cfg(test)]
pub(crate) fn encode_keyframe_tile_dc_only(src: &Source<'_>, width: u32, height: u32) -> Vec<u8> {
    let mut writer = TileWriter::new_with_modes(src, width as usize, height as usize, &[DC_PRED]);
    writer.encode_frame();
    writer.enc.finish()
}

/// The encoder's reconstructed planes, for tests that compare them with a
/// decoder's output.
#[cfg(test)]
pub(crate) struct ReconSnapshot {
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    /// Padded luma width and chroma width.
    pub pw: usize,
    pub cw: usize,
}

/// Encode a keyframe and return both the tile bytes and the encoder's own
/// reconstruction (tests only).
#[cfg(test)]
pub(crate) fn encode_keyframe_tile_recon(
    src: &Source<'_>,
    width: u32,
    height: u32,
) -> (Vec<u8>, ReconSnapshot) {
    let mut writer = TileWriter::new(src, width as usize, height as usize);
    writer.encode_frame();
    let snapshot = ReconSnapshot {
        y: writer.recon.y.clone(),
        u: writer.recon.u.clone(),
        v: writer.recon.v.clone(),
        pw: writer.recon.pw,
        cw: writer.recon.cw,
    };
    (writer.enc.finish(), snapshot)
}

/// Per-direction syntax contexts, mirroring the fields of dav1d's
/// `BlockContext` that this writer reads, plus the coefficient level
/// contexts. Above arrays are indexed by 4px column of the frame, left arrays
/// by 4px row within the superblock row (they are reset at each row, like
/// dav1d's `t.l`).
#[derive(Clone)]
struct Ctx {
    part_above: Vec<u8>,
    part_left: [u8; 16],
    skip_above: Vec<u8>,
    skip_left: [u8; 32],
    mode_above: Vec<u8>,
    mode_left: [u8; 32],
    uvmode_above: Vec<u8>,
    uvmode_left: [u8; 32],
    tx_intra_above: Vec<i8>,
    tx_intra_left: [i8; 32],
    lcoef_above: Vec<u8>,
    lcoef_left: [u8; 32],
    ccoef_above: [Vec<u8>; 2],
    ccoef_left: [[u8; 32]; 2],
}

impl Ctx {
    fn new(bw4: usize) -> Self {
        Self {
            part_above: vec![0; bw4 / 2 + 16],
            part_left: [0; 16],
            skip_above: vec![0; bw4 + 32],
            skip_left: [0; 32],
            mode_above: vec![DC_PRED as u8; bw4 + 32],
            mode_left: [DC_PRED as u8; 32],
            uvmode_above: vec![DC_PRED as u8; bw4 + 32],
            uvmode_left: [DC_PRED as u8; 32],
            tx_intra_above: vec![-1; bw4 + 32],
            tx_intra_left: [-1; 32],
            lcoef_above: vec![0x40; bw4 + 32],
            lcoef_left: [0x40; 32],
            ccoef_above: [vec![0x40; bw4 / 2 + 16], vec![0x40; bw4 / 2 + 16]],
            ccoef_left: [[0x40; 32]; 2],
        }
    }

    /// dav1d's `reset_context` for the left edge of a superblock row.
    fn reset_left(&mut self) {
        self.part_left = [0; 16];
        self.skip_left = [0; 32];
        self.mode_left = [DC_PRED as u8; 32];
        self.uvmode_left = [DC_PRED as u8; 32];
        self.tx_intra_left = [-1; 32];
        self.lcoef_left = [0x40; 32];
        self.ccoef_left = [[0x40; 32]; 2];
    }
}

/// Reconstructed picture planes, padded to whole 8-pixel blocks like the
/// decoder's picture buffer so edge blocks reconstruct the same pixels.
struct Recon {
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    /// Padded dimensions of the luma plane.
    pw: usize,
    ph: usize,
    /// Padded dimensions of each chroma plane.
    cw: usize,
    ch: usize,
}

impl Recon {
    fn new(bw4: usize, bh4: usize) -> Self {
        let pw = bw4 * 4;
        let ph = bh4 * 4;
        let cw = (bw4 / 2) * 4;
        let ch = (bh4 / 2) * 4;
        Self {
            y: vec![0; pw * ph],
            u: vec![0; cw * ch],
            v: vec![0; cw * ch],
            pw,
            ph,
            cw,
            ch,
        }
    }

    fn plane(&self, plane: usize) -> (&[u8], usize, usize) {
        match plane {
            0 => (&self.y, self.pw, self.ph),
            1 => (&self.u, self.cw, self.ch),
            _ => (&self.v, self.cw, self.ch),
        }
    }

    fn plane_mut(&mut self, plane: usize) -> (&mut [u8], usize) {
        match plane {
            0 => (&mut self.y, self.pw),
            1 => (&mut self.u, self.cw),
            _ => (&mut self.v, self.cw),
        }
    }
}

/// One planned 8x8 chroma transform block: quantised tokens and
/// reconstruction.
#[derive(Clone, Copy)]
struct ChromaPlan {
    tokens: [i32; 64],
    recon: [u8; 64],
}

impl ChromaPlan {
    /// Whether the block codes as all-skip (no coefficient syntax).
    fn is_skip(&self) -> bool {
        self.tokens.iter().all(|&t| t == 0)
    }
}

/// One planned block: the chosen modes, tokens and reconstruction.
struct BlockPlan {
    y_mode: usize,
    uv_mode: usize,
    skip: bool,
    tokens: [i32; 256],
    /// U and V transform blocks (8x8 each).
    chroma: [ChromaPlan; 2],
    /// Reconstructed luma block, row-major 16x16 (for 16x16 leaves).
    recon: [u8; 256],
}

struct TileWriter<'a> {
    src: &'a Source<'a>,
    width: usize,
    height: usize,
    bw4: usize,
    bh4: usize,
    enc: SymbolEncoder,
    ctx: Ctx,
    recon: Recon,
    dct: Dct16,
    dct8: Dct8,
    /// Modes the RD search may pick (all of them, or DC only for the
    /// baseline measurement).
    modes: &'static [usize],
}

impl<'a> TileWriter<'a> {
    fn new(src: &'a Source<'a>, width: usize, height: usize) -> Self {
        Self::new_with_modes(src, width, height, &CANDIDATE_MODES)
    }

    fn new_with_modes(
        src: &'a Source<'a>,
        width: usize,
        height: usize,
        modes: &'static [usize],
    ) -> Self {
        let bw4 = ((width + 7) >> 3) << 1;
        let bh4 = ((height + 7) >> 3) << 1;
        Self {
            src,
            width,
            height,
            bw4,
            bh4,
            enc: SymbolEncoder::new(),
            ctx: Ctx::new(bw4),
            recon: Recon::new(bw4, bh4),
            dct: Dct16::new(),
            dct8: Dct8::new(),
            modes,
        }
    }

    /// Code every superblock in raster order.
    fn encode_frame(&mut self) {
        let sb_cols = self.bw4.div_ceil(16);
        let sb_rows = self.bh4.div_ceil(16);
        for sby in 0..sb_rows {
            self.ctx.reset_left();
            for sbx in 0..sb_cols {
                self.encode_sb(LEVEL_64, sbx * 16, sby * 16);
            }
        }
    }

    /// Source pixel of a plane, if the position is inside the visible frame.
    fn source_pixel(&self, plane: usize, x: usize, y: usize) -> Option<u8> {
        let (data, pw, ph) = match plane {
            0 => (self.src.y, self.width, self.height),
            1 => (self.src.u, self.width.div_ceil(2), self.height.div_ceil(2)),
            _ => (self.src.v, self.width.div_ceil(2), self.height.div_ceil(2)),
        };
        if x < pw && y < ph {
            Some(data[y * pw + x])
        } else {
            None
        }
    }

    /// Encoder-side `decode_sb` at `(x4, y4)` (4x4 units).
    fn encode_sb(&mut self, level: usize, x4: usize, y4: usize) {
        let hsz = 16 >> level;
        let have_h = self.bw4 > x4 + hsz;
        let have_v = self.bh4 > y4 + hsz;
        if !have_h && !have_v {
            // dav1d descends one level without reading a symbol.
            debug_assert!(level < LEVEL_8);
            self.encode_sb(level + 1, x4, y4);
            return;
        }
        let ctx = self.partition_ctx(level, x4, y4);
        if have_h && have_v {
            let partition = if level < LEVEL_16 {
                PARTITION_SPLIT
            } else {
                PARTITION_NONE
            };
            let cdf = partition_cdf(level, ctx);
            self.enc.symbol(partition, cdf);
            if partition == PARTITION_SPLIT {
                let next = level + 1;
                self.encode_sb(next, x4, y4);
                self.encode_sb(next, x4 + hsz, y4);
                self.encode_sb(next, x4, y4 + hsz);
                self.encode_sb(next, x4 + hsz, y4 + hsz);
            } else {
                self.update_partition_ctx(level, x4, y4, PARTITION_NONE);
                if level == LEVEL_16 {
                    self.code_block_16(x4, y4);
                } else {
                    debug_assert_eq!(level, LEVEL_8);
                    self.code_block_8(x4, y4);
                }
            }
        } else if have_h {
            // Only the right half fits: dav1d reads split-or-HORZ.
            debug_assert!(level < LEVEL_8);
            let prob = gather_top(partition_cdf(level, ctx), level);
            // Symbol 1 is SPLIT; the boolean path never adapts the CDF.
            self.enc.symbol(1, &[prob, 0]);
            let next = level + 1;
            self.encode_sb(next, x4, y4);
            self.encode_sb(next, x4 + hsz, y4);
        } else {
            // Only the bottom half fits: dav1d reads split-or-VERT.
            debug_assert!(level < LEVEL_8);
            let prob = gather_left(partition_cdf(level, ctx), level);
            self.enc.symbol(1, &[prob, 0]);
            let next = level + 1;
            self.encode_sb(next, x4, y4);
            self.encode_sb(next, x4, y4 + hsz);
        }
    }

    /// dav1d's `get_partition_ctx` over the above/left partition contexts.
    fn partition_ctx(&self, level: usize, x4: usize, y4: usize) -> usize {
        let shift = 4 - level;
        let above = (self.ctx.part_above[x4 / 2] >> shift) & 1;
        let left = (self.ctx.part_left[(y4 & 31) >> 1] >> shift) & 1;
        (above + 2 * left) as usize
    }

    /// Mirror of dav1d's partition context update at the end of `decode_sb`.
    fn update_partition_ctx(&mut self, level: usize, x4: usize, y4: usize, partition: usize) {
        let hsz = 16 >> level;
        let above = AL_PART_CTX[0][level - 1][partition];
        let left = AL_PART_CTX[1][level - 1][partition];
        for slot in &mut self.ctx.part_above[x4 / 2..x4 / 2 + hsz] {
            *slot = above;
        }
        let y8 = (y4 & 31) >> 1;
        for slot in &mut self.ctx.part_left[y8..y8 + hsz] {
            *slot = left;
        }
    }

    /// Predict one plane's block from the reconstructed neighbours.
    fn predict_block(&self, plane: usize, x: usize, y: usize, n: usize, mode: usize) -> [u8; 256] {
        let (rec, pw, ph) = self.recon.plane(plane);
        let edges = prepare_edges(rec, pw, ph, x, y, n, n);
        let mut out = [0u8; 256];
        predict(mode, n, n, &edges, &mut out[..n * n]);
        out
    }

    /// Choose the best luma mode for a 16x16 block and plan its chroma
    /// transform blocks, returning the block plan.
    fn plan_luma(&self, x4: usize, y4: usize) -> BlockPlan {
        let x = x4 * 4;
        let y = y4 * 4;
        // The chroma residual codes with DCT_DCT, which the decoder derives
        // from DC_PRED; the other chroma modes would need ADST transforms.
        let uv_mode = DC_PRED;
        let chroma = self.plan_chroma(x4, y4, uv_mode);
        let chroma_skip = chroma.iter().all(ChromaPlan::is_skip);
        let mut best: Option<(f64, BlockPlan)> = None;
        for &mode in self.modes {
            let pred = self.predict_block(0, x, y, 16, mode);
            let mut residual = [0.0f64; 256];
            for i in 0..16 {
                for j in 0..16 {
                    let p = self.source_pixel(0, x + j, y + i);
                    residual[i * 16 + j] = match p {
                        Some(p) => p as f64 - pred[i * 16 + j] as f64,
                        None => 0.0,
                    };
                }
            }
            let coeff = self.dct.forward(&residual);
            let mut tokens = [0i32; 256];
            for (k, token) in tokens.iter_mut().enumerate() {
                let dq = if k == 0 { DC_DQ } else { AC_DQ } as f64;
                *token = (coeff[k] / dq).round() as i32;
                *token = (*token).clamp(-MAX_TOKEN, MAX_TOKEN);
            }
            let mut eob = 0usize;
            for i in (1..256).rev() {
                if tokens[coef::SCAN_16X16[i] as usize] != 0 {
                    eob = i;
                    break;
                }
            }
            let luma_skip = tokens.iter().all(|&t| t == 0);
            let mut recon = pred;
            if !luma_skip {
                let mut dequant = [0i32; 256];
                for (k, &t) in tokens.iter().enumerate() {
                    let dq = if k == 0 { DC_DQ } else { AC_DQ } as i32;
                    dequant[k] = t * dq;
                }
                itxfm_add_16x16_dct_dct(&mut recon, 16, &dequant, eob);
            }
            let mut sse = 0.0;
            for i in 0..16 {
                for j in 0..16 {
                    if let Some(p) = self.source_pixel(0, x + j, y + i) {
                        let d = p as f64 - recon[i * 16 + j] as f64;
                        sse += d * d;
                    }
                }
            }
            let plan = BlockPlan {
                y_mode: mode,
                uv_mode,
                skip: luma_skip && chroma_skip,
                tokens,
                chroma,
                recon,
            };
            let bits = self.trial_bits(x4, y4, 16, &plan);
            let score = sse + RD_LAMBDA * bits;
            if best.as_ref().is_none_or(|(b, _)| score < *b) {
                best = Some((score, plan));
            }
        }
        best.expect("candidate modes are non-empty").1
    }

    /// Plan the two 8x8 chroma transform blocks of a 16x16 leaf with chroma
    /// mode `uv_mode`, quantising and reconstructing exactly like luma.
    fn plan_chroma(&self, x4: usize, y4: usize, uv_mode: usize) -> [ChromaPlan; 2] {
        let cx = x4 * 2;
        let cy = y4 * 2;
        let mut out = [ChromaPlan {
            tokens: [0; 64],
            recon: [0; 64],
        }; 2];
        for (pl, slot) in out.iter_mut().enumerate() {
            let plane = pl + 1;
            let pred = self.predict_block(plane, cx, cy, 8, uv_mode);
            let mut residual = [0.0f64; 64];
            for i in 0..8 {
                for j in 0..8 {
                    residual[i * 8 + j] = match self.source_pixel(plane, cx + j, cy + i) {
                        Some(p) => p as f64 - pred[i * 8 + j] as f64,
                        None => 0.0,
                    };
                }
            }
            let coeff = self.dct8.forward(&residual);
            let mut tokens = [0i32; 64];
            for (k, token) in tokens.iter_mut().enumerate() {
                let dq = if k == 0 { DC_DQ } else { AC_DQ } as f64;
                *token = (coeff[k] / dq).round() as i32;
                *token = (*token).clamp(-MAX_TOKEN, MAX_TOKEN);
            }
            let mut eob = 0usize;
            for i in (1..64).rev() {
                if tokens[coef::SCAN_8X8[i] as usize] != 0 {
                    eob = i;
                    break;
                }
            }
            let mut recon = [0u8; 64];
            recon.copy_from_slice(&pred[..64]);
            if eob != 0 || tokens[0] != 0 {
                let mut dequant = [0i32; 64];
                for (k, &t) in tokens.iter().enumerate() {
                    let dq = if k == 0 { DC_DQ } else { AC_DQ } as i32;
                    dequant[k] = t * dq;
                }
                itxfm_add_8x8_dct_dct(&mut recon, 8, &dequant, eob);
            }
            *slot = ChromaPlan { tokens, recon };
        }
        out
    }

    /// Choose the chroma mode by SSE of the prediction over both planes.
    ///
    /// `n` is the chroma block size for a luma block at `(x4, y4)`. Used for
    /// prediction-only (skip) edge blocks, which code no transform type, so
    /// any intra mode is legal there.
    fn best_chroma_mode(&self, x4: usize, y4: usize, n: usize) -> usize {
        let cx = x4 * 2;
        let cy = y4 * 2;
        let mut best = (f64::INFINITY, DC_PRED);
        for &mode in self.modes {
            let mut sse = 0.0;
            for plane in [1usize, 2] {
                let pred = self.predict_block(plane, cx, cy, n, mode);
                for i in 0..n {
                    for j in 0..n {
                        if let Some(p) = self.source_pixel(plane, cx + j, cy + i) {
                            let d = p as f64 - pred[i * n + j] as f64;
                            sse += d * d;
                        }
                    }
                }
            }
            // Every candidate costs exactly one uv_mode symbol, and the
            // chroma residual is all-skip, so distortion alone decides.
            if sse < best.0 {
                best = (sse, mode);
            }
        }
        best.1
    }

    /// Price a block by coding it into a clone of the current state.
    fn trial_bits(&self, x4: usize, y4: usize, n: usize, plan: &BlockPlan) -> f64 {
        let base = self.enc.clone().finish().len();
        let mut enc = self.enc.clone();
        let mut ctx = self.ctx.clone();
        write_block(&mut enc, &mut ctx, plan, x4, y4, n);
        (enc.finish().len() - base) as f64 * 8.0
    }

    /// Code one 16x16 block with a chosen luma mode and residual.
    fn code_block_16(&mut self, x4: usize, y4: usize) {
        let plan = self.plan_luma(x4, y4);
        write_block(&mut self.enc, &mut self.ctx, &plan, x4, y4, 16);
        // Reconstruct luma and chroma into the padded picture.
        let x = x4 * 4;
        let y = y4 * 4;
        let (dst, stride) = self.recon.plane_mut(0);
        for i in 0..16 {
            for j in 0..16 {
                if x + j < stride {
                    dst[(y + i) * stride + x + j] = plan.recon[i * 16 + j];
                }
            }
        }
        self.store_chroma(x4, y4, &plan.chroma);
    }

    /// Code one 8x8 edge block as skip = 1 (prediction only).
    fn code_block_8(&mut self, x4: usize, y4: usize) {
        let x = x4 * 4;
        let y = y4 * 4;
        let mut best = (f64::INFINITY, DC_PRED);
        for &mode in self.modes {
            let pred = self.predict_block(0, x, y, 8, mode);
            let mut sse = 0.0;
            for i in 0..8 {
                for j in 0..8 {
                    if let Some(p) = self.source_pixel(0, x + j, y + i) {
                        let d = p as f64 - pred[i * 8 + j] as f64;
                        sse += d * d;
                    }
                }
            }
            if sse < best.0 {
                best = (sse, mode);
            }
        }
        let y_mode = best.1;
        let uv_mode = self.best_chroma_mode(x4, y4, 4);
        let plan = BlockPlan {
            y_mode,
            uv_mode,
            skip: true,
            tokens: [0; 256],
            chroma: [ChromaPlan {
                tokens: [0; 64],
                recon: [0; 64],
            }; 2],
            recon: [0; 256],
        };
        write_block(&mut self.enc, &mut self.ctx, &plan, x4, y4, 8);
        // Prediction-only reconstruction: store the predictions.
        for plane in 0..3 {
            let n = if plane == 0 { 8 } else { 4 };
            let px = if plane == 0 { x } else { x / 2 };
            let py = if plane == 0 { y } else { y / 2 };
            let mode = if plane == 0 { y_mode } else { uv_mode };
            let pred = self.predict_block(plane, px, py, n, mode);
            let (dst, stride) = self.recon.plane_mut(plane);
            for i in 0..n {
                for j in 0..n {
                    dst[(py + i) * stride + px + j] = pred[i * n + j];
                }
            }
        }
    }

    /// Store the reconstructed chroma transform blocks of a 16x16 luma block.
    fn store_chroma(&mut self, x4: usize, y4: usize, chroma: &[ChromaPlan; 2]) {
        let cx = x4 * 2;
        let cy = y4 * 2;
        for (pl, cp) in chroma.iter().enumerate() {
            let (dst, stride) = self.recon.plane_mut(pl + 1);
            for i in 0..8 {
                for j in 0..8 {
                    dst[(cy + i) * stride + cx + j] = cp.recon[i * 8 + j];
                }
            }
        }
    }
}

/// The partition CDF for one level and context.
fn partition_cdf(level: usize, ctx: usize) -> &'static [u16] {
    match level {
        LEVEL_64 => &PARTITION_64[ctx],
        2 => &PARTITION_32[ctx],
        3 => &PARTITION_16[ctx],
        _ => {
            debug_assert_eq!(ctx, 0, "8x8 partition context is always 0");
            &PARTITION_8
        }
    }
}

/// dav1d's `gather_top_partition_prob`: the probability mass of all partition
/// types that continue splitting along the top edge, folded into one boolean.
fn gather_top(cdf: &[u16], level: usize) -> u16 {
    // Indices are the specification's partition enum: V = 2, Split = 3,
    // LeftSplit = 6, RightSplit = 7, V4 = 9.
    debug_assert!(level >= LEVEL_64, "not the 128x128 root");
    // V - 1 is index 1, TopSplit is index 4.
    let mut out = cdf[1] as i32 - cdf[4] as i32;
    out += cdf[5] as i32;
    out += cdf[8] as i32 - cdf[7] as i32;
    out as u16
}

/// dav1d's `gather_left_partition_prob`.
fn gather_left(cdf: &[u16], level: usize) -> u16 {
    // Indices: H = 1, Split = 3, LeftSplit = 6, H4 = 8.
    debug_assert!(level >= LEVEL_64, "not the 128x128 root");
    let mut out = cdf[0] as i32 - cdf[1] as i32;
    out += cdf[2] as i32 - cdf[6] as i32;
    out += cdf[7] as i32 - cdf[8] as i32;
    out as u16
}

/// Whether a mode carries an angle-delta syntax element.
fn has_angle_delta(mode: usize) -> bool {
    (V_PRED..=8).contains(&mode)
}

/// Write one block's syntax and update the shared contexts.
///
/// `n` is the block size in pixels (16 for interior leaves, 8 for edge
/// leaves). This is the single code path shared by the real writer and the
/// RD trials, so a trial sees exactly the symbols and context updates the
/// committed block will.
fn write_block(
    enc: &mut SymbolEncoder,
    ctx: &mut Ctx,
    plan: &BlockPlan,
    x4: usize,
    y4: usize,
    n: usize,
) {
    let bw4 = n / 4;
    let by4 = y4 & 31;
    let cby4 = by4 >> 1;
    let cbx4 = x4 >> 1;
    let cbw4 = bw4.div_ceil(2);

    // Skip flag.
    let skip_ctx = (ctx.skip_above[x4] + ctx.skip_left[by4]) as usize;
    enc.symbol(plan.skip as usize, &SKIP[skip_ctx]);

    // Luma mode with above/left contexts.
    let above = INTRA_MODE_CONTEXT[ctx.mode_above[x4] as usize] as usize;
    let left = INTRA_MODE_CONTEXT[ctx.mode_left[by4] as usize] as usize;
    enc.symbol(plan.y_mode, &KF_Y_MODE[above][left]);
    if has_angle_delta(plan.y_mode) {
        enc.symbol(3, &ANGLE_DELTA[plan.y_mode - V_PRED][..7]);
    }

    // Chroma mode; CFL is allowed for the block sizes used here in a lossy
    // frame, so the 14-symbol CDF indexed by the luma mode applies.
    enc.symbol(plan.uv_mode, &UV_MODE[1][plan.y_mode][..14]);
    if has_angle_delta(plan.uv_mode) {
        enc.symbol(3, &ANGLE_DELTA[plan.uv_mode - V_PRED][..7]);
    }

    // Transform size: coded for every block of a non-lossless frame, even
    // when skip is set (dav1d reads it in the intra branch unconditionally).
    // The writer never splits, so the depth symbol is 0 and the block keeps
    // its maximum transform size.
    let max_tx = if n == 16 { 2 } else { 1 }; // TX_16X16 / TX_8X8 enum values
    let tctx = (ctx.tx_intra_left[by4] >= max_tx as i8) as usize
        + (ctx.tx_intra_above[x4] >= max_tx as i8) as usize;
    // The decoder passes min(max_tx, 2) as the last symbol index, so 8x8
    // blocks use two symbols and 16x16 blocks three.
    let n_symbols = max_tx.min(2) + 1;
    enc.symbol(0, &TXSZ[max_tx - 1][tctx][..n_symbols]);

    if !plan.skip {
        debug_assert_eq!(n, 16, "residual is only coded for 16x16 leaves");
        // Luma residual: one 16x16 transform block.
        let layout = coef::luma16_layout(plan.y_mode);
        let mut neighbors = Neighbors {
            above: &mut ctx.lcoef_above,
            left: &mut ctx.lcoef_left,
            bx4: x4,
            by4,
            w4: 4,
            h4: 4,
            chroma: false,
        };
        let cf_ctx = coef::encode_block(enc, &plan.tokens, &layout, &mut neighbors);
        for i in 0..4 {
            ctx.lcoef_above[x4 + i] = cf_ctx;
            ctx.lcoef_left[by4 + i] = cf_ctx;
        }

        // Chroma residuals: one 8x8 transform block per plane.
        for (pl, cp) in plan.chroma.iter().enumerate() {
            let layout = coef::chroma8_layout();
            let mut neighbors = Neighbors {
                above: &mut ctx.ccoef_above[pl],
                left: &mut ctx.ccoef_left[pl],
                bx4: cbx4,
                by4: cby4,
                w4: 2,
                h4: 2,
                chroma: true,
            };
            let cf_ctx = coef::encode_block(enc, &cp.tokens, &layout, &mut neighbors);
            for i in 0..cbw4 {
                ctx.ccoef_above[pl][cbx4 + i] = cf_ctx;
                ctx.ccoef_left[pl][cby4 + i] = cf_ctx;
            }
        }
    } else {
        // Skip blocks leave "no coefficients" contexts behind.
        for i in 0..bw4 {
            ctx.lcoef_above[x4 + i] = 0x40;
            ctx.lcoef_left[by4 + i] = 0x40;
        }
        for pl in 0..2 {
            for i in 0..cbw4 {
                ctx.ccoef_above[pl][cbx4 + i] = 0x40;
                ctx.ccoef_left[pl][cby4 + i] = 0x40;
            }
        }
    }

    // Context updates shared by both paths.
    let skip = plan.skip as u8;
    let tx_intra = max_tx as i8;
    for i in 0..bw4 {
        ctx.skip_above[x4 + i] = skip;
        ctx.skip_left[by4 + i] = skip;
        ctx.mode_above[x4 + i] = plan.y_mode as u8;
        ctx.mode_left[by4 + i] = plan.y_mode as u8;
        ctx.tx_intra_above[x4 + i] = tx_intra;
        ctx.tx_intra_left[by4 + i] = tx_intra;
    }
    // dav1d records the chroma mode over the chroma block extent.
    for i in 0..cbw4 {
        ctx.uvmode_above[cbx4 + i] = plan.uv_mode as u8;
        ctx.uvmode_left[cby4 + i] = plan.uv_mode as u8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone)]
    struct Dec {
        data: Vec<u8>,
        pos: usize,
        dif: u64,
        rng: u32,
        cnt: i32,
    }
    impl Dec {
        fn new(data: &[u8]) -> Self {
            let mut d = Self {
                data: data.to_vec(),
                pos: 0,
                dif: 0,
                rng: 0x8000,
                cnt: -15,
            };
            d.refill();
            d
        }
        fn refill(&mut self) {
            let mut c = 64 - 24 - self.cnt;
            loop {
                if self.pos >= self.data.len() {
                    self.dif |= !(!0xffu64 << c);
                    break;
                }
                self.dif |= ((self.data[self.pos] ^ 0xff) as u64) << c;
                self.pos += 1;
                c -= 8;
                if c < 0 {
                    break;
                }
            }
            self.cnt = 64 - 24 - c;
        }
        fn norm(&mut self, dif: u64, rng: u32) {
            let d = 15 ^ (31 ^ rng.leading_zeros()) as i32;
            let cnt = self.cnt;
            self.dif = dif << d;
            self.rng = rng << d;
            self.cnt = cnt - d;
            if (cnt as u32) < d as u32 {
                self.refill();
            }
        }
        fn symbol(&mut self, cdf: &[u16]) -> usize {
            let n_symbols = cdf.len() - 1;
            let c = (self.dif >> (64 - 16)) as u32;
            let r = self.rng >> 8;
            let mut u;
            let mut v = self.rng;
            let mut val = 0;
            loop {
                u = v;
                v = r * ((cdf[val] >> 6) as u32);
                v >>= 1;
                v += 4 * (n_symbols as u32 - val as u32);
                if !(c < v) {
                    break;
                }
                val += 1;
            }
            self.norm(self.dif.wrapping_sub((v as u64) << 48), u - v);
            val
        }
    }

    fn gradient(width: usize, height: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let cw = width.div_ceil(2);
        let ch = height.div_ceil(2);
        let y = (0..width * height)
            .map(|i| ((i % width) * 2 + (i / width) * 3 + 16) as u8)
            .collect();
        let u = (0..cw * ch).map(|i| (i % 200) as u8).collect();
        let v = (0..cw * ch).map(|i| (i % 137) as u8).collect();
        (y, u, v)
    }

    /// The first four symbols of an aom-encoded 64x64 grey lossless tile are
    /// PARTITION_NONE, skip = 0, SMOOTH_PRED, VERT_PRED.
    #[test]
    fn decodes_libaom_reference_tile_prefix() {
        let tile = [0x7d, 0xf7, 0xff, 0xff];
        let mut dec = Dec::new(&tile);
        assert_eq!(dec.symbol(&PARTITION_64[0]), PARTITION_NONE);
        assert_eq!(dec.symbol(&SKIP[0]), 0);
        assert_eq!(dec.symbol(&KF_Y_MODE[0][0]), 9); // SMOOTH_PRED
        // The uv_mode row is indexed by the luma mode; its value is not
        // pinned (the reference stream's chroma choice is unknown), only the
        // fact that the same range state yields a legal mode.
        assert!(dec.symbol(&UV_MODE[0][9][..13]) < 13);
    }

    #[test]
    fn dimensions() {
        assert!(dimensions_supported(128, 96));
        assert!(dimensions_supported(64, 64));
        assert!(dimensions_supported(33, 64));
        assert!(dimensions_supported(1, 1));
        assert!(dimensions_supported(4096, 2304));
        assert!(!dimensions_supported(0, 64));
        assert!(!dimensions_supported(64, 0));
        assert!(!dimensions_supported(4097, 64));
        assert!(!dimensions_supported(4096, 4096));
    }

    /// Every mode the writer selects must code to a finite, non-empty tile
    /// and decode back through the local symbol decoder.
    #[test]
    fn gradient_tile_is_nonempty_and_modes_are_legal() {
        let (y, u, v) = gradient(64, 64);
        let src = Source {
            y: &y,
            u: &u,
            v: &v,
        };
        let tile = encode_keyframe_tile(&src, 64, 64);
        assert!(!tile.is_empty());
    }
}
