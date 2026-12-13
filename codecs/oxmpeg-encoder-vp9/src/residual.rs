//! Residual coding for one 64x64 superblock: intra prediction, forward
//! transform, quantisation and closed-loop reconstruction.
//!
//! Everything here mirrors the keyframe reconstruction path of
//! `oxmpeg-codec-vp9` (`recon.rs` + `idct.rs`): the encoder predicts from
//! the same neighbour pixels, with the same edge padding and mode fallbacks
//! (it calls the decoder's own `prepare_intra_edges`), and reconstructs with
//! the decoder's own inverse transform. The reference frames therefore equal
//! what a decoder builds from the emitted bitstream; `tile.rs`'s tests prove
//! that equality through the real decoder.

use oxmpeg_codec_vp9::data::{BWH_TAB, INTRA_TXFM_TYPE};
use oxmpeg_codec_vp9::idct::itxfm_add;
use oxmpeg_codec_vp9::intra_pred::intra_pred;
use oxmpeg_codec_vp9::quant::{get_ac_quant, get_dc_quant};
use oxmpeg_codec_vp9::recon::prepare_intra_edges;
use oxmpeg_codec_vp9::types::{BlockSize, IntraMode, TxSize, TxType};

use crate::forward::{dequantize, eob, forward_4x4, quantize};

// ---------------------------------------------------------------------------
// Plane buffers
// ---------------------------------------------------------------------------

/// One reconstructed plane with an explicit row stride.
#[derive(Clone)]
pub(crate) struct PlaneBuf {
    pub data: Vec<u8>,
    pub stride: usize,
}

impl PlaneBuf {
    fn zeros(stride: usize, rows: usize) -> Self {
        Self {
            data: vec![0u8; stride * rows],
            stride,
        }
    }
}

/// Reconstructed reference frame, allocated exactly like the decoder's
/// `FrameBuffer` (strides rounded to 64, rows to superblock boundaries).
#[derive(Clone)]
pub(crate) struct ReconFrame {
    pub y: PlaneBuf,
    pub u: PlaneBuf,
    pub v: PlaneBuf,
}

impl ReconFrame {
    pub(crate) fn new(width: u32, height: u32) -> Self {
        let w = width as usize;
        let h = height as usize;
        let y_stride = (w + 63) & !63;
        let uv_w = w.div_ceil(2);
        let uv_h = h.div_ceil(2);
        let uv_stride = (uv_w + 63) & !63;
        let y_rows = (h + 63) & !63;
        let uv_rows = (uv_h + 31) & !31;
        Self {
            y: PlaneBuf::zeros(y_stride, y_rows),
            u: PlaneBuf::zeros(uv_stride, uv_rows),
            v: PlaneBuf::zeros(uv_stride, uv_rows),
        }
    }
}

/// Source frame planes, tightly packed (one row of `stride` samples per line).
#[derive(Clone, Copy)]
pub(crate) struct SourceFrame<'a> {
    pub y: &'a [u8],
    pub u: &'a [u8],
    pub v: &'a [u8],
    pub y_stride: usize,
    pub u_stride: usize,
    pub v_stride: usize,
    pub width: usize,
    pub height: usize,
    pub uv_width: usize,
    pub uv_height: usize,
}

// ---------------------------------------------------------------------------
// Region snapshots
// ---------------------------------------------------------------------------

/// Copy a rectangular region of `plane` out, row by row.
pub(crate) fn snapshot(plane: &PlaneBuf, x0: usize, y0: usize, w: usize, h: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(w * h);
    for row in 0..h {
        let off = (y0 + row) * plane.stride + x0;
        out.extend_from_slice(&plane.data[off..off + w]);
    }
    out
}

/// Write a region copied by [`snapshot`] back into `plane`.
pub(crate) fn restore(plane: &mut PlaneBuf, x0: usize, y0: usize, w: usize, h: usize, data: &[u8]) {
    for row in 0..h {
        let off = (y0 + row) * plane.stride + x0;
        plane.data[off..off + w].copy_from_slice(&data[row * w..(row + 1) * w]);
    }
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

/// Coded block extent in 4x4 units: the block size clipped by the frame grid.
fn block_end(
    bs: BlockSize,
    row: usize,
    col: usize,
    cols_4x4: usize,
    rows_4x4: usize,
) -> (usize, usize) {
    let w4 = BWH_TAB[1][bs as usize][0] as usize * 2;
    let h4 = BWH_TAB[1][bs as usize][1] as usize * 2;
    (
        w4.min(cols_4x4.saturating_sub(col)),
        h4.min(rows_4x4.saturating_sub(row)),
    )
}

// ---------------------------------------------------------------------------
// Transform type per intra mode  (INTRA_TXFM_TYPE in the decoder)
// ---------------------------------------------------------------------------

/// The transform type the decoder derives from an intra mode.
///
/// Reads the decoder's own `INTRA_TXFM_TYPE` table so the encoder can never
/// drift from it (every bitstream mode has an entry).
fn tx_type_for(mode: IntraMode) -> TxType {
    TxType::try_from(INTRA_TXFM_TYPE[mode as usize]).unwrap_or(TxType::DctDct)
}

// ---------------------------------------------------------------------------
// Prediction helpers
// ---------------------------------------------------------------------------

/// Predict one 4x4 luma transform block in place and return the resolved
/// mode (the bitstream mode after the decoder's fallback mapping).
#[allow(clippy::too_many_arguments)]
fn predict_luma_4x4(
    plane: &mut [u8],
    stride: usize,
    px: usize,
    py: usize,
    frame_w: usize,
    frame_h: usize,
    have_right: bool,
    mode: IntraMode,
) {
    let mut above = [128u8; 9];
    let mut left = [129u8; 4];
    let resolved = prepare_intra_edges(
        plane, stride, px, py, frame_w, frame_h, 0, 4, &mut above, &mut left, mode, have_right, 8,
    );
    let off = py * stride + px;
    intra_pred(
        &mut plane[off..],
        stride,
        &above[1..],
        &left,
        above[0],
        resolved,
        4,
        8,
    );
}

/// Predict one 4x4 chroma transform block in place.
#[allow(clippy::too_many_arguments)]
fn predict_chroma_4x4(
    plane: &mut [u8],
    stride: usize,
    px: usize,
    py: usize,
    frame_w: usize,
    frame_h: usize,
    have_right: bool,
    mode: IntraMode,
) {
    predict_luma_4x4(plane, stride, px, py, frame_w, frame_h, have_right, mode);
}

// ---------------------------------------------------------------------------
// Per-superblock residual coding
// ---------------------------------------------------------------------------

/// Quantised coefficients of one superblock, in decoder block order.
#[derive(Default)]
pub(crate) struct SbCoeffs {
    /// 16x16 luma 4x4 blocks, row-major.
    pub y: Vec<[i32; 16]>,
    /// 8x8 Cb 4x4 blocks, row-major.
    pub u: Vec<[i32; 16]>,
    /// 8x8 Cr 4x4 blocks, row-major.
    pub v: Vec<[i32; 16]>,
}

impl SbCoeffs {
    /// True when every coefficient of every plane is zero (the block is
    /// coded as skipped).
    pub fn is_empty(&self) -> bool {
        self.y
            .iter()
            .chain(&self.u)
            .chain(&self.v)
            .all(|b| b.iter().all(|&c| c == 0))
    }
}

/// Frame geometry shared by every transform block of one coded block.
struct BlockGeom {
    end_x: usize,
    end_y: usize,
    /// Full block width in 4x4 units (`BWH_TAB[1]` doubled); `have_right`
    /// is computed against it, not against the frame-clipped `end_x`.
    w4: usize,
    frame_w: usize,
    frame_h: usize,
}

impl BlockGeom {
    fn new(src: &SourceFrame<'_>, row: usize, col: usize, bs: BlockSize) -> Self {
        let cols_4x4 = src.width.div_ceil(8) * 2;
        let rows_4x4 = src.height.div_ceil(8) * 2;
        let (end_x, end_y) = block_end(bs, row, col, cols_4x4, rows_4x4);
        Self {
            end_x,
            end_y,
            w4: BWH_TAB[1][bs as usize][0] as usize * 2,
            frame_w: src.width.div_ceil(8) * 8,
            frame_h: src.height.div_ceil(8) * 8,
        }
    }
}

/// Code the luma plane of one block into `recon`: predict, transform,
/// quantise and reconstruct every 4x4 transform block in the decoder's order.
/// Returns the quantised coefficients and the squared error.
// Mirrors the decoder's per-transform-block loop; bundling the geometry
// and quantiser into structs would obscure the correspondence.
#[allow(clippy::too_many_arguments)]
fn code_luma(
    recon: &mut ReconFrame,
    src: &SourceFrame<'_>,
    row: usize,
    col: usize,
    bs: BlockSize,
    mode: IntraMode,
    dc_q: i32,
    ac_q: i32,
) -> (Vec<[i32; 16]>, u64) {
    let geom = BlockGeom::new(src, row, col, bs);
    let tx_type = tx_type_for(mode);
    let stride = recon.y.stride;
    let mut sse = 0u64;
    let mut coefs = Vec::with_capacity(geom.end_x * geom.end_y);

    for ty in 0..geom.end_y {
        for tx in 0..geom.end_x {
            let px = (col + tx) * 4;
            let py = (row + ty) * 4;
            let off = py * stride + px;
            predict_luma_4x4(
                &mut recon.y.data,
                stride,
                px,
                py,
                geom.frame_w,
                geom.frame_h,
                tx + 1 < geom.w4,
                mode,
            );

            let mut residual = [0i32; 16];
            for yy in 0..4 {
                for xx in 0..4 {
                    let sx = (px + xx).min(src.width - 1);
                    let sy = (py + yy).min(src.height - 1);
                    let pred = i32::from(recon.y.data[off + yy * stride + xx]);
                    residual[yy * 4 + xx] = i32::from(src.y[sy * src.y_stride + sx]) - pred;
                }
            }
            let coef = forward_4x4(&residual, tx_type);
            let q = quantize(&coef, dc_q, ac_q);
            let dq = dequantize(&q, dc_q, ac_q);
            itxfm_add(
                &mut recon.y.data[off..],
                stride,
                &dq,
                TxSize::Tx4x4,
                tx_type,
                8,
                eob(&dq),
            );
            for yy in 0..4 {
                for xx in 0..4 {
                    let sx = (px + xx).min(src.width - 1);
                    let sy = (py + yy).min(src.height - 1);
                    let rec = i32::from(recon.y.data[off + yy * stride + xx]);
                    let d = i32::from(src.y[sy * src.y_stride + sx]) - rec;
                    sse += (d * d) as u64;
                }
            }
            coefs.push(q);
        }
    }
    (coefs, sse)
}

/// Code both chroma planes of one block into `recon` with the same 4x4
/// transform pipeline (chroma always uses DCT_DCT, like the decoder).
// See `code_luma`.
#[allow(clippy::too_many_arguments)]
fn code_chroma(
    recon: &mut ReconFrame,
    src: &SourceFrame<'_>,
    row: usize,
    col: usize,
    bs: BlockSize,
    mode: IntraMode,
    dc_q: i32,
    ac_q: i32,
) -> (Vec<[i32; 16]>, Vec<[i32; 16]>, u64) {
    let geom = BlockGeom::new(src, row, col, bs);
    let uv_frame_w = src.width.div_ceil(8) * 4;
    let uv_frame_h = src.height.div_ceil(8) * 4;
    let end_x_uv = geom.end_x >> 1;
    let end_y_uv = geom.end_y >> 1;
    let col_uv = col >> 1;
    let row_uv = row >> 1;
    let uv_w4 = geom.w4 >> 1;
    let mut sse = 0u64;
    let mut coefs_u = Vec::with_capacity(end_x_uv * end_y_uv);
    let mut coefs_v = Vec::with_capacity(end_x_uv * end_y_uv);

    for pl in 0..2 {
        let (plane, src_plane, src_stride) = if pl == 0 {
            (&mut recon.u, src.u, src.u_stride)
        } else {
            (&mut recon.v, src.v, src.v_stride)
        };
        let stride = plane.stride;
        for ty in 0..end_y_uv {
            for tx in 0..end_x_uv {
                let px = (col_uv + tx) * 4;
                let py = (row_uv + ty) * 4;
                let off = py * stride + px;
                predict_chroma_4x4(
                    &mut plane.data,
                    stride,
                    px,
                    py,
                    uv_frame_w,
                    uv_frame_h,
                    tx + 1 < uv_w4,
                    mode,
                );

                let mut residual = [0i32; 16];
                for yy in 0..4 {
                    for xx in 0..4 {
                        let sx = (px + xx).min(src.uv_width - 1);
                        let sy = (py + yy).min(src.uv_height - 1);
                        let pred = i32::from(plane.data[off + yy * stride + xx]);
                        residual[yy * 4 + xx] = i32::from(src_plane[sy * src_stride + sx]) - pred;
                    }
                }
                let coef = forward_4x4(&residual, TxType::DctDct);
                let q = quantize(&coef, dc_q, ac_q);
                let dq = dequantize(&q, dc_q, ac_q);
                itxfm_add(
                    &mut plane.data[off..],
                    stride,
                    &dq,
                    TxSize::Tx4x4,
                    TxType::DctDct,
                    8,
                    eob(&dq),
                );
                for yy in 0..4 {
                    for xx in 0..4 {
                        let sx = (px + xx).min(src.uv_width - 1);
                        let sy = (py + yy).min(src.uv_height - 1);
                        let rec = i32::from(plane.data[off + yy * stride + xx]);
                        let d = i32::from(src_plane[sy * src_stride + sx]) - rec;
                        sse += (d * d) as u64;
                    }
                }
                if pl == 0 {
                    coefs_u.push(q);
                } else {
                    coefs_v.push(q);
                }
            }
        }
    }
    (coefs_u, coefs_v, sse)
}

/// Code one prediction block into `recon`: luma with `y_mode`, chroma with
/// `uv_mode` when `with_chroma` is set.
#[allow(clippy::too_many_arguments)]
pub(crate) fn process_block(
    recon: &mut ReconFrame,
    src: &SourceFrame<'_>,
    row: usize,
    col: usize,
    bs: BlockSize,
    y_mode: IntraMode,
    uv_mode: IntraMode,
    qp: u8,
    with_chroma: bool,
) -> (SbCoeffs, u64) {
    let dc_q = i32::from(get_dc_quant(qp, 0, 8));
    let ac_q = i32::from(get_ac_quant(qp, 0, 8));

    let (y, mut sse) = code_luma(recon, src, row, col, bs, y_mode, dc_q, ac_q);
    let mut coefs = SbCoeffs {
        y,
        ..SbCoeffs::default()
    };
    if with_chroma {
        let (u, v, chroma_sse) = code_chroma(recon, src, row, col, bs, uv_mode, dc_q, ac_q);
        coefs.u = u;
        coefs.v = v;
        sse += chroma_sse;
    }
    (coefs, sse)
}

/// Every bitstream intra mode, in bitstream order.
pub(crate) const INTRA_CANDIDATES: [IntraMode; 10] = [
    IntraMode::VertPred,
    IntraMode::HorPred,
    IntraMode::DcPred,
    IntraMode::DiagDownLeftPred,
    IntraMode::DiagDownRightPred,
    IntraMode::VertRightPred,
    IntraMode::HorDownPred,
    IntraMode::VertLeftPred,
    IntraMode::HorUpPred,
    IntraMode::TmVp8Pred,
];

/// Squared error of predicting the luma block with `mode`, restoring the
/// block region afterwards. `snap` is the region's saved contents.
fn luma_predict_sse(
    recon: &mut ReconFrame,
    src: &SourceFrame<'_>,
    row: usize,
    col: usize,
    bs: BlockSize,
    mode: IntraMode,
    snap: &[u8],
) -> u64 {
    let geom = BlockGeom::new(src, row, col, bs);
    let x0 = col * 4;
    let y0 = row * 4;
    restore(&mut recon.y, x0, y0, geom.end_x * 4, geom.end_y * 4, snap);
    let stride = recon.y.stride;
    let mut sse = 0u64;
    for ty in 0..geom.end_y {
        for tx in 0..geom.end_x {
            let px = (col + tx) * 4;
            let py = (row + ty) * 4;
            let off = py * stride + px;
            predict_luma_4x4(
                &mut recon.y.data,
                stride,
                px,
                py,
                geom.frame_w,
                geom.frame_h,
                tx + 1 < geom.w4,
                mode,
            );
            for yy in 0..4 {
                for xx in 0..4 {
                    let sx = (px + xx).min(src.width - 1);
                    let sy = (py + yy).min(src.height - 1);
                    let pred = i32::from(recon.y.data[off + yy * stride + xx]);
                    let d = i32::from(src.y[sy * src.y_stride + sx]) - pred;
                    sse += (d * d) as u64;
                }
            }
        }
    }
    sse
}

/// Number of modes that survive the prediction-SSE ranking and get a full
/// reconstructed-SSE evaluation.
const FULL_TRIALS: usize = 10;

/// Rank every bitstream luma intra mode by prediction SSE, best first,
/// restoring the block region afterwards.
pub(crate) fn rank_luma_modes(
    recon: &mut ReconFrame,
    src: &SourceFrame<'_>,
    row: usize,
    col: usize,
    bs: BlockSize,
) -> Vec<(u64, IntraMode)> {
    let geom = BlockGeom::new(src, row, col, bs);
    let x0 = col * 4;
    let y0 = row * 4;
    let w = geom.end_x * 4;
    let h = geom.end_y * 4;
    let snap = snapshot(&recon.y, x0, y0, w, h);
    let mut ranked: Vec<(u64, IntraMode)> = INTRA_CANDIDATES
        .iter()
        .map(|&cand| {
            (
                luma_predict_sse(recon, src, row, col, bs, cand, &snap),
                cand,
            )
        })
        .collect();
    restore(&mut recon.y, x0, y0, w, h, &snap);
    ranked.sort_by_key(|&(sse, _)| sse);
    ranked
}

/// Pick the luma intra mode for this block: rank every bitstream mode by
/// prediction SSE, then fully code the best few and keep the one with the
/// lowest reconstructed SSE.
pub(crate) fn choose_luma_mode(
    recon: &mut ReconFrame,
    src: &SourceFrame<'_>,
    row: usize,
    col: usize,
    bs: BlockSize,
    qp: u8,
    full: bool,
) -> IntraMode {
    let ranked = rank_luma_modes(recon, src, row, col, bs);
    if !full {
        return ranked[0].1;
    }
    let geom = BlockGeom::new(src, row, col, bs);
    let x0 = col * 4;
    let y0 = row * 4;
    let w = geom.end_x * 4;
    let h = geom.end_y * 4;
    let snap = snapshot(&recon.y, x0, y0, w, h);
    let dc_q = i32::from(get_dc_quant(qp, 0, 8));
    let ac_q = i32::from(get_ac_quant(qp, 0, 8));
    let mut best = ranked[0].1;
    if full {
        let mut best_sse = u64::MAX;
        for &(_, cand) in ranked.iter().take(FULL_TRIALS) {
            restore(&mut recon.y, x0, y0, w, h, &snap);
            let (_, sse) = code_luma(recon, src, row, col, bs, cand, dc_q, ac_q);
            if sse < best_sse {
                best_sse = sse;
                best = cand;
            }
        }
        restore(&mut recon.y, x0, y0, w, h, &snap);
    }
    best
}

/// Squared error of predicting the chroma block with `mode`, restoring the
/// block regions afterwards.
// See `code_luma`.
#[allow(clippy::too_many_arguments)]
fn chroma_predict_sse(
    recon: &mut ReconFrame,
    src: &SourceFrame<'_>,
    row: usize,
    col: usize,
    bs: BlockSize,
    mode: IntraMode,
    snap_u: &[u8],
    snap_v: &[u8],
) -> u64 {
    let geom = BlockGeom::new(src, row, col, bs);
    let uv_frame_w = src.width.div_ceil(8) * 4;
    let uv_frame_h = src.height.div_ceil(8) * 4;
    let end_x_uv = geom.end_x >> 1;
    let end_y_uv = geom.end_y >> 1;
    let col_uv = col >> 1;
    let row_uv = row >> 1;
    let uv_w4 = geom.w4 >> 1;
    let w = end_x_uv * 4;
    let h = end_y_uv * 4;
    let x0 = col_uv * 4;
    let y0 = row_uv * 4;
    let mut sse = 0u64;
    for pl in 0..2 {
        let (plane, src_plane, src_stride, snap) = if pl == 0 {
            (&mut recon.u, src.u, src.u_stride, snap_u)
        } else {
            (&mut recon.v, src.v, src.v_stride, snap_v)
        };
        restore(plane, x0, y0, w, h, snap);
        let stride = plane.stride;
        for ty in 0..end_y_uv {
            for tx in 0..end_x_uv {
                let px = (col_uv + tx) * 4;
                let py = (row_uv + ty) * 4;
                let off = py * stride + px;
                predict_chroma_4x4(
                    &mut plane.data,
                    stride,
                    px,
                    py,
                    uv_frame_w,
                    uv_frame_h,
                    tx + 1 < uv_w4,
                    mode,
                );
                for yy in 0..4 {
                    for xx in 0..4 {
                        let sx = (px + xx).min(src.uv_width - 1);
                        let sy = (py + yy).min(src.uv_height - 1);
                        let pred = i32::from(plane.data[off + yy * stride + xx]);
                        let d = i32::from(src_plane[sy * src_stride + sx]) - pred;
                        sse += (d * d) as u64;
                    }
                }
            }
        }
    }
    sse
}

/// Rank every bitstream chroma intra mode by prediction SSE, best first,
/// restoring the block regions afterwards.
pub(crate) fn rank_uv_modes(
    recon: &mut ReconFrame,
    src: &SourceFrame<'_>,
    row: usize,
    col: usize,
    bs: BlockSize,
) -> Vec<(u64, IntraMode)> {
    let geom = BlockGeom::new(src, row, col, bs);
    let w = (geom.end_x >> 1) * 4;
    let h = (geom.end_y >> 1) * 4;
    let x0 = (col >> 1) * 4;
    let y0 = (row >> 1) * 4;
    let snap_u = snapshot(&recon.u, x0, y0, w, h);
    let snap_v = snapshot(&recon.v, x0, y0, w, h);
    let mut ranked: Vec<(u64, IntraMode)> = INTRA_CANDIDATES
        .iter()
        .map(|&cand| {
            (
                chroma_predict_sse(recon, src, row, col, bs, cand, &snap_u, &snap_v),
                cand,
            )
        })
        .collect();
    restore(&mut recon.u, x0, y0, w, h, &snap_u);
    restore(&mut recon.v, x0, y0, w, h, &snap_v);
    ranked.sort_by_key(|&(sse, _)| sse);
    ranked
}

/// Pick the chroma intra mode for this block with the same two-stage search
/// as luma: prediction-SSE ranking, then full reconstructed SSE.
pub(crate) fn choose_uv_mode(
    recon: &mut ReconFrame,
    src: &SourceFrame<'_>,
    row: usize,
    col: usize,
    bs: BlockSize,
    qp: u8,
    full: bool,
) -> IntraMode {
    let ranked = rank_uv_modes(recon, src, row, col, bs);
    if !full {
        return ranked[0].1;
    }
    let geom = BlockGeom::new(src, row, col, bs);
    let w = (geom.end_x >> 1) * 4;
    let h = (geom.end_y >> 1) * 4;
    let x0 = (col >> 1) * 4;
    let y0 = (row >> 1) * 4;
    let snap_u = snapshot(&recon.u, x0, y0, w, h);
    let snap_v = snapshot(&recon.v, x0, y0, w, h);
    let dc_q = i32::from(get_dc_quant(qp, 0, 8));
    let ac_q = i32::from(get_ac_quant(qp, 0, 8));
    let mut best = ranked[0].1;
    if full {
        let mut best_sse = u64::MAX;
        for &(_, cand) in ranked.iter().take(FULL_TRIALS) {
            restore(&mut recon.u, x0, y0, w, h, &snap_u);
            restore(&mut recon.v, x0, y0, w, h, &snap_v);
            let (_, _, sse) = code_chroma(recon, src, row, col, bs, cand, dc_q, ac_q);
            if sse < best_sse {
                best_sse = sse;
                best = cand;
            }
        }
        restore(&mut recon.u, x0, y0, w, h, &snap_u);
        restore(&mut recon.v, x0, y0, w, h, &snap_v);
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 4x4 block with no neighbours resolves DC to DC_128 and reproduces
    /// the decoder's sentinel behaviour.
    #[test]
    fn first_block_predicts_128() {
        let plane = vec![0u8; 64 * 64];
        let mut above = [128u8; 9];
        let mut left = [129u8; 4];
        let resolved = prepare_intra_edges(
            &plane,
            64,
            0,
            0,
            64,
            64,
            0,
            4,
            &mut above,
            &mut left,
            IntraMode::DcPred,
            true,
            8,
        );
        assert_eq!(resolved, IntraMode::Dc128Pred);
    }
}
