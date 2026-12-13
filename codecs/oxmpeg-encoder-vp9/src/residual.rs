//! Residual coding for one 64x64 superblock: intra prediction, forward
//! transform, quantisation and closed-loop reconstruction.
//!
//! Everything here mirrors the keyframe reconstruction path of
//! `oxmpeg-codec-vp9` (`recon.rs` + `idct.rs`): the encoder predicts from
//! the same neighbour pixels, with the same edge padding and mode fallbacks,
//! and reconstructs with the decoder's own inverse transform. The reference
//! frames therefore equal what a decoder builds from the emitted bitstream;
//! `tile.rs`'s tests prove that equality through the real decoder.

use oxmpeg_codec_vp9::data::BWH_TAB;
use oxmpeg_codec_vp9::idct::itxfm_add;
use oxmpeg_codec_vp9::intra_pred::intra_pred;
use oxmpeg_codec_vp9::quant::{get_ac_quant, get_dc_quant};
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
// Neighbour preparation  (mirrors prepare_intra_edges in recon.rs)
// ---------------------------------------------------------------------------

/// Pixel neighbour requirements of one (resolved) intra mode.
struct EdgeNeeds {
    top: bool,
    left: bool,
    topleft: bool,
}

/// Which neighbours each mode reads. Mirrors `EDGE_NEEDS` in recon.rs for
/// the modes this encoder can reach; none of them needs top-right pixels.
fn edge_needs(mode: IntraMode) -> EdgeNeeds {
    use IntraMode::{
        Dc127Pred, Dc128Pred, Dc129Pred, DcPred, DiagDownLeftPred, DiagDownRightPred, HorDownPred,
        HorPred, HorUpPred, LeftDcPred, TmVp8Pred, TopDcPred, VertLeftPred, VertPred,
        VertRightPred,
    };
    let (top, left, topleft) = match mode {
        VertPred | TopDcPred | DiagDownLeftPred | VertLeftPred => (true, false, false),
        HorPred | LeftDcPred | HorUpPred => (false, true, false),
        DcPred => (true, true, false),
        DiagDownRightPred | VertRightPred | HorDownPred | TmVp8Pred => (true, true, true),
        Dc128Pred | Dc127Pred | Dc129Pred => (false, false, false),
    };
    EdgeNeeds { top, left, topleft }
}

/// `mode_conv[mode][have_left][have_top]`: the fallback mode when a neighbour
/// is missing. Mirrors `MODE_CONV` in recon.rs (vp9recon.c).
fn mode_conv(mode: IntraMode) -> [[IntraMode; 2]; 2] {
    use IntraMode::{
        Dc127Pred, Dc128Pred, Dc129Pred, DcPred, DiagDownLeftPred, DiagDownRightPred, HorDownPred,
        HorPred, HorUpPred, LeftDcPred, TmVp8Pred, TopDcPred, VertLeftPred, VertPred,
        VertRightPred,
    };
    match mode {
        VertPred => [[Dc127Pred, VertPred], [Dc127Pred, VertPred]],
        HorPred => [[Dc129Pred, Dc129Pred], [HorPred, HorPred]],
        DcPred => [[Dc128Pred, TopDcPred], [LeftDcPred, DcPred]],
        DiagDownLeftPred => [[Dc127Pred, DiagDownLeftPred], [Dc127Pred, DiagDownLeftPred]],
        DiagDownRightPred => [
            [DiagDownRightPred, DiagDownRightPred],
            [DiagDownRightPred, DiagDownRightPred],
        ],
        VertRightPred => [
            [VertRightPred, VertRightPred],
            [VertRightPred, VertRightPred],
        ],
        HorDownPred => [[HorDownPred, HorDownPred], [HorDownPred, HorDownPred]],
        VertLeftPred => [[Dc127Pred, VertLeftPred], [Dc127Pred, VertLeftPred]],
        HorUpPred => [[Dc129Pred, Dc129Pred], [HorUpPred, HorUpPred]],
        TmVp8Pred => [[Dc129Pred, VertPred], [HorPred, TmVp8Pred]],
        // The remaining modes are only produced as fallbacks, never as input.
        _ => [[mode, mode], [mode, mode]],
    }
}

/// Fill the `above` (top row), `left` (left column, bottom-to-top) and
/// `top_left` neighbour pixels for one 4x4 transform block and return the
/// resolved prediction mode.
///
/// A direct mirror of `prepare_intra_edges` in `oxmpeg-codec-vp9::recon`
/// for 4x4 blocks of an 8-bit frame.
#[allow(clippy::too_many_arguments)]
fn prepare_edges(
    plane: &[u8],
    stride: usize,
    px: usize,
    py: usize,
    frame_w: usize,
    frame_h: usize,
    tile_col_start_px: usize,
    mode: IntraMode,
    above: &mut [u8; 8],
    left: &mut [u8; 4],
    top_left: &mut u8,
) -> IntraMode {
    const LOW: u8 = 127;
    const HIGH: u8 = 129;

    let have_top = py > 0;
    let have_left = px > tile_col_start_px;
    let resolved = mode_conv(mode)[have_left as usize][have_top as usize];
    let needs = edge_needs(resolved);
    debug_assert!(!matches!(
        resolved,
        IntraMode::DiagDownLeftPred | IntraMode::VertLeftPred
    ));

    if needs.top {
        let n_px_have = frame_w.saturating_sub(px);
        if have_top && (!needs.topleft || have_left) && 4 <= n_px_have {
            for i in 0..4 {
                above[i] = plane[(py - 1) * stride + px + i];
            }
        } else if have_top {
            let avail = n_px_have.min(4);
            for i in 0..avail {
                above[i] = plane[(py - 1) * stride + px + i];
            }
            let pad = if avail > 0 {
                plane[(py - 1) * stride + px + avail - 1]
            } else {
                LOW
            };
            above[avail..4].fill(pad);
        } else {
            above[..4].fill(LOW);
        }
        if needs.topleft {
            *top_left = if have_left && have_top {
                plane[(py - 1) * stride + px - 1]
            } else if have_top {
                HIGH
            } else {
                LOW
            };
        }
    }

    if needs.left {
        let n_have_rows = frame_h.saturating_sub(py).min(4);
        if have_left {
            if n_have_rows >= 4 {
                for i in 0..4 {
                    left[3 - i] = plane[(py + i) * stride + px - 1];
                }
            } else {
                for i in 0..n_have_rows {
                    left[3 - i] = plane[(py + i) * stride + px - 1];
                }
                let pad = if n_have_rows > 0 {
                    plane[(py + n_have_rows - 1) * stride + px - 1]
                } else {
                    HIGH
                };
                left[..4 - n_have_rows].fill(pad);
            }
        } else {
            left.fill(HIGH);
        }
    }

    resolved
}

// ---------------------------------------------------------------------------
// Transform type per intra mode  (INTRA_TXFM_TYPE in the decoder)
// ---------------------------------------------------------------------------

/// The transform type the decoder derives from an intra mode.
fn tx_type_for(mode: IntraMode) -> TxType {
    match mode {
        IntraMode::VertPred => TxType::AdstDct,
        IntraMode::HorPred => TxType::DctAdst,
        IntraMode::TmVp8Pred => TxType::AdstAdst,
        _ => TxType::DctDct,
    }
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

/// Code one prediction block into `recon`: predict, transform, quantise and
/// reconstruct every 4x4 transform block in the decoder's order.
///
/// `row`/`col` are the block's position in 4x4 units; the block can be
/// clipped by the frame edge (a partial superblock), in which case only the
/// cells inside the frame grid are coded. Returns the quantised coefficients
/// and the sum of squared errors against the source over the reconstructed
/// area. `with_chroma` is false during the luma mode search, where the
/// chroma decision cannot change.
#[allow(clippy::too_many_arguments)]
pub(crate) fn process_block(
    recon: &mut ReconFrame,
    src: &SourceFrame<'_>,
    row: usize,
    col: usize,
    bs: BlockSize,
    mode: IntraMode,
    qp: u8,
    with_chroma: bool,
) -> (SbCoeffs, u64) {
    let width = src.width;
    let height = src.height;
    let cols_4x4 = width.div_ceil(8) * 2;
    let rows_4x4 = height.div_ceil(8) * 2;
    let frame_w = width.div_ceil(8) * 8;
    let frame_h = height.div_ceil(8) * 8;

    let end_x = (BWH_TAB[1][bs as usize][0] as usize * 2).min(cols_4x4.saturating_sub(col));
    let end_y = (BWH_TAB[1][bs as usize][1] as usize * 2).min(rows_4x4.saturating_sub(row));

    let dc_q = i32::from(get_dc_quant(qp, 0, 8));
    let ac_q = i32::from(get_ac_quant(qp, 0, 8));
    let tx_type = tx_type_for(mode);

    let mut sse = 0u64;
    let mut coefs = SbCoeffs::default();

    // Luma: one 4x4 transform per 4x4 cell, raster order.
    for ty in 0..end_y {
        for tx in 0..end_x {
            let px = (col + tx) * 4;
            let py = (row + ty) * 4;
            let off = py * recon.y.stride + px;
            let stride = recon.y.stride;
            let mut above = [0u8; 8];
            let mut left = [0u8; 4];
            let mut top_left = 0u8;
            let resolved = prepare_edges(
                &recon.y.data,
                stride,
                px,
                py,
                frame_w,
                frame_h,
                0,
                mode,
                &mut above,
                &mut left,
                &mut top_left,
            );
            intra_pred(
                &mut recon.y.data[off..],
                stride,
                &above,
                &left,
                top_left,
                resolved,
                4,
                8,
            );

            let mut residual = [0i32; 16];
            for yy in 0..4 {
                for xx in 0..4 {
                    let sx = (px + xx).min(width - 1);
                    let sy = (py + yy).min(height - 1);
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
                    let sx = (px + xx).min(width - 1);
                    let sy = (py + yy).min(height - 1);
                    let rec = i32::from(recon.y.data[off + yy * stride + xx]);
                    let d = i32::from(src.y[sy * src.y_stride + sx]) - rec;
                    sse += (d * d) as u64;
                }
            }
            coefs.y.push(q);
        }
    }

    if !with_chroma {
        return (coefs, sse);
    }

    // Chroma: DC mode only, 4x4 transforms on the subsampled grid.
    let uv_frame_w = width.div_ceil(8) * 4;
    let uv_frame_h = height.div_ceil(8) * 4;
    let end_x_uv = end_x >> 1;
    let end_y_uv = end_y >> 1;
    let col_uv = col >> 1;
    let row_uv = row >> 1;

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
                let mut above = [0u8; 8];
                let mut left = [0u8; 4];
                let mut top_left = 0u8;
                let resolved = prepare_edges(
                    &plane.data,
                    stride,
                    px,
                    py,
                    uv_frame_w,
                    uv_frame_h,
                    0,
                    IntraMode::DcPred,
                    &mut above,
                    &mut left,
                    &mut top_left,
                );
                intra_pred(
                    &mut plane.data[off..],
                    stride,
                    &above,
                    &left,
                    top_left,
                    resolved,
                    4,
                    8,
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
                    coefs.u.push(q);
                } else {
                    coefs.v.push(q);
                }
            }
        }
    }

    (coefs, sse)
}

/// Candidate luma intra modes for the superblock search.
pub(crate) const LUMA_CANDIDATES: [IntraMode; 4] = [
    IntraMode::DcPred,
    IntraMode::VertPred,
    IntraMode::HorPred,
    IntraMode::TmVp8Pred,
];

/// Pick the luma mode with the lowest reconstructed SSE for this block,
/// trying each candidate with the full residual pipeline.
pub(crate) fn choose_luma_mode(
    recon: &ReconFrame,
    src: &SourceFrame<'_>,
    row: usize,
    col: usize,
    bs: BlockSize,
    qp: u8,
) -> IntraMode {
    let mut best = IntraMode::DcPred;
    let mut best_sse = u64::MAX;
    for cand in LUMA_CANDIDATES {
        let mut trial = recon.clone();
        let (_, sse) = process_block(&mut trial, src, row, col, bs, cand, qp, false);
        if sse < best_sse {
            best_sse = sse;
            best = cand;
        }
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
        let mut above = [0u8; 8];
        let mut left = [0u8; 4];
        let mut top_left = 0u8;
        let resolved = prepare_edges(
            &plane,
            64,
            0,
            0,
            64,
            64,
            0,
            IntraMode::DcPred,
            &mut above,
            &mut left,
            &mut top_left,
        );
        assert_eq!(resolved, IntraMode::Dc128Pred);
    }
}
