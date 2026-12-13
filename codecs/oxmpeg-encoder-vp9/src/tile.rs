//! VP9 tile writer: the superblock loop for an intra keyframe.
//!
//! Mirrors the keyframe path of `decode_sb` / `decode_block` in
//! `oxmpeg-codec-vp9/src/block.rs`, including the above-row / left-column
//! neighbour context bookkeeping and the partition rules at the frame edges,
//! so the decoder derives exactly the probabilities used here. Superblocks are
//! coded with 4x4 transforms; a leaf block's luma intra mode is searched among
//! DC/V/H/TM, chroma is coded as DC, and the residual is transformed,
//! quantised and reconstructed in a closed loop.

use oxmpeg_codec_vp9::context::{AboveContext, LeftContext};
use oxmpeg_codec_vp9::data::{
    BWH_TAB, DEFAULT_COEF_PROBS, INTRA_TXFM_TYPE, INTRAMODE_TREE, KF_PARTITION_PROBS,
    KF_UV_MODE_PROBS, KF_Y_MODE_PROBS,
};
use oxmpeg_codec_vp9::header::default_prob_context;
use oxmpeg_codec_vp9::types::{BlockSize, IntraMode};

use crate::bool_encoder::BoolEncoder;
use crate::coeff::{scan_4x4, write_coeffs_block};
use crate::residual::{ReconFrame, SourceFrame, choose_luma_mode, process_block};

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
    };

    for sb_row in 0..sb_rows {
        st.left.reset(true);
        for sb_col in 0..sb_cols {
            code_sb(&mut st, &fp, sb_row * 16, sb_col * 16, 0);
        }
    }
    TileResult {
        data: st.be.finish(),
        recon: st.recon,
    }
}

/// Walk `tree` from the root to `target` and return the branch bits.
fn tree_path(tree: &[[i8; 2]], target: i8) -> Vec<bool> {
    fn walk(tree: &[[i8; 2]], node: usize, target: i8, bits: &mut Vec<bool>) -> bool {
        for branch in 0..2 {
            let next = tree[node][branch];
            bits.push(branch == 1);
            if next == -target {
                return true;
            }
            if next > 0 && walk(tree, next as usize, target, bits) {
                return true;
            }
            bits.pop();
        }
        false
    }
    let mut bits = Vec::new();
    assert!(
        walk(tree, 0, target, &mut bits),
        "mode {target} not in tree"
    );
    bits
}

/// Write one intra mode through `tree` using `probs` per tree node.
fn write_intra_mode(be: &mut BoolEncoder, mode: IntraMode, probs: &[u8; 9]) {
    for (node, bit) in tree_path(&INTRAMODE_TREE, mode as i8).iter().enumerate() {
        be.put(*bit, probs[node]);
    }
}

/// Derive the block size from partition level and partition type
/// (`bl * 3 + bp` in vp9block.c).
fn bs_from_bl_bp(bl: usize, bp: usize) -> BlockSize {
    BlockSize::try_from((bl * 3 + bp) as u8).expect("valid block size")
}

/// Code one node of the partition tree, mirroring `decode_sb`.
///
/// `bl` is the block level (0 = 64x64). At frame edges the decoder drops
/// branches that cannot fit, so the writer follows the same path and only
/// emits the bits the decoder will read.
fn code_sb(st: &mut TileState, fp: &FrameParams<'_>, row: usize, col: usize, bl: usize) {
    let hbs = 8 >> bl;
    let row7 = (row >> 1) & 7;
    let above_bit = if col < st.above.partition.len() {
        (st.above.partition[col] >> (3 - bl as u8)) & 1
    } else {
        0
    };
    let left_bit = (st.left.partition[row7] >> (3 - bl as u8)) & 1;
    let c = (above_bit | (left_bit << 1)) as usize;
    let p = KF_PARTITION_PROBS[bl][c];
    let cols = fp.cols_4x4;
    let rows = fp.rows_4x4;

    if bl == 3 {
        // 8x8 is the leaf level: always a full partition tree.
        st.be.put(false, p[0]);
        write_block(st, fp, row, col, bs_from_bl_bp(bl, 0));
    } else if col + hbs < cols {
        if row + hbs < rows {
            st.be.put(false, p[0]);
            write_block(st, fp, row, col, bs_from_bl_bp(bl, 0));
        } else {
            // Row overhang: only H or SPLIT.
            st.be.put(false, p[1]);
            write_block(st, fp, row, col, bs_from_bl_bp(bl, 1));
        }
    } else if row + hbs < rows {
        // Column overhang: only V or SPLIT.
        st.be.put(false, p[2]);
        write_block(st, fp, row, col, bs_from_bl_bp(bl, 2));
    } else {
        // Corner: SPLIT is forced, no partition bit is read. Only the
        // top-left quadrant can still intersect the frame, so the decoder
        // recurses into that one alone.
        code_sb(st, fp, row, col, bl + 1);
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
fn write_block(st: &mut TileState, fp: &FrameParams<'_>, row: usize, col: usize, bs: BlockSize) {
    let row7 = (row >> 1) & 7;
    let end_x = (BWH_TAB[1][bs as usize][0] as usize * 2).min(fp.cols_4x4.saturating_sub(col));
    let end_y = (BWH_TAB[1][bs as usize][1] as usize * 2).min(fp.rows_4x4.saturating_sub(row));

    // --- residual first: the skip flag says whether anything was coded ---
    let mode = if end_x == 0 || end_y == 0 {
        IntraMode::DcPred
    } else {
        choose_luma_mode(&st.recon, &fp.src, row, col, bs, fp.qp)
    };
    let (coefs, _sse) = process_block(&mut st.recon, &fp.src, row, col, bs, mode, fp.qp, true);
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
    write_intra_mode(&mut st.be, IntraMode::DcPred, &KF_UV_MODE_PROBS[last_y]);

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
