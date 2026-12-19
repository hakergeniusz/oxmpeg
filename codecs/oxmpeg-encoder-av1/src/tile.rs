// Tile data for the M1/M2 keyframe.
//
// One 64x64 superblock covers a frame no larger than 64x64 in each dimension.
// M1 coded the block as `PARTITION_NONE`, `skip = 1` and DC intra prediction
// for both luma and chroma, so a decoder reconstructed a uniform mid-grey
// frame without reading any residual. M2 keeps that exact stream for flat
// (all-128) frames of the 64x64 class and codes a real residual otherwise:
//
//   * `skip = 0`, DC intra prediction, computed per transform block from the
//     already reconstructed neighbours exactly like dav1d's `recon_b_intra`
//     (the encoder keeps a reconstruction buffer for this),
//   * luma transform size TX_16X16 for frames in `33..=64` (the smallest the
//     64x64 block allows) and TX_4X4 for frames in `9..=16` (the smallest the
//     16x16 block allows), each split into transform blocks,
//   * DCT_DCT coefficients per transform block (see [`crate::coef`]),
//   * chroma transform blocks with no coefficients.
//
// The symbol order mirrors dav1d's `decode_sb` / `decode_b` /
// `read_coef_blocks` (the reference decoder `oxmpeg-rav1d` wraps), which
// follow the AV1 specification's decode process in 5.11.
//
// With `disable_cdf_update = 1` in the frame header, every symbol uses the
// default CDF unchanged, so no adaptation state has to be tracked.
//
// LGPL-2.1-or-later, same as FFmpeg.

use crate::cdf::{
    DC_PRED, KF_Y_MODE_CTX_00, PARTITION_64X64_CTX0, PARTITION_NONE, UV_MODE_CFL_DISALLOWED_DC,
};
use crate::cdf_coef::{
    BASE_TOK_CTX0_LUMA, BASE_TOK_CTX2_LUMA, BLOCK_SKIP_CTX0, BR_TOK_CTX0_LUMA, BR_TOK_CTX2_LUMA,
    COEF_SKIP_4X4, COEF_SKIP_8X8, COEF_SKIP_16X16, COEF_SKIP_32X32_CTX7, DC_SIGN_LUMA,
    EOB_BASE_TOK_CTX0_LUMA, EOB_BASE_TOK_CTX2_LUMA, EOB_BIN_16_LUMA_2D, EOB_BIN_256_LUMA_2D,
    EOB_HI_BIT_CTX0_LUMA, EOB_HI_BIT_CTX2_LUMA, PARTITION_16X16_CTX0, TXSZ_16X16_CTX0,
    TXSZ_64X64_CTX0, TXTP_INTRA1_4X4_DC, TXTP_INTRA2_16X16_DC, UV_MODE_CFL_DC,
};
use crate::coef::{self, Neighbors, SCAN_4X4, SCAN_16X16, TxLayout};
use crate::dct::{Dct4, Dct16};
use crate::symbol::SymbolEncoder;

/// `base_q_idx` of the residual path. Kept at or below 20 so the default
/// coefficient CDFs are the `qcat = 0` set.
pub(crate) const BASE_Q_IDX: u8 = 20;

/// Luma DC/AC dequantisation factors for [`BASE_Q_IDX`], from
/// `dav1d_dq_tbl[0][20] = { 24, 27 }` in the AV1 specification's dequant
/// tables (delta_q fields are all zero).
pub(crate) const DC_DQ: u32 = 24;
/// Luma AC dequantisation factor, see [`DC_DQ`].
pub(crate) const AC_DQ: u32 = 27;

/// Largest coefficient magnitude the M2 encoder emits (the token syntax
/// escapes to Exp-Golomb, so this only bounds the encoder's own arithmetic).
const MAX_TOKEN: i32 = 1 << 20;

/// Whether M2 can code a frame of this size.
///
/// The 64x64 path needs the single superblock to be splittable in both
/// directions at the top partition level (so exactly one partition symbol is
/// read and `PARTITION_NONE` is legal): dimensions in `33..=64`. The 4x4 path
/// covers frames that fit in the single 16x16 block the partition recursion
/// reaches without reading a partition symbol at 64x64 or 32x32: dimensions
/// in `9..=16`. Other sizes take dav1d's one-direction or recursive partition
/// paths, which M2 does not implement.
pub(crate) fn dimensions_supported(width: u32, height: u32) -> bool {
    ((33..=64).contains(&width) && (33..=64).contains(&height))
        || ((9..=16).contains(&width) && (9..=16).contains(&height))
}

/// Entropy-coded tile segment for the single-superblock keyframe.
///
/// `luma` is the packed Y plane. A flat all-128 frame of the 64x64 class keeps
/// the M1 lossless stream byte for byte; anything else carries a coded
/// residual (16x16 transforms in a 64x64 block, 4x4 transforms in a 16x16
/// block).
pub(crate) fn encode_keyframe_tile(luma: &[u8], width: u32, height: u32) -> Vec<u8> {
    if width <= 16 && height <= 16 {
        encode_small_tile(luma, width, height)
    } else if luma.iter().all(|&p| p == 128) {
        encode_flat_tile()
    } else {
        encode_residual_tile(luma, width, height)
    }
}

/// M1: `PARTITION_NONE`, `skip = 1`, DC prediction for luma and chroma.
fn encode_flat_tile() -> Vec<u8> {
    let mut enc = SymbolEncoder::new();
    // decode_sb at BL_64X64: has_rows && has_cols, context 0 (all neighbour
    // partition contexts start at zero).
    enc.symbol(PARTITION_NONE, &PARTITION_64X64_CTX0);
    // decode_b: skip flag, context 0 (no above/left skip contexts yet).
    // skip = 1 means no residual and no coefficient syntax follows.
    enc.symbol(1, &crate::cdf::SKIP_CTX0);
    // Intra luma mode, kf_y_mode_cdf[above = DC][left = DC].
    enc.symbol(DC_PRED, &KF_Y_MODE_CTX_00);
    // Intra chroma mode; CFL is disallowed for 64x64 blocks, so the CDF has
    // 13 symbols and uv_mode_cdf[0][DC_PRED] is used.
    enc.symbol(DC_PRED, &UV_MODE_CFL_DISALLOWED_DC);
    enc.finish()
}

/// Reconstructed luma so far, used to predict later transform blocks the way
/// the decoder does: intra DC prediction runs per transform block over the
/// already reconstructed top row and left column.
struct Recon {
    buf: Vec<u8>,
    stride: usize,
    /// Extent of the coded grid in pixels (the frame rounded up to 4px).
    gw: usize,
    gh: usize,
}

impl Recon {
    fn new(w4: usize, h4: usize) -> Self {
        let (gw, gh) = (w4 * 4, h4 * 4);
        // The buffer covers the whole 64x64 superblock: transform blocks at
        // the frame edge still reconstruct past the coded grid, exactly like
        // dav1d writing into the padded frame buffer. Reads are clamped to the
        // grid.
        Self {
            buf: vec![128; 64 * 64],
            stride: 64,
            gw,
            gh,
        }
    }

    /// A reconstructed sample, edge-extended past the coded grid like dav1d's
    /// intra edge array.
    fn at(&self, x: usize, y: usize) -> u8 {
        let x = x.min(self.gw - 1);
        let y = y.min(self.gh - 1);
        self.buf[y * self.stride + x]
    }

    /// AV1 DC intra prediction for a `w` x `h` transform block at `(bx, by)`.
    fn dc_pred(&self, bx: usize, by: usize, w: usize, h: usize) -> u8 {
        let have_top = by > 0;
        let have_left = bx > 0;
        let mut sum = 0u32;
        if have_top {
            sum += (0..w).map(|i| self.at(bx + i, by - 1) as u32).sum::<u32>();
        }
        if have_left {
            sum += (0..h).map(|i| self.at(bx - 1, by + i) as u32).sum::<u32>();
        }
        if have_top && have_left {
            let d = (w + h) as u32;
            ((sum + (d >> 1)) / d) as u8
        } else if have_top {
            ((sum + (w as u32 >> 1)) / w as u32) as u8
        } else if have_left {
            ((sum + (h as u32 >> 1)) / h as u32) as u8
        } else {
            128
        }
    }

    /// Store a reconstructed block of `w` x `h` pixels at `(bx, by)`.
    fn store(&mut self, bx: usize, by: usize, w: usize, h: usize, block: &[u8]) {
        for i in 0..h {
            let dst = (by + i) * self.stride + bx;
            self.buf[dst..dst + w].copy_from_slice(&block[i * w..][..w]);
        }
    }
}

/// Quantised coefficients of one 16x16 transform block of the packed luma
/// plane, in raster order, against a prediction. Pixels outside the frame
/// contribute zero residual.
fn block_tokens(
    dct: &Dct16,
    luma: &[u8],
    w: usize,
    h: usize,
    gx: usize,
    gy: usize,
    pred: u8,
) -> [i32; 256] {
    let mut residual = [0.0f64; 256];
    for i in 0..16 {
        for j in 0..16 {
            let px = gx * 16 + j;
            let py = gy * 16 + i;
            if px < w && py < h {
                residual[i * 16 + j] = luma[py * w + px] as f64 - pred as f64;
            }
        }
    }
    let coeff = dct.forward(&residual);
    let mut tokens = [0i32; 256];
    for (k, token) in tokens.iter_mut().enumerate() {
        let dq = if k == 0 { DC_DQ } else { AC_DQ } as f64;
        *token = ((coeff[k] / dq).round() as i32).clamp(-MAX_TOKEN, MAX_TOKEN);
    }
    tokens
}

/// Geometry and default CDFs of the 16x16 luma transform used by the 64x64
/// residual block.
fn layout_16x16() -> TxLayout<'static> {
    TxLayout {
        n: 256,
        w4: 4,
        h4: 4,
        stride: 16,
        shift: 4,
        mask: 15,
        tx2dszctx: 4,
        scan: &SCAN_16X16,
        eob_bin: &EOB_BIN_256_LUMA_2D,
        eob_hi_bit: &EOB_HI_BIT_CTX2_LUMA,
        eob_base_tok: &EOB_BASE_TOK_CTX2_LUMA,
        base_tok: &BASE_TOK_CTX2_LUMA,
        br_tok: &BR_TOK_CTX2_LUMA,
        dc_sign: &DC_SIGN_LUMA,
        skip: &COEF_SKIP_16X16,
        txtp: &TXTP_INTRA2_16X16_DC,
    }
}

/// Geometry and default CDFs of the 4x4 luma transform used by the 16x16
/// residual block.
fn layout_4x4() -> TxLayout<'static> {
    TxLayout {
        n: 16,
        w4: 1,
        h4: 1,
        stride: 4,
        shift: 2,
        mask: 3,
        tx2dszctx: 0,
        scan: &SCAN_4X4,
        eob_bin: &EOB_BIN_16_LUMA_2D,
        eob_hi_bit: &EOB_HI_BIT_CTX0_LUMA,
        eob_base_tok: &EOB_BASE_TOK_CTX0_LUMA,
        base_tok: &BASE_TOK_CTX0_LUMA,
        br_tok: &BR_TOK_CTX0_LUMA,
        dc_sign: &DC_SIGN_LUMA,
        skip: &COEF_SKIP_4X4,
        txtp: &TXTP_INTRA1_4X4_DC,
    }
}

/// Quantised coefficients of one 4x4 transform block of the packed luma
/// plane, in raster order. Pixels outside the frame contribute zero residual.
fn block_tokens_4(
    dct: &Dct4,
    luma: &[u8],
    w: usize,
    h: usize,
    bx4: usize,
    by4: usize,
    pred: u8,
) -> [i32; 16] {
    let mut residual = [0.0f64; 16];
    for i in 0..4 {
        for j in 0..4 {
            let px = bx4 * 4 + j;
            let py = by4 * 4 + i;
            if px < w && py < h {
                residual[i * 4 + j] = luma[py * w + px] as f64 - pred as f64;
            }
        }
    }
    let coeff = dct.forward(&residual);
    let mut tokens = [0i32; 16];
    for (k, token) in tokens.iter_mut().enumerate() {
        let dq = if k == 0 { DC_DQ } else { AC_DQ } as f64;
        *token = ((coeff[k] / dq).round() as i32).clamp(-MAX_TOKEN, MAX_TOKEN);
    }
    tokens
}

/// Dequantised coefficient value of token `k`.
fn dequant(k: usize, token: i32) -> f64 {
    token as f64 * if k == 0 { DC_DQ } else { AC_DQ } as f64
}

/// Reconstruct a coded 16x16 transform block into the prediction buffer.
fn reconstruct_16(
    dct: &Dct16,
    tokens: &[i32; 256],
    pred: u8,
    gx: usize,
    gy: usize,
    recon: &mut Recon,
) {
    let coeff: Vec<f64> = tokens
        .iter()
        .enumerate()
        .map(|(k, &t)| dequant(k, t))
        .collect();
    let rec = dct.inverse(&coeff);
    let mut block = [0u8; 256];
    for (dst, &r) in block.iter_mut().zip(rec.iter()) {
        *dst = (pred as f64 + r).round().clamp(0.0, 255.0) as u8;
    }
    recon.store(gx * 16, gy * 16, 16, 16, &block);
}

/// Reconstruct a coded 4x4 transform block into the prediction buffer.
fn reconstruct_4(
    dct: &Dct4,
    tokens: &[i32; 16],
    pred: u8,
    bx4: usize,
    by4: usize,
    recon: &mut Recon,
) {
    let coeff: Vec<f64> = tokens
        .iter()
        .enumerate()
        .map(|(k, &t)| dequant(k, t))
        .collect();
    let rec = dct.inverse(&coeff);
    let mut block = [0u8; 16];
    for (dst, &r) in block.iter_mut().zip(rec.iter()) {
        *dst = (pred as f64 + r).round().clamp(0.0, 255.0) as u8;
    }
    recon.store(bx4 * 4, by4 * 4, 4, 4, &block);
}

/// M2 for frames of 16x16 or smaller: one 16x16 block at `BL_16X16` with 4x4
/// luma transforms.
fn encode_small_tile(luma: &[u8], width: u32, height: u32) -> Vec<u8> {
    let mut enc = SymbolEncoder::new();
    // decode_sb recurses without a symbol until BL_16X16, where both splits
    // are possible; context 0 (no neighbour partition information).
    enc.symbol(PARTITION_NONE, &PARTITION_16X16_CTX0);
    // Block skip = 0: the block carries coefficient syntax.
    enc.symbol(0, &BLOCK_SKIP_CTX0);
    enc.symbol(DC_PRED, &KF_Y_MODE_CTX_00);
    // CFL is allowed for 16x16 blocks, so the full uv mode CDF is used.
    enc.symbol(DC_PRED, &UV_MODE_CFL_DC);
    // TX_4X4: two splits from the 16x16 maximum, context 0.
    enc.symbol(2, &TXSZ_16X16_CTX0);

    let w = width as usize;
    let h = height as usize;
    // The block grid extent in 4px units (dav1d: bw = ((w + 7) >> 3) << 1);
    // a 16x16 frame spans four 4px units in each direction.
    let w4 = (((w + 7) >> 3) << 1).min(4);
    let h4 = (((h + 7) >> 3) << 1).min(4);
    let mut above = [0x40u8; 4];
    let mut left = [0x40u8; 4];
    let dct = Dct4::new_4();
    let layout = layout_4x4();
    let mut recon = Recon::new(w4, h4);
    for by4 in 0..h4 {
        for bx4 in 0..w4 {
            let pred = recon.dc_pred(bx4 * 4, by4 * 4, 4, 4);
            let tokens = block_tokens_4(&dct, luma, w, h, bx4, by4, pred);
            let mut neighbors = Neighbors {
                above: &mut above,
                left: &mut left,
                bx4,
                by4,
                w4,
                h4,
            };
            coef::encode_block(&mut enc, &tokens, &layout, &mut neighbors);
            reconstruct_4(&dct, &tokens, pred, bx4, by4, &mut recon);
        }
    }

    // Chroma: one 8x8 transform block per plane, all skip. The skip context is
    // 7 (no chroma neighbours).
    enc.symbol(1, &COEF_SKIP_8X8[7]);
    enc.symbol(1, &COEF_SKIP_8X8[7]);
    enc.finish()
}

/// M2: `PARTITION_NONE` with a coded 16x16-transform residual.
fn encode_residual_tile(luma: &[u8], width: u32, height: u32) -> Vec<u8> {
    let mut enc = SymbolEncoder::new();
    enc.symbol(PARTITION_NONE, &PARTITION_64X64_CTX0);
    // Block skip = 0: the block carries coefficient syntax.
    enc.symbol(0, &BLOCK_SKIP_CTX0);
    enc.symbol(DC_PRED, &KF_Y_MODE_CTX_00);
    enc.symbol(DC_PRED, &UV_MODE_CFL_DISALLOWED_DC);
    // Transform size for the 64x64 block: depth 2 of the three-symbol CDF,
    // i.e. TX_16X16. The context is 0: both neighbours start at -1 (dav1d
    // resets tx_intra to -1), which is below the maximum, so neither counts.
    enc.symbol(2, &TXSZ_64X64_CTX0);

    // Coefficient contexts start at 0x40 ("no coefficients"), one entry per
    // 4px column/row of the superblock.
    let mut above = [0x40u8; 16];
    let mut left = [0x40u8; 16];
    let dct = Dct16::new_16();
    let layout = layout_16x16();
    let w = width as usize;
    let h = height as usize;
    // The block grid extent in 4px units, rounded up to an even number like
    // dav1d's frame data (bw = ((w + 7) >> 3) << 1).
    let w4 = (((w + 7) >> 3) << 1).min(16);
    let h4 = (((h + 7) >> 3) << 1).min(16);
    // The decoder codes only transform blocks whose origin is inside it.
    let cols = w4.div_ceil(4);
    let rows = h4.div_ceil(4);
    let mut recon = Recon::new(w4, h4);
    for gy in 0..rows {
        for gx in 0..cols {
            let pred = recon.dc_pred(gx * 16, gy * 16, 16, 16);
            let tokens = block_tokens(&dct, luma, w, h, gx, gy, pred);
            let mut neighbors = Neighbors {
                above: &mut above,
                left: &mut left,
                bx4: gx * 4,
                by4: gy * 4,
                w4,
                h4,
            };
            coef::encode_block(&mut enc, &tokens, &layout, &mut neighbors);
            reconstruct_16(&dct, &tokens, pred, gx, gy, &mut recon);
        }
    }

    // Chroma transform blocks carry no residual in M2: code "all skip" for
    // U and V. Both are 32x32 in a 64x64 block; with no chroma neighbours the
    // skip context is 7.
    enc.symbol(1, &COEF_SKIP_32X32_CTX7);
    enc.symbol(1, &COEF_SKIP_32X32_CTX7);
    enc.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cdf::{
        KF_Y_MODE_CTX_00, PARTITION_64X64_CTX0, SKIP_CTX0, UV_MODE_CFL_DISALLOWED_DC,
    };
    use crate::symbol::{SymbolEncoder, update_cdf};

    /// Minimal dav1d-style decoder, duplicated from `symbol`'s tests so this
    /// module can check the tile symbol sequence independently.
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

    #[test]
    fn tile_decodes_to_the_intended_symbols() {
        let tile = encode_flat_tile();
        let mut dec = Dec::new(&tile);
        assert_eq!(dec.symbol(&PARTITION_64X64_CTX0), PARTITION_NONE);
        assert_eq!(dec.symbol(&SKIP_CTX0), 1);
        assert_eq!(dec.symbol(&KF_Y_MODE_CTX_00), DC_PRED);
        assert_eq!(dec.symbol(&UV_MODE_CFL_DISALLOWED_DC), DC_PRED);
    }

    /// The exact tile bytes are a regression pin: the stream was verified to
    /// decode with dav1d 1.5, libaom and FFmpeg.
    #[test]
    fn tile_bytes_are_pinned() {
        assert_eq!(encode_flat_tile(), vec![0x98, 0x80]);
    }

    /// Anchor the stored-CDF convention against a real libaom keyframe: the
    /// first four symbols of the tile of an aom-encoded 64x64 grey lossless
    /// frame are PARTITION_NONE, skip = 0, SMOOTH_PRED, VERT_PRED.
    #[test]
    fn decodes_libaom_reference_tile_prefix() {
        let tile = [0x7d, 0xf7, 0xff, 0xff];
        let mut dec = Dec::new(&tile);
        assert_eq!(dec.symbol(&PARTITION_64X64_CTX0), PARTITION_NONE);
        assert_eq!(dec.symbol(&SKIP_CTX0), 0);
        assert_eq!(dec.symbol(&KF_Y_MODE_CTX_00), 9); // SMOOTH_PRED
        assert_eq!(dec.symbol(&UV_MODE_CFL_DISALLOWED_DC), 1); // VERT_PRED
    }

    #[test]
    fn dimensions() {
        assert!(dimensions_supported(64, 64));
        assert!(dimensions_supported(33, 64));
        assert!(dimensions_supported(64, 33));
        assert!(!dimensions_supported(32, 64));
        assert!(!dimensions_supported(64, 32));
        assert!(!dimensions_supported(0, 64));
        assert!(!dimensions_supported(65, 64));
        // The 4x4 class: the frame fits the single 16x16 block.
        assert!(dimensions_supported(16, 16));
        assert!(dimensions_supported(9, 16));
        assert!(dimensions_supported(16, 9));
        assert!(dimensions_supported(12, 10));
        assert!(!dimensions_supported(8, 16));
        assert!(!dimensions_supported(16, 8));
        assert!(!dimensions_supported(17, 16));
        assert!(!dimensions_supported(16, 17));
        assert!(!dimensions_supported(17, 32));
    }

    /// Adaptation keeps the encoder/decoder CDF states in sync even though
    /// M1 disables it: a short adaptive sequence must round trip.
    #[test]
    fn adaptive_symbols_stay_in_sync() {
        let mut cdf = PARTITION_64X64_CTX0;
        let symbols = [0usize, 3, 1, 2, 0, 0, 4];
        let mut enc = SymbolEncoder::new();
        for &s in &symbols {
            enc.symbol_with_update(s, &mut cdf);
        }
        let bytes = enc.finish();

        let mut cdf = PARTITION_64X64_CTX0;
        let mut dec = Dec::new(&bytes);
        for &s in &symbols {
            assert_eq!(dec.symbol(&cdf), s);
            update_cdf(&mut cdf, s);
        }
    }

    /// A non-uniform frame takes the residual path, and a flat one stays on
    /// the pinned M1 bytes.
    #[test]
    fn flat_frames_keep_the_m1_stream() {
        let flat = vec![128u8; 64 * 64];
        assert_eq!(encode_keyframe_tile(&flat, 64, 64), vec![0x98, 0x80]);
        let mut ramp = flat.clone();
        for (i, p) in ramp.iter_mut().enumerate() {
            *p = (i % 64) as u8;
        }
        assert_ne!(encode_keyframe_tile(&ramp, 64, 64), vec![0x98, 0x80]);
    }

    /// The in-crate reference decoder (a port of rav1d's `decode_coefs`)
    /// reads back exactly the coefficients the encoder wrote, block by block.
    #[test]
    fn reference_decoder_reads_back_the_encoder() {
        use crate::coef_ref::{Msac, decode_luma16};

        let (w, h) = (64usize, 64usize);
        let mut luma = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                luma[y * w + x] = ((x * 4 + y * 2) as i32).min(255) as u8;
            }
        }
        let tile = encode_keyframe_tile(&luma, w as u32, h as u32);
        let mut d = Msac::new(&tile);
        assert_eq!(d.symbol(&PARTITION_64X64_CTX0), PARTITION_NONE);
        assert_eq!(d.symbol(&BLOCK_SKIP_CTX0), 0);
        assert_eq!(d.symbol(&KF_Y_MODE_CTX_00), DC_PRED);
        assert_eq!(d.symbol(&UV_MODE_CFL_DISALLOWED_DC), DC_PRED);
        assert_eq!(d.symbol(&TXSZ_64X64_CTX0), 2);

        let mut above = [0x40u8; 16];
        let mut left = [0x40u8; 16];
        let dct = Dct16::new_16();
        let mut decoded = Vec::new();
        for gy in 0..4 {
            for gx in 0..4 {
                decoded.push(decode_luma16(&mut d, &mut above, &mut left, gx * 4, gy * 4));
            }
        }
        assert_eq!(d.symbol(&COEF_SKIP_32X32_CTX7), 1);
        assert_eq!(d.symbol(&COEF_SKIP_32X32_CTX7), 1);

        let mut recon = Recon::new(16, 16);
        for (index, ((tokens, _cf), (gx, gy))) in decoded
            .into_iter()
            .zip((0..4).flat_map(|gy| (0..4).map(move |gx| (gx, gy))))
            .enumerate()
        {
            let pred = recon.dc_pred(gx * 16, gy * 16, 16, 16);
            let expected = block_tokens(&dct, &luma, w, h, gx, gy, pred);
            for i in (1..256).chain([0]) {
                assert_eq!(
                    tokens[i], expected[i],
                    "block {index} ({gx},{gy}) coefficient {i}"
                );
            }
            reconstruct_16(&dct, &tokens, pred, gx, gy, &mut recon);
        }
    }
}
