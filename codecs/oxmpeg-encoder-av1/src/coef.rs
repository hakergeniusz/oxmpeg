// Coefficient token coding for one transform block.
//
// The syntax mirrors the AV1 specification's `decode_coefs` (5.11.39) as
// implemented by dav1d's `decode_coefs` (`recon_tmpl.c`, BSD-2-Clause,
// VideoLAN and Two Orioles), which the workspace AV1 decoder ports:
//
//   * the per-block "all skip" flag (`coef.skip`),
//   * the transform type (luma only; chroma derives it from the chroma mode),
//   * the end-of-block position (`eob_bin`, `eob_hi_bit` and raw bits),
//   * base tokens for the eob coefficient, the AC coefficients in
//     descending scan order and finally DC, each with the context derived
//     from already-coded neighbour levels,
//   * the DC sign and the AC signs.
//
// Coefficients whose magnitude does not fit a base token escape to the
// "hi" token CDF, and magnitudes of 15 or more escape again to Exp-Golomb.
// With `disable_cdf_update = 1` in the frame header every CDF stays at its
// default value, so the tables are static.
//
// The transform geometry and CDF set come from [`TxLayout`], so the same
// code serves the 16x16 luma transform of an intra leaf and the 8x8 chroma
// transforms of both planes.
//
// LGPL-2.1-or-later, same as FFmpeg.

use crate::cdf::{COEF_SKIP_8X8, COEF_SKIP_16X16_CTX, TXTP_INTRA2};
use crate::cdf_coef::{
    BASE_TOK_CTX1_CHROMA, BASE_TOK_CTX2_LUMA, BR_TOK_CTX1_CHROMA, BR_TOK_CTX2_LUMA, DC_SIGN_CHROMA,
    DC_SIGN_LUMA, EOB_BASE_TOK_CTX1_CHROMA, EOB_BASE_TOK_CTX2_LUMA, EOB_BIN_64_CHROMA_2D,
    EOB_BIN_256_LUMA_2D, EOB_HI_BIT_CTX1_CHROMA, EOB_HI_BIT_CTX2_LUMA, LO_CTX_OFFSETS_2D,
};
use crate::symbol::SymbolEncoder;

/// Size of the level-context scratch, enough for the largest transform
/// block (16x16) plus the two rows/columns `get_lo_ctx` reads past it.
const LEVELS: usize = 16 * 18;

/// The default (zigzag) coefficient scan for an `n` x `n` block.
///
/// Entry `i` is the raster index of the `i`-th coefficient in coding order:
/// anti-diagonals of increasing `x + y`, alternating direction. The 4x4 case
/// reproduces dav1d's `scan_4x4` exactly (`0, 4, 1, 2, 5, 8, 12, 9, ...`).
const fn zigzag<const N: usize>(n: usize) -> [u16; N] {
    let mut scan = [0u16; N];
    let mut pos = 0;
    let mut d = 0;
    while d < 2 * n - 1 {
        if d % 2 == 0 {
            let mut row = if d >= n { d - (n - 1) } else { 0 };
            let mut col = if d >= n { n - 1 } else { d };
            loop {
                scan[pos] = (row * n + col) as u16;
                pos += 1;
                if col == 0 || row + 1 >= n {
                    break;
                }
                row += 1;
                col -= 1;
            }
        } else {
            let mut row = if d >= n { n - 1 } else { d };
            let mut col = if d >= n { d - (n - 1) } else { 0 };
            loop {
                scan[pos] = (row * n + col) as u16;
                pos += 1;
                if row == 0 || col + 1 >= n {
                    break;
                }
                row -= 1;
                col += 1;
            }
        }
        d += 1;
    }
    scan
}

/// Zigzag scan of the 16x16 transform block (dav1d's `scan_16x16`).
pub(crate) const SCAN_16X16: [u16; 256] = zigzag(16);
/// Zigzag scan of the 8x8 transform block (dav1d's `scan_8x8`).
pub(crate) const SCAN_8X8: [u16; 64] = zigzag(8);

/// Geometry and default CDFs of one transform block.
pub(crate) struct TxLayout<'a> {
    /// Coefficients in the block (width * height).
    pub n: usize,
    /// Row stride of the level-context scratch (transform width in pixels).
    pub stride: usize,
    /// `rc >> shift` is the first coordinate, `rc & mask` the second.
    pub shift: u32,
    pub mask: usize,
    /// `min(lw, 3) + min(lh, 3)`, the eob size class.
    pub tx2dszctx: usize,
    /// Chroma transform: the transform type is derived, not coded.
    pub chroma: bool,
    /// Coding scan: scan index to raster position.
    pub scan: &'a [u16],
    pub skip: &'a [[u16; 2]],
    pub txtp: &'a [u16],
    pub eob_bin: &'a [u16],
    pub eob_hi_bit: &'a [[u16; 2]],
    pub eob_base_tok: &'a [[u16; 3]],
    pub base_tok: &'a [[u16; 4]],
    pub br_tok: &'a [[u16; 4]],
    pub dc_sign: &'a [[u16; 2]],
}

/// Layout of the 16x16 luma transform of an intra leaf with luma mode
/// `y_mode` (dav1d's `TX_16X16`, `t_dim.ctx = 2`, 2D class).
pub(crate) fn luma16_layout(y_mode: usize) -> TxLayout<'static> {
    TxLayout {
        n: 256,
        stride: 16,
        shift: 4,
        mask: 15,
        tx2dszctx: 4,
        chroma: false,
        scan: &SCAN_16X16,
        skip: &COEF_SKIP_16X16_CTX,
        txtp: &TXTP_INTRA2[2][y_mode][..5],
        eob_bin: &EOB_BIN_256_LUMA_2D,
        eob_hi_bit: &EOB_HI_BIT_CTX2_LUMA,
        eob_base_tok: &EOB_BASE_TOK_CTX2_LUMA,
        base_tok: &BASE_TOK_CTX2_LUMA,
        br_tok: &BR_TOK_CTX2_LUMA,
        dc_sign: &DC_SIGN_LUMA,
    }
}

/// Layout of an 8x8 chroma transform block (4:2:0, dav1d's `TX_8X8` for the
/// chroma plane, `t_dim.ctx = 1`, 2D class, `DCT_DCT`).
pub(crate) fn chroma8_layout() -> TxLayout<'static> {
    TxLayout {
        n: 64,
        stride: 8,
        shift: 3,
        mask: 7,
        tx2dszctx: 2,
        chroma: true,
        scan: &SCAN_8X8,
        skip: &COEF_SKIP_8X8,
        txtp: &[],
        eob_bin: &EOB_BIN_64_CHROMA_2D,
        eob_hi_bit: &EOB_HI_BIT_CTX1_CHROMA,
        eob_base_tok: &EOB_BASE_TOK_CTX1_CHROMA,
        base_tok: &BASE_TOK_CTX1_CHROMA,
        br_tok: &BR_TOK_CTX1_CHROMA,
        dc_sign: &DC_SIGN_CHROMA,
    }
}

/// Neighbour coefficient contexts for one transform block, stored like
/// dav1d's `a->lcoef` / `l->lcoef` / `a->ccoef` (one byte per 4x4 unit,
/// `0x40` when the neighbour has no coefficients).
pub(crate) struct Neighbors<'a> {
    /// Context row above the block, indexed by 4px column.
    pub above: &'a mut [u8],
    /// Context column left of the block, indexed by 4px row.
    pub left: &'a mut [u8],
    /// Block position in 4px units.
    pub bx4: usize,
    pub by4: usize,
    /// Transform extent in 4px units.
    pub w4: usize,
    pub h4: usize,
    /// Chroma context: dav1d's `get_skip_ctx` takes the chroma branch.
    pub chroma: bool,
}

impl Neighbors<'_> {
    /// dav1d's `get_skip_ctx`.
    fn skip_ctx(&self) -> usize {
        if self.chroma {
            // dav1d's chroma branch. The 16x16 luma coding block is no
            // larger than the 8x8 chroma transform once subsampled
            // (`b_dim[2] - ss_hor == t_dim.lw` in 4px units), so
            // `not_one_blk` is clear and the base context is 7. Each
            // neighbour adds one when any of its entries has coefficients.
            let cdir = |dir: &[u8]| dir.iter().any(|&b| b != 0x40) as usize;
            7 + cdir(&self.above[self.bx4..self.bx4 + self.w4])
                + cdir(&self.left[self.by4..self.by4 + self.h4])
        } else {
            // The luma transform block exactly covers its coding block
            // (`b_dim[2] == t_dim.lw` and `b_dim[3] == t_dim.lh`).
            0
        }
    }

    /// dav1d's `get_dc_sign_ctx`: sum the DC signs of the neighbours, centred
    /// on their count.
    fn dc_sign_ctx(&self) -> usize {
        let mut sum = 0i32;
        for i in 0..self.w4 {
            sum += (self.above[self.bx4 + i] >> 6) as i32;
        }
        for i in 0..self.h4 {
            sum += (self.left[self.by4 + i] >> 6) as i32;
        }
        let s = sum - (self.w4 + self.h4) as i32;
        (s != 0) as usize + (s > 0) as usize
    }

    /// Record the block's level context for the blocks that follow.
    fn update(&mut self, cf_ctx: u8) {
        for i in 0..self.w4 {
            self.above[self.bx4 + i] = cf_ctx;
        }
        for i in 0..self.h4 {
            self.left[self.by4 + i] = cf_ctx;
        }
    }
}

/// `get_lo_ctx`: context for a base token from the levels of already coded
/// neighbours, plus the magnitude used by the hi-token context.
fn lo_ctx(levels: &[u8], stride: usize, x: usize, y: usize) -> (usize, u32) {
    let level = |y: usize, x: usize| levels[y * stride + x] as u32;
    let mut mag = level(0, 1) + level(1, 0) + level(1, 1);
    let hi_mag = mag;
    mag += level(0, 2) + level(2, 0);
    let offset = LO_CTX_OFFSETS_2D[y.min(4)][x.min(4)] as usize;
    let ctx = offset
        + if mag > 512 {
            4
        } else {
            ((mag + 64) >> 7) as usize
        };
    (ctx, hi_mag)
}

/// Code one hi-token value (3..=15) with the shared hi-token CDF, as
/// `dav1d_msac_decode_hi_tok` reads it: up to four base-3 digits.
fn hi_tok(enc: &mut SymbolEncoder, cdf: &[u16], tok: u32) {
    debug_assert!((3..=15).contains(&tok));
    let d0 = (tok - 3).min(3);
    enc.symbol(d0 as usize, cdf);
    if d0 == 3 {
        let d1 = (tok - 6).min(3);
        enc.symbol(d1 as usize, cdf);
        if d1 == 3 {
            let d2 = (tok - 9).min(3);
            enc.symbol(d2 as usize, cdf);
            if d2 == 3 {
                enc.symbol((tok - 12) as usize, cdf);
            }
        }
    }
}

/// Exp-Golomb code of `value`, the inverse of dav1d's `read_golomb`.
fn golomb(enc: &mut SymbolEncoder, value: u32) {
    let v = value + 1;
    let len = 31 - v.leading_zeros();
    for _ in 0..len {
        enc.bool_equi(0);
    }
    enc.bool_equi(1);
    for i in (0..len).rev() {
        enc.bool_equi(((v >> i) & 1) as usize);
    }
}

/// Code the coefficients of one transform block.
///
/// `tokens` holds signed quantised levels in raster order. Returns the level
/// context byte (`cf_ctx`) stored for neighbouring blocks.
pub(crate) fn encode_block<const N: usize>(
    enc: &mut SymbolEncoder,
    tokens: &[i32; N],
    layout: &TxLayout<'_>,
    neighbors: &mut Neighbors<'_>,
) -> u8 {
    debug_assert_eq!(N, layout.n);
    let scan = layout.scan;
    // End of block: the highest scan index carrying a non-zero coefficient.
    let mut eob = 0usize;
    for i in (1..N).rev() {
        if tokens[scan[i] as usize] != 0 {
            eob = i;
            break;
        }
    }
    let dc = tokens[0].unsigned_abs();
    if eob == 0 && dc == 0 {
        enc.symbol(1, &layout.skip[neighbors.skip_ctx()]);
        return 0x40;
    }
    enc.symbol(0, &layout.skip[neighbors.skip_ctx()]);
    if !layout.chroma {
        // Transform type: DCT_DCT is index 1 of the five-symbol intra set
        // (index 0 is IDTX). Chroma derives it from the chroma mode.
        enc.symbol(1, layout.txtp);
    }

    let stride = layout.stride;
    let mut levels = [0u8; LEVELS];
    if eob == 0 {
        // DC-only: the eob bin is zero and the DC magnitude is coded against
        // the eob base token CDF.
        enc.symbol(0, layout.eob_bin);
        let tok_br = (dc - 1).min(2);
        enc.symbol(tok_br as usize, &layout.eob_base_tok[0]);
        if tok_br == 2 {
            hi_tok(enc, &layout.br_tok[0], dc.min(15));
        }
    } else {
        let eob_bin = (usize::BITS - eob.leading_zeros()) as usize;
        enc.symbol(eob_bin, layout.eob_bin);
        if eob_bin > 1 {
            enc.symbol((eob >> (eob_bin - 2)) & 1, &layout.eob_hi_bit[eob_bin]);
            for i in (0..eob_bin - 2).rev() {
                enc.bool_equi((eob >> i) & 1);
            }
        }

        // The eob coefficient.
        let rc = scan[eob] as usize;
        let (x, y) = (rc >> layout.shift, rc & layout.mask);
        let t = tokens[rc].unsigned_abs();
        let ctx =
            1 + (eob > 2 << layout.tx2dszctx) as usize + (eob > 4 << layout.tx2dszctx) as usize;
        let eob_tok = (t - 1).min(2);
        enc.symbol(eob_tok as usize, &layout.eob_base_tok[ctx]);
        if eob_tok == 2 {
            let hi_ctx = if (x | y) > 1 { 14 } else { 7 };
            hi_tok(enc, &layout.br_tok[hi_ctx], t.min(15));
            levels[rc] = (t.min(15) + 0xc0) as u8;
        } else {
            levels[rc] = ((eob_tok + 1) * 0x41) as u8;
        }

        // AC coefficients, from just below eob down to 1.
        for i in (1..eob).rev() {
            let rc = scan[i] as usize;
            let (x, y) = (rc >> layout.shift, rc & layout.mask);
            let (ctx, hi_mag) = lo_ctx(&levels[rc..], stride, x, y);
            let t = tokens[rc].unsigned_abs();
            enc.symbol(t.min(3) as usize, &layout.base_tok[ctx]);
            if t >= 3 {
                let mag = hi_mag & 63;
                let xy = y | x;
                let hi_ctx = (if xy > 1 { 14 } else { 7 })
                    + if mag > 12 {
                        6
                    } else {
                        ((mag + 1) >> 1) as usize
                    };
                hi_tok(enc, &layout.br_tok[hi_ctx], t.min(15));
                levels[rc] = (t.min(15) + 0xc0) as u8;
            } else {
                levels[rc] = (t * 0x41) as u8;
            }
        }

        // DC coefficient, context 0 for the 2D transform class.
        let ctx = 0;
        enc.symbol(dc.min(3) as usize, &layout.base_tok[ctx]);
        if dc >= 3 {
            let mag =
                ((levels[1] as u32) + (levels[stride] as u32) + (levels[stride + 1] as u32)) & 63;
            let hi_ctx = if mag > 12 {
                6
            } else {
                ((mag + 1) >> 1) as usize
            };
            hi_tok(enc, &layout.br_tok[hi_ctx], dc.min(15));
        }
    }

    // DC sign, then AC signs in ascending scan order.
    if dc > 0 {
        enc.symbol(
            (tokens[0] < 0) as usize,
            &layout.dc_sign[neighbors.dc_sign_ctx()],
        );
        if dc >= 15 {
            golomb(enc, dc - 15);
        }
    }
    for i in 1..=eob {
        let rc = scan[i] as usize;
        let t = tokens[rc].unsigned_abs();
        if t > 0 {
            enc.bool_equi((tokens[rc] < 0) as usize);
            if t >= 15 {
                golomb(enc, t - 15);
            }
        }
    }

    // Level context for the neighbours: capped magnitude and DC sign.
    let mut cul = dc;
    for i in 1..=eob {
        cul += tokens[scan[i] as usize].unsigned_abs();
    }
    let dc_sign_level = if dc > 0 {
        if tokens[0] < 0 { 0x00 } else { 0x80 }
    } else {
        0x40
    };
    let cf_ctx = (cul.min(63) as u8) | dc_sign_level;
    neighbors.update(cf_ctx);
    cf_ctx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zigzag_matches_dav1d_4x4() {
        let scan = zigzag::<16>(4);
        assert_eq!(
            &scan[..16],
            &[0, 4, 1, 2, 5, 8, 12, 9, 6, 3, 7, 10, 13, 14, 11, 15]
        );
    }

    /// The generated 8x8 scan is dav1d's `scan_8x8` (from its `scan.rs`).
    #[test]
    fn zigzag_matches_dav1d_8x8() {
        assert_eq!(
            SCAN_8X8,
            [
                0, 8, 1, 2, 9, 16, 24, 17, 10, 3, 4, 11, 18, 25, 32, 40, 33, 26, 19, 12, 5, 6, 13,
                20, 27, 34, 41, 48, 56, 49, 42, 35, 28, 21, 14, 7, 15, 22, 29, 36, 43, 50, 57, 58,
                51, 44, 37, 30, 23, 31, 38, 45, 52, 59, 60, 53, 46, 39, 47, 54, 61, 62, 55, 63,
            ]
        );
    }

    #[test]
    fn zigzag_16x16_is_a_permutation() {
        let mut seen = [false; 256];
        for &rc in &SCAN_16X16 {
            assert!(!seen[rc as usize]);
            seen[rc as usize] = true;
        }
        assert!(seen.iter().all(|&s| s));
    }
}
