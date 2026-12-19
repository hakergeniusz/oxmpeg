// Coefficient token coding for one 16x16 transform block.
//
// The syntax mirrors the AV1 specification's `decode_coefs` (5.11.39) as
// implemented by dav1d's `decode_coefs` (`recon_tmpl.c`, BSD-2-Clause,
// VideoLAN and Two Orioles), which the workspace AV1 decoder ports:
//
//   * the per-block "all skip" flag (`coef.skip`),
//   * the transform type (luma only; DC prediction always codes DCT_DCT),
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
// LGPL-2.1-or-later, same as FFmpeg.

use crate::cdf::{COEF_SKIP_16X16_CTX, TXTP_INTRA2};
use crate::cdf_coef::{
    BASE_TOK_CTX2_LUMA, BR_TOK_CTX2_LUMA, DC_SIGN_LUMA, EOB_BASE_TOK_CTX2_LUMA,
    EOB_BIN_256_LUMA_2D, EOB_HI_BIT_CTX2_LUMA, LO_CTX_OFFSETS_2D,
};
use crate::symbol::SymbolEncoder;

/// Number of coefficients in the 16x16 transform block.
const N: usize = 256;

/// The default (zigzag) coefficient scan for an `n` x `n` block.
///
/// Entry `i` is the raster index of the `i`-th coefficient in coding order:
/// anti-diagonals of increasing `x + y`, alternating direction. The 4x4 case
/// reproduces dav1d's `scan_4x4` exactly (`0, 4, 1, 2, 5, 8, 12, 9, ...`).
const fn zigzag(n: usize) -> [u16; N] {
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

/// Zigzag scan of the 16x16 transform block.
pub(crate) const SCAN: [u16; N] = zigzag(16);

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

/// Neighbour coefficient contexts for one transform block, stored like
/// dav1d's `a->lcoef` / `l->lcoef` (one byte per 4x4 unit, `0x40` when the
/// neighbour has no coefficients).
pub(crate) struct Neighbors<'a> {
    /// Context row above the block, indexed by 4px column.
    pub above: &'a mut [u8],
    /// Context column left of the block, indexed by 4px row.
    pub left: &'a mut [u8],
    /// Block position in 4px units.
    pub bx4: usize,
    pub by4: usize,
}

impl Neighbors<'_> {
    /// `get_skip_ctx` for a 16x16 transform block that exactly covers its
    /// 16x16 coding block: dav1d's `b_dim[2] == t_dim.lw` case returns 0.
    fn skip_ctx(&self) -> usize {
        0
    }

    /// `get_dc_sign_ctx` for a 16x16 transform block.
    fn dc_sign_ctx(&self) -> usize {
        let mut sum = 0i32;
        for i in 0..4 {
            sum += (self.above[self.bx4 + i] >> 6) as i32;
            sum += (self.left[self.by4 + i] >> 6) as i32;
        }
        let s = sum - 8;
        (s != 0) as usize + (s > 0) as usize
    }

    /// Record the block's level context for the blocks that follow.
    fn update(&mut self, cf_ctx: u8) {
        for i in 0..4 {
            self.above[self.bx4 + i] = cf_ctx;
            self.left[self.by4 + i] = cf_ctx;
        }
    }
}

/// `get_lo_ctx`: context for a base token from the levels of already coded
/// neighbours, plus the magnitude used by the hi-token context.
fn lo_ctx(levels: &[u8], rc: usize, x: usize, y: usize) -> (usize, u32) {
    let mag3 = levels[rc + 1] as u32 + levels[rc + 16] as u32 + levels[rc + 17] as u32;
    let mag = mag3 + levels[rc + 2] as u32 + levels[rc + 32] as u32;
    let offset = LO_CTX_OFFSETS_2D[y.min(4)][x.min(4)] as usize;
    let ctx = offset
        + if mag > 512 {
            4
        } else {
            ((mag + 64) >> 7) as usize
        };
    (ctx, mag3)
}

/// Code the coefficients of one 16x16 luma transform block.
///
/// `tokens` holds signed quantised levels in raster order. Returns the level
/// context byte (`cf_ctx`) stored for neighbouring blocks.
pub(crate) fn encode_block(
    enc: &mut SymbolEncoder,
    tokens: &[i32; N],
    neighbors: &mut Neighbors<'_>,
    y_mode: usize,
) -> u8 {
    // End of block: the highest scan index carrying a non-zero coefficient.
    let mut eob = 0usize;
    for i in (1..N).rev() {
        if tokens[SCAN[i] as usize] != 0 {
            eob = i;
            break;
        }
    }
    let dc = tokens[0].unsigned_abs();
    if eob == 0 && dc == 0 {
        enc.symbol(1, &COEF_SKIP_16X16_CTX[neighbors.skip_ctx()]);
        return 0x40;
    }
    enc.symbol(0, &COEF_SKIP_16X16_CTX[neighbors.skip_ctx()]);
    // Transform type: DCT_DCT is index 1 of the five-symbol intra set
    // (index 0 is IDTX).
    enc.symbol(1, &TXTP_INTRA2[2][y_mode][..5]);

    let mut levels = [0u8; 16 * 18];
    if eob == 0 {
        // DC-only: the eob bin is zero and the DC magnitude is coded against
        // the eob base token CDF.
        enc.symbol(0, &EOB_BIN_256_LUMA_2D[..=8]);
        let tok_br = (dc - 1).min(2);
        enc.symbol(tok_br as usize, &EOB_BASE_TOK_CTX2_LUMA[0][..=2]);
        if tok_br == 2 {
            hi_tok(enc, &BR_TOK_CTX2_LUMA[0], dc.min(15));
        }
    } else {
        let eob_bin = (usize::BITS - eob.leading_zeros()) as usize;
        enc.symbol(eob_bin, &EOB_BIN_256_LUMA_2D[..=8]);
        if eob_bin > 1 {
            enc.symbol((eob >> (eob_bin - 2)) & 1, &EOB_HI_BIT_CTX2_LUMA[eob_bin]);
            for i in (0..eob_bin - 2).rev() {
                enc.bool_equi((eob >> i) & 1);
            }
        }

        // The eob coefficient.
        let rc = SCAN[eob] as usize;
        let (x, y) = (rc >> 4, rc & 15);
        let t = tokens[rc].unsigned_abs();
        let ctx = 1 + (eob > 32) as usize + (eob > 64) as usize;
        let eob_tok = (t - 1).min(2);
        enc.symbol(eob_tok as usize, &EOB_BASE_TOK_CTX2_LUMA[ctx][..=2]);
        if eob_tok == 2 {
            let hi_ctx = if (x | y) > 1 { 14 } else { 7 };
            hi_tok(enc, &BR_TOK_CTX2_LUMA[hi_ctx], t.min(15));
            levels[rc] = (t.min(15) + 0xc0) as u8;
        } else {
            levels[rc] = ((eob_tok + 1) * 0x41) as u8;
        }

        // AC coefficients, from just below eob down to 1.
        for i in (1..eob).rev() {
            let rc = SCAN[i] as usize;
            let (x, y) = (rc >> 4, rc & 15);
            let (ctx, hi_mag) = lo_ctx(&levels, rc, x, y);
            let t = tokens[rc].unsigned_abs();
            enc.symbol(t.min(3) as usize, &BASE_TOK_CTX2_LUMA[ctx]);
            if t >= 3 {
                let mag = hi_mag & 63;
                let xy = y | x;
                let hi_ctx = (if xy > 1 { 14 } else { 7 })
                    + if mag > 12 {
                        6
                    } else {
                        ((mag + 1) >> 1) as usize
                    };
                hi_tok(enc, &BR_TOK_CTX2_LUMA[hi_ctx], t.min(15));
                levels[rc] = (t.min(15) + 0xc0) as u8;
            } else {
                levels[rc] = (t * 0x41) as u8;
            }
        }

        // DC coefficient, context 0 for the 2D transform class.
        let ctx = 0;
        enc.symbol(dc.min(3) as usize, &BASE_TOK_CTX2_LUMA[ctx]);
        if dc >= 3 {
            let mag = ((levels[1] as u32) + (levels[16] as u32) + (levels[17] as u32)) & 63;
            let hi_ctx = if mag > 12 {
                6
            } else {
                ((mag + 1) >> 1) as usize
            };
            hi_tok(enc, &BR_TOK_CTX2_LUMA[hi_ctx], dc.min(15));
        }
    }

    // DC sign, then AC signs in ascending scan order.
    if dc > 0 {
        enc.symbol(
            (tokens[0] < 0) as usize,
            &DC_SIGN_LUMA[neighbors.dc_sign_ctx()],
        );
        if dc >= 15 {
            golomb(enc, dc - 15);
        }
    }
    for i in 1..=eob {
        let rc = SCAN[i] as usize;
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
        cul += tokens[SCAN[i] as usize].unsigned_abs();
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
        let scan = zigzag(4);
        assert_eq!(
            &scan[..16],
            &[0, 4, 1, 2, 5, 8, 12, 9, 6, 3, 7, 10, 13, 14, 11, 15]
        );
    }

    #[test]
    fn zigzag_16x16_is_a_permutation() {
        let mut seen = [false; N];
        for &rc in &SCAN {
            assert!(!seen[rc as usize]);
            seen[rc as usize] = true;
        }
        assert!(seen.iter().all(|&s| s));
    }
}
