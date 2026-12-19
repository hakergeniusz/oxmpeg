// Test-only reference decoder for the M2 coefficient syntax.
//
// This is a direct port of the relevant parts of rav1d's `decode_coefs`
// (`recon.rs`, BSD-2-Clause, VideoLAN and Two Orioles) and its entropy
// decoder (`msac.rs`), specialized to a 16x16 luma transform block of a 64x64
// intra block with 2D transform class, DCT_DCT and static CDFs. It exists so
// the encoder's symbol stream can be decoded symbol by symbol inside the
// crate's own tests, without depending on the rav1d adapter, and compared
// against the coefficients the encoder intended.
//
// LGPL-2.1-or-later, same as FFmpeg.

use crate::cdf_coef::{
    BASE_TOK_CTX2_LUMA, BR_TOK_CTX2_LUMA, DC_SIGN_LUMA, EOB_BASE_TOK_CTX2_LUMA,
    EOB_BIN_256_LUMA_2D, EOB_HI_BIT_CTX2_LUMA, LO_CTX_OFFSETS_2D, SKIP_CTX,
};
use crate::coef::SCAN_16X16 as SCAN;

/// dav1d-style range decoder (port of rav1d `MsacContext`).
pub(crate) struct Msac {
    data: Vec<u8>,
    pos: usize,
    dif: u64,
    rng: u32,
    cnt: i32,
}

impl Msac {
    pub(crate) fn new(data: &[u8]) -> Self {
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

    /// Decode one symbol from a stored CDF (`cdf.len() - 1` is the largest
    /// symbol index, the last entry is the adaptation count).
    pub(crate) fn symbol(&mut self, cdf: &[u16]) -> usize {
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

    fn bool_equi(&mut self) -> bool {
        self.symbol(&[16384, 0]) != 0
    }

    fn bools(&mut self, n: u32) -> u32 {
        let mut v = 0;
        for _ in 0..n {
            v = (v << 1) | self.bool_equi() as u32;
        }
        v
    }

    fn golomb(&mut self) -> u32 {
        let mut len = 0;
        let mut val = 1;
        while !self.bool_equi() && len < 32 {
            len += 1;
        }
        for _ in 0..len {
            val = (val << 1) + self.bool_equi() as u32;
        }
        val - 1
    }

    fn hi_tok(&mut self, cdf: &[u16]) -> u32 {
        let mut tok_br = self.symbol(cdf) as u32;
        let mut tok = 3 + tok_br;
        if tok_br == 3 {
            tok_br = self.symbol(cdf) as u32;
            tok = 6 + tok_br;
            if tok_br == 3 {
                tok_br = self.symbol(cdf) as u32;
                tok = 9 + tok_br;
                if tok_br == 3 {
                    tok = 12 + self.symbol(cdf) as u32;
                }
            }
        }
        tok
    }
}

fn merge(dir: &[u8]) -> usize {
    let merged = dir.iter().fold(0u8, |a, &b| a | b);
    usize::from(merged & 0x3f).min(4)
}

fn skip_ctx(above: &[u8], left: &[u8], bx4: usize, by4: usize) -> usize {
    SKIP_CTX[merge(&above[bx4..bx4 + 4])][merge(&left[by4..by4 + 4])] as usize
}

fn dc_sign_ctx(above: &[u8], left: &[u8], bx4: usize, by4: usize) -> usize {
    let mut sum = 0i32;
    for i in 0..4 {
        sum += (above[bx4 + i] >> 6) as i32;
        sum += (left[by4 + i] >> 6) as i32;
    }
    let s = sum - 8;
    (s != 0) as usize + (s > 0) as usize
}

fn lo_ctx(levels: &[u8], x: usize, y: usize) -> (usize, u32) {
    let level = |y: usize, x: usize| levels[y * 16 + x] as u32;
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

/// Decode one 16x16 luma transform block. Returns the signed coefficients in
/// raster order and the level context stored for neighbouring blocks.
pub(crate) fn decode_luma16(
    d: &mut Msac,
    above: &mut [u8],
    left: &mut [u8],
    bx4: usize,
    by4: usize,
) -> ([i32; 256], u8) {
    let mut tokens = [0i32; 256];
    let sctx = skip_ctx(above, left, bx4, by4);
    let all_skip = d.symbol(&crate::cdf_coef::COEF_SKIP_16X16[sctx]) != 0;
    if all_skip {
        for i in 0..4 {
            above[bx4 + i] = 0x40;
            left[by4 + i] = 0x40;
        }
        return (tokens, 0x40);
    }
    // Transform type: DCT_DCT is symbol 1 of the intra-2 set.
    let _txtp = d.symbol(&crate::cdf_coef::TXTP_INTRA2_16X16_DC);

    let eob_bin = d.symbol(&EOB_BIN_256_LUMA_2D);
    let eob = if eob_bin > 1 {
        let hi = d.symbol(&EOB_HI_BIT_CTX2_LUMA[eob_bin]);
        ((hi | 2) << (eob_bin - 2)) | d.bools(eob_bin as u32 - 2) as usize
    } else {
        eob_bin
    };

    let mut levels = [0u8; 16 * 18];
    let mut dc;
    if eob == 0 {
        // DC-only: context 0 of the eob base token and hi token CDFs.
        let tok_br = d.symbol(&EOB_BASE_TOK_CTX2_LUMA[0]) as u32;
        dc = if tok_br == 2 {
            d.hi_tok(&BR_TOK_CTX2_LUMA[0])
        } else {
            1 + tok_br
        };
    } else {
        let ctx = 1 + usize::from(eob > 32) + usize::from(eob > 64);
        let mut tok = d.symbol(&EOB_BASE_TOK_CTX2_LUMA[ctx]) as u32 + 1;
        let rc = SCAN[eob] as usize;
        let (x, y) = (rc >> 4, rc & 15);
        if tok == 3 {
            let hi_ctx = if (x | y) > 1 { 14 } else { 7 };
            tok = d.hi_tok(&BR_TOK_CTX2_LUMA[hi_ctx]);
            levels[rc] = (tok + 0xc0) as u8;
        } else {
            levels[rc] = (tok * 0x41) as u8;
        }
        tokens[rc] = tok as i32;

        for i in (1..eob).rev() {
            let rc = SCAN[i] as usize;
            let (x, y) = (rc >> 4, rc & 15);
            let (ctx, hi_mag) = lo_ctx(&levels[rc..], x, y);
            let t = d.symbol(&BASE_TOK_CTX2_LUMA[ctx]) as u32;
            if t == 3 {
                let mag = hi_mag & 63;
                let xy = y | x;
                let hi_ctx = (if xy > 1 { 14 } else { 7 })
                    + if mag > 12 {
                        6
                    } else {
                        ((mag + 1) >> 1) as usize
                    };
                tok = d.hi_tok(&BR_TOK_CTX2_LUMA[hi_ctx]);
                levels[rc] = (tok + 0xc0) as u8;
            } else {
                tok = t;
                levels[rc] = (t as u8) * 0x41;
            }
            tokens[rc] = tok as i32;
        }

        let dc_tok = d.symbol(&BASE_TOK_CTX2_LUMA[0]) as u32;
        dc = dc_tok;
        if dc_tok == 3 {
            let mag = levels[1] as u32 + levels[16] as u32 + levels[17] as u32;
            let mag = mag & 63;
            let hi_ctx = if mag > 12 {
                6
            } else {
                ((mag + 1) >> 1) as usize
            };
            dc = d.hi_tok(&BR_TOK_CTX2_LUMA[hi_ctx]);
        }
    }
    tokens[0] = dc as i32;

    // Signs and Exp-Golomb residuals, in the decoder's order.
    let dc_sign_level = if dc > 0 {
        let sign = d.symbol(&DC_SIGN_LUMA[dc_sign_ctx(above, left, bx4, by4)]) as u32;
        if dc == 15 {
            dc = d.golomb() + 15;
        }
        tokens[0] = if sign != 0 { -(dc as i32) } else { dc as i32 };
        if sign != 0 { 0x00 } else { 0x80 }
    } else {
        0x40
    };
    let mut cul = dc;
    for i in 1..=eob {
        let rc = SCAN[i] as usize;
        if tokens[rc] != 0 {
            let sign = d.bool_equi();
            if tokens[rc] as u32 == 15 {
                tokens[rc] = (d.golomb() + 15) as i32;
            }
            if sign {
                tokens[rc] = -tokens[rc];
            }
            cul += tokens[rc].unsigned_abs();
        }
    }
    let cf_ctx = (cul.min(63) as u8) | dc_sign_level;
    for i in 0..4 {
        above[bx4 + i] = cf_ctx;
        left[by4 + i] = cf_ctx;
    }
    (tokens, cf_ctx)
}
