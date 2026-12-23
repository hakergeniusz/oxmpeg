//! Bit-exact port of FFmpeg's `simple_idct` inverse transform.
//!
//! FFmpeg reconstructs MPEG-4 Part 2 texture blocks with
//! `ff_simple_idct_put_int16_8bit` (and its 10/12-bit siblings) from
//! `libavcodec/simple_idct_template.c`. Annex A of ISO/IEC 14496-2
//! bounds the inverse transform by accuracy only, so a mathematically
//! exact transform ([`crate::idct`]) and FFmpeg's fixed-point one are
//! both conformant yet differ by a level on some samples. Oxmpeg's
//! verification target is bit-for-bit parity with FFmpeg, so this
//! module reproduces FFmpeg's integer arithmetic exactly: same
//! constants, same row/column shifts, same rounding constants, and the
//! same 32-bit unsigned wraparound (C's `SUINT` arithmetic, mirrored
//! with `wrapping_*`).
//!
//! Shape of the computation (8-bit constants shown):
//!
//! * Row pass `idctRowCondDC`: each of the eight rows of `F[v][u]` is
//!   transformed with 14-bit constants `W1..W7 = round(cos(k*pi/16) *
//!   sqrt(2) * (1<<14))`, a `1 << (ROW_SHIFT - 1)` rounding term and
//!   `ROW_SHIFT = 11`. The result is truncated back into the 16-bit
//!   block (wrapping), losing the fractional part.
//! * Column pass `idctSparseColPut`: the eight columns of that 16-bit
//!   intermediate are transformed again, with the rounding term folded
//!   into the DC multiplier as `(1 << (COL_SHIFT - 1)) / W4` (integer
//!   division, so 32 for `W4 = 16383`), and `COL_SHIFT = 20`.
//!
//! Only `put` (intra reconstruction) is needed: the decoder's
//! reconstruction adds prediction after the transform, matching
//! FFmpeg's `idct_add`, whose shifted value is computed identically by
//! `IDCT_COLS` before the clip.
//!
//! ## Provenance
//!
//! Ported from FFmpeg `libavcodec/simple_idct_template.c` (LGPL-2.1-or-
//! later), Copyright (c) 2001 Michael Niedermayer. Like the rest of
//! oxmpeg this adaptation is distributed under LGPL-2.1-or-later.

#![allow(clippy::needless_range_loop)]

const N: usize = 8;

/// Per-bit-depth constants of FFmpeg's `simple_idct`.
struct Params {
    w1: u32,
    w2: u32,
    w3: u32,
    w4: u32,
    w5: u32,
    w6: u32,
    w7: u32,
    row_shift: u32,
    col_shift: u32,
    dc_shift: i32,
}

const fn params(bits_per_pixel: u32) -> Option<Params> {
    match bits_per_pixel {
        // simple_idct_template.c, BIT_DEPTH == 8.
        8 => Some(Params {
            w1: 22725,
            w2: 21407,
            w3: 19266,
            w4: 16383,
            w5: 12873,
            w6: 8867,
            w7: 4520,
            row_shift: 11,
            col_shift: 20,
            dc_shift: 3,
        }),
        // BIT_DEPTH == 10, IN_IDCT_DEPTH == 16.
        10 => Some(Params {
            w1: 22725,
            w2: 21407,
            w3: 19265,
            w4: 16384,
            w5: 12873,
            w6: 8867,
            w7: 4520,
            row_shift: 12,
            col_shift: 19,
            dc_shift: 2,
        }),
        // BIT_DEPTH == 12.
        12 => Some(Params {
            w1: 45451,
            w2: 42813,
            w3: 38531,
            w4: 32767,
            w5: 25746,
            w6: 17734,
            w7: 9041,
            row_shift: 16,
            col_shift: 17,
            dc_shift: -1,
        }),
        _ => None,
    }
}

/// Whether FFmpeg's `simple_idct` has a variant for this bit depth.
pub fn is_supported(bits_per_pixel: u32) -> bool {
    params(bits_per_pixel).is_some()
}

/// FFmpeg's `idctRowCondDC` for one row, with `extra_shift == 0`.
///
/// The row is transformed in place and truncated back into `i16`, as
/// the C code stores into the 16-bit `idctin` block.
fn idct_row_cond_dc(row: &mut [i16; N], p: &Params) {
    // DC-only shortcut: (((AV_RN64A(row) & ~ROW0_MASK) | AV_RN64A(row+4)) == 0)
    // on a fast-64-bit build, i.e. every AC coefficient is zero.
    if row[1..].iter().all(|&v| v == 0) {
        let temp: u32 = if p.dc_shift >= 0 {
            ((row[0] as i32).wrapping_mul(1 << p.dc_shift) & 0xffff) as u32
        } else {
            (((row[0] as i32) + (1 << (-p.dc_shift - 1))) >> (-p.dc_shift)) as u32 & 0xffff
        };
        let t = temp as u16 as i16;
        *row = [t; N];
        return;
    }

    let (w1, w2, w3, w4, w5, w6, w7) = (p.w1, p.w2, p.w3, p.w4, p.w5, p.w6, p.w7);
    let su = |v: i16| v as i32 as u32;

    let mut a0 = w4
        .wrapping_mul(su(row[0]))
        .wrapping_add(1 << (p.row_shift - 1));
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;

    a0 = a0.wrapping_add(w2.wrapping_mul(su(row[2])));
    a1 = a1.wrapping_add(w6.wrapping_mul(su(row[2])));
    a2 = a2.wrapping_sub(w6.wrapping_mul(su(row[2])));
    a3 = a3.wrapping_sub(w2.wrapping_mul(su(row[2])));

    let mut b0 = w1.wrapping_mul(su(row[1]));
    let mut b1 = w3.wrapping_mul(su(row[1]));
    let mut b2 = w5.wrapping_mul(su(row[1]));
    let mut b3 = w7.wrapping_mul(su(row[1]));

    b0 = b0.wrapping_add(w3.wrapping_mul(su(row[3])));
    b1 = b1.wrapping_add(((w7 as i32).wrapping_neg() as u32).wrapping_mul(su(row[3])));
    b2 = b2.wrapping_add(((w1 as i32).wrapping_neg() as u32).wrapping_mul(su(row[3])));
    b3 = b3.wrapping_add(((w5 as i32).wrapping_neg() as u32).wrapping_mul(su(row[3])));

    // if (AV_RN64A(row + 4)) { ... }
    if row[4..].iter().any(|&v| v != 0) {
        a0 = a0.wrapping_add(w4.wrapping_mul(su(row[4])));
        a1 = a1.wrapping_sub(w4.wrapping_mul(su(row[4])));
        a2 = a2.wrapping_sub(w4.wrapping_mul(su(row[4])));
        a3 = a3.wrapping_add(w4.wrapping_mul(su(row[4])));
        a0 = a0.wrapping_add(w6.wrapping_mul(su(row[6])));
        a1 = a1.wrapping_sub(w2.wrapping_mul(su(row[6])));
        a2 = a2.wrapping_add(w2.wrapping_mul(su(row[6])));
        a3 = a3.wrapping_sub(w6.wrapping_mul(su(row[6])));

        b0 = b0.wrapping_add(w5.wrapping_mul(su(row[5])));
        b0 = b0.wrapping_add(w7.wrapping_mul(su(row[7])));

        b1 = b1.wrapping_add(((w1 as i32).wrapping_neg() as u32).wrapping_mul(su(row[5])));
        b1 = b1.wrapping_add(((w5 as i32).wrapping_neg() as u32).wrapping_mul(su(row[7])));

        b2 = b2.wrapping_add(w7.wrapping_mul(su(row[5])));
        b2 = b2.wrapping_add(w3.wrapping_mul(su(row[7])));

        b3 = b3.wrapping_add(w3.wrapping_mul(su(row[5])));
        b3 = b3.wrapping_add(((w1 as i32).wrapping_neg() as u32).wrapping_mul(su(row[7])));
    }

    let shift = p.row_shift;
    row[0] = ((a0.wrapping_add(b0) as i32) >> shift) as i16;
    row[7] = ((a0.wrapping_sub(b0) as i32) >> shift) as i16;
    row[1] = ((a1.wrapping_add(b1) as i32) >> shift) as i16;
    row[6] = ((a1.wrapping_sub(b1) as i32) >> shift) as i16;
    row[2] = ((a2.wrapping_add(b2) as i32) >> shift) as i16;
    row[5] = ((a2.wrapping_sub(b2) as i32) >> shift) as i16;
    row[3] = ((a3.wrapping_add(b3) as i32) >> shift) as i16;
    row[4] = ((a3.wrapping_sub(b3) as i32) >> shift) as i16;
}

/// FFmpeg's `IDCT_COLS` + `idctSparseColPut` for one column.
///
/// Returns the shifted column values before the pixel clip, which is
/// what a caller that clips after adding prediction needs.
fn idct_sparse_col(col: &[i16; N], p: &Params) -> [i32; N] {
    let (w1, w2, w3, w4, w5, w6, w7) = (p.w1, p.w2, p.w3, p.w4, p.w5, p.w6, p.w7);
    let su = |v: i16| v as i32 as u32;

    // a0 = W4 * (col[0] + ((1 << (COL_SHIFT - 1)) / W4));
    let round = (1u32 << (p.col_shift - 1)) / w4;
    let mut a0 = w4.wrapping_mul((col[0] as i32).wrapping_add(round as i32) as u32);
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;

    a0 = a0.wrapping_add(w2.wrapping_mul(su(col[2])));
    a1 = a1.wrapping_add(w6.wrapping_mul(su(col[2])));
    a2 = a2.wrapping_sub(w6.wrapping_mul(su(col[2])));
    a3 = a3.wrapping_sub(w2.wrapping_mul(su(col[2])));

    let mut b0 = w1.wrapping_mul(su(col[1]));
    let mut b1 = w3.wrapping_mul(su(col[1]));
    let mut b2 = w5.wrapping_mul(su(col[1]));
    let mut b3 = w7.wrapping_mul(su(col[1]));

    b0 = b0.wrapping_add(w3.wrapping_mul(su(col[3])));
    b1 = b1.wrapping_add(((w7 as i32).wrapping_neg() as u32).wrapping_mul(su(col[3])));
    b2 = b2.wrapping_add(((w1 as i32).wrapping_neg() as u32).wrapping_mul(su(col[3])));
    b3 = b3.wrapping_add(((w5 as i32).wrapping_neg() as u32).wrapping_mul(su(col[3])));

    if col[4] != 0 {
        a0 = a0.wrapping_add(w4.wrapping_mul(su(col[4])));
        a1 = a1.wrapping_sub(w4.wrapping_mul(su(col[4])));
        a2 = a2.wrapping_sub(w4.wrapping_mul(su(col[4])));
        a3 = a3.wrapping_add(w4.wrapping_mul(su(col[4])));
    }
    if col[5] != 0 {
        b0 = b0.wrapping_add(w5.wrapping_mul(su(col[5])));
        b1 = b1.wrapping_add(((w1 as i32).wrapping_neg() as u32).wrapping_mul(su(col[5])));
        b2 = b2.wrapping_add(w7.wrapping_mul(su(col[5])));
        b3 = b3.wrapping_add(w3.wrapping_mul(su(col[5])));
    }
    if col[6] != 0 {
        a0 = a0.wrapping_add(w6.wrapping_mul(su(col[6])));
        a1 = a1.wrapping_sub(w2.wrapping_mul(su(col[6])));
        a2 = a2.wrapping_add(w2.wrapping_mul(su(col[6])));
        a3 = a3.wrapping_sub(w6.wrapping_mul(su(col[6])));
    }
    if col[7] != 0 {
        b0 = b0.wrapping_add(w7.wrapping_mul(su(col[7])));
        b1 = b1.wrapping_add(((w5 as i32).wrapping_neg() as u32).wrapping_mul(su(col[7])));
        b2 = b2.wrapping_add(w3.wrapping_mul(su(col[7])));
        b3 = b3.wrapping_add(((w1 as i32).wrapping_neg() as u32).wrapping_mul(su(col[7])));
    }

    let shift = p.col_shift;
    [
        (a0.wrapping_add(b0) as i32) >> shift,
        (a1.wrapping_add(b1) as i32) >> shift,
        (a2.wrapping_add(b2) as i32) >> shift,
        (a3.wrapping_add(b3) as i32) >> shift,
        (a3.wrapping_sub(b3) as i32) >> shift,
        (a2.wrapping_sub(b2) as i32) >> shift,
        (a1.wrapping_sub(b1) as i32) >> shift,
        (a0.wrapping_sub(b0) as i32) >> shift,
    ]
}

/// FFmpeg `simple_idct` for one 8x8 block, returning the shifted
/// samples before the final pixel clip.
///
/// `coefficients[v][u]` is the dequantised block (FFmpeg's `int16_t
/// block`); the result is `f[y][x]` as computed by `idctSparseColPut`
/// before `av_clip_pixel`, so callers clip exactly where FFmpeg does
/// (`idct_put` for intra, after prediction for inter).
///
/// Returns `None` for bit depths FFmpeg's `simple_idct` has no variant
/// for (anything but 8, 10 or 12).
pub fn idct_8x8_ffmpeg_simple(
    coefficients: &[[i32; 8]; 8],
    bits_per_pixel: u32,
) -> Option<[[i32; 8]; 8]> {
    let p = params(bits_per_pixel)?;

    // FFmpeg's block is int16_t: the dequantiser stores into it with
    // wrapping conversion.
    let mut block = [[0i16; N]; N];
    for v in 0..N {
        for u in 0..N {
            block[v][u] = coefficients[v][u] as i16;
        }
    }

    for row in block.iter_mut() {
        idct_row_cond_dc(row, &p);
    }

    let mut out = [[0i32; N]; N];
    for x in 0..N {
        let mut col = [0i16; N];
        for v in 0..N {
            col[v] = block[v][x];
        }
        let col_out = idct_sparse_col(&col, &p);
        for y in 0..N {
            out[y][x] = col_out[y];
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Expected values are FFmpeg's own `ff_simple_idct_int16_8bit` /
    /// `_10bit` output, captured from a build of
    /// `libavcodec/simple_idct_template.c` (see the port's module docs).
    fn block_from(vals: &[i32; 64]) -> [[i32; 8]; 8] {
        let mut block = [[0i32; 8]; 8];
        for (i, v) in vals.iter().enumerate() {
            block[i / 8][i % 8] = *v;
        }
        block
    }

    fn flat(out: [[i32; 8]; 8]) -> Vec<i32> {
        out.iter().flatten().copied().collect()
    }

    #[test]
    fn supported_depths() {
        assert!(is_supported(8));
        assert!(is_supported(10));
        assert!(is_supported(12));
        assert!(!is_supported(9));
        assert_eq!(idct_8x8_ffmpeg_simple(&[[0; 8]; 8], 9), None);
    }

    #[test]
    fn dc_only_block_matches_ffmpeg() {
        let mut b = [0i32; 64];
        b[0] = 80;
        let out = flat(idct_8x8_ffmpeg_simple(&block_from(&b), 8).unwrap());
        assert_eq!(out, [10; 64]);
    }

    #[test]
    fn mixed_sparse_block_matches_ffmpeg() {
        let mut b = [0i32; 64];
        b[0] = 242;
        b[2] = -42;
        b[5] = -40;
        b[11] = -12;
        b[14] = 11;
        b[22] = -60;
        b[32] = 15;
        b[46] = -42;
        b[61] = -58;
        let expected: [i32; 64] = [
            11, 55, 20, 39, 52, 18, 35, 27, 23, 19, 40, 35, 30, 35, 20, 26, 11, 40, 34, 18, 48, 38,
            2, 36, 31, 17, 42, 43, 31, 38, 31, 24, 22, 30, 51, 13, 49, 60, -12, 45, 28, 15, 36, 36,
            30, 38, 25, 20, 8, 57, 9, 28, 56, 20, 28, 21, 21, 43, 21, 38, 48, 29, 36, 21,
        ];
        let out = flat(idct_8x8_ffmpeg_simple(&block_from(&b), 8).unwrap());
        assert_eq!(out, expected);
    }

    #[test]
    fn single_high_ac_matches_ffmpeg() {
        let mut b = [0i32; 64];
        b[63] = 2047;
        let expected: [i32; 64] = [
            19, -55, 83, -98, 98, -83, 55, -19, -55, 158, -236, 279, -279, 236, -158, 55, 83, -236,
            354, -417, 417, -354, 236, -83, -98, 279, -417, 492, -492, 417, -279, 98, 98, -279,
            417, -492, 492, -417, 279, -98, -83, 236, -354, 417, -417, 354, -236, 83, 55, -158,
            236, -279, 279, -236, 158, -55, -19, 55, -83, 98, -98, 83, -55, 19,
        ];
        let out = flat(idct_8x8_ffmpeg_simple(&block_from(&b), 8).unwrap());
        assert_eq!(out, expected);
    }

    #[test]
    fn ten_bit_block_matches_ffmpeg() {
        let mut b = [0i32; 64];
        b[0] = 1234;
        b[1] = -321;
        b[9] = 77;
        b[63] = -55;
        let expected: [i32; 64] = [
            117, 124, 131, 150, 159, 178, 184, 192, 116, 116, 138, 139, 170, 171, 192, 193, 107,
            122, 119, 156, 152, 189, 186, 202, 105, 103, 136, 131, 178, 172, 206, 204, 92, 111,
            109, 156, 153, 199, 197, 216, 90, 92, 126, 130, 179, 182, 217, 218, 81, 98, 107, 148,
            161, 201, 210, 227, 81, 90, 114, 137, 172, 194, 219, 228,
        ];
        let out = flat(idct_8x8_ffmpeg_simple(&block_from(&b), 10).unwrap());
        assert_eq!(out, expected);
    }
}
