//! Forward 4x4 transforms and quantisation: the transpose of the inverse
//! kernels the decoder applies from `oxmpeg-codec-vp9::idct`.
//!
//! The decoder reconstructs a block from dequantised coefficients `C` as
//!
//! ```text
//! out = (M_row * C^T * M_col^T + 8) >> 4
//! ```
//!
//! where `M` is the integer 1-D inverse butterfly (constants scaled by 2^14)
//! and `M * M^T = 2 I`. The forward transform mirrors it with
//!
//! ```text
//! C = F_col * X^T * F_row^T,   F = 2 M^T
//! ```
//!
//! so `M_row * C^T * M_col^T = 16 X` and the decoder's rounding shift returns
//! `X` exactly when the coefficients are untouched. Each 1-D pass therefore
//! rounds with `(x + (1 << 12)) >> 13` (the butterfly constants are 2^14
//! scaled, and the extra factor 2 is folded into the shift).

use oxmpeg_codec_vp9::types::TxType;

/// Round a 2^14-scaled butterfly sum to the forward transform's scale.
#[inline]
fn round_shift(x: i32) -> i32 {
    (x + (1 << 12)) >> 13
}

/// 64-bit variant for the ADST butterflies (their sums can exceed i32 range
/// before the shift on large coefficients).
#[inline]
fn round_shift64(x: i64) -> i32 {
    ((x + (1 << 12)) >> 13) as i32
}

/// Forward 4-point DCT: `2 * M_dct^T * input`.
///
/// The transpose of `idct4` in the decoder: the same constants, with the
/// butterfly applied to the input pairs first.
#[inline]
fn fdct4(input: &[i32; 4]) -> [i32; 4] {
    let s0 = input[0].wrapping_add(input[3]);
    let s1 = input[1].wrapping_add(input[2]);
    let s2 = input[1].wrapping_sub(input[2]);
    let s3 = input[0].wrapping_sub(input[3]);
    let x0 = s0.wrapping_add(s1);
    let x2 = s0.wrapping_sub(s1);
    let x1 = s3.wrapping_mul(15137).wrapping_add(s2.wrapping_mul(6270));
    let x3 = s3.wrapping_mul(6270).wrapping_sub(s2.wrapping_mul(15137));
    [
        round_shift(x0.wrapping_mul(11585)),
        round_shift(x1),
        round_shift(x2.wrapping_mul(11585)),
        round_shift(x3),
    ]
}

/// Forward 4-point ADST: `2 * M_adst^T * input`.
///
/// `M_adst` is the 2-D inverse ADST matrix from `iadst4` in the decoder;
/// this is its transposed product with the input.
#[inline]
fn fadst4(input: &[i32; 4]) -> [i32; 4] {
    let i0 = i64::from(input[0]);
    let i1 = i64::from(input[1]);
    let i2 = i64::from(input[2]);
    let i3 = i64::from(input[3]);
    // `round_shift64` shifts by 13 while the constants are 2^14 scaled, which
    // supplies the factor 2 of `2 M^T`.
    let o0 = 5283 * i0 + 9929 * i1 + 13377 * i2 + 15212 * i3;
    let o1 = 13377 * i0 + 13377 * i1 - 13377 * i3;
    let o2 = 15212 * i0 - 5283 * i1 - 13377 * i2 + 9929 * i3;
    let o3 = 9929 * i0 - 15212 * i1 + 13377 * i2 - 5283 * i3;
    [
        round_shift64(o0),
        round_shift64(o1),
        round_shift64(o2),
        round_shift64(o3),
    ]
}

/// One forward 1-D pass.
#[inline]
fn fwd_1d(input: &[i32; 4], adst: bool) -> [i32; 4] {
    if adst { fadst4(input) } else { fdct4(input) }
}

/// Forward 2-D 4x4 transform for the decoder transform type `tx_type`.
///
/// `tx_type` uses the same convention as `idct::itxfm_add`: the first
/// component names the row pass and the second the column pass.
pub(crate) fn forward_4x4(residual: &[i32; 16], tx_type: TxType) -> [i32; 16] {
    let col_adst = matches!(tx_type, TxType::DctAdst | TxType::AdstAdst);
    let row_adst = matches!(tx_type, TxType::AdstDct | TxType::AdstAdst);

    // C = F_col * X^T * F_row^T.
    // Step 1: transpose X so the column pass becomes a left multiply.
    let mut xt = [0i32; 16];
    for i in 0..4 {
        for j in 0..4 {
            xt[i * 4 + j] = residual[j * 4 + i];
        }
    }
    // Step 2: U = F_col * X^T (apply the column transform to each column).
    let mut u = [0i32; 16];
    for j in 0..4 {
        let col = [xt[j], xt[4 + j], xt[8 + j], xt[12 + j]];
        let out = fwd_1d(&col, col_adst);
        for k in 0..4 {
            u[k * 4 + j] = out[k];
        }
    }
    // Step 3: C = U * F_row^T, i.e. apply the row transform to each row of U.
    let mut c = [0i32; 16];
    for k in 0..4 {
        let row = [u[k * 4], u[k * 4 + 1], u[k * 4 + 2], u[k * 4 + 3]];
        let out = fwd_1d(&row, row_adst);
        c[k * 4..k * 4 + 4].copy_from_slice(&out);
    }
    c
}

/// Quantise a 4x4 coefficient block to nearest with the decoder's step sizes.
///
/// The DC coefficient uses `dc_q`, every AC coefficient `ac_q`; the decoder
/// dequantises as `q * step`, so nearest rounding minimises the per-coefficient
/// reconstruction error.
pub(crate) fn quantize(coef: &[i32; 16], dc_q: i32, ac_q: i32) -> [i32; 16] {
    let mut q = [0i32; 16];
    for k in 0..16 {
        let step = if k == 0 { dc_q } else { ac_q };
        let c = coef[k];
        q[k] = if c >= 0 {
            (c + step / 2) / step
        } else {
            -((-c + step / 2) / step)
        };
    }
    q
}

/// Dequantise a quantised block exactly like `decode_coeffs_block`.
///
/// The 8-bit decoder stores the dequantised value in an `int16_t`, so the
/// encoder reconstructs from the same truncated value; the closed loop then
/// matches the decoder bit for bit.
pub(crate) fn dequantize(q: &[i32; 16], dc_q: i32, ac_q: i32) -> [i32; 16] {
    let mut c = [0i32; 16];
    for k in 0..16 {
        let step = if k == 0 { dc_q } else { ac_q };
        c[k] = q[k].wrapping_mul(step) as i16 as i32;
    }
    c
}

/// Last non-zero coefficient in raster order plus one (0 for an empty block),
/// the `eob` `itxfm_add` expects.
pub(crate) fn eob(coef: &[i32; 16]) -> usize {
    coef.iter().rposition(|&c| c != 0).map_or(0, |p| p + 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_codec_vp9::idct::itxfm_add;
    use oxmpeg_codec_vp9::types::TxSize;

    /// Deterministic PRNG so failures reproduce.
    struct Lcg(u32);

    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            self.0
        }
    }

    fn tx_types() -> [TxType; 4] {
        [
            TxType::DctDct,
            TxType::DctAdst,
            TxType::AdstDct,
            TxType::AdstAdst,
        ]
    }

    #[test]
    fn forward_inverse_roundtrip_is_near_exact() {
        let mut rng = Lcg(0x5eed);
        for tx_type in tx_types() {
            for _ in 0..64 {
                let block: [i32; 16] = std::array::from_fn(|_| (rng.next() % 256) as i32);
                let coef = forward_4x4(&block, tx_type);
                let e = eob(&coef);
                let mut dst = [0u8; 16];
                itxfm_add(&mut dst, 4, &coef, TxSize::Tx4x4, tx_type, 8, e);
                for (i, (&got, &want)) in dst.iter().zip(block.iter()).enumerate() {
                    assert!(
                        (i32::from(got) - want).abs() <= 2,
                        "tx_type {tx_type:?} coeff {i}: got {got}, want {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn quantize_dequantize_rounds_to_nearest() {
        let coef = [
            100i32, -100, 0, 7, 8, -8, 9, 60, 61, -61, 1, -1, 255, -255, 0, 3,
        ];
        let q = quantize(&coef, 10, 10);
        let dq = dequantize(&q, 10, 10);
        assert_eq!(q, [10, -10, 0, 1, 1, -1, 1, 6, 6, -6, 0, 0, 26, -26, 0, 0]);
        assert_eq!(
            dq,
            [
                100, -100, 0, 10, 10, -10, 10, 60, 60, -60, 0, 0, 260, -260, 0, 0
            ]
        );
    }
}
