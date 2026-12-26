//! Forward transform, quantization and local reconstruction for the HEVC
//! intra encoder.
//!
//! The decoder's inverse transform is the integer DCT of
//! `oxmpeg-codec-hevc-dsp` (`idct`), whose matrix is `T = 64*sqrt(N)*U` for the
//! orthonormal DCT-II matrix `U`. Its two passes (`>> 7` then
//! `>> 20 - bit_depth`) reconstruct `N/128 * IDCT_orth(C)`, so a forward
//! coefficient is `C = 128/N * FDCT_orth(R)`. Combined with the decoder's
//! dequantisation `C' = (level * scale + add) >> (bit_depth + log2(N) - 5)`
//! this gives a closed-form quantizer step:
//!
//! `level = round(FDCT_orth(R) * 64 / scale)`.
//!
//! (The decoder's dequantisation also multiplies by the flat scaling-list
//! factor 16, which cancels part of the forward gain; both the quantiser and
//! [`reconstruct`] account for it.)
//!
//! Reconstruction always goes through the decoder's own kernels (the same
//! dequantisation arithmetic as `oxmpeg-codec-hevc`'s `residual.rs`, then
//! `idct`/`idct_dc`), so the encoder's prediction loop sees exactly the
//! samples the decoder will produce.

use oxmpeg_codec_hevc_dsp::transform::{TRANSFORM, dequant, idct, idct_dc, transform_4x4_luma};

/// `level_scale` from H.265 8.6.3 (the decoder's dequantisation table).
pub const LEVEL_SCALE: [i32; 6] = [40, 45, 51, 57, 64, 72];

/// `qp_c` chroma QP mapping table (H.265 Table 8-10 for 4:2:0).
const QP_C: [i32; 14] = [29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37];

/// Dequantisation multiplier for one QP (`level_scale[qp % 6] << (qp / 6)`).
pub fn scale_for_qp(qp: i32) -> i32 {
    LEVEL_SCALE[qp.rem_euclid(6) as usize] << qp.div_euclid(6)
}

/// Chroma QP derivation for 4:2:0 with zero offsets (H.265 7.4.5, Table 8-10).
pub fn chroma_qp(qp_y: i32) -> i32 {
    if qp_y < 30 {
        qp_y
    } else if qp_y > 43 {
        qp_y - 6
    } else {
        QP_C[(qp_y - 30) as usize]
    }
}

/// The `size`-point basis rows of the decoder's 32-point transform matrix.
fn basis_row(log2_size: u32, k: usize) -> &'static [i16; 32] {
    let step = (32 >> log2_size) as usize;
    &TRANSFORM[k * step]
}

/// Forward 2D DCT-II in the decoder's scale: `T * R * T^T` with
/// `T[k][i] = TRANSFORM[k * 32/N][i]`.
pub fn forward(residual: &[i32], log2_size: u32) -> Vec<i64> {
    let n = 1usize << log2_size;
    let mut tmp = vec![0i64; n * n];
    // Rows: tmp[y][k] = sum_i R[y][i] * T[k][i].
    for y in 0..n {
        for k in 0..n {
            let row = basis_row(log2_size, k);
            let mut acc = 0i64;
            for i in 0..n {
                acc += i64::from(row[i]) * i64::from(residual[y * n + i]);
            }
            tmp[y * n + k] = acc;
        }
    }
    let mut out = vec![0i64; n * n];
    // Columns: out[k][l] = sum_y T[k][y] * tmp[y][l].
    for k in 0..n {
        let row = basis_row(log2_size, k);
        for l in 0..n {
            let mut acc = 0i64;
            for y in 0..n {
                acc += i64::from(row[y]) * tmp[y * n + l];
            }
            out[k * n + l] = acc;
        }
    }
    out
}

/// Quantise one forward coefficient to a signed level.
///
/// `denom = 64 * N * scale` folds the forward-transform gain, the flat
/// scaling-list factor and the decoder's dequantisation shift into one
/// divisor (see the module docs).
fn quantize_coeff(cf: i64, denom: i64) -> i32 {
    debug_assert!(denom > 0);
    let magnitude = cf.unsigned_abs();
    let level = ((magnitude + denom as u64 / 2) / denom as u64) as i32;
    let level = level.clamp(0, i32::from(i16::MAX));
    if cf < 0 { -level } else { level }
}

/// Quantise a whole forward-transformed block.
pub fn quantize(fdct: &[i64], log2_size: u32, qp: i32) -> Vec<i32> {
    let n = 1i64 << log2_size;
    let denom = 64 * n * i64::from(scale_for_qp(qp));
    fdct.iter().map(|&c| quantize_coeff(c, denom)).collect()
}

/// Quantise a residual block for transform skip (H.265 8.6.2 skips the
/// forward transform, so the levels are quantised residual samples).
///
/// The decoder reconstructs a transform-skip block with the ordinary
/// coefficient dequantisation `(level * 16 * scale + add) >> (bit_depth +
/// log2 - 5)` followed by the transform-skip `dequant` shift
/// (`>> 15 - bit_depth - log2`), which for 8-bit 4x4 is `level * scale / 64`.
/// The level closest to residual sample `r` is therefore
/// `round(r * 64 / scale)`.
pub fn quantize_skip(residual: &[i32], qp: i32) -> Vec<i32> {
    let scale = i64::from(scale_for_qp(qp)) as u64;
    debug_assert!(scale > 0);
    residual
        .iter()
        .map(|&r| {
            let magnitude = (u64::from(r.unsigned_abs()) * 64 + scale / 2) / scale;
            let level = magnitude.min(i16::MAX as u64) as i32;
            if r < 0 { -level } else { level }
        })
        .collect()
}

/// Dequantise one transform-skip block exactly as `oxmpeg-codec-hevc`'s
/// `decode_residual` does: coefficient dequantisation (flat scaling list),
/// the optional 4x4 rotation and the transform-skip `dequant` shift, with no
/// inverse transform.
///
/// `rotation` is the SPS `transform_skip_rotation_enabled_flag` for an intra
/// block (H.265 8.6.3): an intra 4x4 block swaps coefficient `i` with
/// `15 - i` for `i < 8` before the transform-skip shift. Both shifts are
/// pointwise, so rotating the reconstructed residual after them is
/// equivalent to rotating between them.
pub fn reconstruct_skip(
    levels: &[i32],
    log2_size: u32,
    qp: i32,
    bit_depth: u8,
    rotation: bool,
) -> Vec<i16> {
    let n = 1usize << log2_size;
    let scale = 16 * i64::from(scale_for_qp(qp));
    let shift = i32::from(bit_depth) + log2_size as i32 - 5;
    let add = 1i64 << (shift - 1);
    let mut coeffs = vec![0i16; n * n];
    for (dst, &level) in coeffs.iter_mut().zip(levels.iter()) {
        if level == 0 {
            continue;
        }
        let v = (i64::from(level) * scale + add) >> shift;
        *dst = v.clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16;
    }
    dequant(&mut coeffs, log2_size as u8, bit_depth).expect("validated block size");
    if rotation && log2_size == 2 {
        for i in 0..8 {
            coeffs.swap(i, 15 - i);
        }
    }
    coeffs
}

/// Dequantise and inverse-transform one block exactly as
/// `oxmpeg-codec-hevc`'s `decode_residual` does for a flat scaling list,
/// no transform skip and no cross-component prediction.
///
/// `max_xy` and `col_limit` come from the coefficient analysis of
/// [`crate::coeff::ResidualInfo`]; `max_xy == 0` selects the decoder's DC-only
/// inverse transform.
pub fn reconstruct(
    levels: &[i32],
    log2_size: u32,
    qp: i32,
    bit_depth: u8,
    max_xy: i32,
    col_limit: i32,
    intra_luma_4x4: bool,
) -> Vec<i16> {
    let n = 1usize << log2_size;
    // The decoder applies the flat scaling-list factor 16 to every
    // coefficient (the DC scale defaults to 16), then shifts by
    // bit_depth + log2(N) - 5.
    let scale = 16 * i64::from(scale_for_qp(qp));
    let shift = i32::from(bit_depth) + log2_size as i32 - 5;
    let add = 1i64 << (shift - 1);

    let mut coeffs = vec![0i16; n * n];
    for (dst, &level) in coeffs.iter_mut().zip(levels.iter()) {
        if level == 0 {
            continue;
        }
        let v = (i64::from(level) * scale + add) >> shift;
        *dst = v.clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16;
    }

    // The decoder dispatches intra luma 4x4 blocks to the dedicated
    // transform (H.265 8.6.4.2) before the DC-only shortcut, so the encoder's
    // prediction loop must do the same to stay bit-exact.
    if intra_luma_4x4 {
        transform_4x4_luma(&mut coeffs, bit_depth).expect("validated block size");
    } else if max_xy == 0 {
        idct_dc(&mut coeffs, log2_size as u8, bit_depth).expect("validated block size");
    } else {
        idct(
            &mut coeffs,
            log2_size as u8,
            col_limit.max(0) as usize,
            bit_depth,
        )
        .expect("validated block size");
    }
    coeffs
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A flat residual must quantise and reconstruct to itself at a mid QP.
    #[test]
    fn flat_residual_roundtrips() {
        for qp in [8, 26, 40] {
            let residual = [100i32; 256];
            let fdct = forward(&residual, 4);
            let levels = quantize(&fdct, 4, qp);
            let recon = reconstruct(&levels, 4, qp, 8, 0, 0, false);
            for (i, &v) in recon.iter().enumerate() {
                assert!(
                    (i32::from(v) - 100).abs() <= 2,
                    "QP {qp} sample {i}: got {v}, want 100"
                );
            }
        }
    }

    /// A smooth gradient must stay close to the source at a low QP.
    #[test]
    fn gradient_residual_roundtrips() {
        let residual: Vec<i32> = (0..256).map(|i| (i % 16) * 4 + (i / 16) * 2 - 40).collect();
        let fdct = forward(&residual, 4);
        let levels = quantize(&fdct, 4, 12);
        let recon = reconstruct(&levels, 4, 12, 8, 15, 16, false);
        let mut sse = 0i64;
        for (i, &v) in recon.iter().enumerate() {
            let e = i64::from(v) - i64::from(residual[i]);
            sse += e * e;
        }
        assert!(sse < 256 * 25, "SSE {sse} too large");
    }

    /// Transform-skip quantisation plus the decoder's double dequantisation
    /// must reconstruct a flat residual to within the quantiser step.
    #[test]
    fn flat_residual_roundtrips_with_transform_skip() {
        for qp in [8, 26, 40] {
            let residual = [100i32; 256];
            let levels = quantize_skip(&residual, qp);
            let recon = reconstruct_skip(&levels, 4, qp, 8, false);
            let step = f64::from(scale_for_qp(qp)) / 64.0;
            for (i, &v) in recon.iter().enumerate() {
                assert!(
                    (f64::from(v) - 100.0).abs() <= step,
                    "QP {qp} sample {i}: got {v}, want 100 (step {step})"
                );
            }
        }
    }

    #[test]
    fn chroma_qp_matches_table() {
        assert_eq!(chroma_qp(20), 20);
        assert_eq!(chroma_qp(30), 29);
        assert_eq!(chroma_qp(36), 34);
        assert_eq!(chroma_qp(50), 44);
    }

    #[test]
    fn zero_block_stays_zero() {
        let levels = quantize(&forward(&[0i32; 64], 3), 3, 26);
        assert!(levels.iter().all(|&l| l == 0));
    }
}
