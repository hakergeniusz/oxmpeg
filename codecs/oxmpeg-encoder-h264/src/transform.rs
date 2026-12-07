//! Forward transforms and quantization for the intra encoder (H.264 8.5.9,
//! 8.5.11 and the inverse scaling of 8.5.10/8.5.12).
//!
//! The forward 4x4 transform is the integer core transform with a gain of 4
//! (each 1D pass doubles). Quantization is derived from the decoder's own
//! dequantization tables so that a coefficient is reconstructed as
//! `(level * dequant + 32) >> 6`. That dequantized value must be four times the
//! forward coefficient for the inverse transform to reproduce the residual,
//! which is why the quantizer scales by `2^8` for AC coefficients (`2^6` for the
//! luma DC field and `2^7` for chroma DC, whose Hadamard dequantizers use a
//! different shift).

/// 1D forward core transform butterfly (H.264 8.5.9.1).
fn fdct1d(a: [i32; 4]) -> [i32; 4] {
    let s0 = a[0] + a[3];
    let s1 = a[1] + a[2];
    let s2 = a[1] - a[2];
    let s3 = a[0] - a[3];
    [s0 + s1, 2 * s3 + s2, s0 - s1, s3 - 2 * s2]
}

/// Forward 4x4 integer transform of a residual block in raster order.
pub fn forward_4x4(residual: &[i32; 16]) -> [i32; 16] {
    let mut out = [0i32; 16];
    // Rows, then columns.
    for y in 0..4 {
        let r = fdct1d([
            residual[y * 4],
            residual[y * 4 + 1],
            residual[y * 4 + 2],
            residual[y * 4 + 3],
        ]);
        out[y * 4..y * 4 + 4].copy_from_slice(&r);
    }
    for x in 0..4 {
        let c = fdct1d([out[x], out[4 + x], out[8 + x], out[12 + x]]);
        for (i, &v) in c.iter().enumerate() {
            out[i * 4 + x] = v;
        }
    }
    out
}

/// 1D 4-point Hadamard butterfly, `H4 = [[1,1,1,1],[1,1,-1,-1],[1,-1,-1,1],[1,-1,1,-1]]`.
fn hadamard1d_4(a: [i32; 4]) -> [i32; 4] {
    [
        a[0] + a[1] + a[2] + a[3],
        a[0] + a[1] - a[2] - a[3],
        a[0] - a[1] - a[2] + a[3],
        a[0] - a[1] + a[2] - a[3],
    ]
}

/// Forward 4x4 Hadamard of the sixteen luma DC coefficients (H.264 8.5.10.1
/// inverse is `luma_dc_dequant_idct`; this is its exact forward counterpart,
/// unnormalized: a constant input `c` maps to `16c` at position 0).
pub fn hadamard_4x4(dc: &[i32; 16]) -> [i32; 16] {
    let mut out = [0i32; 16];
    for y in 0..4 {
        let r = hadamard1d_4([dc[y * 4], dc[y * 4 + 1], dc[y * 4 + 2], dc[y * 4 + 3]]);
        out[y * 4..y * 4 + 4].copy_from_slice(&r);
    }
    for x in 0..4 {
        let c = hadamard1d_4([out[x], out[4 + x], out[8 + x], out[12 + x]]);
        for (i, &v) in c.iter().enumerate() {
            out[i * 4 + x] = v;
        }
    }
    out
}

/// Forward 2x2 Hadamard of the four chroma DC coefficients of one plane,
/// the counterpart of `chroma_dc_dequant_idct` (constant input `c` maps to `4c`).
pub fn hadamard_2x2(dc: &[i32; 4]) -> [i32; 4] {
    // Input and output are in raster order of the 2x2 DC blocks:
    // [x00, x01, x10, x11].
    let a = dc[0] + dc[1] + dc[2] + dc[3];
    let b = dc[0] - dc[1] + dc[2] - dc[3];
    let c = dc[0] + dc[1] - dc[2] - dc[3];
    let d = dc[0] - dc[1] - dc[2] + dc[3];
    [a, b, c, d]
}

/// Quantizes one coefficient against the decoder's dequant multiplier:
/// `level = round(cf * 2^shift / dequant)` with round-to-nearest.
///
/// `shift` is 6 for the luma DC field and 7 for chroma DC, whose Hadamard
/// dequantizers use a different shift. AC coefficients go through
/// [`quantize_ac`] instead.
pub fn quantize(cf: i32, dequant: u32, shift: u32) -> i32 {
    debug_assert!(dequant > 0);
    let numerator = (i64::from(cf.unsigned_abs())) << shift;
    let denominator = i64::from(dequant);
    let level = ((numerator + denominator / 2) / denominator) as i32;
    debug_assert!(level <= i32::from(i16::MAX));
    if cf < 0 { -level } else { level }
}

/// Per-position weight, in 25ths, of the exact inverse of the decoder's 4x4
/// IDCT relative to the forward core transform.
///
/// The decoder's inverse butterfly is `C_i` with `C_i = T^T * diag(1, 1/2, 1, 1/2)`,
/// so the exact forward is `4 * D T X T^T D` with `D = diag(1, 4/5, 1, 4/5)`:
/// position `(i, j)` is scaled by `d_i d_j` = 25/20/16 twenty-fifths. Folding
/// this into the quantizer is what makes the reconstructed block match the
/// source instead of drifting towards the wrong AC scale.
const AC_POSITION_WEIGHT: [u32; 16] = [
    25, 20, 25, 20, //
    20, 16, 20, 16, //
    25, 20, 25, 20, //
    20, 16, 20, 16,
];

/// Quantizes one AC coefficient of a 4x4 residual block.
///
/// The target dequantized value is `4 d_i d_j cf`, and the decoder reconstructs
/// `(level * dequant + 32) >> 6`, hence
/// `level = round(cf * 256 * d_i d_j / dequant)`.
pub fn quantize_ac(cf: i32, dequant: u32, position: usize) -> i32 {
    debug_assert!(dequant > 0);
    let weight = i64::from(AC_POSITION_WEIGHT[position]);
    let numerator = i64::from(cf.unsigned_abs()) * weight * 256;
    let denominator = 25 * i64::from(dequant);
    let level = ((numerator + denominator / 2) / denominator) as i32;
    debug_assert!(level <= i32::from(i16::MAX));
    if cf < 0 { -level } else { level }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_transform_of_flat_block_is_dc_only() {
        let residual = [100i32; 16];
        let cf = forward_4x4(&residual);
        assert_eq!(cf[0], 1600);
        assert!(cf[1..].iter().all(|&c| c == 0));
    }

    #[test]
    fn ac_quantization_roundtrips_through_inverse() {
        use oxmpeg_codec_h264::idct::idct4x4_add;
        // QP 26 flat-scaling dequant table (init [13, 16, 20], shift 6).
        let mut dequant = [0u32; 16];
        for (pos, d) in dequant.iter_mut().enumerate() {
            let scale_index = (pos & 1) + ((pos >> 2) & 1);
            *d = ([13u32, 16, 20][scale_index] * 16) << 6;
        }
        let blocks: [[i32; 16]; 3] = [
            [
                10, -20, 30, -40, 50, -60, 70, -80, 90, -100, 110, -120, 130, -140, 150, -160,
            ],
            [0, 0, 0, 0, 0, 100, 0, 0, 0, 0, -50, 0, 0, 0, 0, 0],
            [-15, 3, 44, -8, 2, 71, -33, 5, 18, -6, 90, -12, 1, 4, -7, 22],
        ];
        for residual in blocks {
            let cf = forward_4x4(&residual);
            let mut coeffs = [0i16; 16];
            for pos in 1..16 {
                let level = quantize_ac(cf[pos], dequant[pos], pos);
                coeffs[pos] = ((level * dequant[pos] as i32 + 32) >> 6) as i16;
            }
            // The DC path reconstructs the block mean exactly (Hadamard dequant).
            let mean = (residual.iter().sum::<i32>() + 8) >> 4;
            coeffs[0] = (64 * mean) as i16;
            let mut dst = [128u8; 16];
            idct4x4_add(&mut dst, 4, &mut coeffs);
            for i in 0..16 {
                let expected = (128 + residual[i]).clamp(0, 255);
                assert!(
                    (i32::from(dst[i]) - expected).abs() <= 12,
                    "sample {i}: got {} want {expected}",
                    dst[i]
                );
            }
        }
    }

    #[test]
    fn hadamard_4x4_constant_input() {
        let dc = [123i32; 16];
        let out = hadamard_4x4(&dc);
        assert_eq!(out[0], 16 * 123);
        assert!(out[1..].iter().all(|&v| v == 0));
    }

    #[test]
    fn hadamard_2x2_constant_input() {
        let out = hadamard_2x2(&[7, 7, 7, 7]);
        assert_eq!(out, [28, 0, 0, 0]);
    }

    #[test]
    fn quantize_rounds_to_nearest() {
        // dequant = 13312 at QP 26 position 0: step is 52 in dequant units.
        assert_eq!(quantize(1600, 13312, 8), 31); // 1600*256/13312 = 30.77
        assert_eq!(quantize(-1600, 13312, 8), -31);
        assert_eq!(quantize(26, 13312, 8), 1); // 0.5 -> 1
        assert_eq!(quantize(25, 13312, 8), 0);
    }
}
