// The AV1 inverse DCT, and the forward transform derived from it.
//
// The 1D butterflies below are the AV1 specification's inverse DCT stages
// (8.7.2, "Inverse DCT array"), matching dav1d's `itx_1d.c` (BSD-2-Clause,
// VideoLAN and Two Orioles) which the workspace AV1 decoder ports. The 16-
// and 8-point transforms serve the 16x16 luma transform of an intra leaf and
// the 8x8 chroma transforms of its two planes.
//
// The encoder needs a *forward* transform. Instead of porting libaom's
// integer forward butterflies, the forward is the least-squares inverse of
// the specification's inverse transform: the 1D inverse DCT matrix is
// measured from the exact butterflies (at a large amplitude, so integer
// rounding does not distort it), and the 2D forward is
// `scale * diag(1/||b_k||) B^T R B diag(1/||b_k||)`, the pseudo-inverse of the
// separable 2D reconstruction `(1/scale) sum d[k1][k2] b_k1 x b_k2`. The
// scale is the gain of the integer inverse pipeline: `2^shift * 16`, where
// `shift` is the intermediate shift of the transform size (2 for 16x16, 1
// for 8x8). Quantising those coefficients and dequantising them into the
// same integer inverse transform therefore reconstructs the residual
// closely.
//
// LGPL-2.1-or-later, same as FFmpeg.

/// Amplitude used to measure the 1D basis. Large enough that the butterfly
/// rounding is negligible, small enough to stay far from overflow.
const PROBE: i32 = 1 << 12;

/// The 4-point inverse DCT stage on `c[0], c[stride], c[2*stride], c[3*stride]`.
fn inv_dct4(c: &mut [i32], stride: usize) {
    let in0 = c[0];
    let in1 = c[stride];
    let in2 = c[2 * stride];
    let in3 = c[3 * stride];
    let t0 = ((in0 + in2) * 181 + 128) >> 8;
    let t1 = ((in0 - in2) * 181 + 128) >> 8;
    let t2 = ((in1 * 1567 - in3 * (3784 - 4096) + 2048) >> 12) - in3;
    let t3 = ((in1 * (3784 - 4096) + in3 * 1567 + 2048) >> 12) + in1;
    c[0] = t0 + t3;
    c[stride] = t1 + t2;
    c[2 * stride] = t1 - t2;
    c[3 * stride] = t0 - t3;
}

/// The 8-point inverse DCT stage.
fn inv_dct8(c: &mut [i32], stride: usize) {
    inv_dct4(c, stride * 2);

    let in1 = c[stride];
    let in3 = c[3 * stride];
    let in5 = c[5 * stride];
    let in7 = c[7 * stride];

    let t4a = ((in1 * 799 - in7 * (4017 - 4096) + 2048) >> 12) - in7;
    let t5a = (in5 * 1703 - in3 * 1138 + 1024) >> 11;
    let t6a = (in5 * 1138 + in3 * 1703 + 1024) >> 11;
    let t7a = ((in1 * (4017 - 4096) + in7 * 799 + 2048) >> 12) + in1;

    let t4 = t4a + t5a;
    let t5a = t4a - t5a;
    let t7 = t7a + t6a;
    let t6a = t7a - t6a;

    let t5 = ((t6a - t5a) * 181 + 128) >> 8;
    let t6 = ((t6a + t5a) * 181 + 128) >> 8;

    let t0 = c[0];
    let t1 = c[2 * stride];
    let t2 = c[4 * stride];
    let t3 = c[6 * stride];

    c[0] = t0 + t7;
    c[stride] = t1 + t6;
    c[2 * stride] = t2 + t5;
    c[3 * stride] = t3 + t4;
    c[4 * stride] = t3 - t4;
    c[5 * stride] = t2 - t5;
    c[6 * stride] = t1 - t6;
    c[7 * stride] = t0 - t7;
}

/// The 16-point inverse DCT stage.
fn inv_dct16(c: &mut [i32], stride: usize) {
    inv_dct8(c, stride * 2);

    let in1 = c[stride];
    let in3 = c[3 * stride];
    let in5 = c[5 * stride];
    let in7 = c[7 * stride];
    let in9 = c[9 * stride];
    let in11 = c[11 * stride];
    let in13 = c[13 * stride];
    let in15 = c[15 * stride];

    let t8a = ((in1 * 401 - in15 * (4076 - 4096) + 2048) >> 12) - in15;
    let t9a = (in9 * 1583 - in7 * 1299 + 1024) >> 11;
    let t10a = ((in5 * 1931 - in11 * (3612 - 4096) + 2048) >> 12) - in11;
    let t11a = ((in13 * (3920 - 4096) - in3 * 1189 + 2048) >> 12) + in13;
    let t12a = ((in13 * 1189 + in3 * (3920 - 4096) + 2048) >> 12) + in3;
    let t13a = ((in5 * (3612 - 4096) + in11 * 1931 + 2048) >> 12) + in5;
    let t14a = (in9 * 1299 + in7 * 1583 + 1024) >> 11;
    let t15a = ((in1 * (4076 - 4096) + in15 * 401 + 2048) >> 12) + in1;

    let t8 = t8a + t9a;
    let mut t9 = t8a - t9a;
    let mut t10 = t11a - t10a;
    let mut t11 = t11a + t10a;
    let mut t12 = t12a + t13a;
    let mut t13 = t12a - t13a;
    let mut t14 = t15a - t14a;
    let t15 = t15a + t14a;

    let t9a = ((t14 * 1567 - t9 * (3784 - 4096) + 2048) >> 12) - t9;
    let t14a = ((t14 * (3784 - 4096) + t9 * 1567 + 2048) >> 12) + t14;
    let t10a = ((-(t13 * (3784 - 4096) + t10 * 1567) + 2048) >> 12) - t13;
    let t13a = ((t13 * 1567 - t10 * (3784 - 4096) + 2048) >> 12) - t10;

    let t8a = t8 + t11;
    t9 = t9a + t10a;
    t10 = t9a - t10a;
    let t11a = t8 - t11;
    let t12a = t15 - t12;
    t13 = t14a - t13a;
    t14 = t14a + t13a;
    let t15a = t15 + t12;

    let t10a = ((t13 - t10) * 181 + 128) >> 8;
    let t13a = ((t13 + t10) * 181 + 128) >> 8;
    t11 = ((t12a - t11a) * 181 + 128) >> 8;
    t12 = ((t12a + t11a) * 181 + 128) >> 8;

    let t0 = c[0];
    let t1 = c[2 * stride];
    let t2 = c[4 * stride];
    let t3 = c[6 * stride];
    let t4 = c[8 * stride];
    let t5 = c[10 * stride];
    let t6 = c[12 * stride];
    let t7 = c[14 * stride];

    c[0] = t0 + t15a;
    c[stride] = t1 + t14;
    c[2 * stride] = t2 + t13a;
    c[3 * stride] = t3 + t12;
    c[4 * stride] = t4 + t11;
    c[5 * stride] = t5 + t10a;
    c[6 * stride] = t6 + t9;
    c[7 * stride] = t7 + t8a;
    c[8 * stride] = t7 - t8a;
    c[9 * stride] = t6 - t9;
    c[10 * stride] = t5 - t10a;
    c[11 * stride] = t4 - t11;
    c[12 * stride] = t3 - t12;
    c[13 * stride] = t2 - t13a;
    c[14 * stride] = t1 - t14;
    c[15 * stride] = t0 - t15a;
}

/// The 8-point inverse ADST stage, without the intermediate clipping the
/// decoder applies (the basis measurement runs at a small amplitude, so the
/// unclipped butterfly is the exact linear map).
fn inv_adst8_plain(c: &mut [i32], stride: usize) {
    let in0 = c[0];
    let in1 = c[stride];
    let in2 = c[2 * stride];
    let in3 = c[3 * stride];
    let in4 = c[4 * stride];
    let in5 = c[5 * stride];
    let in6 = c[6 * stride];
    let in7 = c[7 * stride];

    let t0a = (((4076 - 4096) * in7 + 401 * in0 + 2048) >> 12) + in7;
    let t1a = ((401 * in7 - (4076 - 4096) * in0 + 2048) >> 12) - in0;
    let t2a = (((3612 - 4096) * in5 + 1931 * in2 + 2048) >> 12) + in5;
    let t3a = ((1931 * in5 - (3612 - 4096) * in2 + 2048) >> 12) - in2;
    let mut t4a = (1299 * in3 + 1583 * in4 + 1024) >> 11;
    let mut t5a = (1583 * in3 - 1299 * in4 + 1024) >> 11;
    let mut t6a = ((1189 * in1 + (3920 - 4096) * in6 + 2048) >> 12) + in6;
    let mut t7a = (((3920 - 4096) * in1 - 1189 * in6 + 2048) >> 12) + in1;

    let t0 = t0a + t4a;
    let t1 = t1a + t5a;
    let mut t2 = t2a + t6a;
    let mut t3 = t3a + t7a;
    let t4 = t0a - t4a;
    let t5 = t1a - t5a;
    let mut t6 = t2a - t6a;
    let mut t7 = t3a - t7a;

    t4a = (((3784 - 4096) * t4 + 1567 * t5 + 2048) >> 12) + t4;
    t5a = ((1567 * t4 - (3784 - 4096) * t5 + 2048) >> 12) - t5;
    t6a = (((3784 - 4096) * t7 - 1567 * t6 + 2048) >> 12) + t7;
    t7a = ((1567 * t7 + (3784 - 4096) * t6 + 2048) >> 12) + t6;

    c[0] = t0 + t2;
    c[7 * stride] = -(t1 + t3);
    t2 = t0 - t2;
    t3 = t1 - t3;
    c[stride] = -(t4a + t6a);
    c[6 * stride] = t5a + t7a;
    t6 = t4a - t6a;
    t7 = t5a - t7a;
    c[3 * stride] = -(((t2 + t3) * 181 + 128) >> 8);
    c[4 * stride] = ((t2 - t3) * 181 + 128) >> 8;
    c[2 * stride] = ((t6 + t7) * 181 + 128) >> 8;
    c[5 * stride] = -(((t6 - t7) * 181 + 128) >> 8);
}

/// A separable forward transform of `N` points, derived from the AV1 inverse
/// transform stages of its two directions.
///
/// The AV1 2D inverse transform composes a first 1D stage along the output
/// rows and a second along the output columns (and writes the result
/// transposed), so the forward needs one basis per direction, not one shared
/// basis.
pub(crate) struct Dct<const N: usize> {
    /// 1D inverse transform matrix of the first stage, `basis_col[i][k]`.
    basis_col: [[f64; N]; N],
    /// 1D inverse transform matrix of the second stage, `basis_row[j][k]`.
    basis_row: [[f64; N]; N],
    /// Squared norm of each first-stage basis vector.
    norm_col: [f64; N],
    /// Squared norm of each second-stage basis vector.
    norm_row: [f64; N],
    /// Gain of the integer inverse pipeline the forward inverts.
    scale: f64,
}

impl<const N: usize> Dct<N> {
    /// Build the transform from its two 1D inverse stages. Cheap: `2 * N`
    /// evaluations of the butterflies.
    fn build(col: fn(&mut [i32], usize), row: fn(&mut [i32], usize), scale: f64) -> Self {
        let measure = |one_d: fn(&mut [i32], usize)| {
            let mut basis = [[0.0; N]; N];
            for k in 0..N {
                let mut c = [0i32; N];
                c[k] = PROBE;
                one_d(&mut c, 1);
                for i in 0..N {
                    basis[i][k] = c[i] as f64 / PROBE as f64;
                }
            }
            let mut norm = [0.0; N];
            for k in 0..N {
                norm[k] = (0..N).map(|i| basis[i][k] * basis[i][k]).sum();
            }
            (basis, norm)
        };
        let (basis_col, norm_col) = measure(col);
        let (basis_row, norm_row) = measure(row);
        Self {
            basis_col,
            basis_row,
            norm_col,
            norm_row,
            scale,
        }
    }

    /// Forward 2D transform of an `N` x `N` residual block (row-major).
    ///
    /// The result is in the dequantised coefficient domain: passing it
    /// unchanged through the specification's inverse transform reconstructs
    /// the residual.
    ///
    /// dav1d composes the inverse transform as `(B C B^T)^T = B C^T B^T`:
    /// the first pass runs down the coefficient columns and the second over
    /// the shifted rows, so the output ends up transposed. The forward
    /// therefore solves for the coefficients of the transposed residual.
    pub(crate) fn forward(&self, residual: &[f64]) -> Vec<f64> {
        assert_eq!(residual.len(), N * N);
        // tmp = B_col^T R^T B_row
        let mut tmp = [0.0f64; 256];
        for k1 in 0..N {
            for k2 in 0..N {
                let mut sum = 0.0;
                for i in 0..N {
                    for j in 0..N {
                        sum += self.basis_col[i][k1] * residual[j * N + i] * self.basis_row[j][k2];
                    }
                }
                tmp[k1 * N + k2] = sum;
            }
        }
        // Scale by the inverse of the reconstruction gain of the separable
        // 2D inverse transform.
        let mut out = vec![0.0; N * N];
        for k1 in 0..N {
            for k2 in 0..N {
                out[k1 * N + k2] =
                    self.scale * tmp[k1 * N + k2] / (self.norm_col[k1] * self.norm_row[k2]);
            }
        }
        out
    }

    /// Reconstruct a coefficient block with the same float model the forward
    /// transform is the inverse of, including the transpose of dav1d's
    /// composition (tests only).
    #[cfg(test)]
    pub(crate) fn inverse(&self, coeff: &[f64]) -> Vec<f64> {
        assert_eq!(coeff.len(), N * N);
        let mut out = vec![0.0; N * N];
        for i in 0..N {
            for j in 0..N {
                let mut sum = 0.0;
                for k1 in 0..N {
                    for k2 in 0..N {
                        sum += coeff[k1 * N + k2] * self.basis_col[i][k1] * self.basis_row[j][k2];
                    }
                }
                // The decoder writes (B C B^T)[j][i] to pixel (i, j).
                out[j * N + i] = sum / self.scale;
            }
        }
        out
    }
}

/// 8x8 transform: the chroma transform of a 4:2:0 keyframe block.
pub(crate) type Dct8 = Dct<8>;
/// 16x16 transform: the luma transform of a 16x16 keyframe leaf.
pub(crate) type Dct16 = Dct<16>;

impl Dct8 {
    /// Build the 8x8 transform (intermediate shift 1, so scale 32).
    pub(crate) fn new() -> Self {
        Self::build(inv_dct8, inv_dct8, 32.0)
    }
    /// Build the 8x8 forward matching one inverse transform type.
    pub(crate) fn for_tx(tx: crate::itx::Tx8Type) -> Self {
        use crate::itx::Tx8Type;
        match tx {
            Tx8Type::DctDct => Self::new(),
            // dav1d's naming is flipped relative to the pass order: ADST_DCT
            // runs the DCT first (columns) and the ADST second (rows).
            Tx8Type::AdstDct => Self::build(inv_dct8, inv_adst8_plain, 32.0),
            Tx8Type::DctAdst => Self::build(inv_adst8_plain, inv_dct8, 32.0),
            Tx8Type::AdstAdst => Self::build(inv_adst8_plain, inv_adst8_plain, 32.0),
        }
    }
}

impl Dct16 {
    /// Build the 16x16 transform (intermediate shift 2, so scale 64).
    pub(crate) fn new() -> Self {
        Self::build(inv_dct16, inv_dct16, 64.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The DC basis vector is flat (the transform is a DCT) with the expected
    /// gain: dav1d's 1D inverse DCT maps a DC coefficient to 181/256 of itself
    /// at every output position.
    #[test]
    fn dc_basis_is_flat() {
        let dct = Dct16::new();
        for i in 0..16 {
            assert!((dct.basis_col[i][0] - 181.0 / 256.0).abs() < 1e-3);
        }
        let dct = Dct8::new();
        for i in 0..8 {
            assert!((dct.basis_col[i][0] - 181.0 / 256.0).abs() < 1e-3);
        }
    }

    /// Every basis vector is close to orthogonal to the others: the forward
    /// transform is a good least-squares inverse.
    #[test]
    fn basis_is_nearly_orthogonal() {
        let dct = Dct16::new();
        for k1 in 0..16 {
            for k2 in 0..16 {
                let dot: f64 = (0..16)
                    .map(|i| dct.basis_col[i][k1] * dct.basis_col[i][k2])
                    .sum();
                let expected = if k1 == k2 { dct.norm_col[k1] } else { 0.0 };
                assert!(
                    (dot - expected).abs() < 0.02 * dct.norm_col[k1].max(dct.norm_col[k2]),
                    "k1={k1} k2={k2} dot={dot} expected={expected}"
                );
            }
        }
    }

    /// Every ADST-bearing chroma transform type is calibrated to the integer
    /// inverse: quantise a ramp, reconstruct, and compare with the source.
    #[test]
    fn adst_forwards_match_integer_inverse_8x8() {
        use crate::itx::{Tx8Type, itxfm_add_8x8};
        for tx in [Tx8Type::AdstDct, Tx8Type::DctAdst, Tx8Type::AdstAdst] {
            let mut residual = [0.0f64; 64];
            for i in 0..8 {
                for j in 0..8 {
                    residual[i * 8 + j] = (j as f64 - 4.0) * 6.0 + (i as f64 - 3.0) * 5.0;
                }
            }
            let coeff = Dct8::for_tx(tx).forward(&residual);
            let mut dequant = [0i32; 64];
            for (k, d) in dequant.iter_mut().enumerate() {
                let dq = if k == 0 { 24 } else { 27 };
                *d = (coeff[k] / dq as f64).round() as i32 * dq;
            }
            let mut eob = 0;
            for i in (1..64).rev() {
                if dequant[crate::coef::SCAN_8X8[i] as usize] != 0 {
                    eob = i;
                    break;
                }
            }
            let mut dst = [128u8; 64];
            itxfm_add_8x8(&mut dst, 8, &dequant, eob, tx);
            let mut max_err = 0.0f64;
            for i in 0..64 {
                let want = (128.0 + residual[i]).clamp(0.0, 255.0);
                max_err = max_err.max((dst[i] as f64 - want).abs());
            }
            assert!(
                max_err < 4.0,
                "tx {tx:?}: max reconstruction error {max_err}"
            );
        }
    }

    /// A ramp residual is captured by the forward transform and rebuilt by
    /// the matching inverse, for both transform sizes.
    #[test]
    fn forward_then_inverse_reconstructs_a_ramp() {
        let mut residual = [0.0f64; 256];
        for i in 0..16 {
            for j in 0..16 {
                residual[i * 16 + j] = (j as f64 - 8.0) * 6.0 + (i as f64 - 8.0) * 2.0;
            }
        }
        let recon = Dct16::new().inverse(&Dct16::new().forward(&residual));
        let mut max_err = 0.0f64;
        for i in 0..256 {
            max_err = max_err.max((recon[i] - residual[i]).abs());
        }
        assert!(max_err < 1.0, "max reconstruction error {max_err}");

        let mut residual = [0.0f64; 64];
        for i in 0..8 {
            for j in 0..8 {
                residual[i * 8 + j] = (j as f64 - 4.0) * 6.0 + (i as f64 - 4.0) * 2.0;
            }
        }
        let recon = Dct8::new().inverse(&Dct8::new().forward(&residual));
        let mut max_err = 0.0f64;
        for i in 0..64 {
            max_err = max_err.max((recon[i] - residual[i]).abs());
        }
        assert!(max_err < 1.0, "max reconstruction error {max_err}");
    }
}
