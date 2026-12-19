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

/// A separable forward/inverse transform pair of `N` points, derived from
/// one of the specification's inverse DCT stages.
pub(crate) struct Dct<const N: usize> {
    /// 1D inverse DCT matrix, `basis[i][k]`.
    basis: [[f64; N]; N],
    /// Squared norm of each 1D basis vector.
    norm: [f64; N],
    /// Gain of the integer inverse pipeline the forward inverts.
    scale: f64,
}

impl<const N: usize> Dct<N> {
    /// Build the transform from its 1D inverse stage. Cheap: `N` evaluations
    /// of the butterfly.
    fn build(one_d: fn(&mut [i32], usize), scale: f64) -> Self {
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
        Self { basis, norm, scale }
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
        // tmp = B^T R^T B
        let mut tmp = [0.0f64; 256];
        for k1 in 0..N {
            for k2 in 0..N {
                let mut sum = 0.0;
                for i in 0..N {
                    for j in 0..N {
                        sum += self.basis[i][k1] * residual[j * N + i] * self.basis[j][k2];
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
                out[k1 * N + k2] = self.scale * tmp[k1 * N + k2] / (self.norm[k1] * self.norm[k2]);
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
                        sum += coeff[k1 * N + k2] * self.basis[i][k1] * self.basis[j][k2];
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
        Self::build(inv_dct8, 32.0)
    }
}

impl Dct16 {
    /// Build the 16x16 transform (intermediate shift 2, so scale 64).
    pub(crate) fn new() -> Self {
        Self::build(inv_dct16, 64.0)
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
            assert!((dct.basis[i][0] - 181.0 / 256.0).abs() < 1e-3);
        }
        let dct = Dct8::new();
        for i in 0..8 {
            assert!((dct.basis[i][0] - 181.0 / 256.0).abs() < 1e-3);
        }
    }

    /// Every basis vector is close to orthogonal to the others: the forward
    /// transform is a good least-squares inverse.
    #[test]
    fn basis_is_nearly_orthogonal() {
        let dct = Dct16::new();
        for k1 in 0..16 {
            for k2 in 0..16 {
                let dot: f64 = (0..16).map(|i| dct.basis[i][k1] * dct.basis[i][k2]).sum();
                let expected = if k1 == k2 { dct.norm[k1] } else { 0.0 };
                assert!(
                    (dot - expected).abs() < 0.02 * dct.norm[k1].max(dct.norm[k2]),
                    "k1={k1} k2={k2} dot={dot} expected={expected}"
                );
            }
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
