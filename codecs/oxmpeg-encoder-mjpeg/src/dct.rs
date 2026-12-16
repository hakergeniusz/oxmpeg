//! Forward DCT and quantisation for one 8x8 block.
//!
//! The forward transform is the float JPEG DCT-II:
//! `F(u,v) = C(u)C(v)/4 * sum_{y,x} f(y,x) cos((2x+1)u*pi/16) cos((2y+1)v*pi/16)`
//! with `C(0) = 1/sqrt(2)`, `C(k>0) = 1`, evaluated separably in `f64`.
//! Input samples must already be level-shifted (`sample - 128`).
//! Bit-exactness with FFmpeg's integer FDCT is not a goal (the task permits
//! any accurately decoding transform); accuracy is what matters, so the
//! separable float form is compared against the direct 2D formula in tests.

/// Cosine table `COS[u][x] = cos((2x+1) * u * pi / 16)`.
fn cos_table() -> [[f64; 8]; 8] {
    let mut table = [[0.0; 8]; 8];
    for u in 0..8 {
        for x in 0..8 {
            table[u][x] = ((2 * x + 1) as f64 * u as f64 * std::f64::consts::PI / 16.0).cos();
        }
    }
    table
}

/// Forward DCT-II of a level-shifted 8x8 block, raster order in and out.
pub fn fdct(block: &[f64; 64]) -> [f64; 64] {
    let cos = cos_table();
    // Row transform: tmp[y][u] = sum_x block[y][x] * cos[u][x]
    let mut tmp = [0.0f64; 64];
    for y in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0;
            for x in 0..8 {
                sum += block[y * 8 + x] * cos[u][x];
            }
            tmp[y * 8 + u] = sum;
        }
    }
    // Column transform with the C(u)C(v)/4 normalisation.
    let mut out = [0.0f64; 64];
    for v in 0..8 {
        let cv = if v == 0 {
            std::f64::consts::FRAC_1_SQRT_2
        } else {
            1.0
        };
        for u in 0..8 {
            let cu = if u == 0 {
                std::f64::consts::FRAC_1_SQRT_2
            } else {
                1.0
            };
            let mut sum = 0.0;
            for y in 0..8 {
                sum += tmp[y * 8 + u] * cos[v][y];
            }
            out[v * 8 + u] = cu * cv / 4.0 * sum;
        }
    }
    out
}

/// Quantise DCT coefficients: round-to-nearest division by `quant`
/// (raster order), clamped to [-1023, 1023].
///
/// The clamp mirrors FFmpeg's MJPEG limits (`s->min_qcoeff = -1023`,
/// `s->max_qcoeff = 1023` in mjpegenc.c): AC magnitude categories in the
/// standard Huffman tables stop at 10, and a clamped DC keeps DC
/// differences within category 11.
pub fn quantize(coeffs: &[f64; 64], quant: &[u8; 64]) -> [i32; 64] {
    let mut out = [0i32; 64];
    for i in 0..64 {
        let q = f64::from(quant[i].max(1));
        out[i] = (coeffs[i] / q).round().clamp(-1023.0, 1023.0) as i32;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Direct 2D DCT-II definition, independent of the separable evaluation.
    fn reference_fdct(block: &[f64; 64]) -> [f64; 64] {
        let mut out = [0.0f64; 64];
        for v in 0..8 {
            for u in 0..8 {
                let cu = if u == 0 { 1.0 / 2f64.sqrt() } else { 1.0 };
                let cv = if v == 0 { 1.0 / 2f64.sqrt() } else { 1.0 };
                let mut sum = 0.0;
                for y in 0..8 {
                    for x in 0..8 {
                        sum += block[y * 8 + x]
                            * ((2 * x + 1) as f64 * u as f64 * std::f64::consts::PI / 16.0).cos()
                            * ((2 * y + 1) as f64 * v as f64 * std::f64::consts::PI / 16.0).cos();
                    }
                }
                out[v * 8 + u] = cu * cv / 4.0 * sum;
            }
        }
        out
    }

    fn sample_block(seed: u32) -> [f64; 64] {
        let mut state = seed;
        let mut block = [0.0f64; 64];
        for v in block.iter_mut() {
            // xorshift32, deterministic without external crates.
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            *v = (state % 255) as f64 - 127.0;
        }
        block
    }

    #[test]
    fn fdct_matches_direct_reference() {
        for seed in [1u32, 42, 0xdead_beef, 12345] {
            let block = sample_block(seed);
            let got = fdct(&block);
            let want = reference_fdct(&block);
            for i in 0..64 {
                assert!(
                    (got[i] - want[i]).abs() < 1e-9,
                    "seed {seed} coeff {i}: {} vs {}",
                    got[i],
                    want[i]
                );
            }
        }
    }

    #[test]
    fn fdct_of_constant_block_is_dc_only() {
        let block = [8.0f64; 64];
        let out = fdct(&block);
        // F(0,0) = 64 * 8 / 8 = 64; every AC coefficient is zero.
        assert!((out[0] - 64.0).abs() < 1e-9);
        for &c in &out[1..] {
            assert!(c.abs() < 1e-9);
        }
    }

    #[test]
    fn fdct_of_zero_block_is_zero() {
        assert!(fdct(&[0.0; 64]).iter().all(|&c| c == 0.0));
    }

    #[test]
    fn quantize_rounds_and_clamps() {
        let mut coeffs = [0.0f64; 64];
        let quant = [10u8; 64];
        coeffs[0] = 25.0; // 2.5 -> 3 (round half away from zero)
        coeffs[1] = -25.0; // -2.5 -> -3
        coeffs[2] = 24.0; // 2.4 -> 2
        coeffs[3] = 1.0e9; // clamped
        coeffs[4] = -1.0e9;
        let q = quantize(&coeffs, &quant);
        assert_eq!(q[0], 3);
        assert_eq!(q[1], -3);
        assert_eq!(q[2], 2);
        assert_eq!(q[3], 1023);
        assert_eq!(q[4], -1023);
    }
}
