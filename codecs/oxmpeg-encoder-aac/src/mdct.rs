//! Forward MDCT of length 1024/128, matching FFmpeg's `av_tx` float MDCT
//! forward transform with `scale = 32768`.
//!
//! FFmpeg's forward MDCT (`libavutil/tx_template.c`, `ff_tx_mdct_naive_fwd`)
//! computes
//!
//! ```text
//! out[k] = scale * sum_{j<2n} in[j] * cos(pi/(4n) * (2j+1+n) * (2k+1))
//! ```
//!
//! and the `av_tx` FFT path was verified to match that reference.  This
//! module evaluates the same sum against a precomputed cosine basis, which is
//! exact (f64 accumulation) if not yet fast; M2 replaces it with FFmpeg's
//! FFT-based `ff_tx_mdct_fwd` port for speed.
//!
//! The transform is the exact transpose of the decoder's IMDCT up to the
//! `32768` scale, which the unit tests pin against
//! `oxmpeg_codec_aac::imdct` (the verified decoder transform).

use std::sync::OnceLock;

use std::f64::consts::PI;

/// Scale applied by the AAC encoder's MDCT (`av_tx_init` with `32768`).
pub const MDCT_SCALE: f64 = 32768.0;

/// Longest transform length the basis cache supports.
const MAX_MDCT: usize = 1024;

/// Cosine basis for length `n`: `n` rows of `2n` entries.
fn basis(n: usize) -> &'static [f32] {
    static CACHE: OnceLock<[Option<&'static [f32]>; 2]> = OnceLock::new();
    let cache = CACHE.get_or_init(|| {
        let make = |n: usize| -> &'static [f32] {
            let mut b = vec![0.0f32; n * 2 * n];
            for k in 0..n {
                for j in 0..2 * n {
                    let a = (2 * j + 1 + n) * (2 * k + 1);
                    b[k * 2 * n + j] = (a as f64 * PI / (4.0 * n as f64)).cos() as f32;
                }
            }
            Box::leak(b.into_boxed_slice())
        };
        [Some(make(128)), Some(make(1024))]
    });
    let slot = match n {
        128 => &cache[0],
        1024 => &cache[1],
        _ => panic!("unsupported MDCT length {n}"),
    };
    slot.expect("basis populated")
}

/// Forward MDCT: `out[k] = 32768 * sum_j in[j] * cos(pi/4n (2j+1+n)(2k+1))`.
///
/// `input` must hold `2 * out.len()` samples; `n` must be 128 or 1024.
pub fn mdct(input: &[f32], out: &mut [f32]) {
    let n = out.len();
    assert_eq!(input.len(), 2 * n);
    assert!(
        n.is_power_of_two() && (4..=MAX_MDCT).contains(&n),
        "unsupported MDCT length {n}"
    );
    let basis = basis(n);
    for (k, o) in out.iter_mut().enumerate() {
        let row = &basis[k * 2 * n..(k + 1) * 2 * n];
        let mut acc = 0.0f64;
        for (&b, &x) in row.iter().zip(input) {
            acc += b as f64 * x as f64;
        }
        *o = (acc * MDCT_SCALE) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_codec_aac::imdct::imdct;

    /// Deterministic pseudo-random signal in [-1, 1].
    fn pseudo_random(len: usize, seed: u64) -> Vec<f32> {
        let mut v = seed;
        (0..len)
            .map(|_| {
                v = v
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((v >> 33) as f64 / (1u64 << 31) as f64 - 1.0) as f32
            })
            .collect()
    }

    /// The forward MDCT must be the exact transpose of the verified IMDCT.
    ///
    /// The decoder's middle-half IMDCT matrix `I` satisfies, for the
    /// encoder's 32768 scale,
    ///
    /// ```text
    /// imdct(mdct(x))[j] = -(x[j + n/2] - x[n/2 - 1 - j]) / 2   (j <  n/2)
    /// imdct(mdct(x))[j] = -(x[j + n/2] + x[5n/2 - 1 - j]) / 2  (j >= n/2)
    /// ```
    ///
    /// which pins both the transform and its scale elementwise.
    fn check_composition(n: usize) {
        let x = pseudo_random(2 * n, 99 + n as u64);
        let mut spec = vec![0.0f32; n];
        mdct(&x, &mut spec);
        let mut y = vec![0.0f32; n];
        imdct(&spec, &mut y);
        let mut max_err = 0.0f32;
        for j in 0..n {
            let want = if j < n / 2 {
                -0.5 * (x[j + n / 2] - x[n / 2 - 1 - j])
            } else {
                -0.5 * (x[j + n / 2] + x[5 * n / 2 - 1 - j])
            };
            max_err = max_err.max((y[j] - want).abs());
        }
        println!("n={n}: max composition error {max_err:.3e}");
        assert!(max_err < 1e-3, "n={n}: composition error {max_err}");
    }

    #[test]
    fn composition_with_imdct_1024() {
        check_composition(1024);
    }

    #[test]
    fn composition_with_imdct_128() {
        check_composition(128);
    }

    #[test]
    fn matches_naive_forward() {
        for n in [128usize, 1024] {
            let x = pseudo_random(2 * n, 5);
            let mut got = vec![0.0f32; n];
            mdct(&x, &mut got);
            let mut max_err = 0.0f64;
            for (k, &g) in got.iter().enumerate() {
                let mut sum = 0.0f64;
                for (j, &v) in x.iter().enumerate() {
                    let a = (2 * j + 1 + n) * (2 * k + 1);
                    sum += v as f64 * (a as f64 * PI / (4.0 * n as f64)).cos();
                }
                let want = sum * MDCT_SCALE;
                max_err = max_err.max((g as f64 - want).abs());
            }
            println!("n={n}: max abs error vs naive {max_err:.3e}");
            // The basis is cached as f32; outputs are O(1e6) for this input.
            assert!(max_err < 1.0, "n={n}: max error {max_err}");
        }
    }
}
