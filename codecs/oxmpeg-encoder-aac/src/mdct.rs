//! Forward MDCT of length 1024/128, matching FFmpeg's `av_tx` float MDCT
//! forward transform with `scale = 32768`.
//!
//! FFmpeg's forward MDCT (`libavutil/tx_template.c`, `ff_tx_mdct_fwd`)
//! computes
//!
//! ```text
//! out[k] = scale * sum_{j<2n} in[j] * cos(pi/(4n) * (2j+1+n) * (2k+1))
//! ```
//!
//! through the same decomposition as the inverse: fold the `2n` input
//! samples into `n/2` complex values, pre-twiddle, run one complex FFT of
//! size `n/2`, post-twiddle and unfold.  The twiddle table is
//! `exp[i] = sqrt(scale) * e^{i pi/2 (i + 1/8) / (n/2)}`, applied once
//! before and once after the FFT, which reproduces the `scale` factor of the
//! naive sum exactly.
//!
//! The transform is the exact transpose of the decoder's IMDCT up to the
//! `32768` scale, which the unit tests pin against
//! `oxmpeg_codec_aac::imdct` (the verified decoder transform).

use std::sync::OnceLock;

use std::f64::consts::PI;

/// Scale applied by the AAC encoder's MDCT (`av_tx_init` with `32768`).
pub const MDCT_SCALE: f64 = 32768.0;

/// Longest transform length the fixed stack scratch supports.
const MAX_MDCT: usize = 1024;

/// Longest complex FFT length in the MDCT decomposition (`n / 2`).
const MAX_FFT: usize = MAX_MDCT / 2;

/// Twiddle table for a forward FFT of length [`MAX_FFT`]:
/// `table[2j] + i table[2j+1] = e^{-2 pi i j / MAX_FFT}`.
fn twiddles() -> &'static [f64] {
    static TABLE: OnceLock<Box<[f64]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = vec![0.0f64; 2 * MAX_FFT];
        for j in 0..MAX_FFT {
            let angle = -2.0 * PI * j as f64 / MAX_FFT as f64;
            let (sin, cos) = angle.sin_cos();
            t[2 * j] = cos;
            t[2 * j + 1] = sin;
        }
        t.into_boxed_slice()
    })
}

/// In-place radix-2 complex FFT, forward sign (`e^{-2 pi i k s / N}`) and
/// unnormalised.  This plays the role of the sub-transform FFmpeg's
/// `ff_tx_mdct_fwd` initialises with `inv = 0` (`libavutil/tx_template.c`).
fn fft_forward(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    debug_assert_eq!(im.len(), n);
    debug_assert!(n.is_power_of_two() && n <= MAX_FFT);

    // Bit-reversal permutation.
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    // Butterfly stages, twiddles from the shared table at stride MAX_FFT/len.
    let tw = twiddles();
    let mut len = 2;
    while len <= n {
        let half = len / 2;
        let stride = MAX_FFT / len;
        for start in (0..n).step_by(len) {
            for k in 0..half {
                let t = 2 * k * stride;
                let (tw_re, tw_im) = (tw[t], tw[t + 1]);
                let (ar, ai) = (re[start + k], im[start + k]);
                let (br, bi) = (re[start + k + half], im[start + k + half]);
                let tr = br * tw_re - bi * tw_im;
                let ti = br * tw_im + bi * tw_re;
                re[start + k] = ar + tr;
                im[start + k] = ai + ti;
                re[start + k + half] = ar - tr;
                im[start + k + half] = ai - ti;
            }
        }
        len <<= 1;
    }
}

/// Twiddle factors for length `n`: `exp[i] = sqrt(32768) * e^{i pi/2 (i + 1/8) / (n/2)}`
/// (`ff_tx_mdct_gen_exp` with `scale = 32768 > 0`).
fn exp_table(n: usize) -> &'static [f64] {
    static CACHE: OnceLock<[Option<&'static [f64]>; 2]> = OnceLock::new();
    let cache = CACHE.get_or_init(|| {
        let make = |n: usize| -> &'static [f64] {
            let m = n / 2;
            let scale = MDCT_SCALE.sqrt();
            let mut t = vec![0.0f64; 2 * m];
            for i in 0..m {
                let alpha = std::f64::consts::FRAC_PI_2 * (i as f64 + 0.125) / m as f64;
                let (sin, cos) = alpha.sin_cos();
                t[2 * i] = cos * scale;
                t[2 * i + 1] = sin * scale;
            }
            Box::leak(t.into_boxed_slice())
        };
        [Some(make(128)), Some(make(1024))]
    });
    let slot = match n {
        128 => &cache[0],
        1024 => &cache[1],
        _ => panic!("unsupported MDCT length {n}"),
    };
    slot.expect("exp table populated")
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
    let m = n / 2;
    let h = n / 4;
    let exp = exp_table(n);

    let mut re = [0.0f64; MAX_FFT];
    let mut im = [0.0f64; MAX_FFT];

    // Fold the 2n real samples into m complex ones and pre-twiddle
    // (`ff_tx_mdct_fwd`'s folding loop; FOLD(a, b) is a + b for floats).
    for i in 0..m {
        let k = 2 * i;
        let (tr, ti) = if k < m {
            (
                -input[m + k] as f64 + input[m - 1 - k] as f64,
                -input[3 * m + k] as f64 - input[3 * m - 1 - k] as f64,
            )
        } else {
            (
                -input[m + k] as f64 - input[5 * m - 1 - k] as f64,
                input[k - m] as f64 - input[3 * m - 1 - k] as f64,
            )
        };
        let (er, ei) = (exp[2 * i], exp[2 * i + 1]);
        // FFmpeg's CMUL(z.im, z.re, ...) stores the swapped complex product.
        re[i] = tr * ei + ti * er;
        im[i] = tr * er - ti * ei;
    }

    fft_forward(&mut re[..m], &mut im[..m]);

    // Post-twiddle and unfold: bin q feeds out[2q] and out[n-1-2q].
    for i in 0..h {
        let i0 = h + i;
        let i1 = h - i - 1;
        let (s0r, s0i) = (re[i0], im[i0]);
        let (s1r, s1i) = (re[i1], im[i1]);
        let (e0r, e0i) = (exp[2 * i0], exp[2 * i0 + 1]);
        let (e1r, e1i) = (exp[2 * i1], exp[2 * i1 + 1]);
        out[2 * i1 + 1] = (s0r * e0i - s0i * e0r) as f32;
        out[2 * i0] = (s0r * e0r + s0i * e0i) as f32;
        out[2 * i0 + 1] = (s1r * e1i - s1i * e1r) as f32;
        out[2 * i1] = (s1r * e1r + s1i * e1i) as f32;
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

    /// Naive O(n^2) cosine-basis MDCT, kept as the reference for tests.
    fn mdct_naive(input: &[f32], out: &mut [f32]) {
        let n = out.len();
        for (k, o) in out.iter_mut().enumerate() {
            let mut acc = 0.0f64;
            for (j, &x) in input.iter().enumerate() {
                let a = (2 * j + 1 + n) * (2 * k + 1);
                acc += x as f64 * (a as f64 * PI / (4.0 * n as f64)).cos();
            }
            *o = (acc * MDCT_SCALE) as f32;
        }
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
            for (name, x) in [
                ("zero", vec![0.0f32; 2 * n]),
                ("random", pseudo_random(2 * n, 5 + n as u64)),
            ] {
                let mut got = vec![0.0f32; n];
                mdct(&x, &mut got);
                let mut want = vec![0.0f32; n];
                mdct_naive(&x, &mut want);
                let max_err = got
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                println!("n={n} {name}: max abs error vs naive {max_err:.3e}");
                assert!(max_err < 1.0, "n={n} {name}: max error {max_err}");
            }
        }
    }
}
