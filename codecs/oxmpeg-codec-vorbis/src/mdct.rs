//! Inverse MDCT used by the Vorbis decoder.
//!
//! FFmpeg initialises its `av_tx` MDCT for Vorbis with `scale = -1`.  For an
//! input of length `n` that produces the middle `n` samples of the
//! `2n`-point IMDCT, with no normalisation:
//!
//! ```text
//! out[j] = sum_k in[k] * cos(pi/n * (n + j + 0.5) * (k + 0.5)),  j = 0..n
//! ```
//!
//! which is computed here through a `2n`-point inverse FFT:
//!
//! ```text
//! G[k]   = (-1)^k in[k] e^{i pi k / (2n)}
//! S[j]   = sum_k G[k] e^{2 pi i j k / (2n)}
//! out[j] = Re{ e^{i theta_j / 2} S[j] },  theta_j = pi + pi (j + 0.5) / n
//! ```
//!
//! The transform runs in `f64` and rounds to `f32` once at the end, so its
//! error is at the last-bit level of FFmpeg's all-`f32` implementation.

use std::f64::consts::PI;

/// Radix-2 inverse FFT (kernel `e^{+2 pi i j k / n}`, unnormalised).
fn fft_inverse(re: &mut [f64], im: &mut [f64], tw_re: &[f64], tw_im: &[f64]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two());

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

    let mut len = 2;
    while len <= n {
        let half = len / 2;
        let step = n / len;
        for start in (0..n).step_by(len) {
            for k in 0..half {
                let (wr, wi) = (tw_re[k * step], tw_im[k * step]);
                let (ar, ai) = (re[start + k], im[start + k]);
                let (br, bi) = (re[start + k + half], im[start + k + half]);
                let tr = br * wr - bi * wi;
                let ti = br * wi + bi * wr;
                re[start + k] = ar + tr;
                im[start + k] = ai + ti;
                re[start + k + half] = ar - tr;
                im[start + k + half] = ai - ti;
            }
        }
        len <<= 1;
    }
}

/// Reusable IMDCT of a fixed length `n` (a power of two).
pub struct Imdct {
    n: usize,
    re: Vec<f64>,
    im: Vec<f64>,
    tw_re: Vec<f64>,
    tw_im: Vec<f64>,
}

impl Imdct {
    pub fn new(n: usize) -> Self {
        assert!(
            n.is_power_of_two() && n >= 4,
            "IMDCT length must be a power of two"
        );
        let m = 2 * n;
        let mut tw_re = Vec::with_capacity(m / 2);
        let mut tw_im = Vec::with_capacity(m / 2);
        for k in 0..m / 2 {
            let angle = 2.0 * PI * k as f64 / m as f64;
            let (s, c) = angle.sin_cos();
            tw_re.push(c);
            tw_im.push(s);
        }
        Self {
            n,
            re: vec![0.0; m],
            im: vec![0.0; m],
            tw_re,
            tw_im,
        }
    }

    /// Compute the middle-half IMDCT of `input` into `out` (both length `n`).
    pub fn transform(&mut self, input: &[f32], out: &mut [f32]) {
        let n = self.n;
        debug_assert_eq!(input.len(), n);
        debug_assert_eq!(out.len(), n);

        for (k, &x) in input.iter().enumerate() {
            let angle = PI * k as f64 / (2.0 * n as f64);
            let (s, c) = angle.sin_cos();
            let x = if k & 1 == 0 { x as f64 } else { -(x as f64) };
            self.re[k] = x * c;
            self.im[k] = x * s;
        }
        for v in self.re[n..2 * n].iter_mut() {
            *v = 0.0;
        }
        for v in self.im[n..2 * n].iter_mut() {
            *v = 0.0;
        }

        fft_inverse(&mut self.re, &mut self.im, &self.tw_re, &self.tw_im);

        for (j, o) in out.iter_mut().enumerate() {
            let theta2 = PI / 2.0 + PI * (j as f64 + 0.5) / (2.0 * n as f64);
            let (s, c) = theta2.sin_cos();
            *o = (c * self.re[j] - s * self.im[j]) as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Naive O(n^2) reference of the middle-half IMDCT.
    fn naive(input: &[f32], out: &mut [f32]) {
        let n = input.len();
        for (j, o) in out.iter_mut().enumerate() {
            let mut sum = 0.0f64;
            for (k, &x) in input.iter().enumerate() {
                let angle = PI / n as f64 * (n as f64 + j as f64 + 0.5) * (k as f64 + 0.5);
                sum += x as f64 * angle.cos();
            }
            *o = sum as f32;
        }
    }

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

    #[test]
    fn matches_naive_reference() {
        for &n in &[16usize, 256, 1024, 4096] {
            let input = pseudo_random(n, 42 + n as u64);
            let mut want = vec![0.0f32; n];
            naive(&input, &mut want);
            let mut got = vec![0.0f32; n];
            Imdct::new(n).transform(&input, &mut got);
            let max_err = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-4, "n={n}: max error {max_err}");
        }
    }
}
