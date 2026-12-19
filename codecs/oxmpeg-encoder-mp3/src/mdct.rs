//! 18-point MDCT for Layer III long blocks.
//!
//! The transform is the exact pair of ISO 11172-3: the encoder applies the
//! 36-sample sine window and
//! `X[k] = sum_i x[i] * cos(pi/72 * (2i + 19) * (2k + 1))`,
//! the decoder applies the transposed matrix and the same window before the
//! overlap-add.  A direct matrix multiply is used: it is small (18x36) and
//! keeps the transform obviously correct.

/// Number of spectral lines per band and granule (`N`).
pub const MDCT_SIZE: usize = 18;

/// Number of windowed input samples per granule (`2N`).
pub const MDCT_INPUT: usize = 36;

/// The MDCT matrix and long-block window.
pub struct Mdct {
    /// `cos[pi/72 * (2i + 19) * (2k + 1)]`, `[k][i]`.
    cos: [[f64; MDCT_INPUT]; MDCT_SIZE],
    /// Long-block sine window `sin(pi/36 * (i + 0.5))`.
    win: [f64; MDCT_INPUT],
}

impl Default for Mdct {
    fn default() -> Self {
        Self::new()
    }
}

impl Mdct {
    pub fn new() -> Self {
        let mut cos = [[0.0; MDCT_INPUT]; MDCT_SIZE];
        for (k, row) in cos.iter_mut().enumerate() {
            for (i, c) in row.iter_mut().enumerate() {
                *c = (std::f64::consts::PI / 72.0
                    * (2.0 * i as f64 + 19.0)
                    * (2.0 * k as f64 + 1.0))
                    .cos();
            }
        }
        let mut win = [0.0; MDCT_INPUT];
        for (i, w) in win.iter_mut().enumerate() {
            *w = (std::f64::consts::PI / 36.0 * (i as f64 + 0.5)).sin();
        }
        Self { cos, win }
    }

    /// Transform one granule of one band: `prev` and `cur` are the previous
    /// and current 18 subband samples; `out` receives the 18 spectral lines.
    pub fn process(
        &self,
        prev: &[f64; MDCT_SIZE],
        cur: &[f64; MDCT_SIZE],
        out: &mut [f64; MDCT_SIZE],
    ) {
        let mut x = [0.0; MDCT_INPUT];
        for i in 0..MDCT_SIZE {
            x[i] = prev[i] * self.win[i];
            x[MDCT_SIZE + i] = cur[i] * self.win[MDCT_SIZE + i];
        }
        for (k, o) in out.iter_mut().enumerate() {
            let mut sum = 0.0;
            for i in 0..MDCT_INPUT {
                sum += x[i] * self.cos[k][i];
            }
            *o = sum;
        }
    }

    /// Transposed transform with the synthesis window, for tests.
    #[cfg(test)]
    pub fn inverse(&self, input: &[f64; MDCT_SIZE]) -> [f64; MDCT_INPUT] {
        let mut out = [0.0; MDCT_INPUT];
        for (i, o) in out.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (k, x) in input.iter().enumerate() {
                sum += x * self.cos[k][i];
            }
            *o = sum * self.win[i];
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_is_a_sine_and_squares_to_one() {
        let m = Mdct::new();
        for i in 0..18 {
            let s = m.win[i].powi(2) + m.win[i + 18].powi(2);
            assert!((s - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn tdac_reconstruction_is_perfect_up_to_the_mdct_gain() {
        let m = Mdct::new();
        // A smooth "subband signal" of four granules.
        let sig: Vec<[f64; 18]> = (0..4)
            .map(|g| {
                let mut v = [0.0; 18];
                for (i, s) in v.iter_mut().enumerate() {
                    *s = ((g * 18 + i) as f64 * 0.13).sin()
                        + 0.3 * ((g * 18 + i) as f64 * 0.41).cos();
                }
                v
            })
            .collect();
        let mut prev = [0.0; 18];
        let mut imdct_prev = [0.0; 36];
        for g in 0..4 {
            let mut lines = [0.0; 18];
            m.process(&prev, &sig[g], &mut lines);
            prev = sig[g];
            let imdct = m.inverse(&lines);
            // Overlap-add: first half with the previous granule's second half.
            // TDAC reconstructs the *previous* segment (one granule delay), so
            // granule 0 only reconstructs zeros.
            for i in 0..18 {
                let recon = imdct[i] + imdct_prev[18 + i];
                let expected = if g == 0 { 0.0 } else { 9.0 * sig[g - 1][i] };
                assert!(
                    (recon - expected).abs() < 1e-9,
                    "g {g} i {i}: {recon} vs {expected}"
                );
            }
            imdct_prev = imdct;
        }
    }
}
