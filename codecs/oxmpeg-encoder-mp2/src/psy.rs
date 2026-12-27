//! Simple FFT psychoacoustic model for the Layer II encoder.
//!
//! The reference encoder scores every subband with a fixed SMR table
//! (`fixed_smr`) that ignores the signal entirely.  This model instead
//! measures the signal: a Hann-windowed 1024-point FFT of the frame, energy
//! grouped into 1-Bark bands, the Schroeder spreading function applied across
//! Bark, a uniform masking offset and the absolute threshold of hearing.  The
//! resulting masking threshold is mapped back onto the 32 polyphase subbands
//! and compared with each subband's signal power to produce its SMR.
//!
//! The model works in mean-square units normalized to 16-bit full scale (a
//! full-scale sine measures -3 dB).  A 96 dB SPL assumption converts the ATH
//! into the same units.  Everything is f32 and deterministic.

use crate::filterbank::SBLIMIT;

/// FFT size (power of two).
const FFT_SIZE: usize = 1024;
/// Number of 1-Bark bands covering the audible range.
const NB_BARK: usize = 26;
/// FFT bins per subband: `FFT_SIZE / 64`.
const BINS_PER_SB: usize = FFT_SIZE / 64;
/// Offset of the FFT window inside the 1152-sample frame.
const FFT_OFFSET: usize = (crate::mpa::MPA_FRAME_SIZE - FFT_SIZE) / 2;
/// Uniform masking offset below the spread masker energy, in dB.
const MASK_OFFSET_DB: f32 = 10.0;
/// Decay of the previous frame's threshold (post-masking), linear power.
const TEMPORAL_DECAY: f32 = 0.5;
/// Full-scale sine level assumed for the ATH calibration, dB SPL.
const FULL_SCALE_SPL: f32 = 96.0;
/// SMR clamp, tenths of dB.
const SMR_MIN: i16 = -600;
const SMR_MAX: i16 = 1200;

/// Radix-2 complex FFT with precomputed bit reversal and twiddles.
struct Fft {
    n: usize,
    rev: Vec<u16>,
    tw_re: Vec<f32>,
    tw_im: Vec<f32>,
}

impl Fft {
    fn new(n: usize) -> Self {
        assert!(n.is_power_of_two());
        let bits = n.trailing_zeros();
        let rev = (0..n)
            .map(|i| ((i as u32).reverse_bits() >> (32 - bits)) as u16)
            .collect();
        let mut tw_re = Vec::with_capacity(n / 2);
        let mut tw_im = Vec::with_capacity(n / 2);
        for k in 0..n / 2 {
            let angle = -2.0 * std::f32::consts::PI * k as f32 / n as f32;
            tw_re.push(angle.cos());
            tw_im.push(angle.sin());
        }
        Self {
            n,
            rev,
            tw_re,
            tw_im,
        }
    }

    fn forward(&self, re: &mut [f32], im: &mut [f32]) {
        let n = self.n;
        for i in 0..n {
            let j = self.rev[i] as usize;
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
                    let wr = self.tw_re[k * step];
                    let wi = self.tw_im[k * step];
                    let i = start + k;
                    let j = i + half;
                    let tr = re[j] * wr - im[j] * wi;
                    let ti = re[j] * wi + im[j] * wr;
                    re[j] = re[i] - tr;
                    im[j] = im[i] - ti;
                    re[i] += tr;
                    im[i] += ti;
                }
            }
            len <<= 1;
        }
    }
}

/// Bark of a frequency in Hz.
fn bark(f: f32) -> f32 {
    13.0 * (0.00076 * f).atan() + 3.5 * ((f / 7500.0) * (f / 7500.0)).atan()
}

/// Schroeder spreading function, dB of attenuation at `dz` Bark from the
/// masker.
fn spreading_db(dz: f32) -> f32 {
    let d = dz + 0.474;
    15.81 + 7.5 * d - 17.5 * (d * d + 1.0).sqrt()
}

/// Absolute threshold of hearing, dB SPL, `f` in Hz (Terhardt).
fn ath_db(f: f32) -> f32 {
    let fk = (f / 1000.0).max(0.02);
    3.64 * fk.powf(-0.8) - 6.5 * (-0.6 * (fk - 3.3) * (fk - 3.3)).exp() + 1e-3 * fk.powi(4)
}

/// Per-channel psychoacoustic state: FFT tables plus the previous frame's
/// masking threshold for temporal (post) masking.
pub struct PsyModel {
    fft: Fft,
    window: [f32; FFT_SIZE],
    /// `sum(w[i]^2)` for the window.
    window_power: f32,
    /// Bark band of each FFT bin in `0..=FFT_SIZE/2`.
    bin_bark: [u8; FFT_SIZE / 2 + 1],
    /// Number of FFT bins in each Bark band.
    bins_per_bark: [u16; NB_BARK],
    /// Spreading gain from band `i` to band `j`, linear power.
    spread: [[f32; NB_BARK]; NB_BARK],
    /// Absolute threshold per Bark band, mean-square units.
    ath: [f32; NB_BARK],
    /// Previous frame's masking threshold per subband, per channel.
    prev_thresh: [[f32; SBLIMIT]; 2],
}

impl PsyModel {
    pub fn new(sample_rate: u32) -> Self {
        let mut window = [0.0f32; FFT_SIZE];
        let mut window_power = 0.0;
        for (i, w) in window.iter_mut().enumerate() {
            *w = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / FFT_SIZE as f32).cos();
            window_power += *w * *w;
        }

        let mut bin_bark = [0u8; FFT_SIZE / 2 + 1];
        let mut bins_per_bark = [0u16; NB_BARK];
        for k in 0..=FFT_SIZE / 2 {
            let f = k as f32 * sample_rate as f32 / FFT_SIZE as f32;
            let b = (bark(f) as usize).min(NB_BARK - 1);
            bin_bark[k] = b as u8;
            bins_per_bark[b] += 1;
        }

        let mut spread = [[0.0f32; NB_BARK]; NB_BARK];
        for (i, row) in spread.iter_mut().enumerate() {
            for (j, g) in row.iter_mut().enumerate() {
                *g = 10f32.powf(spreading_db(j as f32 - i as f32) / 10.0);
            }
        }

        let mut ath = [0.0f32; NB_BARK];
        for (b, a) in ath.iter_mut().enumerate() {
            // Center frequency of the Bark band.
            let f = (b as f32 + 0.5) * sample_rate as f32 / 64.0;
            *a = 10f32.powf((ath_db(f) - FULL_SCALE_SPL) / 10.0);
        }

        Self {
            fft: Fft::new(FFT_SIZE),
            window,
            window_power,
            bin_bark,
            bins_per_bark,
            spread,
            ath,
            prev_thresh: [[0.0; SBLIMIT]; 2],
        }
    }

    /// Compute the per-subband SMR of one channel, in tenths of dB.
    ///
    /// `pcm` is the interleaved frame and `ch`/`stride` select the channel.
    pub fn smr(&mut self, ch: usize, pcm: &[i16], stride: usize, sblimit: usize) -> [i16; SBLIMIT] {
        let mut re = [0.0f32; FFT_SIZE];
        let mut im = [0.0f32; FFT_SIZE];
        for i in 0..FFT_SIZE {
            re[i] = pcm[(FFT_OFFSET + i) * stride + ch] as f32 * self.window[i];
        }
        self.fft.forward(&mut re, &mut im);

        // Power per Bark band, normalized to full scale (a full-scale sine is
        // 0.5, i.e. -3 dB) so the ATH calibration below is consistent.  The
        // window energy gives the mean square via Parseval.
        let norm = 1.0 / (FFT_SIZE as f32 * self.window_power * 32768.0 * 32768.0);
        let mut band_energy = [0.0f32; NB_BARK];
        for k in 0..=FFT_SIZE / 2 {
            let p = (re[k] * re[k] + im[k] * im[k]) * norm;
            band_energy[self.bin_bark[k] as usize] += p;
        }

        // Spread the masker energy across Bark bands.
        let mut spread_energy = [0.0f32; NB_BARK];
        for (i, e) in band_energy.iter().enumerate() {
            if *e <= 0.0 {
                continue;
            }
            for (j, s) in spread_energy.iter_mut().enumerate() {
                *s += *e * self.spread[i][j];
            }
        }

        // Masking threshold: offset below the spread energy, floored by ATH.
        let mask_gain = 10f32.powf(-MASK_OFFSET_DB / 10.0);
        let mut threshold = [0.0f32; NB_BARK];
        for b in 0..NB_BARK {
            threshold[b] = (spread_energy[b] * mask_gain).max(self.ath[b]);
        }

        // Per-bin threshold density (band threshold shared over its bins).
        let mut bin_thresh = [0.0f32; FFT_SIZE / 2 + 1];
        for k in 0..=FFT_SIZE / 2 {
            let b = self.bin_bark[k] as usize;
            bin_thresh[k] = threshold[b] / self.bins_per_bark[b] as f32;
        }

        let mut smr = [SMR_MIN; SBLIMIT];
        let mut prev = self.prev_thresh[ch];
        for i in 0..sblimit.min(SBLIMIT) {
            let lo = i * BINS_PER_SB;
            let hi = ((i + 1) * BINS_PER_SB).min(FFT_SIZE / 2 + 1);
            let mut sig = 0.0f32;
            let mut th = 0.0f32;
            for k in lo..hi {
                let p = (re[k] * re[k] + im[k] * im[k]) * norm;
                sig += p;
                th += bin_thresh[k];
            }
            // Post-masking from the previous frame.
            let th_eff = th.max(prev[i] * TEMPORAL_DECAY);
            prev[i] = th;
            let ratio = sig / th_eff.max(1e-30);
            let db = 10.0 * ratio.max(1e-30).log10();
            smr[i] = ((db * 10.0) as i32).clamp(SMR_MIN as i32, SMR_MAX as i32) as i16;
        }
        self.prev_thresh[ch] = prev;
        smr
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Single full-scale-ish sine, amplitude 0.5, at `freq` Hz, one frame.
    fn sine_frame(freq: f32, rate: u32, amp: f32) -> Vec<i16> {
        (0..crate::mpa::MPA_FRAME_SIZE)
            .map(|i| {
                (amp * 32767.0 * (2.0 * std::f32::consts::PI * freq * i as f32 / rate as f32).sin())
                    as i16
            })
            .collect()
    }

    #[test]
    fn fft_matches_naive_dft() {
        let fft = Fft::new(16);
        let mut re = [0.0f32; 16];
        let mut im = [0.0f32; 16];
        for i in 0..16 {
            re[i] = (i as f32 * 0.7).sin() + 0.3;
            im[i] = 0.0;
        }
        let orig = re;
        fft.forward(&mut re, &mut im);
        for k in 0..16 {
            let mut er = 0.0f32;
            let mut ei = 0.0f32;
            for (n, x) in orig.iter().enumerate() {
                let a = -2.0 * std::f32::consts::PI * (k * n) as f32 / 16.0;
                er += x * a.cos();
                ei += x * a.sin();
            }
            assert!((re[k] - er).abs() < 1e-3, "re[{k}] {} vs {er}", re[k]);
            assert!((im[k] - ei).abs() < 1e-3, "im[{k}] {} vs {ei}", im[k]);
        }
    }

    #[test]
    fn sine_smr_peaks_in_its_subband() {
        let mut psy = PsyModel::new(44_100);
        let pcm = sine_frame(1000.0, 44_100, 0.5);
        let smr = psy.smr(0, &pcm, 1, 27);
        // 1 kHz is subband 1000 / (44100/64) = 1.45 -> subband 1.
        let peak = (0..27).max_by_key(|&i| smr[i]).unwrap();
        assert_eq!(peak, 1);
        assert!(smr[1] > 0);
    }

    #[test]
    fn silence_has_no_smr() {
        let mut psy = PsyModel::new(44_100);
        let pcm = vec![0i16; crate::mpa::MPA_FRAME_SIZE];
        let smr = psy.smr(0, &pcm, 1, 27);
        // Only the ATH is left: a zero signal is far below it.
        for (i, &s) in smr.iter().enumerate().take(27) {
            assert!(s < -100, "subband {i} smr {s}");
        }
    }

    #[test]
    fn louder_tone_has_higher_smr() {
        let mut psy = PsyModel::new(44_100);
        // A louder tone is further above its masking threshold.
        let loud = psy.smr(0, &sine_frame(1000.0, 44_100, 0.8), 1, 27);
        let quiet = psy.smr(0, &sine_frame(1000.0, 44_100, 0.05), 1, 27);
        assert!(loud[1] > quiet[1], "loud {} quiet {}", loud[1], quiet[1]);
    }
}
