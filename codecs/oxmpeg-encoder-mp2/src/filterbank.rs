//! Polyphase analysis filterbank and its 32-point IDCT.
//!
//! Direct port of `filter()` and `idct32()` in FFmpeg's
//! `libavcodec/mpegaudioenc.c` (LGPL-2.1-or-later), keeping the fixed-point
//! arithmetic of the reference: `FRAC_BITS` 15 for the samples and DCT,
//! `WFRAC_BITS` 14 for the window.

use crate::tables::{BITINV32, COSTAB32, ENWINDOW};

/// Number of subbands (`SBLIMIT`).
pub const SBLIMIT: usize = 32;

/// `SAMPLES_BUF_SIZE` in the reference.
const SAMPLES_BUF_SIZE: usize = 4096;

/// `FRAC_BITS`: fractional bits for sb_samples and dct.
const FRAC_BITS: u32 = 15;
/// `WFRAC_BITS`: fractional bits for the window.
const WFRAC_BITS: u32 = 14;
/// `WSHIFT`: right shift from window to sample precision.
const WSHIFT: u32 = WFRAC_BITS + 15 - FRAC_BITS;
/// `P`: precision of the fixed-point scalefactor multiply.
pub const P: u32 = 15;

/// `MUL(a, b)`: fixed-point multiply with rounding-free truncation.
#[inline]
fn mul(a: i32, b: i32) -> i32 {
    ((a as i64 * b as i64) >> FRAC_BITS) as i32
}

/// `FIX(M_SQRT2 * 0.5)` from the reference: truncating C cast of the double.
const SQRT2_HALF: i32 = (std::f64::consts::SQRT_2 * 0.5 * (1 << FRAC_BITS) as f64) as i32;

/// 32-point IDCT of the reference (`idct32`), without the 1/sqrt(2) zero
/// scaling.  `out` receives the bit-reversed result.
fn idct32(out: &mut [i32; SBLIMIT], tab_in: &mut [i32; SBLIMIT]) {
    let mut tab = *tab_in;

    for j in (3..32).rev().step_by(2) {
        tab[j] += tab[j - 2];
    }

    let mut t = 30usize;
    while t != 2 {
        tab[t] += tab[t - 4];
        tab[t + 1] += tab[t + 1 - 4];
        t -= 4;
    }

    let mut t = 28usize;
    while t != 4 {
        tab[t] += tab[t - 8];
        tab[t + 1] += tab[t + 1 - 8];
        tab[t + 2] += tab[t + 2 - 8];
        tab[t + 3] += tab[t + 3 - 8];
        t -= 8;
    }

    let mut base = 0usize;
    while base != 32 {
        tab[base + 3] = -tab[base + 3];
        tab[base + 6] = -tab[base + 6];
        tab[base + 11] = -tab[base + 11];
        tab[base + 12] = -tab[base + 12];
        tab[base + 13] = -tab[base + 13];
        tab[base + 15] = -tab[base + 15];
        base += 16;
    }

    let mut xp = 0usize;
    for t in 0..8 {
        let x3 = mul(tab[t + 16], SQRT2_HALF);
        let x4 = tab[t] - x3;
        let x3 = tab[t] + x3;

        let x2 = mul(-(tab[t + 24].wrapping_add(tab[t + 8])), SQRT2_HALF);
        let x1 = mul(tab[t + 8] - x2, COSTAB32[xp]);
        let x2 = mul(tab[t + 8] + x2, COSTAB32[xp + 1]);

        tab[t] = x3 + x1;
        tab[t + 8] = x4 - x2;
        tab[t + 16] = x4 + x2;
        tab[t + 24] = x3 - x1;
    }

    xp += 2;
    for t in 0..4 {
        let xr = mul(tab[t + 28], COSTAB32[xp]);
        tab[t + 28] = tab[t] - xr;
        tab[t] += xr;

        let xr = mul(tab[t + 4], COSTAB32[xp + 1]);
        tab[t + 4] = tab[t + 24] - xr;
        tab[t + 24] += xr;

        let xr = mul(tab[t + 20], COSTAB32[xp + 2]);
        tab[t + 20] = tab[t + 8] - xr;
        tab[t + 8] += xr;

        let xr = mul(tab[t + 12], COSTAB32[xp + 3]);
        tab[t + 12] = tab[t + 16] - xr;
        tab[t + 16] += xr;
    }
    xp += 4;

    for i in 0..4 {
        let xr = mul(tab[30 - i * 4], COSTAB32[xp]);
        tab[30 - i * 4] = tab[i * 4] - xr;
        tab[i * 4] += xr;

        let xr = mul(tab[2 + i * 4], COSTAB32[xp + 1]);
        tab[2 + i * 4] = tab[28 - i * 4] - xr;
        tab[28 - i * 4] += xr;

        let xr = mul(tab[31 - i * 4], COSTAB32[xp]);
        tab[31 - i * 4] = tab[1 + i * 4] - xr;
        tab[1 + i * 4] += xr;

        let xr = mul(tab[3 + i * 4], COSTAB32[xp + 1]);
        tab[3 + i * 4] = tab[29 - i * 4] - xr;
        tab[29 - i * 4] += xr;
        xp += 2;
    }

    // t walks down from 30 by 2 while t1 walks up from 1 by 2.
    for n in 0..16 {
        let t = 30 - 2 * n;
        let t1 = 1 + 2 * n;
        let xr = mul(tab[t1], COSTAB32[xp]);
        tab[t1] = tab[t] - xr;
        tab[t] += xr;
        xp += 1;
    }

    for i in 0..32 {
        out[i] = tab[BITINV32[i]];
    }
}

/// Analysis filterbank state of one MPA encoder.
pub struct AnalysisFilter {
    /// `filter_bank`, built from the half window.
    filter_bank: [i16; 512],
    /// Per-channel sample history (`samples_buf`).
    samples_buf: [[i16; SAMPLES_BUF_SIZE]; 2],
    /// Per-channel write offset (`samples_offset`).
    samples_offset: [i32; 2],
}

impl Default for AnalysisFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl AnalysisFilter {
    /// Build the filter bank from the half window, exactly like `mpa_encode_init`.
    pub fn new() -> Self {
        let mut filter_bank = [0i16; 512];
        for i in 0..257 {
            let mut v = ENWINDOW[i];
            v = (v + (1 << (16 - WFRAC_BITS - 1))) >> (16 - WFRAC_BITS);
            filter_bank[i] = v as i16;
            if (i & 63) != 0 {
                v = -v;
            }
            if i != 0 {
                filter_bank[512 - i] = v as i16;
            }
        }
        Self {
            filter_bank,
            samples_buf: [[0; SAMPLES_BUF_SIZE]; 2],
            samples_offset: [0; 2],
        }
    }

    /// Run 1152 interleaved samples of one channel through the filterbank.
    ///
    /// `samples` starts at the channel's first sample and `incr` is the
    /// interleaving stride (channel count).  The 36 groups of 32 subband
    /// samples are written to `sb_samples[block][slot][subband]`, matching
    /// `s->sb_samples[ch][3][12][SBLIMIT]`.
    pub fn filter(
        &mut self,
        ch: usize,
        samples: &[i16],
        incr: usize,
        sb_samples: &mut [[[i32; SBLIMIT]; 12]; 3],
    ) {
        let mut offset = self.samples_offset[ch];
        let mut tmp = [0i32; 64];
        let mut tmp1 = [0i32; 32];
        let mut pos = 0usize;
        for j in 0..36 {
            // 32 samples at once
            for i in 0..32 {
                self.samples_buf[ch][offset as usize + (31 - i)] = samples[pos];
                pos += incr;
            }

            // filter
            for i in 0..64 {
                let p = offset as usize + i;
                let q = i;
                let mut sum = (self.samples_buf[ch][p] as i32) * (self.filter_bank[q] as i32);
                sum += (self.samples_buf[ch][p + 64] as i32) * (self.filter_bank[q + 64] as i32);
                sum += (self.samples_buf[ch][p + 128] as i32) * (self.filter_bank[q + 128] as i32);
                sum += (self.samples_buf[ch][p + 192] as i32) * (self.filter_bank[q + 192] as i32);
                sum += (self.samples_buf[ch][p + 256] as i32) * (self.filter_bank[q + 256] as i32);
                sum += (self.samples_buf[ch][p + 320] as i32) * (self.filter_bank[q + 320] as i32);
                sum += (self.samples_buf[ch][p + 384] as i32) * (self.filter_bank[q + 384] as i32);
                sum += (self.samples_buf[ch][p + 448] as i32) * (self.filter_bank[q + 448] as i32);
                tmp[i] = sum;
            }

            tmp1[0] = tmp[16] >> WSHIFT;
            for i in 1..=16 {
                tmp1[i] = (tmp[i + 16] + tmp[16 - i]) >> WSHIFT;
            }
            for i in 17..=31 {
                tmp1[i] = (tmp[i + 16] - tmp[80 - i]) >> WSHIFT;
            }

            idct32(&mut sb_samples[j / 12][j % 12], &mut tmp1);

            // advance of 32 samples
            offset -= 32;
            // handle the wrap around
            if offset < 0 {
                self.samples_buf[ch].copy_within(0..(512 - 32), SAMPLES_BUF_SIZE - (512 - 32));
                offset = (SAMPLES_BUF_SIZE - 512) as i32;
            }
        }
        self.samples_offset[ch] = offset;
    }
}
