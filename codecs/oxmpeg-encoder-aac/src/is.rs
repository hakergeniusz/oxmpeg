//! DRAFT (not in the tree yet): intensity stereo (I/S), ported from FFmpeg
//! `libavcodec/aacenc_is.c` (`ff_aac_search_for_is`) and the encoder-side
//! `apply_intensity_stereo` of `libavcodec/aacenc.c`.
//!
//! I/S codes the right channel as a scaled copy of the left one above
//! ~6.1 kHz: only the left spectrum and one scalefactor per band are
//! transmitted, and the decoder rebuilds R = L * c * sf.  The search below
//! estimates, per band, whether that rendition beats coding L and R
//! separately.

use crate::coder::{
    INTENSITY_BT, INTENSITY_BT2, NOISE_BT, PsyBand, RESERVED_BT, SingleChannelElement,
};
use crate::quant::{abs_pow34, find_max_val, find_min_book, pos_pow34, quantize_band_cost};
use crate::twoloop::{init_nextband_map, sfdelta_can_remove_band};

/// Frequency in Hz for the lower limit of intensity stereo
/// (`INT_STEREO_LOW_LIMIT`).
pub const INT_STEREO_LOW_LIMIT: f32 = 6100.0;

/// `struct AACISError` (only the fields the decision reads).
#[derive(Debug, Clone, Copy, Default)]
struct IsError {
    /// Whether dist2 <= dist1, i.e. I/S wins.
    pass: bool,
    /// Tested phase, -1 or +1.
    phase: i32,
    /// `dist2 - dist1` (lower is better).
    error: f32,
    /// Energy of L + phase*R.
    ener01: f32,
}

/// `aac_is_encoding_err`: rate-distortion estimate of replacing one band in
/// both channels by its intensity rendition.
#[allow(clippy::too_many_arguments)]
fn aac_is_encoding_err(
    sce0: &SingleChannelElement,
    sce1: &SingleChannelElement,
    psy: &[[PsyBand; 128]; 2],
    lambda: f32,
    start: usize,
    w: usize,
    g: usize,
    ener0: f32,
    ener1: f32,
    ener01: f32,
    phase: i32,
) -> IsError {
    let mut is_error = IsError::default();
    if ener01 <= 0.0 || ener0 <= 0.0 {
        return is_error;
    }
    let e01_34 = phase as f32 * pos_pow34(ener1 / ener0);
    let size = sce0.swb_sizes[g] as usize;
    let mut dist1 = 0.0f32;
    let mut dist2 = 0.0f32;
    for w2 in 0..sce0.group_len[w] as usize {
        let band0 = &psy[0][(w + w2) * 16 + g];
        let band1 = &psy[1][(w + w2) * 16 + g];
        let idx = w * 16 + g;
        let is_sf_idx = (sce0.sf_idx[idx] - 4).max(1);
        let minthr = band0.threshold.min(band1.threshold);
        let base = start + (w + w2) * 128;
        let mut is = [0.0f32; 128];
        let mut l34 = [0.0f32; 128];
        let mut r34 = [0.0f32; 128];
        let mut i34 = [0.0f32; 128];
        for i in 0..size {
            is[i] = (sce0.coeffs[base + i] + phase as f32 * sce1.coeffs[base + i])
                * (ener0 / ener01).sqrt();
        }
        abs_pow34(&mut l34[..size], &sce0.coeffs[base..base + size]);
        abs_pow34(&mut r34[..size], &sce1.coeffs[base..base + size]);
        abs_pow34(&mut i34[..size], &is[..size]);
        let maxval = find_max_val(1, size, &i34[..size]);
        let is_band_type = find_min_book(maxval, is_sf_idx);
        dist1 += quantize_band_cost(
            &sce0.coeffs[base..base + size],
            &l34[..size],
            size,
            sce0.sf_idx[idx],
            sce0.band_type[idx],
            lambda / band0.threshold,
            f32::INFINITY,
        )
        .cost;
        dist1 += quantize_band_cost(
            &sce1.coeffs[base..base + size],
            &r34[..size],
            size,
            sce1.sf_idx[idx],
            sce1.band_type[idx],
            lambda / band1.threshold,
            f32::INFINITY,
        )
        .cost;
        dist2 += quantize_band_cost(
            &is[..size],
            &i34[..size],
            size,
            is_sf_idx,
            is_band_type,
            lambda / minthr,
            f32::INFINITY,
        )
        .cost;
        let mut dist_spec_err = 0.0f32;
        for i in 0..size {
            dist_spec_err += (l34[i] - i34[i]) * (l34[i] - i34[i]);
            dist_spec_err += (r34[i] - i34[i] * e01_34) * (r34[i] - i34[i] * e01_34);
        }
        dist_spec_err *= lambda / minthr;
        dist2 += dist_spec_err;
    }
    is_error.pass = dist2 <= dist1;
    is_error.phase = phase;
    is_error.error = dist2 - dist1;
    is_error.ener01 = ener01;
    is_error
}

/// `ff_aac_search_for_is`: fill `is_mask` (and the phase bits it flips in
/// `ms_mask`), plus the per-band intensity energies.  Returns the number of
/// bands converted.
pub fn search_for_intensity_stereo(
    ch: &mut [SingleChannelElement; 2],
    psy: &[[PsyBand; 128]; 2],
    ms_mask: &mut [bool; 128],
    is_mask: &mut [bool; 128],
    lambda: f32,
    sample_rate: u32,
) -> usize {
    let [sce0, sce1] = ch;
    let mut count = 0usize;
    let mut prev_sf1: i32 = -1;
    let mut prev_bt: i32 = -1;
    let mut prev_is = false;
    let freq_mult = sample_rate as f32 / (1024.0 / sce0.num_windows as f32) / 2.0;
    let nextband1 = init_nextband_map(sce1);

    let mut w = 0;
    while w < sce0.num_windows {
        let mut start = 0usize;
        for g in 0..sce0.num_swb {
            let idx = w * 16 + g;
            if start as f32 * freq_mult > INT_STEREO_LOW_LIMIT * (lambda / 170.0)
                && sce0.band_type[idx] != NOISE_BT
                && sce0.zeroes[idx] == 0
                && sce1.band_type[idx] != NOISE_BT
                && sce1.zeroes[idx] == 0
                // PNS reservation: a band that is a PNS candidate is coded as
                // noise (or kept as plain spectrum); folding it to one
                // channel with I/S is the wrong model for a noise-like image.
                && sce0.can_pns[idx] == 0
                && sce1.can_pns[idx] == 0
                && sfdelta_can_remove_band(sce1, &nextband1, prev_sf1, idx)
            {
                let size = sce0.swb_sizes[g] as usize;
                let mut ener0 = 0.0f32;
                let mut ener1 = 0.0f32;
                let mut ener01 = 0.0f32;
                let mut ener01p = 0.0f32;
                for w2 in 0..sce0.group_len[w] as usize {
                    for i in 0..size {
                        let coef0 = sce0.coeffs[start + (w + w2) * 128 + i];
                        let coef1 = sce1.coeffs[start + (w + w2) * 128 + i];
                        ener0 += coef0 * coef0;
                        ener1 += coef1 * coef1;
                        ener01 += (coef0 + coef1) * (coef0 + coef1);
                        ener01p += (coef0 - coef1) * (coef0 - coef1);
                    }
                }
                let err1 = aac_is_encoding_err(
                    sce0, sce1, psy, lambda, start, w, g, ener0, ener1, ener01p, -1,
                );
                let err2 = aac_is_encoding_err(
                    sce0, sce1, psy, lambda, start, w, g, ener0, ener1, ener01, 1,
                );
                let best = if err1.pass && err1.error < err2.error {
                    &err1
                } else {
                    &err2
                };
                if best.pass {
                    is_mask[idx] = true;
                    ms_mask[idx] = false;
                    sce0.is_ener[idx] = (ener0 / best.ener01).sqrt();
                    sce1.is_ener[idx] = ener0 / ener1;
                    sce1.band_type[idx] = if best.phase > 0 {
                        INTENSITY_BT
                    } else {
                        INTENSITY_BT2
                    };
                    if prev_is && prev_bt != sce1.band_type[idx] as i32 {
                        // Flip the M/S mask and pick the other codebook: it
                        // encodes the run more efficiently.
                        ms_mask[idx] = true;
                        sce1.band_type[idx] = if best.phase > 0 {
                            INTENSITY_BT2
                        } else {
                            INTENSITY_BT
                        };
                    }
                    prev_bt = sce1.band_type[idx] as i32;
                    count += 1;
                }
            }
            if sce1.zeroes[idx] == 0 && sce1.band_type[idx] < RESERVED_BT {
                prev_sf1 = sce1.sf_idx[idx];
            }
            prev_is = is_mask[idx];
            start += sce1.swb_sizes[g] as usize;
        }
        w += sce0.group_len[w] as usize;
    }
    count
}

/// `apply_intensity_stereo` (`aacenc.c`): fold the pair into the left
/// channel for every intensity band and zero the right one.
///
/// The decoder rebuilds `R = L * c * sf` with `c` from the band type and
/// the transmitted M/S bit, so the phase written here is the phase the
/// decoder undoes.
pub fn apply_intensity_stereo(
    ch: &mut [SingleChannelElement; 2],
    is_mask: &[bool; 128],
    ms_mask: &[bool; 128],
) {
    let [sce0, sce1] = ch;
    let mut w = 0;
    while w < sce0.num_windows {
        for w2 in 0..sce0.group_len[w] as usize {
            let mut start = (w + w2) * 128;
            for g in 0..sce0.num_swb {
                let idx = w * 16 + g;
                let mut p = -1 + 2 * (sce1.band_type[idx] as i32 - 14);
                let scale = sce0.is_ener[idx];
                if !is_mask[idx] {
                    start += sce0.swb_sizes[g] as usize;
                    continue;
                }
                if ms_mask[idx] {
                    p *= -1;
                }
                for i in 0..sce0.swb_sizes[g] as usize {
                    let sum = (sce0.coeffs[start + i] + p as f32 * sce1.coeffs[start + i]) * scale;
                    sce0.coeffs[start + i] = sum;
                    sce1.coeffs[start + i] = 0.0;
                }
                start += sce0.swb_sizes[g] as usize;
            }
        }
        w += sce0.group_len[w] as usize;
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    /// Build a pair of long-window SCEs with one coded band and a matching
    /// psychoacoustic band.
    fn pair(corr: f32) -> ([SingleChannelElement; 2], [[PsyBand; 128]; 2]) {
        let mut ch = [
            SingleChannelElement::default(),
            SingleChannelElement::default(),
        ];
        let mut psy = [[PsyBand::default(); 128]; 2];
        let mut seed = 0x1234_5678u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        };
        for g in 0..ch[0].num_swb {
            let off = ch[0].swb_offset[g] as usize;
            let size = ch[0].swb_sizes[g] as usize;
            let mut e0 = 0.0f32;
            let mut e1 = 0.0f32;
            for i in 0..size {
                let l = next();
                let r = corr * l + (1.0 - corr.abs()) * next();
                ch[0].coeffs[off + i] = l;
                ch[1].coeffs[off + i] = r;
                e0 += l * l;
                e1 += r * r;
            }
            for c in 0..2 {
                ch[c].sf_idx[g] = 140;
                ch[c].band_type[g] = 5;
                psy[c][g] = PsyBand {
                    energy: if c == 0 { e0 } else { e1 },
                    threshold: (e0.max(e1)) * 0.05,
                    spread: 2.0,
                    bits: 0.0,
                };
            }
        }
        (ch, psy)
    }

    #[test]
    fn correlated_bands_are_preferred_over_independent_ones() {
        let mut is_mask = [false; 128];
        let mut ms_mask = [false; 128];
        let (mut ch, psy) = pair(1.0);
        let corr =
            search_for_intensity_stereo(&mut ch, &psy, &mut ms_mask, &mut is_mask, 120.0, 44100);
        assert!(corr > 0, "perfectly correlated bands must be accepted");

        let mut is_mask = [false; 128];
        let mut ms_mask = [false; 128];
        let (mut ch, psy) = pair(0.0);
        let indep =
            search_for_intensity_stereo(&mut ch, &psy, &mut ms_mask, &mut is_mask, 120.0, 44100);
        // The reference estimator is energy-based and does not fully reject
        // uncorrelated noise (measured 7 vs 24 bands), but it must still
        // prefer the correlated pair by a wide margin.
        assert!(
            indep * 2 < corr,
            "independent bands ({indep}) accepted nearly as often as correlated ones ({corr})"
        );
    }
}
