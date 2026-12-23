//! Perceptual noise substitution (PNS) for the AAC encoder, ported from
//! FFmpeg `libavcodec/aaccoder.c` (`search_for_pns`, `mark_pns`) with the
//! noise bitstream conventions of `libavcodec/aacenc.c`
//! (`encode_scale_factors`) and `libavcodec/aac.h` (`NOISE_OFFSET`).
//!
//! Noise bands carry no spectral data: the decoder synthesizes a pseudo-random
//! vector from a shared LCG and rescales it to the transmitted band energy.
//! The encoder therefore only has to pick bands that are noise-like and code
//! their energy as a scalefactor.  The LCG below is the same generator the
//! native decoder uses in `oxmpeg-codec-aac/src/spectral.rs`
//! (`lcg_random`), and the random state is interpreted the same way (the
//! `u32` state cast to `i32` before conversion to `f32`).

use crate::coder::{NOISE_BT, PsyBand, SingleChannelElement};
use crate::quant::{abs_pow34, quantize_band_cost};
use crate::tables::{POW_SF2_ZERO, SCALE_DIFF_ZERO, SCALE_MAX_DIFF, pow2sf_tab};
use crate::twoloop::{init_nextband_map, sfdelta_can_remove_band};

/// Frequency in Hz for the lower limit of noise substitution
/// (`NOISE_LOW_LIMIT`).
pub const NOISE_LOW_LIMIT: f32 = 4000.0;

/// Maximum Fourier spread beyond which no PNS is used.
const NOISE_SPREAD_THRESHOLD: f32 = 0.9;
/// How much PNS may replace low-energy non-zero bands.
const NOISE_LAMBDA_REPLACE: f32 = 1.948;

/// `lcg_random` (`aacenc.h`): the shared PNS pseudo-random generator.
#[inline]
pub fn lcg_random(previous_val: u32) -> u32 {
    previous_val.wrapping_mul(1664525).wrapping_add(1013904223)
}

/// Correlation magnitude above which a stereo band counts as coherent: its
/// L/R content carries one shared image, and substituting independent
/// per-channel noise would destroy it. The reference NMR coder has an
/// imaging-safe PNS guard (keep noise only where both channels are noise-like);
/// the twoloop coder has none, which is why PNS badly regresses correlated
/// stereo. Uncorrelated noise bands sit near 0, coherent content near 1.
///
/// The threshold is deliberately permissive: bands with a sizeable
/// independent component still benefit from noise substitution.  A measured
/// sweep (issue #3 bisection, 128 kbps stereo) showed 0.9 never more than
/// 0.01 dB worse on any case and 2.9 dB better on the two-tone stereo case
/// than 0.5.  Only an essentially shared image (correlation near 1) is
/// blocked.
pub const PNS_STEREO_CORR_THRESHOLD: f32 = 0.9;

/// Bands of a CPE whose L/R content is too coherent for PNS.
///
/// The decoder synthesizes each channel's noise from a shared LCG, so the two
/// channels get independent random vectors. That is the right model for
/// uncorrelated stereo noise and the wrong one for a coherent image (a
/// centered tone or identical channels), where it doubles the channel error.
/// Both channels of a band are blocked together: coding noise in one channel
/// while the other keeps the coherent signal is no better.
///
/// The returned mask is indexed like `band_type` (`w*16 + g`) and is false
/// outside the current window groups and scalefactor bands.
pub fn stereo_pns_blocked(
    sce0: &SingleChannelElement,
    sce1: &SingleChannelElement,
    threshold: f32,
) -> [bool; 128] {
    let mut blocked = [false; 128];
    let mut w = 0;
    while w < sce0.num_windows {
        let gl = sce0.group_len[w] as usize;
        let mut start = 0usize;
        for g in 0..sce0.num_swb {
            let idx = w * 16 + g;
            let size = sce0.swb_sizes[g] as usize;
            if size > 0 {
                let mut dot = 0.0f64;
                let mut el = 0.0f64;
                let mut er = 0.0f64;
                for w2 in 0..gl {
                    let off = start + (w + w2) * 128;
                    let l = &sce0.coeffs[off..off + size];
                    let r = &sce1.coeffs[off..off + size];
                    for (&lv, &rv) in l.iter().zip(r) {
                        let lv = f64::from(lv);
                        let rv = f64::from(rv);
                        dot += lv * rv;
                        el += lv * lv;
                        er += rv * rv;
                    }
                }
                let denom = (el * er).sqrt();
                blocked[idx] = denom > 0.0 && (dot / denom).abs() as f32 > threshold;
            }
            start += size;
        }
        w += gl;
    }
    blocked
}

/// `mark_pns` (`aaccoder.c`): fill `can_pns` and `pns_ener` for one channel
/// from the psychoacoustic bands and the current lambda.
pub fn mark_pns(
    sce: &mut SingleChannelElement,
    psy: &[PsyBand; 128],
    lambda: f32,
    sample_rate: u32,
    bandwidth: u32,
) {
    let wlen = 1024 / sce.num_windows;
    let cutoff = bandwidth as usize * 2 * wlen / sample_rate as usize;
    let freq_mult = sample_rate as f32 * 0.5 / wlen as f32;
    let spread_threshold = 0.75f32.min(NOISE_SPREAD_THRESHOLD * (0.5f32).max(lambda / 100.0));
    let pns_transient_energy_r = 0.7f32.min(lambda / 140.0);

    let mut w = 0;
    while w < sce.num_windows {
        let gl = sce.group_len[w] as usize;
        for g in 0..sce.num_swb {
            let idx = w * 16 + g;
            let mut sfb_energy = 0.0f32;
            let mut threshold = 0.0f32;
            let mut spread = 2.0f32;
            let mut min_energy = -1.0f32;
            let mut max_energy = 0.0f32;
            let start = sce.swb_offset[g] as usize;
            let freq = start as f32 * freq_mult;
            let freq_boost = (0.88 * freq / NOISE_LOW_LIMIT).max(1.0);
            if freq < NOISE_LOW_LIMIT || start >= cutoff {
                sce.can_pns[idx] = 0;
                continue;
            }
            for w2 in 0..gl {
                let band = &psy[(w + w2) * 16 + g];
                sfb_energy += band.energy;
                spread = spread.min(band.spread);
                threshold += band.threshold;
                if w2 == 0 {
                    min_energy = band.energy;
                    max_energy = band.energy;
                } else {
                    min_energy = min_energy.min(band.energy);
                    max_energy = max_energy.max(band.energy);
                }
            }

            // PNS is acceptable when the band is noise-like (high spread),
            // near the masking threshold and, on short-window groups, has a
            // similar energy in every window.
            sce.pns_ener[idx] = sfb_energy;
            let near = sfb_energy < 2.0 * threshold && sfb_energy > threshold * 0.25;
            sce.can_pns[idx] = if near {
                // Deletion candidate: noise beats the ~silent rendition.
                u8::from(spread >= spread_threshold && min_energy >= 0.2 * max_energy)
            } else if sfb_energy < threshold * (1.5f32 / freq_boost).sqrt()
                || spread < spread_threshold
                || min_energy < pns_transient_energy_r * max_energy
            {
                0
            } else {
                1
            };
        }
        w += gl;
    }
}

/// `search_for_pns` (`aaccoder.c`): decide which bands become noise, write
/// their energy to `pns_ener` and set `band_type` to `NOISE_BT`.
///
/// `random_state` is the encoder-wide LCG state (FFmpeg's
/// `AACEncContext::random_state`), persistent across frames.
pub fn search_for_pns(
    sce: &mut SingleChannelElement,
    psy: &[PsyBand; 128],
    lambda: f32,
    sample_rate: u32,
    bandwidth: u32,
    random_state: &mut u32,
    blocked: &[bool; 128],
) {
    let wlen = 1024 / sce.num_windows;
    let freq_mult = sample_rate as f32 * 0.5 / wlen as f32;
    let thr_mult = NOISE_LAMBDA_REPLACE * (100.0 / lambda);
    let spread_threshold = 0.75f32.min(NOISE_SPREAD_THRESHOLD * (0.5f32).max(lambda / 100.0));
    let dist_bias = (4.0 * 120.0 / lambda).clamp(0.25, 4.0);
    let pns_transient_energy_r = 0.7f32.min(lambda / 140.0);
    let cutoff = bandwidth as usize * 2 * wlen / sample_rate as usize;

    let mut prev: i32 = -1000;
    let mut prev_sf: i32 = -1;

    sce.band_alt = sce.band_type;
    let nextband = init_nextband_map(sce);
    let mut w = 0;
    while w < sce.num_windows {
        let gl = sce.group_len[w] as usize;
        let wstart = w * 128;
        for g in 0..sce.num_swb {
            let idx = w * 16 + g;
            let start = wstart + sce.swb_offset[g] as usize;
            let freq = (start - wstart) as f32 * freq_mult;
            let freq_boost = (0.88 * freq / NOISE_LOW_LIMIT).max(1.0);
            if freq < NOISE_LOW_LIMIT || (start - wstart) >= cutoff {
                if sce.zeroes[idx] == 0 {
                    prev_sf = sce.sf_idx[idx];
                }
                continue;
            }
            // Coherent stereo bands: independent per-channel noise would
            // destroy the shared image.  Keep the scalefactor chain state
            // exactly as for any other skipped band.
            if blocked[idx] {
                if sce.zeroes[idx] == 0 {
                    prev_sf = sce.sf_idx[idx];
                }
                continue;
            }
            let mut sfb_energy = 0.0f32;
            let mut threshold = 0.0f32;
            let mut spread = 2.0f32;
            let mut min_energy = -1.0f32;
            let mut max_energy = 0.0f32;
            for w2 in 0..gl {
                let band = &psy[(w + w2) * 16 + g];
                sfb_energy += band.energy;
                spread = spread.min(band.spread);
                threshold += band.threshold;
                if w2 == 0 {
                    min_energy = band.energy;
                    max_energy = band.energy;
                } else {
                    min_energy = min_energy.min(band.energy);
                    max_energy = max_energy.max(band.energy);
                }
            }

            // Ramps down at ~8000 Hz and loosens the distance threshold.
            let dist_thresh = (2.5 * NOISE_LOW_LIMIT / freq).clamp(0.5, 2.5) * dist_bias;

            if (sce.zeroes[idx] == 0 && !sfdelta_can_remove_band(sce, &nextband, prev_sf, idx))
                || ((sce.zeroes[idx] != 0 || sce.band_alt[idx] == 0)
                    && sfb_energy < threshold * (1.0f32 / freq_boost).sqrt())
                || spread < spread_threshold
                || (sce.zeroes[idx] == 0
                    && sce.band_alt[idx] != 0
                    && sfb_energy > threshold * thr_mult * freq_boost)
                || min_energy < pns_transient_energy_r * max_energy
            {
                sce.pns_ener[idx] = sfb_energy;
                if sce.zeroes[idx] == 0 {
                    prev_sf = sce.sf_idx[idx];
                }
                continue;
            }

            let pns_tgt_energy = sfb_energy * 1.0f32.min(spread * spread);
            let noise_sfi = ((pns_tgt_energy.log2() * 2.0).round() as i32).clamp(-100, 155);
            let noise_amp = -pow2sf_tab()[(noise_sfi + POW_SF2_ZERO as i32) as usize];
            if prev != -1000 {
                let noise_sfdiff = noise_sfi - prev + SCALE_DIFF_ZERO;
                if !(0..=2 * SCALE_MAX_DIFF).contains(&noise_sfdiff) {
                    if sce.zeroes[idx] == 0 {
                        prev_sf = sce.sf_idx[idx];
                    }
                    continue;
                }
            }

            let mut pns_energy = 0.0f32;
            let mut dist1 = 0.0f32;
            let mut dist2 = 0.0f32;
            for w2 in 0..gl {
                let start_c = (w + w2) * 128 + sce.swb_offset[g] as usize;
                let band = &psy[(w + w2) * 16 + g];
                let size = sce.swb_sizes[g] as usize;
                let mut pns = [0.0f32; 128];
                for v in pns.iter_mut().take(size) {
                    *random_state = lcg_random(*random_state);
                    *v = *random_state as i32 as f32;
                }
                let band_energy: f32 = pns[..size].iter().map(|v| v * v).sum();
                let scale = noise_amp / band_energy.sqrt();
                for v in pns[..size].iter_mut() {
                    *v *= scale;
                }
                let pns_senergy: f32 = pns[..size].iter().map(|v| v * v).sum();
                pns_energy += pns_senergy;
                let mut nor34 = [0.0f32; 128];
                let mut pns34 = [0.0f32; 128];
                abs_pow34(&mut nor34[..size], &sce.coeffs[start_c..start_c + size]);
                abs_pow34(&mut pns34[..size], &pns[..size]);
                dist1 += quantize_band_cost(
                    &sce.coeffs[start_c..start_c + size],
                    &nor34[..size],
                    size,
                    sce.sf_idx[idx],
                    sce.band_alt[idx],
                    lambda / band.threshold,
                    f32::INFINITY,
                )
                .cost;
                // Estimate rd on average as 5 bits for SF, 4 for the CB,
                // plus spread energy * lambda/thr.
                dist2 += band.energy / (band.spread * band.spread) * lambda * dist_thresh
                    / band.threshold;
            }
            if g > 0 && sce.band_type[idx - 1] == NOISE_BT {
                dist2 += 5.0;
            } else {
                dist2 += 9.0;
            }
            let energy_ratio = pns_tgt_energy / pns_energy; // Compensates for quantization error
            sce.pns_ener[idx] = energy_ratio * pns_tgt_energy;
            if sce.zeroes[idx] != 0
                || sce.band_alt[idx] == 0
                || (energy_ratio > 0.85 && energy_ratio < 1.25 && dist2 < dist1)
            {
                sce.band_type[idx] = NOISE_BT;
                sce.zeroes[idx] = 0;
                prev = noise_sfi;
            } else if sce.zeroes[idx] == 0 {
                prev_sf = sce.sf_idx[idx];
            }
        }
        w += gl;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stereo_gate_blocks_coherent_bands_only() {
        let mut a = SingleChannelElement::default();
        let mut b = SingleChannelElement::default();
        // Identical ramp in both channels: every band is fully coherent.
        for g in 0..a.num_swb {
            let (start, end) = (a.swb_offset[g] as usize, a.swb_offset[g + 1] as usize);
            for i in start..end {
                let v = i as f32 * 0.5 - 3.0;
                a.coeffs[i] = v;
                b.coeffs[i] = v;
            }
        }
        let blocked = stereo_pns_blocked(&a, &b, PNS_STEREO_CORR_THRESHOLD);
        assert!(
            (0..a.num_swb).all(|g| blocked[g]),
            "coherent band not blocked"
        );

        // Independent LCG noise: no band of 32 bins or more may be blocked by
        // chance (sample correlation of independent vectors scales as
        // 1/sqrt(size), so the 0.5 gate is ~2.8 sigma at 32 bins; at 16 bins
        // it is only 2 sigma and occasional false blocks are expected).
        let mut state_a = 1u32;
        let mut state_b = 0x9e37_79b9u32;
        for g in 0..a.num_swb {
            let (start, end) = (a.swb_offset[g] as usize, a.swb_offset[g + 1] as usize);
            for i in start..end {
                state_a = lcg_random(state_a);
                state_b = lcg_random(state_b);
                a.coeffs[i] = state_a as i32 as f32;
                b.coeffs[i] = state_b as i32 as f32;
            }
        }
        let blocked = stereo_pns_blocked(&a, &b, PNS_STEREO_CORR_THRESHOLD);
        for g in 0..a.num_swb {
            if a.swb_sizes[g] >= 32 {
                assert!(!blocked[g], "independent band {g} was blocked");
            }
        }
    }

    #[test]
    fn lcg_matches_the_decoders_pns_sequence() {
        // Same generator, initial state and value interpretation as the
        // native decoder's PNS path (oxmpeg-codec-aac/src/spectral.rs:
        // lcg_random, then state as i32 as f32).
        let mut state = 0x1f2e_3d4c;
        let mut states = Vec::new();
        for _ in 0..4 {
            state = lcg_random(state);
            states.push(state);
        }
        assert_eq!(states, [983586875, 3078484062, 885496869, 2993004352]);
        let signed: Vec<i32> = states.iter().map(|&s| s as i32).collect();
        assert_eq!(signed, [983586875, -1216483234, 885496869, -1301962944]);
        // The decoder converts the state through i32, never through u32.
        assert_eq!(states[1] as i32 as f32, signed[1] as f32);
        assert_ne!(states[1] as f32, signed[1] as f32);
    }
}
