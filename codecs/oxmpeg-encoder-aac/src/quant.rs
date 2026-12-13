//! Quantization helpers for the AAC encoder, ported from FFmpeg
//! `libavcodec/aacenc_utils.h`, `libavcodec/aacencdsp.c` and the
//! `quantize_and_encode_band_cost_template` of `libavcodec/aaccoder.c`.
//!
//! The template covers the ZERO, signed, unsigned, pair and escape variants
//! plus the noise and intensity pseudo-codebooks, which carry no spectral
//! bits (their cost is the unquantized band energy).

use std::sync::OnceLock;

use crate::bitwriter::BitWriter;
use crate::tables::{
    AAC_CB_MAXVAL, AAC_CB_RANGE, AAC_MAXVAL_CB, POW_SF2_ZERO, SCALE_DIV_512, SCALE_ONE_POS,
    pow2sf_tab, pow34sf_tab,
};

/// `ROUND_STANDARD` from `aacenc_utils.h`.
pub const ROUND_STANDARD: f32 = 0.4054;

/// `ROUND_TO_ZERO` from `aacenc_utils.h`: the rounding used for escape
/// codebook bands of a near-clipping window (`ESC_RTZ` in `aaccoder.c`),
/// which biases magnitudes towards zero.
pub const ROUND_TO_ZERO: f32 = 0.1054;

/// `abs_pow34_v`: `out[i] = |in[i]|^(3/4)` (FFmpeg writes it as `sqrt(a*sqrt(a))`).
pub fn abs_pow34(out: &mut [f32], input: &[f32]) {
    for (o, &v) in out.iter_mut().zip(input) {
        *o = pos_pow34(v.abs());
    }
}

/// `pos_pow34`: `a^(3/4)`.
pub fn pos_pow34(a: f32) -> f32 {
    (a * a.sqrt()).sqrt()
}

/// Quantize one coefficient (3GPP TS26.403 5.6.2):
/// `sqrt((c*Q)*sqrt(c*Q)) + rounding`, truncated to an integer.
pub fn quant(coef: f32, q: f32, rounding: f32) -> i32 {
    let a = coef * q;
    ((a * a.sqrt()).sqrt() + rounding) as i32
}

/// `find_max_val`: maximum of `scaled` over `group_len` windows of `swb_size`
/// coefficients, with a 128-coefficient window stride.
pub fn find_max_val(group_len: usize, swb_size: usize, scaled: &[f32]) -> f32 {
    let mut maxval = 0.0f32;
    for w2 in 0..group_len {
        for i in 0..swb_size {
            maxval = maxval.max(scaled[w2 * 128 + i]);
        }
    }
    maxval
}

/// `find_min_book`: smallest codebook able to code `maxval` at scalefactor `sf`.
pub fn find_min_book(maxval: f32, sf: i32) -> u8 {
    let q34 = pow34sf_tab()[(POW_SF2_ZERO as i32 - sf + SCALE_ONE_POS - SCALE_DIV_512) as usize];
    let qmaxval = (maxval * q34 + ROUND_STANDARD) as i32;
    if qmaxval >= AAC_MAXVAL_CB.len() as i32 {
        11
    } else {
        AAC_MAXVAL_CB[qmaxval as usize]
    }
}

/// `ff_fast_powf`: `expf(logf(x) * y)`.
pub fn fast_powf(x: f32, y: f32) -> f32 {
    (x.ln() * y).exp()
}

/// `coef2minsf`: minimum scalefactor where the quantized coefficient does not
/// clip.
pub fn coef2minsf(coef: f32) -> u8 {
    let v = (coef.log2() * 4.0 - 69.0 + SCALE_ONE_POS as f32 - SCALE_DIV_512 as f32) as i32;
    v.clamp(0, 255) as u8
}

/// `find_form_factor`: weighted form factor of a band, used to prioritize
/// tonal bands over noisy ones.
pub fn find_form_factor(
    group_len: usize,
    swb_size: usize,
    thresh: f32,
    scaled: &[f32],
    nzslope: f32,
) -> f32 {
    let iswb_size = 1.0 / swb_size as f32;
    let iswb_sizem1 = 1.0 / (swb_size - 1) as f32;
    let ethresh = thresh;
    let mut form = 0.0f32;
    let mut weight = 0.0f32;
    for w2 in 0..group_len {
        let mut e = 0.0f32;
        let mut e2 = 0.0f32;
        let mut var = 0.0f32;
        let mut maxval = 0.0f32;
        let mut nzl = 0.0f32;
        for i in 0..swb_size {
            let mut s = scaled[w2 * 128 + i].abs();
            maxval = maxval.max(s);
            e += s;
            s *= s;
            e2 += s;
            // No hard non-zero-line count: below-threshold lines still add
            // up towards band spectral power, so fall smoothly to zero.
            if s >= ethresh {
                nzl += 1.0;
            } else if nzslope == 2.0 {
                nzl += (s / ethresh) * (s / ethresh);
            } else {
                nzl += fast_powf(s / ethresh, nzslope);
            }
        }
        if e2 > thresh {
            e *= iswb_size;
            // Compute variance.
            for i in 0..swb_size {
                let d = scaled[w2 * 128 + i].abs() - e;
                var += d * d;
            }
            var = (var * iswb_sizem1).sqrt();
            e2 *= iswb_size;
            let frm = e / (e + 4.0 * var).min(maxval);
            form += e2 * frm.sqrt() / nzl.max(0.5);
            weight += e2;
        }
    }
    if weight > 0.0 { form / weight } else { 1.0 }
}

/// `quantize_bands` from `aacencdsp.c`.
#[allow(clippy::too_many_arguments)]
pub fn quantize_bands(
    out: &mut [i32],
    input: &[f32],
    scaled: &[f32],
    size: usize,
    is_signed: bool,
    maxval: u8,
    q34: f32,
    rounding: f32,
) {
    for i in 0..size {
        let qc = scaled[i] * q34;
        let mut tmp = qc + rounding;
        if tmp > maxval as f32 {
            tmp = maxval as f32;
        }
        let mut tmp = tmp as i32;
        if is_signed && input[i] < 0.0 {
            tmp = -tmp;
        }
        out[i] = tmp;
    }
}

/// `av_log2`, including FFmpeg's `av_log2(0) == 0`.
fn av_log2(v: u32) -> u32 {
    if v == 0 { 0 } else { 31 - v.leading_zeros() }
}

/// `c * cbrt(c)`, the reconstruction of an escape magnitude `c` (lazily built
/// like FFmpeg's `esc_pow43`).
fn esc_pow43(c: usize) -> f32 {
    static TAB: OnceLock<Vec<f32>> = OnceLock::new();
    TAB.get_or_init(|| {
        (0..(1usize << 13))
            .map(|c| c as f32 * (c as f32).cbrt())
            .collect()
    })[c]
}

/// Result of [`band_template`].
#[derive(Debug, Clone, Copy)]
pub struct BandCost {
    /// Rate-distortion cost.
    pub cost: f32,
    /// Bits the band occupies in the bitstream.
    pub bits: i32,
    /// Energy of the reconstructed coefficients.
    ///
    /// Part of FFmpeg's template contract; the M2 stereo tools consume it.
    #[allow(dead_code)]
    pub energy: f32,
}

/// `quantize_and_encode_band_cost_template` for `pb == NULL || pb != NULL`
/// and `cb` in 0..=11.
///
/// When `bw` is given the codebook code words are written to it; the returned
/// cost/bits/energy are then the true encoded values.
// Mirrors FFmpeg's `quantize_and_encode_band_cost_template` signature.
#[allow(clippy::too_many_arguments)]
pub fn band_template(
    bw: Option<&mut BitWriter>,
    input: &[f32],
    scaled: &[f32],
    size: usize,
    scale_idx: i32,
    cb: u8,
    lambda: f32,
    uplim: f32,
    rounding: f32,
) -> BandCost {
    // Noise and intensity pseudo-codebooks write no spectral bits: like
    // FFmpeg's BT_NOISE/BT_STEREO template branches, their cost is the
    // unquantized band energy and they contribute no rate.
    if cb >= 13 {
        let mut cost = 0.0f32;
        for &v in &input[..size] {
            cost += v * v;
        }
        return BandCost {
            cost: cost * lambda,
            bits: 0,
            energy: 0.0,
        };
    }
    assert!(cb <= 11, "unsupported codebook {cb}");
    let q_idx = (POW_SF2_ZERO as i32 - scale_idx + SCALE_ONE_POS - SCALE_DIV_512) as usize;
    let q = pow2sf_tab()[q_idx];
    let q34 = pow34sf_tab()[q_idx];
    let iq =
        pow2sf_tab()[(POW_SF2_ZERO as i32 + scale_idx - SCALE_ONE_POS + SCALE_DIV_512) as usize];
    let clipped_escape = 165140.0f32 * iq;

    let bt_unsigned = matches!(cb, 3 | 4 | 7 | 8 | 9 | 10 | 11);
    let bt_pair = cb >= 5;
    let bt_esc = cb == 11;
    let dim = if bt_pair { 2 } else { 4 };

    if cb == 0 {
        let mut cost = 0.0f32;
        for &v in &input[..size] {
            cost += v * v;
        }
        return BandCost {
            cost: cost * lambda,
            bits: 0,
            energy: 0.0,
        };
    }

    let mut qcoefs = [0i32; 1024];
    quantize_bands(
        &mut qcoefs,
        input,
        scaled,
        size,
        !bt_unsigned,
        AAC_CB_MAXVAL[cb as usize],
        q34,
        rounding,
    );
    let off = if bt_unsigned {
        0
    } else {
        AAC_CB_MAXVAL[cb as usize] as i32
    };

    let mut cost = 0.0f32;
    let mut qenergy = 0.0f32;
    let mut resbits = 0i32;
    let mut pb = bw;

    for i in (0..size).step_by(dim) {
        let quants = &qcoefs[i..i + dim];
        let mut curidx = 0usize;
        for &qj in quants {
            curidx = curidx * AAC_CB_RANGE[cb as usize] as usize + (qj + off) as usize;
        }
        let mut curbits = crate::tables::SPECTRAL_BITS[cb as usize - 1][curidx] as i32;
        let vec =
            &crate::tables::CODEBOOK_VECTORS[cb as usize - 1][curidx * dim..curidx * dim + dim];
        let mut rd = 0.0f32;
        if bt_unsigned {
            for j in 0..dim {
                let t = input[i + j].abs();
                let quantized;
                if bt_esc && vec[j] == 64.0 {
                    if t >= clipped_escape {
                        quantized = clipped_escape;
                        curbits += 21;
                    } else {
                        let c = quant(t, q, rounding).clamp(0, (1 << 13) - 1) as usize;
                        quantized = esc_pow43(c) * iq;
                        curbits += av_log2(c as u32) as i32 * 2 - 4 + 1;
                    }
                } else {
                    quantized = vec[j] * iq;
                }
                let di = t - quantized;
                if vec[j] != 0.0 {
                    curbits += 1;
                }
                qenergy += quantized * quantized;
                rd += di * di;
            }
        } else {
            for j in 0..dim {
                let quantized = vec[j] * iq;
                qenergy += quantized * quantized;
                let di = input[i + j] - quantized;
                rd += di * di;
            }
        }
        cost += rd * lambda + curbits as f32;
        resbits += curbits;
        if cost >= uplim {
            return BandCost {
                cost: uplim,
                bits: resbits,
                energy: qenergy,
            };
        }
        if let Some(pb) = pb.as_mut() {
            pb.put_bits(
                crate::tables::SPECTRAL_BITS[cb as usize - 1][curidx] as u32,
                crate::tables::SPECTRAL_CODES[cb as usize - 1][curidx] as u32,
            );
            if bt_unsigned {
                for j in 0..dim {
                    if vec[j] != 0.0 {
                        pb.put_bits(1, u32::from(input[i + j] < 0.0));
                    }
                }
            }
            if bt_esc {
                for j in 0..2 {
                    if vec[j] == 64.0 {
                        let coef = quant(input[i + j].abs(), q, rounding).clamp(16, (1 << 13) - 1);
                        let len = av_log2(coef as u32);
                        pb.put_bits(len - 4 + 1, (1 << (len - 4 + 1)) - 2);
                        pb.put_sbits(len, coef);
                    }
                }
            }
        }
    }

    BandCost {
        cost,
        bits: resbits,
        energy: qenergy,
    }
}

/// `quantize_band_cost` (`pb = NULL`, `out = NULL`).
pub fn quantize_band_cost(
    input: &[f32],
    scaled: &[f32],
    size: usize,
    scale_idx: i32,
    cb: u8,
    lambda: f32,
    uplim: f32,
) -> BandCost {
    band_template(
        None,
        input,
        scaled,
        size,
        scale_idx,
        cb,
        lambda,
        uplim,
        ROUND_STANDARD,
    )
}

/// `quantize_and_encode_band` (`pb` given, `scaled = NULL` recomputed here).
///
/// `round_to_zero` selects FFmpeg's `ESC_RTZ` variant for escape codebook
/// bands (`quantize_and_encode_band_cost_rtz_arr`): only the ESC codebook
/// differs, every other codebook keeps [`ROUND_STANDARD`].
pub fn encode_band(
    bw: &mut BitWriter,
    input: &[f32],
    size: usize,
    scale_idx: i32,
    cb: u8,
    lambda: f32,
    round_to_zero: bool,
) -> BandCost {
    let mut scaled = [0.0f32; 1024];
    abs_pow34(&mut scaled[..size], &input[..size]);
    let rounding = if round_to_zero && cb == 11 {
        ROUND_TO_ZERO
    } else {
        ROUND_STANDARD
    };
    band_template(
        Some(bw),
        input,
        &scaled[..size],
        size,
        scale_idx,
        cb,
        lambda,
        f32::INFINITY,
        rounding,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pow34_is_three_quarter_power() {
        for v in [0.0f32, 0.25, 1.0, 2.0, 16.0] {
            let want = v.powf(0.75);
            assert!((pos_pow34(v) - want).abs() < 1e-6, "v={v}");
        }
    }

    #[test]
    fn log2_matches_ffmpeg() {
        assert_eq!(av_log2(0), 0);
        assert_eq!(av_log2(1), 0);
        assert_eq!(av_log2(2), 1);
        assert_eq!(av_log2(3), 1);
        assert_eq!(av_log2(8191), 12);
    }

    #[test]
    fn quant_truncates_like_c() {
        assert_eq!(quant(16.0, 1.0, ROUND_STANDARD), 8); // 16^(3/4) = 8
        assert_eq!(quant(1.51, 1.0, 0.0), 1);
        assert_eq!(quant(0.0, 1.0, ROUND_STANDARD), 0);
    }

    #[test]
    fn min_book_zero_for_tiny_bands() {
        assert_eq!(find_min_book(0.0, 140), 0);
        assert_eq!(find_min_book(1e9, 140), 11);
    }

    #[test]
    fn round_to_zero_biases_escape_down() {
        // A magnitude whose 3/4 power has a fractional part between the two
        // rounding offsets: standard rounding rounds it up, round-to-zero
        // truncates.
        let a = 1.7f32.powf(4.0 / 3.0);
        assert!(quant(a, 1.0, ROUND_TO_ZERO) < quant(a, 1.0, ROUND_STANDARD));

        // Only the escape codebook switches rounding, and it reconstructs no
        // more energy with round-to-zero.
        let input = [a, -a, a * 0.5, -a * 0.5, a, a, a * 0.25, a * 0.25];
        let mut scaled = [0.0f32; 8];
        abs_pow34(&mut scaled, &input);
        let standard = band_template(
            None,
            &input,
            &scaled,
            8,
            100,
            11,
            1.0,
            f32::INFINITY,
            ROUND_STANDARD,
        );
        let rtz = band_template(
            None,
            &input,
            &scaled,
            8,
            100,
            11,
            1.0,
            f32::INFINITY,
            ROUND_TO_ZERO,
        );
        assert!(
            rtz.energy < standard.energy,
            "escape energy {} is not below {}",
            rtz.energy,
            standard.energy
        );
    }
}
