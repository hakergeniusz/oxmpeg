//! AAC encoder TNS (Temporal Noise Shaping), ported from FFmpeg
//! `libavcodec/aacenc_tns.c` (LGPL-2.1-or-later).
//!
//! For every window region the encoder fits a short LPC to the perceptually
//! weighted spectrum, quantizes the reflection coefficients onto the
//! decoder's `ff_tns_tmp2_map` grid and accepts the filter only when the
//! measured post-quantization prediction gain clears a block-type dependent
//! bar.  Accepted filters are applied to the MDCT coefficients *before*
//! quantization (`apply_tns`), and their description is written to the
//! bitstream (`encode_tns_info`).  The decoder's inverse TNS
//! (`oxmpeg-codec-aac/src/tns.rs`) reconstructs the original spectrum from
//! the dequantized coefficients.

use crate::bitwriter::BitWriter;
use crate::coder::{
    EIGHT_SHORT_SEQUENCE, LONG_START_SEQUENCE, LONG_STOP_SEQUENCE, PsyBand, SingleChannelElement,
};
use crate::tables::{
    TNS_MAX_BANDS_128, TNS_MAX_BANDS_1024, TNS_MIN_SFB_LONG, TNS_MIN_SFB_SHORT, TNS_TMP2_MAP,
};

/// `TNS_MAX_ORDER` from `libavcodec/aac.h`.
pub const TNS_MAX_ORDER: usize = 20;

/// `MAX_LPC_ORDER` from `libavcodec/lpc.h`.
const MAX_LPC_ORDER: usize = 32;

/// `TNS_Q_BITS`: coefficient resolution for long windows.
const TNS_Q_BITS: usize = 4;

/// `TNS_Q_BITS_IS8`: coefficient resolution for short windows.
const TNS_Q_BITS_IS8: usize = 4;

/// `TNS_PREDGAIN_GATE`: first gate, predicted LPC gain.
const TNS_PREDGAIN_GATE: f64 = 1.4;

/// `TNS_PG_C1_LONG`: minimum measured gain on long blocks.
///
/// The reference uses 1.4, calibrated against FFmpeg's `aacpsy` model.  The
/// 3GPP-inspired model here produces lower masking thresholds, which inflates
/// the gain measured on the weighted spectrum: at 1.4 TNS is accepted on
/// frames where it measurably lowers the decoded SNR.  4.0 keeps only filters
/// that are clearly predictive.
const TNS_PG_C1_LONG: f32 = 4.0;

/// `TNS_PG_C1_SHORT`: minimum measured gain on short blocks.
const TNS_PG_C1_SHORT: f32 = 3.2;

/// `TNS_PG_CLAMP`: upper bound, poles near the unit circle blow up.
const TNS_PG_CLAMP: f64 = 6.0;

/// `TNS_WEIGHT_FLOOR`: per-bin masking floor for the weighted spectrum.
const TNS_WEIGHT_FLOOR: f32 = 0.01;

/// Index of 44.1 kHz in FFmpeg's sample-rate tables (the only rate this
/// encoder supports).
const SAMPLE_RATE_INDEX: usize = 4;

/// Encoder-side TNS state of one channel (`TemporalNoiseShaping`).
#[derive(Debug, Clone)]
pub struct Tns {
    /// Whether any filter survived the search.
    pub present: bool,
    /// Number of filters per window.
    pub n_filt: [usize; 8],
    /// Length in scalefactor bands per filter.
    pub length: [[usize; 4]; 8],
    /// Filter direction (1: from the top band downwards).
    pub direction: [[bool; 4]; 8],
    /// LPC order per filter.
    pub order: [[usize; 4]; 8],
    /// Dequantized reflection coefficients (decoder's `tns.coef`).
    pub coef: [[[f32; TNS_MAX_ORDER]; 4]; 8],
    /// Quantized coefficient indices (`ff_tns_tmp2_map` index).
    pub coef_idx: [[[i32; TNS_MAX_ORDER]; 4]; 8],
    /// Highest scalefactor band covered by an accepted filter.  `finalize_bands`
    /// raises `max_sfb` to it so the decoder never truncates the filter region.
    pub top_band: usize,
    /// Whether an accepted filter runs backward.  A forward filter only
    /// predicts from lower bands, so the decoder truncating its region at
    /// `max_sfb` still reconstructs every coded band exactly; a backward one
    /// starts at the top and must see the whole region.
    pub raise_max_sfb: bool,
}

impl Default for Tns {
    fn default() -> Self {
        Self {
            present: false,
            n_filt: [0; 8],
            length: [[0; 4]; 8],
            direction: [[false; 4]; 8],
            order: [[0; 4]; 8],
            coef: [[[0.0; TNS_MAX_ORDER]; 4]; 8],
            coef_idx: [[[0; TNS_MAX_ORDER]; 4]; 8],
            top_band: 0,
            raise_max_sfb: false,
        }
    }
}

/// `TNS_MAX_BANDS` for the current window sequence at 44.1 kHz, clamped to
/// the band count.  This is the `mmm` both the search/apply side and the
/// decoder use once `finalize_bands` has raised `max_sfb`.
pub fn tns_max_bands(sce: &SingleChannelElement) -> usize {
    let bands = if sce.window_sequence == EIGHT_SHORT_SEQUENCE {
        TNS_MAX_BANDS_128[SAMPLE_RATE_INDEX] as usize
    } else {
        TNS_MAX_BANDS_1024[SAMPLE_RATE_INDEX] as usize
    };
    bands.min(sce.num_swb)
}

/// `tns_min_sfb[is8][samplerate_index]`.
fn tns_min_sfb(is8: bool) -> usize {
    if is8 {
        TNS_MIN_SFB_SHORT[SAMPLE_RATE_INDEX] as usize
    } else {
        TNS_MIN_SFB_LONG[SAMPLE_RATE_INDEX] as usize
    }
}

/// `quant_array_idx`: index of the nearest value in `arr`.
fn quant_array_idx(val: f32, arr: &[f32]) -> usize {
    let mut index = 0;
    let mut min_err = f32::INFINITY;
    for (i, &v) in arr.iter().enumerate() {
        let err = (val - v) * (val - v);
        if err < min_err {
            min_err = err;
            index = i;
        }
    }
    index
}

/// `quantize_coefs`: nearest `ff_tns_tmp2_map` entry, in place.
fn quantize_coefs(coef: &[f64], idx: &mut [i32], lpc: &mut [f32], order: usize, c_bits: bool) {
    let quant_arr = TNS_TMP2_MAP[usize::from(c_bits)];
    for i in 0..order {
        idx[i] = quant_array_idx(coef[i] as f32, quant_arr) as i32;
        lpc[i] = quant_arr[idx[i] as usize];
    }
}

/// `compress_coeffs`: shift coefficients that fit the compressed map.
/// Returns whether compression is possible.  Unlike the C original this
/// works on a caller-provided copy, so repeated bitstream writes of the same
/// frame (the rate-control retry loop) stay idempotent.
fn compress_coeffs(coef: &mut [i32], order: usize, c_bits: bool) -> u32 {
    let low_idx = if c_bits { 4 } else { 2 };
    let shift_val = if c_bits { 8 } else { 4 };
    let high_idx = if c_bits { 11 } else { 5 };
    if coef[..order].iter().any(|&c| c >= low_idx && c <= high_idx) {
        return 0;
    }
    for c in &mut coef[..order] {
        if *c > high_idx {
            *c -= shift_val;
        }
    }
    1
}

/// Encode TNS data (`ff_aac_encode_tns_info`, table 4.48).  The caller
/// writes the `tns_data_present` bit.
pub fn encode_tns_info(bw: &mut BitWriter, sce: &SingleChannelElement) {
    let tns = &sce.tns;
    if !tns.present {
        return;
    }
    let is8 = sce.window_sequence == EIGHT_SHORT_SEQUENCE;
    let c_bits = if is8 {
        TNS_Q_BITS_IS8 == 4
    } else {
        TNS_Q_BITS == 4
    };
    for i in 0..sce.num_windows {
        bw.put_bits(2 - u32::from(is8), tns.n_filt[i] as u32);
        if tns.n_filt[i] == 0 {
            continue;
        }
        bw.put_bits(1, u32::from(c_bits));
        for filt in 0..tns.n_filt[i] {
            bw.put_bits(6 - 2 * u32::from(is8), tns.length[i][filt] as u32);
            bw.put_bits(5 - 2 * u32::from(is8), tns.order[i][filt] as u32);
            if tns.order[i][filt] == 0 {
                continue;
            }
            bw.put_bits(1, u32::from(tns.direction[i][filt]));
            let mut coef = tns.coef_idx[i][filt];
            let coef_compress = compress_coeffs(&mut coef, tns.order[i][filt], c_bits);
            bw.put_bits(1, coef_compress);
            let coef_len = u32::from(c_bits) + 3 - coef_compress;
            for w in 0..tns.order[i][filt] {
                bw.put_bits(coef_len, coef[w] as u32);
            }
        }
    }
}

/// Levinson recursion from `lpc_functions.h` with `lpc_stride = 0` and
/// `normalize = 0`; identical to the decoder's `compute_lpc_coefs`, so the
/// encoder applies exactly the all-pole filter the decoder inverts.
fn compute_lpc_coefs(autoc: &[f32], max_order: usize, lpc: &mut [f32]) {
    for i in 0..max_order {
        let r = -autoc[i];
        lpc[i] = r;
        for j in 0..(i + 1) >> 1 {
            let f = lpc[j];
            let b = lpc[i - 1 - j];
            lpc[j] = f + r * b;
            lpc[i - 1 - j] = b + r * f;
        }
    }
}

/// Apply the TNS filters to the MDCT coefficients before quantization
/// (`ff_aac_apply_tns`).
///
/// The C version is the decoder's inverse with a plus sign: it predicts from
/// a snapshot of the pre-filter spectrum (`hist`), so the decoder's
/// `coeffs[start] -= coeffs[start - i*inc] * lpc[i-1]` recursion reconstructs
/// the original coefficients exactly in the absence of quantization error.
/// `mmm` must equal the value the decoder will use
/// (`min(tns_max_bands, max_sfb)`); `finalize_bands` guarantees it by raising
/// `max_sfb` to `tns.top_band`.
pub fn apply_tns(sce: &mut SingleChannelElement, mmm: usize) {
    let hist = sce.coeffs;
    for w in 0..sce.num_windows {
        let mut bottom = sce.num_swb;
        for filt in 0..sce.tns.n_filt[w] {
            let top = bottom;
            bottom = top.saturating_sub(sce.tns.length[w][filt]);
            let order = sce.tns.order[w][filt];
            if order == 0 {
                continue;
            }
            let mut lpc = [0.0f32; TNS_MAX_ORDER];
            compute_lpc_coefs(&sce.tns.coef[w][filt], order, &mut lpc);

            let start_band = sce.swb_offset[bottom.min(mmm)] as usize;
            let end_band = sce.swb_offset[top.min(mmm)] as usize;
            if end_band <= start_band {
                continue;
            }
            let size = end_band - start_band;
            let inc: isize = if sce.tns.direction[w][filt] { -1 } else { 1 };
            let mut start = if sce.tns.direction[w][filt] {
                end_band - 1
            } else {
                start_band
            };
            start += w * 128;
            for m in 0..size {
                for i in 1..=m.min(order) {
                    let src = (start as isize - (i as isize) * inc) as usize;
                    sce.coeffs[start] += lpc[i - 1] * hist[src];
                }
                start = (start as isize + inc) as usize;
            }
        }
    }
}

/// Schur recursion from `lpc.c` (`compute_ref_coefs`), double precision as
/// in `ff_lpc_calc_ref_coefs_f`.
fn compute_ref_coefs(
    autoc: &[f64],
    max_order: usize,
    reference: &mut [f64],
    mut error: Option<&mut [f64]>,
) {
    let mut gen0 = [0.0f64; MAX_LPC_ORDER];
    let mut gen1 = [0.0f64; MAX_LPC_ORDER];
    gen0[..max_order].copy_from_slice(&autoc[1..=max_order]);
    gen1[..max_order].copy_from_slice(&autoc[1..=max_order]);
    let mut err = autoc[0];
    reference[0] = -gen1[0] / if err != 0.0 { err } else { 1.0 };
    err += gen1[0] * reference[0];
    if let Some(e) = error.as_deref_mut() {
        e[0] = err;
    }
    for i in 1..max_order {
        for j in 0..max_order - i {
            gen1[j] = gen1[j + 1] + reference[i - 1] * gen0[j];
            gen0[j] += gen1[j + 1] * reference[i - 1];
        }
        reference[i] = -gen1[0] / if err != 0.0 { err } else { 1.0 };
        err += gen1[0] * reference[i];
        if let Some(e) = error.as_deref_mut() {
            e[i] = err;
        }
    }
}

/// Autocorrelation from `lpc.c` (`lpc_compute_autocorr_c`).
///
/// The C loop reads `data[-1]` on its first tap; `windowed_samples` is offset
/// into a zeroed buffer, so that element is always zero and the port simply
/// skips it.
fn lpc_compute_autocorr(data: &[f64], len: usize, lag: usize, autoc: &mut [f64]) {
    let mut j = 0;
    while j < lag {
        let mut sum0 = 1.0f64;
        let mut sum1 = 1.0f64;
        for i in j..len {
            sum0 += data[i] * data[i - j];
            if i > j {
                sum1 += data[i] * data[i - j - 1];
            }
        }
        autoc[j] = sum0;
        autoc[j + 1] = sum1;
        j += 2;
    }
    if j == lag {
        let mut sum = 1.0f64;
        // The C loop starts at i = j - 1 and reads data[-1] (zero, see above).
        for i in j..len {
            sum += data[i] * data[i - j];
        }
        autoc[j] = sum;
    }
}

/// `ff_lpc_calc_ref_coefs_f`: reflection coefficients and the average
/// prediction error ratio (the "gain" the gates compare).
fn lpc_calc_ref_coefs(
    samples: &[f32],
    len: usize,
    order: usize,
    reference: &mut [f64; MAX_LPC_ORDER],
    apply_window: bool,
) -> f64 {
    let mut windowed = [0.0f64; 1024];
    let a = 0.5f64;
    let b = 1.0 - a;
    for i in 0..=len / 2 {
        let weight = if apply_window {
            a - b * (2.0 * std::f64::consts::PI * i as f64 / (len - 1) as f64).cos()
        } else {
            1.0
        };
        windowed[i] = weight * samples[i] as f64;
        windowed[len - 1 - i] = weight * samples[len - 1 - i] as f64;
    }
    let mut autoc = [0.0f64; MAX_LPC_ORDER + 1];
    lpc_compute_autocorr(&windowed, len, order, &mut autoc);
    let signal = autoc[0];
    let mut error = [0.0f64; MAX_LPC_ORDER + 1];
    compute_ref_coefs(&autoc, order, reference, Some(&mut error));
    let mut avg_err = 0.0f64;
    for &e in &error[..order] {
        avg_err = (avg_err + e) / 2.0;
    }
    if avg_err != 0.0 {
        signal / avg_err
    } else {
        f64::NAN
    }
}

/// Short blocks, pooled per scalefactor group: one filter per group so the
/// shared scalefactor sees uniform residuals; all-or-none accept
/// (`search_for_tns_short_pooled`).
///
/// The C original consults the NMR coder's run-scoped Schmitt state to hold a
/// decision across consecutive short frames.  This encoder has no NMR coder,
/// so the base bar applies (the `in_run == 0` branch of the reference).
fn search_for_tns_short_pooled(
    sce: &mut SingleChannelElement,
    psy_bands: &[PsyBand; 128],
    mmm: usize,
) {
    let sfb_start = tns_min_sfb(true).min(mmm);
    let sfb_end = sce.num_swb.min(mmm);
    let c_bits = TNS_Q_BITS_IS8 == 4;
    let ord_g = 7;
    if sfb_end.saturating_sub(sfb_start) == 0 {
        return;
    }
    let c_lo = sce.swb_offset[sfb_start] as usize;
    let c_hi = sce.swb_offset[sfb_end] as usize;
    let clen = c_hi - c_lo;
    if clen <= 2 * ord_g {
        return;
    }

    let mut count = 0;
    let mut wh = 0;
    while wh < sce.num_windows {
        let gl = sce.group_len[wh] as usize;
        let mut coefs = [0.0f64; MAX_LPC_ORDER];
        let mut pooled = [0.0f32; 1024];
        let mut lpc_q = [0.0f32; TNS_MAX_ORDER];
        let mut ok = true;

        // Per-window weighted spectra, concatenated over the group.
        for w2 in 0..gl {
            let w = wh + w2;
            let mut maxrms = 0.0f32;
            for g in sfb_start..sfb_end {
                let s0 = sce.swb_offset[g] as usize;
                let s1 = sce.swb_offset[g + 1] as usize;
                let rms =
                    (psy_bands[w * 16 + g].threshold.max(0.0) / (s1 - s0).max(1) as f32).sqrt();
                maxrms = maxrms.max(rms);
            }
            let floorrms = (maxrms * TNS_WEIGHT_FLOOR).max(1e-9);
            for g in sfb_start..sfb_end {
                let s0 = sce.swb_offset[g] as usize;
                let s1 = sce.swb_offset[g + 1] as usize;
                let rms =
                    (psy_bands[w * 16 + g].threshold.max(0.0) / (s1 - s0).max(1) as f32).sqrt();
                let wgt = 1.0 / rms.max(floorrms);
                for k in s0..s1 {
                    pooled[w2 * clen + (k - c_lo)] = sce.coeffs[w * 128 + k] * wgt;
                }
            }
        }

        let gain = lpc_calc_ref_coefs(&pooled, clen * gl, ord_g, &mut coefs, false);
        if !gain.is_finite() || gain < TNS_PREDGAIN_GATE || gain > TNS_PG_CLAMP {
            wh += gl;
            continue;
        }
        for c in &mut coefs[..ord_g] {
            *c = -*c;
        }
        quantize_coefs(
            &coefs,
            &mut sce.tns.coef_idx[wh][0],
            &mut sce.tns.coef[wh][0],
            ord_g,
            c_bits,
        );
        compute_lpc_coefs(&sce.tns.coef[wh][0], ord_g, &mut lpc_q);

        // Every window must clear the measured post-quantization bar.
        let mut gmin = f32::MAX;
        for w2 in 0..gl {
            let msrc = &pooled[w2 * clen..(w2 + 1) * clen];
            let mut orig_e = 0.0f32;
            let mut filt_e = 0.0f32;
            for m in 0..clen {
                let mut acc = msrc[m];
                for i in 1..=m.min(ord_g) {
                    acc += lpc_q[i - 1] * msrc[m - i];
                }
                orig_e += msrc[m] * msrc[m];
                filt_e += acc * acc;
            }
            gmin = gmin.min(orig_e / filt_e.max(1e-9));
        }
        if gmin < TNS_PG_C1_SHORT {
            ok = false;
        }

        if ok {
            for w2 in 0..gl {
                let w = wh + w2;
                sce.tns.n_filt[w] = 1;
                sce.tns.length[w][0] = sfb_end - sfb_start;
                sce.tns.order[w][0] = ord_g;
                sce.tns.direction[w][0] = false;
                if w2 != 0 {
                    sce.tns.coef_idx[w][0] = sce.tns.coef_idx[wh][0];
                    sce.tns.coef[w][0] = sce.tns.coef[wh][0];
                }
                count += 1;
            }
        }
        wh += gl;
    }
    sce.tns.present = count != 0;
    if count != 0 {
        sce.tns.top_band = mmm;
    }
}

/// Search per window (long) or per group (short) for TNS filters
/// (`ff_aac_search_for_tns`).
///
/// `time_buf` is the windowed time-domain frame (`ret_buf`: 2048 samples for
/// a long window, 8 x 256 for short ones), used to orient the filter towards
/// the loud half of the signal.  `psy_bands` supplies the masking thresholds
/// for the weighted LPC fit.
pub fn search_for_tns(
    sce: &mut SingleChannelElement,
    psy_bands: &[PsyBand; 128],
    time_buf: &[f32],
) {
    let is8 = sce.window_sequence == EIGHT_SHORT_SEQUENCE;
    // PNS is not implemented, so the reference's `tns_max_nonpns` cap
    // reduces to this.  Unlike the C, `max_sfb` is not consulted: it still
    // holds the previous frame's value here, and `finalize_bands` later
    // raises it to cover every accepted filter region.
    let mmm = tns_max_bands(sce);
    let c_bits = if is8 {
        TNS_Q_BITS_IS8 == 4
    } else {
        TNS_Q_BITS == 4
    };
    let sfb_start = tns_min_sfb(is8).min(mmm);
    let sfb_end = sce.num_swb.min(mmm);
    let order = if is8 { 7 } else { 12 };
    let slant = match sce.window_sequence {
        LONG_STOP_SEQUENCE => Some(true),
        LONG_START_SEQUENCE => Some(false),
        _ => None,
    };
    let sfb_len = sfb_end.saturating_sub(sfb_start);
    let coef_len = sce.swb_offset[sfb_end] as i32 - sce.swb_offset[sfb_start] as i32;
    let n_filt = if is8 {
        1
    } else if order != TNS_MAX_ORDER {
        2
    } else {
        3
    };
    let ord_g = order / n_filt;

    sce.tns = Tns::default();
    if coef_len <= 0 || sfb_len == 0 {
        return;
    }
    if is8 {
        search_for_tns_short_pooled(sce, psy_bands, mmm);
        return;
    }

    // Time-domain window length backing one coding window: a long MDCT block
    // is fed 2048 windowed samples.
    let tlen = 2048;
    let mut count = 0;

    for w in 0..sce.num_windows {
        let mut any = false;

        // The filter runs in the direction of the signal's temporal energy,
        // keeping quantization noise in the loud masked part.
        let tw = &time_buf[w * tlen..(w + 1) * tlen];
        let e_early: f32 = tw[..tlen / 2].iter().map(|v| v * v).sum();
        let e_late: f32 = tw[tlen / 2..].iter().map(|v| v * v).sum();
        let tdir = e_early > e_late;

        // Walk the regions exactly as the decoder does: filter 0 is the
        // topmost region, each next filter the region below it, clamped to
        // mmm.  Every filter gets its own LPC over its own region.
        let mut top_sfb = sce.num_swb;
        for filt in 0..n_filt {
            let mut coefs = [0.0f64; MAX_LPC_ORDER];
            let mut wspec = [0.0f32; 1024];
            let mut tmp = [0.0f32; 1024];
            let mut lpc_q = [0.0f32; TNS_MAX_ORDER];
            let len_sfb = if filt == n_filt - 1 {
                sfb_len - filt * (sfb_len / n_filt)
            } else {
                sfb_len / n_filt
            };
            let bot_sfb = top_sfb.saturating_sub(len_sfb);
            let g_lo = bot_sfb.min(mmm);
            let g_hi = top_sfb.min(mmm);
            let c_lo = sce.swb_offset[g_lo] as usize;
            let c_hi = sce.swb_offset[g_hi] as usize;
            let dir = slant.unwrap_or(tdir);

            sce.tns.length[w][filt] = len_sfb;
            sce.tns.order[w][filt] = 0; // default: region carries no filter
            top_sfb = bot_sfb;

            if c_hi <= c_lo || c_hi - c_lo <= 2 * ord_g {
                continue;
            }
            let clen = c_hi - c_lo;

            // Fit LPC on the perceptually weighted spectrum X/sqrt(thr),
            // floored so a near-zero threshold cannot blow up one bin.
            let mut maxrms = 0.0f32;
            for g in g_lo..g_hi {
                let s0 = sce.swb_offset[g] as usize;
                let s1 = sce.swb_offset[g + 1] as usize;
                let rms =
                    (psy_bands[w * 16 + g].threshold.max(0.0) / (s1 - s0).max(1) as f32).sqrt();
                maxrms = maxrms.max(rms);
            }
            let floorrms = (maxrms * TNS_WEIGHT_FLOOR).max(1e-9);
            for g in g_lo..g_hi {
                let s0 = sce.swb_offset[g] as usize;
                let s1 = sce.swb_offset[g + 1] as usize;
                let rms =
                    (psy_bands[w * 16 + g].threshold.max(0.0) / (s1 - s0).max(1) as f32).sqrt();
                let wgt = 1.0 / rms.max(floorrms);
                for k in s0..s1 {
                    wspec[k - c_lo] = sce.coeffs[w * 128 + k] * wgt;
                }
            }
            // Long blocks keep the Hann window over the region.
            let gain = lpc_calc_ref_coefs(&wspec, clen, ord_g, &mut coefs, true);
            if !gain.is_finite() || gain < TNS_PREDGAIN_GATE || gain > TNS_PG_CLAMP {
                continue;
            }
            // Negate: the LPC sign convention is opposite to what the MA
            // filter needs; fed unnegated it anti-whitens.
            for c in &mut coefs[..ord_g] {
                *c = -*c;
            }

            quantize_coefs(
                &coefs,
                &mut sce.tns.coef_idx[w][filt],
                &mut sce.tns.coef[w][filt],
                ord_g,
                c_bits,
            );
            compute_lpc_coefs(&sce.tns.coef[w][filt], ord_g, &mut lpc_q);

            // Apply the quantized filter to the weighted spectrum and measure.
            let inc: isize = if dir { -1 } else { 1 };
            let mut orig_e = 0.0f32;
            let mut filt_e = 0.0f32;
            for m in 0..clen {
                let idx = if dir { clen - 1 - m } else { m };
                let mut acc = wspec[idx];
                for i in 1..=m.min(ord_g) {
                    acc += lpc_q[i - 1] * wspec[(idx as isize - (i as isize) * inc) as usize];
                }
                tmp[idx] = acc;
            }
            for m in 0..clen {
                orig_e += wspec[m] * wspec[m];
                filt_e += tmp[m] * tmp[m];
            }
            let filt_e = filt_e.max(1e-9);

            // Keep only if the measured post-quantization gain clears C1.
            if orig_e < TNS_PG_C1_LONG * filt_e {
                continue;
            }
            sce.tns.order[w][filt] = ord_g;
            sce.tns.direction[w][filt] = dir;
            any = true;
            sce.tns.top_band = sce.tns.top_band.max(g_hi);
            sce.tns.raise_max_sfb |= dir;
        }
        sce.tns.n_filt[w] = if any { n_filt } else { 0 };
        if any {
            count += 1;
        }
    }
    sce.tns.present = count != 0;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coder::{EIGHT_SHORT_SEQUENCE, ONLY_LONG_SEQUENCE};

    /// Fill the spectrum with a strongly predictable AR(2) process, one
    /// independent run per window.
    fn fill_ar(sce: &mut SingleChannelElement) {
        let mut seed = 0x1234_5678u32;
        let mut rand = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        };
        // One continuous AR(2) run per window: 1024 coefficients in the long
        // layout, 128 per short window.
        for w in 0..sce.num_windows {
            let len = if sce.num_windows == 1 { 1024 } else { 128 };
            let (mut x1, mut x2) = (0.0f32, 0.0f32);
            for i in 0..len {
                let x = 1.3 * x1 - 0.6 * x2 + rand() * 0.15;
                x2 = x1;
                x1 = x;
                sce.coeffs[w * 128 + i] = x;
            }
        }
    }

    fn flat_bands() -> [PsyBand; 128] {
        let mut bands = [PsyBand::default(); 128];
        for b in &mut bands {
            b.threshold = 1.0;
        }
        bands
    }

    /// The decoder's inverse TNS (`oxmpeg-codec-aac/src/tns.rs`, decode
    /// branch), reproduced here to prove the encoder filter is invertible.
    fn decoder_inverse(
        coeffs: &mut [f32; 1024],
        tns: &Tns,
        num_windows: usize,
        num_swb: usize,
        swb_offset: &[u16],
        mmm: usize,
    ) {
        for w in 0..num_windows {
            let mut bottom = num_swb;
            for filt in 0..tns.n_filt[w] {
                let top = bottom;
                bottom = top.saturating_sub(tns.length[w][filt]);
                let order = tns.order[w][filt];
                if order == 0 {
                    continue;
                }
                let mut lpc = [0.0f32; TNS_MAX_ORDER];
                compute_lpc_coefs(&tns.coef[w][filt], order, &mut lpc);
                let start_band = swb_offset[bottom.min(mmm)] as usize;
                let end_band = swb_offset[top.min(mmm)] as usize;
                if end_band <= start_band {
                    continue;
                }
                let size = end_band - start_band;
                let inc: isize = if tns.direction[w][filt] { -1 } else { 1 };
                let mut start = if tns.direction[w][filt] {
                    end_band - 1
                } else {
                    start_band
                };
                start += w * 128;
                for m in 0..size {
                    for i in 1..=m.min(order) {
                        let src = (start as isize - (i as isize) * inc) as usize;
                        coeffs[start] -= coeffs[src] * lpc[i - 1];
                    }
                    start = (start as isize + inc) as usize;
                }
            }
        }
    }

    #[test]
    fn lpc_gain_of_predictable_signal_is_high() {
        let mut x = [0.0f32; 256];
        let (mut x1, mut x2) = (0.0f32, 0.0f32);
        for (i, v) in x.iter_mut().enumerate() {
            let n = ((i * 2654435761) % 1000) as f32 / 1000.0 - 0.5;
            *v = 1.2 * x1 - 0.61 * x2 + 0.2 * n;
            x2 = x1;
            x1 = *v;
        }
        let mut reference = [0.0f64; MAX_LPC_ORDER];
        let gain = lpc_calc_ref_coefs(&x, x.len(), 6, &mut reference, true);
        assert!(
            gain > TNS_PREDGAIN_GATE,
            "AR(2) gain {gain} should clear the gate"
        );
        assert!(reference[..6].iter().all(|r| r.abs() <= 1.0));
    }

    #[test]
    fn quantize_coefs_maps_to_nearest_grid_point() {
        for (idx, &v) in TNS_TMP2_MAP[1].iter().enumerate() {
            let mut out = [0i32; TNS_MAX_ORDER];
            let mut lpc = [0.0f32; TNS_MAX_ORDER];
            quantize_coefs(&[v as f64], &mut out, &mut lpc, 1, true);
            assert_eq!(out[0] as usize, idx);
            assert_eq!(lpc[0], v);
        }
    }

    #[test]
    fn compress_coeffs_only_shifts_out_of_range_indices() {
        // All indices above the compressible low range: shifted by 8.
        let mut coef = [12, 13, 15, 0];
        assert_eq!(compress_coeffs(&mut coef, 3, true), 1);
        assert_eq!(&coef[..3], &[4, 5, 7]);
        // Any index inside [4, 11] forbids compression, nothing shifts.
        let mut coef = [12, 5, 15, 0];
        assert_eq!(compress_coeffs(&mut coef, 3, true), 0);
        assert_eq!(&coef[..3], &[12, 5, 15]);
    }

    #[test]
    fn search_selects_long_filters_on_ar_spectrum() {
        let mut sce = SingleChannelElement::default();
        sce.set_window(ONLY_LONG_SEQUENCE, [false; 2], [1, 0, 0, 0, 0, 0, 0, 0]);
        fill_ar(&mut sce);
        let mut time = [0.0f32; 2048];
        for (i, v) in time.iter_mut().enumerate() {
            // Early energy above late energy: the filter must run forward.
            *v = if i < 1024 { 1.0 } else { 0.25 };
        }
        search_for_tns(&mut sce, &flat_bands(), &time);
        assert!(sce.tns.present, "no TNS filter accepted on AR spectrum");
        assert!(sce.tns.n_filt[0] > 0);
        assert!(sce.tns.top_band > 0);
        let dirs: Vec<bool> = (0..sce.tns.n_filt[0])
            .filter(|&f| sce.tns.order[0][f] != 0)
            .map(|f| sce.tns.direction[0][f])
            .collect();
        assert!(!dirs.is_empty());
        // The reference derives `dir` from `tdir = e_early > e_late`: more
        // energy in the first half selects the backward (top-down) filter.
        assert!(
            dirs.iter().all(|&d| d),
            "early-energy frame must run backward"
        );
    }

    #[test]
    fn search_selects_short_pooled_filters_on_ar_spectrum() {
        let mut sce = SingleChannelElement::default();
        sce.set_window(EIGHT_SHORT_SEQUENCE, [false; 2], [2, 0, 2, 0, 2, 0, 2, 0]);
        fill_ar(&mut sce);
        let time = [0.0f32; 2048];
        search_for_tns(&mut sce, &flat_bands(), &time);
        assert!(sce.tns.present, "no pooled short TNS filter accepted");
        let accepted: Vec<usize> = (0..8).filter(|&w| sce.tns.n_filt[w] == 1).collect();
        assert!(!accepted.is_empty());
        for w in accepted {
            assert_eq!(sce.tns.order[w][0], 7);
            // Group members share the pooled filter.
            if w % 2 == 1 {
                assert_eq!(sce.tns.coef_idx[w][0], sce.tns.coef_idx[w - 1][0]);
            }
        }
    }

    #[test]
    fn apply_tns_is_inverted_by_the_decoder_recursion() {
        for backward in [false, true] {
            let mut sce = SingleChannelElement::default();
            sce.set_window(ONLY_LONG_SEQUENCE, [false; 2], [1, 0, 0, 0, 0, 0, 0, 0]);
            fill_ar(&mut sce);
            let mmm = tns_max_bands(&sce);
            sce.tns.n_filt[0] = 2;
            sce.tns.length[0][0] = 12;
            sce.tns.length[0][1] = 13;
            for filt in 0..2 {
                sce.tns.order[0][filt] = 6;
                sce.tns.direction[0][filt] = backward;
                for i in 0..6 {
                    let idx = (i * 3 + filt + 1) % 16;
                    sce.tns.coef_idx[0][filt][i] = idx as i32;
                    sce.tns.coef[0][filt][i] = TNS_TMP2_MAP[1][idx];
                }
            }
            let original = sce.coeffs;
            apply_tns(&mut sce, mmm);
            assert_ne!(sce.coeffs, original, "filter must change the spectrum");
            let tns = sce.tns.clone();
            decoder_inverse(
                &mut sce.coeffs,
                &tns,
                sce.num_windows,
                sce.num_swb,
                &sce.swb_offset,
                mmm,
            );
            for i in 0..1024 {
                assert!(
                    (sce.coeffs[i] - original[i]).abs() <= 1e-3 * original[i].abs().max(1.0),
                    "backward {backward}: bin {i} not reconstructed: {} vs {}",
                    sce.coeffs[i],
                    original[i]
                );
            }
        }
    }
}
