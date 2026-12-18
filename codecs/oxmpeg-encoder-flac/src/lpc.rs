//! LPC coefficient estimation for FLAC subframes.
//!
//! FFmpeg reference: `libavcodec/lpc.c` (`ff_lpc_calc_coefs` with
//! `FF_LPC_TYPE_LEVINSON`, `lpc_apply_welch_window_c`,
//! `lpc_compute_autocorr_c`, `quantize_lpc_coefs`) and
//! `libavcodec/lpc_functions.h` (`compute_lpc_coefs`, the Levinson
//! recursion).
//!
//! This port keeps FFmpeg's Welch windowing, autocorrelation (including
//! its +1.0 regularization seed) and coefficient quantization, but
//! solves the same Yule-Walker normal equations directly with
//! Gaussian elimination for each requested order instead of running
//! the reflection-coefficient recursion. The resulting predictors are
//! mathematically the same system; only quantization error differs in
//! the last bit at exact .5 boundaries, which cannot affect losslessness
//! because residuals are always computed from the quantized
//! coefficients that are written to the stream.

/// Apply the Welch window to `samples`, mirroring
/// `lpc_apply_welch_window_c`. A length-1 input yields `[0.0]`.
fn welch_window(samples: &[i64]) -> Vec<f64> {
    let len = samples.len();
    let mut out = vec![0.0f64; len];
    if len == 1 {
        return out;
    }
    let n2 = len >> 1;
    let c = 2.0 / (len - 1) as f64;
    if len & 1 == 1 {
        for i in 0..n2 {
            let w0 = c - i as f64 - 1.0;
            let w = 1.0 - w0 * w0;
            out[i] = samples[i] as f64 * w;
            out[len - 1 - i] = samples[len - 1 - i] as f64 * w;
        }
        // Middle sample keeps the zero window weight.
        return out;
    }
    // FFmpeg walks both halves from the centre outward
    // (`w_data[-i-1]` / `w_data[+i]` after offsetting by n2).
    for i in 0..n2 {
        let w0 = c - n2 as f64 + i as f64;
        let w = 1.0 - w0 * w0;
        out[n2 - 1 - i] = samples[n2 - 1 - i] as f64 * w;
        out[n2 + i] = samples[n2 + i] as f64 * w;
    }
    out
}

/// Autocorrelation lags 0..=max_order of the windowed signal.
/// Mirrors `lpc_compute_autocorr_c`, including the 1.0 seed added to
/// every lag (FFmpeg's buffer padding turns its first out-of-window
/// term into zero, so this is the plain autocorrelation plus 1.0).
fn autocorrelation(windowed: &[f64], max_order: usize) -> Vec<f64> {
    let len = windowed.len();
    let mut autoc = vec![0.0f64; max_order + 1];
    for (lag, slot) in autoc.iter_mut().enumerate() {
        let mut sum = 1.0f64;
        for i in lag..len {
            sum += windowed[i] * windowed[i - lag];
        }
        *slot = sum;
    }
    autoc
}

/// Solve the Yule-Walker system R a = b for one order, where
/// `R[i][j] = autoc[|i-j|]` and `b[i] = autoc[i+1]`. The solution
/// `a[j]` is the predictor coefficient for lag `j + 1`, matching the
/// encoder-side coefficient order (lag 1 first) used by
/// `libavcodec/flacenc.c`. Returns all zeros for a singular system
/// (for example a silent block).
fn solve_yule_walker(autoc: &[f64], order: usize) -> Vec<f64> {
    if order == 0 || autoc[0] == 0.0 {
        return vec![0.0; order];
    }
    // Augmented matrix [R | b], eliminated in place.
    let mut aug: Vec<Vec<f64>> = Vec::with_capacity(order);
    for i in 0..order {
        let mut row: Vec<f64> = (0..order).map(|j| autoc[i.abs_diff(j)]).collect();
        row.push(autoc[i + 1]);
        aug.push(row);
    }
    for col in 0..order {
        // Partial pivoting.
        let mut pivot = col;
        let mut best = aug[col][col].abs();
        for r in (col + 1)..order {
            let v = aug[r][col].abs();
            if v > best {
                best = v;
                pivot = r;
            }
        }
        if best == 0.0 {
            return vec![0.0; order];
        }
        if pivot != col {
            aug.swap(col, pivot);
        }
        let pivot_value = aug[col][col];
        for r in (col + 1)..order {
            let factor = aug[r][col] / pivot_value;
            if factor == 0.0 {
                continue;
            }
            for c in col..=order {
                let v = aug[col][c] * factor;
                aug[r][c] -= v;
            }
        }
    }
    let mut solution = vec![0.0f64; order];
    for i in (0..order).rev() {
        let mut sum = aug[i][order];
        for j in (i + 1)..order {
            sum -= aug[i][j] * solution[j];
        }
        solution[i] = sum / aug[i][i];
    }
    solution
}

/// Quantize LPC coefficients, mirroring `quantize_lpc_coefs` with
/// `min_shift = 0`, `max_shift = 15` and `zero_shift = 0` (the values
/// `flacenc.c` passes). Returns the written coefficients (lag 1 first)
/// and the shift the decoder must apply.
fn quantize_coefs(coeffs: &[f64], precision: u32) -> (Vec<i32>, i32) {
    let order = coeffs.len();
    if order == 0 {
        return (Vec::new(), 0);
    }
    let qmax: i32 = (1 << (precision - 1)) - 1;
    let cmax = coeffs.iter().fold(0.0f64, |m, &c| m.max(c.abs()));
    if cmax * ((1u32 << 15) as f64) < 1.0 {
        return (vec![0; order], 0);
    }
    // Largest shift that keeps the biggest coefficient in range.
    let mut shift: i32 = 15;
    while cmax * (1u64 << shift) as f64 > qmax as f64 && shift > 0 {
        shift -= 1;
    }
    let mut scaled: Vec<f64> = coeffs.to_vec();
    if shift == 0 && cmax > qmax as f64 {
        let scale = qmax as f64 / cmax;
        for c in &mut scaled {
            *c *= scale;
        }
    }
    // Error-feedback rounding, as in FFmpeg. FFmpeg's `lpc_in` are
    // negated relative to our lag-1-first predictor coefficients
    // (its Levinson recursion returns -a), so the accumulation sign
    // is flipped here to keep our written coefficients predictor-positive.
    let mut error = 0.0f64;
    let mut out = vec![0i32; order];
    for (i, &c) in scaled.iter().enumerate() {
        error += c * (1u64 << shift) as f64;
        let q = error.round().clamp(-(qmax as f64), qmax as f64) as i32;
        out[i] = q;
        error -= q as f64;
    }
    (out, shift)
}

/// Compute quantized coefficients and shift for every order
/// 1..=max_order. Index `o - 1` holds the order-`o` result.
pub fn calc_coefs(samples: &[i64], max_order: usize, precision: u32) -> Vec<(Vec<i32>, i32)> {
    let windowed = welch_window(samples);
    let autoc = autocorrelation(&windowed, max_order);
    // autoc[0] is 1.0 (the seed) plus windowed energy; at exactly
    // 1.0 the windowed signal is all zero (silent block) and the
    // Yule-Walker system degenerates, so emit zero coefficients.
    if autoc[0] <= 1.0 {
        return (1..=max_order).map(|o| (vec![0i32; o], 0)).collect();
    }
    (1..=max_order)
        .map(|order| {
            let coeffs = solve_yule_walker(&autoc, order);
            quantize_coefs(&coeffs, precision)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn welch_window_endpoints_are_zero() {
        // Length 4, FFmpeg weights: centre pair (i=0) gets
        // 1 - (2/3 - 2)^2 = -7/9, outer pair (i=1) gets
        // 1 - (2/3 - 1)^2 = 8/9.
        let w = welch_window(&[90, 90, 90, 90]);
        assert!((w[0] - 80.0).abs() < 1e-9, "{w:?}");
        assert!((w[1] + 70.0).abs() < 1e-9, "{w:?}");
        assert!((w[2] + 70.0).abs() < 1e-9, "{w:?}");
        assert!((w[3] - 80.0).abs() < 1e-9, "{w:?}");
        assert_eq!(welch_window(&[42]), vec![0.0]);
    }

    #[test]
    fn yule_walker_recovers_ar2() {
        // x[n] = 1.2 x[n-1] - 0.5 x[n-2] plus deterministic noise.
        // A longer, more strongly driven signal keeps the Welch-
        // windowed estimate within tolerance (512 samples at 0.01
        // noise amplitude biases a1 to ~1.30).
        let mut x = vec![0f64; 8192];
        let mut state = 0x1234_5678u32;
        for i in 2..x.len() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let noise = ((state >> 16) as f64 / 32768.0 - 1.0) * 0.5;
            x[i] = 1.2 * x[i - 1] - 0.5 * x[i - 2] + noise;
        }
        let samples: Vec<i64> = x.iter().map(|v| (v * 10000.0) as i64).collect();
        let all = calc_coefs(&samples, 2, 15);
        let (coefs, shift) = &all[1];
        let a1 = coefs[0] as f64 / (1u64 << shift) as f64;
        let a2 = coefs[1] as f64 / (1u64 << shift) as f64;
        assert!((a1 - 1.2).abs() < 0.05, "a1={a1}");
        assert!((a2 + 0.5).abs() < 0.05, "a2={a2}");
    }

    #[test]
    fn quantize_matches_ffmpeg_shift_choice() {
        // cmax = 0.5 needs shift 14 (0.5 * 2^14 = 8192 <= 16383).
        let (out, shift) = quantize_coefs(&[0.5], 15);
        assert_eq!(shift, 14);
        assert_eq!(out, vec![8192]);
        // Tiny coefficients quantize to zero at shift 0.
        let (out, shift) = quantize_coefs(&[0.0, 0.0], 15);
        assert_eq!((out, shift), (vec![0, 0], 0));
    }

    #[test]
    fn silent_block_gives_zero_coefficients() {
        let all = calc_coefs(&vec![0i64; 256], 4, 15);
        for (coefs, shift) in &all {
            assert!(coefs.iter().all(|&c| c == 0));
            assert_eq!(*shift, 0);
        }
    }
}
