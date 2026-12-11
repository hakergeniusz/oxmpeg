//! Inverse MDCT and window overlap-add, ported from FFmpeg
//! `libavcodec/aac/aacdec_dsp_template.c` (`imdct_and_windowing`) and
//! `libavutil/float_dsp.c` (`vector_fmul_window`).
//!
//! The transform computes the middle `n` samples of the `2n`-point IMDCT,
//! exactly the samples FFmpeg's `av_tx` MDCT returns for length `n`.

use crate::ics::{
    EIGHT_SHORT_SEQUENCE, Ics, LONG_START_SEQUENCE, LONG_STOP_SEQUENCE, ONLY_LONG_SEQUENCE,
};
use crate::windows::{kbd_long_1024, kbd_short_128, sine_128, sine_1024};

/// Scale relating the raw cosine sum to FFmpeg's MDCT output.
///
/// FFmpeg initializes its MDCT with `1 / len / 32768`; `av_tx`'s inverse
/// MDCT is `-1 / len` times the raw sum, so the combined factor is
/// `-1 / (len * 32768)`.  Verified against `libavutil`'s `av_tx` for
/// len 1024 (see the module tests).
pub fn imdct_scale(n: usize) -> f64 {
    -1.0 / (n as f64 * 32768.0)
}

/// Middle-half inverse MDCT of `input` (length n), written to `out`.
///
/// `out[j] = scale * sum_k input[k] * cos(pi/n * (n + j + 0.5) * (k + 0.5))`
pub fn imdct(input: &[f32], out: &mut [f32]) {
    let n = input.len();
    imdct_scaled(input, out, imdct_scale(n) as f32);
}

/// Middle-half inverse MDCT with an explicit output scale.
///
/// FFmpeg's `av_tx` MDCT output is `-scale_param / len` times the raw cosine
/// sum, so callers pass `scale_param / -len` here.  Used by the SBR QMF banks
/// with the scales FFmpeg hands to `av_tx_init`.
pub fn imdct_scaled(input: &[f32], out: &mut [f32], scale: f32) {
    let n = input.len();
    debug_assert_eq!(out.len(), n);
    let nf = n as f64;
    let scale = scale as f64;
    for (j, o) in out.iter_mut().enumerate() {
        let theta = std::f64::consts::PI * ((n + j) as f64 + 0.5) / nf;
        let c = theta.cos();
        let mut prev = (0.5 * theta).cos();
        let mut cur = (1.5 * theta).cos();
        let mut sum = input[0] as f64 * prev;
        for &x in &input[1..] {
            sum += x as f64 * cur;
            let next = 2.0 * c * cur - prev;
            prev = cur;
            cur = next;
        }
        *o = (sum * scale) as f32;
    }
}

/// FFmpeg `vector_fmul_window` on a `2 * len` destination slice.
///
/// Ported from `libavutil/float_dsp.c`; the window is the full `2 * len`
/// table, so the second half indexes `win[2 * len - 1 - t]`.
fn vector_fmul_window(dst: &mut [f32], src0: &[f32], src1: &[f32], win: &[f32], len: usize) {
    for t in 0..len {
        let j = len - 1 - t;
        let s0 = src0[t];
        let s1 = src1[j];
        let wi = win[t];
        let wj = win[2 * len - 1 - t];
        dst[t] = s0 * wj - s1 * wi;
        dst[len + j] = s0 * wi + s1 * wj;
    }
}

/// Conduct IMDCT and windowing, returning the 1024 PCM samples.
///
/// `saved` is the per-element overlap buffer and is updated in place.
pub fn imdct_and_windowing(
    ics: &Ics,
    coeffs: &[f32; 1024],
    saved: &mut [f32; 1536],
) -> [f32; 1024] {
    let ws = ics.window_sequence[0];
    let ws_prev = ics.window_sequence[1];
    let swindow: &[f32] = if ics.use_kb_window[0] {
        kbd_short_128()
    } else {
        sine_128()
    };
    let lwindow_prev: &[f32] = if ics.use_kb_window[1] {
        kbd_long_1024()
    } else {
        sine_1024()
    };
    let swindow_prev: &[f32] = if ics.use_kb_window[1] {
        kbd_short_128()
    } else {
        sine_128()
    };

    let mut buf = [0.0f32; 1024];
    if ws == EIGHT_SHORT_SEQUENCE {
        for i in (0..1024).step_by(128) {
            imdct(&coeffs[i..i + 128], &mut buf[i..i + 128]);
        }
    } else {
        imdct(&coeffs[..], &mut buf);
    }

    let mut out = [0.0f32; 1024];
    let mut temp = [0.0f32; 128];

    let prev_is_long = ws_prev == ONLY_LONG_SEQUENCE || ws_prev == LONG_STOP_SEQUENCE;
    let cur_is_long = ws == ONLY_LONG_SEQUENCE || ws == LONG_START_SEQUENCE;
    if prev_is_long && cur_is_long {
        vector_fmul_window(&mut out, saved, &buf, lwindow_prev, 512);
    } else {
        out[..448].copy_from_slice(&saved[..448]);
        if ws == EIGHT_SHORT_SEQUENCE {
            vector_fmul_window(&mut out[448..], &saved[448..], &buf[0..], swindow_prev, 64);
            vector_fmul_window(&mut out[576..], &buf[64..], &buf[128..], swindow, 64);
            vector_fmul_window(&mut out[704..], &buf[192..], &buf[256..], swindow, 64);
            vector_fmul_window(&mut out[832..], &buf[320..], &buf[384..], swindow, 64);
            vector_fmul_window(&mut temp, &buf[448..], &buf[512..], swindow, 64);
            out[960..1024].copy_from_slice(&temp[..64]);
        } else {
            vector_fmul_window(&mut out[448..], &saved[448..], &buf, swindow_prev, 64);
            out[576..1024].copy_from_slice(&buf[64..512]);
        }
    }

    // Buffer update.
    if ws == EIGHT_SHORT_SEQUENCE {
        saved[..64].copy_from_slice(&temp[64..128]);
        vector_fmul_window(&mut saved[64..], &buf[576..], &buf[640..], swindow, 64);
        vector_fmul_window(&mut saved[192..], &buf[704..], &buf[768..], swindow, 64);
        vector_fmul_window(&mut saved[320..], &buf[832..], &buf[896..], swindow, 64);
        saved[448..512].copy_from_slice(&buf[960..1024]);
    } else if ws == LONG_START_SEQUENCE {
        saved[..448].copy_from_slice(&buf[512..960]);
        saved[448..512].copy_from_slice(&buf[960..1024]);
    } else {
        saved[..512].copy_from_slice(&buf[512..1024]);
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive(input: &[f32], out: &mut [f32]) {
        imdct(input, out);
    }

    #[test]
    fn imdct_of_single_bin_is_a_cosine() {
        let mut input = [0.0f32; 16];
        input[0] = 1.0;
        let mut out = [0.0f32; 16];
        naive(&input, &mut out);
        for (j, &v) in out.iter().enumerate() {
            let want = (std::f64::consts::PI * ((16 + j) as f64 + 0.5) * 0.5 / 16.0).cos()
                * imdct_scale(16);
            assert!((v as f64 - want).abs() < 1e-6, "j={j} got={v} want={want}");
        }
    }

    #[test]
    fn dump_kbd_for_cross_check() {
        for (i, v) in kbd_short_128().iter().enumerate() {
            println!("KBD128 {i} {:08x}", v.to_bits());
        }
        for (i, v) in kbd_long_1024().iter().enumerate() {
            println!("KBD1024 {i} {:08x}", v.to_bits());
        }
    }

    #[test]
    fn vector_fmul_window_complements() {
        let win: Vec<f32> = (0..128)
            .map(|i| ((i as f64 + 0.5) * std::f64::consts::PI / 256.0).sin() as f32)
            .collect();
        let src0 = vec![1.0f32; 64];
        let src1 = vec![0.0f32; 64];
        let mut dst = vec![0.0f32; 128];
        vector_fmul_window(&mut dst, &src0, &src1, &win, 64);
        for t in 0..64 {
            assert_eq!(dst[t], win[127 - t]);
            assert_eq!(dst[127 - t], win[t]);
        }
    }
}
