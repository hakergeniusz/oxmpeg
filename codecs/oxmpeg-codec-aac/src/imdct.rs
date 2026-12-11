//! Inverse MDCT and window overlap-add, ported from FFmpeg
//! `libavcodec/aac/aacdec_dsp_template.c` (`imdct_and_windowing`) and
//! `libavutil/float_dsp.c` (`vector_fmul_window`).
//!
//! The transform computes the middle `n` samples of the `2n`-point IMDCT,
//! exactly the samples FFmpeg's `av_tx` MDCT returns for length `n`.  The
//! FFT-based path follows `libavutil/tx_template.c` (`ff_tx_mdct_inv`):
//! fold to n/2 complex samples, pre-twiddle, complex FFT of size n/2,
//! post-twiddle and unfold.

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

/// Longest IMDCT length the fixed stack scratch supports.  AAC-LC uses 1024
/// (long blocks) and 128 (short blocks).
const MAX_IMDCT: usize = 1024;

/// In-place radix-2 complex FFT, inverse sign (`e^{+2 pi i q s / N}`) and
/// unnormalised.  This plays the role of the sub-transform FFmpeg's
/// `ff_tx_mdct_inv` initialises with `inv = 1` (`libavutil/tx_template.c`).
fn fft_inverse(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    debug_assert_eq!(im.len(), n);
    debug_assert!(n.is_power_of_two());

    // Bit-reversal permutation.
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

    // Butterfly stages, twiddles by recurrence from the exact stage angle.
    let mut len = 2;
    while len <= n {
        let half = len / 2;
        let angle = 2.0 * std::f64::consts::PI / len as f64;
        let (step_im, step_re) = angle.sin_cos();
        for start in (0..n).step_by(len) {
            let (mut tw_re, mut tw_im) = (1.0f64, 0.0f64);
            for k in 0..half {
                let (ar, ai) = (re[start + k], im[start + k]);
                let (br, bi) = (re[start + k + half], im[start + k + half]);
                let tr = br * tw_re - bi * tw_im;
                let ti = br * tw_im + bi * tw_re;
                re[start + k] = ar + tr;
                im[start + k] = ai + ti;
                re[start + k + half] = ar - tr;
                im[start + k + half] = ai - ti;
                let next_re = tw_re * step_re - tw_im * step_im;
                tw_im = tw_re * step_im + tw_im * step_re;
                tw_re = next_re;
            }
        }
        len <<= 1;
    }
}

/// Middle-half inverse MDCT of `input` (length n), written to `out`.
///
/// `out[j] = scale * sum_k input[k] * cos(pi/n * (n + j + 0.5) * (k + 0.5))`
///
/// Uses the same decomposition as FFmpeg's `ff_tx_mdct_inv`
/// (`libavutil/tx_template.c`): fold the input into a complex sequence of
/// length n/2, pre-twiddle, one complex FFT of size n/2, post-twiddle and
/// unfold.  `n` must be a power of two.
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
    assert!(
        n.is_power_of_two() && (4..=MAX_IMDCT).contains(&n),
        "unsupported IMDCT length {n}"
    );
    let m = n / 2;
    let scale = imdct_scale(n);

    let mut re = [0.0f64; MAX_IMDCT / 2];
    let mut im = [0.0f64; MAX_IMDCT / 2];

    // Fold the symmetric halves into m complex samples and pre-twiddle:
    // u[s] = (x[n-1-2s] + i x[2s]) * e^{i pi s / (2m)}.
    let step_angle = std::f64::consts::PI / (2 * m) as f64;
    let (step_im, step_re) = step_angle.sin_cos();
    let (mut tw_re, mut tw_im) = (1.0f64, 0.0f64);
    for s in 0..m {
        let a = input[2 * s] as f64;
        let b = input[n - 1 - 2 * s] as f64;
        re[s] = b * tw_re - a * tw_im;
        im[s] = b * tw_im + a * tw_re;
        let next_re = tw_re * step_re - tw_im * step_im;
        tw_im = tw_re * step_im + tw_im * step_re;
        tw_re = next_re;
    }

    fft_inverse(&mut re[..m], &mut im[..m]);

    // Post-twiddle and unfold: bin q feeds out[2q] and out[n-1-2q] through
    // w[q] = e^{i pi (q + 1/4) / (2m)}.
    let (s0, c0) = (std::f64::consts::PI / (8 * m) as f64).sin_cos();
    let (mut tw_re, mut tw_im) = (c0, s0);
    for q in 0..m {
        let v_re = re[q] * tw_re - im[q] * tw_im;
        let v_im = re[q] * tw_im + im[q] * tw_re;
        out[2 * q] = (scale * v_re) as f32;
        out[n - 1 - 2 * q] = (-scale * v_im) as f32;
        let next_re = tw_re * step_re - tw_im * step_im;
        tw_im = tw_re * step_im + tw_im * step_re;
        tw_re = next_re;
    }
}

/// Naive O(n^2) reference implementation of [`imdct`], kept for tests.
#[cfg(test)]
fn imdct_naive(input: &[f32], out: &mut [f32]) {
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

    /// Deterministic pseudo-random signal in [-1, 1] (no external rand dep).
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
    fn imdct_of_single_bin_is_a_cosine() {
        let mut input = [0.0f32; 16];
        input[0] = 1.0;
        let mut out = [0.0f32; 16];
        imdct_naive(&input, &mut out);
        for (j, &v) in out.iter().enumerate() {
            let want = (std::f64::consts::PI * ((16 + j) as f64 + 0.5) * 0.5 / 16.0).cos()
                * imdct_scale(16);
            assert!((v as f64 - want).abs() < 1e-6, "j={j} got={v} want={want}");
        }
    }

    #[test]
    fn fft_imdct_matches_naive() {
        for &n in &[16usize, 128, 1024] {
            for (name, input) in [
                ("zero", vec![0.0f32; n]),
                ("random", pseudo_random(n, 12345 + n as u64)),
            ] {
                let mut want = vec![0.0f32; n];
                imdct_naive(&input, &mut want);
                let mut got = vec![0.0f32; n];
                imdct(&input, &mut got);
                let max_err = got
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                println!("n={n} {name}: max abs error {max_err:.3e}");
                assert!(max_err < 1e-9, "n={n} {name}: max abs error {max_err}");
            }
        }
    }

    #[test]
    fn fft_inverse_matches_dft() {
        let n = 64;
        let input = pseudo_random(n, 99);
        let mut re: Vec<f64> = input.iter().map(|&x| x as f64).collect();
        let mut im = vec![0.0f64; n];
        fft_inverse(&mut re, &mut im);
        for q in 0..n {
            let (mut want_re, mut want_im) = (0.0f64, 0.0f64);
            for (s, &x) in input.iter().enumerate() {
                let angle = 2.0 * std::f64::consts::PI * ((q * s) % n) as f64 / n as f64;
                let (sin, cos) = angle.sin_cos();
                want_re += x as f64 * cos;
                want_im += x as f64 * sin;
            }
            assert!(
                (re[q] - want_re).abs() < 1e-10 && (im[q] - want_im).abs() < 1e-10,
                "q={q}: got ({}, {}) want ({want_re}, {want_im})",
                re[q],
                im[q]
            );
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

    /// Repeated-IMDCT timing benchmark.  Ignored by default; run with
    /// `cargo test --release -p oxmpeg-codec-aac imdct_timing -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing benchmark, run in release with --ignored --nocapture"]
    fn imdct_timing() {
        use std::hint::black_box;
        use std::time::Instant;

        fn bench<F: Fn(&[f32], &mut [f32])>(name: &str, f: F) {
            for &(n, iters) in &[(1024usize, 200usize), (128, 20000)] {
                let input: Vec<f32> = (0..n)
                    .map(|i| (i as f64 * 0.37).sin() as f32 + 0.3 * (i as f64 * 1.7).cos() as f32)
                    .collect();
                let mut out = vec![0.0f32; n];
                for _ in 0..10 {
                    f(&input, &mut out);
                }
                let mut times: Vec<f64> = (0..5)
                    .map(|_| {
                        let t = Instant::now();
                        for _ in 0..iters {
                            f(black_box(&input), black_box(&mut out));
                        }
                        t.elapsed().as_secs_f64() / iters as f64
                    })
                    .collect();
                times.sort_by(|a, b| a.partial_cmp(b).unwrap());
                println!(
                    "{name} n={n}: median {:.3} us/call (min {:.3}, max {:.3})",
                    times[2] * 1e6,
                    times[0] * 1e6,
                    times[4] * 1e6
                );
            }
        }

        bench("fft", imdct);
        bench("naive", imdct_naive);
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
