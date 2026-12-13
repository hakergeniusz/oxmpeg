//! Window tables for the AAC encoder, matching FFmpeg's `sinewin` and
//! `kbdwin` initialisation (`libavcodec/sinewin_tablegen.h`,
//! `libavcodec/kbdwin.c`, `libavcodec/aactab.c`).
//!
//! Sine windows are `sin((i + 0.5) * pi / (2n))`; KBD windows use the
//! Kaiser-Bessel-derived formula with alpha 4.0 for 1024 and 6.0 for 128,
//! exactly as `aac_tableinit` initialises `ff_aac_kbd_long_1024` and
//! `ff_aac_kbd_short_128`.

// The Bessel coefficients are copied verbatim from FFmpeg's `av_bessel_i0`;
// their full decimal precision is intentional.
#![allow(clippy::excessive_precision)]

use std::sync::OnceLock;

use std::f64::consts::PI;

/// Modified Bessel function of the first kind, order zero
/// (`av_bessel_i0`, minimax rational approximations from Blair and Edwards,
/// Chalk River Report AECL-4928, 1974).
fn bessel_i0(x: f64) -> f64 {
    const P1: [f64; 15] = [
        -2.2335582639474375249e+15,
        -5.5050369673018427753e+14,
        -3.2940087627407749166e+13,
        -8.4925101247114157499e+11,
        -1.1912746104985237192e+10,
        -1.0313066708737980747e+08,
        -5.9545626019847898221e+05,
        -2.4125195876041896775e+03,
        -7.0935347449210549190e+00,
        -1.5453977791786851041e-02,
        -2.5172644670688975051e-05,
        -3.0517226450451067446e-08,
        -2.6843448573468483278e-11,
        -1.5982226675653184646e-14,
        -5.2487866627945699800e-18,
    ];
    const Q1: [f64; 6] = [
        -2.2335582639474375245e+15,
        7.8858692566751002988e+12,
        -1.2207067397808979846e+10,
        1.0377081058062166144e+07,
        -4.8527560179962773045e+03,
        1.0,
    ];
    const P2: [f64; 7] = [
        -2.2210262233306573296e-04,
        1.3067392038106924055e-02,
        -4.4700805721174453923e-01,
        5.5674518371240761397e+00,
        -2.3517945679239481621e+01,
        3.1611322818701131207e+01,
        -9.6090021968656180000e+00,
    ];
    const Q2: [f64; 8] = [
        -5.5194330231005480228e-04,
        3.2547697594819615062e-02,
        -1.1151759188741312645e+00,
        1.3982595353892851542e+01,
        -6.0228002066743340583e+01,
        8.5539563258012929600e+01,
        -3.1446690275135491500e+01,
        1.0,
    ];
    /// `eval_poly`: Horner evaluation of a coefficient array.
    fn eval_poly(poly: &[f64], x: f64) -> f64 {
        let mut out = 0.0;
        for &c in poly.iter().rev() {
            out = out * x + c;
        }
        out
    }
    if x == 0.0 {
        return 1.0;
    }
    let x = x.abs();
    if x <= 15.0 {
        let y = x * x;
        eval_poly(&P1, y) / eval_poly(&Q1, y)
    } else {
        let y = 1.0 / x - 1.0 / 15.0;
        let r = eval_poly(&P2, y) / eval_poly(&Q2, y);
        let factor = x.exp() / x.sqrt();
        factor * r
    }
}

/// Kaiser-Bessel-derived window of length `n` (`ff_kbd_window_init`).
fn kbd_window(n: usize, alpha: f64) -> Vec<f32> {
    let mut window = vec![0.0f32; n];
    let mut temp = vec![0.0f64; n / 2 + 1];
    let alpha2 = 4.0 * (alpha * PI / n as f64) * (alpha * PI / n as f64);
    let mut scale = 0.0f64;
    for (i, t) in temp.iter_mut().enumerate() {
        *t = bessel_i0((i as f64 * (n - i) as f64 * alpha2).sqrt());
        scale += *t * if i != 0 && i < n / 2 { 2.0 } else { 1.0 };
    }
    let scale = 1.0 / (scale + 1.0);
    let mut sum = 0.0f64;
    for i in 0..=n / 2 {
        sum += temp[i];
        window[i] = (sum * scale).sqrt() as f32;
    }
    for i in n / 2 + 1..n {
        sum += temp[n - i];
        window[i] = (sum * scale).sqrt() as f32;
    }
    window
}

fn sine_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f64 + 0.5) * (PI / (2.0 * n as f64))).sin() as f32)
        .collect()
}

/// Window of length `n`; `kb` selects the KBD shape over the sine shape.
pub fn window(n: usize, kb: bool) -> &'static [f32] {
    static W: OnceLock<[[&'static [f32]; 2]; 2]> = OnceLock::new();
    let cache = W.get_or_init(|| {
        let long_sine = Box::leak(sine_window(1024).into_boxed_slice());
        let long_kbd = Box::leak(kbd_window(1024, 4.0).into_boxed_slice());
        let short_sine = Box::leak(sine_window(128).into_boxed_slice());
        let short_kbd = Box::leak(kbd_window(128, 6.0).into_boxed_slice());
        [[long_sine, long_kbd], [short_sine, short_kbd]]
    });
    match n {
        1024 => cache[0][usize::from(kb)],
        128 => cache[1][usize::from(kb)],
        _ => panic!("unsupported window length {n}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sine_satisfies_princen_bradley() {
        for n in [128usize, 1024] {
            let w = window(n, false);
            let mut max_err = 0.0f32;
            for i in 0..n {
                let e = (w[i] * w[i] + w[n - 1 - i] * w[n - 1 - i]).sqrt();
                max_err = max_err.max((e - 1.0).abs());
            }
            assert!(max_err < 1e-5, "n={n}: max PR error {max_err}");
        }
        assert!(window(128, false)[63] > window(128, false)[0]);
    }

    #[test]
    fn kbd_satisfies_princen_bradley() {
        // The half window pairs w[i] with w[n-1-i] to sum to one in energy.
        for n in [128usize, 1024] {
            let w = window(n, true);
            let mut max_err = 0.0f32;
            for i in 0..n {
                let e = (w[i] * w[i] + w[n - 1 - i] * w[n - 1 - i]).sqrt();
                max_err = max_err.max((e - 1.0).abs());
            }
            assert!(max_err < 1e-5, "n={n}: max PR error {max_err}");
        }
    }
}
