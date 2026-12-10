//! Windowing and dequantization constant tables.
//!
//! Ported from FFmpeg `libavcodec/aactab.c` (`aac_tableinit`),
//! `libavcodec/sinewin_tablegen.h`, `libavcodec/kbdwin.c`,
//! `libavcodec/cbrt_tablegen.h`, `libavcodec/cbrt_tablegen_common.c` and
//! `libavutil/mathematics.c` (`av_bessel_i0`, `eval_poly`).

use std::sync::OnceLock;

/// `ff_mpeg4audio_sample_rates` from `libavcodec/mpeg4audio_sample_rates.c`.
pub static MPEG4_SAMPLE_RATES: [u32; 16] = [
    96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350, 0, 0,
    0,
];

/// `ff_aac_pow2sf_tab[428]`, i.e. `2^((i - 200) / 4)`.
// The exp2 lookup entries are copied verbatim from FFmpeg (f32 constants that
// happen to look over-precise or approximate sqrt(2)).
#[allow(clippy::excessive_precision, clippy::approx_constant)]
pub fn pow2sf_tab() -> &'static [f32; 428] {
    static TAB: OnceLock<[f32; 428]> = OnceLock::new();
    TAB.get_or_init(|| {
        // 2^(i/16) for 0 <= i <= 15.
        let exp2_lut: [f32; 16] = [
            1.00000000000000000000,
            1.04427378242741384032,
            1.09050773266525765921,
            1.13878863475669165370,
            1.18920711500272106672,
            1.24185781207348404859,
            1.29683955465100966593,
            1.35425554693689272830,
            1.41421356237309504880,
            1.47682614593949931139,
            1.54221082540794082361,
            1.61049033194925430818,
            1.68179283050742908606,
            1.75625216037329948311,
            1.83400808640934246349,
            1.91520656139714729387,
        ];
        let mut t1: f32 = 8.8817841970012523233890533447265625e-16; // 2^(-50)
        let mut t1_inc_prev = 0usize;
        let mut tab = [0.0f32; 428];
        for (i, v) in tab.iter_mut().enumerate() {
            let t1_inc_cur = 4 * (i % 4);
            if t1_inc_cur < t1_inc_prev {
                t1 *= 2.0;
            }
            *v = t1 * exp2_lut[t1_inc_cur];
            t1_inc_prev = t1_inc_cur;
        }
        tab
    })
}

/// Sine window of length `n` (`ff_sine_window_init`).
fn sine_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f64 + 0.5) * (std::f64::consts::PI / (2.0 * n as f64))) as f32)
        .map(f32::sin)
        .collect()
}

/// `ff_sine_1024` (used for long blocks).
pub fn sine_1024() -> &'static [f32; 1024] {
    static W: OnceLock<[f32; 1024]> = OnceLock::new();
    W.get_or_init(|| sine_window(1024).try_into().unwrap())
}

/// `ff_sine_128` (used for short blocks).
pub fn sine_128() -> &'static [f32; 128] {
    static W: OnceLock<[f32; 128]> = OnceLock::new();
    W.get_or_init(|| sine_window(128).try_into().unwrap())
}

/// `ff_kbd_window_init(window, alpha, n)` from `libavcodec/kbdwin.c`.
fn kbd_window(alpha: f32, n: usize) -> Vec<f32> {
    let mut temp = vec![0.0f64; n / 2 + 1];
    let mut sum = 0.0f64;
    let mut scale = 0.0f64;
    let alpha2 = 4.0
        * (alpha as f64 * std::f64::consts::PI / n as f64)
        * (alpha as f64 * std::f64::consts::PI / n as f64);
    for i in 0..=n / 2 {
        let tmp = i as f64 * (n - i) as f64 * alpha2;
        temp[i] = bessel_i0(tmp.sqrt());
        scale += temp[i] * if i != 0 && i < n / 2 { 2.0 } else { 1.0 };
    }
    scale = 1.0 / (scale + 1.0);
    let mut window = vec![0.0f32; n];
    let mut i = 0;
    while i <= n / 2 {
        sum += temp[i];
        window[i] = (sum * scale).sqrt() as f32;
        i += 1;
    }
    while i < n {
        sum += temp[n - i];
        window[i] = (sum * scale).sqrt() as f32;
        i += 1;
    }
    window
}

/// `ff_aac_kbd_long_1024` (alpha = 4.0).
pub fn kbd_long_1024() -> &'static [f32; 1024] {
    static W: OnceLock<[f32; 1024]> = OnceLock::new();
    W.get_or_init(|| kbd_window(4.0, 1024).try_into().unwrap())
}

/// `ff_aac_kbd_short_128` (alpha = 6.0).
pub fn kbd_short_128() -> &'static [f32; 128] {
    static W: OnceLock<[f32; 128]> = OnceLock::new();
    W.get_or_init(|| kbd_window(6.0, 128).try_into().unwrap())
}

/// `av_bessel_i0` from `libavutil/mathematics.c`.
// The polynomial constants are copied verbatim from FFmpeg; their full decimal
// precision is intentional so the f64 values are bit-identical.
#[allow(clippy::excessive_precision)]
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
    fn eval_poly(coeff: &[f64], x: f64) -> f64 {
        let mut sum = coeff[coeff.len() - 1];
        for &c in coeff[..coeff.len() - 1].iter().rev() {
            sum = sum * x + c;
        }
        sum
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
        x.exp() / x.sqrt() * r
    }
}

/// `ff_cbrt_tab[8192]`: `i^(4/3)` stored as float bits.
///
/// Port of `ff_cbrt_dbl_tableinit` and `ff_cbrt_tableinit`.
pub fn cbrt_tab() -> &'static [u32; 8192] {
    static TAB: OnceLock<[u32; 8192]> = OnceLock::new();
    TAB.get_or_init(|| {
        const LUT_SIZE: usize = 8192;
        const TMP_LUT_SIZE: usize = LUT_SIZE / 2;
        let mut tmp = [1.0f64; TMP_LUT_SIZE];
        for idx in 1..45 {
            if tmp[idx] == 1.0 {
                let i = 2 * idx + 1;
                let cbrt_val = i as f64 * (i as f64).cbrt();
                let mut k = i;
                while k < LUT_SIZE {
                    let mut idx2 = k >> 1;
                    while idx2 < TMP_LUT_SIZE {
                        tmp[idx2] *= cbrt_val;
                        idx2 += k;
                    }
                    k *= i;
                }
            }
        }
        // Numbers whose smallest prime factor is above the sqrt of the LUT.
        for idx in 45..TMP_LUT_SIZE {
            if tmp[idx] == 1.0 {
                let i = 2 * idx + 1;
                let cbrt_val = i as f64 * (i as f64).cbrt();
                let mut idx2 = idx;
                while idx2 < TMP_LUT_SIZE {
                    tmp[idx2] *= cbrt_val;
                    idx2 += i;
                }
            }
        }
        let mut tab = [0u32; LUT_SIZE];
        let cbrt_2 = 2.0 * 2.0f64.cbrt();
        for idx in (0..TMP_LUT_SIZE).rev() {
            let mut cbrt_val = tmp[idx];
            let mut i = 2 * idx + 1;
            while i < LUT_SIZE {
                tab[i] = (cbrt_val as f32).to_bits();
                cbrt_val *= cbrt_2;
                i *= 2;
            }
        }
        tab[0] = 0.0f32.to_bits();
        tab
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pow2sf_known_points() {
        let t = pow2sf_tab();
        assert_eq!(t[200], 1.0); // 2^0
        assert!((t[196] - 0.5).abs() < 1e-6); // 2^-1
        assert!((t[204] - 2.0).abs() < 1e-6); // 2^1
    }

    #[test]
    fn sine_windows_are_normalized_sines() {
        let w = sine_128();
        assert!((w[0] - (0.5f64 * std::f64::consts::PI / 256.0).sin() as f32).abs() < 1e-7);
        assert!(w.iter().all(|&v| (0.0..=1.0).contains(&v)));
        assert_eq!(sine_1024().len(), 1024);
    }

    #[test]
    fn kbd_window_peaks_near_center() {
        let w = kbd_short_128();
        assert_eq!(w.len(), 128);
        // KBD halves rise monotonically to 1 at the end.
        assert!(w.windows(2).all(|p| p[1] >= p[0]));
        assert!(w[127] > 0.99 && w[127] <= 1.0);
        assert!(w[0] < 0.01);
    }

    #[test]
    fn cbrt_table_matches_pow() {
        let t = cbrt_tab();
        for n in [1usize, 2, 3, 7, 100, 1000, 8191] {
            let got = f32::from_bits(t[n]);
            let want = (n as f64).powf(4.0 / 3.0) as f32;
            assert!(
                (got - want).abs() <= want * 1e-5,
                "n={n} got={got} want={want}"
            );
        }
        assert_eq!(t[0], 0);
    }
}
