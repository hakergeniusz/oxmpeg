//! FFmpeg `libavutil/colorspace.h` CCIR 601 conversion, ported exactly.
//!
//! The fixed-point macros use 10-bit scale factors computed at compile
//! time, and the lookup table (`ff_crop_tab + MAX_NEG_CROP`) is just a
//! clamp to 0..=255.

/// `SCALEBITS` from colorspace.h.
const SCALEBITS: i32 = 10;

/// `ONE_HALF` from colorspace.h.
const ONE_HALF: i32 = 1 << (SCALEBITS - 1);

/// `FIX(x)` from colorspace.h: `(int)(x * (1 << SCALEBITS) + 0.5)`.
const fn fix(x: f64) -> i32 {
    (x * ((1 << SCALEBITS) as f64) + 0.5) as i32
}

/// `YUV_TO_RGB1_CCIR` + `YUV_TO_RGB2_CCIR` for one pixel.
pub(crate) fn yuv_to_rgb_ccir(y1: i32, cb1: i32, cr1: i32) -> (u8, u8, u8) {
    let r_cr = fix(1.40200 * 255.0 / 224.0);
    let g_cb = fix(0.34414 * 255.0 / 224.0);
    let g_cr = fix(0.71414 * 255.0 / 224.0);
    let b_cb = fix(1.77200 * 255.0 / 224.0);
    let y_scale = fix(255.0 / 219.0);

    let cb = cb1 - 128;
    let cr = cr1 - 128;
    let r_add = r_cr * cr + ONE_HALF;
    let g_add = -g_cb * cb - g_cr * cr + ONE_HALF;
    let b_add = b_cb * cb + ONE_HALF;

    let y = (y1 - 16) * y_scale;
    (
        crop((y + r_add) >> SCALEBITS),
        crop((y + g_add) >> SCALEBITS),
        crop((y + b_add) >> SCALEBITS),
    )
}

/// `ff_crop_tab + MAX_NEG_CROP`: clamp into the 0..=255 table range.
fn crop(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_gray_yields_black_for_low_luma() {
        // y=16 is black in CCIR 601; chroma 128 is neutral.
        assert_eq!(yuv_to_rgb_ccir(16, 128, 128), (0, 0, 0));
    }

    #[test]
    fn chroma_shifts_red_and_blue() {
        let (r, _, b) = yuv_to_rgb_ccir(16, 128, 255);
        assert!(r > 100, "positive Cr pushes red, got {r}");
        assert_eq!(b, 0);
        let (r, _, b) = yuv_to_rgb_ccir(16, 255, 128);
        assert_eq!(r, 0);
        assert!(b > 100, "positive Cb pushes blue, got {b}");
    }

    #[test]
    fn clamps_instead_of_wrapping() {
        // Negative intermediate values clamp to 0, large ones to 255.
        assert_eq!(yuv_to_rgb_ccir(16, 0, 0).0, 0);
        assert_eq!(yuv_to_rgb_ccir(235, 255, 255).0, 255);
        assert_eq!(yuv_to_rgb_ccir(235, 255, 255).2, 255);
    }
}
