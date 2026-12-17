// Forward transforms for VP8: the 4x4 DCT and the luma DC Walsh-Hadamard
// transform. The inverse transforms live in `oxmpeg_codec_vp8::idct` and are
// reused for the closed-loop reconstruction, so these are their numerical
// inverses (verified in the tests below).
//
// The forward DCT is libvpx's `vp8_short_fdct4x4_c`; the WHT is the decoder's
// `vp8_luma_dc_wht_c` butterfly without the final rounding shift, halved to
// cancel the inverse transform's gain of two.
// LGPL-2.1-or-later, same as FFmpeg.

/// Forward 4x4 DCT (`vp8_short_fdct4x4_c` from libvpx).
pub(crate) fn fdct4x4(input: &[i16; 16]) -> [i32; 16] {
    let mut tmp = [0i32; 16];
    for i in 0..4 {
        let ip = &input[4 * i..4 * i + 4];
        let a1 = (ip[0] as i32 + ip[3] as i32) * 8;
        let b1 = (ip[1] as i32 + ip[2] as i32) * 8;
        let c1 = (ip[1] as i32 - ip[2] as i32) * 8;
        let d1 = (ip[0] as i32 - ip[3] as i32) * 8;
        tmp[4 * i] = a1 + b1;
        tmp[4 * i + 2] = a1 - b1;
        tmp[4 * i + 1] = (c1 * 2217 + d1 * 5352 + 14500) >> 12;
        tmp[4 * i + 3] = (d1 * 2217 - c1 * 5352 + 7500) >> 12;
    }
    let mut out = [0i32; 16];
    for i in 0..4 {
        let a1 = tmp[i] + tmp[12 + i];
        let b1 = tmp[4 + i] + tmp[8 + i];
        let c1 = tmp[4 + i] - tmp[8 + i];
        let d1 = tmp[i] - tmp[12 + i];
        out[i] = (a1 + b1 + 7) >> 4;
        out[8 + i] = (a1 - b1 + 7) >> 4;
        out[4 + i] = ((c1 * 2217 + d1 * 5352 + 12000) >> 16) + i32::from(d1 != 0);
        out[12 + i] = (d1 * 2217 - c1 * 5352 + 51000) >> 16;
    }
    out
}

/// Forward luma DC WHT: the decoder's `luma_dc_wht` butterflies without the
/// rounding shift, halved (the inverse has gain two).
pub(crate) fn fwht4x4(dc: &[i32; 16]) -> [i32; 16] {
    let mut t = *dc;
    for i in 0..4 {
        let t0 = t[i] + t[12 + i];
        let t1 = t[4 + i] + t[8 + i];
        let t2 = t[4 + i] - t[8 + i];
        let t3 = t[i] - t[12 + i];
        t[i] = t0 + t1;
        t[4 + i] = t3 + t2;
        t[8 + i] = t0 - t1;
        t[12 + i] = t3 - t2;
    }
    let mut out = [0i32; 16];
    for i in 0..4 {
        let b = i * 4;
        let t0 = t[b] + t[b + 3];
        let t1 = t[b + 1] + t[b + 2];
        let t2 = t[b + 1] - t[b + 2];
        let t3 = t[b] - t[b + 3];
        out[b] = (t0 + t1) >> 1;
        out[b + 1] = (t3 + t2) >> 1;
        out[b + 2] = (t0 - t1) >> 1;
        out[b + 3] = (t3 - t2) >> 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_codec_vp8::idct::{idct_add, luma_dc_wht};

    #[test]
    fn fdct_inverts_the_decoder_idct() {
        let input: [i16; 16] = [
            12, -30, 44, 5, 60, -17, 3, 25, -8, 19, -41, 33, 7, -2, 11, -55,
        ];
        let transformed = fdct4x4(&input);
        let mut block: [i16; 16] = std::array::from_fn(|i| transformed[i] as i16);
        let mut plane = vec![0u8; 4 * 4];
        idct_add(&mut plane, 0, 0, 4, &mut block);
        for i in 0..16 {
            let got = plane[i] as i32;
            let want = input[i].clamp(0, 255) as i32;
            assert!((got - want).abs() <= 2, "pixel {i}: got {got}, want {want}");
        }
    }

    #[test]
    fn fwht_inverts_the_decoder_wht() {
        let dc: [i32; 16] = [80, -12, 3, 40, 7, -21, 16, 2, 55, 1, -9, 18, -33, 6, 12, 27];
        let y = fwht4x4(&dc);
        // Feed the decoder's inverse with the i16 narrowing it applies.
        let mut dc_in: [i16; 16] = std::array::from_fn(|i| y[i] as i16);
        let mut blocks = [[[0i16; 16]; 4]; 4];
        luma_dc_wht(&mut blocks, &mut dc_in);
        for i in 0..4 {
            for j in 0..4 {
                let want = dc[4 * i + j];
                let got = blocks[i][j][0] as i32;
                assert!(
                    (got - want).abs() <= 1,
                    "dc[{i}][{j}]: got {got}, want {want}"
                );
            }
        }
    }
}
