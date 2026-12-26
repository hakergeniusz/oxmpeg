// VP3/Theora inverse DCT and pixel output.
// Translated from FFmpeg's libavcodec/vp3dsp.c (`idct`, `vp3_idct_put_c`,
// `vp3_idct_add_c`, `vp3_idct_dc_add_c`). LGPL-2.1-or-later, same as FFmpeg.

const IDCT_ADJUST_BEFORE_SHIFT: i32 = 8;
const XC1S7: i32 = 64277;
const XC2S6: i32 = 60547;
const XC3S5: i32 = 54491;
const XC4S4: i32 = 46341;
const XC5S3: i32 = 36410;
const XC6S2: i32 = 25080;
const XC7S1: i32 = 12785;

/// `M(a, b)` from the C code: unsigned 32-bit product, reinterpreted as
/// signed and shifted arithmetically.
#[inline]
fn m(a: i32, b: i32) -> i32 {
    ((a as u32).wrapping_mul(b as u32) as i32) >> 16
}

#[inline]
fn clip_uint8(a: i32) -> u8 {
    a.clamp(0, 255) as u8
}

/// Full 8x8 inverse DCT, in place, followed by putting or adding to the
/// destination plane.
///
/// `base` is the index of the block's top-left sample in `dst`; `stride` may
/// be negative, mirroring the C code's bottom-up frame layout.
fn idct(dst: &mut [u8], base: isize, stride: isize, input: &mut [i16; 64], put: bool) {
    // First pass: the C code walks columns of the stored block (step 8).
    for i in 0..8 {
        if input[i]
            | input[8 + i]
            | input[16 + i]
            | input[24 + i]
            | input[32 + i]
            | input[40 + i]
            | input[48 + i]
            | input[56 + i]
            == 0
        {
            continue;
        }
        let p0 = input[i] as i32;
        let p1 = input[8 + i] as i32;
        let p2 = input[16 + i] as i32;
        let p3 = input[24 + i] as i32;
        let p4 = input[32 + i] as i32;
        let p5 = input[40 + i] as i32;
        let p6 = input[48 + i] as i32;
        let p7 = input[56 + i] as i32;

        let a = m(XC1S7, p1) + m(XC7S1, p7);
        let b = m(XC7S1, p1) - m(XC1S7, p7);
        let c = m(XC3S5, p3) + m(XC5S3, p5);
        let d = m(XC3S5, p5) - m(XC5S3, p3);

        let ad = m(XC4S4, a - c);
        let bd = m(XC4S4, b - d);

        let cd = a + c;
        let dd = b + d;

        let e = m(XC4S4, p0 + p4);
        let f = m(XC4S4, p0 - p4);

        let g = m(XC2S6, p2) + m(XC6S2, p6);
        let h = m(XC6S2, p2) - m(XC2S6, p6);

        let ed = e - g;
        let gd = e + g;

        let add = f + ad;
        let bdd = bd - h;

        let fd = f - ad;
        let hd = bd + h;

        // Assignment back to int16_t truncates in C; mirror that.
        input[i] = (gd + cd) as i16;
        input[56 + i] = (gd - cd) as i16;

        input[8 + i] = (add + hd) as i16;
        input[16 + i] = (add - hd) as i16;

        input[24 + i] = (ed + dd) as i16;
        input[32 + i] = (ed - dd) as i16;

        input[40 + i] = (fd + bdd) as i16;
        input[48 + i] = (fd - bdd) as i16;
    }

    // Second pass: rows of the stored block.
    for i in 0..8 {
        let col = i as isize;
        let r = i * 8;
        if input[r + 1]
            | input[r + 2]
            | input[r + 3]
            | input[r + 4]
            | input[r + 5]
            | input[r + 6]
            | input[r + 7]
            == 0
        {
            if put {
                let v = clip_uint8(
                    128 + ((XC4S4 * input[r] as i32 + (IDCT_ADJUST_BEFORE_SHIFT << 16)) >> 20),
                );
                for k in 0..8 {
                    dst[(base + k as isize * stride + col) as usize] = v;
                }
            } else if input[r] != 0 {
                let v = (XC4S4 * input[r] as i32 + (IDCT_ADJUST_BEFORE_SHIFT << 16)) >> 20;
                for k in 0..8 {
                    let idx = (base + k as isize * stride + col) as usize;
                    dst[idx] = clip_uint8(dst[idx] as i32 + v);
                }
            }
            continue;
        }
        let p0 = input[r] as i32;
        let p1 = input[r + 1] as i32;
        let p2 = input[r + 2] as i32;
        let p3 = input[r + 3] as i32;
        let p4 = input[r + 4] as i32;
        let p5 = input[r + 5] as i32;
        let p6 = input[r + 6] as i32;
        let p7 = input[r + 7] as i32;

        let a = m(XC1S7, p1) + m(XC7S1, p7);
        let b = m(XC7S1, p1) - m(XC1S7, p7);
        let c = m(XC3S5, p3) + m(XC5S3, p5);
        let d = m(XC3S5, p5) - m(XC5S3, p3);

        let ad = m(XC4S4, a - c);
        let bd = m(XC4S4, b - d);

        let cd = a + c;
        let dd = b + d;

        let mut e = m(XC4S4, p0 + p4) + 8;
        let mut f = m(XC4S4, p0 - p4) + 8;

        if put {
            e += 16 * 128;
            f += 16 * 128;
        }

        let g = m(XC2S6, p2) + m(XC6S2, p6);
        let h = m(XC6S2, p2) - m(XC2S6, p6);

        let ed = e - g;
        let gd = e + g;

        let add = f + ad;
        let bdd = bd - h;

        let fd = f - ad;
        let hd = bd + h;

        let mut out = [0i32; 8];
        out[0] = gd + cd;
        out[7] = gd - cd;
        out[1] = add + hd;
        out[2] = add - hd;
        out[3] = ed + dd;
        out[4] = ed - dd;
        out[5] = fd + bdd;
        out[6] = fd - bdd;

        for k in 0..8 {
            let idx = (base + k as isize * stride + col) as usize;
            let v = out[k] >> 4;
            if put {
                dst[idx] = clip_uint8(v);
            } else {
                dst[idx] = clip_uint8(dst[idx] as i32 + v);
            }
        }
    }
}

/// `vp3_idct_put_c`: inverse transform and overwrite the destination block.
pub fn idct_put(dst: &mut [u8], base: isize, stride: isize, block: &mut [i16; 64]) {
    idct(dst, base, stride, block, true);
    block.fill(0);
}

/// `vp3_idct_add_c`: inverse transform and add to the destination block.
pub fn idct_add(dst: &mut [u8], base: isize, stride: isize, block: &mut [i16; 64]) {
    idct(dst, base, stride, block, false);
    block.fill(0);
}

/// `vp3_idct_dc_add_c`: add a DC-only block.
pub fn idct_dc_add(dst: &mut [u8], base: isize, stride: isize, block: &mut [i16; 64]) {
    let dc = (block[0] as i32 + 15) >> 5;
    for k in 0..8 {
        let row = base + k as isize * stride;
        for c in 0..8 {
            let idx = (row + c) as usize;
            dst[idx] = clip_uint8(dst[idx] as i32 + dc);
        }
    }
    block[0] = 0;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_only_block_puts_gray_level() {
        let mut plane = vec![0u8; 8 * 8];
        let mut block = [0i16; 64];
        block[0] = 0;
        idct_put(&mut plane, 0, 8, &mut block);
        // DC 0 -> 128 after the rounding offset.
        assert!(plane.iter().all(|&p| p == 128));
        assert_eq!(block, [0i16; 64]);
    }
}
