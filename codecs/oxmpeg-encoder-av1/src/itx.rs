// The AV1 inverse transform used to reconstruct blocks on the encoder side.
//
// The 1D butterflies are the AV1 specification's inverse DCT stages (8.7.2),
// matching dav1d's `itx_1d.c` including its intermediate clipping, and the 2D
// driver mirrors `inv_txfm_add` from dav1d's `itx.rs` for a 16x16 DCT_DCT
// block. Reconstructing with the decoder's exact integer pipeline (rather than
// the float model the forward transform is derived from) keeps the encoder's
// neighbour pixels identical to the decoder's, so intra prediction never
// drifts.
//
// LGPL-2.1-or-later, same as FFmpeg.

/// The 4-point inverse DCT stage.
fn inv_dct4(c: &mut [i32], stride: usize, min: i32, max: i32) {
    let clip = |v: i32| v.clamp(min, max);
    let in0 = c[0];
    let in1 = c[stride];
    let in2 = c[2 * stride];
    let in3 = c[3 * stride];
    let t0 = ((in0 + in2) * 181 + 128) >> 8;
    let t1 = ((in0 - in2) * 181 + 128) >> 8;
    let t2 = ((in1 * 1567 - in3 * (3784 - 4096) + 2048) >> 12) - in3;
    let t3 = ((in1 * (3784 - 4096) + in3 * 1567 + 2048) >> 12) + in1;
    c[0] = clip(t0 + t3);
    c[stride] = clip(t1 + t2);
    c[2 * stride] = clip(t1 - t2);
    c[3 * stride] = clip(t0 - t3);
}

/// The 8-point inverse DCT stage.
fn inv_dct8(c: &mut [i32], stride: usize, min: i32, max: i32) {
    let clip = |v: i32| v.clamp(min, max);
    inv_dct4(c, stride * 2, min, max);

    let in1 = c[stride];
    let in3 = c[3 * stride];
    let in5 = c[5 * stride];
    let in7 = c[7 * stride];

    let t4a = ((in1 * 799 - in7 * (4017 - 4096) + 2048) >> 12) - in7;
    let t5a = (in5 * 1703 - in3 * 1138 + 1024) >> 11;
    let t6a = (in5 * 1138 + in3 * 1703 + 1024) >> 11;
    let t7a = ((in1 * (4017 - 4096) + in7 * 799 + 2048) >> 12) + in1;

    let t4 = clip(t4a + t5a);
    let t5a = clip(t4a - t5a);
    let t7 = clip(t7a + t6a);
    let t6a = clip(t7a - t6a);

    let t5 = ((t6a - t5a) * 181 + 128) >> 8;
    let t6 = ((t6a + t5a) * 181 + 128) >> 8;

    let t0 = c[0];
    let t1 = c[2 * stride];
    let t2 = c[4 * stride];
    let t3 = c[6 * stride];

    c[0] = clip(t0 + t7);
    c[stride] = clip(t1 + t6);
    c[2 * stride] = clip(t2 + t5);
    c[3 * stride] = clip(t3 + t4);
    c[4 * stride] = clip(t3 - t4);
    c[5 * stride] = clip(t2 - t5);
    c[6 * stride] = clip(t1 - t6);
    c[7 * stride] = clip(t0 - t7);
}

/// The 16-point inverse DCT stage, dav1d's `inv_dct16_1d`.
fn inv_dct16(c: &mut [i32], stride: usize, min: i32, max: i32) {
    let clip = |v: i32| v.clamp(min, max);
    inv_dct8(c, stride * 2, min, max);

    let in1 = c[stride];
    let in3 = c[3 * stride];
    let in5 = c[5 * stride];
    let in7 = c[7 * stride];
    let in9 = c[9 * stride];
    let in11 = c[11 * stride];
    let in13 = c[13 * stride];
    let in15 = c[15 * stride];

    let t8a = ((in1 * 401 - in15 * (4076 - 4096) + 2048) >> 12) - in15;
    let t9a = (in9 * 1583 - in7 * 1299 + 1024) >> 11;
    let t10a = ((in5 * 1931 - in11 * (3612 - 4096) + 2048) >> 12) - in11;
    let t11a = ((in13 * (3920 - 4096) - in3 * 1189 + 2048) >> 12) + in13;
    let t12a = ((in13 * 1189 + in3 * (3920 - 4096) + 2048) >> 12) + in3;
    let t13a = ((in5 * (3612 - 4096) + in11 * 1931 + 2048) >> 12) + in5;
    let t14a = (in9 * 1299 + in7 * 1583 + 1024) >> 11;
    let t15a = ((in1 * (4076 - 4096) + in15 * 401 + 2048) >> 12) + in1;

    let t8 = clip(t8a + t9a);
    let mut t9 = clip(t8a - t9a);
    let mut t10 = clip(t11a - t10a);
    let mut t11 = clip(t11a + t10a);
    let mut t12 = clip(t12a + t13a);
    let mut t13 = clip(t12a - t13a);
    let mut t14 = clip(t15a - t14a);
    let t15 = clip(t15a + t14a);

    let t9a = ((t14 * 1567 - t9 * (3784 - 4096) + 2048) >> 12) - t9;
    let t14a = ((t14 * (3784 - 4096) + t9 * 1567 + 2048) >> 12) + t14;
    let t10a = ((-(t13 * (3784 - 4096) + t10 * 1567) + 2048) >> 12) - t13;
    let t13a = ((t13 * 1567 - t10 * (3784 - 4096) + 2048) >> 12) - t10;

    let t8a = clip(t8 + t11);
    t9 = clip(t9a + t10a);
    t10 = clip(t9a - t10a);
    let t11a = clip(t8 - t11);
    let t12a = clip(t15 - t12);
    t13 = clip(t14a - t13a);
    t14 = clip(t14a + t13a);
    let t15a = clip(t15 + t12);

    let t10a = ((t13 - t10) * 181 + 128) >> 8;
    let t13a = ((t13 + t10) * 181 + 128) >> 8;
    t11 = ((t12a - t11a) * 181 + 128) >> 8;
    t12 = ((t12a + t11a) * 181 + 128) >> 8;

    let t0 = c[0];
    let t1 = c[2 * stride];
    let t2 = c[4 * stride];
    let t3 = c[6 * stride];
    let t4 = c[8 * stride];
    let t5 = c[10 * stride];
    let t6 = c[12 * stride];
    let t7 = c[14 * stride];

    c[0] = clip(t0 + t15a);
    c[stride] = clip(t1 + t14);
    c[2 * stride] = clip(t2 + t13a);
    c[3 * stride] = clip(t3 + t12);
    c[4 * stride] = clip(t4 + t11);
    c[5 * stride] = clip(t5 + t10a);
    c[6 * stride] = clip(t6 + t9);
    c[7 * stride] = clip(t7 + t8a);
    c[8 * stride] = clip(t7 - t8a);
    c[9 * stride] = clip(t6 - t9);
    c[10 * stride] = clip(t5 - t10a);
    c[11 * stride] = clip(t4 - t11);
    c[12 * stride] = clip(t3 - t12);
    c[13 * stride] = clip(t2 - t13a);
    c[14 * stride] = clip(t1 - t14);
    c[15 * stride] = clip(t0 - t15a);
}

/// Add the inverse 16x16 DCT_DCT transform of `coeff` to `dst`.
///
/// `coeff` holds dequantised coefficients in raster order (the order the
/// decoder stores them in after `cf[scan[i]] = dequant`), `eob` the scan
/// index of the last non-zero coefficient. `dst` is the top-left of the
/// prediction block with the given `stride`, and is clipped to 8 bits after
/// the residual is added, exactly like dav1d's `inv_txfm_add`.
pub(crate) fn itxfm_add_16x16_dct_dct(
    dst: &mut [u8],
    stride: usize,
    coeff: &[i32; 256],
    eob: usize,
) {
    const SHIFT: i32 = 2;
    let rnd = 1 << SHIFT >> 1;
    let clip_min = i16::MIN as i32;
    let clip_max = i16::MAX as i32;

    if eob == 0 {
        // dav1d's DC-only shortcut for DCT_DCT.
        let mut dc = coeff[0];
        dc = (dc * 181 + 128) >> 8;
        dc = (dc + rnd) >> SHIFT;
        dc = (dc * 181 + 128 + 2048) >> 12;
        for y in 0..16 {
            for x in 0..16 {
                let p = &mut dst[y * stride + x];
                *p = (*p as i32 + dc).clamp(0, 255) as u8;
            }
        }
        return;
    }

    // First pass: transform the columns, reading the coefficient block in
    // the transposed order dav1d uses (`coeff[y + x * 16]` for row `y`).
    let mut tmp = [0i32; 256];
    for y in 0..16 {
        let mut c = [0i32; 16];
        for x in 0..16 {
            c[x] = coeff[y + x * 16];
        }
        inv_dct16(&mut c, 1, clip_min, clip_max);
        tmp[y * 16..(y + 1) * 16].copy_from_slice(&c);
    }
    for v in &mut tmp {
        *v = ((*v + rnd) >> SHIFT).clamp(clip_min, clip_max);
    }
    // Second pass over the rows.
    for x in 0..16 {
        inv_dct16(&mut tmp[x..], 16, clip_min, clip_max);
    }
    for y in 0..16 {
        for x in 0..16 {
            let p = &mut dst[y * stride + x];
            *p = (*p as i32 + ((tmp[y * 16 + x] + 8) >> 4)).clamp(0, 255) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A DC-only coefficient block is a flat residual, matching dav1d's
    /// shortcut path.
    #[test]
    fn dc_only_is_flat() {
        let mut coeff = [0i32; 256];
        coeff[0] = 24 * 40;
        let mut dst = [100u8; 256];
        itxfm_add_16x16_dct_dct(&mut dst, 16, &coeff, 0);
        assert!(dst.iter().all(|&p| p == dst[0]));
    }

    /// The full path adds a nonzero, non-flat residual for an AC coefficient.
    #[test]
    fn ac_coefficient_varies() {
        let mut coeff = [0i32; 256];
        coeff[1] = 27 * 8;
        let mut dst = [128u8; 256];
        itxfm_add_16x16_dct_dct(&mut dst, 16, &coeff, 1);
        assert!(dst.windows(2).any(|w| w[0] != w[1]));
        assert!(dst.iter().all(|&p| (120..=136).contains(&p)));
    }

    /// Reconstruction is clipped to the 8-bit range.
    #[test]
    fn output_is_clipped() {
        let mut coeff = [0i32; 256];
        coeff[0] = 24 * 1000;
        let mut dst = [250u8; 256];
        itxfm_add_16x16_dct_dct(&mut dst, 16, &coeff, 0);
        assert!(dst.iter().all(|&p| p == 255));
    }
}
