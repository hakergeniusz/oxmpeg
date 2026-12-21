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

/// Dispatch to the `W`-point inverse DCT stage.
fn inv_dct_n<const W: usize>(c: &mut [i32], stride: usize, min: i32, max: i32) {
    match W {
        8 => inv_dct8(c, stride, min, max),
        16 => inv_dct16(c, stride, min, max),
        _ => unreachable!("only 8- and 16-point transforms are used"),
    }
}

/// The 8-point inverse ADST stage, dav1d's `inv_adst8_1d`.
fn inv_adst8(c: &mut [i32], stride: usize, min: i32, max: i32) {
    let clip = |v: i32| v.clamp(min, max);
    let in0 = c[0];
    let in1 = c[stride];
    let in2 = c[2 * stride];
    let in3 = c[3 * stride];
    let in4 = c[4 * stride];
    let in5 = c[5 * stride];
    let in6 = c[6 * stride];
    let in7 = c[7 * stride];

    let t0a = (((4076 - 4096) * in7 + 401 * in0 + 2048) >> 12) + in7;
    let t1a = ((401 * in7 - (4076 - 4096) * in0 + 2048) >> 12) - in0;
    let t2a = (((3612 - 4096) * in5 + 1931 * in2 + 2048) >> 12) + in5;
    let t3a = ((1931 * in5 - (3612 - 4096) * in2 + 2048) >> 12) - in2;
    let mut t4a = (1299 * in3 + 1583 * in4 + 1024) >> 11;
    let mut t5a = (1583 * in3 - 1299 * in4 + 1024) >> 11;
    let mut t6a = ((1189 * in1 + (3920 - 4096) * in6 + 2048) >> 12) + in6;
    let mut t7a = (((3920 - 4096) * in1 - 1189 * in6 + 2048) >> 12) + in1;

    let t0 = clip(t0a + t4a);
    let t1 = clip(t1a + t5a);
    let mut t2 = clip(t2a + t6a);
    let mut t3 = clip(t3a + t7a);
    let t4 = clip(t0a - t4a);
    let t5 = clip(t1a - t5a);
    let mut t6 = clip(t2a - t6a);
    let mut t7 = clip(t3a - t7a);

    t4a = (((3784 - 4096) * t4 + 1567 * t5 + 2048) >> 12) + t4;
    t5a = ((1567 * t4 - (3784 - 4096) * t5 + 2048) >> 12) - t5;
    t6a = (((3784 - 4096) * t7 - 1567 * t6 + 2048) >> 12) + t7;
    t7a = ((1567 * t7 + (3784 - 4096) * t6 + 2048) >> 12) + t6;

    c[0] = clip(t0 + t2);
    c[7 * stride] = -clip(t1 + t3);
    t2 = clip(t0 - t2);
    t3 = clip(t1 - t3);
    c[stride] = -clip(t4a + t6a);
    c[6 * stride] = clip(t5a + t7a);
    t6 = clip(t4a - t6a);
    t7 = clip(t5a - t7a);
    c[3 * stride] = -(((t2 + t3) * 181 + 128) >> 8);
    c[4 * stride] = ((t2 - t3) * 181 + 128) >> 8;
    c[2 * stride] = ((t6 + t7) * 181 + 128) >> 8;
    c[5 * stride] = -(((t6 - t7) * 181 + 128) >> 8);
}

/// The inverse transform types the 8x8 chroma block can carry. The decoder
/// derives the type from the chroma mode (`dav1d_txtp_from_uvmode`), so the
/// encoder must reconstruct with the same one it signals.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Tx8Type {
    DctDct,
    AdstDct,
    DctAdst,
    AdstAdst,
}

impl Tx8Type {
    /// The transform type the decoder derives from a chroma intra mode.
    pub(crate) fn for_uv_mode(mode: usize) -> Self {
        use crate::cdf::{H_PRED, PAETH_PRED, SMOOTH_H_PRED, SMOOTH_PRED, SMOOTH_V_PRED, V_PRED};
        match mode {
            V_PRED | SMOOTH_V_PRED => Self::AdstDct,
            H_PRED | SMOOTH_H_PRED => Self::DctAdst,
            SMOOTH_PRED | PAETH_PRED => Self::AdstAdst,
            _ => Self::DctDct,
        }
    }

    /// Whether the first (column) and second (row) passes use the ADST.
    fn passes(self) -> (bool, bool) {
        match self {
            Self::DctDct => (false, false),
            // dav1d's type names are flipped relative to the pass order.
            Self::AdstDct => (false, true),
            Self::DctAdst => (true, false),
            Self::AdstAdst => (true, true),
        }
    }

    /// Dense index for tables keyed by transform type.
    pub(crate) fn index(self) -> usize {
        self as usize
    }
}

/// Add the inverse `W` x `W` DCT_DCT transform of `coeff` to `dst`.
///
/// `coeff` holds dequantised coefficients in raster order (the order the
/// decoder stores them in after `cf[scan[i]] = dequant`), `eob` the scan
/// index of the last non-zero coefficient. `dst` is the top-left of the
/// prediction block with the given `stride`, and is clipped to 8 bits after
/// the residual is added, exactly like dav1d's `inv_txfm_add`.
fn itxfm_add_dct_dct<const W: usize>(dst: &mut [u8], stride: usize, coeff: &[i32], eob: usize) {
    // dav1d's `inv_txfm_add`: the intermediate shift is 1 for 8x8 and 2 for
    // 16x16.
    let shift: i32 = if W == 8 { 1 } else { 2 };
    let rnd = 1 << shift >> 1;
    let clip_min = i16::MIN as i32;
    let clip_max = i16::MAX as i32;

    if eob == 0 {
        // dav1d's DC-only shortcut for DCT_DCT.
        let mut dc = coeff[0];
        dc = (dc * 181 + 128) >> 8;
        dc = (dc + rnd) >> shift;
        dc = (dc * 181 + 128 + 2048) >> 12;
        for y in 0..W {
            for x in 0..W {
                let p = &mut dst[y * stride + x];
                *p = (*p as i32 + dc).clamp(0, 255) as u8;
            }
        }
        return;
    }

    // First pass: transform the columns, reading the coefficient block in
    // the transposed order dav1d uses (`coeff[y + x * W]` for row `y`).
    let mut tmp = [0i32; 16 * 16];
    for y in 0..W {
        let mut c = [0i32; W];
        for x in 0..W {
            c[x] = coeff[y + x * W];
        }
        inv_dct_n::<W>(&mut c, 1, clip_min, clip_max);
        tmp[y * W..(y + 1) * W].copy_from_slice(&c);
    }
    for v in &mut tmp[..W * W] {
        *v = ((*v + rnd) >> shift).clamp(clip_min, clip_max);
    }
    // Second pass over the rows.
    for x in 0..W {
        inv_dct_n::<W>(&mut tmp[x..], W, clip_min, clip_max);
    }
    for y in 0..W {
        for x in 0..W {
            let p = &mut dst[y * stride + x];
            *p = (*p as i32 + ((tmp[y * W + x] + 8) >> 4)).clamp(0, 255) as u8;
        }
    }
}

/// Add the inverse 16x16 DCT_DCT transform of `coeff` to `dst`.
pub(crate) fn itxfm_add_16x16_dct_dct(
    dst: &mut [u8],
    stride: usize,
    coeff: &[i32; 256],
    eob: usize,
) {
    itxfm_add_dct_dct::<16>(dst, stride, coeff, eob);
}

/// Add the inverse 8x8 DCT_DCT transform of `coeff` to `dst`.
#[cfg(test)]
pub(crate) fn itxfm_add_8x8_dct_dct(dst: &mut [u8], stride: usize, coeff: &[i32; 64], eob: usize) {
    itxfm_add_8x8(dst, stride, coeff, eob, Tx8Type::DctDct);
}

/// Add the inverse 8x8 transform of `coeff` with type `tx` to `dst`.
///
/// Mirrors dav1d's `inv_txfm_add` for a square 8x8 block: intermediate shift
/// 1, per-stage i16 clipping, and the DC-only shortcut that only DCT_DCT has.
pub(crate) fn itxfm_add_8x8(
    dst: &mut [u8],
    stride: usize,
    coeff: &[i32; 64],
    eob: usize,
    tx: Tx8Type,
) {
    let shift: i32 = 1;
    let rnd = 1 << shift >> 1;
    let clip_min = i16::MIN as i32;
    let clip_max = i16::MAX as i32;

    if tx == Tx8Type::DctDct && eob == 0 {
        // dav1d's DC-only shortcut for DCT_DCT.
        let mut dc = coeff[0];
        dc = (dc * 181 + 128) >> 8;
        dc = (dc + rnd) >> shift;
        dc = (dc * 181 + 128 + 2048) >> 12;
        for y in 0..8 {
            for x in 0..8 {
                let p = &mut dst[y * stride + x];
                *p = (*p as i32 + dc).clamp(0, 255) as u8;
            }
        }
        return;
    }

    let inv_1d = |c: &mut [i32], stride: usize, adst: bool| {
        if adst {
            inv_adst8(c, stride, clip_min, clip_max);
        } else {
            inv_dct8(c, stride, clip_min, clip_max);
        }
    };
    let (first_adst, second_adst) = tx.passes();

    let mut tmp = [0i32; 64];
    for y in 0..8 {
        let mut c = [0i32; 8];
        for x in 0..8 {
            c[x] = coeff[y + x * 8];
        }
        inv_1d(&mut c, 1, first_adst);
        tmp[y * 8..(y + 1) * 8].copy_from_slice(&c);
    }
    for v in &mut tmp {
        *v = ((*v + rnd) >> shift).clamp(clip_min, clip_max);
    }
    for x in 0..8 {
        inv_1d(&mut tmp[x..], 8, second_adst);
    }
    for y in 0..8 {
        for x in 0..8 {
            let p = &mut dst[y * stride + x];
            *p = (*p as i32 + ((tmp[y * 8 + x] + 8) >> 4)).clamp(0, 255) as u8;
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

    /// The 8x8 driver behaves like the 16x16 one: a DC-only block is flat.
    #[test]
    fn dc_only_is_flat_8x8() {
        let mut coeff = [0i32; 64];
        coeff[0] = 24 * 40;
        let mut dst = [100u8; 64];
        itxfm_add_8x8_dct_dct(&mut dst, 8, &coeff, 0);
        assert!(dst.iter().all(|&p| p == dst[0]));
    }

    /// An AC coefficient produces a non-flat 8x8 residual.
    #[test]
    fn ac_coefficient_varies_8x8() {
        let mut coeff = [0i32; 64];
        coeff[1] = 27 * 8;
        let mut dst = [128u8; 64];
        itxfm_add_8x8_dct_dct(&mut dst, 8, &coeff, 1);
        assert!(dst.windows(2).any(|w| w[0] != w[1]));
        assert!(dst.iter().all(|&p| (120..=136).contains(&p)));
    }

    /// The 8x8 forward transform in `dct` is calibrated to this integer
    /// inverse: quantise a ramp, reconstruct, and compare with the source.
    #[test]
    fn forward_matches_integer_inverse_8x8() {
        let dct = crate::dct::Dct8::new();
        let mut residual = [0.0f64; 64];
        for i in 0..8 {
            for j in 0..8 {
                residual[i * 8 + j] = (j as f64 - 4.0) * 6.0 + (i as f64 - 4.0) * 2.0;
            }
        }
        let coeff = dct.forward(&residual);
        let mut dequant = [0i32; 64];
        for (k, d) in dequant.iter_mut().enumerate() {
            let dq = if k == 0 { 24 } else { 27 };
            *d = (coeff[k] / dq as f64).round() as i32 * dq;
        }
        let mut eob = 0;
        for i in (1..64).rev() {
            if dequant[crate::coef::SCAN_8X8[i] as usize] != 0 {
                eob = i;
                break;
            }
        }
        let mut dst = [128u8; 64];
        itxfm_add_8x8_dct_dct(&mut dst, 8, &dequant, eob);
        let mut max_err = 0.0f64;
        for i in 0..64 {
            let want = (128.0 + residual[i]).clamp(0.0, 255.0);
            max_err = max_err.max((dst[i] as f64 - want).abs());
        }
        assert!(max_err < 3.0, "max reconstruction error {max_err}");
    }
}
