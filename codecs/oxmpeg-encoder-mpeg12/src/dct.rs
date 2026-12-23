//! Forward DCT and quantisation for one 8x8 block.
//!
//! The transform is a port of FFmpeg's `ff_jpeg_fdct_islow_8`
//! (libavcodec/jfdctint_template.c, derived from the Independent JPEG
//! Group's slow integer DCT). Its output is the true DCT-II scaled by 8,
//! which is exactly what the MPEG-2 quantiser formulas in
//! `dct_quantize_c` (libavcodec/mpegvideo_enc.c) expect: the intra DC
//! coefficient is divided by `dc_scale << 3` and the AC coefficients by
//! `qscale2 * quant_matrix` with `QMAT_SHIFT` fractional bits.
//!
//! Quantisation follows FFmpeg's integer arithmetic (including the
//! intra AC rounding bias of 3/8 and the truncating inter quantiser).
//! The FDCT is validated against a float DCT-II reference, not
//! bit-exactly against the C encoder.

use oxmpeg_codec_mpegvideo::tables::{MPEG12_DC_SCALE_TABLE, ZIGZAG_DIRECT};

/// Fractional bits of the precomputed quantiser multipliers
/// (FFmpeg `QMAT_SHIFT`).
pub const QMAT_SHIFT: u32 = 21;
/// Bias precision (FFmpeg `QUANT_BIAS_SHIFT`).
const QUANT_BIAS_SHIFT: u32 = 8;
/// Intra AC rounding bias (FFmpeg: `3 << (QUANT_BIAS_SHIFT - 3)`).
const INTRA_QUANT_BIAS: i64 = 3 << (QUANT_BIAS_SHIFT - 3);

const FIX_0_298631336: i32 = 2446;
const FIX_0_390180644: i32 = 3196;
const FIX_0_541196100: i32 = 4433;
const FIX_0_765366865: i32 = 6270;
const FIX_0_899976223: i32 = 7373;
const FIX_1_175875602: i32 = 9633;
const FIX_1_501321110: i32 = 12299;
const FIX_1_847759065: i32 = 15137;
const FIX_1_961570560: i32 = 16069;
const FIX_2_053119869: i32 = 16819;
const FIX_2_562915447: i32 = 20995;
const FIX_3_072711026: i32 = 25172;

const CONST_BITS: u32 = 13;
const PASS1_BITS: u32 = 4;
const OUT_SHIFT: u32 = PASS1_BITS;

#[inline]
fn descale(x: i32, n: u32) -> i32 {
    (x.wrapping_add(1 << (n - 1))) >> n
}

/// Forward DCT of one 8x8 block, in place, row-major.
///
/// Input samples are 0..=255 for intra blocks or residuals for inter
/// blocks. Output is the DCT-II scaled by 8 (FFmpeg
/// `ff_jpeg_fdct_islow_8`).
pub fn fdct(block: &mut [i16; 64]) {
    // Pass 1: rows.
    for row in 0..8 {
        let d = &mut block[row * 8..row * 8 + 8];
        let tmp0 = i32::from(d[0]) + i32::from(d[7]);
        let tmp7 = i32::from(d[0]) - i32::from(d[7]);
        let tmp1 = i32::from(d[1]) + i32::from(d[6]);
        let tmp6 = i32::from(d[1]) - i32::from(d[6]);
        let tmp2 = i32::from(d[2]) + i32::from(d[5]);
        let tmp5 = i32::from(d[2]) - i32::from(d[5]);
        let tmp3 = i32::from(d[3]) + i32::from(d[4]);
        let tmp4 = i32::from(d[3]) - i32::from(d[4]);

        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;

        d[0] = ((tmp10 + tmp11) << PASS1_BITS) as i16;
        d[4] = ((tmp10 - tmp11) << PASS1_BITS) as i16;

        let z1 = (tmp12.wrapping_add(tmp13)).wrapping_mul(FIX_0_541196100);
        d[2] = descale(
            z1.wrapping_add(tmp13.wrapping_mul(FIX_0_765366865)),
            CONST_BITS - PASS1_BITS,
        ) as i16;
        d[6] = descale(
            z1.wrapping_add(tmp12.wrapping_mul(-FIX_1_847759065)),
            CONST_BITS - PASS1_BITS,
        ) as i16;

        let mut z1 = tmp4 + tmp7;
        let mut z2 = tmp5 + tmp6;
        let mut z3 = tmp4 + tmp6;
        let mut z4 = tmp5 + tmp7;
        let z5 = (z3.wrapping_add(z4)).wrapping_mul(FIX_1_175875602);

        let t4 = tmp4.wrapping_mul(FIX_0_298631336);
        let t5 = tmp5.wrapping_mul(FIX_2_053119869);
        let t6 = tmp6.wrapping_mul(FIX_3_072711026);
        let t7 = tmp7.wrapping_mul(FIX_1_501321110);
        z1 = z1.wrapping_mul(-FIX_0_899976223);
        z2 = z2.wrapping_mul(-FIX_2_562915447);
        z3 = z3.wrapping_mul(-FIX_1_961570560);
        z4 = z4.wrapping_mul(-FIX_0_390180644);

        z3 = z3.wrapping_add(z5);
        z4 = z4.wrapping_add(z5);

        d[7] = descale(
            t4.wrapping_add(z1).wrapping_add(z3),
            CONST_BITS - PASS1_BITS,
        ) as i16;
        d[5] = descale(
            t5.wrapping_add(z2).wrapping_add(z4),
            CONST_BITS - PASS1_BITS,
        ) as i16;
        d[3] = descale(
            t6.wrapping_add(z2).wrapping_add(z3),
            CONST_BITS - PASS1_BITS,
        ) as i16;
        d[1] = descale(
            t7.wrapping_add(z1).wrapping_add(z4),
            CONST_BITS - PASS1_BITS,
        ) as i16;
    }

    // Pass 2: columns.
    for col in 0..8 {
        let p = |r: usize| i32::from(block[r * 8 + col]);
        let tmp0 = p(0) + p(7);
        let tmp7 = p(0) - p(7);
        let tmp1 = p(1) + p(6);
        let tmp6 = p(1) - p(6);
        let tmp2 = p(2) + p(5);
        let tmp5 = p(2) - p(5);
        let tmp3 = p(3) + p(4);
        let tmp4 = p(3) - p(4);

        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;

        block[col] = descale(tmp10 + tmp11, OUT_SHIFT) as i16;
        block[4 * 8 + col] = descale(tmp10 - tmp11, OUT_SHIFT) as i16;

        let z1 = (tmp12.wrapping_add(tmp13)).wrapping_mul(FIX_0_541196100);
        block[2 * 8 + col] = descale(
            z1.wrapping_add(tmp13.wrapping_mul(FIX_0_765366865)),
            CONST_BITS + OUT_SHIFT,
        ) as i16;
        block[6 * 8 + col] = descale(
            z1.wrapping_add(tmp12.wrapping_mul(-FIX_1_847759065)),
            CONST_BITS + OUT_SHIFT,
        ) as i16;

        let mut z1 = tmp4 + tmp7;
        let mut z2 = tmp5 + tmp6;
        let mut z3 = tmp4 + tmp6;
        let mut z4 = tmp5 + tmp7;
        let z5 = (z3.wrapping_add(z4)).wrapping_mul(FIX_1_175875602);

        let t4 = tmp4.wrapping_mul(FIX_0_298631336);
        let t5 = tmp5.wrapping_mul(FIX_2_053119869);
        let t6 = tmp6.wrapping_mul(FIX_3_072711026);
        let t7 = tmp7.wrapping_mul(FIX_1_501321110);
        z1 = z1.wrapping_mul(-FIX_0_899976223);
        z2 = z2.wrapping_mul(-FIX_2_562915447);
        z3 = z3.wrapping_mul(-FIX_1_961570560);
        z4 = z4.wrapping_mul(-FIX_0_390180644);

        z3 = z3.wrapping_add(z5);
        z4 = z4.wrapping_add(z5);

        block[7 * 8 + col] =
            descale(t4.wrapping_add(z1).wrapping_add(z3), CONST_BITS + OUT_SHIFT) as i16;
        block[5 * 8 + col] =
            descale(t5.wrapping_add(z2).wrapping_add(z4), CONST_BITS + OUT_SHIFT) as i16;
        block[3 * 8 + col] =
            descale(t6.wrapping_add(z2).wrapping_add(z3), CONST_BITS + OUT_SHIFT) as i16;
        block[8 + col] =
            descale(t7.wrapping_add(z1).wrapping_add(z4), CONST_BITS + OUT_SHIFT) as i16;
    }
}

/// Per-`qscale` quantiser state, precomputed once per frame.
#[derive(Debug, Clone)]
pub struct QuantCtx {
    /// 2^22 / (qscale2 * intra_matrix[j]) in raster order.
    pub q_intra: [i32; 64],
    /// 2^22 / (qscale2 * inter_matrix[j]) in raster order.
    pub q_inter: [i32; 64],
    pub qscale: i32,
    /// `intra_dc_precision` from the picture coding extension (0..=3).
    pub intra_dc_precision: u8,
}

impl QuantCtx {
    /// Build the multiplier tables for `qscale` (1..=31), the given
    /// quantiser matrices (raster order) and the picture's
    /// `intra_dc_precision` (0..=3).
    pub fn new(
        qscale: i32,
        intra_matrix: &[u16; 64],
        inter_matrix: &[u16; 64],
        intra_dc_precision: u8,
    ) -> Self {
        let qscale = qscale.clamp(1, 31);
        let qscale2 = qscale << 1; // MPEG-2 linear q_scale_type
        let mut q_intra = [0i32; 64];
        let mut q_inter = [0i32; 64];
        for j in 0..64 {
            // Quantiser matrix entries are 1..=255 in the MPEG-2 syntax; a
            // zero entry is invalid and would divide by zero, so clamp it.
            let im = u64::from(intra_matrix[j]).max(1);
            let nm = u64::from(inter_matrix[j]).max(1);
            q_intra[j] = ((2u64 << QMAT_SHIFT) / (qscale2 as u64 * im)) as i32;
            q_inter[j] = ((2u64 << QMAT_SHIFT) / (qscale2 as u64 * nm)) as i32;
        }
        Self {
            q_intra,
            q_inter,
            qscale,
            intra_dc_precision: intra_dc_precision.clamp(0, 3),
        }
    }

    /// Intra DC quantiser step in the FDCT output domain:
    /// `dc_scale << 3` with `dc_scale` from `ff_mpeg12_dc_scale_table`
    /// (`8 >> intra_dc_precision`, independent of `qscale` for MPEG-1/2).
    fn dc_step(&self) -> i32 {
        i32::from(MPEG12_DC_SCALE_TABLE[self.intra_dc_precision as usize][self.qscale as usize])
            << 3
    }

    /// Intra DC quantiser: `(dc + q/2) / q` with `q = dc_scale << 3`
    /// (FFmpeg `dct_quantize_c`; `block[0]` is assumed positive).
    pub fn quant_dc_intra(&self, dc: i32) -> i32 {
        let q = self.dc_step();
        (dc + (q >> 1)) / q
    }

    /// Quantise one intra block (DC included) and return the last non-zero
    /// index in *scan* order (always >= 0: the DC coefficient counts).
    pub fn quant_intra(&self, dct: &[i16; 64]) -> ([i16; 64], i32) {
        let mut q = [0i16; 64];
        q[0] = self.quant_dc_intra(i32::from(dct[0])) as i16;
        quant_ac(
            dct,
            &mut q,
            &self.q_intra,
            INTRA_QUANT_BIAS << (QMAT_SHIFT - QUANT_BIAS_SHIFT),
            1,
            0,
        )
    }

    /// Quantise one inter block and return the last non-zero index in
    /// *scan* order, or -1 when the block is all zero.
    pub fn quant_inter(&self, dct: &[i16; 64]) -> ([i16; 64], i32) {
        let mut q = [0i16; 64];
        quant_ac(dct, &mut q, &self.q_inter, 0, 0, -1)
    }

    /// Inverse quantisation of one intra block, matching FFmpeg's
    /// `mpeg2_decode_block_intra` for the DC coefficient (scaled by the
    /// picture's precision) and applying mismatch control to the AC
    /// coefficients for round-trip parity with the encoder.
    pub fn dequant_intra(&self, q: &[i16; 64], matrix: &[u16; 64]) -> [i16; 64] {
        let mut out = *q;
        // mpeg2_decode_block_intra: block[0] = dc * (1 << (3 - precision))
        // in the FDCT domain; dc_step() includes << 3, so we need << 3 too
        // for round-trip parity: (1 << (3 - precision)) << 3 = 1 << (6 - precision).
        out[0] = q[0].wrapping_mul(1 << (6 - self.intra_dc_precision));
        let qscale2 = self.qscale << 1;
        for j in 1..64 {
            let level = i32::from(q[j]);
            if level != 0 {
                // The C code works on the magnitude, shifts, and re-applies
                // the sign; a plain arithmetic shift of a negative value
                // would round the other way.
                let mag = (level.abs() * qscale2 * i32::from(matrix[j])) >> 4;
                out[j] = if level < 0 { -mag } else { mag } as i16;
            }
        }
        mismatch_control(&mut out);
        out
    }

    /// Inverse quantisation of one inter block (all 64 coefficients) as the
    /// MPEG-2 decoder does it (`mpeg2_decode_block_non_intra`): each level is
    /// oddified (`2 * |level| + 1`) before scaling, then mismatch controlled.
    /// FFmpeg's encoder reconstruction (`dct_unquantize_mpeg2_inter_c`) uses
    /// the same formula, so the reference picture matches every decoder.
    pub fn dequant_inter(&self, q: &[i16; 64], matrix: &[u16; 64]) -> [i16; 64] {
        let mut out = *q;
        let qscale2 = self.qscale << 1;
        for j in 0..64 {
            let level = i32::from(q[j]);
            if level != 0 {
                // FFmpeg's mpeg2_decode_block_non_intra() and
                // dct_unquantize_mpeg2_inter_c() use oddified multiplication:
                // ((2*|level| + 1) * qscale * quant_matrix[j]) >> 5.
                // The plain |level| * qscale2 * matrix >> 4 is a half-step too small
                // and desynchronises the reference picture across P frames.
                let mag = (((level.abs() << 1) + 1) * qscale2 * i32::from(matrix[j])) >> 5;
                out[j] = if level < 0 { -mag } else { mag } as i16;
            }
        }
        mismatch_control(&mut out);
        out
    }
}

/// MPEG-2 mismatch control, as the decoder applies it: when the sum of all
/// coefficients is even, flip the least significant bit of the last one.
fn mismatch_control(block: &mut [i16; 64]) {
    let sum: i32 = block.iter().map(|&c| i32::from(c)).sum();
    if sum & 1 == 0 {
        block[63] ^= 1;
    }
}

/// Shared AC quantiser: writes scan positions `start..64` and returns the
/// last non-zero scan index (or `start - 1` when all are zero).
fn quant_ac(
    dct: &[i16; 64],
    q: &mut [i16; 64],
    qmat: &[i32; 64],
    bias: i64,
    start: usize,
    empty: i32,
) -> ([i16; 64], i32) {
    let mut last = empty;
    for i in start..64 {
        let j = ZIGZAG_DIRECT[i] as usize;
        let level = i64::from(dct[j]) * i64::from(qmat[j]);
        let v = if level > 0 {
            ((bias + level) >> QMAT_SHIFT) as i32
        } else if level < 0 {
            -((bias - level) >> QMAT_SHIFT) as i32
        } else {
            0
        };
        if v != 0 {
            // MPEG-2 AC levels are coded as 12-bit two's complement in the
            // escape form; keep them inside that range like clip_coeffs().
            let v = v.clamp(-2047, 2047);
            q[j] = v as i16;
            last = i as i32;
        }
    }
    (*q, last)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Direct float DCT-II for comparison.
    fn fdct_float(block: &[i16; 64]) -> [f64; 64] {
        let mut out = [0.0f64; 64];
        for v in 0..8 {
            for u in 0..8 {
                let cu = if u == 0 { 1.0 / 2f64.sqrt() } else { 1.0 };
                let cv = if v == 0 { 1.0 / 2f64.sqrt() } else { 1.0 };
                let mut sum = 0.0;
                for y in 0..8 {
                    for x in 0..8 {
                        sum += f64::from(block[y * 8 + x])
                            * ((2 * x + 1) as f64 * u as f64 * std::f64::consts::PI / 16.0).cos()
                            * ((2 * y + 1) as f64 * v as f64 * std::f64::consts::PI / 16.0).cos();
                    }
                }
                out[v * 8 + u] = cu * cv / 4.0 * sum * 8.0;
            }
        }
        out
    }

    #[test]
    fn fdct_matches_float_reference() {
        let mut block = [0i16; 64];
        for (i, b) in block.iter_mut().enumerate() {
            *b = ((i * 37 + 11) % 256) as i16;
        }
        let expected = fdct_float(&block);
        fdct(&mut block);
        for (i, (&got, &want)) in block.iter().zip(expected.iter()).enumerate() {
            // IJG integer DCT is accurate to within ~1 LSB of the scaled output.
            assert!(
                (f64::from(got) - want).abs() <= 2.0,
                "coeff {i}: got {got}, want {want}"
            );
        }
    }

    #[test]
    fn fdct_of_flat_block_is_dc_times_8() {
        let mut block = [128i16; 64];
        fdct(&mut block);
        // DC of a flat 128 block: 8 (DCT gain) * 8 (mean) * 8 (IJG scale) = 8192.
        assert_eq!(block[0], 8192);
        assert!(block[1..].iter().all(|&c| c == 0));
    }

    #[test]
    fn dc_quant_roundtrips_mean_at_every_precision() {
        for precision in 0..=3u8 {
            let q = QuantCtx::new(4, &[16; 64], &[16; 64], precision);
            // FDCT-domain DC quantiser step: dc_scale << 3 = (8 >> p) << 3.
            let step: i32 = 64 >> precision;
            for mean in [0i32, 1, 64, 128, 200, 255] {
                let mut block = [mean as i16; 64];
                fdct(&mut block);
                let dc = i32::from(block[0]);
                let level = q.quant_dc_intra(dc);
                let mut qblock = [0i16; 64];
                qblock[0] = level as i16;
                let deq = q.dequant_intra(&qblock, &[16; 64]);
                // dequant_intra returns the true DCT domain; the FDCT output
                // is the same coefficients scaled by 8.
                let recon = i32::from(deq[0]) * 8;
                let expected = ((dc + step / 2) / step) * step;
                assert_eq!(recon, expected, "precision {precision} mean {mean}");
                assert!((recon - dc).abs() <= step / 2);
            }
        }
    }

    #[test]
    fn quantise_dequantise_is_close() {
        let q = QuantCtx::new(4, &[16; 64], &[16; 64], 0);
        let mut block = [0i16; 64];
        for (i, b) in block.iter_mut().enumerate() {
            *b = ((i * 53 + 7) % 200) as i16 - 100;
        }
        let mut dct = block;
        fdct(&mut dct);
        let (quant, _last) = q.quant_inter(&dct);
        let deq = q.dequant_inter(&quant, &[16; 64]);
        // The FDCT output is the true DCT coefficient scaled by 8; the
        // dequantised coefficients are in the true DCT domain. The quantiser
        // step in the FDCT domain is qscale * 16 = 64 (inter quantisation
        // truncates towards zero, so the worst case error is just under one
        // full step).
        for (i, (&orig, &rec)) in dct.iter().zip(deq.iter()).enumerate() {
            let diff = (i32::from(orig) - 8 * i32::from(rec)).abs();
            assert!(diff < 64, "coeff {i}: orig {orig} rec {rec}");
        }
    }

    #[test]
    fn dequant_inter_matches_mpeg2_oddification() {
        // Both mpeg2_decode_block_non_intra() and the encoder's
        // dct_unquantize_mpeg2_inter_c() use ((2*|level| + 1) * qscale2 *
        // matrix) >> 5; the plain |level| * qscale2 * matrix >> 4 formula is
        // a half-step too small and desynchronises the reference picture.
        let q = QuantCtx::new(4, &[16; 64], &[16; 64], 0);
        let mut levels = [0i16; 64];
        levels[0] = 1;
        levels[1] = -1;
        let out = q.dequant_inter(&levels, &[16; 64]);
        // (3 * 8 * 16) >> 5 = 12.
        assert_eq!(out[0], 12);
        assert_eq!(out[1], -12);
    }

    #[test]
    fn quant_inter_zero_block() {
        let q = QuantCtx::new(4, &[16; 64], &[16; 64], 0);
        let (quant, last) = q.quant_inter(&[0i16; 64]);
        assert_eq!(last, -1);
        assert!(quant.iter().all(|&c| c == 0));
    }

    #[test]
    fn zero_matrix_entries_do_not_divide_by_zero() {
        // A zero entry is invalid syntax; the constructor clamps it to 1
        // instead of panicking on division by zero.
        let q = QuantCtx::new(4, &[0; 64], &[0; 64], 0);
        // qscale2 = 8, entry 1: 2^22 / 8.
        assert_eq!(q.q_intra[0], (2u64 << QMAT_SHIFT) as i32 / 8);
        assert_eq!(q.q_inter[0], (2u64 << QMAT_SHIFT) as i32 / 8);
    }
}
