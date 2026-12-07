//! SP/SI slice reconstruction (H.264 8.5.2).
//!
//! SP pictures are used for stream switching. For every non-intra macroblock
//! in an SP (or SI) slice the prediction is forward transformed, quantized
//! with the SP quantization parameter `QS`, combined with the transmitted
//! residual levels, dequantized with `QS` and inverse transformed. This is
//! `itrans_sp` / `itrans_sp_cr` in JM 19.0 `ldecod/src/block.c`.
//!
//! Only the progressive 4:2:0 8-bit paths are implemented; callers keep the
//! regular reconstruction for other formats.

/// Per-macroblock SP reconstruction parameters.
#[derive(Clone, Copy, Debug)]
pub struct SpParams {
    /// Slice QP after `mb_qp_delta` (JM `currSlice->qp`).
    pub qp: i32,
    /// SP quantization parameter (JM `currSlice->qs`).
    pub qs: i32,
    /// `sp_for_switch_flag` from the slice header.
    pub sp_switch: bool,
}

/// JM `Q_BITS` (defines.h): precision of the forward transform output.
const Q_BITS: i32 = 15;
/// JM `DQ_BITS`: shift applied after the inverse transform.
const DQ_BITS: i32 = 6;

/// Inverse level scale (H.264 Table 8-13), indexed `[qp % 6][raster]`.
/// JM `ldecod/inc/quant.h` `dequant_coef`.
const DEQUANT_COEF: [[i32; 16]; 6] = [
    [
        10, 13, 10, 13, 13, 16, 13, 16, 10, 13, 10, 13, 13, 16, 13, 16,
    ],
    [
        11, 14, 11, 14, 14, 18, 14, 18, 11, 14, 11, 14, 14, 18, 14, 18,
    ],
    [
        13, 16, 13, 16, 16, 20, 16, 20, 13, 16, 13, 16, 16, 20, 16, 20,
    ],
    [
        14, 18, 14, 18, 18, 23, 18, 23, 14, 18, 14, 18, 18, 23, 18, 23,
    ],
    [
        16, 20, 16, 20, 20, 25, 20, 25, 16, 20, 16, 20, 20, 25, 20, 25,
    ],
    [
        18, 23, 18, 23, 23, 29, 23, 29, 18, 23, 18, 23, 23, 29, 23, 29,
    ],
];

/// Forward level scale (H.264 Table 8-12), indexed `[qp % 6][raster]`.
/// JM `ldecod/inc/quant.h` `quant_coef`.
const QUANT_COEF: [[i32; 16]; 6] = [
    [
        13107, 8066, 13107, 8066, 8066, 5243, 8066, 5243, 13107, 8066, 13107, 8066, 8066, 5243,
        8066, 5243,
    ],
    [
        11916, 7490, 11916, 7490, 7490, 4660, 7490, 4660, 11916, 7490, 11916, 7490, 7490, 4660,
        7490, 4660,
    ],
    [
        10082, 6554, 10082, 6554, 6554, 4194, 6554, 4194, 10082, 6554, 10082, 6554, 6554, 4194,
        6554, 4194,
    ],
    [
        9362, 5825, 9362, 5825, 5825, 3647, 5825, 3647, 9362, 5825, 9362, 5825, 5825, 3647, 5825,
        3647,
    ],
    [
        8192, 5243, 8192, 5243, 5243, 3355, 5243, 3355, 8192, 5243, 8192, 5243, 5243, 3355, 5243,
        3355,
    ],
    [
        7282, 4559, 7282, 4559, 4559, 2893, 4559, 2893, 7282, 4559, 7282, 4559, 4559, 2893, 4559,
        2893,
    ],
];

/// SP decoding parameter (H.264 equation 8-425), JM `quant.h` `A`.
const A_MATRIX: [i32; 16] = [
    16, 20, 16, 20, 20, 25, 20, 25, 16, 20, 16, 20, 20, 25, 20, 25,
];

/// H.264 Table 8-15 chroma QP mapping (JM `QP_SCALE_CR`).
const QP_SCALE_CR: [u8; 52] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 29, 30, 31, 32, 32, 33, 34, 34, 35, 35, 36, 36, 37, 37, 37, 38, 38, 38, 39, 39,
    39, 39,
];

#[inline]
fn rshift_rnd_sf(x: i32, a: i32) -> i32 {
    (x + (1 << (a - 1))) >> a
}

#[inline]
fn isign(x: i32) -> i32 {
    i32::from(x > 0) - i32::from(x < 0)
}

#[inline]
fn isignab(a: i32, b: i32) -> i32 {
    if b < 0 { -a.abs() } else { a.abs() }
}

#[inline]
fn clip_u8(x: i32) -> u8 {
    x.clamp(0, 255) as u8
}

#[inline]
fn per_of(qp: i32) -> i32 {
    qp / 6
}

#[inline]
fn rem_of(qp: i32) -> usize {
    (qp % 6) as usize
}

/// JM `forward4x4` (`lcommon/src/transform.c`) on one 4x4 block.
fn forward4x4(blk: &mut [i32; 16]) {
    let mut tmp = [0i32; 16];
    // Horizontal
    for j in 0..4 {
        let p0 = blk[j * 4];
        let p1 = blk[j * 4 + 1];
        let p2 = blk[j * 4 + 2];
        let p3 = blk[j * 4 + 3];
        let t0 = p0 + p3;
        let t1 = p1 + p2;
        let t2 = p1 - p2;
        let t3 = p0 - p3;
        tmp[j * 4] = t0 + t1;
        tmp[j * 4 + 1] = (t3 << 1) + t2;
        tmp[j * 4 + 2] = t0 - t1;
        tmp[j * 4 + 3] = t3 - (t2 << 1);
    }
    // Vertical
    for i in 0..4 {
        let p0 = tmp[i];
        let p1 = tmp[4 + i];
        let p2 = tmp[8 + i];
        let p3 = tmp[12 + i];
        let t0 = p0 + p3;
        let t1 = p1 + p2;
        let t2 = p1 - p2;
        let t3 = p0 - p3;
        blk[i] = t0 + t1;
        blk[4 + i] = t2 + (t3 << 1);
        blk[8 + i] = t0 - t1;
        blk[12 + i] = t3 - (t2 << 1);
    }
}

/// JM `inverse4x4` (`lcommon/src/transform.c`) on one 4x4 block.
fn inverse4x4(cof: &[i32; 16], out: &mut [i32; 16]) {
    let mut tmp = [0i32; 16];
    // Horizontal
    for j in 0..4 {
        let t0 = cof[j * 4];
        let t1 = cof[j * 4 + 1];
        let t2 = cof[j * 4 + 2];
        let t3 = cof[j * 4 + 3];
        let p0 = t0 + t2;
        let p1 = t0 - t2;
        let p2 = (t1 >> 1) - t3;
        let p3 = t1 + (t3 >> 1);
        tmp[j * 4] = p0 + p3;
        tmp[j * 4 + 1] = p1 + p2;
        tmp[j * 4 + 2] = p1 - p2;
        tmp[j * 4 + 3] = p0 - p3;
    }
    // Vertical
    for i in 0..4 {
        let t0 = tmp[i];
        let t1 = tmp[4 + i];
        let t2 = tmp[8 + i];
        let t3 = tmp[12 + i];
        let p0 = t0 + t2;
        let p1 = t0 - t2;
        let p2 = (t1 >> 1) - t3;
        let p3 = t1 + (t3 >> 1);
        out[i] = p0 + p3;
        out[4 + i] = p1 + p2;
        out[8 + i] = p1 - p2;
        out[12 + i] = p0 - p3;
    }
}

/// Reconstruct one non-intra luma macroblock of an SP slice in place.
///
/// `pixels` points at the macroblock's prediction (already motion
/// compensated); `levels` holds the transmitted residual levels in raster
/// order per 4x4 block, indexed by raster block index `by * 4 + bx`.
/// Reference: JM `itrans_sp` (`ldecod/src/block.c`).
pub fn reconstruct_luma_mb(
    pixels: &mut [u8],
    stride: usize,
    levels: &[[i16; 16]; 16],
    params: SpParams,
) {
    let qp_per = per_of(params.qp);
    let qp_rem = rem_of(params.qp);
    let qp_per_sp = per_of(params.qs);
    let qp_rem_sp = rem_of(params.qs);
    let q_bits_sp = Q_BITS + qp_per_sp;

    for by in 0..4usize {
        for bx in 0..4usize {
            let blk = by * 4 + bx;
            let base = by * 4 * stride + bx * 4;
            let mut pblock = [0i32; 16];
            for j in 0..4 {
                for i in 0..4 {
                    pblock[j * 4 + i] = pixels[base + j * stride + i] as i32;
                }
            }
            forward4x4(&mut pblock);

            let mut cof = [0i32; 16];
            for k in 0..16 {
                let icof = levels[blk][k] as i32;
                let ilev = if params.sp_switch {
                    let q = rshift_rnd_sf(pblock[k].abs() * QUANT_COEF[qp_rem_sp][k], q_bits_sp);
                    isignab(q, pblock[k]) + icof
                } else {
                    let v = pblock[k]
                        + (((icof * DEQUANT_COEF[qp_rem][k] * A_MATRIX[k]) << qp_per) >> 6);
                    isign(v) * rshift_rnd_sf(v.abs() * QUANT_COEF[qp_rem_sp][k], q_bits_sp)
                };
                cof[k] = (ilev * DEQUANT_COEF[qp_rem_sp][k]) << qp_per_sp;
            }

            let mut rres = [0i32; 16];
            inverse4x4(&cof, &mut rres);
            for j in 0..4 {
                for i in 0..4 {
                    pixels[base + j * stride + i] =
                        clip_u8(rshift_rnd_sf(rres[j * 4 + i], DQ_BITS));
                }
            }
        }
    }
}

/// Reconstruct one non-intra chroma macroblock of an SP slice in place (4:2:0).
///
/// `u`/`v` point at the 8x8 chroma prediction. `dc` holds the raw chroma DC
/// levels per plane (JM `cofu` order) and `ac[plane][blk][k]` the residual
/// levels in raster order (index 0 unused, the DC comes from `dc`).
/// Reference: JM `itrans_sp_cr` (`ldecod/src/block.c`).
#[allow(clippy::too_many_arguments)]
pub fn reconstruct_chroma_mb(
    u: &mut [u8],
    v: &mut [u8],
    stride: usize,
    dc: &[[i16; 8]; 2],
    ac: &[[[i16; 16]; 8]; 2],
    params: SpParams,
) {
    let qp = params.qp;
    let qs = params.qs;
    // JM maps the raw QP through QP_SCALE_CR for chroma (no PPS offset).
    let qp_c = QP_SCALE_CR[qp.clamp(0, 51) as usize] as i32;
    let qs_c = QP_SCALE_CR[qs.clamp(0, 51) as usize] as i32;
    let qp_per = qp_c / 6;
    let qp_rem = (qp_c % 6) as usize;
    let qp_per_sp = qs_c / 6;
    let qp_rem_sp = (qs_c % 6) as usize;
    let q_bits_sp = Q_BITS + qp_per_sp;

    for (plane_idx, plane) in [u, v].into_iter().enumerate() {
        let mut pblock = [[0i32; 8]; 8];
        for j in 0..8 {
            for i in 0..8 {
                pblock[j][i] = plane[j * stride + i] as i32;
            }
        }
        // Forward transform each 4x4 block of the prediction.
        for n2 in [0usize, 4] {
            for n1 in [0usize, 4] {
                let mut blk = [0i32; 16];
                for j in 0..4 {
                    for i in 0..4 {
                        blk[j * 4 + i] = pblock[n2 + j][n1 + i];
                    }
                }
                forward4x4(&mut blk);
                for j in 0..4 {
                    for i in 0..4 {
                        pblock[n2 + j][n1 + i] = blk[j * 4 + i];
                    }
                }
            }
        }

        // 2x2 Hadamard of the transformed prediction DC coefficients.
        let mut mp1 = [0i32; 4];
        mp1[0] = pblock[0][0] + pblock[4][0] + pblock[0][4] + pblock[4][4];
        mp1[1] = pblock[0][0] - pblock[4][0] + pblock[0][4] - pblock[4][4];
        mp1[2] = pblock[0][0] + pblock[4][0] - pblock[0][4] - pblock[4][4];
        mp1[3] = pblock[0][0] - pblock[4][0] - pblock[0][4] + pblock[4][4];

        // DC coefficients: `dc[n2 * 2 + n1]` is the level of block (n2, n1);
        // it is combined with `mp1[n2 + 2 * n1]` (verified against the ITU
        // golden output with the JM reference decoder).
        let mut mp1_out = [0i32; 4];
        for n2 in 0..2usize {
            for n1 in 0..2usize {
                let idx = n2 + 2 * n1;
                let level = dc[plane_idx][n2 * 2 + n1] as i32;
                let ilev = if params.sp_switch {
                    let q = rshift_rnd_sf(mp1[idx].abs() * QUANT_COEF[qp_rem_sp][0], q_bits_sp + 1);
                    isignab(q, mp1[idx]) + level
                } else {
                    let v = mp1[idx]
                        + (((level * DEQUANT_COEF[qp_rem][0] * A_MATRIX[0]) << qp_per) >> 5);
                    isign(v) * rshift_rnd_sf(v.abs() * QUANT_COEF[qp_rem_sp][0], q_bits_sp + 1)
                };
                mp1_out[idx] = (ilev * DEQUANT_COEF[qp_rem_sp][0]) << qp_per_sp;
            }
        }

        let mut cof = [[0i32; 16]; 4];
        for n2 in 0..2usize {
            for n1 in 0..2usize {
                let blk = n2 * 2 + n1;
                for j in 0..4usize {
                    for i in 0..4usize {
                        let k = j * 4 + i;
                        if k == 0 {
                            continue;
                        }
                        let icof = ac[plane_idx][blk][k] as i32;
                        let v = pblock[n2 * 4 + j][n1 * 4 + i]
                            + (((icof * DEQUANT_COEF[qp_rem][k] * A_MATRIX[k]) << qp_per) >> 6);
                        let ilev =
                            isign(v) * rshift_rnd_sf(v.abs() * QUANT_COEF[qp_rem_sp][k], q_bits_sp);
                        cof[blk][k] = (ilev * DEQUANT_COEF[qp_rem_sp][k]) << qp_per_sp;
                    }
                }
            }
        }
        // Inverse 2x2 Hadamard of the DC coefficients.
        let m = mp1_out;
        cof[0][0] = (m[0] + m[1] + m[2] + m[3]) >> 1;
        cof[1][0] = (m[0] + m[1] - m[2] - m[3]) >> 1;
        cof[2][0] = (m[0] - m[1] + m[2] - m[3]) >> 1;
        cof[3][0] = (m[0] - m[1] - m[2] + m[3]) >> 1;

        for n2 in 0..2usize {
            for n1 in 0..2usize {
                let blk = n2 * 2 + n1;
                let mut rres = [0i32; 16];
                inverse4x4(&cof[blk], &mut rres);
                for j in 0..4usize {
                    for i in 0..4usize {
                        plane[(n2 * 4 + j) * stride + n1 * 4 + i] =
                            clip_u8(rshift_rnd_sf(rres[j * 4 + i], DQ_BITS));
                    }
                }
            }
        }
    }
}
