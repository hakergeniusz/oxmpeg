//! SP/SI slice reconstruction (H.264 8.5.2, JM `itrans_sp`/`itrans_sp_cr`).
//!
//! SP pictures are used for stream switching: the encoder sends a primary
//! SP picture instead of an I picture, and a "switching" SP picture can be
//! decoded from another stream. The reconstruction differs from a P picture:
//! the prediction is transformed and combined with the transmitted residual
//! in the transform domain, then requantized with the SP quantization
//! parameter QP_S before the inverse transform.
//!
//! Ported from JM 19.0 `ldecod/src/block.c` (`itrans_sp`, `itrans_sp_cr`),
//! `lcommon/src/transform.c` (`forward4x4`, `inverse4x4`) and
//! `lcommon/inc/ifunctions.h` (`isign`, `isignab`, `rshift_rnd_sf`).

/// JM `Q_BITS` (defines.h).
const Q_BITS: i32 = 15;
/// JM `DQ_BITS`, the inverse-transform output shift.
const DQ_BITS: i32 = 6;

/// Inverse level scale (JM `dequant_coef`, H.264 Table 8-13),
/// indexed `[qp % 6][raster position]`.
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

/// Forward level scale (JM `quant_coef`, H.264 Table 8-12).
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

/// SP decoding parameter (JM quant.h, H.264 equation 8-425).
const A: [[i32; 4]; 4] = [
    [16, 20, 16, 20],
    [20, 25, 20, 25],
    [16, 20, 16, 20],
    [20, 25, 20, 25],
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
fn qp_per(qp: i32) -> i32 {
    qp / 6
}

#[inline]
fn qp_rem(qp: i32) -> usize {
    (qp % 6) as usize
}

/// Forward 4x4 integer transform (JM `forward4x4`).
fn forward4x4(block: &mut [i32; 16]) {
    let mut tmp = [0i32; 16];
    // Horizontal
    for y in 0..4 {
        let p0 = block[y * 4];
        let p1 = block[y * 4 + 1];
        let p2 = block[y * 4 + 2];
        let p3 = block[y * 4 + 3];
        let t0 = p0 + p3;
        let t1 = p1 + p2;
        let t2 = p1 - p2;
        let t3 = p0 - p3;
        tmp[y * 4] = t0 + t1;
        tmp[y * 4 + 1] = (t3 << 1) + t2;
        tmp[y * 4 + 2] = t0 - t1;
        tmp[y * 4 + 3] = t3 - (t2 << 1);
    }
    // Vertical
    for x in 0..4 {
        let p0 = tmp[x];
        let p1 = tmp[x + 4];
        let p2 = tmp[x + 8];
        let p3 = tmp[x + 12];
        let t0 = p0 + p3;
        let t1 = p1 + p2;
        let t2 = p1 - p2;
        let t3 = p0 - p3;
        block[x] = t0 + t1;
        block[x + 4] = t2 + (t3 << 1);
        block[x + 8] = t0 - t1;
        block[x + 12] = t3 - (t2 << 1);
    }
}

/// Inverse 4x4 integer transform (JM `inverse4x4`).
fn inverse4x4(cof: &[i32; 16], out: &mut [i32; 16]) {
    let mut tmp = [0i32; 16];
    // Horizontal
    for y in 0..4 {
        let t0 = cof[y * 4];
        let t1 = cof[y * 4 + 1];
        let t2 = cof[y * 4 + 2];
        let t3 = cof[y * 4 + 3];
        let p0 = t0 + t2;
        let p1 = t0 - t2;
        let p2 = (t1 >> 1) - t3;
        let p3 = t1 + (t3 >> 1);
        tmp[y * 4] = p0 + p3;
        tmp[y * 4 + 1] = p1 + p2;
        tmp[y * 4 + 2] = p1 - p2;
        tmp[y * 4 + 3] = p0 - p3;
    }
    // Vertical
    for x in 0..4 {
        let t0 = tmp[x];
        let t1 = tmp[x + 4];
        let t2 = tmp[x + 8];
        let t3 = tmp[x + 12];
        let p0 = t0 + t2;
        let p1 = t0 - t2;
        let p2 = (t1 >> 1) - t3;
        let p3 = t1 + (t3 >> 1);
        out[x] = p0 + p3;
        out[x + 4] = p1 + p2;
        out[x + 8] = p1 - p2;
        out[x + 12] = p0 - p3;
    }
}

/// Reconstruct one SP/SI inter macroblock's luma plane.
///
/// `pred` holds the motion-compensated prediction (16x16), `levels` the raw
/// CAVLC levels per raster 4x4 block, `qp`/`qs` the luma QP and QP_S, and
/// `sp_switch` the slice's sp_for_switch_flag. The reconstruction is written
/// to `out` (16x16).
#[allow(clippy::too_many_arguments)]
pub fn reconstruct_sp_luma(
    pred: &[u8],
    pred_stride: usize,
    levels: &[[i16; 16]; 16],
    qp: u8,
    qs: u8,
    sp_switch: bool,
    out: &mut [u8],
    out_stride: usize,
) {
    let qp = qp as i32;
    let qs = qs as i32;
    let qp_per_v = qp_per(qp);
    let qp_rem_v = qp_rem(qp);
    let qp_per_sp = qp_per(qs);
    let qp_rem_sp = qp_rem(qs);
    let q_bits_sp = Q_BITS + qp_per_sp;

    for by in 0..4 {
        for bx in 0..4 {
            let blk = by * 4 + bx;
            let mut pblock = [0i32; 16];
            for y in 0..4 {
                for x in 0..4 {
                    pblock[y * 4 + x] = pred[(by * 4 + y) * pred_stride + bx * 4 + x] as i32;
                }
            }
            forward4x4(&mut pblock);

            let mut cof = [0i32; 16];
            for y in 0..4 {
                for x in 0..4 {
                    let i = y * 4 + x;
                    let icof = levels[blk][i] as i32;
                    let ilev = if sp_switch {
                        // Switching SP / SI: requantize the prediction and add
                        // the residual levels.
                        let v =
                            rshift_rnd_sf(pblock[i].abs() * QUANT_COEF[qp_rem_sp][i], q_bits_sp);
                        isignab(v, pblock[i]) + icof
                    } else {
                        // Primary SP: combine prediction and residual in the
                        // transform domain, then requantize at QP_S.
                        let v = pblock[i]
                            + (((icof * DEQUANT_COEF[qp_rem_v][i] * A[y][x]) << qp_per_v) >> 6);
                        isign(v) * rshift_rnd_sf(v.abs() * QUANT_COEF[qp_rem_sp][i], q_bits_sp)
                    };
                    cof[i] = (ilev * DEQUANT_COEF[qp_rem_sp][i]) << qp_per_sp;
                }
            }

            let mut rres = [0i32; 16];
            inverse4x4(&cof, &mut rres);
            for y in 0..4 {
                for x in 0..4 {
                    out[(by * 4 + y) * out_stride + bx * 4 + x] =
                        clip_u8(rshift_rnd_sf(rres[y * 4 + x], DQ_BITS));
                }
            }
        }
    }
}

/// Reconstruct one SP/SI inter macroblock's chroma plane (4:2:0, 8x8).
///
/// `pred` holds the chroma prediction, `dc` the four raw chroma DC levels,
/// `ac` the raw AC levels per raster 4x4 block, `qp` the luma QP and `qs`
/// the QP_S. The 8x8 reconstruction is written to `out`.
#[allow(clippy::too_many_arguments)]
pub fn reconstruct_sp_chroma(
    pred: &[u8],
    pred_stride: usize,
    dc: &[i16; 4],
    ac: &[[i16; 16]; 4],
    qp: u8,
    qs: u8,
    sp_switch: bool,
    si: bool,
    out: &mut [u8],
    out_stride: usize,
) {
    let qp = qp as i32;
    let qs = qs as i32;
    let mut qp_per_v = qp_per(QP_SCALE_CR[qp as usize] as i32);
    let mut qp_rem_v = qp_rem(QP_SCALE_CR[qp as usize] as i32);
    let qp_per_sp = qp_per(QP_SCALE_CR[qs as usize] as i32);
    let qp_rem_sp = qp_rem(QP_SCALE_CR[qs as usize] as i32);
    let q_bits_sp = Q_BITS + qp_per_sp;
    if si {
        qp_per_v = qp_per_sp;
        qp_rem_v = qp_rem_sp;
    }

    let mut pblock = [[0i32; 16]; 4];
    for by in 0..2 {
        for bx in 0..2 {
            let b = by * 2 + bx;
            for y in 0..4 {
                for x in 0..4 {
                    pblock[b][y * 4 + x] = pred[(by * 4 + y) * pred_stride + bx * 4 + x] as i32;
                }
            }
            forward4x4(&mut pblock[b]);
        }
    }

    // 2x2 transform of the DC coefficients.
    let mut mp1 = [0i32; 4];
    mp1[0] = pblock[0][0] + pblock[2][0] + pblock[1][0] + pblock[3][0];
    mp1[1] = pblock[0][0] - pblock[2][0] + pblock[1][0] - pblock[3][0];
    mp1[2] = pblock[0][0] + pblock[2][0] - pblock[1][0] - pblock[3][0];
    mp1[3] = pblock[0][0] - pblock[2][0] - pblock[1][0] + pblock[3][0];

    let mut cof = [[0i32; 16]; 4];
    if sp_switch || si {
        for n2 in 0..2 {
            for n1 in 0..2 {
                let i = n2 + n1 * 2;
                let mut v = rshift_rnd_sf(mp1[i].abs() * QUANT_COEF[qp_rem_sp][0], q_bits_sp + 1);
                v = isignab(v, mp1[i]) + dc[n2 * 2 + n1] as i32;
                mp1[i] = (v * DEQUANT_COEF[qp_rem_sp][0]) << qp_per_sp;
            }
        }
        for b in 0..4 {
            for i in 1..16 {
                let icof = ac[b][i] as i32;
                let mut v = rshift_rnd_sf(pblock[b][i].abs() * QUANT_COEF[qp_rem_sp][i], q_bits_sp);
                v = isignab(v, pblock[b][i]) + icof;
                cof[b][i] = (v * DEQUANT_COEF[qp_rem_sp][i]) << qp_per_sp;
            }
        }
    } else {
        for n2 in 0..2 {
            for n1 in 0..2 {
                let i = n2 + n1 * 2;
                let mut v = mp1[i]
                    + (((dc[n2 * 2 + n1] as i32 * DEQUANT_COEF[qp_rem_v][0] * A[0][0])
                        << qp_per_v)
                        >> 5);
                v = isign(v) * rshift_rnd_sf(v.abs() * QUANT_COEF[qp_rem_sp][0], q_bits_sp + 1);
                mp1[i] = (v * DEQUANT_COEF[qp_rem_sp][0]) << qp_per_sp;
            }
        }
        for b in 0..4 {
            for y in 0..4 {
                for x in 0..4 {
                    let i = y * 4 + x;
                    if i == 0 {
                        continue;
                    }
                    let icof = ac[b][i] as i32;
                    let mut v = pblock[b][i]
                        + (((icof * DEQUANT_COEF[qp_rem_v][i] * A[y][x]) << qp_per_v) >> 6);
                    v = isign(v) * rshift_rnd_sf(v.abs() * QUANT_COEF[qp_rem_sp][i], q_bits_sp);
                    cof[b][i] = (v * DEQUANT_COEF[qp_rem_sp][i]) << qp_per_sp;
                }
            }
        }
    }

    // Inverse 2x2 Hadamard of the DC values into the four DC positions.
    cof[0][0] = (mp1[0] + mp1[1] + mp1[2] + mp1[3]) >> 1;
    cof[1][0] = (mp1[0] + mp1[1] - mp1[2] - mp1[3]) >> 1;
    cof[2][0] = (mp1[0] - mp1[1] + mp1[2] - mp1[3]) >> 1;
    cof[3][0] = (mp1[0] - mp1[1] - mp1[2] + mp1[3]) >> 1;

    for b in 0..4 {
        let mut rres = [0i32; 16];
        inverse4x4(&cof[b], &mut rres);
        let by = b / 2;
        let bx = b % 2;
        for y in 0..4 {
            for x in 0..4 {
                out[(by * 4 + y) * out_stride + bx * 4 + x] =
                    clip_u8(rshift_rnd_sf(rres[y * 4 + x], DQ_BITS));
            }
        }
    }
}
