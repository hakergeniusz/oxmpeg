//! VP9 coefficient token writer: the exact inverse of
//! `oxmpeg-codec-vp9`'s `decode_coeffs_block`.
//!
//! The decoder walks the coefficient positions in scan order, reading an
//! end-of-block flag before the first coefficient and after every non-zero
//! one, a zero/non-zero flag per coefficient, a magnitude tree for non-zero
//! values (with fixed extra-bit probabilities beyond category 1) and a sign
//! bit. The neighbour context `nnz` is updated after every coefficient from
//! the values already coded in this block, exactly as the decoder does it.

use oxmpeg_codec_vp9::data::{
    COL_SCAN_4X4, COL_SCAN_4X4_NB, COL_SCAN_8X8, COL_SCAN_8X8_NB, DEFAULT_SCAN_4X4,
    DEFAULT_SCAN_4X4_NB, DEFAULT_SCAN_8X8, DEFAULT_SCAN_8X8_NB, PARETO8, ROW_SCAN_4X4,
    ROW_SCAN_4X4_NB, ROW_SCAN_8X8, ROW_SCAN_8X8_NB,
};
use oxmpeg_codec_vp9::prob::CountContext;
use oxmpeg_codec_vp9::types::TxSize;

use crate::bool_encoder::BoolEncoder;

/// Coefficient counts per band for a transform size.
///
/// Mirrors `BAND_COUNTS` in `oxmpeg-codec-vp9/src/block.rs` (FFmpeg's
/// `band_counts`, vp9block.c); the six bands cover every coefficient.
pub(crate) fn band_counts(tx_size: TxSize) -> [i16; 6] {
    match tx_size {
        TxSize::Tx4x4 => [1, 2, 3, 4, 3, 3],
        _ => [1, 2, 3, 4, 11, 43],
    }
}

/// Select the scan order and neighbour table for a luma transform block.
///
/// `txtp` is the decoder's `TxType` value: 0 = DCT_DCT, 1 = DCT_ADST,
/// 2 = ADST_DCT, 3 = ADST_ADST. Mirrors `select_scan_y` in block.rs.
pub(crate) fn scan_y(tx_size: TxSize, txtp: usize) -> (&'static [i16], &'static [[i16; 2]]) {
    match tx_size {
        TxSize::Tx4x4 => match txtp {
            1 => (&COL_SCAN_4X4, &COL_SCAN_4X4_NB),
            2 => (&ROW_SCAN_4X4, &ROW_SCAN_4X4_NB),
            _ => (&DEFAULT_SCAN_4X4, &DEFAULT_SCAN_4X4_NB),
        },
        _ => match txtp {
            1 => (&COL_SCAN_8X8, &COL_SCAN_8X8_NB),
            2 => (&ROW_SCAN_8X8, &ROW_SCAN_8X8_NB),
            _ => (&DEFAULT_SCAN_8X8, &DEFAULT_SCAN_8X8_NB),
        },
    }
}

/// Expand a 3-probability coef entry to the 11-probability form used while
/// decoding, mirroring `expand_coef_prob` in block.rs.
#[inline]
pub(crate) fn expand_coef_prob(p3: &[u8; 3]) -> [u8; 11] {
    let mut out = [0u8; 11];
    out[0] = p3[0];
    out[1] = p3[1];
    out[2] = p3[2];
    out[3..11].copy_from_slice(&PARETO8[p3[2] as usize]);
    out
}

/// The decoder's coefficient "cache" class for a non-zero magnitude.
///
/// `decode_coeffs_block` stores 1, 2, 3 (for both 3 and 4), 4 (cat 1/2) and 5
/// (cat 3+) at the coefficient's raster position; later neighbour contexts
/// read those values back.
fn cache_class(val: i32) -> u8 {
    match val.abs() {
        1 => 1,
        2 => 2,
        3 | 4 => 3,
        5..=10 => 4,
        _ => 5,
    }
}

/// Write the magnitude tree for one non-zero coefficient (sign excluded).
///
/// Mirrors the decoder's magnitude tree: `tp[2]` splits 1 from 2+, `tp[3]`
/// splits 2..4 from 5+, `tp[4]`/`tp[5]` split 2 / 3-4, `tp[6]` splits
/// 5-10 from 11+, `tp[7]` splits 5-6 / 7-10, `tp[8]`/`tp[9]`/`tp[10]`
/// split the 11-18 / 19-34 / 35-66 / 67+ categories. Extra bits above
/// category 1 use the fixed probabilities the decoder reads for them.
fn write_magnitude(be: &mut BoolEncoder, val: i32, tp: &[u8; 11]) {
    debug_assert!(val >= 1);
    if val == 1 {
        be.put(false, tp[2]);
        return;
    }
    be.put(true, tp[2]);
    if val <= 4 {
        be.put(false, tp[3]);
        if val == 2 {
            be.put(false, tp[4]);
        } else {
            be.put(true, tp[4]);
            be.put(val == 4, tp[5]);
        }
    } else if val <= 10 {
        be.put(true, tp[3]);
        be.put(false, tp[6]);
        if val <= 6 {
            be.put(false, tp[7]);
            be.put(val == 6, 159);
        } else {
            be.put(true, tp[7]);
            let v = val - 7;
            be.put(v & 2 != 0, 165);
            be.put(v & 1 != 0, 145);
        }
    } else {
        be.put(true, tp[3]);
        be.put(true, tp[6]);
        if val <= 34 {
            be.put(false, tp[8]);
            if val <= 18 {
                be.put(false, tp[9]);
                let v = val - 11;
                be.put(v & 4 != 0, 173);
                be.put(v & 2 != 0, 148);
                be.put(v & 1 != 0, 140);
            } else {
                be.put(true, tp[9]);
                let v = val - 19;
                be.put(v & 8 != 0, 176);
                be.put(v & 4 != 0, 155);
                be.put(v & 2 != 0, 140);
                be.put(v & 1 != 0, 135);
            }
        } else {
            be.put(true, tp[8]);
            if val <= 66 {
                be.put(false, tp[10]);
                let v = val - 35;
                be.put(v & 16 != 0, 180);
                be.put(v & 8 != 0, 157);
                be.put(v & 4 != 0, 141);
                be.put(v & 2 != 0, 134);
                be.put(v & 1 != 0, 130);
            } else {
                be.put(true, tp[10]);
                // 8-bit profile: 14 extra bits below the category base.
                debug_assert!(val < 67 + (1 << 14), "coefficient magnitude out of range");
                let v = val - 67;
                const PROBS: [u8; 14] = [
                    254, 254, 254, 252, 249, 243, 230, 196, 177, 153, 140, 133, 130, 129,
                ];
                for (i, &prob) in PROBS.iter().enumerate() {
                    let bit = 13 - i;
                    be.put(v & (1 << bit) != 0, prob);
                }
            }
        }
    }
}

/// Write one 4x4 transform block's coefficients and return its EOB.
///
/// `q` is the quantised block in raster order, `p` the
/// `[band][ctx][3]` probability table for this transform size, plane and
/// intra/inter class, `nnz` the neighbour context for the first coefficient.
// Port of FFmpeg's decode_coeffs_b_generic call shape (block, probs, scan,
// neighbour table, band counts, count sink): the argument list mirrors the
// decoder's, so bundling it in a struct would obscure the correspondence.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_coeffs_block(
    be: &mut BoolEncoder,
    q: &[i32],
    p: &[[[u8; 3]; 6]; 6],
    nnz: usize,
    scan: &[i16],
    nb: &[[i16; 2]],
    band_counts: &[i16; 6],
    mut counts: Option<&mut CountContext>,
    ci: [usize; 3],
) -> usize {
    // End of block: one past the last non-zero coefficient in scan order.
    let eob = scan
        .iter()
        .take(q.len())
        .rposition(|&rc| q[rc as usize] != 0)
        .map_or(0, |i| i + 1);

    let mut nnz = nnz.min(5);
    let mut band = 0usize;
    let mut band_left = band_counts[0] as usize;
    let mut cache = [0u8; 1024];
    let mut i = 0usize;
    // The decoder reads an EOB flag before the first coefficient and after
    // every non-zero one.
    let mut read_eob = true;

    while i < q.len() {
        if read_eob {
            let tp = expand_coef_prob(&p[band][nnz]);
            let more = i < eob;
            be.put(more, tp[0]);
            if let Some(c) = counts.as_deref_mut() {
                c.eob[ci[0]][ci[1]][ci[2]][band][nnz][usize::from(more)] += 1;
            }
            if !more {
                break;
            }
        }
        let rc = scan[i] as usize;
        let val = q[rc];
        let tp = expand_coef_prob(&p[band][nnz]);
        if val == 0 {
            be.put(false, tp[1]);
            if let Some(c) = counts.as_deref_mut() {
                c.coef[ci[0]][ci[1]][ci[2]][band][nnz][0] += 1;
            }
            cache[rc] = 0;
            band_left -= 1;
            if band_left == 0 {
                band += 1;
                if band < 6 {
                    band_left = band_counts[band] as usize;
                }
            }
            let c0 = cache[nb[i][0] as usize];
            let c1 = cache[nb[i][1] as usize];
            nnz = (((1 + u32::from(c0) + u32::from(c1)) >> 1) as usize).min(5);
            i += 1;
            read_eob = false;
        } else {
            be.put(true, tp[1]);
            if let Some(c) = counts.as_deref_mut() {
                c.coef[ci[0]][ci[1]][ci[2]][band][nnz][if val.abs() == 1 { 1 } else { 2 }] += 1;
            }
            write_magnitude(be, val.abs(), &tp);
            band_left -= 1;
            if band_left == 0 {
                band += 1;
                if band < 6 {
                    band_left = band_counts[band] as usize;
                }
            }
            be.put_bit(val < 0);
            cache[rc] = cache_class(val);
            let c0 = cache[nb[i][0] as usize];
            let c1 = cache[nb[i][1] as usize];
            nnz = (((1 + u32::from(c0) + u32::from(c1)) >> 1) as usize).min(5);
            i += 1;
            read_eob = true;
        }
    }
    eob
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_codec_vp9::bool_decoder::BoolDecoder;
    use oxmpeg_codec_vp9::data::{DEFAULT_COEF_PROBS, DEFAULT_SCAN_8X8, DEFAULT_SCAN_8X8_NB};

    /// Round-trip a block through the encoder and a decoder-side model of
    /// `decode_coeffs_block`'s token reads (same tree, same contexts), and
    /// check the coefficients come back unchanged.
    #[test]
    fn tokens_roundtrip_through_the_decoder_tree() {
        let p4 = &DEFAULT_COEF_PROBS[0][0][0];
        let cases: [[i32; 16]; 3] = [
            [0; 16],
            [40, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, -3, 0, 0, 7, 0, 0, 0, 15, 0, 0, 0, 1, 0, -150, 25],
        ];
        for q in cases {
            let mut be = BoolEncoder::new();
            write_coeffs_block(
                &mut be,
                &q,
                p4,
                0,
                &DEFAULT_SCAN_4X4,
                &DEFAULT_SCAN_4X4_NB,
                &band_counts(TxSize::Tx4x4),
                None,
                [0, 0, 0],
            );
            let data = be.finish();
            let mut bd = BoolDecoder::new(&data).expect("stream");
            assert!(!bd.get_prob(128), "marker bit");
            let decoded = read_block(
                &mut bd,
                p4,
                &DEFAULT_SCAN_4X4,
                &DEFAULT_SCAN_4X4_NB,
                &band_counts(TxSize::Tx4x4),
                16,
            );
            assert_eq!(decoded, q.to_vec());
        }
    }

    /// The same round trip for an 8x8 transform block.
    #[test]
    fn tokens_roundtrip_8x8() {
        let p8 = &DEFAULT_COEF_PROBS[1][0][0];
        let mut q = [0i32; 64];
        q[0] = 12;
        q[1] = -5;
        q[9] = 3;
        q[63] = 1;
        let mut be = BoolEncoder::new();
        write_coeffs_block(
            &mut be,
            &q,
            p8,
            0,
            &DEFAULT_SCAN_8X8,
            &DEFAULT_SCAN_8X8_NB,
            &band_counts(TxSize::Tx8x8),
            None,
            [0, 0, 0],
        );
        let data = be.finish();
        let mut bd = BoolDecoder::new(&data).expect("stream");
        assert!(!bd.get_prob(128), "marker bit");
        let decoded = read_block(
            &mut bd,
            p8,
            &DEFAULT_SCAN_8X8,
            &DEFAULT_SCAN_8X8_NB,
            &band_counts(TxSize::Tx8x8),
            64,
        );
        assert_eq!(decoded, q.to_vec());
    }

    /// Minimal decoder-side reader mirroring `decode_coeffs_block`.
    fn read_block(
        bd: &mut BoolDecoder<'_>,
        p: &[[[u8; 3]; 6]; 6],
        scan: &[i16],
        nb: &[[i16; 2]],
        band_counts: &[i16; 6],
        n: usize,
    ) -> Vec<i32> {
        let mut out = vec![0i32; n];
        let mut nnz = 0usize;
        let mut band = 0usize;
        let mut band_left = band_counts[0] as usize;
        let mut cache = [0u8; 1024];
        let mut i = 0usize;
        'outer: loop {
            if i >= n {
                break;
            }
            let tp = expand_coef_prob(&p[band][nnz]);
            if !bd.get_prob(tp[0]) {
                break;
            }
            loop {
                let tp = expand_coef_prob(&p[band][nnz]);
                if !bd.get_prob(tp[1]) {
                    band_left -= 1;
                    if band_left == 0 {
                        band += 1;
                        if band < 6 {
                            band_left = band_counts[band] as usize;
                        }
                    }
                    let rc = scan[i] as usize;
                    cache[rc] = 0;
                    let c0 = cache[nb[i][0] as usize];
                    let c1 = cache[nb[i][1] as usize];
                    nnz = (((1 + u32::from(c0) + u32::from(c1)) >> 1) as usize).min(5);
                    i += 1;
                    if i >= n {
                        break 'outer;
                    }
                    continue;
                }
                break;
            }
            let tp = expand_coef_prob(&p[band][nnz]);
            let val = if !bd.get_prob(tp[2]) {
                1
            } else if !bd.get_prob(tp[3]) {
                if !bd.get_prob(tp[4]) {
                    2
                } else {
                    3 + i32::from(bd.get_prob(tp[5]))
                }
            } else if !bd.get_prob(tp[6]) {
                if !bd.get_prob(tp[7]) {
                    5 + i32::from(bd.get_prob(159))
                } else {
                    7 + (i32::from(bd.get_prob(165)) << 1) + i32::from(bd.get_prob(145))
                }
            } else if !bd.get_prob(tp[8]) {
                if !bd.get_prob(tp[9]) {
                    11 + (i32::from(bd.get_prob(173)) << 2)
                        + (i32::from(bd.get_prob(148)) << 1)
                        + i32::from(bd.get_prob(140))
                } else {
                    19 + (i32::from(bd.get_prob(176)) << 3)
                        + (i32::from(bd.get_prob(155)) << 2)
                        + (i32::from(bd.get_prob(140)) << 1)
                        + i32::from(bd.get_prob(135))
                }
            } else if !bd.get_prob(tp[10]) {
                35 + (i32::from(bd.get_prob(180)) << 4)
                    + (i32::from(bd.get_prob(157)) << 3)
                    + (i32::from(bd.get_prob(141)) << 2)
                    + (i32::from(bd.get_prob(134)) << 1)
                    + i32::from(bd.get_prob(130))
            } else {
                let probs = [
                    254u8, 254, 254, 252, 249, 243, 230, 196, 177, 153, 140, 133, 130, 129,
                ];
                let mut v = 67i32;
                for (k, &prob) in probs.iter().enumerate() {
                    v += i32::from(bd.get_prob(prob)) << (13 - k);
                }
                v
            };
            band_left -= 1;
            if band_left == 0 {
                band += 1;
                if band < 6 {
                    band_left = band_counts[band] as usize;
                }
            }
            let rc = scan[i] as usize;
            let sign = bd.get();
            out[rc] = if sign { -val } else { val };
            cache[rc] = cache_class(val);
            let c0 = cache[nb[i][0] as usize];
            let c1 = cache[nb[i][1] as usize];
            nnz = (((1 + u32::from(c0) + u32::from(c1)) >> 1) as usize).min(5);
            i += 1;
        }
        out
    }
}
