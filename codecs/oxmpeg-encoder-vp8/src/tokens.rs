// VP8 coefficient token writer.
//
// The exact inverse of `decode_block_coeffs_internal` in
// `oxmpeg_codec_vp8::coeff` (translated from FFmpeg's vp8.c): the same
// EOB / zero-run / token tree decisions, written instead of read.
// LGPL-2.1-or-later, same as FFmpeg.

use oxmpeg_codec_vp8::data::DCT_CAT_PROB;

use crate::bool_encoder::BoolEncoder;

/// DCT category probabilities for cat3..cat6 (index cat = 0..3), matching
/// `ff_vp8_dct_cat_prob[cat3..cat6]` (the decoder's `CAT_PROB3`).
const CAT_PROB3: [&[u8]; 4] = [
    DCT_CAT_PROB[2],
    DCT_CAT_PROB[3],
    DCT_CAT_PROB[4],
    DCT_CAT_PROB[5],
];

/// Number of extra magnitude bits per cat3..cat6 category.
const CAT_EXTRA_BITS: [u32; 4] = [3, 4, 5, 11];

/// Encode one block's coefficients.
///
/// `qscan[i]` is the quantised coefficient at zig-zag position `i` (zero when
/// absent); positions before `start` are ignored (the luma AC blocks start at
/// 1 because the DC lives in the Y2 block). `ctx` is the neighbour
/// non-zero context (0..=2). Returns the decoder's `nnz` value: the index
/// after the last coded coefficient, or 0 for an immediate EOB.
pub(crate) fn write_block(
    c: &mut BoolEncoder,
    probs: &[[[u8; 11]; 3]; 16],
    qscan: &[i32; 16],
    start: usize,
    ctx: usize,
) -> usize {
    debug_assert!(start <= 15);
    debug_assert!(ctx <= 2);
    let mut i = start;
    let mut p = &probs[i][ctx];

    if qscan[i..].iter().all(|&v| v == 0) {
        c.put(false, p[0]);
        return 0;
    }
    c.put(true, p[0]);

    let mut first = true;
    loop {
        if !first {
            if qscan[i..].iter().all(|&v| v == 0) {
                c.put(false, p[0]);
                break;
            }
            c.put(true, p[0]);
        }
        first = false;

        // Zero run: one DCT_0 flag per skipped position; the context restarts
        // at 0 for the next position (mirrors the decoder).
        while qscan[i] == 0 {
            c.put(false, p[1]);
            i += 1;
            if i == 16 {
                return i;
            }
            p = &probs[i][0];
        }
        c.put(true, p[1]);

        let v = qscan[i].unsigned_abs();
        if v == 1 {
            c.put(false, p[2]);
        } else {
            c.put(true, p[2]);
            if v <= 4 {
                c.put(false, p[3]);
                if v == 2 {
                    c.put(false, p[4]);
                } else {
                    c.put(true, p[4]);
                    c.put(v == 4, p[5]);
                }
            } else {
                c.put(true, p[3]);
                if v <= 6 {
                    // cat1: 5..=6
                    c.put(false, p[6]);
                    c.put(false, p[7]);
                    c.put(v == 6, DCT_CAT_PROB[0][0]);
                } else if v <= 10 {
                    // cat2: 7..=10
                    c.put(false, p[6]);
                    c.put(true, p[7]);
                    let extra = v - 7;
                    c.put(extra >= 2, DCT_CAT_PROB[1][0]);
                    c.put(extra & 1 == 1, DCT_CAT_PROB[1][1]);
                } else {
                    // cat3..cat6
                    c.put(true, p[6]);
                    let (a, b, cat) = if v <= 18 {
                        (false, false, 0)
                    } else if v <= 34 {
                        (false, true, 1)
                    } else if v <= 66 {
                        (true, false, 2)
                    } else {
                        (true, true, 3)
                    };
                    c.put(a, p[8]);
                    c.put(b, p[9 + a as usize]);
                    let extra = v - (3 + (8 << cat));
                    let nbits = CAT_EXTRA_BITS[cat];
                    for k in 0..nbits {
                        let bit = (extra >> (nbits - 1 - k)) & 1 == 1;
                        c.put(bit, CAT_PROB3[cat][k as usize]);
                    }
                }
            }
        }
        c.put_bit(qscan[i] < 0);
        i += 1;
        if i == 16 {
            return i;
        }
        p = &probs[i][if v == 1 { 1 } else { 2 }];
    }
    i
}
