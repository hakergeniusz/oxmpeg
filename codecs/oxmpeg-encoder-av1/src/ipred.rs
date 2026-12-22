// Intra prediction and edge preparation for the AV1 keyframe writer.
//
// This is the encoder-side mirror of dav1d's `dav1d_prepare_intra_edges`
// (`ipred_prepare_tmpl.c`) and the DC/V/H/SMOOTH/PAETH predictors
// (`ipred_tmpl.c`), which `oxmpeg-rav1d` ports. Edge pixels come from the
// already reconstructed picture, exactly like the decoder's, so the encoder's
// prediction matches the decoder's bit for bit.
//
// Only the non-directional modes the writer selects are implemented:
// DC_PRED, V_PRED, H_PRED, SMOOTH_PRED, SMOOTH_V_PRED, SMOOTH_H_PRED and
// PAETH_PRED. V and H carry an angle-delta syntax element in the bitstream;
// the writer always codes a delta of zero, for which the specification
// reduces the directional predictor to a plain vertical or horizontal copy.
//
// LGPL-2.1-or-later, same as FFmpeg.

use crate::cdf::{DC_PRED, H_PRED, PAETH_PRED, SMOOTH_H_PRED, SMOOTH_PRED, SMOOTH_V_PRED, V_PRED};

/// Modes the writer may select, in the order tried by the RD search.
pub(crate) const CANDIDATE_MODES: [usize; 7] = [
    DC_PRED,
    V_PRED,
    H_PRED,
    SMOOTH_PRED,
    SMOOTH_V_PRED,
    SMOOTH_H_PRED,
    PAETH_PRED,
];

/// dav1d's `dav1d_sm_weights`: the weights for a size `n` block start at
/// index `n` and run for `n` entries.
const SM_WEIGHTS: [u8; 128] = [
    0, 0, 255, 128, 255, 149, 85, 64, 255, 197, 146, 105, 73, 50, 37, 32, 255, 225, 196, 170, 145,
    123, 102, 84, 68, 54, 43, 33, 26, 20, 17, 16, 255, 240, 225, 210, 196, 182, 169, 157, 145, 133,
    122, 111, 101, 92, 83, 74, 66, 59, 52, 45, 39, 34, 29, 25, 21, 17, 14, 12, 10, 9, 8, 8, 255,
    248, 240, 233, 225, 218, 210, 203, 196, 189, 182, 176, 169, 163, 156, 150, 144, 138, 133, 127,
    121, 116, 111, 106, 101, 96, 91, 86, 82, 77, 73, 69, 65, 61, 57, 54, 50, 47, 44, 41, 38, 35,
    32, 29, 27, 25, 22, 20, 18, 16, 15, 13, 12, 10, 9, 8, 7, 6, 6, 5, 5, 4, 4, 4,
];

/// Prepared prediction edges for one block, laid out like dav1d's `topleft`:
/// `above` is the row to the top right of the block, `left` the column below
/// it, and `topleft` the corner pixel.
pub(crate) struct Edges {
    pub above: [u8; 64],
    pub left: [u8; 64],
    pub topleft: u8,
    pub have_top: bool,
    pub have_left: bool,
}

/// Midpoint of the 8-bit range, the base value for missing edges.
const BASE: u8 = 128;

/// Prepare the prediction edges for a `w` x `h` block at `(x, y)` in a
/// reconstructed plane of size `pw` x `ph`.
///
/// Mirrors dav1d's edge preparation: available neighbours are copied (and
/// extended with their last pixel where the frame ends), missing edges are
/// filled with `base - 1` (top) or `base + 1` (left), or with the opposite
/// edge's first pixel when only one side is available.
pub(crate) fn prepare_edges(
    rec: &[u8],
    pw: usize,
    ph: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
) -> Edges {
    debug_assert!(w <= 64 && h <= 64);
    let have_left = x > 0;
    let have_top = y > 0;
    let mut edges = Edges {
        above: [0; 64],
        left: [0; 64],
        topleft: BASE,
        have_top,
        have_left,
    };

    // Top row: `min(w, pw - x)` real pixels, then extend with the last one.
    let px_have = w.min(pw.saturating_sub(x));
    if have_top {
        for i in 0..px_have {
            edges.above[i] = rec[(y - 1) * pw + x + i];
        }
        for i in px_have..w {
            edges.above[i] = if px_have > 0 {
                edges.above[px_have - 1]
            } else {
                BASE - 1
            };
        }
    } else {
        let fill = if have_left {
            rec[y * pw + x - 1]
        } else {
            BASE - 1
        };
        edges.above[..w].fill(fill);
    }

    // Left column: same extension rule.
    let px_have = h.min(ph.saturating_sub(y));
    if have_left {
        for i in 0..px_have {
            edges.left[i] = rec[(y + i) * pw + x - 1];
        }
        for i in px_have..h {
            edges.left[i] = if px_have > 0 {
                edges.left[px_have - 1]
            } else {
                BASE + 1
            };
        }
    } else {
        let fill = if have_top { edges.above[0] } else { BASE + 1 };
        edges.left[..h].fill(fill);
    }

    edges.topleft = if have_left {
        if have_top {
            rec[(y - 1) * pw + x - 1]
        } else {
            rec[y * pw + x - 1]
        }
    } else if have_top {
        edges.above[0]
    } else {
        BASE
    };

    edges
}

/// Count trailing zeros of a power of two.
fn ctz(v: usize) -> u32 {
    v.trailing_zeros()
}

/// Mean of the top edge, dav1d's `dc_gen_top`.
fn dc_gen_top(above: &[u8], width: usize) -> u8 {
    let mut dc = width >> 1;
    for &p in &above[..width] {
        dc += p as usize;
    }
    (dc >> ctz(width)) as u8
}

/// Mean of the left edge, dav1d's `dc_gen_left`.
fn dc_gen_left(left: &[u8], height: usize) -> u8 {
    let mut dc = height >> 1;
    for &p in &left[..height] {
        dc += p as usize;
    }
    (dc >> ctz(height)) as u8
}

/// Mean of both edges, dav1d's `dc_gen` (including its aspect-ratio
/// correction for non-square blocks).
fn dc_gen(above: &[u8], left: &[u8], width: usize, height: usize) -> u8 {
    let mut dc = (width + height) >> 1;
    for &p in &above[..width] {
        dc += p as usize;
    }
    for &p in &left[..height] {
        dc += p as usize;
    }
    dc >>= ctz(width + height);
    if width != height {
        const MULTIPLIER_1X2: usize = 0x5556;
        const MULTIPLIER_1X4: usize = 0x3334;
        dc *= if width > height * 2 || height > width * 2 {
            MULTIPLIER_1X4
        } else {
            MULTIPLIER_1X2
        };
        dc >>= 16;
    }
    dc as u8
}

/// Predict a `w` x `h` block into `dst` (row-major, stride `w`).
///
/// `mode` is a luma intra mode index; only the modes in [`CANDIDATE_MODES`]
/// are supported, plus the implicit TOP_DC/LEFT_DC/DC_128 and VERT/HOR
/// fall backs the specification applies when an edge is missing.
pub(crate) fn predict(mode: usize, w: usize, h: usize, e: &Edges, dst: &mut [u8]) {
    debug_assert_eq!(dst.len(), w * h);
    match mode {
        DC_PRED => {
            let dc = match (e.have_left, e.have_top) {
                (true, true) => dc_gen(&e.above, &e.left, w, h),
                (true, false) => dc_gen_left(&e.left, h),
                (false, true) => dc_gen_top(&e.above, w),
                (false, false) => BASE,
            };
            dst.fill(dc);
        }
        V_PRED => {
            // When the top edge is missing the vertical predictor degenerates
            // to the left column (have_left) or base - 1; `prepare_edges`
            // already filled `above` that way.
            for y in 0..h {
                dst[y * w..(y + 1) * w].copy_from_slice(&e.above[..w]);
            }
        }
        H_PRED => {
            for y in 0..h {
                dst[y * w..(y + 1) * w].fill(e.left[y]);
            }
        }
        SMOOTH_PRED => {
            let weights_hor = &SM_WEIGHTS[w..2 * w];
            let weights_ver = &SM_WEIGHTS[h..2 * h];
            let right = e.above[w - 1];
            let bottom = e.left[h - 1];
            for y in 0..h {
                for x in 0..w {
                    let pred = weights_ver[y] as u32 * e.above[x] as u32
                        + (256 - weights_ver[y] as u32) * bottom as u32
                        + weights_hor[x] as u32 * e.left[y] as u32
                        + (256 - weights_hor[x] as u32) * right as u32;
                    dst[y * w + x] = ((pred + 256) >> 9) as u8;
                }
            }
        }
        SMOOTH_V_PRED => {
            let weights_ver = &SM_WEIGHTS[h..2 * h];
            let bottom = e.left[h - 1];
            for y in 0..h {
                for x in 0..w {
                    let pred = weights_ver[y] as u32 * e.above[x] as u32
                        + (256 - weights_ver[y] as u32) * bottom as u32;
                    dst[y * w + x] = ((pred + 128) >> 8) as u8;
                }
            }
        }
        SMOOTH_H_PRED => {
            let weights_hor = &SM_WEIGHTS[w..2 * w];
            let right = e.above[w - 1];
            for y in 0..h {
                for x in 0..w {
                    let pred = weights_hor[x] as u32 * e.left[y] as u32
                        + (256 - weights_hor[x] as u32) * right as u32;
                    dst[y * w + x] = ((pred + 128) >> 8) as u8;
                }
            }
        }
        PAETH_PRED => {
            if e.have_top && e.have_left {
                let topleft = e.topleft as i32;
                for y in 0..h {
                    let left = e.left[y] as i32;
                    for x in 0..w {
                        let top = e.above[x] as i32;
                        let base = left + top - topleft;
                        let ldiff = (left - base).abs();
                        let tdiff = (top - base).abs();
                        let tldiff = (topleft - base).abs();
                        dst[y * w + x] = if ldiff <= tdiff && ldiff <= tldiff {
                            left as u8
                        } else if tdiff <= tldiff {
                            top as u8
                        } else {
                            topleft as u8
                        };
                    }
                }
            } else if e.have_top {
                // PAETH degenerates to VERT.
                predict(V_PRED, w, h, e, dst);
            } else if e.have_left {
                // PAETH degenerates to HOR.
                predict(H_PRED, w, h, e, dst);
            } else {
                dst.fill(BASE);
            }
        }
        other => unreachable!("unsupported intra mode {other}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn edges(above: &[u8], left: &[u8], topleft: u8) -> Edges {
        let mut e = Edges {
            above: [0; 64],
            left: [0; 64],
            topleft,
            have_top: true,
            have_left: true,
        };
        e.above[..above.len()].copy_from_slice(above);
        e.left[..left.len()].copy_from_slice(left);
        e
    }

    #[test]
    fn vertical_copies_the_top_row() {
        let above: Vec<u8> = (0..16).map(|i| (i * 7) as u8).collect();
        let e = edges(&above, &[3; 16], 1);
        let mut dst = [0u8; 256];
        predict(V_PRED, 16, 16, &e, &mut dst);
        for y in 0..16 {
            assert_eq!(&dst[y * 16..(y + 1) * 16], &above[..]);
        }
    }

    #[test]
    fn horizontal_repeats_the_left_column() {
        let left: Vec<u8> = (0..8).map(|i| (i * 11) as u8).collect();
        let e = edges(&[5; 8], &left, 1);
        let mut dst = [0u8; 64];
        predict(H_PRED, 8, 8, &e, &mut dst);
        for y in 0..8 {
            assert!(dst[y * 8..(y + 1) * 8].iter().all(|&p| p == left[y]));
        }
    }

    #[test]
    fn dc_averages_both_edges() {
        let e = edges(&[100; 16], &[200; 16], 0);
        let mut dst = [0u8; 256];
        predict(DC_PRED, 16, 16, &e, &mut dst);
        assert!(dst.iter().all(|&p| p == 150));
    }

    #[test]
    fn dc_uses_one_edge_when_the_other_is_missing() {
        let mut e = edges(&[100; 16], &[200; 16], 0);
        e.have_left = false;
        let mut dst = [0u8; 256];
        predict(DC_PRED, 16, 16, &e, &mut dst);
        assert!(dst.iter().all(|&p| p == 100));
    }

    #[test]
    fn paeth_picks_nearest_neighbour() {
        // A flat edge pair makes every candidate equal: ldiff = tdiff = 0.
        let e = edges(&[77; 16], &[77; 16], 77);
        let mut dst = [0u8; 256];
        predict(PAETH_PRED, 16, 16, &e, &mut dst);
        assert!(dst.iter().all(|&p| p == 77));
    }

    #[test]
    fn smooth_matches_hand_computed_weighting() {
        // Top edge 0, left edge 255, so right = 0 and bottom = 255. At (0,0)
        // the 8x8 weights are 255 in both directions:
        // (255*0 + 1*255 + 255*255 + 1*0 + 256) >> 9 = 128.
        let e = edges(&[0; 8], &[255; 8], 128);
        let mut dst = [0u8; 64];
        predict(SMOOTH_PRED, 8, 8, &e, &mut dst);
        assert_eq!(dst[0], 128);
        // At (7,7) both weights are 32:
        // (32*0 + 224*255 + 32*255 + 224*0 + 256) >> 9 = 128.
        assert_eq!(dst[63], 128);
        // Off the diagonal the weighting is asymmetric and not 128.
        assert_ne!(dst[1], dst[8]);
    }

    #[test]
    fn smooth_v_interpolates_top_and_bottom() {
        // Top edge 0, left edge 255: at y = 0 the weight is 255, so the pixel
        // is almost the top sample: (255*0 + 1*255 + 128) >> 8 = 1. At y = 7
        // it is 32, so mostly the bottom sample.
        let e = edges(&[0; 8], &[255; 8], 128);
        let mut dst = [0u8; 64];
        predict(SMOOTH_V_PRED, 8, 8, &e, &mut dst);
        assert_eq!(dst[0], 1);
        assert!(dst[7 * 8] > 200, "bottom row leans to the left edge");
        // Constant along x.
        for y in 0..8 {
            assert!(dst[y * 8..(y + 1) * 8].iter().all(|&p| p == dst[y * 8]));
        }
    }

    #[test]
    fn smooth_h_interpolates_left_and_right() {
        let e = edges(&[255; 8], &[0; 8], 128);
        let mut dst = [0u8; 64];
        predict(SMOOTH_H_PRED, 8, 8, &e, &mut dst);
        // Same one-ulp rounding as SMOOTH_V at x = 0: weight 255 on the left
        // sample (0), so (255*0 + 1*255 + 128) >> 8 = 1.
        assert_eq!(dst[0], 1);
        assert!(dst[7] > 200, "right column leans to the top edge");
        // Constant along y.
        for x in 0..8 {
            assert!(dst.iter().skip(x).step_by(8).all(|&p| p == dst[x]));
        }
    }

    #[test]
    fn missing_edges_fill_like_dav1d() {
        let rec = vec![9u8; 64 * 64];
        // Block at the frame origin: no top, no left.
        let e = prepare_edges(&rec, 64, 64, 0, 0, 16, 16);
        assert!(e.above[..16].iter().all(|&p| p == 127));
        assert!(e.left[..16].iter().all(|&p| p == 129));
        assert_eq!(e.topleft, 128);
        // Interior block: real neighbours.
        let e = prepare_edges(&rec, 64, 64, 16, 16, 16, 16);
        assert!(e.above[..16].iter().all(|&p| p == 9));
        assert!(e.left[..16].iter().all(|&p| p == 9));
        assert_eq!(e.topleft, 9);
        // Top edge only: the left column copies the first top pixel.
        let e = prepare_edges(&rec, 64, 64, 16, 0, 16, 16);
        assert!(e.left[..16].iter().all(|&p| p == 9));
    }
}
