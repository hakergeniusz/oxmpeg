// VP8 motion estimation for inter frames.
//
// The distortion is the SAD between the 16x16 source block and the exact
// motion-compensated prediction (`mc_block` from the decoder crate), so the
// vector that wins here is the one the decoder will reproduce. Search is a
// coarse full-pel sweep followed by a full-pel refinement and the eight
// half-pel neighbours; quarter-pel vectors are never produced.
//
// LGPL-2.1-or-later, same as FFmpeg.

use oxmpeg_codec_vp8::mc::mc_block;
use oxmpeg_codec_vp8::recon::FrameBuffer;
use oxmpeg_codec_vp8::types::Mv;

/// Quarter-pixel units per full pixel (VP8 luma MVs are 1/4 pel).
const PEL: i32 = 4;
/// Full-pel search radius, in pixels.
const RANGE: i32 = 16;
/// Coarse pass step, in pixels.
const COARSE: i32 = 4;
/// Refinement radius around the coarse winner, in pixels.
const REFINE: i32 = 3;

/// Sum of absolute differences between `source` and the 16x16 prediction for
/// `mv`.
fn sad(source: &[u8; 256], reference: &FrameBuffer, mb_x: usize, mb_y: usize, mv: Mv) -> u32 {
    let pw = (reference.width + 15) & !15;
    let ph = (reference.height + 15) & !15;
    let mut dst = [0u8; 256];
    mc_block(
        &mut dst,
        0,
        16,
        &reference.y[reference.base_y()..],
        reference.stride_y,
        pw,
        ph,
        (mb_x * 16) as i32 + (mv.x as i32 >> 2),
        (mb_y * 16) as i32 + (mv.y as i32 >> 2),
        16,
        16,
        ((mv.x as i32 * 2) & 7) as usize,
        ((mv.y as i32 * 2) & 7) as usize,
        true,
    );
    dst.iter()
        .zip(source.iter())
        .map(|(&d, &s)| (d as i32 - s as i32).unsigned_abs())
        .sum()
}

/// Search the best luma MV for the macroblock at (`mb_x`, `mb_y`).
///
/// `predictors` are tried first (zero and the near-MV candidates); ties keep
/// the earliest candidate, which biases toward the cheap modes. Returns the
/// winning MV and its SAD so callers can compare references.
pub(crate) fn search(
    source: &[u8; 256],
    reference: &FrameBuffer,
    mb_x: usize,
    mb_y: usize,
    predictors: &[Mv],
) -> (Mv, u32) {
    let mut best = Mv::new(0, 0);
    let mut best_sad = sad(source, reference, mb_x, mb_y, best);
    let consider = |mv: Mv, best: &mut Mv, best_sad: &mut u32| {
        let value = sad(source, reference, mb_x, mb_y, mv);
        if value < *best_sad {
            *best_sad = value;
            *best = mv;
        }
    };
    for &p in predictors {
        consider(p, &mut best, &mut best_sad);
    }

    // Coarse full-pel sweep.
    let mut dy = -RANGE;
    while dy <= RANGE {
        let mut dx = -RANGE;
        while dx <= RANGE {
            consider(
                Mv::new((dx * PEL) as i16, (dy * PEL) as i16),
                &mut best,
                &mut best_sad,
            );
            dx += COARSE;
        }
        dy += COARSE;
    }

    // Full-pel refinement around the coarse winner.
    let center = best;
    for ddy in -REFINE..=REFINE {
        for ddx in -REFINE..=REFINE {
            consider(
                Mv::new(
                    (center.x as i32 + ddx * PEL) as i16,
                    (center.y as i32 + ddy * PEL) as i16,
                ),
                &mut best,
                &mut best_sad,
            );
        }
    }

    // Half-pel refinement: the eight neighbours at 1/2 pel.
    let center = best;
    for ddy in [-2, 0, 2] {
        for ddx in [-2, 0, 2] {
            if ddx == 0 && ddy == 0 {
                continue;
            }
            consider(
                Mv::new(center.x + ddx, center.y + ddy),
                &mut best,
                &mut best_sad,
            );
        }
    }
    (best, best_sad)
}
