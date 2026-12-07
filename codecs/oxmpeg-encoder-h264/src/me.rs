//! Luma motion estimation for P macroblocks.
//!
//! Integer-pel full search around the motion-vector predictor, scored by
//! sum of absolute differences against the reconstructed reference picture,
//! followed by quarter-pel refinement at the best integer position. The
//! prediction itself comes from the decoder's motion-compensation kernels,
//! so the encoder scores exactly the samples a decoder will reconstruct.

use oxmpeg_codec_h264::mc::{McScratch, mc_luma};

use crate::picture::PaddedPlanes;

/// Integer-pel search radius around the predictor.
const SEARCH_RANGE: i32 = 8;

/// Sum of absolute differences between a 16x16 source block and a 16x16
/// prediction buffer.
fn sad_16x16(src: &[u8], stride: usize, x: usize, y: usize, pred: &[u8]) -> u32 {
    let mut sum = 0u32;
    for j in 0..16 {
        for i in 0..16 {
            sum += u32::from(src[(y + j) * stride + x + i].abs_diff(pred[j * 16 + i]));
        }
    }
    sum
}

/// Motion estimator with reusable scratch buffers.
pub struct MotionEstimator {
    scratch: McScratch,
    pred: [u8; 256],
}

impl Default for MotionEstimator {
    fn default() -> Self {
        Self::new()
    }
}

impl MotionEstimator {
    pub fn new() -> Self {
        Self {
            scratch: McScratch::new(),
            pred: [0u8; 256],
        }
    }

    /// Searches for the luma motion vector (quarter-pel units) of the 16x16
    /// macroblock at `(mb_x, mb_y)` that minimizes SAD against `reference`.
    ///
    /// `predictor` centres the integer search and `pic_width`/`pic_height`
    /// are the padded picture dimensions the decoder clamps MC to.
    // A search needs both pictures, the block position, the predictor and the
    // picture geometry; they are all distinct scalars, not a record.
    #[allow(clippy::too_many_arguments)]
    pub fn search(
        &mut self,
        source: &PaddedPlanes,
        reference: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        predictor: [i16; 2],
        luma_stride: usize,
        pic_width: u32,
        pic_height: u32,
    ) -> [i16; 2] {
        let base_x = (mb_x * 16) as i32;
        let base_y = (mb_y * 16) as i32;
        // Integer position nearest the (quarter-pel) predictor.
        let centre_x = (base_x * 4 + i32::from(predictor[0])).div_euclid(4);
        let centre_y = (base_y * 4 + i32::from(predictor[1])).div_euclid(4);

        let mut best_sad = u32::MAX;
        let mut best_x = centre_x;
        let mut best_y = centre_y;
        for py in centre_y - SEARCH_RANGE..=centre_y + SEARCH_RANGE {
            for px in centre_x - SEARCH_RANGE..=centre_x + SEARCH_RANGE {
                mc_luma(
                    &mut self.pred,
                    16,
                    &reference.luma,
                    luma_stride,
                    px,
                    py,
                    0,
                    0,
                    16,
                    16,
                    pic_width,
                    pic_height,
                    &mut self.scratch,
                );
                let sad = sad_16x16(
                    &source.luma,
                    luma_stride,
                    base_x as usize,
                    base_y as usize,
                    &self.pred,
                );
                if sad < best_sad {
                    best_sad = sad;
                    best_x = px;
                    best_y = py;
                }
            }
        }

        // Quarter-pel refinement at the best integer position. The integer
        // position stays fixed and only the fractional offset varies, which is
        // exactly how the decoder splits a MV into position and fraction.
        let mut best_dx = 0u8;
        let mut best_dy = 0u8;
        for dy in 0..4u8 {
            for dx in 0..4u8 {
                if dx == 0 && dy == 0 {
                    continue;
                }
                mc_luma(
                    &mut self.pred,
                    16,
                    &reference.luma,
                    luma_stride,
                    best_x,
                    best_y,
                    dx,
                    dy,
                    16,
                    16,
                    pic_width,
                    pic_height,
                    &mut self.scratch,
                );
                let sad = sad_16x16(
                    &source.luma,
                    luma_stride,
                    base_x as usize,
                    base_y as usize,
                    &self.pred,
                );
                if sad < best_sad {
                    best_sad = sad;
                    best_dx = dx;
                    best_dy = dy;
                }
            }
        }

        [
            (best_x * 4 + i32::from(best_dx) - base_x * 4) as i16,
            (best_y * 4 + i32::from(best_dy) - base_y * 4) as i16,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plane(width: usize, height: usize, f: impl Fn(usize, usize) -> u8) -> PaddedPlanes {
        PaddedPlanes {
            luma: (0..width * height)
                .map(|i| f(i % width, i / width))
                .collect(),
            cb: vec![128; (width / 2) * (height / 2)],
            cr: vec![128; (width / 2) * (height / 2)],
        }
    }

    #[test]
    fn finds_a_pure_translation() {
        // The source is exactly the reference shifted by (-3, +2) pixels, so
        // the best MV is (-12, +8) quarter-pel. The texture is aperiodic so
        // the minimum is unique.
        let width = 64;
        let height = 48;
        let f = |x: i32, y: i32| ((x * 37 + y * 101 + (x * y).rem_euclid(17) * 7) % 251) as u8;
        let reference = plane(width, height, |x, y| f(x as i32, y as i32));
        let source = plane(width, height, |x, y| f(x as i32 - 3, y as i32 + 2));
        let mut me = MotionEstimator::new();
        // Search the second macroblock so the whole window stays inside the
        // picture and edge clamping cannot bias the SAD.
        let mv = me.search(
            &source,
            &reference,
            1,
            1,
            [0, 0],
            width,
            width as u32,
            height as u32,
        );
        assert_eq!(mv, [-12, 8]);
    }
}
