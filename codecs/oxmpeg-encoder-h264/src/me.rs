//! Luma motion estimation for P macroblocks.
//!
//! Integer-pel full search around each candidate predictor, scored by sum of
//! absolute transformed differences (SATD: the 4x4 Hadamard of every 4x4
//! sub-block, summed as absolute values) against the reconstructed reference
//! picture, followed by quarter-pel refinement at the best integer position.
//! The prediction itself comes from the decoder's motion-compensation
//! kernels, so the encoder scores exactly the samples a decoder will
//! reconstruct. SATD approximates the rate a residual costs after transform
//! and quantization far better than SAD, which is why the H.264 reference
//! software (JM) and x264 use it for motion search.
//!
//! Blocks are 16x16 (P_L0_16x16) or 8x8 (one partition of P_8x8). The first
//! predictor is the median MV predictor and gets the full search range;
//! secondary candidates (merged neighbour MVs, the 16x16 decision) are only
//! refined locally.

use oxmpeg_codec_h264::mc::{McScratch, mc_luma};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::picture::PaddedPlanes;

/// Identity of one motion search: everything MotionEstimator::search_block
/// reads that can change its result. The reference field is the address of
/// the reference picture's planes, which stay put while it is in the DPB.
#[derive(PartialEq, Eq, Hash, Clone, Copy)]
struct MeKey {
    reference: usize,
    x: u32,
    y: u32,
    w: u8,
    h: u8,
    pred_count: u8,
    preds: [[i16; 2]; 3],
}

/// Memoized motion-search results, shared by every coding pass of one
/// picture: the fallback and refinement passes re-search blocks the main
/// pass already searched, and so does the reference-list reorder pass.
#[derive(Default)]
pub struct MeCache {
    entries: HashMap<MeKey, [i16; 2]>,
}

impl MeCache {
    /// Drops every entry; called when a picture starts, since entries are
    /// only valid while the DPB and the source picture are unchanged.
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

/// Shared handle to one picture's motion-search cache. The encoder is Send,
/// so the cache is an Arc<Mutex>; the lock is uncontended because one thread
/// codes a picture.
pub type MeCacheRef = Arc<Mutex<MeCache>>;

/// Creates an empty picture motion-search cache.
pub fn new_me_cache() -> MeCacheRef {
    Arc::new(Mutex::new(MeCache::default()))
}

/// Integer-pel search radius around the primary predictor.
const SEARCH_RANGE: i32 = 8;

/// Integer-pel search radius around secondary (merge) candidates.
const MERGE_RADIUS: i32 = 2;

/// 1D 4-point Hadamard butterfly, the same `H4` the luma-DC transform uses.
fn hadamard1d_4(a: [i32; 4]) -> [i32; 4] {
    [
        a[0] + a[1] + a[2] + a[3],
        a[0] + a[1] - a[2] - a[3],
        a[0] - a[1] - a[2] + a[3],
        a[0] - a[1] + a[2] - a[3],
    ]
}

/// Sum of absolute transformed differences between a `w`x`h` source block
/// and a tightly packed prediction: for every 4x4 sub-block, the sum of the
/// absolute values of its 4x4 Hadamard coefficients. `w` and `h` are
/// multiples of 4.
fn satd_block(
    src: &[u8],
    stride: usize,
    x: usize,
    y: usize,
    pred: &[u8],
    w: usize,
    h: usize,
) -> u32 {
    let mut sum = 0u32;
    for by in (0..h).step_by(4) {
        for bx in (0..w).step_by(4) {
            let mut block = [[0i32; 4]; 4];
            for j in 0..4 {
                for i in 0..4 {
                    block[j][i] = i32::from(src[(y + by + j) * stride + x + bx + i])
                        - i32::from(pred[(by + j) * w + bx + i]);
                }
            }
            for row in &mut block {
                *row = hadamard1d_4(*row);
            }
            for i in 0..4 {
                let c = hadamard1d_4([block[0][i], block[1][i], block[2][i], block[3][i]]);
                for (j, &v) in c.iter().enumerate() {
                    block[j][i] = v;
                }
            }
            for row in &block {
                for &v in row {
                    sum += v.unsigned_abs();
                }
            }
        }
    }
    sum
}

/// Motion estimator with reusable scratch buffers.
pub struct MotionEstimator {
    scratch: McScratch,
    pred: [u8; 256],
    cache: MeCacheRef,
}

impl Default for MotionEstimator {
    fn default() -> Self {
        Self::new()
    }
}

impl MotionEstimator {
    pub fn new() -> Self {
        Self::with_cache(new_me_cache())
    }

    /// Motion estimator whose searches are memoized in the cache, shared
    /// with the other coding passes of the same picture.
    pub fn with_cache(cache: MeCacheRef) -> Self {
        Self {
            scratch: McScratch::new(),
            pred: [0u8; 256],
            cache,
        }
    }

    /// Searches for the luma motion vector (quarter-pel units) of the 16x16
    /// macroblock at `(mb_x, mb_y)` that minimizes SATD against `reference`.
    ///
    /// `predictor` centres the integer search and `pic_width`/`pic_height`
    /// are the padded picture dimensions the decoder clamps MC to.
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
        self.search_block(
            source,
            reference,
            mb_x * 16,
            mb_y * 16,
            16,
            16,
            &[predictor],
            luma_stride,
            pic_width,
            pic_height,
        )
    }

    /// Searches for the luma motion vector (quarter-pel units) of the
    /// `w`x`h` block whose top-left luma sample is at `(x, y)`, minimizing
    /// SATD against `reference`.
    ///
    /// Every predictor is tried as an integer-pel search centre: the first
    /// one with the full range, the rest with a small merge radius. The best
    /// integer position is then refined to quarter-pel.
    #[allow(clippy::too_many_arguments)]
    pub fn search_block(
        &mut self,
        source: &PaddedPlanes,
        reference: &PaddedPlanes,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        predictors: &[[i16; 2]],
        luma_stride: usize,
        pic_width: u32,
        pic_height: u32,
    ) -> [i16; 2] {
        debug_assert!(w > 0 && h > 0 && w <= 16 && h <= 16);
        debug_assert!(!predictors.is_empty() && predictors.len() <= 3);
        let key = MeKey {
            reference: reference as *const PaddedPlanes as usize,
            x: x as u32,
            y: y as u32,
            w: w as u8,
            h: h as u8,
            pred_count: predictors.len() as u8,
            preds: [
                predictors[0],
                *predictors.get(1).unwrap_or(&[0, 0]),
                *predictors.get(2).unwrap_or(&[0, 0]),
            ],
        };
        if let Ok(cache) = self.cache.lock()
            && let Some(&mv) = cache.entries.get(&key)
        {
            return mv;
        }
        let base_x = x as i32;
        let base_y = y as i32;
        let mut best_satd = u32::MAX;
        let mut best_x = base_x;
        let mut best_y = base_y;
        for (i, predictor) in predictors.iter().enumerate() {
            // Integer position nearest the (quarter-pel) predictor.
            let centre_x = (base_x * 4 + i32::from(predictor[0])).div_euclid(4);
            let centre_y = (base_y * 4 + i32::from(predictor[1])).div_euclid(4);
            let range = if i == 0 { SEARCH_RANGE } else { MERGE_RADIUS };
            for py in centre_y - range..=centre_y + range {
                for px in centre_x - range..=centre_x + range {
                    mc_luma(
                        &mut self.pred,
                        w,
                        &reference.luma,
                        luma_stride,
                        px,
                        py,
                        0,
                        0,
                        w,
                        h,
                        pic_width,
                        pic_height,
                        &mut self.scratch,
                    );
                    let satd = satd_block(&source.luma, luma_stride, x, y, &self.pred, w, h);
                    if satd < best_satd {
                        best_satd = satd;
                        best_x = px;
                        best_y = py;
                    }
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
                    w,
                    &reference.luma,
                    luma_stride,
                    best_x,
                    best_y,
                    dx,
                    dy,
                    w,
                    h,
                    pic_width,
                    pic_height,
                    &mut self.scratch,
                );
                let satd = satd_block(&source.luma, luma_stride, x, y, &self.pred, w, h);
                if satd < best_satd {
                    best_satd = satd;
                    best_dx = dx;
                    best_dy = dy;
                }
            }
        }

        let mv = [
            (best_x * 4 + i32::from(best_dx) - base_x * 4) as i16,
            (best_y * 4 + i32::from(best_dy) - base_y * 4) as i16,
        ];
        if let Ok(mut cache) = self.cache.lock() {
            cache.entries.insert(key, mv);
        }
        mv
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
        // picture and edge clamping cannot bias the SATD.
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

    #[test]
    fn repeated_search_is_served_from_the_cache() {
        let width = 64;
        let height = 48;
        let f = |x: i32, y: i32| ((x * 37 + y * 101 + (x * y).rem_euclid(17) * 7) % 251) as u8;
        let reference = plane(width, height, |x, y| f(x as i32, y as i32));
        let source = plane(width, height, |x, y| f(x as i32 - 3, y as i32 + 2));
        let cache = new_me_cache();
        let mut me = MotionEstimator::with_cache(cache.clone());
        let first = me.search(
            &source,
            &reference,
            1,
            1,
            [0, 0],
            width,
            width as u32,
            height as u32,
        );
        let entries = cache.lock().unwrap().entries.len();
        let second = me.search(
            &source,
            &reference,
            1,
            1,
            [0, 0],
            width,
            width as u32,
            height as u32,
        );
        assert_eq!(first, second);
        assert_eq!(cache.lock().unwrap().entries.len(), entries);
    }

    #[test]
    fn finds_a_pure_translation_of_an_8x8_block() {
        let width = 64;
        let height = 48;
        let f = |x: i32, y: i32| ((x * 37 + y * 101 + (x * y).rem_euclid(17) * 7) % 251) as u8;
        let reference = plane(width, height, |x, y| f(x as i32, y as i32));
        let source = plane(width, height, |x, y| f(x as i32 - 3, y as i32 + 2));
        let mut me = MotionEstimator::new();
        // Second 8x8 block of the second macroblock.
        let mv = me.search_block(
            &source,
            &reference,
            16 + 8,
            16,
            8,
            8,
            &[[0, 0]],
            width,
            width as u32,
            height as u32,
        );
        assert_eq!(mv, [-12, 8]);
    }
}
