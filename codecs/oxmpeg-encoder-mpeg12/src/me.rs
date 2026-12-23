//! Motion estimation and half-pel motion compensation for the MPEG-2
//! encoder.
//!
//! The interpolation and rounding match the MPEG-2 decoder
//! (`mpegvideo_motion.c` / this workspace's `mc_plane`): rounded averages
//! for half-pel luma and chroma, and chroma vectors derived by halving the
//! luma vector per the chroma shifts.

use crate::picture::YuvPicture;

/// One plane of a picture together with its stride.
pub struct PlaneRef<'a> {
    pub data: &'a [u8],
    pub stride: usize,
}

impl YuvPicture {
    /// Luma plane accessor.
    pub fn y_plane(&self) -> PlaneRef<'_> {
        PlaneRef {
            data: &self.y,
            stride: self.stride,
        }
    }

    /// Chroma plane accessor (0 = U, 1 = V).
    pub fn c_plane(&self, which: usize) -> PlaneRef<'_> {
        PlaneRef {
            data: if which == 0 { &self.u } else { &self.v },
            stride: self.uv_stride,
        }
    }
}

/// Half-pel interpolated sample at picture coordinates `(x, y)` (which may
/// be negative, up to the padded border) with fractional offsets `(fx, fy)`
/// in `{0, 1}`.
#[inline]
pub fn interp(plane: &[u8], stride: usize, x: isize, y: isize, fx: usize, fy: usize) -> i32 {
    let xi = (x + crate::picture::BORDER as isize) as usize;
    let yi = (y + crate::picture::BORDER as isize) as usize;
    let idx = yi * stride + xi;
    let a = i32::from(plane[idx]);
    match (fx, fy) {
        (0, 0) => a,
        (1, 0) => (a + i32::from(plane[idx + 1]) + 1) >> 1,
        (0, 1) => (a + i32::from(plane[idx + stride]) + 1) >> 1,
        _ => {
            let b = i32::from(plane[idx + 1]);
            let c = i32::from(plane[idx + stride]);
            let d = i32::from(plane[idx + stride + 1]);
            (a + b + c + d + 2) >> 2
        }
    }
}

/// Motion-compensate one block: `dst` receives `w x h` samples from `src`
/// displaced by the half-pel vector `(mx, my)` and starting at `(x, y)`.
///
/// This is the encoder-side twin of the decoder's `mc_plane`.
// The ten parameters are the block geometry itself (source, stride, origin,
// vector, destination, stride, size); bundling them would not make the call
// sites clearer.
// The ten parameters are the block geometry itself (source, stride, origin,
// vector, destination, stride, size); bundling them would not make the call
// sites clearer. This is a FFmpeg-compatible API pattern.
#[allow(clippy::too_many_arguments)]
pub fn mc_block(
    src: &[u8],
    src_stride: usize,
    x: isize,
    y: isize,
    mx: i32,
    my: i32,
    dst: &mut [u8],
    dst_stride: usize,
    w: usize,
    h: usize,
) {
    let sx = x + (mx >> 1) as isize;
    let sy = y + (my >> 1) as isize;
    let fx = (mx & 1) as usize;
    let fy = (my & 1) as usize;
    for row in 0..h {
        for col in 0..w {
            dst[row * dst_stride + col] = interp(
                src,
                src_stride,
                sx + col as isize,
                sy + row as isize,
                fx,
                fy,
            ) as u8;
        }
    }
}

/// Sum of absolute differences between the 16x16 source block at
/// `(x0, y0)` and the reference displaced by the half-pel vector.
pub fn sad_16x16(
    src: &YuvPicture,
    refp: &YuvPicture,
    x0: usize,
    y0: usize,
    mx: i32,
    my: i32,
) -> u32 {
    let sx = x0 as isize + (mx >> 1) as isize;
    let sy = y0 as isize + (my >> 1) as isize;
    let fx = (mx & 1) as usize;
    let fy = (my & 1) as usize;
    let mut sad = 0u32;
    for row in 0..16 {
        for col in 0..16 {
            let a = i32::from(src.y[src.y_index((x0 + col) as isize, (y0 + row) as isize)]);
            let b = interp(
                &refp.y,
                refp.stride,
                sx + col as isize,
                sy + row as isize,
                fx,
                fy,
            );
            sad += (a - b).unsigned_abs();
        }
    }
    sad
}

/// Sum of squared differences between a source block and its own mean,
/// used as the intra coding cost estimate.
pub fn intra_ssd(src: &YuvPicture, x0: usize, y0: usize) -> u32 {
    let mut sum = 0i32;
    for row in 0..16 {
        for col in 0..16 {
            sum += i32::from(src.y[src.y_index((x0 + col) as isize, (y0 + row) as isize)]);
        }
    }
    let mean = (sum + 128) >> 8;
    let mut ssd = 0u32;
    for row in 0..16 {
        for col in 0..16 {
            let d = i32::from(src.y[src.y_index((x0 + col) as isize, (y0 + row) as isize)]) - mean;
            ssd += (d * d) as u32;
        }
    }
    ssd
}

/// Whether a half-pel vector keeps the 16x16 luma reference block inside the
/// reference picture, mirroring the decoder's `mpeg_motion_internal` bounds
/// check (which skips the whole macroblock prediction when it leaves the
/// picture).
fn mv_in_bounds(x0: usize, y0: usize, w: usize, h: usize, mx: i32, my: i32) -> bool {
    let sx = x0 as i64 + (mx >> 1) as i64;
    let sy = y0 as i64 + (my >> 1) as i64;
    let x_hi = (w as i64 - i64::from(mx & 1) - 15).max(0);
    let y_hi = (h as i64 - i64::from(my & 1) - 15).max(0);
    sx >= 0 && sy >= 0 && sx < x_hi && sy < y_hi
}

/// Result of a motion search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MotionVector {
    /// Half-pel luma units.
    pub x: i32,
    pub y: i32,
    /// SAD at the returned vector.
    pub sad: u32,
}

/// Estimate motion for the 16x16 block at `(x0, y0)` against `refp`.
///
/// Three-step full-pel search around `predictor` followed by a half-pel
/// refinement. The search is clamped to `+-range` full-pel samples
/// (`range = 16` keeps every access inside the 16-pixel reference border).
pub fn estimate_motion(
    src: &YuvPicture,
    refp: &YuvPicture,
    x0: usize,
    y0: usize,
    predictor: (i32, i32),
    range: i32,
) -> MotionVector {
    let max = range * 2; // half-pel units
    let (w, h) = (refp.width, refp.height);
    let mut cx = (predictor.0).clamp(-max, max) & !1;
    let mut cy = (predictor.1).clamp(-max, max) & !1;
    if !mv_in_bounds(x0, y0, w, h, cx, cy) {
        cx = 0;
        cy = 0;
    }
    let mut best = sad_16x16(src, refp, x0, y0, cx, cy);

    for step in [8i32, 4, 2] {
        let mut improved = true;
        while improved {
            improved = false;
            for dy in [-step, 0, step] {
                for dx in [-step, 0, step] {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = (cx + dx).clamp(-max, max);
                    let ny = (cy + dy).clamp(-max, max);
                    if !mv_in_bounds(x0, y0, w, h, nx, ny) {
                        continue;
                    }
                    let sad = sad_16x16(src, refp, x0, y0, nx, ny);
                    if sad < best {
                        best = sad;
                        cx = nx;
                        cy = ny;
                        improved = true;
                    }
                }
            }
        }
    }

    // Half-pel refinement around the best full-pel vector.
    for dy in [-1, 0, 1] {
        for dx in [-1, 0, 1] {
            if dx == 0 && dy == 0 {
                continue;
            }
            let nx = (cx + dx).clamp(-max, max);
            let ny = (cy + dy).clamp(-max, max);
            if !mv_in_bounds(x0, y0, w, h, nx, ny) {
                continue;
            }
            let sad = sad_16x16(src, refp, x0, y0, nx, ny);
            if sad < best {
                best = sad;
                cx = nx;
                cy = ny;
            }
        }
    }

    // Prefer the zero vector on ties: with a zero vector and no residual the
    // macroblock can be skipped, which costs less than coding an equal-cost
    // motion vector.
    if (cx != 0 || cy != 0) && mv_in_bounds(x0, y0, w, h, 0, 0) {
        let sad0 = sad_16x16(src, refp, x0, y0, 0, 0);
        if sad0 <= best {
            best = sad0;
            cx = 0;
            cy = 0;
        }
    }

    MotionVector {
        x: cx,
        y: cy,
        sad: best,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interp_matches_rounding_rules() {
        // 2x2 plane at the top-left of the padded area.
        let stride = 2 * crate::picture::BORDER + 2;
        let mut plane = vec![0u8; stride * (2 * crate::picture::BORDER + 2)];
        let b = crate::picture::BORDER;
        plane[b * stride + b] = 10;
        plane[b * stride + b + 1] = 20;
        plane[(b + 1) * stride + b] = 30;
        plane[(b + 1) * stride + b + 1] = 40;
        assert_eq!(interp(&plane, stride, 0, 0, 0, 0), 10);
        assert_eq!(interp(&plane, stride, 0, 0, 1, 0), (10 + 20 + 1) >> 1);
        assert_eq!(interp(&plane, stride, 0, 0, 0, 1), (10 + 30 + 1) >> 1);
        assert_eq!(
            interp(&plane, stride, 0, 0, 1, 1),
            (10 + 20 + 30 + 40 + 2) >> 2
        );
    }

    #[test]
    fn zero_motion_copies_block() {
        let mut src = YuvPicture::new(32, 32, true);
        for (i, v) in src.y.iter_mut().enumerate() {
            *v = (i * 7 % 251) as u8;
        }
        src.pad_edges();
        let mut dst = [0u8; 16 * 16];
        mc_block(&src.y, src.stride, 0, 0, 0, 0, &mut dst, 16, 16, 16);
        for row in 0..16 {
            for col in 0..16 {
                assert_eq!(
                    dst[row * 16 + col],
                    src.y[(crate::picture::BORDER + row) * src.stride
                        + crate::picture::BORDER
                        + col]
                );
            }
        }
    }

    #[test]
    fn sad_finds_shifted_block() {
        // Smooth quadratic texture: the SAD surface has a single minimum at
        // the true displacement, so the greedy search must land on it.
        let sample = |x: isize, y: isize| -> u8 {
            let x = x.clamp(0, 63) as i32;
            let y = y.clamp(0, 63) as i32;
            ((x * x + 3 * x * y + y * y) / 128) as u8
        };
        let mut refp = YuvPicture::new(64, 64, true);
        let mut src = YuvPicture::new(64, 64, true);
        for y in 0..64 {
            for x in 0..64 {
                refp.set_y(x as isize, y as isize, sample(x as isize, y as isize));
                // Source is the reference shifted by (+4, -2) samples.
                src.set_y(
                    x as isize,
                    y as isize,
                    sample(x as isize + 4, y as isize - 2),
                );
            }
        }
        refp.pad_edges();
        src.pad_edges();
        let mv = estimate_motion(&src, &refp, 16, 16, (0, 0), 16);
        // A displacement of (4, -2) samples is (8, -4) in half-pel units.
        assert_eq!((mv.x, mv.y), (8, -4), "sad {}", mv.sad);
        assert_eq!(mv.sad, 0);
    }
}
