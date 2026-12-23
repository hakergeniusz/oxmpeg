// VP3/Theora loop filter.
// Translated from FFmpeg's libavcodec/vp3dsp.c (`vp3_v_loop_filter_c`,
// `vp3_h_loop_filter_c`, `ff_vp3dsp_set_bounding_values`).
// LGPL-2.1-or-later, same as FFmpeg.

#[inline]
fn clip_uint8(a: i32) -> u8 {
    a.clamp(0, 255) as u8
}

/// Bounding-value lookup table; in C this is a 256-entry array addressed
/// through a pointer offset by 127, so valid indexes span -127..=128.
#[derive(Debug, Clone)]
pub struct BoundingValues {
    values: [i32; 256 + 4],
}

impl BoundingValues {
    /// Build from the frame's filter limit (`ff_vp3dsp_set_bounding_values`).
    ///
    /// The C code asserts `filter_limit < 128`; a corrupt header value is
    /// clamped instead of aborting.
    pub fn new(filter_limit: i32) -> Self {
        let filter_limit = filter_limit.clamp(0, 127);
        let mut values = [0i32; 256 + 4];
        // bounding_values = values + 127
        let at = |values: &mut [i32; 260], idx: i32, v: i32| {
            values[(idx + 127) as usize] = v;
        };
        let mut x = 0;
        while x < filter_limit {
            at(&mut values, -x, -x);
            at(&mut values, x, x);
            x += 1;
        }
        let mut value = filter_limit;
        let mut x = filter_limit;
        while x < 128 && value != 0 {
            at(&mut values, x, value);
            at(&mut values, -x, -value);
            x += 1;
            value -= 1;
        }
        if value != 0 {
            at(&mut values, 128, value);
        }
        Self { values }
    }

    #[inline]
    pub fn get(&self, index: i32) -> i32 {
        self.values[(index + 127) as usize]
    }
}

/// Vertical edge filter (filters across a horizontal edge), `count` pixels.
///
/// `base` is the C code's `first_pixel`; `stride` may be negative to match the
/// decoder's bottom-up frame layout.
pub fn v_loop_filter(
    dst: &mut [u8],
    base: isize,
    stride: isize,
    count: usize,
    bounding: &BoundingValues,
) {
    let nstride = -stride;
    for i in 0..count as isize {
        let p = base + i;
        let px = |off: isize| dst[(p + off) as usize] as i32;
        let fv = (px(2 * nstride) - px(stride)) + (px(0) - px(nstride)) * 3;
        let fv = bounding.get((fv + 4) >> 3);

        let idx = (p + nstride) as usize;
        dst[idx] = clip_uint8(dst[idx] as i32 + fv);
        let idx = p as usize;
        dst[idx] = clip_uint8(dst[idx] as i32 - fv);
    }
}

/// Horizontal edge filter (filters across a vertical edge), `count` pixels.
pub fn h_loop_filter(
    dst: &mut [u8],
    base: isize,
    stride: isize,
    count: usize,
    bounding: &BoundingValues,
) {
    for i in 0..count as isize {
        let p = base + i * stride;
        let px = |off: isize| dst[(p + off) as usize] as i32;
        let fv = (px(-2) - px(1)) + (px(0) - px(-1)) * 3;
        let fv = bounding.get((fv + 4) >> 3);

        let idx = (p - 1) as usize;
        dst[idx] = clip_uint8(dst[idx] as i32 + fv);
        let idx = p as usize;
        dst[idx] = clip_uint8(dst[idx] as i32 - fv);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounding_values_are_antisymmetric() {
        let bv = BoundingValues::new(40);
        for x in 0..40 {
            assert_eq!(bv.get(x), x);
            assert_eq!(bv.get(-x), -x);
        }
        assert_eq!(bv.get(40), 40);
        assert_eq!(bv.get(-40), -40);
        assert_eq!(bv.get(41), 39);
        assert_eq!(bv.get(-41), -39);
    }

    #[test]
    fn flat_region_is_untouched() {
        let bv = BoundingValues::new(40);
        let mut plane = vec![100u8; 16 * 16];
        h_loop_filter(&mut plane, 8 * 16 + 4, 16, 8, &bv);
        v_loop_filter(&mut plane, 8 * 16 + 4, 16, 8, &bv);
        assert!(plane.iter().all(|&p| p == 100));
    }
}
