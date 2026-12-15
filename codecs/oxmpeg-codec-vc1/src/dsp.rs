//! VC-1 DSP primitives ported from `vc1dsp.c`: 8x8 integer inverse
//! transform and signed overlap smoothing. Arithmetic is `i32`, matching
//! the C `int` intermediates.

/// `vc1_inv_trans_8x8_c` (`vc1dsp.c`): in-place inverse transform.
pub fn inv_trans_8x8(block: &mut [i32; 64]) {
    let mut temp = [0i32; 64];
    // First pass: transform each column (src advances by 1).
    for i in 0..8 {
        let s = |k: usize| block[i + k];
        let mut t1 = 12 * (s(0) + s(32)) + 4;
        let mut t2 = 12 * (s(0) - s(32)) + 4;
        let mut t3 = 16 * s(16) + 6 * s(48);
        let mut t4 = 6 * s(16) - 16 * s(48);
        let t5 = t1 + t3;
        let t6 = t2 + t4;
        let t7 = t2 - t4;
        let t8 = t1 - t3;
        t1 = 16 * s(8) + 15 * s(24) + 9 * s(40) + 4 * s(56);
        t2 = 15 * s(8) - 4 * s(24) - 16 * s(40) - 9 * s(56);
        t3 = 9 * s(8) - 16 * s(24) + 4 * s(40) + 15 * s(56);
        t4 = 4 * s(8) - 9 * s(24) + 15 * s(40) - 16 * s(56);
        temp[i * 8] = (t5 + t1) >> 3;
        temp[i * 8 + 1] = (t6 + t2) >> 3;
        temp[i * 8 + 2] = (t7 + t3) >> 3;
        temp[i * 8 + 3] = (t8 + t4) >> 3;
        temp[i * 8 + 4] = (t8 - t4) >> 3;
        temp[i * 8 + 5] = (t7 - t3) >> 3;
        temp[i * 8 + 6] = (t6 - t2) >> 3;
        temp[i * 8 + 7] = (t5 - t1) >> 3;
    }
    // Second pass.
    for i in 0..8 {
        let s = |k: usize| temp[i + k];
        let mut t1 = 12 * (s(0) + s(32)) + 64;
        let mut t2 = 12 * (s(0) - s(32)) + 64;
        let mut t3 = 16 * s(16) + 6 * s(48);
        let mut t4 = 6 * s(16) - 16 * s(48);
        let t5 = t1 + t3;
        let t6 = t2 + t4;
        let t7 = t2 - t4;
        let t8 = t1 - t3;
        t1 = 16 * s(8) + 15 * s(24) + 9 * s(40) + 4 * s(56);
        t2 = 15 * s(8) - 4 * s(24) - 16 * s(40) - 9 * s(56);
        t3 = 9 * s(8) - 16 * s(24) + 4 * s(40) + 15 * s(56);
        t4 = 4 * s(8) - 9 * s(24) + 15 * s(40) - 16 * s(56);
        block[i] = (t5 + t1) >> 7;
        block[8 + i] = (t6 + t2) >> 7;
        block[16 + i] = (t7 + t3) >> 7;
        block[24 + i] = (t8 + t4) >> 7;
        block[32 + i] = (t8 - t4 + 1) >> 7;
        block[40 + i] = (t7 - t3 + 1) >> 7;
        block[48 + i] = (t6 - t2 + 1) >> 7;
        block[56 + i] = (t5 - t1 + 1) >> 7;
    }
}

/// `vc1_v_s_overlap_c`: smooth the horizontal edge between two stacked
/// 8x8 signed blocks (2 rows each side).
pub fn v_s_overlap(top: &mut [i32; 64], bottom: &mut [i32; 64]) {
    let (mut rnd1, mut rnd2) = (4i32, 3i32);
    for i in 0..8 {
        let a = top[48 + i];
        let b = top[56 + i];
        let c = bottom[i];
        let d = bottom[8 + i];
        let d1 = a - d;
        let d2 = a - d + b - c;
        top[48 + i] = ((a * 8) - d1 + rnd1) >> 3;
        top[56 + i] = ((b * 8) - d2 + rnd2) >> 3;
        bottom[i] = ((c * 8) + d2 + rnd1) >> 3;
        bottom[8 + i] = ((d * 8) + d1 + rnd2) >> 3;
        rnd2 = 7 - rnd2;
        rnd1 = 7 - rnd1;
    }
}

/// `vc1_h_s_overlap_c` for progressive blocks (both strides 8).
/// `flags` bit 0 toggles rounding per row, bit 1 selects rnd start 3 vs 4;
/// progressive paths always pass flags=1.
pub fn h_s_overlap(left: &mut [i32; 64], right: &mut [i32; 64], flags: i32) {
    let mut rnd1 = if flags & 2 != 0 { 3 } else { 4 };
    let mut rnd2 = 7 - rnd1;
    for i in 0..8 {
        let base = i * 8;
        let a = left[base + 6];
        let b = left[base + 7];
        let c = right[base];
        let d = right[base + 1];
        let d1 = a - d;
        let d2 = a - d + b - c;
        left[base + 6] = ((a * 8) - d1 + rnd1) >> 3;
        left[base + 7] = ((b * 8) - d2 + rnd2) >> 3;
        right[base] = ((c * 8) + d2 + rnd1) >> 3;
        right[base + 1] = ((d * 8) + d1 + rnd2) >> 3;
        if flags & 1 != 0 {
            rnd2 = 7 - rnd2;
            rnd1 = 7 - rnd1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_only_block_is_flat() {
        let mut b = [0i32; 64];
        b[0] = 1024;
        inv_trans_8x8(&mut b);
        assert!(b.iter().all(|&v| v == 144));
        let mut b = [0i32; 64];
        inv_trans_8x8(&mut b);
        assert!(b.iter().all(|&v| v == 0));
    }

    #[test]
    fn overlap_flat_blocks_unchanged() {
        let mut top = [10i32; 64];
        let mut bot = [10i32; 64];
        v_s_overlap(&mut top, &mut bot);
        // a=b=c=d=10 -> d1=d2=0, values ((80)+rnd)>>3 = 10 for rnd 4 and 10 for rnd3? (83>>3=10)
        assert!(top.iter().all(|&v| v == 10));
        assert!(bot.iter().all(|&v| v == 10));
        let mut l = [20i32; 64];
        let mut r = [20i32; 64];
        h_s_overlap(&mut l, &mut r, 1);
        assert!(l.iter().all(|&v| v == 20));
        assert!(r.iter().all(|&v| v == 20));
    }
}
