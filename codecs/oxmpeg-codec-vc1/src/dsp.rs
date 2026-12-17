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

// ---------------------------------------------------------------------------
// Inter-picture primitives (P/B): half-pel, VC-1 bicubic qpel, bilinear
// chroma, sub-block transforms. Ports of `hpeldsp`, `vc1dsp.c` and
// `h264chroma_template.c`. The motion functions take a source buffer and
// explicit `(x, y)` origin so callers can place the edge-emulated window
// with margins; transforms add to the destination plane (the MC
// prediction), like the C `dest` writes.

/// `put_pixels{8,16}_c` family: copy or half-pel interpolate with optional
/// rounding (`rnd` selects FFmpeg's `put_no_rnd_*` variants). `dxy`
/// = (my&2) | ((mx&2)>>1).
#[allow(clippy::too_many_arguments)]
pub fn put_pixels_at(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    x0: isize,
    y0: isize,
    w: usize,
    h: usize,
    dxy: usize,
    rnd: bool,
) {
    let r = i32::from(!rnd); // 1 for put_*, 0 for put_no_rnd_*
    for y in 0..h {
        for x in 0..w {
            let s = |dx: isize, dy: isize| {
                src[((y0 + y as isize + dy) as usize) * src_stride
                    + (x0 + x as isize + dx) as usize] as i32
            };
            let val = match dxy {
                0 => s(0, 0),
                1 => (s(0, 0) + s(1, 0) + r) >> 1,
                2 => (s(0, 0) + s(0, 1) + r) >> 1,
                _ => {
                    if rnd {
                        // put_no_rnd_*_xy2: h0+h1+((l0+l1)>>2), not plain truncation.
                        let (a, b, c, d) = (s(0, 0), s(1, 0), s(0, 1), s(1, 1));
                        ((a >> 2) + (b >> 2) + (c >> 2) + (d >> 2))
                            + (((a & 3) + (b & 3) + 1 + (c & 3) + (d & 3)) >> 2)
                    } else {
                        (s(0, 0) + s(1, 0) + s(0, 1) + s(1, 1) + 2) >> 2
                    }
                }
            };
            dst[y * dst_stride + x] = val as u8;
        }
    }
}

/// `vc1_mspel_filter` (`vc1dsp.c`): one 4-tap filter, rounding `r`.
/// vc1_mspel_filter (vc1dsp.c) applied vertically, rounding r.
fn mspel_v(src: &[u8], stride: usize, x: isize, y: isize, mode: usize, r: i32) -> i32 {
    let p = |k: isize| src[((y + k) as usize) * stride + x as usize] as i32;
    match mode {
        0 => p(0),
        1 => (-4 * p(-1) + 53 * p(0) + 18 * p(1) - 3 * p(2) + 32 - r) >> 6,
        2 => (-p(-1) + 9 * p(0) + 9 * p(1) - p(2) + 8 - r) >> 4,
        _ => (-3 * p(-1) + 18 * p(0) + 53 * p(1) - 4 * p(2) + 32 - r) >> 6,
    }
}

/// vc1_mspel_filter applied horizontally (stride is the row stride).
fn mspel_h(src: &[u8], stride: usize, x: isize, y: isize, mode: usize, r: i32) -> i32 {
    let p = |k: isize| src[y as usize * stride + (x + k) as usize] as i32;
    match mode {
        0 => p(0),
        1 => (-4 * p(-1) + 53 * p(0) + 18 * p(1) - 3 * p(2) + 32 - r) >> 6,
        2 => (-p(-1) + 9 * p(0) + 9 * p(1) - p(2) + 8 - r) >> 4,
        _ => (-3 * p(-1) + 18 * p(0) + 53 * p(1) - 4 * p(2) + 32 - r) >> 6,
    }
}

fn mspel_ver_filter_16bits(src: &[u8], stride: usize, x: isize, y: isize, mode: usize) -> i32 {
    // Raw 4-tap sum (no rounding/shift): the two-filter path normalizes later.
    let p = |k: isize| src[((y + k) as usize) * stride + x as usize] as i32;
    match mode {
        0 => 0,
        1 => -4 * p(-1) + 53 * p(0) + 18 * p(1) - 3 * p(2),
        2 => -p(-1) + 9 * p(0) + 9 * p(1) - p(2),
        _ => -3 * p(-1) + 18 * p(0) + 53 * p(1) - 4 * p(2),
    }
}

fn mspel_hor_filter_16bits(src: &[i16], stride: usize, x: isize, y: isize, mode: usize) -> i32 {
    let p = |k: isize| src[(y as usize) * stride + (x + k) as usize] as i32;
    match mode {
        0 => p(0),
        1 => -4 * p(-1) + 53 * p(0) + 18 * p(1) - 3 * p(2),
        2 => -p(-1) + 9 * p(0) + 9 * p(1) - p(2),
        _ => -3 * p(-1) + 18 * p(0) + 53 * p(1) - 4 * p(2),
    }
}

/// `put_vc1_mspel_mc{,_16}_c` (`vc1dsp.c`): VC-1 quarter-pel bicubic MC.
/// `hmode`/`vmode` are the 0..3 fractional parts, `rnd` is `v->rnd`.
#[allow(clippy::too_many_arguments)]
pub fn put_vc1_mspel_at(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    x0: isize,
    y0: isize,
    w: usize,
    h: usize,
    hmode: usize,
    vmode: usize,
    rnd: bool,
) {
    let rnd = i32::from(rnd);
    if vmode != 0 {
        if hmode != 0 {
            // Two filters: vertical into 16-bit tmp, then horizontal.
            let shift_value = [0i32, 5, 1, 5];
            let shift = ((shift_value[hmode] + shift_value[vmode]) >> 1) as usize;
            let r = (1 << (shift - 1)) + rnd - 1;
            let tw = w + 3;
            let mut tmp = vec![0i16; tw * h];
            for j in 0..h {
                for i in 0..tw {
                    // C does src -= 1 before the vertical pass: tmp[k] is column x-1+k.
                    tmp[j * tw + i] = ((mspel_ver_filter_16bits(
                        src,
                        src_stride,
                        x0 + i as isize - 1,
                        y0 + j as isize,
                        vmode,
                    ) + r)
                        >> shift) as i16;
                }
            }
            let r = 64 - rnd;
            for j in 0..h {
                for i in 0..w {
                    let v = (mspel_hor_filter_16bits(&tmp, tw, i as isize + 1, j as isize, hmode)
                        + r)
                        >> 7;
                    dst[j * dst_stride + i] = v.clamp(0, 255) as u8;
                }
            }
            return;
        }
        // Vertical only.
        let r = 1 - rnd;
        for j in 0..h {
            for i in 0..w {
                let v = mspel_v(src, src_stride, x0 + i as isize, y0 + j as isize, vmode, r);
                dst[j * dst_stride + i] = v.clamp(0, 255) as u8;
            }
        }
        return;
    }
    // Horizontal only.
    for j in 0..h {
        for i in 0..w {
            let v = mspel_h(
                src,
                src_stride,
                x0 + i as isize,
                y0 + j as isize,
                hmode,
                rnd,
            );
            dst[j * dst_stride + i] = v.clamp(0, 255) as u8;
        }
    }
}

/// `put_h264_chroma_mc8` / `put_no_rnd_vc1_chroma_mc8`: bilinear chroma MC.
/// `rnd == false` uses the H.264 rounding (+32), `rnd == true` the VC-1
/// no-round variant (+32-4).
#[allow(clippy::too_many_arguments)]
pub fn put_chroma_at(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    x0: isize,
    y0: isize,
    w: usize,
    h: usize,
    x: usize,
    y: usize,
    rnd: bool,
) {
    let a = ((8 - x) * (8 - y)) as i32;
    let b = (x * (8 - y)) as i32;
    let c = ((8 - x) * y) as i32;
    let d = (x * y) as i32;
    let r = if rnd { 32 - 4 } else { 32 };
    for j in 0..h {
        for i in 0..w {
            let s = |dx: isize, dy: isize| {
                src[((y0 + j as isize + dy) as usize) * src_stride
                    + (x0 + i as isize + dx) as usize] as i32
            };
            let val = (a * s(0, 0) + b * s(1, 0) + c * s(0, 1) + d * s(1, 1) + r) >> 6;
            dst[j * dst_stride + i] = val as u8;
        }
    }
}

/// `add_pixels_clamped` (`idctdsp`): add a signed block to the destination.
pub fn add_pixels_clamped(block: &[i32; 64], dst: &mut [u8], stride: usize) {
    for y in 0..8 {
        for x in 0..8 {
            let v = dst[y * stride + x] as i32 + block[y * 8 + x];
            dst[y * stride + x] = v.clamp(0, 255) as u8;
        }
    }
}

/// `put_signed_pixels_clamped`: store block + 128, clipped.
pub fn put_signed_pixels_clamped(block: &[i32; 64], dst: &mut [u8], stride: usize) {
    for y in 0..8 {
        for x in 0..8 {
            dst[y * stride + x] = (block[y * 8 + x] + 128).clamp(0, 255) as u8;
        }
    }
}

/// `vc1_inv_trans_8x8_dc_c`: DC-only 8x8 transform, added to `dst`.
pub fn inv_trans_8x8_dc(dst: &mut [u8], stride: usize, block: &[i32; 64]) {
    let mut dc = block[0];
    dc = (3 * dc + 1) >> 1;
    dc = (3 * dc + 16) >> 5;
    for y in 0..8 {
        for x in 0..8 {
            dst[y * stride + x] = (dst[y * stride + x] as i32 + dc).clamp(0, 255) as u8;
        }
    }
}

/// `vc1_inv_trans_8x4_dc_c`.
pub fn inv_trans_8x4_dc(dst: &mut [u8], stride: usize, block: &[i32]) {
    let mut dc = block[0];
    dc = (3 * dc + 1) >> 1;
    dc = (17 * dc + 64) >> 7;
    for y in 0..4 {
        for x in 0..8 {
            dst[y * stride + x] = (dst[y * stride + x] as i32 + dc).clamp(0, 255) as u8;
        }
    }
}

/// `vc1_inv_trans_8x4_c`: 8-wide 4-high inverse transform, added.
pub fn inv_trans_8x4(dst: &mut [u8], stride: usize, block: &mut [i32]) {
    for i in 0..4 {
        let o = i * 8;
        let s = |k: usize| block[o + k];
        let mut t1 = 12 * (s(0) + s(4)) + 4;
        let mut t2 = 12 * (s(0) - s(4)) + 4;
        let mut t3 = 16 * s(2) + 6 * s(6);
        let mut t4 = 6 * s(2) - 16 * s(6);
        let t5 = t1 + t3;
        let t6 = t2 + t4;
        let t7 = t2 - t4;
        let t8 = t1 - t3;
        t1 = 16 * s(1) + 15 * s(3) + 9 * s(5) + 4 * s(7);
        t2 = 15 * s(1) - 4 * s(3) - 16 * s(5) - 9 * s(7);
        t3 = 9 * s(1) - 16 * s(3) + 4 * s(5) + 15 * s(7);
        t4 = 4 * s(1) - 9 * s(3) + 15 * s(5) - 16 * s(7);
        block[o] = (t5 + t1) >> 3;
        block[o + 1] = (t6 + t2) >> 3;
        block[o + 2] = (t7 + t3) >> 3;
        block[o + 3] = (t8 + t4) >> 3;
        block[o + 4] = (t8 - t4) >> 3;
        block[o + 5] = (t7 - t3) >> 3;
        block[o + 6] = (t6 - t2) >> 3;
        block[o + 7] = (t5 - t1) >> 3;
    }
    for i in 0..8 {
        let s = |k: usize| block[i + k * 8];
        let t1 = 17 * (s(0) + s(2)) + 64;
        let t2 = 17 * (s(0) - s(2)) + 64;
        let t3 = 22 * s(1) + 10 * s(3);
        let t4 = 22 * s(3) - 10 * s(1);
        let vals = [
            (t1 + t3) >> 7,
            (t2 - t4) >> 7,
            (t2 + t4) >> 7,
            (t1 - t3) >> 7,
        ];
        for y in 0..4 {
            dst[y * stride + i] = (dst[y * stride + i] as i32 + vals[y]).clamp(0, 255) as u8;
        }
    }
}

/// `vc1_inv_trans_4x8_dc_c`.
pub fn inv_trans_4x8_dc(dst: &mut [u8], stride: usize, block: &[i32]) {
    let mut dc = block[0];
    dc = (17 * dc + 4) >> 3;
    dc = (12 * dc + 64) >> 7;
    for y in 0..8 {
        for x in 0..4 {
            dst[y * stride + x] = (dst[y * stride + x] as i32 + dc).clamp(0, 255) as u8;
        }
    }
}

/// `vc1_inv_trans_4x8_c`.
pub fn inv_trans_4x8(dst: &mut [u8], stride: usize, block: &mut [i32]) {
    for i in 0..8 {
        let o = i * 8;
        let s = |k: usize| block[o + k];
        let t1 = 17 * (s(0) + s(2)) + 4;
        let t2 = 17 * (s(0) - s(2)) + 4;
        let t3 = 22 * s(1) + 10 * s(3);
        let t4 = 22 * s(3) - 10 * s(1);
        block[o] = (t1 + t3) >> 3;
        block[o + 1] = (t2 - t4) >> 3;
        block[o + 2] = (t2 + t4) >> 3;
        block[o + 3] = (t1 - t3) >> 3;
    }
    for i in 0..4 {
        let s = |k: usize| block[i + k * 8];
        let mut t1 = 12 * (s(0) + s(4)) + 64;
        let mut t2 = 12 * (s(0) - s(4)) + 64;
        let mut t3 = 16 * s(2) + 6 * s(6);
        let mut t4 = 6 * s(2) - 16 * s(6);
        let t5 = t1 + t3;
        let t6 = t2 + t4;
        let t7 = t2 - t4;
        let t8 = t1 - t3;
        t1 = 16 * s(1) + 15 * s(3) + 9 * s(5) + 4 * s(7);
        t2 = 15 * s(1) - 4 * s(3) - 16 * s(5) - 9 * s(7);
        t3 = 9 * s(1) - 16 * s(3) + 4 * s(5) + 15 * s(7);
        t4 = 4 * s(1) - 9 * s(3) + 15 * s(5) - 16 * s(7);
        let vals = [
            (t5 + t1) >> 7,
            (t6 + t2) >> 7,
            (t7 + t3) >> 7,
            (t8 + t4) >> 7,
            (t8 - t4 + 1) >> 7,
            (t7 - t3 + 1) >> 7,
            (t6 - t2 + 1) >> 7,
            (t5 - t1 + 1) >> 7,
        ];
        for y in 0..8 {
            dst[y * stride + i] = (dst[y * stride + i] as i32 + vals[y]).clamp(0, 255) as u8;
        }
    }
}

/// `vc1_inv_trans_4x4_dc_c`.
pub fn inv_trans_4x4_dc(dst: &mut [u8], stride: usize, block: &[i32]) {
    let mut dc = block[0];
    dc = (17 * dc + 4) >> 3;
    dc = (17 * dc + 64) >> 7;
    for y in 0..4 {
        for x in 0..4 {
            dst[y * stride + x] = (dst[y * stride + x] as i32 + dc).clamp(0, 255) as u8;
        }
    }
}

/// `vc1_inv_trans_4x4_c`.
pub fn inv_trans_4x4(dst: &mut [u8], stride: usize, block: &mut [i32]) {
    for i in 0..4 {
        let o = i * 8;
        let s = |k: usize| block[o + k];
        let t1 = 17 * (s(0) + s(2)) + 4;
        let t2 = 17 * (s(0) - s(2)) + 4;
        let t3 = 22 * s(1) + 10 * s(3);
        let t4 = 22 * s(3) - 10 * s(1);
        block[o] = (t1 + t3) >> 3;
        block[o + 1] = (t2 - t4) >> 3;
        block[o + 2] = (t2 + t4) >> 3;
        block[o + 3] = (t1 - t3) >> 3;
    }
    for i in 0..4 {
        let s = |k: usize| block[i + k * 8];
        let t1 = 17 * (s(0) + s(2)) + 64;
        let t2 = 17 * (s(0) - s(2)) + 64;
        let t3 = 22 * s(1) + 10 * s(3);
        let t4 = 22 * s(3) - 10 * s(1);
        let vals = [
            (t1 + t3) >> 7,
            (t2 - t4) >> 7,
            (t2 + t4) >> 7,
            (t1 - t3) >> 7,
        ];
        for y in 0..4 {
            dst[y * stride + i] = (dst[y * stride + i] as i32 + vals[y]).clamp(0, 255) as u8;
        }
    }
}

#[cfg(test)]
mod mspel_probe {
    use super::*;

    #[test]
    fn mspel_two_filter_probe() {
        let mut src = vec![0u8; 64 * 64];
        for y in 0..64 {
            for x in 0..64 {
                src[y * 64 + x] = ((x * 7 + y * 13 + ((x * y) >> 2)) & 0xff) as u8;
            }
        }
        let mut dst = vec![0u8; 16 * 16];
        put_vc1_mspel_at(&mut dst, 16, &src, 64, 8, 8, 16, 16, 1, 1, false);
        assert_eq!(dst[0], 182);
    }
}
