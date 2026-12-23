//! VC-1 DSP primitives ported from `vc1dsp.c`: 8x8 integer inverse
//! transform, signed overlap smoothing and the in-loop deblocking
//! filter (`vc1_filter_line` / `vc1_loop_filter`). Arithmetic is `i32`,
//! matching the C `int` intermediates.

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

/// Core of `vc1_filter_line` (`vc1dsp.c`) on the 8 pixels straddling an
/// edge, in order `[-4, -3, -2, -1, 0, 1, 2, 3]` relative to `src`
/// (0 is the first pixel past the edge). Returns `(filt, d)`:
/// `filt` is the C return value (whether the other 3 lines of the
/// 4-group should also be evaluated) and `d` is the signed correction
/// to subtract from pixel -1 and add to pixel 0 (0 when the signs
/// agree, in which case C returns 1 without modifying any pixel).
fn filter_line_values(v: [i32; 8], pq: i32) -> (bool, i32) {
    let a0_raw = (2 * (v[2] - v[5]) - 5 * (v[3] - v[4]) + 4) >> 3;
    let a0_sign = a0_raw >> 31;
    let a0 = (a0_raw ^ a0_sign).wrapping_sub(a0_sign);
    if a0 >= pq {
        return (false, 0);
    }
    let a1 = ((2 * (v[0] - v[3]) - 5 * (v[1] - v[2]) + 4) >> 3).abs();
    let a2 = ((2 * (v[4] - v[7]) - 5 * (v[5] - v[6]) + 4) >> 3).abs();
    if a1 >= a0 && a2 >= a0 {
        return (false, 0);
    }
    let clip_raw = v[3] - v[4];
    let clip_sign = clip_raw >> 31;
    let clip = ((clip_raw ^ clip_sign).wrapping_sub(clip_sign)) >> 1;
    if clip == 0 {
        return (false, 0);
    }
    let a3 = a1.min(a2);
    let mut d = (5 * (a0 - a3)) >> 3;
    if a0_sign ^ clip_sign != 0 {
        d = d.min(clip);
        d = (d ^ clip_sign).wrapping_sub(clip_sign);
        return (true, d);
    }
    (true, 0)
}

fn clip_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// One line of `vc1_v_loop_filter*`: column `x`, horizontal edge at
/// row `y` (first row below the edge). Returns the C `filt` flag.
fn v_filter_line(
    plane: &mut [u8],
    stride: usize,
    height: usize,
    x: usize,
    y: usize,
    pq: i32,
) -> bool {
    // Out-of-range lines never occur for MB-aligned edges on the
    // padded planes; stay panic-free regardless.
    if x >= stride || y < 4 || y + 3 >= height {
        return false;
    }
    let mut vals = [0i32; 8];
    for (i, dy) in (-4i32..=3).enumerate() {
        let row = (y as i32 + dy) as usize;
        vals[i] = plane[row * stride + x] as i32;
    }
    let (filt, d) = filter_line_values(vals, pq);
    if d != 0 {
        let above = (y - 1) * stride + x;
        let below = y * stride + x;
        plane[above] = clip_u8(plane[above] as i32 - d);
        plane[below] = clip_u8(plane[below] as i32 + d);
    }
    filt
}

/// One line of `vc1_h_loop_filter*`: row `y`, vertical edge at
/// column `x` (first column past the edge). Returns the C `filt` flag.
fn h_filter_line(plane: &mut [u8], stride: usize, y: usize, x: usize, pq: i32) -> bool {
    if x < 4 || x + 3 >= stride || y >= plane.len() / stride.max(1) {
        return false;
    }
    let mut vals = [0i32; 8];
    for (i, dx) in (-4i32..=3).enumerate() {
        vals[i] = plane[y * stride + (x as i32 + dx) as usize] as i32;
    }
    let (filt, d) = filter_line_values(vals, pq);
    if d != 0 {
        let left = y * stride + x - 1;
        let right = y * stride + x;
        plane[left] = clip_u8(plane[left] as i32 - d);
        plane[right] = clip_u8(plane[right] as i32 + d);
    }
    filt
}

/// `vc1_v_loop_filter{8,16}_c` on a progressive plane: horizontal edge
/// at row `y_edge`, `len` columns starting at `x0`. Lines are handled
/// in groups of 4 exactly as C `vc1_loop_filter` does (line +2 first;
/// lines +0/+1/+3 only when it returns 1).
pub fn v_loop_filter_edge(
    plane: &mut [u8],
    stride: usize,
    height: usize,
    x0: usize,
    y_edge: usize,
    len: usize,
    pq: i32,
) {
    let mut base = x0;
    while base + 4 <= x0 + len {
        if v_filter_line(plane, stride, height, base + 2, y_edge, pq) {
            v_filter_line(plane, stride, height, base, y_edge, pq);
            v_filter_line(plane, stride, height, base + 1, y_edge, pq);
            v_filter_line(plane, stride, height, base + 3, y_edge, pq);
        }
        base += 4;
    }
}

/// `vc1_h_loop_filter{8,16}_c` on a progressive plane: vertical edge
/// at column `x_edge`, `len` rows starting at `y0`.
pub fn h_loop_filter_edge(
    plane: &mut [u8],
    stride: usize,
    x_edge: usize,
    y0: usize,
    len: usize,
    pq: i32,
) {
    let mut base = y0;
    while base + 4 <= y0 + len {
        if h_filter_line(plane, stride, base + 2, x_edge, pq) {
            h_filter_line(plane, stride, base, x_edge, pq);
            h_filter_line(plane, stride, base + 1, x_edge, pq);
            h_filter_line(plane, stride, base + 3, x_edge, pq);
        }
        base += 4;
    }
}

/// Progressive intra loop filter (`ff_vc1_i_loop_filter`, `vc1_loopfilter.c`)
/// on MB-padded Y/U/V planes (luma stride `mb_w*16`, chroma `mb_w*8`).
///
/// FFmpeg runs this interleaved with decoding, trailing the overlap/put
/// pipeline by one to two MB rows/columns; the net effect, relied on
/// here, is that every horizontal (V) edge is filtered before every
/// vertical (H) edge that crosses or reads it, picture-top/left edges
/// are skipped (`TOP_EDGE`/`LEFT_EDGE`), and each MB contributes its
/// top and internal horizontal edges plus its left and internal
/// vertical edges (luma 16-wide, chroma 8-wide top/left only). V edges
/// among themselves and H edges among themselves touch disjoint pixel
/// windows (8px spacing vs the -4..+3 read window), so applying all V
/// then all H on the fully assembled planes reproduces the C order.
/// Strength is the frame quantizer `pq` exactly as C (`v->pq`); there
/// is no per-MB DQuant term in the intra loop filter.
pub fn i_loop_filter_planes(
    y_plane: &mut [u8],
    u_plane: &mut [u8],
    v_plane: &mut [u8],
    mb_w: usize,
    mb_h: usize,
    pq: i32,
) {
    let (ys, yh) = (mb_w * 16, mb_h * 16);
    let (cs, ch) = (mb_w * 8, mb_h * 8);
    // Vertical filtering (across horizontal edges) first.
    for my in 0..mb_h {
        if my > 0 {
            for mx in 0..mb_w {
                v_loop_filter_edge(y_plane, ys, yh, mx * 16, my * 16, 16, pq);
                v_loop_filter_edge(u_plane, cs, ch, mx * 8, my * 8, 8, pq);
                v_loop_filter_edge(v_plane, cs, ch, mx * 8, my * 8, 8, pq);
            }
        }
        for mx in 0..mb_w {
            v_loop_filter_edge(y_plane, ys, yh, mx * 16, my * 16 + 8, 16, pq);
        }
    }
    // Horizontal filtering (across vertical edges) second.
    for mx in 0..mb_w {
        if mx > 0 {
            for my in 0..mb_h {
                h_loop_filter_edge(y_plane, ys, mx * 16, my * 16, 16, pq);
                h_loop_filter_edge(u_plane, cs, mx * 8, my * 8, 8, pq);
                h_loop_filter_edge(v_plane, cs, mx * 8, my * 8, 8, pq);
            }
        }
        for my in 0..mb_h {
            h_loop_filter_edge(y_plane, ys, mx * 16 + 8, my * 16, 16, pq);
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

    #[test]
    fn filter_line_step_edge() {
        // [-4..3] = 110,110,110,110,100,110,110,110:
        // a0_raw = (0 - 50 + 4) >> 3 = -6, a0 = 6 < pq,
        // a1 = 0, a2 = 2, clip = 5, d = (5 * 6) >> 3 = 3.
        let (filt, d) = filter_line_values([110, 110, 110, 110, 100, 110, 110, 110], 31);
        assert!(filt);
        assert_eq!(d, 3);
        // Flat line: a0 = 0 is not > a1/a2, never filters.
        assert_eq!(filter_line_values([100; 8], 31), (false, 0));
        // a0 >= pq blocks filtering.
        assert_eq!(
            filter_line_values([110, 110, 110, 110, 100, 110, 110, 110], 6),
            (false, 0)
        );
    }

    #[test]
    fn loop_filter_group_of_four_and_planes() {
        // 16x16 luma plane, single MB: internal edges at row/col 8.
        // Fill with the step pattern across row 8 for columns 0,1,3
        // (group line +2 = column 2 is flat, so the group must stay
        // untouched), then make column 2 also stepped and re-check.
        let mut plane = vec![110u8; 16 * 16];
        for row in 8..16 {
            plane[row * 16] = 100;
        }
        for row in 8..16 {
            plane[row * 16 + 1] = 100;
        }
        for row in 8..16 {
            plane[row * 16 + 3] = 100;
        }
        // Rows above the internal edge stay 110; below-edge rows other
        // than cols 0,1,3 are 110. Column 2 is a flat 110 line.
        v_loop_filter_edge(&mut plane, 16, 16, 0, 8, 4, 31);
        assert_eq!(plane[7 * 16], 110, "group gated by flat line +2");
        assert_eq!(plane[8 * 16], 100);
        // Now step column 2 as well: the whole group filters.
        for row in 8..16 {
            plane[row * 16 + 2] = 100;
        }
        // Values are [110 x4, 100 x4]: a0 = 4, a1 = a2 = 0, clip = 5,
        // d = (5 * 4) >> 3 = 2.
        v_loop_filter_edge(&mut plane, 16, 16, 0, 8, 4, 31);
        assert_eq!(plane[7 * 16], 108);
        assert_eq!(plane[8 * 16], 102);
        assert_eq!(plane[7 * 16 + 2], 108);
        assert_eq!(plane[8 * 16 + 2], 102);

        // Flat padded planes are unchanged by the full intra filter.
        let mut y = vec![128u8; 32 * 32];
        let mut u = vec![128u8; 16 * 16];
        let mut v = vec![128u8; 16 * 16];
        i_loop_filter_planes(&mut y, &mut u, &mut v, 2, 2, 31);
        assert!(y.iter().all(|&p| p == 128));
        assert!(u.iter().all(|&p| p == 128));
        assert!(v.iter().all(|&p| p == 128));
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
