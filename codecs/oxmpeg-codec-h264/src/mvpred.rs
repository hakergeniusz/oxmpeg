// H.264/AVC motion vector prediction.
//
// In H.264, motion vectors are differentially coded. The predicted MV is
// computed from neighboring blocks (A=left, B=top, C=top-right or top-left).
//
// Reference: ITU-T H.264 Section 8.4.1, FFmpeg libavcodec/h264_mvpred.h

// ---------------------------------------------------------------------------
// Median helper
// ---------------------------------------------------------------------------

/// Compute the median of three values.
///
/// Equivalent to FFmpeg's `mid_pred`: returns the value that is neither the
/// minimum nor the maximum.
#[inline(always)]
fn median(a: i16, b: i16, c: i16) -> i16 {
    let (a, b, c) = (a as i32, b as i32, c as i32);
    (a + b + c - a.min(b).min(c) - a.max(b).max(c)) as i16
}

// ---------------------------------------------------------------------------
// MV prediction
// ---------------------------------------------------------------------------

/// Compute the predicted motion vector from neighbors.
///
/// `mv_a`, `mv_b`, `mv_c`: motion vectors of neighbors A (left), B (top),
/// C (top-right or top-left).
/// `ref_a`, `ref_b`, `ref_c`: reference indices of neighbors (-1 = unavailable).
/// `ref_idx`: target reference index.
/// `a_avail`, `b_avail`, `c_avail`: whether each neighbor is available.
///
/// Returns the predicted MV `[mvp_x, mvp_y]`.
///
/// Reference: ITU-T H.264 Section 8.4.1.3, FFmpeg `pred_motion`.
#[allow(clippy::too_many_arguments)]
pub fn predict_mv(
    mv_a: [i16; 2],
    mv_b: [i16; 2],
    mv_c: [i16; 2],
    ref_a: i8,
    ref_b: i8,
    ref_c: i8,
    ref_idx: i8,
    a_avail: bool,
    b_avail: bool,
    c_avail: bool,
) -> [i16; 2] {
    // Effective values: unavailable neighbors use MV=[0,0], ref=-1
    let (eff_mv_a, eff_ref_a) = if a_avail { (mv_a, ref_a) } else { ([0, 0], -1) };
    let (eff_mv_b, eff_ref_b) = if b_avail { (mv_b, ref_b) } else { ([0, 0], -1) };
    let (eff_mv_c, eff_ref_c) = if c_avail { (mv_c, ref_c) } else { ([0, 0], -1) };

    // Count how many neighbors match the target reference index.
    let match_count =
        (eff_ref_a == ref_idx) as u8 + (eff_ref_b == ref_idx) as u8 + (eff_ref_c == ref_idx) as u8;

    if match_count > 1 {
        // Most common: multiple matches -> median
        [
            median(eff_mv_a[0], eff_mv_b[0], eff_mv_c[0]),
            median(eff_mv_a[1], eff_mv_b[1], eff_mv_c[1]),
        ]
    } else if match_count == 1 {
        // Exactly one neighbor matches -> use that neighbor's MV
        if eff_ref_a == ref_idx {
            eff_mv_a
        } else if eff_ref_b == ref_idx {
            eff_mv_b
        } else {
            eff_mv_c
        }
    } else {
        // No match: if only A is available (B and C both unavailable), use A.
        // Otherwise, use median.
        if !b_avail && !c_avail && a_avail {
            eff_mv_a
        } else {
            [
                median(eff_mv_a[0], eff_mv_b[0], eff_mv_c[0]),
                median(eff_mv_a[1], eff_mv_b[1], eff_mv_c[1]),
            ]
        }
    }
}

/// Directionally predicted MV for 16x8 partitions.
///
/// For the top partition (n=0), prefer B (top neighbor).
/// For the bottom partition (n=1), prefer A (left neighbor).
/// If the preferred neighbor doesn't match, fall back to general prediction.
///
/// Reference: FFmpeg `pred_16x8_motion`.
#[allow(clippy::too_many_arguments)]
pub fn predict_mv_16x8(
    mv_a: [i16; 2],
    mv_b: [i16; 2],
    mv_c: [i16; 2],
    ref_a: i8,
    ref_b: i8,
    ref_c: i8,
    ref_idx: i8,
    a_avail: bool,
    b_avail: bool,
    c_avail: bool,
    is_top: bool,
) -> [i16; 2] {
    if is_top {
        // Top partition: prefer B
        if b_avail && ref_b == ref_idx {
            return mv_b;
        }
    } else {
        // Bottom partition: prefer A
        if a_avail && ref_a == ref_idx {
            return mv_a;
        }
    }
    // Fallback to general prediction
    predict_mv(
        mv_a, mv_b, mv_c, ref_a, ref_b, ref_c, ref_idx, a_avail, b_avail, c_avail,
    )
}

/// Directionally predicted MV for 8x16 partitions.
///
/// For the left partition (n=0), prefer A (left neighbor).
/// For the right partition (n=1), prefer C (top-right/top-left neighbor).
/// If the preferred neighbor doesn't match, fall back to general prediction.
///
/// Reference: FFmpeg `pred_8x16_motion`.
#[allow(clippy::too_many_arguments)]
pub fn predict_mv_8x16(
    mv_a: [i16; 2],
    mv_b: [i16; 2],
    mv_c: [i16; 2],
    ref_a: i8,
    ref_b: i8,
    ref_c: i8,
    ref_idx: i8,
    a_avail: bool,
    b_avail: bool,
    c_avail: bool,
    is_left: bool,
) -> [i16; 2] {
    if is_left {
        // Left partition: prefer A
        if a_avail && ref_a == ref_idx {
            return mv_a;
        }
    } else {
        // Right partition: prefer C
        if c_avail && ref_c == ref_idx {
            return mv_c;
        }
    }
    // Fallback to general prediction
    predict_mv(
        mv_a, mv_b, mv_c, ref_a, ref_b, ref_c, ref_idx, a_avail, b_avail, c_avail,
    )
}

// ---------------------------------------------------------------------------
// P_SKIP motion vector
// ---------------------------------------------------------------------------

/// Compute the motion vector for a P_SKIP macroblock.
///
/// For P_SKIP: if A is unavailable or (ref_a == 0 && mv_a == [0,0]),
/// and B is unavailable or (ref_b == 0 && mv_b == [0,0]),
/// then MV = [0,0]. Otherwise, use median prediction with ref_idx = 0.
///
/// Reference: ITU-T H.264 Section 8.4.1.1, FFmpeg `pred_pskip_motion`.
pub fn predict_mv_skip(
    mv_a: [i16; 2],
    mv_b: [i16; 2],
    ref_a: i8,
    ref_b: i8,
    a_avail: bool,
    b_avail: bool,
) -> [i16; 2] {
    // If A is not available, MV = [0,0]
    if !a_avail {
        return [0, 0];
    }
    // If B is not available, MV = [0,0]
    if !b_avail {
        return [0, 0];
    }
    // If A is ref 0 with zero MV, and B is ref 0 with zero MV => [0,0]
    let a_zero = ref_a == 0 && mv_a == [0, 0];
    let b_zero = ref_b == 0 && mv_b == [0, 0];
    if a_zero || b_zero {
        return [0, 0];
    }

    // Otherwise, use median prediction with ref_idx=0.
    // For P_SKIP, C (top-right) neighbor is also needed but here we use the
    // simplified two-neighbor form. The caller should provide full neighbor
    // data and use predict_mv() for complete accuracy.
    // This matches the FFmpeg fast-path where both A and B have ref=0 and
    // non-zero MV: the median of (A, B, C) with ref=0.
    [median(mv_a[0], mv_b[0], 0), median(mv_a[1], mv_b[1], 0)]
}

/// Full P_SKIP motion vector prediction with three neighbors.
///
/// This is the complete version that takes the C neighbor (top-right or
/// top-left fallback) into account, matching FFmpeg's pred_pskip_motion.
#[allow(clippy::too_many_arguments)]
pub fn predict_mv_skip_full(
    mv_a: [i16; 2],
    mv_b: [i16; 2],
    mv_c: [i16; 2],
    ref_a: i8,
    ref_b: i8,
    ref_c: i8,
    a_avail: bool,
    b_avail: bool,
    c_avail: bool,
) -> [i16; 2] {
    // If A is not available or B is not available, MV = [0,0]
    if !a_avail || !b_avail {
        return [0, 0];
    }
    // If A or B is (ref=0, mv=[0,0]), MV = [0,0]
    if (ref_a == 0 && mv_a == [0, 0]) || (ref_b == 0 && mv_b == [0, 0]) {
        return [0, 0];
    }

    // Use general prediction with ref_idx=0
    predict_mv(
        mv_a, mv_b, mv_c, ref_a, ref_b, ref_c, 0, a_avail, b_avail, c_avail,
    )
}

// ---------------------------------------------------------------------------
// MvContext — neighbor lookup
// ---------------------------------------------------------------------------

/// Context for looking up neighbor MVs and reference indices.
///
/// Stores motion vectors and reference indices per 4x4 block for the current
/// frame, laid out as `[mb_addr * 16 + blk_idx]` where `blk_idx` is the
/// raster-scan index of the 4x4 block within a macroblock (0..16).
pub struct MvContext {
    /// Motion vectors per 4x4 block for the current frame (list 0).
    pub mv: Vec<[i16; 2]>,
    /// Reference indices per 4x4 block (list 0).
    pub ref_idx: Vec<i8>,
    /// Motion vectors per 4x4 block (list 1, for B-slices).
    pub mv_l1: Vec<[i16; 2]>,
    /// Reference indices per 4x4 block (list 1, for B-slices).
    pub ref_idx_l1: Vec<i8>,
    /// MB width in the current frame.
    pub mb_width: u32,
    /// MB height in the current frame.
    pub mb_height: u32,
    /// Current MB is field-coded (PAFF field picture or MBAFF field MB): the
    /// MB row above in the same field is two frame MB rows up, matching
    /// FFmpeg's `top_xy = mb_xy - (mb_stride << MB_FIELD(sl))`.
    pub field_top: bool,
    /// Per-MB field-coding flag recorded when the MB's blocks are written.
    /// Neighbour MVs are stored in their MB's own domain, so reading across a
    /// field/frame boundary needs FFmpeg's MAP_F2F vertical rescale
    /// (h264_mvpred.h:917-927): field MBs count half the frame rows.
    pub mb_field: Vec<bool>,
    /// FFmpeg `FRAME_MBAFF(h)`: frame picture with macroblock-adaptive
    /// field/frame coding. Pure PAFF field pictures and progressive pictures
    /// are false.
    pub is_mbaff: bool,
    /// Raw (own-domain) reference index per 4x4 block, mirroring FFmpeg's
    /// `ref_cache` before MAP_F2F: field-domain for field-coded MBAFF MBs,
    /// frame-domain otherwise. `ref_idx` keeps the frame-domain value used by
    /// motion compensation and the colocated picture.
    ref_raw_l0: Vec<i8>,
    /// Raw reference index per 4x4 block, list 1.
    ref_raw_l1: Vec<i8>,
}

/// Map a 4x4 block index (0..16, raster scan of 4x4 sub-blocks within MB)
/// to (blk_x, blk_y) within the MB, where each unit is one 4x4 block.
///
/// The layout matches H.264's raster scan order within a macroblock:
///   0  1  2  3
///   4  5  6  7
///   8  9 10 11
///  12 13 14 15
#[inline(always)]
pub fn blk_idx_to_xy(blk_idx: usize) -> (u32, u32) {
    let blk_x = (blk_idx % 4) as u32;
    let blk_y = (blk_idx / 4) as u32;
    (blk_x, blk_y)
}

impl MvContext {
    /// Clear per-MB neighbour state at the start of a slice decode.
    ///
    /// FFmpeg's picture-level caches start as PART_NOT_AVAILABLE for every
    /// block of a picture, so a block that has not been decoded yet can never
    /// be mistaken for a decoded neighbour. Without this, values from an
    /// earlier picture leak into the prediction of the current one.
    pub fn reset(&mut self) {
        self.mv.fill([0, 0]);
        self.mv_l1.fill([0, 0]);
        self.ref_idx.fill(Self::PART_NOT_AVAILABLE);
        self.ref_idx_l1.fill(Self::PART_NOT_AVAILABLE);
        self.ref_raw_l0.fill(Self::PART_NOT_AVAILABLE);
        self.ref_raw_l1.fill(Self::PART_NOT_AVAILABLE);
        self.mb_field.fill(false);
    }

    /// Create a new MvContext for a frame of the given MB dimensions.
    /// Sentinel for "block not yet decoded" (matches FFmpeg's PART_NOT_AVAILABLE = -2).
    /// Distinguishes from ref=-1 which means "list not used" (LIST_NOT_USED).
    pub const PART_NOT_AVAILABLE: i8 = -2;

    pub fn new(mb_width: u32, mb_height: u32) -> Self {
        let total_blocks = (mb_width * mb_height * 16) as usize;
        Self {
            mv: vec![[0i16; 2]; total_blocks],
            ref_idx: vec![Self::PART_NOT_AVAILABLE; total_blocks],
            mv_l1: vec![[0i16; 2]; total_blocks],
            ref_idx_l1: vec![Self::PART_NOT_AVAILABLE; total_blocks],
            mb_width,
            mb_height,
            field_top: false,
            mb_field: vec![false; (mb_width * mb_height) as usize],
            is_mbaff: false,
            ref_raw_l0: vec![Self::PART_NOT_AVAILABLE; total_blocks],
            ref_raw_l1: vec![Self::PART_NOT_AVAILABLE; total_blocks],
        }
    }

    /// Linear index for a 4x4 block at (mb_x, mb_y, blk_idx).
    #[inline(always)]
    fn linear_idx(&self, mb_x: u32, mb_y: u32, blk_idx: usize) -> usize {
        let mb_addr = (mb_y * self.mb_width + mb_x) as usize;
        mb_addr * 16 + blk_idx
    }

    /// Get the MV and ref_idx for a 4x4 block at (mb_x, mb_y, blk_idx) (list 0).
    pub fn get(&self, mb_x: u32, mb_y: u32, blk_idx: usize) -> ([i16; 2], i8) {
        let idx = self.linear_idx(mb_x, mb_y, blk_idx);
        (self.mv[idx], self.ref_idx[idx])
    }

    /// Get the L1 MV and ref_idx for a 4x4 block.
    pub fn get_l1(&self, mb_x: u32, mb_y: u32, blk_idx: usize) -> ([i16; 2], i8) {
        let idx = self.linear_idx(mb_x, mb_y, blk_idx);
        (self.mv_l1[idx], self.ref_idx_l1[idx])
    }

    /// Get the MV and ref_idx for a 4x4 block from list `list` (0 = L0, 1 = L1).
    #[inline(always)]
    fn get_for_list(&self, mb_x: u32, mb_y: u32, blk_idx: usize, list: u8) -> ([i16; 2], i8) {
        let idx = self.linear_idx(mb_x, mb_y, blk_idx);
        let (mv, raw) = if list == 0 {
            (self.mv[idx], self.ref_raw_l0[idx])
        } else {
            (self.mv_l1[idx], self.ref_raw_l1[idx])
        };
        let nb_idx = (mb_y * self.mb_width + mb_x) as usize;
        let nb_field = self.mb_field.get(nb_idx).copied().unwrap_or(false);
        self.map_f2f(nb_field, mv, raw)
    }

    /// Convert a neighbour's reference index and MV into the current MB's
    /// domain, exactly like FFmpeg's MAP_F2F (h264_mvpred.h:919-938).
    ///
    /// In an MBAFF picture a field-coded MB numbers references per field
    /// while a frame-coded MB numbers them per frame, so crossing the
    /// boundary doubles (current field) or halves (current frame) the index
    /// and rescales the vertical MV. FFmpeg only maps entries whose
    /// `ref_cache` is >= 0: `PART_NOT_AVAILABLE` and `LIST_NOT_USED` keep
    /// their zero MV. `FRAME_MBAFF` gates the whole remap.
    #[inline]
    fn map_f2f(&self, nb_field: bool, mv: [i16; 2], raw_ref: i8) -> ([i16; 2], i8) {
        if !self.is_mbaff || nb_field == self.field_top || raw_ref < 0 {
            return (mv, raw_ref);
        }
        let mut out = mv;
        let mut r = raw_ref;
        if self.field_top {
            out[1] /= 2;
            r = r.wrapping_mul(2);
        } else {
            out[1] = out[1].wrapping_mul(2);
            r >>= 1;
        }
        (out, r)
    }

    /// Raw (own-domain) list-0 reference index of a 4x4 block.
    pub fn raw_ref_l0(&self, block_idx: usize) -> i8 {
        self.ref_raw_l0[block_idx]
    }

    /// Raw (own-domain) list-1 reference index of a 4x4 block.
    pub fn raw_ref_l1(&self, block_idx: usize) -> i8 {
        self.ref_raw_l1[block_idx]
    }

    /// Raw (own-domain) reference index of a 4x4 block, list 0.
    ///
    /// This is FFmpeg's `ref_cache` value before MAP_F2F: field-domain for
    /// field-coded MBAFF MBs, frame-domain otherwise. FFmpeg writes exactly
    /// these values to `ref_index` (`write_back_motion_list`), which direct
    /// prediction reads back through `l1ref0`/`l1ref1`.
    pub fn raw_l0(&self, mb_x: u32, mb_y: u32, blk_idx: usize) -> i8 {
        self.ref_raw_l0[self.linear_idx(mb_x, mb_y, blk_idx)]
    }

    /// Raw (own-domain) reference index of a 4x4 block, list 1.
    pub fn raw_l1(&self, mb_x: u32, mb_y: u32, blk_idx: usize) -> i8 {
        self.ref_raw_l1[self.linear_idx(mb_x, mb_y, blk_idx)]
    }

    /// Debug: trace the raw per-4x4 MV and reference index of one MB.
    pub fn trace_mb_raw(&self, mb_x: u32, mb_y: u32, poc: i32) {
        let base = self.linear_idx(mb_x, mb_y, 0);
        for blk in 0..16usize {
            let idx = base + blk;
            tracing::trace!(
                mb_x,
                mb_y,
                blk,
                poc,
                ref_raw = self.ref_raw_l0[idx],
                ref_frame = self.ref_idx[idx],
                mv_x = self.mv[idx][0],
                mv_y = self.mv[idx][1],
                ref_raw_l1 = self.ref_raw_l1[idx],
                ref_frame_l1 = self.ref_idx_l1[idx],
                mv_x_l1 = self.mv_l1[idx][0],
                mv_y_l1 = self.mv_l1[idx][1],
                "MVBLK"
            );
        }
    }

    /// Set the MV and ref_idx for a 4x4 block (list 0).
    ///
    /// Stores the frame-domain index for both the reference and the raw
    /// (prediction-domain) value; callers that know the raw MBAFF field index
    /// use [`Self::set_raw`] instead.
    pub fn set(&mut self, mb_x: u32, mb_y: u32, blk_idx: usize, mv: [i16; 2], ref_idx: i8) {
        self.set_raw(mb_x, mb_y, blk_idx, mv, ref_idx, ref_idx);
    }

    /// Set the MV, frame-domain ref_idx and raw (own-domain) ref_idx for a
    /// 4x4 block (list 0). The raw value feeds FFmpeg-style MAP_F2F neighbour
    /// mapping; for frame-coded MBs it equals the frame index.
    pub fn set_raw(
        &mut self,
        mb_x: u32,
        mb_y: u32,
        blk_idx: usize,
        mv: [i16; 2],
        ref_idx: i8,
        ref_raw: i8,
    ) {
        let idx = self.linear_idx(mb_x, mb_y, blk_idx);
        self.mv[idx] = mv;
        self.ref_idx[idx] = ref_idx;
        self.ref_raw_l0[idx] = ref_raw;
        self.mb_field[(mb_y * self.mb_width + mb_x) as usize] = self.field_top;
    }

    /// Set the MV and ref_idx for a 4x4 block (list 1).
    pub fn set_l1(&mut self, mb_x: u32, mb_y: u32, blk_idx: usize, mv: [i16; 2], ref_idx: i8) {
        self.set_l1_raw(mb_x, mb_y, blk_idx, mv, ref_idx, ref_idx);
    }

    /// Set the MV, frame-domain ref_idx and raw ref_idx for a 4x4 block
    /// (list 1).
    pub fn set_l1_raw(
        &mut self,
        mb_x: u32,
        mb_y: u32,
        blk_idx: usize,
        mv: [i16; 2],
        ref_idx: i8,
        ref_raw: i8,
    ) {
        let idx = self.linear_idx(mb_x, mb_y, blk_idx);
        self.mv_l1[idx] = mv;
        self.ref_idx_l1[idx] = ref_idx;
        self.ref_raw_l1[idx] = ref_raw;
        self.mb_field[(mb_y * self.mb_width + mb_x) as usize] = self.field_top;
    }

    /// Get neighbor A (left) for a block at position (blk_x, blk_y) within
    /// MB (mb_x, mb_y).
    ///
    /// Returns `None` if the neighbor is outside the picture.
    pub fn neighbor_a(
        &self,
        mb_x: u32,
        mb_y: u32,
        blk_x: u32,
        blk_y: u32,
    ) -> Option<([i16; 2], i8)> {
        if blk_x > 0 {
            // Within the same MB
            let blk_idx = ((blk_x - 1) + blk_y * 4) as usize;
            Some(self.get(mb_x, mb_y, blk_idx))
        } else if mb_x > 0 {
            // Left MB, rightmost column (blk_x=3)
            let blk_idx = (3 + blk_y * 4) as usize;
            Some(self.get(mb_x - 1, mb_y, blk_idx))
        } else {
            None
        }
    }

    /// Get neighbor B (top) for a block at position (blk_x, blk_y) within
    /// MB (mb_x, mb_y).
    ///
    /// Returns `None` if the neighbor is outside the picture.
    pub fn neighbor_b(
        &self,
        mb_x: u32,
        mb_y: u32,
        blk_x: u32,
        blk_y: u32,
    ) -> Option<([i16; 2], i8)> {
        if blk_y > 0 {
            // Within the same MB
            let blk_idx = (blk_x + (blk_y - 1) * 4) as usize;
            Some(self.get(mb_x, mb_y, blk_idx))
        } else if mb_y > 0 {
            // Above MB, bottom row (blk_y=3)
            let blk_idx = (blk_x + 3 * 4) as usize;
            Some(self.get(mb_x, mb_y - 1, blk_idx))
        } else {
            None
        }
    }

    /// Get neighbor C (top-right, falling back to top-left D).
    ///
    /// C is the block at (blk_x + part_width, blk_y - 1). C is only
    /// available if the block has already been decoded, i.e. it belongs to
    /// a macroblock in a previous row, or the same row to the left/same MB.
    /// Same-row MBs to the right (mb_x + 1, mb_y, …) are NOT yet decoded
    /// and must be treated as PART_NOT_AVAILABLE → fall back to D.
    ///
    /// `part_width` is the width of the partition in 4x4 block units
    /// (1 for 4-wide, 2 for 8-wide, 4 for 16-wide).
    ///
    /// Returns `None` if neither C nor D is available.
    ///
    /// Reference: ITU-T H.264 8.4.1.2.1, FFmpeg fill_decode_caches
    pub fn neighbor_c(
        &self,
        mb_x: u32,
        mb_y: u32,
        blk_x: u32,
        blk_y: u32,
        part_width: u32,
    ) -> Option<([i16; 2], i8)> {
        // Try top-right (C)
        let cr_x = blk_x + part_width;
        let cr_y = blk_y.wrapping_sub(1); // u32::MAX when blk_y==0 → wraps to -1 in i32

        // Compute absolute block coordinates to determine whether C is in a
        // decoded (past) macroblock.  cr_y wraps to u32::MAX when blk_y=0,
        // which becomes -1 in i32 arithmetic → targets the row above (OK).
        let abs_cr_x = mb_x as i32 * 4 + cr_x as i32;
        let abs_cr_y = mb_y as i32 * 4 + cr_y as i32;

        // C is in a "future" (not-yet-decoded) macroblock when its row is the
        // same as the current MB and it is to the right (target_mb_x > mb_x),
        // or when it is in a future row.  In those cases fall through to D.
        let (c_is_past, c_is_same_mb) = if abs_cr_x >= 0 && abs_cr_y >= 0 {
            let target_mb_x = (abs_cr_x as u32) / 4;
            let target_mb_y = (abs_cr_y as u32) / 4;
            let past = target_mb_y < mb_y || (target_mb_y == mb_y && target_mb_x <= mb_x);
            let same = target_mb_y == mb_y && target_mb_x == mb_x;
            (past, same)
        } else {
            // Negative coordinates → out of picture → try_get_neighbor will return None.
            // The bounds check is handled there; mark as "past" so we attempt the lookup.
            (true, false)
        };

        if c_is_past && let Some(result) = self.try_get_neighbor(mb_x, mb_y, cr_x, cr_y) {
            // If C is within the current MB and ref == PART_NOT_AVAILABLE (-2),
            // the target 4x4 block has not been decoded yet. Fall back to D.
            // ref=-1 (LIST_NOT_USED) means the block IS decoded but doesn't use
            // this list — this is a valid neighbor (matching FFmpeg's
            // PART_NOT_AVAILABLE vs LIST_NOT_USED distinction).
            if !c_is_same_mb || result.1 != Self::PART_NOT_AVAILABLE {
                return Some(result);
            }
            // Same MB + PART_NOT_AVAILABLE → fall through to D
        }

        // Fall back to top-left (D)
        let dl_x = blk_x.wrapping_sub(1);
        let dl_y = blk_y.wrapping_sub(1);
        self.try_get_neighbor(mb_x, mb_y, dl_x, dl_y)
    }

    /// Simplified neighbor C lookup for 16x16 partitions.
    ///
    /// For a 16x16 partition, the top-right neighbor is the bottom-left 4x4
    /// block of the MB above-right. If that MB doesn't exist, falls back
    /// to the bottom-right 4x4 block of the MB above-left.
    pub fn neighbor_c_16x16(&self, mb_x: u32, mb_y: u32) -> Option<([i16; 2], i8)> {
        self.neighbor_c(mb_x, mb_y, 0, 0, 4)
    }

    /// Try to get a 4x4 block at absolute position (blk_x, blk_y) relative
    /// to MB (mb_x, mb_y), handling cross-MB boundaries.
    ///
    /// blk_x and blk_y may be negative (via wrapping) or >= 4.
    fn try_get_neighbor(
        &self,
        mb_x: u32,
        mb_y: u32,
        blk_x: u32,
        blk_y: u32,
    ) -> Option<([i16; 2], i8)> {
        self.try_get_neighbor_list(mb_x, mb_y, blk_x, blk_y, 0)
    }

    /// Like `try_get_neighbor` but reads from the given list (0 = L0, 1 = L1).
    fn try_get_neighbor_list(
        &self,
        mb_x: u32,
        mb_y: u32,
        blk_x: u32,
        blk_y: u32,
        list: u8,
    ) -> Option<([i16; 2], i8)> {
        // Use signed arithmetic to handle wrapping (negative) block coordinates
        let abs_blk_x = mb_x as i32 * 4 + blk_x as i32;
        let abs_blk_y = mb_y as i32 * 4 + blk_y as i32;

        // Check bounds (wrapping u32 values become large positive i32 which is > max)
        if abs_blk_x < 0
            || abs_blk_y < 0
            || abs_blk_x >= self.mb_width as i32 * 4
            || abs_blk_y >= self.mb_height as i32 * 4
        {
            return None;
        }
        let abs_blk_x = abs_blk_x as u32;
        let abs_blk_y = abs_blk_y as u32;

        let target_mb_x = abs_blk_x / 4;
        let target_mb_y = abs_blk_y / 4;
        let target_blk_x = abs_blk_x % 4;
        let target_blk_y = abs_blk_y % 4;
        let blk_idx = (target_blk_x + target_blk_y * 4) as usize;

        Some(self.get_for_list(target_mb_x, target_mb_y, blk_idx, list))
    }

    /// Get neighbors A, B, C for a partition starting at 4x4 block (blk_x, blk_y)
    /// within MB (mb_x, mb_y), with partition width `part_width` in 4x4 units.
    ///
    /// Returns (mv_a, ref_a, a_avail, mv_b, ref_b, b_avail, mv_c, ref_c, c_avail).
    pub fn get_neighbors(
        &self,
        mb_x: u32,
        mb_y: u32,
        blk_x: u32,
        blk_y: u32,
        part_width: u32,
    ) -> NeighborInfo {
        self.get_neighbors_impl(mb_x, mb_y, blk_x, blk_y, part_width, None, 0, 0)
    }

    /// Get neighbors for a specific list (0 = L0, 1 = L1).
    /// List 1 reads from mv_l1/ref_idx_l1 arrays.
    #[allow(clippy::too_many_arguments)]
    pub fn get_neighbors_list(
        &self,
        mb_x: u32,
        mb_y: u32,
        blk_x: u32,
        blk_y: u32,
        part_width: u32,
        slice_table: Option<&[u16]>,
        current_slice: u16,
        list: u8,
    ) -> NeighborInfo {
        self.get_neighbors_impl(
            mb_x,
            mb_y,
            blk_x,
            blk_y,
            part_width,
            slice_table,
            current_slice,
            list,
        )
    }

    /// Like `get_neighbors` but with slice-boundary awareness.
    /// If `slice_table` is Some, neighbors from different slices are unavailable.
    #[allow(clippy::too_many_arguments)] // slice-awareness needs both table + current_slice
    pub fn get_neighbors_slice(
        &self,
        mb_x: u32,
        mb_y: u32,
        blk_x: u32,
        blk_y: u32,
        part_width: u32,
        slice_table: Option<&[u16]>,
        current_slice: u16,
    ) -> NeighborInfo {
        self.get_neighbors_impl(
            mb_x,
            mb_y,
            blk_x,
            blk_y,
            part_width,
            slice_table,
            current_slice,
            0,
        )
    }

    /// FFmpeg `fetch_diagonal_mv()` MBAFF remap of the diagonal neighbour
    /// (SET_DIAG_MV, h264_mvpred.h:182-193).
    ///
    /// Used only when the plain top-right slot is PART_NOT_AVAILABLE. When the
    /// left pair differs in field/frame coding from the current MB, FFmpeg
    /// derives the diagonal MV and reference from the MB below the remapped
    /// left MB (frame current / field left) or from the left MB itself with a
    /// field MV rescale (field current / frame left), instead of the usual
    /// top-left fallback.
    #[allow(clippy::too_many_arguments)]
    fn diag_mbaff_remap(
        &self,
        mb_y: u32,
        blk_x: u32,
        blk_y: u32,
        list: u8,
        left_top: Option<usize>,
        left_bot: Option<usize>,
        left_available: bool,
    ) -> Option<([i16; 2], i8)> {
        if !self.is_mbaff || blk_x != 0 || blk_y < 1 || !left_available {
            return None;
        }
        let mb_stride = self.mb_width as usize;
        let mb_count = mb_stride * self.mb_height as usize;
        let left_top = left_top?;
        // IS_INTERLACED(left_type[0]): field flag of the remapped left MB.
        let left_type_field = self.mb_field.get(left_top).copied().unwrap_or(false);
        let (xy, y4) = if !self.field_top && left_type_field {
            // !MB_FIELD && IS_INTERLACED(left_type[0])
            (left_top + mb_stride, (mb_y & 1) * 2 + u32::from(blk_y == 3))
        } else if self.field_top && !left_type_field {
            // MB_FIELD && !IS_INTERLACED(left_type[0]); i >= 36 selects LBOT.
            let left_xy = if blk_y == 3 { left_bot? } else { left_top };
            (left_xy, if blk_y & 1 == 1 { 1 } else { 3 })
        } else {
            return None;
        };
        if xy >= mb_count {
            return None;
        }
        let base = xy * 16;
        let idx = base + 3 + y4 as usize * 4;
        let (mv, raw) = if list == 0 {
            (self.mv[idx], self.ref_raw_l0[idx])
        } else {
            (self.mv_l1[idx], self.ref_raw_l1[idx])
        };
        if raw < 0 {
            // FFmpeg: !USES_LIST(mb_type, list) -> LIST_NOT_USED, zero MV.
            return Some(([0, 0], -1));
        }
        // FFmpeg reads ref_index[4 * xy + 1 + (y4 & ~1)]: the 8x8 index is 1
        // or 3, whose top-left 4x4 block is 2 or 10.
        let k8 = 1 + (y4 & !1) as usize;
        let ref_idx = base + 8 * (k8 >> 1) + 2 * (k8 & 1);
        let r = if list == 0 {
            self.ref_raw_l0[ref_idx]
        } else {
            self.ref_raw_l1[ref_idx]
        };
        Some(if !self.field_top {
            // MV_OP = *2, REF_OP = >>1
            ([mv[0], mv[1].wrapping_mul(2)], r >> 1)
        } else {
            // MV_OP = /2, REF_OP = *2
            ([mv[0], mv[1] / 2], r.wrapping_mul(2))
        })
    }

    /// Unified neighbor lookup for both L0 and L1.
    ///
    /// `list` selects which MV/ref_idx arrays to read: 0 = L0, 1 = L1.
    /// If `slice_table` is Some, neighbors from different slices are unavailable.
    #[allow(clippy::too_many_arguments)]
    fn get_neighbors_impl(
        &self,
        mb_x: u32,
        mb_y: u32,
        blk_x: u32,
        blk_y: u32,
        part_width: u32,
        slice_table: Option<&[u16]>,
        current_slice: u16,
        list: u8,
    ) -> NeighborInfo {
        let mb_idx = (mb_y * self.mb_width + mb_x) as usize;
        let mb_stride = self.mb_width as usize;
        let mb_count = mb_stride * self.mb_height as usize;

        let avail = |idx: Option<usize>| -> Option<usize> {
            let i = idx?;
            if i >= mb_count {
                return None;
            }
            match slice_table {
                None => Some(i),
                Some(st) => (st.get(i).copied() == Some(current_slice)).then_some(i),
            }
        };

        // --- Left neighbours and left block remap (fill_decode_neighbors) ---
        // FFmpeg h264_mvpred.h:509-540. In MBAFF the left pair may be
        // addressed as a whole pair or split per field, and the 4x4 block
        // rows of the left MB are remapped by left_block_options[].
        let mut left_top = (mb_x > 0).then(|| mb_idx - 1);
        let mut left_bot = left_top;
        let mut left_block: [usize; 4] = [0, 1, 2, 3];
        let left_field = left_top
            .and_then(|i| self.mb_field.get(i).copied())
            .unwrap_or(false);
        if self.is_mbaff && mb_x > 0 {
            let curr_field = self.field_top;
            if mb_y & 1 == 1 {
                if left_field != curr_field {
                    let top_of_left = (mb_idx > mb_stride).then(|| mb_idx - mb_stride - 1);
                    left_top = top_of_left;
                    left_bot = top_of_left;
                    if curr_field {
                        left_bot = top_of_left.map(|i| i + mb_stride);
                        left_block = [0, 2, 0, 2]; // left_block_options[3]
                    } else {
                        left_block = [2, 2, 3, 3]; // left_block_options[1]
                    }
                }
            } else if left_field != curr_field {
                if curr_field {
                    left_bot = Some(mb_idx - 1 + mb_stride);
                    left_block = [0, 2, 0, 2]; // left_block_options[3]
                } else {
                    left_block = [0, 0, 1, 1]; // left_block_options[2]
                }
            }
        }

        // --- Top, top-right and top-left neighbours ---
        // top_xy = mb_xy - (mb_stride << MB_FIELD(sl)); a field MB at the top
        // of an MBAFF pair shifts down when the pair above is frame coded.
        let top_base = mb_idx as isize - ((mb_stride as isize) << (self.field_top as isize));
        let mut top_xy = top_base;
        let mut topleft_xy = top_base - 1;
        let mut topright_xy = top_base + 1;
        let mut topleft_partition = -1isize;
        if self.is_mbaff {
            if mb_y & 1 == 1 && left_field != self.field_top && !self.field_top {
                topleft_xy += mb_stride as isize;
                topleft_partition = 0;
            }
            if self.field_top && mb_y & 1 == 0 {
                let is_field_mb = |idx: isize| -> bool {
                    idx >= 0
                        && (idx as usize) < mb_count
                        && self.mb_field.get(idx as usize).copied().unwrap_or(false)
                };
                if top_xy >= 0 && !is_field_mb(top_xy) {
                    top_xy += mb_stride as isize;
                }
                if topright_xy >= 0 && !is_field_mb(topright_xy) {
                    topright_xy += mb_stride as isize;
                }
                if topleft_xy >= 0 && !is_field_mb(topleft_xy) {
                    topleft_xy += mb_stride as isize;
                }
            }
        }

        // Logical cache position: (col, row), row -1 = MB row above, rows
        // 0..3 = current MB, col -1 = left column, col 4 = top-right corner
        // (FFmpeg scan8 layout). Neighbour reads go through get_for_list,
        // which applies MAP_F2F.
        let cache_at = |col: i32, row: i32| -> Option<([i16; 2], i8)> {
            if row >= 0 {
                if row >= 4 {
                    return None;
                }
                if (0..4).contains(&col) {
                    // Already-decoded block of the current MB: same domain,
                    // no MAP_F2F.
                    let blk = (col + row * 4) as usize;
                    let idx = mb_idx * 16 + blk;
                    let raw = if list == 0 {
                        self.ref_raw_l0[idx]
                    } else {
                        self.ref_raw_l1[idx]
                    };
                    if raw == Self::PART_NOT_AVAILABLE {
                        return None;
                    }
                    let mv = if list == 0 {
                        self.mv[idx]
                    } else {
                        self.mv_l1[idx]
                    };
                    return Some((mv, raw));
                }
                if col == -1 {
                    let r = row as usize;
                    let si = avail(if r < 2 { left_top } else { left_bot })?;
                    let blk = 3 + 4 * left_block[r];
                    return Some(self.get_for_list(
                        (si % mb_stride) as u32,
                        (si / mb_stride) as u32,
                        blk,
                        list,
                    ));
                }
                // Same-row MB to the right has not been decoded yet.
                return None;
            }
            if row == -1 {
                if col == -1 {
                    // No left padding column: x==0 has no top-left MB.
                    if mb_x == 0 {
                        return None;
                    }
                    let si = avail((topleft_xy >= 0).then_some(topleft_xy as usize))?;
                    let blk = if topleft_partition == 0 { 7 } else { 15 };
                    return Some(self.get_for_list(
                        (si % mb_stride) as u32,
                        (si / mb_stride) as u32,
                        blk,
                        list,
                    ));
                }
                if (0..4).contains(&col) {
                    let si = avail((top_xy >= 0).then_some(top_xy as usize))?;
                    return Some(self.get_for_list(
                        (si % mb_stride) as u32,
                        (si / mb_stride) as u32,
                        (col + 12) as usize,
                        list,
                    ));
                }
                if col == 4 {
                    // No right padding column: last column has no top-right MB.
                    if mb_x + 1 >= self.mb_width {
                        return None;
                    }
                    let si = avail((topright_xy >= 0).then_some(topright_xy as usize))?;
                    return Some(self.get_for_list(
                        (si % mb_stride) as u32,
                        (si / mb_stride) as u32,
                        12,
                        list,
                    ));
                }
            }
            None
        };

        let (mv_a, ref_a, a_avail) = match cache_at(blk_x as i32 - 1, blk_y as i32) {
            Some((mv, r)) => (mv, r, true),
            None => ([0, 0], -1, false),
        };

        let (mv_b, ref_b, b_avail) = match cache_at(blk_x as i32, blk_y as i32 - 1) {
            Some((mv, r)) => (mv, r, true),
            None => ([0, 0], -1, false),
        };

        // C = top-right (blk_x + part_width, blk_y - 1); if that slot is
        // PART_NOT_AVAILABLE, fall back to D = top-left
        // (fetch_diagonal_mv, h264_mvpred.h:196-215).
        let c_slot = cache_at(blk_x as i32 + part_width as i32, blk_y as i32 - 1);
        let c_slot = c_slot.filter(|&(_, r)| r != Self::PART_NOT_AVAILABLE);
        let (mv_c, ref_c, c_avail) = match c_slot {
            Some((mv, r)) => (mv, r, true),
            None => match self.diag_mbaff_remap(
                mb_y,
                blk_x,
                blk_y,
                list,
                left_top,
                left_bot,
                matches!(cache_at(-1, 0), Some((_, r)) if r != Self::PART_NOT_AVAILABLE),
            ) {
                Some((mv, r)) => (mv, r, true),
                None => match cache_at(blk_x as i32 - 1, blk_y as i32 - 1) {
                    Some((mv, r)) => (mv, r, true),
                    None => ([0, 0], -1, false),
                },
            },
        };

        NeighborInfo {
            mv_a,
            ref_a,
            a_avail,
            mv_b,
            ref_b,
            b_avail,
            mv_c,
            ref_c,
            c_avail,
        }
    }
}

/// Neighbor information for MV prediction.
#[derive(Debug, Clone, Copy)]
pub struct NeighborInfo {
    pub mv_a: [i16; 2],
    pub ref_a: i8,
    pub a_avail: bool,
    pub mv_b: [i16; 2],
    pub ref_b: i8,
    pub b_avail: bool,
    pub mv_c: [i16; 2],
    pub ref_c: i8,
    pub c_avail: bool,
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_median() {
        assert_eq!(median(1, 5, 3), 3);
        assert_eq!(median(5, 1, 3), 3);
        assert_eq!(median(3, 5, 1), 3);
        assert_eq!(median(2, 2, 2), 2);
        assert_eq!(median(-5, 0, 10), 0);
        assert_eq!(median(0, 0, 0), 0);
    }

    #[test]
    fn test_median_prediction_basic() {
        // Three neighbors with different refs; ref_idx matches none -> median
        let mv = predict_mv(
            [1, 2], // A
            [5, 6], // B
            [3, 4], // C
            1,
            2,
            3, // ref_a, ref_b, ref_c
            0, // ref_idx (matches none)
            true,
            true,
            true,
        );
        assert_eq!(mv, [3, 4]); // median([1,5,3], [2,6,4]) = [3, 4]
    }

    #[test]
    fn test_single_match_uses_matching_neighbor() {
        // Only A matches ref_idx=1
        let mv = predict_mv(
            [10, 20], // A
            [30, 40], // B
            [50, 60], // C
            1,
            2,
            3, // only ref_a==1 matches
            1, // ref_idx
            true,
            true,
            true,
        );
        assert_eq!(mv, [10, 20]);

        // Only B matches ref_idx=2
        let mv = predict_mv(
            [10, 20], // A
            [30, 40], // B
            [50, 60], // C
            1,
            2,
            3, // only ref_b==2 matches
            2, // ref_idx
            true,
            true,
            true,
        );
        assert_eq!(mv, [30, 40]);

        // Only C matches ref_idx=3
        let mv = predict_mv(
            [10, 20], // A
            [30, 40], // B
            [50, 60], // C
            1,
            2,
            3, // only ref_c==3 matches
            3, // ref_idx
            true,
            true,
            true,
        );
        assert_eq!(mv, [50, 60]);
    }

    #[test]
    fn test_only_a_available() {
        // Only A available, no match -> use A
        let mv = predict_mv([7, 8], [0, 0], [0, 0], 5, -1, -1, 0, true, false, false);
        assert_eq!(mv, [7, 8]);
    }

    #[test]
    fn test_no_neighbors_available() {
        // No neighbors available -> [0, 0]
        let mv = predict_mv([0, 0], [0, 0], [0, 0], -1, -1, -1, 0, false, false, false);
        assert_eq!(mv, [0, 0]);
    }

    #[test]
    fn test_predict_mv_skip_zero_case() {
        // A unavailable -> [0, 0]
        let mv = predict_mv_skip([0, 0], [0, 0], -1, -1, false, false);
        assert_eq!(mv, [0, 0]);

        // B unavailable -> [0, 0]
        let mv = predict_mv_skip([5, 6], [0, 0], 0, -1, true, false);
        assert_eq!(mv, [0, 0]);

        // A is (ref=0, mv=[0,0]) -> [0, 0]
        let mv = predict_mv_skip([0, 0], [3, 4], 0, 0, true, true);
        assert_eq!(mv, [0, 0]);

        // B is (ref=0, mv=[0,0]) -> [0, 0]
        let mv = predict_mv_skip([3, 4], [0, 0], 0, 0, true, true);
        assert_eq!(mv, [0, 0]);
    }

    #[test]
    fn test_predict_mv_skip_nonzero() {
        // Both A and B have non-zero ref or MV -> use median with C=[0,0]
        let mv = predict_mv_skip([4, 6], [2, 8], 0, 0, true, true);
        // median(4,2,0)=2, median(6,8,0)=6
        assert_eq!(mv, [2, 6]);
    }

    #[test]
    fn test_predict_mv_16x8_top_prefers_b() {
        // Top partition: B matches -> use B
        let mv = predict_mv_16x8([1, 1], [5, 5], [3, 3], 0, 0, 0, 0, true, true, true, true);
        assert_eq!(mv, [5, 5]);
    }

    #[test]
    fn test_predict_mv_16x8_bottom_prefers_a() {
        // Bottom partition: A matches -> use A
        let mv = predict_mv_16x8([1, 1], [5, 5], [3, 3], 0, 0, 0, 0, true, true, true, false);
        assert_eq!(mv, [1, 1]);
    }

    #[test]
    fn test_predict_mv_8x16_left_prefers_a() {
        // Left partition: A matches -> use A
        let mv = predict_mv_8x16([1, 1], [5, 5], [3, 3], 0, 0, 0, 0, true, true, true, true);
        assert_eq!(mv, [1, 1]);
    }

    #[test]
    fn test_predict_mv_8x16_right_prefers_c() {
        // Right partition: C matches -> use C
        let mv = predict_mv_8x16([1, 1], [5, 5], [3, 3], 0, 0, 0, 0, true, true, true, false);
        assert_eq!(mv, [3, 3]);
    }

    #[test]
    fn test_mv_context_basic() {
        let mut ctx = MvContext::new(2, 2);

        // Set MV for MB (0,0), block 0
        ctx.set(0, 0, 0, [10, 20], 0);
        let (mv, r) = ctx.get(0, 0, 0);
        assert_eq!(mv, [10, 20]);
        assert_eq!(r, 0);

        // Default values (PART_NOT_AVAILABLE = -2 for uninitialized blocks)
        let (mv, r) = ctx.get(1, 1, 15);
        assert_eq!(mv, [0, 0]);
        assert_eq!(r, MvContext::PART_NOT_AVAILABLE);
    }

    #[test]
    fn test_neighbor_a_within_mb() {
        let mut ctx = MvContext::new(2, 2);
        ctx.set(0, 0, 0, [5, 6], 1);

        // Block 1 (blk_x=1, blk_y=0) should find block 0 (blk_x=0) as left neighbor
        let result = ctx.neighbor_a(0, 0, 1, 0);
        assert_eq!(result, Some(([5, 6], 1)));
    }

    #[test]
    fn test_neighbor_a_cross_mb() {
        let mut ctx = MvContext::new(2, 2);
        // Set right column of MB (0,0): blocks 3, 7, 11, 15
        ctx.set(0, 0, 3, [10, 11], 0);

        // Block 0 (blk_x=0, blk_y=0) of MB (1,0) should find block 3 of MB (0,0)
        let result = ctx.neighbor_a(1, 0, 0, 0);
        assert_eq!(result, Some(([10, 11], 0)));
    }

    #[test]
    fn test_neighbor_a_left_edge() {
        let ctx = MvContext::new(2, 2);
        // Block at blk_x=0 in MB (0,0) has no left neighbor
        let result = ctx.neighbor_a(0, 0, 0, 0);
        assert_eq!(result, None);
    }

    #[test]
    fn test_neighbor_b_within_mb() {
        let mut ctx = MvContext::new(2, 2);
        ctx.set(0, 0, 0, [5, 6], 1);

        // Block 4 (blk_x=0, blk_y=1) should find block 0 (blk_y=0) as top neighbor
        let result = ctx.neighbor_b(0, 0, 0, 1);
        assert_eq!(result, Some(([5, 6], 1)));
    }

    #[test]
    fn test_neighbor_b_cross_mb() {
        let mut ctx = MvContext::new(2, 2);
        // Set bottom row of MB (0,0): blocks 12..15
        ctx.set(0, 0, 12, [7, 8], 2);

        // Block 0 (blk_y=0) of MB (0,1) should find block 12 of MB (0,0)
        let result = ctx.neighbor_b(0, 1, 0, 0);
        assert_eq!(result, Some(([7, 8], 2)));
    }

    #[test]
    fn test_neighbor_b_top_edge() {
        let ctx = MvContext::new(2, 2);
        // Block at blk_y=0 in MB (0,0) has no top neighbor
        let result = ctx.neighbor_b(0, 0, 0, 0);
        assert_eq!(result, None);
    }

    #[test]
    fn test_blk_idx_to_xy() {
        assert_eq!(blk_idx_to_xy(0), (0, 0));
        assert_eq!(blk_idx_to_xy(1), (1, 0));
        assert_eq!(blk_idx_to_xy(4), (0, 1));
        assert_eq!(blk_idx_to_xy(5), (1, 1));
        assert_eq!(blk_idx_to_xy(15), (3, 3));
    }

    #[test]
    fn test_get_neighbors() {
        let mut ctx = MvContext::new(3, 3);
        // MB (1,1), set some neighbors
        // A = left: MB (0,1), block (3,0) = blk_idx 3
        ctx.set(0, 1, 3, [1, 2], 0);
        // B = top: MB (1,0), block (0,3) = blk_idx 12
        ctx.set(1, 0, 12, [3, 4], 1);
        // C (top-right for 16x16 at MB 1,1): MB (2,0), block (0,3) = blk_idx 12
        ctx.set(2, 0, 12, [5, 6], 2);

        let n = ctx.get_neighbors(1, 1, 0, 0, 4);
        assert!(n.a_avail);
        assert_eq!(n.mv_a, [1, 2]);
        assert_eq!(n.ref_a, 0);
        assert!(n.b_avail);
        assert_eq!(n.mv_b, [3, 4]);
        assert_eq!(n.ref_b, 1);
        assert!(n.c_avail);
        assert_eq!(n.mv_c, [5, 6]);
        assert_eq!(n.ref_c, 2);
    }
}
