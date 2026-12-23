//! Intra macroblock coding (H.264 7.3.4, 8.3.1, 8.3.2): I_16x16 with the luma
//! DC Hadamard, I_4x4 and I_8x8 (I_NxN) with per-block mode decision over the
//! nine Intra_4x4/Intra_8x8 prediction modes and the 4x4 or 8x8 transform, the
//! 8x8 intra chroma prediction, forward transform, quantization,
//! reconstruction and CAVLC/CABAC residual syntax. I_PCM stays available as a
//! fallback. Inter (P) macroblock coding lives in the same file.

use oxmpeg_codec_h264::deblock::MbDeblockInfo;
use oxmpeg_codec_h264::dequant::{self, Dequant4Table, Dequant8Table};
use oxmpeg_codec_h264::direct::{
    MBK_8X8, MBK_8X16, MBK_16X8, MBK_16X16, MBK_INTERLACED, MBK_INTRA,
};
use oxmpeg_codec_h264::idct;
use oxmpeg_codec_h264::intra_pred;
use oxmpeg_codec_h264::mc::{
    McScratch, avg_pixels_inplace, mc_chroma, mc_chroma_avg, mc_luma, mv_to_ref_pos_chroma,
    mv_to_ref_pos_luma,
};
use oxmpeg_codec_h264::mvpred::{self, MvContext};
use oxmpeg_codec_h264::tables::{
    FIELD_SCAN_4X4, FIELD_SCAN_8X8, FIELD_SCAN_8X8_CAVLC, ZIGZAG_SCAN_4X4, ZIGZAG_SCAN_8X8,
    ZIGZAG_SCAN_8X8_CAVLC,
};

use crate::bitwriter::{BitWriter, BitWriterCheckpoint, se_len, ue_len};
use crate::cabac_syntax::{CabacSlice, NnzView};
use crate::cavlc::{write_cbp_inter, write_cbp_intra4x4, write_residual_block};
use crate::me::MotionEstimator;
use crate::picture::PaddedPlanes;
use crate::transform::{Quant8, forward_4x4, hadamard_2x2, hadamard_4x4, quantize, quantize_ac};

/// Macroblock type `I_PCM` in an I slice (H.264 Table 7-11). In a P slice
/// every intra type is offset by 5 (Table 7-13), so `I_PCM` becomes 30.
const MB_TYPE_I_PCM: u32 = 25;

/// Intra macroblock types are offset by this much in a P slice (H.264
/// Table 7-13).
const P_SLICE_INTRA_OFFSET: u32 = 5;

/// Macroblock type `P_L0_16x16` in a P slice (H.264 Table 7-13).
const MB_TYPE_P_L0_16X16: u32 = 0;

/// Macroblock type `P_L0_L0_16x8` in a P slice (H.264 Table 7-13): two 16x8
/// partitions, each with its own MV.
const MB_TYPE_P_L0_16X8: u32 = 1;

/// Macroblock type `P_L0_L0_8x16` in a P slice (H.264 Table 7-13): two 8x16
/// partitions, each with its own MV.
const MB_TYPE_P_L0_8X16: u32 = 2;

/// Macroblock type `P_8x8` in a P slice (H.264 Table 7-13): four 8x8
/// sub-macroblock partitions, each with its own `sub_mb_type` and MV.
const MB_TYPE_P_8X8: u32 = 3;

/// Intra macroblock types are offset by this much in a B slice (H.264
/// Table 7-14): the 23 B inter types come first.
const B_SLICE_INTRA_OFFSET: u32 = 23;

/// Macroblock type `B_Direct_16x16` in a B slice (H.264 Table 7-14).
const MB_TYPE_B_DIRECT_16X16: u32 = 0;

/// Macroblock type `B_L0_16x16` in a B slice (H.264 Table 7-14).
const MB_TYPE_B_L0_16X16: u32 = 1;

/// Macroblock type `B_L1_16x16` in a B slice (H.264 Table 7-14).
const MB_TYPE_B_L1_16X16: u32 = 2;

/// Macroblock type `B_Bi_16x16` in a B slice (H.264 Table 7-14): average of
/// one list-0 and one list-1 prediction.
const MB_TYPE_B_BI_16X16: u32 = 3;

/// Sub-partitions of one 8x8 partition per `sub_mb_type` of a P slice
/// (H.264 Table 7-17), in coding order, as `(x4, y4, w4, h4)` offsets in 4x4
/// blocks relative to the partition.
const SUB_MB_PARTITIONS: [&[(u8, u8, u8, u8)]; 4] = [
    &[(0, 0, 2, 2)],                                           // P_L0_8x8
    &[(0, 0, 2, 1), (0, 1, 2, 1)],                             // P_L0_8x4
    &[(0, 0, 1, 2), (1, 0, 1, 2)],                             // P_L0_4x8
    &[(0, 0, 1, 1), (1, 0, 1, 1), (0, 1, 1, 1), (1, 1, 1, 1)], // P_L0_4x4
];

/// Sub-partitions of one 8x8 partition per B `sub_mb_type` (H.264
/// Table 7-18), in coding order, as `(x4, y4, w4, h4)` offsets in 4x4 blocks
/// relative to the partition. Index 0 (B_Direct_8x8) is coded by the direct
/// path and never through this table.
const B_SUB_MB_PARTITIONS: [&[(u8, u8, u8, u8)]; 13] = [
    &[(0, 0, 2, 2)],                                           // B_Direct_8x8
    &[(0, 0, 2, 2)],                                           // B_L0_8x8
    &[(0, 0, 2, 2)],                                           // B_L1_8x8
    &[(0, 0, 2, 2)],                                           // B_Bi_8x8
    &[(0, 0, 2, 1), (0, 1, 2, 1)],                             // B_L0_8x4
    &[(0, 0, 1, 2), (1, 0, 1, 2)],                             // B_L0_4x8
    &[(0, 0, 2, 1), (0, 1, 2, 1)],                             // B_L1_8x4
    &[(0, 0, 1, 2), (1, 0, 1, 2)],                             // B_L1_4x8
    &[(0, 0, 2, 1), (0, 1, 2, 1)],                             // B_Bi_8x4
    &[(0, 0, 1, 2), (1, 0, 1, 2)],                             // B_Bi_4x8
    &[(0, 0, 1, 1), (1, 0, 1, 1), (0, 1, 1, 1), (1, 1, 1, 1)], // B_L0_4x4
    &[(0, 0, 1, 1), (1, 0, 1, 1), (0, 1, 1, 1), (1, 1, 1, 1)], // B_L1_4x4
    &[(0, 0, 1, 1), (1, 0, 1, 1), (0, 1, 1, 1), (1, 1, 1, 1)], // B_Bi_4x4
];

/// Which reference lists each B `sub_mb_type` uses (H.264 Table 7-18), as
/// `(list 0, list 1)`.
const B_SUB_LISTS: [(bool, bool); 13] = [
    (true, true),  // B_Direct_8x8
    (true, false), // B_L0_8x8
    (false, true), // B_L1_8x8
    (true, true),  // B_Bi_8x8
    (true, false), // B_L0_8x4
    (true, false), // B_L0_4x8
    (false, true), // B_L1_8x4
    (false, true), // B_L1_4x8
    (true, true),  // B_Bi_8x4
    (true, true),  // B_Bi_4x8
    (true, false), // B_L0_4x4
    (false, true), // B_L1_4x4
    (true, true),  // B_Bi_4x4
];

/// Per-partition list use tried for B_16x8 / B_8x16: every combination of
/// list 0, list 1 and bi-prediction for each of the two partitions, each a
/// distinct `mb_type` (H.264 Table 7-14).
const B16_LISTS: [[(bool, bool); 2]; 9] = [
    [(true, false), (true, false)],
    [(true, false), (false, true)],
    [(true, false), (true, true)],
    [(false, true), (true, false)],
    [(false, true), (false, true)],
    [(false, true), (true, true)],
    [(true, true), (true, false)],
    [(true, true), (false, true)],
    [(true, true), (true, true)],
];

/// `mb_type` of a B_16x8 (`split_16x8`) or B_8x16 macroblock for the given
/// per-partition list use (H.264 Table 7-14). The 8x16 type of a list
/// combination is always one more than its 16x8 type.
fn b16_mb_type(split_16x8: bool, lists: [(bool, bool); 2]) -> u32 {
    let code = |l: (bool, bool)| match l {
        (true, false) => 0usize,
        (false, true) => 1,
        _ => 2,
    };
    const TABLE: [[u32; 3]; 3] = [[4, 8, 12], [10, 6, 14], [16, 18, 20]];
    let mb_type = TABLE[code(lists[0])][code(lists[1])];
    if split_16x8 { mb_type } else { mb_type + 1 }
}

/// Temporal-direct MV scaling factor (FFmpeg `get_scale_factor`,
/// h264_direct.c:32-55) for the current B picture (`poc`), the colocated
/// reference picture (`poc1`) and the list-0 (past) reference (`poc0`).
fn temporal_scale(poc: i32, poc1: i32, poc0: i32) -> i32 {
    let td = (poc1 - poc0).clamp(-128, 127);
    if td == 0 {
        256
    } else {
        let tb = (poc - poc0).clamp(-128, 127);
        let tx = (16384 + (td.abs() >> 1)) / td;
        ((tb * tx + 32) >> 6).clamp(-1024, 1023)
    }
}

/// One coded partition of a P macroblock: its position and size in 4x4 luma
/// blocks (relative to the 8x8 partition for P_8x8, or the macroblock for
/// P_16x8 / P_8x16) and its motion vector.
#[derive(Debug, Clone, Copy)]
struct SubPart {
    /// Position and size in 4x4 luma blocks, relative to the parent
    /// partition (8x8 for P_8x8, the macroblock for P_16x8 / P_8x16).
    x4: u8,
    y4: u8,
    w4: u8,
    h4: u8,
    mv: [i16; 2],
    /// Index into the slice's list 0.
    ref_idx: u8,
}

impl SubPart {
    const EMPTY: Self = Self {
        x4: 0,
        y4: 0,
        w4: 2,
        h4: 2,
        mv: [0, 0],
        ref_idx: 0,
    };
}

/// The chosen coding of one 8x8 partition: its `sub_mb_type` and the
/// sub-partitions with their motion vectors.
#[derive(Debug, Clone, Copy)]
struct PartitionPlan {
    sub_mb_type: u8,
    parts: [SubPart; 4],
    count: usize,
}

impl PartitionPlan {
    const EMPTY: Self = Self {
        sub_mb_type: 0,
        parts: [SubPart::EMPTY; 4],
        count: 1,
    };

    fn parts(&self) -> &[SubPart] {
        &self.parts[..self.count]
    }
}

/// One coded sub-partition of a B macroblock: its geometry in 4x4 luma
/// blocks, the motion vectors of both reference lists and the MVDs the
/// syntax carries, filled in the decoder's derivation order.
#[derive(Debug, Clone, Copy)]
struct BPart {
    x4: u8,
    y4: u8,
    w4: u8,
    h4: u8,
    mv0: [i16; 2],
    mvd0: [i16; 2],
    mv1: [i16; 2],
    mvd1: [i16; 2],
    /// Raw (own-domain) reference indices of both lists. Frame macroblocks
    /// always use 0; a field-coded MBAFF macroblock indexes the doubled field
    /// list and the index selects the field parity.
    ref0: u8,
    ref1: u8,
    use_l0: bool,
    use_l1: bool,
    /// `B_Direct_8x8`: the MVs come from direct prediction, so no MVD is
    /// coded for this sub-partition (H.264 7.3.5).
    is_direct: bool,
}

impl BPart {
    const EMPTY: Self = Self {
        x4: 0,
        y4: 0,
        w4: 2,
        h4: 2,
        mv0: [0, 0],
        mvd0: [0, 0],
        mv1: [0, 0],
        mvd1: [0, 0],
        ref0: 0,
        ref1: 0,
        use_l0: false,
        use_l1: false,
        is_direct: false,
    };
}

/// The chosen coding of one 8x8 partition of a B_8x8 macroblock: its
/// `sub_mb_type` and the sub-partitions with both lists' MVs and MVDs.
#[derive(Debug, Clone, Copy)]
struct BPlan8 {
    sub_mb_type: u8,
    parts: [BPart; 4],
    count: usize,
}

impl BPlan8 {
    const EMPTY: Self = Self {
        sub_mb_type: 1,
        parts: [BPart::EMPTY; 4],
        count: 1,
    };

    fn parts(&self) -> &[BPart] {
        &self.parts[..self.count]
    }
}

/// Saved motion-vector context of one macroblock: `(mv, ref_idx)` of its
/// sixteen 4x4 blocks for both reference lists, the own-domain (raw)
/// reference indices a field-coded macroblock stores, and the field flag the
/// context recorded for it.
#[derive(Clone, Copy)]
struct MvState {
    mv: [[i16; 2]; 16],
    ref_idx: [i8; 16],
    raw_l0: [i8; 16],
    mv_l1: [[i16; 2]; 16],
    ref_idx_l1: [i8; 16],
    raw_l1: [i8; 16],
    field: bool,
}

/// Per-4x4 direct prediction of one B macroblock: `(mv L0, ref L0, mv L1,
/// ref L1)` for each block in raster order.
type DirectBlocks = [([i16; 2], i8, [i16; 2], i8); 16];

/// Motion data of one coded reference picture, captured for B-slice direct
/// mode. It mirrors what the decoder keeps in its `ColPic`: per-4x4 list-0
/// motion vectors and reference indices, per-8x8 raw reference indices, and
/// the per-macroblock partition classification of `direct::MBK_*`.
#[derive(Debug, Clone, Default)]
pub struct ColocatedPic {
    /// Per 4x4 block: (list-0 motion vector, list-0 reference index).
    pub blocks_l0: Vec<([i16; 2], i8)>,
    /// Per 8x8 block: raw list-0 reference index (FFmpeg's `ref_index`).
    pub raw_l0: Vec<i8>,
    /// Per macroblock: `direct::MBK_*` classification.
    pub kind: Vec<u8>,
    /// Per macroblock: `mb_field_decoding_flag` of the pair it belongs to.
    pub mb_field: Vec<bool>,
}

/// H.264 block scan order (`i8x8 * 4 + i4x4`) mapped to the raster index
/// (`i4x4_y * 4 + i4x4_x`) of the 4x4 luma block (H.264 6.4.3).
const SCAN_TO_RASTER: [usize; 16] = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];

/// 4x4 coefficient scan of a macroblock: field-coded MBAFF macroblocks scan
/// column-first (H.264 8.5.6, FFmpeg field_scan).
fn coeff_scan_4x4(field: bool) -> &'static [u8; 16] {
    if field {
        &FIELD_SCAN_4X4
    } else {
        &ZIGZAG_SCAN_4X4
    }
}

/// 8x8 coefficient scan for the CABAC significance map.
fn coeff_scan_8x8(field: bool) -> &'static [u8; 64] {
    if field {
        &FIELD_SCAN_8X8
    } else {
        &ZIGZAG_SCAN_8X8
    }
}

/// 8x8 CAVLC sub-block scans (four 4x4 blocks each).
fn coeff_scan_8x8_cavlc(field: bool) -> &'static [[u8; 16]; 4] {
    if field {
        &FIELD_SCAN_8X8_CAVLC
    } else {
        &ZIGZAG_SCAN_8X8_CAVLC
    }
}

// `luma_dc_dequant_idct` scatters its output to FFmpeg's block indices with
// `BLOCK_MAP = [0,1,4,5, 2,3,6,7, 8,9,12,13, 10,11,14,15]` (h264 x_offset),
// which is exactly the 8x8-group scan order above and is its own inverse, so
// re-indexing a raster block is the same lookup.

/// Chroma QP for a luma QP with `chroma_qp_index_offset` 0 (H.264 Table 8-15).
fn chroma_qp(qp: u8) -> u8 {
    const ABOVE_30: [u8; 22] = [
        29, 30, 31, 32, 32, 33, 34, 34, 35, 35, 36, 36, 37, 37, 37, 38, 38, 38, 39, 39, 39, 39,
    ];
    if qp < 30 {
        qp
    } else {
        ABOVE_30[(qp - 30) as usize]
    }
}

/// Lower bound of `mb_qp_delta` (H.264 7.4.5): `-(26 + QpBdOffsetY / 2)`.
/// The encoder is 8-bit only, so `QpBdOffsetY` is 0.
pub(crate) const MB_QP_DELTA_MIN: i32 = -26;

/// Upper bound of `mb_qp_delta` (H.264 7.4.5).
pub(crate) const MB_QP_DELTA_MAX: i32 = 25;

/// Clamps an `mb_qp_delta` to the H.264 7.4.5 range.
fn clamp_mb_qp_delta(delta: i32) -> i32 {
    delta.clamp(MB_QP_DELTA_MIN, MB_QP_DELTA_MAX)
}

/// `mb_qp_delta` that takes the running QP from `last_qp` to `qp`.
///
/// A QP pair inside 0..=51 can still differ by more than one delta may
/// express (the range is asymmetric: -26..=25), so an out-of-range jump is a
/// caller bug: a per-MB QP mode must clamp the QP it quantizes at before
/// coding. It is a debug assertion here, and the release build writes the
/// clamped value rather than an invalid bitstream.
pub(crate) fn mb_qp_delta(last_qp: i32, qp: i32) -> i32 {
    let delta = qp - last_qp;
    debug_assert_eq!(
        clamp_mb_qp_delta(delta),
        delta,
        "mb_qp_delta {delta} outside H.264 7.4.5 range for {last_qp} -> {qp}"
    );
    clamp_mb_qp_delta(delta)
}

/// Gathers the `N` top samples, `N` left samples and the top-left sample for
/// intra prediction, using 128 (`Pixel::MID`) for unavailable neighbours,
/// exactly like the decoder's `gather_top`/`gather_left`/`gather_top_left`.
fn gather<const N: usize>(
    plane: &[u8],
    view: MbView,
    x: usize,
    y: usize,
    has_top: bool,
    has_left: bool,
) -> ([u8; N], [u8; N], u8) {
    let mut top = [128u8; N];
    let mut left = [128u8; N];
    let mut top_left = 128u8;
    if has_top {
        let row = view.above(x, y);
        top.copy_from_slice(&plane[row..row + N]);
    }
    if has_left {
        for (i, sample) in left.iter_mut().enumerate() {
            *sample = plane[view.at(x - 1, y + i)];
        }
    }
    if has_top && has_left {
        top_left = plane[view.above(x - 1, y)];
    }
    (top, left, top_left)
}

/// Sample view of one macroblock inside a picture plane: the offset of its
/// first coded sample and the distance between successive coded rows.
///
/// Frame-coded macroblocks are contiguous (stride = plane stride). An MBAFF
/// field-coded macroblock addresses one field of the pair's 32-row region:
/// the stride doubles and the base is the field's first row (H.264 6.4.3).
#[derive(Clone, Copy, Debug)]
struct MbView {
    base: usize,
    stride: usize,
}

impl MbView {
    /// Offset of the sample at macroblock-local `(x, y)`.
    fn at(&self, x: usize, y: usize) -> usize {
        self.base + y * self.stride + x
    }

    /// Offset of the sample one row above macroblock-local `(x, y)`; only
    /// valid when the top neighbour exists.
    fn above(&self, x: usize, y: usize) -> usize {
        debug_assert!(self.base + y * self.stride >= self.stride);
        self.base + y * self.stride - self.stride + x
    }
}

/// Gathers the references of one Intra_4x4 block: eight top samples (four
/// top, four top-right), four left samples and the top-left sample. The
/// top-right samples repeat the last top sample when unavailable, as the
/// decoder's `topright` pointer fallback does.
fn gather_4x4(
    plane: &[u8],
    view: MbView,
    x: usize,
    y: usize,
    has_top: bool,
    has_left: bool,
    has_top_right: bool,
) -> ([u8; 8], [u8; 4], u8) {
    let mut top = [128u8; 8];
    let mut left = [128u8; 4];
    if has_top {
        let row = view.above(x, y);
        top[..4].copy_from_slice(&plane[row..row + 4]);
        if has_top_right {
            top[4..].copy_from_slice(&plane[row + 4..row + 8]);
        } else {
            let last = top[3];
            top[4..].fill(last);
        }
    }
    if has_left {
        for (i, sample) in left.iter_mut().enumerate() {
            *sample = plane[view.at(x - 1, y + i)];
        }
    }
    let top_left = if has_top && has_left {
        plane[view.above(x - 1, y)]
    } else {
        128
    };
    (top, left, top_left)
}

/// Gathers the references of one Intra_8x8 luma block: sixteen top samples
/// (eight top, eight top-right), eight left samples and the top-left sample.
fn gather_8x8(
    plane: &[u8],
    view: MbView,
    x: usize,
    y: usize,
    has_top: bool,
    has_left: bool,
    has_top_right: bool,
) -> ([u8; 16], [u8; 8], u8) {
    let mut top = [128u8; 16];
    let mut left = [128u8; 8];
    if has_top {
        let row = view.above(x, y);
        top[..8].copy_from_slice(&plane[row..row + 8]);
        if has_top_right {
            top[8..].copy_from_slice(&plane[row + 8..row + 16]);
        } else {
            let last = top[7];
            top[8..].fill(last);
        }
    }
    if has_left {
        for (i, sample) in left.iter_mut().enumerate() {
            *sample = plane[view.at(x - 1, y + i)];
        }
    }
    let top_left = if has_top && has_left {
        plane[view.above(x - 1, y)]
    } else {
        128
    };
    (top, left, top_left)
}

/// Whether the top-right samples of the 4x4 block at `(bx, by)` have already
/// been reconstructed: they belong to block `(bx+1, by-1)`, which the 8x8-group
/// block scan has visited unless it lies in a later group or outside the
/// macroblock to the right.
fn top_right_4x4(
    mb_x: usize,
    mb_y: usize,
    mb_width: usize,
    bx: usize,
    by: usize,
    mbaff: bool,
    field: bool,
) -> bool {
    if by == 0 {
        if field {
            // The field row above belongs to the previous pair row, which is
            // fully reconstructed; the top-right MB is available unless it
            // leaves the picture (H.264 6.4.6).
            return mb_y >= 2 && (bx < 3 || mb_x + 1 < mb_width);
        }
        // MBAFF codes a picture in macroblock pairs (top, bottom per column),
        // so the MB to the right of a pair-bottom MB is not reconstructed yet
        // and the decoder treats its samples as unavailable.
        let right_coded = mb_x + 1 < mb_width && !(mbaff && !mb_y.is_multiple_of(2));
        mb_y > 0 && (bx < 3 || right_coded)
    } else if bx == 3 {
        false
    } else {
        by.is_multiple_of(2) || bx.is_multiple_of(2)
    }
}

/// Whether the top-right 8x8 samples of the block at `(bx8, by8)` have already
/// been reconstructed: the top-right block is in the previous picture row when
/// it is above the macroblock, and only the left block of the bottom row has
/// it inside the macroblock.
fn top_right_8x8(
    mb_x: usize,
    mb_y: usize,
    mb_width: usize,
    bx8: usize,
    by8: usize,
    mbaff: bool,
    field: bool,
) -> bool {
    if by8 == 0 {
        if field {
            return mb_y >= 2 && (bx8 == 0 || mb_x + 1 < mb_width);
        }
        // See top_right_4x4: the right neighbour of a pair-bottom MB is coded
        // later in MBAFF pair order.
        let right_coded = mb_x + 1 < mb_width && !(mbaff && !mb_y.is_multiple_of(2));
        mb_y > 0 && (bx8 == 0 || right_coded)
    } else {
        bx8 == 0
    }
}

/// Whether the top-left sample of the block at `(bx, by)` is available: the
/// above-left block has been reconstructed.
fn top_left_available(mb_x: usize, mb_y: usize, bx: usize, by: usize, field: bool) -> bool {
    let has_top = if field { mb_y >= 2 } else { mb_y > 0 };
    if by > 0 {
        bx > 0 || mb_x > 0
    } else if bx > 0 {
        has_top
    } else {
        mb_x > 0 && has_top
    }
}

/// Whether an Intra_4x4 / Intra_8x8 prediction mode may be signalled at a
/// block with these neighbour availabilities.
///
/// Decoders reject modes that need samples which are not available (FFmpeg
/// `ff_h264_check_intra4x4_pred_mode`): without the top row only modes 1
/// (horizontal), 2 (DC) and 8 (horizontal-up) are valid, without the left
/// column only 0 (vertical), 2, 3 and 7.
fn mode_allowed(mode: u8, has_top: bool, has_left: bool) -> bool {
    (has_top || matches!(mode, 1 | 2 | 8)) && (has_left || matches!(mode, 0 | 2 | 3 | 7))
}

/// Sum of absolute differences between a source block and a prediction.
fn sad_block(src: &[u8], view: MbView, x: usize, y: usize, pred: &[u8], n: usize) -> u32 {
    let mut sum = 0u32;
    for j in 0..n {
        for i in 0..n {
            sum += u32::from(src[view.at(x + i, y + j)].abs_diff(pred[j * n + i]));
        }
    }
    sum
}

/// Estimated bits of one `ref_idx` code: CAVLC uses te(v) with two active
/// references and ue(v) above, and the CABAC unary bins are close enough for a
/// rate-distortion decision.
fn ref_idx_cost(ref_idx: u8, count: usize) -> u32 {
    if count <= 1 {
        0
    } else if count == 2 {
        1
    } else {
        ue_len(u32::from(ref_idx))
    }
}

/// Writes one CAVLC `ref_idx` (H.264 7.3.5.1, decoder `read_ref_idx`):
/// absent with one active reference, one inverted bit with two (`te(v)`),
/// ue(v) above.
fn write_ref_idx(bw: &mut BitWriter, ref_idx: u8, count: usize) {
    if count <= 1 {
        return;
    }
    if count == 2 {
        bw.put_bit(ref_idx == 0);
    } else {
        bw.put_ue(u32::from(ref_idx));
    }
}

/// Merges the left and top neighbour non-zero counts into nC (H.264 9.2.1).
fn merge_nc(left: Option<u8>, top: Option<u8>) -> i32 {
    match (left, top) {
        (Some(a), Some(b)) => (i32::from(a) + i32::from(b) + 1) >> 1,
        (Some(a), None) => i32::from(a),
        (None, Some(b)) => i32::from(b),
        (None, None) => 0,
    }
}

/// Whether an Intra_16x16 luma prediction mode may be signalled here.
///
/// The mode numbering is the bitstream's (H.264 8.3.2.2): 0 = vertical,
/// 1 = horizontal, 2 = DC, 3 = plane. Vertical needs the row above, horizontal
/// the column to the left and plane both; DC is always available. Decoders
/// reject (or silently remap, changing the reconstruction) the others.
fn luma_mode_available(mode: u8, has_top: bool, has_left: bool) -> bool {
    match mode {
        0 => has_top,
        1 => has_left,
        2 => true,
        _ => has_top && has_left,
    }
}

/// Whether an Intra chroma prediction mode may be signalled here.
///
/// The chroma mode numbering (H.264 8.3.2.3) differs from luma's: 0 = DC,
/// 1 = horizontal, 2 = vertical, 3 = plane.
fn chroma_mode_available(mode: u8, has_top: bool, has_left: bool) -> bool {
    match mode {
        0 => true,
        1 => has_left,
        2 => has_top,
        _ => has_top && has_left,
    }
}

/// How I_PCM may be used for a macroblock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PcmMode {
    /// Code I_PCM unconditionally.
    Force,
    /// Code I_16x16 and switch to I_PCM when it wins the rate-distortion
    /// comparison.
    Fallback,
    /// Never code I_PCM.
    Off,
}

/// Intra macroblock modes the rate-distortion decision may choose from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntraModes {
    /// Allow I_4x4 (I_NxN with Intra_4x4 prediction and the 4x4 transform).
    pub i4x4: bool,
    /// Allow I_8x8 (I_NxN with Intra_8x8 prediction and the 8x8 transform).
    /// Requires the High profile PPS `transform_8x8_mode_flag`.
    pub i8x8: bool,
}

impl Default for IntraModes {
    fn default() -> Self {
        Self {
            i4x4: true,
            i8x8: false,
        }
    }
}

/// Explicit weighted-prediction parameters of a P slice (H.264 8.4.2.3.1,
/// `pred_weight_table`), indexed by list-0 reference index.
#[derive(Debug, Clone, Default)]
pub struct PWeights {
    /// `luma_log2_weight_denom`.
    pub luma_log2_denom: u32,
    /// `chroma_log2_weight_denom`.
    pub chroma_log2_denom: u32,
    /// `(luma_weight, luma_offset)` per reference.
    pub luma: Vec<(i32, i32)>,
    /// `[(Cb weight, Cb offset), (Cr weight, Cr offset)]` per reference.
    pub chroma: Vec<[(i32, i32); 2]>,
}

impl PWeights {
    /// Whether every entry is the default `(1 << denom, 0)`.
    pub fn is_identity(&self) -> bool {
        let luma = 1i32 << self.luma_log2_denom;
        let chroma = 1i32 << self.chroma_log2_denom;
        self.luma.iter().all(|&(w, o)| w == luma && o == 0)
            && self
                .chroma
                .iter()
                .all(|e| e.iter().all(|&(w, o)| w == chroma && o == 0))
    }

    /// Luma `(weight, offset, denom)` of a reference: the signalled entry, or
    /// the default identity weights when the table is shorter.
    fn luma_at(&self, reference: u8) -> (i32, i32, u32) {
        let (w, o) = self
            .luma
            .get(reference as usize)
            .copied()
            .unwrap_or((1i32 << self.luma_log2_denom, 0));
        (w, o, self.luma_log2_denom)
    }

    /// Chroma `(weight, offset, denom)` of a reference and plane (0 = Cb).
    fn chroma_at(&self, reference: u8, plane: usize) -> (i32, i32, u32) {
        let (w, o) = self
            .chroma
            .get(reference as usize)
            .map_or((1i32 << self.chroma_log2_denom, 0), |e| e[plane]);
        (w, o, self.chroma_log2_denom)
    }
}

/// Which explicit weighted-prediction entry a motion-compensated partition
/// applies (H.264 8.4.2.3.1).
#[derive(Debug, Clone, Copy)]
enum WpRef {
    /// No explicit weighting: plain prediction, or the list-0 half of a
    /// bi-predicted partition, whose weights the average applies.
    None,
    /// P picture: list-0 reference index into [`PWeights`].
    P(u8),
    /// B picture: list index (0 or 1) into the two [`PWeights`] tables.
    B(usize),
}

impl WpRef {
    /// `(list, reference)` this selector addresses in a weight table.
    fn entry(self) -> Option<(usize, u8)> {
        match self {
            WpRef::None => None,
            WpRef::P(reference) => Some((0, reference)),
            WpRef::B(list) => Some((list, 0)),
        }
    }
}

/// Applies one weighted-prediction entry to a prediction rectangle:
/// `Clip1((p * weight + (offset << denom) + round) >> denom)` (H.264
/// 8.4.2.3.1). FFmpeg folds the offset before the shift exactly like this
/// (`h264dsp_template.c:30-42`).
fn weight_rect(
    buf: &mut [u8],
    stride: usize,
    w: usize,
    h: usize,
    weight: i32,
    offset: i32,
    denom: u32,
) {
    if weight == 1i32 << denom && offset == 0 {
        return;
    }
    let round = if denom > 0 { 1i32 << (denom - 1) } else { 0 };
    let offset = (offset << denom) + round;
    for y in 0..h {
        let row = &mut buf[y * stride..y * stride + w];
        for p in row {
            *p = ((i32::from(*p) * weight + offset) >> denom).clamp(0, 255) as u8;
        }
    }
}

/// The intra mode a rate-distortion trial selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IntraKind {
    I16x16,
    I4x4,
    I8x8,
    Pcm,
}

/// Slice context of the CABAC intra `mb_type` binarization: I slices use
/// context base 3, P slices 17, B slices 32 after the B escape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IntraCtx {
    I,
    P,
    B,
}

/// Saved encoder state around a trial macroblock encoding, so the
/// rate-distortion comparison can try several modes and keep one.
#[derive(Clone, Copy)]
struct MbState {
    bw: BitWriterCheckpoint,
    luma: [u8; 256],
    cb: [u8; 64],
    cr: [u8; 64],
    nnz_luma: [u8; 16],
    nnz_cb: [u8; 4],
    nnz_cr: [u8; 4],
    /// Motion vectors and reference indices of the sixteen 4x4 blocks.
    mv: [[i16; 2]; 16],
    ref_idx: [i8; 16],
    /// Own-domain (field for field-coded MBs) reference indices, the values
    /// neighbour prediction rescales across a field/frame boundary.
    raw_ref: [i8; 16],
    /// Same for list 1 (B slices).
    mv_l1: [[i16; 2]; 16],
    ref_idx_l1: [i8; 16],
    raw_ref_l1: [i8; 16],
    /// Whether the macroblock is field-coded in the MV context.
    mv_field: bool,
    last_qp: i32,
    /// `transform_size_8x8_flag` of the macroblock.
    transform_8x8: bool,
    /// Intra_4x4 neighbour mode context of the sixteen 4x4 blocks.
    modes: [u8; 16],
}

/// Saved state of one macroblock pair, so the frame and field coding of the
/// pair can both be trialled before one is kept.
#[derive(Clone)]
struct PairState {
    top: MbState,
    bottom: MbState,
    is_intra: [bool; 2],
    mb_kind: [u8; 2],
    mb_field: [bool; 2],
    pair_field_written: bool,
    current_pair_field: bool,
    last_pair_field: bool,
    skip_allowed: bool,
    field_inter_mbs: u32,
    used_p8x8: bool,
    used_p16x8: bool,
    max_ref_l0: u8,
}

/// Quantized chroma residual of one macroblock, ready to be written.
struct ChromaCoding {
    dc_levels: [[i32; 4]; 2],
    ac_levels: [[[i32; 15]; 4]; 2],
    cbp: u32,
}

/// Samples of one coded I_16x16 macroblock, before entropy-coding the syntax.
struct I16Coded {
    pred_mode: u8,
    chroma_mode: u8,
    /// Luma DC levels in raster order.
    dc_levels: [i32; 16],
    /// Per raster block, AC levels in scan order (index 0 is zigzag position 1).
    ac_levels: [[i32; 15]; 16],
    luma_cbp: u32,
    chroma: ChromaCoding,
    ssd: u64,
}

/// Samples of one coded I_4x4 macroblock, before entropy-coding the syntax.
struct I4Coded {
    /// Per raster block, the chosen Intra_4x4 prediction mode.
    modes: [u8; 16],
    /// Per raster block, all sixteen levels in scan order.
    levels: [[i32; 16]; 16],
    luma_cbp: u32,
    chroma_mode: u8,
    chroma: ChromaCoding,
    ssd: u64,
}

/// Samples of one coded I_8x8 macroblock, before entropy-coding the syntax.
struct I8Coded {
    /// Per raster 4x4 block, the prediction mode of its 8x8 group.
    modes: [u8; 16],
    /// Per 8x8 block, all 64 levels in raster order.
    levels: [[i32; 64]; 4],
    luma_cbp: u32,
    chroma_mode: u8,
    chroma: ChromaCoding,
    ssd: u64,
}

/// Reconstruction, neighbour counts and bit position of one macroblock, saved
/// so a trial encoding can be rolled back.
struct SamplesState {
    luma: [u8; 256],
    cb: [u8; 64],
    cr: [u8; 64],
    nnz_luma: [u8; 16],
    nnz_cb: [u8; 4],
    nnz_cr: [u8; 4],
    modes: [u8; 16],
    transform_8x8: bool,
}

/// Quantized inter residual of one macroblock, ready to be written.
struct InterResidualCoded {
    levels: [[i32; 16]; 16],
    luma_cbp: u32,
    chroma: ChromaCoding,
}

/// Quantized inter residual of one macroblock coded with the 8x8 transform
/// (`transform_size_8x8_flag = 1`): raster-order levels of the four 8x8 luma
/// blocks plus the shared chroma coding.
struct Inter8Coded {
    levels: [[i32; 64]; 4],
    luma_cbp: u32,
    chroma: ChromaCoding,
}
/// Per-macroblock encoder state: quantization parameters, the dequantization
/// table, the non-zero-count context used for CAVLC `coeff_token` selection
/// and the motion-vector context used for P-slice prediction.
pub struct MbCoder {
    qp: u8,
    chroma_qp: [u8; 2],
    dequant: Dequant4Table,
    /// 8x8 dequantization table, used when the 8x8 luma transform is coded.
    dequant8: Dequant8Table,
    /// 8x8 quantizer for the current QP, built on first use.
    quant8: Option<Quant8>,
    last_qp: i32,
    mb_width: usize,
    nnz_luma: Vec<u8>,
    nnz_cb: Vec<u8>,
    nnz_cr: Vec<u8>,
    /// Motion vectors and reference indices of the picture being coded.
    mv_ctx: MvContext,
    /// Scratch buffers for motion compensation.
    mc_scratch: McScratch,
    /// Luma motion estimator for P macroblocks.
    me: MotionEstimator,
    /// Luma stride of the padded picture (`mb_width * 16`).
    luma_stride: usize,
    /// Chroma stride of the padded picture (`mb_width * 8`).
    chroma_stride: usize,
    /// Padded picture dimensions, which is what the decoder clamps MC to.
    pic_width: u32,
    pic_height: u32,
    /// `lambda^2` of the rate-distortion cost `bits + ssd / lambda^2`.
    lambda2: f64,
    /// Whether P_8x8 partitions are considered for P macroblocks.
    p8x8: bool,
    /// Whether P_16x8 and P_8x16 partitions are considered for P macroblocks.
    p16x8: bool,
    /// Whether P_8x8 partitions may be split further into 8x4, 4x8 or 4x4
    /// sub-partitions by rate-distortion comparison.
    p8x8_sub: bool,
    /// Whether B_8x8 partitions are considered for B macroblocks.
    b8x8: bool,
    /// Whether B_16x8 and B_8x16 partitions are considered for B macroblocks.
    b16x8: bool,
    /// Whether B_L1_16x16 (list-1 only) is considered for B macroblocks.
    b_l1: bool,
    /// Whether B_16x8 / B_8x16 partitions may mix list uses (one partition
    /// L0 while the other is L1 or Bi) instead of sharing one list choice.
    b16mix: bool,
    /// Whether B_8x8 sub types include B_Direct_8x8.
    b8dir: bool,
    /// Implicit weighted bi-prediction weight for list 0 (H.264 8.4.2.3.2):
    /// `None` codes the plain rounded average.
    bi_weight: Option<u8>,
    /// Explicit weighted-prediction table of a P picture (H.264 8.4.2.3.1),
    /// indexed by list-0 reference. `None` in I/B pictures and when the
    /// encoder option is off.
    p_weights: Option<PWeights>,
    /// Explicit weighted-prediction tables of a B picture (H.264 8.4.2.3.1),
    /// indexed by list (0 = L0, 1 = L1). `None` in I/P pictures and when the
    /// encoder option is off.
    b_weights: Option<[PWeights; 2]>,
    /// Number of active list-0 reference pictures of the slice (1 unless the
    /// slice header overrides the PPS default).
    ref_count_l0: usize,
    /// Highest list-0 reference index any partition selected so far.
    max_ref_l0: u8,
    /// Whether B direct prediction is spatial (the slice header flag).
    direct_spatial: bool,
    /// POCs feeding temporal direct: current B picture, colocated reference
    /// picture and past reference picture.
    direct_pocs: [i32; 3],
    /// Whether a P_8x8 macroblock was selected since the coder was created.
    used_p8x8: bool,
    /// Whether a P_16x8 or P_8x16 macroblock was selected since the coder
    /// was created.
    used_p16x8: bool,
    /// Intra modes offered to the rate-distortion decision.
    intra: IntraModes,
    /// Whether the PPS signals `transform_8x8_mode_flag` (High profile).
    transform_8x8_mode: bool,
    /// Whether inter macroblocks may use the 8x8 transform, chosen per
    /// macroblock by rate-distortion (`i8x8_rd` option; needs
    /// `transform_8x8_mode` and a macroblock whose partitions are all 8x8).
    i8x8_rd: bool,
    /// Whether each macroblock (raster order) was coded intra. The in-loop
    /// deblocking filter needs it for the boundary strength of MB edges.
    is_intra: Vec<bool>,
    /// Partition classification of each macroblock (raster order), in the
    /// decoder's `direct::MBK_*` domain: it is what later B pictures'
    /// direct mode reads from this picture.
    mb_kind: Vec<u8>,
    /// Whether each macroblock used the 8x8 luma transform.
    transform_8x8: Vec<bool>,
    /// Intra_4x4 prediction mode of every 4x4 luma block in raster order
    /// across the picture (an 8x8 mode is broadcast to its four sub-blocks).
    /// Neighbouring macroblocks read it for the most-probable-mode syntax.
    intra_modes: Vec<u8>,
    /// Whether the stream is MBAFF (`mb_adaptive_frame_field_flag = 1`):
    /// each macroblock pair then carries `mb_field_decoding_flag` in CAVLC.
    mbaff: bool,
    /// How the pairs of the picture choose between frame and field decoding.
    /// A field-coded pair is two fields of one 32-row frame region, so
    /// samples are addressed with a doubled stride (H.264 6.4.3).
    field_mode: PairFieldMode,
    /// Per-MB `mb_field_decoding_flag` as written for the current picture.
    mb_field: Vec<bool>,
    /// When the picture is a PAFF field picture: `Some(bottom)` (false =
    /// top field). Every macroblock is then field-coded, because
    /// `mb_field_decoding_flag` is inferred from `field_pic_flag = 1`
    /// (H.264 7.4.4) and never written; rows address every other frame row.
    field_picture: Option<bool>,
    /// Whether the current pair's `mb_field_decoding_flag` was already
    /// written: CAVLC places it once, after a flushed `mb_skip_run` or before
    /// the top macroblock's data.
    pair_field_written: bool,
    /// Field/frame decision of the pair being coded.
    current_pair_field: bool,
    /// The pair field flag the decoder currently carries: the last one
    /// actually read, or false at slice start. A pair whose macroblocks are
    /// all skipped writes no flag, so the decoder keeps this value.
    last_pair_field: bool,
    /// Whether a skipped macroblock is legal in the current pair: only when
    /// the pair's decision equals the carried flag, because a fully skipped
    /// pair cannot signal a different one.
    skip_allowed: bool,
    /// Number of field-coded inter macroblocks coded (skip or 16x16), so
    /// tests can prove the field inter path was exercised.
    field_inter_mbs: u32,
    /// Whether `B_Direct_8x8` may be used in the current B macroblock: the
    /// direct derivation is only valid when the current and colocated
    /// macroblocks share their field/frame coding.
    direct8_ok: bool,
    /// PAFF field-picture reference list (H.264 8.2.4.1): one `(pool index,
    /// field parity)` entry per list position, in decoder list order. The
    /// pool is the `refs` slice of the slice being coded; pool index 0 is
    /// the current picture's first field on the second field of a pair.
    /// `None` outside PAFF field pictures, where the frame/MBAFF-field
    /// index domains apply.
    paff_ref_list: Option<Vec<(usize, u8)>>,
    /// Macroblock rows the encoder forces to intra coding even in P pictures
    /// (intra refresh): one flag per macroblock in raster order. Inter
    /// candidates are not tried for a forced macroblock, so the band is
    /// guaranteed to be intra; the intra modes still compete by
    /// rate-distortion among themselves.
    forced_intra: Option<Vec<bool>>,
}

/// How MBAFF macroblock pairs choose between frame and field decoding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PairFieldMode {
    /// Every pair frame-coded.
    #[default]
    Frame,
    /// Every pair field-coded.
    Field,
    /// Alternating pair rows, so vertically neighbouring pairs disagree and
    /// the deblocker sees mixed field/frame edges.
    Mixed,
    /// Each pair trials frame and field coding and keeps the cheaper by
    /// rate-distortion cost (CAVLC P pictures).
    Adaptive,
}

/// Whether the pair at macroblock row `mb_y` is field-coded under `mode`.
/// The decision belongs to the whole pair (H.264 7.4.4); `Mixed` alternates
/// pair rows, so it only depends on the row. `Adaptive` decides per pair in
/// [`MbCoder::decide_pair_field`], frame until then.
pub fn pair_is_field(mode: PairFieldMode, mb_y: usize) -> bool {
    match mode {
        PairFieldMode::Frame | PairFieldMode::Adaptive => false,
        PairFieldMode::Field => true,
        PairFieldMode::Mixed => (mb_y >> 1) % 2 == 1,
    }
}

impl MbCoder {
    // One flag per coding tool: the coder is configured once from the
    // encoder's option set, so the flat list stays the clearest form.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        mb_width: usize,
        mb_height: usize,
        qp: u8,
        p8x8: bool,
        p8x8_sub: bool,
        p16x8: bool,
        intra: IntraModes,
        transform_8x8_mode: bool,
        i8x8_rd: bool,
        b8x8: bool,
        b16x8: bool,
        b_l1: bool,
        b16mix: bool,
        b8dir: bool,
    ) -> Self {
        let cqp = chroma_qp(qp);
        let lambda = 0.85 * 2f64.powf((f64::from(qp) - 12.0) / 6.0);
        Self {
            qp,
            chroma_qp: [cqp, cqp],
            // The stream signals no scaling lists, so the decoder uses the flat
            // default (all 16) at 8-bit.
            dequant: Dequant4Table::new(&[[16u8; 16]; 6], 8, false),
            dequant8: Dequant8Table::new(&[[16u8; 64]; 6], 8, false),
            quant8: None,
            last_qp: i32::from(qp),
            mb_width,
            nnz_luma: vec![0; mb_width * 4 * mb_height * 4],
            nnz_cb: vec![0; mb_width * 2 * mb_height * 2],
            nnz_cr: vec![0; mb_width * 2 * mb_height * 2],
            mv_ctx: MvContext::new(mb_width as u32, mb_height as u32),
            mc_scratch: McScratch::new(),
            me: MotionEstimator::new(),
            luma_stride: mb_width * 16,
            chroma_stride: mb_width * 8,
            pic_width: (mb_width * 16) as u32,
            pic_height: (mb_height * 16) as u32,
            lambda2: lambda * lambda,
            p8x8,
            p16x8,
            p8x8_sub,
            b8x8,
            b16x8,
            b_l1,
            b16mix,
            b8dir,
            bi_weight: None,
            p_weights: None,
            b_weights: None,
            ref_count_l0: 1,
            max_ref_l0: 0,
            direct_spatial: true,
            direct_pocs: [0; 3],
            used_p8x8: false,
            used_p16x8: false,
            intra,
            transform_8x8_mode,
            i8x8_rd,
            is_intra: vec![false; mb_width * mb_height],
            mb_kind: vec![MBK_INTRA; mb_width * mb_height],
            transform_8x8: vec![false; mb_width * mb_height],
            // Decoders treat a neighbour that is not I_NxN as Intra_4x4 DC
            // when constrained_intra_pred_flag is 0 (this stream signals 0).
            intra_modes: vec![2; mb_width * 4 * mb_height * 4],
            mbaff: false,
            field_mode: PairFieldMode::Frame,
            mb_field: vec![false; mb_width * mb_height],
            field_picture: None,
            pair_field_written: false,
            current_pair_field: false,
            last_pair_field: false,
            skip_allowed: true,
            field_inter_mbs: 0,
            direct8_ok: true,
            paff_ref_list: None,
            forced_intra: None,
        }
    }

    /// Writes `mb_qp_delta` (H.264 7.4.5) and advances the running QP.
    ///
    /// QP is constant within a slice, so the delta is 0 today. Clamping keeps
    /// a future per-MB QP mode from writing a value outside the spec range,
    /// and the running QP follows the QP the decoder reconstructs.
    fn write_mb_qp_delta(&mut self, bw: &mut BitWriter) {
        let delta = mb_qp_delta(self.last_qp, i32::from(self.qp));
        bw.put_se(delta);
        self.last_qp += delta;
    }

    /// Enables MBAFF pair syntax: CAVLC then writes
    /// `mb_field_decoding_flag` once per macroblock pair.
    pub fn set_mbaff(&mut self, mbaff: bool) {
        self.mbaff = mbaff;
    }

    /// Selects how the pairs of the picture choose between frame and field
    /// decoding.
    pub fn set_pair_field_mode(&mut self, mode: PairFieldMode) {
        self.field_mode = mode;
    }

    /// Codes the picture as one PAFF field: every macroblock is field-coded
    /// (no pair flag is written) and rows of `bottom`'s parity are addressed
    /// through a doubled stride. Macroblock coordinates stay in frame space
    /// (row `2r + bottom` for field row `r`), exactly like the decoder's
    /// field MB addressing.
    pub fn set_field_picture(&mut self, bottom: bool) {
        self.field_picture = Some(bottom);
        self.mb_field.fill(true);
    }

    /// Sets the PAFF field-picture reference list (see `paff_ref_list`):
    /// raw reference indices of this slice are positions in `list`, not the
    /// MBAFF field index domain.
    pub fn set_paff_ref_list(&mut self, list: Vec<(usize, u8)>) {
        self.paff_ref_list = Some(list);
    }

    /// Forces the macroblocks selected by `mask` (raster order) to intra
    /// coding: intra refresh codes a moving band of macroblock rows as intra
    /// in P pictures so the picture is progressively refreshed without IDR
    /// bitrate spikes.
    pub fn set_forced_intra(&mut self, mask: Vec<bool>) {
        debug_assert_eq!(mask.len(), self.is_intra.len());
        self.forced_intra = Some(mask);
    }

    /// Whether the macroblock at `(mb_x, mb_y)` is forced to intra coding.
    fn is_forced_intra(&self, mb_x: usize, mb_y: usize) -> bool {
        self.forced_intra
            .as_ref()
            .is_some_and(|mask| mask[mb_y * self.mb_width + mb_x])
    }

    /// Starts a macroblock pair: fixes its field/frame decision and the mode
    /// the decoder will carry if the pair is coded without a flag.
    fn begin_pair(&mut self, mb_x: usize, mb_y: usize) {
        if !self.mbaff || !mb_y.is_multiple_of(2) {
            return;
        }
        self.current_pair_field = pair_is_field(self.field_mode, mb_y);
        self.pair_field_written = false;
        if mb_x == 0 && mb_y >= 2 {
            // First pair of a row: the decoder predicts the carried flag from
            // the pair above (FFmpeg predict_field_decoding_flag,
            // h264_slice.c:2630), not from the last pair of the previous row.
            self.last_pair_field = self.mb_field[(mb_y - 1) * self.mb_width];
        }
        // A fully skipped pair writes no flag: the decoder keeps the previous
        // one, so skipping is only allowed when both agree.
        self.skip_allowed = self.current_pair_field == self.last_pair_field;
        self.note_pair_field(mb_x, mb_y);
    }

    /// Writes `mb_field_decoding_flag` for the current pair if the syntax
    /// still needs it, and records the mode of both macroblocks of the pair.
    ///
    /// CAVLC reads it at the top macroblock of a pair, right after a flushed
    /// `mb_skip_run` when the run ends there (FFmpeg h264_cavlc.c:689-701).
    fn put_pair_field_flag(&mut self, bw: &mut BitWriter, mb_x: usize, mb_y: usize) {
        if self.mbaff && !self.pair_field_written {
            bw.put_bit(self.current_pair_field); // mb_field_decoding_flag
            self.pair_field_written = true;
            self.last_pair_field = self.current_pair_field;
            // The flag is now in the bitstream: the rest of the pair may skip.
            self.skip_allowed = true;
        }
        self.note_pair_field(mb_x, mb_y);
    }

    /// Records the pair mode of `(mb_x, mb_y)` for both macroblocks of the
    /// pair; the flag applies to the whole pair (H.264 7.4.4).
    fn note_pair_field(&mut self, mb_x: usize, mb_y: usize) {
        if !self.mbaff {
            return;
        }
        let field = self.current_pair_field;
        let pair_top = mb_y & !1;
        for row in pair_top..pair_top + 2 {
            self.mb_field[row * self.mb_width + mb_x] = field;
        }
    }

    /// Whether the macroblock at `(mb_x, mb_y)` is field-coded in this
    /// picture: a PAFF field picture is field-coded throughout, an MBAFF pair
    /// carries the decision in `mb_field_decoding_flag`.
    fn is_field(&self, mb_x: usize, mb_y: usize) -> bool {
        (self.mbaff || self.field_picture.is_some()) && self.mb_field[mb_y * self.mb_width + mb_x]
    }

    /// Sample view of one macroblock: the offset of its first coded sample
    /// and the distance between successive coded rows.
    ///
    /// A field-coded MBAFF macroblock addresses one field of the pair's
    /// 32-frame-row region, so rows are two frame rows apart (H.264 6.4.3,
    /// FFmpeg h264_mb_template.c MB_FIELD linesize adjustment).
    fn view(&self, mb_x: usize, mb_y: usize, stride: usize, mb_rows: usize) -> MbView {
        if self.is_field(mb_x, mb_y) {
            let pair_top = mb_y & !1;
            MbView {
                base: (pair_top * mb_rows + (mb_y & 1)) * stride,
                stride: 2 * stride,
            }
        } else {
            MbView {
                base: mb_y * mb_rows * stride,
                stride,
            }
        }
    }

    /// Luma sample view of the macroblock (16 rows per MB).
    fn luma_view(&self, mb_x: usize, mb_y: usize) -> MbView {
        self.view(mb_x, mb_y, self.luma_stride, 16)
    }

    /// Chroma sample view of the macroblock (8 rows per MB in 4:2:0).
    fn chroma_view(&self, mb_x: usize, mb_y: usize) -> MbView {
        self.view(mb_x, mb_y, self.chroma_stride, 8)
    }

    /// Whether the top neighbour exists for intra prediction. In field mode
    /// the row above is the previous field row, two frame rows up, so the
    /// first pair has none.
    fn has_top_mb(&self, mb_x: usize, mb_y: usize) -> bool {
        if self.is_field(mb_x, mb_y) {
            mb_y >= 2
        } else {
            mb_y > 0
        }
    }

    /// Frame-domain indices of the MB left of and above `(mb_x, mb_y)` for
    /// neighbour context derivation (H.264 6.4.7, FFmpeg fill_decode_neighbors).
    ///
    /// In field mode the macroblock above is the one two rows up (the previous
    /// field row) when the pair above is field-coded, and the bottom MB of
    /// that pair when it is frame-coded (h264_mvpred.h:530-537).
    fn context_neighbors(&self, mb_x: usize, mb_y: usize) -> (Option<usize>, Option<usize>) {
        let idx = mb_y * self.mb_width + mb_x;
        let left = if mb_x > 0 { Some(idx - 1) } else { None };
        let top = if mb_y == 0 {
            None
        } else if !self.is_field(mb_x, mb_y) {
            Some(idx - self.mb_width)
        } else if mb_y < 2 {
            None
        } else if mb_y % 2 == 1 || self.mb_field[(mb_y - 2) * self.mb_width + mb_x] {
            Some(idx - 2 * self.mb_width)
        } else {
            // Pair above is frame-coded: its bottom MB holds the field row above.
            Some(idx - self.mb_width)
        };
        (left, top)
    }

    /// Left 4x4 block source for current luma block row `row` when the left
    /// pair is coded in the other field/frame mode.
    ///
    /// Mirrors FFmpeg: `left_block_options` (h264_mvpred.h:491-496) picks
    /// which block rows of the left macroblock supply the context, and the
    /// `left_xy` selection (h264_mvpred.h:509-540) picks which macroblock of
    /// the left pair. A field macroblock spans the whole 32-row pair region,
    /// so its block rows 0/2 hold the frame content of the pair's top/bottom
    /// half. Returns `(mb_index, block_row)` in raster-order arrays.
    fn left_luma_source(&self, mb_x: usize, mb_y: usize, row: usize) -> Option<(usize, usize)> {
        if mb_x == 0 {
            return None;
        }
        let cur_field = self.is_field(mb_x, mb_y);
        let left = mb_y * self.mb_width + mb_x - 1;
        if self.mb_field[left] == cur_field {
            return Some((left, row));
        }
        let pair_top = mb_y & !1;
        let left_top = pair_top * self.mb_width + mb_x - 1;
        Some(if cur_field {
            // Current field, left frame: rows 0-1 read the left pair's top
            // MB, rows 2-3 its bottom MB, always at rows 0 and 2.
            if row < 2 {
                (left_top, [0, 2][row])
            } else {
                (left_top + self.mb_width, [0, 2][row - 2])
            }
        } else if mb_y & 1 == 0 {
            // Top pair, current frame, left field: FFmpeg points LTOP/LBOT
            // at the left pair's top MB, reading its rows 0,0,1,1.
            (left_top, [0, 0, 1, 1][row])
        } else {
            // Bottom pair, current frame, left field: same MB, rows 2,2,3,3.
            (left_top, [2, 2, 3, 3][row])
        })
    }

    /// Chroma counterpart of [`Self::left_luma_source`] for 4:2:0: returns
    /// `(mb_index, block)` with `block` in raster order (0..4) of the 2x2
    /// chroma grid. FFmpeg's left_block chroma entries are 1 (option 0/2),
    /// 5 (option 1) in its 4-wide chroma grid, i.e. raster 1 and 3.
    fn left_chroma_source(&self, mb_x: usize, mb_y: usize, row: usize) -> Option<(usize, usize)> {
        if mb_x == 0 {
            return None;
        }
        let cur_field = self.is_field(mb_x, mb_y);
        let left = mb_y * self.mb_width + mb_x - 1;
        let right_column = row * 2 + 1;
        if self.mb_field[left] == cur_field {
            return Some((left, right_column));
        }
        let pair_top = mb_y & !1;
        let left_top = pair_top * self.mb_width + mb_x - 1;
        Some(if cur_field {
            // Current field, left frame: row 0 from the left pair's top MB,
            // row 1 from its bottom MB, both at chroma block 1.
            if row == 0 {
                (left_top, 1)
            } else {
                (left_top + self.mb_width, 1)
            }
        } else if mb_y & 1 == 0 {
            (left_top, 1)
        } else {
            (left_top, 3)
        })
    }

    /// Sets the number of active list-0 references of the slice.
    pub fn set_ref_count(&mut self, count: usize) {
        self.ref_count_l0 = count;
    }

    /// Highest list-0 reference index any partition selected so far.
    pub fn max_ref_l0(&self) -> u8 {
        self.max_ref_l0
    }

    /// Number of field-coded inter macroblocks coded (skip or 16x16).
    pub fn field_inter_mbs(&self) -> u32 {
        self.field_inter_mbs
    }
    /// Whether any macroblock so far was coded as P_8x8.
    pub fn used_p8x8(&self) -> bool {
        self.used_p8x8
    }

    /// Whether any macroblock so far was coded as P_16x8 or P_8x16.
    pub fn used_p16x8(&self) -> bool {
        self.used_p16x8
    }

    /// Captures this picture's motion data for a later B picture's direct
    /// mode: list-0 MVs and reference indices per 4x4 block, raw list-0
    /// references per 8x8 block and the per-MB partition classification.
    pub fn snapshot_colocated(&self) -> ColocatedPic {
        let mb_height = self.mv_ctx.mb_height as usize;
        let mb_count = self.mb_width * mb_height;
        let mut blocks_l0 = Vec::with_capacity(mb_count * 16);
        let mut raw_l0 = vec![-1i8; mb_count * 4];
        for mb_y in 0..mb_height {
            for mb_x in 0..self.mb_width {
                let idx = mb_y * self.mb_width + mb_x;
                for blk in 0..16 {
                    blocks_l0.push(self.mv_ctx.get(mb_x as u32, mb_y as u32, blk));
                }
                if !self.is_intra[idx] {
                    for g in 0..4usize {
                        // Top-left 4x4 block of the 8x8 partition.
                        let blk = (g / 2) * 8 + (g % 2) * 2;
                        // Own-domain index: field indices of a field-coded
                        // macroblock, exactly what FFmpeg's ref_index holds
                        // when direct prediction reads it back.
                        raw_l0[idx * 4 + g] = self.mv_ctx.raw_l0(mb_x as u32, mb_y as u32, blk);
                    }
                }
            }
        }
        ColocatedPic {
            blocks_l0,
            raw_l0,
            kind: self.mb_kind.clone(),
            mb_field: self.mb_field.clone(),
        }
    }

    /// Per-macroblock information for the in-loop deblocking filter, in
    /// raster order (H.264 8.7).
    ///
    /// Mirrors the decoder's `store_deblock_info`: the non-zero counts come
    /// from the same CAVLC totals the bitstream carries, and inter blocks
    /// report their motion vector and reference picture. `ref_pocs` maps a
    /// reference index to a picture identity for each list: the decoder
    /// compares them for equality (same reference -> boundary strength drops),
    /// so they must be the actual reference POCs. List 1 empty means a P
    /// (single list) picture.
    pub fn deblock_info(&self, ref_pocs: [&[i32]; 2]) -> Vec<MbDeblockInfo> {
        let mb_count = self.is_intra.len();
        let mut infos = Vec::with_capacity(mb_count);
        for mb_idx in 0..mb_count {
            let mb_x = mb_idx % self.mb_width;
            let mb_y = mb_idx / self.mb_width;
            let is_intra = self.is_intra[mb_idx];
            let transform_8x8 = self.transform_8x8[mb_idx];
            let mut info = MbDeblockInfo {
                is_intra,
                qp: self.qp,
                list_count: if ref_pocs[1].is_empty() { 1 } else { 2 },
                transform_8x8,
                // The pair's field flag drives the field-aware edge filters.
                mb_field: self.mb_field[mb_idx],
                ..MbDeblockInfo::default()
            };
            for y4 in 0..4 {
                for x4 in 0..4 {
                    let blk = y4 * 4 + x4;
                    info.non_zero_count[blk] =
                        self.nnz_luma[(mb_y * 4 + y4) * self.mb_width * 4 + mb_x * 4 + x4];
                    if !is_intra {
                        // The deblocker compares reference identities: the
                        // decoder numbers them DPB slot * 4 + field parity
                        // (FFmpeg ref2frm). A POC stands in for the slot;
                        // parity 3 is a frame reference, 1/2 the fields of a
                        // field-coded MBAFF macroblock (raw index domain).
                        let field = info.mb_field;
                        let (mv, ref_idx) = self.mv_ctx.get(mb_x as u32, mb_y as u32, blk);
                        info.mv[blk] = mv;
                        // FFmpeg's ref2frm numbers a frame reference
                        // 4 * slot + 3 and a field reference 4 * slot + 1 +
                        // (raw & 1): ref_index holds the parsed raw index,
                        // the (16 + raw) ^ (mb_y & 1) field view selection
                        // happens later in MC and never reaches it.
                        let field_id = |poc: i32, raw: i8| poc * 4 + 1 + i32::from(raw & 1);
                        info.ref_poc[blk] = if ref_idx >= 0 {
                            let poc = ref_pocs[0].get(ref_idx as usize).copied().unwrap_or(0);
                            if let Some(list) = &self.paff_ref_list {
                                // PAFF: the entry parity is the identity's
                                // low bits (1 top, 2 bottom); the raw list
                                // index alone does not carry it.
                                let raw = self.mv_ctx.raw_l0(mb_x as u32, mb_y as u32, blk);
                                let parity = list
                                    .get(raw.max(0) as usize)
                                    .map_or(1 + ((raw & 1) as u8), |e| e.1);
                                poc * 4 + i32::from(parity)
                            } else if field {
                                let raw = self.mv_ctx.raw_l0(mb_x as u32, mb_y as u32, blk);
                                field_id(poc, raw)
                            } else {
                                poc * 4 + 3
                            }
                        } else {
                            i32::MIN
                        };
                        let (mv_l1, ref_idx_l1) = self.mv_ctx.get_l1(mb_x as u32, mb_y as u32, blk);
                        info.mv_l1[blk] = mv_l1;
                        info.ref_poc_l1[blk] = if ref_idx_l1 >= 0 {
                            let poc = ref_pocs[1].get(ref_idx_l1 as usize).copied().unwrap_or(0);
                            if field {
                                let raw = self.mv_ctx.raw_l1(mb_x as u32, mb_y as u32, blk);
                                field_id(poc, raw)
                            } else {
                                poc * 4 + 3
                            }
                        } else {
                            i32::MIN
                        };
                    }
                }
            }
            for y2 in 0..2 {
                for x2 in 0..2 {
                    let blk = (mb_y * 2 + y2) * self.mb_width * 2 + mb_x * 2 + x2;
                    info.non_zero_count[16 + y2 * 2 + x2] = self.nnz_cb[blk];
                    info.non_zero_count[20 + y2 * 2 + x2] = self.nnz_cr[blk];
                }
            }
            if transform_8x8 {
                // CAVLC 8x8 DCT: the effective CBP for deblocking comes from
                // the summed NNZ stored at each 8x8 block's first raster
                // position (FFmpeg h264_slice.c fill_filter_caches).
                const FIRST_RASTER: [usize; 4] = [0, 2, 8, 10];
                for (i, raster) in FIRST_RASTER.iter().enumerate() {
                    let (by, bx) = (raster / 4, raster % 4);
                    if self.nnz_luma[(mb_y * 4 + by) * self.mb_width * 4 + mb_x * 4 + bx] > 0 {
                        info.cbp |= 1 << i;
                    }
                }
            }
            infos.push(info);
        }
        infos
    }

    /// Non-zero count of the 4x4 luma block to the left of / above `(x4, y4)`.
    fn nc_luma(&self, mb_x: usize, mb_y: usize, bx: usize, by: usize) -> i32 {
        let width = self.mb_width * 4;
        let x4 = mb_x * 4 + bx;
        let y4 = mb_y * 4 + by;
        let left = if bx > 0 {
            Some(self.nnz_luma[y4 * width + x4 - 1])
        } else if let Some((mb, row)) = self.left_luma_source(mb_x, mb_y, by) {
            Some(
                self.nnz_luma
                    [(mb / self.mb_width * 4 + row) * width + (mb % self.mb_width) * 4 + 3],
            )
        } else {
            None
        };
        // In field mode the block above row 0 is the last row of the previous
        // field macroblock, not of the frame row above (FFmpeg fill_decode_caches).
        let top = if by > 0 {
            Some(self.nnz_luma[(y4 - 1) * width + x4])
        } else if let Some(top_mb) = self.context_neighbors(mb_x, mb_y).1 {
            let row = (top_mb / self.mb_width) * 4 + 3;
            Some(self.nnz_luma[row * width + x4])
        } else {
            None
        };
        merge_nc(left, top)
    }

    /// Non-zero count of the chroma 4x4 block to the left of / above `(x2, y2)`.
    fn nc_chroma(&self, plane: usize, mb_x: usize, mb_y: usize, bx: usize, by: usize) -> i32 {
        let width = self.mb_width * 2;
        let nz = if plane == 0 {
            &self.nnz_cb
        } else {
            &self.nnz_cr
        };
        let x2 = mb_x * 2 + bx;
        let y2 = mb_y * 2 + by;
        let left = if bx > 0 {
            Some(nz[y2 * width + x2 - 1])
        } else if let Some((mb, block)) = self.left_chroma_source(mb_x, mb_y, by) {
            Some(
                nz[(mb / self.mb_width * 2 + block / 2) * width
                    + (mb % self.mb_width) * 2
                    + block % 2],
            )
        } else {
            None
        };
        let top = if by > 0 {
            Some(nz[(y2 - 1) * width + x2])
        } else if let Some(top_mb) = self.context_neighbors(mb_x, mb_y).1 {
            let row = (top_mb / self.mb_width) * 2 + 1;
            Some(nz[row * width + x2])
        } else {
            None
        };
        merge_nc(left, top)
    }

    /// Marks every block of an I_PCM macroblock as fully non-zero, matching
    /// the decoder's neighbour context for PCM.
    fn set_nnz_pcm(&mut self, mb_x: usize, mb_y: usize) {
        let luma_width = self.mb_width * 4;
        for y in 0..4 {
            for x in 0..4 {
                self.nnz_luma[(mb_y * 4 + y) * luma_width + mb_x * 4 + x] = 16;
            }
        }
        let chroma_width = self.mb_width * 2;
        for y in 0..2 {
            for x in 0..2 {
                let idx = (mb_y * 2 + y) * chroma_width + mb_x * 2 + x;
                self.nnz_cb[idx] = 16;
                self.nnz_cr[idx] = 16;
            }
        }
    }

    fn clear_nnz(&mut self, mb_x: usize, mb_y: usize) {
        let luma_width = self.mb_width * 4;
        for y in 0..4 {
            for x in 0..4 {
                self.nnz_luma[(mb_y * 4 + y) * luma_width + mb_x * 4 + x] = 0;
            }
        }
        let chroma_width = self.mb_width * 2;
        for y in 0..2 {
            for x in 0..2 {
                let idx = (mb_y * 2 + y) * chroma_width + mb_x * 2 + x;
                self.nnz_cb[idx] = 0;
                self.nnz_cr[idx] = 0;
            }
        }
    }

    /// Encodes one macroblock of an I slice, choosing between I_16x16,
    /// I_4x4, I_8x8 and I_PCM by rate-distortion.
    pub fn encode_mb(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        pcm: PcmMode,
    ) {
        // An I slice has no inter macroblock types.
        self.is_intra[mb_y * self.mb_width + mb_x] = true;
        self.mb_kind[mb_y * self.mb_width + mb_x] = MBK_INTRA;
        self.transform_8x8[mb_y * self.mb_width + mb_x] = false;
        if self.mbaff && mb_y.is_multiple_of(2) {
            // Every pair of an I slice is coded: the flag is at the top MB.
            self.begin_pair(mb_x, mb_y);
            self.put_pair_field_flag(bw, mb_x, mb_y);
        }
        self.sync_mv_field(mb_x, mb_y);
        if pcm == PcmMode::Force {
            self.write_pcm(bw, source, recon, mb_x, mb_y, 0);
            self.mark_dc_modes(mb_x, mb_y);
            return;
        }
        let (_, kind, _) = self.choose_intra(bw, source, recon, mb_x, mb_y, 0, pcm);
        match kind {
            IntraKind::I16x16 => {
                self.write_i16x16(bw, source, recon, mb_x, mb_y, 0);
            }
            IntraKind::I4x4 => {
                self.write_i4x4(bw, source, recon, mb_x, mb_y, 0);
            }
            IntraKind::I8x8 => {
                self.write_i8x8(bw, source, recon, mb_x, mb_y, 0);
            }
            IntraKind::Pcm => {
                self.write_pcm(bw, source, recon, mb_x, mb_y, 0);
            }
        }
        if !matches!(kind, IntraKind::I4x4 | IntraKind::I8x8) {
            self.mark_dc_modes(mb_x, mb_y);
        }
    }

    /// Rate-distortion choice among the enabled intra modes. Every candidate
    /// is coded into `bw`/`recon` and rolled back; the winner is returned as
    /// `(cost, kind, squared error)`.
    // Same natural grouping as the macroblock writers: pictures, position,
    // mb_type offset and PCM policy.
    #[allow(clippy::too_many_arguments)]
    fn choose_intra(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        mb_type_offset: u32,
        pcm: PcmMode,
    ) -> (f64, IntraKind, u64) {
        let state = self.save_state(bw, recon, mb_x, mb_y);
        let start = bw.bits_written();
        let ssd = self.write_i16x16(bw, source, recon, mb_x, mb_y, mb_type_offset);
        let bits = bw.bits_written() - start;
        self.restore_state(bw, recon, mb_x, mb_y, state);
        let mut best = (
            bits as f64 + ssd as f64 / self.lambda2,
            IntraKind::I16x16,
            ssd,
        );
        if pcm == PcmMode::Fallback && self.prefer_pcm(bits, ssd) {
            let cost = 3081.0; // mb_type + alignment + 3072 sample bits
            if cost < best.0 {
                best = (cost, IntraKind::Pcm, 0);
            }
        }
        if self.intra.i4x4 {
            let state = self.save_state(bw, recon, mb_x, mb_y);
            let start = bw.bits_written();
            let ssd = self.write_i4x4(bw, source, recon, mb_x, mb_y, mb_type_offset);
            let bits = bw.bits_written() - start;
            self.restore_state(bw, recon, mb_x, mb_y, state);
            let cost = bits as f64 + ssd as f64 / self.lambda2;
            if cost < best.0 {
                best = (cost, IntraKind::I4x4, ssd);
            }
        }
        if self.intra.i8x8 {
            let state = self.save_state(bw, recon, mb_x, mb_y);
            let start = bw.bits_written();
            let ssd = self.write_i8x8(bw, source, recon, mb_x, mb_y, mb_type_offset);
            let bits = bw.bits_written() - start;
            self.restore_state(bw, recon, mb_x, mb_y, state);
            let cost = bits as f64 + ssd as f64 / self.lambda2;
            if cost < best.0 {
                best = (cost, IntraKind::I8x8, ssd);
            }
        }
        best
    }

    /// Chooses the Intra chroma prediction mode over both 8x8 planes by SAD,
    /// writes the prediction into the reconstruction and returns the mode
    /// (H.264 8.3.1.3 numbering: 0 = DC, 1 = horizontal, 2 = vertical,
    /// 3 = plane).
    fn predict_chroma(
        &self,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
    ) -> u8 {
        let view = self.chroma_view(mb_x, mb_y);
        let cx = mb_x * 8;
        let has_top = self.has_top_mb(mb_x, mb_y);
        let has_left = mb_x > 0;
        let (top_cb, left_cb, tl_cb) = gather::<8>(&recon.cb, view, cx, 0, has_top, has_left);
        let (top_cr, left_cr, tl_cr) = gather::<8>(&recon.cr, view, cx, 0, has_top, has_left);
        let mut chroma_mode = 0u8;
        let mut best_chroma_pred = ([0u8; 64], [0u8; 64]);
        let mut best_chroma_sad = u32::MAX;
        for mode in 0..4u8 {
            if !chroma_mode_available(mode, has_top, has_left) {
                continue;
            }
            let mut pred_cb = [0u8; 64];
            let mut pred_cr = [0u8; 64];
            intra_pred::predict_chroma_8x8(
                &mut pred_cb,
                8,
                mode,
                &top_cb,
                &left_cb,
                tl_cb,
                has_top,
                has_left,
            );
            intra_pred::predict_chroma_8x8(
                &mut pred_cr,
                8,
                mode,
                &top_cr,
                &left_cr,
                tl_cr,
                has_top,
                has_left,
            );
            let sad = sad_block(&source.cb, view, cx, 0, &pred_cb, 8)
                + sad_block(&source.cr, view, cx, 0, &pred_cr, 8);
            if sad < best_chroma_sad {
                best_chroma_sad = sad;
                chroma_mode = mode;
                best_chroma_pred = (pred_cb, pred_cr);
            }
        }
        for (plane, pred) in [
            (&mut recon.cb, &best_chroma_pred.0),
            (&mut recon.cr, &best_chroma_pred.1),
        ] {
            for j in 0..8 {
                let row = view.at(cx, j);
                plane[row..row + 8].copy_from_slice(&pred[j * 8..(j + 1) * 8]);
            }
        }
        chroma_mode
    }

    /// Transforms, quantizes and reconstructs one 4x4 luma block against a
    /// prediction, returning the levels in scan order, the reconstruction
    /// and its squared error.
    fn try_code_4x4(
        &self,
        source: &PaddedPlanes,
        view: MbView,
        x: usize,
        y: usize,
        pred: &[u8; 16],
        scan: &[u8; 16],
    ) -> ([i32; 16], [u8; 16], u64) {
        let mut residual = [0i32; 16];
        for j in 0..4 {
            for i in 0..4 {
                let idx = view.at(x + i, y + j);
                residual[j * 4 + i] = i32::from(source.luma[idx]) - i32::from(pred[j * 4 + i]);
            }
        }
        let coeffs = forward_4x4(&residual);
        let dequant_luma = &self.dequant.coeffs[0][self.qp as usize];
        let mut levels = [0i32; 16];
        for (k, level) in levels.iter_mut().enumerate() {
            let raster = scan[k] as usize;
            *level = quantize_ac(coeffs[raster], dequant_luma[raster], raster);
        }
        let mut coeffs = [0i16; 16];
        for k in 0..16 {
            coeffs[scan[k] as usize] = levels[k] as i16;
        }
        dequant::dequant_4x4(&mut coeffs, dequant_luma);
        let mut block = *pred;
        idct::idct4x4_add(&mut block, 4, &mut coeffs);
        let mut ssd = 0u64;
        for j in 0..4 {
            for i in 0..4 {
                let idx = view.at(x + i, y + j);
                ssd += u64::from(source.luma[idx].abs_diff(block[j * 4 + i])).pow(2);
            }
        }
        (levels, block, ssd)
    }

    /// 8x8 counterpart of [`Self::try_code_4x4`] using the 8x8 transform.
    fn try_code_8x8(
        &mut self,
        source: &PaddedPlanes,
        view: MbView,
        x: usize,
        y: usize,
        pred: &[u8; 64],
    ) -> ([i32; 64], [u8; 64], u64) {
        let mut residual = [0i32; 64];
        for j in 0..8 {
            for i in 0..8 {
                let idx = view.at(x + i, y + j);
                residual[j * 8 + i] = i32::from(source.luma[idx]) - i32::from(pred[j * 8 + i]);
            }
        }
        let levels = {
            let quant = self.quant8();
            quant.quantize(&residual)
        };
        let mut coeffs = [0i16; 64];
        for (dst, &level) in coeffs.iter_mut().zip(levels.iter()) {
            *dst = level as i16;
        }
        dequant::dequant_8x8(&mut coeffs, &self.dequant8.coeffs[0][self.qp as usize]);
        let mut block = *pred;
        idct::idct8x8_add(&mut block, 8, &mut coeffs);
        let mut ssd = 0u64;
        for j in 0..8 {
            for i in 0..8 {
                let idx = view.at(x + i, y + j);
                ssd += u64::from(source.luma[idx].abs_diff(block[j * 8 + i])).pow(2);
            }
        }
        (levels, block, ssd)
    }

    /// The 8x8 quantizer for the current QP, built on first use.
    fn quant8(&mut self) -> &Quant8 {
        if self.quant8.is_none() {
            let dequant = &self.dequant8.coeffs[0][self.qp as usize];
            self.quant8 = Some(Quant8::new(dequant));
        }
        self.quant8.as_ref().unwrap()
    }

    /// Writes the Intra_4x4 prediction mode syntax of one I_NxN macroblock
    /// (H.264 7.3.4.3): `prev_intra4x4_pred_mode_flag` and
    /// `rem_intra4x4_pred_mode`, with the most probable mode derived from the
    /// already-coded left and top neighbours (8.3.1.1).
    ///
    /// `modes` is in raster order within the macroblock and `step` is 1 for
    /// the 4x4 transform and 4 when one mode per 8x8 block is signalled.
    /// Most probable Intra_4x4/8x8 prediction mode (H.264 8.3.1.1) from the
    /// already-coded neighbours: inside the macroblock from `cache`, at its
    /// border from the stored modes of the left/top macroblock.
    fn predicted_intra_mode(
        &self,
        mb_x: usize,
        mb_y: usize,
        cache: &[i8; 16],
        raster: usize,
    ) -> u8 {
        let bx = raster % 4;
        let by = raster / 4;
        let width4 = self.mb_width * 4;
        let (_, top_mb) = self.context_neighbors(mb_x, mb_y);
        let left = if bx > 0 {
            cache[raster - 1]
        } else if let Some((lm, lrow)) = self.left_luma_source(mb_x, mb_y, by) {
            let row = (lm / self.mb_width) * 4 + lrow;
            self.intra_modes[row * width4 + (lm % self.mb_width) * 4 + 3] as i8
        } else {
            -1
        };
        // In field mode the MB above is the previous field row, so its bottom
        // row is the row above block row 0 (FFmpeg fill_decode_caches).
        let top = if by > 0 {
            cache[raster - 4]
        } else if let Some(tm) = top_mb {
            let row = (tm / self.mb_width) * 4 + 3;
            self.intra_modes[row * width4 + (tm % self.mb_width) * 4 + bx] as i8
        } else {
            -1
        };
        if left < 0 || top < 0 {
            2 // DC
        } else {
            (left as u8).min(top as u8)
        }
    }

    fn write_intra_modes(
        &mut self,
        bw: &mut BitWriter,
        mb_x: usize,
        mb_y: usize,
        modes: &[u8; 16],
        step: usize,
    ) {
        let width4 = self.mb_width * 4;
        let mut cache = [-1i8; 16];
        let mut scan_idx = 0;
        while scan_idx < 16 {
            let raster = SCAN_TO_RASTER[scan_idx];
            let predicted = self.predicted_intra_mode(mb_x, mb_y, &cache, raster);
            let mode = modes[raster];
            if mode == predicted {
                bw.put_bit(true);
            } else {
                bw.put_bit(false);
                bw.put_bits(u32::from(if mode < predicted { mode } else { mode - 1 }), 3);
            }
            if step == 4 {
                for k in 0..4 {
                    cache[SCAN_TO_RASTER[scan_idx + k]] = mode as i8;
                }
            } else {
                cache[raster] = mode as i8;
            }
            scan_idx += step;
        }
        for raster in 0..16 {
            self.intra_modes[(mb_y * 4 + raster / 4) * width4 + mb_x * 4 + raster % 4] =
                modes[raster];
        }
    }

    /// CABAC variant of [`Self::write_intra_modes`]: the same most-probable
    /// mode derivation, coded with contexts 68/69.
    fn write_intra_modes_cabac(
        &mut self,
        cabac: &mut CabacSlice,
        mb_x: usize,
        mb_y: usize,
        modes: &[u8; 16],
        step: usize,
    ) {
        let width4 = self.mb_width * 4;
        let mut cache = [-1i8; 16];
        let mut scan_idx = 0;
        while scan_idx < 16 {
            let raster = SCAN_TO_RASTER[scan_idx];
            let predicted = self.predicted_intra_mode(mb_x, mb_y, &cache, raster);
            let mode = modes[raster];
            cabac.intra_pred_mode(predicted, mode);
            if step == 4 {
                for k in 0..4 {
                    cache[SCAN_TO_RASTER[scan_idx + k]] = mode as i8;
                }
            } else {
                cache[raster] = mode as i8;
            }
            scan_idx += step;
        }
        for raster in 0..16 {
            self.intra_modes[(mb_y * 4 + raster / 4) * width4 + mb_x * 4 + raster % 4] =
                modes[raster];
        }
    }

    /// Records the neighbour mode context of a macroblock that is not coded
    /// as I_NxN: decoders use Intra_4x4 DC (2) for such neighbours when
    /// `constrained_intra_pred_flag` is 0, which this stream signals.
    fn mark_dc_modes(&mut self, mb_x: usize, mb_y: usize) {
        let width4 = self.mb_width * 4;
        for by in 0..4 {
            for bx in 0..4 {
                self.intra_modes[(mb_y * 4 + by) * width4 + mb_x * 4 + bx] = 2;
            }
        }
    }

    /// Codes the samples of one I_4x4 macroblock: Intra_4x4 prediction with a
    /// per-block mode decision over the nine modes, the 4x4 residual of every
    /// block, and the intra chroma prediction and coding. Returns the modes,
    /// levels and squared reconstruction error; the syntax writers consume it.
    fn code_i4x4(
        &mut self,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
    ) -> I4Coded {
        let luma = self.luma_view(mb_x, mb_y);
        let chroma_v = self.chroma_view(mb_x, mb_y);
        let field = self.is_field(mb_x, mb_y);
        let mb_width = self.mb_width;
        let x0 = mb_x * 16;

        let mut modes = [2u8; 16];
        let mut levels = [[0i32; 16]; 16];
        let mut luma_cbp = 0u32;
        let mut ssd = 0u64;

        for scan in 0..16 {
            let raster = SCAN_TO_RASTER[scan];
            let bx = raster % 4;
            let by = raster / 4;
            let x = x0 + bx * 4;
            let y = by * 4;
            let has_top = by > 0 || if field { mb_y >= 2 } else { mb_y > 0 };
            let has_left = bx > 0 || mb_x > 0;
            let has_top_right = top_right_4x4(mb_x, mb_y, mb_width, bx, by, self.mbaff, field);
            let (top, left, top_left) =
                gather_4x4(&recon.luma, luma, x, y, has_top, has_left, has_top_right);

            let mut best_mode = 2u8;
            let mut best_ssd = u64::MAX;
            let mut best_levels = [0i32; 16];
            let mut best_block = [0u8; 16];
            for mode in 0..9u8 {
                if !mode_allowed(mode, has_top, has_left) {
                    continue;
                }
                let mut pred = [0u8; 16];
                intra_pred::predict_4x4(
                    &mut pred,
                    4,
                    mode,
                    &top,
                    &left,
                    top_left,
                    has_top,
                    has_left,
                    has_top_right,
                );
                let (block_levels, block, block_ssd) =
                    self.try_code_4x4(source, luma, x, y, &pred, coeff_scan_4x4(field));
                if block_ssd < best_ssd {
                    best_ssd = block_ssd;
                    best_mode = mode;
                    best_levels = block_levels;
                    best_block = block;
                }
            }
            for j in 0..4 {
                let row = luma.at(x, y + j);
                recon.luma[row..row + 4].copy_from_slice(&best_block[j * 4..j * 4 + 4]);
            }
            modes[raster] = best_mode;
            levels[raster] = best_levels;
            if best_levels.iter().any(|&c| c != 0) {
                luma_cbp |= 1 << ((by / 2) * 2 + bx / 2);
            }
            ssd += best_ssd;
        }

        // --- Chroma: mode decision over both planes, then coding. ---
        let chroma_mode = self.predict_chroma(source, recon, mb_x, mb_y);
        let chroma = self.code_chroma(source, recon, mb_x, mb_y);

        // Chroma distortion of the reconstruction.
        let cx = mb_x * 8;
        for j in 0..8 {
            for i in 0..8 {
                let idx = chroma_v.at(cx + i, j);
                ssd += u64::from(source.cb[idx].abs_diff(recon.cb[idx])).pow(2);
                ssd += u64::from(source.cr[idx].abs_diff(recon.cr[idx])).pow(2);
            }
        }
        I4Coded {
            modes,
            levels,
            luma_cbp,
            chroma_mode,
            chroma,
            ssd,
        }
    }

    /// Codes one I_4x4 macroblock with CAVLC and returns the squared
    /// reconstruction error.
    fn write_i4x4(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        mb_type_offset: u32,
    ) -> u64 {
        let coded = self.code_i4x4(source, recon, mb_x, mb_y);

        // --- Syntax: mb_type, modes, chroma mode, CBP, residuals. ---
        bw.put_ue(mb_type_offset); // I_NxN
        if self.transform_8x8_mode {
            bw.put_bit(false); // transform_size_8x8_flag
        }
        self.write_intra_modes(bw, mb_x, mb_y, &coded.modes, 1);

        bw.put_ue(u32::from(coded.chroma_mode));

        let cbp = coded.luma_cbp | (coded.chroma.cbp << 4);
        write_cbp_intra4x4(bw, cbp);
        if cbp != 0 {
            self.write_mb_qp_delta(bw);
        }

        // Luma blocks in H.264 block scan order (DC is coded in its block).
        // Only the blocks of an 8x8 group whose CBP bit is set are coded: the
        // decoder skips the others and leaves their non-zero counts at 0.
        for scan in 0..16 {
            let raster = SCAN_TO_RASTER[scan];
            let bx = raster % 4;
            let by = raster / 4;
            let group = (by / 2) * 2 + bx / 2;
            let nz = if coded.luma_cbp & (1 << group) != 0 {
                let nc = self.nc_luma(mb_x, mb_y, bx, by);
                write_residual_block(bw, &coded.levels[raster], 16, nc)
            } else {
                0
            };
            self.nnz_luma[(mb_y * 4 + by) * self.mb_width * 4 + mb_x * 4 + bx] = nz;
        }
        self.write_chroma(bw, mb_x, mb_y, &coded.chroma);
        coded.ssd
    }

    /// Codes the samples of one I_8x8 macroblock: Intra_8x8 prediction with a
    /// per-block mode decision and the 8x8 luma transform, plus the intra
    /// chroma prediction and coding. Returns the modes, levels and squared
    /// reconstruction error; the syntax writers consume it.
    fn code_i8x8(
        &mut self,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
    ) -> I8Coded {
        let luma = self.luma_view(mb_x, mb_y);
        let chroma_v = self.chroma_view(mb_x, mb_y);
        let field = self.is_field(mb_x, mb_y);
        let mb_width = self.mb_width;
        let x0 = mb_x * 16;

        let mut modes = [2u8; 16];
        let mut levels = [[0i32; 64]; 4];
        let mut luma_cbp = 0u32;
        let mut ssd = 0u64;

        for i8x8 in 0..4 {
            let bx8 = i8x8 % 2;
            let by8 = i8x8 / 2;
            let x = x0 + bx8 * 8;
            let y = by8 * 8;
            let has_top = by8 > 0 || if field { mb_y >= 2 } else { mb_y > 0 };
            let has_left = bx8 > 0 || mb_x > 0;
            let has_top_right = top_right_8x8(mb_x, mb_y, mb_width, bx8, by8, self.mbaff, field);
            let has_top_left = top_left_available(mb_x, mb_y, bx8, by8, field);
            let (top, left, top_left) =
                gather_8x8(&recon.luma, luma, x, y, has_top, has_left, has_top_right);

            let mut best_mode = 2u8;
            let mut best_ssd = u64::MAX;
            let mut best_levels = [0i32; 64];
            let mut best_block = [0u8; 64];
            for mode in 0..9u8 {
                if !mode_allowed(mode, has_top, has_left) {
                    continue;
                }
                let mut pred = [0u8; 64];
                intra_pred::predict_8x8l(
                    &mut pred,
                    8,
                    mode,
                    &top,
                    &left,
                    top_left,
                    has_top,
                    has_left,
                    has_top_left,
                    has_top_right,
                );
                let (block_levels, block, block_ssd) = self.try_code_8x8(source, luma, x, y, &pred);
                if block_ssd < best_ssd {
                    best_ssd = block_ssd;
                    best_mode = mode;
                    best_levels = block_levels;
                    best_block = block;
                }
            }
            for j in 0..8 {
                let row = luma.at(x, y + j);
                recon.luma[row..row + 8].copy_from_slice(&best_block[j * 8..j * 8 + 8]);
            }
            for k in 0..4 {
                modes[(by8 * 2 + k / 2) * 4 + bx8 * 2 + k % 2] = best_mode;
            }
            levels[i8x8] = best_levels;
            if best_levels.iter().any(|&c| c != 0) {
                luma_cbp |= 1 << i8x8;
            }
            ssd += best_ssd;
        }

        // --- Chroma: mode decision over both planes, then coding. ---
        let chroma_mode = self.predict_chroma(source, recon, mb_x, mb_y);
        let chroma = self.code_chroma(source, recon, mb_x, mb_y);

        // Chroma distortion of the reconstruction.
        let cx = mb_x * 8;
        for j in 0..8 {
            for i in 0..8 {
                let idx = chroma_v.at(cx + i, j);
                ssd += u64::from(source.cb[idx].abs_diff(recon.cb[idx])).pow(2);
                ssd += u64::from(source.cr[idx].abs_diff(recon.cr[idx])).pow(2);
            }
        }
        self.transform_8x8[mb_y * mb_width + mb_x] = true;
        I8Coded {
            modes,
            levels,
            luma_cbp,
            chroma_mode,
            chroma,
            ssd,
        }
    }

    /// Codes one I_8x8 macroblock with CAVLC and returns the squared
    /// reconstruction error.
    fn write_i8x8(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        mb_type_offset: u32,
    ) -> u64 {
        let coded = self.code_i8x8(source, recon, mb_x, mb_y);
        let mb_width = self.mb_width;
        let luma_cbp = coded.luma_cbp;

        // --- Syntax: mb_type, transform flag, modes, chroma, CBP. ---
        bw.put_ue(mb_type_offset); // I_NxN
        if self.transform_8x8_mode {
            bw.put_bit(true); // transform_size_8x8_flag
        }
        self.write_intra_modes(bw, mb_x, mb_y, &coded.modes, 4);

        bw.put_ue(u32::from(coded.chroma_mode));

        let cbp = luma_cbp | (coded.chroma.cbp << 4);
        write_cbp_intra4x4(bw, cbp);
        if cbp != 0 {
            self.write_mb_qp_delta(bw);
        }

        // 8x8 luma coefficients, four 4x4 scans each, in H.264 block scan
        // order. The decoder sums the four sub-block non-zero counts into the
        // first one, which the neighbour context then sees.
        for i8x8 in 0..4 {
            let mut group_nz = 0u8;
            for i4x4 in 0..4 {
                let scan_idx = i8x8 * 4 + i4x4;
                let raster = SCAN_TO_RASTER[scan_idx];
                let bx = raster % 4;
                let by = raster / 4;
                let position = (mb_y * 4 + by) * mb_width * 4 + mb_x * 4 + bx;
                if luma_cbp & (1 << i8x8) != 0 {
                    let nc = self.nc_luma(mb_x, mb_y, bx, by);
                    let sub = &coeff_scan_8x8_cavlc(self.is_field(mb_x, mb_y))[i4x4];
                    let mut block = [0i32; 16];
                    for (k, coeff) in block.iter_mut().enumerate() {
                        *coeff = coded.levels[i8x8][sub[k] as usize];
                    }
                    let nz = write_residual_block(bw, &block, 16, nc);
                    self.nnz_luma[position] = nz;
                    group_nz += nz;
                } else {
                    self.nnz_luma[position] = 0;
                }
            }
            let first = SCAN_TO_RASTER[i8x8 * 4];
            let first_position = (mb_y * 4 + first / 4) * mb_width * 4 + mb_x * 4 + first % 4;
            self.nnz_luma[first_position] = group_nz.min(16);
        }
        self.write_chroma(bw, mb_x, mb_y, &coded.chroma);
        coded.ssd
    }

    /// Rate-distortion choice of I_PCM over I_16x16: PCM costs 3072 raw bits
    /// plus a header but has zero distortion.
    fn prefer_pcm(&self, bits: usize, ssd: u64) -> bool {
        const PCM_BITS: f64 = 3081.0; // ue(25) + alignment + 3072 sample bits
        bits as f64 + ssd as f64 / self.lambda2 > PCM_BITS
    }

    /// Transforms, quantizes and reconstructs the chroma residual of the
    /// macroblock whose prediction is already in `recon`, returning the coded
    /// levels and the chroma coded_block_pattern. Shared by the intra and
    /// inter macroblock coders.
    fn code_chroma(
        &mut self,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
    ) -> ChromaCoding {
        let view = self.chroma_view(mb_x, mb_y);
        let field = self.is_field(mb_x, mb_y);
        let scan = coeff_scan_4x4(field);
        let cx = mb_x * 8;
        let mut ac_levels = [[[0i32; 15]; 4]; 2];
        let mut dc_levels = [[0i32; 4]; 2];
        let mut has_ac = false;
        let mut has_dc = false;
        for plane in 0..2 {
            let cqp = self.chroma_qp[plane] as usize;
            let mut dc_values = [0i32; 4];
            for blk in 0..4 {
                let bx = blk % 2;
                let by = blk / 2;
                let mut residual = [0i32; 16];
                for j in 0..4 {
                    for i in 0..4 {
                        let idx = view.at(cx + bx * 4 + i, by * 4 + j);
                        let (s, p) = if plane == 0 {
                            (source.cb[idx], recon.cb[idx])
                        } else {
                            (source.cr[idx], recon.cr[idx])
                        };
                        residual[j * 4 + i] = i32::from(s) - i32::from(p);
                    }
                }
                let coeffs = forward_4x4(&residual);
                dc_values[blk] = coeffs[0];
                let dequant = &self.dequant.coeffs[1 + plane][cqp];
                for k in 1..16 {
                    let raster = scan[k] as usize;
                    let level = quantize_ac(coeffs[raster], dequant[raster], raster);
                    ac_levels[plane][blk][k - 1] = level;
                    has_ac |= level != 0;
                }
            }
            let hadamard = hadamard_2x2(&dc_values);
            let dc_scale =
                dequant::dc_dequant_scale(&self.dequant, 1 + plane, self.chroma_qp[plane]);
            for i in 0..4 {
                dc_levels[plane][i] = quantize(hadamard[i], dc_scale as u32, 7);
                has_dc |= dc_levels[plane][i] != 0;
            }
        }
        let cbp = if has_ac {
            2u32
        } else if has_dc {
            1
        } else {
            0
        };

        // Reconstruction, reading the prediction that is already in recon.
        for plane in 0..2 {
            let cqp = self.chroma_qp[plane] as usize;
            let dc_scale =
                dequant::dc_dequant_scale(&self.dequant, 1 + plane, self.chroma_qp[plane]);
            let mut dc_in = [0i16; 4];
            for (dst, &src) in dc_in.iter_mut().zip(dc_levels[plane].iter()) {
                *dst = src as i16;
            }
            let mut dc_out = [0i32; 4];
            idct::chroma_dc_dequant_idct(&mut dc_out, &dc_in, dc_scale);
            let plane_data: &mut [u8] = if plane == 0 {
                &mut recon.cb
            } else {
                &mut recon.cr
            };
            for blk in 0..4 {
                let bx = blk % 2;
                let by = blk / 2;
                let offset = view.at(cx + bx * 4, by * 4);
                if cbp >= 2 {
                    let mut coeffs = [0i16; 16];
                    for k in 1..16 {
                        let raster = scan[k] as usize;
                        coeffs[raster] = ac_levels[plane][blk][k - 1] as i16;
                    }
                    coeffs[0] = dc_out[blk] as i16;
                    dequant::dequant_4x4(&mut coeffs, &self.dequant.coeffs[1 + plane][cqp]);
                    coeffs[0] = dc_out[blk] as i16;
                    idct::idct4x4_add(&mut plane_data[offset..], view.stride, &mut coeffs);
                } else if cbp == 1 {
                    let dc_add = (dc_out[blk] + 32) >> 6;
                    for j in 0..4 {
                        for i in 0..4 {
                            let idx = offset + j * view.stride + i;
                            plane_data[idx] =
                                (i32::from(plane_data[idx]) + dc_add).clamp(0, 255) as u8;
                        }
                    }
                }
            }
        }

        ChromaCoding {
            dc_levels,
            ac_levels,
            cbp,
        }
    }

    /// Writes the chroma residual syntax (DC with nC = -1, then AC blocks) and
    /// updates the chroma non-zero-count context.
    fn write_chroma(
        &mut self,
        bw: &mut BitWriter,
        mb_x: usize,
        mb_y: usize,
        chroma: &ChromaCoding,
    ) {
        if chroma.cbp > 0 {
            for plane in 0..2 {
                write_residual_block(bw, &chroma.dc_levels[plane], 4, -1);
            }
        }
        let width = self.mb_width * 2;
        for plane in 0..2 {
            for blk in 0..4 {
                let bx = blk % 2;
                let by = blk / 2;
                let idx = (mb_y * 2 + by) * width + mb_x * 2 + bx;
                let nz = if chroma.cbp == 2 {
                    let nc = self.nc_chroma(plane, mb_x, mb_y, bx, by);
                    write_residual_block(bw, &chroma.ac_levels[plane][blk], 15, nc)
                } else {
                    0
                };
                if plane == 0 {
                    self.nnz_cb[idx] = nz;
                } else {
                    self.nnz_cr[idx] = nz;
                }
            }
        }
    }

    /// Codes the samples of one I_16x16 macroblock: luma prediction,
    /// transform, quantization and reconstruction, chroma prediction and
    /// chroma residual coding. Returns everything the syntax writers need, so
    /// the CAVLC and CABAC paths share one decision path.
    fn code_i16x16(
        &mut self,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
    ) -> I16Coded {
        let luma = self.luma_view(mb_x, mb_y);
        let chroma_v = self.chroma_view(mb_x, mb_y);
        let field = self.is_field(mb_x, mb_y);
        let scan = coeff_scan_4x4(field);
        let has_top = self.has_top_mb(mb_x, mb_y);
        let has_left = mb_x > 0;
        let x = mb_x * 16;

        // --- Luma 16x16 prediction: SAD over V/H/DC/plane. ---
        let (top, left, top_left) = gather::<16>(&recon.luma, luma, x, 0, has_top, has_left);
        let mut best_pred = [0u8; 256];
        let mut best_mode = 2u8;
        let mut best_sad = u32::MAX;
        for mode in 0..4u8 {
            if !luma_mode_available(mode, has_top, has_left) {
                continue;
            }
            let mut pred = [0u8; 256];
            intra_pred::predict_16x16(
                &mut pred, 16, mode, &top, &left, top_left, has_top, has_left,
            );
            let sad = sad_block(&source.luma, luma, x, 0, &pred, 16);
            if sad < best_sad {
                best_sad = sad;
                best_mode = mode;
                best_pred = pred;
            }
        }
        // The decoder predicts and then adds the residual, so the reference
        // buffer must hold the prediction before reconstruction.
        for j in 0..16 {
            let row = luma.at(x, j);
            recon.luma[row..row + 16].copy_from_slice(&best_pred[j * 16..(j + 1) * 16]);
        }

        // --- Forward transform and quantization. ---
        let mut dc_values = [0i32; 16];
        let mut ac_levels = [[0i32; 15]; 16];
        let mut block_has_ac = [false; 16];
        let dequant_luma = &self.dequant.coeffs[0][self.qp as usize];
        for by in 0..4 {
            for bx in 0..4 {
                let blk = by * 4 + bx;
                let mut residual = [0i32; 16];
                for j in 0..4 {
                    for i in 0..4 {
                        let s = source.luma[luma.at(x + bx * 4 + i, by * 4 + j)];
                        let p = best_pred[(by * 4 + j) * 16 + bx * 4 + i];
                        residual[j * 4 + i] = i32::from(s) - i32::from(p);
                    }
                }
                let coeffs = forward_4x4(&residual);
                dc_values[blk] = coeffs[0];
                for k in 1..16 {
                    let raster = scan[k] as usize;
                    let level = quantize_ac(coeffs[raster], dequant_luma[raster], raster);
                    ac_levels[blk][k - 1] = level;
                    block_has_ac[blk] |= level != 0;
                }
            }
        }

        // Luma DC: 4x4 Hadamard of the sixteen block DCs, then quantization
        // against the DC dequant scale (H.264 8.5.10.1 inverse).
        let hadamard = hadamard_4x4(&dc_values);
        let dc_scale = dequant::dc_dequant_scale(&self.dequant, 0, self.qp);
        let mut dc_levels = [0i32; 16];
        for i in 0..16 {
            dc_levels[i] = quantize(hadamard[i], dc_scale as u32, 6);
        }

        let mut luma_cbp = 0u32;
        for (blk, &has_ac) in block_has_ac.iter().enumerate() {
            if has_ac {
                let group = ((blk / 4) / 2) * 2 + (blk % 4) / 2;
                luma_cbp |= 1 << group;
            }
        }

        // --- Luma reconstruction. ---
        let mut dc_in = [0i16; 16];
        for (dst, &src) in dc_in.iter_mut().zip(dc_levels.iter()) {
            *dst = src as i16;
        }
        let mut dc_out = [0i32; 16];
        idct::luma_dc_dequant_idct(&mut dc_out, &dc_in, dc_scale);
        // The Hadamard output is stored in FFmpeg's block order; re-index it to
        // the raster order the blocks are reconstructed in.
        let dc_out: [i32; 16] = core::array::from_fn(|raster| dc_out[SCAN_TO_RASTER[raster]]);
        for by in 0..4 {
            for bx in 0..4 {
                let blk = by * 4 + bx;
                let offset = luma.at(x + bx * 4, by * 4);
                let group = (by / 2) * 2 + bx / 2;
                if luma_cbp & (1 << group) != 0 {
                    let mut coeffs = [0i16; 16];
                    for k in 1..16 {
                        coeffs[scan[k] as usize] = ac_levels[blk][k - 1] as i16;
                    }
                    coeffs[0] = dc_out[blk] as i16;
                    dequant::dequant_4x4(&mut coeffs, &self.dequant.coeffs[0][self.qp as usize]);
                    coeffs[0] = dc_out[blk] as i16;
                    idct::idct4x4_add(&mut recon.luma[offset..], luma.stride, &mut coeffs);
                } else {
                    let dc_add = (dc_out[blk] + 32) >> 6;
                    for j in 0..4 {
                        for i in 0..4 {
                            let idx = offset + j * luma.stride + i;
                            recon.luma[idx] =
                                (i32::from(recon.luma[idx]) + dc_add).clamp(0, 255) as u8;
                        }
                    }
                }
            }
        }

        // --- Chroma: mode decision over both planes, then coding. ---
        let cx = mb_x * 8;
        let chroma_mode = self.predict_chroma(source, recon, mb_x, mb_y);

        let chroma = self.code_chroma(source, recon, mb_x, mb_y);

        // --- Squared error of the reconstruction. ---
        let mut ssd = 0u64;
        for j in 0..16 {
            for i in 0..16 {
                let idx = luma.at(x + i, j);
                let s = source.luma[idx];
                let r = recon.luma[idx];
                ssd += u64::from(s.abs_diff(r)).pow(2);
            }
        }
        for j in 0..8 {
            for i in 0..8 {
                let idx = chroma_v.at(cx + i, j);
                ssd += u64::from(source.cb[idx].abs_diff(recon.cb[idx])).pow(2);
                ssd += u64::from(source.cr[idx].abs_diff(recon.cr[idx])).pow(2);
            }
        }
        I16Coded {
            pred_mode: best_mode,
            chroma_mode,
            dc_levels,
            ac_levels,
            luma_cbp,
            chroma,
            ssd,
        }
    }

    /// Codes one I_16x16 macroblock with CAVLC and returns the squared
    /// reconstruction error.
    fn write_i16x16(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        mb_type_offset: u32,
    ) -> u64 {
        let coded = self.code_i16x16(source, recon, mb_x, mb_y);

        let mb_type = 1
            + u32::from(coded.pred_mode)
            + 4 * coded.chroma.cbp
            + 12 * u32::from(coded.luma_cbp != 0);
        bw.put_ue(mb_type + mb_type_offset);
        bw.put_ue(u32::from(coded.chroma_mode));
        self.write_mb_qp_delta(bw);

        // Luma DC in the macroblock's coefficient scan order.
        let scan = coeff_scan_4x4(self.is_field(mb_x, mb_y));
        let mut dc_scan = [0i32; 16];
        for (k, slot) in dc_scan.iter_mut().enumerate() {
            *slot = coded.dc_levels[scan[k] as usize];
        }
        let nc = self.nc_luma(mb_x, mb_y, 0, 0);
        write_residual_block(bw, &dc_scan, 16, nc);

        // Luma AC blocks in H.264 block scan order.
        if coded.luma_cbp != 0 {
            for scan_idx in 0..16 {
                let raster = SCAN_TO_RASTER[scan_idx];
                let bx = raster % 4;
                let by = raster / 4;
                let nc = self.nc_luma(mb_x, mb_y, bx, by);
                let nz = write_residual_block(bw, &coded.ac_levels[raster], 15, nc);
                self.nnz_luma[(mb_y * 4 + by) * self.mb_width * 4 + mb_x * 4 + bx] = nz;
            }
        }

        // Chroma DC (nC = -1, the chroma DC context), then chroma AC.
        self.write_chroma(bw, mb_x, mb_y, &coded.chroma);

        coded.ssd
    }

    /// Codes one I_PCM macroblock (H.264 7.3.4) and copies the source samples
    /// into the reconstruction.
    fn write_pcm(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        mb_type_offset: u32,
    ) {
        bw.put_ue(MB_TYPE_I_PCM + mb_type_offset);
        bw.byte_align_zero();
        let luma = self.luma_view(mb_x, mb_y);
        let chroma_v = self.chroma_view(mb_x, mb_y);
        let x = mb_x * 16;
        // I_PCM samples of a field-coded pair follow the field addressing
        // (the decoder's luma_mb_offset path), not the frame raster.
        for j in 0..16 {
            for i in 0..16 {
                bw.put_bits(u32::from(source.luma[luma.at(x + i, j)]), 8);
            }
        }
        let cx = mb_x * 8;
        for plane in [&source.cb, &source.cr] {
            for j in 0..8 {
                for i in 0..8 {
                    bw.put_bits(u32::from(plane[chroma_v.at(cx + i, j)]), 8);
                }
            }
        }
        copy_mb(source, recon, mb_x, mb_y, luma, chroma_v);
        // The decoder marks every I_PCM block as fully non-zero (there is no
        // residual to count), and those values feed the CAVLC nC context of
        // the following macroblocks, so the encoder must store the same.
        self.set_nnz_pcm(mb_x, mb_y);
    }

    // ------------------------------------------------------------------
    // P slices
    // ------------------------------------------------------------------

    /// Encodes one macroblock of a P slice, choosing between P_Skip,
    /// P_L0_16x16 and I_16x16 (with the optional I_PCM fallback) by a
    /// rate-distortion comparison.
    ///
    /// `skip_run` is the number of skipped macroblocks accumulated since the
    /// last coded one; the returned value is the updated run, which the caller
    /// flushes at the end of the slice (H.264 7.3.4 `mb_skip_run`).
    /// Chooses the reference index and motion vector of a P_L0_16x16
    /// partition: every list entry is searched with its own ref-aware MV
    /// predictor and scored by `ssd + lambda^2 * bits(ref_idx)`.
    fn choose_p16_ref(
        &mut self,
        source: &PaddedPlanes,
        refs: &[&PaddedPlanes],
        mb_x: usize,
        mb_y: usize,
        n: &mvpred::NeighborInfo,
    ) -> (u8, [i16; 2]) {
        let field = self.is_field(mb_x, mb_y);
        let count = self.active_ref_count(mb_x, mb_y);
        let luma = self.luma_view(mb_x, mb_y);
        let mut best = (0u8, [0i16; 2]);
        let mut best_cost = f64::MAX;
        for r in 0..count {
            let (frame, parity) = self.ref_field_parts(r as u8, mb_x, mb_y);
            let reference = refs[frame.min(refs.len() - 1)];
            let mvp = mvpred::predict_mv(
                n.mv_a, n.mv_b, n.mv_c, n.ref_a, n.ref_b, n.ref_c, r as i8, n.a_avail, n.b_avail,
                n.c_avail,
            );
            let mv = if field {
                self.me.search_view(
                    &source.luma[luma.base..],
                    luma.stride,
                    mb_x * 16,
                    0,
                    &reference.luma[(parity as usize - 1) * self.luma_stride..],
                    2 * self.luma_stride,
                    (mb_x * 16) as i32,
                    ((mb_y >> 1) * 16) as i32,
                    16,
                    16,
                    &[mvp],
                    self.pic_width,
                    self.pic_height / 2,
                )
            } else {
                self.me.search(
                    source,
                    reference,
                    mb_x,
                    mb_y,
                    mvp,
                    self.luma_stride,
                    self.pic_width,
                    self.pic_height,
                )
            };
            let ssd = self.predicted_ssd(source, reference, mb_x, mb_y, mv, parity, r as u8);
            let cost = ssd as f64 / self.lambda2 + f64::from(ref_idx_cost(r as u8, count));
            if cost < best_cost {
                best_cost = cost;
                best = (r as u8, mv);
            }
        }
        // The usage and B-direct bookkeeping is frame-domain.
        let frame_ref = if let Some(list) = &self.paff_ref_list {
            list.get(best.0 as usize).map_or(best.0, |e| e.0 as u8)
        } else if field {
            best.0 >> 1
        } else {
            best.0
        };
        self.max_ref_l0 = self.max_ref_l0.max(frame_ref);
        best
    }

    // A P macroblock needs the bit writer, the source, the reconstruction, the
    // reference picture, its position, the PCM policy and the skip run; H.264
    // macroblock coding has no smaller natural grouping.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_p_mb(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        refs: &[&PaddedPlanes],
        mb_x: usize,
        mb_y: usize,
        pcm: PcmMode,
        skip_run: u32,
    ) -> u32 {
        if self.mbaff && mb_y.is_multiple_of(2) {
            self.begin_pair(mb_x, mb_y);
            if self.field_mode == PairFieldMode::Adaptive {
                // Trial the whole pair frame- and field-coded, keep the
                // cheaper, then code it for real with the decision.
                self.decide_pair_field(bw, source, recon, refs, mb_x, mb_y, pcm, skip_run);
            }
        }
        self.encode_p_mb_body(bw, source, recon, refs, mb_x, mb_y, pcm, skip_run)
    }

    /// Body of [`Self::encode_p_mb`]: the pair's field/frame decision is
    /// already fixed and recorded when it runs.
    #[allow(clippy::too_many_arguments)]
    fn encode_p_mb_body(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        refs: &[&PaddedPlanes],
        mb_x: usize,
        mb_y: usize,
        pcm: PcmMode,
        skip_run: u32,
    ) -> u32 {
        self.is_intra[mb_y * self.mb_width + mb_x] = false;
        self.sync_mv_field(mb_x, mb_y);
        if pcm == PcmMode::Force {
            bw.put_ue(skip_run);
            self.put_pair_field_flag(bw, mb_x, mb_y);
            self.write_pcm(bw, source, recon, mb_x, mb_y, P_SLICE_INTRA_OFFSET);
            self.set_mv_intra(mb_x, mb_y);
            self.is_intra[mb_y * self.mb_width + mb_x] = true;
            return 0;
        }

        let n = self
            .mv_ctx
            .get_neighbors_slice(mb_x as u32, mb_y as u32, 0, 0, 4, None, 0);
        // Intra refresh: a forced macroblock only competes among the intra
        // modes, so the refresh band is guaranteed to be intra.
        let forced = self.is_forced_intra(mb_x, mb_y);
        let skip_mv = mvpred::predict_mv_skip_full(
            n.mv_a, n.mv_b, n.mv_c, n.ref_a, n.ref_b, n.ref_c, n.a_avail, n.b_avail, n.c_avail,
        );
        let (p16_ref, best_mv) = self.choose_p16_ref(source, refs, mb_x, mb_y, &n);

        // Skip candidate: prediction only, roughly one bit of skip_run.
        let (skip_pool, skip_parity) = self.skip_ref_parts(mb_x, mb_y);
        let skip_ssd =
            self.predicted_ssd(source, refs[skip_pool], mb_x, mb_y, skip_mv, skip_parity, 0);
        let mut best_cost = if self.skip_allowed && !forced {
            1.0 + skip_ssd as f64 / self.lambda2
        } else {
            f64::MAX
        };
        let mut best_mode = 0u8; // 0 = skip, 1 = inter 16x16, 2 = intra, 3 = PCM, 4 = P_8x8
        let mut best_ssd = skip_ssd;

        // P_L0_16x16 trial.
        if !forced {
            let state = self.save_state(bw, recon, mb_x, mb_y);
            let start = bw.bits_written();
            let inter_ssd =
                self.write_p16x16(bw, source, recon, refs, mb_x, mb_y, best_mv, p16_ref);
            let inter_bits = bw.bits_written() - start;
            self.restore_state(bw, recon, mb_x, mb_y, state);
            let inter_cost = inter_bits as f64 + inter_ssd as f64 / self.lambda2;
            if inter_cost < best_cost {
                best_cost = inter_cost;
                best_mode = 1;
                best_ssd = inter_ssd;
            }
        }

        // P_16x8 / P_8x16 trials: two 16x8 or 8x16 partitions, each with its
        // own MV and directional median predictor (H.264 8.4.1.3.2).
        let mut p16_parts = [SubPart::EMPTY; 2];
        let mut p16_split = true;
        if !forced && self.p16x8 && !self.is_field(mb_x, mb_y) {
            for split in [true, false] {
                let (cost, ssd, parts) =
                    self.try_p16(bw, source, recon, refs, mb_x, mb_y, best_mv, split);
                if cost < best_cost {
                    best_cost = cost;
                    best_mode = if split { 7 } else { 8 };
                    best_ssd = ssd;
                    p16_parts = parts;
                    p16_split = split;
                    self.used_p16x8 = true;
                }
            }
        }

        // I_16x16 / I_4x4 / I_8x8 trial, with the I_PCM fallback.
        let (intra_cost, intra_kind, intra_ssd) =
            self.choose_intra(bw, source, recon, mb_x, mb_y, P_SLICE_INTRA_OFFSET, pcm);
        if intra_cost < best_cost {
            best_cost = intra_cost;
            best_mode = match intra_kind {
                IntraKind::I16x16 => 2,
                IntraKind::Pcm => 3,
                IntraKind::I4x4 => 5,
                IntraKind::I8x8 => 6,
            };
            best_ssd = intra_ssd;
        }

        // P_8x8 trial: four 8x8 partitions. Sub-partitions only refine a
        // P_8x8 decision that already wins with plain 8x8 partitions, so a
        // marginal split cannot drag the picture below the 16x16 coding.
        let mut p8_plans = [PartitionPlan::EMPTY; 4];
        if !forced
            && self.p8x8
            && !self.is_field(mb_x, mb_y)
            && let (p8_cost, p8_ssd, plans) =
                self.try_p8x8(bw, source, recon, refs, mb_x, mb_y, best_mv, false)
            && p8_cost < best_cost
            && p8_ssd < best_ssd
        {
            best_mode = 4;
            best_ssd = p8_ssd;
            p8_plans = plans;
            self.used_p8x8 = true;
            if self.p8x8_sub
                && let (cost, ssd, plans) =
                    self.try_p8x8(bw, source, recon, refs, mb_x, mb_y, best_mv, true)
                && cost < p8_cost
                && ssd < best_ssd
            {
                p8_plans = plans;
            }
        }

        if best_mode == 0 {
            self.mc_mb_ref(recon, refs, mb_x, mb_y, skip_mv, 0);
            self.clear_nnz(mb_x, mb_y);
            self.set_mv(mb_x, mb_y, skip_mv, 0);
            self.mark_dc_modes(mb_x, mb_y);
            // A skipped macroblock is a 16x16 inter one for direct prediction
            // of later B pictures (FFmpeg mb_type 16x16|SKIP).
            self.mb_kind[mb_y * self.mb_width + mb_x] = MBK_16X16;
            if self.is_field(mb_x, mb_y) {
                self.field_inter_mbs += 1;
            }
            return skip_run + 1;
        }
        // Modes 2 (I_16x16), 3 (I_PCM), 5 (I_4x4) and 6 (I_8x8) are intra;
        // 1 (P_L0_16x16), 4 (P_8x8), 7 (P_16x8) and 8 (P_8x16) are inter.
        self.is_intra[mb_y * self.mb_width + mb_x] = matches!(best_mode, 2 | 3 | 5 | 6);
        self.mb_kind[mb_y * self.mb_width + mb_x] = match best_mode {
            0 | 1 => MBK_16X16,
            7 => MBK_16X8,
            8 => MBK_8X16,
            4 => MBK_8X8,
            _ => MBK_INTRA,
        };

        // A coded macroblock ends the current skip run.
        bw.put_ue(skip_run);
        self.put_pair_field_flag(bw, mb_x, mb_y);
        match best_mode {
            1 => {
                self.write_p16x16(bw, source, recon, refs, mb_x, mb_y, best_mv, p16_ref);
                self.set_mv(mb_x, mb_y, best_mv, p16_ref as i8);
                if self.is_field(mb_x, mb_y) {
                    self.field_inter_mbs += 1;
                }
            }
            2 => {
                self.write_i16x16(bw, source, recon, mb_x, mb_y, P_SLICE_INTRA_OFFSET);
                self.set_mv_intra(mb_x, mb_y);
            }
            4 => {
                self.write_p8x8(bw, source, recon, refs, mb_x, mb_y, &p8_plans);
            }
            5 => {
                self.write_i4x4(bw, source, recon, mb_x, mb_y, P_SLICE_INTRA_OFFSET);
                self.set_mv_intra(mb_x, mb_y);
            }
            6 => {
                self.write_i8x8(bw, source, recon, mb_x, mb_y, P_SLICE_INTRA_OFFSET);
                self.set_mv_intra(mb_x, mb_y);
            }
            7 | 8 => {
                self.write_p16(bw, source, recon, refs, mb_x, mb_y, &p16_parts, p16_split);
            }
            _ => {
                self.write_pcm(bw, source, recon, mb_x, mb_y, P_SLICE_INTRA_OFFSET);
                self.set_mv_intra(mb_x, mb_y);
            }
        }
        if !matches!(best_mode, 5 | 6) {
            self.mark_dc_modes(mb_x, mb_y);
        }
        0
    }

    /// Saves everything a pair trial can change, so frame and field coding
    /// can both be measured and rolled back.
    fn save_pair_state(
        &self,
        bw: &BitWriter,
        recon: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
    ) -> PairState {
        let top = mb_y * self.mb_width + mb_x;
        let bottom = top + self.mb_width;
        PairState {
            top: self.save_state(bw, recon, mb_x, mb_y),
            bottom: self.save_state(bw, recon, mb_x, mb_y + 1),
            is_intra: [self.is_intra[top], self.is_intra[bottom]],
            mb_kind: [self.mb_kind[top], self.mb_kind[bottom]],
            mb_field: [self.mb_field[top], self.mb_field[bottom]],
            pair_field_written: self.pair_field_written,
            current_pair_field: self.current_pair_field,
            last_pair_field: self.last_pair_field,
            skip_allowed: self.skip_allowed,
            field_inter_mbs: self.field_inter_mbs,
            used_p8x8: self.used_p8x8,
            used_p16x8: self.used_p16x8,
            max_ref_l0: self.max_ref_l0,
        }
    }

    /// Restores a pair snapshot taken by [`Self::save_pair_state`].
    fn restore_pair_state(
        &mut self,
        bw: &mut BitWriter,
        recon: &mut PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        state: &PairState,
    ) {
        let top = mb_y * self.mb_width + mb_x;
        let bottom = top + self.mb_width;
        // restore_state addresses samples through the pair's field/frame
        // view, so the macroblock field flags must be back first.
        self.mb_field[top] = state.mb_field[0];
        self.mb_field[bottom] = state.mb_field[1];
        self.restore_state(bw, recon, mb_x, mb_y, state.top);
        self.restore_state(bw, recon, mb_x, mb_y + 1, state.bottom);
        self.is_intra[top] = state.is_intra[0];
        self.is_intra[bottom] = state.is_intra[1];
        self.mb_kind[top] = state.mb_kind[0];
        self.mb_kind[bottom] = state.mb_kind[1];
        self.pair_field_written = state.pair_field_written;
        self.current_pair_field = state.current_pair_field;
        self.last_pair_field = state.last_pair_field;
        self.skip_allowed = state.skip_allowed;
        self.field_inter_mbs = state.field_inter_mbs;
        self.used_p8x8 = state.used_p8x8;
        self.used_p16x8 = state.used_p16x8;
        self.max_ref_l0 = state.max_ref_l0;
    }

    /// Codes a whole pair with one field/frame decision and returns its
    /// rate-distortion cost `bits + ssd / lambda^2`. A skip still pending at
    /// the end of the pair counts one bit, the same estimate the skip
    /// candidate uses; skips flushed by a coded macroblock are already in the
    /// measured bit count.
    #[allow(clippy::too_many_arguments)]
    fn trial_pair(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        refs: &[&PaddedPlanes],
        mb_x: usize,
        mb_y: usize,
        pcm: PcmMode,
        skip_run: u32,
        field: bool,
    ) -> f64 {
        self.current_pair_field = field;
        self.pair_field_written = false;
        self.skip_allowed = field == self.last_pair_field;
        self.note_pair_field(mb_x, mb_y);
        let start = bw.bits_written();
        let mut run = self.encode_p_mb_body(bw, source, recon, refs, mb_x, mb_y, pcm, skip_run);
        let mut ssd = self.mb_ssd(source, recon, mb_x, mb_y);
        run = self.encode_p_mb_body(bw, source, recon, refs, mb_x, mb_y + 1, pcm, run);
        ssd += self.mb_ssd(source, recon, mb_x, mb_y + 1);
        let pending_skips = run.saturating_sub(skip_run) as f64;
        (bw.bits_written() - start) as f64 + pending_skips + ssd as f64 / self.lambda2
    }

    /// Chooses frame or field coding for the pair by trialling both and
    /// keeping the cheaper rate-distortion cost. The coder is left exactly as
    /// the trial found it, with the decision recorded for the real coding.
    #[allow(clippy::too_many_arguments)]
    fn decide_pair_field(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        refs: &[&PaddedPlanes],
        mb_x: usize,
        mb_y: usize,
        pcm: PcmMode,
        skip_run: u32,
    ) {
        let state = self.save_pair_state(bw, recon, mb_x, mb_y);
        let frame = self.trial_pair(bw, source, recon, refs, mb_x, mb_y, pcm, skip_run, false);
        self.restore_pair_state(bw, recon, mb_x, mb_y, &state);
        let field = self.trial_pair(bw, source, recon, refs, mb_x, mb_y, pcm, skip_run, true);
        self.restore_pair_state(bw, recon, mb_x, mb_y, &state);
        self.current_pair_field = field < frame;
        self.pair_field_written = false;
        self.skip_allowed = self.current_pair_field == self.last_pair_field;
        self.note_pair_field(mb_x, mb_y);
    }

    /// Records one motion vector for all sixteen 4x4 blocks of a macroblock.
    fn set_mv(&mut self, mb_x: usize, mb_y: usize, mv: [i16; 2], ref_idx: i8) {
        let frame_ref = if let Some(list) = &self.paff_ref_list {
            // PAFF: the frame-domain index is the list entry's pool index.
            list.get(ref_idx.max(0) as usize)
                .map_or(ref_idx, |e| e.0 as i8)
        } else if self.is_field(mb_x, mb_y) {
            ref_idx >> 1
        } else {
            ref_idx
        };
        for blk in 0..16 {
            self.mv_ctx
                .set_raw(mb_x as u32, mb_y as u32, blk, mv, frame_ref, ref_idx);
        }
    }

    /// Points the shared MV context at the MBAFF domain of the macroblock
    /// about to be coded (field/frame neighbours are rescaled by MAP_F2F).
    fn sync_mv_field(&mut self, mb_x: usize, mb_y: usize) {
        self.mv_ctx.is_mbaff = self.mbaff;
        self.mv_ctx.field_top = self.is_field(mb_x, mb_y);
    }

    /// Number of active list-0 references as the bitstream numbers them: a
    /// field-coded MBAFF macroblock uses the field list, twice the frame count
    /// (FFmpeg `ref_count << MB_MBAFF`).
    fn active_ref_count(&self, mb_x: usize, mb_y: usize) -> usize {
        if let Some(list) = &self.paff_ref_list {
            list.len()
        } else if self.is_field(mb_x, mb_y) {
            2 * self.ref_count_l0
        } else {
            self.ref_count_l0
        }
    }

    /// Pool index and field parity the implicit reference 0 (P_Skip) of
    /// this macroblock addresses: entry 0 of the PAFF list in a field
    /// picture, the current-parity field of the first frame reference in
    /// an MBAFF field macroblock, the first frame otherwise.
    fn skip_ref_parts(&self, mb_x: usize, mb_y: usize) -> (usize, u8) {
        if let Some(list) = &self.paff_ref_list {
            list.first().copied().unwrap_or((0, 1 + (mb_y & 1) as u8))
        } else if self.is_field(mb_x, mb_y) {
            (0, 1 + (mb_y & 1) as u8)
        } else {
            (0, 3)
        }
    }

    /// Frame reference and field view parity (1 top, 2 bottom, 3 frame)
    /// addressed by the raw reference index of `(mb_x, mb_y)`.
    ///
    /// A field macroblock indexes the 32-entry MBAFF list: entry
    /// `16 + 2*i + q` is field `q` of frame `i`, selected through
    /// `(16 + raw) ^ (mb_y & 1)` (FFmpeg h264_mb_template.c:83-90).
    fn ref_field_parts(&self, raw: u8, mb_x: usize, mb_y: usize) -> (usize, u8) {
        if let Some(list) = &self.paff_ref_list {
            // PAFF field picture: the raw index is a position in the
            // decoder's field reference list (FFmpeg build_def_list).
            return list
                .get(raw as usize)
                .copied()
                .unwrap_or((0, 1 + (mb_y & 1) as u8));
        }
        if self.is_field(mb_x, mb_y) {
            let entry = raw as usize ^ (mb_y & 1);
            (entry >> 1, 1 + (entry & 1) as u8)
        } else {
            (raw as usize, 3)
        }
    }

    /// Field parity (1 top, 2 bottom) a raw reference index addresses in a
    /// field-coded macroblock: the doubled field list interleaves the fields
    /// of every frame reference, and the pair row swaps them.
    fn field_parity(&self, raw: u8, mb_y: usize) -> u8 {
        1 + ((raw ^ (mb_y & 1) as u8) & 1)
    }

    /// Marks a macroblock as intra in the motion-vector context: H.264
    /// 8.4.1.3.1 treats intra neighbours as unused list entries. Both lists
    /// are set, matching the decoder's fill for intra macroblocks.
    fn set_mv_intra(&mut self, mb_x: usize, mb_y: usize) {
        for blk in 0..16 {
            self.mv_ctx.set(mb_x as u32, mb_y as u32, blk, [0, 0], -1);
            self.mv_ctx
                .set_l1(mb_x as u32, mb_y as u32, blk, [0, 0], -1);
        }
    }

    /// Luma and chroma motion compensation of one 16x16 macroblock into
    /// `recon`, using the decoder's interpolation kernels. `b_list` selects
    /// the explicit B weight table of a single-list prediction (list 0 or 1);
    /// `None` codes plain prediction or the list-0 half of a bi-predicted one.
    fn mc_mb(
        &mut self,
        recon: &mut PaddedPlanes,
        reference: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        mv: [i16; 2],
        b_list: Option<usize>,
    ) {
        let weight = b_list.map_or(WpRef::None, WpRef::B);
        self.mc_partition(recon, reference, mb_x, mb_y, 0, 0, 16, 16, mv, weight);
    }

    /// Motion compensation of one 16x16 macroblock with a raw reference
    /// index: field-coded MBAFF macroblocks select a field of the reference
    /// frame through it.
    fn mc_mb_ref(
        &mut self,
        recon: &mut PaddedPlanes,
        refs: &[&PaddedPlanes],
        mb_x: usize,
        mb_y: usize,
        mv: [i16; 2],
        raw_ref: u8,
    ) {
        let (frame, _) = self.ref_field_parts(raw_ref, mb_x, mb_y);
        self.mc_partition_ref(
            recon,
            refs[frame.min(refs.len() - 1)],
            mb_x,
            mb_y,
            0,
            0,
            16,
            16,
            mv,
            raw_ref,
        );
    }

    /// Averages the list-1 prediction of one partition into `recon`, which
    /// already holds the list-0 prediction: the explicit B weights when the
    /// picture signals them, else the implicit POC weight, else the plain
    /// rounded average `(a + b + 1) >> 1`.
    #[allow(clippy::too_many_arguments)]
    fn mc_partition_avg(
        &mut self,
        recon: &mut PaddedPlanes,
        reference: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        x4: usize,
        y4: usize,
        w: usize,
        h: usize,
        mv: [i16; 2],
    ) {
        let mut tmp = [0u8; 256];
        let (px, py, dx, dy) =
            mv_to_ref_pos_luma(mv, mb_x as u32, mb_y as u32, x4 as u32, y4 as u32);
        mc_luma(
            &mut tmp,
            w,
            &reference.luma,
            self.luma_stride,
            px,
            py,
            dx,
            dy,
            w,
            h,
            self.pic_width,
            self.pic_height,
            &mut self.mc_scratch,
        );
        let offset = (mb_y * 16 + y4 * 4) * self.luma_stride + mb_x * 16 + x4 * 4;
        if let Some(tables) = &self.b_weights {
            let (w0, o0, d0) = tables[0].luma_at(0);
            let (w1, o1, d1) = tables[1].luma_at(0);
            debug_assert_eq!(d0, d1);
            biweight_inplace(
                &mut recon.luma[offset..],
                self.luma_stride,
                &tmp,
                w,
                w,
                h,
                d0,
                w0,
                w1,
                o0 + o1,
            );
        } else if let Some(w0) = self.bi_weight {
            weighted_avg_inplace(
                &mut recon.luma[offset..],
                self.luma_stride,
                &tmp,
                w,
                w,
                h,
                w0,
            );
        } else {
            avg_pixels_inplace(&mut recon.luma[offset..], self.luma_stride, &tmp, w, w, h);
        }

        let (cx, cy, cdx, cdy) =
            mv_to_ref_pos_chroma(mv, mb_x as u32, mb_y as u32, x4 as u32, y4 as u32);
        let chroma_offset = (mb_y * 8 + y4 * 2) * self.chroma_stride + mb_x * 8 + x4 * 2;
        for plane in 0..2 {
            let (dst, src) = if plane == 0 {
                (&mut recon.cb, &reference.cb)
            } else {
                (&mut recon.cr, &reference.cr)
            };
            if self.b_weights.is_some() || self.bi_weight.is_some() {
                let mut ctmp = [0u8; 128];
                mc_chroma(
                    &mut ctmp,
                    w / 2,
                    src,
                    self.chroma_stride,
                    cx,
                    cy,
                    cdx,
                    cdy,
                    w / 2,
                    h / 2,
                    self.pic_width / 2,
                    self.pic_height / 2,
                );
                if let Some(tables) = &self.b_weights {
                    let (w0, o0, d0) = tables[0].chroma_at(0, plane);
                    let (w1, o1, d1) = tables[1].chroma_at(0, plane);
                    debug_assert_eq!(d0, d1);
                    biweight_inplace(
                        &mut dst[chroma_offset..],
                        self.chroma_stride,
                        &ctmp,
                        w / 2,
                        w / 2,
                        h / 2,
                        d0,
                        w0,
                        w1,
                        o0 + o1,
                    );
                } else {
                    weighted_avg_inplace(
                        &mut dst[chroma_offset..],
                        self.chroma_stride,
                        &ctmp,
                        w / 2,
                        w / 2,
                        h / 2,
                        self.bi_weight.unwrap_or(32),
                    );
                }
            } else {
                mc_chroma_avg(
                    &mut dst[chroma_offset..],
                    self.chroma_stride,
                    src,
                    self.chroma_stride,
                    cx,
                    cy,
                    cdx,
                    cdy,
                    w / 2,
                    h / 2,
                    self.pic_width / 2,
                    self.pic_height / 2,
                );
            }
        }
    }

    /// Averages the list-1 prediction of a whole 16x16 macroblock into
    /// `recon`, which already holds the list-0 prediction.
    fn mc_mb_avg(
        &mut self,
        recon: &mut PaddedPlanes,
        reference: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        mv: [i16; 2],
    ) {
        self.mc_partition_avg(recon, reference, mb_x, mb_y, 0, 0, 16, 16, mv);
    }

    /// Squared error of the motion-compensated prediction (luma and chroma)
    /// without modifying the reconstruction. `parity` is the field view and
    /// `reference_idx` the weight-table entry of the reference being scored.
    // The two reference selectors are independent inputs; grouping them in a
    // struct would only move the fields around.
    #[allow(clippy::too_many_arguments)]
    fn predicted_ssd(
        &mut self,
        source: &PaddedPlanes,
        reference: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        mv: [i16; 2],
        parity: u8,
        reference_idx: u8,
    ) -> u64 {
        let luma = self.luma_view(mb_x, mb_y);
        let chroma_v = self.chroma_view(mb_x, mb_y);
        let x = mb_x * 16;
        let cx = mb_x * 8;
        let mvx = i32::from(mv[0]);
        let mvy = i32::from(mv[1]);
        let field = self.is_field(mb_x, mb_y);
        let mut pred = [0u8; 256];
        let mut ssd = 0u64;
        if field {
            let px = x as i32 + mvx.div_euclid(4);
            let py = ((mb_y >> 1) * 16) as i32 + mvy.div_euclid(4);
            mc_luma(
                &mut pred,
                16,
                &reference.luma[(parity as usize - 1) * self.luma_stride..],
                2 * self.luma_stride,
                px,
                py,
                mvx.rem_euclid(4) as u8,
                mvy.rem_euclid(4) as u8,
                16,
                16,
                self.pic_width,
                self.pic_height / 2,
                &mut self.mc_scratch,
            );
        } else {
            let (px, py, dx, dy) = mv_to_ref_pos_luma(mv, mb_x as u32, mb_y as u32, 0, 0);
            mc_luma(
                &mut pred,
                16,
                &reference.luma,
                self.luma_stride,
                px,
                py,
                dx,
                dy,
                16,
                16,
                self.pic_width,
                self.pic_height,
                &mut self.mc_scratch,
            );
        }
        if let Some(pw) = &self.p_weights {
            let (w, o, d) = pw.luma_at(reference_idx);
            weight_rect(&mut pred, 16, 16, 16, w, o, d);
        }
        for j in 0..16 {
            for i in 0..16 {
                let idx = luma.at(x + i, j);
                ssd += u64::from(source.luma[idx].abs_diff(pred[j * 16 + i])).pow(2);
            }
        }

        // Chroma: field view with the opposite-parity MV shift, or frame.
        let cmvy = if field {
            mvy + 2 * ((mb_y & 1) as i32 - (i32::from(parity) - 1))
        } else {
            mvy
        };
        let (ccx, ccy, cdx, cdy) = if field {
            (
                cx as i32 + mvx.div_euclid(8),
                ((mb_y >> 1) * 8) as i32 + cmvy.div_euclid(8),
                mvx.rem_euclid(8) as u8,
                cmvy.rem_euclid(8) as u8,
            )
        } else {
            let (cx, cy, dx, dy) = mv_to_ref_pos_chroma(mv, mb_x as u32, mb_y as u32, 0, 0);
            (cx, cy, dx, dy)
        };
        for plane in 0..2 {
            let mut pred = [0u8; 64];
            let (reference_plane, source_plane) = if plane == 0 {
                (&reference.cb, &source.cb)
            } else {
                (&reference.cr, &source.cr)
            };
            let (ref_data, ref_stride, ref_height) = if field {
                (
                    &reference_plane[(parity as usize - 1) * self.chroma_stride..],
                    2 * self.chroma_stride,
                    self.pic_height / 4,
                )
            } else {
                (
                    &reference_plane[..],
                    self.chroma_stride,
                    self.pic_height / 2,
                )
            };
            mc_chroma(
                &mut pred,
                8,
                ref_data,
                ref_stride,
                ccx,
                ccy,
                cdx,
                cdy,
                8,
                8,
                self.pic_width / 2,
                ref_height,
            );
            if let Some(pw) = &self.p_weights {
                let (w, o, d) = pw.chroma_at(reference_idx, plane);
                weight_rect(&mut pred, 8, 8, 8, w, o, d);
            }
            for j in 0..8 {
                for i in 0..8 {
                    let idx = chroma_v.at(cx + i, j);
                    ssd += u64::from(source_plane[idx].abs_diff(pred[j * 8 + i])).pow(2);
                }
            }
        }
        ssd
    }

    /// Squared error between source and reconstruction over one macroblock.
    fn mb_ssd(&self, source: &PaddedPlanes, recon: &PaddedPlanes, mb_x: usize, mb_y: usize) -> u64 {
        let luma = self.luma_view(mb_x, mb_y);
        let chroma_v = self.chroma_view(mb_x, mb_y);
        let x = mb_x * 16;
        let cx = mb_x * 8;
        let mut ssd = 0u64;
        for j in 0..16 {
            for i in 0..16 {
                let idx = luma.at(x + i, j);
                ssd += u64::from(source.luma[idx].abs_diff(recon.luma[idx])).pow(2);
            }
        }
        for j in 0..8 {
            for i in 0..8 {
                let idx = chroma_v.at(cx + i, j);
                ssd += u64::from(source.cb[idx].abs_diff(recon.cb[idx])).pow(2);
                ssd += u64::from(source.cr[idx].abs_diff(recon.cr[idx])).pow(2);
            }
        }
        ssd
    }

    /// Saves the reconstruction, non-zero counts, intra mode context and 8x8
    /// transform flag touched by one macroblock, so a trial encoding can be
    /// rolled back.
    fn save_samples(&self, recon: &PaddedPlanes, mb_x: usize, mb_y: usize) -> SamplesState {
        let mut state = SamplesState {
            luma: [0u8; 256],
            cb: [0u8; 64],
            cr: [0u8; 64],
            nnz_luma: [0u8; 16],
            nnz_cb: [0u8; 4],
            nnz_cr: [0u8; 4],
            modes: [0u8; 16],
            transform_8x8: self.transform_8x8[mb_y * self.mb_width + mb_x],
        };
        let luma = self.luma_view(mb_x, mb_y);
        let chroma_v = self.chroma_view(mb_x, mb_y);
        let x = mb_x * 16;
        for j in 0..16 {
            let row = luma.at(x, j);
            state.luma[j * 16..(j + 1) * 16].copy_from_slice(&recon.luma[row..row + 16]);
        }
        let cx = mb_x * 8;
        for j in 0..8 {
            let row = chroma_v.at(cx, j);
            state.cb[j * 8..(j + 1) * 8].copy_from_slice(&recon.cb[row..row + 8]);
            state.cr[j * 8..(j + 1) * 8].copy_from_slice(&recon.cr[row..row + 8]);
        }
        for y4 in 0..4 {
            for x4 in 0..4 {
                state.nnz_luma[y4 * 4 + x4] =
                    self.nnz_luma[(mb_y * 4 + y4) * self.mb_width * 4 + mb_x * 4 + x4];
            }
        }
        for y2 in 0..2 {
            for x2 in 0..2 {
                let idx = (mb_y * 2 + y2) * self.mb_width * 2 + mb_x * 2 + x2;
                state.nnz_cb[y2 * 2 + x2] = self.nnz_cb[idx];
                state.nnz_cr[y2 * 2 + x2] = self.nnz_cr[idx];
            }
        }
        let width4 = self.mb_width * 4;
        for y4 in 0..4 {
            for x4 in 0..4 {
                state.modes[y4 * 4 + x4] =
                    self.intra_modes[(mb_y * 4 + y4) * width4 + mb_x * 4 + x4];
            }
        }
        state
    }

    /// Restores the samples saved by [`Self::save_samples`].
    fn restore_samples(
        &mut self,
        recon: &mut PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        state: SamplesState,
    ) {
        let luma = self.luma_view(mb_x, mb_y);
        let chroma_v = self.chroma_view(mb_x, mb_y);
        let x = mb_x * 16;
        for j in 0..16 {
            let row = luma.at(x, j);
            recon.luma[row..row + 16].copy_from_slice(&state.luma[j * 16..(j + 1) * 16]);
        }
        let cx = mb_x * 8;
        for j in 0..8 {
            let row = chroma_v.at(cx, j);
            recon.cb[row..row + 8].copy_from_slice(&state.cb[j * 8..(j + 1) * 8]);
            recon.cr[row..row + 8].copy_from_slice(&state.cr[j * 8..(j + 1) * 8]);
        }
        for y4 in 0..4 {
            for x4 in 0..4 {
                self.nnz_luma[(mb_y * 4 + y4) * self.mb_width * 4 + mb_x * 4 + x4] =
                    state.nnz_luma[y4 * 4 + x4];
            }
        }
        for y2 in 0..2 {
            for x2 in 0..2 {
                let idx = (mb_y * 2 + y2) * self.mb_width * 2 + mb_x * 2 + x2;
                self.nnz_cb[idx] = state.nnz_cb[y2 * 2 + x2];
                self.nnz_cr[idx] = state.nnz_cr[y2 * 2 + x2];
            }
        }
        let width4 = self.mb_width * 4;
        for y4 in 0..4 {
            for x4 in 0..4 {
                self.intra_modes[(mb_y * 4 + y4) * width4 + mb_x * 4 + x4] =
                    state.modes[y4 * 4 + x4];
            }
        }
        self.transform_8x8[mb_y * self.mb_width + mb_x] = state.transform_8x8;
    }

    /// Saves the reconstruction, non-zero counts, bit position and QP state
    /// touched by one macroblock, so a trial encoding can be rolled back.
    fn save_state(
        &self,
        bw: &BitWriter,
        recon: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
    ) -> MbState {
        let mut state = MbState {
            bw: bw.checkpoint(),
            luma: [0u8; 256],
            cb: [0u8; 64],
            cr: [0u8; 64],
            nnz_luma: [0u8; 16],
            nnz_cb: [0u8; 4],
            nnz_cr: [0u8; 4],
            mv: [[0i16; 2]; 16],
            ref_idx: [0i8; 16],
            raw_ref: [0i8; 16],
            mv_l1: [[0i16; 2]; 16],
            ref_idx_l1: [0i8; 16],
            raw_ref_l1: [0i8; 16],
            mv_field: self.mv_ctx.mb_field[mb_y * self.mb_width + mb_x],
            last_qp: self.last_qp,
            transform_8x8: self.transform_8x8[mb_y * self.mb_width + mb_x],
            modes: [0u8; 16],
        };
        for blk in 0..16 {
            (state.mv[blk], state.ref_idx[blk]) = self.mv_ctx.get(mb_x as u32, mb_y as u32, blk);
            state.raw_ref[blk] = self.mv_ctx.raw_l0(mb_x as u32, mb_y as u32, blk);
            (state.mv_l1[blk], state.ref_idx_l1[blk]) =
                self.mv_ctx.get_l1(mb_x as u32, mb_y as u32, blk);
            state.raw_ref_l1[blk] = self.mv_ctx.raw_l1(mb_x as u32, mb_y as u32, blk);
        }
        let luma = self.luma_view(mb_x, mb_y);
        let chroma_v = self.chroma_view(mb_x, mb_y);
        let x = mb_x * 16;
        for j in 0..16 {
            let row = luma.at(x, j);
            state.luma[j * 16..(j + 1) * 16].copy_from_slice(&recon.luma[row..row + 16]);
        }
        let cx = mb_x * 8;
        for j in 0..8 {
            let row = chroma_v.at(cx, j);
            state.cb[j * 8..(j + 1) * 8].copy_from_slice(&recon.cb[row..row + 8]);
            state.cr[j * 8..(j + 1) * 8].copy_from_slice(&recon.cr[row..row + 8]);
        }
        for y4 in 0..4 {
            for x4 in 0..4 {
                state.nnz_luma[y4 * 4 + x4] =
                    self.nnz_luma[(mb_y * 4 + y4) * self.mb_width * 4 + mb_x * 4 + x4];
            }
        }
        for y2 in 0..2 {
            for x2 in 0..2 {
                let idx = (mb_y * 2 + y2) * self.mb_width * 2 + mb_x * 2 + x2;
                state.nnz_cb[y2 * 2 + x2] = self.nnz_cb[idx];
                state.nnz_cr[y2 * 2 + x2] = self.nnz_cr[idx];
            }
        }
        let width4 = self.mb_width * 4;
        for y4 in 0..4 {
            for x4 in 0..4 {
                state.modes[y4 * 4 + x4] =
                    self.intra_modes[(mb_y * 4 + y4) * width4 + mb_x * 4 + x4];
            }
        }
        state
    }

    /// Restores the state saved by [`Self::save_state`].
    fn restore_state(
        &mut self,
        bw: &mut BitWriter,
        recon: &mut PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        state: MbState,
    ) {
        bw.rollback(state.bw);
        let luma = self.luma_view(mb_x, mb_y);
        let chroma_v = self.chroma_view(mb_x, mb_y);
        let x = mb_x * 16;
        for j in 0..16 {
            let row = luma.at(x, j);
            recon.luma[row..row + 16].copy_from_slice(&state.luma[j * 16..(j + 1) * 16]);
        }
        let cx = mb_x * 8;
        for j in 0..8 {
            let row = chroma_v.at(cx, j);
            recon.cb[row..row + 8].copy_from_slice(&state.cb[j * 8..(j + 1) * 8]);
            recon.cr[row..row + 8].copy_from_slice(&state.cr[j * 8..(j + 1) * 8]);
        }
        for y4 in 0..4 {
            for x4 in 0..4 {
                self.nnz_luma[(mb_y * 4 + y4) * self.mb_width * 4 + mb_x * 4 + x4] =
                    state.nnz_luma[y4 * 4 + x4];
            }
        }
        for y2 in 0..2 {
            for x2 in 0..2 {
                let idx = (mb_y * 2 + y2) * self.mb_width * 2 + mb_x * 2 + x2;
                self.nnz_cb[idx] = state.nnz_cb[y2 * 2 + x2];
                self.nnz_cr[idx] = state.nnz_cr[y2 * 2 + x2];
            }
        }
        for blk in 0..16 {
            self.mv_ctx.set_raw(
                mb_x as u32,
                mb_y as u32,
                blk,
                state.mv[blk],
                state.ref_idx[blk],
                state.raw_ref[blk],
            );
            self.mv_ctx.set_l1_raw(
                mb_x as u32,
                mb_y as u32,
                blk,
                state.mv_l1[blk],
                state.ref_idx_l1[blk],
                state.raw_ref_l1[blk],
            );
        }
        // set_raw records the current MB's field mode into the MV context;
        // the snapshot's value is the one the restored macroblock had.
        self.mv_ctx.mb_field[mb_y * self.mb_width + mb_x] = state.mv_field;
        self.last_qp = state.last_qp;
        self.transform_8x8[mb_y * self.mb_width + mb_x] = state.transform_8x8;
        let width4 = self.mb_width * 4;
        for y4 in 0..4 {
            for x4 in 0..4 {
                self.intra_modes[(mb_y * 4 + y4) * width4 + mb_x * 4 + x4] =
                    state.modes[y4 * 4 + x4];
            }
        }
    }

    /// Codes one P_L0_16x16 macroblock: motion compensation, the inter
    /// macroblock header and the residual syntax. Returns the squared
    /// reconstruction error.
    // Same natural grouping as [`Self::encode_p_mb`]: pictures, position, MV.
    #[allow(clippy::too_many_arguments)]
    fn write_p16x16(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        refs: &[&PaddedPlanes],
        mb_x: usize,
        mb_y: usize,
        mv: [i16; 2],
        ref_idx: u8,
    ) -> u64 {
        self.mc_mb_ref(recon, refs, mb_x, mb_y, mv, ref_idx);

        bw.put_ue(MB_TYPE_P_L0_16X16);
        write_ref_idx(bw, ref_idx, self.active_ref_count(mb_x, mb_y));
        let n = self
            .mv_ctx
            .get_neighbors_slice(mb_x as u32, mb_y as u32, 0, 0, 4, None, 0);
        let mvp = mvpred::predict_mv(
            n.mv_a,
            n.mv_b,
            n.mv_c,
            n.ref_a,
            n.ref_b,
            n.ref_c,
            ref_idx as i8,
            n.a_avail,
            n.b_avail,
            n.c_avail,
        );
        bw.put_se(i32::from(mv[0]) - i32::from(mvp[0]));
        bw.put_se(i32::from(mv[1]) - i32::from(mvp[1]));

        self.write_inter_residual(bw, source, recon, mb_x, mb_y, true)
    }

    /// Median/directional MV predictor of one 16x8 or 8x16 partition
    /// (H.264 8.4.1.3.2): the top 16x8 partition prefers the top neighbour,
    /// the bottom one the left neighbour; the left 8x16 partition prefers the
    /// left neighbour, the right one the top-right.
    #[allow(clippy::too_many_arguments)]
    fn p_part_mvp(
        &self,
        mb_x: usize,
        mb_y: usize,
        x4: usize,
        y4: usize,
        w4: usize,
        split_16x8: bool,
        first: bool,
        ref_idx: i8,
    ) -> [i16; 2] {
        let n = self.mv_ctx.get_neighbors_slice(
            mb_x as u32,
            mb_y as u32,
            x4 as u32,
            y4 as u32,
            w4 as u32,
            None,
            0,
        );
        if split_16x8 {
            mvpred::predict_mv_16x8(
                n.mv_a, n.mv_b, n.mv_c, n.ref_a, n.ref_b, n.ref_c, ref_idx, n.a_avail, n.b_avail,
                n.c_avail, first,
            )
        } else {
            mvpred::predict_mv_8x16(
                n.mv_a, n.mv_b, n.mv_c, n.ref_a, n.ref_b, n.ref_c, ref_idx, n.a_avail, n.b_avail,
                n.c_avail, first,
            )
        }
    }

    /// Chooses the two MVs of a P_16x8 (`split_16x8`) or P_8x16 macroblock.
    ///
    /// Each partition is searched with its own predictor; the winner is
    /// committed to the MV context before searching the next partition, so
    /// the prediction matches the decoder's (which stores each partition as
    /// it decodes it). The caller rewinds the context afterwards.
    fn plan_p16(
        &mut self,
        source: &PaddedPlanes,
        refs: &[&PaddedPlanes],
        mb_x: usize,
        mb_y: usize,
        seed: [i16; 2],
        split_16x8: bool,
    ) -> [SubPart; 2] {
        let ref_count = self.active_ref_count(mb_x, mb_y).min(refs.len()).max(1);
        let mut parts = [SubPart::EMPTY; 2];
        for (i, part) in parts.iter_mut().enumerate() {
            // 16x8: top then bottom half; 8x16: left then right half.
            let (x4, y4, w4, h4) = if split_16x8 {
                (0, i * 2, 4, 2)
            } else {
                (i * 2, 0, 2, 4)
            };
            let mut best = SubPart {
                x4: x4 as u8,
                y4: y4 as u8,
                w4: w4 as u8,
                h4: h4 as u8,
                mv: [0, 0],
                ref_idx: 0,
            };
            let mut best_cost = f64::MAX;
            for r in 0..ref_count {
                let reference = refs[r];
                let ref_idx = r as i8;
                let mvp = self.p_part_mvp(mb_x, mb_y, x4, y4, w4, split_16x8, i == 0, ref_idx);
                let mut predictors = [[0i16; 2]; 2];
                predictors[0] = mvp;
                let count = if seed == mvp {
                    1
                } else {
                    predictors[1] = seed;
                    2
                };
                let mv = self.me.search_block(
                    source,
                    reference,
                    mb_x * 16 + x4 * 4,
                    mb_y * 16 + y4 * 4,
                    w4 * 4,
                    h4 * 4,
                    &predictors[..count],
                    self.luma_stride,
                    self.pic_width,
                    self.pic_height,
                );
                let ssd = self.sub_part_ssd(source, reference, mb_x, mb_y, x4, y4, w4, h4, mv);
                let mvd_bits = se_len(i32::from(mv[0]) - i32::from(mvp[0]))
                    + se_len(i32::from(mv[1]) - i32::from(mvp[1]));
                let cost = ssd as f64 / self.lambda2
                    + f64::from(ref_idx_cost(r as u8, ref_count) + mvd_bits);
                if cost < best_cost {
                    best_cost = cost;
                    best.mv = mv;
                    best.ref_idx = r as u8;
                }
            }
            self.set_mv_block(mb_x, mb_y, x4, y4, w4, h4, best.mv, best.ref_idx as i8);
            *part = best;
        }
        parts
    }

    /// Codes one P_16x8 (`split_16x8`) or P_8x16 macroblock: prediction of
    /// both partitions, `mb_type`, the two MVDs and the shared residual.
    /// Returns the squared reconstruction error.
    // Same natural grouping as [`Self::encode_p_mb`]: pictures, position, MVs.
    #[allow(clippy::too_many_arguments)]
    fn write_p16(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        refs: &[&PaddedPlanes],
        mb_x: usize,
        mb_y: usize,
        parts: &[SubPart; 2],
        split_16x8: bool,
    ) -> u64 {
        for part in parts {
            self.mc_partition_ref(
                recon,
                refs[part.ref_idx as usize],
                mb_x,
                mb_y,
                part.x4 as usize,
                part.y4 as usize,
                part.w4 as usize * 4,
                part.h4 as usize * 4,
                part.mv,
                part.ref_idx,
            );
        }

        bw.put_ue(if split_16x8 {
            MB_TYPE_P_L0_16X8
        } else {
            MB_TYPE_P_L0_8X16
        });
        // One ref_idx per partition, all of them before any MVD.
        for part in parts {
            write_ref_idx(bw, part.ref_idx, self.ref_count_l0);
        }
        for (i, part) in parts.iter().enumerate() {
            let mvp = self.p_part_mvp(
                mb_x,
                mb_y,
                part.x4 as usize,
                part.y4 as usize,
                part.w4 as usize,
                split_16x8,
                i == 0,
                part.ref_idx as i8,
            );
            bw.put_se(i32::from(part.mv[0]) - i32::from(mvp[0]));
            bw.put_se(i32::from(part.mv[1]) - i32::from(mvp[1]));
            self.set_mv_block(
                mb_x,
                mb_y,
                part.x4 as usize,
                part.y4 as usize,
                part.w4 as usize,
                part.h4 as usize,
                part.mv,
                part.ref_idx as i8,
            );
        }

        self.write_inter_residual(bw, source, recon, mb_x, mb_y, true)
    }

    /// One P_16x8 / P_8x16 trial: plans the partition MVs, writes the
    /// macroblock to measure its bit cost and reconstruction error, then
    /// rolls the state back. Returns `(cost, ssd, parts)`.
    // Same natural grouping as [`Self::encode_p_mb`]: pictures, position, MVs.
    #[allow(clippy::too_many_arguments)]
    fn try_p16(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        refs: &[&PaddedPlanes],
        mb_x: usize,
        mb_y: usize,
        seed: [i16; 2],
        split_16x8: bool,
    ) -> (f64, u64, [SubPart; 2]) {
        let state = self.save_state(bw, recon, mb_x, mb_y);
        let mv_state = self.save_mv(mb_x, mb_y);
        let start = bw.bits_written();
        let parts = self.plan_p16(source, refs, mb_x, mb_y, seed, split_16x8);
        self.restore_mv(mb_x, mb_y, mv_state);
        let ssd = self.write_p16(bw, source, recon, refs, mb_x, mb_y, &parts, split_16x8);
        let bits = bw.bits_written() - start;
        self.restore_state(bw, recon, mb_x, mb_y, state);
        (bits as f64 + ssd as f64 / self.lambda2, ssd, parts)
    }

    /// Median motion-vector predictor for one sub-partition of a P_8x8
    /// macroblock (H.264 8.4.1.3). Sub-partitions are coded in raster order,
    /// so earlier ones are already in the MV context and act as neighbours.
    fn p8x8_mvp_at(
        &self,
        mb_x: usize,
        mb_y: usize,
        x4: usize,
        y4: usize,
        w4: usize,
        ref_idx: i8,
    ) -> [i16; 2] {
        let n = self.mv_ctx.get_neighbors_slice(
            mb_x as u32,
            mb_y as u32,
            x4 as u32,
            y4 as u32,
            w4 as u32,
            None,
            0,
        );
        mvpred::predict_mv(
            n.mv_a, n.mv_b, n.mv_c, n.ref_a, n.ref_b, n.ref_c, ref_idx, n.a_avail, n.b_avail,
            n.c_avail,
        )
    }

    /// Stores one MV for every 4x4 block of the `w4`x`h4` sub-partition at
    /// `(x4, y4)`.
    #[allow(clippy::too_many_arguments)]
    fn set_mv_block(
        &mut self,
        mb_x: usize,
        mb_y: usize,
        x4: usize,
        y4: usize,
        w4: usize,
        h4: usize,
        mv: [i16; 2],
        ref_idx: i8,
    ) {
        for by in y4..y4 + h4 {
            for bx in x4..x4 + w4 {
                self.mv_ctx
                    .set(mb_x as u32, mb_y as u32, bx + by * 4, mv, ref_idx);
            }
        }
    }

    fn save_mv(&self, mb_x: usize, mb_y: usize) -> MvState {
        let mut state = MvState {
            mv: [[0i16; 2]; 16],
            ref_idx: [0i8; 16],
            raw_l0: [0i8; 16],
            mv_l1: [[0i16; 2]; 16],
            ref_idx_l1: [0i8; 16],
            raw_l1: [0i8; 16],
            field: self.mv_ctx.mb_field[mb_y * self.mb_width + mb_x],
        };
        for blk in 0..16 {
            (state.mv[blk], state.ref_idx[blk]) = self.mv_ctx.get(mb_x as u32, mb_y as u32, blk);
            state.raw_l0[blk] = self.mv_ctx.raw_l0(mb_x as u32, mb_y as u32, blk);
            (state.mv_l1[blk], state.ref_idx_l1[blk]) =
                self.mv_ctx.get_l1(mb_x as u32, mb_y as u32, blk);
            state.raw_l1[blk] = self.mv_ctx.raw_l1(mb_x as u32, mb_y as u32, blk);
        }
        state
    }

    fn restore_mv(&mut self, mb_x: usize, mb_y: usize, state: MvState) {
        for blk in 0..16 {
            self.mv_ctx.set_raw(
                mb_x as u32,
                mb_y as u32,
                blk,
                state.mv[blk],
                state.ref_idx[blk],
                state.raw_l0[blk],
            );
            self.mv_ctx.set_l1_raw(
                mb_x as u32,
                mb_y as u32,
                blk,
                state.mv_l1[blk],
                state.ref_idx_l1[blk],
                state.raw_l1[blk],
            );
        }
        self.mv_ctx.mb_field[mb_y * self.mb_width + mb_x] = state.field;
    }

    /// Chooses the sub-partition layout and MVs of every 8x8 partition of a
    /// P_8x8 macroblock.
    ///
    /// Each 8x8 partition is refined on its own: the four `sub_mb_type`s
    /// (8x8, 8x4, 4x8, 4x4) are compared by rate-distortion,
    /// `ssd + lambda^2 * bits`, where the bits are the `sub_mb_type` code plus
    /// the MVDs against the median predictors the decoder will derive. The
    /// 16x16 decision and the plain 8x8 MV seed every search, so a split is
    /// only taken when it predicts better or much cheaper. MVs are committed
    /// in coding order so the next partition predicts from them, exactly like
    /// the decoder.
    fn plan_p8x8(
        &mut self,
        source: &PaddedPlanes,
        refs: &[&PaddedPlanes],
        mb_x: usize,
        mb_y: usize,
        seed: [i16; 2],
        sub: bool,
    ) -> [PartitionPlan; 4] {
        let ref_count = self.active_ref_count(mb_x, mb_y).min(refs.len()).max(1);
        let mut plans = [PartitionPlan::EMPTY; 4];
        for i in 0..4 {
            let part_x = (i % 2) * 2;
            let part_y = (i / 2) * 2;
            let candidates = if sub {
                match forced_sub_type() {
                    Some(t) => t..t + 1,
                    None => 0..4,
                }
            } else {
                0..1
            };
            let mut best = PartitionPlan::EMPTY;
            let mut best_cost = f64::MAX;
            let mut parent = [0i16; 2];
            let mut parent_cost = f64::MAX;
            for sub_type in candidates {
                let layout = SUB_MB_PARTITIONS[sub_type];
                // One ref_idx is signalled per 8x8 partition, shared by all
                // its sub-partitions, so the reference is chosen jointly
                // with the sub_mb_type.
                for r in 0..ref_count {
                    let reference = refs[r];
                    let ref_idx = r as i8;
                    let state = self.save_mv(mb_x, mb_y);
                    let mut parts = [SubPart::EMPTY; 4];
                    let mut ssd = 0u64;
                    let mut bits = ue_len(sub_type as u32) + ref_idx_cost(r as u8, ref_count);
                    for (k, &(dx, dy, w4, h4)) in layout.iter().enumerate() {
                        let x4 = part_x + dx as usize;
                        let y4 = part_y + dy as usize;
                        let mvp = self.p8x8_mvp_at(mb_x, mb_y, x4, y4, w4 as usize, ref_idx);
                        // The sub-partition's own predictor gets the full search;
                        // the parent 8x8 MV and the 16x16 decision are merged.
                        let mut predictors = [[0i16; 2]; 3];
                        let mut count = 0;
                        let extra = if sub_type == 0 {
                            &[mvp][..]
                        } else {
                            &[parent][..]
                        };
                        for cand in [mvp, seed].into_iter().chain(extra.iter().copied()) {
                            if !predictors[..count].contains(&cand) {
                                predictors[count] = cand;
                                count += 1;
                            }
                        }
                        let mv = self.me.search_block(
                            source,
                            reference,
                            mb_x * 16 + x4 * 4,
                            mb_y * 16 + y4 * 4,
                            w4 as usize * 4,
                            h4 as usize * 4,
                            &predictors[..count],
                            self.luma_stride,
                            self.pic_width,
                            self.pic_height,
                        );
                        self.set_mv_block(
                            mb_x,
                            mb_y,
                            x4,
                            y4,
                            w4 as usize,
                            h4 as usize,
                            mv,
                            ref_idx,
                        );
                        ssd += self.sub_part_ssd(
                            source,
                            reference,
                            mb_x,
                            mb_y,
                            x4,
                            y4,
                            w4 as usize,
                            h4 as usize,
                            mv,
                        );
                        bits += se_len(i32::from(mv[0]) - i32::from(mvp[0]))
                            + se_len(i32::from(mv[1]) - i32::from(mvp[1]));
                        parts[k] = SubPart {
                            x4: dx,
                            y4: dy,
                            w4,
                            h4,
                            mv,
                            ref_idx: r as u8,
                        };
                    }
                    self.restore_mv(mb_x, mb_y, state);
                    let cost = ssd as f64 + self.lambda2 * f64::from(bits);
                    if sub_type == 0 && cost < parent_cost {
                        parent_cost = cost;
                        parent = parts[0].mv;
                    }
                    if cost < best_cost {
                        best_cost = cost;
                        best = PartitionPlan {
                            sub_mb_type: sub_type as u8,
                            parts,
                            count: layout.len(),
                        };
                    }
                }
            }
            // Commit the winner so the next partition predicts from it.
            for part in best.parts() {
                self.set_mv_block(
                    mb_x,
                    mb_y,
                    part_x + part.x4 as usize,
                    part_y + part.y4 as usize,
                    part.w4 as usize,
                    part.h4 as usize,
                    part.mv,
                    part.ref_idx as i8,
                );
            }
            plans[i] = best;
        }
        plans
    }

    /// One P_8x8 trial: plans the partitions (optionally refined into
    /// sub-partitions), writes the macroblock to measure its bit cost and
    /// reconstruction error, then rolls the state back. Returns
    /// `(cost, ssd, plans)`.
    // Same natural grouping as [`Self::encode_p_mb`]: pictures, position, MV.
    #[allow(clippy::too_many_arguments)]
    fn try_p8x8(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        refs: &[&PaddedPlanes],
        mb_x: usize,
        mb_y: usize,
        seed: [i16; 2],
        sub: bool,
    ) -> (f64, u64, [PartitionPlan; 4]) {
        let state = self.save_state(bw, recon, mb_x, mb_y);
        // plan_p8x8 commits its MVs as it goes so later partitions predict
        // from them. Rewind that before measuring the bit cost: the final
        // write starts from the same clean context the decoder sees, and a
        // trial that measured MVDs against already-coded later partitions
        // would undercount them.
        let mv_state = self.save_mv(mb_x, mb_y);
        let start = bw.bits_written();
        let plans = self.plan_p8x8(source, refs, mb_x, mb_y, seed, sub);
        self.restore_mv(mb_x, mb_y, mv_state);
        let ssd = self.write_p8x8(bw, source, recon, refs, mb_x, mb_y, &plans);
        let bits = bw.bits_written() - start;
        self.restore_state(bw, recon, mb_x, mb_y, state);
        (bits as f64 + ssd as f64 / self.lambda2, ssd, plans)
    }

    /// Squared error of the motion-compensated prediction of one sub-partition
    /// (luma plus co-located chroma), without touching the reconstruction.
    #[allow(clippy::too_many_arguments)]
    fn sub_part_ssd(
        &mut self,
        source: &PaddedPlanes,
        reference: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        x4: usize,
        y4: usize,
        w4: usize,
        h4: usize,
        mv: [i16; 2],
    ) -> u64 {
        let w = w4 * 4;
        let h = h4 * 4;
        let mut pred = [0u8; 256];
        let (px, py, dx, dy) =
            mv_to_ref_pos_luma(mv, mb_x as u32, mb_y as u32, x4 as u32, y4 as u32);
        mc_luma(
            &mut pred,
            w,
            &reference.luma,
            self.luma_stride,
            px,
            py,
            dx,
            dy,
            w,
            h,
            self.pic_width,
            self.pic_height,
            &mut self.mc_scratch,
        );
        let x = mb_x * 16 + x4 * 4;
        let y = mb_y * 16 + y4 * 4;
        let mut ssd = 0u64;
        for j in 0..h {
            for i in 0..w {
                ssd += u64::from(
                    source.luma[(y + j) * self.luma_stride + x + i].abs_diff(pred[j * w + i]),
                )
                .pow(2);
            }
        }
        let cw = w / 2;
        let ch = h / 2;
        let (cx, cy, cdx, cdy) =
            mv_to_ref_pos_chroma(mv, mb_x as u32, mb_y as u32, x4 as u32, y4 as u32);
        let ox = mb_x * 8 + x4 * 2;
        let oy = mb_y * 8 + y4 * 2;
        for plane in 0..2 {
            let mut cpred = [0u8; 64];
            let (ref_plane, src_plane) = if plane == 0 {
                (&reference.cb, &source.cb)
            } else {
                (&reference.cr, &source.cr)
            };
            mc_chroma(
                &mut cpred,
                cw,
                ref_plane,
                self.chroma_stride,
                cx,
                cy,
                cdx,
                cdy,
                cw,
                ch,
                self.pic_width / 2,
                self.pic_height / 2,
            );
            for j in 0..ch {
                for i in 0..cw {
                    ssd += u64::from(
                        src_plane[(oy + j) * self.chroma_stride + ox + i]
                            .abs_diff(cpred[j * cw + i]),
                    )
                    .pow(2);
                }
            }
        }
        ssd
    }

    /// Motion compensation of one `w`x`h` luma partition at 4x4-block offset
    /// `(part_x, part_y)` into `recon`, with the co-located chroma block.
    // Same natural grouping as [`Self::encode_p_mb`]: pictures, position, MV.
    #[allow(clippy::too_many_arguments)]
    fn mc_partition(
        &mut self,
        recon: &mut PaddedPlanes,
        reference: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        part_x: usize,
        part_y: usize,
        w: usize,
        h: usize,
        mv: [i16; 2],
        weight_ref: WpRef,
    ) {
        let (px, py, dx, dy) =
            mv_to_ref_pos_luma(mv, mb_x as u32, mb_y as u32, part_x as u32, part_y as u32);
        let offset = (mb_y * 16 + part_y * 4) * self.luma_stride + mb_x * 16 + part_x * 4;
        mc_luma(
            &mut recon.luma[offset..],
            self.luma_stride,
            &reference.luma,
            self.luma_stride,
            px,
            py,
            dx,
            dy,
            w,
            h,
            self.pic_width,
            self.pic_height,
            &mut self.mc_scratch,
        );

        let (cx, cy, cdx, cdy) =
            mv_to_ref_pos_chroma(mv, mb_x as u32, mb_y as u32, part_x as u32, part_y as u32);
        let chroma_offset = (mb_y * 8 + part_y * 2) * self.chroma_stride + mb_x * 8 + part_x * 2;
        for plane in 0..2 {
            let (dst, src) = if plane == 0 {
                (&mut recon.cb, &reference.cb)
            } else {
                (&mut recon.cr, &reference.cr)
            };
            mc_chroma(
                &mut dst[chroma_offset..],
                self.chroma_stride,
                src,
                self.chroma_stride,
                cx,
                cy,
                cdx,
                cdy,
                w / 2,
                h / 2,
                self.pic_width / 2,
                self.pic_height / 2,
            );
        }
        if let Some((list, reference)) = weight_ref.entry()
            && let Some(pw) = self.wp_table(list)
        {
            let (lw, lo, ld) = pw.luma_at(reference);
            weight_rect(
                &mut recon.luma[offset..],
                self.luma_stride,
                w,
                h,
                lw,
                lo,
                ld,
            );
            for (plane, dst) in [&mut recon.cb, &mut recon.cr].into_iter().enumerate() {
                let (cw, co, cd) = pw.chroma_at(reference, plane);
                weight_rect(
                    &mut dst[chroma_offset..],
                    self.chroma_stride,
                    w / 2,
                    h / 2,
                    cw,
                    co,
                    cd,
                );
            }
        }
    }

    /// Motion compensation of one partition using a raw reference index:
    /// dispatches to the field view for field-coded MBAFF macroblocks and to
    /// the frame path otherwise.
    #[allow(clippy::too_many_arguments)]
    fn mc_partition_ref(
        &mut self,
        recon: &mut PaddedPlanes,
        reference: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        part_x: usize,
        part_y: usize,
        w: usize,
        h: usize,
        mv: [i16; 2],
        raw_ref: u8,
    ) {
        let weight_ref = if self.p_weights.is_some() {
            WpRef::P(raw_ref)
        } else {
            WpRef::None
        };
        if self.is_field(mb_x, mb_y) {
            let (_, parity) = self.ref_field_parts(raw_ref, mb_x, mb_y);
            self.mc_partition_field(
                recon, reference, mb_x, mb_y, part_x, part_y, w, h, mv, parity, weight_ref,
            );
        } else {
            self.mc_partition(
                recon, reference, mb_x, mb_y, part_x, part_y, w, h, mv, weight_ref,
            );
        }
    }

    /// Motion compensation of one partition of a field-coded MBAFF
    /// macroblock, mirroring the decoder's `apply_mc_partition`.
    ///
    /// Both sides are addressed as one field (H.264 6.4.3): the destination
    /// is the pair's field view with doubled stride, the reference is a field
    /// view with doubled stride and the bottom field offset when `parity` is
    /// 2. For 4:2:0 the chroma MV is shifted by two eighth-pels per field of
    /// parity difference between the current macroblock and the reference
    /// (FFmpeg h264_mb.c mc_dir_part).
    #[allow(clippy::too_many_arguments)]
    fn mc_partition_field(
        &mut self,
        recon: &mut PaddedPlanes,
        reference: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        part_x: usize,
        part_y: usize,
        w: usize,
        h: usize,
        mv: [i16; 2],
        parity: u8,
        weight_ref: WpRef,
    ) {
        debug_assert!(matches!(parity, 1 | 2));
        let luma = self.luma_view(mb_x, mb_y);
        let chroma_v = self.chroma_view(mb_x, mb_y);
        let field_row = (parity as usize - 1) * self.luma_stride;
        let mvx = i32::from(mv[0]);
        let mvy = i32::from(mv[1]);
        let px = (mb_x * 16 + part_x * 4) as i32 + mvx.div_euclid(4);
        let py = ((mb_y >> 1) * 16 + part_y * 4) as i32 + mvy.div_euclid(4);
        let dx = mvx.rem_euclid(4) as u8;
        let dy = mvy.rem_euclid(4) as u8;
        let dst = luma.at(mb_x * 16 + part_x * 4, part_y * 4);
        mc_luma(
            &mut recon.luma[dst..],
            luma.stride,
            &reference.luma[field_row..],
            2 * self.luma_stride,
            px,
            py,
            dx,
            dy,
            w,
            h,
            self.pic_width,
            self.pic_height / 2,
            &mut self.mc_scratch,
        );
        let cw = w / 2;
        let ch = h / 2;
        if cw == 0 || ch == 0 {
            return;
        }
        // Opposite-parity chroma offset (FFmpeg h264_mb.c:284-287).
        let cmvy = mvy + 2 * ((mb_y & 1) as i32 - (i32::from(parity) - 1));
        let cx = (mb_x * 8 + part_x * 2) as i32 + mvx.div_euclid(8);
        let cy = ((mb_y >> 1) * 8 + part_y * 2) as i32 + cmvy.div_euclid(8);
        let cdx = mvx.rem_euclid(8) as u8;
        let cdy = cmvy.rem_euclid(8) as u8;
        let chroma_row = (parity as usize - 1) * self.chroma_stride;
        let cdst = chroma_v.at(mb_x * 8 + part_x * 2, part_y * 2);
        for plane in 0..2 {
            let (dst, src) = if plane == 0 {
                (&mut recon.cb, &reference.cb)
            } else {
                (&mut recon.cr, &reference.cr)
            };
            mc_chroma(
                &mut dst[cdst..],
                chroma_v.stride,
                &src[chroma_row..],
                2 * self.chroma_stride,
                cx,
                cy,
                cdx,
                cdy,
                cw,
                ch,
                self.pic_width / 2,
                self.pic_height / 4,
            );
        }
        if let Some((list, reference)) = weight_ref.entry()
            && let Some(pw) = self.wp_table(list)
        {
            let (lw, lo, ld) = pw.luma_at(reference);
            weight_rect(&mut recon.luma[dst..], luma.stride, w, h, lw, lo, ld);
            for (plane, buf) in [&mut recon.cb, &mut recon.cr].into_iter().enumerate() {
                let (ww, wo, wd) = pw.chroma_at(reference, plane);
                weight_rect(&mut buf[cdst..], chroma_v.stride, cw, ch, ww, wo, wd);
            }
        }
    }

    /// Averages the list-1 prediction of one partition of a field-coded
    /// MBAFF macroblock into `recon`, which already holds the list-0
    /// prediction: the field-view counterpart of
    /// [`Self::mc_partition_avg`].
    #[allow(clippy::too_many_arguments)]
    fn mc_partition_field_avg(
        &mut self,
        recon: &mut PaddedPlanes,
        reference: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        part_x: usize,
        part_y: usize,
        w: usize,
        h: usize,
        mv: [i16; 2],
        parity: u8,
    ) {
        debug_assert!(matches!(parity, 1 | 2));
        let luma = self.luma_view(mb_x, mb_y);
        let chroma_v = self.chroma_view(mb_x, mb_y);
        let field_row = (parity as usize - 1) * self.luma_stride;
        let mvx = i32::from(mv[0]);
        let mvy = i32::from(mv[1]);
        let px = (mb_x * 16 + part_x * 4) as i32 + mvx.div_euclid(4);
        let py = ((mb_y >> 1) * 16 + part_y * 4) as i32 + mvy.div_euclid(4);
        let dx = mvx.rem_euclid(4) as u8;
        let dy = mvy.rem_euclid(4) as u8;
        let mut tmp = [0u8; 256];
        mc_luma(
            &mut tmp,
            w,
            &reference.luma[field_row..],
            2 * self.luma_stride,
            px,
            py,
            dx,
            dy,
            w,
            h,
            self.pic_width,
            self.pic_height / 2,
            &mut self.mc_scratch,
        );
        let dst = luma.at(mb_x * 16 + part_x * 4, part_y * 4);
        let weight = self.bi_weight;
        if let Some(w0) = weight {
            weighted_avg_inplace(&mut recon.luma[dst..], luma.stride, &tmp, w, w, h, w0);
        } else {
            avg_pixels_inplace(&mut recon.luma[dst..], luma.stride, &tmp, w, w, h);
        }

        let cw = w / 2;
        let ch = h / 2;
        if cw == 0 || ch == 0 {
            return;
        }
        // Opposite-parity chroma offset (FFmpeg h264_mb.c:284-287).
        let cmvy = mvy + 2 * ((mb_y & 1) as i32 - (i32::from(parity) - 1));
        let cx = (mb_x * 8 + part_x * 2) as i32 + mvx.div_euclid(8);
        let cy = ((mb_y >> 1) * 8 + part_y * 2) as i32 + cmvy.div_euclid(8);
        let cdx = mvx.rem_euclid(8) as u8;
        let cdy = cmvy.rem_euclid(8) as u8;
        let chroma_row = (parity as usize - 1) * self.chroma_stride;
        let cdst = chroma_v.at(mb_x * 8 + part_x * 2, part_y * 2);
        for plane in 0..2 {
            let (dst, src) = if plane == 0 {
                (&mut recon.cb, &reference.cb)
            } else {
                (&mut recon.cr, &reference.cr)
            };
            let mut ctmp = [0u8; 128];
            mc_chroma(
                &mut ctmp,
                cw,
                &src[chroma_row..],
                2 * self.chroma_stride,
                cx,
                cy,
                cdx,
                cdy,
                cw,
                ch,
                self.pic_width / 2,
                self.pic_height / 4,
            );
            if let Some(w0) = weight {
                weighted_avg_inplace(&mut dst[cdst..], chroma_v.stride, &ctmp, cw, cw, ch, w0);
            } else {
                mc_chroma_avg(
                    &mut dst[cdst..],
                    chroma_v.stride,
                    &src[chroma_row..],
                    2 * self.chroma_stride,
                    cx,
                    cy,
                    cdx,
                    cdy,
                    cw,
                    ch,
                    self.pic_width / 2,
                    self.pic_height / 4,
                );
            }
        }
    }

    /// Codes one P_8x8 macroblock: four 8x8 partitions, each with its own
    /// `sub_mb_type` and sub-partition MVs, the MVDs and the shared residual.
    // Same natural grouping as [`Self::encode_p_mb`]: pictures, position, MVs.
    #[allow(clippy::too_many_arguments)]
    fn write_p8x8(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        refs: &[&PaddedPlanes],
        mb_x: usize,
        mb_y: usize,
        plans: &[PartitionPlan; 4],
    ) -> u64 {
        // Prediction for all sub-partitions.
        for (i, plan) in plans.iter().enumerate() {
            let part_x = (i % 2) * 2;
            let part_y = (i / 2) * 2;
            for part in plan.parts() {
                self.mc_partition_ref(
                    recon,
                    refs[part.ref_idx as usize],
                    mb_x,
                    mb_y,
                    part_x + part.x4 as usize,
                    part_y + part.y4 as usize,
                    part.w4 as usize * 4,
                    part.h4 as usize * 4,
                    part.mv,
                    part.ref_idx,
                );
            }
        }

        // Syntax: mb_type, four sub_mb_type values, one ref_idx per 8x8
        // partition, then the MVDs of every sub-partition in coding order.
        bw.put_ue(MB_TYPE_P_8X8);
        for plan in plans {
            bw.put_ue(u32::from(plan.sub_mb_type));
        }
        for plan in plans {
            write_ref_idx(bw, plan.parts[0].ref_idx, self.ref_count_l0);
        }
        for (i, plan) in plans.iter().enumerate() {
            let part_x = (i % 2) * 2;
            let part_y = (i / 2) * 2;
            for part in plan.parts() {
                let x4 = part_x + part.x4 as usize;
                let y4 = part_y + part.y4 as usize;
                let mvp =
                    self.p8x8_mvp_at(mb_x, mb_y, x4, y4, part.w4 as usize, part.ref_idx as i8);
                bw.put_se(i32::from(part.mv[0]) - i32::from(mvp[0]));
                bw.put_se(i32::from(part.mv[1]) - i32::from(mvp[1]));
                self.set_mv_block(
                    mb_x,
                    mb_y,
                    x4,
                    y4,
                    part.w4 as usize,
                    part.h4 as usize,
                    part.mv,
                    part.ref_idx as i8,
                );
            }
        }

        let dct8x8_allowed = plans.iter().all(|plan| plan.sub_mb_type == 0);
        self.write_inter_residual(bw, source, recon, mb_x, mb_y, dct8x8_allowed)
    }

    /// Transforms, quantizes and reconstructs the inter residual whose
    /// prediction is already in `recon`, returning the coded levels.
    /// Shared by the CAVLC and CABAC inter syntax writers.
    fn code_inter_residual(
        &mut self,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
    ) -> InterResidualCoded {
        let x = mb_x * 16;
        let luma = self.luma_view(mb_x, mb_y);
        let scan = coeff_scan_4x4(self.is_field(mb_x, mb_y));
        let dequant_luma = &self.dequant.coeffs[0][self.qp as usize];

        // Luma: transform, quantize and reconstruct all sixteen blocks. Unlike
        // I_16x16 there is no separate DC Hadamard; every coefficient,
        // including DC, is coded in its block. A field-coded pair addresses
        // one field with a doubled stride and scans column-first.
        let mut levels = [[0i32; 16]; 16];
        let mut has_coeff = [false; 16];
        for by in 0..4 {
            for bx in 0..4 {
                let blk = by * 4 + bx;
                let mut residual = [0i32; 16];
                for j in 0..4 {
                    for i in 0..4 {
                        let idx = luma.at(x + bx * 4 + i, by * 4 + j);
                        residual[j * 4 + i] =
                            i32::from(source.luma[idx]) - i32::from(recon.luma[idx]);
                    }
                }
                let coeffs = forward_4x4(&residual);
                let mut block_levels = [0i32; 16];
                for k in 0..16 {
                    let raster = scan[k] as usize;
                    let level = quantize_ac(coeffs[raster], dequant_luma[raster], raster);
                    block_levels[k] = level;
                    has_coeff[blk] |= level != 0;
                }
                levels[blk] = block_levels;
                if has_coeff[blk] {
                    let mut coeffs = [0i16; 16];
                    for k in 0..16 {
                        coeffs[scan[k] as usize] = block_levels[k] as i16;
                    }
                    dequant::dequant_4x4(&mut coeffs, dequant_luma);
                    let offset = luma.at(x + bx * 4, by * 4);
                    idct::idct4x4_add(&mut recon.luma[offset..], luma.stride, &mut coeffs);
                }
            }
        }
        let mut luma_cbp = 0u32;
        for (blk, &has) in has_coeff.iter().enumerate() {
            if has {
                let group = ((blk / 4) / 2) * 2 + (blk % 4) / 2;
                luma_cbp |= 1 << group;
            }
        }

        // Chroma residual and reconstruction; the prediction is in recon.
        let chroma = self.code_chroma(source, recon, mb_x, mb_y);
        InterResidualCoded {
            levels,
            luma_cbp,
            chroma,
        }
    }

    /// Codes the inter residual of a macroblock whose prediction is already
    /// in `recon` with the 8x8 luma transform (`transform_size_8x8_flag = 1`),
    /// returning the raster-order levels of the four 8x8 blocks. Chroma always
    /// uses the 4x4 transform. Shared by the CAVLC and CABAC 8x8 writers.
    fn code_inter_residual_8x8(
        &mut self,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
    ) -> Inter8Coded {
        let x = mb_x * 16;
        let luma = self.luma_view(mb_x, mb_y);

        let mut levels = [[0i32; 64]; 4];
        let mut luma_cbp = 0u32;
        for i8x8 in 0..4 {
            let bx8 = (i8x8 % 2) * 8;
            let by8 = (i8x8 / 2) * 8;
            let mut residual = [0i32; 64];
            for j in 0..8 {
                for i in 0..8 {
                    let idx = luma.at(x + bx8 + i, by8 + j);
                    residual[j * 8 + i] = i32::from(source.luma[idx]) - i32::from(recon.luma[idx]);
                }
            }
            let block_levels = {
                let quant = self.quant8();
                quant.quantize(&residual)
            };
            if block_levels.iter().any(|&level| level != 0) {
                luma_cbp |= 1 << i8x8;
                let mut coeffs = [0i16; 64];
                for (dst, &level) in coeffs.iter_mut().zip(block_levels.iter()) {
                    *dst = level as i16;
                }
                dequant::dequant_8x8(&mut coeffs, &self.dequant8.coeffs[0][self.qp as usize]);
                let offset = luma.at(x + bx8, by8);
                idct::idct8x8_add(&mut recon.luma[offset..], luma.stride, &mut coeffs);
            }
            levels[i8x8] = block_levels;
        }

        // Chroma residual and reconstruction; the prediction is in recon.
        let chroma = self.code_chroma(source, recon, mb_x, mb_y);
        Inter8Coded {
            levels,
            luma_cbp,
            chroma,
        }
    }
    /// Codes the luma and chroma residual of an inter macroblock whose
    /// prediction is already in `recon`, writes the coded block pattern and
    /// the QP delta, and returns the squared reconstruction error.
    ///
    /// `dct8x8_allowed` mirrors the decoder's condition for reading the
    /// `transform_size_8x8_flag` bit of an inter macroblock: the PPS enables
    /// the 8x8 transform and every sub-macroblock partition is 8x8
    /// (H.264 7.3.5.3.1). The encoder codes the residual 4x4 only, so the bit
    /// is always 0, but it must be present exactly when the decoder reads it.
    fn write_inter_residual(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        dct8x8_allowed: bool,
    ) -> u64 {
        if self.i8x8_rd && self.transform_8x8_mode && dct8x8_allowed {
            return self.write_inter_residual_rd(bw, source, recon, mb_x, mb_y);
        }
        let coded = self.code_inter_residual(source, recon, mb_x, mb_y);
        self.write_inter_residual_4x4(bw, source, recon, mb_x, mb_y, &coded, dct8x8_allowed)
    }

    /// Rate-distortion choice between the 4x4 and 8x8 luma transform of one
    /// inter macroblock (`i8x8_rd`): each variant is coded and written into a
    /// trial, the cheaper `bits + ssd / lambda^2` wins, and the winner is kept
    /// (8x8) or re-coded after rolling the trial back (4x4). Precondition:
    /// `i8x8_rd`, `transform_8x8_mode` and `dct8x8_allowed` all hold.
    fn write_inter_residual_rd(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
    ) -> u64 {
        let state = self.save_state(bw, recon, mb_x, mb_y);
        let start = bw.bits_written();
        let coded4 = self.code_inter_residual(source, recon, mb_x, mb_y);
        let ssd4 = self.write_inter_residual_4x4(bw, source, recon, mb_x, mb_y, &coded4, true);
        let bits4 = bw.bits_written() - start;
        self.restore_state(bw, recon, mb_x, mb_y, state);

        let state = self.save_state(bw, recon, mb_x, mb_y);
        let start = bw.bits_written();
        let coded8 = self.code_inter_residual_8x8(source, recon, mb_x, mb_y);
        let ssd8 = self.write_inter_residual_8x8(bw, source, recon, mb_x, mb_y, &coded8);
        let bits8 = bw.bits_written() - start;

        let use8 =
            bits8 as f64 + ssd8 as f64 / self.lambda2 < bits4 as f64 + ssd4 as f64 / self.lambda2;
        if use8 {
            // The 8x8 trial already wrote the chosen syntax and
            // reconstruction; keeping it avoids coding the macroblock twice.
            self.transform_8x8[mb_y * self.mb_width + mb_x] = true;
            ssd8
        } else {
            self.restore_state(bw, recon, mb_x, mb_y, state);
            let coded4 = self.code_inter_residual(source, recon, mb_x, mb_y);
            self.write_inter_residual_4x4(bw, source, recon, mb_x, mb_y, &coded4, true)
        }
    }

    /// Writes the CAVLC residual syntax of an inter macroblock coded with the
    /// 4x4 transform (`transform_size_8x8_flag` absent or 0) and returns the
    /// squared reconstruction error.
    // Same natural grouping as the other residual writers: output, pictures, position.
    #[allow(clippy::too_many_arguments)]
    fn write_inter_residual_4x4(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        coded: &InterResidualCoded,
        dct8x8_allowed: bool,
    ) -> u64 {
        let luma_cbp = coded.luma_cbp;
        let chroma = &coded.chroma;

        let cbp = luma_cbp | (chroma.cbp << 4);
        write_cbp_inter(bw, cbp);
        if self.transform_8x8_mode && (cbp & 0x0F) != 0 && dct8x8_allowed {
            bw.put_bit(false); // transform_size_8x8_flag: inter uses 4x4 here
        }
        if cbp != 0 {
            self.write_mb_qp_delta(bw);
        }

        // Luma residual blocks in H.264 block scan order.
        for scan_idx in 0..16 {
            let raster = SCAN_TO_RASTER[scan_idx];
            let bx = raster % 4;
            let by = raster / 4;
            let group = (by / 2) * 2 + bx / 2;
            let nc = self.nc_luma(mb_x, mb_y, bx, by);
            let nz = if luma_cbp & (1 << group) != 0 {
                write_residual_block(bw, &coded.levels[raster], 16, nc)
            } else {
                0
            };
            self.nnz_luma[(mb_y * 4 + by) * self.mb_width * 4 + mb_x * 4 + bx] = nz;
        }

        self.write_chroma(bw, mb_x, mb_y, chroma);

        self.mb_ssd(source, recon, mb_x, mb_y)
    }

    /// Writes the CAVLC residual syntax of an inter macroblock coded with the
    /// 8x8 transform (`transform_size_8x8_flag = 1`): the luma residual runs
    /// as four 8x8 blocks split into 4x4 sub-blocks with the 8x8 scan, each
    /// sub-block summing its non-zero counts into the 8x8 group's first
    /// raster position for the neighbour context.
    fn write_inter_residual_8x8(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        coded: &Inter8Coded,
    ) -> u64 {
        let luma_cbp = coded.luma_cbp;
        let chroma = &coded.chroma;

        let cbp = luma_cbp | (chroma.cbp << 4);
        write_cbp_inter(bw, cbp);
        if self.transform_8x8_mode && (cbp & 0x0F) != 0 {
            bw.put_bit(true); // transform_size_8x8_flag
        }
        if cbp != 0 {
            self.write_mb_qp_delta(bw);
        }

        let mb_width = self.mb_width;
        for i8x8 in 0..4 {
            let mut group_nz = 0u8;
            for i4x4 in 0..4 {
                let scan_idx = i8x8 * 4 + i4x4;
                let raster = SCAN_TO_RASTER[scan_idx];
                let bx = raster % 4;
                let by = raster / 4;
                let position = (mb_y * 4 + by) * mb_width * 4 + mb_x * 4 + bx;
                if luma_cbp & (1 << i8x8) != 0 {
                    let nc = self.nc_luma(mb_x, mb_y, bx, by);
                    let sub = &coeff_scan_8x8_cavlc(self.is_field(mb_x, mb_y))[i4x4];
                    let mut block = [0i32; 16];
                    for (k, coeff) in block.iter_mut().enumerate() {
                        *coeff = coded.levels[i8x8][sub[k] as usize];
                    }
                    let nz = write_residual_block(bw, &block, 16, nc);
                    self.nnz_luma[position] = nz;
                    group_nz += nz;
                } else {
                    self.nnz_luma[position] = 0;
                }
            }
            let first = SCAN_TO_RASTER[i8x8 * 4];
            let first_position = (mb_y * 4 + first / 4) * mb_width * 4 + mb_x * 4 + first % 4;
            self.nnz_luma[first_position] = group_nz.min(16);
        }
        self.write_chroma(bw, mb_x, mb_y, chroma);

        self.mb_ssd(source, recon, mb_x, mb_y)
    }
    // ------------------------------------------------------------------
    // CABAC
    // ------------------------------------------------------------------

    /// Picture-wide non-zero-count view for CABAC context derivation.
    fn nnz_view(&self) -> NnzView<'_> {
        NnzView {
            luma: &self.nnz_luma,
            cb: &self.nnz_cb,
            cr: &self.nnz_cr,
            luma_width: self.mb_width * 4,
            chroma_width: self.mb_width * 2,
        }
    }

    /// Neighbour `transform_size_8x8_flag` sum for CABAC context 399
    /// (FFmpeg h264_mvpred.h:928).
    fn neighbor_transform_size(&self, mb_x: usize, mb_y: usize) -> usize {
        let mut ts = 0usize;
        if let Some((left, _)) = self.left_luma_source(mb_x, mb_y, 0)
            && self.transform_8x8[left]
        {
            ts += 1;
        }
        if let Some(top) = self.context_neighbors(mb_x, mb_y).1
            && self.transform_8x8[top]
        {
            ts += 1;
        }
        ts
    }

    /// CABAC variant of [`Self::encode_mb`]: codes one intra macroblock.
    /// I_PCM is not supported in CABAC-coded slices by this encoder.
    pub fn encode_mb_cabac(
        &mut self,
        cabac: &mut CabacSlice,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
    ) {
        self.is_intra[mb_y * self.mb_width + mb_x] = true;
        self.mb_kind[mb_y * self.mb_width + mb_x] = MBK_INTRA;
        self.transform_8x8[mb_y * self.mb_width + mb_x] = false;
        if self.mbaff && mb_y.is_multiple_of(2) {
            // The CABAC writer already wrote the pair's field flag.
            self.begin_pair(mb_x, mb_y);
        }
        self.sync_mv_field(mb_x, mb_y);
        cabac.set_cur_field(self.is_field(mb_x, mb_y));

        // I_16x16 trial.
        let checkpoint = cabac.checkpoint(mb_x, mb_y);
        let start = cabac.bits_written();
        let state = self.save_samples(recon, mb_x, mb_y);
        let i16 = self.code_i16x16(source, recon, mb_x, mb_y);
        self.write_i16x16_cabac(cabac, mb_x, mb_y, &i16, IntraCtx::I);
        let bits = cabac.bits_written() - start;
        self.restore_samples(recon, mb_x, mb_y, state);
        cabac.rollback(checkpoint);
        let mut best_cost = bits as f64 + i16.ssd as f64 / self.lambda2;
        let mut best_kind = 0u8; // 0 = I_16x16, 1 = I_4x4, 2 = I_8x8

        // I_4x4 trial.
        if self.intra.i4x4 {
            let checkpoint = cabac.checkpoint(mb_x, mb_y);
            let start = cabac.bits_written();
            let state = self.save_samples(recon, mb_x, mb_y);
            let coded = self.code_i4x4(source, recon, mb_x, mb_y);
            self.write_i4x4_cabac(cabac, mb_x, mb_y, &coded, IntraCtx::I);
            let bits = cabac.bits_written() - start;
            self.restore_samples(recon, mb_x, mb_y, state);
            cabac.rollback(checkpoint);
            let cost = bits as f64 + coded.ssd as f64 / self.lambda2;
            if cost < best_cost {
                best_cost = cost;
                best_kind = 1;
            }
        }

        // I_8x8 trial (only legal when the PPS signals the 8x8 transform).
        if self.intra.i8x8 && self.transform_8x8_mode {
            let checkpoint = cabac.checkpoint(mb_x, mb_y);
            let start = cabac.bits_written();
            let state = self.save_samples(recon, mb_x, mb_y);
            let coded = self.code_i8x8(source, recon, mb_x, mb_y);
            self.write_i8x8_cabac(cabac, mb_x, mb_y, &coded, IntraCtx::I);
            let bits = cabac.bits_written() - start;
            self.restore_samples(recon, mb_x, mb_y, state);
            cabac.rollback(checkpoint);
            let cost = bits as f64 + coded.ssd as f64 / self.lambda2;
            if cost < best_cost {
                best_kind = 2;
            }
        }

        match best_kind {
            0 => {
                let coded = self.code_i16x16(source, recon, mb_x, mb_y);
                self.write_i16x16_cabac(cabac, mb_x, mb_y, &coded, IntraCtx::I);
                self.mark_dc_modes(mb_x, mb_y);
            }
            1 => {
                let coded = self.code_i4x4(source, recon, mb_x, mb_y);
                self.write_i4x4_cabac(cabac, mb_x, mb_y, &coded, IntraCtx::I);
            }
            _ => {
                let coded = self.code_i8x8(source, recon, mb_x, mb_y);
                self.write_i8x8_cabac(cabac, mb_x, mb_y, &coded, IntraCtx::I);
            }
        }
    }

    /// Codes one I_16x16 macroblock with CABAC.
    fn write_i16x16_cabac(
        &mut self,
        cabac: &mut CabacSlice,
        mb_x: usize,
        mb_y: usize,
        coded: &I16Coded,
        ctx: IntraCtx,
    ) {
        let luma_cbp = coded.luma_cbp != 0;
        match ctx {
            IntraCtx::P => cabac.p_intra(mb_x, mb_y, coded.pred_mode, coded.chroma.cbp, luma_cbp),
            IntraCtx::B => {
                cabac.b_intra_16x16(mb_x, mb_y, coded.pred_mode, coded.chroma.cbp, luma_cbp)
            }
            IntraCtx::I => cabac.intra_mb_type(
                mb_x,
                mb_y,
                3,
                true,
                coded.pred_mode,
                coded.chroma.cbp,
                luma_cbp,
            ),
        }
        cabac.chroma_pred_mode(mb_x, mb_y, coded.chroma_mode);
        cabac.qp_delta(i32::from(self.qp));

        // Luma DC in the macroblock's coefficient scan order.
        let scan = coeff_scan_4x4(self.is_field(mb_x, mb_y));
        let mut dc_scan = [0i32; 16];
        for (k, slot) in dc_scan.iter_mut().enumerate() {
            *slot = coded.dc_levels[scan[k] as usize];
        }
        let dc_nz = {
            let nnz = self.nnz_view();
            cabac.luma_dc(mb_x, mb_y, &nnz, true, &dc_scan)
        };

        // Luma AC blocks in H.264 block scan order. Every block's CBF is coded
        // when any 8x8 group is coded, matching the decoder's residual loop.
        if coded.luma_cbp != 0 {
            for scan_idx in 0..16 {
                let raster = SCAN_TO_RASTER[scan_idx];
                let nz = {
                    let nnz = self.nnz_view();
                    cabac.luma_ac(mb_x, mb_y, &nnz, true, raster, &coded.ac_levels[raster])
                };
                let bx = raster % 4;
                let by = raster / 4;
                self.nnz_luma[(mb_y * 4 + by) * self.mb_width * 4 + mb_x * 4 + bx] = nz;
            }
        } else {
            for blk in 0..16 {
                self.nnz_luma[(mb_y * 4 + blk / 4) * self.mb_width * 4 + mb_x * 4 + blk % 4] = 0;
            }
        }

        let chroma_dc = self.write_chroma_cabac(cabac, mb_x, mb_y, &coded.chroma, true);

        // I_16x16 signals luma CBP as all-or-nothing in mb_type: the
        // decoder's I_MB_TYPE_INFO stores 0xF for every 8x8 group when any
        // luma AC coefficient is coded, so the neighbour cache must too.
        let signalled_luma_cbp = if coded.luma_cbp != 0 { 0xF } else { 0 };
        let mut cbp = signalled_luma_cbp | (coded.chroma.cbp << 4) | chroma_dc;
        if dc_nz > 0 {
            cbp |= 0x100;
        }
        cabac.update_mb(mb_x, mb_y, false, false, true, true, coded.chroma_mode, cbp);
    }

    /// Codes one I_4x4 macroblock with CABAC.
    fn write_i4x4_cabac(
        &mut self,
        cabac: &mut CabacSlice,
        mb_x: usize,
        mb_y: usize,
        coded: &I4Coded,
        ctx: IntraCtx,
    ) {
        match ctx {
            IntraCtx::P => cabac.p_intra_nxn(),
            IntraCtx::B => cabac.b_intra_nxn(mb_x, mb_y),
            IntraCtx::I => cabac.intra_nxn(mb_x, mb_y, 3, true),
        }
        if self.transform_8x8_mode {
            let ts = self.neighbor_transform_size(mb_x, mb_y);
            cabac.transform_size(ts, false);
        }
        self.write_intra_modes_cabac(cabac, mb_x, mb_y, &coded.modes, 1);
        cabac.chroma_pred_mode(mb_x, mb_y, coded.chroma_mode);

        cabac.cbp_luma(mb_x, mb_y, coded.luma_cbp, true);
        cabac.cbp_chroma(mb_x, mb_y, coded.chroma.cbp, true);

        let cbp = coded.luma_cbp | (coded.chroma.cbp << 4);
        let mut stored_cbp = cbp;
        if cbp != 0 {
            cabac.qp_delta(i32::from(self.qp));
            for scan_idx in 0..16 {
                let raster = SCAN_TO_RASTER[scan_idx];
                let group = (raster / 4 / 2) * 2 + (raster % 4) / 2;
                let nz = if coded.luma_cbp & (1 << group) != 0 {
                    let nnz = self.nnz_view();
                    cabac.luma_4x4(mb_x, mb_y, &nnz, true, raster, &coded.levels[raster])
                } else {
                    0
                };
                let bx = raster % 4;
                let by = raster / 4;
                self.nnz_luma[(mb_y * 4 + by) * self.mb_width * 4 + mb_x * 4 + bx] = nz;
            }
            stored_cbp |= self.write_chroma_cabac(cabac, mb_x, mb_y, &coded.chroma, true);
        } else {
            self.clear_nnz(mb_x, mb_y);
        }
        cabac.update_mb(
            mb_x,
            mb_y,
            false,
            false,
            false,
            true,
            coded.chroma_mode,
            stored_cbp,
        );
    }

    /// Codes one I_8x8 macroblock with CABAC: eight-by-eight transform flag 1,
    /// four prediction modes and cat-5 residual blocks.
    fn write_i8x8_cabac(
        &mut self,
        cabac: &mut CabacSlice,
        mb_x: usize,
        mb_y: usize,
        coded: &I8Coded,
        ctx: IntraCtx,
    ) {
        match ctx {
            IntraCtx::P => cabac.p_intra_nxn(),
            IntraCtx::B => cabac.b_intra_nxn(mb_x, mb_y),
            IntraCtx::I => cabac.intra_nxn(mb_x, mb_y, 3, true),
        }
        if self.transform_8x8_mode {
            let ts = self.neighbor_transform_size(mb_x, mb_y);
            cabac.transform_size(ts, true);
        }
        self.write_intra_modes_cabac(cabac, mb_x, mb_y, &coded.modes, 4);
        cabac.chroma_pred_mode(mb_x, mb_y, coded.chroma_mode);

        cabac.cbp_luma(mb_x, mb_y, coded.luma_cbp, true);
        cabac.cbp_chroma(mb_x, mb_y, coded.chroma.cbp, true);

        let cbp = coded.luma_cbp | (coded.chroma.cbp << 4);
        let mut stored_cbp = cbp;
        if cbp != 0 {
            cabac.qp_delta(i32::from(self.qp));
            for i8x8 in 0..4usize {
                let mut nz = 0u8;
                if coded.luma_cbp & (1 << i8x8) != 0 {
                    // The quantizer emits raster-order levels; the 8x8
                    // significance map runs in the macroblock's scan order.
                    let order = coeff_scan_8x8(self.is_field(mb_x, mb_y));
                    let mut scan = [0i32; 64];
                    for (k, slot) in scan.iter_mut().enumerate() {
                        *slot = coded.levels[i8x8][order[k] as usize];
                    }
                    nz = cabac.luma_8x8(&scan).min(16);
                }
                // The decoder broadcasts the 8x8 non-zero count to all four
                // constituent 4x4 blocks for neighbour context.
                for k in 0..4 {
                    let raster = SCAN_TO_RASTER[i8x8 * 4 + k];
                    let bx = raster % 4;
                    let by = raster / 4;
                    self.nnz_luma[(mb_y * 4 + by) * self.mb_width * 4 + mb_x * 4 + bx] = nz;
                }
            }
            stored_cbp |= self.write_chroma_cabac(cabac, mb_x, mb_y, &coded.chroma, true);
        } else {
            self.clear_nnz(mb_x, mb_y);
        }
        cabac.update_mb(
            mb_x,
            mb_y,
            false,
            false,
            false,
            true,
            coded.chroma_mode,
            stored_cbp,
        );
    }

    /// Codes the chroma residual of one macroblock with CABAC and updates the
    /// chroma non-zero counts. Returns the chroma DC coded flags (CBP bits 6-7).
    fn write_chroma_cabac(
        &mut self,
        cabac: &mut CabacSlice,
        mb_x: usize,
        mb_y: usize,
        chroma: &ChromaCoding,
        is_intra: bool,
    ) -> u32 {
        let width = self.mb_width * 2;
        let mut dc_coded = 0u32;
        if chroma.cbp > 0 {
            for plane in 0..2 {
                let coded = {
                    let nnz = self.nnz_view();
                    cabac.chroma_dc(mb_x, mb_y, &nnz, is_intra, plane, &chroma.dc_levels[plane])
                };
                if coded {
                    dc_coded |= 0x40 << plane;
                }
            }
        }
        for plane in 0..2 {
            for blk in 0..4 {
                let bx = blk % 2;
                let by = blk / 2;
                let idx = (mb_y * 2 + by) * width + mb_x * 2 + bx;
                let nz = if chroma.cbp == 2 {
                    let block_idx = 16 + 4 * plane + blk;
                    let nnz = self.nnz_view();
                    cabac.chroma_ac(
                        mb_x,
                        mb_y,
                        &nnz,
                        is_intra,
                        block_idx,
                        &chroma.ac_levels[plane][blk],
                    )
                } else {
                    0
                };
                if plane == 0 {
                    self.nnz_cb[idx] = nz;
                } else {
                    self.nnz_cr[idx] = nz;
                }
            }
        }
        dc_coded
    }

    /// Codes one P_L0_16x16 macroblock with CABAC.
    #[allow(clippy::too_many_arguments)]
    fn write_p16x16_cabac(
        &mut self,
        cabac: &mut CabacSlice,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        refs: &[&PaddedPlanes],
        mb_x: usize,
        mb_y: usize,
        mv: [i16; 2],
        ref_idx: u8,
    ) -> u64 {
        self.mc_mb_ref(recon, refs, mb_x, mb_y, mv, ref_idx);

        cabac.p_inter_type(MB_TYPE_P_L0_16X16);
        let n = self
            .mv_ctx
            .get_neighbors_slice(mb_x as u32, mb_y as u32, 0, 0, 4, None, 0);
        let mvp = mvpred::predict_mv(
            n.mv_a,
            n.mv_b,
            n.mv_c,
            n.ref_a,
            n.ref_b,
            n.ref_c,
            ref_idx as i8,
            n.a_avail,
            n.b_avail,
            n.c_avail,
        );
        let mvd = [
            i32::from(mv[0]) - i32::from(mvp[0]),
            i32::from(mv[1]) - i32::from(mvp[1]),
        ];
        cabac.begin_inter_mb(mb_x, mb_y);
        if self.active_ref_count(mb_x, mb_y) > 1 {
            cabac.partition_ref(0, 0, 0, 4, 4, ref_idx);
        }
        cabac.partition_mvd(0, 0, 0, 4, 4, mvd);
        cabac.end_inter_mb(mb_x, mb_y);

        let stored_cbp = self.write_inter_residual_cabac_rd(cabac, source, recon, mb_x, mb_y);

        cabac.update_mb(mb_x, mb_y, false, false, false, false, 0, stored_cbp);
        self.mb_ssd(source, recon, mb_x, mb_y)
    }

    /// Writes the CABAC residual syntax of an inter macroblock whose
    /// prediction is already in `recon`, updating the neighbour caches.
    /// Returns the stored CBP (with the chroma DC coded flags).
    // Same natural grouping as the other residual writers: output, position,
    // residual, and whether the 8x8 transform flag may be read.
    #[allow(clippy::too_many_arguments)]
    fn write_inter_residual_cabac(
        &mut self,
        cabac: &mut CabacSlice,
        mb_x: usize,
        mb_y: usize,
        levels: &[[i32; 16]; 16],
        luma_cbp: u32,
        chroma: &ChromaCoding,
        allow8: bool,
    ) -> u32 {
        let cbp = luma_cbp | (chroma.cbp << 4);
        cabac.cbp_luma(mb_x, mb_y, luma_cbp, false);
        cabac.cbp_chroma(mb_x, mb_y, chroma.cbp, false);
        if self.transform_8x8_mode && luma_cbp != 0 && allow8 {
            let ts = self.neighbor_transform_size(mb_x, mb_y);
            cabac.transform_size(ts, false); // inter uses the 4x4 transform here
        }

        let mut stored_cbp = cbp;
        if cbp != 0 {
            cabac.qp_delta(i32::from(self.qp));
            for scan_idx in 0..16 {
                let raster = SCAN_TO_RASTER[scan_idx];
                let group = (raster / 4 / 2) * 2 + (raster % 4) / 2;
                let nz = if luma_cbp & (1 << group) != 0 {
                    let nnz = self.nnz_view();
                    cabac.luma_4x4(mb_x, mb_y, &nnz, false, raster, &levels[raster])
                } else {
                    0
                };
                let bx = raster % 4;
                let by = raster / 4;
                self.nnz_luma[(mb_y * 4 + by) * self.mb_width * 4 + mb_x * 4 + bx] = nz;
            }
            stored_cbp |= self.write_chroma_cabac(cabac, mb_x, mb_y, chroma, false);
        } else {
            for blk in 0..16 {
                self.nnz_luma[(mb_y * 4 + blk / 4) * self.mb_width * 4 + mb_x * 4 + blk % 4] = 0;
            }
            for by in 0..2 {
                for bx in 0..2 {
                    let idx = (mb_y * 2 + by) * self.mb_width * 2 + mb_x * 2 + bx;
                    self.nnz_cb[idx] = 0;
                    self.nnz_cr[idx] = 0;
                }
            }
        }
        stored_cbp
    }

    /// Writes the CABAC residual syntax of an inter macroblock coded with the
    /// 8x8 luma transform (`transform_size_8x8_flag = 1`), updating the
    /// neighbour caches like [`Self::write_inter_residual_cabac`].
    fn write_inter_residual_cabac_8x8(
        &mut self,
        cabac: &mut CabacSlice,
        mb_x: usize,
        mb_y: usize,
        coded: &Inter8Coded,
    ) -> u32 {
        let luma_cbp = coded.luma_cbp;
        let chroma = &coded.chroma;
        let cbp = luma_cbp | (chroma.cbp << 4);
        cabac.cbp_luma(mb_x, mb_y, luma_cbp, false);
        cabac.cbp_chroma(mb_x, mb_y, chroma.cbp, false);
        if self.transform_8x8_mode && luma_cbp != 0 {
            let ts = self.neighbor_transform_size(mb_x, mb_y);
            cabac.transform_size(ts, true);
        }

        let mut stored_cbp = cbp;
        if cbp != 0 {
            cabac.qp_delta(i32::from(self.qp));
            let order = coeff_scan_8x8(self.is_field(mb_x, mb_y));
            for i8x8 in 0..4usize {
                let mut nz = 0u8;
                if luma_cbp & (1 << i8x8) != 0 {
                    let mut scan = [0i32; 64];
                    for (k, slot) in scan.iter_mut().enumerate() {
                        *slot = coded.levels[i8x8][order[k] as usize];
                    }
                    nz = cabac.luma_8x8(&scan).min(16);
                }
                // The decoder broadcasts the 8x8 non-zero count to all four
                // constituent 4x4 blocks for neighbour context.
                for k in 0..4 {
                    let raster = SCAN_TO_RASTER[i8x8 * 4 + k];
                    let bx = raster % 4;
                    let by = raster / 4;
                    self.nnz_luma[(mb_y * 4 + by) * self.mb_width * 4 + mb_x * 4 + bx] = nz;
                }
            }
            stored_cbp |= self.write_chroma_cabac(cabac, mb_x, mb_y, chroma, false);
        } else {
            self.clear_nnz(mb_x, mb_y);
        }
        stored_cbp
    }

    /// Rate-distortion choice between the 4x4 and 8x8 luma transform of one
    /// CABAC-coded inter macroblock (`i8x8_rd`): each variant is coded into a
    /// trial, the cheaper `bits + ssd / lambda^2` wins, and the winner is kept
    /// (8x8) or re-coded after rolling the trial back (4x4). The prediction
    /// must already be in `recon`; the macroblock must allow the 8x8 transform
    /// (H.264 7.3.5.3.1, every partition 8x8 or larger).
    fn write_inter_residual_cabac_rd(
        &mut self,
        cabac: &mut CabacSlice,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
    ) -> u32 {
        if !(self.i8x8_rd && self.transform_8x8_mode) {
            let coded = self.code_inter_residual(source, recon, mb_x, mb_y);
            return self.write_inter_residual_cabac(
                cabac,
                mb_x,
                mb_y,
                &coded.levels,
                coded.luma_cbp,
                &coded.chroma,
                true,
            );
        }

        let checkpoint = cabac.checkpoint(mb_x, mb_y);
        let state = self.save_samples(recon, mb_x, mb_y);
        let start = cabac.bits_written();
        let coded4 = self.code_inter_residual(source, recon, mb_x, mb_y);
        self.write_inter_residual_cabac(
            cabac,
            mb_x,
            mb_y,
            &coded4.levels,
            coded4.luma_cbp,
            &coded4.chroma,
            true,
        );
        let bits4 = cabac.bits_written() - start;
        let ssd4 = self.mb_ssd(source, recon, mb_x, mb_y);
        cabac.rollback(checkpoint);
        self.restore_samples(recon, mb_x, mb_y, state);

        let checkpoint = cabac.checkpoint(mb_x, mb_y);
        let state = self.save_samples(recon, mb_x, mb_y);
        let start = cabac.bits_written();
        let coded8 = self.code_inter_residual_8x8(source, recon, mb_x, mb_y);
        let cbp8 = self.write_inter_residual_cabac_8x8(cabac, mb_x, mb_y, &coded8);
        let bits8 = cabac.bits_written() - start;
        let ssd8 = self.mb_ssd(source, recon, mb_x, mb_y);

        if bits8 as f64 + ssd8 as f64 / self.lambda2 < bits4 as f64 + ssd4 as f64 / self.lambda2 {
            // The 8x8 trial already wrote the chosen syntax and
            // reconstruction; keeping it avoids coding the macroblock twice.
            // The flag is only in the stream when the luma CBP is non-zero.
            self.transform_8x8[mb_y * self.mb_width + mb_x] = coded8.luma_cbp != 0;
            cbp8
        } else {
            cabac.rollback(checkpoint);
            self.restore_samples(recon, mb_x, mb_y, state);
            let coded = self.code_inter_residual(source, recon, mb_x, mb_y);
            self.write_inter_residual_cabac(
                cabac,
                mb_x,
                mb_y,
                &coded.levels,
                coded.luma_cbp,
                &coded.chroma,
                true,
            )
        }
    }

    /// Codes one P_16x8 (`split_16x8`) or P_8x16 macroblock with CABAC.
    #[allow(clippy::too_many_arguments)]
    fn write_p16_cabac(
        &mut self,
        cabac: &mut CabacSlice,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        refs: &[&PaddedPlanes],
        mb_x: usize,
        mb_y: usize,
        parts: &[SubPart; 2],
        split_16x8: bool,
    ) -> u64 {
        for part in parts {
            self.mc_partition_ref(
                recon,
                refs[part.ref_idx as usize],
                mb_x,
                mb_y,
                part.x4 as usize,
                part.y4 as usize,
                part.w4 as usize * 4,
                part.h4 as usize * 4,
                part.mv,
                part.ref_idx,
            );
        }

        cabac.p_inter_type(if split_16x8 {
            MB_TYPE_P_L0_16X8
        } else {
            MB_TYPE_P_L0_8X16
        });
        cabac.begin_inter_mb(mb_x, mb_y);
        if self.ref_count_l0 > 1 {
            for part in parts.iter() {
                cabac.partition_ref(
                    0,
                    part.x4 as usize,
                    part.y4 as usize,
                    part.w4 as usize,
                    part.h4 as usize,
                    part.ref_idx,
                );
            }
        }
        for (i, part) in parts.iter().enumerate() {
            let mvp = self.p_part_mvp(
                mb_x,
                mb_y,
                part.x4 as usize,
                part.y4 as usize,
                part.w4 as usize,
                split_16x8,
                i == 0,
                part.ref_idx as i8,
            );
            let mvd = [
                i32::from(part.mv[0]) - i32::from(mvp[0]),
                i32::from(part.mv[1]) - i32::from(mvp[1]),
            ];
            cabac.partition_mvd(
                0,
                part.x4 as usize,
                part.y4 as usize,
                part.w4 as usize,
                part.h4 as usize,
                mvd,
            );
            self.set_mv_block(
                mb_x,
                mb_y,
                part.x4 as usize,
                part.y4 as usize,
                part.w4 as usize,
                part.h4 as usize,
                part.mv,
                part.ref_idx as i8,
            );
        }
        cabac.end_inter_mb(mb_x, mb_y);

        let stored_cbp = self.write_inter_residual_cabac_rd(cabac, source, recon, mb_x, mb_y);
        cabac.update_mb(mb_x, mb_y, false, false, false, false, 0, stored_cbp);
        self.mb_ssd(source, recon, mb_x, mb_y)
    }

    /// One CABAC P_16x8 / P_8x16 trial, mirroring [`Self::try_p16`].
    // Same natural grouping as [`Self::encode_p_mb`]: pictures, position, MVs.
    #[allow(clippy::too_many_arguments)]
    fn try_p16_cabac(
        &mut self,
        cabac: &mut CabacSlice,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        refs: &[&PaddedPlanes],
        mb_x: usize,
        mb_y: usize,
        seed: [i16; 2],
        split_16x8: bool,
    ) -> (f64, u64, [SubPart; 2]) {
        let checkpoint = cabac.checkpoint(mb_x, mb_y);
        let start = cabac.bits_written();
        let state = self.save_samples(recon, mb_x, mb_y);
        let mv_state = self.save_mv(mb_x, mb_y);
        let parts = self.plan_p16(source, refs, mb_x, mb_y, seed, split_16x8);
        self.restore_mv(mb_x, mb_y, mv_state);
        let ssd = self.write_p16_cabac(cabac, source, recon, refs, mb_x, mb_y, &parts, split_16x8);
        let bits = cabac.bits_written() - start;
        self.restore_samples(recon, mb_x, mb_y, state);
        self.restore_mv(mb_x, mb_y, mv_state);
        cabac.rollback(checkpoint);
        (bits as f64 + ssd as f64 / self.lambda2, ssd, parts)
    }

    /// Codes one P_8x8 macroblock with CABAC: four 8x8 partitions with their
    /// own `sub_mb_type` and sub-partition MVDs, the shared residual and the
    /// 8x8 transform flag when the PPS signals it.
    #[allow(clippy::too_many_arguments)]
    fn write_p8x8_cabac(
        &mut self,
        cabac: &mut CabacSlice,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        refs: &[&PaddedPlanes],
        mb_x: usize,
        mb_y: usize,
        plans: &[PartitionPlan; 4],
    ) -> u64 {
        // Prediction for all sub-partitions.
        for (i, plan) in plans.iter().enumerate() {
            let part_x = (i % 2) * 2;
            let part_y = (i / 2) * 2;
            for part in plan.parts() {
                self.mc_partition_ref(
                    recon,
                    refs[part.ref_idx as usize],
                    mb_x,
                    mb_y,
                    part_x + part.x4 as usize,
                    part_y + part.y4 as usize,
                    part.w4 as usize * 4,
                    part.h4 as usize * 4,
                    part.mv,
                    part.ref_idx,
                );
            }
        }

        cabac.p_inter_8x8();
        for plan in plans {
            cabac.p_sub_mb_type(plan.sub_mb_type);
        }

        // MVDs in sub-partition coding order; the CABAC context cache sees
        // earlier partitions of this macroblock as neighbours.
        cabac.begin_inter_mb(mb_x, mb_y);
        if self.ref_count_l0 > 1 {
            for i in 0..plans.len() {
                cabac.partition_ref(0, (i % 2) * 2, (i / 2) * 2, 2, 2, plans[i].parts[0].ref_idx);
            }
        }
        for (i, plan) in plans.iter().enumerate() {
            let part_x = (i % 2) * 2;
            let part_y = (i / 2) * 2;
            for part in plan.parts() {
                let x4 = part_x + part.x4 as usize;
                let y4 = part_y + part.y4 as usize;
                let mvp =
                    self.p8x8_mvp_at(mb_x, mb_y, x4, y4, part.w4 as usize, part.ref_idx as i8);
                let mvd = [
                    i32::from(part.mv[0]) - i32::from(mvp[0]),
                    i32::from(part.mv[1]) - i32::from(mvp[1]),
                ];
                cabac.partition_mvd(0, x4, y4, part.w4 as usize, part.h4 as usize, mvd);
                self.set_mv_block(
                    mb_x,
                    mb_y,
                    x4,
                    y4,
                    part.w4 as usize,
                    part.h4 as usize,
                    part.mv,
                    part.ref_idx as i8,
                );
            }
        }
        cabac.end_inter_mb(mb_x, mb_y);

        let dct8x8_allowed = plans.iter().all(|plan| plan.sub_mb_type == 0);
        let stored_cbp = if dct8x8_allowed {
            self.write_inter_residual_cabac_rd(cabac, source, recon, mb_x, mb_y)
        } else {
            let coded = self.code_inter_residual(source, recon, mb_x, mb_y);
            self.write_inter_residual_cabac(
                cabac,
                mb_x,
                mb_y,
                &coded.levels,
                coded.luma_cbp,
                &coded.chroma,
                false,
            )
        };

        cabac.update_mb(mb_x, mb_y, false, false, false, false, 0, stored_cbp);
        self.mb_ssd(source, recon, mb_x, mb_y)
    }

    /// CABAC variant of [`Self::encode_p_mb`]: chooses between P_Skip,
    /// P_L0_16x16, P_8x8 and the intra modes by rate-distortion and writes the
    /// CABAC syntax. Returns the squared reconstruction error of the chosen
    /// mode.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_p_mb_cabac(
        &mut self,
        cabac: &mut CabacSlice,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        refs: &[&PaddedPlanes],
        mb_x: usize,
        mb_y: usize,
    ) -> u64 {
        self.is_intra[mb_y * self.mb_width + mb_x] = false;
        self.transform_8x8[mb_y * self.mb_width + mb_x] = false;
        if self.mbaff && mb_y.is_multiple_of(2) {
            self.begin_pair(mb_x, mb_y);
        }
        self.sync_mv_field(mb_x, mb_y);
        cabac.set_cur_field(self.is_field(mb_x, mb_y));
        // Intra refresh: a forced macroblock only competes among the intra
        // modes, so the refresh band is guaranteed to be intra.
        let forced = self.is_forced_intra(mb_x, mb_y);
        let n = self
            .mv_ctx
            .get_neighbors_slice(mb_x as u32, mb_y as u32, 0, 0, 4, None, 0);
        let skip_mv = mvpred::predict_mv_skip_full(
            n.mv_a, n.mv_b, n.mv_c, n.ref_a, n.ref_b, n.ref_c, n.a_avail, n.b_avail, n.c_avail,
        );
        let (p16_ref, best_mv) = self.choose_p16_ref(source, refs, mb_x, mb_y, &n);

        let (skip_pool, skip_parity) = self.skip_ref_parts(mb_x, mb_y);
        let skip_ssd =
            self.predicted_ssd(source, refs[skip_pool], mb_x, mb_y, skip_mv, skip_parity, 0);
        let mut best_cost = if self.skip_allowed && !forced {
            1.0 + skip_ssd as f64 / self.lambda2
        } else {
            f64::MAX
        };
        let mut best_ssd = skip_ssd;
        // 0 = skip, 1 = P_L0_16x16, 2 = I_16x16, 3 = P_8x8, 4 = I_4x4, 5 = I_8x8.
        let mut best_mode = 0u8;

        // P_L0_16x16 trial.
        if !forced {
            let checkpoint = cabac.checkpoint(mb_x, mb_y);
            let start = cabac.bits_written();
            let state = self.save_samples(recon, mb_x, mb_y);
            let inter_ssd =
                self.write_p16x16_cabac(cabac, source, recon, refs, mb_x, mb_y, best_mv, p16_ref);
            let inter_bits = cabac.bits_written() - start;
            self.restore_samples(recon, mb_x, mb_y, state);
            cabac.rollback(checkpoint);
            let inter_cost = inter_bits as f64 + inter_ssd as f64 / self.lambda2;
            if inter_cost < best_cost {
                best_cost = inter_cost;
                best_mode = 1;
                best_ssd = inter_ssd;
            }
        }

        // I_16x16 trial.
        let checkpoint = cabac.checkpoint(mb_x, mb_y);
        let start = cabac.bits_written();
        let state = self.save_samples(recon, mb_x, mb_y);
        let intra = self.code_i16x16(source, recon, mb_x, mb_y);
        self.write_i16x16_cabac(cabac, mb_x, mb_y, &intra, IntraCtx::P);
        let intra_bits = cabac.bits_written() - start;
        self.restore_samples(recon, mb_x, mb_y, state);
        cabac.rollback(checkpoint);
        let intra_cost = intra_bits as f64 + intra.ssd as f64 / self.lambda2;
        if intra_cost < best_cost {
            best_cost = intra_cost;
            best_mode = 2;
            best_ssd = intra.ssd;
        }

        // P_8x8 trial: four 8x8 partitions, optionally refined into
        // sub-partitions. Its reconstruction must also beat the incumbent to
        // win, so a marginal rate win cannot lower PSNR.
        let mut p8_plans = [PartitionPlan::EMPTY; 4];
        if !forced && self.p8x8 && !self.is_field(mb_x, mb_y) {
            let checkpoint = cabac.checkpoint(mb_x, mb_y);
            let start = cabac.bits_written();
            let state = self.save_samples(recon, mb_x, mb_y);
            let mv_state = self.save_mv(mb_x, mb_y);
            let plans = self.plan_p8x8(source, refs, mb_x, mb_y, best_mv, false);
            self.restore_mv(mb_x, mb_y, mv_state);
            let p8_ssd = self.write_p8x8_cabac(cabac, source, recon, refs, mb_x, mb_y, &plans);
            let p8_bits = cabac.bits_written() - start;
            self.restore_mv(mb_x, mb_y, mv_state);
            self.restore_samples(recon, mb_x, mb_y, state);
            cabac.rollback(checkpoint);
            let p8_cost = p8_bits as f64 + p8_ssd as f64 / self.lambda2;
            if p8_cost < best_cost && p8_ssd < best_ssd {
                best_mode = 3;
                best_ssd = p8_ssd;
                p8_plans = plans;
                if self.p8x8_sub {
                    let checkpoint = cabac.checkpoint(mb_x, mb_y);
                    let start = cabac.bits_written();
                    let state = self.save_samples(recon, mb_x, mb_y);
                    let mv_state = self.save_mv(mb_x, mb_y);
                    let plans = self.plan_p8x8(source, refs, mb_x, mb_y, best_mv, true);
                    self.restore_mv(mb_x, mb_y, mv_state);
                    let ssd = self.write_p8x8_cabac(cabac, source, recon, refs, mb_x, mb_y, &plans);
                    let bits = cabac.bits_written() - start;
                    self.restore_mv(mb_x, mb_y, mv_state);
                    self.restore_samples(recon, mb_x, mb_y, state);
                    cabac.rollback(checkpoint);
                    if bits as f64 + ssd as f64 / self.lambda2 < p8_cost && ssd < best_ssd {
                        p8_plans = plans;
                    }
                }
            }
        }

        // I_4x4 trial.
        if self.intra.i4x4 {
            let checkpoint = cabac.checkpoint(mb_x, mb_y);
            let start = cabac.bits_written();
            let state = self.save_samples(recon, mb_x, mb_y);
            let coded = self.code_i4x4(source, recon, mb_x, mb_y);
            self.write_i4x4_cabac(cabac, mb_x, mb_y, &coded, IntraCtx::P);
            let bits = cabac.bits_written() - start;
            self.restore_samples(recon, mb_x, mb_y, state);
            cabac.rollback(checkpoint);
            let cost = bits as f64 + coded.ssd as f64 / self.lambda2;
            if cost < best_cost {
                best_cost = cost;
                best_mode = 4;
            }
        }

        // I_8x8 trial (only legal when the PPS signals the 8x8 transform).
        // This is the last trial, so the running best is not updated for it.
        if self.intra.i8x8 && self.transform_8x8_mode {
            let checkpoint = cabac.checkpoint(mb_x, mb_y);
            let start = cabac.bits_written();
            let state = self.save_samples(recon, mb_x, mb_y);
            let coded = self.code_i8x8(source, recon, mb_x, mb_y);
            self.write_i8x8_cabac(cabac, mb_x, mb_y, &coded, IntraCtx::P);
            let bits = cabac.bits_written() - start;
            self.restore_samples(recon, mb_x, mb_y, state);
            cabac.rollback(checkpoint);
            let cost = bits as f64 + coded.ssd as f64 / self.lambda2;
            if cost < best_cost {
                best_mode = 5;
            }
        }

        // P_16x8 / P_8x16 trials.
        let mut p16_parts = [SubPart::EMPTY; 2];
        let mut p16_split = true;
        if !forced && self.p16x8 && !self.is_field(mb_x, mb_y) {
            for split in [true, false] {
                let (cost, _, parts) =
                    self.try_p16_cabac(cabac, source, recon, refs, mb_x, mb_y, best_mv, split);
                if cost < best_cost {
                    best_cost = cost;
                    best_mode = if split { 6 } else { 7 };
                    p16_parts = parts;
                    p16_split = split;
                    self.used_p16x8 = true;
                }
            }
        }

        // Test aid: OX_FORCE_MODE overrides the rate-distortion choice to
        // exercise specific mode mixes (p01/p02/p12/p13/p23/p45, or a plain
        // 0..5).
        if let Some(f) = forced_mode() {
            let alt = u8::from((mb_x + mb_y) % 2 == 1);
            best_mode = match f {
                "p01" => alt,
                "p02" => 2 * alt,
                "p12" => 1 + alt,
                "p13" => 1 + 2 * alt,
                "p23" => 2 + alt,
                "p45" => 4 + alt,
                other => other.parse().unwrap(),
            };
        }
        if best_mode == 3 && (forced_sub_type().is_some() || !self.p8x8) {
            // A forced sub-partition type (or a forced 8x8 partition with the
            // trial disabled) needs plans the trial did not produce.
            let mv_state = self.save_mv(mb_x, mb_y);
            let sub = self.p8x8_sub || forced_sub_type().is_some();
            p8_plans = self.plan_p8x8(source, refs, mb_x, mb_y, best_mv, sub);
            self.restore_mv(mb_x, mb_y, mv_state);
        }

        if best_mode == 0 {
            cabac.p_skip(mb_x, mb_y, true, self.current_pair_field);
            self.mc_mb_ref(recon, refs, mb_x, mb_y, skip_mv, 0);
            self.clear_nnz(mb_x, mb_y);
            self.set_mv(mb_x, mb_y, skip_mv, 0);
            self.mark_dc_modes(mb_x, mb_y);
            cabac.update_mb(mb_x, mb_y, true, false, false, false, 0, 0);
            self.mb_kind[mb_y * self.mb_width + mb_x] = MBK_16X16;
            if self.is_field(mb_x, mb_y) {
                self.field_inter_mbs += 1;
            }
            return skip_ssd;
        }
        cabac.p_skip(mb_x, mb_y, false, self.current_pair_field);
        self.mb_kind[mb_y * self.mb_width + mb_x] = match best_mode {
            1 => MBK_16X16,
            3 => MBK_8X8,
            6 => MBK_16X8,
            7 => MBK_8X16,
            _ => MBK_INTRA,
        };
        match best_mode {
            1 => {
                let ssd = self
                    .write_p16x16_cabac(cabac, source, recon, refs, mb_x, mb_y, best_mv, p16_ref);
                self.set_mv(mb_x, mb_y, best_mv, p16_ref as i8);
                self.mark_dc_modes(mb_x, mb_y);
                if self.is_field(mb_x, mb_y) {
                    self.field_inter_mbs += 1;
                }
                ssd
            }
            2 => {
                let intra = self.code_i16x16(source, recon, mb_x, mb_y);
                self.write_i16x16_cabac(cabac, mb_x, mb_y, &intra, IntraCtx::P);
                self.is_intra[mb_y * self.mb_width + mb_x] = true;
                self.set_mv_intra(mb_x, mb_y);
                self.mark_dc_modes(mb_x, mb_y);
                intra.ssd
            }
            3 => {
                let ssd = self.write_p8x8_cabac(cabac, source, recon, refs, mb_x, mb_y, &p8_plans);
                self.used_p8x8 = true;
                self.mark_dc_modes(mb_x, mb_y);
                ssd
            }
            4 => {
                let coded = self.code_i4x4(source, recon, mb_x, mb_y);
                self.write_i4x4_cabac(cabac, mb_x, mb_y, &coded, IntraCtx::P);
                self.is_intra[mb_y * self.mb_width + mb_x] = true;
                self.set_mv_intra(mb_x, mb_y);
                coded.ssd
            }
            6 | 7 => {
                let ssd = self.write_p16_cabac(
                    cabac, source, recon, refs, mb_x, mb_y, &p16_parts, p16_split,
                );
                self.mark_dc_modes(mb_x, mb_y);
                ssd
            }
            _ => {
                let coded = self.code_i8x8(source, recon, mb_x, mb_y);
                self.write_i8x8_cabac(cabac, mb_x, mb_y, &coded, IntraCtx::P);
                self.is_intra[mb_y * self.mb_width + mb_x] = true;
                self.set_mv_intra(mb_x, mb_y);
                coded.ssd
            }
        }
    }

    // ------------------------------------------------------------------
    // B macroblocks
    // ------------------------------------------------------------------

    /// Median predictor over the neighbours that carry reference `r`
    /// (FFmpeg h264_direct.c mvpred_median).
    fn median_matching(n: &mvpred::NeighborInfo, r: i8) -> [i16; 2] {
        fn mid_pred(a: i16, b: i16, c: i16) -> i16 {
            let (a, b, c) = (a as i32, b as i32, c as i32);
            (a + b + c - a.min(b).min(c) - a.max(b).max(c)) as i16
        }
        let match_count =
            i32::from(n.ref_a == r) + i32::from(n.ref_b == r) + i32::from(n.ref_c == r);
        if match_count > 1 {
            [
                mid_pred(n.mv_a[0], n.mv_b[0], n.mv_c[0]),
                mid_pred(n.mv_a[1], n.mv_b[1], n.mv_c[1]),
            ]
        } else if n.ref_a == r {
            n.mv_a
        } else if n.ref_b == r {
            n.mv_b
        } else {
            n.mv_c
        }
    }

    /// Raw list-`list` reference index of 8x8 partition `(x8, y8)` in the
    /// colocated picture, in the decoder's `ColView::ref_at` domain.
    fn col_ref(col: &ColocatedPic, mb_addr: usize, list: usize, x8: usize, y8: usize) -> i8 {
        if list == 0 {
            col.raw_l0
                .get(mb_addr * 4 + y8 * 2 + x8)
                .copied()
                .unwrap_or(-1)
        } else {
            // The colocated picture is always a P picture here: its list 1
            // is unused, exactly like the decoder's zeroed motion_val[1].
            -1
        }
    }

    /// 4x4-block motion vector of `list` at `(x4, y4)` in the colocated
    /// picture (decoder `ColView::mv_at` for frame pictures).
    fn col_mv(col: &ColocatedPic, mb_addr: usize, list: usize, x4: usize, y4: usize) -> [i16; 2] {
        if list == 0 {
            col.blocks_l0
                .get(mb_addr * 16 + y4 * 4 + x4)
                .map(|b| b.0)
                .unwrap_or([0, 0])
        } else {
            [0, 0]
        }
    }

    /// Whether direct prediction is usable for this macroblock: the
    /// field/frame coding of the current and the colocated macroblock must
    /// agree (the mismatched field views are not implemented), and temporal
    /// direct is frame-only.
    fn direct_allowed(&self, col: &ColocatedPic, mb_x: usize, mb_y: usize) -> bool {
        let field = self.is_field(mb_x, mb_y);
        let col_field = col
            .mb_field
            .get(mb_y * self.mb_width + mb_x)
            .copied()
            .unwrap_or(false);
        field == col_field && (!field || self.direct_spatial)
    }

    /// Spatial direct prediction of one B macroblock. Mirrors the
    /// progressive-frame subset of the decoder's `h264_direct.c` port:
    /// reference/MV from the neighbours, then colocated zero-motion checks.
    fn derive_direct(&self, col: &ColocatedPic, mb_x: usize, mb_y: usize) -> (DirectBlocks, u8) {
        let field = self.is_field(mb_x, mb_y);
        // A field macroblock's derived type is interlaced; the decoder tags it
        // so later direct pictures can see the coding.
        let tag = |kind: u8| kind | if field { MBK_INTERLACED } else { 0 };
        if !self.direct_spatial {
            if field {
                // Temporal direct is implemented for frame macroblocks only.
                return ([([0, 0], 0, [0, 0], 0); 16], tag(MBK_16X16));
            }
            return self.derive_direct_temporal(col, mb_x, mb_y);
        }
        fn fill_2x2(
            out: &mut [([i16; 2], i8, [i16; 2], i8); 16],
            i8_idx: usize,
            mv0: [i16; 2],
            r0: i8,
            mv1: [i16; 2],
            r1: i8,
        ) {
            let x8 = i8_idx & 1;
            let y8 = i8_idx >> 1;
            for dy in 0..2 {
                for dx in 0..2 {
                    out[(y8 * 2 + dy) * 4 + x8 * 2 + dx] = (mv0, r0, mv1, r1);
                }
            }
        }

        let mut out = [([0i16; 2], -1i8, [0i16; 2], -1i8); 16];
        let mut ref_idx = [-1i8; 2];
        let mut mv = [[0i16; 2]; 2];
        for list in 0..2u8 {
            let n =
                self.mv_ctx
                    .get_neighbors_list(mb_x as u32, mb_y as u32, 0, 0, 4, None, 0, list);
            let left_ref = if n.a_avail { n.ref_a } else { -2 };
            let top_ref = if n.b_avail { n.ref_b } else { -2 };
            let refc = if n.c_avail { n.ref_c } else { -2 };
            let r = (left_ref as u8).min(top_ref as u8).min(refc as u8) as i8;
            if r >= 0 {
                ref_idx[list as usize] = r;
                mv[list as usize] = Self::median_matching(&n, r);
            }
        }
        if ref_idx[0] < 0 && ref_idx[1] < 0 {
            ref_idx = [0, 0];
        }
        if mv[0] == [0, 0] && mv[1] == [0, 0] {
            for b in out.iter_mut() {
                *b = ([0, 0], ref_idx[0], [0, 0], ref_idx[1]);
            }
            return (out, tag(MBK_16X16));
        }

        let mb_addr = mb_y * self.mb_width + mb_x;
        // The colocated macroblock's own field/frame coding decides how its
        // motion data is addressed. Matching codings read it directly; the
        // mismatched field/frame views are not implemented here (the caller
        // only uses direct in matching macroblocks).
        let col_field = col.mb_field.get(mb_addr).copied().unwrap_or(false);
        let col_kind = col.kind.get(mb_addr).copied().unwrap_or(MBK_INTRA)
            | if col_field { MBK_INTERLACED } else { 0 };
        let col_intra = col_kind & MBK_INTRA != 0;
        // direct_8x8_inference_flag is set in this stream's SPS, so the
        // decoder keeps sub_8x8 true and the colocated 16x8/8x16 partition
        // falls through to the per-8x8 path.
        if col_kind & (MBK_16X16 | MBK_INTRA) != 0 {
            let mut a = mv[0];
            let mut b = mv[1];
            let near = |m: [i16; 2]| m[0].abs() <= 1 && m[1].abs() <= 1;
            if !col_intra
                && ((Self::col_ref(col, mb_addr, 0, 0, 0) == 0
                    && near(Self::col_mv(col, mb_addr, 0, 0, 0)))
                    || (Self::col_ref(col, mb_addr, 0, 0, 0) < 0
                        && Self::col_ref(col, mb_addr, 1, 0, 0) == 0
                        && near(Self::col_mv(col, mb_addr, 1, 0, 0))))
            {
                a = [0, 0];
                b = [0, 0];
                if ref_idx[0] > 0 {
                    a = mv[0];
                }
                if ref_idx[1] > 0 {
                    b = mv[1];
                }
            }
            for blk in out.iter_mut() {
                *blk = (a, ref_idx[0], b, ref_idx[1]);
            }
            return (out, tag(MBK_16X16));
        }

        // Per-8x8 derivation with the colocated zero-motion override.
        let mut n = 0;
        for i8_idx in 0..4 {
            let x8 = i8_idx & 1;
            let y8 = i8_idx >> 1;
            fill_2x2(&mut out, i8_idx, mv[0], ref_idx[0], mv[1], ref_idx[1]);
            let r0 = Self::col_ref(col, mb_addr, 0, x8, y8);
            if !col_intra && (r0 == 0 || (r0 < 0 && Self::col_ref(col, mb_addr, 1, x8, y8) == 0)) {
                let l1mv = if r0 == 0 { 0 } else { 1 };
                let m = Self::col_mv(col, mb_addr, l1mv, x8 * 3, y8 * 3);
                if m[0].abs() <= 1 && m[1].abs() <= 1 {
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let b = &mut out[(y8 * 2 + dy) * 4 + x8 * 2 + dx];
                            if ref_idx[0] == 0 {
                                b.0 = [0, 0];
                            }
                            if ref_idx[1] == 0 {
                                b.2 = [0, 0];
                            }
                        }
                    }
                    n += 4;
                }
            }
        }
        let kind = if n & 15 == 0 { MBK_16X16 } else { MBK_8X8 };
        (out, tag(kind))
    }

    /// Implicit bi-prediction weight for the two references (H.264
    /// 8.4.2.3.2, FFmpeg `implicit_weight_table`): 64ths for list 0, with
    /// list 1 taking the complement. 32 means unweighted.
    pub fn implicit_bi_weight(cur_poc: i32, poc0: i32, poc1: i32) -> u8 {
        if i64::from(poc0) + i64::from(poc1) == 2 * i64::from(cur_poc) {
            return 32;
        }
        let td = (poc1 - poc0).clamp(-128, 127);
        if td == 0 {
            return 32;
        }
        let tb = (cur_poc - poc0).clamp(-128, 127);
        let tx = (16384 + (td.abs() >> 1)) / td;
        let dist_scale_factor = (tb * tx + 32) >> 8;
        if (-64..=128).contains(&dist_scale_factor) {
            (64 - dist_scale_factor) as u8
        } else {
            32
        }
    }

    /// Sets the implicit weighted bi-prediction weight for this picture.
    pub fn set_bi_weight(&mut self, w0: u8) {
        self.bi_weight = (w0 != 32).then_some(w0);
    }

    /// Sets the explicit weighted-prediction table of a P picture.
    pub fn set_p_weights(&mut self, weights: PWeights) {
        self.p_weights = Some(weights);
    }

    /// Sets the explicit weighted-prediction tables of a B picture
    /// (list 0 then list 1, H.264 8.4.2.3.1).
    pub fn set_b_weights(&mut self, weights: [PWeights; 2]) {
        self.b_weights = Some(weights);
    }

    /// Explicit weight table of `list` for the current picture: the B tables
    /// when they are set, otherwise the P list-0 table.
    fn wp_table(&self, list: usize) -> Option<&PWeights> {
        match &self.b_weights {
            Some(tables) => Some(&tables[list]),
            None if list == 0 => self.p_weights.as_ref(),
            None => None,
        }
    }

    /// Sets the slice's direct prediction mode and the POCs temporal direct
    /// scales with.
    pub fn set_direct(&mut self, spatial: bool, pocs: [i32; 3]) {
        self.direct_spatial = spatial;
        self.direct_pocs = pocs;
    }

    /// Temporal direct prediction of one B macroblock
    /// (`direct_spatial_mv_pred_flag = 0`) for the progressive,
    /// one-reference-per-list case: scale the colocated picture's list-0 MV
    /// onto this B picture and split it between list 0 (past) and list 1
    /// (future), as the decoder's `pred_temp_direct_motion` does.
    fn derive_direct_temporal(
        &self,
        col: &ColocatedPic,
        mb_x: usize,
        mb_y: usize,
    ) -> (DirectBlocks, u8) {
        let mut out = [([0i16; 2], 0i8, [0i16; 2], 0i8); 16];
        let mb_addr = mb_y * self.mb_width + mb_x;
        let col_kind = col.kind.get(mb_addr).copied().unwrap_or(MBK_INTRA);
        let col_intra = col_kind & MBK_INTRA != 0;
        let scale = temporal_scale(
            self.direct_pocs[0],
            self.direct_pocs[1],
            self.direct_pocs[2],
        );
        if col_kind & MBK_16X16 != 0 || col_intra {
            let mv_col = if col_intra {
                [0i16; 2]
            } else {
                Self::col_mv(col, mb_addr, 0, 0, 0)
            };
            let mx = ((scale * i32::from(mv_col[0]) + 128) >> 8) as i16;
            let my = ((scale * i32::from(mv_col[1]) + 128) >> 8) as i16;
            for blk in out.iter_mut() {
                *blk = ([mx, my], 0, [mx - mv_col[0], my - mv_col[1]], 0);
            }
            return (out, MBK_16X16);
        }
        for i8_idx in 0..4 {
            let x8 = i8_idx & 1;
            let y8 = i8_idx >> 1;
            let mv_col = Self::col_mv(col, mb_addr, 0, x8 * 3, y8 * 3);
            let mx = ((scale * i32::from(mv_col[0]) + 128) >> 8) as i16;
            let my = ((scale * i32::from(mv_col[1]) + 128) >> 8) as i16;
            for dy in 0..2 {
                for dx in 0..2 {
                    out[(y8 * 2 + dy) * 4 + x8 * 2 + dx] =
                        ([mx, my], 0, [mx - mv_col[0], my - mv_col[1]], 0);
                }
            }
        }
        (out, MBK_8X8)
    }

    /// Reconstructs one B macroblock from direct-mode blocks: list-0
    /// prediction, then list-1 prediction averaged in where used.
    fn recon_direct(
        &mut self,
        recon: &mut PaddedPlanes,
        past: &PaddedPlanes,
        future: &PaddedPlanes,
        blocks: &DirectBlocks,
        mb_x: usize,
        mb_y: usize,
    ) {
        let field = self.is_field(mb_x, mb_y);
        for (i4, &(mv0, r0, mv1, r1)) in blocks.iter().enumerate() {
            let x4 = i4 % 4;
            let y4 = i4 / 4;
            if field {
                // Raw field references: the frame is half the index, the
                // parity is the low bit swapped by the pair row.
                if r0 >= 0 {
                    let parity = self.field_parity(r0 as u8, mb_y);
                    self.mc_partition_field(
                        recon,
                        past,
                        mb_x,
                        mb_y,
                        x4,
                        y4,
                        4,
                        4,
                        mv0,
                        parity,
                        WpRef::None,
                    );
                }
                if r1 >= 0 {
                    let parity = self.field_parity(r1 as u8, mb_y);
                    if r0 >= 0 {
                        self.mc_partition_field_avg(
                            recon, future, mb_x, mb_y, x4, y4, 4, 4, mv1, parity,
                        );
                    } else {
                        self.mc_partition_field(
                            recon,
                            future,
                            mb_x,
                            mb_y,
                            x4,
                            y4,
                            4,
                            4,
                            mv1,
                            parity,
                            WpRef::None,
                        );
                    }
                }
                continue;
            }
            if r0 >= 0 {
                // A bi-predicted block's list-0 half stays plain: the
                // weights are applied when list 1 is averaged in.
                let weight = if r1 >= 0 { WpRef::None } else { WpRef::B(0) };
                self.mc_partition(recon, past, mb_x, mb_y, x4, y4, 4, 4, mv0, weight);
            }
            if r1 >= 0 {
                if r0 >= 0 {
                    self.mc_partition_avg(recon, future, mb_x, mb_y, x4, y4, 4, 4, mv1);
                } else {
                    self.mc_partition(recon, future, mb_x, mb_y, x4, y4, 4, 4, mv1, WpRef::B(1));
                }
            }
        }
    }

    /// Stores a direct prediction in the motion context: a field macroblock
    /// keeps its raw field indices and the frame index motion compensation
    /// resolves them to.
    fn store_direct_blocks(&mut self, mb_x: usize, mb_y: usize, blocks: &DirectBlocks) {
        let field = self.is_field(mb_x, mb_y);
        for (i4, &(mv0, r0, mv1, r1)) in blocks.iter().enumerate() {
            let (f0, raw0) = if field && r0 >= 0 {
                (r0 >> 1, r0)
            } else {
                (r0, r0)
            };
            let (f1, raw1) = if field && r1 >= 0 {
                (r1 >> 1, r1)
            } else {
                (r1, r1)
            };
            self.mv_ctx
                .set_raw(mb_x as u32, mb_y as u32, i4, mv0, f0, raw0);
            self.mv_ctx
                .set_l1_raw(mb_x as u32, mb_y as u32, i4, mv1, f1, raw1);
        }
    }

    /// Stores the two reference-list contexts of one 4x4 block.
    fn set_mv_l1(&mut self, mb_x: usize, mb_y: usize, mv: [i16; 2], ref_idx: i8) {
        for blk in 0..16 {
            self.mv_ctx
                .set_l1(mb_x as u32, mb_y as u32, blk, mv, ref_idx);
        }
    }

    /// Stores one MV in reference list `list` for every 4x4 block of the
    /// `w4`x`h4` sub-partition at `(x4, y4)`.
    #[allow(clippy::too_many_arguments)]
    fn set_mv_block_list(
        &mut self,
        mb_x: usize,
        mb_y: usize,
        x4: usize,
        y4: usize,
        w4: usize,
        h4: usize,
        mv: [i16; 2],
        ref_idx: i8,
        list: usize,
    ) {
        let field = self.is_field(mb_x, mb_y);
        for by in y4..y4 + h4 {
            for bx in x4..x4 + w4 {
                let blk = bx + by * 4;
                // A field macroblock stores the raw field index it codes and
                // the frame index it resolves to (FFmpeg set_ref).
                let (frame, raw) = if field && ref_idx >= 0 {
                    (ref_idx >> 1, ref_idx)
                } else {
                    (ref_idx, ref_idx)
                };
                if list == 0 {
                    self.mv_ctx
                        .set_raw(mb_x as u32, mb_y as u32, blk, mv, frame, raw);
                } else {
                    self.mv_ctx
                        .set_l1_raw(mb_x as u32, mb_y as u32, blk, mv, frame, raw);
                }
            }
        }
    }

    /// Median (or directional, for 16x8 / 8x16) MV predictor of one B
    /// sub-partition of `list` (H.264 8.4.1.3), from the context built so far.
    #[allow(clippy::too_many_arguments)]
    fn b_part_mvp(
        &self,
        mb_x: usize,
        mb_y: usize,
        x4: usize,
        y4: usize,
        w4: usize,
        h4: usize,
        list: usize,
    ) -> [i16; 2] {
        let n = if list == 0 {
            self.mv_ctx.get_neighbors_slice(
                mb_x as u32,
                mb_y as u32,
                x4 as u32,
                y4 as u32,
                w4 as u32,
                None,
                0,
            )
        } else {
            self.mv_ctx.get_neighbors_list(
                mb_x as u32,
                mb_y as u32,
                x4 as u32,
                y4 as u32,
                w4 as u32,
                None,
                0,
                1,
            )
        };
        if w4 == 4 && h4 == 2 {
            mvpred::predict_mv_16x8(
                n.mv_a,
                n.mv_b,
                n.mv_c,
                n.ref_a,
                n.ref_b,
                n.ref_c,
                0,
                n.a_avail,
                n.b_avail,
                n.c_avail,
                y4 == 0,
            )
        } else if w4 == 2 && h4 == 4 {
            mvpred::predict_mv_8x16(
                n.mv_a,
                n.mv_b,
                n.mv_c,
                n.ref_a,
                n.ref_b,
                n.ref_c,
                0,
                n.a_avail,
                n.b_avail,
                n.c_avail,
                x4 == 0,
            )
        } else {
            mvpred::predict_mv(
                n.mv_a, n.mv_b, n.mv_c, n.ref_a, n.ref_b, n.ref_c, 0, n.a_avail, n.b_avail,
                n.c_avail,
            )
        }
    }

    /// Searches one B sub-partition of `list` and stores its MV in the
    /// context, returning `(mv, mvd)` against the predictor the decoder
    /// will derive at this point.
    #[allow(clippy::too_many_arguments)]
    fn b_part_search(
        &mut self,
        source: &PaddedPlanes,
        reference: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        x4: usize,
        y4: usize,
        w4: usize,
        h4: usize,
        list: usize,
        seed: [i16; 2],
    ) -> ([i16; 2], [i16; 2]) {
        let mvp = self.b_part_mvp(mb_x, mb_y, x4, y4, w4, h4, list);
        let mut predictors = [[0i16; 2]; 2];
        predictors[0] = mvp;
        let count = if seed == mvp {
            1
        } else {
            predictors[1] = seed;
            2
        };
        let mv = if self.is_field(mb_x, mb_y) {
            // One field of the pair against one field of the reference:
            // rows are two frame rows apart (H.264 6.4.3), so vertical
            // coordinates count field rows, exactly like mc_partition_field.
            let luma = self.luma_view(mb_x, mb_y);
            let parity = self.field_parity(0, mb_y);
            self.me.search_view(
                &source.luma,
                luma.stride,
                mb_x * 16 + x4 * 4,
                y4 * 4,
                &reference.luma[(parity as usize - 1) * self.luma_stride..],
                2 * self.luma_stride,
                (mb_x * 16 + x4 * 4) as i32,
                ((mb_y >> 1) * 16 + y4 * 4) as i32,
                w4 * 4,
                h4 * 4,
                &predictors[..count],
                self.pic_width,
                self.pic_height / 2,
            )
        } else {
            self.me.search_block(
                source,
                reference,
                mb_x * 16 + x4 * 4,
                mb_y * 16 + y4 * 4,
                w4 * 4,
                h4 * 4,
                &predictors[..count],
                self.luma_stride,
                self.pic_width,
                self.pic_height,
            )
        };
        self.set_mv_block_list(mb_x, mb_y, x4, y4, w4, h4, mv, 0, list);
        (mv, [mv[0] - mvp[0], mv[1] - mvp[1]])
    }

    /// 16x16 luma search for a B macroblock: one field of the pair against
    /// one field of the reference in field mode, the frame otherwise.
    fn b_search_mb(
        &mut self,
        source: &PaddedPlanes,
        reference: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        predictor: [i16; 2],
    ) -> [i16; 2] {
        if self.is_field(mb_x, mb_y) {
            let luma = self.luma_view(mb_x, mb_y);
            let parity = self.field_parity(0, mb_y);
            self.me.search_view(
                &source.luma,
                luma.stride,
                mb_x * 16,
                0,
                &reference.luma[(parity as usize - 1) * self.luma_stride..],
                2 * self.luma_stride,
                (mb_x * 16) as i32,
                ((mb_y >> 1) * 16) as i32,
                16,
                16,
                &[predictor],
                self.pic_width,
                self.pic_height / 2,
            )
        } else {
            self.me.search(
                source,
                reference,
                mb_x,
                mb_y,
                predictor,
                self.luma_stride,
                self.pic_width,
                self.pic_height,
            )
        }
    }

    /// Squared error of one B sub-partition's reconstruction against the
    /// source (luma and the co-located chroma), over the sub-partition only.
    fn b_part_ssd(
        &self,
        source: &PaddedPlanes,
        recon: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        part: &BPart,
    ) -> u64 {
        let luma = self.luma_view(mb_x, mb_y);
        let chroma_v = self.chroma_view(mb_x, mb_y);
        let x = mb_x * 16 + part.x4 as usize * 4;
        let y = part.y4 as usize * 4;
        let w = part.w4 as usize * 4;
        let h = part.h4 as usize * 4;
        let mut ssd = 0u64;
        for j in 0..h {
            for i in 0..w {
                let idx = luma.at(x + i, y + j);
                ssd += u64::from(source.luma[idx].abs_diff(recon.luma[idx])).pow(2);
            }
        }
        let cx = mb_x * 8 + part.x4 as usize * 2;
        let cy = part.y4 as usize * 2;
        for j in 0..h / 2 {
            for i in 0..w / 2 {
                let idx = chroma_v.at(cx + i, cy + j);
                ssd += u64::from(source.cb[idx].abs_diff(recon.cb[idx])).pow(2);
                ssd += u64::from(source.cr[idx].abs_diff(recon.cr[idx])).pow(2);
            }
        }
        ssd
    }

    /// Squared error of one B sub-partition's prediction (both lists,
    /// averaged when bi-predicted) without keeping the reconstruction
    /// changes.
    #[allow(clippy::too_many_arguments)]
    fn b_part_pred_ssd(
        &mut self,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        past: &PaddedPlanes,
        future: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        part: &BPart,
    ) -> u64 {
        let state = self.save_samples(recon, mb_x, mb_y);
        self.b_part_predict(recon, past, future, mb_x, mb_y, part);
        let ssd = self.b_part_ssd(source, recon, mb_x, mb_y, part);
        self.restore_samples(recon, mb_x, mb_y, state);
        ssd
    }

    /// Writes the prediction of one B sub-partition into `recon`: list 0,
    /// then list 1 averaged in (or alone) where used.
    fn b_part_predict(
        &mut self,
        recon: &mut PaddedPlanes,
        past: &PaddedPlanes,
        future: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        part: &BPart,
    ) {
        let (x4, y4, w4, h4) = (
            part.x4 as usize,
            part.y4 as usize,
            part.w4 as usize,
            part.h4 as usize,
        );
        if self.is_field(mb_x, mb_y) {
            // Field list: the raw index picks one field of the frame
            // reference, and the prediction addresses that field.
            if part.use_l0 {
                let parity = self.field_parity(part.ref0, mb_y);
                self.mc_partition_field(
                    recon,
                    past,
                    mb_x,
                    mb_y,
                    x4,
                    y4,
                    w4 * 4,
                    h4 * 4,
                    part.mv0,
                    parity,
                    WpRef::None,
                );
            }
            if part.use_l1 {
                let parity = self.field_parity(part.ref1, mb_y);
                if part.use_l0 {
                    self.mc_partition_field_avg(
                        recon,
                        future,
                        mb_x,
                        mb_y,
                        x4,
                        y4,
                        w4 * 4,
                        h4 * 4,
                        part.mv1,
                        parity,
                    );
                } else {
                    self.mc_partition_field(
                        recon,
                        future,
                        mb_x,
                        mb_y,
                        x4,
                        y4,
                        w4 * 4,
                        h4 * 4,
                        part.mv1,
                        parity,
                        WpRef::None,
                    );
                }
            }
            return;
        }
        if part.use_l0 {
            let weight = if part.use_l1 {
                WpRef::None
            } else {
                WpRef::B(0)
            };
            self.mc_partition(
                recon,
                past,
                mb_x,
                mb_y,
                x4,
                y4,
                w4 * 4,
                h4 * 4,
                part.mv0,
                weight,
            );
        }
        if part.use_l1 {
            if part.use_l0 {
                self.mc_partition_avg(recon, future, mb_x, mb_y, x4, y4, w4 * 4, h4 * 4, part.mv1);
            } else {
                self.mc_partition(
                    recon,
                    future,
                    mb_x,
                    mb_y,
                    x4,
                    y4,
                    w4 * 4,
                    h4 * 4,
                    part.mv1,
                    WpRef::B(1),
                );
            }
        }
    }

    /// Plans the two partitions of a B_16x8 (`split_16x8`) or B_8x16
    /// macroblock for the given per-partition list use: each list is
    /// searched in the decoder's derivation order (part 0 list 0, part 0
    /// list 1, part 1 list 0, part 1 list 1), so every MVD is against the
    /// predictor the decoder will compute.
    #[allow(clippy::too_many_arguments)]
    fn plan_b16(
        &mut self,
        source: &PaddedPlanes,
        past: &PaddedPlanes,
        future: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        seed0: [i16; 2],
        seed1: [i16; 2],
        split_16x8: bool,
        lists: [(bool, bool); 2],
    ) -> [BPart; 2] {
        let mut parts = [BPart::EMPTY; 2];
        for (i, part) in parts.iter_mut().enumerate() {
            let (x4, y4, w4, h4) = if split_16x8 {
                (0, i * 2, 4, 2)
            } else {
                (i * 2, 0, 2, 4)
            };
            let (use_l0, use_l1) = lists[i];
            *part = BPart {
                x4: x4 as u8,
                y4: y4 as u8,
                w4: w4 as u8,
                h4: h4 as u8,
                use_l0,
                use_l1,
                ..BPart::EMPTY
            };
            if use_l0 {
                let (mv, mvd) =
                    self.b_part_search(source, past, mb_x, mb_y, x4, y4, w4, h4, 0, seed0);
                part.mv0 = mv;
                part.mvd0 = mvd;
            } else {
                self.set_mv_block_list(mb_x, mb_y, x4, y4, w4, h4, [0, 0], -1, 0);
            }
            if use_l1 {
                let (mv, mvd) =
                    self.b_part_search(source, future, mb_x, mb_y, x4, y4, w4, h4, 1, seed1);
                part.mv1 = mv;
                part.mvd1 = mvd;
            } else {
                self.set_mv_block_list(mb_x, mb_y, x4, y4, w4, h4, [0, 0], -1, 1);
            }
        }
        parts
    }

    /// Chooses the sub-partition layout and MVs of every 8x8 partition of a
    /// B_8x8 macroblock, the same way [`Self::plan_p8x8`] does for P: each
    /// 8x8 partition compares its `sub_mb_type` candidates by
    /// `ssd + lambda^2 * bits`, with the MVD bits against the predictors the
    /// decoder derives. `sub` allows 8x4 / 4x8 / 4x4 sub-partitions.
    /// `B_Direct_8x8` (sub_mb_type 0) takes its MVs and references from
    /// `blocks`, the macroblock's direct prediction.
    #[allow(clippy::too_many_arguments)]
    fn plan_b8x8(
        &mut self,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        past: &PaddedPlanes,
        future: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        seed0: [i16; 2],
        seed1: [i16; 2],
        sub: bool,
        blocks: &DirectBlocks,
    ) -> [BPlan8; 4] {
        let mut plans = [BPlan8::EMPTY; 4];
        for i in 0..4 {
            let part_x = (i % 2) * 2;
            let part_y = (i / 2) * 2;
            let mut best = BPlan8::EMPTY;
            let mut best_cost = f64::MAX;
            let candidates = if sub {
                match forced_sub_type() {
                    Some(t) => t..=t,
                    None => 0..=12usize,
                }
            } else {
                0..=3usize
            };
            for sub_type in candidates {
                if sub_type == 0 && (!self.b8dir || !self.direct8_ok) {
                    continue;
                }
                let sub_type = sub_type as u8;
                let state = self.save_mv(mb_x, mb_y);
                let mut parts = [BPart::EMPTY; 4];
                let mut ssd = 0u64;
                let mut bits = ue_len(u32::from(sub_type));
                let count = if sub_type == 0 {
                    // B_Direct_8x8: the 8x8 partition's MVs and references are
                    // the direct prediction, and no MVD is coded.
                    let idx = (i / 2) * 8 + (i % 2) * 2;
                    let (mv0, r0, mv1, r1) = blocks[idx];
                    let part = BPart {
                        x4: part_x as u8,
                        y4: part_y as u8,
                        w4: 2,
                        h4: 2,
                        mv0,
                        mv1,
                        use_l0: r0 >= 0,
                        use_l1: r1 >= 0,
                        is_direct: true,
                        ..BPart::EMPTY
                    };
                    ssd += self.b_part_pred_ssd(source, recon, past, future, mb_x, mb_y, &part);
                    parts[0] = part;
                    1
                } else {
                    let layout = B_SUB_MB_PARTITIONS[sub_type as usize];
                    let (use_l0, use_l1) = B_SUB_LISTS[sub_type as usize];
                    for (k, &(dx, dy, w4, h4)) in layout.iter().enumerate() {
                        let x4 = part_x + dx as usize;
                        let y4 = part_y + dy as usize;
                        let mut part = BPart {
                            x4: x4 as u8,
                            y4: y4 as u8,
                            w4,
                            h4,
                            use_l0,
                            use_l1,
                            ..BPart::EMPTY
                        };
                        if use_l0 {
                            let (mv, mvd) = self.b_part_search(
                                source,
                                past,
                                mb_x,
                                mb_y,
                                x4,
                                y4,
                                w4 as usize,
                                h4 as usize,
                                0,
                                seed0,
                            );
                            part.mv0 = mv;
                            part.mvd0 = mvd;
                            bits += se_len(i32::from(mvd[0])) + se_len(i32::from(mvd[1]));
                        } else {
                            self.set_mv_block_list(
                                mb_x,
                                mb_y,
                                x4,
                                y4,
                                w4 as usize,
                                h4 as usize,
                                [0, 0],
                                -1,
                                0,
                            );
                        }
                        if use_l1 {
                            let (mv, mvd) = self.b_part_search(
                                source,
                                future,
                                mb_x,
                                mb_y,
                                x4,
                                y4,
                                w4 as usize,
                                h4 as usize,
                                1,
                                seed1,
                            );
                            part.mv1 = mv;
                            part.mvd1 = mvd;
                            bits += se_len(i32::from(mvd[0])) + se_len(i32::from(mvd[1]));
                        } else {
                            self.set_mv_block_list(
                                mb_x,
                                mb_y,
                                x4,
                                y4,
                                w4 as usize,
                                h4 as usize,
                                [0, 0],
                                -1,
                                1,
                            );
                        }
                        ssd += self.b_part_pred_ssd(source, recon, past, future, mb_x, mb_y, &part);
                        parts[k] = part;
                    }
                    layout.len()
                };
                self.restore_mv(mb_x, mb_y, state);
                let cost = ssd as f64 + self.lambda2 * f64::from(bits);
                if cost < best_cost {
                    best_cost = cost;
                    best = BPlan8 {
                        sub_mb_type: sub_type,
                        parts,
                        count,
                    };
                }
            }
            // Commit the winner so the next partition predicts from it.
            for part in best.parts() {
                self.commit_b_part(mb_x, mb_y, part);
            }
            plans[i] = best;
        }
        plans
    }

    /// Codes one B_16x8 / B_8x16 macroblock with CAVLC: prediction, `mb_type`,
    /// the MVDs in syntax order and the shared residual.
    #[allow(clippy::too_many_arguments)]
    fn write_b16_cavlc(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        past: &PaddedPlanes,
        future: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        mb_type: u32,
        parts: &[BPart; 2],
    ) -> u64 {
        for part in parts {
            self.b_part_predict(recon, past, future, mb_x, mb_y, part);
        }
        bw.put_ue(mb_type);
        // ref_idx precedes every MVD; a field-coded macroblock has a doubled
        // list, so it codes one index per partition and list.
        let ref_count = self.active_ref_count(mb_x, mb_y);
        for part in parts.iter().filter(|p| p.use_l0) {
            write_ref_idx(bw, part.ref0, ref_count);
        }
        for part in parts.iter().filter(|p| p.use_l1) {
            write_ref_idx(bw, part.ref1, ref_count);
        }
        for part in parts.iter().filter(|p| p.use_l0) {
            bw.put_se(i32::from(part.mvd0[0]));
            bw.put_se(i32::from(part.mvd0[1]));
        }
        for part in parts.iter().filter(|p| p.use_l1) {
            bw.put_se(i32::from(part.mvd1[0]));
            bw.put_se(i32::from(part.mvd1[1]));
        }
        for part in parts {
            self.commit_b_part(mb_x, mb_y, part);
        }
        self.write_inter_residual(bw, source, recon, mb_x, mb_y, true)
    }

    /// Stores a B sub-partition's MVs in the motion context (unused lists as
    /// the decoder leaves them: zero MV, reference -1).
    fn commit_b_part(&mut self, mb_x: usize, mb_y: usize, part: &BPart) {
        let (x4, y4, w4, h4) = (
            part.x4 as usize,
            part.y4 as usize,
            part.w4 as usize,
            part.h4 as usize,
        );
        if part.use_l0 {
            self.set_mv_block_list(mb_x, mb_y, x4, y4, w4, h4, part.mv0, part.ref0 as i8, 0);
        } else {
            self.set_mv_block_list(mb_x, mb_y, x4, y4, w4, h4, [0, 0], -1, 0);
        }
        if part.use_l1 {
            self.set_mv_block_list(mb_x, mb_y, x4, y4, w4, h4, part.mv1, part.ref1 as i8, 1);
        } else {
            self.set_mv_block_list(mb_x, mb_y, x4, y4, w4, h4, [0, 0], -1, 1);
        }
    }

    /// Codes one B_8x8 macroblock with CAVLC: `mb_type` 22, the four
    /// `sub_mb_type`s, the MVDs in syntax order and the shared residual.
    #[allow(clippy::too_many_arguments)]
    fn write_b8x8_cavlc(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        past: &PaddedPlanes,
        future: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        plans: &[BPlan8; 4],
    ) -> u64 {
        for plan in plans {
            for part in plan.parts() {
                self.b_part_predict(recon, past, future, mb_x, mb_y, part);
            }
        }
        bw.put_ue(22); // B_8x8
        for plan in plans {
            bw.put_ue(u32::from(plan.sub_mb_type));
        }
        for plan in plans {
            for part in plan.parts().iter().filter(|p| p.use_l0 && !p.is_direct) {
                bw.put_se(i32::from(part.mvd0[0]));
                bw.put_se(i32::from(part.mvd0[1]));
            }
        }
        for plan in plans {
            for part in plan.parts().iter().filter(|p| p.use_l1 && !p.is_direct) {
                bw.put_se(i32::from(part.mvd1[0]));
                bw.put_se(i32::from(part.mvd1[1]));
            }
        }
        for plan in plans {
            for part in plan.parts() {
                self.commit_b_part(mb_x, mb_y, part);
            }
        }
        // Sub-8x8 partitions disallow the 8x8 transform (H.264 7.4.5).
        let dct8x8_allowed = plans.iter().all(|plan| plan.sub_mb_type <= 3);
        self.write_inter_residual(bw, source, recon, mb_x, mb_y, dct8x8_allowed)
    }

    /// CAVLC `B_Direct_16x16`: syntax and residual after direct prediction.
    #[allow(clippy::too_many_arguments)]
    fn write_b_direct_cavlc(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        past: &PaddedPlanes,
        future: &PaddedPlanes,
        blocks: &DirectBlocks,
        mb_x: usize,
        mb_y: usize,
    ) -> u64 {
        self.recon_direct(recon, past, future, blocks, mb_x, mb_y);
        bw.put_ue(MB_TYPE_B_DIRECT_16X16);
        self.store_direct_blocks(mb_x, mb_y, blocks);
        self.write_inter_residual(bw, source, recon, mb_x, mb_y, true)
    }

    /// CAVLC `B_L0_16x16`: list-0 prediction from the past reference.
    #[allow(clippy::too_many_arguments)]
    fn write_b_l0_cavlc(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        past: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        mv: [i16; 2],
    ) -> u64 {
        if self.is_field(mb_x, mb_y) {
            let parity = self.field_parity(0, mb_y);
            self.mc_partition_field(
                recon,
                past,
                mb_x,
                mb_y,
                0,
                0,
                16,
                16,
                mv,
                parity,
                WpRef::None,
            );
        } else {
            self.mc_mb(recon, past, mb_x, mb_y, mv, Some(0));
        }
        bw.put_ue(MB_TYPE_B_L0_16X16);
        write_ref_idx(bw, 0, self.active_ref_count(mb_x, mb_y));
        let n = self
            .mv_ctx
            .get_neighbors_slice(mb_x as u32, mb_y as u32, 0, 0, 4, None, 0);
        let mvp = mvpred::predict_mv(
            n.mv_a, n.mv_b, n.mv_c, n.ref_a, n.ref_b, n.ref_c, 0, n.a_avail, n.b_avail, n.c_avail,
        );
        bw.put_se(i32::from(mv[0]) - i32::from(mvp[0]));
        bw.put_se(i32::from(mv[1]) - i32::from(mvp[1]));
        self.set_mv(mb_x, mb_y, mv, 0);
        self.set_mv_l1(mb_x, mb_y, [0, 0], -1);
        self.write_inter_residual(bw, source, recon, mb_x, mb_y, true)
    }

    /// CAVLC `B_L1_16x16`: list-1 prediction from the future reference.
    #[allow(clippy::too_many_arguments)]
    fn write_b_l1_cavlc(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        future: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        mv: [i16; 2],
    ) -> u64 {
        if self.is_field(mb_x, mb_y) {
            let parity = self.field_parity(0, mb_y);
            self.mc_partition_field(
                recon,
                future,
                mb_x,
                mb_y,
                0,
                0,
                16,
                16,
                mv,
                parity,
                WpRef::None,
            );
        } else {
            self.mc_mb(recon, future, mb_x, mb_y, mv, Some(1));
        }
        bw.put_ue(MB_TYPE_B_L1_16X16);
        write_ref_idx(bw, 0, self.active_ref_count(mb_x, mb_y));
        // List 0 is unused: the decoder stores it as zero MV, reference -1.
        self.set_mv(mb_x, mb_y, [0, 0], 0);
        for blk in 0..16 {
            self.mv_ctx.set(mb_x as u32, mb_y as u32, blk, [0, 0], -1);
        }
        let n = self
            .mv_ctx
            .get_neighbors_list(mb_x as u32, mb_y as u32, 0, 0, 4, None, 0, 1);
        let mvp = mvpred::predict_mv(
            n.mv_a, n.mv_b, n.mv_c, n.ref_a, n.ref_b, n.ref_c, 0, n.a_avail, n.b_avail, n.c_avail,
        );
        bw.put_se(i32::from(mv[0]) - i32::from(mvp[0]));
        bw.put_se(i32::from(mv[1]) - i32::from(mvp[1]));
        self.set_mv_l1(mb_x, mb_y, mv, 0);
        self.write_inter_residual(bw, source, recon, mb_x, mb_y, true)
    }

    /// CAVLC `B_Bi_16x16`: average of one list-0 and one list-1 prediction.
    #[allow(clippy::too_many_arguments)]
    fn write_b_bi_cavlc(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        past: &PaddedPlanes,
        future: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        mv0: [i16; 2],
        mv1: [i16; 2],
    ) -> u64 {
        if self.is_field(mb_x, mb_y) {
            let parity = self.field_parity(0, mb_y);
            self.mc_partition_field(
                recon,
                past,
                mb_x,
                mb_y,
                0,
                0,
                16,
                16,
                mv0,
                parity,
                WpRef::None,
            );
            self.mc_partition_field_avg(recon, future, mb_x, mb_y, 0, 0, 16, 16, mv1, parity);
        } else {
            self.mc_mb(recon, past, mb_x, mb_y, mv0, None);
            self.mc_mb_avg(recon, future, mb_x, mb_y, mv1);
        }
        bw.put_ue(MB_TYPE_B_BI_16X16);
        let ref_count = self.active_ref_count(mb_x, mb_y);
        write_ref_idx(bw, 0, ref_count);
        write_ref_idx(bw, 0, ref_count);
        let n = self
            .mv_ctx
            .get_neighbors_slice(mb_x as u32, mb_y as u32, 0, 0, 4, None, 0);
        let mvp = mvpred::predict_mv(
            n.mv_a, n.mv_b, n.mv_c, n.ref_a, n.ref_b, n.ref_c, 0, n.a_avail, n.b_avail, n.c_avail,
        );
        bw.put_se(i32::from(mv0[0]) - i32::from(mvp[0]));
        bw.put_se(i32::from(mv0[1]) - i32::from(mvp[1]));
        self.set_mv(mb_x, mb_y, mv0, 0);
        // List-1 MVD is predicted after the list-0 context was stored, like
        // the decoder does.
        let n1 = self
            .mv_ctx
            .get_neighbors_list(mb_x as u32, mb_y as u32, 0, 0, 4, None, 0, 1);
        let mvp1 = mvpred::predict_mv(
            n1.mv_a, n1.mv_b, n1.mv_c, n1.ref_a, n1.ref_b, n1.ref_c, 0, n1.a_avail, n1.b_avail,
            n1.c_avail,
        );
        bw.put_se(i32::from(mv1[0]) - i32::from(mvp1[0]));
        bw.put_se(i32::from(mv1[1]) - i32::from(mvp1[1]));
        self.set_mv_l1(mb_x, mb_y, mv1, 0);
        self.write_inter_residual(bw, source, recon, mb_x, mb_y, true)
    }

    /// One B_16x8 / B_8x16 trial: plans both partitions for `lists`, writes
    /// the macroblock to measure its bit cost and reconstruction error, then
    /// rolls the state back. Returns `(cost, ssd, parts, mb_type)`.
    #[allow(clippy::too_many_arguments)]
    fn try_b16_cavlc(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        past: &PaddedPlanes,
        future: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        seed0: [i16; 2],
        seed1: [i16; 2],
        split_16x8: bool,
        lists: [(bool, bool); 2],
    ) -> (f64, u64, [BPart; 2], u32) {
        let state = self.save_state(bw, recon, mb_x, mb_y);
        let start = bw.bits_written();
        let parts = self.plan_b16(
            source, past, future, mb_x, mb_y, seed0, seed1, split_16x8, lists,
        );
        let mb_type = b16_mb_type(split_16x8, lists);
        let ssd =
            self.write_b16_cavlc(bw, source, recon, past, future, mb_x, mb_y, mb_type, &parts);
        let bits = bw.bits_written() - start;
        self.restore_state(bw, recon, mb_x, mb_y, state);
        (bits as f64 + ssd as f64 / self.lambda2, ssd, parts, mb_type)
    }

    /// One B_8x8 trial: plans the four 8x8 partitions (optionally with
    /// sub-partitions), writes the macroblock to measure its bit cost and
    /// reconstruction error, then rolls the state back.
    #[allow(clippy::too_many_arguments)]
    fn try_b8x8_cavlc(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        past: &PaddedPlanes,
        future: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        seed0: [i16; 2],
        seed1: [i16; 2],
        sub: bool,
        blocks: &DirectBlocks,
    ) -> (f64, u64, [BPlan8; 4]) {
        let state = self.save_state(bw, recon, mb_x, mb_y);
        let start = bw.bits_written();
        let plans = self.plan_b8x8(
            source, recon, past, future, mb_x, mb_y, seed0, seed1, sub, blocks,
        );
        let ssd = self.write_b8x8_cavlc(bw, source, recon, past, future, mb_x, mb_y, &plans);
        let bits = bw.bits_written() - start;
        self.restore_state(bw, recon, mb_x, mb_y, state);
        (bits as f64 + ssd as f64 / self.lambda2, ssd, plans)
    }

    /// Encodes one macroblock of a B slice with CAVLC, choosing between
    /// B_Skip, B_Direct_16x16, B_L0/L1/Bi 16x16, B_16x8, B_8x16, B_8x8
    /// (with sub-partitions) and intra by rate-distortion.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_b_mb(
        &mut self,
        bw: &mut BitWriter,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        past: &PaddedPlanes,
        future: &PaddedPlanes,
        col: &ColocatedPic,
        mb_x: usize,
        mb_y: usize,
        pcm: PcmMode,
        skip_run: u32,
    ) -> u32 {
        let mb_idx = mb_y * self.mb_width + mb_x;
        self.is_intra[mb_idx] = false;
        self.transform_8x8[mb_idx] = false;
        if self.mbaff && mb_y.is_multiple_of(2) {
            self.begin_pair(mb_x, mb_y);
        }
        self.sync_mv_field(mb_x, mb_y);
        if pcm == PcmMode::Force {
            bw.put_ue(skip_run);
            self.put_pair_field_flag(bw, mb_x, mb_y);
            self.write_pcm(bw, source, recon, mb_x, mb_y, B_SLICE_INTRA_OFFSET);
            self.set_mv_intra(mb_x, mb_y);
            self.is_intra[mb_idx] = true;
            self.mb_kind[mb_idx] = MBK_INTRA;
            return 0;
        }

        // Direct prediction needs matching field/frame coding between this
        // macroblock and the colocated one; otherwise every direct candidate
        // is disabled and only explicit modes are tried.
        let direct_ok = self.direct_allowed(col, mb_x, mb_y);
        self.direct8_ok = direct_ok;
        let (blocks, direct_kind) = self.derive_direct(col, mb_x, mb_y);

        // B_Skip: direct prediction without residual.
        let mut best_cost;
        let mut best_mode;
        {
            let state = self.save_samples(recon, mb_x, mb_y);
            let mv_state = self.save_mv(mb_x, mb_y);
            self.recon_direct(recon, past, future, &blocks, mb_x, mb_y);
            let ssd = self.mb_ssd(source, recon, mb_x, mb_y);
            self.restore_samples(recon, mb_x, mb_y, state);
            self.restore_mv(mb_x, mb_y, mv_state);
            // A fully skipped pair writes no field flag, so a skip is only
            // legal when the pair's decision equals the carried flag.
            best_cost = if self.skip_allowed && direct_ok {
                1.0 + ssd as f64 / self.lambda2
            } else {
                f64::MAX
            };
            best_mode = 0u8;
        }

        // B_Direct_16x16 trial.
        {
            let state = self.save_state(bw, recon, mb_x, mb_y);
            let start = bw.bits_written();
            let ssd =
                self.write_b_direct_cavlc(bw, source, recon, past, future, &blocks, mb_x, mb_y);
            let bits = bw.bits_written() - start;
            self.restore_state(bw, recon, mb_x, mb_y, state);
            let cost = bits as f64 + ssd as f64 / self.lambda2;
            if direct_ok && cost < best_cost {
                best_cost = cost;
                best_mode = 1;
            }
        }

        // B_L0_16x16 trial.
        let n = self
            .mv_ctx
            .get_neighbors_slice(mb_x as u32, mb_y as u32, 0, 0, 4, None, 0);
        let mvp = mvpred::predict_mv(
            n.mv_a, n.mv_b, n.mv_c, n.ref_a, n.ref_b, n.ref_c, 0, n.a_avail, n.b_avail, n.c_avail,
        );
        let l0_mv = self.b_search_mb(source, past, mb_x, mb_y, mvp);
        {
            let state = self.save_state(bw, recon, mb_x, mb_y);
            let start = bw.bits_written();
            let ssd = self.write_b_l0_cavlc(bw, source, recon, past, mb_x, mb_y, l0_mv);
            let bits = bw.bits_written() - start;
            self.restore_state(bw, recon, mb_x, mb_y, state);
            let cost = bits as f64 + ssd as f64 / self.lambda2;
            if cost < best_cost {
                best_cost = cost;
                best_mode = 2;
            }
        }

        // B_Bi_16x16 trial: average of the two references.
        let n1 = self
            .mv_ctx
            .get_neighbors_list(mb_x as u32, mb_y as u32, 0, 0, 4, None, 0, 1);
        let mvp1 = mvpred::predict_mv(
            n1.mv_a, n1.mv_b, n1.mv_c, n1.ref_a, n1.ref_b, n1.ref_c, 0, n1.a_avail, n1.b_avail,
            n1.c_avail,
        );
        let l1_mv = self.b_search_mb(source, future, mb_x, mb_y, mvp1);
        {
            let state = self.save_state(bw, recon, mb_x, mb_y);
            let start = bw.bits_written();
            let ssd =
                self.write_b_bi_cavlc(bw, source, recon, past, future, mb_x, mb_y, l0_mv, l1_mv);
            let bits = bw.bits_written() - start;
            self.restore_state(bw, recon, mb_x, mb_y, state);
            let cost = bits as f64 + ssd as f64 / self.lambda2;
            if cost < best_cost {
                best_cost = cost;
                best_mode = 7;
            }
        }

        // B_L1_16x16 trial.
        if self.b_l1 {
            let state = self.save_state(bw, recon, mb_x, mb_y);
            let start = bw.bits_written();
            let ssd = self.write_b_l1_cavlc(bw, source, recon, future, mb_x, mb_y, l1_mv);
            let bits = bw.bits_written() - start;
            self.restore_state(bw, recon, mb_x, mb_y, state);
            let cost = bits as f64 + ssd as f64 / self.lambda2;
            if cost < best_cost {
                best_cost = cost;
                best_mode = 8;
            }
        }

        // B_16x8 / B_8x16 trials: two partitions, each using L0, L1 or Bi.
        let mut best_parts16 = [BPart::EMPTY; 2];
        let mut best_mb_type16 = 0u32;
        if self.b16x8 && !self.is_field(mb_x, mb_y) {
            for split in [true, false] {
                for lists in B16_LISTS {
                    if !self.b16mix && lists[0] != lists[1] {
                        continue;
                    }
                    let (cost, _, parts, mb_type) = self.try_b16_cavlc(
                        bw, source, recon, past, future, mb_x, mb_y, l0_mv, l1_mv, split, lists,
                    );
                    if cost < best_cost {
                        best_cost = cost;
                        best_mode = if split { 9 } else { 10 };
                        best_parts16 = parts;
                        best_mb_type16 = mb_type;
                    }
                }
            }
        }

        // B_8x8 trial: four 8x8 partitions; sub-partitions only refine a
        // B_8x8 decision that already wins, like P_8x8.
        let mut best_plans8 = [BPlan8::EMPTY; 4];
        if self.b8x8
            && !self.is_field(mb_x, mb_y)
            && let (cost, _, plans) = self.try_b8x8_cavlc(
                bw, source, recon, past, future, mb_x, mb_y, l0_mv, l1_mv, false, &blocks,
            )
            && cost < best_cost
        {
            best_cost = cost;
            best_mode = 11;
            best_plans8 = plans;
            if self.p8x8_sub
                && let (cost, _, plans) = self.try_b8x8_cavlc(
                    bw, source, recon, past, future, mb_x, mb_y, l0_mv, l1_mv, true, &blocks,
                )
                && cost < best_cost
            {
                best_plans8 = plans;
            }
        }

        // Intra trial.
        let (intra_cost, intra_kind, _) =
            self.choose_intra(bw, source, recon, mb_x, mb_y, B_SLICE_INTRA_OFFSET, pcm);
        if intra_cost < best_cost {
            best_mode = match intra_kind {
                IntraKind::I16x16 => 3,
                IntraKind::Pcm => 4,
                IntraKind::I4x4 => 5,
                IntraKind::I8x8 => 6,
            };
        }

        // `OXM_FORCE_B_MODE` pins the B macroblock mode for bisection, like
        // `OX_FORCE_MODE` does for P: 0 skip, 1 direct, 2 L0, 7 bi, 8 L1,
        // 3 I_16x16, 5 I_4x4, 6 I_8x8.
        if let Ok(v) = std::env::var("OXM_FORCE_B_MODE")
            && let Ok(mode) = v.parse::<u8>()
        {
            best_mode = mode;
        }
        if best_mode == 0 {
            self.recon_direct(recon, past, future, &blocks, mb_x, mb_y);
            self.clear_nnz(mb_x, mb_y);
            self.store_direct_blocks(mb_x, mb_y, &blocks);
            self.mark_dc_modes(mb_x, mb_y);
            self.mb_kind[mb_idx] = direct_kind;
            return skip_run + 1;
        }
        bw.put_ue(skip_run);
        self.put_pair_field_flag(bw, mb_x, mb_y);
        match best_mode {
            1 => {
                self.write_b_direct_cavlc(bw, source, recon, past, future, &blocks, mb_x, mb_y);
                self.mb_kind[mb_idx] = direct_kind;
            }
            2 => {
                self.write_b_l0_cavlc(bw, source, recon, past, mb_x, mb_y, l0_mv);
                self.mb_kind[mb_idx] = MBK_16X16;
            }
            7 => {
                self.write_b_bi_cavlc(bw, source, recon, past, future, mb_x, mb_y, l0_mv, l1_mv);
                self.mb_kind[mb_idx] = MBK_16X16;
            }
            8 => {
                self.write_b_l1_cavlc(bw, source, recon, future, mb_x, mb_y, l1_mv);
                self.mb_kind[mb_idx] = MBK_16X16;
            }
            9 | 10 => {
                self.write_b16_cavlc(
                    bw,
                    source,
                    recon,
                    past,
                    future,
                    mb_x,
                    mb_y,
                    best_mb_type16,
                    &best_parts16,
                );
                self.mb_kind[mb_idx] = if best_mode == 9 { MBK_16X8 } else { MBK_8X16 };
            }
            11 => {
                self.write_b8x8_cavlc(bw, source, recon, past, future, mb_x, mb_y, &best_plans8);
                self.mb_kind[mb_idx] = MBK_8X8;
            }
            3 => {
                self.write_i16x16(bw, source, recon, mb_x, mb_y, B_SLICE_INTRA_OFFSET);
                self.set_mv_intra(mb_x, mb_y);
                self.is_intra[mb_idx] = true;
                self.mb_kind[mb_idx] = MBK_INTRA;
            }
            5 => {
                self.write_i4x4(bw, source, recon, mb_x, mb_y, B_SLICE_INTRA_OFFSET);
                self.set_mv_intra(mb_x, mb_y);
                self.is_intra[mb_idx] = true;
                self.mb_kind[mb_idx] = MBK_INTRA;
            }
            6 => {
                self.write_i8x8(bw, source, recon, mb_x, mb_y, B_SLICE_INTRA_OFFSET);
                self.set_mv_intra(mb_x, mb_y);
                self.is_intra[mb_idx] = true;
                self.mb_kind[mb_idx] = MBK_INTRA;
            }
            _ => {
                self.write_pcm(bw, source, recon, mb_x, mb_y, B_SLICE_INTRA_OFFSET);
                self.set_mv_intra(mb_x, mb_y);
                self.is_intra[mb_idx] = true;
                self.mb_kind[mb_idx] = MBK_INTRA;
            }
        }
        if !matches!(best_mode, 5 | 6) {
            self.mark_dc_modes(mb_x, mb_y);
        }
        0
    }

    /// CABAC `B_Direct_16x16`: syntax and residual after direct prediction.
    #[allow(clippy::too_many_arguments)]
    fn write_b_direct_cabac(
        &mut self,
        cabac: &mut CabacSlice,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        past: &PaddedPlanes,
        future: &PaddedPlanes,
        blocks: &DirectBlocks,
        mb_x: usize,
        mb_y: usize,
    ) -> u64 {
        self.recon_direct(recon, past, future, blocks, mb_x, mb_y);
        cabac.b_direct_type(mb_x, mb_y);
        self.store_direct_blocks(mb_x, mb_y, blocks);
        let stored_cbp = self.write_inter_residual_cabac_rd(cabac, source, recon, mb_x, mb_y);
        cabac.update_mb(mb_x, mb_y, false, true, false, false, 0, stored_cbp);
        self.mb_ssd(source, recon, mb_x, mb_y)
    }

    /// CABAC `B_L0_16x16`: list-0 prediction from the past reference.
    #[allow(clippy::too_many_arguments)]
    fn write_b_l0_cabac(
        &mut self,
        cabac: &mut CabacSlice,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        past: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        mv: [i16; 2],
    ) -> u64 {
        self.mc_mb(recon, past, mb_x, mb_y, mv, Some(0));
        cabac.b_l0_16x16(mb_x, mb_y);
        let n = self
            .mv_ctx
            .get_neighbors_slice(mb_x as u32, mb_y as u32, 0, 0, 4, None, 0);
        let mvp = mvpred::predict_mv(
            n.mv_a, n.mv_b, n.mv_c, n.ref_a, n.ref_b, n.ref_c, 0, n.a_avail, n.b_avail, n.c_avail,
        );
        let mvd = [
            i32::from(mv[0]) - i32::from(mvp[0]),
            i32::from(mv[1]) - i32::from(mvp[1]),
        ];
        cabac.begin_inter_mb(mb_x, mb_y);
        cabac.partition_mvd(0, 0, 0, 4, 4, mvd);
        cabac.end_inter_mb(mb_x, mb_y);
        self.set_mv(mb_x, mb_y, mv, 0);
        self.set_mv_l1(mb_x, mb_y, [0, 0], -1);
        let stored_cbp = self.write_inter_residual_cabac_rd(cabac, source, recon, mb_x, mb_y);
        cabac.update_mb(mb_x, mb_y, false, false, false, false, 0, stored_cbp);
        self.mb_ssd(source, recon, mb_x, mb_y)
    }

    /// CABAC `B_Bi_16x16`: average of one list-0 and one list-1 prediction.
    #[allow(clippy::too_many_arguments)]
    fn write_b_bi_cabac(
        &mut self,
        cabac: &mut CabacSlice,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        past: &PaddedPlanes,
        future: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        mv0: [i16; 2],
        mv1: [i16; 2],
    ) -> u64 {
        self.mc_mb(recon, past, mb_x, mb_y, mv0, None);
        self.mc_mb_avg(recon, future, mb_x, mb_y, mv1);
        cabac.b_bi_16x16(mb_x, mb_y);

        let n = self
            .mv_ctx
            .get_neighbors_slice(mb_x as u32, mb_y as u32, 0, 0, 4, None, 0);
        let mvp = mvpred::predict_mv(
            n.mv_a, n.mv_b, n.mv_c, n.ref_a, n.ref_b, n.ref_c, 0, n.a_avail, n.b_avail, n.c_avail,
        );
        let mvd0 = [
            i32::from(mv0[0]) - i32::from(mvp[0]),
            i32::from(mv0[1]) - i32::from(mvp[1]),
        ];
        cabac.begin_inter_mb(mb_x, mb_y);
        cabac.partition_mvd(0, 0, 0, 4, 4, mvd0);
        self.set_mv(mb_x, mb_y, mv0, 0);

        let n1 = self
            .mv_ctx
            .get_neighbors_list(mb_x as u32, mb_y as u32, 0, 0, 4, None, 0, 1);
        let mvp1 = mvpred::predict_mv(
            n1.mv_a, n1.mv_b, n1.mv_c, n1.ref_a, n1.ref_b, n1.ref_c, 0, n1.a_avail, n1.b_avail,
            n1.c_avail,
        );
        let mvd1 = [
            i32::from(mv1[0]) - i32::from(mvp1[0]),
            i32::from(mv1[1]) - i32::from(mvp1[1]),
        ];
        cabac.partition_mvd(1, 0, 0, 4, 4, mvd1);
        cabac.end_inter_mb(mb_x, mb_y);
        self.set_mv_l1(mb_x, mb_y, mv1, 0);

        let stored_cbp = self.write_inter_residual_cabac_rd(cabac, source, recon, mb_x, mb_y);
        cabac.update_mb(mb_x, mb_y, false, false, false, false, 0, stored_cbp);
        self.mb_ssd(source, recon, mb_x, mb_y)
    }

    /// CABAC `B_L1_16x16`: list-1 prediction from the future reference.
    #[allow(clippy::too_many_arguments)]
    fn write_b_l1_cabac(
        &mut self,
        cabac: &mut CabacSlice,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        future: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        mv: [i16; 2],
    ) -> u64 {
        self.mc_mb(recon, future, mb_x, mb_y, mv, Some(1));
        cabac.b_inter_type(mb_x, mb_y, 2);
        for blk in 0..16 {
            self.mv_ctx.set(mb_x as u32, mb_y as u32, blk, [0, 0], -1);
        }
        let n = self
            .mv_ctx
            .get_neighbors_list(mb_x as u32, mb_y as u32, 0, 0, 4, None, 0, 1);
        let mvp = mvpred::predict_mv(
            n.mv_a, n.mv_b, n.mv_c, n.ref_a, n.ref_b, n.ref_c, 0, n.a_avail, n.b_avail, n.c_avail,
        );
        let mvd = [
            i32::from(mv[0]) - i32::from(mvp[0]),
            i32::from(mv[1]) - i32::from(mvp[1]),
        ];
        cabac.begin_inter_mb(mb_x, mb_y);
        cabac.partition_mvd(1, 0, 0, 4, 4, mvd);
        cabac.end_inter_mb(mb_x, mb_y);
        self.set_mv_l1(mb_x, mb_y, mv, 0);
        let stored_cbp = self.write_inter_residual_cabac_rd(cabac, source, recon, mb_x, mb_y);
        cabac.update_mb(mb_x, mb_y, false, false, false, false, 0, stored_cbp);
        self.mb_ssd(source, recon, mb_x, mb_y)
    }

    /// CABAC B_16x8 / B_8x16: prediction, `mb_type`, the MVDs of both lists
    /// and the shared residual.
    #[allow(clippy::too_many_arguments)]
    fn write_b16_cabac(
        &mut self,
        cabac: &mut CabacSlice,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        past: &PaddedPlanes,
        future: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        mb_type: u32,
        parts: &[BPart; 2],
    ) -> u64 {
        for part in parts {
            self.b_part_predict(recon, past, future, mb_x, mb_y, part);
        }
        cabac.b_inter_type(mb_x, mb_y, mb_type);
        cabac.begin_inter_mb(mb_x, mb_y);
        for part in parts.iter().filter(|p| p.use_l0) {
            cabac.partition_mvd(
                0,
                part.x4 as usize,
                part.y4 as usize,
                part.w4 as usize,
                part.h4 as usize,
                [i32::from(part.mvd0[0]), i32::from(part.mvd0[1])],
            );
        }
        for part in parts.iter().filter(|p| p.use_l1) {
            cabac.partition_mvd(
                1,
                part.x4 as usize,
                part.y4 as usize,
                part.w4 as usize,
                part.h4 as usize,
                [i32::from(part.mvd1[0]), i32::from(part.mvd1[1])],
            );
        }
        cabac.end_inter_mb(mb_x, mb_y);
        for part in parts {
            self.commit_b_part(mb_x, mb_y, part);
        }
        let stored_cbp = self.write_inter_residual_cabac_rd(cabac, source, recon, mb_x, mb_y);
        cabac.update_mb(mb_x, mb_y, false, false, false, false, 0, stored_cbp);
        self.mb_ssd(source, recon, mb_x, mb_y)
    }

    /// CABAC B_8x8: `mb_type` 22, the four `sub_mb_type`s, both lists' MVDs
    /// and the shared residual.
    #[allow(clippy::too_many_arguments)]
    fn write_b8x8_cabac(
        &mut self,
        cabac: &mut CabacSlice,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        past: &PaddedPlanes,
        future: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        plans: &[BPlan8; 4],
    ) -> u64 {
        for plan in plans {
            for part in plan.parts() {
                self.b_part_predict(recon, past, future, mb_x, mb_y, part);
            }
        }
        cabac.b_inter_type(mb_x, mb_y, 22);
        for plan in plans {
            cabac.b_sub_mb_type(plan.sub_mb_type);
        }
        cabac.begin_inter_mb(mb_x, mb_y);
        for plan in plans {
            for part in plan.parts().iter().filter(|p| p.use_l0 && !p.is_direct) {
                cabac.partition_mvd(
                    0,
                    part.x4 as usize,
                    part.y4 as usize,
                    part.w4 as usize,
                    part.h4 as usize,
                    [i32::from(part.mvd0[0]), i32::from(part.mvd0[1])],
                );
            }
        }
        for plan in plans {
            for part in plan.parts().iter().filter(|p| p.use_l1 && !p.is_direct) {
                cabac.partition_mvd(
                    1,
                    part.x4 as usize,
                    part.y4 as usize,
                    part.w4 as usize,
                    part.h4 as usize,
                    [i32::from(part.mvd1[0]), i32::from(part.mvd1[1])],
                );
            }
        }
        cabac.end_inter_mb(mb_x, mb_y);
        for plan in plans {
            for part in plan.parts() {
                self.commit_b_part(mb_x, mb_y, part);
            }
        }
        // 8x8 partitions are sub_mb_type 0..=3 (Direct/L0/L1/Bi 8x8); the
        // RD transform choice is only legal when all four are 8x8.
        let stored_cbp = if plans.iter().all(|plan| plan.sub_mb_type <= 3) {
            self.write_inter_residual_cabac_rd(cabac, source, recon, mb_x, mb_y)
        } else {
            let coded = self.code_inter_residual(source, recon, mb_x, mb_y);
            self.write_inter_residual_cabac(
                cabac,
                mb_x,
                mb_y,
                &coded.levels,
                coded.luma_cbp,
                &coded.chroma,
                false,
            )
        };
        cabac.update_mb(mb_x, mb_y, false, false, false, false, 0, stored_cbp);
        self.mb_ssd(source, recon, mb_x, mb_y)
    }

    /// One B_16x8 / B_8x16 trial with CABAC; rolls the state back and
    /// returns `(cost, parts, mb_type)`.
    #[allow(clippy::too_many_arguments)]
    fn try_b16_cabac(
        &mut self,
        cabac: &mut CabacSlice,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        past: &PaddedPlanes,
        future: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        seed0: [i16; 2],
        seed1: [i16; 2],
        split_16x8: bool,
        lists: [(bool, bool); 2],
    ) -> (f64, [BPart; 2], u32) {
        let checkpoint = cabac.checkpoint(mb_x, mb_y);
        let start = cabac.bits_written();
        let state = self.save_samples(recon, mb_x, mb_y);
        let mv_state = self.save_mv(mb_x, mb_y);
        let parts = self.plan_b16(
            source, past, future, mb_x, mb_y, seed0, seed1, split_16x8, lists,
        );
        let mb_type = b16_mb_type(split_16x8, lists);
        let ssd = self.write_b16_cabac(
            cabac, source, recon, past, future, mb_x, mb_y, mb_type, &parts,
        );
        let bits = cabac.bits_written() - start;
        self.restore_mv(mb_x, mb_y, mv_state);
        self.restore_samples(recon, mb_x, mb_y, state);
        cabac.rollback(checkpoint);
        (bits as f64 + ssd as f64 / self.lambda2, parts, mb_type)
    }

    /// One B_8x8 trial with CABAC; rolls the state back and returns
    /// `(cost, plans)`.
    #[allow(clippy::too_many_arguments)]
    fn try_b8x8_cabac(
        &mut self,
        cabac: &mut CabacSlice,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        past: &PaddedPlanes,
        future: &PaddedPlanes,
        mb_x: usize,
        mb_y: usize,
        seed0: [i16; 2],
        seed1: [i16; 2],
        sub: bool,
        blocks: &DirectBlocks,
    ) -> (f64, [BPlan8; 4]) {
        let checkpoint = cabac.checkpoint(mb_x, mb_y);
        let start = cabac.bits_written();
        let state = self.save_samples(recon, mb_x, mb_y);
        let mv_state = self.save_mv(mb_x, mb_y);
        let plans = self.plan_b8x8(
            source, recon, past, future, mb_x, mb_y, seed0, seed1, sub, blocks,
        );
        let ssd = self.write_b8x8_cabac(cabac, source, recon, past, future, mb_x, mb_y, &plans);
        let bits = cabac.bits_written() - start;
        self.restore_mv(mb_x, mb_y, mv_state);
        self.restore_samples(recon, mb_x, mb_y, state);
        cabac.rollback(checkpoint);
        (bits as f64 + ssd as f64 / self.lambda2, plans)
    }

    /// Encodes one macroblock of a B slice with CABAC, choosing between the
    /// same modes as the CAVLC path.
    // Same natural grouping as [`Self::encode_b_mb`]: pictures, position.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_b_mb_cabac(
        &mut self,
        cabac: &mut CabacSlice,
        source: &PaddedPlanes,
        recon: &mut PaddedPlanes,
        past: &PaddedPlanes,
        future: &PaddedPlanes,
        col: &ColocatedPic,
        mb_x: usize,
        mb_y: usize,
    ) -> u64 {
        let mb_idx = mb_y * self.mb_width + mb_x;
        self.is_intra[mb_idx] = false;
        self.transform_8x8[mb_idx] = false;
        if self.mbaff && mb_y.is_multiple_of(2) {
            self.begin_pair(mb_x, mb_y);
        }
        self.sync_mv_field(mb_x, mb_y);
        cabac.set_cur_field(self.is_field(mb_x, mb_y));

        // Direct prediction needs matching field/frame coding between this
        // macroblock and the colocated one (see the CAVLC path).
        let direct_ok = self.direct_allowed(col, mb_x, mb_y);
        self.direct8_ok = direct_ok;
        let (blocks, direct_kind) = self.derive_direct(col, mb_x, mb_y);

        // B_Skip: direct prediction without residual.
        let mut best_cost;
        let mut best_mode;
        {
            let state = self.save_samples(recon, mb_x, mb_y);
            let mv_state = self.save_mv(mb_x, mb_y);
            self.recon_direct(recon, past, future, &blocks, mb_x, mb_y);
            let ssd = self.mb_ssd(source, recon, mb_x, mb_y);
            self.restore_samples(recon, mb_x, mb_y, state);
            self.restore_mv(mb_x, mb_y, mv_state);
            // A fully skipped pair writes no field flag, so a skip is only
            // legal when the pair's decision equals the carried flag.
            best_cost = if self.skip_allowed && direct_ok {
                1.0 + ssd as f64 / self.lambda2
            } else {
                f64::MAX
            };
            best_mode = 0u8;
        }

        // B_Direct_16x16 trial.
        {
            let checkpoint = cabac.checkpoint(mb_x, mb_y);
            let start = cabac.bits_written();
            let state = self.save_samples(recon, mb_x, mb_y);
            let mv_state = self.save_mv(mb_x, mb_y);
            let ssd =
                self.write_b_direct_cabac(cabac, source, recon, past, future, &blocks, mb_x, mb_y);
            let bits = cabac.bits_written() - start;
            self.restore_mv(mb_x, mb_y, mv_state);
            self.restore_samples(recon, mb_x, mb_y, state);
            cabac.rollback(checkpoint);
            let cost = bits as f64 + ssd as f64 / self.lambda2;
            if direct_ok && cost < best_cost {
                best_cost = cost;
                best_mode = 1;
            }
        }

        // B_L0_16x16 trial.
        let n = self
            .mv_ctx
            .get_neighbors_slice(mb_x as u32, mb_y as u32, 0, 0, 4, None, 0);
        let mvp = mvpred::predict_mv(
            n.mv_a, n.mv_b, n.mv_c, n.ref_a, n.ref_b, n.ref_c, 0, n.a_avail, n.b_avail, n.c_avail,
        );
        let l0_mv = self.b_search_mb(source, past, mb_x, mb_y, mvp);
        {
            let checkpoint = cabac.checkpoint(mb_x, mb_y);
            let start = cabac.bits_written();
            let state = self.save_samples(recon, mb_x, mb_y);
            let mv_state = self.save_mv(mb_x, mb_y);
            let ssd = self.write_b_l0_cabac(cabac, source, recon, past, mb_x, mb_y, l0_mv);
            let bits = cabac.bits_written() - start;
            self.restore_mv(mb_x, mb_y, mv_state);
            self.restore_samples(recon, mb_x, mb_y, state);
            cabac.rollback(checkpoint);
            let cost = bits as f64 + ssd as f64 / self.lambda2;
            if cost < best_cost {
                best_cost = cost;
                best_mode = 2;
            }
        }

        // B_Bi_16x16 trial: average of the two references.
        let n1 = self
            .mv_ctx
            .get_neighbors_list(mb_x as u32, mb_y as u32, 0, 0, 4, None, 0, 1);
        let mvp1 = mvpred::predict_mv(
            n1.mv_a, n1.mv_b, n1.mv_c, n1.ref_a, n1.ref_b, n1.ref_c, 0, n1.a_avail, n1.b_avail,
            n1.c_avail,
        );
        let l1_mv = self.b_search_mb(source, future, mb_x, mb_y, mvp1);
        {
            let checkpoint = cabac.checkpoint(mb_x, mb_y);
            let start = cabac.bits_written();
            let state = self.save_samples(recon, mb_x, mb_y);
            let mv_state = self.save_mv(mb_x, mb_y);
            let ssd =
                self.write_b_bi_cabac(cabac, source, recon, past, future, mb_x, mb_y, l0_mv, l1_mv);
            let bits = cabac.bits_written() - start;
            self.restore_mv(mb_x, mb_y, mv_state);
            self.restore_samples(recon, mb_x, mb_y, state);
            cabac.rollback(checkpoint);
            let cost = bits as f64 + ssd as f64 / self.lambda2;
            if cost < best_cost {
                best_cost = cost;
                best_mode = 7;
            }
        }

        // B_L1_16x16 trial.
        if self.b_l1 {
            let checkpoint = cabac.checkpoint(mb_x, mb_y);
            let start = cabac.bits_written();
            let state = self.save_samples(recon, mb_x, mb_y);
            let mv_state = self.save_mv(mb_x, mb_y);
            let ssd = self.write_b_l1_cabac(cabac, source, recon, future, mb_x, mb_y, l1_mv);
            let bits = cabac.bits_written() - start;
            self.restore_mv(mb_x, mb_y, mv_state);
            self.restore_samples(recon, mb_x, mb_y, state);
            cabac.rollback(checkpoint);
            let cost = bits as f64 + ssd as f64 / self.lambda2;
            if cost < best_cost {
                best_cost = cost;
                best_mode = 8;
            }
        }

        // B_16x8 / B_8x16 trials.
        let mut best_parts16 = [BPart::EMPTY; 2];
        let mut best_mb_type16 = 0u32;
        if self.b16x8 && !self.is_field(mb_x, mb_y) {
            for split in [true, false] {
                for lists in B16_LISTS {
                    if !self.b16mix && lists[0] != lists[1] {
                        continue;
                    }
                    let (cost, parts, mb_type) = self.try_b16_cabac(
                        cabac, source, recon, past, future, mb_x, mb_y, l0_mv, l1_mv, split, lists,
                    );
                    if cost < best_cost {
                        best_cost = cost;
                        best_mode = if split { 9 } else { 10 };
                        best_parts16 = parts;
                        best_mb_type16 = mb_type;
                    }
                }
            }
        }

        // B_8x8 trial, refined into sub-partitions when it wins.
        let mut best_plans8 = [BPlan8::EMPTY; 4];
        if self.b8x8
            && !self.is_field(mb_x, mb_y)
            && let (cost, plans) = self.try_b8x8_cabac(
                cabac, source, recon, past, future, mb_x, mb_y, l0_mv, l1_mv, false, &blocks,
            )
            && cost < best_cost
        {
            best_cost = cost;
            best_mode = 11;
            best_plans8 = plans;
            if self.p8x8_sub
                && let (cost, plans) = self.try_b8x8_cabac(
                    cabac, source, recon, past, future, mb_x, mb_y, l0_mv, l1_mv, true, &blocks,
                )
                && cost < best_cost
            {
                best_plans8 = plans;
            }
        }

        // Intra trials: I_16x16 first, then I_4x4 / I_8x8.
        {
            let checkpoint = cabac.checkpoint(mb_x, mb_y);
            let start = cabac.bits_written();
            let state = self.save_samples(recon, mb_x, mb_y);
            let coded = self.code_i16x16(source, recon, mb_x, mb_y);
            self.write_i16x16_cabac(cabac, mb_x, mb_y, &coded, IntraCtx::B);
            let bits = cabac.bits_written() - start;
            self.restore_samples(recon, mb_x, mb_y, state);
            cabac.rollback(checkpoint);
            let cost = bits as f64 + coded.ssd as f64 / self.lambda2;
            if cost < best_cost {
                best_cost = cost;
                best_mode = 3;
            }
        }
        if self.intra.i4x4 {
            let checkpoint = cabac.checkpoint(mb_x, mb_y);
            let start = cabac.bits_written();
            let state = self.save_samples(recon, mb_x, mb_y);
            let coded = self.code_i4x4(source, recon, mb_x, mb_y);
            self.write_i4x4_cabac(cabac, mb_x, mb_y, &coded, IntraCtx::B);
            let bits = cabac.bits_written() - start;
            self.restore_samples(recon, mb_x, mb_y, state);
            cabac.rollback(checkpoint);
            let cost = bits as f64 + coded.ssd as f64 / self.lambda2;
            if cost < best_cost {
                best_cost = cost;
                best_mode = 4;
            }
        }
        if self.intra.i8x8 && self.transform_8x8_mode {
            let checkpoint = cabac.checkpoint(mb_x, mb_y);
            let start = cabac.bits_written();
            let state = self.save_samples(recon, mb_x, mb_y);
            let coded = self.code_i8x8(source, recon, mb_x, mb_y);
            self.write_i8x8_cabac(cabac, mb_x, mb_y, &coded, IntraCtx::B);
            let bits = cabac.bits_written() - start;
            self.restore_samples(recon, mb_x, mb_y, state);
            cabac.rollback(checkpoint);
            let cost = bits as f64 + coded.ssd as f64 / self.lambda2;
            if cost < best_cost {
                best_mode = 5;
            }
        }

        if best_mode == 0 {
            cabac.b_skip(mb_x, mb_y, true, self.current_pair_field);
            self.recon_direct(recon, past, future, &blocks, mb_x, mb_y);
            self.clear_nnz(mb_x, mb_y);
            self.store_direct_blocks(mb_x, mb_y, &blocks);
            self.mark_dc_modes(mb_x, mb_y);
            cabac.update_mb(mb_x, mb_y, true, true, false, false, 0, 0);
            self.mb_kind[mb_idx] = direct_kind;
            return self.mb_ssd(source, recon, mb_x, mb_y);
        }
        cabac.b_skip(mb_x, mb_y, false, self.current_pair_field);
        match best_mode {
            1 => {
                let ssd = self
                    .write_b_direct_cabac(cabac, source, recon, past, future, &blocks, mb_x, mb_y);
                self.mb_kind[mb_idx] = direct_kind;
                self.mark_dc_modes(mb_x, mb_y);
                ssd
            }
            2 => {
                let ssd = self.write_b_l0_cabac(cabac, source, recon, past, mb_x, mb_y, l0_mv);
                self.mb_kind[mb_idx] = MBK_16X16;
                self.mark_dc_modes(mb_x, mb_y);
                ssd
            }
            7 => {
                let ssd = self
                    .write_b_bi_cabac(cabac, source, recon, past, future, mb_x, mb_y, l0_mv, l1_mv);
                self.mb_kind[mb_idx] = MBK_16X16;
                self.mark_dc_modes(mb_x, mb_y);
                ssd
            }
            8 => {
                let ssd = self.write_b_l1_cabac(cabac, source, recon, future, mb_x, mb_y, l1_mv);
                self.mb_kind[mb_idx] = MBK_16X16;
                self.mark_dc_modes(mb_x, mb_y);
                ssd
            }
            9 | 10 => {
                let ssd = self.write_b16_cabac(
                    cabac,
                    source,
                    recon,
                    past,
                    future,
                    mb_x,
                    mb_y,
                    best_mb_type16,
                    &best_parts16,
                );
                self.mb_kind[mb_idx] = if best_mode == 9 { MBK_16X8 } else { MBK_8X16 };
                self.mark_dc_modes(mb_x, mb_y);
                ssd
            }
            11 => {
                let ssd = self.write_b8x8_cabac(
                    cabac,
                    source,
                    recon,
                    past,
                    future,
                    mb_x,
                    mb_y,
                    &best_plans8,
                );
                self.mb_kind[mb_idx] = MBK_8X8;
                self.mark_dc_modes(mb_x, mb_y);
                ssd
            }
            3 => {
                let intra = self.code_i16x16(source, recon, mb_x, mb_y);
                self.write_i16x16_cabac(cabac, mb_x, mb_y, &intra, IntraCtx::B);
                self.is_intra[mb_idx] = true;
                self.set_mv_intra(mb_x, mb_y);
                self.mark_dc_modes(mb_x, mb_y);
                intra.ssd
            }
            4 => {
                let coded = self.code_i4x4(source, recon, mb_x, mb_y);
                self.write_i4x4_cabac(cabac, mb_x, mb_y, &coded, IntraCtx::B);
                self.is_intra[mb_idx] = true;
                self.set_mv_intra(mb_x, mb_y);
                coded.ssd
            }
            _ => {
                let coded = self.code_i8x8(source, recon, mb_x, mb_y);
                self.write_i8x8_cabac(cabac, mb_x, mb_y, &coded, IntraCtx::B);
                self.is_intra[mb_idx] = true;
                self.set_mv_intra(mb_x, mb_y);
                coded.ssd
            }
        }
    }
}

/// `OX_FORCE_MODE` test override for the macroblock mode choice, read once.
///
/// Values are `0`..`5` (skip, P_L0_16x16, I_16x16, P_8x8, I_4x4, I_8x8) or an
/// alternating mix `p01`/`p02`/`p12`/`p13`/`p23`/`p45`, which exercises every
/// inter/intra context combination.
fn forced_mode() -> Option<&'static str> {
    static MODE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    MODE.get_or_init(|| std::env::var("OX_FORCE_MODE").ok())
        .as_deref()
}

/// `OX_FORCE_SUB` test override for the P_8x8 sub-partition type (0..3),
/// read once. It only has an effect when a sub-partition plan is evaluated.
fn forced_sub_type() -> Option<usize> {
    static SUB: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *SUB.get_or_init(|| {
        std::env::var("OX_FORCE_SUB")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&t| t < 4)
    })
}

/// Weighted in-place average of a second prediction (H.264 8.4.2.3.2):
/// `dst = (dst * w0 + pred2 * (64 - w0) + 32) >> 6`.
fn weighted_avg_inplace(
    dst: &mut [u8],
    dst_stride: usize,
    pred2: &[u8],
    pred2_stride: usize,
    w: usize,
    h: usize,
    w0: u8,
) {
    let w0 = u32::from(w0);
    let w1 = 64 - w0;
    for j in 0..h {
        for i in 0..w {
            let a = u32::from(dst[j * dst_stride + i]);
            let b = u32::from(pred2[j * pred2_stride + i]);
            dst[j * dst_stride + i] = ((a * w0 + b * w1 + 32) >> 6) as u8;
        }
    }
}

/// Weighted in-place average of a second prediction with explicit weights
/// (H.264 8.4.2.3.1, FFmpeg `biweight_h264_pixels`,
/// `h264dsp_template.c:63-92`):
/// `dst = Clip1((dst * weight_dst + src * weight_src +
/// (((offset_dst + offset_src + 1) | 1) << denom)) >> (denom + 1))`.
#[allow(clippy::too_many_arguments)]
fn biweight_inplace(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    denom: u32,
    weight_dst: i32,
    weight_src: i32,
    offset: i32,
) {
    let offset = ((offset + 1) | 1) << denom;
    for j in 0..h {
        for i in 0..w {
            let a = i32::from(dst[j * dst_stride + i]);
            let b = i32::from(src[j * src_stride + i]);
            let v = (a * weight_dst + b * weight_src + offset) >> (denom + 1);
            dst[j * dst_stride + i] = v.clamp(0, 255) as u8;
        }
    }
}

/// Copies the 16x16 luma and 8x8 chroma samples of one macroblock from
/// `source` to `recon`.
fn copy_mb(
    source: &PaddedPlanes,
    recon: &mut PaddedPlanes,
    mb_x: usize,
    _mb_y: usize,
    luma: MbView,
    chroma_v: MbView,
) {
    let x = mb_x * 16;
    for j in 0..16 {
        let row = luma.at(x, j);
        recon.luma[row..row + 16].copy_from_slice(&source.luma[row..row + 16]);
    }
    let cx = mb_x * 8;
    for j in 0..8 {
        let row = chroma_v.at(cx, j);
        recon.cb[row..row + 8].copy_from_slice(&source.cb[row..row + 8]);
        recon.cr[row..row + 8].copy_from_slice(&source.cr[row..row + 8]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// H.264 7.4.5 bounds `mb_qp_delta` to -26..=25: every QP pair whose
    /// difference already fits passes through unchanged.
    #[test]
    fn mb_qp_delta_passes_every_in_range_qp_pair() {
        for last in 0..=51 {
            for qp in 0..=51 {
                let delta = qp - last;
                if (MB_QP_DELTA_MIN..=MB_QP_DELTA_MAX).contains(&delta) {
                    assert_eq!(mb_qp_delta(last, qp), delta, "{last} -> {qp}");
                }
            }
        }
    }

    /// An out-of-range delta is clamped to the spec bounds (the release path;
    /// debug builds assert first).
    #[test]
    fn out_of_range_mb_qp_delta_is_clamped() {
        assert_eq!(clamp_mb_qp_delta(26), MB_QP_DELTA_MAX);
        assert_eq!(clamp_mb_qp_delta(51), MB_QP_DELTA_MAX);
        assert_eq!(clamp_mb_qp_delta(-27), MB_QP_DELTA_MIN);
        assert_eq!(clamp_mb_qp_delta(-51), MB_QP_DELTA_MIN);
        for delta in -100..=100 {
            assert!((MB_QP_DELTA_MIN..=MB_QP_DELTA_MAX).contains(&clamp_mb_qp_delta(delta)));
        }
    }
}
