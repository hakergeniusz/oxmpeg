//! VP9 tile writer: the superblock loop for an intra keyframe.
//!
//! Mirrors the keyframe path of `decode_sb` / `decode_block` in
//! `oxmpeg-codec-vp9/src/block.rs`, including the above-row / left-column
//! neighbour context bookkeeping, so the decoder derives exactly the
//! probabilities used here. Every superblock is PARTITION_NONE, every block
//! uses the DC intra mode and is skipped (no residual).

use oxmpeg_codec_vp9::context::{AboveContext, LeftContext};
use oxmpeg_codec_vp9::data::{BWH_TAB, KF_PARTITION_PROBS, KF_UV_MODE_PROBS, KF_Y_MODE_PROBS};
use oxmpeg_codec_vp9::header::default_prob_context;
use oxmpeg_codec_vp9::types::{BlockSize, IntraMode};

use crate::bool_encoder::BoolEncoder;

/// Index of a 64x64 block in the size tables.
const BS64X64: usize = BlockSize::Bs64x64 as usize;
/// Block level 0 (64x64) in the partition recursion.
const BL64X64: usize = 0;

/// Write the tile bitstream for one keyframe.
pub(crate) fn write_tile(width: u32, height: u32) -> Vec<u8> {
    // Same geometry as `TileDecodeContext::new` in the decoder.
    let cols_4x4 = width.div_ceil(8) as usize * 2;
    let rows_4x4 = height.div_ceil(8) as usize * 2;
    let sb_cols = cols_4x4.div_ceil(16);
    let sb_rows = rows_4x4.div_ceil(16);

    let mut above = AboveContext::new(cols_4x4, sb_cols);
    above.reset(true);
    // Keyframes keep the default probability context; only the skip
    // probabilities are read in the tile for a skipped block.
    let skip_probs = default_prob_context().skip;

    // `BoolEncoder::new` writes the priming bit, which is the tile marker bit.
    let mut be = BoolEncoder::new();

    for sb_row in 0..sb_rows {
        let mut left = LeftContext::new();
        left.reset(true);
        for sb_col in 0..sb_cols {
            write_sb(
                &mut be,
                &mut above,
                &mut left,
                sb_row * 16,
                sb_col * 16,
                &skip_probs,
            );
        }
    }
    be.finish()
}

/// Write one 64x64 superblock coded as PARTITION_NONE.
fn write_sb(
    be: &mut BoolEncoder,
    above: &mut AboveContext,
    left: &mut LeftContext,
    row: usize,
    col: usize,
    skip_probs: &[u8; 3],
) {
    // decode_sb: partition context at block level 0.
    // c = above_bit | (left_bit << 1), from bit (3 - bl) of the neighbour
    // partition contexts.
    let above_bit = (above.partition[col] >> (3 - BL64X64 as u8)) & 1;
    let row7 = (row >> 1) & 7;
    let left_bit = (left.partition[row7] >> (3 - BL64X64 as u8)) & 1;
    let c = (above_bit | (left_bit << 1)) as usize;
    // PARTITION_TREE[0][0] is the PARTITION_NONE leaf.
    be.put(false, KF_PARTITION_PROBS[BL64X64][c][0]);

    // --- decode_block: skip flag ---
    // c = above_skip + left_skip, clamped to [0, 2].
    let skip_c = (left.skip[row7] as usize + above.skip[col] as usize).min(2);
    // No residual is coded for this block.
    be.put(true, skip_probs[skip_c]);

    // --- decode_block: keyframe intra modes ---
    // Blocks of 8x8 and larger code a single luma mode, with the context
    // taken from the first above entry (2 per 4x4 column) and the first left
    // entry (2 per 8x8 row). Both contexts start at DC_PRED (2).
    let a = (above.y_mode[col * 2] as usize).min(9);
    let l = (left.y_mode[row7 * 2] as usize).min(9);
    // INTRAMODE_TREE[0][0] is the DC_PRED leaf.
    be.put(false, KF_Y_MODE_PROBS[a][l][0]);
    // Chroma mode is indexed by the last luma mode (DC).
    be.put(false, KF_UV_MODE_PROBS[IntraMode::DcPred as usize][0]);

    // --- update_mode_ctx (non-sub-8x8 path) ---
    let dc = IntraMode::DcPred as u8;
    let bw = BWH_TAB[0][BS64X64][0] as usize; // 4x4 units
    let bh = BWH_TAB[1][BS64X64][1] as usize; // 8x8 units
    let base_a = col * 2;
    let end_a = (base_a + bw * 2).min(above.y_mode.len());
    above.y_mode[base_a..end_a].fill(dc);
    let base_l = row7 * 2;
    let end_l = (base_l + bh * 2).min(left.y_mode.len());
    left.y_mode[base_l..end_l].fill(dc);

    // --- update_ctx (keyframe subset) ---
    // Above context spans the whole 8x8 MI: w4 = BWH_TAB[1][0] * 2 entries.
    let w4 = BWH_TAB[1][BS64X64][0] as usize * 2;
    let h4 = BWH_TAB[1][BS64X64][1] as usize;
    for i in 0..w4 {
        let c = col + i;
        if c < above.skip.len() {
            above.skip[c] = 1;
        }
        if c < above.tx_size.len() {
            above.tx_size[c] = 0; // TX_4X4
        }
        if c < above.partition.len() {
            // ABOVE_PARTITION_CTX[BS_64x64] = 0 (vp9block.c).
            above.partition[c] = 0;
        }
    }
    for i in 0..h4 {
        let r = row7 + i;
        if r < 8 {
            left.skip[r] = 1;
            left.tx_size[r] = 0;
            // LEFT_PARTITION_CTX[BS_64x64] = 0.
            left.partition[r] = 0;
        }
    }
}
