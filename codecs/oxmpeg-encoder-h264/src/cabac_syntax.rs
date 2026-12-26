//! CABAC macroblock syntax writer for the H.264 encoder.
//!
//! Context index derivations mirror the decoder in
//! `oxmpeg-codec-h264::cabac` (itself a port of FFmpeg's h264_cabac.c), so the
//! encoder drives exactly the contexts the decoder reads back.
//!
//! This writer covers the syntax the encoder emits for 4:2:0 8-bit frames:
//! `mb_skip_flag`, `mb_type` (I_16x16, I_NxN and the P partitions the encoder
//! produces), `transform_size_8x8_flag`, intra prediction modes,
//! `intra_chroma_pred_mode`, P `sub_mb_type`, `ref_idx`/`mvd` (single
//! reference), `coded_block_pattern`, `mb_qp_delta` and the residual
//! significance maps for 4x4 and 8x8 luma blocks.

use oxmpeg_codec_h264::cabac_tables::{
    COEFF_ABS_LEVEL_M1_OFFSET, COEFF_ABS_LEVEL_TRANSITION, COEFF_ABS_LEVEL1_CTX,
    COEFF_ABS_LEVELGT1_CTX, LAST_COEFF_FLAG_FIELD_OFFSET, LAST_COEFF_FLAG_OFFSET,
    LAST_COEFF_FLAG_OFFSET_8X8, SIGNIFICANT_COEFF_FLAG_FIELD_OFFSET,
    SIGNIFICANT_COEFF_FLAG_FIELD_OFFSET_8X8, SIGNIFICANT_COEFF_FLAG_OFFSET,
    SIGNIFICANT_COEFF_FLAG_OFFSET_8X8,
};
use oxmpeg_codec_h264::mb::{compute_mbaff_neighbors, mbaff_skip_neighbors};

use crate::cabac::{CabacCheckpoint, CabacWriter, init_contexts};
use crate::mb::mb_qp_delta;

/// H.264 block categories (`ctxBlockCat`, Table 9-42) for 4:2:0 8-bit.
pub const CAT_LUMA_DC: usize = 0;
pub const CAT_LUMA_AC: usize = 1;
pub const CAT_LUMA_4X4: usize = 2;
pub const CAT_CHROMA_DC: usize = 3;
pub const CAT_CHROMA_AC: usize = 4;
pub const CAT_LUMA_8X8: usize = 5;

/// CBF context base offsets per block category (FFmpeg h264_cabac.c:1564).
const CBF_CTX_BASE: [usize; 5] = [85, 89, 93, 97, 101];

/// Neighbour non-zero-count view over the encoder's picture-wide arrays.
///
/// The arrays are indexed by 4x4 block position in the picture, which makes
/// the left/top neighbour of a block a plain index step (matching the
/// decoder's raster-indexed `Macroblock::non_zero_count`).
pub struct NnzView<'a> {
    pub luma: &'a [u8],
    pub cb: &'a [u8],
    pub cr: &'a [u8],
    pub luma_width: usize,
    pub chroma_width: usize,
}

/// What a coded-block-flag belongs to, for context derivation.
#[derive(Clone, Copy)]
enum Cbf {
    LumaDc,
    ChromaDc(usize),
    /// 4x4 block index: 0..15 luma, 16..19 Cb, 20..23 Cr.
    Block(usize),
}

/// Saved CABAC slice state for rate-distortion trials.
#[derive(Clone)]
pub struct SliceCheckpoint {
    writer: CabacCheckpoint,
    ctx: [u8; 1024],
    last_qp: i32,
    last_delta: i32,
    mb: usize,
    mb_skip: bool,
    mb_direct: bool,
    mb_intra16x16_or_pcm: bool,
    mb_intra: bool,
    chroma_pred_mode: u8,
    cbp: u32,
    mvd_blocks: [[[u8; 2]; 16]; 2],
    mvd_cache: [[[u8; 2]; 40]; 2],
    ref_blocks: [[i8; 4]; 2],
    ref_cache: [[i8; 40]; 2],
}

/// CABAC state for one slice: arithmetic writer, adaptive contexts and the
/// neighbour information the context derivations read.
pub struct CabacSlice {
    pub writer: CabacWriter,
    ctx: [u8; 1024],
    mb_width: usize,
    /// QP of the last coded macroblock (for `mb_qp_delta`).
    last_qp: i32,
    /// Last coded `mb_qp_delta` (context 60/61 selection).
    last_delta: i32,
    /// Per-MB skip flag.
    mb_skip: Vec<bool>,
    /// Per-MB flag: the macroblock used B direct prediction (including
    /// B_Skip, which is direct mode by definition).
    mb_direct: Vec<bool>,
    /// Per-MB flag: `mb_type` was I_16x16 or I_PCM.
    mb_intra16x16_or_pcm: Vec<bool>,
    /// Per-MB intra flag.
    mb_intra: Vec<bool>,
    /// Per-MB `intra_chroma_pred_mode`.
    chroma_pred_mode: Vec<u8>,
    /// Per-MB CBP, decoder layout: bits 0-3 luma 8x8, bits 4-5 chroma,
    /// bits 6-7 chroma DC coded, bit 8 luma DC coded.
    cbp: Vec<u32>,
    /// Per-MB MVD neighbour context, sixteen 4x4 blocks in raster order,
    /// for lists 0 and 1.
    mvd_blocks: [Vec<[u8; 2]>; 2],
    /// scan8-style MVD caches of the macroblock being coded (row 1 col 4 is
    /// the first block, row 0 and column 3 hold the neighbour borders), one
    /// per reference list.
    mvd_cache: [[[u8; 2]; 40]; 2],
    /// Per-MB reference indices (four 8x8 partitions per list), the decoder's
    /// persistent `ref_cache` layout.
    ref_blocks: [Vec<i8>; 2],
    /// scan8-style ref cache of the macroblock being coded, for the CABAC
    /// `ref_idx` context (H.264 9.3.3.1.1.5).
    ref_cache: [[i8; 40]; 2],
    /// Per-MB flag: the macroblock was B_8x8 (`mb_type` 22).
    /// Per-MB, per-8x8-partition flag: the partition is B_Direct_8x8 (or the
    /// whole MB is direct). FFmpeg's `direct_table`.
    /// scan8-style direct-mode map of the macroblock being coded, used by the
    /// B-slice `ref_idx` context (FFmpeg `h->direct_cache`).
    /// Whether the stream is MBAFF: `mb_skip_flag` is then followed by
    /// `mb_field_decoding_flag` when the pair needs it.
    mbaff: bool,
    /// Per-MB `mb_field_decoding_flag` as written so far, read by the
    /// field-flag context derivation and the neighbour lookups.
    mb_field: Vec<bool>,
    /// Whether the macroblock being coded is field-coded: its residual uses
    /// the field significance-map contexts (FFmpeg h264_cabac.c:1661-1664).
    cur_field: bool,
    /// The decoder's current `mb_field_decoding_flag`: the last flag read, or
    /// the inferred value when a pair had none (H.264 7.4.4). The skip-flag
    /// context reads it before the current pair's flag is decoded, so it lags
    /// one pair behind like FFmpeg's `MB_FIELD(sl)`.
    effective_field: bool,
    /// Whether the current pair's flag has been written yet.
    pair_flag_written: bool,
    /// Slice table stand-in for neighbour lookups: the encoder codes one
    /// slice per picture, so every macroblock belongs to slice 0.
    slice_table: Vec<u16>,
}

impl CabacSlice {
    /// Create the CABAC state for one slice (H.264 9.3.1.1).
    pub fn new(
        mb_width: usize,
        mb_height: usize,
        qp: u8,
        is_intra: bool,
        cabac_init_idc: u32,
    ) -> Self {
        let total = mb_width * mb_height;
        Self {
            writer: CabacWriter::new(),
            ctx: init_contexts(i32::from(qp), is_intra, cabac_init_idc),
            mb_width,
            last_qp: i32::from(qp),
            last_delta: 0,
            mb_skip: vec![false; total],
            mb_direct: vec![false; total],
            mb_intra16x16_or_pcm: vec![false; total],
            mb_intra: vec![false; total],
            chroma_pred_mode: vec![0; total],
            cbp: vec![0; total],
            mvd_blocks: [vec![[0; 2]; total * 16], vec![[0; 2]; total * 16]],
            mvd_cache: [[[0; 2]; 40]; 2],
            ref_blocks: [vec![-1; total * 4], vec![-1; total * 4]],
            ref_cache: [[-1; 40]; 2],
            mbaff: false,
            mb_field: vec![false; total],
            cur_field: false,
            effective_field: false,
            pair_flag_written: false,
            slice_table: vec![0u16; total],
        }
    }

    /// Enables MBAFF pair syntax: `mb_skip_flag` is followed by
    /// `mb_field_decoding_flag` at the top of each pair, or at the bottom when
    /// the top was skipped and the bottom is coded.
    pub fn set_mbaff(&mut self, mbaff: bool) {
        self.mbaff = mbaff;
    }

    /// Sets whether the macroblock being coded is field-coded, before any
    /// trial reads or writes the neighbour caches.
    pub fn set_cur_field(&mut self, field: bool) {
        self.cur_field = field;
    }

    /// Code `mb_field_decoding_flag` (context 70, FFmpeg
    /// h264_cabac.c:1292-1302). The context counts the left and above-pair
    /// field flags; the value applies to both macroblocks of the pair.
    pub fn field_flag(&mut self, mb_x: usize, mb_y: usize, field: bool) {
        let pair_top = mb_y & !1;
        let mut ctx = 0usize;
        if mb_x > 0 && self.mb_field[pair_top * self.mb_width + mb_x - 1] {
            ctx += 1;
        }
        if pair_top >= 2 && self.mb_field[(pair_top - 2) * self.mb_width + mb_x] {
            // condTermFlagB contributes 1, like condTermFlagA (H.264
            // 9.3.3.2.3, FFmpeg h264_cabac.c:1297).
            ctx += 1;
        }
        self.writer.encode_bin(&mut self.ctx[70 + ctx], field);
        for row in pair_top..pair_top + 2 {
            self.mb_field[row * self.mb_width + mb_x] = field;
        }
        self.cur_field = field;
        self.effective_field = field;
        self.pair_flag_written = true;
    }

    /// Frame-domain MB index above `(mb_x, mb_y)` for context derivation.
    ///
    /// A field-coded macroblock takes its top context from the previous field
    /// row: two MB rows up when that pair is field-coded too, or the bottom MB
    /// of the pair above when it is frame-coded (FFmpeg fill_decode_neighbors).
    fn top_mb(&self, mb_x: usize, mb_y: usize) -> Option<usize> {
        if mb_y == 0 {
            return None;
        }
        let idx = mb_y * self.mb_width + mb_x;
        if !self.mbaff && self.cur_field {
            // Pure PAFF field picture: the row above in this slice is two
            // frame MB rows up (FFmpeg top_xy = mb_xy - (mb_stride <<
            // MB_FIELD)); there is no pair flag to read it from.
            return idx.checked_sub(2 * self.mb_width);
        }
        if self.mbaff && self.mb_field[idx] {
            if mb_y < 2 {
                return None;
            }
            let above = idx - 2 * self.mb_width;
            if mb_y % 2 == 1 || self.mb_field[above] {
                Some(above)
            } else {
                Some(above + self.mb_width)
            }
        } else {
            Some(idx - self.mb_width)
        }
    }

    /// Write the pair's field flag after a skip flag when the syntax needs
    /// it: at the top MB of a pair, or at the bottom MB when the top was
    /// skipped (the decoder pre-reads the bottom skip flag, then the field
    /// flag, FFmpeg h264_cabac.c:1938-1962).
    fn field_flag_after_skip(&mut self, mb_x: usize, mb_y: usize, skip: bool, field: bool) {
        if !self.mbaff {
            return;
        }
        if mb_y.is_multiple_of(2) {
            self.pair_flag_written = false;
        }
        if !skip && (mb_y.is_multiple_of(2) || self.mb_skip[(mb_y - 1) * self.mb_width + mb_x]) {
            self.field_flag(mb_x, mb_y, field);
        }
        if !mb_y.is_multiple_of(2) && !self.pair_flag_written {
            // Both macroblocks were skipped: no flag is coded and the decoder
            // infers the pair mode from the retained value (H.264 7.4.4), so
            // record it for the following pairs' context derivation.
            for row in mb_y - 1..=mb_y {
                self.mb_field[row * self.mb_width + mb_x] = self.effective_field;
            }
        }
    }

    /// Save the arithmetic engine, context and current-MB neighbour state for
    /// a trial encoding.
    pub fn checkpoint(&mut self, mb_x: usize, mb_y: usize) -> SliceCheckpoint {
        let writer = self.writer.checkpoint();
        let mb = mb_y * self.mb_width + mb_x;
        SliceCheckpoint {
            writer,
            ctx: self.ctx,
            last_qp: self.last_qp,
            last_delta: self.last_delta,
            mb,
            mb_skip: self.mb_skip[mb],
            mb_direct: self.mb_direct[mb],
            mb_intra16x16_or_pcm: self.mb_intra16x16_or_pcm[mb],
            mb_intra: self.mb_intra[mb],
            chroma_pred_mode: self.chroma_pred_mode[mb],
            cbp: self.cbp[mb],
            mvd_blocks: [
                self.mvd_blocks[0][mb * 16..(mb + 1) * 16]
                    .try_into()
                    .unwrap(),
                self.mvd_blocks[1][mb * 16..(mb + 1) * 16]
                    .try_into()
                    .unwrap(),
            ],
            mvd_cache: self.mvd_cache,
            ref_blocks: [
                self.ref_blocks[0][mb * 4..(mb + 1) * 4].try_into().unwrap(),
                self.ref_blocks[1][mb * 4..(mb + 1) * 4].try_into().unwrap(),
            ],
            ref_cache: self.ref_cache,
        }
    }

    /// Restore a checkpoint taken by [`Self::checkpoint`].
    pub fn rollback(&mut self, checkpoint: SliceCheckpoint) {
        self.writer.rollback(checkpoint.writer);
        self.ctx = checkpoint.ctx;
        self.last_qp = checkpoint.last_qp;
        self.last_delta = checkpoint.last_delta;
        let mb = checkpoint.mb;
        self.mb_skip[mb] = checkpoint.mb_skip;
        self.mb_direct[mb] = checkpoint.mb_direct;
        self.mb_intra16x16_or_pcm[mb] = checkpoint.mb_intra16x16_or_pcm;
        self.mb_intra[mb] = checkpoint.mb_intra;
        self.chroma_pred_mode[mb] = checkpoint.chroma_pred_mode;
        self.cbp[mb] = checkpoint.cbp;
        for list in 0..2 {
            self.mvd_blocks[list][mb * 16..(mb + 1) * 16]
                .copy_from_slice(&checkpoint.mvd_blocks[list]);
            self.ref_blocks[list][mb * 4..(mb + 1) * 4]
                .copy_from_slice(&checkpoint.ref_blocks[list]);
        }
        self.mvd_cache = checkpoint.mvd_cache;
        self.ref_cache = checkpoint.ref_cache;
    }

    /// Approximate coded size in bits, for rate-distortion decisions.
    pub fn bits_written(&self) -> usize {
        self.writer.bits_written()
    }

    /// Code `end_of_slice_flag` after a macroblock (H.264 9.3.2.5).
    pub fn end_of_slice(&mut self, end: bool) {
        self.writer.encode_terminate(end);
    }

    /// Finish the arithmetic code word and return the slice data bytes.
    pub fn finish(self) -> Vec<u8> {
        self.writer.finish()
    }

    /// Neighbour CBP with the decoder's unavailable defaults
    /// (FFmpeg h264_mvpred.h: fill_decode_caches).
    fn neighbor_cbp(&self, mb_x: usize, mb_y: usize, dx: isize, dy: isize, is_intra: bool) -> u32 {
        let default = if is_intra { 0x7CF } else { 0x00F };
        let idx = if dy < 0 {
            match self.top_mb(mb_x, mb_y) {
                Some(top) => top,
                None => return default,
            }
        } else if dx < 0 {
            if mb_x == 0 {
                return default;
            }
            mb_y * self.mb_width + mb_x - 1
        } else {
            mb_y * self.mb_width + mb_x
        };
        self.cbp[idx]
    }

    /// Left and top non-zero counts of a 4x4 block, in picture coordinates.
    fn nz_neighbors(
        &self,
        block_idx: usize,
        nnz: &NnzView,
        unavail: u8,
        mb_x: usize,
        mb_y: usize,
    ) -> (u8, u8) {
        if block_idx < 16 {
            let bx = block_idx % 4;
            let by = block_idx / 4;
            let x = mb_x * 4 + bx;
            let w = nnz.luma_width;
            let a = if x > 0 {
                nnz.luma[(mb_y * 4 + by) * w + x - 1]
            } else {
                unavail
            };
            // Field blocks read the row above from the previous field MB.
            let b = if by > 0 {
                nnz.luma[(mb_y * 4 + by - 1) * w + x]
            } else if let Some(top) = self.top_mb(mb_x, mb_y) {
                let row = (top / self.mb_width) * 4 + 3;
                nnz.luma[row * w + x]
            } else {
                unavail
            };
            (a, b)
        } else {
            let rel = block_idx - 16;
            let plane = rel / 4;
            let i = rel % 4;
            let bx = i % 2;
            let by = i / 2;
            let x = mb_x * 2 + bx;
            let arr = if plane == 0 { nnz.cb } else { nnz.cr };
            let w = nnz.chroma_width;
            let a = if x > 0 {
                arr[(mb_y * 2 + by) * w + x - 1]
            } else {
                unavail
            };
            let b = if by > 0 {
                arr[(mb_y * 2 + by - 1) * w + x]
            } else if let Some(top) = self.top_mb(mb_x, mb_y) {
                let row = (top / self.mb_width) * 2 + 1;
                arr[row * w + x]
            } else {
                unavail
            };
            (a, b)
        }
    }

    /// Code one `coded_block_flag` and return `has_coeff`.
    #[allow(clippy::too_many_arguments)]
    fn cbf(
        &mut self,
        cat: usize,
        what: Cbf,
        nnz: &NnzView,
        is_intra: bool,
        mb_x: usize,
        mb_y: usize,
        has_coeff: bool,
    ) -> bool {
        let mut c = 0usize;
        match what {
            Cbf::LumaDc => {
                if self.neighbor_cbp(mb_x, mb_y, -1, 0, is_intra) & 0x100 != 0 {
                    c += 1;
                }
                if self.neighbor_cbp(mb_x, mb_y, 0, -1, is_intra) & 0x100 != 0 {
                    c += 2;
                }
            }
            Cbf::ChromaDc(plane) => {
                let shift = 6 + plane;
                if (self.neighbor_cbp(mb_x, mb_y, -1, 0, is_intra) >> shift) & 1 != 0 {
                    c += 1;
                }
                if (self.neighbor_cbp(mb_x, mb_y, 0, -1, is_intra) >> shift) & 1 != 0 {
                    c += 2;
                }
            }
            Cbf::Block(block_idx) => {
                let unavail = if is_intra { 64 } else { 0 };
                let (a, b) = self.nz_neighbors(block_idx, nnz, unavail, mb_x, mb_y);
                if a > 0 {
                    c += 1;
                }
                if b > 0 {
                    c += 2;
                }
            }
        }
        self.writer
            .encode_bin(&mut self.ctx[CBF_CTX_BASE[cat] + c], has_coeff);
        has_coeff
    }

    /// Code a residual block's significance map and coefficient levels.
    ///
    /// `levels` holds the coefficients in significance-map (scan) order;
    /// `max_coeff` is the number of positions (H.264 9.3.2.3). For the 8x8
    /// luma category (5) the significance contexts are remapped through the
    /// 8x8 offset tables, exactly like the decoder.
    pub fn residual(&mut self, cat: usize, levels: &[i32], max_coeff: usize) -> u8 {
        // Field-coded MBAFF macroblocks use separate significance-map
        // context bases (FFmpeg h264_cabac.c:1661-1664).
        let (sig_base, last_base) = if self.cur_field {
            (
                SIGNIFICANT_COEFF_FLAG_FIELD_OFFSET[cat] as usize,
                LAST_COEFF_FLAG_FIELD_OFFSET[cat] as usize,
            )
        } else {
            (
                SIGNIFICANT_COEFF_FLAG_OFFSET[cat] as usize,
                LAST_COEFF_FLAG_OFFSET[cat] as usize,
            )
        };
        let abs_base = COEFF_ABS_LEVEL_M1_OFFSET[cat] as usize;
        let is_8x8 = cat == CAT_LUMA_8X8;

        let mut last_sig = 0usize;
        let mut nonzero = 0usize;
        for p in 0..max_coeff {
            if levels[p] != 0 {
                last_sig = p;
                nonzero += 1;
            }
        }
        debug_assert!(nonzero > 0, "residual coded with no coefficients");

        // Significance map: significant_coeff_flag then last_coeff_flag, with
        // the last scan position implied (H.264 9.3.2.3).
        let mut positions = [0usize; 64];
        let mut count = 0usize;
        for p in 0..max_coeff - 1 {
            let nz = levels[p] != 0;
            let sig_ctx = if is_8x8 {
                sig_base
                    + if self.cur_field {
                        SIGNIFICANT_COEFF_FLAG_FIELD_OFFSET_8X8[p] as usize
                    } else {
                        SIGNIFICANT_COEFF_FLAG_OFFSET_8X8[p] as usize
                    }
            } else {
                sig_base + p
            };
            self.writer.encode_bin(&mut self.ctx[sig_ctx], nz);
            if nz {
                positions[count] = p;
                count += 1;
                let is_last = p == last_sig;
                let last_ctx = if is_8x8 {
                    last_base + LAST_COEFF_FLAG_OFFSET_8X8[p] as usize
                } else {
                    last_base + p
                };
                self.writer.encode_bin(&mut self.ctx[last_ctx], is_last);
                if is_last {
                    break;
                }
            }
        }
        if last_sig == max_coeff - 1 {
            positions[count] = last_sig;
            count += 1;
        }

        // Coefficient levels, from the last significant position backwards.
        let mut node_ctx = 0usize;
        for i in (0..count).rev() {
            let level = levels[positions[i]];
            let abs = level.unsigned_abs();
            let ctx1 = abs_base + COEFF_ABS_LEVEL1_CTX[node_ctx] as usize;
            if abs == 1 {
                self.writer.encode_bin(&mut self.ctx[ctx1], false);
                node_ctx = COEFF_ABS_LEVEL_TRANSITION[0][node_ctx] as usize;
            } else {
                self.writer.encode_bin(&mut self.ctx[ctx1], true);
                let ctx_gt1 = abs_base + COEFF_ABS_LEVELGT1_CTX[0][node_ctx] as usize;
                node_ctx = COEFF_ABS_LEVEL_TRANSITION[1][node_ctx] as usize;
                let mut val = 2u32;
                while val < 15 && val < abs {
                    self.writer.encode_bin(&mut self.ctx[ctx_gt1], true);
                    val += 1;
                }
                if val < 15 {
                    self.writer.encode_bin(&mut self.ctx[ctx_gt1], false);
                } else {
                    // Exp-Golomb suffix for levels >= 15 (H.264 9.3.2.3).
                    let v = abs - 14;
                    let j = 31 - v.leading_zeros();
                    for _ in 0..j {
                        self.writer.encode_bypass(true);
                    }
                    self.writer.encode_bypass(false);
                    for k in (0..j).rev() {
                        self.writer.encode_bypass((v >> k) & 1 != 0);
                    }
                }
            }
            self.writer.encode_bypass(level < 0);
        }
        count as u8
    }

    /// Code luma DC coefficients of an I_16x16 macroblock (cat 0).
    pub fn luma_dc(
        &mut self,
        mb_x: usize,
        mb_y: usize,
        nnz: &NnzView,
        is_intra: bool,
        levels: &[i32; 16],
    ) -> u8 {
        let has = levels.iter().any(|&l| l != 0);
        if !self.cbf(CAT_LUMA_DC, Cbf::LumaDc, nnz, is_intra, mb_x, mb_y, has) {
            return 0;
        }
        self.residual(CAT_LUMA_DC, levels, 16)
    }

    /// Code luma AC coefficients of one 4x4 block of an I_16x16 macroblock
    /// (cat 1).
    pub fn luma_ac(
        &mut self,
        mb_x: usize,
        mb_y: usize,
        nnz: &NnzView,
        is_intra: bool,
        block_idx: usize,
        levels: &[i32; 15],
    ) -> u8 {
        let has = levels.iter().any(|&l| l != 0);
        if !self.cbf(
            CAT_LUMA_AC,
            Cbf::Block(block_idx),
            nnz,
            is_intra,
            mb_x,
            mb_y,
            has,
        ) {
            return 0;
        }
        self.residual(CAT_LUMA_AC, levels, 15)
    }

    /// Code one 4x4 luma block of a non-I_16x16 macroblock (cat 2).
    pub fn luma_4x4(
        &mut self,
        mb_x: usize,
        mb_y: usize,
        nnz: &NnzView,
        is_intra: bool,
        block_idx: usize,
        levels: &[i32; 16],
    ) -> u8 {
        let has = levels.iter().any(|&l| l != 0);
        if !self.cbf(
            CAT_LUMA_4X4,
            Cbf::Block(block_idx),
            nnz,
            is_intra,
            mb_x,
            mb_y,
            has,
        ) {
            return 0;
        }
        self.residual(CAT_LUMA_4X4, levels, 16)
    }

    /// Code one 8x8 luma block of a non-I_16x16 macroblock (cat 5).
    ///
    /// In 4:2:0 there is no `coded_block_flag` for cat 5: the CBP bit is the
    /// only gate (FFmpeg h264_cabac.c:1859). `levels` is in 8x8 scan order.
    pub fn luma_8x8(&mut self, levels: &[i32; 64]) -> u8 {
        self.residual(CAT_LUMA_8X8, levels, 64)
    }

    /// Code chroma DC coefficients of one plane (cat 3).
    pub fn chroma_dc(
        &mut self,
        mb_x: usize,
        mb_y: usize,
        nnz: &NnzView,
        is_intra: bool,
        plane: usize,
        levels: &[i32; 4],
    ) -> bool {
        let has = levels.iter().any(|&l| l != 0);
        if !self.cbf(
            CAT_CHROMA_DC,
            Cbf::ChromaDc(plane),
            nnz,
            is_intra,
            mb_x,
            mb_y,
            has,
        ) {
            return false;
        }
        self.residual(CAT_CHROMA_DC, levels, 4);
        true
    }

    /// Code one chroma AC block (cat 4). `block_idx` is 16 + 4 * plane + i.
    pub fn chroma_ac(
        &mut self,
        mb_x: usize,
        mb_y: usize,
        nnz: &NnzView,
        is_intra: bool,
        block_idx: usize,
        levels: &[i32; 15],
    ) -> u8 {
        let has = levels.iter().any(|&l| l != 0);
        if !self.cbf(
            CAT_CHROMA_AC,
            Cbf::Block(block_idx),
            nnz,
            is_intra,
            mb_x,
            mb_y,
            has,
        ) {
            return 0;
        }
        self.residual(CAT_CHROMA_AC, levels, 15)
    }

    /// Code `mb_qp_delta` for the given macroblock QP.
    ///
    /// QP is constant within a slice today, so the delta is 0. The delta is
    /// clamped to the H.264 7.4.5 range so a future per-MB QP mode cannot
    /// write an out-of-range value, and `last_qp` follows the QP the decoder
    /// reconstructs.
    pub fn qp_delta(&mut self, qp: i32) {
        let delta = mb_qp_delta(self.last_qp, qp);
        let ctx0 = usize::from(self.last_delta != 0);
        if delta == 0 {
            self.writer.encode_bin(&mut self.ctx[60 + ctx0], false);
        } else {
            self.writer.encode_bin(&mut self.ctx[60 + ctx0], true);
            let val = if delta > 0 {
                (2 * delta - 1) as u32
            } else {
                (-2 * delta) as u32
            };
            let mut ctx = 2usize;
            for _ in 1..val {
                self.writer.encode_bin(&mut self.ctx[60 + ctx], true);
                ctx = 3;
            }
            self.writer.encode_bin(&mut self.ctx[60 + ctx], false);
        }
        self.last_delta = delta;
        self.last_qp += delta;
    }

    /// Code `mb_skip_flag` of a P macroblock. `field` is the pair's
    /// `mb_field_decoding_flag`, written after the flag when the syntax
    /// needs it.
    pub fn p_skip(&mut self, mb_x: usize, mb_y: usize, skip: bool, field: bool) {
        let mut c = 0usize;
        if self.mbaff {
            // MBAFF skip context is pair-level and field-aware (FFmpeg
            // h264_cabac.c:1336-1371): the left entry may be the bottom MB of
            // the left pair and the top entry is the pair above, not the top
            // macroblock of this pair.
            let (left, top) = mbaff_skip_neighbors(
                mb_x as u32,
                mb_y as u32,
                self.mb_width as u32,
                true,
                self.effective_field,
                &self.mb_field,
                &self.slice_table,
                0,
            );
            if let Some(li) = left
                && !self.mb_skip[li]
            {
                c += 1;
            }
            if let Some(ti) = top
                && !self.mb_skip[ti]
            {
                c += 1;
            }
        } else {
            if mb_x > 0 && !self.mb_skip[mb_y * self.mb_width + mb_x - 1] {
                c += 1;
            }
            if self.cur_field {
                // Pure PAFF field picture: the top neighbour is two frame
                // MB rows up (FFmpeg decode_cabac_mb_skip,
                // `mb_xy - (mb_stride << FIELD_PICTURE)`), not the row of
                // the other field, which this slice never coded.
                if mb_y >= 2 && !self.mb_skip[(mb_y - 2) * self.mb_width + mb_x] {
                    c += 1;
                }
            } else if mb_y > 0 && !self.mb_skip[(mb_y - 1) * self.mb_width + mb_x] {
                c += 1;
            }
        }
        self.writer.encode_bin(&mut self.ctx[11 + c], skip);
        self.field_flag_after_skip(mb_x, mb_y, skip, field);
    }

    /// Code `mb_skip_flag` of a B macroblock (contexts 24-26). `field` is
    /// the pair's `mb_field_decoding_flag`, written after the flag when the
    /// syntax needs it.
    pub fn b_skip(&mut self, mb_x: usize, mb_y: usize, skip: bool, field: bool) {
        let mut c = 0usize;
        if self.mbaff {
            // Same pair-level, field-aware geometry as P (FFmpeg
            // h264_cabac.c:1336-1371).
            let (left, top) = mbaff_skip_neighbors(
                mb_x as u32,
                mb_y as u32,
                self.mb_width as u32,
                true,
                self.effective_field,
                &self.mb_field,
                &self.slice_table,
                0,
            );
            if let Some(li) = left
                && !self.mb_skip[li]
            {
                c += 1;
            }
            if let Some(ti) = top
                && !self.mb_skip[ti]
            {
                c += 1;
            }
        } else {
            if mb_x > 0 && !self.mb_skip[mb_y * self.mb_width + mb_x - 1] {
                c += 1;
            }
            if mb_y > 0 && !self.mb_skip[(mb_y - 1) * self.mb_width + mb_x] {
                c += 1;
            }
        }
        self.writer.encode_bin(&mut self.ctx[24 + c], skip);
        self.field_flag_after_skip(mb_x, mb_y, skip, field);
    }

    /// Neighbour context of the B `mb_type` first bin (H.264 9.3.3.1.1.4):
    /// count the neighbours that are neither direct nor skipped.
    fn b_type_ctx(&self, mb_x: usize, mb_y: usize) -> usize {
        // MBAFF neighbours follow the pair geometry of fill_decode_neighbors:
        // for a field macroblock the left entry may be the bottom MB of the
        // left pair and the top entry the previous field row.
        let (left, top) = if self.mbaff {
            let nb = compute_mbaff_neighbors(
                mb_x as u32,
                mb_y as u32,
                self.mb_width as u32,
                true,
                self.cur_field,
                &self.mb_field,
                &self.slice_table,
                0,
            );
            (nb.left_idx, nb.top_idx)
        } else {
            (
                (mb_x > 0).then(|| mb_y * self.mb_width + mb_x - 1),
                (mb_y > 0).then(|| (mb_y - 1) * self.mb_width + mb_x),
            )
        };
        let mut c = 0usize;
        if let Some(i) = left
            && !self.mb_direct[i]
            && !self.mb_skip[i]
        {
            c += 1;
        }
        if let Some(i) = top
            && !self.mb_direct[i]
            && !self.mb_skip[i]
        {
            c += 1;
        }
        c
    }

    /// Code `mb_type` B_Direct_16x16.
    pub fn b_direct_type(&mut self, mb_x: usize, mb_y: usize) {
        let c = self.b_type_ctx(mb_x, mb_y);
        self.writer.encode_bin(&mut self.ctx[27 + c], false);
    }

    /// Code a B-slice inter `mb_type` (H.264 Table 7-14, 1..=22) with the
    /// decoder's binarization (Table 9-34).
    pub fn b_inter_type(&mut self, mb_x: usize, mb_y: usize, mb_type: u32) {
        let c = self.b_type_ctx(mb_x, mb_y);
        self.writer.encode_bin(&mut self.ctx[27 + c], true);
        match mb_type {
            1 | 2 => {
                self.writer.encode_bin(&mut self.ctx[30], false);
                self.writer.encode_bin(&mut self.ctx[32], mb_type == 2);
            }
            _ => {
                self.writer.encode_bin(&mut self.ctx[30], true);
                // Four-bit code read as `bits` by the decoder.
                let bits = match mb_type {
                    22 => 15u32,
                    11 => 14,
                    3..=10 => mb_type - 3,
                    _ => (mb_type + 4) >> 1,
                };
                self.writer.encode_bin(&mut self.ctx[31], bits & 8 != 0);
                self.writer.encode_bin(&mut self.ctx[32], bits & 4 != 0);
                self.writer.encode_bin(&mut self.ctx[32], bits & 2 != 0);
                self.writer.encode_bin(&mut self.ctx[32], bits & 1 != 0);
                // mb_types 12..=21 carry one extra bit of the extended code.
                if (12..=21).contains(&mb_type) {
                    self.writer
                        .encode_bin(&mut self.ctx[32], (mb_type + 4) & 1 != 0);
                }
            }
        }
    }

    /// Code `mb_type` B_L0_16x16.
    pub fn b_l0_16x16(&mut self, mb_x: usize, mb_y: usize) {
        self.b_inter_type(mb_x, mb_y, 1);
    }

    /// Code `mb_type` B_Bi_16x16.
    pub fn b_bi_16x16(&mut self, mb_x: usize, mb_y: usize) {
        self.b_inter_type(mb_x, mb_y, 3);
    }

    /// Code one B `sub_mb_type` (H.264 Table 7-18, FFmpeg h264_cabac.c:1459).
    pub fn b_sub_mb_type(&mut self, sub_mb_type: u8) {
        if sub_mb_type == 0 {
            self.writer.encode_bin(&mut self.ctx[36], false);
            return;
        }
        self.writer.encode_bin(&mut self.ctx[36], true);
        if sub_mb_type <= 2 {
            self.writer.encode_bin(&mut self.ctx[37], false);
            self.writer.encode_bin(&mut self.ctx[39], sub_mb_type == 2);
            return;
        }
        self.writer.encode_bin(&mut self.ctx[37], true);
        match sub_mb_type {
            3..=6 => {
                self.writer.encode_bin(&mut self.ctx[38], false);
                let v = sub_mb_type - 3;
                self.writer.encode_bin(&mut self.ctx[39], v & 2 != 0);
                self.writer.encode_bin(&mut self.ctx[39], v & 1 != 0);
            }
            7..=10 => {
                self.writer.encode_bin(&mut self.ctx[38], true);
                self.writer.encode_bin(&mut self.ctx[39], false);
                let v = sub_mb_type - 7;
                self.writer.encode_bin(&mut self.ctx[39], v & 2 != 0);
                self.writer.encode_bin(&mut self.ctx[39], v & 1 != 0);
            }
            _ => {
                // 11 or 12: the 4x4 bi-prediction tail.
                self.writer.encode_bin(&mut self.ctx[38], true);
                self.writer.encode_bin(&mut self.ctx[39], true);
                self.writer.encode_bin(&mut self.ctx[39], sub_mb_type == 12);
            }
        }
    }

    /// Code the intra escape of the B `mb_type` binarization: the four-bit
    /// value 13 (1101) selects an intra macroblock.
    fn b_intra_escape(&mut self, mb_x: usize, mb_y: usize) {
        let c = self.b_type_ctx(mb_x, mb_y);
        self.writer.encode_bin(&mut self.ctx[27 + c], true);
        self.writer.encode_bin(&mut self.ctx[30], true);
        self.writer.encode_bin(&mut self.ctx[31], true);
        self.writer.encode_bin(&mut self.ctx[32], true);
        self.writer.encode_bin(&mut self.ctx[32], false);
        self.writer.encode_bin(&mut self.ctx[32], true);
    }

    /// Code a B-slice intra I_16x16 macroblock type.
    pub fn b_intra_16x16(
        &mut self,
        mb_x: usize,
        mb_y: usize,
        pred_mode: u8,
        chroma_cbp: u32,
        luma_cbp: bool,
    ) {
        self.b_intra_escape(mb_x, mb_y);
        self.intra_mb_type(mb_x, mb_y, 32, false, pred_mode, chroma_cbp, luma_cbp);
    }

    /// Code a B-slice I_NxN macroblock type (the I_4x4 vs I_16x16 bin; the
    /// 8x8 transform flag that follows distinguishes I_8x8).
    pub fn b_intra_nxn(&mut self, mb_x: usize, mb_y: usize) {
        self.b_intra_escape(mb_x, mb_y);
        self.writer.encode_bin(&mut self.ctx[32], false);
    }

    /// Code the intra/inter decision and the inter `mb_type` of a P slice.
    ///
    /// `mb_type` is the H.264 Table 7-13 value: 0 = P_L0_16x16,
    /// 1 = P_L0_L0_16x8, 2 = P_L0_L0_8x16, 3 = P_8x8. The binarization is the
    /// decoder's (Table 9-34): one bin for intra/inter, one for the
    /// 16x16/8x8 group, then one bin selecting within the group.
    pub fn p_inter_type(&mut self, mb_type: u32) {
        self.writer.encode_bin(&mut self.ctx[14], false); // inter
        match mb_type {
            0 | 3 => {
                self.writer.encode_bin(&mut self.ctx[15], false); // 16x16 or 8x8
                self.writer.encode_bin(&mut self.ctx[16], mb_type == 3);
            }
            _ => {
                self.writer.encode_bin(&mut self.ctx[15], true); // 16x8 or 8x16
                self.writer.encode_bin(&mut self.ctx[17], mb_type == 1); // 16x8 vs 8x16
            }
        }
    }

    /// Code the intra/inter decision of a P slice and the intra `mb_type`.
    pub fn p_intra(
        &mut self,
        mb_x: usize,
        mb_y: usize,
        pred_mode: u8,
        chroma_cbp: u32,
        luma_cbp: bool,
    ) {
        self.writer.encode_bin(&mut self.ctx[14], true); // intra
        self.intra_mb_type(mb_x, mb_y, 17, false, pred_mode, chroma_cbp, luma_cbp);
    }

    /// Neighbour context of the I_NxN/I_16x16 `mb_type` bin (H.264
    /// 9.3.3.1.1.3): count the neighbours signalled as I_16x16 or I_PCM.
    fn intra_mb_type_ctx(&self, mb_x: usize, mb_y: usize, intra_slice: bool) -> usize {
        if !intra_slice {
            return 0;
        }
        let mut c = 0usize;
        if mb_x > 0 && self.mb_intra16x16_or_pcm[mb_y * self.mb_width + mb_x - 1] {
            c += 1;
        }
        if let Some(top) = self.top_mb(mb_x, mb_y)
            && self.mb_intra16x16_or_pcm[top]
        {
            c += 1;
        }
        c
    }

    /// Code the I_NxN `mb_type` bin (0 selects I_4x4, or I_8x8 when the 8x8
    /// transform flag is set).
    pub fn intra_nxn(&mut self, mb_x: usize, mb_y: usize, ctx_base: usize, intra_slice: bool) {
        let c = self.intra_mb_type_ctx(mb_x, mb_y, intra_slice);
        self.writer.encode_bin(&mut self.ctx[ctx_base + c], false);
    }

    /// Code the intra/inter decision and I_NxN `mb_type` bin of a P slice.
    pub fn p_intra_nxn(&mut self) {
        self.writer.encode_bin(&mut self.ctx[14], true); // intra
        self.writer.encode_bin(&mut self.ctx[17], false); // I_4x4/I_8x8
    }

    /// Code one Intra_4x4/Intra_8x8 prediction mode (FFmpeg
    /// h264_cabac.c:1373-1385). `predicted` is the most probable mode.
    pub fn intra_pred_mode(&mut self, predicted: u8, mode: u8) {
        if mode == predicted {
            self.writer.encode_bin(&mut self.ctx[68], true);
            return;
        }
        self.writer.encode_bin(&mut self.ctx[68], false);
        let mut rem = if mode < predicted { mode } else { mode - 1 };
        for _ in 0..3 {
            self.writer.encode_bin(&mut self.ctx[69], rem & 1 != 0);
            rem >>= 1;
        }
    }

    /// Code `transform_size_8x8_flag` (context 399 + neighbour flags).
    pub fn transform_size(&mut self, neighbor_ts: usize, flag: bool) {
        self.writer
            .encode_bin(&mut self.ctx[399 + neighbor_ts], flag);
    }

    /// Code `mb_type` for an intra macroblock.
    ///
    /// `ctx_base` is 3 in I slices and 17 in P slices; `intra_slice` selects
    /// the neighbour-dependent context for the I_4x4 vs I_16x16 decision.
    #[allow(clippy::too_many_arguments)]
    pub fn intra_mb_type(
        &mut self,
        mb_x: usize,
        mb_y: usize,
        ctx_base: usize,
        intra_slice: bool,
        pred_mode: u8,
        chroma_cbp: u32,
        luma_cbp: bool,
    ) {
        let c = self.intra_mb_type_ctx(mb_x, mb_y, intra_slice);
        self.writer.encode_bin(&mut self.ctx[ctx_base + c], true); // not I_4x4
        self.writer.encode_terminate(false); // not I_PCM

        let intra_offset = usize::from(intra_slice);
        let s = ctx_base + if intra_slice { 3 } else { 1 };
        self.writer.encode_bin(&mut self.ctx[s], luma_cbp);
        self.writer.encode_bin(&mut self.ctx[s + 1], chroma_cbp > 0);
        if chroma_cbp > 0 {
            self.writer
                .encode_bin(&mut self.ctx[s + 1 + intra_offset], chroma_cbp == 2);
        }
        self.writer
            .encode_bin(&mut self.ctx[s + 2 + intra_offset], pred_mode & 2 != 0);
        self.writer
            .encode_bin(&mut self.ctx[s + 2 + 2 * intra_offset], pred_mode & 1 != 0);
    }

    /// Code the intra/inter decision and P_8x8 `mb_type` of a P slice.
    pub fn p_inter_8x8(&mut self) {
        self.writer.encode_bin(&mut self.ctx[14], false); // inter
        self.writer.encode_bin(&mut self.ctx[15], false); // 16x16 or 8x8
        self.writer.encode_bin(&mut self.ctx[16], true); // 8x8
    }

    /// Code one P `sub_mb_type` (H.264 Table 9-39, FFmpeg h264_cabac.c:1449-1458).
    pub fn p_sub_mb_type(&mut self, sub_mb_type: u8) {
        if sub_mb_type == 0 {
            self.writer.encode_bin(&mut self.ctx[21], true); // 8x8
            return;
        }
        self.writer.encode_bin(&mut self.ctx[21], false);
        if sub_mb_type == 1 {
            self.writer.encode_bin(&mut self.ctx[22], false); // 8x4
            return;
        }
        self.writer.encode_bin(&mut self.ctx[22], true);
        self.writer.encode_bin(&mut self.ctx[23], sub_mb_type == 2); // 4x8 vs 4x4
    }

    /// Code `intra_chroma_pred_mode`.
    pub fn chroma_pred_mode(&mut self, mb_x: usize, mb_y: usize, mode: u8) {
        let mut c = 0usize;
        if mb_x > 0 && self.chroma_pred_mode[mb_y * self.mb_width + mb_x - 1] != 0 {
            c += 1;
        }
        if let Some(top) = self.top_mb(mb_x, mb_y)
            && self.chroma_pred_mode[top] != 0
        {
            c += 1;
        }
        self.writer.encode_bin(&mut self.ctx[64 + c], mode != 0);
        if mode != 0 {
            self.writer.encode_bin(&mut self.ctx[67], mode != 1);
            if mode != 1 {
                self.writer.encode_bin(&mut self.ctx[67], mode == 3);
            }
        }
    }

    /// Code luma CBP of an inter macroblock.
    pub fn cbp_luma(&mut self, mb_x: usize, mb_y: usize, cbp_luma: u32, is_intra: bool) {
        let a = self.neighbor_cbp(mb_x, mb_y, -1, 0, is_intra);
        let b = self.neighbor_cbp(mb_x, mb_y, 0, -1, is_intra);
        let mut coded = 0u32;
        // Bit 0: left from bit 1 of a, top from bit 2 of b.
        let c = usize::from(a & 0x02 == 0) + 2 * usize::from(b & 0x04 == 0);
        let bin = cbp_luma & 1 != 0;
        self.writer.encode_bin(&mut self.ctx[73 + c], bin);
        coded |= u32::from(bin);
        // Bit 1: left from bit 0 of coded, top from bit 3 of b.
        let c = usize::from(coded & 0x01 == 0) + 2 * usize::from(b & 0x08 == 0);
        let bin = cbp_luma & 2 != 0;
        self.writer.encode_bin(&mut self.ctx[73 + c], bin);
        coded |= u32::from(bin) << 1;
        // Bit 2: left from bit 3 of a, top from bit 0 of coded.
        let c = usize::from(a & 0x08 == 0) + 2 * usize::from(coded & 0x01 == 0);
        let bin = cbp_luma & 4 != 0;
        self.writer.encode_bin(&mut self.ctx[73 + c], bin);
        coded |= u32::from(bin) << 2;
        // Bit 3: left from bit 2 of coded, top from bit 1 of coded.
        let c = usize::from(coded & 0x04 == 0) + 2 * usize::from(coded & 0x02 == 0);
        let bin = cbp_luma & 8 != 0;
        self.writer.encode_bin(&mut self.ctx[73 + c], bin);
    }

    /// Code chroma CBP of an inter macroblock.
    pub fn cbp_chroma(&mut self, mb_x: usize, mb_y: usize, cbp_chroma: u32, is_intra: bool) {
        let a = (self.neighbor_cbp(mb_x, mb_y, -1, 0, is_intra) >> 4) & 0x03;
        let b = (self.neighbor_cbp(mb_x, mb_y, 0, -1, is_intra) >> 4) & 0x03;

        let mut c = 0usize;
        if a > 0 {
            c += 1;
        }
        if b > 0 {
            c += 2;
        }
        self.writer
            .encode_bin(&mut self.ctx[77 + c], cbp_chroma > 0);
        if cbp_chroma == 0 {
            return;
        }
        let mut c = 4usize;
        if a == 2 {
            c += 1;
        }
        if b == 2 {
            c += 2;
        }
        self.writer
            .encode_bin(&mut self.ctx[77 + c], cbp_chroma == 2);
    }

    /// Initialize the MVD context cache for one inter macroblock, mirroring
    /// the decoder's `fill_decode_caches` (FFmpeg h264_mvpred.h:764-796):
    /// the left column comes from the left neighbour's right column, the top
    /// row from the top neighbour's bottom row, and intra neighbours
    /// contribute zeros.
    pub fn begin_inter_mb(&mut self, mb_x: usize, mb_y: usize) {
        self.mvd_cache = [[[0; 2]; 40]; 2];
        // Ref cache borders from the neighbours (FFmpeg h264_mvpred.h:764-796);
        // intra neighbours contribute LIST_NOT_USED.
        self.ref_cache = [[-1; 40]; 2];
        // MBAFF neighbour geometry and left-block remapping, exactly the
        // decoder's fill_decode_neighbors (FFmpeg h264_mvpred.h:487-574).
        // The encoder codes one slice per picture, so every neighbour is in
        // the current slice.
        let nb = compute_mbaff_neighbors(
            mb_x as u32,
            mb_y as u32,
            self.mb_width as u32,
            self.mbaff,
            self.cur_field,
            &self.mb_field,
            &self.slice_table,
            0,
        );
        const LEFT_BLOCK_ROWS: [[usize; 4]; 4] =
            [[0, 1, 2, 3], [2, 2, 3, 3], [0, 0, 1, 1], [0, 2, 0, 2]];
        let rows = LEFT_BLOCK_ROWS[(nb.left_block_option as usize) & 3];
        let left_idx = [nb.left_idx, nb.left_idx_bot.or(nb.left_idx)];
        for list in 0..2 {
            if let Some(ti) = nb.top_idx
                && !self.mb_intra[ti]
            {
                let r2 = self.ref_blocks[list][ti * 4 + 2];
                let r3 = self.ref_blocks[list][ti * 4 + 3];
                self.ref_cache[list][4] = r2;
                self.ref_cache[list][5] = r2;
                self.ref_cache[list][6] = r3;
                self.ref_cache[list][7] = r3;
                for col in 0..4 {
                    self.mvd_cache[list][4 + col] = self.mvd_blocks[list][ti * 16 + 12 + col];
                }
                if self.mbaff {
                    let top_field = self.mb_field[ti];
                    for col in 0..4 {
                        self.map_mbaff_neighbor(list, 4 + col, top_field);
                    }
                }
            }
            for half in 0..2usize {
                let Some(li) = left_idx[half] else { continue };
                if self.mb_intra[li] {
                    continue;
                }
                for row in 0..2usize {
                    let block_row = rows[half * 2 + row];
                    // scan8[0] - 1 is the left column, one cache row per block row.
                    let pos = 11 + (half * 2 + row) * 8;
                    self.ref_cache[list][pos] =
                        self.ref_blocks[list][li * 4 + 1 + (block_row & !1)];
                    self.mvd_cache[list][pos] = self.mvd_blocks[list][li * 16 + 3 + block_row * 4];
                    if self.mbaff {
                        let left_field = self.mb_field[li];
                        self.map_mbaff_neighbor(list, pos, left_field);
                    }
                }
            }
        }
    }

    /// MAP_F2F of one neighbour cache entry: crossing a field/frame boundary
    /// in MBAFF doubles or halves the reference index and rescales the
    /// vertical MV / MVD (FFmpeg h264_mvpred.h:919-938).
    fn map_mbaff_neighbor(&mut self, list: usize, pos: usize, neighbor_field: bool) {
        let ref_idx = &mut self.ref_cache[list][pos];
        if *ref_idx < 0 {
            return;
        }
        let mvd = &mut self.mvd_cache[list][pos];
        if self.cur_field && !neighbor_field {
            *ref_idx = ref_idx.wrapping_mul(2);
            mvd[1] >>= 1;
        } else if !self.cur_field && neighbor_field {
            *ref_idx = ref_idx.wrapping_div(2);
            mvd[1] = mvd[1].wrapping_shl(1);
        }
    }

    /// Code the `ref_idx` of one inter partition and fill its 8x8 region in
    /// the ref context cache (H.264 9.3.3.1.1.5, decoder
    /// `decode_cabac_mb_ref`). `(x4, y4, w4, h4)` is the partition in 4x4 luma
    /// blocks; the context counts left/top neighbours with a non-zero index.
    pub fn partition_ref(
        &mut self,
        list: usize,
        x4: usize,
        y4: usize,
        w4: usize,
        h4: usize,
        ref_idx: u8,
    ) {
        let pos = 12 + x4 + y4 * 8;
        let ref_a = i32::from(self.ref_cache[list][pos - 1]);
        let ref_b = i32::from(self.ref_cache[list][pos - 8]);
        let mut ctx = usize::from(ref_a > 0) + 2 * usize::from(ref_b > 0);
        let mut v = 0u32;
        while v < u32::from(ref_idx) {
            self.writer.encode_bin(&mut self.ctx[54 + ctx], true);
            v += 1;
            ctx = (ctx >> 2) + 4;
        }
        self.writer.encode_bin(&mut self.ctx[54 + ctx], false);
        for by in y4..y4 + h4 {
            for bx in x4..x4 + w4 {
                self.ref_cache[list][(1 + by) * 8 + 4 + bx] = ref_idx as i8;
            }
        }
    }

    /// Code the MVD of one inter partition and fill its blocks in the
    /// context cache (FFmpeg DECODE_CABAC_MB_MVD, h264_cabac.c:1543-1556).
    /// `(x4, y4, w4, h4)` is the partition in 4x4 luma blocks.
    pub fn partition_mvd(
        &mut self,
        list: usize,
        x4: usize,
        y4: usize,
        w4: usize,
        h4: usize,
        mvd: [i32; 2],
    ) {
        let pos = 12 + x4 + y4 * 8;
        let left = self.mvd_cache[list][pos - 1];
        let top = self.mvd_cache[list][pos - 8];
        let amvd = [
            i32::from(left[0]) + i32::from(top[0]),
            i32::from(left[1]) + i32::from(top[1]),
        ];
        let abs_x = self.mvd_component(40, amvd[0], mvd[0]);
        let abs_y = self.mvd_component(47, amvd[1], mvd[1]);
        let abs = [abs_x, abs_y];
        for by in y4..y4 + h4 {
            for bx in x4..x4 + w4 {
                self.mvd_cache[list][(1 + by) * 8 + 4 + bx] = abs;
            }
        }
    }

    /// Store the MVD context of a finished inter macroblock.
    pub fn end_inter_mb(&mut self, mb_x: usize, mb_y: usize) {
        let mb = mb_y * self.mb_width + mb_x;
        // Top-left 4x4 position of each 8x8 partition in the scan8 layout.
        const PART_POS: [usize; 4] = [12, 14, 28, 30];
        for list in 0..2 {
            for raster in 0..16 {
                self.mvd_blocks[list][mb * 16 + raster] =
                    self.mvd_cache[list][(1 + raster / 4) * 8 + 4 + raster % 4];
            }
            for (g, &pos) in PART_POS.iter().enumerate() {
                self.ref_blocks[list][mb * 4 + g] = self.ref_cache[list][pos];
            }
        }
    }

    /// Code one MVD component with its context (FFmpeg h264_cabac.c:1506),
    /// returning the absolute value for the neighbour cache (capped at 70).
    fn mvd_component(&mut self, ctx_base: usize, amvd: i32, value: i32) -> u8 {
        // amvd <= 2 -> +2, 3..=32 -> +1, >= 33 -> +0.
        let offset = (((amvd - 3) >> 31) + ((amvd - 33) >> 31) + 2) as usize;
        let abs = value.unsigned_abs();

        if abs == 0 {
            self.writer
                .encode_bin(&mut self.ctx[ctx_base + offset], false);
            return 0;
        }
        self.writer
            .encode_bin(&mut self.ctx[ctx_base + offset], true);

        let mut ctx = ctx_base + 3;
        let mut v = 1u32;
        while v < 9 && v < abs {
            self.writer.encode_bin(&mut self.ctx[ctx], true);
            if v < 4 {
                ctx += 1;
            }
            v += 1;
        }
        if v >= 9 {
            // Exp-Golomb suffix of (abs - 1): unary ones, zero, then low bits.
            let val = abs - 1;
            let j = 31 - val.leading_zeros() - 3;
            for _ in 0..j {
                self.writer.encode_bypass(true);
            }
            self.writer.encode_bypass(false);
            for k in (0..(j + 3)).rev() {
                self.writer.encode_bypass((val >> k) & 1 != 0);
            }
        } else {
            self.writer.encode_bin(&mut self.ctx[ctx], false);
        }
        self.writer.encode_bypass(value < 0);
        abs.min(70) as u8
    }

    /// Record the CABAC neighbour state of a finished macroblock.
    ///
    /// `abs_mvd` fills the MVD cache of every 4x4 block when given; partition
    /// coders that already stored per-partition values pass `None`.
    #[allow(clippy::too_many_arguments)]
    pub fn update_mb(
        &mut self,
        mb_x: usize,
        mb_y: usize,
        skip: bool,
        direct: bool,
        intra16x16_or_pcm: bool,
        intra: bool,
        chroma_pred: u8,
        cbp: u32,
    ) {
        let i = mb_y * self.mb_width + mb_x;
        self.mb_skip[i] = skip;
        self.mb_direct[i] = direct;
        self.mb_intra16x16_or_pcm[i] = intra16x16_or_pcm;
        self.mb_intra[i] = intra;
        self.chroma_pred_mode[i] = chroma_pred;
        self.cbp[i] = cbp;
        if skip {
            // The decoder resets last_qscale_diff on skipped macroblocks.
            self.last_delta = 0;
        }
        if skip || intra {
            // The decoder's MVD table holds zeros for skipped and intra
            // macroblocks (write_back_motion); neighbours only read it for
            // inter ones.
            for list in 0..2 {
                self.mvd_blocks[list][i * 16..(i + 1) * 16].fill([0; 2]);
            }
        }
        if skip {
            // The decoder's update_mvd_ref_skip: list 0 uses reference 0,
            // list 1 is unused.
            self.ref_blocks[0][i * 4..(i + 1) * 4].fill(0);
            self.ref_blocks[1][i * 4..(i + 1) * 4].fill(-1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fully skipped pair codes no `mb_field_decoding_flag`; the decoder
    /// keeps the last one (H.264 7.4.4), so the neighbour record must too.
    /// Otherwise the next pair derives its field-flag and skip contexts from
    /// a wrong neighbour and the CABAC stream desynchronizes.
    #[test]
    fn skipped_pair_keeps_the_effective_field_flag() {
        let mut slice = CabacSlice::new(2, 2, 26, false, 0);
        slice.set_mbaff(true);
        slice.set_cur_field(true);
        // First pair: coded, so its field flag is written.
        slice.p_skip(0, 0, false, true);
        slice.p_skip(0, 1, false, true);
        assert!(slice.effective_field);
        // Second pair: both macroblocks skipped, no flag coded.
        slice.p_skip(1, 0, true, true);
        slice.p_skip(1, 1, true, true);
        // mb_width is 2: index 1 is (x=1, y=0), index 3 is (x=1, y=1).
        assert!(slice.mb_field[1], "top row of the skipped pair");
        assert!(slice.mb_field[3], "bottom row of the skipped pair");
        assert!(slice.effective_field);
    }

    /// The running QP follows the deltas the CABAC writer emits: for a QP
    /// sequence that per-MB adaptation could produce, `last_qp` lands exactly
    /// on the requested QP and every delta stays in the H.264 7.4.5 range.
    #[test]
    fn qp_delta_tracks_the_running_qp() {
        let mut slice = CabacSlice::new(4, 4, 0, true, 0);
        let mut last = 0;
        // Every step is within -26..=25.
        for qp in [25, 0, 25, 50, 24, 49] {
            slice.qp_delta(qp);
            let delta = slice.last_qp - last;
            assert!(
                (crate::mb::MB_QP_DELTA_MIN..=crate::mb::MB_QP_DELTA_MAX).contains(&delta),
                "last {last} -> {qp}: delta {delta}"
            );
            last += delta;
            assert_eq!(slice.last_qp, qp);
            assert!((0..=51).contains(&last), "running QP {last}");
        }
    }
}
