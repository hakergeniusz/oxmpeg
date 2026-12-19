// Tile data: a full-frame partition tree of intra keyframe blocks.
//
// The frame is tiled as one tile of 64x64 superblocks in raster order. Each
// superblock is coded by `encode_sb`, the encoder-side mirror of dav1d's
// `decode_sb`:
//
// - when both halves fit in the frame, a partition symbol is coded; the
//   writer always picks `PARTITION_SPLIT` above 8x8 and `PARTITION_NONE` at
//   8x8, so every leaf is an 8x8 block;
// - when only one half fits (a frame edge), the boolean "split or H/V" symbol
//   is coded from the partition CDF and the writer always picks split, so the
//   tree keeps descending and never codes a block outside the frame;
// - when neither half fits, dav1d descends a partition level without coding
//   anything, and so does the writer.
//
// Every leaf is `skip = 1` with DC prediction for luma and chroma. `skip = 1`
// means no residual syntax is read, so the decoder reconstructs the DC
// prediction alone; DC over an all-128 neighbourhood is 128, which is why the
// decoded picture is uniform mid-grey regardless of the source pixels.
//
// The entropy coder state (and, with CDF adaptation enabled in the frame
// header, every adapted CDF) is shared by all blocks of the tile, so the
// above/left context arrays are threaded through the whole frame exactly like
// dav1d's `BlockContext` (`f.a[t.a]` per 128px column, `t.l` per superblock
// row).
//
// LGPL-2.1-or-later, same as FFmpeg.

use crate::cdf::{
    AL_PART_CTX, DC_PRED, INTRA_MODE_CONTEXT, KF_Y_MODE_DC, PARTITION_8, PARTITION_16,
    PARTITION_32, PARTITION_64, PARTITION_NONE, PARTITION_SPLIT, SKIP, UV_MODE_DC_CFL,
};
use crate::symbol::SymbolEncoder;

/// Partition level of the 64x64 superblock root; `16 >> level` is half the
/// block size in 4x4 units, matching dav1d's `BlockLevel` numbering (64x64 is
/// level 1, 8x8 is level 4).
const LEVEL_64: usize = 1;
/// Deepest partition level: 8x8.
const LEVEL_8: usize = 4;

/// Whether the partition tree can code a frame of this size.
///
/// Any non-zero size works; the limit is the single-tile frame header, which
/// needs `sbw <= 64`, `sbh <= 64` and an area of at most 2304 superblocks to
/// stay at one tile without coding a tile log2 increment.
pub(crate) fn dimensions_supported(width: u32, height: u32) -> bool {
    if width == 0 || height == 0 {
        return false;
    }
    let sbw = width.div_ceil(64) as u64;
    let sbh = height.div_ceil(64) as u64;
    sbw <= 64 && sbh <= 64 && sbw * sbh <= 2304
}

/// CDF state shared by every block of the tile, mirroring the decoder's
/// `CdfModeContext` entries that this syntax actually reads.
#[derive(Clone)]
struct Cdfs {
    partition_64: [[u16; 10]; 4],
    partition_32: [[u16; 10]; 4],
    partition_16: [[u16; 10]; 4],
    partition_8: [u16; 4],
    skip: [[u16; 2]; 3],
    kf_y_mode_dc: [u16; 13],
    uv_mode_cfl: [u16; 14],
}

impl Default for Cdfs {
    fn default() -> Self {
        Self {
            partition_64: PARTITION_64,
            partition_32: PARTITION_32,
            partition_16: PARTITION_16,
            partition_8: PARTITION_8,
            skip: SKIP,
            kf_y_mode_dc: KF_Y_MODE_DC,
            uv_mode_cfl: UV_MODE_DC_CFL,
        }
    }
}

/// The partition CDF for one level and context, in stored form.
fn partition_cdf(cdfs: &Cdfs, level: usize, ctx: usize) -> &[u16] {
    match level {
        LEVEL_64 => &cdfs.partition_64[ctx],
        2 => &cdfs.partition_32[ctx],
        3 => &cdfs.partition_16[ctx],
        _ => {
            debug_assert_eq!(ctx, 0, "8x8 partition context is always 0");
            &cdfs.partition_8
        }
    }
}

/// Mutable access to the same table, for adaptive updates.
fn partition_cdf_mut(cdfs: &mut Cdfs, level: usize, ctx: usize) -> &mut [u16] {
    match level {
        LEVEL_64 => &mut cdfs.partition_64[ctx],
        2 => &mut cdfs.partition_32[ctx],
        3 => &mut cdfs.partition_16[ctx],
        _ => {
            debug_assert_eq!(ctx, 0, "8x8 partition context is always 0");
            &mut cdfs.partition_8
        }
    }
}

/// dav1d's `gather_top_partition_prob`: the probability mass of all partition
/// types that continue splitting along the top edge, folded into one boolean.
fn gather_top(cdf: &[u16], level: usize) -> u16 {
    // Indices are the specification's partition enum: V = 2, Split = 3,
    // LeftSplit = 6, RightSplit = 7, V4 = 9.
    debug_assert!(level >= LEVEL_64, "not the 128x128 root");
    // `in[V - 1] - in[TopSplit] + in[LeftSplit - 1] + in[V4 - 1] - in[RightSplit]`
    let mut out = cdf[1] as i32 - cdf[4] as i32;
    out += cdf[5] as i32;
    out += cdf[8] as i32 - cdf[7] as i32;
    out as u16
}

/// dav1d's `gather_left_partition_prob`.
fn gather_left(cdf: &[u16], level: usize) -> u16 {
    // Indices: H = 1, Split = 3, LeftSplit = 6, H4 = 8.
    debug_assert!(level >= LEVEL_64, "not the 128x128 root");
    let mut out = cdf[0] as i32 - cdf[1] as i32;
    out += cdf[2] as i32 - cdf[6] as i32;
    out += cdf[7] as i32 - cdf[8] as i32;
    out as u16
}

/// Entropy-coded tile segment for a full keyframe.
pub(crate) fn encode_keyframe_tile(width: u32, height: u32) -> Vec<u8> {
    let mut writer = TileWriter::new(width, height);
    writer.encode_frame();
    writer.enc.finish()
}

/// The partition tree writer and its neighbour context state.
struct TileWriter {
    enc: SymbolEncoder,
    cdf: Cdfs,
    /// Frame width in 4x4 units, rounded up to 8 pixels: dav1d's `f.bw`.
    bw4: usize,
    /// Frame height in 4x4 units, rounded up to 8 pixels: dav1d's `f.bh`.
    bh4: usize,
    /// Above partition context, one entry per 8x8 column (dav1d `f.a[].partition`).
    part_above: Vec<u8>,
    /// Left partition context for the current superblock row (`t.l.partition`).
    part_left: [u8; 16],
    /// Above skip context, one entry per 4x4 column.
    skip_above: Vec<u8>,
    /// Left skip context for the current superblock row.
    skip_left: [u8; 32],
    /// Above luma mode context, one entry per 4x4 column.
    mode_above: Vec<u8>,
    /// Left luma mode context for the current superblock row.
    mode_left: [u8; 32],
}

impl TileWriter {
    fn new(width: u32, height: u32) -> Self {
        let bw4 = (((width + 7) >> 3) << 1) as usize;
        let bh4 = (((height + 7) >> 3) << 1) as usize;
        Self {
            enc: SymbolEncoder::new(),
            cdf: Cdfs::default(),
            bw4,
            bh4,
            part_above: vec![0; bw4 / 2 + 16],
            part_left: [0; 16],
            skip_above: vec![0; bw4 + 32],
            skip_left: [0; 32],
            mode_above: vec![0; bw4 + 32],
            mode_left: [0; 32],
        }
    }

    /// Code every superblock in raster order.
    fn encode_frame(&mut self) {
        let sb_cols = self.bw4.div_ceil(16);
        let sb_rows = self.bh4.div_ceil(16);
        for sby in 0..sb_rows {
            // dav1d resets the left context and keeps the above context.
            self.part_left.fill(0);
            self.skip_left.fill(0);
            self.mode_left.fill(0);
            for sbx in 0..sb_cols {
                self.encode_sb(LEVEL_64, sbx * 16, sby * 16);
            }
        }
    }

    /// Encoder-side `decode_sb` at `(x4, y4)` (4x4 units).
    fn encode_sb(&mut self, level: usize, x4: usize, y4: usize) {
        let hsz = 16 >> level;
        let have_h = self.bw4 > x4 + hsz;
        let have_v = self.bh4 > y4 + hsz;
        if !have_h && !have_v {
            // dav1d descends one level without reading a symbol.
            debug_assert!(level < LEVEL_8);
            self.encode_sb(level + 1, x4, y4);
            return;
        }
        let ctx = self.partition_ctx(level, x4, y4);
        if have_h && have_v {
            let partition = if level < LEVEL_8 {
                PARTITION_SPLIT
            } else {
                PARTITION_NONE
            };
            let cdf = partition_cdf_mut(&mut self.cdf, level, ctx);
            self.enc.symbol_with_update(partition, cdf);
            if partition == PARTITION_SPLIT {
                let next = level + 1;
                self.encode_sb(next, x4, y4);
                self.encode_sb(next, x4 + hsz, y4);
                self.encode_sb(next, x4, y4 + hsz);
                self.encode_sb(next, x4 + hsz, y4 + hsz);
            } else {
                self.update_partition_ctx(level, x4, y4, PARTITION_NONE);
                self.code_block_8x8(x4, y4);
            }
        } else if have_h {
            // Only the right half fits: dav1d reads split-or-HORZ.
            debug_assert!(level < LEVEL_8);
            let prob = gather_top(partition_cdf(&self.cdf, level, ctx), level);
            // Symbol 1 is SPLIT; the boolean path never adapts the CDF.
            self.enc.symbol(1, &[prob, 0]);
            let next = level + 1;
            self.encode_sb(next, x4, y4);
            self.encode_sb(next, x4 + hsz, y4);
        } else {
            // Only the bottom half fits: dav1d reads split-or-VERT.
            debug_assert!(level < LEVEL_8);
            let prob = gather_left(partition_cdf(&self.cdf, level, ctx), level);
            self.enc.symbol(1, &[prob, 0]);
            let next = level + 1;
            self.encode_sb(next, x4, y4);
            self.encode_sb(next, x4, y4 + hsz);
        }
    }

    /// dav1d's `get_partition_ctx` over the above/left partition contexts.
    fn partition_ctx(&self, level: usize, x4: usize, y4: usize) -> usize {
        let shift = 4 - level;
        let above = (self.part_above[x4 / 2] >> shift) & 1;
        let left = (self.part_left[(y4 & 31) >> 1] >> shift) & 1;
        (above + 2 * left) as usize
    }

    /// Mirror of dav1d's partition context update at the end of `decode_sb`.
    fn update_partition_ctx(&mut self, level: usize, x4: usize, y4: usize, partition: usize) {
        let hsz = 16 >> level;
        let above = AL_PART_CTX[0][level - 1][partition];
        let left = AL_PART_CTX[1][level - 1][partition];
        for slot in &mut self.part_above[x4 / 2..x4 / 2 + hsz] {
            *slot = above;
        }
        let y8 = (y4 & 31) >> 1;
        for slot in &mut self.part_left[y8..y8 + hsz] {
            *slot = left;
        }
    }

    /// Code one 8x8 intra block: skip, DC luma mode and DC chroma mode.
    ///
    /// The tree only produces 8x8 leaves: at 8x8 both halves always fit
    /// (positions are 8-pixel aligned and inside the rounded-up frame), so
    /// the 8x8 partition is always `PARTITION_NONE`.
    fn code_block_8x8(&mut self, x4: usize, y4: usize) {
        let by4 = y4 & 31;
        // skip_cdf[above + left]
        let skip_ctx = self.skip_above[x4] as usize + self.skip_left[by4] as usize;
        self.enc.symbol_with_update(1, &mut self.cdf.skip[skip_ctx]);
        // kf_y_mode_cdf[above mode ctx][left mode ctx]; every block is DC.
        let above_ctx = INTRA_MODE_CONTEXT[self.mode_above[x4] as usize] as usize;
        let left_ctx = INTRA_MODE_CONTEXT[self.mode_left[by4] as usize] as usize;
        debug_assert_eq!((above_ctx, left_ctx), (0, 0));
        self.enc
            .symbol_with_update(DC_PRED, &mut self.cdf.kf_y_mode_dc);
        // 8x8 in 4:2:0 always has chroma, and its chroma block is 4x4
        // (cbw4 == cbh4 == 1), so lossless CFL is allowed: this is
        // uv_mode_cdf[1][DC_PRED] with 14 symbols.
        self.enc
            .symbol_with_update(DC_PRED, &mut self.cdf.uv_mode_cfl);
        // Context updates for the next blocks, as in decode_b: an 8x8 block
        // spans bw4 = bh4 = 2 entries in the above and left arrays.
        for slot in &mut self.skip_above[x4..x4 + 2] {
            *slot = 1;
        }
        for slot in &mut self.skip_left[by4..by4 + 2] {
            *slot = 1;
        }
        for slot in &mut self.mode_above[x4..x4 + 2] {
            *slot = DC_PRED as u8;
        }
        for slot in &mut self.mode_left[by4..by4 + 2] {
            *slot = DC_PRED as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cdf::UV_MODE_DC_NO_CFL;
    use crate::symbol::update_cdf;
    /// Minimal dav1d-style decoder, used to check the tile symbol sequence
    /// independently of the external rav1d round trip.
    struct Dec {
        data: Vec<u8>,
        pos: usize,
        dif: u64,
        rng: u32,
        cnt: i32,
    }

    impl Dec {
        fn new(data: &[u8]) -> Self {
            let mut d = Self {
                data: data.to_vec(),
                pos: 0,
                dif: 0,
                rng: 0x8000,
                cnt: -15,
            };
            d.refill();
            d
        }

        fn refill(&mut self) {
            let mut c = 64 - 24 - self.cnt;
            loop {
                if self.pos >= self.data.len() {
                    self.dif |= !(!0xffu64 << c);
                    break;
                }
                self.dif |= ((self.data[self.pos] ^ 0xff) as u64) << c;
                self.pos += 1;
                c -= 8;
                if c < 0 {
                    break;
                }
            }
            self.cnt = 64 - 24 - c;
        }

        fn norm(&mut self, dif: u64, rng: u32) {
            let d = 15 ^ (31 ^ rng.leading_zeros()) as i32;
            let cnt = self.cnt;
            self.dif = dif << d;
            self.rng = rng << d;
            self.cnt = cnt - d;
            if (cnt as u32) < d as u32 {
                self.refill();
            }
        }

        fn symbol(&mut self, cdf: &[u16]) -> usize {
            let n_symbols = cdf.len() - 1;
            let c = (self.dif >> (64 - 16)) as u32;
            let r = self.rng >> 8;
            let mut u;
            let mut v = self.rng;
            let mut val = 0;
            loop {
                u = v;
                v = r * ((cdf[val] >> 6) as u32);
                v >>= 1;
                v += 4 * (n_symbols as u32 - val as u32);
                if !(c < v) {
                    break;
                }
                val += 1;
            }
            self.norm(self.dif.wrapping_sub((v as u64) << 48), u - v);
            val
        }
    }

    #[test]
    fn dimensions() {
        assert!(dimensions_supported(128, 96));
        assert!(dimensions_supported(64, 64));
        assert!(dimensions_supported(33, 64));
        assert!(dimensions_supported(1, 1));
        assert!(dimensions_supported(4096, 2304));
        assert!(!dimensions_supported(0, 64));
        assert!(!dimensions_supported(64, 0));
        assert!(!dimensions_supported(4097, 64));
        assert!(!dimensions_supported(4096, 4096));
    }

    /// The first four symbols of an aom-encoded 64x64 grey lossless tile are
    /// PARTITION_NONE, skip = 0, SMOOTH_PRED, VERT_PRED.
    #[test]
    fn decodes_libaom_reference_tile_prefix() {
        let tile = [0x7d, 0xf7, 0xff, 0xff];
        let mut dec = Dec::new(&tile);
        assert_eq!(dec.symbol(&PARTITION_64[0]), PARTITION_NONE);
        assert_eq!(dec.symbol(&SKIP[0]), 0);
        assert_eq!(dec.symbol(&KF_Y_MODE_DC), 9); // SMOOTH_PRED
        assert_eq!(dec.symbol(&UV_MODE_DC_NO_CFL), 1); // VERT_PRED
    }

    /// A short adaptive sequence must round trip through the range coder.
    #[test]
    fn adaptive_symbols_stay_in_sync() {
        let mut cdf = PARTITION_64[0];
        let symbols = [0usize, 3, 1, 2, 0, 0, 4];
        let mut enc = SymbolEncoder::new();
        for &s in &symbols {
            enc.symbol_with_update(s, &mut cdf);
        }
        let bytes = enc.finish();

        let mut cdf = PARTITION_64[0];
        let mut dec = Dec::new(&bytes);
        for &s in &symbols {
            assert_eq!(dec.symbol(&cdf), s);
            update_cdf(&mut cdf, s);
        }
    }
}
