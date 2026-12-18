// Tile data for the M1 keyframe.
//
// One 64x64 superblock covers a frame no larger than 64x64 in each dimension:
// the block is `PARTITION_NONE`, `skip = 1`, and DC intra prediction for both
// luma and chroma, so a decoder reconstructs a uniform mid-grey frame without
// reading any residual. The symbol order mirrors dav1d's `decode_sb` and
// `decode_b` (the reference decoder `oxmpeg-rav1d` wraps), which follow the
// AV1 specification's decode process in 5.11.
//
// With `disable_cdf_update = 1` in the frame header, every symbol uses the
// default CDF unchanged, so no adaptation state has to be tracked.
//
// LGPL-2.1-or-later, same as FFmpeg.

use crate::cdf::{
    DC_PRED, KF_Y_MODE_CTX_00, PARTITION_64X64_CTX0, PARTITION_NONE, SKIP_CTX0,
    UV_MODE_CFL_DISALLOWED_DC,
};
use crate::symbol::SymbolEncoder;

/// Whether M1 can code a frame of this size.
///
/// M1 needs the single 64x64 superblock to be splittable in both directions at
/// the top partition level (so exactly one partition symbol is read, and
/// `PARTITION_NONE` is legal); that holds for dimensions in `33..=64`. Other
/// sizes take dav1d's one-direction or recursive partition paths, which M1
/// does not implement.
pub(crate) fn dimensions_supported(width: u32, height: u32) -> bool {
    (33..=64).contains(&width) && (33..=64).contains(&height)
}

/// Entropy-coded tile segment for the single-superblock keyframe.
pub(crate) fn encode_keyframe_tile() -> Vec<u8> {
    let mut enc = SymbolEncoder::new();
    // decode_sb at BL_64X64: has_rows && has_cols, context 0 (all neighbour
    // partition contexts start at zero).
    enc.symbol(PARTITION_NONE, &PARTITION_64X64_CTX0);
    // decode_b: skip flag, context 0 (no above/left skip contexts yet).
    // skip = 1 means no residual and no coefficient syntax follows.
    enc.symbol(1, &SKIP_CTX0);
    // Intra luma mode, kf_y_mode_cdf[above = DC][left = DC].
    enc.symbol(DC_PRED, &KF_Y_MODE_CTX_00);
    // Intra chroma mode; CFL is disallowed for 64x64 blocks, so the CDF has
    // 13 symbols and uv_mode_cdf[0][DC_PRED] is used.
    enc.symbol(DC_PRED, &UV_MODE_CFL_DISALLOWED_DC);
    enc.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cdf::{
        KF_Y_MODE_CTX_00, PARTITION_64X64_CTX0, SKIP_CTX0, UV_MODE_CFL_DISALLOWED_DC,
    };
    use crate::symbol::{SymbolEncoder, update_cdf};

    /// Minimal dav1d-style decoder, duplicated from `symbol`'s tests so this
    /// module can check the tile symbol sequence independently.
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
    fn tile_decodes_to_the_intended_symbols() {
        let tile = encode_keyframe_tile();
        let mut dec = Dec::new(&tile);
        assert_eq!(dec.symbol(&PARTITION_64X64_CTX0), PARTITION_NONE);
        assert_eq!(dec.symbol(&SKIP_CTX0), 1);
        assert_eq!(dec.symbol(&KF_Y_MODE_CTX_00), DC_PRED);
        assert_eq!(dec.symbol(&UV_MODE_CFL_DISALLOWED_DC), DC_PRED);
    }

    /// The exact tile bytes are a regression pin: the stream was verified to
    /// decode with dav1d 1.5, libaom and FFmpeg.
    #[test]
    fn tile_bytes_are_pinned() {
        assert_eq!(encode_keyframe_tile(), vec![0x98, 0x80]);
    }

    /// Anchor the stored-CDF convention against a real libaom keyframe: the
    /// first four symbols of the tile of an aom-encoded 64x64 grey lossless
    /// frame are PARTITION_NONE, skip = 0, SMOOTH_PRED, VERT_PRED.
    #[test]
    fn decodes_libaom_reference_tile_prefix() {
        let tile = [0x7d, 0xf7, 0xff, 0xff];
        let mut dec = Dec::new(&tile);
        assert_eq!(dec.symbol(&PARTITION_64X64_CTX0), PARTITION_NONE);
        assert_eq!(dec.symbol(&SKIP_CTX0), 0);
        assert_eq!(dec.symbol(&KF_Y_MODE_CTX_00), 9); // SMOOTH_PRED
        assert_eq!(dec.symbol(&UV_MODE_CFL_DISALLOWED_DC), 1); // VERT_PRED
    }

    #[test]
    fn dimensions() {
        assert!(dimensions_supported(64, 64));
        assert!(dimensions_supported(33, 64));
        assert!(dimensions_supported(64, 33));
        assert!(!dimensions_supported(32, 64));
        assert!(!dimensions_supported(64, 32));
        assert!(!dimensions_supported(0, 64));
        assert!(!dimensions_supported(65, 64));
    }

    /// Adaptation keeps the encoder/decoder CDF states in sync even though M1
    /// disables it: a short adaptive sequence must round trip.
    #[test]
    fn adaptive_symbols_stay_in_sync() {
        let mut cdf = PARTITION_64X64_CTX0;
        let symbols = [0usize, 3, 1, 2, 0, 0, 4];
        let mut enc = SymbolEncoder::new();
        for &s in &symbols {
            enc.symbol_with_update(s, &mut cdf);
        }
        let bytes = enc.finish();

        let mut cdf = PARTITION_64X64_CTX0;
        let mut dec = Dec::new(&bytes);
        for &s in &symbols {
            assert_eq!(dec.symbol(&cdf), s);
            update_cdf(&mut cdf, s);
        }
    }
}
