// Default CDF tables needed by the keyframe tile writer.
//
// Values come from the AV1 specification's default CDF tables (the same
// numbers rav1d ships in `cdf.rs`), stored the way the symbol coder consumes
// them: `stored = (32768 - spec) & 0x7fff`, in descending order, with a
// trailing adaptation count slot (see `symbol::update_cdf`). The spec values
// are kept here and inverted at compile time so every table can be checked
// against the specification text directly.
//
// Only the tables the M3 syntax actually reads are included: the keyframe
// intra mode CDF for the DC context, the chroma mode CDF for DC luma (with and
// without CFL), the skip CDF, and the partition CDFs for the 64/32/16/8 levels
// of a 64x64-superblock partition tree.
//
// LGPL-2.1-or-later, same as FFmpeg.

/// Invert one spec-domain probability into the stored CDF form.
pub(crate) const fn invert(p: u16) -> u16 {
    (32768 - p) & 0x7fff
}

/// Build a stored CDF (inverted thresholds, then count 0) from spec values.
///
/// A macro rather than a `const fn` because stable Rust cannot use a const
/// generic parameter in the length expression `N + 1` of the return type; the
/// trailing zero is the adaptation count slot and the array length comes from
/// the declared type of each table.
macro_rules! cdf {
    ($($p:expr),* $(,)?) => {
        [$(invert($p)),*, 0]
    };
}

/// Intra prediction mode `DC_PRED`, the first entry of the mode enum.
pub(crate) const DC_PRED: usize = 0;

/// Partition types in the specification's order (`partition` enum).
pub(crate) const PARTITION_NONE: usize = 0;
/// `PARTITION_SPLIT`: four quadrants.
pub(crate) const PARTITION_SPLIT: usize = 3;

/// `partition_cdf[BLOCK_64X64][ctx]`, 10 symbols.
/// Spec ctx 0: 20137, 21547, 23078, 29566, 29837, 30261, 30524, 30892, 31724.
pub(crate) const PARTITION_64: [[u16; 10]; 4] = [
    cdf!(
        20137, 21547, 23078, 29566, 29837, 30261, 30524, 30892, 31724,
    ),
    cdf!(6732, 7490, 9497, 27944, 28250, 28515, 28969, 29630, 30104),
    cdf!(5945, 7663, 8348, 28683, 29117, 29749, 30064, 30298, 32238),
    cdf!(870, 1212, 1487, 31198, 31394, 31574, 31743, 31881, 32332),
];

/// `partition_cdf[BLOCK_32X32][ctx]`, 10 symbols.
pub(crate) const PARTITION_32: [[u16; 10]; 4] = [
    cdf!(
        18462, 20920, 23124, 27647, 28227, 29049, 29519, 30178, 31544,
    ),
    cdf!(7689, 9060, 12056, 24992, 25660, 26182, 26951, 28041, 29052),
    cdf!(6015, 9009, 10062, 24544, 25409, 26545, 27071, 27526, 32047),
    cdf!(1394, 2208, 2796, 28614, 29061, 29466, 29840, 30185, 31899),
];

/// `partition_cdf[BLOCK_16X16][ctx]`, 10 symbols.
pub(crate) const PARTITION_16: [[u16; 10]; 4] = [
    cdf!(
        15597, 20929, 24571, 26706, 27664, 28821, 29601, 30571, 31902,
    ),
    cdf!(7925, 11043, 16785, 22470, 23971, 25043, 26651, 28701, 29834),
    cdf!(5414, 13269, 15111, 20488, 22360, 24500, 25537, 26336, 32117),
    cdf!(2662, 6362, 8614, 20860, 23053, 24778, 26436, 27829, 31171),
];

/// `partition_cdf[BLOCK_8X8][0]`, 4 symbols.
/// Context 0 is the only reachable context: the tree below a split never
/// leaves 8x8-sized partition records behind.
/// Spec: 19132, 25510, 30392.
pub(crate) const PARTITION_8: [u16; 4] = cdf!(19132, 25510, 30392);

/// `skip_cdf[ctx]`, 2 symbols. Spec: 31671, 16515, 4576.
pub(crate) const SKIP: [[u16; 2]; 3] = [cdf!(31671), cdf!(16515), cdf!(4576)];

/// `kf_y_mode_cdf[0][0]` (above DC, left DC), 13 symbols.
/// Spec: 15588, 17027, 19338, 20218, 20682, 21110, 21825, 23244, 24189,
///       28165, 29093, 30466.
pub(crate) const KF_Y_MODE_DC: [u16; 13] = cdf!(
    15588, 17027, 19338, 20218, 20682, 21110, 21825, 23244, 24189, 28165, 29093, 30466,
);

/// `uv_mode_cdf[0][DC_PRED]` with CFL disallowed, 13 symbols.
///
/// Only the libaom reference-tile test reads this table (the tile writer's
/// leaves are all 8x8, where lossless 4:2:0 allows CFL).
/// Spec: 22631, 24152, 25378, 25661, 25986, 26520, 27055, 27923, 28244,
///       30059, 30941, 31961.
#[cfg(test)]
pub(crate) const UV_MODE_DC_NO_CFL: [u16; 13] = cdf!(
    22631, 24152, 25378, 25661, 25986, 26520, 27055, 27923, 28244, 30059, 30941, 31961,
);

/// `uv_mode_cdf[1][DC_PRED]` with CFL allowed, 14 symbols.
/// Spec: 10407, 11208, 12900, 13181, 13823, 14175, 14899, 15656, 15986,
///       20086, 20995, 22455, 24212.
pub(crate) const UV_MODE_DC_CFL: [u16; 14] = cdf!(
    10407, 11208, 12900, 13181, 13823, 14175, 14899, 15656, 15986, 20086, 20995, 22455, 24212,
);

/// dav1d's `intra_mode_context`: maps a luma mode to its kf_y_mode context.
pub(crate) const INTRA_MODE_CONTEXT: [u8; 13] = [0, 1, 2, 3, 4, 4, 4, 4, 3, 0, 1, 2, 0];

/// dav1d's `al_part_ctx` for partition levels 64/32/16/8, indexed
/// `[dir][level - 1][partition]`; dir 0 is above, 1 is left.
///
/// A set bit `(4 - level)` records that the neighbour was partitioned at that
/// level; `get_partition_ctx` reads exactly that bit.
pub(crate) const AL_PART_CTX: [[[u8; 10]; 4]; 2] = [
    [
        [0x10, 0x10, 0x18, 0xff, 0x10, 0x18, 0x18, 0x18, 0x10, 0x1c],
        [0x18, 0x18, 0x1c, 0xff, 0x18, 0x1c, 0x1c, 0x1c, 0x18, 0x1e],
        [0x1c, 0x1c, 0x1e, 0xff, 0x1c, 0x1e, 0x1e, 0x1e, 0x1c, 0x1f],
        [0x1e, 0x1e, 0x1f, 0x1f, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff],
    ],
    [
        [0x10, 0x18, 0x10, 0xff, 0x18, 0x18, 0x10, 0x18, 0x1c, 0x10],
        [0x18, 0x1c, 0x18, 0xff, 0x1c, 0x1c, 0x18, 0x1c, 0x1e, 0x18],
        [0x1c, 0x1e, 0x1c, 0xff, 0x1e, 0x1e, 0x1c, 0x1e, 0x1f, 0x1c],
        [0x1e, 0x1f, 0x1e, 0x1f, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff],
    ],
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Every table must be strictly descending (a valid inverted CDF) up to
    /// the count slot, which starts at zero.
    #[test]
    fn tables_are_valid_descending_cdfs() {
        fn check(table: &[u16]) {
            assert_eq!(*table.last().unwrap(), 0, "count slot starts at zero");
            let values = &table[..table.len() - 1];
            assert!(values[0] < 32768);
            assert!(values.windows(2).all(|w| w[0] > w[1]), "{values:?}");
        }
        for table in &PARTITION_64 {
            check(table);
        }
        for table in &PARTITION_32 {
            check(table);
        }
        for table in &PARTITION_16 {
            check(table);
        }
        check(&PARTITION_8);
        for table in &SKIP {
            check(table);
        }
        check(&KF_Y_MODE_DC);
        check(&UV_MODE_DC_NO_CFL);
        check(&UV_MODE_DC_CFL);
    }

    /// The inversion convention is `stored = 32768 - spec`.
    #[test]
    fn inversion_matches_spec_values() {
        assert_eq!(PARTITION_64[0][0], 32768 - 20137);
        assert_eq!(PARTITION_8[0], 32768 - 19132);
        assert_eq!(SKIP[0][0], 32768 - 31671);
        assert_eq!(KF_Y_MODE_DC[0], 32768 - 15588);
        assert_eq!(UV_MODE_DC_NO_CFL[0], 32768 - 22631);
        assert_eq!(UV_MODE_DC_CFL[0], 32768 - 10407);
    }

    #[test]
    fn intra_mode_context_is_dav1d() {
        assert_eq!(INTRA_MODE_CONTEXT[DC_PRED], 0);
        assert_eq!(INTRA_MODE_CONTEXT.len(), 13);
    }
}
