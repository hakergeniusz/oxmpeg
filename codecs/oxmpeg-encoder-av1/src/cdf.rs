// Default CDF tables needed by the M1 keyframe.
//
// Values come from the AV1 specification's default CDF tables (also shipped
// as `cdf.c` in dav1d/rav1d), stored the way the symbol coder consumes them:
// `stored = 32768 - spec`, in descending order, with a trailing adaptation
// count slot. The spec values are quoted above each table so they can be
// checked against the specification.
//
// LGPL-2.1-or-later, same as FFmpeg.

/// `partition_cdf[BLOCK_64X64][0]`, 10 symbols.
/// Spec: 20137, 21547, 23078, 29566, 29837, 30261, 30524, 30892, 31724.
pub(crate) const PARTITION_64X64_CTX0: [u16; 10] =
    [12631, 11221, 9690, 3202, 2931, 2507, 2244, 1876, 1044, 0];

/// `skip_cdf[0]`, 2 symbols.
/// Spec: 31671.
pub(crate) const SKIP_CTX0: [u16; 2] = [1097, 0];

/// `kf_y_mode_cdf[0][0]`, 13 symbols.
/// Spec: 15588, 17027, 19338, 20218, 20682, 21110, 21825, 23244, 24189,
///       28165, 29093, 30466.
pub(crate) const KF_Y_MODE_CTX_00: [u16; 13] = [
    17180, 15741, 13430, 12550, 12086, 11658, 10943, 9524, 8579, 4603, 3675, 2302, 0,
];

/// `uv_mode_cdf[0][DC_PRED]` with CFL disallowed, 13 symbols.
/// Spec: 22631, 24152, 25378, 25661, 25986, 26520, 27055, 27923, 28244,
///       30059, 30941, 31961.
pub(crate) const UV_MODE_CFL_DISALLOWED_DC: [u16; 13] = [
    10137, 8616, 7390, 7107, 6782, 6248, 5713, 4845, 4524, 2709, 1827, 807, 0,
];

/// Intra prediction mode `DC_PRED`, the first entry of the mode enum.
pub(crate) const DC_PRED: usize = 0;

/// Partition type `PARTITION_NONE`, the first entry of the enum.
pub(crate) const PARTITION_NONE: usize = 0;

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
        check(&PARTITION_64X64_CTX0);
        check(&SKIP_CTX0);
        check(&KF_Y_MODE_CTX_00);
        check(&UV_MODE_CFL_DISALLOWED_DC);
    }

    /// The inversion convention is `stored = 32768 - spec`.
    #[test]
    fn inversion_matches_spec_values() {
        assert_eq!(PARTITION_64X64_CTX0[0], 32768 - 20137);
        assert_eq!(SKIP_CTX0[0], 32768 - 31671);
        assert_eq!(KF_Y_MODE_CTX_00[0], 32768 - 15588);
        assert_eq!(UV_MODE_CFL_DISALLOWED_DC[0], 32768 - 22631);
    }
}
