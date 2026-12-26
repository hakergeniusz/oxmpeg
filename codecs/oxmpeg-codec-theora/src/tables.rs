// Coefficient token tables for the VP3/Theora DCT decoder.
// Translated from FFmpeg's libavcodec/vp3data.h. LGPL-2.1-or-later.

/// `(base, bits)` for the EOB-run tokens 0..=6.
pub const EOB_RUN_TABLE: [(u8, u8); 7] = [(1, 0), (2, 0), (3, 0), (4, 2), (8, 3), (16, 4), (0, 12)];

pub const ZERO_RUN_BASE: [u8; 32] = [
    0, 0, 0, 0, 0, 0, 0, // 0..6 are never used
    0, 0, // 7..8
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 9..22
    1, 2, 3, 4, 5, // 23..27
    6, 10, 1, 2, // 28..31
];

pub const ZERO_RUN_GET_BITS: [u8; 32] = [
    0, 0, 0, 0, 0, 0, 0, // 0..6 are never used
    3, 6, // 7..8
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 9..22
    0, 0, 0, 0, 0, // 23..27
    2, 3, 0, 1, // 28..31
];

pub const COEFF_GET_BITS: [u8; 32] = [
    0, 0, 0, 0, 0, 0, 0, // 0..6 are never used
    0, 0, 0, 0, 0, 0, // 7..12 use constant coeffs
    1, 1, 1, 1, // 13..16 are constants but still need sign bit
    2, 3, 4, 5, 6, 10, // 17..22, for reading large coeffs
    1, 1, 1, 1, 1, 1, 1, // 23..29 are constants but still need sign bit
    2, 2, // 30..31
];

/// Build one of the magnitude tables: `half` positive values starting at
/// `base`, followed by their negatives.
const fn signed_seq<const N: usize>(base: i16) -> [i16; N] {
    let mut out = [0i16; N];
    let half = N / 2;
    let mut i = 0;
    while i < half {
        out[i] = base + i as i16;
        out[i + half] = -(base + i as i16);
        i += 1;
    }
    out
}

const COEFF_TABLE_TOKEN_17: [i16; 4] = signed_seq(7);
const COEFF_TABLE_TOKEN_18: [i16; 8] = signed_seq(9);
const COEFF_TABLE_TOKEN_19: [i16; 16] = signed_seq(13);
const COEFF_TABLE_TOKEN_20: [i16; 32] = signed_seq(21);
const COEFF_TABLE_TOKEN_21: [i16; 64] = signed_seq(37);
const COEFF_TABLE_TOKEN_22: [i16; 1024] = signed_seq(69);
const COEFF_TABLE_TOKEN_30_31: [i16; 4] = [2, 3, -2, -3];

/// Look up the coefficient encoded by `token` with extra bits `index`.
///
/// Tokens 0..=6 are EOB runs and have no coefficient.
pub fn coeff_table(token: usize, index: usize) -> i16 {
    match token {
        7 | 8 => 0,
        9 => 1,
        10 => -1,
        11 => 2,
        12 => -2,
        // 13..16 and 23..31: sign bit selects the value.
        13 => [3, -3][index],
        14 => [4, -4][index],
        15 => [5, -5][index],
        16 => [6, -6][index],
        17 => COEFF_TABLE_TOKEN_17[index],
        18 => COEFF_TABLE_TOKEN_18[index],
        19 => COEFF_TABLE_TOKEN_19[index],
        20 => COEFF_TABLE_TOKEN_20[index],
        21 => COEFF_TABLE_TOKEN_21[index],
        22 => COEFF_TABLE_TOKEN_22[index],
        23..=29 => [1, -1][index],
        30 | 31 => COEFF_TABLE_TOKEN_30_31[index],
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_coeff_tables_are_signed_sequences() {
        assert_eq!(coeff_table(22, 0), 69);
        assert_eq!(coeff_table(22, 511), 580);
        assert_eq!(coeff_table(22, 512), -69);
        assert_eq!(coeff_table(22, 1023), -580);
        assert_eq!(coeff_table(21, 63), -68);
        assert_eq!(coeff_table(30, 3), -3);
    }
}
