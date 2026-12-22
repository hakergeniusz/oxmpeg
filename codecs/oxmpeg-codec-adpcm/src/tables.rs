//! ADPCM tables, copied from FFmpeg `libavcodec/adpcm_data.c`.

/// `ff_adpcm_index_table[]`: step-index deltas for 4-bit IMA ADPCM.
pub(crate) const INDEX_TABLE: [i8; 16] = [-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8];

/// `ff_adpcm_step_table[]`: quantizer step sizes, indexed by step index
/// (0..=88).
pub(crate) const STEP_TABLE: [i16; 89] = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66,
    73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449,
    494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272,
    2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493,
    10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767,
];

/// `ff_adpcm_AdaptationTable[]`: MS ADPCM delta adaptation.
pub(crate) const ADAPTATION_TABLE: [i16; 16] = [
    230, 230, 230, 230, 307, 409, 512, 614, 768, 614, 512, 409, 307, 230, 230, 230,
];

/// `ff_adpcm_AdaptCoeff1[]`, divided by 4 to fit an 8-bit integer.
pub(crate) const ADAPT_COEFF1: [u8; 7] = [64, 128, 0, 48, 60, 115, 98];

/// `ff_adpcm_AdaptCoeff2[]`, divided by 4 to fit an 8-bit integer.
pub(crate) const ADAPT_COEFF2: [i8; 7] = [0, -64, 0, 16, 0, -52, -58];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_table_is_monotonic_and_ends_at_max() {
        assert_eq!(STEP_TABLE.len(), 89);
        assert_eq!(STEP_TABLE[0], 7);
        assert_eq!(STEP_TABLE[88], 32767);
        assert!(STEP_TABLE.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn coefficient_tables_match_ffmpeg() {
        // adpcmenc.c multiplies these by 4 when writing the fmt extradata.
        let coeff1: [i16; 7] = ADAPT_COEFF1.map(|v| i16::from(v) * 4);
        let coeff2: [i16; 7] = ADAPT_COEFF2.map(|v| i16::from(v) * 4);
        assert_eq!(coeff1, [256, 512, 0, 192, 240, 460, 392]);
        assert_eq!(coeff2, [0, -256, 0, 64, 0, -208, -232]);
    }
}
