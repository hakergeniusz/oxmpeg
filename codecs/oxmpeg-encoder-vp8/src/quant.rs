// VP8 quantiser multipliers for the header the encoder writes.
//
// The decoder derives `qmat` in `decode_frame_header` from the 7-bit
// `yac_qi` plus the five deltas (all zero here, no segmentation). These are
// the same formulas against the shared `oxmpeg-codec-vp8` tables;
// `header.rs`'s test proves the result equals what the decoder parses back.

use oxmpeg_codec_vp8::data::{AC_QLOOKUP, DC_QLOOKUP};
use oxmpeg_codec_vp8::types::QMat;

/// Largest coefficient magnitude the token tree can express (cat6:
/// `3 + (8 << 3) + 2047`).
pub(crate) const MAX_TOKEN_COEFF: i32 = 2114;

/// Per-segment quantiser multipliers for base index `qp` with zero deltas
/// (mirrors the `vp8_get_quants` loop in `header.rs`).
pub(crate) fn qmat_for(qp: u8) -> QMat {
    let base = (qp & 127) as i32;
    let mut q = QMat::default();
    q.luma_qmul[0] = DC_QLOOKUP[base as usize] as i32;
    q.luma_qmul[1] = AC_QLOOKUP[base as usize] as i32;
    q.luma_dc_qmul[0] = DC_QLOOKUP[base as usize] as i32 * 2;
    q.luma_dc_qmul[1] = (AC_QLOOKUP[base as usize] as i32 * 101581) >> 16;
    q.chroma_qmul[0] = DC_QLOOKUP[base as usize] as i32;
    q.chroma_qmul[1] = AC_QLOOKUP[base as usize] as i32;
    q.luma_dc_qmul[1] = q.luma_dc_qmul[1].max(8);
    q.chroma_qmul[0] = q.chroma_qmul[0].min(132);
    q
}

/// Quantise one transform coefficient to the nearest step multiple,
/// clamped to the range the token tree can code.
pub(crate) fn quantize(coeff: i32, q: i32) -> i32 {
    let q = q.max(1);
    let magnitude = ((coeff.abs() + q / 2) / q).min(MAX_TOKEN_COEFF);
    if coeff < 0 { -magnitude } else { magnitude }
}

/// Dequantise exactly as the decoder does: a wrapping narrowing to `i16`.
pub(crate) fn dequantize(qcoeff: i32, q: i32) -> i16 {
    (qcoeff * q) as i16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantize_rounds_and_clamps() {
        assert_eq!(quantize(0, 10), 0);
        assert_eq!(quantize(4, 10), 0);
        assert_eq!(quantize(5, 10), 1);
        assert_eq!(quantize(-15, 10), -2);
        assert_eq!(quantize(100_000, 4), MAX_TOKEN_COEFF);
    }
}
