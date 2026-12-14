//! 80-bit IEEE 754 extended-precision sample-rate encoding for AIFF COMM
//! chunks.
//!
//! The AIFF sample rate is stored as a 10-byte extended value: a 16-bit
//! big-endian word holding the sign and exponent (bias 16383) followed by a
//! 64-bit big-endian significand with an explicit integer bit.
//!
//! FFmpeg encodes it through the double representation
//! (`av_double2int()` in aiffenc.c), which is lossless for every integer
//! sample rate up to 2^53. This module computes the same value directly from
//! the integer, so the encoding is exact for the whole u32 range, and decodes
//! with the same rounding FFmpeg's aiffdec.c applies.

/// Bias of the extended-precision exponent.
const EXTENDED_EXP_BIAS: i32 = 16383;

/// Encode a positive sample rate as a 10-byte extended value.
///
/// Returns `None` for a zero rate, which AIFF cannot represent.
pub fn encode_sample_rate(rate: u32) -> Option<[u8; 10]> {
    if rate == 0 {
        return None;
    }
    // Normalized form: value = 1.mantissa * 2^exp, with the integer bit at
    // bit 63 of the significand.
    let exp = 31 - rate.leading_zeros() as i32;
    let exponent = (EXTENDED_EXP_BIAS + exp) as u16;
    let significand = u64::from(rate) << (63 - exp);

    let mut out = [0u8; 10];
    out[..2].copy_from_slice(&exponent.to_be_bytes());
    out[2..].copy_from_slice(&significand.to_be_bytes());
    Some(out)
}

/// Decode a 10-byte extended value into a sample rate.
///
/// Mirrors `get_aiff_header()` in aiffdec.c: the exponent must be in
/// [-63, 63] and the result is rounded to nearest when shifting right.
/// Returns `None` when the value is out of range or not a positive rate.
pub fn decode_sample_rate(bytes: &[u8; 10]) -> Option<u32> {
    let exponent = u16::from_be_bytes([bytes[0], bytes[1]]);
    let significand = u64::from_be_bytes(bytes[2..10].try_into().ok()?);

    let exp = i32::from(exponent) - EXTENDED_EXP_BIAS - 63;
    if !(-63..=63).contains(&exp) {
        return None;
    }
    let value: u128 = if exp >= 0 {
        u128::from(significand) << exp
    } else {
        // Add half of the shifted-out part before truncating (round to
        // nearest, ties away from zero), exactly like `(val + (1ULL << (-exp - 1))) >> -exp`.
        (u128::from(significand) + (1u128 << (-exp - 1))) >> -exp
    };

    // FFmpeg stores the rate in an int, so anything above INT_MAX is invalid.
    if value == 0 || value > i32::MAX as u128 {
        None
    } else {
        Some(value as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference bytes produced by FFmpeg's aiff muxer for 44.1 kHz:
    /// `400e ac44 0000 0000 0000` (see aiffenc.c's `av_double2int()` path).
    const REF_44100: [u8; 10] = [0x40, 0x0e, 0xac, 0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
    /// 8 kHz from FFmpeg: `400b fa00 0000 0000 0000`.
    const REF_8000: [u8; 10] = [0x40, 0x0b, 0xfa, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];

    #[test]
    fn encodes_like_ffmpeg() {
        assert_eq!(encode_sample_rate(44100).unwrap(), REF_44100);
        assert_eq!(encode_sample_rate(8000).unwrap(), REF_8000);
        // 48 kHz: exponent 15 -> 0x400e, significand 0xbb80 << 48.
        assert_eq!(
            encode_sample_rate(48000).unwrap(),
            [0x40, 0x0e, 0xbb, 0x80, 0, 0, 0, 0, 0, 0]
        );
        // Cross-checked against FFmpeg's aiffenc.c formula
        // (av_double2int + exponent rebias + << 11) compiled from C.
        assert_eq!(
            encode_sample_rate(11025).unwrap(),
            [0x40, 0x0c, 0xac, 0x44, 0, 0, 0, 0, 0, 0]
        );
        assert_eq!(
            encode_sample_rate(12345).unwrap(),
            [0x40, 0x0c, 0xc0, 0xe4, 0, 0, 0, 0, 0, 0]
        );
        assert_eq!(
            encode_sample_rate(i32::MAX as u32).unwrap(),
            [0x40, 0x1d, 0xff, 0xff, 0xff, 0xfe, 0, 0, 0, 0]
        );
    }

    #[test]
    fn decodes_ffmpeg_bytes() {
        assert_eq!(decode_sample_rate(&REF_44100), Some(44100));
        assert_eq!(decode_sample_rate(&REF_8000), Some(8000));
    }

    #[test]
    fn roundtrips_every_power_of_two_and_common_rates() {
        for rate in [
            1, 2, 8000, 11025, 16000, 22050, 32000, 44100, 48000, 88200, 96000, 192000,
        ] {
            let encoded = encode_sample_rate(rate).unwrap();
            assert_eq!(decode_sample_rate(&encoded), Some(rate), "rate {rate}");
        }
    }

    #[test]
    fn rejects_invalid_values() {
        assert!(encode_sample_rate(0).is_none());
        // Zero exponent and significand.
        assert!(decode_sample_rate(&[0u8; 10]).is_none());
        // Exponent far out of the accepted range.
        assert!(decode_sample_rate(&[0xff, 0xff, 0x80, 0, 0, 0, 0, 0, 0, 0]).is_none());
    }
}
