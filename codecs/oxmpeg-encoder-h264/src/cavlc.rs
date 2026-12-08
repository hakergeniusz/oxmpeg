//! CAVLC residual block encoding (ITU-T H.264 9.2).
//!
//! Writes one 4x4 block of quantized coefficients (`coeff_token`, trailing one
//! signs, levels with suffix-length adaptation and escape codes, `total_zeros`
//! and `run_before`) and returns the block's non-zero count, which callers feed
//! back into the neighbour context for the next block.
//!
//! The VLC tables are the decoder's (H.264 Tables 9-5, 9-7 to 9-10), so the
//! encoder and decoder share one transcription of the spec.

use oxmpeg_codec_h264::cavlc_tables::{
    CHROMA_DC_COEFF_TOKEN_BITS, CHROMA_DC_COEFF_TOKEN_LEN, CHROMA_DC_TOTAL_ZEROS_BITS,
    CHROMA_DC_TOTAL_ZEROS_LEN, COEFF_TOKEN_BITS_0, COEFF_TOKEN_BITS_1, COEFF_TOKEN_BITS_2,
    COEFF_TOKEN_BITS_3, COEFF_TOKEN_LEN_0, COEFF_TOKEN_LEN_1, COEFF_TOKEN_LEN_2, COEFF_TOKEN_LEN_3,
    COEFF_TOKEN_TABLE_INDEX, RUN_BEFORE_BITS, RUN_BEFORE_LEN, TOTAL_ZEROS_BITS, TOTAL_ZEROS_LEN,
};
use oxmpeg_codec_h264::tables::{GOLOMB_TO_INTER_CBP, GOLOMB_TO_INTRA4X4_CBP};

use crate::bitwriter::BitWriter;

/// `coeff_token` (length, bits) for a context. `nc < 0` selects the 4:2:0
/// chroma DC table (H.264 Table 9-5(e)); otherwise `nc` 0..=16 selects one of
/// the four luma/chroma AC tables.
fn coeff_token(nc: i32, total_coeff: usize, trailing_ones: usize) -> (u8, u8) {
    let index = total_coeff * 4 + trailing_ones;
    if nc < 0 {
        (
            CHROMA_DC_COEFF_TOKEN_LEN[index],
            CHROMA_DC_COEFF_TOKEN_BITS[index],
        )
    } else {
        let table = COEFF_TOKEN_TABLE_INDEX[nc.clamp(0, 16) as usize] as usize;
        const LEN: [&[u8]; 4] = [
            &COEFF_TOKEN_LEN_0,
            &COEFF_TOKEN_LEN_1,
            &COEFF_TOKEN_LEN_2,
            &COEFF_TOKEN_LEN_3,
        ];
        const BITS: [&[u8]; 4] = [
            &COEFF_TOKEN_BITS_0,
            &COEFF_TOKEN_BITS_1,
            &COEFF_TOKEN_BITS_2,
            &COEFF_TOKEN_BITS_3,
        ];
        (LEN[table][index], BITS[table][index])
    }
}

/// Writes a `(length, bits)` VLC codeword.
fn put_vlc(bw: &mut BitWriter, len: u8, bits: u8) {
    debug_assert!(len > 0, "undefined VLC entry");
    bw.put_bits(u32::from(bits), u32::from(len));
}

/// Writes the inter `coded_block_pattern` `me(v)` code for `cbp`
/// (H.264 Table 9-4), using the decoder's own codeNum-to-CBP table.
pub fn write_cbp_inter(bw: &mut BitWriter, cbp: u32) {
    let code = GOLOMB_TO_INTER_CBP
        .iter()
        .position(|&c| u32::from(c) == cbp)
        .expect("inter CBP is a permutation of 0..=47");
    bw.put_ue(code as u32);
}

/// Writes the `coded_block_pattern` `me(v)` code of an I_NxN macroblock
/// (H.264 Table 9-4, the Intra_4x4 column), using the decoder's own
/// codeNum-to-CBP table.
pub fn write_cbp_intra4x4(bw: &mut BitWriter, cbp: u32) {
    let code = GOLOMB_TO_INTRA4X4_CBP
        .iter()
        .position(|&c| u32::from(c) == cbp)
        .expect("intra4x4 CBP is a permutation of 0..=47");
    bw.put_ue(code as u32);
}

/// Writes `level_prefix` (unary) and `level_suffix` for one level code
/// (H.264 9.2.2.1), mirroring the decoder's escape handling exactly.
fn put_level(bw: &mut BitWriter, code: i32, suffix_length: u32) {
    debug_assert!(code >= 0);
    let code = code as u32;
    if suffix_length == 0 {
        if code < 14 {
            bw.put_bits(1, code + 1); // prefix = code, no suffix
            return;
        }
        if code < 30 {
            bw.put_bits(1, 15); // prefix 14
            bw.put_bits(code - 14, 4);
            return;
        }
    } else {
        let prefix = code >> suffix_length;
        if prefix < 15 {
            bw.put_bits(1, prefix + 1);
            bw.put_bits(code & ((1 << suffix_length) - 1), suffix_length);
            return;
        }
    }
    // Escape: prefix 15 with a 12-bit suffix, or a longer prefix when the
    // remainder does not fit in 12 bits.
    let base = if suffix_length == 0 {
        30
    } else {
        15 << suffix_length
    };
    let rem = code - base;
    if rem < 4096 {
        bw.put_bits(1, 16); // prefix 15
        bw.put_bits(rem, 12);
        return;
    }
    let mut prefix = 16u32;
    while rem >= (1u32 << (prefix - 2)) - 4096 {
        prefix += 1;
    }
    bw.put_bits(1, prefix + 1);
    bw.put_bits(rem - ((1 << (prefix - 3)) - 4096), prefix - 3);
}

/// Encodes one residual block of `max_coeff` coefficients in scan order
/// (H.264 9.2). `nc` is the neighbour context, or -1 for chroma DC.
///
/// Returns `total_coeff`, the number of coded coefficients (0..=max_coeff).
pub fn write_residual_block(bw: &mut BitWriter, coeffs: &[i32], max_coeff: usize, nc: i32) -> u8 {
    debug_assert!(coeffs.len() >= max_coeff);
    debug_assert!(max_coeff <= 16);
    let coeffs = &coeffs[..max_coeff];

    // Scan positions of the non-zero coefficients, ascending.
    let mut positions = [0usize; 16];
    let mut total_coeff = 0usize;
    for (i, &c) in coeffs.iter().enumerate() {
        debug_assert!(i32::from(i16::MIN) <= c && c <= i32::from(i16::MAX));
        if c != 0 {
            positions[total_coeff] = i;
            total_coeff += 1;
        }
    }
    // Zeros below the highest non-zero coefficient; trailing zeros are not coded.
    let total_zeros = if total_coeff == 0 {
        0
    } else {
        positions[total_coeff - 1] + 1 - total_coeff
    };

    // Up to three trailing +/-1 levels, counted from the highest frequency.
    let mut trailing_ones = 0usize;
    for k in (0..total_coeff).rev() {
        if coeffs[positions[k]].unsigned_abs() == 1 && trailing_ones < 3 {
            trailing_ones += 1;
        } else {
            break;
        }
    }

    let (len, bits) = coeff_token(nc, total_coeff, trailing_ones);
    put_vlc(bw, len, bits);
    for k in (0..total_coeff).rev().take(trailing_ones) {
        bw.put_bit(coeffs[positions[k]] < 0);
    }
    if total_coeff == 0 {
        return 0;
    }

    // Levels, highest frequency first, with suffixLength adaptation.
    let mut suffix_length = if total_coeff > 10 && trailing_ones < 3 {
        1
    } else {
        0
    };
    for (n, k) in (0..total_coeff).rev().enumerate() {
        if n < trailing_ones {
            continue;
        }
        let c = coeffs[positions[k]];
        let mut code = if c > 0 { 2 * c - 2 } else { -2 * c - 1 };
        if n == trailing_ones && trailing_ones < 3 {
            // +/-1 is reserved for the trailing ones.
            code -= 2;
        }
        put_level(bw, code, suffix_length);
        if suffix_length == 0 {
            suffix_length = 1;
        }
        if c.unsigned_abs() > 3 << (suffix_length - 1) && suffix_length < 6 {
            suffix_length += 1;
        }
    }
    if total_coeff < max_coeff {
        if nc < 0 {
            put_vlc(
                bw,
                CHROMA_DC_TOTAL_ZEROS_LEN[total_coeff - 1][total_zeros],
                CHROMA_DC_TOTAL_ZEROS_BITS[total_coeff - 1][total_zeros],
            );
        } else {
            put_vlc(
                bw,
                TOTAL_ZEROS_LEN[total_coeff - 1][total_zeros],
                TOTAL_ZEROS_BITS[total_coeff - 1][total_zeros],
            );
        }
    }

    // run_before for every level but the lowest-frequency one, stopping once
    // no zeros remain (the decoder stops reading at that point too).
    let mut zeros_left = total_zeros;
    for n in 0..total_coeff.saturating_sub(1) {
        if zeros_left == 0 {
            break;
        }
        let k = total_coeff - 1 - n;
        let run = positions[k] - positions[k - 1] - 1;
        let row = zeros_left.min(7) - 1;
        put_vlc(bw, RUN_BEFORE_LEN[row][run], RUN_BEFORE_BITS[row][run]);
        zeros_left -= run;
    }

    total_coeff as u8
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_codec::bitstream::{BitRead, BitReadBE};
    use oxmpeg_codec_h264::cavlc::decode_residual;

    struct XorShift(u32);

    impl XorShift {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0
        }
    }

    fn roundtrip(coeffs: &[i32], max_coeff: usize, nc: i32) {
        let mut bw = BitWriter::default();
        let nz = write_residual_block(&mut bw, coeffs, max_coeff, nc);
        bw.rbsp_trailing_bits();
        let mut bytes = bw.into_bytes();
        bytes.resize(bytes.len() + 8, 0);
        let mut br = BitReadBE::new(&bytes);
        let (decoded, decoded_nz) = decode_residual(&mut br, nc, max_coeff, false)
            .unwrap_or_else(|e| panic!("decode failed for nc={nc} max={max_coeff}: {e:?}"));
        assert_eq!(nz, decoded_nz, "non-zero count");
        for i in 0..max_coeff {
            assert_eq!(
                decoded[i] as i32, coeffs[i],
                "coefficient {i} (nc={nc}, max={max_coeff})"
            );
        }
    }

    #[test]
    fn residual_blocks_roundtrip_through_the_decoder() {
        let mut rng = XorShift(0x1234_5678);
        for case in 0..4000 {
            let max_coeff = match case % 3 {
                0 => 16,
                1 => 15,
                _ => 4,
            };
            let nc = if max_coeff == 4 {
                -1
            } else {
                (rng.next() % 17) as i32
            };
            let mut coeffs = [0i32; 16];
            let density = rng.next() % 101;
            for slot in coeffs.iter_mut().take(max_coeff) {
                if rng.next() % 100 >= density {
                    continue;
                }
                let magnitude = match rng.next() % 8 {
                    0..=3 => 1,
                    4..=5 => 2 + (rng.next() % 5) as i32,
                    6 => 10 + (rng.next() % 100) as i32,
                    _ => 200 + (rng.next() % 3000) as i32,
                };
                let negative = rng.next() & 1 == 1;
                *slot = if negative { -magnitude } else { magnitude };
            }
            roundtrip(&coeffs, max_coeff, nc);
        }
    }

    #[test]
    fn residual_edge_cases_roundtrip() {
        // All zero.
        roundtrip(&[0i32; 16], 16, 0);
        // Single coefficient.
        let mut single = [0i32; 16];
        single[7] = 5;
        roundtrip(&single, 16, 3);
        // Three trailing ones.
        let mut ones = [0i32; 16];
        ones[15] = -1;
        ones[14] = 1;
        ones[13] = -1;
        roundtrip(&ones, 16, 8);
        // Full block, no total_zeros.
        let full: [i32; 16] = core::array::from_fn(|i| {
            if i % 2 == 0 {
                i as i32 + 1
            } else {
                -(i as i32)
            }
        });
        roundtrip(&full, 16, 16);
        // Large level (escape coding).
        let mut large = [0i32; 16];
        large[0] = 30000;
        roundtrip(&large, 16, 0);
        // AC block (max 15) with the DC slot ignored.
        let mut ac = [0i32; 16];
        ac[5] = 9;
        ac[9] = -2;
        roundtrip(&ac, 15, 1);
    }
}
