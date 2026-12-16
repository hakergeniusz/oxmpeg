//! JPEG Annex K tables: standard quantisation, zigzag order and Huffman.
//!
//! Transcribed from FFmpeg `libavcodec/jpegquanttables.c` and
//! `libavcodec/jpegtabs.h` (LGPL-2.1-or-later, JPEG standard section K.3):
//!
//! "Set up the standard Huffman tables (cf. JPEG standard section K.3)"
//! "IMPORTANT: these are only valid for 8-bit data precision!"

/// Standard luminance quantisation table, raster order.
///
/// "These are the sample quantization tables given in JPEG spec section K.1.
/// The spec says that the values given produce \"good\" quality, and
/// when divided by 2, \"very good\" quality."
pub const STD_LUMINANCE_QUANT: [u8; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
    92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];

/// Standard chrominance quantisation table, raster order.
pub const STD_CHROMINANCE_QUANT: [u8; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

/// Zigzag scan: `ZIGZAG[scan_index]` is the raster index (`y * 8 + x`).
pub const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// DC luminance code lengths, counts per length 1..=16 (index 0 unused).
pub const BITS_DC_LUMINANCE: [u8; 17] = [0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
/// DC chrominance code lengths, counts per length 1..=16 (index 0 unused).
pub const BITS_DC_CHROMINANCE: [u8; 17] = [0, 0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
/// Shared DC symbol values (magnitude categories 0..=11).
pub const VAL_DC: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
/// AC luminance code lengths, counts per length 1..=16 (index 0 unused).
pub const BITS_AC_LUMINANCE: [u8; 17] = [0, 0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d];
/// AC luminance symbols in canonical-code order.
pub const VAL_AC_LUMINANCE: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
    0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
    0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];
/// AC chrominance code lengths, counts per length 1..=16 (index 0 unused).
pub const BITS_AC_CHROMINANCE: [u8; 17] = [0, 0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77];
/// AC chrominance symbols in canonical-code order.
pub const VAL_AC_CHROMINANCE: [u8; 162] = [
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
    0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
    0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
    0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
    0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
    0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

/// Canonical Huffman codes built from a bits/vals pair.
#[derive(Debug, Clone, Copy)]
pub struct HuffTable {
    /// Code length per symbol (0 = symbol not in table).
    pub sizes: [u8; 256],
    /// Canonical code per symbol, MSB-first in `sizes[sym]` bits.
    pub codes: [u16; 256],
}

impl HuffTable {
    /// Build canonical codes. Mirrors FFmpeg `ff_mjpeg_build_huffman_codes`.
    pub fn new(bits: &[u8; 17], vals: &[u8]) -> Self {
        let mut table = Self {
            sizes: [0; 256],
            codes: [0; 256],
        };
        let mut k = 0usize;
        let mut code: u32 = 0;
        for len in 1..=16usize {
            for _ in 0..bits[len] {
                let sym = vals[k] as usize;
                table.sizes[sym] = len as u8;
                table.codes[sym] = code as u16;
                k += 1;
                code += 1;
            }
            code <<= 1;
        }
        debug_assert_eq!(k, vals.len());
        table
    }

    pub fn dc_luminance() -> Self {
        Self::new(&BITS_DC_LUMINANCE, &VAL_DC)
    }
    pub fn dc_chrominance() -> Self {
        Self::new(&BITS_DC_CHROMINANCE, &VAL_DC)
    }
    pub fn ac_luminance() -> Self {
        Self::new(&BITS_AC_LUMINANCE, &VAL_AC_LUMINANCE)
    }
    pub fn ac_chrominance() -> Self {
        Self::new(&BITS_AC_CHROMINANCE, &VAL_AC_CHROMINANCE)
    }
}

/// Scale a base quantisation table by `quality` (1..=100, higher is better).
///
/// Classic libjpeg scaling: `scale = q < 50 ? 5000/q : 200 - 2q`, then
/// `table = clamp((base * scale + 50) / 100, 1, 255)`. Quality 100 therefore
/// yields all-ones tables, quality 50 the unmodified Annex K tables.
pub fn scaled_quant_table(base: &[u8; 64], quality: u8) -> [u8; 64] {
    let q = i32::from(quality.clamp(1, 100));
    let scale = if q < 50 { 5000 / q } else { 200 - 2 * q };
    let mut out = [0u8; 64];
    for (dst, &src) in out.iter_mut().zip(base.iter()) {
        *dst = ((i32::from(src) * scale + 50) / 100).clamp(1, 255) as u8;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zigzag_is_a_permutation() {
        let mut seen = [false; 64];
        for &i in &ZIGZAG {
            assert!(!seen[i]);
            seen[i] = true;
        }
        assert!(seen.iter().all(|&s| s));
    }

    #[test]
    fn quant_scaling_is_monotonic_and_clamped() {
        for base in [&STD_LUMINANCE_QUANT, &STD_CHROMINANCE_QUANT] {
            let mut prev = scaled_quant_table(base, 1);
            for q in 2..=100u8 {
                let cur = scaled_quant_table(base, q);
                for i in 0..64 {
                    assert!(cur[i] <= prev[i], "quality {q} entry {i} grew");
                    assert!((1..=255).contains(&cur[i]));
                }
                prev = cur;
            }
            assert!(scaled_quant_table(base, 100).iter().all(|&v| v == 1));
            assert_eq!(scaled_quant_table(base, 50), *base);
        }
    }

    fn assert_prefix_free(table: &HuffTable, vals: &[u8]) {
        let kraft: f64 = vals
            .iter()
            .map(|&s| 2f64.powi(-i32::from(table.sizes[s as usize])))
            .sum();
        assert!(kraft <= 1.0 + 1e-12, "kraft {kraft}");
        for (i, &a) in vals.iter().enumerate() {
            assert!(table.sizes[a as usize] > 0);
            for &b in &vals[i + 1..] {
                let (la, lb) = (
                    table.sizes[a as usize] as u32,
                    table.sizes[b as usize] as u32,
                );
                let (ca, cb) = (table.codes[a as usize], table.codes[b as usize]);
                if la <= lb {
                    assert_ne!(ca, cb >> (lb - la), "prefix clash {a:#x}/{b:#x}");
                } else {
                    assert_ne!(cb, ca >> (la - lb), "prefix clash {a:#x}/{b:#x}");
                }
            }
        }
    }

    #[test]
    fn huffman_tables_are_prefix_free() {
        assert_prefix_free(&HuffTable::dc_luminance(), &VAL_DC);
        assert_prefix_free(&HuffTable::dc_chrominance(), &VAL_DC);
        assert_prefix_free(&HuffTable::ac_luminance(), &VAL_AC_LUMINANCE);
        assert_prefix_free(&HuffTable::ac_chrominance(), &VAL_AC_CHROMINANCE);
    }

    #[test]
    fn huffman_tables_cover_every_needed_symbol() {
        let needed: Vec<u8> = (0..16u8)
            .flat_map(|run| (1..=10u8).map(move |size| (run << 4) | size))
            .chain([0x00, 0xf0])
            .collect();
        assert_eq!(needed.len(), 162);
        for table in [HuffTable::ac_luminance(), HuffTable::ac_chrominance()] {
            for sym in &needed {
                assert!(table.sizes[*sym as usize] > 0, "missing {sym:#x}");
            }
        }
        for table in [HuffTable::dc_luminance(), HuffTable::dc_chrominance()] {
            for sym in 0..=11u8 {
                assert!(table.sizes[sym as usize] > 0);
            }
        }
    }

    #[test]
    fn quant_scaling_matches_libjpeg_baseline() {
        // Expected values measured from `cjpeg -baseline` (libjpeg-turbo)
        // DQT segments. The scaling formula itself is libjpeg's
        // `jinit_quality` (verified identical for every quality 1..=100
        // and both tables); the only difference to non-baseline cjpeg
        // output is that baseline 8-bit DQT cannot represent the
        // unclamped values above 255 that arise at very low qualities,
        // so they clamp to 255 here.
        assert_eq!(
            scaled_quant_table(&STD_LUMINANCE_QUANT, 25),
            [
                32, 22, 20, 32, 48, 80, 102, 122, 24, 24, 28, 38, 52, 116, 120, 110, 28, 26, 32,
                48, 80, 114, 138, 112, 28, 34, 44, 58, 102, 174, 160, 124, 36, 44, 74, 112, 136,
                218, 206, 154, 48, 70, 110, 128, 162, 208, 226, 184, 98, 128, 156, 174, 206, 242,
                240, 202, 144, 184, 190, 196, 224, 200, 206, 198,
            ]
        );
        assert_eq!(
            scaled_quant_table(&STD_CHROMINANCE_QUANT, 75),
            [
                9, 9, 12, 24, 50, 50, 50, 50, //
                9, 11, 13, 33, 50, 50, 50, 50, //
                12, 13, 28, 50, 50, 50, 50, 50, //
                24, 33, 50, 50, 50, 50, 50, 50, //
                50, 50, 50, 50, 50, 50, 50, 50, //
                50, 50, 50, 50, 50, 50, 50, 50, //
                50, 50, 50, 50, 50, 50, 50, 50, //
                50, 50, 50, 50, 50, 50, 50, 50,
            ]
        );
        // Quality 1 clamps at 255 in baseline representation.
        assert_eq!(scaled_quant_table(&STD_LUMINANCE_QUANT, 1)[63], 255);
        assert_eq!(scaled_quant_table(&STD_CHROMINANCE_QUANT, 1)[0], 255);
    }

    #[test]
    fn std_quant_tables_match_ffmpeg_k1() {
        assert_eq!(STD_LUMINANCE_QUANT[0], 16);
        assert_eq!(STD_LUMINANCE_QUANT[63], 99);
        assert_eq!(STD_CHROMINANCE_QUANT[0], 17);
        assert_eq!(STD_CHROMINANCE_QUANT[4], 99);
    }
}
