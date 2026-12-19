//! Canonical prefix (Huffman) codes for the JPEG XL entropy layer.
//!
//! Ported from the VLC usage in FFmpeg's libavcodec/jpegxl_parser.c. Codes are
//! canonical: callers hand over lengths and symbols already ordered by
//! increasing length (then symbol), and code values are assigned in that order
//! exactly like ff_vlc_init_from_lengths. The JPEG XL byte stream is LSB-first,
//! but a prefix code is read one bit at a time starting with the most
//! significant bit of the code, so FFmpeg builds its tables with VLC_INIT_LE
//! (bit-reversed indices). This module fills the same reversed-index table
//! directly.

use crate::bitstream::BitReader;
use crate::error::{JxlError, Result};

/// Longest code accepted here: JPEG XL prefix codes are at most 15 bits (the
/// per-cluster distributions); the code-length code uses 5.
const MAX_CODE_LEN: u32 = 15;

/// A canonical prefix code with a flat lookup table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixCode {
    /// (symbol, length) indexed by the next `table_bits` stream bits read
    /// LSB-first; length 0 marks an invalid prefix.
    table: Vec<(u16, u8)>,
    table_bits: u32,
    /// (length, code, symbol) used by the bit-by-bit fallback near the end of
    /// the input, where peeking `table_bits` bits is not possible.
    codes: Vec<(u8, u32, u16)>,
}

impl PrefixCode {
    /// Build from code lengths and symbols in canonical order.
    ///
    /// Mirrors ff_vlc_init_from_lengths: codes are assigned in array order
    /// with `code += 1 << (32 - len)` in an MSB-aligned accumulator, and an
    /// overdetermined tree is rejected.
    pub fn from_lengths(lens: &[u8], symbols: &[u16]) -> Result<Self> {
        let mut entries: Vec<(u8, u32, u16)> = Vec::new();
        let mut code: u64 = 0;
        for (&len, &sym) in lens.iter().zip(symbols) {
            if len == 0 {
                continue;
            }
            let width = len as u32;
            if width > MAX_CODE_LEN {
                return Err(JxlError::InvalidData("prefix code length too large"));
            }
            if code & ((1u64 << (32 - width)) - 1) != 0 {
                return Err(JxlError::InvalidData("invalid prefix code lengths"));
            }
            entries.push((len, (code >> (32 - width)) as u32, sym));
            code += 1u64 << (32 - width);
            if code > u32::MAX as u64 + 1 {
                return Err(JxlError::InvalidData("overdetermined prefix code"));
            }
        }

        let table_bits = entries.iter().map(|e| e.0 as u32).max().unwrap_or(0);
        let mut table = vec![(0u16, 0u8); 1usize << table_bits];
        for &(len, code, sym) in &entries {
            let rev = reverse_bits(code, len as u32) as usize;
            let step = 1usize << len;
            let mut base = 0usize;
            while base < table.len() {
                let idx = base | rev;
                if table[idx].1 != 0 {
                    return Err(JxlError::InvalidData("incorrect prefix codes"));
                }
                table[idx] = (sym, len);
                base += step;
            }
        }

        Ok(Self {
            table,
            table_bits,
            codes: entries,
        })
    }

    /// Number of table bits.
    pub fn table_bits(&self) -> u32 {
        self.table_bits
    }

    /// Decode one symbol, consuming its bits from the LSB-first stream.
    pub fn read(&self, br: &mut BitReader<'_>) -> Result<u16> {
        if self.table_bits == 0 {
            return Err(JxlError::InvalidData("empty prefix code"));
        }
        if br.bits_left() >= self.table_bits as u64 {
            let idx = br.peek_bits(self.table_bits)? as usize;
            let (sym, len) = self.table[idx];
            if len == 0 {
                return Err(JxlError::InvalidData("invalid prefix code"));
            }
            br.skip_bits(len as u64)?;
            return Ok(sym);
        }
        self.read_slow(br)
    }

    /// Bit-by-bit decode for the tail of the input: peeking `table_bits`
    /// bits would run past the end, and this reader never invents padding.
    fn read_slow(&self, br: &mut BitReader<'_>) -> Result<u16> {
        let mut bits = 0u32;
        for len in 1..=self.table_bits {
            bits |= br.get_bits1()? << (len - 1);
            // The code is accumulated MSB-first.
            let code = reverse_bits(bits, len);
            if let Some(&(_, _, sym)) = self
                .codes
                .iter()
                .find(|&&(l, c, _)| l as u32 == len && c == code)
            {
                return Ok(sym);
            }
        }
        Err(JxlError::InvalidData("invalid prefix code"))
    }
}

/// Decode one symbol from a precomputed table indexed by LSB-first stream
/// bits (FFmpeg's static VLCElem tables).
pub(crate) fn read_raw_table(
    br: &mut BitReader<'_>,
    table: &[(u16, u8)],
    table_bits: u32,
) -> Result<u16> {
    if br.bits_left() >= table_bits as u64 {
        let idx = br.peek_bits(table_bits)? as usize;
        let (sym, len) = table[idx];
        if len == 0 {
            return Err(JxlError::InvalidData("invalid prefix code"));
        }
        br.skip_bits(len as u64)?;
        return Ok(sym);
    }
    let mut bits = 0u32;
    for len in 1..=table_bits {
        bits |= br.get_bits1()? << (len - 1);
        let (sym, code_len) = table[bits as usize];
        if code_len == 0 {
            return Err(JxlError::InvalidData("invalid prefix code"));
        }
        if code_len as u32 == len {
            return Ok(sym);
        }
    }
    Err(JxlError::InvalidData("invalid prefix code"))
}

fn reverse_bits(mut value: u32, count: u32) -> u32 {
    let mut out = 0;
    for _ in 0..count {
        out = (out << 1) | (value & 1);
        value >>= 1;
    }
    out
}

/// Fixed prefix code for code lengths (FFmpeg level0_table), read as a
/// 4-bit LSB-first index.
pub(crate) const LEVEL0_TABLE: [(u16, u8); 16] = [
    (0, 2),
    (4, 2),
    (3, 2),
    (2, 3),
    (0, 2),
    (4, 2),
    (3, 2),
    (1, 4),
    (0, 2),
    (4, 2),
    (3, 2),
    (2, 3),
    (0, 2),
    (4, 2),
    (3, 2),
    (5, 4),
];

/// Fixed prefix code for log-counts when populating ANS distributions
/// (FFmpeg dist_prefix_table), read as a 7-bit LSB-first index.
pub(crate) const DIST_PREFIX_TABLE: [(u16, u8); 128] = [
    (10, 3),
    (12, 7),
    (7, 3),
    (3, 4),
    (6, 3),
    (8, 3),
    (9, 3),
    (5, 4),
    (10, 3),
    (4, 4),
    (7, 3),
    (1, 4),
    (6, 3),
    (8, 3),
    (9, 3),
    (2, 4),
    (10, 3),
    (0, 5),
    (7, 3),
    (3, 4),
    (6, 3),
    (8, 3),
    (9, 3),
    (5, 4),
    (10, 3),
    (4, 4),
    (7, 3),
    (1, 4),
    (6, 3),
    (8, 3),
    (9, 3),
    (2, 4),
    (10, 3),
    (11, 6),
    (7, 3),
    (3, 4),
    (6, 3),
    (8, 3),
    (9, 3),
    (5, 4),
    (10, 3),
    (4, 4),
    (7, 3),
    (1, 4),
    (6, 3),
    (8, 3),
    (9, 3),
    (2, 4),
    (10, 3),
    (0, 5),
    (7, 3),
    (3, 4),
    (6, 3),
    (8, 3),
    (9, 3),
    (5, 4),
    (10, 3),
    (4, 4),
    (7, 3),
    (1, 4),
    (6, 3),
    (8, 3),
    (9, 3),
    (2, 4),
    (10, 3),
    (13, 7),
    (7, 3),
    (3, 4),
    (6, 3),
    (8, 3),
    (9, 3),
    (5, 4),
    (10, 3),
    (4, 4),
    (7, 3),
    (1, 4),
    (6, 3),
    (8, 3),
    (9, 3),
    (2, 4),
    (10, 3),
    (0, 5),
    (7, 3),
    (3, 4),
    (6, 3),
    (8, 3),
    (9, 3),
    (5, 4),
    (10, 3),
    (4, 4),
    (7, 3),
    (1, 4),
    (6, 3),
    (8, 3),
    (9, 3),
    (2, 4),
    (10, 3),
    (11, 6),
    (7, 3),
    (3, 4),
    (6, 3),
    (8, 3),
    (9, 3),
    (5, 4),
    (10, 3),
    (4, 4),
    (7, 3),
    (1, 4),
    (6, 3),
    (8, 3),
    (9, 3),
    (2, 4),
    (10, 3),
    (0, 5),
    (7, 3),
    (3, 4),
    (6, 3),
    (8, 3),
    (9, 3),
    (5, 4),
    (10, 3),
    (4, 4),
    (7, 3),
    (1, 4),
    (6, 3),
    (8, 3),
    (9, 3),
    (2, 4),
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitstream::BitWriter;

    fn reader(bytes: &[u8]) -> BitReader<'_> {
        BitReader::new(bytes)
    }

    #[test]
    fn canonical_codes_decode_msb_first() {
        // Lengths {1,2,3,3} -> codes 0, 10, 110, 111.
        let vlc = PrefixCode::from_lengths(&[1, 2, 3, 3], &[10, 11, 12, 13]).unwrap();
        let mut w = BitWriter::new();
        w.write_code(0b0, 1);
        w.write_code(0b10, 2);
        w.write_code(0b110, 3);
        w.write_code(0b111, 3);
        w.write_code(0b0, 1);
        let bytes = w.into_bytes();
        let mut br = reader(&bytes);
        assert_eq!(vlc.read(&mut br).unwrap(), 10);
        assert_eq!(vlc.read(&mut br).unwrap(), 11);
        assert_eq!(vlc.read(&mut br).unwrap(), 12);
        assert_eq!(vlc.read(&mut br).unwrap(), 13);
        assert_eq!(vlc.read(&mut br).unwrap(), 10);
    }

    #[test]
    fn invalid_prefix_is_rejected() {
        // Lengths {2,2,3,3} -> codes 00, 01, 100, 101; 11 has no code.
        let vlc = PrefixCode::from_lengths(&[2, 2, 3, 3], &[0, 1, 2, 3]).unwrap();
        let mut w = BitWriter::new();
        w.write_code(0b11, 2);
        w.write_code(0b0, 1);
        let bytes = w.into_bytes();
        let mut br = reader(&bytes);
        assert_eq!(
            vlc.read(&mut br),
            Err(JxlError::InvalidData("invalid prefix code"))
        );
    }

    #[test]
    fn overdetermined_tree_is_rejected() {
        // Three 1-bit codes cannot be a prefix code.
        assert!(PrefixCode::from_lengths(&[1, 1, 1], &[0, 1, 2]).is_err());
        // Non-canonical order (a longer code before a shorter one).
        assert!(PrefixCode::from_lengths(&[3, 1], &[0, 1]).is_err());
    }

    #[test]
    fn empty_code_is_rejected() {
        let vlc = PrefixCode::from_lengths(&[0, 0], &[0, 1]).unwrap();
        let bytes = [0u8; 1];
        let mut br = reader(&bytes);
        assert!(vlc.read(&mut br).is_err());
    }

    #[test]
    fn tail_fallback_decodes_without_padding() {
        // Table is 2 bits wide; only the last bit of the byte is available.
        let vlc = PrefixCode::from_lengths(&[1, 2], &[0, 1]).unwrap();
        // Code 0 (len 1) at the very end of the input.
        let mut br = BitReader::at(&[0b0000_0000], 7);
        assert_eq!(vlc.read(&mut br).unwrap(), 0);
        // A single 1 bit is only a prefix of code 10; reading the second bit
        // must fail with Truncated instead of inventing a zero.
        let mut br = BitReader::at(&[0b1000_0000], 7);
        assert_eq!(vlc.read(&mut br), Err(JxlError::Truncated));
    }

    #[test]
    fn raw_table_decodes_lsb_index() {
        // Stream 00 10 1110: index 0 -> symbol 0, index 13 -> symbol 4,
        // index 7 -> symbol 1.
        let mut w = BitWriter::new();
        w.write_bits(0b00, 2);
        w.write_bits(0b01, 2);
        w.write_bits(0b0111, 4);
        let bytes = w.into_bytes();
        let mut br = reader(&bytes);
        assert_eq!(read_raw_table(&mut br, &LEVEL0_TABLE, 4).unwrap(), 0);
        assert_eq!(read_raw_table(&mut br, &LEVEL0_TABLE, 4).unwrap(), 4);
        assert_eq!(read_raw_table(&mut br, &LEVEL0_TABLE, 4).unwrap(), 1);
    }

    #[test]
    fn raw_table_tail_fallback() {
        // Only two bits of the byte are available: index 0, 2-bit code.
        let mut br = BitReader::at(&[0b0000_0000], 6);
        assert_eq!(read_raw_table(&mut br, &LEVEL0_TABLE, 4).unwrap(), 0);
        // The 3-bit code at index 3 becomes a prefix, then the input ends.
        let mut br = BitReader::at(&[0b1100_0000], 6);
        assert_eq!(
            read_raw_table(&mut br, &LEVEL0_TABLE, 4),
            Err(JxlError::Truncated)
        );
    }
}
