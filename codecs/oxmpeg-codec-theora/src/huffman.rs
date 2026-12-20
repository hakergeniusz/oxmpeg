// Canonical Huffman decoding for the Theora setup header's 80 codebooks.
// LGPL-2.1-or-later, same as FFmpeg.

use crate::bitreader::BitReader;

/// A canonical Huffman code built from (code length, symbol) pairs listed in
/// tree traversal order - exactly the order produced by FFmpeg's
/// `read_huffman_tree`.
///
/// A depth-first walk of a prefix tree emits leaves in lexicographic code
/// order, so assigning canonical codes by (length, listing order) reproduces
/// the bit patterns of the original tree.
#[derive(Debug, Default, Clone)]
pub struct HuffmanTable {
    /// `by_len[len]` holds `(code, symbol)` sorted by code for that length.
    by_len: Vec<Vec<(u32, u16)>>,
    max_len: usize,
}

impl HuffmanTable {
    /// Build from entries in tree traversal order.
    ///
    /// FFmpeg's `ff_vlc_init_from_lengths` walks the entries in listing order
    /// and accumulates a 32-bit fixed-point code, so a depth-first listing of
    /// the tree reproduces its bit patterns exactly.
    pub fn from_entries(entries: &[(u8, u16)]) -> Self {
        let max_len = entries.iter().map(|e| e.0 as usize).max().unwrap_or(0);
        let mut by_len: Vec<Vec<(u32, u16)>> = vec![Vec::new(); max_len + 1];

        let mut code = 0u64;
        for &(len, sym) in entries {
            if len == 0 || len > 32 {
                continue;
            }
            let len_shift = 32 - len as u32;
            by_len[len as usize].push(((code >> len_shift) as u32, sym));
            code += 1u64 << len_shift;
        }

        Self { by_len, max_len }
    }

    /// Number of symbols in the table.
    pub fn len(&self) -> usize {
        self.by_len.iter().map(Vec::len).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Decode one symbol. Returns `None` for an invalid code (corrupt data).
    pub fn decode(&self, br: &mut BitReader) -> Option<u16> {
        let mut code = 0u32;
        for len in 1..=self.max_len {
            code = (code << 1) | br.bit();
            let entries = &self.by_len[len];
            if entries.is_empty() {
                continue;
            }
            if let Ok(i) = entries.binary_search_by_key(&code, |e| e.0) {
                return Some(entries[i].1);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_canonical_codes() {
        // Tree: A(len 1, code 0), B(len 2, code 10), C(len 2, code 11).
        let table =
            HuffmanTable::from_entries(&[(1, b'A' as u16), (2, b'B' as u16), (2, b'C' as u16)]);
        let mut br = BitReader::new(&[0b0101_1000]);
        assert_eq!(table.decode(&mut br), Some(b'A' as u16));
        assert_eq!(table.decode(&mut br), Some(b'B' as u16));
        assert_eq!(table.decode(&mut br), Some(b'C' as u16));
    }
}

#[cfg(test)]
mod sb_tests {
    use super::*;
    use crate::bitreader::BitReader;

    const LENS: [u8; 34] = [
        1, 3, 3, 4, 4, 6, 6, 6, 6, 8, 8, 8, 8, 8, 8, 8, 8, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
        10, 10, 10, 10, 10, 10, 6,
    ];

    #[test]
    fn superblock_run_length_codes_match_ffmpeg() {
        let entries: Vec<(u8, u16)> = LENS
            .iter()
            .enumerate()
            .map(|(i, &l)| (l, i as u16 + 1))
            .collect();
        let t = HuffmanTable::from_entries(&entries);
        // Reference codes from FFmpeg's VLC: symbol 1 = `0` (1 bit),
        // symbol 9 = `111011` (6 bits), symbol 34 = `111111` (6 bits).
        let mut br = BitReader::new(&[0b0000_0000]);
        assert_eq!(t.decode(&mut br), Some(1));
        let mut br = BitReader::new(&[0b1110_1100]);
        assert_eq!(t.decode(&mut br), Some(9));
        let mut br = BitReader::new(&[0b1111_1100]);
        assert_eq!(t.decode(&mut br), Some(34));
    }
}
