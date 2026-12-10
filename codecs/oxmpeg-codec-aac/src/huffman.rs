//! Huffman decoding built from FFmpeg's `(code, length)` table pairs.
//!
//! FFmpeg builds `VLC` tables at runtime from the same arrays; a plain binary
//! tree gives identical symbol decisions with no table-layout dependency.

use crate::bitreader::BitReader;

/// A binary Huffman decoding tree.
#[derive(Debug, Clone)]
pub struct Huffman {
    /// `nodes[i][bit]`: -1 = empty, >= 0 = child node, <= -2 = leaf symbol
    /// `-child - 2`.
    nodes: Vec<[i32; 2]>,
    /// Longest code length, used to bound the walk on corrupt input.
    max_bits: usize,
}

impl Huffman {
    /// Build a tree from MSB-first code words and their lengths.
    pub fn from_codes<T: Copy + Into<u32>>(codes: &[T], bits: &[u8]) -> Self {
        Self::from_codes_with_symbols(codes, bits, None)
    }

    /// Build a tree that maps each code word to `symbols[i]` instead of `i`,
    /// matching FFmpeg's `ff_vlc_init_tables_sparse(..., symbols, ...)`.
    pub fn from_codes_with_symbols<T: Copy + Into<u32>>(
        codes: &[T],
        bits: &[u8],
        symbols: Option<&[u16]>,
    ) -> Self {
        assert_eq!(codes.len(), bits.len());
        if let Some(s) = symbols {
            assert_eq!(s.len(), codes.len());
        }
        let mut nodes: Vec<[i32; 2]> = vec![[-1, -1]];
        let mut max_bits = 0;
        for (sym, (&code, &len)) in codes.iter().zip(bits).enumerate() {
            let code: u32 = code.into();
            let sym = symbols.map_or(sym as u16, |s| s[sym]);
            if len == 0 {
                continue;
            }
            max_bits = max_bits.max(len as usize);
            let mut cur = 0usize;
            for i in (0..len).rev() {
                let bit = ((code >> i) & 1) as usize;
                if i == 0 {
                    nodes[cur][bit] = -(sym as i32) - 2;
                } else {
                    let next = nodes[cur][bit];
                    if next >= 0 {
                        cur = next as usize;
                    } else {
                        assert_eq!(next, -1, "prefix code collision at symbol {sym}");
                        let new = nodes.len();
                        nodes.push([-1, -1]);
                        nodes[cur][bit] = new as i32;
                        cur = new;
                    }
                }
            }
        }
        Self { nodes, max_bits }
    }

    /// Decode one symbol. Returns `None` on an invalid code.
    #[inline]
    pub fn decode(&self, br: &mut BitReader<'_>) -> Option<u16> {
        let mut cur = 0usize;
        for _ in 0..self.max_bits {
            let bit = usize::from(br.get_bit());
            let next = self.nodes[cur][bit];
            if next <= -2 {
                return Some((-next - 2) as u16);
            } else if next >= 0 {
                cur = next as usize;
            } else {
                return None;
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_simple_codes() {
        // Symbols: 0 -> "0", 1 -> "10", 2 -> "11".
        let codes: [u32; 3] = [0b0, 0b10, 0b11];
        let bits = [1, 2, 2];
        let h = Huffman::from_codes(&codes, &bits);
        // 0 | 10 | 11 | 0, right-padded to a byte.
        let data = [0b0101_1000];
        let mut br = BitReader::new(&data);
        assert_eq!(h.decode(&mut br), Some(0));
        assert_eq!(h.decode(&mut br), Some(1));
        assert_eq!(h.decode(&mut br), Some(2));
        assert_eq!(h.decode(&mut br), Some(0));
    }

    #[test]
    fn rejects_incomplete_code() {
        let codes: [u32; 1] = [0b0];
        let bits = [1];
        let h = Huffman::from_codes(&codes, &bits);
        // 0 then a lone 1 bit, which has no code.
        let data = [0b0100_0000];
        let mut br = BitReader::new(&data);
        assert_eq!(h.decode(&mut br), Some(0));
        assert_eq!(h.decode(&mut br), None);
    }
}
