//! Vorbis codebooks: canonical Huffman code construction and decoding.
//!
//! Ported from FFmpeg `libavcodec/vorbisdec.c` (codebook parsing) and
//! `libavcodec/vorbis.c` (`ff_vorbis_len2vlc`, `ff_vorbis_nth_root`).

use oxmpeg_core::error::{Error, Result};

use crate::bitreader::BitReader;

/// Number of bits in the direct lookup table of a codebook decoder.
const FAST_BITS: usize = 10;

/// `ff_vorbis_nth_root`: integer `x^(1/n)`, rounded down.
pub fn nth_root(x: u32, n: u32) -> u32 {
    let mut ret = 0u32;
    loop {
        ret += 1;
        let mut j = ret;
        for _ in 0..n - 1 {
            j = j.wrapping_mul(ret);
        }
        if j > x {
            return ret - 1;
        }
    }
}

/// `ff_vorbis_len2vlc`: build canonical Vorbis codewords from code lengths.
///
/// Returns `None` where the C function returns an error (overspecified or
/// underspecified tree). Codes are assigned LSB-first, matching the bit
/// order in which a Vorbis decoder consumes them.
pub fn len2vlc(bits: &[u8]) -> Option<Vec<u32>> {
    let num = bits.len();
    let mut codes = vec![0u32; num];
    let mut exit_at_level = [0u32; 33];
    exit_at_level[0] = 404;

    let mut p = 0;
    while p < num && bits[p] == 0 {
        p += 1;
    }
    if p == num {
        return Some(codes);
    }
    if bits[p] > 32 {
        return None;
    }
    codes[p] = 0;
    for i in 0..bits[p] as usize {
        exit_at_level[i + 1] = 1u32 << i;
    }
    p += 1;

    let mut i = p;
    while i < num && bits[i] == 0 {
        i += 1;
    }
    if i == num {
        return Some(codes);
    }

    while p < num {
        if bits[p] > 32 {
            return None;
        }
        if bits[p] == 0 {
            p += 1;
            continue;
        }
        let mut i = bits[p] as usize;
        while i > 0 {
            if exit_at_level[i] != 0 {
                break;
            }
            i -= 1;
        }
        if i == 0 {
            // Overspecified tree.
            return None;
        }
        let code = exit_at_level[i];
        exit_at_level[i] = 0;
        for j in i + 1..=bits[p] as usize {
            exit_at_level[j] = code + (1u32 << (j - 1));
        }
        codes[p] = code;
        p += 1;
    }

    // No exits may be left: underspecified trees are not allowed by the spec.
    if exit_at_level[1..].iter().any(|&e| e != 0) {
        return None;
    }
    Some(codes)
}

/// A decoded Vorbis codebook.
pub struct Codebook {
    /// Vector dimension; every codeword expands to this many values.
    pub dimensions: usize,
    /// VQ codevectors (`entries * dimensions` floats); empty for codebooks
    /// with `lookup_type == 0`.
    pub codevectors: Vec<f32>,
    /// Direct lookup table over the first `FAST_BITS` bits:
    /// `>= 0` packs `symbol << 5 | length`, `< 0` is `-(trie node + 1)`.
    fast: Vec<i32>,
    /// Binary trie for codes longer than `FAST_BITS`.
    children: Vec<[i32; 2]>,
    /// Symbol at each trie node (-1 for internal nodes).
    symbols: Vec<i32>,
}

impl Codebook {
    pub fn new(dimensions: usize, lengths: &[u8], codevectors: Vec<f32>) -> Result<Self> {
        let codes = len2vlc(lengths).ok_or_else(|| {
            Error::InvalidData.with_context("vorbis codebook: invalid code lengths")
        })?;
        let max_code_len = lengths.iter().copied().max().unwrap_or(0);

        let mut children: Vec<[i32; 2]> = vec![[-1, -1]];
        let mut symbols: Vec<i32> = vec![-1];
        for (sym, (&len, &code)) in lengths.iter().zip(codes.iter()).enumerate() {
            if len == 0 {
                continue;
            }
            let mut node = 0usize;
            for i in 0..len as usize {
                let b = ((code >> i) & 1) as usize;
                match children[node][b] {
                    -1 => {
                        children.push([-1, -1]);
                        symbols.push(-1);
                        let next = children.len() - 1;
                        children[node][b] = next as i32;
                        node = next;
                    }
                    next => node = next as usize,
                }
            }
            symbols[node] = sym as i32;
        }

        // Fill the direct lookup table.
        let mut fast = vec![i32::MIN; 1 << FAST_BITS];
        let mut stack = vec![(0usize, 0u32, 0usize)]; // (node, prefix, depth)
        while let Some((node, prefix, depth)) = stack.pop() {
            if symbols[node] >= 0 {
                let entry = (symbols[node] << 5) | depth as i32;
                for suffix in 0..(1usize << (FAST_BITS - depth)) {
                    fast[(prefix as usize) | (suffix << depth)] = entry;
                }
                continue;
            }
            if depth == FAST_BITS {
                for suffix in 0..(1usize << (FAST_BITS - depth)) {
                    fast[(prefix as usize) | (suffix << depth)] = -(node as i32) - 1;
                }
                continue;
            }
            for b in 0..2 {
                let child = children[node][b];
                if child >= 0 {
                    stack.push((child as usize, prefix | ((b as u32) << depth), depth + 1));
                }
            }
        }
        // An all-zero-length codebook is legal (it only ever fails to
        // decode); otherwise the tree must be complete.
        if max_code_len > 0 && fast.contains(&i32::MIN) {
            return Err(Error::InvalidData.with_context("vorbis codebook: incomplete tree"));
        }
        for e in fast.iter_mut().filter(|e| **e == i32::MIN) {
            *e = -1; // empty codebook: every lookup reaches node 0, which has no children
        }

        Ok(Self {
            dimensions,
            codevectors,
            fast,
            children,
            symbols,
        })
    }

    /// Decode one codeword, returning its symbol index.
    ///
    /// Equivalent to FFmpeg's `get_vlc2(gb, book->vlc.table, book->nb_bits, 3)`;
    /// returns `None` for an invalid code.
    pub fn decode(&self, br: &mut BitReader<'_>) -> Option<u32> {
        let entry = self.fast[br.peek(FAST_BITS) as usize];
        if entry >= 0 {
            br.skip((entry & 31) as usize);
            return Some((entry >> 5) as u32);
        }
        let mut node = (-entry - 1) as usize;
        br.skip(FAST_BITS);
        loop {
            let b = br.bits(1) as usize;
            let child = self.children[node][b];
            if child < 0 {
                return None;
            }
            node = child as usize;
            if self.symbols[node] >= 0 {
                return Some(self.symbols[node] as u32);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nth_root_matches_integer_roots() {
        assert_eq!(nth_root(64, 2), 8);
        assert_eq!(nth_root(65, 2), 8);
        assert_eq!(nth_root(27, 3), 3);
        assert_eq!(nth_root(26, 3), 2);
        assert_eq!(nth_root(1, 4), 1);
        assert_eq!(nth_root(0, 2), 0);
    }

    #[test]
    fn len2vlc_rejects_underspecified() {
        // Two codes where the 2-bit one extends the only 1-bit code: the
        // tree is overspecified/underspecified and rejected.
        assert!(len2vlc(&[1, 2]).is_none());
        // Complete: two 1-bit codes.
        assert_eq!(len2vlc(&[1, 1]), Some(vec![0, 1]));
        // A single code returns early (FFmpeg accepts it).
        assert_eq!(len2vlc(&[1]), Some(vec![0]));
    }

    #[test]
    fn decode_roundtrip() {
        // Lengths giving a simple canonical code.
        let lengths = [2u8, 2, 2, 2];
        let book = Codebook::new(1, &lengths, Vec::new()).unwrap();
        for (sym, &len) in lengths.iter().enumerate() {
            let code = len2vlc(&lengths).unwrap()[sym];
            let mut bytes = [0u8; 4];
            for i in 0..len as usize {
                if (code >> i) & 1 != 0 {
                    bytes[i / 8] |= 1 << (i % 8);
                }
            }
            let mut br = BitReader::new(&bytes);
            assert_eq!(book.decode(&mut br), Some(sym as u32));
        }
    }

    #[test]
    fn decodes_long_codes_through_trie() {
        // Complete tree reaching 11 bits, past FAST_BITS.
        let lengths = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 11];
        let codes = len2vlc(&lengths).unwrap();
        let book = Codebook::new(1, &lengths, Vec::new()).unwrap();
        for (sym, (&len, &code)) in lengths.iter().zip(codes.iter()).enumerate() {
            let mut w = crate::testutil::BitWriter::new();
            w.put(code, len as usize);
            let mut br = BitReader::new(w.data());
            assert_eq!(book.decode(&mut br), Some(sym as u32), "sym {sym}");
        }
    }

    #[test]
    fn empty_codebook_never_decodes() {
        let book = Codebook::new(1, &[0, 0], Vec::new()).unwrap();
        let mut br = BitReader::new(&[0u8; 8]);
        assert_eq!(book.decode(&mut br), None);
    }
}
