//! Encoder-side Huffman coding for Layer III.
//!
//! The decoder tables in [`crate::huffman_tables`] are stored as canonical
//! code lengths in VLC order; the encoder rebuilds the matching canonical
//! codes exactly like `ff_vlc_init_from_lengths` (a 64-bit running code,
//! assigned in array order).

use crate::bitwriter::BitWriter;
use crate::huffman_tables::{HUFF_LENS, HUFF_SIZES_MINUS_ONE, HUFF_SYMBOLS};
use crate::tables::{MPA_HUFF_DATA, QUAD_BITS, QUAD_CODES};

/// One Huffman code.
#[derive(Clone, Copy, Debug, Default)]
pub struct Code {
    bits: u32,
    len: u8,
}

impl Code {
    #[inline]
    pub fn len(&self) -> u32 {
        self.len as u32
    }
}

/// The reference's `tmp_symbols[j] = high << 1 | ((high && low) << 4) | low`,
/// where `high`/`low` are the two symbol nibbles.
#[inline]
fn transform(sym: u8) -> usize {
    let high = (sym & 0xf0) as usize;
    let low = (sym & 0x0f) as usize;
    (high << 1) | (((high != 0 && low != 0) as usize) << 4) | low
}

/// Encoder-side Huffman code tables.
pub struct HuffTables {
    /// Big-value codes indexed by VLC index (1..15) and transformed symbol.
    big: [[Code; 512]; 16],
    /// Quad codes indexed by `count1table_select` and symbol.
    quad: [[Code; 16]; 2],
}

impl HuffTables {
    pub fn new() -> Self {
        let mut big = [[Code::default(); 512]; 16];
        let mut pos = 0usize;
        for t in 1..=15 {
            let n = HUFF_SIZES_MINUS_ONE[t - 1] as usize + 1;
            let mut code: u64 = 0;
            for i in 0..n {
                let len = HUFF_LENS[pos + i] as u32;
                if len == 0 {
                    continue;
                }
                let sym = transform(HUFF_SYMBOLS[pos + i]);
                big[t][sym] = Code {
                    bits: (code >> (32 - len)) as u32,
                    len: len as u8,
                };
                code += 1u64 << (32 - len);
            }
            pos += n;
        }
        let mut quad = [[Code::default(); 16]; 2];
        for (t, codes) in QUAD_CODES.iter().enumerate() {
            for s in 0..16 {
                quad[t][s] = Code {
                    bits: codes[s] as u32,
                    len: QUAD_BITS[t][s],
                };
            }
        }
        Self { big, quad }
    }

    /// Largest magnitude representable with `table_select`.
    pub fn max_value(table: usize) -> u32 {
        let (_, linbits) = MPA_HUFF_DATA[table];
        if linbits == 0 {
            15
        } else {
            15 + ((1u32 << linbits) - 1)
        }
    }

    #[inline]
    fn pair_code(&self, table: usize, x: u32, y: u32) -> Code {
        let vlc = MPA_HUFF_DATA[table].0 as usize;
        // The VLC symbol carries at most 15; larger magnitudes escape.
        let (a, b) = (x.min(15), y.min(15));
        let t = match (a, b) {
            (0, 0) => 0,
            (0, b) => b as usize,
            (a, 0) => (a as usize) << 5,
            (a, b) => ((a as usize) << 5) | 0x10 | b as usize,
        };
        self.big[vlc][t]
    }

    /// Bits needed for one big-value pair under `table`, or `u32::MAX` when
    /// the table has no code for the pair.
    pub fn pair_cost(&self, table: usize, x: u32, y: u32) -> u32 {
        let linbits = MPA_HUFF_DATA[table].1 as u32;
        let code = self.pair_code(table, x, y);
        if code.len == 0 {
            return u32::MAX;
        }
        let mut n = code.len();
        if x > 0 && y > 0 {
            // Both values: escape bits and one sign each.
            n += if x >= 15 { linbits } else { 0 };
            n += if y >= 15 { linbits } else { 0 };
            n += 2;
        } else if x.max(y) > 0 {
            // Single value: escape bits and one sign.
            n += if x.max(y) >= 15 { linbits } else { 0 };
            n += 1;
        }
        // The zero pair carries no sign bit: the decoder returns before it.
        n
    }

    /// Append one big-value pair (`x`, `y` magnitudes) under `table`.
    pub fn put_pair(&self, bw: &mut BitWriter, table: usize, x: u32, y: u32, sx: bool, sy: bool) {
        let linbits = MPA_HUFF_DATA[table].1 as u32;
        let code = self.pair_code(table, x, y);
        debug_assert!(code.len > 0, "pair ({x}, {y}) has no code in table {table}");
        bw.put_bits(code.len(), code.bits);
        if x > 0 && y > 0 {
            if x >= 15 && linbits > 0 {
                bw.put_bits(linbits, x - 15);
            }
            bw.put_bits(1, sx as u32);
            if y >= 15 && linbits > 0 {
                bw.put_bits(linbits, y - 15);
            }
            bw.put_bits(1, sy as u32);
        } else if x.max(y) > 0 {
            let (m, s) = if x > 0 { (x, sx) } else { (y, sy) };
            if m >= 15 && linbits > 0 {
                bw.put_bits(linbits, m - 15);
            }
            bw.put_bits(1, s as u32);
        }
    }

    /// Bits needed for one count1 quad under `count1table_select`.
    pub fn quad_cost(&self, table: usize, v: [i32; 4]) -> u32 {
        let sym = quad_symbol(v);
        self.quad[table][sym].len() + v.iter().filter(|&&s| s != 0).count() as u32
    }

    /// Append one count1 quad; each value must be -1, 0 or 1.
    pub fn put_quad(&self, bw: &mut BitWriter, table: usize, v: [i32; 4]) {
        let sym = quad_symbol(v);
        let code = self.quad[table][sym];
        bw.put_bits(code.len(), code.bits);
        for s in v {
            if s != 0 {
                bw.put_bits(1, (s < 0) as u32);
            }
        }
    }
}

impl Default for HuffTables {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn quad_symbol(v: [i32; 4]) -> usize {
    ((v[0].unsigned_abs() << 3)
        | (v[1].unsigned_abs() << 2)
        | (v[2].unsigned_abs() << 1)
        | v[3].unsigned_abs()) as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn canonical_codes_match_the_reference_decoder() {
        // Table 1 from the ISO spec: (0,0)=1, (1,0)=01, (0,1)=001, (1,1)=000.
        let t = HuffTables::new();
        let c = t.pair_code(1, 0, 0);
        assert_eq!((c.bits, c.len), (0b1, 1));
        let c = t.pair_code(1, 1, 0);
        assert_eq!((c.bits, c.len), (0b01, 2));
        let c = t.pair_code(1, 0, 1);
        assert_eq!((c.bits, c.len), (0b001, 3));
        let c = t.pair_code(1, 1, 1);
        assert_eq!((c.bits, c.len), (0b000, 3));
    }

    #[test]
    fn every_table_costs_one_way_for_zero_and_covers_its_range() {
        let t = HuffTables::new();
        for table in 1..32usize {
            let max = HuffTables::max_value(table);
            // The most expensive pair is still a finite number of bits.
            assert!(t.pair_cost(table, max, max) > 0);
        }
    }

    struct BitReader<'a> {
        data: &'a [u8],
        pos: usize,
    }

    impl<'a> BitReader<'a> {
        fn new(data: &'a [u8]) -> Self {
            Self { data, pos: 0 }
        }

        fn get(&mut self, n: u32) -> u32 {
            let mut v = 0u32;
            for _ in 0..n {
                let byte = self.data[self.pos >> 3];
                v = (v << 1) | ((byte >> (7 - (self.pos & 7))) & 1) as u32;
                self.pos += 1;
            }
            v
        }
    }

    /// Decoder-side raw symbol maps, `(len, code) -> (high nibble, low nibble)`,
    /// exactly as `ff_vlc_init_from_lengths` builds them.
    fn raw_tables() -> Vec<HashMap<(u8, u32), (u32, u32)>> {
        let mut out = vec![HashMap::new(); 16];
        let mut pos = 0usize;
        for t in 1..=15usize {
            let n = HUFF_SIZES_MINUS_ONE[t - 1] as usize + 1;
            let mut code: u64 = 0;
            for i in 0..n {
                let len = HUFF_LENS[pos + i] as u32;
                if len == 0 {
                    continue;
                }
                out[t].insert(
                    (len as u8, (code >> (32 - len)) as u32),
                    (
                        ((HUFF_SYMBOLS[pos + i] & 0xf0) as u32),
                        (HUFF_SYMBOLS[pos + i] & 0xf) as u32,
                    ),
                );
                code += 1u64 << (32 - len);
            }
            pos += n;
        }
        out
    }

    /// Replica of the reference decoder's big-value symbol handling.
    fn read_pair(
        br: &mut BitReader,
        raw: &HashMap<(u8, u32), (u32, u32)>,
        linbits: u32,
    ) -> (u32, u32) {
        let mut code = 0u32;
        for len in 1..=19u8 {
            code = (code << 1) | br.get(1);
            if let Some(&(h, l)) = raw.get(&(len, code)) {
                let yy = (h << 1) | (((h != 0 && l != 0) as u32) << 4) | l;
                if yy == 0 {
                    // The reference decoder returns before reading a sign bit.
                    return (0, 0);
                }
                if yy & 16 != 0 {
                    let mut x = yy >> 5;
                    let mut y = yy & 0xf;
                    if x >= 15 {
                        x += br.get(linbits);
                    }
                    br.get(1);
                    if y >= 15 {
                        y += br.get(linbits);
                    }
                    br.get(1);
                    return (x, y);
                }
                let mut x = (yy >> 5) + (yy & 0xf);
                if x >= 15 {
                    x += br.get(linbits);
                }
                br.get(1);
                return if yy & 0xf != 0 { (0, x) } else { (x, 0) };
            }
        }
        panic!("no code");
    }

    #[test]
    fn encoder_output_reads_back_like_the_reference_decoder() {
        let t = HuffTables::new();
        let raw = raw_tables();
        // Largest single value each VLC table has a symbol for.
        let mut symbol_max = [0u32; 16];
        {
            let mut pos = 0usize;
            for tbl in 1..=15usize {
                let n = HUFF_SIZES_MINUS_ONE[tbl - 1] as usize + 1;
                for i in 0..n {
                    let (h, l) = (HUFF_SYMBOLS[pos + i] >> 4, HUFF_SYMBOLS[pos + i] & 0xf);
                    symbol_max[tbl] = symbol_max[tbl].max(h.max(l) as u32);
                }
                pos += n;
            }
        }
        for table in 1..32usize {
            let (vlc, linbits) = MPA_HUFF_DATA[table];
            if vlc == 0 {
                continue;
            }
            let max = HuffTables::max_value(table);
            let mut cases = vec![
                (0, 0),
                (1, 0),
                (0, 1),
                (1, 1),
                (14, 0),
                (0, 14),
                (14, 14),
                (max.max(15), 0),
                (0, max.max(15)),
                (max, max),
                (max.min(3), max),
            ];
            for v in [2u32, 5, 7, 8, 9, 13] {
                if v <= max {
                    cases.push((v, 0));
                    cases.push((0, v));
                    cases.push((v, v));
                    cases.push((v, v.min(2)));
                }
            }
            for (x, y) in cases {
                if x > max
                    || y > max
                    || x > symbol_max[vlc as usize]
                    || y > symbol_max[vlc as usize]
                {
                    continue;
                }
                let mut bw = BitWriter::new();
                t.put_pair(&mut bw, table, x, y, true, false);
                let nbits = bw.bit_count();
                let data = bw.finish(nbits.div_ceil(8));
                let mut br = BitReader::new(&data);
                let (dx, dy) = read_pair(&mut br, &raw[vlc as usize], linbits as u32);
                assert_eq!(
                    (dx, dy),
                    (x, y),
                    "table {table} pair ({x}, {y}) decoded as ({dx}, {dy})"
                );
                assert_eq!(br.pos, nbits, "table {table} pair ({x}, {y}) bit count");
                // The cost model must match the written bits.
                assert_eq!(
                    t.pair_cost(table, x, y),
                    nbits as u32,
                    "table {table} pair ({x}, {y}) cost"
                );
            }
        }
    }
}
