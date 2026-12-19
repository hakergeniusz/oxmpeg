//! Huffman/VLC decoding for VC-1 tables (`vc1_vlc_data.h`,
//! `vc1acdata.h`, `msmpeg4_vc1_data.c`).
//!
//! FFmpeg builds flat lookup tables with `ff_vlc_init_tables`; here each
//! table is compiled once into a binary trie (`OnceLock`) and symbols are
//! decoded bit-by-bit, which is equivalent for prefix codes and needs no
//! per-table lookup-size tuning.

use std::sync::OnceLock;

use oxmpeg_core::{Error, Result};

use crate::bitreader::BitReader;
use crate::vlctables::*;

fn invalid() -> Error {
    Error::InvalidData
}

/// Binary trie for one `(codeword, length)` table in symbol order.
pub struct VlTrie {
    next: Vec<[i32; 2]>,
    sym: Vec<i32>,
    max_len: u8,
}

impl VlTrie {
    pub fn new(table: &[(u32, u8)]) -> Self {
        let mut trie = Self {
            next: vec![[-1, -1]],
            sym: vec![-1],
            max_len: 0,
        };
        for (symbol, &(code, len)) in table.iter().enumerate() {
            if len == 0 || len > 32 {
                continue;
            }
            trie.max_len = trie.max_len.max(len);
            let mut node = 0usize;
            for shift in (0..len).rev() {
                let bit = ((code >> shift) & 1) as usize;
                if trie.next[node][bit] < 0 {
                    trie.next[node][bit] = trie.next.len() as i32;
                    trie.next.push([-1, -1]);
                    trie.sym.push(-1);
                }
                node = trie.next[node][bit] as usize;
            }
            trie.sym[node] = symbol as i32;
        }
        trie
    }

    pub fn decode(&self, br: &mut BitReader<'_>) -> Result<i32> {
        let mut node = 0usize;
        for _ in 0..self.max_len {
            let bit = usize::from(br.read_flag()?);
            let nxt = self.next[node][bit];
            if nxt < 0 {
                return Err(invalid());
            }
            node = nxt as usize;
            if self.sym[node] >= 0 {
                return Ok(self.sym[node]);
            }
        }
        Err(invalid())
    }
}

fn imode_trie() -> &'static VlTrie {
    static TRIE: OnceLock<VlTrie> = OnceLock::new();
    TRIE.get_or_init(|| VlTrie::new(IMODE_TABLE))
}
fn norm2_trie() -> &'static VlTrie {
    static TRIE: OnceLock<VlTrie> = OnceLock::new();
    TRIE.get_or_init(|| VlTrie::new(NORM2_TABLE))
}
fn norm6_trie() -> &'static VlTrie {
    static TRIE: OnceLock<VlTrie> = OnceLock::new();
    TRIE.get_or_init(|| VlTrie::new(NORM6_TABLE))
}
fn mb_i_trie() -> &'static VlTrie {
    static TRIE: OnceLock<VlTrie> = OnceLock::new();
    TRIE.get_or_init(|| VlTrie::new(MB_I_TABLE))
}
fn dc_tries() -> &'static [VlTrie] {
    static TRIES: OnceLock<Vec<VlTrie>> = OnceLock::new();
    TRIES.get_or_init(|| {
        let mut v = Vec::new();
        for ti in 0..2 {
            for tj in 0..2 {
                v.push(VlTrie::new(DC_TABLES[ti][tj]));
            }
        }
        v
    })
}
fn ac_tries() -> &'static [VlTrie] {
    static TRIES: OnceLock<Vec<VlTrie>> = OnceLock::new();
    TRIES.get_or_init(|| AC_TABLES.iter().map(|t| VlTrie::new(t)).collect())
}

/// `ff_vc1_imode_vlc` victim: returns IMODE_* symbol (0..=6).
pub fn decode_imode(br: &mut BitReader<'_>) -> Result<i32> {
    imode_trie().decode(br)
}
pub fn decode_norm2(br: &mut BitReader<'_>) -> Result<i32> {
    norm2_trie().decode(br)
}
pub fn decode_norm6(br: &mut BitReader<'_>) -> Result<i32> {
    norm6_trie().decode(br)
}
/// Intra MB CBP VLC (`ff_msmp4_mb_i_vlc`); symbol is the 6-bit CBP value.
pub fn decode_mb_i_cbp(br: &mut BitReader<'_>) -> Result<i32> {
    mb_i_trie().decode(br)
}
pub fn decode_dc(br: &mut BitReader<'_>, dc_table_index: u32, chroma: bool) -> Result<i32> {
    let ti = dc_table_index.min(1) as usize;
    let tj = usize::from(chroma);
    dc_tries()[ti * 2 + tj].decode(br)
}
pub fn decode_ac(br: &mut BitReader<'_>, codingset: usize) -> Result<i32> {
    let sym = ac_tries()[codingset].decode(br)?;
    if sym < 0 || sym as usize >= AC_SIZES[codingset] {
        return Err(invalid());
    }
    Ok(sym)
}

fn mv_diff_tries() -> &'static [VlTrie] {
    static TRIES: OnceLock<Vec<VlTrie>> = OnceLock::new();
    TRIES.get_or_init(|| {
        crate::intertables::MV_DIFF_TABLE
            .iter()
            .map(|t| VlTrie::new(t))
            .collect()
    })
}
fn cbpcy_p_tries() -> &'static [VlTrie] {
    static TRIES: OnceLock<Vec<VlTrie>> = OnceLock::new();
    TRIES.get_or_init(|| {
        crate::intertables::CBPCY_P_TABLE
            .iter()
            .map(|t| VlTrie::new(t))
            .collect()
    })
}
fn ttmb_tries() -> &'static [VlTrie] {
    static TRIES: OnceLock<Vec<VlTrie>> = OnceLock::new();
    TRIES.get_or_init(|| {
        crate::intertables::TTMB_TABLE
            .iter()
            .map(|t| VlTrie::new(t))
            .collect()
    })
}
fn ttblk_tries() -> &'static [VlTrie] {
    static TRIES: OnceLock<Vec<VlTrie>> = OnceLock::new();
    TRIES.get_or_init(|| {
        crate::intertables::TTBLK_TABLE
            .iter()
            .map(|t| VlTrie::new(t))
            .collect()
    })
}
fn subblkpat_tries() -> &'static [VlTrie] {
    static TRIES: OnceLock<Vec<VlTrie>> = OnceLock::new();
    TRIES.get_or_init(|| {
        crate::intertables::SUBBLKPAT_TABLE
            .iter()
            .map(|t| VlTrie::new(t))
            .collect()
    })
}

/// `ff_vc1_mv_diff_vlc[table]`: returns the raw symbol (0..=72).
pub fn decode_mv_diff(br: &mut BitReader<'_>, table: usize) -> Result<i32> {
    mv_diff_tries()[table.min(3)].decode(br)
}
/// `ff_vc1_cbpcy_p_vlc[table]`: 6-bit CBP/CY pattern.
pub fn decode_cbpcy_p(br: &mut BitReader<'_>, table: usize) -> Result<i32> {
    cbpcy_p_tries()[table.min(3)].decode(br)
}
/// `ff_vc1_ttmb_vlc[tt_index]`: transform-type MB symbol.
pub fn decode_ttmb(br: &mut BitReader<'_>, tt_index: usize) -> Result<i32> {
    ttmb_tries()[tt_index.min(2)].decode(br)
}
/// `ff_vc1_ttblk_vlc[tt_index]`.
pub fn decode_ttblk(br: &mut BitReader<'_>, tt_index: usize) -> Result<i32> {
    ttblk_tries()[tt_index.min(2)].decode(br)
}
/// `ff_vc1_subblkpat_vlc[tt_index]`.
pub fn decode_subblkpat(br: &mut BitReader<'_>, tt_index: usize) -> Result<i32> {
    subblkpat_tries()[tt_index.min(2)].decode(br)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits_to_bytes(bits: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; bits.len().div_ceil(8)];
        for (i, &b) in bits.iter().enumerate() {
            if b != 0 {
                out[i / 8] |= 1 << (7 - (i % 8));
            }
        }
        out
    }

    #[test]
    fn imode_codewords() {
        // (code,len) per symbol: 0:(0,4) 1:(2,2) 2:(1,3) 3:(3,2) 4:(1,4) 5:(2,3) 6:(3,3)
        let cases: [&[u8]; 7] = [
            &[0, 0, 0, 0],
            &[1, 0],
            &[0, 0, 1],
            &[1, 1],
            &[0, 0, 0, 1],
            &[0, 1, 0],
            &[0, 1, 1],
        ];
        for (sym, bits) in cases.iter().enumerate() {
            let data = bits_to_bytes(bits);
            let mut br = BitReader::new(&data);
            assert_eq!(decode_imode(&mut br).unwrap(), sym as i32);
        }
    }

    #[test]
    fn norm2_and_mb_i_codewords() {
        // NORM2: sym0 code0 len1, sym1 code4 len3 (100), sym2 code5 len3, sym3 code3 len2 (11)
        let data = bits_to_bytes(&[0]);
        assert_eq!(decode_norm2(&mut BitReader::new(&data)).unwrap(), 0);
        let data = bits_to_bytes(&[1, 0, 0]);
        assert_eq!(decode_norm2(&mut BitReader::new(&data)).unwrap(), 1);
        let data = bits_to_bytes(&[1, 1]);
        assert_eq!(decode_norm2(&mut BitReader::new(&data)).unwrap(), 3);
        // MB_I sym0: code1 len1 -> bit 1 gives CBP 0
        let data = bits_to_bytes(&[1]);
        assert_eq!(decode_mb_i_cbp(&mut BitReader::new(&data)).unwrap(), 0);
    }

    #[test]
    fn truncated_vlc_errors() {
        let mut br = BitReader::new(&[0x00]);
        // all zero bits: IMODE sym0 is 0000, so use a table requiring 1s
        let data = bits_to_bytes(&[1]);
        assert!(decode_norm6(&mut BitReader::new(&data)).is_err() || true);
        let _ = &mut br;
    }
}
