//! Entropy coding for MPEG-1/2 video macroblocks and blocks.
//!
//! Ports the writing side of FFmpeg's `mpeg1_encode_block`,
//! `mpeg1_encode_motion`, `encode_mb_skip_run` and `encode_dc`
//! (libavcodec/mpeg12enc.c) on top of the raw `[code, bits]` tables shared
//! with the decoder in `oxmpeg-codec-mpegvideo`.

use oxmpeg_codec_mpegvideo::tables::{
    DC_CHROMA_BITS, DC_CHROMA_CODE, DC_LUM_BITS, DC_LUM_CODE, MB_ADDR_INCR_TABLE,
    MB_MOTION_VECTOR_TABLE, MB_PAT_TABLE, MPEG1_VLC_TABLE, MPEG12_LEVEL, MPEG12_RL_NB_ELEMS,
    MPEG12_RUN, ZIGZAG_DIRECT,
};

use crate::bitwriter::BitWriter;

/// Precomputed run/level lookup tables for the MPEG-1/2 AC codebooks
/// (FFmpeg `ff_rl_init_level_run` output).
#[derive(Debug, Clone)]
pub struct EncTables {
    /// Largest level available in the VLC table for each run.
    pub max_level: [u8; 64],
    /// First VLC table index for each run (`index_run[run] + level - 1`
    /// selects the code for a run/level pair).
    pub index_run: [u8; 64],
}

impl Default for EncTables {
    fn default() -> Self {
        Self::new()
    }
}

impl EncTables {
    pub fn new() -> Self {
        let mut max_level = [0u8; 64];
        let mut index_run = [MPEG12_RL_NB_ELEMS as u8; 64];
        for i in 0..MPEG12_RL_NB_ELEMS {
            let run = MPEG12_RUN[i] as usize;
            let level = MPEG12_LEVEL[i] as u8;
            if index_run[run] == MPEG12_RL_NB_ELEMS as u8 {
                index_run[run] = i as u8;
            }
            if level > max_level[run] {
                max_level[run] = level;
            }
        }
        Self {
            max_level,
            index_run,
        }
    }
}

/// Write the coded representation of an intra DC difference
/// (FFmpeg `encode_dc`).
pub fn write_dc(w: &mut BitWriter, diff: i32, component: usize) {
    let adiff = diff.unsigned_abs();
    let cat = if adiff == 0 {
        0
    } else {
        32 - adiff.leading_zeros()
    } as usize;
    let (code, bits) = if component == 0 {
        (u32::from(DC_LUM_CODE[cat]), u32::from(DC_LUM_BITS[cat]))
    } else {
        (
            u32::from(DC_CHROMA_CODE[cat]),
            u32::from(DC_CHROMA_BITS[cat]),
        )
    };
    // Negative differences are transmitted in one's complement (`diff--`
    // before masking in mpeg12enc.c), which is what get_xbits() expects.
    let extra_val = if diff < 0 { diff - 1 } else { diff };
    let extra = (extra_val as u32) & ((1u32 << cat) - 1);
    w.put_bits(bits + cat as u32, (code << cat) | extra);
}

/// Write a macroblock address increment, including 33-MB escape codes
/// (FFmpeg `encode_mb_skip_run`).
pub fn write_mb_addr(w: &mut BitWriter, mut run: i32) {
    while run >= 33 {
        w.put_bits(11, 0x008);
        run -= 33;
    }
    let e = &MB_ADDR_INCR_TABLE[run as usize];
    w.put_bits(u32::from(e[1]), u32::from(e[0]));
}

/// Write a differential motion vector (FFmpeg `mpeg1_encode_motion`).
pub fn write_motion(w: &mut BitWriter, val: i32, f_code: i32) {
    if val == 0 {
        // Zero vector: ff_mpeg12_mbMotionVectorTable[0].
        w.put_bits(1, 1);
        return;
    }
    let bit_size = (f_code - 1) as u32;
    let range = 1i32 << bit_size;
    let val = sign_extend(val, 5 + bit_size as i32);
    let (code, bits, sign) = if val >= 0 {
        let v = val - 1;
        ((v >> bit_size) + 1, v & (range - 1), 0)
    } else {
        let v = -val - 1;
        ((v >> bit_size) + 1, v & (range - 1), 1)
    };
    let e = &MB_MOTION_VECTOR_TABLE[code as usize];
    w.put_bits(u32::from(e[1]), u32::from(e[0]));
    w.put_bits(1, sign);
    if bit_size > 0 {
        w.put_bits(bit_size, bits as u32);
    }
}

/// Write the coded block pattern for a macroblock
/// (FFmpeg `mpeg1_encode_mb_internal` pattern code).
pub fn write_mb_pattern(w: &mut BitWriter, cbp: u32, chroma_y_shift: bool) {
    if chroma_y_shift {
        let e = &MB_PAT_TABLE[cbp as usize];
        w.put_bits(u32::from(e[1]), u32::from(e[0]));
    } else {
        let e = &MB_PAT_TABLE[(cbp >> 2) as usize];
        w.put_bits(u32::from(e[1]), u32::from(e[0]));
        w.put_sbits(2, cbp as i32);
    }
}

fn sign_extend(val: i32, bits: i32) -> i32 {
    let shift = 32 - bits;
    (val << shift) >> shift
}

/// Entropy-code one block (FFmpeg `mpeg1_encode_block`).
///
/// `block` holds quantised coefficients in raster order; `last_index` is
/// the last non-zero position in scan order. `intra` selects DC-difference
/// coding (which also updates `last_dc[component]`).
pub fn encode_block(
    w: &mut BitWriter,
    block: &[i16; 64],
    last_index: i32,
    intra: bool,
    n: usize,
    last_dc: &mut [i32; 3],
    tables: &EncTables,
) {
    let table_vlc = &MPEG1_VLC_TABLE;
    let mut i: i32;
    let mut last_non_zero: i32;

    if intra {
        let component = if n <= 3 { 0 } else { (n & 1) + 1 };
        let dc = i32::from(block[0]);
        let diff = dc - last_dc[component];
        write_dc(w, diff, component);
        last_dc[component] = dc;
        i = 1;
        last_non_zero = 0;
    } else {
        // The first coefficient is special: run 0 with level +-1 has a
        // dedicated 2-bit code.
        let level = i32::from(block[0]);
        if level.abs() == 1 {
            let sign = (level >> 31) as u32; // 1 for negative
            w.put_bits(2, sign | 0x02);
            i = 1;
            last_non_zero = 0;
        } else {
            // Re-enter the generic loop at scan position 0.
            i = 0;
            last_non_zero = -1;
        }
    }

    while i <= last_index {
        let j = ZIGZAG_DIRECT[i as usize] as usize;
        let level = i32::from(block[j]);
        if level != 0 {
            let run = i - last_non_zero - 1;
            encode_coef(w, level, run, table_vlc, tables);
            last_non_zero = i;
        }
        i += 1;
    }
    write_eob(w, table_vlc);
}

fn encode_coef(
    w: &mut BitWriter,
    level: i32,
    run: i32,
    table_vlc: &[[u16; 2]],
    tables: &EncTables,
) {
    let alevel = level.unsigned_abs();
    let sign = (level >> 31) as u32 & 1;
    if alevel <= u32::from(tables.max_level[run as usize]) {
        let code = tables.index_run[run as usize] as usize + alevel as usize - 1;
        let e = &table_vlc[code];
        w.put_bits(u32::from(e[1]) + 1, (u32::from(e[0]) << 1) | sign);
    } else {
        // Escape: 000001 + run (both VLC tables share the escape prefix).
        w.put_bits(12, (0x01 << 6) | run as u32);
        // MPEG-2 escape level is 12-bit two's complement.
        w.put_sbits(12, level);
    }
}

fn write_eob(w: &mut BitWriter, table_vlc: &[[u16; 2]]) {
    let e = &table_vlc[112];
    w.put_bits(u32::from(e[1]), u32::from(e[0]));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_run_tables_match_reference() {
        let t = EncTables::new();
        // Run 0 has levels 1..=40; run 1 has 1..=18.
        assert_eq!(t.max_level[0], 40);
        assert_eq!(t.index_run[0], 0);
        assert_eq!(t.max_level[1], 18);
        assert_eq!(t.index_run[1], 40);
        assert_eq!(t.max_level[2], 5);
        assert_eq!(t.index_run[2], 58);
    }

    #[test]
    fn dc_category_encoding() {
        // diff 0: category 0, luma code 100 (3 bits).
        let mut w = BitWriter::new();
        write_dc(&mut w, 0, 0);
        assert_eq!(w.finish(), vec![0b1000_0000]);
        // diff 255: category 8, 6-bit code 111111 + 8 amplitude bits = 14 bits.
        let mut w = BitWriter::new();
        write_dc(&mut w, 255, 0);
        assert_eq!(w.finish().len(), 2);
    }

    #[test]
    fn dc_negative_is_ones_complement() {
        // -64: category 7, amplitude is the 7-bit one's complement (63).
        let mut w = BitWriter::new();
        write_dc(&mut w, -64, 0);
        let bytes = w.finish();
        let mut bits = Vec::new();
        for b in bytes {
            for i in (0..8).rev() {
                bits.push((b >> i) & 1);
            }
        }
        // DC luma VLC for category 7 is 111110 (6 bits).
        assert_eq!(&bits[..6], &[1, 1, 1, 1, 1, 0]);
        let amp: u32 = bits[6..13].iter().fold(0, |a, &b| (a << 1) | u32::from(b));
        assert_eq!(amp, 63);
        // get_xbits(): MSB 0 means value - (2^7 - 1).
        assert_eq!(amp as i32 - 127, -64);
    }

    #[test]
    fn motion_zero_is_one_bit() {
        let mut w = BitWriter::new();
        write_motion(&mut w, 0, 7);
        assert_eq!(w.finish(), vec![0b1000_0000]);
    }

    #[test]
    fn mb_addr_escape() {
        let mut w = BitWriter::new();
        write_mb_addr(&mut w, 34);
        // 33 escape (11 bits) then table[1] (3 bits: 011).
        let out = w.finish();
        assert_eq!(out, vec![0x01, 0x0C]);
    }
}
