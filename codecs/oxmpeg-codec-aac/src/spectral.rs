//! Spectral data decoding and dequantization, ported from FFmpeg
//! `libavcodec/aac/aacdec_proc_template.c` (`decode_spectrum_and_dequant`)
//! with the float vector helpers from `libavcodec/aac/aacdec_float.c`.

use std::sync::OnceLock;

use oxmpeg_core::error::{Error, Result};

use crate::bitreader::BitReader;
use crate::huffman::Huffman;
use crate::ics::{INTENSITY_BT2, Ics, NOISE_BT, Pulse};
use crate::tables::{
    CODEBOOK_MAG16, CODEBOOK_SIGNED9, CODEBOOK_UNIT3, SPECTRAL_BITS, SPECTRAL_CODES, VECTOR_IDX_02,
    VECTOR_IDX_04, VECTOR_IDX_06, VECTOR_IDX_08, VECTOR_IDX_10,
};
use crate::windows::cbrt_tab;

/// Huffman tables for spectral codebooks 1..=11.
fn spectral_huffman() -> &'static [Huffman; 11] {
    static H: OnceLock<[Huffman; 11]> = OnceLock::new();
    H.get_or_init(|| {
        // `ff_aac_codebook_vector_idx`: packed vector indices are the VLC
        // symbols, not the codebook position.
        let idx_tables: [&[u16]; 11] = [
            &VECTOR_IDX_02,
            &VECTOR_IDX_02,
            &VECTOR_IDX_02,
            &VECTOR_IDX_02,
            &VECTOR_IDX_04,
            &VECTOR_IDX_04,
            &VECTOR_IDX_06,
            &VECTOR_IDX_06,
            &VECTOR_IDX_08,
            &VECTOR_IDX_08,
            &VECTOR_IDX_10,
        ];
        std::array::from_fn(|i| {
            Huffman::from_codes_with_symbols(
                SPECTRAL_CODES[i],
                SPECTRAL_BITS[i],
                Some(idx_tables[i]),
            )
        })
    })
}

/// Linear congruential PRNG matching FFmpeg's `lcg_random`.
#[inline]
fn lcg_random(previous_val: u32) -> u32 {
    previous_val.wrapping_mul(1664525).wrapping_add(1013904223)
}

/// Decode spectral data, dequantize and scale (`decode_spectrum_and_dequant`,
/// table 4.50 / 4.6.3.3).
pub fn decode_spectrum_and_dequant(
    gb: &mut BitReader<'_>,
    pulse: Option<&Pulse>,
    ics: &Ics,
    band_type: &[u8; 128],
    sf: &[f32; 128],
    coeffs: &mut [f32; 1024],
    random_state: &mut u32,
) -> Result<()> {
    let offsets = ics.swb_offset;
    let c = 1024 / ics.num_windows;
    let huff = spectral_huffman();

    // Zero out the coefficients above max_sfb for every window.
    for g in 0..ics.num_windows {
        let from = g * 128 + offsets[ics.max_sfb] as usize;
        let to = g * 128 + c;
        coeffs[from..to].fill(0.0);
    }

    let mut idx = 0usize;
    // Start of the current window group inside `coeffs` (`coef += g_len << 7`).
    let mut group_base = 0usize;
    for g in 0..ics.num_window_groups {
        let g_len = ics.group_len[g];
        for i in 0..ics.max_sfb {
            let cbt_m1 = band_type[idx].wrapping_sub(1) as usize;
            let off = offsets[i] as usize;
            let off_len = offsets[i + 1] as usize - off;
            let tab = &huff[cbt_m1.min(10)];
            tracing::trace!(
                idx,
                band_type = band_type[idx],
                off,
                off_len,
                bit = gb.bits_count(),
                "spectral band"
            );

            // `cbt_m1 >= INTENSITY_BT2 - 1` covers ZERO_BT (wrapped to
            // usize::MAX) and the two intensity codebooks.
            if cbt_m1 >= INTENSITY_BT2 as usize - 1 {
                for group in 0..g_len {
                    let base = group_base + group * 128 + off;
                    coeffs[base..base + off_len].fill(0.0);
                }
            } else if band_type[idx] == NOISE_BT {
                for group in 0..g_len {
                    let base = group_base + group * 128 + off;
                    let cfo = &mut coeffs[base..base + off_len];
                    for v in cfo.iter_mut() {
                        *random_state = lcg_random(*random_state);
                        *v = *random_state as i32 as f32;
                    }
                    let mut band_energy = 0.0f32;
                    for &v in cfo.iter() {
                        band_energy += v * v;
                    }
                    let scale = sf[idx] / band_energy.sqrt();
                    for v in cfo.iter_mut() {
                        *v *= scale;
                    }
                }
            } else {
                match cbt_m1 >> 1 {
                    // Codebooks 1/2: four values, no sign bits.
                    0 => {
                        for group in 0..g_len {
                            let base = group_base + group * 128 + off;
                            let s = sf[idx];
                            let mut pos = base;
                            let mut len = off_len;
                            loop {
                                let cb = tab.decode(gb).ok_or(Error::InvalidData)? as u32;
                                for j in 0..4 {
                                    coeffs[pos + j] =
                                        CODEBOOK_UNIT3[((cb >> (2 * j)) & 3) as usize] * s;
                                }
                                pos += 4;
                                len -= 4;
                                if len == 0 {
                                    break;
                                }
                            }
                        }
                    }
                    // Codebooks 3/4: four values with sign bits.
                    1 => {
                        for group in 0..g_len {
                            let base = group_base + group * 128 + off;
                            let s = sf[idx];
                            let mut pos = base;
                            let mut len = off_len;
                            loop {
                                let mut cb = tab.decode(gb).ok_or(Error::InvalidData)? as u32;
                                let nnz = (cb >> 8) & 15;
                                let bits = gb.show_bits(32);
                                gb.skip_bits(nnz as usize);
                                let mut sign = bits;
                                let mut nz = cb >> 12;
                                let mut t = f32::from_bits(s.to_bits() ^ (sign & (1 << 31)));
                                coeffs[pos] = CODEBOOK_MAG16[(cb & 3) as usize] * t;
                                sign <<= nz & 1;
                                nz >>= 1;
                                t = f32::from_bits(s.to_bits() ^ (sign & (1 << 31)));
                                coeffs[pos + 1] = CODEBOOK_MAG16[((cb >> 2) & 3) as usize] * t;
                                sign <<= nz & 1;
                                nz >>= 1;
                                t = f32::from_bits(s.to_bits() ^ (sign & (1 << 31)));
                                coeffs[pos + 2] = CODEBOOK_MAG16[((cb >> 4) & 3) as usize] * t;
                                sign <<= nz & 1;
                                t = f32::from_bits(s.to_bits() ^ (sign & (1 << 31)));
                                coeffs[pos + 3] = CODEBOOK_MAG16[((cb >> 6) & 3) as usize] * t;
                                let _ = &mut cb;
                                pos += 4;
                                len -= 4;
                                if len == 0 {
                                    break;
                                }
                            }
                        }
                    }
                    // Codebooks 5/6: two signed values.
                    2 => {
                        for group in 0..g_len {
                            let base = group_base + group * 128 + off;
                            let s = sf[idx];
                            let mut pos = base;
                            let mut len = off_len;
                            loop {
                                let cb = tab.decode(gb).ok_or(Error::InvalidData)? as u32;
                                coeffs[pos] = CODEBOOK_SIGNED9[(cb & 15) as usize] * s;
                                coeffs[pos + 1] = CODEBOOK_SIGNED9[((cb >> 4) & 15) as usize] * s;
                                pos += 2;
                                len -= 2;
                                if len == 0 {
                                    break;
                                }
                            }
                        }
                    }
                    // Codebooks 7..10: two values with sign bits.
                    3 | 4 => {
                        for group in 0..g_len {
                            let base = group_base + group * 128 + off;
                            let s = sf[idx];
                            let mut pos = base;
                            let mut len = off_len;
                            loop {
                                let cb = tab.decode(gb).ok_or(Error::InvalidData)? as u32;
                                let nnz = (cb >> 8) & 15;
                                let sign = if nnz != 0 {
                                    gb.show_bits(nnz as usize) << (cb >> 12)
                                } else {
                                    0
                                };
                                gb.skip_bits(nnz as usize);
                                let s0 = f32::from_bits(s.to_bits() ^ ((sign >> 1) << 31));
                                let s1 = f32::from_bits(s.to_bits() ^ (sign << 31));
                                coeffs[pos] = CODEBOOK_MAG16[(cb & 15) as usize] * s0;
                                coeffs[pos + 1] = CODEBOOK_MAG16[((cb >> 4) & 15) as usize] * s1;
                                pos += 2;
                                len -= 2;
                                if len == 0 {
                                    break;
                                }
                            }
                        }
                    }
                    // Codebook 11: escape coding.
                    _ => {
                        let tab = &huff[10];
                        for group in 0..g_len {
                            let base = group_base + group * 128 + off;
                            let mut pos = base;
                            let mut len = off_len;
                            loop {
                                let mut cb = tab.decode(gb).ok_or(Error::InvalidData)? as u32;
                                if cb == 0 {
                                    coeffs[pos] = 0.0;
                                    coeffs[pos + 1] = 0.0;
                                    pos += 2;
                                    len -= 2;
                                    if len == 0 {
                                        break;
                                    }
                                    continue;
                                }
                                let nnz = cb >> 12;
                                let nzt = cb >> 8;
                                let mut bits = if nnz == 0 {
                                    0
                                } else {
                                    gb.show_bits(nnz as usize) << (32 - nnz)
                                };
                                gb.skip_bits(nnz as usize);
                                for j in 0..2 {
                                    if nzt & (1 << j) != 0 {
                                        let cache = gb.show_bits(32);
                                        let not = !cache;
                                        let b = if not == 0 {
                                            31
                                        } else {
                                            not.leading_zeros() as usize
                                        };
                                        if b > 8 {
                                            return Err(Error::InvalidData);
                                        }
                                        gb.skip_bits(b + 1);
                                        let b = b + 4;
                                        let n = (1usize << b) + gb.show_bits(b) as usize;
                                        gb.skip_bits(b);
                                        coeffs[pos] =
                                            f32::from_bits(cbrt_tab()[n] | (bits & (1 << 31)));
                                        bits <<= 1;
                                    } else {
                                        let v = CODEBOOK_MAG16[(cb & 15) as usize].to_bits();
                                        coeffs[pos] = f32::from_bits((bits & (1 << 31)) | v);
                                        bits <<= u32::from(v != 0);
                                    }
                                    pos += 1;
                                    cb >>= 4;
                                }
                                len -= 2;
                                if len == 0 {
                                    break;
                                }
                            }
                            let s = sf[idx];
                            for v in &mut coeffs[base..base + off_len] {
                                *v *= s;
                            }
                        }
                    }
                }
            }
            idx += 1;
        }
        group_base += g_len * 128;
    }

    // Pulse tool.
    if let Some(pulse) = pulse {
        let mut idx = 0usize;
        for i in 0..pulse.num_pulse {
            let co = coeffs[pulse.pos[i]];
            while offsets[idx + 1] as usize <= pulse.pos[i] {
                idx += 1;
            }
            if band_type[idx] != NOISE_BT && sf[idx] != 0.0 {
                let mut ico = -(pulse.amp[i] as f32);
                if co != 0.0 {
                    let co = co / sf[idx];
                    ico = co / co.abs().sqrt().sqrt() + if co > 0.0 { -ico } else { ico };
                }
                coeffs[pulse.pos[i]] = ico.abs().cbrt() * ico * sf[idx];
            }
        }
    }

    Ok(())
}
