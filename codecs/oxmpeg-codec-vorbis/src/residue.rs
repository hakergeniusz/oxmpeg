//! Vorbis residue decoding (types 0, 1 and 2).
//!
//! Ported from FFmpeg `libavcodec/vorbisdec.c`
//! (`vorbis_residue_decode_internal`, `setup_classifs`).

use oxmpeg_core::error::{Error, Result};

use crate::bitreader::BitReader;
use crate::codebook::Codebook;
use crate::setup::Residue;

/// `FASTDIV(a, b)` from `libavcodec/mathops.h`: `(a * ff_inverse[b]) >> 32`.
///
/// `ff_inverse[b] == (2^32 - 1) / b + 1` for `2 <= b <= 256`; `b` is never 1
/// at the call sites here.
fn fastdiv(a: u32, b: u32) -> u32 {
    debug_assert!(b >= 2);
    let inv = (u32::MAX as u64) / b as u64 + 1;
    ((a as u64 * inv) >> 32) as u32
}

/// `setup_classifs`: decode the classword(s) for the current partition.
fn setup_classifs(
    br: &mut BitReader<'_>,
    vr: &mut Residue,
    codebooks: &[Codebook],
    do_not_decode: &[bool],
    ch_used: usize,
    partition_count: usize,
    ptns_to_read: usize,
) -> Result<()> {
    let codebook = &codebooks[vr.classbook as usize];
    let c_p_c = codebook.dimensions;
    let mut p = 0usize;

    for j in 0..ch_used {
        if do_not_decode[j] {
            p += ptns_to_read;
            continue;
        }
        let mut temp = codebook
            .decode(br)
            .ok_or_else(|| Error::InvalidData.with_context("vorbis residue: invalid classword"))?;
        if vr.classifications == 1 {
            let mut i = partition_count + c_p_c - 1;
            loop {
                if i < ptns_to_read {
                    vr.classifs[p + i] = 0;
                }
                if i == partition_count {
                    break;
                }
                i -= 1;
            }
        } else {
            let classes = vr.classifications as u32;
            let mut i = partition_count + c_p_c - 1;
            loop {
                // ff_inverse multiplication is exact for classwords
                // (temp < 2^16), so this equals the C expression.
                let temp2 = temp / classes;
                if i < ptns_to_read {
                    vr.classifs[p + i] = (temp - temp2 * classes) as u8;
                }
                temp = temp2;
                if i == partition_count {
                    break;
                }
                i -= 1;
            }
        }
        p += ptns_to_read;
    }
    Ok(())
}

/// Decode one residue for `ch` channels into `vec` (length `ch * vlen`).
///
/// `do_not_decode` has one entry per channel and is clobbered for type 2,
/// exactly like the C original.
#[allow(clippy::too_many_arguments)]
pub fn decode_residue(
    br: &mut BitReader<'_>,
    vr: &mut Residue,
    codebooks: &[Codebook],
    ch: usize,
    do_not_decode: &mut [bool],
    vec: &mut [f32],
    vlen: usize,
    ch_left: usize,
) -> Result<()> {
    let vr_type = vr.residue_type;
    let c_p_c = codebooks[vr.classbook as usize].dimensions;
    let mut ptns_to_read = vr.ptns_to_read;
    let mut libvorbis_bug = false;

    let ch_used;
    let mut max_output = (ch - 1) * vlen;
    if vr_type == 2 {
        for j in 1..ch {
            do_not_decode[0] &= do_not_decode[j];
        }
        if do_not_decode[0] {
            return Ok(());
        }
        ch_used = 1;
        max_output += vr.end as usize / ch;
    } else {
        ch_used = ch;
        max_output += vr.end as usize;
    }

    if max_output > ch_left * vlen {
        // C evaluates the bound in unsigned 32-bit arithmetic.
        let bug_bound = vr.partition_size.wrapping_mul(ch_used as u32) / ch as u32;
        if max_output <= ch_left * vlen + bug_bound as usize {
            ptns_to_read -= 1;
            libvorbis_bug = true;
        } else {
            return Err(
                Error::InvalidData.with_context("vorbis residue: insufficient output buffer")
            );
        }
    }

    for pass in 0..=vr.maxpass {
        let mut voffset = vr.begin;
        let mut partition_count = 0usize;
        while partition_count < ptns_to_read {
            if pass == 0 {
                setup_classifs(
                    br,
                    vr,
                    codebooks,
                    do_not_decode,
                    ch_used,
                    partition_count,
                    ptns_to_read,
                )?;
            }
            let mut i = 0;
            while i < c_p_c && partition_count < ptns_to_read {
                let mut j_times_ptns_to_read = 0usize;
                for j in 0..ch_used {
                    if !do_not_decode[j] {
                        let vqclass = vr.classifs[j_times_ptns_to_read + partition_count] as usize;
                        let vqbook = vr.books[vqclass][pass as usize];
                        if vqbook >= 0 && !codebooks[vqbook as usize].codevectors.is_empty() {
                            let codebook = &codebooks[vqbook as usize];
                            let dim = codebook.dimensions;
                            let step = fastdiv(vr.partition_size << 1, (dim as u32) << 1) as usize;

                            if br.bits_left() < 0 {
                                tracing::error!("vorbis residue: overread");
                                return Ok(());
                            }

                            if vr_type == 0 {
                                let voffs = voffset as usize + j * vlen;
                                for k in 0..step {
                                    let coffs = codebook.decode(br).ok_or_else(|| {
                                        Error::InvalidData
                                            .with_context("vorbis residue: invalid codeword")
                                    })? as usize
                                        * dim;
                                    for l in 0..dim {
                                        vec[voffs + k + l * step] +=
                                            codebook.codevectors[coffs + l];
                                    }
                                }
                            } else if vr_type == 1 {
                                let mut voffs = voffset as usize + j * vlen;
                                for _ in 0..step {
                                    let coffs = codebook.decode(br).ok_or_else(|| {
                                        Error::InvalidData
                                            .with_context("vorbis residue: invalid codeword")
                                    })? as usize
                                        * dim;
                                    for l in 0..dim {
                                        vec[voffs] += codebook.codevectors[coffs + l];
                                        voffs += 1;
                                    }
                                }
                            } else if vr_type == 2 && ch == 2 && voffset & 1 == 0 && dim & 1 == 0 {
                                // Most frequent case: two interleaved channels.
                                let mut voffs = (voffset >> 1) as usize;
                                if dim == 2 {
                                    for k in 0..step {
                                        let coffs = codebook.decode(br).ok_or_else(|| {
                                            Error::InvalidData
                                                .with_context("vorbis residue: invalid codeword")
                                        })?
                                            as usize
                                            * 2;
                                        vec[voffs + k] += codebook.codevectors[coffs];
                                        vec[voffs + k + vlen] += codebook.codevectors[coffs + 1];
                                    }
                                } else if dim == 4 {
                                    for _ in 0..step {
                                        let coffs = codebook.decode(br).ok_or_else(|| {
                                            Error::InvalidData
                                                .with_context("vorbis residue: invalid codeword")
                                        })?
                                            as usize
                                            * 4;
                                        vec[voffs] += codebook.codevectors[coffs];
                                        vec[voffs + 1] += codebook.codevectors[coffs + 2];
                                        vec[voffs + vlen] += codebook.codevectors[coffs + 1];
                                        vec[voffs + vlen + 1] += codebook.codevectors[coffs + 3];
                                        voffs += 2;
                                    }
                                } else {
                                    for _ in 0..step {
                                        let coffs = codebook.decode(br).ok_or_else(|| {
                                            Error::InvalidData
                                                .with_context("vorbis residue: invalid codeword")
                                        })?
                                            as usize
                                            * dim;
                                        let mut l = 0;
                                        while l < dim {
                                            vec[voffs] += codebook.codevectors[coffs + l];
                                            vec[voffs + vlen] +=
                                                codebook.codevectors[coffs + l + 1];
                                            l += 2;
                                            voffs += 1;
                                        }
                                    }
                                }
                            } else if vr_type == 2 {
                                let mut voffs_div = if ch == 1 {
                                    voffset as usize
                                } else {
                                    fastdiv(voffset, ch as u32) as usize
                                };
                                let mut voffs_mod = voffset as usize - voffs_div * ch;
                                for _ in 0..step {
                                    let coffs = codebook.decode(br).ok_or_else(|| {
                                        Error::InvalidData
                                            .with_context("vorbis residue: invalid codeword")
                                    })? as usize
                                        * dim;
                                    for l in 0..dim {
                                        vec[voffs_div + voffs_mod * vlen] +=
                                            codebook.codevectors[coffs + l];
                                        voffs_mod += 1;
                                        if voffs_mod == ch {
                                            voffs_div += 1;
                                            voffs_mod = 0;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    j_times_ptns_to_read += ptns_to_read;
                }
                partition_count += 1;
                voffset += vr.partition_size;
                i += 1;
            }
        }
        if libvorbis_bug && pass == 0 {
            for j in 0..ch_used {
                if !do_not_decode[j] {
                    let _ = codebooks[vr.classbook as usize].decode(br);
                }
            }
        }
    }
    Ok(())
}
