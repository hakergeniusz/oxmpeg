//! Vorbis floor 0 and floor 1 decoding.
//!
//! Ported from FFmpeg `libavcodec/vorbisdec.c`
//! (`vorbis_floor0_decode`, `vorbis_floor1_decode`) and
//! `libavcodec/vorbis.c` (`ff_vorbis_floor1_render_list`).

use oxmpeg_core::error::{Error, Result};

use crate::bitreader::BitReader;
use crate::codebook::Codebook;
use crate::setup::{Floor, Floor0, Floor1};
use crate::tables::FLOOR1_INVERSE_DB;

/// `av_clip_uint8`.
fn clip_uint8(a: i32) -> usize {
    a.clamp(0, 255) as usize
}

/// `av_clip_uint16`.
fn clip_uint16(a: i32) -> u16 {
    a.clamp(0, 65535) as u16
}

/// Decode a floor for one channel into `vec`.
///
/// Returns `true` when the channel is unused (FFmpeg's return value 1), i.e.
/// no residue is coded for it. `vec` must be at least `blocksize[1] / 2`
/// long.
pub fn decode(
    br: &mut BitReader<'_>,
    floor: &mut Floor,
    codebooks: &[Codebook],
    blockflag: usize,
    vec: &mut [f32],
) -> Result<bool> {
    match floor {
        Floor::Floor0(f) => floor0_decode(br, f, codebooks, blockflag, vec),
        Floor::Floor1(f) => floor1_decode(br, f, codebooks, vec),
    }
}

fn floor0_decode(
    br: &mut BitReader<'_>,
    vf: &mut Floor0,
    codebooks: &[Codebook],
    blockflag: usize,
    vec: &mut [f32],
) -> Result<bool> {
    if vf.amplitude_bits == 0 {
        return Ok(true);
    }

    let amplitude = br.bits_u64(vf.amplitude_bits as usize);
    if amplitude == 0 {
        // This channel is unused.
        return Ok(true);
    }

    let mut last = 0f32;
    let mut lsp_len = 0usize;
    let book_idx = br.bits(crate::setup::ilog(vf.book_list.len() as u32) as usize) as usize;
    let book_idx = if book_idx >= vf.book_list.len() {
        tracing::error!(book_idx, "vorbis floor0: book number too high");
        0
    } else {
        book_idx
    };
    let codebook = &codebooks[vf.book_list[book_idx] as usize];
    if codebook.codevectors.is_empty() {
        return Err(Error::InvalidData.with_context("vorbis floor0: invalid codebook"));
    }

    while lsp_len < vf.order as usize {
        let vec_off = codebook
            .decode(br)
            .ok_or_else(|| Error::InvalidData.with_context("vorbis floor0: invalid codeword"))?
            as usize
            * codebook.dimensions;
        for idx in 0..codebook.dimensions {
            vf.lsp[lsp_len + idx] = codebook.codevectors[vec_off + idx] + last;
        }
        last = vf.lsp[lsp_len + codebook.dimensions - 1];
        lsp_len += codebook.dimensions;
    }

    let order = vf.order as usize;
    let wstep = (std::f64::consts::PI / vf.bark_map_size as f64) as f32;
    for v in vf.lsp.iter_mut().take(order) {
        *v = (2.0 * (*v as f64).cos()) as f32;
    }

    let map = &vf.map[blockflag];
    let map_size = vf.map_size[blockflag];
    let mut i = 0usize;
    while i < map_size {
        let iter_cond = map[i];
        let mut p = 0.5f32;
        let mut q = 0.5f32;
        let two_cos_w = (2.0 * ((wstep * iter_cond as f32) as f64).cos()) as f32;

        let mut j = 0usize;
        while j + 1 < order {
            q *= vf.lsp[j] - two_cos_w;
            p *= vf.lsp[j + 1] - two_cos_w;
            j += 2;
        }
        if j == order {
            // Even order.
            p = p * (p * (2.0f32 - two_cos_w));
            q = q * (q * (2.0f32 + two_cos_w));
        } else {
            // Odd order.
            q *= two_cos_w - vf.lsp[j];
            p = p * (p * (4.0f32 - two_cos_w * two_cos_w));
            q *= q;
        }

        if p + q == 0.0 {
            return Err(Error::InvalidData.with_context("vorbis floor0: zero denominator"));
        }

        let amp = amplitude * vf.amplitude_offset as u64;
        let denom = ((1u64 << vf.amplitude_bits) - 1) as f64 * ((p + q) as f64).sqrt();
        let qv = ((amp as f64 / denom) - vf.amplitude_offset as f64) * 0.115_129_25f32 as f64;
        let qv = qv.exp() as f32;

        loop {
            vec[i] = qv;
            i += 1;
            if map[i] != iter_cond {
                break;
            }
        }
    }

    Ok(false)
}

fn floor1_decode(
    br: &mut BitReader<'_>,
    vf: &Floor1,
    codebooks: &[Codebook],
    vec: &mut [f32],
) -> Result<bool> {
    const RANGE_V: [u16; 4] = [256, 128, 86, 64];

    let range = RANGE_V[vf.multiplier as usize - 1];
    let mut y = [0u16; 258];
    let mut y_final = [0u16; 258];
    let mut flag = [0i32; 258];

    if !br.bit() {
        // Silence.
        return Ok(true);
    }

    y[0] = br.bits(crate::setup::ilog(range as u32 - 1) as usize) as u16;
    y[1] = br.bits(crate::setup::ilog(range as u32 - 1) as usize) as u16;

    let mut offset = 2usize;
    for i in 0..vf.partitions {
        let partition_class = vf.partition_class[i] as usize;
        let cdim = vf.class_dimensions[partition_class] as usize;
        let cbits = vf.class_subclasses[partition_class] as u32;
        let csub = (1u32 << cbits) - 1;
        let mut cval = 0u32;
        if cbits != 0 {
            cval = codebooks[vf.class_masterbook[partition_class] as usize]
                .decode(br)
                .ok_or_else(|| {
                    Error::InvalidData.with_context("vorbis floor1: invalid masterbook codeword")
                })?;
        }
        for j in 0..cdim {
            let book = vf.subclass_books[partition_class][(cval & csub) as usize];
            cval >>= cbits;
            if book > -1 {
                let v = codebooks[book as usize].decode(br).ok_or_else(|| {
                    Error::InvalidData.with_context("vorbis floor1: invalid subclass codeword")
                })?;
                y[offset + j] = v as u16;
            } else {
                y[offset + j] = 0;
            }
        }
        offset += cdim;
    }

    flag[0] = 1;
    flag[1] = 1;
    y_final[0] = y[0];
    y_final[1] = y[1];

    for i in 2..vf.x_list_dim {
        let low = vf.list[i].low as usize;
        let high = vf.list[i].high as usize;
        let dy = y_final[high] as i32 - y_final[low] as i32;
        let adx = vf.list[high].x as i32 - vf.list[low].x as i32;
        let ady = dy.abs();
        let err = ady * (vf.list[i].x as i32 - vf.list[low].x as i32);
        let off = err / adx;
        let predicted = if dy < 0 {
            y_final[low] as i32 - off
        } else {
            y_final[low] as i32 + off
        };

        let val = y[i] as u32;
        let highroom = (range as i32 - predicted) as u32;
        let lowroom = predicted as u32;
        let room = if highroom < lowroom {
            highroom.wrapping_mul(2)
        } else {
            lowroom.wrapping_mul(2)
        };
        if val != 0 {
            flag[low] = 1;
            flag[high] = 1;
            flag[i] = 1;
            if val >= room {
                if highroom > lowroom {
                    y_final[i] = clip_uint16(
                        val.wrapping_sub(lowroom).wrapping_add(predicted as u32) as i32,
                    );
                } else {
                    y_final[i] = clip_uint16(
                        (predicted as u32)
                            .wrapping_sub(val)
                            .wrapping_add(highroom)
                            .wrapping_sub(1) as i32,
                    );
                }
            } else if val & 1 != 0 {
                y_final[i] = clip_uint16((predicted as u32).wrapping_sub(val.div_ceil(2)) as i32);
            } else {
                y_final[i] = clip_uint16((predicted as u32).wrapping_add(val / 2) as i32);
            }
        } else {
            flag[i] = 0;
            y_final[i] = clip_uint16(predicted);
        }
    }

    render_list(
        &vf.list,
        vf.x_list_dim,
        &y_final,
        &flag,
        vf.multiplier,
        vec,
        vf.list[1].x as usize,
    );

    Ok(false)
}

fn render_line_unrolled(
    mut x: isize,
    mut y: i32,
    x1: isize,
    sy: i32,
    ady: i32,
    adx: i32,
    buf: &mut [f32],
) {
    let base = x1 - 1;
    let mut err = -adx;
    x -= x1 - 1;
    loop {
        x += 1;
        if x >= 0 {
            break;
        }
        err += ady;
        if err >= 0 {
            err += ady - adx;
            y += sy;
            buf[(base + x) as usize] = FLOOR1_INVERSE_DB[clip_uint8(y)];
            x += 1;
        }
        buf[(base + x) as usize] = FLOOR1_INVERSE_DB[clip_uint8(y)];
    }
    if x <= 0 {
        if err + ady >= 0 {
            y += sy;
        }
        buf[(base + x) as usize] = FLOOR1_INVERSE_DB[clip_uint8(y)];
    }
}

fn render_line(x0: isize, y0: i32, x1: isize, y1: i32, buf: &mut [f32]) {
    let dy = y1 - y0;
    let adx = x1 - x0;
    let ady = dy.abs();
    let sy = if dy < 0 { -1 } else { 1 };
    buf[x0 as usize] = FLOOR1_INVERSE_DB[clip_uint8(y0)];
    if ady * 2 <= adx as i32 {
        render_line_unrolled(x0, y0, x1, sy, ady, adx as i32, buf);
    } else {
        let base = dy / adx as i32;
        let mut x = x0;
        let mut y = y0;
        let mut err = -(adx as i32);
        let ady = ady - base.abs() * adx as i32;
        loop {
            x += 1;
            if x >= x1 {
                break;
            }
            y += base;
            err += ady;
            if err >= 0 {
                err -= adx as i32;
                y += sy;
            }
            buf[x as usize] = FLOOR1_INVERSE_DB[clip_uint8(y)];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_list(
    list: &[crate::setup::Floor1Entry],
    values: usize,
    y_list: &[u16],
    flag: &[i32],
    multiplier: u8,
    out: &mut [f32],
    samples: usize,
) {
    let mut lx: isize = 0;
    let mut ly: i32 = y_list[0] as i32 * multiplier as i32;
    for i in 1..values {
        let pos = list[i].sort as usize;
        if flag[pos] != 0 {
            let x1 = list[pos].x as isize;
            let y1 = y_list[pos] as i32 * multiplier as i32;
            if lx < samples as isize {
                render_line(lx, ly, x1.min(samples as isize), y1, out);
            }
            lx = x1;
            ly = y1;
        }
        if lx >= samples as isize {
            break;
        }
    }
    if lx < samples as isize {
        render_line(lx, ly, samples as isize, ly, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::BitWriter;

    #[test]
    fn floor1_interpolates_between_points() {
        let mut list = vec![crate::setup::Floor1Entry::default(); 3];
        list[0].x = 0;
        list[1].x = 16;
        list[2].x = 8;
        crate::setup::ready_floor1_list(&mut list).unwrap();

        let mut partition_class = [0u8; 32];
        partition_class[0] = 0;
        let mut class_dimensions = [0u8; 16];
        class_dimensions[0] = 1;
        let mut subclass_books = [[0i16; 8]; 16];
        subclass_books[0][0] = 0;

        let mut floor = Floor::Floor1(Box::new(Floor1 {
            partitions: 1,
            partition_class,
            class_dimensions,
            class_subclasses: [0u8; 16],
            class_masterbook: [0u8; 16],
            subclass_books,
            multiplier: 1,
            x_list_dim: 3,
            list,
        }));

        let book = Codebook::new(1, &[1, 1], Vec::new()).unwrap();
        let mut w = BitWriter::new();
        w.put(1, 1); // not silence
        w.put(100, 8); // Y[0]
        w.put(200, 8); // Y[1]
        w.put(0, 1); // partition 0, book 0 codeword -> symbol 0 -> Y[2] = 0
        let mut br = BitReader::new(w.data());

        let mut vec = vec![0f32; 32];
        let unused = decode(&mut br, &mut floor, &[book], 0, &mut vec).unwrap();
        assert!(!unused);
        assert_eq!(vec[0], FLOOR1_INVERSE_DB[100]);
        // Y[2] was not flagged, so it takes the interpolated value 150 and
        // the rendered line rises monotonically from Y[0] towards Y[1].
        assert!(vec[1..16].windows(2).all(|w| w[0] <= w[1]));
        assert!(vec[15] >= FLOOR1_INVERSE_DB[190]);
        assert!(vec[15] <= FLOOR1_INVERSE_DB[200]);
        // Positions past the last X coordinate are left untouched.
        assert!(vec[16..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn floor0_synthesizes_curve_from_lsp() {
        let (map, map_size) = crate::setup::create_map(44100, 128, &[64, 64]);
        let map0 = map[0].clone();
        let n = map_size[0];

        let book = Codebook::new(1, &[1, 1], vec![1.5, 2.5]).unwrap();
        let mut floor = Floor::Floor0(Floor0 {
            order: 1,
            bark_map_size: 128,
            map,
            map_size,
            amplitude_bits: 8,
            amplitude_offset: 64,
            book_list: vec![0],
            lsp: vec![0.0; 4],
        });

        let mut w = BitWriter::new();
        w.put(255, 8); // amplitude
        w.put(0, 1); // book 0 codeword -> symbol 0 -> vector value 1.5
        let mut br = BitReader::new(w.data());

        let mut vec = vec![0f32; 64];
        let unused = decode(&mut br, &mut floor, &[book], 0, &mut vec).unwrap();
        assert!(!unused);
        assert!(vec[..n].iter().all(|v| v.is_finite() && *v > 0.0));
        for i in 1..n {
            if map0[i] == map0[i - 1] {
                assert_eq!(vec[i], vec[i - 1], "constant inside map bucket at {i}");
            }
        }
        assert!(vec[n..].iter().all(|&v| v == 0.0));

        // A zero amplitude marks the channel unused.
        let mut w = BitWriter::new();
        w.put(0, 8);
        let mut br = BitReader::new(w.data());
        assert!(decode(&mut br, &mut floor, &[], 0, &mut vec).unwrap());
    }
}
