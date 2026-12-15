//! Bitplane decoding, port of `bitplane_decoding()` in FFmpeg `vc1.c`
//! (IMODE_RAW/NORM2/DIFF2/NORM6/DIFF6/ROWSKIP/COLSKIP).

use oxmpeg_core::{Error, Result};

use crate::bitreader::BitReader;
use crate::vlc::{decode_imode, decode_norm2, decode_norm6};

pub const IMODE_RAW: i32 = 0;
pub const IMODE_NORM2: i32 = 1;
pub const IMODE_DIFF2: i32 = 2;
pub const IMODE_NORM6: i32 = 3;
pub const IMODE_DIFF6: i32 = 4;
pub const IMODE_ROWSKIP: i32 = 5;
pub const IMODE_COLSKIP: i32 = 6;

#[derive(Debug, Clone, PartialEq)]
pub struct Bitplane {
    /// Raster-order bits, `width*height` entries (0/1).
    pub bits: Vec<u8>,
    /// True for IMODE_RAW: bits are read per-MB from the MB layer.
    pub raw: bool,
    pub imode: i32,
    pub invert: bool,
}

fn invalid() -> Error {
    Error::InvalidData
}

fn decode_rowskip(
    plane: &mut [u8],
    width: usize,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    br: &mut BitReader<'_>,
) -> Result<()> {
    for y in y0..y1 {
        if !br.read_flag()? {
            for x in x0..x1 {
                plane[y * width + x] = 0;
            }
        } else {
            for x in x0..x1 {
                plane[y * width + x] = u8::from(br.read_flag()?);
            }
        }
    }
    Ok(())
}

fn decode_colskip(
    plane: &mut [u8],
    width: usize,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    br: &mut BitReader<'_>,
) -> Result<()> {
    for x in x0..x1 {
        if !br.read_flag()? {
            for y in y0..y1 {
                plane[y * width + x] = 0;
            }
        } else {
            for y in y0..y1 {
                plane[y * width + x] = u8::from(br.read_flag()?);
            }
        }
    }
    Ok(())
}

/// Decode one bitplane of `width` x `height` MBs from `br`, mirroring
/// `bitplane_decoding()` (stride == width here).
pub fn decode_bitplane(br: &mut BitReader<'_>, width: usize, height: usize) -> Result<Bitplane> {
    let total = width.checked_mul(height).ok_or_else(invalid)?;
    let invert = br.read_flag()?;
    let imode = decode_imode(br)?;
    if !(0..=6).contains(&imode) {
        return Err(invalid());
    }
    if imode == IMODE_RAW {
        return Ok(Bitplane {
            bits: vec![0; total],
            raw: true,
            imode,
            invert,
        });
    }
    let mut plane = vec![0u8; total];
    match imode {
        IMODE_NORM2 | IMODE_DIFF2 => {
            let mut pos = 0usize;
            if total % 2 == 1 {
                plane[0] = u8::from(br.read_flag()?);
                pos = 1;
            }
            while pos < total {
                let code = decode_norm2(br)?;
                plane[pos] = (code & 1) as u8;
                pos += 1;
                if pos < total {
                    plane[pos] = ((code >> 1) & 1) as u8;
                    pos += 1;
                }
            }
        }
        IMODE_NORM6 | IMODE_DIFF6 => {
            if height.is_multiple_of(3) && !width.is_multiple_of(3) {
                // 2x3 decoding
                let mut y = 0;
                while y < height {
                    let mut x = width & 1;
                    while x < width {
                        let code = decode_norm6(br)?;
                        for (dx, dy, bit) in [
                            (0, 0, 0),
                            (1, 0, 1),
                            (0, 1, 2),
                            (1, 1, 3),
                            (0, 2, 4),
                            (1, 2, 5),
                        ] {
                            plane[(y + dy) * width + x + dx] = ((code >> bit) & 1) as u8;
                        }
                        x += 2;
                    }
                    y += 3;
                }
                if width & 1 == 1 {
                    decode_colskip(&mut plane, width, 0, 1, 0, height, br)?;
                }
            } else {
                // 3x2 decoding
                let y_start = height & 1;
                let mut y = y_start;
                while y < height {
                    let mut x = width % 3;
                    while x < width {
                        let code = decode_norm6(br)?;
                        for (dx, dy, bit) in [
                            (0, 0, 0),
                            (1, 0, 1),
                            (2, 0, 2),
                            (0, 1, 3),
                            (1, 1, 4),
                            (2, 1, 5),
                        ] {
                            plane[(y + dy) * width + x + dx] = ((code >> bit) & 1) as u8;
                        }
                        x += 3;
                    }
                    y += 2;
                }
                let x0 = width % 3;
                if x0 > 0 {
                    decode_colskip(&mut plane, width, 0, x0, 0, height, br)?;
                }
                if height & 1 == 1 {
                    decode_rowskip(&mut plane, width, x0, width, 0, 1, br)?;
                }
            }
        }
        IMODE_ROWSKIP => decode_rowskip(&mut plane, width, 0, width, 0, height, br)?,
        IMODE_COLSKIP => decode_colskip(&mut plane, width, 0, width, 0, height, br)?,
        _ => unreachable!(),
    }
    if imode == IMODE_DIFF2 || imode == IMODE_DIFF6 {
        let inv = u8::from(invert);
        if width == 0 || height == 0 {
            return Ok(Bitplane {
                bits: plane,
                raw: false,
                imode,
                invert,
            });
        }
        plane[0] ^= inv;
        for x in 1..width {
            plane[x] ^= plane[x - 1];
        }
        for y in 1..height {
            let row = y * width;
            let prev = (y - 1) * width;
            plane[row] ^= plane[prev];
            for x in 1..width {
                if plane[row + x - 1] != plane[prev + x] {
                    plane[row + x] ^= inv;
                } else {
                    plane[row + x] ^= plane[row + x - 1];
                }
            }
        }
    } else if invert {
        for b in plane.iter_mut() {
            *b ^= 1;
        }
    }
    Ok(Bitplane {
        bits: plane,
        raw: false,
        imode,
        invert,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reader(bits: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; bits.len().div_ceil(8)];
        for (i, &b) in bits.iter().enumerate() {
            if b != 0 {
                out[i / 8] |= 1 << (7 - (i % 8));
            }
        }
        out
    }

    #[test]
    fn raw_plane_consumes_only_header() {
        // invert=1, imode RAW code 0000
        let data = reader(&[1, 0, 0, 0, 0]);
        let mut br = BitReader::new(&data);
        let bp = decode_bitplane(&mut br, 3, 2).unwrap();
        assert!(bp.raw);
        assert_eq!(bp.imode, IMODE_RAW);
        assert_eq!(br.bit_position(), 5);
    }

    #[test]
    fn colskip_plane() {
        // invert=0, imode COLSKIP code 011 (3 bits), then per column:
        // col0: skip=1, bits 1,0 ; col1: skip=0 ; col2: skip=1 bits 0,1
        let bits = [0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 1];
        let data = reader(&bits);
        let mut br = BitReader::new(&data);
        let bp = decode_bitplane(&mut br, 3, 2).unwrap();
        assert_eq!(bp.bits, vec![1, 0, 0, 0, 0, 1]);
    }

    #[test]
    fn rowskip_invert_plane() {
        // invert=1, imode ROWSKIP code 010, row0 skip=1 bits 1,0 ; row1 skip=0; invert flips
        let bits = [1, 0, 1, 0, 1, 1, 0, 0];
        let data = reader(&bits);
        let mut br = BitReader::new(&data);
        let bp = decode_bitplane(&mut br, 2, 2).unwrap();
        assert_eq!(bp.bits, vec![0, 1, 1, 1]);
    }
}
