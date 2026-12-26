// Theora identification and setup header parsing.
// Translated from FFmpeg's libavcodec/vp3.c (`theora_decode_header`,
// `theora_decode_tables`, `read_huffman_tree`) and libavcodec/xiph.c.
// LGPL-2.1-or-later, same as FFmpeg.

use oxmpeg_core::error::{Error, Result};

use crate::bitreader::BitReader;
use crate::huffman::HuffmanTable;

/// Split 3-header Xiph extradata as packed by FFmpeg's `xiph_pack_headers`
/// (and oxmpeg's Ogg demuxer): one lacing byte count, 255-terminated lengths
/// for the first two headers, the third header takes the remainder.
pub fn split_xiph_headers(extradata: &[u8]) -> Result<[&[u8]; 3]> {
    if extradata.len() < 3 || extradata[0] != 2 {
        return Err(Error::InvalidData);
    }
    let mut lens = [0usize; 3];
    let mut pos = 1;
    for len in lens.iter_mut().take(2) {
        loop {
            if pos >= extradata.len() {
                return Err(Error::InvalidData);
            }
            let b = extradata[pos];
            pos += 1;
            *len += b as usize;
            if b != 255 {
                break;
            }
        }
    }
    if pos > extradata.len() {
        return Err(Error::InvalidData);
    }
    lens[2] = extradata.len() - pos;
    let h0 = &extradata[pos..pos + lens[0]];
    let h1 = &extradata[pos + lens[0]..pos + lens[0] + lens[1]];
    let h2 = &extradata[pos + lens[0] + lens[1]..];
    Ok([h0, h1, h2])
}

/// Pixel formats selectable by the identification header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TheoraPixelFormat {
    Yuv420P,
    Yuv422P,
    Yuv444P,
}

impl TheoraPixelFormat {
    /// `(chroma_x_shift, chroma_y_shift)` as returned by
    /// `av_pix_fmt_get_chroma_sub_sample`.
    pub fn chroma_shifts(self) -> (u32, u32) {
        match self {
            Self::Yuv420P => (1, 1),
            Self::Yuv422P => (1, 0),
            Self::Yuv444P => (0, 0),
        }
    }
}

/// Parsed identification header.
#[derive(Debug, Clone)]
pub struct IdentHeader {
    /// Theora bitstream version, e.g. 0x030201.
    pub version: u32,
    /// Coded (macroblock-aligned) dimensions.
    pub width: u32,
    pub height: u32,
    /// Visible dimensions.
    pub visible_width: u32,
    pub visible_height: u32,
    pub offset_x: u32,
    /// Offset from the bottom of the picture, as coded in the header.
    pub offset_y: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub aspect_num: u32,
    pub aspect_den: u32,
    pub colorspace: u32,
    pub pixel_format: TheoraPixelFormat,
}

/// Parse the identification header packet (the full `0x80"theora"...` packet).
pub fn parse_ident(packet: &[u8]) -> Result<IdentHeader> {
    let mut gb = BitReader::new(packet);
    gb.skip(7 * 8); // 0x80"theora"
    if gb.bits_left() < 206 {
        return Err(Error::InvalidData);
    }

    let mut version = gb.bits(24);
    if version == 0 {
        version = 1;
    }
    if version < 0x030200 {
        // Pre-alpha3 streams use a different frame layout; only the modern
        // layout is implemented.
        return Err(Error::PatchwelcomeNotImplemented);
    }

    let width = gb.bits(16) << 4;
    let height = gb.bits(16) << 4;
    let visible_width = gb.bits(24);
    let visible_height = gb.bits(24);
    let offset_x = gb.bits(8);
    let offset_y = gb.bits(8);

    if visible_width < 18
        || visible_width + offset_x > width
        || visible_height + offset_y > height
        || visible_width + 512 < width
        || visible_height + 512 < height
    {
        return Err(Error::InvalidData);
    }

    let fps_num = gb.bits(32);
    let fps_den = gb.bits(32);
    let aspect_num = gb.bits(24);
    let aspect_den = gb.bits(24);
    let colorspace = gb.bits(8);
    gb.skip(24); // bitrate
    gb.skip(6); // quality hint
    gb.skip(5); // keyframe frequency force
    let pixel_format = match gb.bits(2) {
        0 => TheoraPixelFormat::Yuv420P,
        2 => TheoraPixelFormat::Yuv422P,
        3 => TheoraPixelFormat::Yuv444P,
        _ => return Err(Error::InvalidData),
    };
    gb.skip(3); // reserved

    if width < 18 {
        return Err(Error::PatchwelcomeNotImplemented);
    }

    Ok(IdentHeader {
        version,
        width,
        height,
        visible_width,
        visible_height,
        offset_x,
        offset_y,
        fps_num,
        fps_den,
        aspect_num,
        aspect_den,
        colorspace,
        pixel_format,
    })
}

/// Number of Huffman tables in the setup header.
pub const HUFFMAN_TABLES: usize = 5 * 16;
/// Maximum number of base matrices the setup header can define.
pub const MAX_MATRICES: usize = 384;

/// Table data decoded from the setup header.
#[derive(Debug, Clone)]
pub struct SetupTables {
    pub filter_limit_values: [u8; 64],
    pub coded_ac_scale_factor: [u16; 64],
    /// `[0]` for luma, `[1]` for chroma.
    pub coded_dc_scale_factor: [[u16; 64]; 2],
    pub base_matrix: Vec<[u8; 64]>,
    pub qr_count: [[u8; 3]; 2],
    pub qr_size: [[[u8; 64]; 3]; 2],
    pub qr_base: [[[u16; 64]; 3]; 2],
    pub huffman_tables: Vec<HuffmanTable>,
}

/// Recursively read one Huffman tree from the setup header.
///
/// Translated from FFmpeg's `read_huffman_tree`; a set bit marks a leaf whose
/// 5-bit symbol is appended, a clear bit marks an internal node followed by its
/// two children.
fn read_huffman_tree(
    entries: &mut Vec<(u8, u16)>,
    gb: &mut BitReader,
    length: u8,
    depth: u32,
) -> Result<()> {
    if gb.bit() == 1 {
        if entries.len() >= 32 {
            return Err(Error::InvalidData); // huffman tree overflow
        }
        let token = gb.bits(5) as u16;
        entries.push((length, token));
    } else {
        // The bound follows from entries.len() <= 32.
        if length >= 31 || depth > 64 {
            return Err(Error::InvalidData); // huffman tree overflow
        }
        read_huffman_tree(entries, gb, length + 1, depth + 1)?;
        read_huffman_tree(entries, gb, length + 1, depth + 1)?;
    }
    Ok(())
}

/// `av_log2` for the values used here: floor(log2(v)), with 0 mapping to 0.
fn av_log2(v: u32) -> u32 {
    if v == 0 { 0 } else { 31 - v.leading_zeros() }
}

/// Parse the setup header packet (the full `0x82"theora"...` packet).
pub fn parse_setup(packet: &[u8], version: u32) -> Result<SetupTables> {
    let mut gb = BitReader::new(packet);
    gb.skip(7 * 8); // 0x82"theora"

    let mut filter_limit_values = [0u8; 64];
    let mut coded_ac_scale_factor = [0u16; 64];
    let mut coded_dc_scale_factor = [[0u16; 64]; 2];
    let mut base_matrix = Vec::new();
    let mut qr_count = [[0u8; 3]; 2];
    let mut qr_size = [[[0u8; 64]; 3]; 2];
    let mut qr_base = [[[0u16; 64]; 3]; 2];

    if version >= 0x030200 {
        let n = gb.bits(3);
        // Loop filter limit values table; a zero width keeps the zeros.
        if n != 0 {
            for v in filter_limit_values.iter_mut() {
                *v = gb.bits(n) as u8;
            }
        }
    }

    let n = if version >= 0x030200 {
        gb.bits(4) + 1
    } else {
        16
    };
    for v in coded_ac_scale_factor.iter_mut() {
        *v = gb.bits(n) as u16;
    }

    let n = if version >= 0x030200 {
        gb.bits(4) + 1
    } else {
        16
    };
    for v in coded_dc_scale_factor[0].iter_mut() {
        *v = gb.bits(n) as u16;
    }
    coded_dc_scale_factor[1] = coded_dc_scale_factor[0];

    let matrices = if version >= 0x030200 {
        gb.bits(9) as usize + 1
    } else {
        3
    };
    if matrices > MAX_MATRICES {
        return Err(Error::InvalidData);
    }
    for _ in 0..matrices {
        let mut m = [0u8; 64];
        for v in m.iter_mut() {
            *v = gb.bits(8) as u8;
        }
        base_matrix.push(m);
    }

    for inter in 0..2 {
        for plane in 0..3 {
            let mut newqr = true;
            if inter != 0 || plane > 0 {
                newqr = gb.bit() != 0;
            }
            if !newqr {
                let (qtj, plj) = if inter != 0 && gb.bit() != 0 {
                    (0, plane)
                } else {
                    (((3 * inter + plane) as i32 - 1) / 3, (plane + 2) % 3)
                };
                let (qtj, plj) = (qtj.max(0) as usize, plj);
                qr_count[inter][plane] = qr_count[qtj][plj];
                qr_size[inter][plane] = qr_size[qtj][plj];
                qr_base[inter][plane] = qr_base[qtj][plj];
            } else {
                let mut qri = 0usize;
                let mut qi = 0u32;
                loop {
                    let i = gb.bits(av_log2(matrices as u32 - 1) + 1) as usize;
                    if i >= matrices {
                        return Err(Error::InvalidData); // invalid base matrix index
                    }
                    qr_base[inter][plane][qri] = i as u16;
                    if qi >= 63 {
                        break;
                    }
                    let i = gb.bits(av_log2(63 - qi) + 1) + 1;
                    qr_size[inter][plane][qri] = i as u8;
                    qri += 1;
                    qi += i;
                }
                if qi > 63 {
                    return Err(Error::InvalidData);
                }
                qr_count[inter][plane] = qri as u8;
            }
        }
    }

    // Huffman tables.
    let mut huffman_tables = Vec::with_capacity(HUFFMAN_TABLES);
    for _ in 0..HUFFMAN_TABLES {
        let mut entries = Vec::new();
        read_huffman_tree(&mut entries, &mut gb, 0, 0)?;
        huffman_tables.push(HuffmanTable::from_entries(&entries));
    }

    Ok(SetupTables {
        filter_limit_values,
        coded_ac_scale_factor,
        coded_dc_scale_factor,
        base_matrix,
        qr_count,
        qr_size,
        qr_base,
        huffman_tables,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_short_extradata() {
        assert!(split_xiph_headers(&[]).is_err());
        assert!(split_xiph_headers(&[0]).is_err());
        assert!(split_xiph_headers(&[2, 1]).is_err());
    }

    #[test]
    fn splits_laced_headers() {
        let data = [2u8, 3, 2, 1, 1, 1, 2, 2, 9, 9];
        let [h0, h1, h2] = split_xiph_headers(&data).unwrap();
        assert_eq!(h0, &[1, 1, 1]);
        assert_eq!(h1, &[2, 2]);
        assert_eq!(h2, &[9, 9]);
    }

    #[test]
    fn log2_matches_ffmpeg() {
        assert_eq!(av_log2(0), 0);
        assert_eq!(av_log2(1), 0);
        assert_eq!(av_log2(2), 1);
        assert_eq!(av_log2(63), 5);
        assert_eq!(av_log2(64), 6);
        assert_eq!(av_log2(383), 8);
    }
}
