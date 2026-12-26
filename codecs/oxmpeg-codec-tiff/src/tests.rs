//! Unit tests: hand-built baseline TIFF files, one per supported feature.

use flate2::Compression;
use flate2::write::ZlibEncoder;
use std::io::Write;

use oxmpeg_core::frame::{Frame, FrameData, VideoFrameData};
use oxmpeg_core::pixel_format::PixelFormat;

use crate::{decode_tiff, probe_image_info};

// ---------------------------------------------------------------------------
// Minimal TIFF writer
// ---------------------------------------------------------------------------

const SHORT: u16 = 3;
const LONG: u16 = 4;

struct Builder {
    le: bool,
    entries: Vec<(u16, u16, Vec<u32>)>,
    strips: Vec<Vec<u8>>,
}

impl Builder {
    fn new(le: bool) -> Self {
        Self {
            le,
            entries: Vec::new(),
            strips: vec![Vec::new()],
        }
    }

    fn tag(mut self, tag: u16, typ: u16, values: Vec<u32>) -> Self {
        self.entries.push((tag, typ, values));
        self
    }

    fn strips(mut self, strips: Vec<Vec<u8>>) -> Self {
        self.strips = strips;
        self
    }

    fn u16b(&self, v: u16) -> [u8; 2] {
        if self.le {
            v.to_le_bytes()
        } else {
            v.to_be_bytes()
        }
    }

    fn u32b(&self, v: u32) -> [u8; 4] {
        if self.le {
            v.to_le_bytes()
        } else {
            v.to_be_bytes()
        }
    }

    fn value_bytes(&self, typ: u16, values: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        match typ {
            SHORT => {
                for &v in values {
                    out.extend_from_slice(&self.u16b(v as u16));
                }
            }
            LONG => {
                for &v in values {
                    out.extend_from_slice(&self.u32b(v));
                }
            }
            5 => {
                // RATIONAL: pairs of (numerator, denominator).
                for pair in values.chunks(2) {
                    out.extend_from_slice(&self.u32b(pair[0]));
                    out.extend_from_slice(&self.u32b(pair.get(1).copied().unwrap_or(0)));
                }
            }
            _ => panic!("unsupported test type {typ}"),
        }
        out
    }

    /// Number of TIFF values: a rational is two u32s.
    fn count(typ: u16, values: &[u32]) -> u32 {
        if typ == 5 {
            values.len() as u32 / 2
        } else {
            values.len() as u32
        }
    }

    fn build(mut self) -> Vec<u8> {
        // Strip offsets and sizes are real entries; placeholders of the final
        // length are filled with the true values once the layout is known.
        // With one strip both fit inline, with several they become arrays.
        let strip_offsets_tag = 0x111;
        let strip_sizes_tag = 0x117;
        self.entries
            .push((strip_offsets_tag, LONG, vec![0; self.strips.len()]));
        self.entries
            .push((strip_sizes_tag, LONG, vec![0; self.strips.len()]));
        self.entries.sort_by_key(|e| e.0);

        let ifd_start = 8usize;
        let ifd_len = 2 + self.entries.len() * 12 + 4;
        let mut extra: Vec<u8> = Vec::new();
        let mut positions: Vec<Option<usize>> = Vec::new();
        for (_, typ, values) in &self.entries {
            let bytes = self.value_bytes(*typ, values);
            if bytes.len() > 4 {
                positions.push(Some(ifd_start + ifd_len + extra.len()));
                extra.extend_from_slice(&bytes);
            } else {
                positions.push(None);
            }
        }
        let strip_data_start = ifd_start + ifd_len + extra.len();
        let mut offsets = Vec::new();
        let mut sizes = Vec::new();
        let mut pos = strip_data_start;
        for s in &self.strips {
            offsets.push(pos as u32);
            sizes.push(s.len() as u32);
            pos += s.len();
        }
        // Same value counts, so `positions` stay valid.
        for entry in self.entries.iter_mut() {
            if entry.0 == strip_offsets_tag {
                entry.2 = offsets.clone();
            } else if entry.0 == strip_sizes_tag {
                entry.2 = sizes.clone();
            }
        }
        // Rebuild the out-of-line area with the real strip arrays; the
        // placeholder bytes written earlier are all zeros.
        extra.clear();
        for (_, typ, values) in &self.entries {
            let bytes = self.value_bytes(*typ, values);
            if bytes.len() > 4 {
                extra.extend_from_slice(&bytes);
            }
        }

        let mut out = Vec::new();
        out.extend_from_slice(if self.le { b"II" } else { b"MM" });
        out.extend_from_slice(&self.u16b(42));
        out.extend_from_slice(&self.u32b(ifd_start as u32));
        out.extend_from_slice(&self.u16b(self.entries.len() as u16));
        for (i, (tag, typ, values)) in self.entries.iter().enumerate() {
            out.extend_from_slice(&self.u16b(*tag));
            out.extend_from_slice(&self.u16b(*typ));
            out.extend_from_slice(&self.u32b(Self::count(*typ, values)));
            if let Some(p) = positions[i] {
                out.extend_from_slice(&self.u32b(p as u32));
            } else {
                let mut inline = self.value_bytes(*typ, values);
                inline.resize(4, 0);
                out.extend_from_slice(&inline);
            }
        }
        out.extend_from_slice(&self.u32b(0)); // no next IFD
        out.extend_from_slice(&extra);
        for s in &self.strips {
            out.extend_from_slice(s);
        }
        out
    }
}

/// A baseline single-strip image: width/height, bit depths, photometric,
/// compression and raw strip payload.
fn image(
    le: bool,
    width: u32,
    height: u32,
    bits: &[u16],
    photometric: u16,
    compression: u16,
    payload: &[u8],
) -> Vec<u8> {
    Builder::new(le)
        .tag(
            0x100,
            if width <= 0xFFFF { SHORT } else { LONG },
            vec![width],
        )
        .tag(
            0x101,
            if height <= 0xFFFF { SHORT } else { LONG },
            vec![height],
        )
        .tag(0x102, SHORT, bits.iter().map(|&b| u32::from(b)).collect())
        .tag(0x103, SHORT, vec![u32::from(compression)])
        .tag(0x106, SHORT, vec![u32::from(photometric)])
        .tag(0x115, SHORT, vec![bits.len() as u32])
        .tag(0x116, SHORT, vec![height])
        .strips(vec![payload.to_vec()])
        .build()
}

fn decode(data: &[u8]) -> Frame {
    decode_tiff(data).unwrap_or_else(|e| panic!("decode failed: {e}"))
}

fn video(frame: &Frame) -> &VideoFrameData {
    match &frame.data {
        FrameData::Video(v) => v,
        _ => panic!("expected a video frame"),
    }
}

fn plane(v: &VideoFrameData, index: usize) -> &[u8] {
    let p = &v.planes[index];
    &p.buffer.data()[p.offset..]
}

fn row(v: &VideoFrameData, y: usize, row_bytes: usize) -> &[u8] {
    let p = &v.planes[0];
    &p.buffer.data()[p.offset + y * p.linesize..][..row_bytes]
}

/// Pack 9-bit MSB-first LZW codes (short streams stay at 9 bits).
fn lzw_pack(codes: &[u32]) -> Vec<u8> {
    let mut bits: u64 = 0;
    let mut nbits = 0u32;
    let mut out = Vec::new();
    for &c in codes {
        bits = (bits << 9) | u64::from(c);
        nbits += 9;
        while nbits >= 8 {
            out.push((bits >> (nbits - 8)) as u8);
            nbits -= 8;
        }
    }
    if nbits > 0 {
        out.push((bits << (8 - nbits)) as u8);
    }
    out
}

fn zlib(data: &[u8]) -> Vec<u8> {
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(data).unwrap();
    enc.finish().unwrap()
}

/// Classic PackBits encoding of literal bytes.
fn packbits_literal(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for chunk in data.chunks(128) {
        out.push((chunk.len() - 1) as u8);
        out.extend_from_slice(chunk);
    }
    out
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn gray8_black_is_zero() {
    let payload = [0u8, 1, 2, 3, 250, 251, 252, 253];
    for le in [true, false] {
        let file = image(le, 4, 2, &[8], 1, 1, &payload);
        let frame = decode(&file);
        let v = video(&frame);
        assert_eq!(v.format, PixelFormat::Gray8);
        assert_eq!(row(v, 0, 4), &payload[..4]);
        assert_eq!(row(v, 1, 4), &payload[4..]);
    }
}

#[test]
fn rgb24() {
    // 2x2 RGB: red, green / blue, white
    let payload = [255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255];
    let file = image(true, 2, 2, &[8, 8, 8], 2, 1, &payload);
    let frame = decode(&file);
    let v = video(&frame);
    assert_eq!(v.format, PixelFormat::Rgb24);
    assert_eq!(row(v, 0, 6), &payload[..6]);
    assert_eq!(row(v, 1, 6), &payload[6..]);
}

#[test]
fn rgba() {
    let payload = [1, 2, 3, 4, 5, 6, 7, 8];
    let file = image(true, 2, 1, &[8, 8, 8, 8], 2, 1, &payload);
    let frame = decode(&file);
    let v = video(&frame);
    assert_eq!(v.format, PixelFormat::Rgba);
    assert_eq!(row(v, 0, 8), &payload);
}

#[test]
fn gray16_keeps_endianness() {
    // FFmpeg names the format after the file endianness and copies the bytes.
    let payload = [0x12u8, 0x34, 0xAB, 0xCD];
    let le_file = image(true, 2, 1, &[16], 1, 1, &payload);
    let frame = decode(&le_file);
    let v = &video(&frame);
    assert_eq!(v.format, PixelFormat::Gray16le);
    assert_eq!(row(v, 0, 4), &payload);

    let be_file = image(false, 2, 1, &[16], 1, 1, &payload);
    let frame = decode(&be_file);
    let v = &video(&frame);
    assert_eq!(v.format, PixelFormat::Gray16be);
    assert_eq!(row(v, 0, 4), &payload);
}

#[test]
fn rgb48_endianness() {
    let payload: Vec<u8> = (0..12).collect();
    let le_file = image(true, 2, 1, &[16, 16, 16], 2, 1, &payload);
    let frame = decode(&le_file);
    let v = &video(&frame);
    assert_eq!(v.format, PixelFormat::Rgb48le);
    assert_eq!(row(v, 0, 12), &payload[..]);

    let be_file = image(false, 2, 1, &[16, 16, 16], 2, 1, &payload);
    let frame = decode(&be_file);
    let v = &video(&frame);
    assert_eq!(v.format, PixelFormat::Rgb48be);
    assert_eq!(row(v, 0, 12), &payload[..]);
}

#[test]
fn palette8_sets_pal8_plane() {
    // Four colors: black, red, green, white. A TIFF ColorMap is three flat
    // 16-bit sections (all reds, then greens, then blues); libtiff requires
    // the full 3 * 2^bps count, so pad the remaining 252 entries with zero.
    let mut palette = vec![0u32; 768];
    palette[..4].copy_from_slice(&[0, 0xFF00, 0, 0xFF00]);
    palette[256..260].copy_from_slice(&[0, 0, 0xFF00, 0xFF00]);
    palette[512..516].copy_from_slice(&[0, 0, 0, 0xFF00]);
    let payload = [0u8, 1, 2, 3];
    let file = Builder::new(true)
        .tag(0x100, SHORT, vec![4])
        .tag(0x101, SHORT, vec![1])
        .tag(0x102, SHORT, vec![8])
        .tag(0x103, SHORT, vec![1])
        .tag(0x106, SHORT, vec![3])
        .tag(0x115, SHORT, vec![1])
        .tag(0x116, SHORT, vec![1])
        .tag(0x140, SHORT, palette)
        .strips(vec![payload.to_vec()])
        .build();
    let frame = decode(&file);
    let v = video(&frame);
    assert_eq!(v.format, PixelFormat::Pal8);
    assert_eq!(row(v, 0, 4), &payload);
    let pal = plane(v, 1);
    assert_eq!(&pal[0..4], &0xFF00_0000u32.to_le_bytes());
    assert_eq!(&pal[4..8], &0xFFFF_0000u32.to_le_bytes());
    assert_eq!(&pal[8..12], &0xFF00_FF00u32.to_le_bytes());
    assert_eq!(&pal[12..16], &0xFFFF_FFFFu32.to_le_bytes());
}

#[test]
fn palette4_expands_bits() {
    // 8 pixels packed into 4 bytes, palette of 16 gray levels.
    let palette: Vec<u32> = (0..16).flat_map(|i| [i * 17, i * 17, i * 17]).collect();
    let payload = [0x01u8, 0x23, 0x45, 0x67];
    let file = Builder::new(true)
        .tag(0x100, SHORT, vec![8])
        .tag(0x101, SHORT, vec![1])
        .tag(0x102, SHORT, vec![4])
        .tag(0x103, SHORT, vec![1])
        .tag(0x106, SHORT, vec![3])
        .tag(0x115, SHORT, vec![1])
        .tag(0x116, SHORT, vec![1])
        .tag(0x140, SHORT, palette)
        .strips(vec![payload.to_vec()])
        .build();
    let frame = decode(&file);
    let v = video(&frame);
    assert_eq!(v.format, PixelFormat::Pal8);
    assert_eq!(row(v, 0, 8), &[0, 1, 2, 3, 4, 5, 6, 7]);
}

#[test]
fn mono_white_is_zero_inverts() {
    // 8x1, 1 bit, no palette -> MonoBlack, then inverted for white-is-zero.
    let payload = [0b1010_0101u8];
    let file = image(true, 8, 1, &[1], 0, 1, &payload);
    let frame = decode(&file);
    let v = video(&frame);
    assert_eq!(v.format, PixelFormat::MonoBlack);
    assert_eq!(row(v, 0, 1), &[0b0101_1010]);
}

#[test]
fn white_is_zero_8bit_inverts() {
    let payload = [0u8, 10, 200, 255];
    let file = image(true, 4, 1, &[8], 0, 1, &payload);
    let frame = decode(&file);
    let v = video(&frame);
    assert_eq!(v.format, PixelFormat::Gray8);
    assert_eq!(row(v, 0, 4), &[255, 245, 55, 0]);
}

#[test]
fn black_is_zero_sets_gamma22() {
    let file = image(true, 1, 1, &[8], 1, 1, &[7]);
    let frame = decode(&file);
    let v = video(&frame);
    assert_eq!(
        v.color_trc,
        oxmpeg_core::color_trc::ColorTransferCharacteristic::Gamma22
    );
}

#[test]
fn packbits_compression() {
    let raw = [9u8, 8, 7, 6, 5, 4, 3, 2, 1, 0];
    let packed = packbits_literal(&raw);
    let file = image(true, 10, 1, &[8], 1, 32773, &packed);
    let frame = decode(&file);
    let v = video(&frame);
    assert_eq!(row(v, 0, 10), &raw);
}

#[test]
fn packbits_runs() {
    // -3 = repeat next byte 4 times, then a literal of 4 bytes.
    let packed = [0xFDu8, 0x77, 0x03, 1, 2, 3, 4];
    let file = image(true, 8, 1, &[8], 1, 32773, &packed);
    let frame = decode(&file);
    let v = video(&frame);
    assert_eq!(row(v, 0, 8), &[0x77, 0x77, 0x77, 0x77, 1, 2, 3, 4]);
}

#[test]
fn deflate_compression() {
    let raw = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    let file = image(true, 5, 2, &[8], 1, 8, &zlib(&raw));
    let frame = decode(&file);
    let v = video(&frame);
    assert_eq!(row(v, 0, 5), &raw[..5]);
    assert_eq!(row(v, 1, 5), &raw[5..]);
}

#[test]
fn adobe_deflate_compression() {
    let raw = [42u8; 8];
    let file = image(true, 4, 2, &[8], 1, 32946, &zlib(&raw));
    let frame = decode(&file);
    let v = video(&frame);
    assert_eq!(row(v, 0, 4), &raw[..4]);
}

#[test]
fn lzw_compression() {
    // "ABAB" codes: clear, A, B, 258 ("AB"), end.
    let payload = lzw_pack(&[256, 65, 66, 258, 257]);
    let file = image(true, 4, 1, &[8], 1, 5, &payload);
    let frame = decode(&file);
    let v = video(&frame);
    assert_eq!(row(v, 0, 4), b"ABAB");
}

#[test]
fn lzw_multiple_rows() {
    // Two rows of 2: "AB", "CD" - dictionary reset per strip only.
    let payload = lzw_pack(&[256, 65, 66, 67, 68, 257]);
    let file = image(true, 2, 2, &[8], 1, 5, &payload);
    let frame = decode(&file);
    let v = video(&frame);
    assert_eq!(row(v, 0, 2), b"AB");
    assert_eq!(row(v, 1, 2), b"CD");
}

#[test]
fn predictor2_rgb() {
    // Horizontal differencing on RGB24: each sample is stored as the
    // difference to the sample one pixel earlier.
    let original = [10u8, 20, 30, 15, 25, 35, 20, 30, 40];
    let mut delta = original;
    for j in (3..delta.len()).rev() {
        delta[j] = original[j].wrapping_sub(original[j - 3]);
    }
    let file = Builder::new(true)
        .tag(0x100, SHORT, vec![3])
        .tag(0x101, SHORT, vec![1])
        .tag(0x102, SHORT, vec![8, 8, 8])
        .tag(0x103, SHORT, vec![1])
        .tag(0x106, SHORT, vec![2])
        .tag(0x115, SHORT, vec![3])
        .tag(0x116, SHORT, vec![1])
        .tag(0x13D, SHORT, vec![2])
        .strips(vec![delta.to_vec()])
        .build();
    let frame = decode(&file);
    let v = video(&frame);
    assert_eq!(row(v, 0, 9), &original);
}

#[test]
fn predictor2_gray16_le() {
    let original: [u8; 8] = [0x01, 0x00, 0x03, 0x00, 0x06, 0x00, 0x0A, 0x00]; // 1,3,6,10
    let mut delta = original;
    for j in (2..delta.len()).step_by(2).rev() {
        let cur = u16::from_le_bytes([original[j], original[j + 1]]);
        let prev = u16::from_le_bytes([original[j - 2], original[j - 1]]);
        delta[j..j + 2].copy_from_slice(&cur.wrapping_sub(prev).to_le_bytes());
    }
    let file = Builder::new(true)
        .tag(0x100, SHORT, vec![4])
        .tag(0x101, SHORT, vec![1])
        .tag(0x102, SHORT, vec![16])
        .tag(0x103, SHORT, vec![1])
        .tag(0x106, SHORT, vec![1])
        .tag(0x115, SHORT, vec![1])
        .tag(0x116, SHORT, vec![1])
        .tag(0x13D, SHORT, vec![2])
        .strips(vec![delta.to_vec()])
        .build();
    let frame = decode(&file);
    let v = video(&frame);
    assert_eq!(row(v, 0, 8), &original);
}

#[test]
fn multi_strip_rows() {
    // 2 rows, one row per strip: offsets and sizes are arrays.
    let file = Builder::new(true)
        .tag(0x100, SHORT, vec![2])
        .tag(0x101, SHORT, vec![2])
        .tag(0x102, SHORT, vec![8])
        .tag(0x103, SHORT, vec![1])
        .tag(0x106, SHORT, vec![1])
        .tag(0x115, SHORT, vec![1])
        .tag(0x116, SHORT, vec![1])
        .strips(vec![vec![1, 2], vec![3, 4]])
        .build();
    let frame = decode(&file);
    let v = video(&frame);
    assert_eq!(row(v, 0, 2), &[1, 2]);
    assert_eq!(row(v, 1, 2), &[3, 4]);
}

#[test]
fn fill_order2_reverses_bits() {
    // One full 8-pixel row: FillOrder 2 reverses the bits of every byte.
    let stored = [
        0b1000_0000u8,
        0b0000_0001,
        0b1111_0000,
        0b0000_1111,
        0b1010_1010,
        0b0101_0101,
        0b1111_1111,
        0b0000_0000,
    ];
    let file = Builder::new(true)
        .tag(0x100, SHORT, vec![8])
        .tag(0x101, SHORT, vec![1])
        .tag(0x102, SHORT, vec![8])
        .tag(0x103, SHORT, vec![1])
        .tag(0x106, SHORT, vec![1])
        .tag(0x10A, SHORT, vec![2])
        .tag(0x115, SHORT, vec![1])
        .tag(0x116, SHORT, vec![1])
        .strips(vec![stored.to_vec()])
        .build();
    let frame = decode(&file);
    let v = video(&frame);
    let expected: Vec<u8> = stored.iter().map(|b| b.reverse_bits()).collect();
    assert_eq!(row(v, 0, 8), &expected[..]);
}

#[test]
fn sample_aspect_ratio_from_resolution() {
    let file = Builder::new(true)
        .tag(0x100, SHORT, vec![1])
        .tag(0x101, SHORT, vec![1])
        .tag(0x102, SHORT, vec![8])
        .tag(0x103, SHORT, vec![1])
        .tag(0x106, SHORT, vec![1])
        .tag(0x115, SHORT, vec![1])
        .tag(0x116, SHORT, vec![1])
        .tag(0x11A, 5, vec![300, 1]) // XResolution 300/1
        .tag(0x11B, 5, vec![72, 1]) // YResolution 72/1
        .strips(vec![vec![0]])
        .build();
    let frame = decode(&file);
    let v = video(&frame);
    assert_eq!(v.sample_aspect_ratio.num, 6);
    assert_eq!(v.sample_aspect_ratio.den, 25);
}

#[test]
fn probe_reports_dimensions_and_format() {
    let file = image(true, 2, 2, &[8, 8, 8], 2, 1, &[0u8; 12]);
    let info = probe_image_info(&file).unwrap();
    assert_eq!(info.width, 2);
    assert_eq!(info.height, 2);
    assert_eq!(info.pixel_format, PixelFormat::Rgb24);
}

#[test]
fn rejects_non_tiff() {
    assert!(decode_tiff(b"definitely not a tiff").is_err());
    assert!(probe_image_info(b"definitely not a tiff").is_none());
}

#[test]
fn rejects_planar2_and_tiled() {
    let planar = Builder::new(true)
        .tag(0x100, SHORT, vec![1])
        .tag(0x101, SHORT, vec![1])
        .tag(0x102, SHORT, vec![8])
        .tag(0x103, SHORT, vec![1])
        .tag(0x106, SHORT, vec![1])
        .tag(0x115, SHORT, vec![1])
        .tag(0x116, SHORT, vec![1])
        .tag(0x11C, SHORT, vec![2])
        .strips(vec![vec![0]])
        .build();
    assert!(decode_tiff(&planar).is_err());

    let tiled = Builder::new(true)
        .tag(0x100, SHORT, vec![1])
        .tag(0x101, SHORT, vec![1])
        .tag(0x102, SHORT, vec![8])
        .tag(0x103, SHORT, vec![1])
        .tag(0x106, SHORT, vec![1])
        .tag(0x115, SHORT, vec![1])
        .tag(0x142, SHORT, vec![16])
        .tag(0x143, SHORT, vec![16])
        .tag(0x144, LONG, vec![0])
        .tag(0x145, LONG, vec![0])
        .strips(vec![vec![0]])
        .build();
    assert!(decode_tiff(&tiled).is_err());
}

#[test]
fn g4_decodes_white_line() {
    // A single all-white Group 4 line is the V0 code "1". The fax decoder
    // writes 0 for white; photometric white-is-zero then inverts it into the
    // MonoBlack convention.
    let file = image(true, 8, 1, &[1], 0, 4, &[0b1000_0000]);
    let frame = decode(&file);
    let v = video(&frame);
    assert_eq!(v.format, PixelFormat::MonoBlack);
    assert_eq!(row(v, 0, 1), &[0xFF]);

    // Black-is-zero leaves the decoded bits untouched.
    let file = image(true, 8, 1, &[1], 1, 4, &[0b1000_0000]);
    let frame = decode(&file);
    let v = video(&frame);
    assert_eq!(row(v, 0, 1), &[0x00]);
}

#[test]
fn truncated_strip_keeps_partial_image() {
    // FFmpeg without AV_EF_EXPLODE outputs the partially decoded frame:
    // the first strip lands, the truncated second one stops the loop.
    let file = Builder::new(true)
        .tag(0x100, SHORT, vec![4])
        .tag(0x101, SHORT, vec![2])
        .tag(0x102, SHORT, vec![8])
        .tag(0x103, SHORT, vec![1])
        .tag(0x106, SHORT, vec![1])
        .tag(0x115, SHORT, vec![1])
        .tag(0x116, SHORT, vec![1])
        .strips(vec![vec![1, 2, 3, 4], vec![5, 6]])
        .build();
    let frame = decode(&file);
    let v = video(&frame);
    assert_eq!(row(v, 0, 4), &[1, 2, 3, 4]);
    assert_eq!(row(v, 1, 4), &[0, 0, 0, 0]);
}

#[test]
fn missing_strip_data_is_an_error() {
    let mut file = Builder::new(true)
        .tag(0x100, SHORT, vec![1])
        .tag(0x101, SHORT, vec![1])
        .tag(0x102, SHORT, vec![8])
        .tag(0x103, SHORT, vec![1])
        .tag(0x106, SHORT, vec![1])
        .tag(0x115, SHORT, vec![1])
        .tag(0x116, SHORT, vec![1])
        .build();
    // Zero out the StripOffsets value (and drop the strip payload).
    let pos = file
        .windows(2)
        .position(|w| w == [0x11, 0x01])
        .expect("StripOffsets entry");
    file[pos + 8..pos + 12].fill(0);
    assert!(decode_tiff(&file).is_err());
}

// ---------------------------------------------------------------------------
// YCbCr and separated (CMYK) photometrics
// ---------------------------------------------------------------------------

/// YCbCr image: width/height, subsampling, one strip per payload.
fn ycbcr(le: bool, width: u32, height: u32, subsampling: (u32, u32), payload: &[u8]) -> Vec<u8> {
    ycbcr_strips(
        le,
        width,
        height,
        subsampling,
        height,
        vec![payload.to_vec()],
    )
}

/// YCbCr image with an explicit RowsPerStrip and strip list.
fn ycbcr_strips(
    le: bool,
    width: u32,
    height: u32,
    subsampling: (u32, u32),
    rps: u32,
    strips: Vec<Vec<u8>>,
) -> Vec<u8> {
    Builder::new(le)
        .tag(0x100, SHORT, vec![width])
        .tag(0x101, SHORT, vec![height])
        .tag(0x102, SHORT, vec![8, 8, 8])
        .tag(0x103, SHORT, vec![1])
        .tag(0x106, SHORT, vec![6])
        .tag(0x115, SHORT, vec![3])
        .tag(0x116, SHORT, vec![rps])
        .tag(0x212, SHORT, vec![subsampling.0, subsampling.1])
        .strips(strips)
        .build()
}

#[test]
fn ycbcr_444_splits_planes() {
    // Two 4:4:4 blocks per row: Y then U then V for each block.
    let payload = [
        10, 100, 150, 20, 110, 160, // row 0
        30, 120, 170, 40, 130, 180, // row 1
    ];
    for le in [true, false] {
        let file = ycbcr(le, 2, 2, (1, 1), &payload);
        let frame = decode(&file);
        let v = video(&frame);
        assert_eq!(v.format, PixelFormat::Yuv444p);
        assert_eq!(plane(v, 0), &[10, 20, 30, 40]);
        assert_eq!(plane(v, 1), &[100, 110, 120, 130]);
        assert_eq!(plane(v, 2), &[150, 160, 170, 180]);
    }
}

#[test]
fn ycbcr_422_subsamples_horizontally() {
    // 4x2, one block per row covers two luma columns at 4:2:2.
    let payload = [
        10, 11, 100, 150, // row 0
        20, 21, 101, 151, // row 1
    ];
    let file = ycbcr(true, 2, 2, (2, 1), &payload);
    let frame = decode(&file);
    let v = video(&frame);
    assert_eq!(v.format, PixelFormat::Yuv422p);
    assert_eq!(plane(v, 0), &[10, 11, 20, 21]);
    assert_eq!(plane(v, 1), &[100, 101]);
    assert_eq!(plane(v, 2), &[150, 151]);
}

#[test]
fn ycbcr_420_subsamples_both_ways() {
    // 4x2, blocks of 2x2: four Y samples, then U and V, per block.
    let payload = [
        1, 2, 5, 6, 100, 150, // block (0,0): rows 0..1, cols 0..1
        3, 4, 7, 8, 101, 151, // block (1,0): rows 0..1, cols 2..3
    ];
    let file = ycbcr(true, 4, 2, (2, 2), &payload);
    let frame = decode(&file);
    let v = video(&frame);
    assert_eq!(v.format, PixelFormat::Yuv420p);
    assert_eq!(plane(v, 0), &[1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(plane(v, 1), &[100, 101]);
    assert_eq!(plane(v, 2), &[150, 151]);
}

#[test]
fn ycbcr_subsampling_tails_are_clamped() {
    // 3x3 at 4:2:0 with RowsPerStrip 2: the last block column and row must
    // clamp instead of overflowing the planes. Expected values follow
    // FFmpeg's unpack_yuv exactly, including the re-writes caused by
    // clamping onto the last row/column.
    let strip0 = [
        1, 2, 3, 4, 100, 150, // block (0,0)
        5, 6, 7, 8, 101, 151, // block (1,0)
    ];
    let strip1 = [
        9, 10, 11, 12, 102, 152, // block (0,1)
        13, 14, 15, 16, 103, 153, // block (1,1)
    ];
    let file = ycbcr_strips(
        true,
        3,
        3,
        (2, 2),
        2,
        vec![strip0.to_vec(), strip1.to_vec()],
    );
    let frame = decode(&file);
    let v = video(&frame);
    assert_eq!(v.format, PixelFormat::Yuv420p);
    assert_eq!(v.planes[0].linesize, 3);
    assert_eq!(v.planes[1].linesize, 2);
    assert_eq!(plane(v, 0), &[1, 2, 6, 3, 4, 8, 11, 12, 16]);
    assert_eq!(plane(v, 1), &[100, 101, 102, 103]);
    assert_eq!(plane(v, 2), &[150, 151, 152, 153]);
}

#[test]
fn ycbcr_requires_yuv_layout() {
    // 8-bit gray with YCbCr photometric: FFmpeg rejects the YCbCr variant.
    let file = image(true, 1, 1, &[8], 6, 1, &[0]);
    let err = decode_tiff(&file).unwrap_err();
    assert!(format!("{err}").contains("YCbCr"), "{err}");
}

#[test]
fn ycbcr_rejects_unknown_subsampling() {
    let file = ycbcr(true, 1, 1, (8, 1), &[0; 3]);
    assert!(decode_tiff(&file).is_err());
}

#[test]
fn ycbcr_rejects_zero_width() {
    // width == 0 must not underflow `(width - 1) / sub0 + 1`.
    let file = ycbcr(true, 0, 1, (1, 1), &[]);
    assert!(decode_tiff(&file).is_err());
}

#[test]
fn ycbcr_rejects_zero_height() {
    // height == 0 is rejected before any plane indexing.
    let file = ycbcr(true, 1, 0, (1, 1), &[]);
    assert!(decode_tiff(&file).is_err());
}

#[test]
fn fax_rejects_zero_width() {
    // width == 0 must not underflow the offset/size math in unpack_fax.
    let file = image(true, 0, 1, &[1], 0, 2, &[]);
    assert!(decode_tiff(&file).is_err());
}

#[test]
fn fax_rejects_zero_height() {
    let file = image(true, 1, 0, &[1], 0, 2, &[]);
    assert!(decode_tiff(&file).is_err());
}

#[test]
fn g4_malformed_data_is_rejected() {
    // Malformed G4 data must be reported as an error, not silently replaced
    // with the reference line. FFmpeg's ff_ccitt_unpack returns an error on
    // 2D decode failure.
    let mut dst = [0u8; 2];
    let err = crate::faxcompr::ccitt_unpack(&mut dst, 8, 1, 1, &[], 4, 0).unwrap_err();
    assert!(format!("{err}").contains("fax line past end of data"));
}

#[test]
fn cmyk_expands_to_rgb0() {
    // FFmpeg's expansion: k = 255 - K; c = (255 - C) * k; out = c * 257 >> 16.
    let payload = [10, 20, 30, 40, 0, 0, 0, 0];
    let file = image(true, 2, 1, &[8, 8, 8, 8], 5, 1, &payload);
    let frame = decode(&file);
    let v = video(&frame);
    assert_eq!(v.format, PixelFormat::Rgbx);
    assert_eq!(row(v, 0, 8), &[206, 198, 189, 255, 254, 254, 254, 255]);
}

#[test]
fn cmyka_expands_to_rgba() {
    // Five components unpack through a temporary 5-byte buffer; alpha is
    // copied verbatim.
    let payload = [10, 20, 30, 40, 50];
    let file = image(true, 1, 1, &[8, 8, 8, 8, 8], 5, 1, &payload);
    let frame = decode(&file);
    let v = video(&frame);
    assert_eq!(v.format, PixelFormat::Rgba);
    assert_eq!(row(v, 0, 4), &[206, 198, 189, 50]);
}

#[test]
fn cmyk16_be_expands_to_rgba64be() {
    let mut payload = Vec::new();
    for v in [1000u16, 2000, 3000, 4000] {
        payload.extend_from_slice(&v.to_be_bytes());
    }
    let file = image(false, 1, 1, &[16, 16, 16, 16], 5, 1, &payload);
    let frame = decode(&file);
    let v = video(&frame);
    assert_eq!(v.format, PixelFormat::Rgba64be);
    let expected: Vec<u8> = [60596u16, 59657, 58718, 65535]
        .iter()
        .flat_map(|v| v.to_be_bytes())
        .collect();
    assert_eq!(row(v, 0, 8), &expected[..]);
}

#[test]
fn g3_2d_t4_options_are_honored() {
    // G3 2D is selected by T4Options bit 0. The option must be applied
    // regardless of IFD tag parse order (Compression vs T4Options).
    // Payload is a G3 2D all-white 8px line: tag bit 0 (2D) + V0 (1).
    let file = Builder::new(true)
        .tag(0x100, SHORT, vec![8]) // Width
        .tag(0x101, SHORT, vec![1]) // Height
        .tag(0x102, SHORT, vec![1]) // BitsPerSample
        .tag(0x103, SHORT, vec![3]) // Compression = G3
        .tag(0x106, SHORT, vec![0]) // Photometric = WhiteIsZero
        .tag(0x115, SHORT, vec![1]) // SamplesPerPixel
        .tag(0x116, SHORT, vec![1]) // RowsPerStrip
        .tag(0x124, LONG, vec![1]) // T4Options: 2D
        .strips(vec![vec![0b0100_0000]])
        .build();
    let frame = decode(&file);
    let v = video(&frame);
    assert_eq!(row(v, 0, 1), &[0xFF]);
}

#[test]
fn ycbcr_last_strip_block_rows_beyond_image_are_clamped() {
    // width=2,height=3, subsampling 2x2, RowsPerStrip=2. The last strip has
    // 1 image line but the 2-row block carries 2 luma rows; out-of-image
    // samples must be clamped to the image edge (FFmpeg-compatible) and must
    // not panic/OOB.
    // Block layout (sub0=2,sub1=2): Y(j=0,k=0),Y(j=0,k=1), Y(j=1,k=0),Y(j=1,k=1), U, V.
    let strip0 = vec![
        10, 11, // row 0
        20, 21, // row 1
        128, 128,
    ];
    let strip1 = vec![
        30, 31, // row 2 (inside image, last row)
        99, 99, // row 3 (beyond image) clamps onto row 2
        128, 128,
    ];
    let file = ycbcr_strips(true, 2, 3, (2, 2), 2, vec![strip0, strip1]);
    let frame = decode(&file);
    let v = video(&frame);
    assert_eq!(v.format, PixelFormat::Yuv420p);
    assert_eq!(plane(v, 0), &[10, 11, 20, 21, 99, 99]);
}
