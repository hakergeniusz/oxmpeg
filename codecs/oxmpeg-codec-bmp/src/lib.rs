#![forbid(unsafe_code)]
//! BMP (Windows and OS/2 bitmap) still-image codec for oxmpeg (native, pure Rust).
//!
//! A faithful translation of FFmpeg's `libavcodec/bmp.c` (decoder),
//! `libavcodec/bmpenc.c` (encoder) and the BMP-reachable paths of
//! `libavcodec/msrledec.c` (RLE4/RLE8): a packet is one complete BMP file, the
//! decoder turns it into one frame, the encoder turns one frame into a whole
//! file.
//!
//! Decoder coverage, mirroring `bmp_decode_frame`:
//! - information headers 12 (OS/2 v1), 40, 56, 64 (OS/2 v2), 108 and 124
//! - bit depths 1, 4, 8, 16, 24 and 32, with BI_RGB, BI_BITFIELDS, RLE8 and
//!   RLE4 compression (RLE through the ported MS RLE decoder)
//! - palettes of 3-byte (OS/2) or 4-byte entries, `biClrUsed` honoured
//! - top-down images (`biHeight` negative); FFmpeg pre-flips the frame only
//!   for RLE8 but flips it back after both RLE depths, so the net output is
//!   top-down for RLE4 and RLE8 alike
//! - the 32-bit BI_RGB alpha probe: an all-zero alpha channel renames the
//!   output from `bgra` to `bgr0`, exactly as FFmpeg does
//!
//! Output pixel formats are FFmpeg's: `pal8` for paletted 1/4/8-bit images,
//! `gray8` for palette-less 8-bit, `bgr24`, `bgra`/`bgr0`, the
//! `0rgb`/`rgb0`/`0bgr` variants for 32-bit bitfields, and
//! `rgb555`/`rgb565`/`rgb444` for 16-bit.
//!
//! Encoder coverage follows `bmpenc.c` for the pixel formats oxmpeg models:
//! `bgra`, `bgr24`, `rgb565le`, `rgb555le`, `rgb444le`, `gray8`, `pal8` and
//! `monoblack`. It writes a `BITMAPFILEHEADER` plus a 40-byte
//! `BITMAPINFOHEADER` (plus colour masks for the 16-bit bitfields formats and
//! a palette where the format has one) and bottom-up, 4-byte-aligned rows.

use std::collections::VecDeque;

use oxmpeg_codec::decoder::{CodecParameters, Decoder, DecoderDescriptor};
use oxmpeg_codec::descriptor::{CodecCapabilities, CodecDescriptor, CodecProperties};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder, EncoderDescriptor};
use oxmpeg_codec::registry::{DecoderFactory, EncoderFactory};
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame, FrameFlags, FramePlane, PictureType};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::{Buffer, SampleFormat};
use tracing::debug;

// biCompression values, from libavcodec/bmp.h.
const BMP_RGB: u32 = 0;
const BMP_RLE8: u32 = 1;
const BMP_RLE4: u32 = 2;
const BMP_BITFIELDS: u32 = 3;

const BITMAPFILEHEADER_SIZE: u32 = 14;
const BITMAPINFOHEADER_SIZE: u32 = 40;

fn invalid(msg: &str) -> Error {
    Error::InvalidData.with_context(format!("bmp: {msg}"))
}

// ---------------------------------------------------------------------------
// Bounds-checked little/big-endian reader (FFmpeg's bytestream helpers)
// ---------------------------------------------------------------------------

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn left(&self) -> usize {
        self.buf.len() - self.pos
    }

    fn slice(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| invalid("unexpected end of data"))?;
        let bytes = self
            .buf
            .get(self.pos..end)
            .ok_or_else(|| invalid("unexpected end of data"))?;
        self.pos = end;
        Ok(bytes)
    }

    fn skip(&mut self, n: usize) -> Result<()> {
        self.slice(n).map(|_| ())
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.slice(1)?[0])
    }

    fn le16(&mut self) -> Result<u16> {
        let b = self.slice(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn le32(&mut self) -> Result<u32> {
        let b = self.slice(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn be16(&mut self) -> Result<u16> {
        let b = self.slice(2)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }
}

// ---------------------------------------------------------------------------
// Header parsing
// ---------------------------------------------------------------------------

/// Parsed BMP header fields shared by the decoder and the format probe.
#[derive(Debug, Clone, Copy)]
pub struct BmpHeader {
    /// Image width in pixels (always positive).
    pub width: u32,
    /// Image height in pixels, absolute (see `top_down` for row order).
    pub height: u32,
    /// True when the file stores rows top-down (`biHeight` negative).
    pub top_down: bool,
    /// Bits per pixel from `biBitCount`.
    pub depth: u32,
    /// Compression from `biCompression` (BI_RGB when the header is too old).
    pub compression: u32,
    /// `biSize`: size of the information header.
    pub info_header_size: u32,
    /// `bfOffBits`: offset of the pixel data from the start of the file.
    pub data_offset: u32,
    /// Colour masks from a BITFIELDS header, in file order (R, G, B).
    pub masks: [u32; 3],
    /// Alpha mask (BITFIELDS with a >40-byte information header), else 0.
    pub alpha_mask: u32,
    /// The pixel format FFmpeg's decoder reports for this header (before the
    /// post-decode 32-bit alpha probe that may turn `bgra` into `bgr0`).
    pub pixel_format: PixelFormat,
}

/// Map a BMP header to FFmpeg's `pix_fmt` for it, or `None` when FFmpeg
/// leaves `AV_PIX_FMT_NONE` (the caller then reports "unsupported pixel
/// format").
fn map_pixel_format(
    depth: u32,
    compression: u32,
    has_palette: bool,
    masks: [u32; 3],
    alpha_mask: u32,
) -> Option<PixelFormat> {
    match depth {
        32 => {
            if compression == BMP_BITFIELDS {
                match masks {
                    [0xFF00_0000, 0x00FF_0000, 0x0000_FF00] => Some(if alpha_mask != 0 {
                        PixelFormat::Abgr
                    } else {
                        PixelFormat::Xbgr
                    }),
                    [0x00FF_0000, 0x0000_FF00, 0x0000_00FF] => Some(if alpha_mask != 0 {
                        PixelFormat::Bgra
                    } else {
                        PixelFormat::Bgrx
                    }),
                    [0x0000_FF00, 0x00FF_0000, 0xFF00_0000] => Some(if alpha_mask != 0 {
                        PixelFormat::Argb
                    } else {
                        PixelFormat::Xrgb
                    }),
                    [0x0000_00FF, 0x0000_FF00, 0x00FF_0000] => Some(if alpha_mask != 0 {
                        PixelFormat::Rgba
                    } else {
                        PixelFormat::Rgbx
                    }),
                    _ => None,
                }
            } else {
                Some(PixelFormat::Bgra)
            }
        }
        24 => Some(PixelFormat::Bgr24),
        16 => match compression {
            BMP_RGB => Some(PixelFormat::Rgb555),
            BMP_BITFIELDS => match masks {
                [0xF800, 0x07E0, 0x001F] => Some(PixelFormat::Rgb565),
                [0x7C00, 0x03E0, 0x001F] => Some(PixelFormat::Rgb555),
                [0x0F00, 0x00F0, 0x000F] => Some(PixelFormat::Rgb444),
                _ => None,
            },
            _ => None,
        },
        8 => Some(if has_palette {
            PixelFormat::Pal8
        } else {
            PixelFormat::Gray8
        }),
        1 | 4 => {
            if has_palette {
                Some(PixelFormat::Pal8)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Parse and validate a BMP header exactly like `bmp_decode_frame` up to (and
/// including) pixel-format selection.
pub fn parse_header(data: &[u8]) -> Result<BmpHeader> {
    if data.len() < BITMAPFILEHEADER_SIZE as usize {
        return Err(invalid(&format!("buf size too small ({})", data.len())));
    }
    let mut r = Reader::new(data);
    if r.u8()? != b'B' || r.u8()? != b'M' {
        return Err(invalid("bad magic number"));
    }

    let mut fsize = r.le32()?;
    if (data.len() as u32) < fsize {
        debug!(
            buf_size = data.len(),
            fsize, "bmp: not enough data, trying to decode anyway"
        );
        fsize = data.len() as u32;
    }
    r.skip(4)?; // reserved1 + reserved2
    let hsize = r.le32()?;
    let ihsize = r.le32()?;
    if u64::from(ihsize) + 14 > u64::from(hsize) {
        return Err(invalid(&format!("invalid header size {hsize}")));
    }

    // Sometimes the file size is set to some header size; use the real size.
    if fsize == 14 || fsize == ihsize + 14 {
        fsize = data.len() as u32 - 2;
    }
    if fsize <= hsize {
        return Err(invalid(&format!(
            "Declared file size is less than header size ({fsize} < {hsize})"
        )));
    }

    let (width_raw, height_raw) = match ihsize {
        40 | 56 | 64 | 108 | 124 => (r.le32()? as i32, r.le32()? as i32),
        12 => (i32::from(r.le16()?), i32::from(r.le16()?)),
        _ => {
            return Err(Error::PatchwelcomeNotImplemented
                .with_context(format!("bmp: Information header size {ihsize}")));
        }
    };

    // planes
    if r.le16()? != 1 {
        return Err(invalid("invalid BMP header"));
    }

    let depth = u32::from(r.le16()?);

    let compression = if ihsize >= 40 { r.le32()? } else { BMP_RGB };

    if !matches!(compression, BMP_RGB | BMP_BITFIELDS | BMP_RLE4 | BMP_RLE8) {
        return Err(invalid(&format!("BMP coding {compression} not supported")));
    }

    let mut masks = [0u32; 3];
    let mut alpha_mask = 0u32;
    if compression == BMP_BITFIELDS {
        r.skip(20)?;
        masks[0] = r.le32()?;
        masks[1] = r.le32()?;
        masks[2] = r.le32()?;
        if ihsize > 40 {
            alpha_mask = r.le32()?;
        }
    }

    // ff_set_dimensions(): reject non-positive dimensions and absurd sizes
    // (av_image_check_size2 caps the pixel count at INT_MAX).
    if width_raw <= 0 || height_raw == 0 || height_raw == i32::MIN {
        return Err(invalid(&format!(
            "Failed to set dimensions {width_raw} {height_raw}"
        )));
    }
    let width = width_raw as u32;
    let height = height_raw.unsigned_abs();
    if u64::from(width) * u64::from(height) > i32::MAX as u64 {
        return Err(invalid(&format!(
            "Failed to set dimensions {width_raw} {height_raw}"
        )));
    }

    let has_palette = hsize - ihsize - 14 > 0;
    let pixel_format = map_pixel_format(depth, compression, has_palette, masks, alpha_mask)
        .ok_or_else(|| invalid("unsupported pixel format"))?;

    Ok(BmpHeader {
        width,
        height,
        top_down: height_raw < 0,
        depth,
        compression,
        info_header_size: ihsize,
        data_offset: hsize,
        masks,
        alpha_mask,
        pixel_format,
    })
}

// ---------------------------------------------------------------------------
// Decoding
// ---------------------------------------------------------------------------

/// Bytes per row of the decoder's output plane for `format`.
fn plane_row_bytes(format: PixelFormat, width: usize) -> Result<usize> {
    let bpp = match format {
        PixelFormat::Pal8 | PixelFormat::Gray8 => 1,
        PixelFormat::Rgb555 | PixelFormat::Rgb565 | PixelFormat::Rgb444 => 2,
        PixelFormat::Bgr24 => 3,
        PixelFormat::Bgra
        | PixelFormat::Xrgb
        | PixelFormat::Rgbx
        | PixelFormat::Xbgr
        | PixelFormat::Bgrx
        | PixelFormat::Abgr
        | PixelFormat::Argb
        | PixelFormat::Rgba => 4,
        other => {
            return Err(Error::Other(format!(
                "bmp: unhandled output format {other:?}"
            )));
        }
    };
    width
        .checked_mul(bpp)
        .ok_or_else(|| invalid("image too large"))
}

/// Allocate a zeroed plane of `len` bytes, turning an impossible size into a
/// data error instead of an allocator abort.
fn alloc_plane(len: usize) -> Result<Vec<u8>> {
    let mut plane: Vec<u8> = Vec::new();
    plane
        .try_reserve_exact(len)
        .map_err(|_| invalid("image too large"))?;
    plane.resize(len, 0);
    Ok(plane)
}

/// Destination row for a decoder `line` counter: FFmpeg walks the frame from
/// the bottom for bottom-up files (and from the top when the RLE path has
/// flipped the frame for a top-down RLE8 file).
fn row_index(line: i64, height: usize, row_flip: bool) -> Option<usize> {
    if line < 0 || line >= height as i64 {
        return None;
    }
    let line = line as usize;
    Some(if row_flip { height - 1 - line } else { line })
}

fn row_mut(
    plane: &mut [u8],
    stride: usize,
    row: Option<usize>,
    offset: usize,
    len: usize,
) -> Option<&mut [u8]> {
    let row = row?;
    let start = row.checked_mul(stride)?.checked_add(offset)?;
    let end = start.checked_add(len)?;
    if offset + len > stride {
        return None;
    }
    plane.get_mut(start..end)
}

/// Port of `msrle_decode_pal4` (4-bit RLE into an 8-bit palette plane).
fn rle4_decode(
    plane: &mut [u8],
    stride: usize,
    width: usize,
    height: usize,
    row_flip: bool,
    r: &mut Reader<'_>,
) -> Result<()> {
    let mut pixel_ptr: i64 = 0;
    let mut line: i64 = height as i64 - 1;

    while line >= 0 && pixel_ptr <= width as i64 {
        if r.left() == 0 {
            return Err(invalid("MS RLE: bytestream overrun"));
        }
        let mut rle_code = r.u8()?;
        if rle_code == 0 {
            let stream_byte = r.u8()?;
            if stream_byte == 0 {
                // line is done, go to the next one
                line -= 1;
                pixel_ptr = 0;
            } else if stream_byte == 1 {
                // decode is done
                return Ok(());
            } else if stream_byte == 2 {
                // reposition frame decode coordinates
                let dx = r.u8()?;
                pixel_ptr += i64::from(dx);
                let dy = r.u8()?;
                line -= i64::from(dy);
            } else {
                // copy pixels from the encoded stream
                let odd_pixel = stream_byte & 1;
                rle_code = stream_byte.div_ceil(2);
                let extra_byte = rle_code & 1;
                if pixel_ptr + 2 * i64::from(rle_code) - i64::from(odd_pixel) > width as i64
                    || r.left() < rle_code as usize
                {
                    return Err(invalid(
                        "MS RLE: frame/stream ptr just went out of bounds (copy)",
                    ));
                }
                for i in 0..rle_code {
                    if pixel_ptr >= width as i64 {
                        break;
                    }
                    let b = r.u8()?;
                    let row = row_index(line, height, row_flip);
                    if let Some(dst) = row_mut(plane, stride, row, pixel_ptr as usize, 1) {
                        dst[0] = b >> 4;
                    }
                    pixel_ptr += 1;
                    if i + 1 == rle_code && odd_pixel != 0 {
                        break;
                    }
                    if pixel_ptr >= width as i64 {
                        break;
                    }
                    let row = row_index(line, height, row_flip);
                    if let Some(dst) = row_mut(plane, stride, row, pixel_ptr as usize, 1) {
                        dst[0] = b & 0x0F;
                    }
                    pixel_ptr += 1;
                }
                // if the RLE code is odd, skip a byte in the stream
                if extra_byte != 0 {
                    r.skip(1)?;
                }
            }
        } else {
            // decode a run of data
            if pixel_ptr + i64::from(rle_code) > width as i64 + 1 {
                return Err(invalid("MS RLE: frame ptr just went out of bounds (run)"));
            }
            let b = r.u8()?;
            for i in 0..rle_code {
                if pixel_ptr >= width as i64 {
                    break;
                }
                let row = row_index(line, height, row_flip);
                if let Some(dst) = row_mut(plane, stride, row, pixel_ptr as usize, 1) {
                    dst[0] = if i & 1 == 0 { b >> 4 } else { b & 0x0F };
                }
                pixel_ptr += 1;
            }
        }
    }

    // one last sanity check on the way out
    if r.left() > 0 {
        return Err(invalid("MS RLE: ended frame decode with bytes left over"));
    }
    Ok(())
}

/// Port of `msrle_decode_8_16_24_32` (RLE for 8/16/24/32-bit depths).
fn rle_decode_8_16_24_32(
    plane: &mut [u8],
    stride: usize,
    height: usize,
    depth: u32,
    row_flip: bool,
    r: &mut Reader<'_>,
) -> Result<()> {
    let bpp = (depth >> 3) as usize;
    let width = stride / bpp;
    let mut line: i64 = height as i64 - 1;
    let mut pos: i64 = 0;

    while r.left() > 0 {
        let p1 = r.u8()?;
        if p1 == 0 {
            // escape code
            let p2 = r.u8()?;
            if p2 == 0 {
                // end of line
                line -= 1;
                if line < 0 {
                    if r.be16()? == 1 {
                        // end of picture
                        return Ok(());
                    }
                    return Err(invalid("Next line is beyond picture bounds"));
                }
                pos = 0;
                continue;
            } else if p2 == 1 {
                // end of picture
                return Ok(());
            } else if p2 == 2 {
                // skip
                let dx = r.u8()?;
                let dy = r.u8()?;
                line -= i64::from(dy);
                pos += i64::from(dx);
                if line < 0 || pos >= width as i64 {
                    return Err(invalid("Skip beyond picture bounds"));
                }
                continue;
            }
            // copy data
            let bytes = p2 as usize * bpp;
            if pos as usize * bpp + bytes > stride {
                r.skip(2 * bpp)?;
                continue;
            }
            if r.left() < bytes {
                return Err(invalid("bytestream overrun"));
            }
            let row = row_index(line, height, row_flip);
            match depth {
                8 | 24 => {
                    let src = r.slice(bytes)?;
                    if let Some(dst) = row_mut(plane, stride, row, pos as usize * bpp, bytes) {
                        dst.copy_from_slice(src);
                    }
                }
                16 => {
                    for i in 0..p2 as usize {
                        let v = r.le16()?.to_le_bytes();
                        if let Some(dst) =
                            row_mut(plane, stride, row, pos as usize * bpp + 2 * i, 2)
                        {
                            dst.copy_from_slice(&v);
                        }
                    }
                }
                32 => {
                    for i in 0..p2 as usize {
                        let v = r.le32()?.to_le_bytes();
                        if let Some(dst) =
                            row_mut(plane, stride, row, pos as usize * bpp + 4 * i, 4)
                        {
                            dst.copy_from_slice(&v);
                        }
                    }
                }
                _ => {}
            }
            // RLE8 copy is padded - runs are not
            if depth == 8 && p2 & 1 != 0 {
                r.skip(1)?;
            }
            pos += i64::from(p2);
        } else {
            // run of pixels
            if pos as usize * bpp + p1 as usize * bpp > stride {
                // FFmpeg continues without consuming the pixel value.
                continue;
            }
            let row = row_index(line, height, row_flip);
            match depth {
                8 => {
                    let v = r.u8()?;
                    if let Some(dst) = row_mut(plane, stride, row, pos as usize, p1 as usize) {
                        dst.fill(v);
                    }
                }
                16 => {
                    let v = r.le16()?.to_le_bytes();
                    for i in 0..p1 as usize {
                        if let Some(dst) = row_mut(plane, stride, row, (pos as usize + i) * 2, 2) {
                            dst.copy_from_slice(&v);
                        }
                    }
                }
                24 => {
                    let v = r.slice(3)?.to_vec();
                    for i in 0..p1 as usize {
                        if let Some(dst) = row_mut(plane, stride, row, (pos as usize + i) * 3, 3) {
                            dst.copy_from_slice(&v);
                        }
                    }
                }
                32 => {
                    let v = r.le32()?.to_le_bytes();
                    for i in 0..p1 as usize {
                        if let Some(dst) = row_mut(plane, stride, row, (pos as usize + i) * 4, 4) {
                            dst.copy_from_slice(&v);
                        }
                    }
                }
                _ => {}
            }
            pos += i64::from(p1);
        }
    }

    debug!("bmp: MS RLE warning: no end-of-picture code");
    Ok(())
}

/// Decode one complete BMP file into a frame. See the crate docs for the
/// coverage and the FFmpeg behaviour that is mirrored.
pub fn decode_bmp(data: &[u8]) -> Result<Frame> {
    let header = parse_header(data)?;
    let width = header.width;
    let height = header.height;
    let depth = header.depth;
    let compression = header.compression;
    let ihsize = header.info_header_size;
    let hsize = header.data_offset;
    let w = width as usize;
    let h = height as usize;
    let mut format = header.pixel_format;

    let stride = plane_row_bytes(format, w)?;
    let plane_len = stride
        .checked_mul(h)
        .ok_or_else(|| invalid("image too large"))?;
    // Same 2 GiB cap the other image decoders use; keeps a hostile header
    // from asking for an unbounded allocation.
    if plane_len > (1usize << 31) {
        return Err(invalid("image too large"));
    }
    let mut plane = alloc_plane(plane_len)?;

    let data_start = hsize as usize;
    let dsize: i64 = data.len() as i64 - hsize as i64;

    // Line size in the file is a multiple of 4.
    let mut n: i64 = ((w as i64 * i64::from(depth) + 31) / 8) & !3;
    if n * h as i64 > dsize && compression != BMP_RLE4 && compression != BMP_RLE8 {
        n = (w as i64 * i64::from(depth) + 7) / 8;
        if n * h as i64 > dsize {
            return Err(invalid(&format!(
                "not enough data ({} < {})",
                dsize,
                n * h as i64
            )));
        }
        debug!("bmp: data size too small, assuming missing line alignment");
    }

    // Palette plane for paletted formats (FFmpeg's data[1], 256 entries of
    // little-endian 0xAARRGGBB).
    let mut palette: Option<Vec<u8>> = None;
    if format == PixelFormat::Pal8 {
        let palette_bytes = (hsize - ihsize - 14) as usize;
        let mut colors: usize = 1usize << depth;
        if ihsize >= 36 {
            // biClrUsed lives at file offset 46.
            let raw = data
                .get(46..50)
                .ok_or_else(|| invalid("truncated header"))?;
            let t = i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
            if t < 0 || t as u32 > (1u32 << depth) {
                debug!(colors = t, depth, "bmp: Incorrect number of colors");
            } else if t != 0 {
                colors = t as usize;
            }
        } else {
            colors = 256.min(palette_bytes / 3);
        }
        let mut pal = vec![0u8; 256 * 4];
        let pal_start = 14 + ihsize as usize;
        // 3 bytes per entry for OS/2 bitmaps, 4 for Windows ones.
        let entry_size = if palette_bytes < colors * 4 {
            if palette_bytes < colors * 3 {
                return Err(invalid("palette doesn't fit in packet"));
            }
            3
        } else {
            4
        };
        for i in 0..colors {
            let start = pal_start + i * entry_size;
            let entry = data
                .get(start..start + 3)
                .ok_or_else(|| invalid("palette doesn't fit in packet"))?;
            pal[i * 4] = entry[0];
            pal[i * 4 + 1] = entry[1];
            pal[i * 4 + 2] = entry[2];
            pal[i * 4 + 3] = 0xFF;
        }
        palette = Some(pal);
    }

    if compression == BMP_RLE4 || compression == BMP_RLE8 {
        // FFmpeg's bmp.c pre-flips the destination only for top-down RLE8,
        // then flips it back after decoding both RLE4 and RLE8. The net
        // output orientation is top-down for either depth, so row_flip is
        // simply the top-down flag here.
        let row_flip = header.top_down;
        let mut r = Reader::new(
            data.get(data_start..)
                .ok_or_else(|| invalid("truncated pixel data"))?,
        );
        if depth == 4 {
            rle4_decode(&mut plane, stride, w, h, row_flip, &mut r)?;
        } else {
            rle_decode_8_16_24_32(&mut plane, stride, h, depth, row_flip, &mut r)?;
        }
    } else {
        let mut src = data_start;
        for i in 0..h {
            let row = if header.top_down { i } else { h - 1 - i };
            let end = src
                .checked_add(n as usize)
                .ok_or_else(|| invalid("not enough data"))?;
            let row_src = data
                .get(src..end)
                .ok_or_else(|| invalid("not enough data"))?;
            let dst = plane
                .get_mut(row * stride..(row + 1) * stride)
                .ok_or_else(|| invalid("image too large"))?;
            match depth {
                1 => {
                    for j in 0..w >> 3 {
                        for k in 0..8 {
                            dst[j * 8 + k] = (row_src[j] >> (7 - k)) & 1;
                        }
                    }
                    for j in 0..(w & 7) {
                        dst[w - (w & 7) + j] = (row_src[w >> 3] >> (7 - j)) & 1;
                    }
                }
                4 => {
                    for j in 0..n as usize {
                        if 2 * j < w {
                            dst[2 * j] = (row_src[j] >> 4) & 0xF;
                        }
                        if 2 * j + 1 < w {
                            dst[2 * j + 1] = row_src[j] & 0xF;
                        }
                    }
                }
                8 | 24 | 32 => {
                    let copy_len = (n as usize).min(stride);
                    dst[..copy_len].copy_from_slice(&row_src[..copy_len]);
                }
                16 => {
                    let copy_len = (w * 2).min(stride).min(row_src.len());
                    dst[..copy_len].copy_from_slice(&row_src[..copy_len]);
                }
                _ => return Err(invalid("BMP decoder is broken")),
            }
            src = end;
        }
    }

    // 32-bit BI_RGB with a fully transparent alpha channel is reported as
    // BGR0 rather than BGRA (bmp.c's post-decode probe).
    if format == PixelFormat::Bgra {
        let mut all_zero = true;
        'rows: for i in 0..h {
            for j in 0..w {
                if plane[i * stride + 4 * j + 3] != 0 {
                    all_zero = false;
                    break 'rows;
                }
            }
        }
        if all_zero {
            format = PixelFormat::Bgrx;
        }
    }

    let mut frame = Frame::new_video(width, height, format);
    if let Some(video) = frame.video_mut() {
        video.picture_type = PictureType::I;
        video.planes.push(FramePlane {
            buffer: Buffer::from_slice(&plane),
            offset: 0,
            linesize: stride,
        });
        if let Some(pal) = palette {
            video.planes.push(FramePlane {
                buffer: Buffer::from_slice(&pal),
                offset: 0,
                linesize: 256 * 4,
            });
        }
    }
    frame.flags |= FrameFlags::KEY;
    debug!(width, height, ?format, "bmp: decoded image");
    Ok(frame)
}

// ---------------------------------------------------------------------------
// Encoding
// ---------------------------------------------------------------------------

fn encoder_bit_count(format: PixelFormat) -> Option<u32> {
    match format {
        PixelFormat::Bgra => Some(32),
        PixelFormat::Bgr24 => Some(24),
        PixelFormat::Rgb555 | PixelFormat::Rgb565 | PixelFormat::Rgb444 => Some(16),
        PixelFormat::Gray8 | PixelFormat::Pal8 => Some(8),
        PixelFormat::MonoBlack => Some(1),
        _ => None,
    }
}

/// Pixel formats the BMP encoder accepts, in FFmpeg's `bmpenc.c` order
/// (restricted to the formats oxmpeg models).
const ENCODED_FORMATS: &[PixelFormat] = &[
    PixelFormat::Bgra,
    PixelFormat::Bgr24,
    PixelFormat::Rgb565,
    PixelFormat::Rgb555,
    PixelFormat::Rgb444,
    PixelFormat::Gray8,
    PixelFormat::Pal8,
    PixelFormat::MonoBlack,
];

/// Encode one video frame as a complete BMP file (BITMAPFILEHEADER +
/// BITMAPINFOHEADER, bottom-up rows padded to 4 bytes), following
/// `bmpenc.c`.
pub fn encode_bmp(frame: &Frame) -> Result<Vec<u8>> {
    let video = frame.video().ok_or(Error::InvalidArgument)?;
    let (w, h, format) = (video.width, video.height, video.format);
    if w == 0 || h == 0 {
        return Err(Error::InvalidArgument.with_context("bmp: zero-sized frame"));
    }
    let bit_count = encoder_bit_count(format).ok_or_else(|| {
        Error::InvalidArgument.with_context(format!("bmp: unsupported pixel format {format:?}"))
    })?;

    // Colour table; for 16-bit bitfields the masks are stored where the
    // palette would be, exactly like FFmpeg ("abuse pal to hold color masks").
    let mut compression = BMP_RGB;
    let mut color_table: Vec<u32> = Vec::new();
    match format {
        PixelFormat::Rgb444 => {
            compression = BMP_BITFIELDS;
            color_table = vec![0x0F00, 0x00F0, 0x000F];
        }
        PixelFormat::Rgb565 => {
            compression = BMP_BITFIELDS;
            color_table = vec![0xF800, 0x07E0, 0x001F];
        }
        PixelFormat::Gray8 => {
            for i in 0..256u32 {
                color_table.push((i << 16) | (i << 8) | i);
            }
        }
        PixelFormat::Pal8 => {
            let pal_plane = video.planes.get(1).ok_or_else(|| {
                Error::InvalidArgument.with_context("bmp: pal8 frame without palette plane")
            })?;
            let pal_data = pal_plane.buffer.data();
            let start = pal_plane.offset;
            let entries = pal_data
                .get(start..start + 256 * 4)
                .ok_or_else(|| invalid("palette plane too small"))?;
            for i in 0..256 {
                color_table.push(u32::from_le_bytes([
                    entries[i * 4],
                    entries[i * 4 + 1],
                    entries[i * 4 + 2],
                    entries[i * 4 + 3],
                ]));
            }
        }
        PixelFormat::MonoBlack => color_table = vec![0x000000, 0xFFFFFF],
        _ => {}
    }
    let pal_entries = if format == PixelFormat::Rgb444 || format == PixelFormat::Rgb565 {
        3
    } else {
        color_table.len()
    };

    let plane = video.planes.first().ok_or(Error::InvalidArgument)?;
    let row_bytes = ((w as u64 * u64::from(bit_count) + 7) >> 3) as usize;
    let pad_bytes = (4 - (row_bytes & 3)) & 3;
    let image_bytes = (row_bytes + pad_bytes)
        .checked_mul(h as usize)
        .ok_or_else(|| invalid("image too large"))?;
    let hsize = BITMAPFILEHEADER_SIZE as usize + BITMAPINFOHEADER_SIZE as usize + pal_entries * 4;
    let total = hsize
        .checked_add(image_bytes)
        .ok_or_else(|| invalid("image too large"))?;

    // Validate the source plane bounds once, up front.
    let plane_data = plane.buffer.data();
    let needed = plane
        .offset
        .checked_add(plane.linesize * (h as usize - 1))
        .and_then(|v| v.checked_add(row_bytes))
        .ok_or(Error::OutOfMemory)?;
    let src = plane_data
        .get(plane.offset..needed)
        .ok_or_else(|| invalid("frame plane too small"))?;

    let mut out: Vec<u8> = Vec::with_capacity(total);
    // BITMAPFILEHEADER
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // reserved1
    out.extend_from_slice(&0u16.to_le_bytes()); // reserved2
    out.extend_from_slice(&(hsize as u32).to_le_bytes()); // bfOffBits
    // BITMAPINFOHEADER
    out.extend_from_slice(&BITMAPINFOHEADER_SIZE.to_le_bytes()); // biSize
    out.extend_from_slice(&(w as i32).to_le_bytes()); // biWidth
    out.extend_from_slice(&(h as i32).to_le_bytes()); // biHeight (bottom-up)
    out.extend_from_slice(&1u16.to_le_bytes()); // biPlanes
    out.extend_from_slice(&(bit_count as u16).to_le_bytes()); // biBitCount
    out.extend_from_slice(&compression.to_le_bytes()); // biCompression
    out.extend_from_slice(&(image_bytes as u32).to_le_bytes()); // biSizeImage
    out.extend_from_slice(&0u32.to_le_bytes()); // biXPelsPerMeter
    out.extend_from_slice(&0u32.to_le_bytes()); // biYPelsPerMeter
    out.extend_from_slice(&0u32.to_le_bytes()); // biClrUsed
    out.extend_from_slice(&0u32.to_le_bytes()); // biClrImportant
    for entry in &color_table {
        out.extend_from_slice(&(entry & 0x00FF_FFFF).to_le_bytes());
    }
    // BMP rows are bottom-up: start from the last row and walk back.
    for y in (0..h as usize).rev() {
        let row = &src[y * plane.linesize..y * plane.linesize + row_bytes];
        out.extend_from_slice(row);
        out.extend(std::iter::repeat_n(0u8, pad_bytes));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Decoder / encoder trait implementations and registration
// ---------------------------------------------------------------------------

struct BmpDecoder {
    descriptor: CodecDescriptor,
    pending: VecDeque<Frame>,
    drained: bool,
}

impl BmpDecoder {
    fn new() -> Self {
        Self {
            descriptor: CodecDescriptor {
                id: CodecId::Bmp,
                media_type: MediaType::Video,
                name: "bmp",
                long_name: "BMP (Windows and OS/2 bitmap)",
                properties: CodecProperties::INTRA_ONLY.union(CodecProperties::LOSSLESS),
                profiles: &[],
            },
            pending: VecDeque::new(),
            drained: false,
        }
    }
}

impl Decoder for BmpDecoder {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<()> {
        match packet {
            Some(pkt) => {
                let mut frame = decode_bmp(pkt.data.data())?;
                frame.pts = pkt.pts;
                frame.pkt_dts = pkt.dts;
                frame.duration = pkt.duration;
                frame.best_effort_timestamp = pkt.pts;
                self.pending.push_back(frame);
                Ok(())
            }
            None => {
                self.drained = true;
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        if let Some(frame) = self.pending.pop_front() {
            Ok(frame)
        } else if self.drained {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }

    fn flush(&mut self) {
        self.pending.clear();
        self.drained = false;
    }

    fn descriptor(&self) -> &CodecDescriptor {
        &self.descriptor
    }
}

struct BmpDecoderFactory;

impl DecoderFactory for BmpDecoderFactory {
    fn descriptor(&self) -> &DecoderDescriptor {
        static DESC: DecoderDescriptor = DecoderDescriptor {
            codec_id: CodecId::Bmp,
            name: "bmp",
            long_name: "BMP (Windows and OS/2 bitmap)",
            media_type: MediaType::Video,
            capabilities: CodecCapabilities::empty(),
            properties: CodecProperties::INTRA_ONLY.union(CodecProperties::LOSSLESS),
            priority: 100,
        };
        &DESC
    }

    fn create(&self, _params: CodecParameters) -> Result<Box<dyn Decoder>> {
        Ok(Box::new(BmpDecoder::new()))
    }
}

inventory::submit!(&BmpDecoderFactory as &dyn DecoderFactory);

struct BmpEncoder {
    pending: VecDeque<Packet>,
    drained: bool,
}

impl Encoder for BmpEncoder {
    fn send_frame(&mut self, frame: Option<&Frame>) -> Result<()> {
        match frame {
            Some(f) => {
                let bytes = encode_bmp(f)?;
                let mut pkt = Packet::from_slice(&bytes);
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = f.duration;
                pkt.flags |= oxmpeg_core::packet::PacketFlags::KEY;
                self.pending.push_back(pkt);
                Ok(())
            }
            None => {
                self.drained = true;
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        if let Some(pkt) = self.pending.pop_front() {
            Ok(pkt)
        } else if self.drained {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }

    fn flush(&mut self) {
        self.pending.clear();
        self.drained = false;
    }
}

struct BmpEncoderFactory;

impl EncoderFactory for BmpEncoderFactory {
    fn descriptor(&self) -> &EncoderDescriptor {
        static DESC: EncoderDescriptor = EncoderDescriptor {
            codec_id: CodecId::Bmp,
            name: "bmp",
            long_name: "BMP (Windows and OS/2 bitmap)",
            media_type: MediaType::Video,
            capabilities: CodecCapabilities::empty(),
            properties: CodecProperties::INTRA_ONLY.union(CodecProperties::LOSSLESS),
            supported_sample_formats: &[SampleFormat::None],
            supported_pixel_formats: ENCODED_FORMATS,
            priority: 100,
        };
        &DESC
    }

    fn create(&self, _builder: EncoderBuilder) -> Result<Box<dyn Encoder>> {
        Ok(Box::new(BmpEncoder {
            pending: VecDeque::new(),
            drained: false,
        }))
    }
}

inventory::submit!(&BmpEncoderFactory as &dyn EncoderFactory);

#[cfg(test)]
mod tests;
