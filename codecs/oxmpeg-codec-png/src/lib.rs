#![forbid(unsafe_code)]
//! PNG still-image codec for oxmpeg (native, pure Rust).
//!
//! A packet is one complete PNG file (signature through IEND), mirroring
//! FFmpeg's `png` codec feeding the `image2`/`png` muxer: the encoder turns
//! a video frame into a whole PNG file, the decoder turns a whole PNG file
//! back into one frame.
//!
//! Format coverage (decoder):
//! - color types 0 (gray), 2 (RGB), 3 (palette), 4 (gray+alpha), 6 (RGBA)
//! - bit depths per the PNG spec (gray 1/2/4/8/16, palette 1/2/4/8,
//!   RGB/RGBA/gray+alpha 8/16)
//! - all five row filters and Adam7 interlacing
//! - PLTE and tRNS (palette alpha into the palette plane; gray/RGB
//!   transparency expanded to an alpha channel, as FFmpeg does)
//! - gAMA is read into frame metadata (`gamma`, value/100000); no gamma
//!   correction is applied to pixels, matching FFmpeg's png decoder,
//!   which reports the transfer characteristic instead of converting.
//!
//! Output pixel formats follow FFmpeg's png decoder mapping exactly:
//! gray 1-bit stays packed `monoblack`; gray 2/4-bit expands to `gray8`
//! (scaled by 0x55/0x11); 16-bit sources stay 16-bit (`gray16be`,
//! `rgb48be`, `rgba64be`, `ya16be`) - never silently truncated to 8-bit.
//! Palette images decode to `pal8` with the 256-entry palette in plane 1
//! (little-endian `0xAARRGGBB` words, the FFmpeg PAL8 layout).
//!
//! Encoder coverage: `gray8`, `gray16be/le`, `monoblack`, `rgb24`,
//! `rgb48be/le`, `rgba`, `rgba64be/le`, `ya8`, `ya16be/le`, `pal8`
//! (palette taken from plane 1). Rows use a per-row minimum-sum-of-
//! absolute-differences filter heuristic over all five filters, and IDAT
//! is zlib-compressed (flate2/miniz_oxide); compression level 0 stored
//! blocks are available via the `compression_level` codec option. The
//! `filter` codec option forces a single filter (`none`, `sub`, `up`,
//! `average`, `paeth`) or `adaptive`, which tries each fixed filter plus
//! the heuristic and keeps the smallest compressed result.
//!
//! Animated PNG is decoded by `ApngDecoder` (see apng.rs): the format
//! crate slices the file into per-frame packets with IHDR-to-first-fcTL
//! extradata, and the decoder composites each frame with the APNG dispose
//! and blend operations.
//!
//! Known gaps: iCCP/cICP color metadata other than gAMA is ignored;
//! interlaced APNG sub-frames are rejected; 16-bit alpha blending is not
//! implemented (FFmpeg rejects it too).

use std::collections::VecDeque;
use std::io::Read;

use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use oxmpeg_codec::decoder::{CodecParameters, Decoder, DecoderDescriptor};
use oxmpeg_codec::descriptor::{CodecCapabilities, CodecDescriptor, CodecProperties};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder, EncoderDescriptor};
use oxmpeg_codec::registry::{DecoderFactory, EncoderFactory};
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{ColorRange, ColorSpace, Frame, FrameFlags, FramePlane, PictureType};
use oxmpeg_core::frame_side_data::{FrameSideData, FrameSideDataType};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::{Buffer, SampleFormat};
use tracing::debug;

pub mod apng;
pub use apng::ApngDecoder;

const PNG_SIGNATURE: [u8; 8] = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];

const COLOR_GRAY: u8 = 0;
const COLOR_RGB: u8 = 2;
const COLOR_PALETTE: u8 = 3;
const COLOR_GRAY_ALPHA: u8 = 4;
const COLOR_RGBA: u8 = 6;

fn invalid(msg: &str) -> Error {
    Error::InvalidData.with_context(format!("png: {msg}"))
}

// ---------------------------------------------------------------------------
// CRC-32 (IEEE, as used by PNG chunks and zlib)
// ---------------------------------------------------------------------------

const fn build_crc_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xedb8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

static CRC_TABLE: [u32; 256] = build_crc_table();

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in data {
        crc = CRC_TABLE[((crc ^ u32::from(b)) & 0xff) as usize] ^ (crc >> 8);
    }
    crc ^ 0xffff_ffff
}

fn write_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    // CRC covers chunk type + data; both are now the tail of `out`.
    let start = out.len() - 4 - data.len();
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

// ---------------------------------------------------------------------------
// Decoding
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct Ihdr {
    width: u32,
    height: u32,
    bit_depth: u32,
    color_type: u8,
    interlace: u8,
}

#[derive(Debug)]
struct ParsedPng {
    ihdr: Ihdr,
    palette: Vec<u8>,
    trns: Vec<u8>,
    idat: Vec<u8>,
    gamma: Option<u32>,
    /// Raw `eXIf` payload: the Exif profile as TIFF bytes, without the
    /// JPEG APP1 marker or the `Exif\0\0` identifier (PNG spec).
    exif: Option<Vec<u8>>,
    /// `tEXt`/`zTXt` keyword/value pairs in chunk order.
    text: Vec<(String, String)>,
}

/// FFmpeg's cap on decompressed zTXt payloads (pngdec.c:PNG_ZBUF_MAX_DECOMPRESSED).
const MAX_TEXT_LEN: u64 = 16 * 1024 * 1024;

/// Latin-1 (ISO 8859-1) bytes to UTF-8, like FFmpeg's iso88591_to_utf8
/// used for tEXt/zTXt keywords and text.
fn latin1_to_utf8(bytes: &[u8]) -> String {
    bytes.iter().copied().map(char::from).collect()
}

/// Parse a tEXt/zTXt chunk into (keyword, text). Malformed chunks are
/// ignored, mirroring FFmpeg's "Broken tEXt/zTXt chunk" warnings.
fn decode_text_chunk(chunk: &[u8], compressed: bool) -> Option<(String, String)> {
    let nul = chunk.iter().position(|&b| b == 0)?;
    let keyword = latin1_to_utf8(&chunk[..nul]);
    if keyword.is_empty() {
        return None;
    }
    let rest = &chunk[nul + 1..];
    let text = if compressed {
        let (&method, data) = rest.split_first()?;
        if method != 0 {
            return None;
        }
        let mut out = Vec::new();
        ZlibDecoder::new(data)
            .take(MAX_TEXT_LEN)
            .read_to_end(&mut out)
            .ok()?;
        out
    } else {
        rest.to_vec()
    };
    Some((keyword, latin1_to_utf8(&text)))
}

fn channels_of(color_type: u8) -> Result<u32> {
    match color_type {
        COLOR_GRAY | COLOR_PALETTE => Ok(1),
        COLOR_RGB => Ok(3),
        COLOR_GRAY_ALPHA => Ok(2),
        COLOR_RGBA => Ok(4),
        other => Err(invalid(&format!("unknown color type {other}"))),
    }
}

fn parse_png(data: &[u8]) -> Result<ParsedPng> {
    if data.len() < 8 || data[..8] != PNG_SIGNATURE {
        return Err(invalid("missing PNG signature"));
    }
    let mut ihdr: Option<Ihdr> = None;
    let mut palette: Vec<u8> = Vec::new();
    let mut trns: Vec<u8> = Vec::new();
    let mut idat: Vec<u8> = Vec::new();
    let mut gamma: Option<u32> = None;
    let mut exif: Option<Vec<u8>> = None;
    let mut text: Vec<(String, String)> = Vec::new();
    let mut seen_idat = false;
    let mut pos = 8usize;
    // FFmpeg's png decoder stops at IEND and ignores any trailing bytes.
    while pos + 8 <= data.len() {
        let len =
            u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let kind = &data[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start
            .checked_add(len)
            .ok_or_else(|| invalid("chunk too long"))?;
        let crc_end = data_end
            .checked_add(4)
            .ok_or_else(|| invalid("chunk too long"))?;
        if crc_end > data.len() {
            return Err(invalid("truncated chunk"));
        }
        let chunk = &data[data_start..data_end];
        let stored_crc = u32::from_be_bytes([
            data[data_end],
            data[data_end + 1],
            data[data_end + 2],
            data[data_end + 3],
        ]);
        // Verify CRC over type+data for every chunk we consume; unknown
        // ancillary chunks are skipped without a CRC check, like FFmpeg.
        let known = matches!(
            kind,
            b"IHDR" | b"PLTE" | b"tRNS" | b"IDAT" | b"IEND" | b"gAMA" | b"eXIf"
        );
        if known && crc32(&data[pos + 4..data_end]) != stored_crc {
            return Err(invalid("chunk CRC mismatch"));
        }
        match kind {
            b"IHDR" => {
                if ihdr.is_some() {
                    return Err(invalid("duplicate IHDR"));
                }
                if len != 13 {
                    return Err(invalid("IHDR length is not 13"));
                }
                let g32 = |i: usize| {
                    u32::from_be_bytes([chunk[i], chunk[i + 1], chunk[i + 2], chunk[i + 3]])
                };
                let (width, height) = (g32(0), g32(4));
                if width == 0 || height == 0 {
                    return Err(invalid("zero width or height"));
                }
                if chunk[10] != 0 {
                    return Err(invalid("unknown compression method"));
                }
                if chunk[11] != 0 {
                    return Err(invalid("unknown filter method"));
                }
                if chunk[12] > 1 {
                    return Err(invalid("unknown interlace method"));
                }
                ihdr = Some(Ihdr {
                    width,
                    height,
                    bit_depth: u32::from(chunk[8]),
                    color_type: chunk[9],
                    interlace: chunk[12],
                });
            }
            b"PLTE" => {
                if ihdr.is_none() {
                    return Err(invalid("PLTE before IHDR"));
                }
                if !len.is_multiple_of(3) || len > 256 * 3 {
                    return Err(invalid("invalid PLTE length"));
                }
                palette = chunk.to_vec();
            }
            b"tRNS" => {
                if ihdr.is_none() {
                    return Err(invalid("tRNS before IHDR"));
                }
                if seen_idat {
                    return Err(invalid("tRNS after IDAT"));
                }
                trns = chunk.to_vec();
            }
            b"gAMA" => {
                if len == 4 {
                    gamma = Some(u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
            }
            b"eXIf" => {
                if ihdr.is_none() {
                    return Err(invalid("eXIf before IHDR"));
                }
                // The last eXIf wins, like FFmpeg's decode_exif_chunk.
                exif = Some(chunk.to_vec());
            }
            b"tEXt" => {
                if let Some((key, value)) = decode_text_chunk(chunk, false) {
                    text.push((key, value));
                }
            }
            b"zTXt" => {
                if let Some((key, value)) = decode_text_chunk(chunk, true) {
                    text.push((key, value));
                }
            }
            b"IDAT" => {
                if ihdr.is_none() {
                    return Err(invalid("IDAT before IHDR"));
                }
                seen_idat = true;
                idat.extend_from_slice(chunk);
            }
            b"IEND" => break,
            _ => {}
        }
        pos = crc_end;
    }
    let ihdr = ihdr.ok_or_else(|| invalid("missing IHDR"))?;
    if idat.is_empty() {
        return Err(invalid("missing IDAT"));
    }
    // Validate the color-type/bit-depth combination (PNG spec table).
    let bd = ihdr.bit_depth;
    let combo_ok = match ihdr.color_type {
        COLOR_GRAY => matches!(bd, 1 | 2 | 4 | 8 | 16),
        COLOR_RGB | COLOR_GRAY_ALPHA | COLOR_RGBA => matches!(bd, 8 | 16),
        COLOR_PALETTE => matches!(bd, 1 | 2 | 4 | 8),
        _ => false,
    };
    if !combo_ok {
        return Err(invalid(&format!(
            "bit depth {bd} invalid for color type {}",
            ihdr.color_type
        )));
    }
    if ihdr.color_type == COLOR_PALETTE && palette.is_empty() {
        return Err(invalid("palette image without PLTE"));
    }
    // tRNS validation, mirroring FFmpeg's decode_trns_chunk.
    if !trns.is_empty() {
        match ihdr.color_type {
            COLOR_PALETTE => {
                if trns.len() > 256 {
                    return Err(invalid("tRNS longer than palette"));
                }
            }
            COLOR_GRAY => {
                if trns.len() != 2 || bd == 1 {
                    return Err(invalid("invalid gray tRNS"));
                }
            }
            COLOR_RGB => {
                if trns.len() != 6 {
                    return Err(invalid("invalid RGB tRNS"));
                }
            }
            _ => return Err(invalid("tRNS with alpha color type")),
        }
    }
    Ok(ParsedPng {
        ihdr,
        palette,
        trns,
        idat,
        gamma,
        exif,
        text,
    })
}

/// Output pixel format for a parsed PNG, following FFmpeg's png decoder.
/// Errors mirror FFmpeg's "bit depth/color type with TRNS" rejection
/// (e.g. 1-bit gray with tRNS; already rejected above).
fn output_format(ihdr: &Ihdr, has_trns: bool) -> Result<PixelFormat> {
    let bd = ihdr.bit_depth;
    let fmt = match ihdr.color_type {
        COLOR_GRAY => {
            if bd == 1 {
                PixelFormat::MonoBlack
            } else if bd == 16 {
                if has_trns {
                    PixelFormat::Ya16be
                } else {
                    PixelFormat::Gray16be
                }
            } else if has_trns {
                PixelFormat::Ya8
            } else {
                PixelFormat::Gray8
            }
        }
        COLOR_RGB => match bd {
            8 => {
                if has_trns {
                    PixelFormat::Rgba
                } else {
                    PixelFormat::Rgb24
                }
            }
            _ => {
                if has_trns {
                    PixelFormat::Rgba64be
                } else {
                    PixelFormat::Rgb48be
                }
            }
        },
        COLOR_PALETTE => PixelFormat::Pal8,
        COLOR_GRAY_ALPHA => {
            if bd == 8 {
                PixelFormat::Ya8
            } else {
                PixelFormat::Ya16be
            }
        }
        COLOR_RGBA => {
            if bd == 8 {
                PixelFormat::Rgba
            } else {
                PixelFormat::Rgba64be
            }
        }
        _ => return Err(invalid("unsupported color type")),
    };
    Ok(fmt)
}

fn paeth(a: i32, b: i32, c: i32) -> u8 {
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

fn unfilter_row(filter: u8, raw: &[u8], prev: &[u8], bpp: usize, out: &mut [u8]) -> Result<()> {
    match filter {
        0 => out.copy_from_slice(raw),
        1 => {
            for i in 0..raw.len() {
                let left = if i >= bpp { out[i - bpp] } else { 0 };
                out[i] = raw[i].wrapping_add(left);
            }
        }
        2 => {
            for i in 0..raw.len() {
                out[i] = raw[i].wrapping_add(prev[i]);
            }
        }
        3 => {
            for i in 0..raw.len() {
                let left = if i >= bpp { out[i - bpp] } else { 0 };
                let avg = ((u32::from(left) + u32::from(prev[i])) / 2) as u8;
                out[i] = raw[i].wrapping_add(avg);
            }
        }
        4 => {
            for i in 0..raw.len() {
                let left = if i >= bpp { i32::from(out[i - bpp]) } else { 0 };
                let up = i32::from(prev[i]);
                let up_left = if i >= bpp {
                    i32::from(prev[i - bpp])
                } else {
                    0
                };
                out[i] = raw[i].wrapping_add(paeth(left, up, up_left));
            }
        }
        other => return Err(invalid(&format!("unknown row filter {other}"))),
    }
    Ok(())
}

/// Adam7 pass geometry: (x_start, y_start, x_step, y_step).
const ADAM7: [(u32, u32, u32, u32); 7] = [
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
];

fn pass_len(total: u32, start: u32, step: u32) -> u32 {
    if total <= start {
        0
    } else {
        (total - start).div_ceil(step)
    }
}

/// Decode a complete PNG file into a frame. See the crate docs for the
/// format mapping and coverage.
pub fn decode_png(data: &[u8]) -> Result<Frame> {
    let parsed = parse_png(data)?;
    let ihdr = parsed.ihdr;
    let channels = channels_of(ihdr.color_type)?;
    let bits_per_pixel = ihdr.bit_depth * channels;
    let has_trns = !parsed.trns.is_empty();
    let format = output_format(&ihdr, has_trns)?;
    let (w, h) = (ihdr.width as usize, ihdr.height as usize);

    // Transparent color samples at native bit depth (gray: 1, RGB: 3),
    // zero-extended from the big-endian tRNS values like FFmpeg.
    let zero_extend =
        |v: u32, bd: u32| -> u32 { if bd >= 32 { v } else { v & ((1u32 << bd) - 1) } };
    let trans: [u32; 3] = if has_trns && ihdr.color_type == COLOR_GRAY {
        let v = u32::from_be_bytes([0, 0, parsed.trns[0], parsed.trns[1]]);
        [zero_extend(v, ihdr.bit_depth), 0, 0]
    } else if has_trns && ihdr.color_type == COLOR_RGB {
        let mut t = [0u32; 3];
        for i in 0..3 {
            let v = u32::from_be_bytes([0, 0, parsed.trns[2 * i], parsed.trns[2 * i + 1]]);
            t[i] = zero_extend(v, ihdr.bit_depth);
        }
        t
    } else {
        [0; 3]
    };

    // Output row size and bytes per pixel in the output format.
    let out_row: usize = match format {
        PixelFormat::MonoBlack => w.div_ceil(8),
        PixelFormat::Gray8 | PixelFormat::Pal8 => w,
        PixelFormat::Ya8 => w * 2,
        PixelFormat::Gray16be => w * 2,
        PixelFormat::Ya16be => w * 4,
        PixelFormat::Rgb24 => w * 3,
        PixelFormat::Rgba => w * 4,
        PixelFormat::Rgb48be => w * 6,
        PixelFormat::Rgba64be => w * 8,
        other => {
            return Err(Error::Other(format!(
                "png: unhandled output format {other:?}"
            )));
        }
    };
    let out_len = out_row
        .checked_mul(h)
        .ok_or_else(|| invalid("image too large"))?;
    if out_len as u64 > (1u64 << 31) {
        return Err(invalid("image too large"));
    }

    // Expected inflated size, computed pass by pass. The take() cap keeps
    // a hostile IDAT from expanding without bound before the check.
    let passes: &[(u32, u32, u32, u32)] = if ihdr.interlace == 1 {
        &ADAM7
    } else {
        &[(0, 0, 1, 1)]
    };
    let mut expected: u64 = 0;
    for &(x0, y0, dx, dy) in passes {
        let pw = pass_len(ihdr.width, x0, dx) as usize;
        let ph = pass_len(ihdr.height, y0, dy) as usize;
        if pw == 0 || ph == 0 {
            continue;
        }
        let row_bytes = (pw * bits_per_pixel as usize).div_ceil(8);
        expected += ph as u64 * (1 + row_bytes as u64);
    }
    if expected > (1u64 << 31) {
        return Err(invalid("image too large"));
    }
    let mut raw: Vec<u8> = Vec::new();
    let read_result = ZlibDecoder::new(&parsed.idat[..])
        .take(expected + 1)
        .read_to_end(&mut raw);
    if let Err(e) = read_result {
        return Err(Error::InvalidData.with_context(format!("png: zlib inflate failed: {e}")));
    }
    if raw.len() as u64 != expected {
        return Err(invalid("inflated IDAT has wrong size"));
    }

    // Allocate the validated output only after both the inflated stream and
    // the expanded pixel buffer have been bounded. try_reserve_exact turns an
    // oversized request into InvalidData instead of an allocator abort.
    let mut pixels: Vec<u8> = Vec::new();
    pixels
        .try_reserve_exact(out_len)
        .map_err(|_| invalid("image too large"))?;
    pixels.resize(out_len, 0);

    let filter_bpp = (bits_per_pixel as usize).div_ceil(8);
    let mut offset = 0usize;
    let max_sample: u32 = if ihdr.bit_depth >= 32 {
        u32::MAX
    } else {
        (1u32 << ihdr.bit_depth) - 1
    };
    for &(x0, y0, dx, dy) in passes {
        let pw = pass_len(ihdr.width, x0, dx) as usize;
        let ph = pass_len(ihdr.height, y0, dy) as usize;
        if pw == 0 || ph == 0 {
            continue;
        }
        let row_bytes = (pw * bits_per_pixel as usize).div_ceil(8);
        let mut prev = vec![0u8; row_bytes];
        let mut cur = vec![0u8; row_bytes];
        for py in 0..ph {
            let filter = raw[offset];
            offset += 1;
            unfilter_row(
                filter,
                &raw[offset..offset + row_bytes],
                &prev,
                filter_bpp,
                &mut cur,
            )?;
            offset += row_bytes;
            let y = y0 as usize + py * dy as usize;
            for px in 0..pw {
                let x = x0 as usize + px * dx as usize;
                // Extract native-depth samples for this pixel.
                let mut samples = [0u32; 4];
                if ihdr.bit_depth == 16 {
                    let base = px * channels as usize * 2;
                    for c in 0..channels as usize {
                        samples[c] =
                            u32::from_be_bytes([cur[base + 2 * c], cur[base + 2 * c + 1], 0, 0])
                                >> 16;
                    }
                } else if ihdr.bit_depth == 8 {
                    let base = px * channels as usize;
                    for c in 0..channels as usize {
                        samples[c] = u32::from(cur[base + c]);
                    }
                } else {
                    // Sub-byte: only gray and palette reach here (1 channel).
                    let bit_pos = px * ihdr.bit_depth as usize;
                    let byte = cur[bit_pos >> 3];
                    let shift = 8 - ihdr.bit_depth as usize - (bit_pos & 7);
                    samples[0] = u32::from((byte >> shift) & max_sample as u8);
                }
                write_pixel(
                    &mut pixels,
                    out_row,
                    format,
                    x,
                    y,
                    ihdr.color_type,
                    ihdr.bit_depth,
                    &samples,
                    channels as usize,
                    has_trns,
                    &trans,
                    max_sample,
                );
            }
            std::mem::swap(&mut prev, &mut cur);
        }
    }

    let mut frame = Frame::new_video(ihdr.width, ihdr.height, format);
    {
        let video = frame.video_mut().ok_or(Error::Bug)?;
        video.color_space = ColorSpace::Rgb;
        video.color_range = ColorRange::Jpeg;
        video.picture_type = PictureType::I;
        video.planes.push(FramePlane {
            buffer: Buffer::from_slice(&pixels),
            offset: 0,
            linesize: out_row,
        });
        if format == PixelFormat::Pal8 {
            // Plane 1: 256 little-endian 0xAARRGGBB palette entries,
            // zero/RGB-black padded past the PLTE entries, alpha 0xFF
            // unless tRNS overrides it (FFmpeg's layout).
            let mut pal = vec![0u8; 256 * 4];
            for i in 0..256usize {
                let (r, g, b) = if i * 3 + 2 < parsed.palette.len() {
                    (
                        parsed.palette[i * 3],
                        parsed.palette[i * 3 + 1],
                        parsed.palette[i * 3 + 2],
                    )
                } else {
                    (0, 0, 0)
                };
                let a = if i < parsed.trns.len() {
                    parsed.trns[i]
                } else {
                    0xff
                };
                let word = (u32::from(a) << 24)
                    | (u32::from(r) << 16)
                    | (u32::from(g) << 8)
                    | u32::from(b);
                pal[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
            }
            video.planes.push(FramePlane {
                buffer: Buffer::from_slice(&pal),
                offset: 0,
                linesize: 256 * 4,
            });
        }
    }
    frame.flags |= FrameFlags::KEY;
    if let Some(g) = parsed.gamma {
        frame
            .metadata
            .set("gamma", format!("{}.{:05}", g / 100_000, g % 100_000));
    }
    if let Some(exif) = parsed.exif {
        // Raw TIFF/EXIF payload, preserved byte-for-byte so a PNG -> PNG
        // re-encode can re-emit the identical eXIf chunk.
        frame.add_side_data(FrameSideData {
            data_type: FrameSideDataType::Exif,
            data: exif,
        });
    }
    for (key, value) in parsed.text {
        frame.metadata.set(key, value);
    }
    debug!(
        width = ihdr.width,
        height = ihdr.height,
        ?format,
        "png: decoded image"
    );
    Ok(frame)
}

#[allow(clippy::too_many_arguments)]
fn write_pixel(
    pixels: &mut [u8],
    out_row: usize,
    format: PixelFormat,
    x: usize,
    y: usize,
    color_type: u8,
    bit_depth: u32,
    samples: &[u32; 4],
    channels: usize,
    has_trns: bool,
    trans: &[u32; 3],
    max_sample: u32,
) {
    let row_start = y * out_row;
    // Alpha at native depth: from the color type's own alpha channel, or
    // from a tRNS comparison against the raw (unscaled) color samples.
    let native_alpha: u32 = if color_type == COLOR_RGBA || color_type == COLOR_GRAY_ALPHA {
        samples[channels - 1]
    } else if has_trns && color_type == COLOR_GRAY {
        if samples[0] == trans[0] {
            0
        } else {
            max_sample
        }
    } else if has_trns && color_type == COLOR_RGB {
        if samples[0] == trans[0] && samples[1] == trans[1] && samples[2] == trans[2] {
            0
        } else {
            max_sample
        }
    } else {
        max_sample
    };
    let put16 = |dst: &mut [u8], v: u32| {
        dst[0] = (v >> 8) as u8;
        dst[1] = v as u8;
    };
    match format {
        PixelFormat::MonoBlack => {
            if samples[0] != 0 {
                // bit position x, MSB first (1 = white, monoblack)
                pixels[row_start + (x >> 3)] |= 0x80 >> (x & 7);
            }
        }
        PixelFormat::Gray8 => {
            let v = match bit_depth {
                2 => (samples[0] * 0x55) as u8,
                4 => (samples[0] * 0x11) as u8,
                _ => samples[0] as u8,
            };
            pixels[row_start + x] = v;
        }
        PixelFormat::Pal8 => {
            pixels[row_start + x] = samples[0] as u8;
        }
        PixelFormat::Ya8 => {
            // gray is samples[0]; 8-bit path only (sub-byte gray expands
            // to 8-bit here, with alpha from the raw comparison above)
            let g = match bit_depth {
                2 => (samples[0] * 0x55) as u8,
                4 => (samples[0] * 0x11) as u8,
                _ => samples[0] as u8,
            };
            let a = if color_type == COLOR_GRAY_ALPHA {
                samples[1] as u8
            } else if has_trns && color_type == COLOR_GRAY {
                // tRNS sets alpha to full depth regardless of the source
                // sample depth: 0 for the transparent sample, 0xff otherwise.
                // Writing max_sample here would emit 3 (2-bit) or 15 (4-bit).
                if samples[0] == trans[0] { 0 } else { 0xff }
            } else {
                native_alpha as u8
            };
            pixels[row_start + 2 * x] = g;
            pixels[row_start + 2 * x + 1] = a;
        }
        PixelFormat::Gray16be | PixelFormat::Ya16be => {
            if format == PixelFormat::Gray16be {
                put16(&mut pixels[row_start + 2 * x..], samples[0]);
            } else {
                put16(&mut pixels[row_start + 4 * x..], samples[0]);
                put16(&mut pixels[row_start + 4 * x + 2..], native_alpha);
            }
        }
        PixelFormat::Rgb24 => {
            let d = &mut pixels[row_start + 3 * x..];
            d[0] = samples[0] as u8;
            d[1] = samples[1] as u8;
            d[2] = samples[2] as u8;
        }
        PixelFormat::Rgba => {
            let d = &mut pixels[row_start + 4 * x..];
            d[0] = samples[0] as u8;
            d[1] = samples[1] as u8;
            d[2] = samples[2] as u8;
            d[3] = if color_type == COLOR_RGBA {
                samples[3] as u8
            } else {
                native_alpha as u8
            };
        }
        PixelFormat::Rgb48be => {
            let d = &mut pixels[row_start + 6 * x..];
            put16(&mut d[0..2], samples[0]);
            put16(&mut d[2..4], samples[1]);
            put16(&mut d[4..6], samples[2]);
        }
        PixelFormat::Rgba64be => {
            let d = &mut pixels[row_start + 8 * x..];
            put16(&mut d[0..2], samples[0]);
            put16(&mut d[2..4], samples[1]);
            put16(&mut d[4..6], samples[2]);
            let a = if color_type == COLOR_RGBA {
                samples[3]
            } else {
                native_alpha
            };
            put16(&mut d[6..8], a);
        }
        other => {
            debug_assert!(false, "png write_pixel: unhandled {other:?}");
        }
    }
}

// ---------------------------------------------------------------------------
// Encoding
// ---------------------------------------------------------------------------

/// Row-filter policy for [`encode_png`]. `Heuristic` picks per row by
/// minimum sum of absolute (signed) filtered bytes (the libpng rule);
/// `None`/`Sub`/`Up`/`Average`/`Paeth` force one filter for every row;
/// `Adaptive` encodes with each of those six policies and keeps the
/// smallest deflate result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterChoice {
    Heuristic,
    None,
    Sub,
    Up,
    Average,
    Paeth,
    Adaptive,
}

struct EncodeSpec {
    color_type: u8,
    bit_depth: u8,
    src_bpp: usize,
    swap16: bool,
}

// Order follows FFmpeg's png encoder pix_fmt list (pngenc.c), with the
// little-endian 16-bit variants appended: the CLI negotiates to the
// first supported format when a filter graph is involved, so rgb24
// must come before gray8.
const ENCODED_FORMATS: &[PixelFormat] = &[
    PixelFormat::Rgb24,
    PixelFormat::Rgba,
    PixelFormat::Rgb48be,
    PixelFormat::Rgba64be,
    PixelFormat::Pal8,
    PixelFormat::Gray8,
    PixelFormat::Ya8,
    PixelFormat::Gray16be,
    PixelFormat::Ya16be,
    PixelFormat::MonoBlack,
    PixelFormat::Gray16le,
    PixelFormat::Rgb48le,
    PixelFormat::Rgba64le,
    PixelFormat::Ya16le,
];

fn encode_spec(format: PixelFormat) -> Option<EncodeSpec> {
    let spec = match format {
        PixelFormat::Gray8 => EncodeSpec {
            color_type: COLOR_GRAY,
            bit_depth: 8,
            src_bpp: 1,
            swap16: false,
        },
        PixelFormat::Gray16be => EncodeSpec {
            color_type: COLOR_GRAY,
            bit_depth: 16,
            src_bpp: 2,
            swap16: false,
        },
        PixelFormat::Gray16le => EncodeSpec {
            color_type: COLOR_GRAY,
            bit_depth: 16,
            src_bpp: 2,
            swap16: true,
        },
        PixelFormat::MonoBlack => EncodeSpec {
            color_type: COLOR_GRAY,
            bit_depth: 1,
            src_bpp: 1,
            swap16: false,
        },
        PixelFormat::Rgb24 => EncodeSpec {
            color_type: COLOR_RGB,
            bit_depth: 8,
            src_bpp: 3,
            swap16: false,
        },
        PixelFormat::Rgb48be => EncodeSpec {
            color_type: COLOR_RGB,
            bit_depth: 16,
            src_bpp: 6,
            swap16: false,
        },
        PixelFormat::Rgb48le => EncodeSpec {
            color_type: COLOR_RGB,
            bit_depth: 16,
            src_bpp: 6,
            swap16: true,
        },
        PixelFormat::Rgba => EncodeSpec {
            color_type: COLOR_RGBA,
            bit_depth: 8,
            src_bpp: 4,
            swap16: false,
        },
        PixelFormat::Rgba64be => EncodeSpec {
            color_type: COLOR_RGBA,
            bit_depth: 16,
            src_bpp: 8,
            swap16: false,
        },
        PixelFormat::Rgba64le => EncodeSpec {
            color_type: COLOR_RGBA,
            bit_depth: 16,
            src_bpp: 8,
            swap16: true,
        },
        PixelFormat::Ya8 => EncodeSpec {
            color_type: COLOR_GRAY_ALPHA,
            bit_depth: 8,
            src_bpp: 2,
            swap16: false,
        },
        PixelFormat::Ya16be => EncodeSpec {
            color_type: COLOR_GRAY_ALPHA,
            bit_depth: 16,
            src_bpp: 4,
            swap16: false,
        },
        PixelFormat::Ya16le => EncodeSpec {
            color_type: COLOR_GRAY_ALPHA,
            bit_depth: 16,
            src_bpp: 4,
            swap16: true,
        },
        PixelFormat::Pal8 => EncodeSpec {
            color_type: COLOR_PALETTE,
            bit_depth: 8,
            src_bpp: 1,
            swap16: false,
        },
        _ => return None,
    };
    Some(spec)
}

fn filter_row(filter: u8, row: &[u8], prev: &[u8], bpp: usize) -> Vec<u8> {
    let mut out = vec![0u8; row.len()];
    for i in 0..row.len() {
        let left = if i >= bpp { row[i - bpp] } else { 0 };
        let up = prev[i];
        let up_left = if i >= bpp { prev[i - bpp] } else { 0 };
        let pred = match filter {
            0 => 0,
            1 => left,
            2 => up,
            3 => ((u32::from(left) + u32::from(up)) / 2) as u8,
            _ => paeth(i32::from(left), i32::from(up), i32::from(up_left)),
        };
        out[i] = row[i].wrapping_sub(pred);
    }
    out
}

/// Filter every row with `choice` and return the PNG filtered stream
/// (one filter-type byte followed by the filtered row, per row).
/// `Adaptive` behaves like `Heuristic` here; [`encode_png`] handles it by
/// trying each fixed policy and keeping the smallest compressed result.
fn filter_rows(rows: &[Vec<u8>], bpp: usize, choice: FilterChoice) -> Vec<u8> {
    let row_bytes = rows.first().map_or(0, Vec::len);
    let zero_row = vec![0u8; row_bytes];
    let mut filtered: Vec<u8> = Vec::with_capacity((row_bytes + 1) * rows.len());
    for (y, row) in rows.iter().enumerate() {
        let prev: &[u8] = if y == 0 { &zero_row } else { &rows[y - 1] };
        let chosen: u8 = match choice {
            FilterChoice::None => 0,
            FilterChoice::Sub => 1,
            FilterChoice::Up => 2,
            FilterChoice::Average => 3,
            FilterChoice::Paeth => 4,
            FilterChoice::Heuristic | FilterChoice::Adaptive => {
                let mut best: Option<(u64, u8)> = None;
                for f in 0..=4u8 {
                    let cand = filter_row(f, row, prev, bpp);
                    let score: u64 = cand
                        .iter()
                        .map(|&b| u64::from((b as i8).unsigned_abs()))
                        .sum();
                    if best.is_none_or(|(bs, _)| score < bs) {
                        best = Some((score, f));
                    }
                }
                best.map_or(0, |(_, f)| f)
            }
        };
        filtered.push(chosen);
        filtered.extend_from_slice(&filter_row(chosen, row, prev, bpp));
    }
    filtered
}

fn deflate(data: &[u8], level: u32) -> Result<Vec<u8>> {
    use std::io::Write;
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::new(level));
    encoder
        .write_all(data)
        .map_err(|e| Error::Other(format!("png: zlib deflate failed: {e}")))?;
    encoder
        .finish()
        .map_err(|e| Error::Other(format!("png: zlib deflate failed: {e}")))
}

/// Encode a video frame as a complete PNG file. `compression_level` is a
/// zlib level 0 (stored blocks) through 9; values above 9 clamp to 9.
pub fn encode_png(frame: &Frame, compression_level: u32, filter: FilterChoice) -> Result<Vec<u8>> {
    let video = frame.video().ok_or(Error::InvalidArgument)?;
    let (w, h, format) = (video.width, video.height, video.format);
    if w == 0 || h == 0 {
        return Err(Error::InvalidArgument.with_context("png: zero-sized frame"));
    }
    let spec = encode_spec(format).ok_or_else(|| {
        Error::InvalidArgument.with_context(format!("png: unsupported pixel format {format:?}"))
    })?;
    let plane = video.planes.first().ok_or(Error::InvalidArgument)?;
    let data = plane.buffer.data();
    let row_bytes = if format == PixelFormat::MonoBlack {
        (w as usize).div_ceil(8)
    } else {
        w as usize * spec.src_bpp
    };
    if plane.linesize < row_bytes {
        return Err(invalid("frame linesize smaller than row"));
    }
    let needed = plane
        .offset
        .checked_add(
            plane
                .linesize
                .checked_mul((h as usize).saturating_sub(1))
                .ok_or(Error::OutOfMemory)?,
        )
        .and_then(|v| v.checked_add(row_bytes))
        .ok_or(Error::OutOfMemory)?;
    let src = data
        .get(plane.offset..needed)
        .ok_or_else(|| invalid("frame plane too small"))?;

    // Gather rows in PNG byte order (swapping little-endian 16-bit input).
    let mut rows: Vec<Vec<u8>> = Vec::with_capacity(h as usize);
    for y in 0..h as usize {
        let raw = &src[y * plane.linesize..y * plane.linesize + row_bytes];
        if spec.swap16 {
            let mut swapped = Vec::with_capacity(row_bytes);
            for pair in raw.chunks_exact(2) {
                swapped.push(pair[1]);
                swapped.push(pair[0]);
            }
            rows.push(swapped);
        } else {
            rows.push(raw.to_vec());
        }
    }

    let filter_bpp = if format == PixelFormat::MonoBlack {
        1
    } else {
        spec.src_bpp
    };
    let level = compression_level.min(9);
    // Adaptive pays one deflate pass per candidate policy but keeps the
    // smallest result: per-row MSAD is a local proxy and measurably loses
    // to a fixed filter on smooth gradients, where deflate matches whole
    // rows against each other.
    let idat = if filter == FilterChoice::Adaptive {
        let mut best: Option<Vec<u8>> = None;
        for candidate in [
            FilterChoice::Heuristic,
            FilterChoice::None,
            FilterChoice::Sub,
            FilterChoice::Up,
            FilterChoice::Average,
            FilterChoice::Paeth,
        ] {
            let filtered = filter_rows(&rows, filter_bpp, candidate);
            let idat = deflate(&filtered, level)?;
            if best.as_ref().is_none_or(|b| idat.len() < b.len()) {
                best = Some(idat);
            }
        }
        best.ok_or(Error::InvalidArgument)?
    } else {
        let filtered = filter_rows(&rows, filter_bpp, filter);
        deflate(&filtered, level)?
    };

    let mut out: Vec<u8> = Vec::with_capacity(idat.len() + 8 + 25 + 12);
    out.extend_from_slice(&PNG_SIGNATURE);
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.push(spec.bit_depth);
    ihdr.push(spec.color_type);
    ihdr.push(0); // compression
    ihdr.push(0); // filter method
    ihdr.push(0); // interlace
    write_chunk(&mut out, b"IHDR", &ihdr);

    // eXIf carries the Exif profile as TIFF bytes and must follow IHDR
    // (before IDAT is recommended, and before PLTE here, like FFmpeg's
    // png encoder which writes it before the color chunks).
    if let Some(exif) = frame.get_side_data(FrameSideDataType::Exif) {
        write_chunk(&mut out, b"eXIf", &exif.data);
    }

    if format == PixelFormat::Pal8 {
        let pal_plane = video.planes.get(1).ok_or_else(|| {
            Error::InvalidArgument.with_context("png: pal8 frame without palette plane")
        })?;
        let pal_data = pal_plane.buffer.data();
        if pal_data.len() < 256 * 4 {
            return Err(invalid("palette plane too small"));
        }
        // PLTE entries up to the highest index actually used.
        let mut max_index = 0usize;
        for row in &rows {
            for &idx in row {
                max_index = max_index.max(idx as usize);
            }
        }
        let count = max_index + 1;
        let mut plte = Vec::with_capacity(count * 3);
        let mut alphas = Vec::with_capacity(count);
        for i in 0..count {
            let word = u32::from_le_bytes([
                pal_data[i * 4],
                pal_data[i * 4 + 1],
                pal_data[i * 4 + 2],
                pal_data[i * 4 + 3],
            ]);
            plte.push((word >> 16) as u8);
            plte.push((word >> 8) as u8);
            plte.push(word as u8);
            alphas.push((word >> 24) as u8);
        }
        write_chunk(&mut out, b"PLTE", &plte);
        if let Some(last) = alphas.iter().rposition(|&a| a != 0xff) {
            write_chunk(&mut out, b"tRNS", &alphas[..=last]);
        }
    }

    write_chunk(&mut out, b"IDAT", &idat);
    write_chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

// ---------------------------------------------------------------------------
// Decoder / encoder trait implementations and registration
// ---------------------------------------------------------------------------

struct PngDecoder {
    descriptor: CodecDescriptor,
    pending: VecDeque<Frame>,
    drained: bool,
}

impl PngDecoder {
    fn new() -> Self {
        Self {
            descriptor: CodecDescriptor {
                id: CodecId::Png,
                media_type: MediaType::Video,
                name: "png",
                long_name: "PNG image",
                properties: CodecProperties::INTRA_ONLY.union(CodecProperties::LOSSLESS),
                profiles: &[],
            },
            pending: VecDeque::new(),
            drained: false,
        }
    }
}

impl Decoder for PngDecoder {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<()> {
        match packet {
            Some(pkt) => {
                let mut frame = decode_png(pkt.data.data())?;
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

struct PngDecoderFactory;

impl DecoderFactory for PngDecoderFactory {
    fn descriptor(&self) -> &DecoderDescriptor {
        static DESC: DecoderDescriptor = DecoderDescriptor {
            codec_id: CodecId::Png,
            name: "png",
            long_name: "PNG image",
            media_type: MediaType::Video,
            capabilities: CodecCapabilities::empty(),
            properties: CodecProperties::INTRA_ONLY.union(CodecProperties::LOSSLESS),
            priority: 100,
        };
        &DESC
    }

    fn create(&self, _params: CodecParameters) -> Result<Box<dyn Decoder>> {
        Ok(Box::new(PngDecoder::new()))
    }
}

inventory::submit!(&PngDecoderFactory as &dyn DecoderFactory);

struct PngEncoder {
    compression_level: u32,
    filter: FilterChoice,
    pending: VecDeque<Packet>,
    drained: bool,
}

impl PngEncoder {
    fn new(builder: &EncoderBuilder) -> Result<Self> {
        // `compression_level` mirrors FFmpeg pngenc's AVOption of the same
        // name (also reachable through generic -compression_level aliases
        // the CLI forwards as codec options).
        let compression_level = builder
            .options
            .get_i64("compression_level")
            .map(|v| v.clamp(0, 9) as u32)
            .unwrap_or(6);
        let filter = match builder.options.get("filter").unwrap_or("") {
            "none" => FilterChoice::None,
            "sub" => FilterChoice::Sub,
            "up" => FilterChoice::Up,
            "average" | "avg" => FilterChoice::Average,
            "paeth" => FilterChoice::Paeth,
            "adaptive" => FilterChoice::Adaptive,
            _ => FilterChoice::Heuristic,
        };
        Ok(Self {
            compression_level,
            filter,
            pending: VecDeque::new(),
            drained: false,
        })
    }
}

impl Encoder for PngEncoder {
    fn send_frame(&mut self, frame: Option<&Frame>) -> Result<()> {
        match frame {
            Some(f) => {
                let bytes = encode_png(f, self.compression_level, self.filter)?;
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

struct PngEncoderFactory;

impl EncoderFactory for PngEncoderFactory {
    fn descriptor(&self) -> &EncoderDescriptor {
        static DESC: EncoderDescriptor = EncoderDescriptor {
            codec_id: CodecId::Png,
            name: "png",
            long_name: "PNG image",
            media_type: MediaType::Video,
            capabilities: CodecCapabilities::empty(),
            properties: CodecProperties::INTRA_ONLY.union(CodecProperties::LOSSLESS),
            supported_sample_formats: &[SampleFormat::None],
            supported_pixel_formats: ENCODED_FORMATS,
            priority: 100,
        };
        &DESC
    }

    fn create(&self, builder: EncoderBuilder) -> Result<Box<dyn Encoder>> {
        Ok(Box::new(PngEncoder::new(&builder)?))
    }
}

inventory::submit!(&PngEncoderFactory as &dyn EncoderFactory);

#[cfg(test)]
mod tests;
