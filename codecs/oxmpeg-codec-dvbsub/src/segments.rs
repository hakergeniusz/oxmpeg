//! DVB subtitle (ETSI EN 300 743) segment parsing, CLUT conversion and
//! pixel-string decoding.
//!
//! Translated from FFmpeg `libavcodec/dvbsubdec.c` (LGPL-2.1-or-later) and
//! the CCIR macros in `libavutil/colorspace.h`. No FFI, no bindgen. FFmpeg
//! comments are kept where they explain a non-obvious branch.

use oxmpeg_core::error::{Error, Result};

/// Page composition segment (`page_composition_segment`).
pub const SEG_PAGE: u8 = 0x10;
/// Region composition segment (`region_composition_segment`).
pub const SEG_REGION: u8 = 0x11;
/// CLUT definition segment (`CLUT_definition_segment`).
pub const SEG_CLUT: u8 = 0x12;
/// Object data segment (`object_data_segment`).
pub const SEG_OBJECT: u8 = 0x13;
/// Display definition segment (`display_definition_segment`).
pub const SEG_DISPLAY_DEFINITION: u8 = 0x14;
/// End of display set segment.
pub const SEG_END_DISPLAY: u8 = 0x80;

/// FFmpeg's region pixel-buffer cap (`320 * 1024 * 8 / 2`).
pub const MAX_REGION_PIXELS: u32 = 320 * 1024 * 8 / 2;

/// Safety bound on one region/display axis. FFmpeg checks dimensions with
/// `av_image_check_size2`, which accepts far larger values; legitimate DVB
/// subtitles never exceed HD, so this cap rejects degenerate headers before
/// they can allocate.
pub const MAX_DIMENSION: u32 = 8192;

fn be16(data: &[u8], at: usize) -> u16 {
    u16::from_be_bytes([data[at], data[at + 1]])
}

// ---------------------------------------------------------------------------
// Colour
// ---------------------------------------------------------------------------

/// Pack an RGBA byte quadruple the way FFmpeg's `RGBA()` macro does
/// (`0xAARRGGBB`).
pub const fn rgba(r: u8, g: u8, b: u8, a: u8) -> u32 {
    ((a as u32) << 24) | ((r as u32) << 16) | ((g as u32) << 8) | (b as u32)
}

/// CCIR 601 YCbCr -> RGB, matching `YUV_TO_RGB1_CCIR` / `YUV_TO_RGB2_CCIR`
/// from `libavutil/colorspace.h` (`SCALEBITS = 10`). `transparency` is the
/// CLUT `T` value; the stored alpha is `255 - T`.
pub fn ycbcr_to_rgba(y: u8, cr: u8, cb: u8, transparency: u8) -> [u8; 4] {
    // FIX(x) = (int)(x * (1 << 10) + 0.5), evaluated at compile time.
    const ONE_HALF: i32 = 1 << 9;
    const R_CR: i32 = 1634; // FIX(1.40200 * 255.0 / 224.0)
    const G_CB: i32 = 401; // FIX(0.34414 * 255.0 / 224.0)
    const G_CR: i32 = 832; // FIX(0.71414 * 255.0 / 224.0)
    const B_CB: i32 = 2066; // FIX(1.77200 * 255.0 / 224.0)
    const Y_SCALE: i32 = 1192; // FIX(255.0 / 219.0)

    let cb = i32::from(cb) - 128;
    let cr = i32::from(cr) - 128;
    let r_add = R_CR * cr + ONE_HALF;
    let g_add = -G_CB * cb - G_CR * cr + ONE_HALF;
    let b_add = B_CB * cb + ONE_HALF;
    // y is kept at full precision, like the C macro's `int y`.
    let y = (i32::from(y) - 16) * Y_SCALE;
    // cm[] is ff_crop_tab + MAX_NEG_CROP, i.e. a clip to [0, 255].
    let clip = |v: i32| (v >> 10).clamp(0, 255) as u8;
    [
        clip(y + r_add),
        clip(y + g_add),
        clip(y + b_add),
        255 - transparency,
    ]
}

// ---------------------------------------------------------------------------
// CLUT definitions
// ---------------------------------------------------------------------------

/// A CLUT definition, translated from FFmpeg's `DVBSubCLUT`.
#[derive(Debug, Clone)]
pub struct Clut {
    pub id: u8,
    /// Most recently parsed version, `None` until the first segment.
    pub version: Option<u8>,
    pub clut4: [u32; 4],
    pub clut16: [u32; 16],
    pub clut256: [u32; 256],
}

impl Clut {
    /// The table used for a region of the given pixel depth.
    pub fn palette(&self, depth: u8) -> &[u32] {
        match depth {
            2 => &self.clut4,
            8 => &self.clut256,
            _ => &self.clut16,
        }
    }
}

/// FFmpeg's `default_clut` (init_default_clut in dvbsubdec.c).
pub fn default_clut(id: u8) -> Clut {
    let mut clut = Clut {
        id,
        version: None,
        clut4: [0; 4],
        clut16: [0; 16],
        clut256: [0; 256],
    };

    clut.clut4[0] = rgba(0, 0, 0, 0);
    clut.clut4[1] = rgba(255, 255, 255, 255);
    clut.clut4[2] = rgba(0, 0, 0, 255);
    clut.clut4[3] = rgba(127, 127, 127, 255);

    clut.clut16[0] = rgba(0, 0, 0, 0);
    for i in 1..16u32 {
        let scale = if i < 8 { 255 } else { 127 };
        let r = if i & 1 != 0 { scale } else { 0 };
        let g = if i & 2 != 0 { scale } else { 0 };
        let b = if i & 4 != 0 { scale } else { 0 };
        clut.clut16[i as usize] = rgba(r as u8, g as u8, b as u8, 255);
    }

    clut.clut256[0] = rgba(0, 0, 0, 0);
    for i in 1..256u32 {
        let (r, g, b, a);
        if i < 8 {
            r = if i & 1 != 0 { 255 } else { 0 };
            g = if i & 2 != 0 { 255 } else { 0 };
            b = if i & 4 != 0 { 255 } else { 0 };
            a = 63;
        } else {
            match i & 0x88 {
                0x00 => {
                    r = (if i & 1 != 0 { 85 } else { 0 }) + (if i & 0x10 != 0 { 170 } else { 0 });
                    g = (if i & 2 != 0 { 85 } else { 0 }) + (if i & 0x20 != 0 { 170 } else { 0 });
                    b = (if i & 4 != 0 { 85 } else { 0 }) + (if i & 0x40 != 0 { 170 } else { 0 });
                    a = 255;
                }
                0x08 => {
                    r = (if i & 1 != 0 { 85 } else { 0 }) + (if i & 0x10 != 0 { 170 } else { 0 });
                    g = (if i & 2 != 0 { 85 } else { 0 }) + (if i & 0x20 != 0 { 170 } else { 0 });
                    b = (if i & 4 != 0 { 85 } else { 0 }) + (if i & 0x40 != 0 { 170 } else { 0 });
                    a = 127;
                }
                0x80 => {
                    r = 127
                        + (if i & 1 != 0 { 43 } else { 0 })
                        + (if i & 0x10 != 0 { 85 } else { 0 });
                    g = 127
                        + (if i & 2 != 0 { 43 } else { 0 })
                        + (if i & 0x20 != 0 { 85 } else { 0 });
                    b = 127
                        + (if i & 4 != 0 { 43 } else { 0 })
                        + (if i & 0x40 != 0 { 85 } else { 0 });
                    a = 255;
                }
                _ => {
                    r = (if i & 1 != 0 { 43 } else { 0 }) + (if i & 0x10 != 0 { 85 } else { 0 });
                    g = (if i & 2 != 0 { 43 } else { 0 }) + (if i & 0x20 != 0 { 85 } else { 0 });
                    b = (if i & 4 != 0 { 43 } else { 0 }) + (if i & 0x40 != 0 { 85 } else { 0 });
                    a = 255;
                }
            }
        }
        clut.clut256[i as usize] = rgba(r as u8, g as u8, b as u8, a as u8);
    }

    clut
}

/// One parsed CLUT entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClutEntry {
    pub entry_id: u8,
    /// Depth bits (`0x80` 2-bit, `0x40` 4-bit, `0x20` 8-bit).
    pub depth: u8,
    /// `0xAARRGGBB`, already converted to RGB.
    pub rgba: u32,
}

/// Parse a CLUT definition segment body.
pub fn parse_clut_segment(body: &[u8]) -> Result<(u8, u8, Vec<ClutEntry>)> {
    if body.len() < 2 {
        return Err(Error::InvalidData);
    }
    let clut_id = body[0];
    let version = body[1] >> 4;
    let mut entries = Vec::new();
    let mut buf = &body[2..];

    // FFmpeg's loop condition is `buf + 4 < buf_end`, so a final entry with
    // exactly four bytes left is dropped.
    while buf.len() > 4 {
        let entry_id = buf[0];
        let depth = buf[1] & 0xe0;
        let full_range = buf[1] & 1 != 0;
        let (y, cr, cb, mut alpha);
        if full_range {
            y = buf.get(2).copied().unwrap_or(0);
            cr = buf.get(3).copied().unwrap_or(0);
            cb = buf.get(4).copied().unwrap_or(0);
            alpha = buf.get(5).copied().unwrap_or(0);
            buf = &buf[buf.len().min(6)..];
        } else {
            let b0 = buf[2];
            let b1 = buf[3];
            y = b0 & 0xfc;
            cr = (((b0 & 3) << 2) | ((b1 >> 6) & 3)) << 4;
            cb = (b1 << 2) & 0xf0;
            alpha = (b1 << 6) & 0xc0;
            buf = &buf[4..];
        }

        if y == 0 {
            alpha = 0xff;
        }
        if ((depth >> 5) & 7).count_ones() > 1 {
            tracing::debug!("More than one bit level marked: {depth:x}");
        }
        let [r, g, b, a] = ycbcr_to_rgba(y, cr, cb, alpha);
        entries.push(ClutEntry {
            entry_id,
            depth,
            rgba: rgba(r, g, b, a),
        });
    }

    Ok((clut_id, version, entries))
}

// ---------------------------------------------------------------------------
// Page composition
// ---------------------------------------------------------------------------

/// One region placement from a page composition segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegionPlacement {
    pub region_id: u8,
    pub x: u16,
    pub y: u16,
}

/// Parsed page composition segment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageComposition {
    pub timeout: u8,
    pub version: u8,
    /// `page_state`: 0 normal, 1 acquisition point, 2 mode change.
    pub state: u8,
    pub regions: Vec<RegionPlacement>,
}

/// Parse a page composition segment body.
pub fn parse_page_segment(body: &[u8]) -> Result<PageComposition> {
    if body.len() < 2 {
        return Err(Error::InvalidData);
    }
    let timeout = body[0];
    let version = (body[1] >> 4) & 15;
    let state = (body[1] >> 2) & 3;

    let mut regions: Vec<RegionPlacement> = Vec::new();
    let mut pos = 2usize;
    // FFmpeg: `while (buf + 5 < buf_end)`, then reads six bytes.
    while pos + 5 < body.len() {
        let region_id = body[pos];
        pos += 2;
        let x = be16(body, pos);
        pos += 2;
        let y = be16(body, pos);
        pos += 2;
        if regions.iter().any(|r| r.region_id == region_id) {
            tracing::error!("duplicate region");
            break;
        }
        regions.push(RegionPlacement { region_id, x, y });
    }
    Ok(PageComposition {
        timeout,
        version,
        state,
        regions,
    })
}

// ---------------------------------------------------------------------------
// Region composition
// ---------------------------------------------------------------------------

/// One object reference inside a region composition segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegionObjectRef {
    pub object_id: u16,
    pub object_type: u8,
    pub x: u16,
    pub y: u16,
    /// Only present (and meaningful) for object types 1 and 2.
    pub fgcolor: u8,
    pub bgcolor: u8,
}

/// Parsed region composition segment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegionComposition {
    pub id: u8,
    pub version: u8,
    /// `region_fill_flag`.
    pub fill: bool,
    pub width: u16,
    pub height: u16,
    /// 2, 4 or 8.
    pub depth: u8,
    pub clut_id: u8,
    pub bgcolor: u8,
    pub objects: Vec<RegionObjectRef>,
}

fn check_region_size(width: u16, height: u16) -> Result<()> {
    if width == 0 || height == 0 {
        return Err(Error::InvalidData);
    }
    if u32::from(width) > MAX_DIMENSION || u32::from(height) > MAX_DIMENSION {
        return Err(Error::InvalidData);
    }
    if u32::from(width) * u32::from(height) > MAX_REGION_PIXELS {
        tracing::error!("Pixel buffer memory constraint violated");
        return Err(Error::InvalidData);
    }
    Ok(())
}

/// Parse a region composition segment body.
pub fn parse_region_segment(body: &[u8]) -> Result<RegionComposition> {
    if body.len() < 10 {
        return Err(Error::InvalidData);
    }
    let id = body[0];
    let version = (body[1] >> 4) & 15;
    let fill = (body[1] >> 3) & 1 != 0;
    let width = be16(body, 2);
    let height = be16(body, 4);
    check_region_size(width, height)?;

    // dvbsubdec.c consumes, in order: region_id, version/fill, width,
    // height, region_depth, CLUT_id, the 8-bit fill colour, then the packed
    // 4-bit/2-bit fill colours. Object entries follow at offset 10.
    let mut depth = 1u8 << ((body[6] >> 2) & 7);
    if !(2..=8).contains(&depth) {
        tracing::error!("region depth {depth} is invalid");
        depth = 4;
    }
    let clut_id = body[7];
    let bgcolor = if depth == 8 {
        body[8]
    } else if depth == 4 {
        (body[9] >> 4) & 15
    } else {
        (body[9] >> 2) & 3
    };

    let mut objects = Vec::new();
    let mut pos = 10usize;
    // FFmpeg: `while (buf + 5 < buf_end)`; object id (2) + type/x/y (4).
    while pos + 5 < body.len() {
        let object_id = be16(body, pos);
        pos += 2;
        let object_type = body[pos] >> 6;
        let x = be16(body, pos) & 0xfff;
        pos += 2;
        let y = be16(body, pos) & 0xfff;
        pos += 2;
        if u32::from(x) >= u32::from(width) || u32::from(y) >= u32::from(height) {
            tracing::error!("Object outside region");
            return Err(Error::InvalidData);
        }
        let mut fgcolor = 0;
        let mut bgcolor = 0;
        if (object_type == 1 || object_type == 2) && pos + 1 < body.len() {
            fgcolor = body[pos];
            bgcolor = body[pos + 1];
            pos += 2;
        }
        objects.push(RegionObjectRef {
            object_id,
            object_type,
            x,
            y,
            fgcolor,
            bgcolor,
        });
    }

    Ok(RegionComposition {
        id,
        version,
        fill,
        width,
        height,
        depth,
        clut_id,
        bgcolor,
        objects,
    })
}

// ---------------------------------------------------------------------------
// Display definition
// ---------------------------------------------------------------------------

/// Parsed display definition segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DisplayDefinition {
    pub version: u8,
    /// Display-window origin; zero without the `display_window_flag`.
    pub x: u16,
    pub y: u16,
    /// Window size after the optional window override (signed, exactly like
    /// FFmpeg's `int` fields).
    pub width: i32,
    pub height: i32,
    /// Full display raster before the window override.
    pub display_width: u32,
    pub display_height: u32,
}

/// Parse a display definition segment body.
pub fn parse_display_definition_segment(body: &[u8]) -> Result<DisplayDefinition> {
    if body.len() < 5 {
        return Err(Error::InvalidData);
    }
    let info_byte = body[0];
    let version = info_byte >> 4;
    // be16 values are (field + 1); keep them in u32 so 0xffff does not wrap.
    let display_width = u32::from(be16(body, 1)) + 1;
    let display_height = u32::from(be16(body, 3)) + 1;
    let mut x = 0u16;
    let mut y = 0u16;
    let mut width = i32::try_from(display_width).unwrap_or(i32::MAX);
    let mut height = i32::try_from(display_height).unwrap_or(i32::MAX);

    if info_byte & (1 << 3) != 0 {
        // display_window_flag
        if body.len() < 13 {
            return Err(Error::InvalidData);
        }
        x = be16(body, 5);
        width = i32::from(be16(body, 7)) - i32::from(x) + 1;
        y = be16(body, 9);
        height = i32::from(be16(body, 11)) - i32::from(y) + 1;
    }

    Ok(DisplayDefinition {
        version,
        x,
        y,
        width,
        height,
        display_width,
        display_height,
    })
}

// ---------------------------------------------------------------------------
// Object data
// ---------------------------------------------------------------------------

/// Parsed object data segment header.
#[derive(Debug, Clone, Copy)]
pub struct ObjectData<'a> {
    pub object_id: u16,
    pub coding_method: u8,
    pub non_modifying_color: bool,
    pub top_field: &'a [u8],
    /// Bottom field data; when the segment carries no bottom field this is
    /// the top field again (FFmpeg parses the top data a second time at
    /// `y_pos + 1`).
    pub bottom_field: &'a [u8],
}

/// Parse an object data segment body.
pub fn parse_object_segment(body: &[u8]) -> Result<ObjectData<'_>> {
    if body.len() < 3 {
        return Err(Error::InvalidData);
    }
    let object_id = be16(body, 0);
    let coding_method = (body[2] >> 2) & 3;
    let non_modifying_color = (body[2] >> 1) & 1 != 0;

    match coding_method {
        0 => {
            if body.len() < 7 {
                return Err(Error::InvalidData);
            }
            let top_len = usize::from(be16(body, 3));
            let bottom_len = usize::from(be16(body, 5));
            let data = &body[7..];
            if top_len + bottom_len > data.len() {
                tracing::error!("Field data size {top_len}+{bottom_len} too large");
                return Err(Error::InvalidData);
            }
            let top_field = &data[..top_len];
            let bottom_field = if bottom_len > 0 {
                &data[top_len..top_len + bottom_len]
            } else {
                top_field
            };
            Ok(ObjectData {
                object_id,
                coding_method,
                non_modifying_color,
                top_field,
                bottom_field,
            })
        }
        1 => {
            tracing::warn!("DVB object coded as a string of characters is not supported");
            Err(Error::PatchwelcomeNotImplemented)
        }
        2 => {
            tracing::warn!("DVB progressive coding of pixels is not supported");
            Err(Error::PatchwelcomeNotImplemented)
        }
        _ => {
            tracing::error!("Unknown object coding {coding_method}");
            Err(Error::InvalidData)
        }
    }
}

// ---------------------------------------------------------------------------
// Pixel strings
// ---------------------------------------------------------------------------

/// MSB-first bit reader with FFmpeg's zero padding past the end.
struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn bits_count(&self) -> usize {
        self.pos
    }

    fn get(&mut self, n: u32) -> u32 {
        let mut value = 0u32;
        for _ in 0..n {
            let byte = self.data.get(self.pos >> 3).copied().unwrap_or(0);
            let bit = (byte >> (7 - (self.pos & 7))) & 1;
            value = (value << 1) | u32::from(bit);
            self.pos += 1;
        }
        value
    }
}

/// Byte reader with FFmpeg's `bytestream2` semantics: reads past the end
/// return zero and leave the position clamped to the end.
struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn bytes_left(&self) -> usize {
        self.data.len() - self.pos
    }

    fn tell(&self) -> usize {
        self.pos
    }

    fn get_byte(&mut self) -> u8 {
        if self.pos < self.data.len() {
            let byte = self.data[self.pos];
            self.pos += 1;
            byte
        } else {
            self.pos = self.data.len();
            0
        }
    }

    fn get_byteu(&mut self) -> u8 {
        let byte = self.data[self.pos];
        self.pos += 1;
        byte
    }

    fn peek_byte(&self) -> u8 {
        self.data.get(self.pos).copied().unwrap_or(0)
    }
}

fn advance_src(src: &mut &[u8], bytes: usize) {
    *src = &src[bytes.min(src.len())..];
}

fn read_2bit_string(
    row: &mut [u8],
    src: &mut &[u8],
    non_mod: bool,
    map_table: Option<&[u8]>,
    x_pos: usize,
) -> usize {
    let dbuf_len = row.len();
    let mut pixels_read = x_pos;
    let mut gb = BitReader::new(src);

    while gb.bits_count() < src.len() * 8 && pixels_read < dbuf_len {
        let mut bits = gb.get(2) as usize;

        if bits != 0 {
            if !(non_mod && bits == 1) {
                row[pixels_read] = map_table.map_or(bits as u8, |m| m[bits]);
            }
            pixels_read += 1;
        } else if gb.get(1) == 1 {
            let mut run_length = gb.get(3) as usize + 3;
            bits = gb.get(2) as usize;

            if non_mod && bits == 1 {
                pixels_read += run_length;
            } else {
                let value = map_table.map_or(bits as u8, |m| m[bits]);
                while run_length > 0 && pixels_read < dbuf_len {
                    row[pixels_read] = value;
                    pixels_read += 1;
                    run_length -= 1;
                }
            }
        } else if gb.get(1) == 0 {
            bits = gb.get(2) as usize;
            match bits {
                2 | 3 => {
                    let mut run_length = if bits == 2 {
                        gb.get(4) as usize + 12
                    } else {
                        gb.get(8) as usize + 29
                    };
                    bits = gb.get(2) as usize;

                    if non_mod && bits == 1 {
                        pixels_read += run_length;
                    } else {
                        let value = map_table.map_or(bits as u8, |m| m[bits]);
                        while run_length > 0 && pixels_read < dbuf_len {
                            row[pixels_read] = value;
                            pixels_read += 1;
                            run_length -= 1;
                        }
                    }
                }
                1 => {
                    let value = map_table.map_or(0, |m| m[0]);
                    let mut run_length = 2;
                    while run_length > 0 && pixels_read < dbuf_len {
                        row[pixels_read] = value;
                        pixels_read += 1;
                        run_length -= 1;
                    }
                }
                _ => {
                    advance_src(src, (gb.bits_count() + 7) >> 3);
                    return pixels_read;
                }
            }
        } else {
            row[pixels_read] = map_table.map_or(0, |m| m[0]);
            pixels_read += 1;
        }
    }

    if gb.get(6) != 0 {
        tracing::error!("line overflow");
    }
    advance_src(src, (gb.bits_count() + 7) >> 3);
    pixels_read
}

fn read_4bit_string(
    row: &mut [u8],
    src: &mut &[u8],
    non_mod: bool,
    map_table: Option<&[u8]>,
    x_pos: usize,
) -> usize {
    let dbuf_len = row.len();
    let mut pixels_read = x_pos;
    let mut gb = BitReader::new(src);

    while gb.bits_count() < src.len() * 8 && pixels_read < dbuf_len {
        let mut bits = gb.get(4) as usize;

        if bits != 0 {
            if !(non_mod && bits == 1) {
                row[pixels_read] = map_table.map_or(bits as u8, |m| m[bits]);
            }
            pixels_read += 1;
        } else if gb.get(1) == 0 {
            let mut run_length = gb.get(3) as usize;
            if run_length == 0 {
                advance_src(src, (gb.bits_count() + 7) >> 3);
                return pixels_read;
            }
            run_length += 2;
            let value = map_table.map_or(0, |m| m[0]);
            while run_length > 0 && pixels_read < dbuf_len {
                row[pixels_read] = value;
                pixels_read += 1;
                run_length -= 1;
            }
        } else if gb.get(1) == 0 {
            let mut run_length = gb.get(2) as usize + 4;
            bits = gb.get(4) as usize;

            if non_mod && bits == 1 {
                pixels_read += run_length;
            } else {
                let value = map_table.map_or(bits as u8, |m| m[bits]);
                while run_length > 0 && pixels_read < dbuf_len {
                    row[pixels_read] = value;
                    pixels_read += 1;
                    run_length -= 1;
                }
            }
        } else {
            bits = gb.get(2) as usize;
            match bits {
                2 | 3 => {
                    let mut run_length = if bits == 2 {
                        gb.get(4) as usize + 9
                    } else {
                        gb.get(8) as usize + 25
                    };
                    bits = gb.get(4) as usize;

                    if non_mod && bits == 1 {
                        pixels_read += run_length;
                    } else {
                        let value = map_table.map_or(bits as u8, |m| m[bits]);
                        while run_length > 0 && pixels_read < dbuf_len {
                            row[pixels_read] = value;
                            pixels_read += 1;
                            run_length -= 1;
                        }
                    }
                }
                1 => {
                    let value = map_table.map_or(0, |m| m[0]);
                    let mut run_length = 2;
                    while run_length > 0 && pixels_read < dbuf_len {
                        row[pixels_read] = value;
                        pixels_read += 1;
                        run_length -= 1;
                    }
                }
                _ => {
                    row[pixels_read] = map_table.map_or(0, |m| m[0]);
                    pixels_read += 1;
                }
            }
        }
    }

    if gb.get(8) != 0 {
        tracing::error!("line overflow");
    }
    advance_src(src, (gb.bits_count() + 7) >> 3);
    pixels_read
}

fn read_8bit_string(row: &mut [u8], src: &mut &[u8], non_mod: bool, x_pos: usize) -> usize {
    let dbuf_len = row.len();
    let mut pixels_read = x_pos;
    let mut gb = ByteReader::new(src);

    while gb.bytes_left() > 0 && pixels_read < dbuf_len {
        let mut bits = gb.get_byteu() as usize;

        if bits != 0 {
            if !(non_mod && bits == 1) {
                row[pixels_read] = bits as u8;
            }
            pixels_read += 1;
        } else {
            bits = gb.get_byte() as usize;
            let mut run_length = bits & 0x7f;
            if bits & 0x80 == 0 {
                if run_length == 0 {
                    *src = &src[gb.tell()..];
                    return pixels_read;
                }
                bits = 0;
            } else {
                bits = gb.get_byte() as usize;
            }

            if non_mod && bits == 1 {
                pixels_read += run_length;
            } else {
                let value = bits as u8;
                while run_length > 0 && pixels_read < dbuf_len {
                    row[pixels_read] = value;
                    pixels_read += 1;
                    run_length -= 1;
                }
            }
        }
    }

    if gb.get_byte() != 0 {
        tracing::error!("line overflow");
    }
    // Workaround our own buggy encoder which only put one zero at the end.
    if gb.peek_byte() == 0 {
        gb.get_byte();
    }
    *src = &src[gb.tell()..];
    pixels_read
}

/// One pixel-data sub-block stream targeted at a region buffer.
pub struct PixelDataBlock<'a> {
    pub pbuf: &'a mut [u8],
    pub width: usize,
    pub height: usize,
    pub depth: u8,
    pub non_mod: bool,
}

impl PixelDataBlock<'_> {
    /// Decode `data` into the region starting at (`x_start`, `y_start`).
    pub fn parse(&mut self, data: &[u8], x_start: usize, y_start: usize) {
        let width = self.width;
        let height = self.height;
        let depth = self.depth;
        let non_mod = self.non_mod;

        let mut buf = data;
        let mut x_pos = x_start;
        let mut y_pos = y_start;
        let mut map2to4 = [0x0u8, 0x7, 0x8, 0xf];
        let mut map2to8 = [0x00u8, 0x77, 0x88, 0xff];
        let mut map4to8 = [
            0x00u8, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
            0xee, 0xff,
        ];

        while !buf.is_empty() {
            if (buf[0] != 0xf0 && x_pos >= width) || y_pos >= height {
                tracing::error!(
                    "Invalid object location! {x_pos}-{width} {y_pos}-{height} {:02x}",
                    buf[0]
                );
                return;
            }

            let block = buf[0];
            buf = &buf[1..];
            match block {
                0x10 => {
                    let map: Option<&[u8]> = match depth {
                        8 => Some(&map2to8),
                        4 => Some(&map2to4),
                        _ => None,
                    };
                    let row = &mut self.pbuf[y_pos * width..(y_pos + 1) * width];
                    x_pos = read_2bit_string(row, &mut buf, non_mod, map, x_pos);
                }
                0x11 => {
                    if depth < 4 {
                        tracing::error!("4-bit pixel string in {depth}-bit region!");
                        return;
                    }
                    let map: Option<&[u8]> = if depth == 8 { Some(&map4to8) } else { None };
                    let row = &mut self.pbuf[y_pos * width..(y_pos + 1) * width];
                    x_pos = read_4bit_string(row, &mut buf, non_mod, map, x_pos);
                }
                0x12 => {
                    if depth < 8 {
                        tracing::error!("8-bit pixel string in {depth}-bit region!");
                        return;
                    }
                    let row = &mut self.pbuf[y_pos * width..(y_pos + 1) * width];
                    x_pos = read_8bit_string(row, &mut buf, non_mod, x_pos);
                }
                0x20 => {
                    let b0 = buf.first().copied().unwrap_or(0);
                    let b1 = buf.get(1).copied().unwrap_or(0);
                    map2to4[0] = b0 >> 4;
                    map2to4[1] = b0 & 0xf;
                    map2to4[2] = b1 >> 4;
                    map2to4[3] = b1 & 0xf;
                    buf = &buf[buf.len().min(2)..];
                }
                0x21 => {
                    for (i, slot) in map2to8.iter_mut().enumerate() {
                        *slot = buf.get(i).copied().unwrap_or(0);
                    }
                    buf = &buf[buf.len().min(4)..];
                }
                0x22 => {
                    for (i, slot) in map4to8.iter_mut().enumerate() {
                        *slot = buf.get(i).copied().unwrap_or(0);
                    }
                    buf = &buf[buf.len().min(16)..];
                }
                0xf0 => {
                    x_pos = x_start;
                    y_pos += 2;
                }
                other => {
                    tracing::debug!("Unknown/unsupported pixel block 0x{other:x}");
                }
            }
        }
    }
}
