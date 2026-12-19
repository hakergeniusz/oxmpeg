//! PGS segment parsing, palette conversion and RLE decoding.
//!
//! Translated from FFmpeg `libavcodec/pgssubdec.c` (LGPL-2.1-or-later)
//! and the `YUV_TO_RGB*_CCIR` macros in `libavutil/colorspace.h`.
//! No FFI, no bindgen. FFmpeg comments are kept where they explain a
//! non-obvious branch.

use oxmpeg_core::error::{Error, Result};

/// Palette segment (`PDS`).
pub const SEG_PALETTE: u8 = 0x14;
/// Object segment (`ODS`).
pub const SEG_OBJECT: u8 = 0x15;
/// Presentation segment (`PCS`).
pub const SEG_PRESENTATION: u8 = 0x16;
/// Window segment (`WDS`).
pub const SEG_WINDOW: u8 = 0x17;
/// Display segment (`END`).
pub const SEG_DISPLAY: u8 = 0x80;

pub const MAX_EPOCH_PALETTES: usize = 8; // Max 8 allowed per PGS epoch
pub const MAX_EPOCH_OBJECTS: usize = 64; // Max 64 allowed per PGS epoch
pub const MAX_OBJECT_REFS: usize = 2; // Max objects per display set

/// Safety bound on one canvas/object axis. FFmpeg allocates the object
/// bitmap from the declared 16-bit dimensions alone; a hostile stream can
/// declare 65535x65535. Legitimate HDMV planes never exceed UHD, so this
/// cap accepts every real stream while rejecting degenerate headers.
pub const MAX_DIMENSION: u32 = 8192;

fn be16(body: &[u8], at: usize) -> u16 {
    u16::from_be_bytes([body[at], body[at + 1]])
}

/// Cropping rectangle from a `PCS` object entry (`composition_flag & 0x80`).
/// FFmpeg parses these fields but never applies them (`@todo TODO:
/// Implement cropping` in `parse_presentation_segment`); they are kept
/// here for structural fidelity and are not used when painting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CropRect {
    pub x: u16,
    pub y: u16,
    pub w: u16,
    pub h: u16,
}

/// One object reference inside a presentation segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObjectRef {
    pub id: u16,
    pub window_id: u8,
    pub composition_flag: u8,
    pub x: u32,
    pub y: u32,
    pub crop: Option<CropRect>,
}

impl ObjectRef {
    /// `composition_flag & 0x40` - forced subtitle object.
    pub fn forced(&self) -> bool {
        self.composition_flag & 0x40 != 0
    }

    /// `composition_flag & 0x80` - a cropping rectangle follows the entry.
    pub fn cropped(&self) -> bool {
        self.composition_flag & 0x80 != 0
    }
}

/// Parsed presentation composition segment (`PCS`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Presentation {
    pub width: u32,
    pub height: u32,
    pub id_number: u16,
    /// Raw composition-state byte; the epoch state is the top two bits
    /// (`byte >> 6` in FFmpeg): 00 normal, 01 acquisition point,
    /// 10 epoch start, 11 epoch continue.
    pub composition_state: u8,
    /// Palette-update flag (top bit of the byte after the state byte).
    pub palette_update: bool,
    pub palette_id: u8,
    /// Object references, capped at `MAX_OBJECT_REFS` exactly like
    /// FFmpeg: a larger declared count is logged, clamped to 2, and the
    /// remaining entries are skipped by the segment-length advance.
    pub objects: Vec<ObjectRef>,
}

impl Presentation {
    /// Epoch state field (`composition_state >> 6`).
    pub fn state(&self) -> u8 {
        self.composition_state >> 6
    }
}

/// Parse a presentation segment body.
pub fn parse_presentation(body: &[u8]) -> Result<Presentation> {
    if body.len() < 11 {
        return Err(Error::InvalidData);
    }
    // Video descriptor
    let w = be16(body, 0);
    let h = be16(body, 2);
    if w == 0 || h == 0 {
        // ff_set_dimensions() rejects zero-sized video dimensions.
        return Err(Error::InvalidData);
    }
    // Skip 1 byte of unknown, frame rate; then the composition descriptor.
    let id_number = be16(body, 5);
    let composition_state = body[7];
    let palette_update = body[8] & 0x80 != 0;
    let palette_id = body[9];
    let declared = body[10] as usize;
    let count = declared.min(MAX_OBJECT_REFS);

    let mut objects = Vec::with_capacity(count);
    let mut cur = 11usize;
    for _ in 0..count {
        if body.len() - cur < 8 {
            return Err(Error::InvalidData);
        }
        let mut obj = ObjectRef {
            id: be16(body, cur),
            window_id: body[cur + 2],
            composition_flag: body[cur + 3],
            x: u32::from(be16(body, cur + 4)),
            y: u32::from(be16(body, cur + 6)),
            crop: None,
        };
        cur += 8;
        // If cropping
        if obj.cropped() {
            if body.len() - cur < 8 {
                return Err(Error::InvalidData);
            }
            obj.crop = Some(CropRect {
                x: be16(body, cur),
                y: be16(body, cur + 2),
                w: be16(body, cur + 4),
                h: be16(body, cur + 6),
            });
            cur += 8;
        }
        if obj.x > u32::from(w) || obj.y > u32::from(h) {
            // FFmpeg logs "Subtitle out of video bounds" and resets the
            // placement to the origin (both coordinates).
            tracing::warn!(
                "PGS subtitle out of video bounds. x = {}, y = {}, video width = {}, video height = {}",
                obj.x,
                obj.y,
                w,
                h
            );
            obj.x = 0;
            obj.y = 0;
        }
        objects.push(obj);
    }
    Ok(Presentation {
        width: u32::from(w),
        height: u32::from(h),
        id_number,
        composition_state,
        palette_update,
        palette_id,
        objects,
    })
}

/// One window from a window definition segment (`WDS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowDefinition {
    pub window_id: u8,
    pub x: u16,
    pub y: u16,
    pub w: u16,
    pub h: u16,
}

/// Parse a window segment body: a count byte followed by that many
/// 9-byte `(window_id, x, y, w, h)` records. FFmpeg's decoder ignores
/// the contents entirely; this parser exists so the segment is
/// validated and its geometry is available to callers.
pub fn parse_window_segment(body: &[u8]) -> Result<Vec<WindowDefinition>> {
    if body.is_empty() {
        return Err(Error::InvalidData);
    }
    let count = body[0] as usize;
    if body.len() != 1 + 9 * count {
        return Err(Error::InvalidData);
    }
    let mut windows = Vec::with_capacity(count);
    let mut cur = 1usize;
    for _ in 0..count {
        windows.push(WindowDefinition {
            window_id: body[cur],
            x: be16(body, cur + 1),
            y: be16(body, cur + 3),
            w: be16(body, cur + 5),
            h: be16(body, cur + 7),
        });
        cur += 9;
    }
    Ok(windows)
}

// YUV_TO_RGB1_CCIR / YUV_TO_RGB1_CCIR_BT709 / YUV_TO_RGB2_CCIR from
// libavutil/colorspace.h, evaluated. SCALEBITS is 10 and
// FIX(x) = (int)(x * (1 << SCALEBITS) + 0.5):
//   FIX(1.40200*255/224) = 1634   FIX(1.5747*255/224)  = 1836
//   FIX(0.34414*255/224) =  401   FIX(0.1873*255/224)  =  218
//   FIX(0.71414*255/224) =  832   FIX(0.4682*255/224)  =  546
//   FIX(1.77200*255/224) = 2066   FIX(1.8556*255/224)  = 2163
//   FIX(255.0/219.0)     = 1192
const SCALEBITS: u32 = 10;
const ONE_HALF: i32 = 1 << (SCALEBITS - 1);
const FIX_601_R: i32 = 1634;
const FIX_601_GCB: i32 = 401;
const FIX_601_GCR: i32 = 832;
const FIX_601_B: i32 = 2066;
const FIX_709_R: i32 = 1836;
const FIX_709_GCB: i32 = 218;
const FIX_709_GCR: i32 = 546;
const FIX_709_B: i32 = 2163;
const FIX_Y: i32 = 1192;

fn crop_channel(scaled: i32) -> u8 {
    // ff_crop_tab clamps to 0..=255 after the SCALEBITS shift.
    ((scaled >> SCALEBITS).clamp(0, 255)) as u8
}

/// Convert one palette entry `(Y, Cr, Cb, A)` to straight RGBA using
/// FFmpeg's CCIR limited-range conversion. `bt709` selects the BT.709
/// coefficients; FFmpeg chooses BT.709 when the video height is
/// unknown or above 576, BT.601 otherwise.
pub fn ycbcr_to_rgba(y: u8, cr: u8, cb: u8, a: u8, bt709: bool) -> [u8; 4] {
    let cb = i32::from(cb) - 128;
    let cr = i32::from(cr) - 128;
    let (r_add, g_add, b_add) = if bt709 {
        (
            ONE_HALF + FIX_709_R * cr,
            ONE_HALF - FIX_709_GCB * cb - FIX_709_GCR * cr,
            ONE_HALF + FIX_709_B * cb,
        )
    } else {
        (
            FIX_601_R * cr + ONE_HALF,
            -FIX_601_GCB * cb - FIX_601_GCR * cr + ONE_HALF,
            FIX_601_B * cb + ONE_HALF,
        )
    };
    let y_scaled = (i32::from(y) - 16) * FIX_Y;
    [
        crop_channel(y_scaled + r_add),
        crop_channel(y_scaled + g_add),
        crop_channel(y_scaled + b_add),
        a,
    ]
}

/// One parsed palette entry: `(color_index, RGBA)`.
pub type PaletteEntry = (u8, [u8; 4]);

/// Parse a palette segment body into `(palette_id, entries)` where each
/// entry is `(color_index, RGBA)`. The version byte is skipped, as in
/// `parse_palette_segment`.
pub fn parse_palette_segment(body: &[u8], bt709: bool) -> Result<(u8, Vec<PaletteEntry>)> {
    if body.len() < 2 || !(body.len() - 2).is_multiple_of(5) {
        // FFmpeg reads through the buffer padding on a truncated final
        // entry; rejecting it here is the documented divergence.
        return Err(Error::InvalidData);
    }
    let palette_id = body[0];
    let mut entries = Vec::with_capacity((body.len() - 2) / 5);
    let mut cur = 2usize;
    while cur < body.len() {
        let color_id = body[cur];
        let rgba = ycbcr_to_rgba(
            body[cur + 1],
            body[cur + 2],
            body[cur + 3],
            body[cur + 4],
            bt709,
        );
        entries.push((color_id, rgba));
        cur += 5;
    }
    Ok((palette_id, entries))
}

/// Decode the RLE data of one graphics object into palette indices,
/// row-major, exactly `width * height` bytes.
///
/// Direct translation of `decode_rle` in pgssubdec.c, including its
/// quirks: an over-long run that would pass the end of the bitmap is
/// silently dropped (the following pixels overwrite the same spot), an
/// end-of-line marker advances to the next line regardless of how many
/// pixels the current line actually holds, and bytes past the end of
/// the buffer read as zero (FFmpeg packets carry zero padding).
pub fn decode_rle(buf: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    if width == 0 || height == 0 || width > MAX_DIMENSION || height > MAX_DIMENSION {
        return Err(Error::InvalidData);
    }
    let (width, height) = (width as usize, height as usize);
    let mut out = vec![0u8; width * height];
    let mut pos = 0usize;
    let mut pixel_count = 0usize;
    let mut line_count = 0usize;

    // bytestream_get_byte over AV_INPUT_BUFFER_PADDING_SIZE zero bytes.
    let get_byte = |pos: &mut usize| {
        let byte = buf.get(*pos).copied().unwrap_or(0);
        *pos += 1;
        byte
    };

    while pos < buf.len() && line_count < height {
        let mut color = get_byte(&mut pos);
        let mut run = 1usize;

        if color == 0x00 {
            let flags = get_byte(&mut pos);
            run = usize::from(flags & 0x3f);
            if flags & 0x40 != 0 {
                run = (run << 8) + usize::from(get_byte(&mut pos));
            }
            color = if flags & 0x80 != 0 {
                get_byte(&mut pos)
            } else {
                0
            };
        }

        if run > 0 && pixel_count + run <= width * height {
            out[pixel_count..pixel_count + run].fill(color);
            pixel_count += run;
        } else if run == 0 {
            // New Line. FFmpeg warns when the line held the wrong number
            // of pixels and adjusts to the next line regardless.
            if !pixel_count.is_multiple_of(width) {
                tracing::warn!(
                    "PGS decoded {} pixels, when line should be {} pixels",
                    pixel_count % width,
                    width
                );
            }
            line_count += 1;
        }
    }

    if pixel_count < width * height {
        tracing::warn!("PGS insufficient RLE data for subtitle");
        return Err(Error::InvalidData);
    }
    Ok(out)
}
