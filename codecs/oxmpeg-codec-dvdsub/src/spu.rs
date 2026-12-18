//! SPU (DVD subpicture unit) decoding, ported from FFmpeg
//! `libavcodec/dvdsubdec.c` (Fabrice Bellard, LGPL-2.1-or-later).
//!
//! A SPU packet is `size (BE16) | control offset (BE16) | payload`. The
//! control sequence at `control offset` holds the display dates and the
//! drawing commands (palette/alpha/coordinates/pixel-data offsets); the
//! pixel data is run-length coded with either 2-bit or 8-bit codes and is
//! split into a top and a bottom field.

use crate::bitreader::BitReader;
use crate::colorspace::yuv_to_rgb_ccir;

/// FFmpeg's `INT_MAX` run length: "fill the rest of the line".
const FILL_REST: usize = i32::MAX as usize;

/// Palette/alpha state that persists across SPU packets, mirroring FFmpeg's
/// `DVDSubContext` fields used by the decoder.
#[derive(Debug, Clone)]
pub struct SpuContext {
    /// 16-entry global palette (`0xRRGGBB`), from extradata/options/IFO.
    pub palette: [u32; 16],
    /// Whether `palette` holds a real palette (FFmpeg `has_palette`).
    pub has_palette: bool,
    /// Maps the four bitmap color codes to `palette` entries.
    pub colormap: [u8; 4],
    /// Alpha for every color code (4 used for 2-bit, 256 for 8-bit).
    pub alpha: [u8; 256],
    /// Color codes actually emitted by the last RLE decode.
    pub used_color: [u8; 256],
}

impl Default for SpuContext {
    fn default() -> Self {
        Self {
            palette: [0; 16],
            has_palette: false,
            colormap: [0; 4],
            alpha: [0; 256],
            used_color: [0; 256],
        }
    }
}

/// One decoded subtitle rectangle (FFmpeg `AVSubtitleRect` of type bitmap).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpuRect {
    /// Position on the video canvas.
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    /// Palette indices, `w * h` bytes, rows contiguous.
    pub bitmap: Vec<u8>,
    /// `0xAARRGGBB` palette entries (`nb_colors`: 4 or 256).
    pub palette: Vec<u32>,
    /// FFmpeg `AV_SUBTITLE_FLAG_FORCED` (set for menu subpictures).
    pub forced: bool,
}

/// A decoded subtitle event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpuSubtitle {
    /// Start display time in milliseconds, relative to the packet PTS.
    pub start_display_time: u32,
    /// End display time in milliseconds, relative to the packet PTS.
    pub end_display_time: u32,
    pub rects: Vec<SpuRect>,
}

/// Result of decoding one SPU packet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpuResult {
    /// The packet is truncated; append more data and retry
    /// (FFmpeg `AVERROR(EAGAIN)`).
    Again,
    /// The packet is invalid or carries no subtitle; discard it.
    Invalid,
    /// A subtitle was decoded. `is_menu` is FFmpeg's positive return value
    /// (a menu subpicture, which also gets the forced flag).
    Subtitle {
        subtitle: SpuSubtitle,
        is_menu: bool,
    },
}

/// Big-endian 16-bit read at `pos`. Callers guarantee the bounds.
fn rb16(buf: &[u8], pos: usize) -> u16 {
    u16::from_be_bytes([buf[pos], buf[pos + 1]])
}

/// Big-endian 32-bit read at `pos`. Callers guarantee the bounds.
fn rb32(buf: &[u8], pos: usize) -> u32 {
    u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]])
}

/// Decode one SPU packet.
pub fn decode_spu(ctx: &mut SpuContext, buf: &[u8]) -> SpuResult {
    let buf_size = buf.len();
    if buf_size < 10 {
        return SpuResult::Invalid;
    }

    // HD subpictures start with a zero word and use 4-byte offsets.
    let big_offsets = rb16(buf, 0) == 0;
    let offset_size: usize = if big_offsets { 4 } else { 2 };
    let first_cmd_field = if big_offsets { 6 } else { 2 };

    let read_offset = |pos: usize| -> u32 {
        if big_offsets {
            rb32(buf, pos)
        } else {
            u32::from(rb16(buf, pos))
        }
    };

    let size = read_offset(if big_offsets { 2 } else { 0 });
    let mut cmd_pos = read_offset(first_cmd_field) as i32;

    let limit = buf_size as i32 - 2 - offset_size as i32;
    if cmd_pos < 0 || cmd_pos > limit {
        if cmd_pos as u32 > size {
            // FFmpeg: "Discarding invalid packet".
            return SpuResult::Invalid;
        }
        return SpuResult::Again;
    }

    let mut start_display_time = 0u32;
    let mut end_display_time = 0u32;
    let mut is_menu = false;
    let mut is_8bit = false;
    let mut yuv_palette: Option<usize> = None;
    let mut rect: Option<SpuRect> = None;

    while cmd_pos > 0 && cmd_pos < limit {
        let date = rb16(buf, cmd_pos as usize);
        let next_cmd_pos = read_offset(cmd_pos as usize + 2) as i32;
        tracing::debug!(cmd_pos, next_cmd_pos, date, "dvdsub control sequence");

        let mut pos = cmd_pos as usize + 2 + offset_size;
        let mut offset1: i64 = -1;
        let mut offset2: i64 = -1;
        let mut x1 = 0i32;
        let mut y1 = 0i32;
        let mut x2 = 0i32;
        let mut y2 = 0i32;

        // FFmpeg's inner loop runs until the buffer ends, a 0xff command or
        // an unknown command; it does not stop at the next control sequence.
        loop {
            if pos >= buf_size {
                break;
            }
            let cmd = buf[pos];
            pos += 1;
            match cmd {
                0x00 => {
                    // Menu subpicture.
                    is_menu = true;
                }
                0x01 => {
                    // Set start date.
                    start_display_time = (u32::from(date) << 10) / 90;
                }
                0x02 => {
                    // Set end date.
                    end_display_time = (u32::from(date) << 10) / 90;
                }
                0x03 => {
                    // Set colormap.
                    if buf_size - pos < 2 {
                        return SpuResult::Invalid;
                    }
                    ctx.colormap[3] = buf[pos] >> 4;
                    ctx.colormap[2] = buf[pos] & 0x0f;
                    ctx.colormap[1] = buf[pos + 1] >> 4;
                    ctx.colormap[0] = buf[pos + 1] & 0x0f;
                    pos += 2;
                }
                0x04 => {
                    // Set alpha.
                    if buf_size - pos < 2 {
                        return SpuResult::Invalid;
                    }
                    ctx.alpha[3] = buf[pos] >> 4;
                    ctx.alpha[2] = buf[pos] & 0x0f;
                    ctx.alpha[1] = buf[pos + 1] >> 4;
                    ctx.alpha[0] = buf[pos + 1] & 0x0f;
                    pos += 2;
                }
                0x05 | 0x85 => {
                    // Pixel-data coordinates; 0x85 selects 8-bit RLE.
                    if buf_size - pos < 6 {
                        return SpuResult::Invalid;
                    }
                    x1 = (i32::from(buf[pos]) << 4) | i32::from(buf[pos + 1] >> 4);
                    x2 = (i32::from(buf[pos + 1] & 0x0f) << 8) | i32::from(buf[pos + 2]);
                    y1 = (i32::from(buf[pos + 3]) << 4) | i32::from(buf[pos + 4] >> 4);
                    y2 = (i32::from(buf[pos + 4] & 0x0f) << 8) | i32::from(buf[pos + 5]);
                    if cmd & 0x80 != 0 {
                        is_8bit = true;
                    }
                    pos += 6;
                }
                0x06 => {
                    // Pixel-data offsets, 16-bit.
                    if buf_size - pos < 4 {
                        return SpuResult::Invalid;
                    }
                    offset1 = i64::from(rb16(buf, pos));
                    offset2 = i64::from(rb16(buf, pos + 2));
                    pos += 4;
                }
                0x86 => {
                    // Pixel-data offsets, 32-bit (HD).
                    if buf_size - pos < 8 {
                        return SpuResult::Invalid;
                    }
                    offset1 = i64::from(rb32(buf, pos));
                    offset2 = i64::from(rb32(buf, pos + 4));
                    pos += 8;
                }
                0x83 => {
                    // HD set palette: 256 YCrCb triplets.
                    if buf_size - pos < 768 {
                        return SpuResult::Invalid;
                    }
                    yuv_palette = Some(pos);
                    pos += 768;
                }
                0x84 => {
                    // HD set contrast (alpha).
                    if buf_size - pos < 256 {
                        return SpuResult::Invalid;
                    }
                    for i in 0..256 {
                        ctx.alpha[i] = 0xFF - buf[pos + i];
                    }
                    pos += 256;
                }
                0xff => break,
                _ => {
                    tracing::debug!(cmd, "dvdsub unrecognised subpicture command");
                    break;
                }
            }
        }

        if offset1 >= buf_size as i64 || offset2 >= buf_size as i64 {
            return SpuResult::Invalid;
        }

        if offset1 >= 0 && offset2 >= 0 {
            let mut w = x2 - x1 + 1;
            if w < 0 {
                w = 0;
            }
            let mut h = y2 - y1 + 1;
            if h < 0 {
                h = 0;
            }
            if w > 0 && h > 1 {
                ctx.used_color = [0; 256];
                let mut bitmap = vec![0u8; (w * h) as usize];
                if decode_rle(
                    &mut bitmap,
                    (w * 2) as usize,
                    w as usize,
                    ((h + 1) / 2) as usize,
                    &mut ctx.used_color,
                    buf,
                    offset1 as usize,
                    buf_size,
                    is_8bit,
                ) < 0
                {
                    return SpuResult::Invalid;
                }
                if decode_rle(
                    &mut bitmap[w as usize..],
                    (w * 2) as usize,
                    w as usize,
                    (h / 2) as usize,
                    &mut ctx.used_color,
                    buf,
                    offset2 as usize,
                    buf_size,
                    is_8bit,
                ) < 0
                {
                    return SpuResult::Invalid;
                }
                let palette = if is_8bit {
                    let Some(p) = yuv_palette else {
                        return SpuResult::Invalid;
                    };
                    let mut pal = vec![0u32; 256];
                    yuv_a_to_rgba(&buf[p..p + 768], &ctx.alpha, &mut pal);
                    pal
                } else {
                    let mut pal = vec![0u32; 4];
                    guess_palette(ctx, &mut pal, 0x00ff_ffff);
                    pal
                };
                rect = Some(SpuRect {
                    x: x1 as u32,
                    y: y1 as u32,
                    w: w as u32,
                    h: h as u32,
                    bitmap,
                    palette,
                    forced: is_menu,
                });
            }
        }

        if next_cmd_pos < cmd_pos {
            tracing::debug!("dvdsub invalid command offset");
            break;
        }
        if next_cmd_pos == cmd_pos {
            break;
        }
        cmd_pos = next_cmd_pos;
    }

    match rect {
        Some(rect) => SpuResult::Subtitle {
            subtitle: SpuSubtitle {
                start_display_time,
                end_display_time,
                rects: vec![rect],
            },
            is_menu,
        },
        None => SpuResult::Invalid,
    }
}

/// Decode one RLE run (2-bit codes) from `br`, returning `(length, color)`.
fn decode_run_2bit(br: &mut BitReader) -> (usize, u8) {
    let mut v: u32 = 0;
    let mut t: u32 = 1;
    while v < t && t <= 0x40 {
        v = (v << 4) | br.get_bits(4);
        t <<= 2;
    }
    let color = (v & 3) as u8;
    if v < 4 {
        // Code for "fill rest of line".
        return (FILL_REST, color);
    }
    ((v >> 2) as usize, color)
}

/// Decode one RLE run (8-bit codes) from `br`, returning `(length, color)`.
fn decode_run_8bit(br: &mut BitReader) -> (usize, u8) {
    let has_run = br.get_bit();
    let n = 2 + 6 * u32::from(br.get_bit());
    let color = br.get_bits(n) as u8;
    let len = if has_run {
        if br.get_bit() {
            let len = br.get_bits(7) as usize;
            if len == 0 { FILL_REST } else { len + 9 }
        } else {
            br.get_bits(3) as usize + 2
        }
    } else {
        1
    };
    (len, color)
}

/// Decode one field of RLE pixel data into `bitmap`.
///
/// FFmpeg calls this twice per rectangle: the top field at row 0 and the
/// bottom field at row 1, both with `linesize == 2 * w`, which is why the
/// two fields interleave.
#[allow(clippy::too_many_arguments)]
fn decode_rle(
    bitmap: &mut [u8],
    linesize: usize,
    w: usize,
    h: usize,
    used_color: &mut [u8; 256],
    buf: &[u8],
    start: usize,
    buf_size: usize,
    is_8bit: bool,
) -> i32 {
    if start >= buf_size {
        return -1;
    }
    if w == 0 || h == 0 {
        return -1;
    }

    let bit_len = (buf_size - start) * 8;
    let mut br = BitReader::new(&buf[start..]);

    let mut x = 0usize;
    let mut y = 0usize;
    loop {
        if br.bits_count() > bit_len {
            return -1;
        }
        let (len, color) = if is_8bit {
            decode_run_8bit(&mut br)
        } else {
            decode_run_2bit(&mut br)
        };
        if len != FILL_REST && len > w - x {
            return i32::MIN; // FFmpeg AVERROR_INVALIDDATA; any negative fails
        }
        let len = len.min(w - x);
        let d = y * linesize;
        bitmap[d + x..d + x + len].fill(color);
        used_color[color as usize] = 1;
        x += len;
        if x >= w {
            y += 1;
            if y >= h {
                break;
            }
            x = 0;
            // Byte align.
            br.align();
        }
    }
    0
}

/// Build the 4-entry palette when no global palette is available, by
/// spreading the opaque colors over black.
fn guess_palette(ctx: &mut SpuContext, rgba_palette: &mut [u32], subtitle_color: u32) {
    // This configuration (full range, lowest to highest) in tests seemed the
    // most common, so it is assumed here.
    const LEVEL_MAP: [[u8; 4]; 4] = [
        [0xff, 0, 0, 0],
        [0x00, 0xff, 0, 0],
        [0x00, 0x80, 0xff, 0],
        [0x00, 0x55, 0xaa, 0xff],
    ];
    let mut color_used = [0u8; 16];

    if ctx.has_palette {
        for i in 0..4 {
            rgba_palette[i] = (ctx.palette[ctx.colormap[i] as usize] & 0x00ff_ffff)
                | ((u32::from(ctx.alpha[i]) * 17) << 24);
        }
        return;
    }

    rgba_palette[..4].fill(0);

    let mut nb_opaque_colors = 0usize;
    for i in 0..4 {
        if ctx.alpha[i] != 0 && color_used[ctx.colormap[i] as usize] == 0 {
            color_used[ctx.colormap[i] as usize] = 1;
            nb_opaque_colors += 1;
        }
    }
    if nb_opaque_colors == 0 {
        return;
    }

    let mut j = 0usize;
    color_used = [0u8; 16];
    for i in 0..4 {
        if ctx.alpha[i] != 0 {
            if color_used[ctx.colormap[i] as usize] == 0 {
                let level = u32::from(LEVEL_MAP[nb_opaque_colors - 1][j]);
                let r = (((subtitle_color >> 16) & 0xff) * level) >> 8;
                let g = (((subtitle_color >> 8) & 0xff) * level) >> 8;
                let b = ((subtitle_color & 0xff) * level) >> 8;
                rgba_palette[i] = b | (g << 8) | (r << 16) | ((u32::from(ctx.alpha[i]) * 17) << 24);
                color_used[ctx.colormap[i] as usize] = (i + 1) as u8;
                j += 1;
            } else {
                rgba_palette[i] = (rgba_palette[color_used[ctx.colormap[i] as usize] as usize - 1]
                    & 0x00ff_ffff)
                    | ((u32::from(ctx.alpha[i]) * 17) << 24);
            }
        }
    }
}

/// Convert 256 YCrCb triplets plus alpha into `0xAARRGGBB` entries.
fn yuv_a_to_rgba(ycbcr: &[u8], alpha: &[u8], rgba: &mut [u32]) {
    for (i, out) in rgba.iter_mut().enumerate() {
        let y = i32::from(ycbcr[3 * i]);
        let cr = i32::from(ycbcr[3 * i + 1]);
        let cb = i32::from(ycbcr[3 * i + 2]);
        let (r, g, b) = yuv_to_rgb_ccir(y, cb, cr);
        *out =
            (u32::from(alpha[i]) << 24) | (u32::from(r) << 16) | (u32::from(g) << 8) | u32::from(b);
    }
}

/// Parse a comma/space separated list of 16 hex colors, as found in
/// \`palette:\` extradata or the \`palette\` decoder option
/// (FFmpeg \`ff_dvdsub_parse_palette\`).
pub fn parse_palette(text: &str) -> [u32; 16] {
    let bytes = text.as_bytes();
    let mut pos = 0usize;
    let mut palette = [0u32; 16];
    for entry in &mut palette {
        *entry = strtoul16(bytes, &mut pos);
        while pos < bytes.len() && (bytes[pos] == b',' || bytes[pos].is_ascii_whitespace()) {
            pos += 1;
        }
    }
    palette
}

/// C \`strtoul(p, &p, 16)\` over a byte string.
fn strtoul16(s: &[u8], pos: &mut usize) -> u32 {
    let start = *pos;
    let mut p = start;
    while p < s.len() && s[p].is_ascii_whitespace() {
        p += 1;
    }
    let mut negative = false;
    if p < s.len() && (s[p] == b'+' || s[p] == b'-') {
        negative = s[p] == b'-';
        p += 1;
    }
    if p + 1 < s.len()
        && s[p] == b'0'
        && (s[p + 1] == b'x' || s[p + 1] == b'X')
        && p + 2 < s.len()
        && s[p + 2].is_ascii_hexdigit()
    {
        p += 2;
    }
    let digits_start = p;
    let mut value: u64 = 0;
    while p < s.len() {
        let Some(digit) = (s[p] as char).to_digit(16) else {
            break;
        };
        value = value.wrapping_mul(16).wrapping_add(u64::from(digit));
        p += 1;
    }
    if p == digits_start {
        // No conversion: endptr is the original pointer.
        *pos = start;
        return 0;
    }
    *pos = p;
    let value = value as u32;
    if negative {
        value.wrapping_neg()
    } else {
        value
    }
}

/// Is every entry of the column `buf + i * pitch` (`n` entries) transparent?
fn is_transp(buf: &[u8], start: usize, pitch: usize, n: usize, transp_color: &[bool; 256]) -> bool {
    for i in 0..n {
        if !transp_color[buf[start + i * pitch] as usize] {
            return false;
        }
    }
    true
}

/// Crop the rectangle to the smallest area with a non-transparent pixel.
///
/// Returns `false` when the rectangle is empty (FFmpeg frees the bitmap and
/// zeroes width/height in that case).
pub fn find_smallest_bounding_rectangle(ctx: &SpuContext, rect: &mut SpuRect) -> bool {
    let mut transp_color = [false; 256];
    let mut transparent = true;

    if rect.w == 0 || rect.h == 0 {
        return false;
    }

    for i in 0..rect.palette.len() {
        if (rect.palette[i] >> 24) == 0 {
            transp_color[i] = true;
        } else if ctx.used_color[i] != 0 {
            transparent = false;
        }
    }
    if transparent {
        return false;
    }

    let w = rect.w as usize;
    let h = rect.h as usize;
    let linesize = w;

    let mut y1 = 0usize;
    while y1 < h && is_transp(&rect.bitmap, y1 * linesize, 1, w, &transp_color) {
        y1 += 1;
    }
    if y1 == h {
        rect.bitmap.clear();
        rect.w = 0;
        rect.h = 0;
        return false;
    }

    let mut y2 = h - 1;
    while y2 > 0 && is_transp(&rect.bitmap, y2 * linesize, 1, w, &transp_color) {
        y2 -= 1;
    }
    let mut x1 = 0usize;
    while x1 < w - 1 && is_transp(&rect.bitmap, x1, linesize, h, &transp_color) {
        x1 += 1;
    }
    let mut x2 = w - 1;
    while x2 > 0 && is_transp(&rect.bitmap, x2, linesize, h, &transp_color) {
        x2 -= 1;
    }

    let nw = x2 - x1 + 1;
    let nh = y2 - y1 + 1;
    let mut bitmap = vec![0u8; nw * nh];
    for y in 0..nh {
        let src = x1 + (y1 + y) * linesize;
        bitmap[y * nw..(y + 1) * nw].copy_from_slice(&rect.bitmap[src..src + nw]);
    }
    rect.bitmap = bitmap;
    rect.w = nw as u32;
    rect.h = nh as u32;
    rect.x += x1 as u32;
    rect.y += y1 as u32;
    true
}
