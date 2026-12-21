//! Subtitle rendering for the player.
//!
//! Text subtitles are drawn with a built-in 5x7 bitmap font scaled to the
//! frame height; bitmap subtitles (PGS, DVB, VobSub) arrive from their
//! decoders as straight-alpha RGBA canvases and are converted to the frame's
//! YUV (same matrix and range the display shader inverts) and alpha-blended
//! onto the decoded frame before it is uploaded to the GPU.

use crate::VideoFrame;

/// One decoded subtitle cue, with times in seconds on the playback timeline.
#[derive(Debug, Clone)]
pub struct SubtitleCue {
    pub start: f64,
    pub end: f64,
    pub content: CueContent,
    /// Playback serial the cue was decoded under (see `seek`).
    pub serial: u64,
}

/// What a cue draws.
#[derive(Debug, Clone)]
pub enum CueContent {
    /// Text, laid out with the built-in bitmap font.
    Text(String),
    /// A decoded bitmap subtitle (PGS/DVB/VobSub) as an RGBA overlay.
    Bitmap(BitmapOverlay),
    /// A bitmap display set with nothing visible (a PGS erase, or a fully
    /// transparent canvas). It ends earlier bitmap cues but draws nothing.
    ClearBitmap,
}

/// Presentation overrides for the subtitle overlay.
///
/// The default value reproduces the original rendering exactly: font scale
/// derived from the frame height, white glyphs, bottom-centred box and no
/// timing shift. Scale, colour and position affect text cues; the delay
/// shifts every cue, and bitmap subtitles keep their authored colours and
/// placement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubtitleStyle {
    /// Multiplier on the frame-derived font scale (1.0 = default).
    pub font_scale: f32,
    /// Primary glyph colour as RGB; `None` keeps the frame's white.
    pub color: Option<[u8; 3]>,
    /// Vertical anchor of the text box.
    pub position: SubPosition,
    /// Shift added to cue times in seconds: positive values show cues later.
    pub delay: f64,
}

impl Default for SubtitleStyle {
    fn default() -> Self {
        Self {
            font_scale: 1.0,
            color: None,
            position: SubPosition::Bottom,
            delay: 0.0,
        }
    }
}

/// Vertical anchor for the text subtitle box.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubPosition {
    /// Above the bottom edge, the default.
    Bottom,
    /// Below the top edge, one margin in.
    Top,
    /// Top edge at this luma row, clamped to the frame.
    Row(u32),
}

impl SubPosition {
    /// Parse the `--sub-position` value: `bottom`, `top` or a row number.
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "bottom" => Some(Self::Bottom),
            "top" => Some(Self::Top),
            other => other.parse().ok().map(Self::Row),
        }
    }
}

/// Parse a `#RRGGBB` colour.
pub fn parse_hex_color(value: &str) -> Option<[u8; 3]> {
    let hex = value.strip_prefix('#')?;
    if hex.len() != 6 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    Some([
        u8::from_str_radix(&hex[0..2], 16).ok()?,
        u8::from_str_radix(&hex[2..4], 16).ok()?,
        u8::from_str_radix(&hex[4..6], 16).ok()?,
    ])
}

/// A decoded bitmap subtitle, cropped to its painted area.
///
/// The decoders compose objects onto a canvas: for PGS and DVB that canvas is
/// the video-sized display; the VobSub decoder reports only the subpicture
/// bounding box, so its on-screen origin is not known here and the player
/// places small canvases bottom-centered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitmapOverlay {
    /// Straight-alpha RGBA pixels, `width * height * 4` bytes, row-major.
    pub rgba: Vec<u8>,
    /// Cropped width in pixels.
    pub width: u32,
    /// Cropped height in pixels.
    pub height: u32,
    /// Top-left of the painted area inside the decoder canvas.
    pub canvas_x: u32,
    /// Top-left of the painted area inside the decoder canvas.
    pub canvas_y: u32,
    /// Width of the full decoder canvas (usually the video width).
    pub canvas_width: u32,
    /// Height of the full decoder canvas (usually the video height).
    pub canvas_height: u32,
}

impl BitmapOverlay {
    /// Crop a full-canvas RGBA buffer to its non-transparent bounding box.
    ///
    /// Returns `None` when the canvas is empty or fully transparent (the
    /// caller treats that as an erase).
    pub fn from_canvas(rgba: &[u8], width: u32, height: u32) -> Option<Self> {
        if width == 0 || height == 0 {
            return None;
        }
        let stride = width as usize * 4;
        if rgba.len() < stride * height as usize {
            return None;
        }
        let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0u32, 0u32);
        for y in 0..height as usize {
            let row = &rgba[y * stride..(y + 1) * stride];
            for x in 0..width as usize {
                if row[x * 4 + 3] != 0 {
                    x0 = x0.min(x as u32);
                    y0 = y0.min(y as u32);
                    x1 = x1.max(x as u32);
                    y1 = y1.max(y as u32);
                }
            }
        }
        if x0 == u32::MAX {
            return None;
        }
        let (w, h) = (x1 - x0 + 1, y1 - y0 + 1);
        let mut cropped = Vec::with_capacity((w as usize) * (h as usize) * 4);
        for y in y0..=y1 {
            let start = y as usize * stride + x0 as usize * 4;
            cropped.extend_from_slice(&rgba[start..start + w as usize * 4]);
        }
        Some(Self {
            rgba: cropped,
            width: w,
            height: h,
            canvas_x: x0,
            canvas_y: y0,
            canvas_width: width,
            canvas_height: height,
        })
    }
}

/// Rectangle drawn by an overlay, in luma pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OverlayRect {
    // The geometry is consumed by the overlay unit tests; playback only
    // cares whether anything was drawn.
    #[allow(dead_code)]
    pub x: u32,
    #[allow(dead_code)]
    pub y: u32,
    #[allow(dead_code)]
    pub width: u32,
    #[allow(dead_code)]
    pub height: u32,
}

impl OverlayRect {
    /// Smallest rectangle covering both inputs.
    fn union(self, other: Self) -> Self {
        let x = self.x.min(other.x);
        let y = self.y.min(other.y);
        let right = (self.x + self.width).max(other.x + other.width);
        let bottom = (self.y + self.height).max(other.y + other.height);
        Self {
            x,
            y,
            width: right - x,
            height: bottom - y,
        }
    }
}

/// Add a cue to a list kept sorted by start time, applying bitmap replacement
/// semantics: a new bitmap display set (or an explicit clear) ends every
/// older bitmap cue still running at its start, because bitmap subtitles
/// replace the whole canvas rather than stacking. A clear is not stored.
pub fn insert_cue(cues: &mut Vec<SubtitleCue>, cue: SubtitleCue) {
    if matches!(cue.content, CueContent::Bitmap(_) | CueContent::ClearBitmap) {
        for old in cues.iter_mut() {
            if matches!(old.content, CueContent::Bitmap(_))
                && old.start <= cue.start
                && old.end > cue.start
            {
                old.end = cue.start;
            }
        }
    }
    if matches!(cue.content, CueContent::ClearBitmap) {
        return;
    }
    cues.push(cue);
    cues.sort_by(|a, b| a.start.total_cmp(&b.start));
}

/// Draw every cue active at the (delayed) frame position with presentation
/// overrides, returning the rectangle drawn.
pub fn overlay_subtitles_with_style(
    frame: &mut VideoFrame,
    cues: &[SubtitleCue],
    style: &SubtitleStyle,
) -> Option<OverlayRect> {
    let mut drawn: Option<OverlayRect> = None;
    // A positive delay shows cues later, so compare against an earlier time.
    let pts = frame.pts_sec - style.delay;

    let text = active_text(cues, pts);
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    if !lines.is_empty()
        && let Some(rect) = draw_lines(frame, &lines, style)
    {
        drawn = Some(rect);
    }

    for cue in cues {
        if pts < cue.start || pts >= cue.end {
            continue;
        }
        if let CueContent::Bitmap(bitmap) = &cue.content
            && let Some(rect) = blit_bitmap(frame, bitmap)
        {
            drawn = Some(match drawn {
                Some(prev) => prev.union(rect),
                None => rect,
            });
        }
    }
    drawn
}

/// Concatenate the text of all text cues covering `pts` (end exclusive).
fn active_text(cues: &[SubtitleCue], pts: f64) -> String {
    let mut out = String::new();
    for cue in cues {
        if pts < cue.start || pts >= cue.end {
            continue;
        }
        let CueContent::Text(raw) = &cue.content else {
            continue;
        };
        let text = clean_cue_text(raw);
        let text = text.trim();
        if text.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(text);
    }
    out
}

/// Reduce a subtitle payload to displayable text.
///
/// ASS override tags (`{\an8}`) are removed, `\N`/`\n` become line breaks,
/// simple HTML-style tags (`<i>`, `<font ...>`) are dropped, and carriage
/// returns are discarded.
fn clean_cue_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '{' => {
                for c in chars.by_ref() {
                    if c == '}' {
                        break;
                    }
                }
            }
            '<' => {
                let is_tag =
                    matches!(chars.peek(), Some(c) if c.is_ascii_alphabetic() || *c == '/');
                if !is_tag {
                    out.push('<');
                    continue;
                }
                for c in chars.by_ref() {
                    if c == '>' {
                        break;
                    }
                }
            }
            '\\' => match chars.peek() {
                Some('N' | 'n') => {
                    chars.next();
                    out.push('\n');
                }
                Some('h') => {
                    chars.next();
                    out.push(' ');
                }
                _ => out.push('\\'),
            },
            '\r' => {}
            _ => out.push(c),
        }
    }
    out
}

/// How a glyph pixel is painted: the default luma-only white, or an explicit
/// YUV triple from `--sub-color`.
#[derive(Debug, Clone, Copy)]
enum GlyphPaint {
    Luma(u8),
    Color(u8, u8, u8),
}

/// Lay out and draw the lines, anchored according to `style`.
fn draw_lines(
    frame: &mut VideoFrame,
    lines: &[&str],
    style: &SubtitleStyle,
) -> Option<OverlayRect> {
    let width = frame.width;
    let height = frame.height;
    if width == 0 || height == 0 {
        return None;
    }

    let base_scale = (height / 180).clamp(1, 6) as f32;
    let scale = (base_scale * style.font_scale).round().clamp(1.0, 18.0) as u32;
    let glyph_h = 7 * scale;
    let advance = 6 * scale;
    let line_h = glyph_h + 2 * scale;

    let longest = lines.iter().map(|l| l.chars().count()).max().unwrap_or(0) as u32;
    if longest == 0 {
        return None;
    }
    let text_w = longest * advance - scale;
    let text_h = lines.len() as u32 * line_h - 2 * scale;

    let pad = 2 * scale;
    let box_w = text_w.saturating_add(2 * pad).min(width);
    let box_h = text_h.saturating_add(2 * pad).min(height);
    let box_x = width.saturating_sub(box_w) / 2;
    let margin = (height / 16).max(4);
    let max_y = height.saturating_sub(box_h);
    let box_y = match style.position {
        SubPosition::Bottom => height.saturating_sub(box_h.saturating_add(margin)),
        SubPosition::Top => margin.min(max_y),
        SubPosition::Row(row) => row.min(max_y),
    };

    let (bg, fg) = if frame.full_range != 0 {
        (0u8, GlyphPaint::Luma(255))
    } else {
        (16u8, GlyphPaint::Luma(235))
    };
    let fg = match style.color {
        Some([r, g, b]) => {
            let (y, u, v) = rgb_to_yuv(r, g, b, frame.color_matrix, frame.full_range != 0);
            GlyphPaint::Color(
                y.round().clamp(0.0, 255.0) as u8,
                u.round().clamp(0.0, 255.0) as u8,
                v.round().clamp(0.0, 255.0) as u8,
            )
        }
        None => fg,
    };

    // Dark box behind the text so it stays readable over any picture.
    fill_yuv_rect(
        frame,
        Rect {
            x: box_x,
            y: box_y,
            w: box_w,
            h: box_h,
        },
        bg,
    );

    let mut y = box_y.saturating_add(pad);
    for line in lines {
        let line_w = line.chars().count() as u32 * advance - scale;
        let mut x = box_x + box_w.saturating_sub(line_w) / 2;
        for ch in line.chars() {
            draw_glyph(frame, ch, x, y, scale, fg);
            x = x.saturating_add(advance);
        }
        y = y.saturating_add(line_h);
    }

    Some(OverlayRect {
        x: box_x,
        y: box_y,
        width: box_w,
        height: box_h,
    })
}

/// Fill the same rectangle in luma and both chroma planes (chroma neutral).
fn fill_yuv_rect(frame: &mut VideoFrame, rect: Rect, luma: u8) {
    fill_yuv_rect_color(frame, rect, luma, 128, 128);
}

/// Fill the same rectangle in luma and both chroma planes with an explicit
/// YUV colour (used by `--sub-color`).
fn fill_yuv_rect_color(frame: &mut VideoFrame, rect: Rect, luma: u8, u: u8, v: u8) {
    let (width, height) = (frame.width, frame.height);
    fill_plane(&mut frame.y_data, width, height, rect, luma);
    let cw = width / 2;
    let ch = height / 2;
    let chroma = Rect {
        x: rect.x / 2,
        y: rect.y / 2,
        w: rect.w.div_ceil(2),
        h: rect.h.div_ceil(2),
    };
    fill_plane(&mut frame.u_data, cw, ch, chroma, u);
    fill_plane(&mut frame.v_data, cw, ch, chroma, v);
}

/// Pixel rectangle, clipped to the plane it is drawn into.
#[derive(Debug, Clone, Copy)]
struct Rect {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
}

fn fill_plane(plane: &mut [u8], stride: u32, rows: u32, rect: Rect, value: u8) {
    if stride == 0 || rows == 0 {
        return;
    }
    let x0 = rect.x.min(stride);
    let y0 = rect.y.min(rows);
    let x1 = rect.x.saturating_add(rect.w).min(stride);
    let y1 = rect.y.saturating_add(rect.h).min(rows);
    let stride = stride as usize;
    for row in y0..y1 {
        let start = row as usize * stride + x0 as usize;
        let end = row as usize * stride + x1 as usize;
        if end <= plane.len() {
            plane[start..end].fill(value);
        }
    }
}

fn draw_glyph(frame: &mut VideoFrame, ch: char, x: u32, y: u32, scale: u32, paint: GlyphPaint) {
    let rows = glyph(ch);
    for (row, bits) in rows.iter().enumerate() {
        for col in 0..5u32 {
            if bits & (0x10 >> col) != 0 {
                let rect = Rect {
                    x: x + col * scale,
                    y: y + row as u32 * scale,
                    w: scale,
                    h: scale,
                };
                match paint {
                    GlyphPaint::Luma(luma) => fill_yuv_rect(frame, rect, luma),
                    GlyphPaint::Color(y, u, v) => fill_yuv_rect_color(frame, rect, y, u, v),
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Bitmap subtitle blit
// ---------------------------------------------------------------------------

/// Map the decoder canvas onto the video frame.
///
/// A canvas that fits the frame is drawn 1:1, bottom-centered (the usual
/// subtitle placement, and the only sensible guess for VobSub whose origin is
/// not carried by the frame). A canvas at least as large as the frame is a
/// full-screen display and is scaled to fit, preserving aspect.
fn canvas_placement(bitmap: &BitmapOverlay, frame_w: u32, frame_h: u32) -> (f64, f64, f64) {
    let (cw, ch) = (bitmap.canvas_width as f64, bitmap.canvas_height as f64);
    let (fw, fh) = (frame_w as f64, frame_h as f64);
    if cw <= fw && ch <= fh {
        (1.0, (fw - cw) / 2.0, fh - ch)
    } else {
        let scale = (fw / cw).min(fh / ch);
        (scale, (fw - cw * scale) / 2.0, fh - ch * scale)
    }
}

/// Alpha-blend one RGBA bitmap onto the frame's YUV planes.
fn blit_bitmap(frame: &mut VideoFrame, bitmap: &BitmapOverlay) -> Option<OverlayRect> {
    let (fw, fh) = (frame.width, frame.height);
    if fw == 0 || fh == 0 || bitmap.width == 0 || bitmap.height == 0 {
        return None;
    }
    let (scale, ox, oy) = canvas_placement(bitmap, fw, fh);
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let map = |origin: f64, v: u32, limit: u32| -> u32 {
        (origin + v as f64 * scale).round().clamp(0.0, limit as f64) as u32
    };
    let x0 = map(ox, bitmap.canvas_x, fw);
    let x1 = map(ox, bitmap.canvas_x + bitmap.width, fw);
    let y0 = map(oy, bitmap.canvas_y, fh);
    let y1 = map(oy, bitmap.canvas_y + bitmap.height, fh);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }

    let chroma_w = fw / 2;
    let full_range = frame.full_range != 0;
    let color_matrix = frame.color_matrix;
    let mut painted = false;
    for dy in y0..y1 {
        for dx in x0..x1 {
            // Nearest source pixel for this destination pixel.
            let cx = ((dx as f64 + 0.5 - ox) / scale).floor() as i64;
            let cy = ((dy as f64 + 0.5 - oy) / scale).floor() as i64;
            let sx = cx - bitmap.canvas_x as i64;
            let sy = cy - bitmap.canvas_y as i64;
            if sx < 0 || sy < 0 || sx >= bitmap.width as i64 || sy >= bitmap.height as i64 {
                continue;
            }
            let at = (sy as usize * bitmap.width as usize + sx as usize) * 4;
            let pixel = &bitmap.rgba[at..at + 4];
            let alpha = pixel[3];
            if alpha == 0 {
                continue;
            }
            let (y, u, v) = rgb_to_yuv(pixel[0], pixel[1], pixel[2], color_matrix, full_range);
            blend_pixel(&mut frame.y_data, (dy * fw + dx) as usize, y, alpha);
            if chroma_w > 0 {
                let cidx = ((dy / 2) * chroma_w + dx / 2) as usize;
                blend_pixel(&mut frame.u_data, cidx, u, alpha);
                blend_pixel(&mut frame.v_data, cidx, v, alpha);
            }
            painted = true;
        }
    }
    painted.then_some(OverlayRect {
        x: x0,
        y: y0,
        width: x1 - x0,
        height: y1 - y0,
    })
}

/// Convert an RGB pixel to the frame's YUV, inverting the display shader's
/// matrix and range so a bitmap subtitle shows its true colors.
fn rgb_to_yuv(r: u8, g: u8, b: u8, color_matrix: u32, full_range: bool) -> (f32, f32, f32) {
    // Normalized RGB: the matrix coefficients below assume 0..1 inputs.
    let (r, g, b) = (r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0);
    let (y, cb, cr) = if color_matrix == 1 {
        // BT.709, matching the shader's HD branch.
        (
            0.2126 * r + 0.7152 * g + 0.0722 * b,
            -0.114_572 * r - 0.385_428 * g + 0.5 * b,
            0.5 * r - 0.454_153 * g - 0.045_847 * b,
        )
    } else {
        // BT.601, the shader's default.
        (
            0.299 * r + 0.587 * g + 0.114 * b,
            -0.168_736 * r - 0.331_264 * g + 0.5 * b,
            0.5 * r - 0.418_688 * g - 0.081_312 * b,
        )
    };
    let (scale, offset) = if full_range {
        (255.0, 128.0)
    } else {
        (224.0, 128.0)
    };
    let luma = if full_range {
        255.0 * y
    } else {
        16.0 + 219.0 * y
    };
    (
        luma.clamp(0.0, 255.0),
        (offset + scale * cb).clamp(0.0, 255.0),
        (offset + scale * cr).clamp(0.0, 255.0),
    )
}

/// Alpha-blend one plane sample: `value` at coverage `alpha` over the old one.
fn blend_pixel(plane: &mut [u8], index: usize, value: f32, alpha: u8) {
    let Some(dst) = plane.get_mut(index) else {
        return;
    };
    let a = alpha as f32 / 255.0;
    let blended = value * a + *dst as f32 * (1.0 - a);
    *dst = blended.round().clamp(0.0, 255.0) as u8;
}

/// 5x7 bitmap glyph, one byte per row, bit 4 is the leftmost column.
/// Lowercase letters share the uppercase glyphs.
fn glyph(ch: char) -> [u8; 7] {
    let ch = ch.to_ascii_uppercase();
    match ch {
        'A' => [
            0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'B' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110,
        ],
        'C' => [
            0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110,
        ],
        'D' => [
            0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110,
        ],
        'E' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111,
        ],
        'F' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'G' => [
            0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01111,
        ],
        'H' => [
            0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'I' => [
            0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        'J' => [
            0b00111, 0b00010, 0b00010, 0b00010, 0b00010, 0b10010, 0b01100,
        ],
        'K' => [
            0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001,
        ],
        'L' => [
            0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111,
        ],
        'M' => [
            0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001,
        ],
        'N' => [
            0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001,
        ],
        'O' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'P' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'Q' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101,
        ],
        'R' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001,
        ],
        'S' => [
            0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        'T' => [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'U' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'V' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100,
        ],
        'W' => [
            0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b10101, 0b01010,
        ],
        'X' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001,
        ],
        'Y' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'Z' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111,
        ],
        '0' => [
            0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
        '1' => [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        '2' => [
            0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111,
        ],
        '3' => [
            0b11111, 0b00010, 0b00100, 0b00010, 0b00001, 0b10001, 0b01110,
        ],
        '4' => [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
        '5' => [
            0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
        ],
        '6' => [
            0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110,
        ],
        '7' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
        '8' => [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
        '9' => [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100,
        ],
        '.' => [0, 0, 0, 0, 0, 0b01100, 0b01100],
        ',' => [0, 0, 0, 0, 0b01100, 0b00100, 0b01000],
        '!' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0, 0b00100],
        '?' => [0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0, 0b00100],
        ':' => [0, 0b00100, 0b00100, 0, 0b00100, 0b00100, 0],
        ';' => [0, 0b00100, 0b00100, 0, 0b00100, 0b00100, 0b01000],
        '\'' => [0b00100, 0b00100, 0b01000, 0, 0, 0, 0],
        '"' => [0b01010, 0b01010, 0b01010, 0, 0, 0, 0],
        '-' => [0, 0, 0, 0b11111, 0, 0, 0],
        '_' => [0, 0, 0, 0, 0, 0, 0b11111],
        '/' => [
            0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000,
        ],
        '\\' => [
            0b10000, 0b01000, 0b01000, 0b00100, 0b00010, 0b00010, 0b00001,
        ],
        '(' => [
            0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010,
        ],
        ')' => [
            0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000,
        ],
        '[' => [
            0b01110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b01110,
        ],
        ']' => [
            0b01110, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01110,
        ],
        '+' => [0, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0],
        '=' => [0, 0, 0b11111, 0, 0b11111, 0, 0],
        '%' => [
            0b11001, 0b11010, 0b00010, 0b00100, 0b01000, 0b01011, 0b10011,
        ],
        '&' => [
            0b01100, 0b10010, 0b10100, 0b01000, 0b10101, 0b10010, 0b01101,
        ],
        '*' => [0, 0b10101, 0b01110, 0b11111, 0b01110, 0b10101, 0],
        '#' => [
            0b01010, 0b01010, 0b11111, 0b01010, 0b11111, 0b01010, 0b01010,
        ],
        '@' => [
            0b01110, 0b10001, 0b10111, 0b10101, 0b10111, 0b10000, 0b01110,
        ],
        '<' => [
            0b00010, 0b00100, 0b01000, 0b10000, 0b01000, 0b00100, 0b00010,
        ],
        '>' => [
            0b01000, 0b00100, 0b00010, 0b00001, 0b00010, 0b00100, 0b01000,
        ],
        _ => [0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0, 0b00100],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_frame(width: u32, height: u32) -> VideoFrame {
        VideoFrame {
            y_data: vec![128; (width * height) as usize],
            u_data: vec![200; (width / 2 * height / 2) as usize],
            v_data: vec![200; (width / 2 * height / 2) as usize],
            width,
            height,
            pts_sec: 0.0,
            color_matrix: 0,
            full_range: 0,
            pos: 0,
            serial: 0,
        }
    }

    fn cue(start: f64, end: f64, text: &str) -> SubtitleCue {
        SubtitleCue {
            start,
            end,
            content: CueContent::Text(text.to_string()),
            serial: 0,
        }
    }

    /// Draw with the default style, the pre-option behaviour.
    fn overlay(frame: &mut VideoFrame, cues: &[SubtitleCue]) -> Option<OverlayRect> {
        overlay_subtitles_with_style(frame, cues, &SubtitleStyle::default())
    }

    /// Whether the 2x2 chroma sample covering pixel `(x, y)` lies fully
    /// outside the box's chroma footprint. Chroma is subsampled, so for an
    /// odd luma edge the painted chroma rect can reach one sample beyond it.
    fn chroma_sample_outside(rect: OverlayRect, x: u32, y: u32) -> bool {
        let (cx, cy) = (x / 2, y / 2);
        let (x0, y0) = (rect.x / 2, rect.y / 2);
        let (x1, y1) = (
            (rect.x + rect.width).div_ceil(2),
            (rect.y + rect.height).div_ceil(2),
        );
        cx < x0 || cx >= x1 || cy < y0 || cy >= y1
    }

    /// Solid `w x h` RGBA block with the given color and alpha.
    fn block(w: u32, h: u32, rgba: [u8; 4]) -> Vec<u8> {
        rgba.iter()
            .copied()
            .cycle()
            .take((w * h * 4) as usize)
            .collect()
    }

    /// A canvas-sized RGBA buffer holding an opaque red `bw x bh` block at
    /// `(bx, by)`.
    fn canvas_with_block(
        cw: u32,
        ch: u32,
        bx: u32,
        by: u32,
        bw: u32,
        bh: u32,
        rgba: [u8; 4],
    ) -> Vec<u8> {
        let mut canvas = vec![0u8; (cw * ch * 4) as usize];
        for y in by..by + bh {
            for x in bx..bx + bw {
                let at = ((y * cw + x) * 4) as usize;
                canvas[at..at + 4].copy_from_slice(&rgba);
            }
        }
        canvas
    }

    #[test]
    fn timing_window_gates_the_overlay() {
        let cues = [cue(0.5, 1.5, "HI")];

        let mut before = test_frame(64, 48);
        before.pts_sec = 0.4;
        assert!(overlay(&mut before, &cues).is_none());
        assert!(before.y_data.iter().all(|&p| p == 128), "before window");
        assert!(before.u_data.iter().all(|&p| p == 200), "before window");

        let mut during = test_frame(64, 48);
        during.pts_sec = 1.0;
        assert!(overlay(&mut during, &cues).is_some());

        let mut after = test_frame(64, 48);
        after.pts_sec = 1.5; // end is exclusive
        assert!(overlay(&mut after, &cues).is_none());
        assert!(after.y_data.iter().all(|&p| p == 128), "after window");
    }

    #[test]
    fn overlay_changes_pixels_only_inside_the_text_box() {
        let mut frame = test_frame(64, 48);
        frame.pts_sec = 1.0;
        let bbox = overlay(&mut frame, &[cue(0.5, 1.5, "HI")]).expect("active cue");

        assert!(bbox.width > 0 && bbox.height > 0);
        assert!(bbox.x + bbox.width <= frame.width);
        assert!(bbox.y + bbox.height <= frame.height);

        let mut foreground = 0usize;
        for y in 0..frame.height {
            for x in 0..frame.width {
                let value = frame.y_data[(y * frame.width + x) as usize];
                let inside = x >= bbox.x
                    && x < bbox.x + bbox.width
                    && y >= bbox.y
                    && y < bbox.y + bbox.height;
                if inside {
                    if value == 235 {
                        foreground += 1;
                    }
                } else {
                    assert_eq!(value, 128, "luma changed outside the box at ({x},{y})");
                }
            }
        }
        assert!(foreground > 0, "no glyph pixels drawn");
        // The box background was painted dark.
        assert_eq!(frame.y_data[(bbox.y * frame.width + bbox.x) as usize], 16);
        // Chroma inside the box is neutralised, outside it is untouched.
        let (cx, cy) = (bbox.x / 2, bbox.y / 2);
        assert_eq!(frame.u_data[(cy * (frame.width / 2) + cx) as usize], 128);
        assert_eq!(frame.u_data[0], 200);
    }

    #[test]
    fn cue_text_is_cleaned_before_drawing() {
        assert_eq!(
            clean_cue_text("{\\an8}<i>Hello</i>\\Nworld"),
            "Hello\nworld"
        );
        assert_eq!(clean_cue_text("a < b"), "a < b");
        assert_eq!(clean_cue_text("plain\\ntext"), "plain\ntext");
    }

    #[test]
    fn stacked_cues_join_into_one_overlay() {
        let mut frame = test_frame(128, 96);
        frame.pts_sec = 1.0;
        let cues = [cue(0.0, 2.0, "FIRST"), cue(1.0, 3.0, "SECOND")];
        let bbox = overlay(&mut frame, &cues).expect("two active cues");
        // Two lines are taller than one.
        let single = {
            let mut f = test_frame(128, 96);
            f.pts_sec = 1.0;
            overlay(&mut f, &[cue(1.0, 3.0, "SECOND")]).unwrap()
        };
        assert!(bbox.height > single.height);
    }

    #[test]
    fn empty_text_draws_nothing() {
        let mut frame = test_frame(64, 48);
        frame.pts_sec = 1.0;
        assert!(overlay(&mut frame, &[cue(0.5, 1.5, "   ")]).is_none());
        assert!(overlay(&mut frame, &[]).is_none());
    }

    // -- presentation options ----------------------------------------------

    #[test]
    fn default_style_matches_the_unstyled_overlay() {
        let cues = [cue(0.5, 1.5, "HI")];
        let mut plain = test_frame(64, 48);
        plain.pts_sec = 1.0;
        let mut styled = test_frame(64, 48);
        styled.pts_sec = 1.0;

        let plain_rect = overlay(&mut plain, &cues);
        let styled_rect =
            overlay_subtitles_with_style(&mut styled, &cues, &SubtitleStyle::default());

        assert_eq!(plain_rect, styled_rect);
        assert_eq!(plain.y_data, styled.y_data);
        assert_eq!(plain.u_data, styled.u_data);
        assert_eq!(plain.v_data, styled.v_data);
    }

    #[test]
    fn font_scale_enlarges_the_text_box() {
        let cues = [cue(0.0, 2.0, "HI")];
        let render = |font_scale: f32| {
            let mut frame = test_frame(128, 96);
            frame.pts_sec = 1.0;
            let style = SubtitleStyle {
                font_scale,
                ..SubtitleStyle::default()
            };
            let rect = overlay_subtitles_with_style(&mut frame, &cues, &style).expect("drawn");
            (frame, rect)
        };
        let (_, base) = render(1.0);
        let (scaled_frame, scaled) = render(2.0);
        assert!(
            scaled.width > base.width,
            "{} <= {}",
            scaled.width,
            base.width
        );
        assert!(
            scaled.height > base.height,
            "{} <= {}",
            scaled.height,
            base.height
        );

        // The larger glyphs stay inside the reported box; everything outside
        // it keeps the untouched frame values.
        let mut foreground = 0usize;
        for y in 0..scaled_frame.height {
            for x in 0..scaled_frame.width {
                let idx = (y * scaled_frame.width + x) as usize;
                let inside = x >= scaled.x
                    && x < scaled.x + scaled.width
                    && y >= scaled.y
                    && y < scaled.y + scaled.height;
                if inside {
                    if scaled_frame.y_data[idx] == 235 {
                        foreground += 1;
                    }
                } else {
                    assert_eq!(scaled_frame.y_data[idx], 128, "luma at ({x},{y})");
                    if chroma_sample_outside(scaled, x, y) {
                        let cidx = ((y / 2) * (scaled_frame.width / 2) + x / 2) as usize;
                        assert_eq!(scaled_frame.u_data[cidx], 200, "chroma at ({x},{y})");
                    }
                }
            }
        }
        assert!(foreground > 0, "no glyph pixels drawn");
    }

    #[test]
    fn color_override_tints_glyph_chroma() {
        let cues = [cue(0.0, 2.0, "HI")];
        let mut plain = test_frame(64, 48);
        plain.pts_sec = 1.0;
        let plain_rect = overlay(&mut plain, &cues).expect("drawn");
        // Default glyphs are luma-only: neutral chroma inside the box.
        for y in plain_rect.y..plain_rect.y + plain_rect.height {
            for x in plain_rect.x..plain_rect.x + plain_rect.width {
                let cidx = ((y / 2) * 32 + x / 2) as usize;
                assert_eq!(plain.u_data[cidx], 128);
                assert_eq!(plain.v_data[cidx], 128);
            }
        }

        let mut colored = test_frame(64, 48);
        colored.pts_sec = 1.0;
        let style = SubtitleStyle {
            color: Some([255, 0, 0]),
            ..SubtitleStyle::default()
        };
        let rect =
            overlay_subtitles_with_style(&mut colored, &cues, &style).expect("colored drawn");
        assert_eq!(rect, plain_rect, "colour must not move the box");

        // Red glyphs raise Cr above neutral somewhere in the box.
        let mut max_v = 0u8;
        for y in rect.y..rect.y + rect.height {
            for x in rect.x..rect.x + rect.width {
                max_v = max_v.max(colored.v_data[((y / 2) * 32 + x / 2) as usize]);
            }
        }
        assert!(max_v > 128, "cr stayed neutral: {max_v}");

        // Outside the box both luma and chroma are untouched.
        for y in 0..colored.height {
            for x in 0..colored.width {
                let inside = x >= rect.x
                    && x < rect.x + rect.width
                    && y >= rect.y
                    && y < rect.y + rect.height;
                if !inside {
                    assert_eq!(colored.y_data[(y * 64 + x) as usize], 128);
                    if chroma_sample_outside(rect, x, y) {
                        assert_eq!(colored.u_data[((y / 2) * 32 + x / 2) as usize], 200);
                        assert_eq!(colored.v_data[((y / 2) * 32 + x / 2) as usize], 200);
                    }
                }
            }
        }
    }

    #[test]
    fn position_anchors_the_text_box() {
        let cues = [cue(0.0, 2.0, "HI")];
        let render = |position| {
            let mut frame = test_frame(64, 48);
            frame.pts_sec = 1.0;
            let style = SubtitleStyle {
                position,
                ..SubtitleStyle::default()
            };
            overlay_subtitles_with_style(&mut frame, &cues, &style).expect("drawn")
        };
        let bottom = render(SubPosition::Bottom);
        let top = render(SubPosition::Top);
        let row = render(SubPosition::Row(10));

        assert_eq!(top.y, 4, "top margin is max(height/16, 4)");
        assert_eq!(row.y, 10);
        assert!(bottom.y > row.y, "bottom {} vs row {}", bottom.y, row.y);

        // A row past the bottom clamps so the box stays inside the frame.
        let clamped = render(SubPosition::Row(u32::MAX));
        assert_eq!(clamped.y + clamped.height, 48);
    }

    #[test]
    fn delay_shifts_the_cue_window() {
        let cues = [cue(1.0, 2.0, "HI")];
        let drawn = |pts: f64, delay: f64| {
            let mut frame = test_frame(64, 48);
            frame.pts_sec = pts;
            let style = SubtitleStyle {
                delay,
                ..SubtitleStyle::default()
            };
            overlay_subtitles_with_style(&mut frame, &cues, &style).is_some()
        };
        assert!(!drawn(0.9, 0.0));
        assert!(drawn(1.0, 0.0));
        // +200 ms shows the cue 200 ms later.
        assert!(!drawn(1.1, 0.2));
        assert!(drawn(1.2, 0.2));
        assert!(!drawn(2.2, 0.2));
        // Negative delay shows it earlier.
        assert!(drawn(0.9, -0.2));
    }

    #[test]
    fn sub_position_and_color_parse_from_cli_values() {
        assert_eq!(SubPosition::parse("bottom"), Some(SubPosition::Bottom));
        assert_eq!(SubPosition::parse("top"), Some(SubPosition::Top));
        assert_eq!(SubPosition::parse("12"), Some(SubPosition::Row(12)));
        assert_eq!(SubPosition::parse("-1"), None);
        assert_eq!(SubPosition::parse("middle"), None);

        assert_eq!(parse_hex_color("#FF8000"), Some([255, 128, 0]));
        assert_eq!(parse_hex_color("#000000"), Some([0, 0, 0]));
        assert_eq!(parse_hex_color("FF8000"), None);
        assert_eq!(parse_hex_color("#FF80"), None);
        assert_eq!(parse_hex_color("#GG8000"), None);
    }

    // -- bitmap overlay -----------------------------------------------------

    fn bitmap_cue(start: f64, end: f64, bitmap: BitmapOverlay) -> SubtitleCue {
        SubtitleCue {
            start,
            end,
            content: CueContent::Bitmap(bitmap),
            serial: 0,
        }
    }

    #[test]
    fn fully_transparent_canvas_crops_to_nothing() {
        let canvas = block(8, 4, [255, 0, 0, 0]);
        assert!(BitmapOverlay::from_canvas(&canvas, 8, 4).is_none());
        assert!(BitmapOverlay::from_canvas(&[], 0, 0).is_none());
    }

    #[test]
    fn canvas_crop_keeps_only_the_painted_area() {
        // Opaque 2x1 green block at (3, 1) on a 6x3 canvas.
        let canvas = canvas_with_block(6, 3, 3, 1, 2, 1, [0, 255, 0, 255]);
        let bmp = BitmapOverlay::from_canvas(&canvas, 6, 3).expect("painted");
        assert_eq!((bmp.width, bmp.height), (2, 1));
        assert_eq!((bmp.canvas_x, bmp.canvas_y), (3, 1));
        assert_eq!((bmp.canvas_width, bmp.canvas_height), (6, 3));
        assert_eq!(bmp.rgba.len(), 2 * 4);
    }

    #[test]
    fn bitmap_blit_changes_pixels_only_inside_the_subtitle_rect() {
        // Canvas equals the frame, opaque red block at (10, 20), 8x4.
        let canvas = canvas_with_block(64, 48, 10, 20, 8, 4, [255, 0, 0, 255]);
        let bmp = BitmapOverlay::from_canvas(&canvas, 64, 48).expect("painted");
        let mut frame = test_frame(64, 48);
        frame.pts_sec = 1.0;
        let rect = overlay(&mut frame, &[bitmap_cue(0.5, 1.5, bmp)]).expect("drawn");
        assert_eq!((rect.x, rect.y, rect.width, rect.height), (10, 20, 8, 4));

        for y in 0..48 {
            for x in 0..64 {
                let inside = (10..18).contains(&x) && (20..24).contains(&y);
                let luma = frame.y_data[(y * 64 + x) as usize];
                if inside {
                    // Red, BT.601 limited: Y = 16 + 219 * 0.299 ~= 82.
                    assert!((80..=83).contains(&luma), "red luma at ({x},{y}): {luma}");
                } else {
                    assert_eq!(luma, 128, "luma changed outside the rect at ({x},{y})");
                    assert_eq!(frame.u_data[((y / 2) * 32 + x / 2) as usize], 200);
                }
            }
        }
        // Chroma inside: Cb ~= 90, Cr ~= 240 (BT.601 limited, red).
        let cidx = ((21 / 2) * 32 + 11 / 2) as usize;
        assert!(
            (89..=91).contains(&frame.u_data[cidx]),
            "cb {}",
            frame.u_data[cidx]
        );
        assert!(
            (239..=241).contains(&frame.v_data[cidx]),
            "cr {}",
            frame.v_data[cidx]
        );
    }

    #[test]
    fn alpha_zero_leaves_the_frame_untouched() {
        // Opaque block first so the crop exists, then zero its alpha: the
        // canvas is fully transparent and must not produce an overlay.
        let canvas = block(8, 4, [255, 0, 0, 0]);
        assert!(BitmapOverlay::from_canvas(&canvas, 8, 4).is_none());

        // Even if a bitmap with zero alpha reached the blit, nothing changes.
        let bmp = BitmapOverlay {
            rgba: block(8, 4, [255, 0, 0, 0]),
            width: 8,
            height: 4,
            canvas_x: 10,
            canvas_y: 10,
            canvas_width: 64,
            canvas_height: 48,
        };
        let mut frame = test_frame(64, 48);
        frame.pts_sec = 1.0;
        assert!(overlay(&mut frame, &[bitmap_cue(0.0, 2.0, bmp)]).is_none());
        assert!(frame.y_data.iter().all(|&p| p == 128));
        assert!(frame.u_data.iter().all(|&p| p == 200));
        assert!(frame.v_data.iter().all(|&p| p == 200));
    }

    #[test]
    fn alpha_255_replaces_the_destination_pixel() {
        // Fully opaque white over the frame's grey: the result must be the
        // converted white, not a mix with the old value.
        let canvas = canvas_with_block(16, 8, 2, 2, 4, 4, [255, 255, 255, 255]);
        let bmp = BitmapOverlay::from_canvas(&canvas, 16, 8).expect("painted");
        let mut frame = test_frame(16, 8);
        frame.pts_sec = 1.0;
        overlay(&mut frame, &[bitmap_cue(0.0, 2.0, bmp)]).expect("drawn");
        // Limited-range white: Y = 235, chroma neutral.
        assert_eq!(frame.y_data[(3 * 16 + 3) as usize], 235);
        assert_eq!(frame.u_data[8 + 1], 128);
        assert_eq!(frame.v_data[8 + 1], 128);
        // Outside the rect the grey frame is untouched.
        assert_eq!(frame.y_data[0], 128);
    }

    #[test]
    fn partial_alpha_blends_towards_the_subtitle_color() {
        let half = BitmapOverlay {
            rgba: block(2, 2, [255, 255, 255, 128]),
            width: 2,
            height: 2,
            canvas_x: 0,
            canvas_y: 0,
            canvas_width: 16,
            canvas_height: 8,
        };
        let mut frame = test_frame(16, 8);
        frame.pts_sec = 1.0;
        overlay(&mut frame, &[bitmap_cue(0.0, 2.0, half)]).expect("drawn");
        let y = frame.y_data[0];
        // Halfway from 128 to 235.
        assert!((180..=183).contains(&y), "blended luma {y}");
    }

    #[test]
    fn full_screen_canvas_is_scaled_to_the_frame() {
        // 32x24 canvas drawn onto a 16x12 frame: scale 0.5.
        let canvas = canvas_with_block(32, 24, 8, 8, 4, 4, [255, 0, 0, 255]);
        let bmp = BitmapOverlay::from_canvas(&canvas, 32, 24).expect("painted");
        let mut frame = test_frame(16, 12);
        frame.pts_sec = 1.0;
        let rect = overlay(&mut frame, &[bitmap_cue(0.0, 2.0, bmp)]).expect("drawn");
        assert_eq!((rect.x, rect.y, rect.width, rect.height), (4, 4, 2, 2));
    }

    #[test]
    fn small_canvas_is_placed_bottom_centered() {
        // 4x2 canvas on a 64x48 frame: centered horizontally, at the bottom.
        let canvas = canvas_with_block(4, 2, 1, 0, 2, 1, [255, 0, 0, 255]);
        let bmp = BitmapOverlay::from_canvas(&canvas, 4, 2).expect("painted");
        let mut frame = test_frame(64, 48);
        frame.pts_sec = 1.0;
        let rect = overlay(&mut frame, &[bitmap_cue(0.0, 2.0, bmp)]).expect("drawn");
        assert_eq!((rect.x, rect.y), (30 + 1, 46));
        // Red, BT.601 limited: Y = 16 + 219 * 0.299 = 81.5, rounded.
        assert!((81..=82).contains(&frame.y_data[(46 * 64 + 31) as usize]));
    }

    #[test]
    fn full_range_and_bt709_use_the_frame_parameters() {
        // Pure red in full-range BT.709: Y = 0.2126 * 255 ~= 54,
        // Cb = 128 + 255 * -0.114572 ~= 99, Cr = 128 + 255 * 0.5 ~= 255.
        let (y, u, v) = rgb_to_yuv(255, 0, 0, 1, true);
        assert!((53..=55).contains(&(y.round() as u32)), "y {y}");
        assert!((98..=100).contains(&(u.round() as u32)), "u {u}");
        assert!(v > 254.0, "v {v}");
        // Limited-range BT.601 red: Y ~= 82, Cb ~= 90, Cr ~= 240.
        let (y, u, v) = rgb_to_yuv(255, 0, 0, 0, false);
        assert!((81..=83).contains(&(y.round() as u32)), "y {y}");
        assert!((89..=91).contains(&(u.round() as u32)), "u {u}");
        assert!((239..=241).contains(&(v.round() as u32)), "v {v}");
    }

    #[test]
    fn a_new_bitmap_ends_the_previous_one() {
        let first = BitmapOverlay::from_canvas(
            &canvas_with_block(8, 4, 0, 0, 2, 2, [255, 0, 0, 255]),
            8,
            4,
        )
        .unwrap();
        let second = BitmapOverlay::from_canvas(
            &canvas_with_block(8, 4, 4, 0, 2, 2, [0, 255, 0, 255]),
            8,
            4,
        )
        .unwrap();
        let mut cues = Vec::new();
        insert_cue(&mut cues, bitmap_cue(1.0, 4.0, first));
        insert_cue(&mut cues, bitmap_cue(2.0, 5.0, second));
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].end, 2.0, "older bitmap cue is truncated");
    }

    #[test]
    fn a_clear_ends_the_previous_bitmap_without_being_stored() {
        let bmp = BitmapOverlay::from_canvas(
            &canvas_with_block(8, 4, 0, 0, 2, 2, [255, 0, 0, 255]),
            8,
            4,
        )
        .unwrap();
        let mut cues = Vec::new();
        insert_cue(&mut cues, bitmap_cue(1.0, 4.0, bmp));
        insert_cue(
            &mut cues,
            SubtitleCue {
                start: 2.0,
                end: 2.0,
                content: CueContent::ClearBitmap,
                serial: 0,
            },
        );
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].end, 2.0);
    }
}
