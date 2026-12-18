//! Text subtitle rendering for the player.
//!
//! Subtitles are decoded into [`SubtitleCue`]s and drawn directly into the
//! decoded YUV frame before it is uploaded to the GPU. There is no font crate
//! in the workspace, so the text uses a built-in 5x7 bitmap font scaled to the
//! frame height; the glyphs are solid luma on a dark box.
//!
//! A subset of ASS override tags is honoured: `\an` alignment, `\pos(x,y)`
//! placement, `\c`/`\1c` primary colour and `\fs` size. Other tags (`\b`,
//! `\i`, `\fn`, ...) are ignored gracefully, and a cue without tags renders
//! exactly as before.

use crate::VideoFrame;

/// One decoded subtitle cue, with times in seconds on the playback timeline.
#[derive(Debug, Clone)]
pub struct SubtitleCue {
    pub start: f64,
    pub end: f64,
    pub text: String,
    /// Playback serial the cue was decoded under (see `seek`).
    pub serial: u64,
}

/// Subset of ASS override tags understood by the overlay.
///
/// The defaults reproduce the pre-tag look exactly: bottom-centre placement at
/// the frame-derived scale, white-ish text on a dark box.
#[derive(Debug, Clone, Copy, PartialEq)]
struct AssStyle {
    /// Numpad alignment (`\an`), 1-9; 2 is bottom-centre.
    alignment: u8,
    /// `\pos(x,y)` in frame pixels; the alignment point is placed here.
    pos: Option<(i32, i32)>,
    /// Primary colour (`\c`/`\1c`) as RGB.
    color: Option<(u8, u8, u8)>,
    /// `\fs` size in ASS points; `None` keeps the frame-derived scale.
    font_size: Option<f32>,
}

impl Default for AssStyle {
    fn default() -> Self {
        Self {
            alignment: 2,
            pos: None,
            color: None,
            font_size: None,
        }
    }
}

/// ASS font size that maps to the frame-derived bitmap scale.
const DEFAULT_ASS_FONT_SIZE: f32 = 20.0;

/// Horizontal alignment derived from the numpad `\an` value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HAlign {
    Left,
    Center,
    Right,
}

/// Vertical alignment derived from the numpad `\an` value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VAlign {
    Bottom,
    Middle,
    Top,
}

/// YUV colour for one glyph pixel; chroma is neutral for the default style.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Pen {
    y: u8,
    u: u8,
    v: u8,
}

impl Pen {
    fn default_text(full_range: bool) -> Self {
        Self {
            y: if full_range { 255 } else { 235 },
            u: 128,
            v: 128,
        }
    }

    /// Convert ASS RGB to the frame's YUV space (BT.601 coefficients).
    fn from_rgb((r, g, b): (u8, u8, u8), full_range: bool) -> Self {
        let (r, g, b) = (r as f32, g as f32, b as f32);
        let (y, u, v) = if full_range {
            (
                0.299 * r + 0.587 * g + 0.114 * b,
                128.0 - 0.169 * r - 0.331 * g + 0.5 * b,
                128.0 + 0.5 * r - 0.419 * g - 0.081 * b,
            )
        } else {
            (
                16.0 + 0.257 * r + 0.504 * g + 0.098 * b,
                128.0 - 0.148 * r - 0.291 * g + 0.439 * b,
                128.0 + 0.439 * r - 0.368 * g - 0.071 * b,
            )
        };
        Self {
            y: clamp_u8(y),
            u: clamp_u8(u),
            v: clamp_u8(v),
        }
    }
}

fn clamp_u8(value: f32) -> u8 {
    value.round().clamp(0.0, 255.0) as u8
}

/// Collect the ASS override tags from the `{...}` blocks of a raw cue.
fn parse_ass_style(raw: &str) -> AssStyle {
    let mut style = AssStyle::default();
    let mut rest = raw;
    while let Some(open) = rest.find('{') {
        let after = &rest[open + 1..];
        let Some(close) = after.find('}') else { break };
        apply_override_block(&after[..close], &mut style);
        rest = &after[close + 1..];
    }
    style
}

/// Apply one `{...}` block; tags accumulate left to right, `\r` resets them.
fn apply_override_block(block: &str, style: &mut AssStyle) {
    for tag in block.split('\\').filter(|tag| !tag.is_empty()) {
        if let Some(value) = tag.strip_prefix("an") {
            if let Ok(alignment) = value.trim().parse::<u8>()
                && (1..=9).contains(&alignment)
            {
                style.alignment = alignment;
            }
        } else if let Some(value) = tag.strip_prefix("pos(") {
            if let Some((x, y)) = value.strip_suffix(')').and_then(parse_pair) {
                style.pos = Some((x, y));
            }
        } else if let Some(value) = tag.strip_prefix("fs") {
            if let Ok(size) = value.trim().parse::<f32>()
                && size > 0.0
                && size.is_finite()
            {
                style.font_size = Some(size);
            }
        } else if let Some(value) = tag.strip_prefix("1c").or_else(|| tag.strip_prefix("c")) {
            // `\c` with no colour resets to the style default.
            style.color = parse_ass_color(value);
        } else if tag == "r" {
            *style = AssStyle::default();
        }
        // \b, \i, \fn, \fscx, \alpha, \clip, ... are intentionally ignored.
    }
}

fn parse_pair(inner: &str) -> Option<(i32, i32)> {
    let (x, y) = inner.split_once(',')?;
    let x = x.trim().parse::<f32>().ok()?;
    let y = y.trim().parse::<f32>().ok()?;
    if !x.is_finite() || !y.is_finite() {
        return None;
    }
    Some((x.round() as i32, y.round() as i32))
}

/// Parse an ASS colour value (`&HBBGGRR&`, alpha byte optional) to RGB.
fn parse_ass_color(value: &str) -> Option<(u8, u8, u8)> {
    let value = value.trim();
    let value = value
        .strip_prefix("&H")
        .or_else(|| value.strip_prefix("&h"))?;
    let hex = value.split('&').next().unwrap_or(value).trim();
    if hex.is_empty() || hex.len() > 8 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let packed = u32::from_str_radix(hex, 16).ok()?;
    // ASS packs &HAABBGGRR: the lowest byte is red.
    Some((
        (packed & 0xFF) as u8,
        ((packed >> 8) & 0xFF) as u8,
        ((packed >> 16) & 0xFF) as u8,
    ))
}

/// Bounding box of the rendered text, in luma pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextBox {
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

/// Draw every cue active at `frame.pts_sec` over the frame, returning the text
/// box when something was drawn.
pub fn overlay_subtitles(frame: &mut VideoFrame, cues: &[SubtitleCue]) -> Option<TextBox> {
    let (text, style) = active_text(cues, frame.pts_sec);
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    if lines.is_empty() {
        return None;
    }
    draw_lines(frame, &lines, style)
}

/// Concatenate the text of all cues covering `pts` (end exclusive), together
/// with the style of the first active cue.
fn active_text(cues: &[SubtitleCue], pts: f64) -> (String, AssStyle) {
    let mut out = String::new();
    let mut style = AssStyle::default();
    let mut have_style = false;
    for cue in cues {
        if pts < cue.start || pts >= cue.end {
            continue;
        }
        let text = clean_cue_text(&cue.text);
        let text = text.trim();
        if text.is_empty() {
            continue;
        }
        if !have_style {
            style = parse_ass_style(&cue.text);
            have_style = true;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(text);
    }
    (out, style)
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

/// Lay out and draw the lines, honouring the parsed ASS style.
fn draw_lines(frame: &mut VideoFrame, lines: &[&str], style: AssStyle) -> Option<TextBox> {
    let width = frame.width;
    let height = frame.height;
    if width == 0 || height == 0 {
        return None;
    }

    let base_scale = (height / 180).clamp(1, 6);
    let scale = match style.font_size {
        Some(size) => ((base_scale as f32) * (size / DEFAULT_ASS_FONT_SIZE))
            .round()
            .clamp(1.0, 24.0) as u32,
        None => base_scale,
    };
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
    let (box_x, box_y) = place_box(width, height, box_w, box_h, style);

    let full_range = frame.full_range != 0;
    let bg = if full_range { 0 } else { 16 };
    let pen = match style.color {
        Some(rgb) => Pen::from_rgb(rgb, full_range),
        None => Pen::default_text(full_range),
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
            draw_glyph(frame, ch, x, y, scale, pen);
            x = x.saturating_add(advance);
        }
        y = y.saturating_add(line_h);
    }

    Some(TextBox {
        x: box_x,
        y: box_y,
        width: box_w,
        height: box_h,
    })
}

/// Top-left corner of the text box for the style's alignment and `\pos`.
///
/// Without `\pos` the box is inset from the matching frame edge by the same
/// margin the default bottom-centre layout always used. With `\pos` the
/// alignment point (e.g. top-centre for `\an8`) is placed on the given pixel.
fn place_box(frame_w: u32, frame_h: u32, box_w: u32, box_h: u32, style: AssStyle) -> (u32, u32) {
    let margin = (frame_h / 16).max(4);
    let (h_align, v_align) = alignment_parts(style.alignment);

    if let Some((px, py)) = style.pos {
        let x = match h_align {
            HAlign::Left => px,
            HAlign::Center => px - box_w as i32 / 2,
            HAlign::Right => px - box_w as i32,
        };
        let y = match v_align {
            VAlign::Bottom => py - box_h as i32,
            VAlign::Middle => py - box_h as i32 / 2,
            VAlign::Top => py,
        };
        return (clamp_axis(x, frame_w, box_w), clamp_axis(y, frame_h, box_h));
    }

    let x = match h_align {
        HAlign::Left => margin.min(frame_w.saturating_sub(box_w)),
        HAlign::Center => frame_w.saturating_sub(box_w) / 2,
        HAlign::Right => frame_w.saturating_sub(box_w).saturating_sub(margin),
    };
    let y = match v_align {
        VAlign::Top => margin.min(frame_h.saturating_sub(box_h)),
        VAlign::Middle => frame_h.saturating_sub(box_h) / 2,
        VAlign::Bottom => frame_h.saturating_sub(box_h.saturating_add(margin)),
    };
    (x, y)
}

fn clamp_axis(value: i32, frame_len: u32, box_len: u32) -> u32 {
    let max = frame_len.saturating_sub(box_len) as i32;
    value.clamp(0, max.max(0)) as u32
}

/// Numpad alignment: 1-3 bottom, 4-6 middle, 7-9 top; 1/4/7 left, 2/5/8
/// centre, 3/6/9 right.
fn alignment_parts(alignment: u8) -> (HAlign, VAlign) {
    let alignment = alignment.clamp(1, 9);
    let h = match (alignment - 1) % 3 {
        0 => HAlign::Left,
        1 => HAlign::Center,
        _ => HAlign::Right,
    };
    let v = match (alignment - 1) / 3 {
        0 => VAlign::Bottom,
        1 => VAlign::Middle,
        _ => VAlign::Top,
    };
    (h, v)
}

/// Fill the same rectangle in luma and both chroma planes (chroma neutral).
fn fill_yuv_rect(frame: &mut VideoFrame, rect: Rect, luma: u8) {
    fill_yuv_rect_colored(frame, rect, luma, 128, 128);
}

/// Fill the rectangle in luma and chroma; chroma is subsampled 2x2 to match
/// the planes and stays neutral for the default monochrome style.
fn fill_yuv_rect_colored(frame: &mut VideoFrame, rect: Rect, y: u8, u: u8, v: u8) {
    let (width, height) = (frame.width, frame.height);
    fill_plane(&mut frame.y_data, width, height, rect, y);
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

fn draw_glyph(frame: &mut VideoFrame, ch: char, x: u32, y: u32, scale: u32, pen: Pen) {
    let rows = glyph(ch);
    for (row, bits) in rows.iter().enumerate() {
        for col in 0..5u32 {
            if bits & (0x10 >> col) != 0 {
                fill_yuv_rect_colored(
                    frame,
                    Rect {
                        x: x + col * scale,
                        y: y + row as u32 * scale,
                        w: scale,
                        h: scale,
                    },
                    pen.y,
                    pen.u,
                    pen.v,
                );
            }
        }
    }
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
            text: text.to_string(),
            serial: 0,
        }
    }

    #[test]
    fn timing_window_gates_the_overlay() {
        let cues = [cue(0.5, 1.5, "HI")];

        let mut before = test_frame(64, 48);
        before.pts_sec = 0.4;
        assert!(overlay_subtitles(&mut before, &cues).is_none());
        assert!(before.y_data.iter().all(|&p| p == 128), "before window");
        assert!(before.u_data.iter().all(|&p| p == 200), "before window");

        let mut during = test_frame(64, 48);
        during.pts_sec = 1.0;
        assert!(overlay_subtitles(&mut during, &cues).is_some());

        let mut after = test_frame(64, 48);
        after.pts_sec = 1.5; // end is exclusive
        assert!(overlay_subtitles(&mut after, &cues).is_none());
        assert!(after.y_data.iter().all(|&p| p == 128), "after window");
    }

    #[test]
    fn overlay_changes_pixels_only_inside_the_text_box() {
        let mut frame = test_frame(64, 48);
        frame.pts_sec = 1.0;
        let bbox = overlay_subtitles(&mut frame, &[cue(0.5, 1.5, "HI")]).expect("active cue");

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
        let bbox = overlay_subtitles(&mut frame, &cues).expect("two active cues");
        // Two lines are taller than one.
        let single = {
            let mut f = test_frame(128, 96);
            f.pts_sec = 1.0;
            overlay_subtitles(&mut f, &[cue(1.0, 3.0, "SECOND")]).unwrap()
        };
        assert!(bbox.height > single.height);
    }

    #[test]
    fn empty_text_draws_nothing() {
        let mut frame = test_frame(64, 48);
        frame.pts_sec = 1.0;
        assert!(overlay_subtitles(&mut frame, &[cue(0.5, 1.5, "   ")]).is_none());
        assert!(overlay_subtitles(&mut frame, &[]).is_none());
    }

    fn render(text: &str) -> (VideoFrame, TextBox) {
        let mut frame = test_frame(128, 96);
        frame.pts_sec = 1.0;
        let bbox = overlay_subtitles(&mut frame, &[cue(0.0, 2.0, text)]).expect("active cue");
        (frame, bbox)
    }

    #[test]
    fn ass_tags_are_parsed_and_unknown_tags_ignored() {
        let style = parse_ass_style("{\\an8\\c&H0000FF&\\fs30\\b1\\i1\\fnArial}HI");
        assert_eq!(style.alignment, 8);
        assert_eq!(style.color, Some((255, 0, 0)));
        assert!((style.font_size.expect("size") - 30.0).abs() < f32::EPSILON);
        assert_eq!(style.pos, None);
        // Bold, italic and font-name tags leave the style untouched.
        assert_eq!(
            parse_ass_style("{\\b1\\i1\\fnArial}HI"),
            AssStyle::default()
        );
        // \pos and \1c are honoured too.
        let style = parse_ass_style("{\\an7\\pos(10,5)\\1c&H00FF00&}HI");
        assert_eq!(style.pos, Some((10, 5)));
        assert_eq!(style.color, Some((0, 255, 0)));
    }

    #[test]
    fn an8_moves_the_overlay_to_the_top() {
        let (_, top) = render("{\\an8}TOP");
        let (_, default) = render("TOP");
        assert!(top.y < 48, "an8 should sit in the top half: {top:?}");
        assert!(
            default.y > 48,
            "the default should sit at the bottom: {default:?}"
        );
    }

    #[test]
    fn color_tag_changes_the_drawn_luma() {
        let (plain, _) = render("HI");
        let (colored, _) = render("{\\c&H0000FF&}HI");
        assert_ne!(plain.y_data, colored.y_data, "colour should change pixels");
        // The default glyph luma is 235; ASS red maps to a much darker luma.
        assert!(plain.y_data.contains(&235));
        assert!(
            colored
                .y_data
                .iter()
                .any(|&p| p != 128 && p != 16 && p != 235),
            "no recoloured glyph pixels"
        );
    }

    #[test]
    fn pos_overrides_the_default_position() {
        let (_, placed) = render("{\\an7\\pos(10,5)}HI");
        assert_eq!((placed.x, placed.y), (10, 5));
        let (_, default) = render("HI");
        assert_ne!((default.x, default.y), (10, 5));
        assert!(default.y > placed.y);
    }

    #[test]
    fn fs_scales_the_bitmap_font() {
        let (_, normal) = render("HI");
        let (_, big) = render("{\\fs40}HI");
        assert!(big.height > normal.height, "fs40 should be taller");
        assert!(big.width > normal.width, "fs40 should be wider");
        // Sizes at or below the base never shrink below one pixel of scale.
        let (_, small) = render("{\\fs10}HI");
        assert!(small.height <= normal.height);
    }
}
