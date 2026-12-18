//! Text subtitle rendering for the player.
//!
//! Subtitles are decoded into [`SubtitleCue`]s and drawn directly into the
//! decoded YUV frame before it is uploaded to the GPU. There is no font crate
//! in the workspace, so the text uses a built-in 5x7 bitmap font scaled to the
//! frame height; the glyphs are solid luma on a dark box.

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
    let text = active_text(cues, frame.pts_sec);
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    if lines.is_empty() {
        return None;
    }
    draw_lines(frame, &lines)
}

/// Concatenate the text of all cues covering `pts` (end exclusive).
fn active_text(cues: &[SubtitleCue], pts: f64) -> String {
    let mut out = String::new();
    for cue in cues {
        if pts < cue.start || pts >= cue.end {
            continue;
        }
        let text = clean_cue_text(&cue.text);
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

/// Lay out and draw the lines, bottom-centered.
fn draw_lines(frame: &mut VideoFrame, lines: &[&str]) -> Option<TextBox> {
    let width = frame.width;
    let height = frame.height;
    if width == 0 || height == 0 {
        return None;
    }

    let scale = (height / 180).clamp(1, 6);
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
    let box_y = height.saturating_sub(box_h.saturating_add(margin));

    let (bg, fg) = if frame.full_range != 0 {
        (0u8, 255u8)
    } else {
        (16u8, 235u8)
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

    Some(TextBox {
        x: box_x,
        y: box_y,
        width: box_w,
        height: box_h,
    })
}

/// Fill the same rectangle in luma and both chroma planes (chroma neutral).
fn fill_yuv_rect(frame: &mut VideoFrame, rect: Rect, luma: u8) {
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
    fill_plane(&mut frame.u_data, cw, ch, chroma, 128);
    fill_plane(&mut frame.v_data, cw, ch, chroma, 128);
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

fn draw_glyph(frame: &mut VideoFrame, ch: char, x: u32, y: u32, scale: u32, luma: u8) {
    let rows = glyph(ch);
    for (row, bits) in rows.iter().enumerate() {
        for col in 0..5u32 {
            if bits & (0x10 >> col) != 0 {
                fill_yuv_rect(
                    frame,
                    Rect {
                        x: x + col * scale,
                        y: y + row as u32 * scale,
                        w: scale,
                        h: scale,
                    },
                    luma,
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
}
