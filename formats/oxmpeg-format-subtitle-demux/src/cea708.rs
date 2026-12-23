//! CEA-708 (DTVCC) caption decoder.
//!
//! CTA-708-E defines closed captions for digital television. Caption data
//! travels as `cc_data()` triplets (ATSC A/53 Part 4): a marker byte carrying
//! `cc_valid` and `cc_type`, followed by two data bytes. `cc_type` 3 starts a
//! DTVCC packet, 2 continues it, and 0/1 are the legacy EIA-608 fields.
//!
//! A DTVCC packet starts with a 2-bit sequence number and a 6-bit size code
//! (`packet_size = size_code * 2 - 1`, with size code 0 meaning 127 bytes).
//! The packet body is a sequence of service blocks; a block header packs a
//! 3-bit service number and a 5-bit block size, and service number 7 is
//! extended by a following byte holding the real 6-bit service number. Inside
//! a service, caption commands define, display, hide, clear and delete eight
//! windows, and a pen writes text into the current window.
//!
//! This decoder follows one service (service 1 by default) and outputs plain
//! text cues. A cue runs from the moment its text became visible to the
//! moment the visible text changed, so a caption stream yields one cue per
//! caption event with the duration to the next event. Colours, fonts and
//! screen positions are parsed but not represented in the text output.
//!
//! There is no FFmpeg CEA-708 decoder to translate: `libavcodec/ccaption_dec.c`
//! only decodes EIA-608 and skips the DTVCC pairs. The command semantics here
//! follow CTA-708-E as implemented by the Apache-2.0 shaka-player CEA-708
//! decoder (`lib/cea/cea708_service.js`), adapted to Rust.

/// Rows in a caption window's text memory (CTA-708-E allows 1 to 16).
const MAX_ROWS: usize = 16;
/// Columns in a caption window's text memory (42 for 16:9).
const MAX_COLS: usize = 42;
/// The service decoded when the caller does not choose one.
pub const DEFAULT_SERVICE: u8 = 1;

/// One decoded caption event.
///
/// `start` and `end` are in the caller's time base (typically milliseconds):
/// the text was visible from `start` until `end`, which is the timestamp of
/// the next caption event or of the final [`Cea708Decoder::flush`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaptionCue {
    pub start: i64,
    pub end: i64,
    pub text: String,
}

/// A cue that is currently visible but has no end yet.
struct PendingCue {
    start: i64,
    text: String,
}

/// One caption window: a text grid plus the pen that writes into it.
struct Window {
    visible: bool,
    /// Vertical anchor (0-127) used to order windows in the output.
    anchor_vertical: u8,
    /// Horizontal anchor (0-255) used to order windows in the output.
    anchor_horizontal: u8,
    row_count: usize,
    col_count: usize,
    /// NUL means "no character written here".
    rows: [[char; MAX_COLS]; MAX_ROWS],
    pen_row: usize,
    pen_col: usize,
}

impl Default for Window {
    fn default() -> Self {
        Self {
            visible: false,
            anchor_vertical: 0,
            anchor_horizontal: 0,
            row_count: 1,
            col_count: 1,
            rows: [['\0'; MAX_COLS]; MAX_ROWS],
            pen_row: 0,
            pen_col: 0,
        }
    }
}

impl Window {
    /// Write one character at the pen and advance it (`setCharacter()`).
    fn write_char(&mut self, ch: char) {
        if self.pen_row >= self.row_count
            || self.pen_col >= self.col_count
            || self.pen_row >= MAX_ROWS
            || self.pen_col >= MAX_COLS
        {
            return;
        }
        self.rows[self.pen_row][self.pen_col] = ch;
        self.pen_col += 1;
    }

    /// Erase the character before the pen and step back.
    fn backspace(&mut self) {
        if self.pen_col > 0 {
            self.pen_col -= 1;
        } else if self.pen_row > 0 {
            self.pen_row -= 1;
            self.pen_col = self.col_count.saturating_sub(1);
        } else {
            return;
        }
        if self.pen_row < MAX_ROWS && self.pen_col < MAX_COLS {
            self.rows[self.pen_row][self.pen_col] = '\0';
        }
    }

    /// Carriage return: next row, scrolling the window up on the last row.
    fn carriage_return(&mut self) {
        if self.pen_row + 1 >= self.row_count {
            self.rows.rotate_left(1);
            self.rows[MAX_ROWS - 1] = ['\0'; MAX_COLS];
            self.pen_col = 0;
        } else {
            self.pen_row += 1;
            self.pen_col = 0;
        }
    }

    /// Horizontal carriage return: erase the current row.
    fn horizontal_carriage_return(&mut self) {
        if self.pen_row < MAX_ROWS {
            self.rows[self.pen_row] = ['\0'; MAX_COLS];
        }
        self.pen_col = 0;
    }

    /// Form feed: erase the whole window and home the pen.
    fn form_feed(&mut self) {
        self.rows = [['\0'; MAX_COLS]; MAX_ROWS];
        self.pen_row = 0;
        self.pen_col = 0;
    }

    /// Erase the text but keep the window definition (`ClearWindows`).
    fn clear_memory(&mut self) {
        self.rows = [['\0'; MAX_COLS]; MAX_ROWS];
    }

    fn set_pen_location(&mut self, row: u8, col: u8) {
        self.pen_row = (row & 0x0f) as usize;
        self.pen_col = (col & 0x3f) as usize;
    }

    /// The window's text, one line per non-empty row.
    fn text(&self) -> Option<String> {
        let mut lines = Vec::new();
        for row in 0..self.row_count.min(MAX_ROWS) {
            let mut line = String::new();
            for col in 0..self.col_count.min(MAX_COLS) {
                let ch = self.rows[row][col];
                line.push(if ch == '\0' { ' ' } else { ch });
            }
            let line = line.trim_end();
            if !line.is_empty() {
                lines.push(line.to_string());
            }
        }
        if lines.is_empty() {
            None
        } else {
            Some(lines.join("\n"))
        }
    }
}

/// The eight windows of one caption service and the current window.
#[derive(Default)]
struct Service {
    windows: [Option<Window>; 8],
    current: Option<usize>,
}

impl Service {
    /// Decode one service block's commands.
    fn process_block(&mut self, block: &[u8]) {
        let mut i = 0;
        while i < block.len() {
            let code = block[i];
            i += 1;
            let consumed = match code {
                0x00..=0x1f => self.c0(code, &block[i..]),
                0x20..=0x7f => {
                    self.g0(code);
                    0
                }
                0x80..=0x9f => self.c1(code, &block[i..]),
                _ => {
                    self.g1(code);
                    0
                }
            };
            i = (i + consumed).min(block.len());
        }
    }

    fn with_current(&mut self, f: impl FnOnce(&mut Window)) {
        if let Some(n) = self.current
            && let Some(window) = self.windows[n].as_mut()
        {
            f(window);
        }
    }

    /// C0 group: writing controls. Returns the number of parameter bytes.
    fn c0(&mut self, code: u8, rest: &[u8]) -> usize {
        match code {
            0x08 => {
                self.with_current(Window::backspace);
                0
            }
            0x0c => {
                self.with_current(Window::form_feed);
                0
            }
            0x0d => {
                self.with_current(Window::carriage_return);
                0
            }
            0x0e => {
                self.with_current(Window::horizontal_carriage_return);
                0
            }
            0x10 => self.ext1(rest),
            0x18 => {
                // P16: two bytes form one character.
                let first = rest.first().copied().unwrap_or(0);
                let second = rest.get(1).copied().unwrap_or(0);
                let ch = char::from_u32((u32::from(first) << 8) | u32::from(second))
                    .unwrap_or('\u{fffd}');
                self.with_current(|window| window.write_char(ch));
                2
            }
            _ => 0,
        }
    }

    /// The byte after EXT1 selects a G2/G3 character or a C2/C3 command whose
    /// parameters are skipped. Returns the consumed byte count including the
    /// extension byte.
    fn ext1(&mut self, rest: &[u8]) -> usize {
        let Some(&ext) = rest.first() else {
            return 1;
        };
        match ext {
            0x20..=0x7f => {
                self.g2(ext);
                1
            }
            0xa0..=0xff => {
                self.g3(ext);
                1
            }
            // C2: 0x08-0x0f take 1 parameter, 0x10-0x17 take 2, 0x18-0x1f take 3.
            0x08..=0x0f => 2,
            0x10..=0x17 => 3,
            0x18..=0x1f => 4,
            // C3: 0x80-0x87 take 4 parameters, 0x88-0x8f take 5.
            0x80..=0x87 => 5,
            0x88..=0x8f => 6,
            _ => 1,
        }
    }

    /// C1 group: window and pen commands. Returns the parameter byte count.
    fn c1(&mut self, code: u8, rest: &[u8]) -> usize {
        match code {
            0x80..=0x87 => {
                let n = usize::from(code & 0x07);
                if self.windows[n].is_some() {
                    self.current = Some(n);
                }
                0
            }
            0x88 => {
                self.window_bitmap(rest, Window::clear_memory);
                1
            }
            0x89 => {
                self.window_bitmap(rest, |window| window.visible = true);
                1
            }
            0x8a => {
                self.window_bitmap(rest, |window| window.visible = false);
                1
            }
            0x8b => {
                self.window_bitmap(rest, |window| window.visible = !window.visible);
                1
            }
            0x8c => {
                self.delete_windows(rest);
                1
            }
            // Delay / delay cancel are processed immediately.
            0x8d => 1,
            0x8e => 0,
            0x8f => {
                self.reset();
                0
            }
            // SetPenAttributes, SetPenColor: styling is not represented.
            0x90 => 2,
            0x91 => 3,
            0x92 => {
                if let (Some(&row), Some(&col)) = (rest.first(), rest.get(1)) {
                    self.with_current(|window| window.set_pen_location(row, col));
                }
                2
            }
            // SetWindowAttributes: colours, justification and effects.
            0x97 => 4,
            0x98..=0x9f => {
                self.define_window(usize::from(code & 0x07), rest);
                6
            }
            _ => 0,
        }
    }

    fn window_bitmap(&mut self, rest: &[u8], mut f: impl FnMut(&mut Window)) {
        let Some(&bitmap) = rest.first() else {
            return;
        };
        for n in 0..8 {
            if bitmap & (1 << n) != 0
                && let Some(window) = self.windows[n].as_mut()
            {
                f(window);
            }
        }
    }

    fn delete_windows(&mut self, rest: &[u8]) {
        let Some(&bitmap) = rest.first() else {
            return;
        };
        for n in 0..8 {
            if bitmap & (1 << n) != 0 {
                self.windows[n] = None;
                if self.current == Some(n) {
                    self.current = None;
                }
            }
        }
    }

    fn reset(&mut self) {
        self.windows = Default::default();
        self.current = None;
    }

    /// DefineWindow: 6 parameter bytes describe size, visibility, anchors and
    /// styles. Only size and visibility matter for plain text output.
    fn define_window(&mut self, n: usize, rest: &[u8]) {
        let b1 = rest.first().copied().unwrap_or(0);
        let b2 = rest.get(1).copied().unwrap_or(0);
        let b3 = rest.get(2).copied().unwrap_or(0);
        let b4 = rest.get(3).copied().unwrap_or(0);
        let b5 = rest.get(4).copied().unwrap_or(0);
        let b6 = rest.get(5).copied().unwrap_or(0);

        let existed = self.windows[n].is_some();
        let window = self.windows[n].get_or_insert_with(Window::default);
        window.visible = b1 & 0x20 != 0;
        window.anchor_vertical = b2 & 0x7f;
        window.anchor_horizontal = b3;
        window.row_count = (usize::from(b4 & 0x0f) + 1).min(MAX_ROWS);
        window.col_count = (usize::from(b5 & 0x3f) + 1).min(MAX_COLS);
        // Pen style 0 keeps the existing pen; any other style resets it.
        if !existed || b6 & 0x07 != 0 {
            window.pen_row = 0;
            window.pen_col = 0;
        }
        self.current = Some(n);
    }

    /// G0: ASCII, except 0x7f which is a musical note.
    fn g0(&mut self, code: u8) {
        let ch = if code == 0x7f { '♪' } else { code as char };
        self.with_current(|window| window.write_char(ch));
    }

    /// G1: Latin-1.
    fn g1(&mut self, code: u8) {
        let ch = char::from_u32(u32::from(code)).unwrap_or('\u{fffd}');
        self.with_current(|window| window.write_char(ch));
    }

    /// G2: the CTA-708-E extended set; unsupported codes draw an underscore.
    fn g2(&mut self, code: u8) {
        let ch = match code {
            0x20 => ' ',
            0x21 => '\u{a0}',
            0x25 => '…',
            0x2a => 'Š',
            0x2c => 'Œ',
            0x30 => '█',
            0x31 => '‘',
            0x32 => '’',
            0x33 => '“',
            0x34 => '”',
            0x35 => '•',
            0x39 => '™',
            0x3a => 'š',
            0x3c => 'œ',
            0x3d => '℠',
            0x3f => 'Ÿ',
            0x76 => '⅛',
            0x77 => '⅜',
            0x78 => '⅝',
            0x79 => '⅞',
            0x7a => '│',
            0x7b => '┐',
            0x7c => '└',
            0x7d => '─',
            0x7e => '┘',
            0x7f => '┌',
            _ => '_',
        };
        self.with_current(|window| window.write_char(ch));
    }

    /// G3: only 0xa0 is defined, the `[CC]` logo.
    fn g3(&mut self, code: u8) {
        match code {
            0xa0 => self.with_current(|window| {
                for ch in "[CC]".chars() {
                    window.write_char(ch);
                }
            }),
            _ => self.with_current(|window| window.write_char('_')),
        }
    }

    /// The text of every visible window, ordered by screen position.
    fn visible_text(&self) -> Option<String> {
        let mut parts: Vec<(u8, u8, usize, String)> = Vec::new();
        for (index, slot) in self.windows.iter().enumerate() {
            if let Some(window) = slot
                && window.visible
                && let Some(text) = window.text()
            {
                parts.push((
                    window.anchor_vertical,
                    window.anchor_horizontal,
                    index,
                    text,
                ));
            }
        }
        parts.sort_by_key(|part| (part.0, part.1, part.2));
        let joined = parts
            .into_iter()
            .map(|part| part.3)
            .collect::<Vec<_>>()
            .join("\n");
        if joined.is_empty() {
            None
        } else {
            Some(joined)
        }
    }
}

/// Stateful CEA-708/DTVCC caption decoder for one service.
///
/// Feed it `cc_data()` triplets (or complete ATSC A/53 user data payloads)
/// with their presentation timestamp; it returns cues as the visible text
/// changes. Call [`flush`](Self::flush) at the end of the stream to close the
/// last cue.
pub struct Cea708Decoder {
    service_number: u8,
    service: Service,
    /// Bytes of the DTVCC packet being assembled.
    packet: Vec<u8>,
    /// Data bytes still expected for the current packet.
    packet_remaining: Option<usize>,
    pending: Option<PendingCue>,
}

impl Default for Cea708Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Cea708Decoder {
    pub fn new() -> Self {
        Self::with_service(DEFAULT_SERVICE)
    }

    /// Create a decoder for one CEA-708 service (1-63).
    pub fn with_service(service: u8) -> Self {
        Self {
            service_number: service,
            service: Service::default(),
            packet: Vec::new(),
            packet_remaining: None,
            pending: None,
        }
    }

    /// The caption service this decoder renders.
    pub fn service(&self) -> u8 {
        self.service_number
    }

    /// Feed one `cc_data()` triplet `[marker/valid/type, byte1, byte2]` at
    /// `pts`, returning any caption events that ended.
    pub fn push_cc_data(&mut self, cc_data: [u8; 3], pts: i64) -> Vec<CaptionCue> {
        let mut cues = Vec::new();
        let cc_valid = cc_data[0] & 0x04 != 0;
        if !cc_valid {
            return cues;
        }
        match cc_data[0] & 0x03 {
            // DTVCC packet start: the first byte is the packet header.
            3 => {
                // An unfinished packet is discarded when a new one starts.
                self.packet.clear();
                let size_code = usize::from(cc_data[1] & 0x3f);
                let packet_size = if size_code == 0 {
                    127
                } else {
                    size_code * 2 - 1
                };
                self.packet_remaining = Some(packet_size);
                self.push_packet_byte(cc_data[2], pts, &mut cues);
            }
            // DTVCC packet data: both bytes continue the packet.
            2 => {
                self.push_packet_byte(cc_data[1], pts, &mut cues);
                self.push_packet_byte(cc_data[2], pts, &mut cues);
            }
            // EIA-608 field data is not handled here.
            _ => {}
        }
        cues
    }

    /// Feed a complete ATSC A/53 Part 4 user data payload: the bytes after
    /// the `GA94` identifier, starting with `user_data_type_code` (0x03).
    ///
    /// The layout matches FFmpeg's `ff_parse_a53_cc()`: type code, a flags
    /// byte with `process_cc_data_flag` and `cc_count`, one reserved byte,
    /// `cc_count` triplets and a trailing marker byte.
    pub fn push_a53_cc_data(&mut self, payload: &[u8], pts: i64) -> Vec<CaptionCue> {
        let mut cues = Vec::new();
        if payload.len() < 4 || payload[0] != 0x03 || payload[1] & 0x40 == 0 {
            return cues;
        }
        let count = usize::from(payload[1] & 0x1f);
        // FFmpeg rejects a payload with no trailing marker byte.
        if count == 0 || count * 3 >= payload.len() - 3 {
            return cues;
        }
        for i in 0..count {
            let offset = 3 + i * 3;
            cues.extend(self.push_cc_data(
                [payload[offset], payload[offset + 1], payload[offset + 2]],
                pts,
            ));
        }
        cues
    }

    /// Append one byte to the DTVCC packet being assembled.
    fn push_packet_byte(&mut self, byte: u8, pts: i64, cues: &mut Vec<CaptionCue>) {
        let Some(remaining) = self.packet_remaining.as_mut() else {
            return;
        };
        if *remaining == 0 {
            return;
        }
        self.packet.push(byte);
        *remaining -= 1;
        if *remaining == 0 {
            self.process_packet(pts, cues);
        }
    }

    /// Parse the completed DTVCC packet's service blocks.
    fn process_packet(&mut self, pts: i64, cues: &mut Vec<CaptionCue>) {
        let packet = std::mem::take(&mut self.packet);
        self.packet_remaining = None;
        self.parse_service_blocks(&packet);
        self.update_visible(pts, cues);
    }

    fn parse_service_blocks(&mut self, packet: &[u8]) {
        let mut i = 0;
        while i < packet.len() {
            let header = packet[i];
            i += 1;
            let mut service_number = header >> 5;
            let block_size = usize::from(header & 0x1f);
            // A zero-size block is padding to the end of the packet.
            if block_size == 0 {
                break;
            }
            // Service number 7 is extended by the next byte.
            if service_number == 7 {
                let Some(&extended) = packet.get(i) else {
                    break;
                };
                service_number = extended & 0x3f;
                i += 1;
            }
            let end = (i + block_size).min(packet.len());
            if service_number == self.service_number && service_number != 0 {
                self.service.process_block(&packet[i..end]);
            }
            i = end;
        }
    }

    /// Close or open the pending cue when the visible text changed.
    fn update_visible(&mut self, pts: i64, cues: &mut Vec<CaptionCue>) {
        let text = self.service.visible_text();
        match (self.pending.take(), text) {
            (Some(pending), Some(text)) if pending.text == text => {
                self.pending = Some(pending);
            }
            (Some(pending), text) => {
                cues.push(CaptionCue {
                    start: pending.start,
                    end: pts.max(pending.start),
                    text: pending.text,
                });
                if let Some(text) = text {
                    self.pending = Some(PendingCue { start: pts, text });
                }
            }
            (None, Some(text)) => {
                self.pending = Some(PendingCue { start: pts, text });
            }
            (None, None) => {}
        }
    }

    /// Close the last cue at `end`.
    pub fn flush(&mut self, end: i64) -> Vec<CaptionCue> {
        match self.pending.take() {
            Some(pending) => vec![CaptionCue {
                start: pending.start,
                end: end.max(pending.start),
                text: pending.text,
            }],
            None => Vec::new(),
        }
    }

    /// Drop all decoding state, for a seek or a discontinuity.
    pub fn reset(&mut self) {
        self.service.reset();
        self.packet.clear();
        self.packet_remaining = None;
        self.pending = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One `cc_data()` triplet with marker bits set and data valid.
    fn triplet(cc_type: u8, byte1: u8, byte2: u8) -> [u8; 3] {
        [0xf8 | 0x04 | cc_type, byte1, byte2]
    }

    /// Split a DTVCC packet body into cc_data triplets (one packet).
    fn dtvcc_triplets(payload: &[u8]) -> Vec<[u8; 3]> {
        // Smallest size code whose packet fits the payload: 2n - 1 >= len.
        let size_code = (payload.len() + 1).div_ceil(2).clamp(1, 63);
        let packet_size = size_code * 2 - 1;
        assert!(payload.len() <= packet_size, "test payload too large");
        let mut data = payload.to_vec();
        data.resize(packet_size, 0);
        let mut out = vec![triplet(3, size_code as u8, data[0])];
        let mut i = 1;
        while i < data.len() {
            out.push(triplet(2, data[i], data[i + 1]));
            i += 2;
        }
        out
    }

    /// One service block: header (plus extended service byte if needed).
    fn service_block(service: u8, block: &[u8]) -> Vec<u8> {
        assert!(block.len() <= 0x1f);
        let mut out = Vec::new();
        if service <= 6 {
            out.push((service << 5) | block.len() as u8);
        } else {
            out.push((7 << 5) | block.len() as u8);
            out.push(service & 0x3f);
        }
        out.extend_from_slice(block);
        out
    }

    /// DefineWindow `n`: visible flag, row/column counts.
    fn define_window(n: u8, visible: bool, rows: u8, cols: u8) -> Vec<u8> {
        vec![
            0x98 + n,
            if visible { 0x20 } else { 0x00 },
            0x00,
            0x00,
            (rows - 1) & 0x0f,
            (cols - 1) & 0x3f,
            0x00,
        ]
    }

    /// Feed a whole packet body at one timestamp.
    fn feed(decoder: &mut Cea708Decoder, payload: &[u8], pts: i64) -> Vec<CaptionCue> {
        let mut cues = Vec::new();
        for cc in dtvcc_triplets(payload) {
            cues.extend(decoder.push_cc_data(cc, pts));
        }
        cues
    }

    #[test]
    fn decodes_a_pop_on_caption_with_timing() {
        let mut decoder = Cea708Decoder::new();
        let mut payload = service_block(1, &{
            let mut block = define_window(0, false, 2, 32);
            block.extend_from_slice(&[0x92, 0x00, 0x00]); // pen to (0, 0)
            block.extend_from_slice(b"Hi");
            block.extend_from_slice(&[0x89, 0x01]); // display window 0
            block
        });
        assert!(feed(&mut decoder, &payload, 0).is_empty());

        // Hiding the window ends the caption.
        payload = service_block(1, &[0x8a, 0x01]); // hide window 0
        let cues = feed(&mut decoder, &payload, 3000);
        assert_eq!(
            cues,
            vec![CaptionCue {
                start: 0,
                end: 3000,
                text: "Hi".to_string(),
            }]
        );
        assert!(decoder.flush(4000).is_empty());
    }

    #[test]
    fn cue_duration_runs_to_the_next_event() {
        let mut decoder = Cea708Decoder::new();
        let mut block = define_window(0, false, 2, 32);
        block.extend_from_slice(&[0x92, 0x00, 0x00, b'H', b'i', 0x89, 0x01]);
        feed(&mut decoder, &service_block(1, &block), 0);

        let cues = feed(&mut decoder, &service_block(1, &[0x8a, 0x01]), 1000);
        assert_eq!(cues.len(), 1);
        assert_eq!((cues[0].start, cues[0].end), (0, 1000));

        // Clear the old text, write a new one and display it again.
        let mut block = vec![0x88, 0x01]; // clear window 0
        block.extend_from_slice(&[0x92, 0x00, 0x00]);
        block.extend_from_slice(b"Bye");
        block.push(0x89);
        block.push(0x01);
        assert!(feed(&mut decoder, &service_block(1, &block), 2000).is_empty());

        let cues = decoder.flush(5000);
        assert_eq!(
            cues,
            vec![CaptionCue {
                start: 2000,
                end: 5000,
                text: "Bye".to_string(),
            }]
        );
    }

    #[test]
    fn service_blocks_are_filtered_by_service_number() {
        let mut decoder = Cea708Decoder::new();
        assert_eq!(decoder.service(), 1);

        let mut block1 = define_window(0, false, 2, 32);
        block1.extend_from_slice(b"A");
        block1.extend_from_slice(&[0x89, 0x01]);
        let mut block2 = define_window(0, false, 2, 32);
        block2.extend_from_slice(b"B");
        block2.extend_from_slice(&[0x89, 0x01]);

        let mut payload = service_block(1, &block1);
        payload.extend_from_slice(&service_block(2, &block2));
        feed(&mut decoder, &payload, 0);

        let cues = decoder.flush(100);
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].text, "A");
    }

    #[test]
    fn extended_service_number_is_decoded() {
        let mut decoder = Cea708Decoder::new();
        let mut block = define_window(0, true, 1, 10);
        block.extend_from_slice(b"X");
        feed(&mut decoder, &service_block(7, &block), 0);

        // The decoder follows service 1; service 7's text is not rendered.
        assert_eq!(decoder.flush(10), vec![]);

        let mut decoder = Cea708Decoder::with_service(7);
        let mut block = define_window(0, true, 1, 10);
        block.extend_from_slice(b"X");
        feed(&mut decoder, &service_block(7, &block), 0);
        assert_eq!(decoder.flush(10)[0].text, "X");
    }

    #[test]
    fn decodes_g0_g1_g2_and_g3_character_sets() {
        let mut decoder = Cea708Decoder::new();
        let mut block = define_window(0, true, 1, 20);
        block.extend_from_slice(&[b'A', 0x7f]); // G0 ASCII and musical note
        block.extend_from_slice(&[0xa9]); // G1 Latin-1 copyright sign
        block.extend_from_slice(&[0x10, 0x39]); // EXT1 + G2 trademark
        block.extend_from_slice(&[0x10, 0xa0]); // EXT1 + G3 [CC]
        feed(&mut decoder, &service_block(1, &block), 0);

        assert_eq!(decoder.flush(10)[0].text, "A♪©™[CC]");
    }

    /// Wrap cc_data triplets in an ATSC A/53 user data payload.
    fn a53_payload(triplets: &[[u8; 3]]) -> Vec<u8> {
        let mut payload = vec![0x03, 0x40 | triplets.len() as u8, 0xff];
        for cc in triplets {
            payload.extend_from_slice(cc);
        }
        payload.push(0xff);
        payload
    }

    #[test]
    fn a53_user_data_is_unwrapped() {
        let mut decoder = Cea708Decoder::new();
        let mut block = define_window(0, false, 2, 32);
        block.extend_from_slice(b"Hi");
        block.extend_from_slice(&[0x89, 0x01]);
        let cc_data = dtvcc_triplets(&service_block(1, &block));

        assert!(
            decoder
                .push_a53_cc_data(&a53_payload(&cc_data), 0)
                .is_empty()
        );

        let hide = dtvcc_triplets(&service_block(1, &[0x8a, 0x01]));
        let cues = decoder.push_a53_cc_data(&a53_payload(&hide), 1500);
        assert_eq!(
            cues,
            vec![CaptionCue {
                start: 0,
                end: 1500,
                text: "Hi".to_string(),
            }]
        );
    }

    #[test]
    fn malformed_input_is_ignored() {
        let mut decoder = Cea708Decoder::new();
        // Packet data without a packet start.
        assert!(decoder.push_cc_data(triplet(2, 0x00, 0x41), 0).is_empty());
        // Start a packet but stop halfway, then start another one.
        assert!(decoder.push_cc_data(triplet(3, 5, 0x00), 0).is_empty());
        assert!(decoder.push_cc_data(triplet(2, 0x00, 0x00), 0).is_empty());
        assert!(decoder.push_cc_data(triplet(3, 1, 0x00), 0).is_empty());
        // A command with missing parameters.
        assert!(feed(&mut decoder, &service_block(1, &[0x98, 0x20]), 0).is_empty());
        // A service block whose size runs past the packet.
        assert!(feed(&mut decoder, &[0x25, 0x98], 0).is_empty());
        // An A/53 payload without its trailing marker byte.
        assert!(
            decoder
                .push_a53_cc_data(&[0x03, 0x41, 0xff, 0xfe, 0x00, 0x00], 0)
                .is_empty()
        );
    }
}
