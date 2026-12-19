//! Minimal EIA-608 caption text decoder.
//!
//! Follows the text handling of FFmpeg's `libavcodec/ccaption_dec.c`: the
//! 15x32 caption screen, the pop-on / paint-on / roll-up / text modes, PAC
//! positioning and the basic and extended character sets. Colour and font
//! attributes are parsed but not represented - the output is plain text, one
//! line per used screen row.
//!
//! SCC demuxing normally hands the raw caption triples to the EIA-608
//! decoder. oxmpeg has no such decoder, so the SCC demuxer runs this one and
//! exposes the decoded text as SubRip packets.

const SCREEN_ROWS: usize = 15;
const SCREEN_COLUMNS: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    PopOn,
    PaintOn,
    RollUp,
    Text,
}

#[derive(Clone, Copy)]
enum Charset {
    BasicAmerican,
    SpecialAmerican,
    ExtendedSpanishFrench,
    ExtendedPortugueseGermanDanish,
}

/// One 15x32 caption screen; row 15 only exists because `roll_up()` shifts
/// rows one past the cursor row, like FFmpeg's `Screen`.
#[derive(Clone, Copy)]
struct Screen {
    characters: [[char; SCREEN_COLUMNS + 1]; SCREEN_ROWS + 1],
    row_used: u16,
}

impl Screen {
    const fn new() -> Self {
        Self {
            characters: [['\0'; SCREEN_COLUMNS + 1]; SCREEN_ROWS + 1],
            row_used: 0,
        }
    }

    fn clear(&mut self) {
        *self = Self::new();
    }

    fn has_row(&self, row: usize) -> bool {
        self.row_used & (1 << row) != 0
    }

    fn mark_row(&mut self, row: usize) {
        self.row_used |= 1 << row;
    }

    fn unmark_row(&mut self, row: usize) {
        self.row_used &= !(1 << row);
    }
}

/// The display command that ended a caption interval.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum FlushKind {
    /// Erase display memory: nothing is displayed afterwards.
    EraseDisplay,
    /// End of caption: the loaded pop-on caption is displayed.
    EndOfCaption,
    /// Carriage return: the roll-up window scrolls and stays displayed.
    CarriageReturn,
}

/// What one processed caption pair did.
pub(crate) enum Step {
    /// Nothing visible (mode change, attribute, ignored command).
    Nothing,
    /// Text was written to the displayed screen (paint-on / roll-up modes).
    WroteActive,
    /// A display command was handled. `captured` is the text that was on
    /// screen before the command's screen operation (if any).
    Flushed {
        kind: FlushKind,
        captured: Option<String>,
    },
}

/// Stateful EIA-608 decoder for one caption stream.
pub(crate) struct Cea608Decoder {
    screens: [Screen; 2],
    active: usize,
    mode: Mode,
    rollup: usize,
    cursor_row: usize,
    cursor_column: usize,
    prev_cmd: (u8, u8),
}

impl Cea608Decoder {
    pub(crate) fn new() -> Self {
        Self {
            screens: [Screen::new(); 2],
            active: 0,
            mode: Mode::PopOn,
            rollup: 0,
            cursor_row: 0,
            cursor_column: 0,
            prev_cmd: (0, 0),
        }
    }

    /// The screen new text goes to (`get_writing_screen()`).
    fn writing_screen(&self) -> usize {
        match self.mode {
            Mode::PopOn => 1 - self.active,
            Mode::PaintOn | Mode::RollUp | Mode::Text => self.active,
        }
    }

    /// Feed one caption pair (raw bytes, parity bit included).
    ///
    /// Mirrors `validate_cc_data_pair()` (odd parity) followed by
    /// `process_cc608()`.
    pub(crate) fn process(&mut self, hi: u8, lo: u8) -> Step {
        // Even parity on the low byte drops the pair; on the high byte the
        // byte becomes 0x7f.
        if lo.count_ones().is_multiple_of(2) {
            return Step::Nothing;
        }
        let hi = if hi.count_ones().is_multiple_of(2) {
            0x7f
        } else {
            hi
        } & 0x7f;
        let lo = lo & 0x7f;

        // Repeated commands are transmitted twice; ignore the copy.
        if (hi, lo) == self.prev_cmd {
            return Step::Nothing;
        }
        self.prev_cmd = (hi, lo);

        if (hi == 0x10 && (0x40..=0x5f).contains(&lo))
            || ((0x11..=0x17).contains(&hi) && (0x40..=0x7f).contains(&lo))
        {
            self.handle_pac(hi, lo);
            self.active_write()
        } else if (hi == 0x11 && (0x20..=0x2f).contains(&lo))
            || (hi == 0x17 && (0x2e..=0x2f).contains(&lo))
        {
            // Text attribute: FFmpeg drops a space at the cursor.
            self.mark_cursor_row();
            self.write_char(' ');
            self.active_write()
        } else if hi == 0x10 && (0x20..=0x2f).contains(&lo) {
            // Background attribute: parsed, not represented.
            Step::Nothing
        } else if hi == 0x14 || hi == 0x15 || hi == 0x1c {
            self.command(lo)
        } else if (0x11..=0x13).contains(&hi) {
            self.special_char(hi, lo);
            self.active_write()
        } else if hi >= 0x20 {
            self.standard_chars(hi, lo);
            // Standard characters are never deduplicated.
            self.prev_cmd = (0, 0);
            self.active_write()
        } else if hi == 0x17 && (0x21..=0x23).contains(&lo) {
            // Tab offsets.
            self.mark_cursor_row();
            for _ in 0..lo - 0x20 {
                self.write_char(' ');
            }
            self.active_write()
        } else {
            Step::Nothing
        }
    }

    /// Report a write when it landed on the displayed screen.
    fn active_write(&self) -> Step {
        if self.writing_screen() == self.active {
            Step::WroteActive
        } else {
            Step::Nothing
        }
    }

    /// Write one character at the cursor (`write_char()`).
    fn write_char(&mut self, ch: char) {
        let row = self.cursor_row;
        let column = self.cursor_column;
        let screen = &mut self.screens[self.writing_screen()];
        if column < SCREEN_COLUMNS {
            screen.characters[row][column] = ch;
            if ch != '\0' {
                self.cursor_column += 1;
            }
        } else if column == SCREEN_COLUMNS && ch == '\0' {
            // The extra slot only exists for the terminating NUL.
            screen.characters[row][column] = ch;
        }
    }

    /// `SET_FLAG(screen->row_used, cursor_row)` before a visible write.
    fn mark_cursor_row(&mut self) {
        let row = self.cursor_row;
        let writing = self.writing_screen();
        self.screens[writing].mark_row(row);
    }

    /// `handle_char()` for the standard character set.
    fn standard_chars(&mut self, hi: u8, lo: u8) {
        self.mark_cursor_row();
        self.write_char(map_charset(Charset::BasicAmerican, hi));
        if lo != 0 {
            self.write_char(map_charset(Charset::BasicAmerican, lo));
        }
        self.write_char('\0');
    }

    /// `handle_char()` for the special/extended character sets.
    fn special_char(&mut self, hi: u8, lo: u8) {
        let charset = match hi {
            0x11 => Charset::SpecialAmerican,
            0x12 => {
                self.cursor_column = self.cursor_column.saturating_sub(1);
                Charset::ExtendedSpanishFrench
            }
            0x13 => {
                self.cursor_column = self.cursor_column.saturating_sub(1);
                Charset::ExtendedPortugueseGermanDanish
            }
            _ => Charset::BasicAmerican,
        };
        self.mark_cursor_row();
        self.write_char(map_charset(charset, lo));
        self.write_char('\0');
    }

    /// `handle_pac()`: cursor position plus indent.
    fn handle_pac(&mut self, hi: u8, lo: u8) {
        // 1-based caption row for each (hi, lo high bit) combination.
        const ROW_MAP: [i8; 16] = [11, -1, 1, 2, 3, 4, 12, 13, 14, 15, 5, 6, 7, 8, 9, 10];
        let index = (((hi as usize) << 1) & 0x0e) | (((lo as usize) >> 5) & 0x01);
        if ROW_MAP[index] <= 0 {
            return;
        }
        let lo = lo & 0x1f;
        self.cursor_row = (ROW_MAP[index] - 1) as usize;
        self.cursor_column = 0;
        // pac2_attribs[lo].indent: 0 for the first 18 entries, then 4 per
        // pair of entries (8, 12, ... 28).
        let indent = if (lo as usize) < 18 {
            0
        } else {
            ((lo as usize - 16) / 2) * 4
        };
        for _ in 0..indent {
            self.write_char(' ');
        }
    }

    /// The `0x14`/`0x15`/`0x1c` command group.
    fn command(&mut self, lo: u8) -> Step {
        match lo {
            0x20 => {
                // Resume caption loading (pop-on).
                self.mode = Mode::PopOn;
                Step::Nothing
            }
            0x24 => {
                // Delete to end of row.
                self.write_char('\0');
                Step::Nothing
            }
            0x25..=0x27 => {
                // Roll-up, 2/3/4 rows.
                self.rollup = (lo - 0x23) as usize;
                self.mode = Mode::RollUp;
                Step::Nothing
            }
            0x29 => {
                // Resume direct captioning (paint-on).
                self.mode = Mode::PaintOn;
                Step::Nothing
            }
            0x2b => {
                // Resume text display.
                self.mode = Mode::Text;
                Step::Nothing
            }
            0x2c => self.erase_display(),
            0x2d => self.carriage_return(),
            // Erase buffered memory: FFmpeg only does this in realtime mode,
            // where the inactive screen is not the buffering screen.
            0x2e => Step::Nothing,
            0x2f => self.end_of_caption(),
            _ => Step::Nothing,
        }
    }

    /// `handle_edm()`: capture and wipe the displayed screen.
    fn erase_display(&mut self) -> Step {
        let captured = self.capture();
        self.screens[self.active].clear();
        Step::Flushed {
            kind: FlushKind::EraseDisplay,
            captured,
        }
    }

    /// `handle_eoc()`: capture the displayed caption, then show the one that
    /// was being loaded.
    fn end_of_caption(&mut self) -> Step {
        let captured = self.capture();
        self.active = 1 - self.active;
        self.cursor_column = 0;
        Step::Flushed {
            kind: FlushKind::EndOfCaption,
            captured,
        }
    }

    /// Carriage return in roll-up mode: capture, then roll the window up.
    fn carriage_return(&mut self) -> Step {
        let captured = self.capture();
        self.roll_up();
        self.cursor_column = 0;
        Step::Flushed {
            kind: FlushKind::CarriageReturn,
            captured,
        }
    }

    /// `roll_up()`: keep the last `rollup` rows and shift them up one row.
    fn roll_up(&mut self) {
        if self.mode == Mode::Text {
            return;
        }
        let cursor_row = self.cursor_row;
        let keep_lines = (cursor_row + 1).min(self.rollup);
        let writing = self.writing_screen();
        let screen = &mut self.screens[writing];
        for row in 0..SCREEN_ROWS {
            // C: i > cursor_row - keep_lines, signed arithmetic (a cursor
            // row near the top yields a negative bound).
            if (row as i64) > cursor_row as i64 - keep_lines as i64 && row <= cursor_row {
                continue;
            }
            screen.unmark_row(row);
        }
        for i in 0..keep_lines {
            if screen.row_used == 0 {
                break;
            }
            let row = cursor_row - keep_lines + i + 1;
            screen.characters[row] = screen.characters[row + 1];
            if screen.has_row(row + 1) {
                screen.mark_row(row);
            }
        }
        screen.unmark_row(cursor_row);
    }

    /// Render the displayed screen as plain text, one line per used row.
    ///
    /// The ASS-specific parts of FFmpeg's `capture_screen()` (position,
    /// colour and font tags) are dropped; leading spaces common to every row
    /// are removed and trailing spaces are trimmed.
    pub(crate) fn capture(&self) -> Option<String> {
        let screen = &self.screens[self.active];
        if screen.row_used == 0 {
            return None;
        }
        // Common left indent.
        let mut tab = usize::MAX;
        for row in 0..SCREEN_ROWS {
            if !screen.has_row(row) {
                continue;
            }
            let chars = &screen.characters[row];
            let mut j = 0;
            while j < SCREEN_COLUMNS && chars[j] == ' ' {
                j += 1;
            }
            tab = tab.min(j);
        }
        if tab == usize::MAX {
            tab = 0;
        }

        let mut lines = Vec::new();
        for row in 0..SCREEN_ROWS {
            if !screen.has_row(row) {
                continue;
            }
            let chars = &screen.characters[row];
            let mut j = 0;
            while j < SCREEN_COLUMNS && chars[j] == ' ' && j < tab {
                j += 1;
            }
            let mut text = String::new();
            while j <= SCREEN_COLUMNS && chars[j] != '\0' {
                text.push(chars[j]);
                j += 1;
            }
            lines.push(text.trim_end().to_string());
        }
        while lines.last().is_some_and(String::is_empty) {
            lines.pop();
        }
        if lines.is_empty() {
            None
        } else {
            Some(lines.join("\n"))
        }
    }
}

/// The `charset_overrides` table: map a 7-bit code to its display character
/// for one of the four EIA-608 character sets.
fn map_charset(charset: Charset, code: u8) -> char {
    match charset {
        Charset::BasicAmerican => match code {
            0x27 => '\u{2019}',
            0x2a => '\u{e1}',
            0x5c => '\u{e9}',
            0x5e => '\u{ed}',
            0x5f => '\u{f3}',
            0x60 => '\u{fa}',
            0x7b => '\u{e7}',
            0x7c => '\u{f7}',
            0x7d => '\u{d1}',
            0x7e => '\u{f1}',
            0x7f => '\u{2588}',
            _ => code as char,
        },
        Charset::SpecialAmerican => match code {
            0x30 => '\u{ae}',
            0x31 => '\u{b0}',
            0x32 => '\u{bd}',
            0x33 => '\u{bf}',
            0x34 => '\u{2122}',
            0x35 => '\u{a2}',
            0x36 => '\u{a3}',
            0x37 => '\u{266a}',
            0x38 => '\u{e0}',
            0x39 => '\u{a0}',
            0x3a => '\u{e8}',
            0x3b => '\u{e2}',
            0x3c => '\u{ea}',
            0x3d => '\u{ee}',
            0x3e => '\u{f4}',
            0x3f => '\u{fb}',
            _ => code as char,
        },
        Charset::ExtendedSpanishFrench => match code {
            0x20 => '\u{c1}',
            0x21 => '\u{c9}',
            0x22 => '\u{d3}',
            0x23 => '\u{da}',
            0x24 => '\u{dc}',
            0x25 => '\u{fc}',
            0x26 => '\u{2018}',
            0x27 => '\u{a1}',
            0x28 => '*',
            0x29 => '\'',
            0x2a => '\u{2014}',
            0x2b => '\u{a9}',
            0x2c => '\u{2120}',
            0x2d => '\u{2022}',
            0x2e => '\u{201c}',
            0x2f => '\u{201d}',
            0x30 => '\u{c0}',
            0x31 => '\u{c2}',
            0x32 => '\u{c7}',
            0x33 => '\u{c8}',
            0x34 => '\u{ca}',
            0x35 => '\u{cb}',
            0x36 => '\u{eb}',
            0x37 => '\u{ce}',
            0x38 => '\u{cf}',
            0x39 => '\u{ef}',
            0x3a => '\u{d4}',
            0x3b => '\u{d9}',
            0x3c => '\u{f9}',
            0x3d => '\u{db}',
            0x3e => '\u{ab}',
            0x3f => '\u{bb}',
            _ => code as char,
        },
        Charset::ExtendedPortugueseGermanDanish => match code {
            0x20 => '\u{c3}',
            0x21 => '\u{e3}',
            0x22 => '\u{cd}',
            0x23 => '\u{cc}',
            0x24 => '\u{ec}',
            0x25 => '\u{d2}',
            0x26 => '\u{f2}',
            0x27 => '\u{d5}',
            0x28 => '\u{f5}',
            0x29 => '{',
            0x2a => '}',
            0x2b => '\\',
            0x2c => '^',
            0x2d => '_',
            0x2e => '|',
            0x2f => '~',
            0x30 => '\u{c4}',
            0x31 => '\u{e4}',
            0x32 => '\u{d6}',
            0x33 => '\u{f6}',
            0x34 => '\u{df}',
            0x35 => '\u{a5}',
            0x36 => '\u{a4}',
            0x37 => '\u{a6}',
            0x38 => '\u{c5}',
            0x39 => '\u{e5}',
            0x3a => '\u{d8}',
            0x3b => '\u{f8}',
            0x3c => '\u{250c}',
            0x3d => '\u{2510}',
            0x3e => '\u{2514}',
            0x3f => '\u{2518}',
            _ => code as char,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Set the odd-parity bit, like SCC caption data.
    fn parity(byte: u8) -> u8 {
        if byte.count_ones().is_multiple_of(2) {
            byte | 0x80
        } else {
            byte
        }
    }

    fn feed(decoder: &mut Cea608Decoder, pairs: &[(u8, u8)]) -> Vec<Step> {
        pairs
            .iter()
            .map(|&(hi, lo)| decoder.process(parity(hi), parity(lo)))
            .collect()
    }

    #[test]
    fn decodes_a_pop_on_caption() {
        let mut decoder = Cea608Decoder::new();
        // RCL, PAC to row 15, "Hi", EOC.
        let steps = feed(
            &mut decoder,
            &[
                (0x14, 0x20),
                (0x14, 0x20),
                (0x14, 0x50),
                (b'H', b'i'),
                (0x14, 0x2f),
            ],
        );
        assert!(matches!(
            steps.last(),
            Some(Step::Flushed { captured: None, .. })
        ));
        // The caption is now displayed; an erase captures it.
        let steps = feed(&mut decoder, &[(0x14, 0x2c)]);
        match &steps[0] {
            Step::Flushed { captured, .. } => assert_eq!(captured.as_deref(), Some("Hi")),
            _ => panic!("expected a flush"),
        }
    }

    #[test]
    fn repeated_commands_are_ignored() {
        let mut decoder = Cea608Decoder::new();
        assert!(matches!(
            decoder.process(parity(0x14), parity(0x20)),
            Step::Nothing
        ));
        assert!(matches!(
            decoder.process(parity(0x14), parity(0x20)),
            Step::Nothing
        ));
    }

    #[test]
    fn maps_special_characters_and_charset_overrides() {
        assert_eq!(map_charset(Charset::BasicAmerican, 0x27), '\u{2019}');
        assert_eq!(map_charset(Charset::SpecialAmerican, 0x37), '\u{266a}');
        assert_eq!(map_charset(Charset::ExtendedSpanishFrench, 0x20), '\u{c1}');
        assert_eq!(
            map_charset(Charset::ExtendedPortugueseGermanDanish, 0x3c),
            '\u{250c}'
        );
        assert_eq!(map_charset(Charset::BasicAmerican, b'A'), 'A');
    }

    #[test]
    fn bad_parity_drops_pairs() {
        let mut decoder = Cea608Decoder::new();
        // 'H' has even parity: without the parity bit the low byte fails
        // and the pair is dropped.
        assert!(matches!(decoder.process(0x48, 0x69), Step::Nothing));
    }
}
