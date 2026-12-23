//! TTA constant tables and per-channel state.
//!
//! Ported from FFmpeg `libavcodec/ttadata.c`, `ttadata.h` and `ttadsp.c`.

/// `ff_tta_shift_1`: 1 << i, saturating at 0x80000000 for the 32-bit signed
/// range and 0xFFFFFFFF for the last entry.
pub const SHIFT_1: [u32; 41] = [
    0x00000001, 0x00000002, 0x00000004, 0x00000008, 0x00000010, 0x00000020, 0x00000040, 0x00000080,
    0x00000100, 0x00000200, 0x00000400, 0x00000800, 0x00001000, 0x00002000, 0x00004000, 0x00008000,
    0x00010000, 0x00020000, 0x00040000, 0x00080000, 0x00100000, 0x00200000, 0x00400000, 0x00800000,
    0x01000000, 0x02000000, 0x04000000, 0x08000000, 0x10000000, 0x20000000, 0x40000000, 0x80000000,
    0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000,
    0xFFFFFFFF,
];

/// `ff_tta_shift_1[i]`, returning 0 past the table (the C code would read out
/// of bounds there; valid streams never index that far).
#[inline]
pub fn shift1(i: u32) -> u32 {
    SHIFT_1.get(i as usize).copied().unwrap_or(0)
}

/// `ff_tta_shift_16[i]` (`ff_tta_shift_1 + 4`).
#[inline]
pub fn shift16(i: u32) -> u32 {
    shift1(i.saturating_add(4))
}

/// `ff_tta_filter_configs[]`, indexed by bytes per sample - 1.
pub const FILTER_CONFIGS: [i32; 4] = [10, 9, 10, 12];

/// Per-channel adaptive filter (FFmpeg's `TTAFilter`).
#[derive(Default)]
pub struct TtaFilter {
    pub shift: i32,
    pub round: i32,
    pub error: i32,
    pub qm: [i32; 8],
    pub dx: [i32; 8],
    pub dl: [i32; 8],
}

impl TtaFilter {
    /// `ff_tta_filter_init()`.
    pub fn init(&mut self, shift: i32) {
        *self = Self::default();
        self.shift = shift;
        self.round = shift1((shift - 1) as u32) as i32;
    }

    /// `tta_filter_process_c()` from ttadsp.c. The C code does unsigned
    /// arithmetic on signed storage, so every step wraps.
    pub fn process(&mut self, input: i32) -> i32 {
        if self.error < 0 {
            for i in 0..8 {
                self.qm[i] = self.qm[i].wrapping_sub(self.dx[i]);
            }
        } else if self.error > 0 {
            for i in 0..8 {
                self.qm[i] = self.qm[i].wrapping_add(self.dx[i]);
            }
        }

        let mut round = self.round;
        for i in 0..8 {
            round = round.wrapping_add(self.dl[i].wrapping_mul(self.qm[i]));
        }

        for i in 0..4 {
            self.dx[i] = self.dx[i + 1];
            self.dl[i] = self.dl[i + 1];
        }

        self.dx[4] = (self.dl[4] >> 30) | 1;
        self.dx[5] = ((self.dl[5] >> 30) | 2) & !1;
        self.dx[6] = ((self.dl[6] >> 30) | 2) & !1;
        self.dx[7] = ((self.dl[7] >> 30) | 4) & !3;

        self.error = input;
        let out = input.wrapping_add(round >> self.shift);

        self.dl[4] = self.dl[5].wrapping_neg();
        self.dl[5] = self.dl[6].wrapping_neg();
        self.dl[6] = out.wrapping_sub(self.dl[7]);
        self.dl[7] = out;
        self.dl[5] = self.dl[5].wrapping_add(self.dl[6]);
        self.dl[4] = self.dl[4].wrapping_add(self.dl[5]);

        out
    }
}

/// Adaptive Rice state (FFmpeg's `TTARice`).
#[derive(Default)]
pub struct TtaRice {
    pub k0: u32,
    pub k1: u32,
    pub sum0: u32,
    pub sum1: u32,
}

impl TtaRice {
    /// `ff_tta_rice_init(c, 10, 10)`.
    pub fn init(&mut self) {
        self.k0 = 10;
        self.k1 = 10;
        self.sum0 = shift16(10);
        self.sum1 = shift16(10);
    }
}

/// One channel's decoder state (FFmpeg's `TTAChannel`).
#[derive(Default)]
pub struct TtaChannel {
    pub predictor: i32,
    pub filter: TtaFilter,
    pub rice: TtaRice,
}

impl TtaChannel {
    /// Per-frame reset done by `tta_decode_frame()`: zero predictor, filter
    /// and Rice state.
    pub fn reset(&mut self, bps: u32) {
        self.predictor = 0;
        self.filter.init(FILTER_CONFIGS[(bps - 1) as usize]);
        self.rice.init();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shift_tables_match_ffmpeg() {
        assert_eq!(shift1(0), 1);
        assert_eq!(shift1(31), 0x8000_0000);
        assert_eq!(shift16(0), shift1(4));
        assert_eq!(shift16(10), 1 << 14);
        assert_eq!(shift16(27), 0x8000_0000);
        // Past the table returns 0 instead of reading out of bounds.
        assert_eq!(shift16(40), 0);
    }

    #[test]
    fn filter_init_sets_shift_and_round() {
        let mut filter = TtaFilter::default();
        filter.init(9);
        assert_eq!(filter.shift, 9);
        assert_eq!(filter.round, 1 << 8);
        assert_eq!(filter.qm, [0; 8]);
        assert_eq!(filter.dl, [0; 8]);
    }
}
