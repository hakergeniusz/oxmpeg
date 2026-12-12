//! Psychoacoustic analysis for the AAC encoder.
//!
//! M1 shipped a threshold shim; M2.1 keeps the shim's math but evaluates it
//! per window and per scalefactor band, and adds block switching.  The block
//! switching in this wave is FFmpeg's `psy_3gpp_window` (the `av_unused`
//! 3GPP TS26.403 5.4.1 detector, `aacpsy.c`); M2.2 replaces it with the LAME
//! window decision and its grouping heuristics.

use crate::coder::{
    EIGHT_SHORT_SEQUENCE, LONG_START_SEQUENCE, LONG_STOP_SEQUENCE, MAX_SFB_PER_WINDOW,
    ONLY_LONG_SEQUENCE, PsyBand, SingleChannelElement,
};

/// 3GPP initial threshold-to-energy ratio (`aacpsy.c`, `calc_thr_3gpp`).
pub const THRESHOLD_ENERGY_RATIO: f32 = 0.001258925;

/// Window decision for one channel (`FFPsyWindowInfo` subset).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowInfo {
    /// Current and previous window sequence.
    pub window_type: [u8; 2],
    /// 0 = sine, 1 = KBD (`use_kb_window`).
    pub window_shape: u8,
    /// 1 or 8.
    pub num_windows: usize,
    /// Windows per group, non-zero only at group starts.
    pub grouping: [u8; 8],
}

impl Default for WindowInfo {
    fn default() -> Self {
        Self {
            window_type: [ONLY_LONG_SEQUENCE; 2],
            window_shape: 0,
            num_windows: 1,
            grouping: {
                let mut g = [0u8; 8];
                g[0] = 1;
                g
            },
        }
    }
}

/// Per-channel carried state for block switching.
#[derive(Debug, Clone)]
pub struct WindowState {
    /// IIR filter state of the attack detector.
    iir_state: [f32; 2],
    /// Sliding average of channel energy.
    win_energy: f32,
    /// Window sequence chosen for the next frame.
    next_window_seq: u8,
    /// Grouping chosen for the next short frame.
    next_grouping: u8,
}

impl Default for WindowState {
    fn default() -> Self {
        Self {
            iir_state: [0.0; 2],
            win_energy: 0.0,
            next_window_seq: ONLY_LONG_SEQUENCE,
            next_grouping: 0,
        }
    }
}

impl WindowState {
    /// Reset all carried state.
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

/// Window grouping information stored as bits (0 = new group, 1 = continues),
/// `window_grouping` in `aacpsy.c`.
const WINDOW_GROUPING: [u8; 9] = [0xB6, 0x6C, 0xD8, 0xB2, 0x66, 0xC6, 0x96, 0x36, 0x36];

/// `iir_filter`: fs/4 high-pass, used by the 3GPP block switching detector.
fn iir_filter(input: f32, state: &mut [f32; 2]) -> f32 {
    let ret = 0.7548 * (input - state[0]) + 0.5095 * state[1];
    state[0] = input;
    state[1] = ret;
    ret
}

/// Fill `window_type`/`num_windows`/`grouping` from a grouping bit mask.
fn fill_grouping(wi: &mut WindowInfo, grouping: u8) {
    let mut lastgrp = 0;
    wi.num_windows = 8;
    wi.grouping = [0; 8];
    for i in 0..8 {
        if (grouping >> i) & 1 == 0 {
            lastgrp = i;
        }
        wi.grouping[lastgrp] += 1;
    }
}

/// `psy_3gpp_window`: 3GPP TS26.403 5.4.1 block switching.
///
/// `la` is the lookahead pointer `samples + 1024 + 512` (length at least
/// 1024 + 20); `None` while draining.  `prev_type` is the previous window
/// sequence.
pub fn window_3gpp(
    state: &mut WindowState,
    la: Option<&[f32]>,
    prev_type: u8,
    attack_ratio: f32,
) -> WindowInfo {
    let mut wi = WindowInfo::default();
    let mut grouping = 0u8;
    let mut next_type = state.next_window_seq;

    if let Some(la) = la {
        let mut s = [0.0f32; 8];
        let mut sum2 = 0.0f32;
        let mut attack_n = 0usize;
        let mut switch_to_eight = false;
        for i in 0..8 {
            let mut sum = 0.0f32;
            for j in 0..128 {
                let v = iir_filter(la[i * 128 + j], &mut state.iir_state);
                sum += v * v;
            }
            s[i] = sum;
            sum2 += sum;
        }
        if state.win_energy == 0.0 {
            // Warm-up: a zero average would make the first frame attack.
            state.win_energy = sum2 / 8.0;
        }
        for (i, &v) in s.iter().enumerate() {
            if v > state.win_energy * attack_ratio {
                attack_n = i + 1;
                switch_to_eight = true;
                break;
            }
        }
        state.win_energy = state.win_energy * 7.0 / 8.0 + sum2 / 64.0;

        wi.window_type[1] = prev_type;
        match prev_type {
            ONLY_LONG_SEQUENCE => {
                wi.window_type[0] = if switch_to_eight {
                    LONG_START_SEQUENCE
                } else {
                    ONLY_LONG_SEQUENCE
                };
                next_type = if switch_to_eight {
                    EIGHT_SHORT_SEQUENCE
                } else {
                    ONLY_LONG_SEQUENCE
                };
            }
            LONG_START_SEQUENCE => {
                wi.window_type[0] = EIGHT_SHORT_SEQUENCE;
                grouping = state.next_grouping;
                next_type = if switch_to_eight {
                    EIGHT_SHORT_SEQUENCE
                } else {
                    LONG_STOP_SEQUENCE
                };
            }
            LONG_STOP_SEQUENCE => {
                wi.window_type[0] = if switch_to_eight {
                    LONG_START_SEQUENCE
                } else {
                    ONLY_LONG_SEQUENCE
                };
                next_type = if switch_to_eight {
                    EIGHT_SHORT_SEQUENCE
                } else {
                    ONLY_LONG_SEQUENCE
                };
            }
            _ => {
                // EIGHT_SHORT_SEQUENCE
                let stay_short = next_type == EIGHT_SHORT_SEQUENCE || switch_to_eight;
                wi.window_type[0] = if stay_short {
                    EIGHT_SHORT_SEQUENCE
                } else {
                    LONG_STOP_SEQUENCE
                };
                grouping = if next_type == EIGHT_SHORT_SEQUENCE {
                    state.next_grouping
                } else {
                    0
                };
                next_type = if switch_to_eight {
                    EIGHT_SHORT_SEQUENCE
                } else {
                    LONG_STOP_SEQUENCE
                };
            }
        }

        state.next_grouping = WINDOW_GROUPING[attack_n];
        state.next_window_seq = next_type;
    } else {
        wi.window_type = [prev_type; 2];
        grouping = if prev_type == EIGHT_SHORT_SEQUENCE {
            WINDOW_GROUPING[0]
        } else {
            0
        };
    }

    wi.window_shape = 1;
    if wi.window_type[0] != EIGHT_SHORT_SEQUENCE {
        wi.num_windows = 1;
        wi.grouping = [0; 8];
        wi.grouping[0] = 1;
    } else {
        fill_grouping(&mut wi, grouping);
    }
    wi
}

/// Compute one [`PsyBand`] per (window, scalefactor band) slot.
///
/// The shim threshold is `energy * 0.001258925` (the initial 3GPP band
/// threshold from `calc_thr_3gpp`) and the spread is 1.0 (no tonality).
pub fn analyze_bands(sce: &SingleChannelElement, psy: &mut [PsyBand; 128]) {
    for w in 0..sce.num_windows {
        for g in 0..sce.num_swb {
            let start = w * 128 + sce.swb_offset[g] as usize;
            let end = w * 128 + sce.swb_offset[g + 1] as usize;
            let energy: f32 = sce.coeffs[start..end].iter().map(|c| c * c).sum();
            psy[w * 16 + g] = PsyBand {
                energy,
                threshold: energy * THRESHOLD_ENERGY_RATIO,
                spread: 1.0,
            };
        }
        for g in sce.num_swb..MAX_SFB_PER_WINDOW {
            psy[w * 16 + g] = PsyBand::default();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threshold_is_fraction_of_energy() {
        let mut sce = SingleChannelElement::default();
        sce.coeffs[0] = 2.0;
        let mut bands = [PsyBand::default(); 128];
        analyze_bands(&sce, &mut bands);
        assert_eq!(bands[0].energy, 4.0);
        assert_eq!(bands[0].threshold, 4.0 * THRESHOLD_ENERGY_RATIO);
        assert_eq!(bands[0].spread, 1.0);
        assert_eq!(bands[1].energy, 0.0);
    }

    #[test]
    fn grouping_bits_pack_like_ffmpeg() {
        let mut wi = WindowInfo::default();
        fill_grouping(&mut wi, 0xB6);
        assert_eq!(wi.grouping, [3, 0, 0, 3, 0, 0, 2, 0]);
        fill_grouping(&mut wi, 0); // eight singleton groups
        assert_eq!(wi.grouping, [1; 8]);
    }

    #[test]
    fn steady_signal_stays_long() {
        let mut state = WindowState::default();
        let la = vec![0.01f32; 1100];
        let mut prev = ONLY_LONG_SEQUENCE;
        for _ in 0..20 {
            let wi = window_3gpp(&mut state, Some(&la), prev, 10.0);
            assert_eq!(wi.window_type[0], ONLY_LONG_SEQUENCE);
            prev = wi.window_type[0];
        }
    }

    #[test]
    fn sudden_attack_switches_short() {
        let mut state = WindowState::default();
        let quiet = vec![0.001f32; 1100];
        let mut wi = WindowInfo::default();
        for _ in 0..4 {
            wi = window_3gpp(&mut state, Some(&quiet), wi.window_type[0], 10.0);
        }
        let mut loud = vec![0.001f32; 1100];
        for v in loud.iter_mut().skip(600) {
            *v = 0.9;
        }
        wi = window_3gpp(&mut state, Some(&loud), wi.window_type[0], 10.0);
        assert_eq!(wi.window_type[0], LONG_START_SEQUENCE);
    }
}
