//! Psychoacoustic analysis for the AAC encoder.
//!
//! Block switching is FFmpeg's LAME-based window decision (`aacpsy.c`,
//! `psy_lame_detect` / `psy_lame_apply`), ported together with this tree's
//! local heuristics: pre-echo-aware attack relaxation, periodicity/novelty
//! gating, HF-novelty veto, gap-onset detection and energy-homogeneous
//! grouping.  Band thresholds still come from the documented shim until the
//! 3GPP model lands.

use crate::coder::{
    EIGHT_SHORT_SEQUENCE, LONG_START_SEQUENCE, LONG_STOP_SEQUENCE, MAX_SFB_PER_WINDOW,
    ONLY_LONG_SEQUENCE, PsyBand, SingleChannelElement,
};

/// 3GPP initial threshold-to-energy ratio (`aacpsy.c`, `calc_thr_3gpp`).
pub const THRESHOLD_ENERGY_RATIO: f32 = 0.001258925;

// LAME psy model constants (`aacpsy.c`).
const PSY_LAME_FIR_LEN: usize = 21;
const AAC_BLOCK_SIZE_LONG: usize = 1024;
const AAC_BLOCK_SIZE_SHORT: usize = 128;
const AAC_NUM_BLOCKS_SHORT: usize = 8;
const PSY_LAME_NUM_SUBBLOCKS: usize = 2;

// Pre-echo-aware attack detection.
const PSY_LAME_PE_GAP: i32 = 12;
const PSY_LAME_PE_QUIET: f32 = 0.4;
const PSY_LAME_PE_RED: f32 = 0.45;

// Novelty check.
const PSY_LAME_HIST: usize = 32;
const PSY_LAME_NOV_BACK: usize = 30;

// HF-novelty veto.
const PSY_LAME_HFN_REL: f32 = 4.0;
const PSY_LAME_HFN_ABS: f32 = 2000.0;
const PSY_LAME_HFN_PRE: f32 = 8.0;

// Gap-onset detection.
const PSY_LAME_GAP_DEPTH: f32 = 6.0;
const PSY_LAME_GAP_BACK: usize = 24;
const PSY_LAME_GAP_LEVEL: f32 = 0.4;
const PSY_LAME_GAP_FLOOR: f32 = 4000.0;
const PSY_LAME_GAP_TOWER: f32 = 4.0;

// Level-homogeneous short-window grouping.
const PSY_LAME_GRP_RATIO: f32 = 2.5;
const PSY_LAME_GRP_MAX: usize = 4;

/// LAME psy model FIR coefficients (`psy_fir_coeffs`).
const PSY_FIR_COEFFS: [f32; 10] = [
    -8.65163e-18 * 2.0,
    -0.00851586 * 2.0,
    -6.74764e-18 * 2.0,
    0.0209036 * 2.0,
    -3.36639e-17 * 2.0,
    -0.0438162 * 2.0,
    -1.54175e-17 * 2.0,
    0.0931738 * 2.0,
    -5.52212e-17 * 2.0,
    -0.313819 * 2.0,
];

/// LAME ABR attack-threshold map (`psy_abr_map`): (kbps/channel, st_lrm).
const PSY_ABR_MAP: [(i32, f32); 13] = [
    (8, 7.60),
    (16, 7.60),
    (24, 7.60),
    (32, 7.60),
    (40, 7.60),
    (48, 7.60),
    (56, 7.60),
    (64, 7.40),
    (80, 7.00),
    (96, 6.60),
    (112, 6.20),
    (128, 6.20),
    (160, 6.20),
];

/// `lame_calc_attack_threshold`.
fn lame_calc_attack_threshold(bitrate: i32) -> f32 {
    let mut lower_range = 12;
    let mut upper_range = 12;
    let mut lower_range_kbps = PSY_ABR_MAP[12].0;
    let mut upper_range_kbps = PSY_ABR_MAP[12].0;
    for i in 1..13 {
        if bitrate.max(PSY_ABR_MAP[i].0) != bitrate {
            upper_range = i;
            upper_range_kbps = PSY_ABR_MAP[i].0;
            lower_range = i - 1;
            lower_range_kbps = PSY_ABR_MAP[i - 1].0;
            break;
        }
    }
    if (upper_range_kbps - bitrate) > (bitrate - lower_range_kbps) {
        PSY_ABR_MAP[lower_range].1
    } else {
        PSY_ABR_MAP[upper_range].1
    }
}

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

/// Per-channel carried state for block switching (`AacPsyChannel` subset).
#[derive(Debug, Clone)]
pub struct WindowState {
    /// Sub-block peak energies of the previous lookahead.
    prev_energy_subshort: [f32; AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS],
    /// Lookahead short-window peak levels (grouping homogeneity).
    next_win_level: [f32; AAC_NUM_BLOCKS_SHORT],
    /// Rolling first-difference sub-block peak envelope (HF novelty).
    dif_env_hist: [f32; PSY_LAME_HIST],
    /// Rolling HP sub-block peak envelope.
    hp_env_hist: [f32; PSY_LAME_HIST],
    /// Rolling broadband sub-block peak envelope.
    raw_env_hist: [f32; PSY_LAME_HIST],
    /// Decaying broadband peak-hold (gap-onset reference).
    gap_wall: f32,
    /// Decaying HP peak-hold (gap-onset reference).
    gap_wall_hp: f32,
    /// Attack value of the last short block in the previous sequence.
    prev_attack: i32,
    /// Whether attack[0] of the next frame is zero.
    next_attack0_zero: bool,
    /// Consecutive long frames (pre-echo-aware isolated-onset gate).
    frames_since_short: i32,
    /// Attack threshold for this channel.
    attack_threshold: f32,
    /// Window sequence chosen for the next frame.
    next_window_seq: u8,
    /// Grouping chosen for the next short frame.
    next_grouping: u8,
}

impl Default for WindowState {
    fn default() -> Self {
        Self {
            prev_energy_subshort: [10.0; AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS],
            next_win_level: [0.0; AAC_NUM_BLOCKS_SHORT],
            dif_env_hist: [10.0; PSY_LAME_HIST],
            hp_env_hist: [10.0; PSY_LAME_HIST],
            raw_env_hist: [10.0; PSY_LAME_HIST],
            gap_wall: 0.0,
            gap_wall_hp: 0.0,
            prev_attack: 0,
            next_attack0_zero: false,
            frames_since_short: 0,
            // Default for the ABR map at the encoder's default rate; the
            // encoder overwrites this from its bitrate via `set_bitrate`.
            attack_threshold: 6.2,
            next_window_seq: ONLY_LONG_SEQUENCE,
            next_grouping: 0,
        }
    }
}

impl WindowState {
    /// Reset all carried state (`lame_window_init`).
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Recompute the bitrate-dependent attack threshold
    /// (`lame_window_init` with the ABR map).
    pub fn set_bitrate(&mut self, bit_rate: i64, channels: usize) {
        let kbps = (bit_rate / channels as i64 / 1000) as i32;
        self.attack_threshold = lame_calc_attack_threshold(kbps);
    }
}

/// Window grouping information stored as bits (0 = new group, 1 = continues),
/// `window_grouping` in `aacpsy.c`.
const WINDOW_GROUPING: [u8; 9] = [0xB6, 0x6C, 0xD8, 0xB2, 0x66, 0xC6, 0x96, 0x36, 0x36];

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

/// `psy_hp_filter`: apply the LAME high-pass FIR.
fn psy_hp_filter(firbuf: &[f32], hpfsmpl: &mut [f32; AAC_BLOCK_SIZE_LONG]) {
    for (i, out) in hpfsmpl.iter_mut().enumerate() {
        let mut sum1 = firbuf[i + (PSY_LAME_FIR_LEN - 1) / 2];
        let mut sum2 = 0.0f32;
        let mut j = 0;
        while j < ((PSY_LAME_FIR_LEN - 1) / 2) - 1 {
            sum1 += PSY_FIR_COEFFS[j] * (firbuf[i + j] + firbuf[i + PSY_LAME_FIR_LEN - j]);
            sum2 +=
                PSY_FIR_COEFFS[j + 1] * (firbuf[i + j + 1] + firbuf[i + PSY_LAME_FIR_LEN - j - 1]);
            j += 2;
        }
        // The LAME psymodel expects input in the -32768..32768 range.
        *out = (sum1 + sum2) * 32768.0;
    }
}

/// Attack detection half of the LAME window decision (`psy_lame_detect`).
/// Returns `(uselongblock, attacks)`.
fn lame_detect(
    state: &mut WindowState,
    la: Option<&[f32]>,
    prev_type: u8,
) -> (bool, [i32; AAC_NUM_BLOCKS_SHORT + 1]) {
    let mut attacks = [0i32; AAC_NUM_BLOCKS_SHORT + 1];
    let mut uselongblock = true;

    let Some(la) = la else {
        // No lookahead info: reuse the previous sequence type.
        uselongblock = prev_type != EIGHT_SHORT_SEQUENCE;
        return (uselongblock, attacks);
    };

    let mut hpfsmpl = [0.0f32; AAC_BLOCK_SIZE_LONG];
    let firbuf = &la[(AAC_BLOCK_SIZE_SHORT / 4 - PSY_LAME_FIR_LEN)..];
    let mut attack_intensity = [0.0f32; (AAC_NUM_BLOCKS_SHORT + 1) * PSY_LAME_NUM_SUBBLOCKS];
    let mut energy_subshort = [0.0f32; (AAC_NUM_BLOCKS_SHORT + 1) * PSY_LAME_NUM_SUBBLOCKS];
    let mut energy_short = [0.0f32; AAC_NUM_BLOCKS_SHORT + 1];
    let mut att_sum = 0i32;

    // LAME comment: apply high pass filter of fs/4.
    psy_hp_filter(firbuf, &mut hpfsmpl);

    // Calculate the energies of each sub-shortblock.
    for i in 0..PSY_LAME_NUM_SUBBLOCKS {
        energy_subshort[i] =
            state.prev_energy_subshort[i + (AAC_NUM_BLOCKS_SHORT - 1) * PSY_LAME_NUM_SUBBLOCKS];
        attack_intensity[i] = energy_subshort[i]
            / state.prev_energy_subshort
                [i + (AAC_NUM_BLOCKS_SHORT - 1) * PSY_LAME_NUM_SUBBLOCKS - 2];
        energy_short[0] += energy_subshort[i];
    }

    let mut pf = 0usize;
    for i in 0..AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS {
        let pfe = pf + AAC_BLOCK_SIZE_LONG / (AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS);
        let mut p = 1.0f32;
        while pf < pfe {
            p = p.max(hpfsmpl[pf].abs());
            pf += 1;
        }
        state.prev_energy_subshort[i] = p;
        energy_subshort[i + PSY_LAME_NUM_SUBBLOCKS] = p;
        energy_short[1 + i / PSY_LAME_NUM_SUBBLOCKS] += p;

        // NOTE: indexes [i + 3 - 2] in LAME: compare to sub-block - 2.
        let prev2 = energy_subshort[i + PSY_LAME_NUM_SUBBLOCKS - 2];
        let ai = if p > prev2 {
            p / prev2
        } else if prev2 > p * 10.0 {
            prev2 / (p * 10.0)
        } else {
            0.0
        };
        attack_intensity[i + PSY_LAME_NUM_SUBBLOCKS] = ai;
    }
    state.next_win_level.copy_from_slice(&energy_short[1..9]);

    // Pre-echo-aware threshold relaxation + periodicity/novelty check.
    let mut frame_peak = 1.0f32;
    let mut env = [0.0f32; PSY_LAME_HIST + AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS];
    let mut denv = [0.0f32; PSY_LAME_HIST + AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS];
    const NOV_GATE: f32 = 1.25;
    denv[..PSY_LAME_HIST].copy_from_slice(&state.dif_env_hist);
    {
        let sub = AAC_BLOCK_SIZE_LONG / (AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS);
        for i in 0..AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS {
            let mut p = 0.0f32;
            for j2 in i * sub + 1..(i + 1) * sub {
                p = p.max((la[j2] - la[j2 - 1]).abs());
            }
            denv[PSY_LAME_HIST + i] = (p * 32768.0).max(1.0);
        }
    }
    state
        .dif_env_hist
        .copy_from_slice(&denv[AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS..]);
    env[..PSY_LAME_HIST].copy_from_slice(&state.hp_env_hist);
    env[PSY_LAME_HIST..].copy_from_slice(&energy_subshort[PSY_LAME_NUM_SUBBLOCKS..]);

    for &e in &energy_subshort[PSY_LAME_NUM_SUBBLOCKS..] {
        frame_peak = frame_peak.max(e);
    }

    for i in 0..(AAC_NUM_BLOCKS_SHORT + 1) * PSY_LAME_NUM_SUBBLOCKS {
        if attacks[i / PSY_LAME_NUM_SUBBLOCKS] != 0 {
            continue;
        }
        let mut thr = state.attack_threshold;
        if i >= PSY_LAME_NUM_SUBBLOCKS
            && state.frames_since_short >= PSY_LAME_PE_GAP
            && energy_subshort[i - PSY_LAME_NUM_SUBBLOCKS] < PSY_LAME_PE_QUIET * frame_peak
        {
            thr *= PSY_LAME_PE_RED;
        }
        if attack_intensity[i] <= thr {
            continue;
        }
        // An attack must tower over the recent HP envelope.
        if NOV_GATE > 0.0 && i >= PSY_LAME_NUM_SUBBLOCKS {
            let pos = PSY_LAME_HIST + i - PSY_LAME_NUM_SUBBLOCKS;
            let mut nearmax = 1.0f32;
            let mut deepmax = 1.0f32;
            for k in 3..=8 {
                nearmax = nearmax.max(env[pos - k]);
            }
            for k in 3..=PSY_LAME_NOV_BACK {
                deepmax = deepmax.max(env[pos - k]);
            }
            if energy_subshort[i] < NOV_GATE * nearmax
                || (energy_subshort[i] < NOV_GATE * deepmax
                    && state.frames_since_short >= PSY_LAME_PE_GAP)
            {
                continue; // periodic, not an onset
            }
        }
        if i >= PSY_LAME_NUM_SUBBLOCKS {
            // No HF novelty: pre-echo is masked by the sustained LF itself.
            let pos = PSY_LAME_HIST + i - PSY_LAME_NUM_SUBBLOCKS;
            let mut dmax = 1.0f32;
            let mut premin = 1e30f32;
            for k in 1..=PSY_LAME_NOV_BACK {
                dmax = dmax.max(denv[pos - k]);
            }
            for k in 1..=4 {
                premin = premin.min(env[pos - k]);
            }
            if denv[pos] < PSY_LAME_HFN_REL * dmax
                && denv[pos] < PSY_LAME_HFN_ABS
                && premin * PSY_LAME_HFN_PRE > energy_subshort[i]
            {
                continue;
            }
        }
        attacks[i / PSY_LAME_NUM_SUBBLOCKS] = (i % PSY_LAME_NUM_SUBBLOCKS) as i32 + 1;
    }

    // Should have energy change between short blocks to avoid periodic
    // signals (LAME tuning: (1) avoids too many short blocks for TRUMPET,
    // (2) lets enough through for FSOL and SNAPS).
    for i in 1..AAC_NUM_BLOCKS_SHORT + 1 {
        let u = energy_short[i - 1];
        let v = energy_short[i];
        let m = u.max(v);
        if m < 40000.0 && u < 2.3 * v && v < 2.3 * u {
            if i == 1 && attacks[0] < attacks[i] {
                attacks[0] = 0;
            }
            attacks[i] = 0;
        }
        att_sum += attacks[i];
    }

    // Gap-onset detection on the broadband envelope.
    {
        let mut renv = [0.0f32; PSY_LAME_HIST + AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS];
        let mut henv = [0.0f32; PSY_LAME_HIST + AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS];
        renv[..PSY_LAME_HIST].copy_from_slice(&state.raw_env_hist);
        for i in 0..AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS {
            let mut p = 0.0f32;
            for j2 in 0..64 {
                p = p.max(la[i * 64 + j2].abs());
            }
            renv[PSY_LAME_HIST + i] = (p * 32768.0).max(1.0);
        }
        henv[..PSY_LAME_HIST].copy_from_slice(&state.hp_env_hist);
        henv[PSY_LAME_HIST..].copy_from_slice(&energy_subshort[PSY_LAME_NUM_SUBBLOCKS..]);
        for e in 0..2 {
            let ev: &[f32] = if e == 0 { &renv } else { &henv };
            let mut wall = if e == 0 {
                state.gap_wall
            } else {
                state.gap_wall_hp
            };
            for i in 0..AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS {
                let b = (i + PSY_LAME_NUM_SUBBLOCKS) / PSY_LAME_NUM_SUBBLOCKS;
                let pos = PSY_LAME_HIST + i;
                let cand = ev[pos];
                let quiet = wall / PSY_LAME_GAP_DEPTH;
                let mut run = 0;
                let mut k0 = 0;
                for k in 3..=8 {
                    if ev[pos - k] < quiet {
                        k0 = k;
                        break;
                    }
                }
                if k0 != 0 {
                    for k in k0..=PSY_LAME_GAP_BACK {
                        if ev[pos - k] < quiet {
                            run += 1;
                        } else {
                            break;
                        }
                    }
                }
                if e == 1 && run < 4 {
                    // HP tower: onset rising far above the look-back.
                    let mut dmax = 1.0f32;
                    for k in 3..=PSY_LAME_GAP_BACK {
                        dmax = dmax.max(ev[pos - k]);
                    }
                    if cand > PSY_LAME_GAP_TOWER * dmax {
                        run = 4;
                    }
                }
                if attacks[b] == 0
                    && run >= 4
                    && cand > PSY_LAME_GAP_LEVEL * wall
                    && cand > PSY_LAME_GAP_FLOOR
                {
                    attacks[b] = ((i + PSY_LAME_NUM_SUBBLOCKS) % PSY_LAME_NUM_SUBBLOCKS) as i32 + 1;
                    att_sum += attacks[b];
                }
                wall = (wall * 0.996).max(cand);
            }
            if e == 0 {
                state.gap_wall = wall;
            } else {
                state.gap_wall_hp = wall;
            }
        }
        state
            .raw_env_hist
            .copy_from_slice(&renv[AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS..]);
    }

    // Roll the HP sub-block peak history.
    state
        .hp_env_hist
        .copy_within(AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS.., 0);
    state.hp_env_hist[PSY_LAME_HIST - AAC_NUM_BLOCKS_SHORT * PSY_LAME_NUM_SUBBLOCKS..]
        .copy_from_slice(&energy_subshort[PSY_LAME_NUM_SUBBLOCKS..]);

    if state.next_attack0_zero {
        attacks[0] = 0;
    }
    state.next_attack0_zero = attacks[AAC_NUM_BLOCKS_SHORT] == 0;

    if attacks[0] <= state.prev_attack {
        attacks[0] = 0;
    }
    att_sum += attacks[0];

    // If the previous attack happened in the last sub-block of the previous
    // sequence, or if there's a new attack, use short windows.
    if state.prev_attack == PSY_LAME_NUM_SUBBLOCKS as i32 || att_sum != 0 {
        uselongblock = false;
        for i in 1..AAC_NUM_BLOCKS_SHORT + 1 {
            if attacks[i] != 0 && attacks[i - 1] != 0 {
                attacks[i] = 0;
            }
        }
    }

    (uselongblock, attacks)
}

/// `lame_apply_block_type`.
fn lame_apply_block_type(state: &mut WindowState, wi: &mut WindowInfo, uselongblock: bool) {
    let mut blocktype = ONLY_LONG_SEQUENCE;
    if uselongblock {
        if state.next_window_seq == EIGHT_SHORT_SEQUENCE {
            blocktype = LONG_STOP_SEQUENCE;
        }
    } else {
        blocktype = EIGHT_SHORT_SEQUENCE;
        if state.next_window_seq == ONLY_LONG_SEQUENCE {
            state.next_window_seq = LONG_START_SEQUENCE;
        }
        if state.next_window_seq == LONG_STOP_SEQUENCE {
            state.next_window_seq = EIGHT_SHORT_SEQUENCE;
        }
    }
    wi.window_type[0] = state.next_window_seq;
    state.next_window_seq = blocktype;
}

/// Decision half of the LAME window decision (`psy_lame_apply`).
fn lame_apply(
    state: &mut WindowState,
    uselongblock: bool,
    attacks: &[i32; AAC_NUM_BLOCKS_SHORT + 1],
    prev_type: u8,
    have_la: bool,
) -> WindowInfo {
    let mut grouping = 0usize;
    let mut wi = WindowInfo::default();

    if have_la {
        state.frames_since_short = if uselongblock {
            state.frames_since_short + 1
        } else {
            0
        };
    }

    lame_apply_block_type(state, &mut wi, uselongblock);

    wi.window_type[1] = prev_type;
    wi.grouping = [0; 8];
    if wi.window_type[0] != EIGHT_SHORT_SEQUENCE {
        wi.num_windows = 1;
        wi.grouping[0] = 1;
        wi.window_shape = u8::from(wi.window_type[0] != LONG_START_SEQUENCE);
    } else {
        wi.num_windows = 8;
        wi.window_shape = 0;
        fill_grouping(&mut wi, state.next_grouping);
    }

    // Determine grouping from the location of the first attack.
    for (i, &a) in attacks.iter().enumerate() {
        if a != 0 {
            grouping = i;
            break;
        }
    }
    state.next_grouping = WINDOW_GROUPING[grouping];

    // Energy-homogeneous grouping: regroup on level jumps.
    {
        let mut bits = 0u8;
        let mut glen = 1usize;
        for i in 1..AAC_NUM_BLOCKS_SHORT {
            let a = state.next_win_level[i];
            let b = state.next_win_level[i - 1];
            let hi = a.max(b);
            let lo = a.min(b).max(1.0);
            if hi <= lo * PSY_LAME_GRP_RATIO && glen < PSY_LAME_GRP_MAX {
                bits |= 1 << i;
                glen += 1;
            } else {
                glen = 1;
            }
        }
        state.next_grouping = bits;
    }

    state.prev_attack = attacks[AAC_NUM_BLOCKS_SHORT - 1];
    wi
}

/// `psy_lame_window`: LAME window decision for one channel.
///
/// `la` is the lookahead pointer `samples + 1024 + 512` (length at least
/// 1024 + 20); `None` while draining.  `prev_type` is the previous window
/// sequence.
pub fn lame_window(state: &mut WindowState, la: Option<&[f32]>, prev_type: u8) -> WindowInfo {
    let (uselongblock, attacks) = lame_detect(state, la, prev_type);
    lame_apply(state, uselongblock, &attacks, prev_type, la.is_some())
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
    fn attack_threshold_matches_lame_map() {
        assert_eq!(lame_calc_attack_threshold(128), 6.20);
        assert_eq!(lame_calc_attack_threshold(64), 7.40);
        assert_eq!(lame_calc_attack_threshold(8), 7.60);
        assert_eq!(lame_calc_attack_threshold(200), 6.20);
        assert_eq!(lame_calc_attack_threshold(70), 7.40);
    }

    #[test]
    fn steady_signal_stays_long() {
        let mut state = WindowState::default();
        state.set_bitrate(128_000, 1);
        let la = vec![0.01f32; 1100];
        let mut prev = ONLY_LONG_SEQUENCE;
        for _ in 0..20 {
            let wi = lame_window(&mut state, Some(&la), prev);
            assert_eq!(wi.window_type[0], ONLY_LONG_SEQUENCE);
            prev = wi.window_type[0];
        }
    }

    #[test]
    fn sudden_attack_switches_short() {
        let mut state = WindowState::default();
        state.set_bitrate(128_000, 1);
        let quiet = vec![0.001f32; 1100];
        let mut wi = WindowInfo::default();
        for _ in 0..4 {
            wi = lame_window(&mut state, Some(&quiet), wi.window_type[0]);
        }
        let mut loud = vec![0.001f32; 1100];
        for v in loud.iter_mut().skip(600) {
            *v = 0.9;
        }
        wi = lame_window(&mut state, Some(&loud), wi.window_type[0]);
        assert_eq!(wi.window_type[0], LONG_START_SEQUENCE);
    }
}
