//! Individual channel stream parsing, ported from FFmpeg
//! `libavcodec/aac/aacdec.c` (`decode_ics_info`, `decode_band_types`,
//! `decode_scalefactors`, `decode_pulses`) and the dequantization step of
//! `aacdec_dsp_template.c`.

use oxmpeg_core::Result as CoreResult;
use oxmpeg_core::error::{Error, Result};

use crate::bitreader::BitReader;
use crate::huffman::Huffman;
use crate::tables::{
    NUM_SWB_128, NUM_SWB_1024, SCALEFACTOR_BITS, SCALEFACTOR_CODES, SWB_OFFSET_128,
    SWB_OFFSET_1024, TNS_MAX_BANDS_128, TNS_MAX_BANDS_1024,
};
use crate::windows::pow2sf_tab;

pub const ONLY_LONG_SEQUENCE: u8 = 0;
pub const LONG_START_SEQUENCE: u8 = 1;
pub const EIGHT_SHORT_SEQUENCE: u8 = 2;
pub const LONG_STOP_SEQUENCE: u8 = 3;

pub const ZERO_BT: u8 = 0;
/// First codebook that codes pairs instead of quads.
#[allow(dead_code)]
pub const FIRST_PAIR_BT: u8 = 5;
/// Escape codebook.
#[allow(dead_code)]
pub const ESC_BT: u8 = 11;
pub const NOISE_BT: u8 = 13;
pub const INTENSITY_BT2: u8 = 14;
pub const INTENSITY_BT: u8 = 15;

pub const NOISE_PRE: i32 = 256;
pub const NOISE_PRE_BITS: usize = 9;
pub const NOISE_OFFSET: i32 = 90;
pub const SCALE_DIFF_ZERO: i32 = 60;
pub const POW_SF2_ZERO: usize = 200;

/// AAC object types handled by this decoder track.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AacProfile {
    Main,
    Lc,
    Ssr,
    Ltp,
    Other(u8),
}

impl AacProfile {
    pub fn from_object_type(object_type: u8) -> Self {
        match object_type {
            1 => Self::Main,
            2 => Self::Lc,
            3 => Self::Ssr,
            4 => Self::Ltp,
            other => Self::Other(other),
        }
    }

    pub fn is_lc(self) -> bool {
        matches!(self, Self::Lc)
    }
}

/// `IndividualChannelStream`.
#[derive(Debug, Clone)]
pub struct Ics {
    pub window_sequence: [u8; 2],
    pub use_kb_window: [bool; 2],
    pub num_window_groups: usize,
    pub prev_num_window_groups: usize,
    pub group_len: [usize; 8],
    pub max_sfb: usize,
    pub num_swb: usize,
    pub swb_offset: &'static [u16],
    pub num_windows: usize,
    pub tns_max_bands: usize,
    pub predictor_present: bool,
}

impl Default for Ics {
    fn default() -> Self {
        Self {
            window_sequence: [ONLY_LONG_SEQUENCE; 2],
            use_kb_window: [false; 2],
            num_window_groups: 1,
            prev_num_window_groups: 1,
            group_len: {
                let mut g = [0usize; 8];
                g[0] = 1;
                g
            },
            max_sfb: 0,
            num_swb: 0,
            swb_offset: &[],
            num_windows: 1,
            tns_max_bands: 0,
            predictor_present: false,
        }
    }
}

/// Scalefactor Huffman table.
fn scalefactor_huffman() -> &'static Huffman {
    static H: std::sync::OnceLock<Huffman> = std::sync::OnceLock::new();
    H.get_or_init(|| Huffman::from_codes(&SCALEFACTOR_CODES, &SCALEFACTOR_BITS))
}

/// Decode individual channel stream info (`decode_ics_info`, table 4.6).
pub fn decode_ics_info(
    gb: &mut BitReader<'_>,
    ics: &mut Ics,
    sampling_index: usize,
    profile: AacProfile,
) -> Result<()> {
    // Reserved bit. FFmpeg logs it and only fails with AV_EF_BITSTREAM; the
    // default error recognition ignores it.
    let _reserved = gb.get_bit();

    ics.window_sequence[1] = ics.window_sequence[0];
    ics.window_sequence[0] = gb.get_bits(2) as u8;
    ics.use_kb_window[1] = ics.use_kb_window[0];
    ics.use_kb_window[0] = gb.get_bit();

    ics.prev_num_window_groups = ics.num_window_groups.max(1);
    ics.num_window_groups = 1;
    ics.group_len[0] = 1;

    if ics.window_sequence[0] == EIGHT_SHORT_SEQUENCE {
        ics.max_sfb = gb.get_bits(4) as usize;
        for _ in 0..7 {
            if gb.get_bit() {
                ics.group_len[ics.num_window_groups - 1] += 1;
            } else {
                ics.num_window_groups += 1;
                ics.group_len[ics.num_window_groups - 1] = 1;
            }
        }
        ics.num_windows = 8;
        ics.swb_offset = SWB_OFFSET_128[sampling_index];
        ics.num_swb = NUM_SWB_128[sampling_index] as usize;
        ics.tns_max_bands = TNS_MAX_BANDS_128[sampling_index] as usize;
        ics.predictor_present = false;
    } else {
        ics.max_sfb = gb.get_bits(6) as usize;
        ics.num_windows = 1;
        ics.swb_offset = SWB_OFFSET_1024[sampling_index];
        ics.num_swb = NUM_SWB_1024[sampling_index] as usize;
        ics.tns_max_bands = TNS_MAX_BANDS_1024[sampling_index] as usize;
        ics.predictor_present = gb.get_bit();
        if ics.predictor_present {
            // Main profile prediction and LTP are outside this track's scope;
            // AAC-LC forbids predictor_present outright.
            if profile != AacProfile::Main {
                return Err(Error::InvalidData);
            }
            return Err(Error::PatchwelcomeNotImplemented);
        }
    }

    if ics.max_sfb > ics.num_swb {
        ics.max_sfb = 0;
        return Err(Error::InvalidData);
    }
    tracing::trace!(
        window_sequence = ics.window_sequence[0],
        max_sfb = ics.max_sfb,
        num_swb = ics.num_swb,
        num_window_groups = ics.num_window_groups,
        "ics info"
    );
    Ok(())
}

/// Decode section data (`decode_band_types`, table 4.46).
pub fn decode_band_types(
    gb: &mut BitReader<'_>,
    ics: &Ics,
    band_type: &mut [u8; 128],
) -> Result<()> {
    let bits = if ics.window_sequence[0] == EIGHT_SHORT_SEQUENCE {
        3
    } else {
        5
    };
    for g in 0..ics.num_window_groups {
        let mut k = 0;
        while k < ics.max_sfb {
            let mut sect_end = k;
            let sect_band_type = gb.get_bits(4) as u8;
            if sect_band_type == 12 {
                return Err(Error::InvalidData);
            }
            loop {
                let sect_len_incr = gb.get_bits(bits);
                sect_end += sect_len_incr as usize;
                if gb.bits_left() < 0 || sect_end > ics.max_sfb {
                    return Err(Error::InvalidData);
                }
                if sect_len_incr != (1 << bits) - 1 {
                    break;
                }
            }
            while k < sect_end {
                band_type[g * ics.max_sfb + k] = sect_band_type;
                k += 1;
            }
        }
    }
    Ok(())
}

/// Decode one raw scalefactor Huffman symbol, as the CCE gain parsing does
/// with `get_vlc2(gb, ff_vlc_scalefactors, 7, 3)`.
pub fn decode_scalefactor_symbol(gb: &mut BitReader<'_>) -> Result<i32> {
    let sym = scalefactor_huffman().decode(gb).ok_or(Error::InvalidData)?;
    Ok(i32::from(sym))
}

/// Decode scalefactors (`decode_scalefactors`, table 4.47).
pub fn decode_scalefactors(
    gb: &mut BitReader<'_>,
    ics: &Ics,
    band_type: &[u8; 128],
    sfo: &mut [i32; 128],
    global_gain: u32,
) -> Result<()> {
    let mut offset = [global_gain as i32, global_gain as i32 - NOISE_OFFSET, 0];
    let mut noise_flag = 1;
    let huff = scalefactor_huffman();

    for g in 0..ics.num_window_groups {
        for sfb in 0..ics.max_sfb {
            let idx = g * ics.max_sfb + sfb;
            match band_type[idx] {
                ZERO_BT => sfo[idx] = 0,
                INTENSITY_BT | INTENSITY_BT2 => {
                    offset[2] +=
                        huff.decode(gb).ok_or(Error::InvalidData)? as i32 - SCALE_DIFF_ZERO;
                    let clipped = offset[2].clamp(-155, 100);
                    sfo[idx] = clipped - 100;
                }
                NOISE_BT => {
                    if noise_flag > 0 {
                        noise_flag -= 1;
                        offset[1] += gb.get_bits(NOISE_PRE_BITS) as i32 - NOISE_PRE;
                    } else {
                        offset[1] +=
                            huff.decode(gb).ok_or(Error::InvalidData)? as i32 - SCALE_DIFF_ZERO;
                    }
                    let clipped = offset[1].clamp(-100, 155);
                    sfo[idx] = clipped;
                }
                _ => {
                    offset[0] +=
                        huff.decode(gb).ok_or(Error::InvalidData)? as i32 - SCALE_DIFF_ZERO;
                    if offset[0] > 255 {
                        return Err(Error::InvalidData);
                    }
                    sfo[idx] = offset[0] - 100;
                }
            }
        }
    }
    Ok(())
}

/// Convert integer scalefactors into dequantization factors
/// (`dequant_scalefactors`).
pub fn dequant_scalefactors(
    ics: &Ics,
    band_type: &[u8; 128],
    sfo: &[i32; 128],
    sf: &mut [f32; 128],
) {
    let tab = pow2sf_tab();
    let mut idx = 0;
    for _g in 0..ics.num_window_groups {
        for _sfb in 0..ics.max_sfb {
            sf[idx] = match band_type[idx] {
                ZERO_BT => 0.0,
                INTENSITY_BT | INTENSITY_BT2 => {
                    tab[(-sfo[idx] - 100 + POW_SF2_ZERO as i32) as usize]
                }
                NOISE_BT => -tab[(sfo[idx] + POW_SF2_ZERO as i32) as usize],
                _ => -tab[(sfo[idx] + POW_SF2_ZERO as i32) as usize],
            };
            idx += 1;
        }
    }
}

/// Pulse data (`Pulse`).
#[derive(Debug, Clone, Copy, Default)]
pub struct Pulse {
    pub num_pulse: usize,
    pub pos: [usize; 4],
    pub amp: [i32; 4],
}

/// Decode pulse data (`decode_pulses`, table 4.7).
pub fn decode_pulses(
    gb: &mut BitReader<'_>,
    pulse: &mut Pulse,
    swb_offset: &[u16],
    num_swb: usize,
) -> CoreResult<()> {
    pulse.num_pulse = gb.get_bits(2) as usize + 1;
    let pulse_swb = gb.get_bits(6) as usize;
    if pulse_swb >= num_swb {
        return Err(Error::InvalidData);
    }
    pulse.pos[0] = swb_offset[pulse_swb] as usize + gb.get_bits(5) as usize;
    if pulse.pos[0] >= swb_offset[num_swb] as usize {
        return Err(Error::InvalidData);
    }
    pulse.amp[0] = gb.get_bits(4) as i32;
    for i in 1..pulse.num_pulse {
        pulse.pos[i] = gb.get_bits(5) as usize + pulse.pos[i - 1];
        if pulse.pos[i] >= swb_offset[num_swb] as usize {
            return Err(Error::InvalidData);
        }
        pulse.amp[i] = gb.get_bits(4) as i32;
    }
    Ok(())
}
