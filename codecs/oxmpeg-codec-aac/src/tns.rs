//! Temporal Noise Shaping, ported from FFmpeg `libavcodec/aac/aacdec.c`
//! (`ff_aac_decode_tns`) and `aacdec_dsp_template.c` (`apply_tns`), with the
//! float Levinson recursion from `libavcodec/lpc_functions.h`.

use oxmpeg_core::error::{Error, Result};

use crate::bitreader::BitReader;
use crate::ics::{AacProfile, Ics};
use crate::tables::TNS_TMP2_MAP;

/// `TNS_MAX_ORDER` from `libavcodec/aac.h`.
pub const TNS_MAX_ORDER: usize = 20;

/// `TemporalNoiseShaping`.
#[derive(Debug, Clone)]
pub struct Tns {
    pub present: bool,
    pub n_filt: [usize; 8],
    pub length: [[usize; 4]; 8],
    pub direction: [[bool; 4]; 8],
    pub order: [[usize; 4]; 8],
    pub coef: [[[f32; TNS_MAX_ORDER]; 4]; 8],
}

impl Default for Tns {
    fn default() -> Self {
        Self {
            present: false,
            n_filt: [0; 8],
            length: [[0; 4]; 8],
            direction: [[false; 4]; 8],
            order: [[0; 4]; 8],
            coef: [[[0.0; TNS_MAX_ORDER]; 4]; 8],
        }
    }
}

/// Decode TNS data (`ff_aac_decode_tns`, table 4.48).
pub fn decode_tns(
    gb: &mut BitReader<'_>,
    tns: &mut Tns,
    ics: &Ics,
    profile: AacProfile,
) -> Result<()> {
    let is8 = ics.window_sequence[0] == crate::ics::EIGHT_SHORT_SEQUENCE;
    let tns_max_order = if is8 {
        7
    } else if profile == AacProfile::Main {
        20
    } else {
        12
    };

    for w in 0..ics.num_windows {
        let n_filt = gb.get_bits(if is8 { 1 } else { 2 }) as usize;
        tns.n_filt[w] = n_filt;
        if n_filt == 0 {
            continue;
        }
        let coef_res = gb.get_bit();
        for filt in 0..n_filt {
            tns.length[w][filt] = gb.get_bits(if is8 { 4 } else { 6 }) as usize;
            tns.order[w][filt] = gb.get_bits(if is8 { 3 } else { 5 }) as usize;
            if tns.order[w][filt] > tns_max_order {
                tns.order[w][filt] = 0;
                return Err(Error::InvalidData);
            }
            if tns.order[w][filt] != 0 {
                tns.direction[w][filt] = gb.get_bit();
                let coef_compress = gb.get_bit();
                let coef_len = coef_res as usize + 3 - coef_compress as usize;
                let tmp2_idx = 2 * coef_compress as usize + coef_res as usize;
                for i in 0..tns.order[w][filt] {
                    tns.coef[w][filt][i] = TNS_TMP2_MAP[tmp2_idx][gb.get_bits(coef_len) as usize];
                }
            }
        }
    }
    Ok(())
}

/// Float Levinson recursion: `compute_lpc_coefs` as called by the TNS
/// decoder, with `lpc_stride = 0` and `normalize = 0`.
///
/// With normalization off FFmpeg skips the autocorrelation correction of
/// `r` entirely, so each reflection coefficient is just `-autoc[i]` before
/// the butterfly updates.
fn compute_lpc_coefs(autoc: &[f32], max_order: usize, lpc: &mut [f32]) {
    for i in 0..max_order {
        let r = -autoc[i];
        lpc[i] = r;
        for j in 0..(i + 1) >> 1 {
            let f = lpc[j];
            let b = lpc[i - 1 - j];
            lpc[j] = f + r * b;
            lpc[i - 1 - j] = b + r * f;
        }
    }
}

/// Apply the TNS filters (`apply_tns`); `decode` selects the all-pole (1)
/// or all-zero (0) direction.
pub fn apply_tns(coeffs: &mut [f32; 1024], tns: &Tns, ics: &Ics, decode: bool) {
    let mmm = ics.tns_max_bands.min(ics.max_sfb);
    if mmm == 0 {
        return;
    }
    for w in 0..ics.num_windows {
        let mut bottom = ics.num_swb;
        for filt in 0..tns.n_filt[w] {
            let top = bottom;
            bottom = top.saturating_sub(tns.length[w][filt]);
            let order = tns.order[w][filt];
            if order == 0 {
                continue;
            }

            let mut lpc = [0.0f32; TNS_MAX_ORDER];
            compute_lpc_coefs(&tns.coef[w][filt], order, &mut lpc);

            let start_band = ics.swb_offset[bottom.min(mmm)] as usize;
            let end_band = ics.swb_offset[top.min(mmm)] as usize;
            if end_band <= start_band {
                continue;
            }
            let size = end_band - start_band;
            let inc: isize = if tns.direction[w][filt] { -1 } else { 1 };
            let mut start = if tns.direction[w][filt] {
                end_band - 1
            } else {
                start_band
            };
            start += w * 128;

            if decode {
                for m in 0..size {
                    for i in 1..=m.min(order) {
                        let src = (start as isize - (i as isize) * inc) as usize;
                        coeffs[start] -= coeffs[src] * lpc[i - 1];
                    }
                    start = (start as isize + inc) as usize;
                }
            } else {
                let mut tmp = [0.0f32; TNS_MAX_ORDER + 1];
                for m in 0..size {
                    tmp[0] = coeffs[start];
                    for i in 1..=m.min(order) {
                        coeffs[start] += tmp[i] * lpc[i - 1];
                    }
                    for i in (1..=order).rev() {
                        tmp[i] = tmp[i - 1];
                    }
                    start = (start as isize + inc) as usize;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ics::ONLY_LONG_SEQUENCE;
    use crate::tables::{NUM_SWB_1024, SWB_OFFSET_1024};

    #[test]
    fn lpc_recursion_matches_known_case() {
        // For order 1, lpc[0] = -autoc[0].
        let mut lpc = [0.0f32; TNS_MAX_ORDER];
        compute_lpc_coefs(&[0.5], 1, &mut lpc);
        assert_eq!(lpc[0], -0.5);
    }

    #[test]
    fn apply_tns_is_identity_for_zero_order() {
        let ics = Ics {
            max_sfb: 1,
            num_swb: NUM_SWB_1024[4] as usize,
            swb_offset: SWB_OFFSET_1024[4],
            tns_max_bands: crate::tables::TNS_MAX_BANDS_1024[4] as usize,
            window_sequence: [ONLY_LONG_SEQUENCE; 2],
            ..Default::default()
        };
        let mut tns = Tns::default();
        tns.n_filt[0] = 1;
        tns.order[0][0] = 0;
        let mut coeffs = [1.0f32; 1024];
        apply_tns(&mut coeffs, &tns, &ics, true);
        assert_eq!(coeffs, [1.0f32; 1024]);
    }
}
