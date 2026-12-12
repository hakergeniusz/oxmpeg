//! Temporary psychoacoustic model shim for M1.
//!
//! The real encoder uses FFmpeg's 3GPP TS26.403 model (`libavcodec/aacpsy.c`)
//! with spreading, absolute threshold of hearing, pre-echo control and a bit
//! reservoir.  M1 only needs the two numbers `search_for_quantizers_fast`
//! consumes, so this module supplies:
//!
//! - `threshold = energy * 0.001258925`, the initial 3GPP band threshold from
//!   `calc_thr_3gpp` (`aacpsy.c:702`), before spreading;
//! - `spread = 1.0`, i.e. no tonality information.
//!
//! This is a documented stand-in: it makes every non-empty band codeable and
//! lets the rate-distortion loop decide the scalefactors.  M2 replaces it with
//! the ported psy model.

use crate::coder::{NUM_SWB, PsyBand};

/// 3GPP initial threshold-to-energy ratio (`aacpsy.c`, `calc_thr_3gpp`).
pub const THRESHOLD_ENERGY_RATIO: f32 = 0.001258925;

/// Compute one [`PsyBand`] per scalefactor band from the MDCT coefficients.
pub fn analyze_bands(coeffs: &[f32; 1024], swb_offset: &[u16; NUM_SWB + 1]) -> [PsyBand; NUM_SWB] {
    let mut bands = [PsyBand::default(); NUM_SWB];
    for (g, band) in bands.iter_mut().enumerate() {
        let start = swb_offset[g] as usize;
        let end = swb_offset[g + 1] as usize;
        let energy: f32 = coeffs[start..end].iter().map(|c| c * c).sum();
        *band = PsyBand {
            energy,
            threshold: energy * THRESHOLD_ENERGY_RATIO,
            spread: 1.0,
        };
    }
    bands
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threshold_is_fraction_of_energy() {
        let mut coeffs = [0.0f32; 1024];
        coeffs[0] = 2.0;
        let mut offset = [0u16; NUM_SWB + 1];
        for (i, o) in offset.iter_mut().enumerate() {
            *o = (i * 1024 / NUM_SWB) as u16;
        }
        let bands = analyze_bands(&coeffs, &offset);
        assert_eq!(bands[0].energy, 4.0);
        assert_eq!(bands[0].threshold, 4.0 * THRESHOLD_ENERGY_RATIO);
        assert_eq!(bands[0].spread, 1.0);
        assert_eq!(bands[1].energy, 0.0);
    }
}
