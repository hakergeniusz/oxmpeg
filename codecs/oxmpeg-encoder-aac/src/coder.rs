//! Single-channel-element encoding for AAC-LC long windows, ported from
//! FFmpeg `libavcodec/aaccoder.c` (`search_for_quantizers_fast`) and
//! `libavcodec/aacenc.c` (`put_ics_info`, `encode_band_info`,
//! `encode_scale_factors`, `encode_spectral_coeffs`,
//! `encode_individual_channel`).
//!
//! M1 scope: mono, `ONLY_LONG_SEQUENCE`, no TNS/PNS/M-S/I-S/pulse.  Sections
//! are written by a simple greedy grouper instead of FFmpeg's trellis
//! (`codebook_trellis_rate`); the bitstream is equally valid, only slightly
//! less bit-efficient.

use crate::bitwriter::BitWriter;
use crate::quant::{abs_pow34, encode_band, find_max_val, find_min_book, quantize_band_cost};
use crate::tables::{
    SCALE_DIFF_ZERO, SCALE_MAX_DIFF, SCALE_ONE_POS, SCALEFACTOR_BITS, SCALEFACTOR_CODES,
    SWB_SIZES_1024_44100,
};

/// Number of scalefactor bands for a 1024 window at 44.1 kHz
/// (`NUM_SWB_1024[4]`).
pub const NUM_SWB: usize = SWB_SIZES_1024_44100.len();

/// Maximum section length the 5-bit long-window section field can express
/// without the escape value 31.
const MAX_SECTION_LEN: usize = 30;

/// One psychoacoustic band as far as the M1 encoder needs it
/// (`FFPsyBand` subset).
#[derive(Debug, Clone, Copy, Default)]
pub struct PsyBand {
    /// Band energy (sum of squared MDCT coefficients).
    pub energy: f32,
    /// Masking threshold.
    pub threshold: f32,
    /// Tonality spread indicator in `[0, 2]`.
    pub spread: f32,
}

/// `SingleChannelElement` subset used by M1.
#[derive(Debug, Clone)]
pub struct SingleChannelElement {
    /// MDCT coefficients (encoder scale, 32768).
    pub coeffs: [f32; 1024],
    /// Scalefactor index (global gain) per band.  `i32` like FFmpeg's
    /// `SingleChannelElement::sf_idx`, which the search may step below 60
    /// before the final clamp.
    pub sf_idx: [i32; 128],
    /// Codebook per band.
    pub band_type: [u8; 128],
    /// Bands that carry no spectral data.
    pub zeroes: [u8; 128],
    /// Highest coded band + 1.
    pub max_sfb: usize,
    /// Scalefactor band sizes for this frame.
    pub swb_sizes: &'static [u8; NUM_SWB],
    /// Cumulative scalefactor band offsets (length NUM_SWB + 1).
    pub swb_offset: [u16; NUM_SWB + 1],
}

impl Default for SingleChannelElement {
    fn default() -> Self {
        let mut swb_offset = [0u16; NUM_SWB + 1];
        for (i, &s) in SWB_SIZES_1024_44100.iter().enumerate() {
            swb_offset[i + 1] = swb_offset[i] + s as u16;
        }
        Self {
            coeffs: [0.0; 1024],
            sf_idx: [0; 128],
            band_type: [0; 128],
            zeroes: [0; 128],
            max_sfb: 0,
            swb_sizes: &SWB_SIZES_1024_44100,
            swb_offset,
        }
    }
}

impl SingleChannelElement {
    /// Reset the per-frame state, keeping the band layout.
    pub fn reset(&mut self) {
        self.coeffs = [0.0; 1024];
        self.sf_idx = [0; 128];
        self.band_type = [0; 128];
        self.zeroes = [0; 128];
        self.max_sfb = 0;
    }

    /// Byte offset of band `g` inside [`Self::coeffs`].
    pub fn band_start(&self, g: usize) -> usize {
        self.swb_offset[g] as usize
    }

    /// `adjust_frame_information`'s per-channel part: trim trailing zero
    /// bands and derive `max_sfb`.
    ///
    /// Bands that the quantizer left with codebook 0 but that are not marked
    /// zero would make the decoder read no scalefactor while the encoder
    /// writes one, desynchronising the stream.  Codebook 0 means every
    /// quantized coefficient is zero, so marking such a band zero is
    /// bit-optimal and keeps both sides consistent (a documented divergence
    /// from FFmpeg's fast coder, which can emit that inconsistent state).
    pub fn finalize_bands(&mut self) {
        for g in 0..NUM_SWB {
            if self.zeroes[g] == 0 && self.band_type[g] == 0 {
                self.zeroes[g] = 1;
            }
        }
        let mut maxsfb = NUM_SWB;
        while maxsfb > 0 && self.zeroes[maxsfb - 1] != 0 {
            maxsfb -= 1;
        }
        self.max_sfb = maxsfb;
    }
}

/// `search_for_quantizers_fast` (`aaccoder.c`).
///
/// `psy` holds one [`PsyBand`] per scalefactor band; `lambda` is the
/// rate-distortion lambda, `bit_rate`/`sample_rate`/`channels` size the
/// per-frame bit budget.
pub fn search_for_quantizers_fast(
    sce: &mut SingleChannelElement,
    psy: &[PsyBand; NUM_SWB],
    lambda: f32,
    bit_rate: i64,
    sample_rate: u32,
    channels: usize,
) {
    let mut destbits =
        bit_rate as f64 * 1024.0 / sample_rate as f64 / channels as f64 * (lambda / 120.0) as f64;
    // For values above this the decoder might end up in an endless loop due
    // to always having more bits than what can be encoded.
    destbits = destbits.min(5800.0);
    let destbits = destbits as i32;

    let mut dists = [0.0f32; 128];
    let mut uplims = [0.0f32; 128];
    let mut maxvals = [0.0f32; 128];
    let mut minthr = f32::INFINITY;
    let mut allz = false;

    for g in 0..NUM_SWB {
        let band = &psy[g];
        let mut nz = false;
        // One window in a group: uplim is just this band's threshold.
        let uplim = band.threshold;
        if band.energy <= band.threshold || band.threshold == 0.0 {
            sce.zeroes[g] = 1;
        } else {
            nz = true;
        }
        uplims[g] = uplim * 512.0;
        sce.band_type[g] = 0;
        sce.zeroes[g] = u8::from(!nz);
        if nz {
            minthr = minthr.min(uplim);
        }
        allz |= nz;
    }
    for g in 0..NUM_SWB {
        if sce.zeroes[g] != 0 {
            sce.sf_idx[g] = SCALE_ONE_POS;
            continue;
        }
        let v = SCALE_ONE_POS as f32 + ((uplims[g] / minthr).log2() * 4.0).min(59.0);
        sce.sf_idx[g] = v as i32;
    }

    if !allz {
        return;
    }

    let mut scoefs = [0.0f32; 1024];
    abs_pow34(&mut scoefs, &sce.coeffs);

    let mut start = 0usize;
    for g in 0..NUM_SWB {
        maxvals[g] = find_max_val(1, sce.swb_sizes[g] as usize, &scoefs[start..]);
        start += sce.swb_sizes[g] as usize;
    }

    // Two-loop search: outer loop improves quality, inner loop fits the bit
    // budget by stepping scalefactors.
    let mut its = 0;
    loop {
        let mut minscaler = sce.sf_idx[0];
        let mut qstep: i32 = if its > 0 { 1 } else { 32 };
        loop {
            let mut prev: i32 = -1;
            let mut tbits: i32 = 0;
            let mut start = 0usize;
            for g in 0..NUM_SWB {
                let size = sce.swb_sizes[g] as usize;
                if sce.zeroes[g] != 0 || sce.sf_idx[g] >= 218 {
                    start += size;
                    continue;
                }
                minscaler = minscaler.min(sce.sf_idx[g]);
                let sf = sce.sf_idx[g];
                let cb = find_min_book(maxvals[g], sf);
                let bc = quantize_band_cost(
                    &sce.coeffs[start..start + size],
                    &scoefs[start..start + size],
                    size,
                    sf,
                    cb,
                    1.0,
                    f32::INFINITY,
                );
                let mut bits = bc.bits;
                dists[g] = bc.cost - bits as f32;
                if prev != -1 {
                    bits += SCALEFACTOR_BITS[(sf - prev + SCALE_DIFF_ZERO) as usize] as i32;
                }
                tbits += bits;
                start += size;
                prev = sf;
            }
            if tbits > destbits {
                for sf in sce.sf_idx.iter_mut() {
                    if *sf < 218 - qstep {
                        *sf += qstep;
                    }
                }
            } else {
                for sf in sce.sf_idx.iter_mut() {
                    if *sf > 60 - qstep {
                        *sf -= qstep;
                    }
                }
            }
            qstep >>= 1;
            if qstep == 0 && tbits > (destbits as f32 * 1.02) as i32 && sce.sf_idx[0] < 217 {
                qstep = 1;
            }
            if qstep == 0 {
                break;
            }
        }

        let mut fflag = false;
        let minscaler = minscaler.clamp(60, 255 - SCALE_MAX_DIFF);
        for g in 0..NUM_SWB {
            let prevsc = sce.sf_idx[g];
            if dists[g] > uplims[g] && sce.sf_idx[g] > 60 {
                if find_min_book(maxvals[g], sce.sf_idx[g] - 1) != 0 {
                    sce.sf_idx[g] -= 1;
                } else {
                    // Try to make sure there is some energy in every band.
                    sce.sf_idx[g] -= 2;
                }
            }
            let sf = sce.sf_idx[g].clamp(minscaler, minscaler + SCALE_MAX_DIFF);
            sce.sf_idx[g] = sf.min(219);
            if sce.sf_idx[g] != prevsc {
                fflag = true;
            }
            sce.band_type[g] = find_min_book(maxvals[g], sce.sf_idx[g]);
        }
        its += 1;
        if !(fflag && its < 10) {
            break;
        }
    }
}

/// `put_ics_info` for a long window without prediction.
fn put_ics_info(bw: &mut BitWriter, max_sfb: usize) {
    bw.put_bits(1, 0); // ics_reserved bit
    bw.put_bits(2, 0); // ONLY_LONG_SEQUENCE
    bw.put_bits(1, 0); // sine window
    bw.put_bits(6, max_sfb as u32);
    bw.put_bits(1, 0); // no predictor
}

/// Section data (`encode_band_info` with a greedy sectioner).
fn encode_band_info(bw: &mut BitWriter, sce: &SingleChannelElement) {
    let mut i = 0;
    while i < sce.max_sfb {
        // Zeroed bands are coded with codebook 0 so the decoder reads no
        // scalefactor for them.
        let cb = if sce.zeroes[i] != 0 {
            0
        } else {
            sce.band_type[i].max(1)
        };
        let mut len = 1;
        while i + len < sce.max_sfb && len < MAX_SECTION_LEN {
            let next_cb = if sce.zeroes[i + len] != 0 {
                0
            } else {
                sce.band_type[i + len].max(1)
            };
            if next_cb != cb {
                break;
            }
            len += 1;
        }
        bw.put_bits(4, cb as u32);
        bw.put_bits(5, len as u32);
        i += len;
    }
}

/// Scalefactor data (`encode_scale_factors`).
fn encode_scale_factors(bw: &mut BitWriter, sce: &SingleChannelElement) {
    let mut off_sf = sce.sf_idx[0];
    for i in 0..sce.max_sfb {
        if sce.zeroes[i] != 0 {
            continue;
        }
        let sf = sce.sf_idx[i];
        let diff = sf - off_sf;
        off_sf = sf;
        let idx = diff + SCALE_DIFF_ZERO;
        debug_assert!(
            (0..=120).contains(&idx),
            "scalefactor delta {diff} out of range"
        );
        bw.put_bits(
            SCALEFACTOR_BITS[idx as usize] as u32,
            SCALEFACTOR_CODES[idx as usize],
        );
    }
}

/// Spectral data (`encode_spectral_coeffs`).
fn encode_spectral_coeffs(bw: &mut BitWriter, sce: &SingleChannelElement, lambda: f32) {
    let mut start = 0;
    for i in 0..sce.max_sfb {
        let size = sce.swb_sizes[i] as usize;
        if sce.zeroes[i] != 0 {
            start += size;
            continue;
        }
        let cb = sce.band_type[i].max(1);
        encode_band(
            bw,
            &sce.coeffs[start..start + size],
            size,
            sce.sf_idx[i],
            cb,
            lambda,
        );
        start += size;
    }
}

/// `encode_individual_channel` for a mono SCE, including the 3-bit element
/// header.
pub fn encode_sce(bw: &mut BitWriter, sce: &SingleChannelElement, lambda: f32) {
    bw.put_bits(3, 0); // TYPE_SCE
    bw.put_bits(4, 0); // element_instance_tag
    bw.put_bits(8, sce.sf_idx[0] as u32); // global_gain
    put_ics_info(bw, sce.max_sfb);
    encode_band_info(bw, sce);
    encode_scale_factors(bw, sce);
    bw.put_bits(1, 0); // pulse_data_present
    bw.put_bits(1, 0); // tns_data_present
    bw.put_bits(1, 0); // gain_control_data_present
    encode_spectral_coeffs(bw, sce, lambda);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swb_layout_covers_1024() {
        let sce = SingleChannelElement::default();
        assert_eq!(NUM_SWB, 49);
        assert_eq!(sce.swb_offset[NUM_SWB], 1024);
        let sum: u16 = sce.swb_sizes.iter().map(|&s| s as u16).sum();
        assert_eq!(sum, 1024);
    }

    #[test]
    fn pow_tables_are_normalized() {
        let z = crate::tables::POW_SF2_ZERO;
        assert!((crate::tables::pow2sf_tab()[z] - 1.0).abs() < 1e-6);
        assert!((crate::tables::pow34sf_tab()[z] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn codebook_vectors_match_huffman_sizes() {
        for cb in 1..=11usize {
            let dim = if cb >= 5 { 2 } else { 4 };
            assert_eq!(
                crate::tables::CODEBOOK_VECTORS[cb - 1].len(),
                crate::tables::SPECTRAL_CODES[cb - 1].len() * dim,
                "codebook {cb}"
            );
        }
    }
}
