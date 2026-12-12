//! Single-channel-element encoding for AAC-LC, ported from FFmpeg
//! `libavcodec/aaccoder.c` (`search_for_quantizers_fast`) and
//! `libavcodec/aacenc.c` (`put_ics_info`, `encode_band_info`,
//! `encode_scale_factors`, `encode_spectral_coeffs`,
//! `encode_individual_channel`, `adjust_frame_information`).
//!
//! Scope: mono, no TNS/PNS/M-S/I-S/pulse.  Sections are written by a simple
//! greedy grouper instead of FFmpeg's trellis (`codebook_trellis_rate`); the
//! bitstream is equally valid, only slightly less bit-efficient.  Short
//! windows (8 x 128) and the four window sequences are supported; the
//! scalefactor-band tables follow `ics.num_windows`.

use crate::bitwriter::BitWriter;
use crate::quant::{abs_pow34, encode_band, find_max_val, find_min_book, quantize_band_cost};
use crate::tables::{
    SCALE_DIFF_ZERO, SCALE_MAX_DIFF, SCALE_ONE_POS, SCALEFACTOR_BITS, SCALEFACTOR_CODES,
    SWB_SIZES_128_44100, SWB_SIZES_1024_44100,
};

/// Window sequence: only long windows (2-bit field value 0).
pub const ONLY_LONG_SEQUENCE: u8 = 0;
/// Window sequence: long then short (2-bit field value 1).
pub const LONG_START_SEQUENCE: u8 = 1;
/// Window sequence: eight short windows (2-bit field value 2).
pub const EIGHT_SHORT_SEQUENCE: u8 = 2;
/// Window sequence: short then long (2-bit field value 3).
pub const LONG_STOP_SEQUENCE: u8 = 3;

/// Maximum scalefactor bands per window (128-window layout at 8 kHz).
pub const MAX_SFB_PER_WINDOW: usize = 16;
/// Maximum scalefactor bands in the 1024-window layout at 44.1 kHz.
pub const MAX_SWB: usize = 49;
/// Maximum number of windows in a frame.
pub const MAX_WINDOWS: usize = 8;

/// Number of scalefactor bands for a 1024 window at 44.1 kHz
/// (`NUM_SWB_1024[4]`).
pub const NUM_SWB_LONG: usize = SWB_SIZES_1024_44100.len();
/// Number of scalefactor bands for a 128 window at 44.1 kHz
/// (`NUM_SWB_128[4]`).
pub const NUM_SWB_SHORT: usize = SWB_SIZES_128_44100.len();

/// Maximum section length the 5-bit long-window section field can express
/// without the escape value 31.
const MAX_SECTION_LEN_LONG: usize = 30;
/// Maximum section length the 3-bit short-window section field can express
/// without the escape value 7.
const MAX_SECTION_LEN_SHORT: usize = 6;

/// One psychoacoustic band as far as the encoder needs it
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

/// `SingleChannelElement` subset used so far.
#[derive(Debug, Clone)]
pub struct SingleChannelElement {
    /// MDCT coefficients in the AAC layout (window `w` starts at `w*128`).
    pub coeffs: [f32; 1024],
    /// Scalefactor index (global gain) per (window, band).  `i32` like
    /// FFmpeg's `SingleChannelElement::sf_idx`, which the search may step
    /// below 60 before the final clamp.
    pub sf_idx: [i32; 128],
    /// Codebook per (window, band).
    pub band_type: [u8; 128],
    /// Bands that carry no spectral data.
    pub zeroes: [u8; 128],
    /// Highest coded band + 1.
    pub max_sfb: usize,
    /// Current window sequence (`window_sequence[0]`).
    pub window_sequence: u8,
    /// Whether the current/previous window is a KBD window
    /// (`use_kb_window`).
    pub use_kb_window: [bool; 2],
    /// 1 for long sequences, 8 for `EIGHT_SHORT_SEQUENCE`.
    pub num_windows: usize,
    /// Windows per group, non-zero only at group starts (`group_len`).
    pub group_len: [u8; 8],
    /// Scalefactor bands in the current window layout.
    pub num_swb: usize,
    /// Scalefactor band sizes for this frame (`ics.swb_sizes`).
    pub swb_sizes: &'static [u8],
    /// Cumulative scalefactor band offsets within one window.
    pub swb_offset: [u16; MAX_SWB + 1],
}

impl Default for SingleChannelElement {
    fn default() -> Self {
        let mut sce = Self {
            coeffs: [0.0; 1024],
            sf_idx: [0; 128],
            band_type: [0; 128],
            zeroes: [0; 128],
            max_sfb: 0,
            window_sequence: ONLY_LONG_SEQUENCE,
            use_kb_window: [false; 2],
            num_windows: 1,
            group_len: [0; 8],
            num_swb: NUM_SWB_LONG,
            swb_sizes: &SWB_SIZES_1024_44100,
            swb_offset: [0; MAX_SWB + 1],
        };
        sce.set_window(ONLY_LONG_SEQUENCE, [false; 2], [1, 0, 0, 0, 0, 0, 0, 0]);
        sce
    }
}

impl SingleChannelElement {
    /// Select the window layout of this frame (`ics` fields from
    /// `aac_encode_frame`).
    pub fn set_window(&mut self, sequence: u8, kb_window: [bool; 2], grouping: [u8; 8]) {
        self.window_sequence = sequence;
        self.use_kb_window = kb_window;
        if sequence == EIGHT_SHORT_SEQUENCE {
            self.num_windows = MAX_WINDOWS;
            self.num_swb = NUM_SWB_SHORT;
            self.swb_sizes = &SWB_SIZES_128_44100;
            self.group_len = grouping;
        } else {
            self.num_windows = 1;
            self.num_swb = NUM_SWB_LONG;
            self.swb_sizes = &SWB_SIZES_1024_44100;
            self.group_len = [0; 8];
            self.group_len[0] = 1;
        }
        self.swb_offset = [0; MAX_SWB + 1];
        let mut off = 0u16;
        for (g, &size) in self.swb_sizes.iter().enumerate() {
            self.swb_offset[g] = off;
            off += size as u16;
            self.swb_offset[g + 1] = off;
        }
    }

    /// Reset the per-frame state, keeping the window layout.
    pub fn reset(&mut self) {
        self.coeffs = [0.0; 1024];
        self.sf_idx = [0; 128];
        self.band_type = [0; 128];
        self.zeroes = [0; 128];
        self.max_sfb = 0;
    }

    /// Byte offset of band `g` inside one window of [`Self::coeffs`].
    pub fn band_start(&self, g: usize) -> usize {
        self.swb_offset[g] as usize
    }

    /// `adjust_frame_information`'s per-channel part: compute `max_sfb`
    /// across window groups and propagate group zero flags.
    ///
    /// Bands that the quantizer left with codebook 0 but that are not marked
    /// zero would make the decoder read no scalefactor while the encoder
    /// writes one, desynchronising the stream.  Codebook 0 means every
    /// quantized coefficient is zero, so marking such a band zero is
    /// bit-optimal and keeps both sides consistent (a documented divergence
    /// from FFmpeg's fast coder, which can emit that inconsistent state).
    pub fn finalize_bands(&mut self) {
        let mut w = 0;
        while w < self.num_windows {
            for g in 0..MAX_SFB_PER_WINDOW {
                if self.zeroes[w * 16 + g] == 0 && self.band_type[w * 16 + g] == 0 {
                    self.zeroes[w * 16 + g] = 1;
                }
            }
            w += self.group_len[w] as usize;
        }

        let mut maxsfb = 0;
        let mut w = 0;
        while w < self.num_windows {
            let gl = self.group_len[w] as usize;
            let mut cmaxsfb = self.num_swb;
            while cmaxsfb > 0 && self.zeroes[w * 16 + cmaxsfb - 1] != 0 {
                cmaxsfb -= 1;
            }
            maxsfb = maxsfb.max(cmaxsfb);
            w += gl;
        }
        self.max_sfb = maxsfb;

        // Adjust zero bands for window groups.
        let mut w = 0;
        while w < self.num_windows {
            let gl = self.group_len[w] as usize;
            for g in 0..self.max_sfb {
                let mut i = 1u8;
                for w2 in w..w + gl {
                    if self.zeroes[w2 * 16 + g] == 0 {
                        i = 0;
                        break;
                    }
                }
                self.zeroes[w * 16 + g] = i;
            }
            w += gl;
        }
    }
}

/// `search_for_quantizers_fast` (`aaccoder.c`).
///
/// `psy` holds one [`PsyBand`] per (window, scalefactor band) slot; `lambda`
/// is the rate-distortion lambda, `bit_rate`/`sample_rate`/`channels` size
/// the per-frame bit budget.
pub fn search_for_quantizers_fast(
    sce: &mut SingleChannelElement,
    psy: &[PsyBand; 128],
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
    let num_windows = sce.num_windows;
    let num_swb = sce.num_swb;

    // Determine zero bands and upper limits.
    let mut w = 0;
    while w < num_windows {
        let gl = sce.group_len[w] as usize;
        for g in 0..num_swb {
            let mut nz = false;
            let mut uplim = 0.0f32;
            for w2 in 0..gl {
                let band = &psy[(w + w2) * 16 + g];
                uplim += band.threshold;
                if band.energy <= band.threshold || band.threshold == 0.0 {
                    sce.zeroes[(w + w2) * 16 + g] = 1;
                    continue;
                }
                nz = true;
            }
            uplims[w * 16 + g] = uplim * 512.0;
            sce.band_type[w * 16 + g] = 0;
            sce.zeroes[w * 16 + g] = u8::from(!nz);
            if nz {
                minthr = minthr.min(uplim);
            }
            allz |= nz;
        }
        w += gl;
    }
    let mut w = 0;
    while w < num_windows {
        for g in 0..num_swb {
            if sce.zeroes[w * 16 + g] != 0 {
                sce.sf_idx[w * 16 + g] = SCALE_ONE_POS;
                continue;
            }
            let v = SCALE_ONE_POS as f32 + ((uplims[w * 16 + g] / minthr).log2() * 4.0).min(59.0);
            sce.sf_idx[w * 16 + g] = v as i32;
        }
        w += sce.group_len[w] as usize;
    }

    if !allz {
        return;
    }

    let mut scoefs = [0.0f32; 1024];
    abs_pow34(&mut scoefs, &sce.coeffs);

    let mut w = 0;
    while w < num_windows {
        let gl = sce.group_len[w] as usize;
        let mut start = w * 128;
        for g in 0..num_swb {
            maxvals[w * 16 + g] = find_max_val(gl, sce.swb_sizes[g] as usize, &scoefs[start..]);
            start += sce.swb_sizes[g] as usize;
        }
        w += gl;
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
            let mut w = 0;
            while w < num_windows {
                let gl = sce.group_len[w] as usize;
                let mut start = w * 128;
                for g in 0..num_swb {
                    let size = sce.swb_sizes[g] as usize;
                    if sce.zeroes[w * 16 + g] != 0 || sce.sf_idx[w * 16 + g] >= 218 {
                        start += size;
                        continue;
                    }
                    minscaler = minscaler.min(sce.sf_idx[w * 16 + g]);
                    let sf = sce.sf_idx[w * 16 + g];
                    let cb = find_min_book(maxvals[w * 16 + g], sf);
                    let mut bits = 0i32;
                    let mut dist = 0.0f32;
                    for w2 in 0..gl {
                        let off = start + w2 * 128;
                        let bc = quantize_band_cost(
                            &sce.coeffs[off..off + size],
                            &scoefs[off..off + size],
                            size,
                            sf,
                            cb,
                            1.0,
                            f32::INFINITY,
                        );
                        bits += bc.bits;
                        dist += bc.cost;
                    }
                    dists[w * 16 + g] = dist - bits as f32;
                    if prev != -1 {
                        bits += SCALEFACTOR_BITS[(sf - prev + SCALE_DIFF_ZERO) as usize] as i32;
                    }
                    tbits += bits;
                    start += size;
                    prev = sf;
                }
                w += gl;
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
        let mut w = 0;
        while w < num_windows {
            for g in 0..num_swb {
                let idx = w * 16 + g;
                let prevsc = sce.sf_idx[idx];
                if dists[idx] > uplims[idx] && sce.sf_idx[idx] > 60 {
                    if find_min_book(maxvals[idx], sce.sf_idx[idx] - 1) != 0 {
                        sce.sf_idx[idx] -= 1;
                    } else {
                        // Try to make sure there is some energy in every band.
                        sce.sf_idx[idx] -= 2;
                    }
                }
                let sf = sce.sf_idx[idx].clamp(minscaler, minscaler + SCALE_MAX_DIFF);
                sce.sf_idx[idx] = sf.min(219);
                if sce.sf_idx[idx] != prevsc {
                    fflag = true;
                }
                sce.band_type[idx] = find_min_book(maxvals[idx], sce.sf_idx[idx]);
            }
            w += sce.group_len[w] as usize;
        }
        its += 1;
        if !(fflag && its < 10) {
            break;
        }
    }
}

/// `put_ics_info` for AAC-LC (no prediction).
fn put_ics_info(bw: &mut BitWriter, sce: &SingleChannelElement) {
    bw.put_bits(1, 0); // ics_reserved bit
    bw.put_bits(2, sce.window_sequence as u32);
    bw.put_bits(1, u32::from(sce.use_kb_window[0]));
    if sce.window_sequence != EIGHT_SHORT_SEQUENCE {
        bw.put_bits(6, sce.max_sfb as u32);
        bw.put_bits(1, 0); // no predictor
    } else {
        bw.put_bits(4, sce.max_sfb as u32);
        for w in 1..MAX_WINDOWS {
            bw.put_bits(1, u32::from(sce.group_len[w] == 0));
        }
    }
}

/// Codebook written for band `g` of the group starting at window `w`.
fn section_codebook(sce: &SingleChannelElement, w: usize, g: usize) -> u8 {
    // Zeroed bands are coded with codebook 0 so the decoder reads no
    // scalefactor for them.
    if sce.zeroes[w * 16 + g] != 0 {
        0
    } else {
        sce.band_type[w * 16 + g].max(1)
    }
}

/// Section data (`encode_band_info` with a greedy sectioner).
fn encode_band_info(bw: &mut BitWriter, sce: &SingleChannelElement) {
    let max_len = if sce.window_sequence == EIGHT_SHORT_SEQUENCE {
        MAX_SECTION_LEN_SHORT
    } else {
        MAX_SECTION_LEN_LONG
    };
    let len_bits = if sce.window_sequence == EIGHT_SHORT_SEQUENCE {
        3
    } else {
        5
    };
    let mut w = 0;
    while w < sce.num_windows {
        let mut i = 0;
        while i < sce.max_sfb {
            let cb = section_codebook(sce, w, i);
            let mut len = 1;
            while i + len < sce.max_sfb && len < max_len {
                if section_codebook(sce, w, i + len) != cb {
                    break;
                }
                len += 1;
            }
            bw.put_bits(4, cb as u32);
            bw.put_bits(len_bits, len as u32);
            i += len;
        }
        w += sce.group_len[w] as usize;
    }
}

/// Scalefactor data (`encode_scale_factors`).
fn encode_scale_factors(bw: &mut BitWriter, sce: &SingleChannelElement) {
    let mut off_sf = sce.sf_idx[0];
    let mut w = 0;
    while w < sce.num_windows {
        for i in 0..sce.max_sfb {
            if sce.zeroes[w * 16 + i] != 0 {
                continue;
            }
            let sf = sce.sf_idx[w * 16 + i];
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
        w += sce.group_len[w] as usize;
    }
}

/// Spectral data (`encode_spectral_coeffs`).
fn encode_spectral_coeffs(bw: &mut BitWriter, sce: &SingleChannelElement, lambda: f32) {
    let mut w = 0;
    while w < sce.num_windows {
        let gl = sce.group_len[w] as usize;
        let mut start = 0;
        for i in 0..sce.max_sfb {
            let size = sce.swb_sizes[i] as usize;
            if sce.zeroes[w * 16 + i] != 0 {
                start += size;
                continue;
            }
            let cb = sce.band_type[w * 16 + i].max(1);
            for w2 in 0..gl {
                let off = start + w2 * 128;
                encode_band(
                    bw,
                    &sce.coeffs[off..off + size],
                    size,
                    sce.sf_idx[w * 16 + i],
                    cb,
                    lambda,
                );
            }
            start += size;
        }
        w += gl;
    }
}

/// `encode_individual_channel` for a mono SCE, including the 3-bit element
/// header.
pub fn encode_sce(bw: &mut BitWriter, sce: &SingleChannelElement, lambda: f32) {
    bw.put_bits(3, 0); // TYPE_SCE
    bw.put_bits(4, 0); // element_instance_tag
    bw.put_bits(8, sce.sf_idx[0] as u32); // global_gain
    put_ics_info(bw, sce);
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
        assert_eq!(NUM_SWB_LONG, 49);
        assert_eq!(sce.swb_offset[NUM_SWB_LONG], 1024);
        let sum: u16 = sce.swb_sizes.iter().map(|&s| s as u16).sum();
        assert_eq!(sum, 1024);
    }

    #[test]
    fn short_swb_layout_covers_128() {
        let mut sce = SingleChannelElement::default();
        sce.set_window(EIGHT_SHORT_SEQUENCE, [false; 2], [1; 8]);
        assert_eq!(NUM_SWB_SHORT, 14);
        assert_eq!(sce.swb_offset[NUM_SWB_SHORT], 128);
        let sum: u16 = sce.swb_sizes.iter().map(|&s| s as u16).sum();
        assert_eq!(sum, 128);
    }

    #[test]
    fn finalize_merges_group_zeroes() {
        let mut sce = SingleChannelElement::default();
        sce.set_window(EIGHT_SHORT_SEQUENCE, [false; 2], [2, 0, 3, 0, 0, 3, 0, 0]);
        // First group: band 0 zero in window 0 but coded in window 1 -> kept.
        sce.zeroes[0] = 1;
        // First group: band 1 zero in both windows -> merged to zero.
        sce.zeroes[1] = 1;
        sce.zeroes[16 + 1] = 1;
        sce.band_type[0] = 3;
        sce.band_type[2] = 5;
        sce.finalize_bands();
        assert_eq!(sce.max_sfb, 3, "band 3 is codebook 0 and marked zero");
        assert_eq!(sce.zeroes[0], 0, "band 0 is coded in window 1");
        assert_eq!(sce.zeroes[1], 1, "band 1 is zero in the whole group");
        assert_eq!(sce.zeroes[2], 0, "band 2 has a codebook");
        assert_eq!(sce.zeroes[3], 1, "codebook 0 is marked zero");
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
