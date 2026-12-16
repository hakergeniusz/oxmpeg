//! Single-channel-element encoding for AAC-LC, ported from FFmpeg
//! `libavcodec/aaccoder.c` (`search_for_quantizers_fast`) and
//! `libavcodec/aacenc.c` (`put_ics_info`, `encode_band_info`,
//! `encode_scale_factors`, `encode_spectral_coeffs`,
//! `encode_individual_channel`, `adjust_frame_information`).
//!
//! Scope: TNS, PNS and intensity stereo, no pulse.  Mono (SCE) and stereo
//! (CPE with a common window and M/S) are supported; short windows (8 x 128)
//! and the four window sequences are supported; the scalefactor-band tables
//! follow `ics.num_windows`.  Sections are written by the trellis in
//! `twoloop.rs`.

use crate::bitwriter::BitWriter;
use crate::quant::{abs_pow34, encode_band, find_max_val, find_min_book, quantize_band_cost};
use crate::tables::{
    SCALE_DIFF_ZERO, SCALE_DIV_512, SCALE_MAX_DIFF, SCALE_MAX_POS, SCALE_ONE_POS, SCALEFACTOR_BITS,
    SCALEFACTOR_CODES, SWB_SIZES_128_44100, SWB_SIZES_1024_44100,
};
use crate::tns::{Tns, encode_tns_info};
use crate::twoloop::codebook_trellis_rate;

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

/// First band type that is not a regular spectral codebook
/// (`RESERVED_BT` in `aac.h`).
pub const RESERVED_BT: u8 = 12;
/// Perceptual noise substitution (PNS) band type (`NOISE_BT`).
pub const NOISE_BT: u8 = 13;
/// Intensity stereo band type, second phase (`INTENSITY_BT2`).
pub const INTENSITY_BT2: u8 = 14;
/// Intensity stereo band type (`INTENSITY_BT`).
pub const INTENSITY_BT: u8 = 15;

/// Preamble written for the first noise band (`NOISE_PRE` in `aac.h`).
const NOISE_PRE: i32 = 256;
/// Bit length of the noise preamble (`NOISE_PRE_BITS`).
const NOISE_PRE_BITS: u32 = 9;
/// Offset subtracted from the global gain for the noise preamble
/// (`NOISE_OFFSET`).
const NOISE_OFFSET: i32 = 90;

/// Number of scalefactor bands for a 1024 window at 44.1 kHz
/// (`NUM_SWB_1024[4]`).
pub const NUM_SWB_LONG: usize = SWB_SIZES_1024_44100.len();
/// Number of scalefactor bands for a 128 window at 44.1 kHz
/// (`NUM_SWB_128[4]`).
pub const NUM_SWB_SHORT: usize = SWB_SIZES_128_44100.len();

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
    /// Perceptual entropy of the band converted to bits.
    pub bits: f32,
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
    /// Temporal noise shaping state of this channel.
    pub tns: Tns,
    /// Codebook per band before PNS rewrote it (`band_alt`).
    pub band_alt: [u8; 128],
    /// Bands the psy model allows to become noise (`can_pns`).
    pub can_pns: [u8; 128],
    /// Perceptual noise energy of each band (`pns_ener`).
    pub pns_ener: [f32; 128],
    /// Energy scale of intensity-stereo bands (`is_ener`).
    pub is_ener: [f32; 128],
    /// Windows whose MDCT input peaks near full scale (`window_clipping`).
    pub window_clipping: [u8; 8],
    /// Spectral attenuation applied to the first rate-control attempt of a
    /// near-clipping frame (`clip_avoidance_factor`), 1.0 when none.
    pub clip_avoidance_factor: f32,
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
            tns: Tns::default(),
            band_alt: [0; 128],
            can_pns: [0; 128],
            pns_ener: [0.0; 128],
            is_ener: [0.0; 128],
            window_clipping: [0; 8],
            clip_avoidance_factor: 1.0,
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
        self.tns = Tns::default();
        self.band_alt = [0; 128];
        self.can_pns = [0; 128];
        self.pns_ener = [0.0; 128];
        self.is_ener = [0.0; 128];
        self.window_clipping = [0; 8];
        self.clip_avoidance_factor = 1.0;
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
        // TNS filters run over the spectrum before quantization; the
        // decoder clamps its inverse filter to `min(tns_max_bands, max_sfb)`.
        // A backward filter starts at the region top and must see all of it,
        // so max_sfb has to cover it; a forward filter is causal and a
        // truncated prefix still reconstructs exactly.
        if self.tns.present && self.tns.raise_max_sfb {
            maxsfb = maxsfb.max(self.tns.top_band);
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

/// `set_special_band_scalefactors` (`aaccoder.c`): noise and intensity
/// bands get an energy-derived scalefactor, then are delta-clamped against
/// the previous band of the same kind.
fn set_special_band_scalefactors(sce: &mut SingleChannelElement) {
    let mut prevscaler_n: i32 = -255;
    let mut prevscaler_i: i32 = 0;
    let mut bands = 0usize;

    let mut w = 0;
    while w < sce.num_windows {
        for g in 0..sce.num_swb {
            let idx = w * 16 + g;
            if sce.zeroes[idx] != 0 {
                continue;
            }
            match sce.band_type[idx] {
                INTENSITY_BT | INTENSITY_BT2 => {
                    sce.sf_idx[idx] =
                        ((sce.is_ener[idx].log2() * 2.0).round() as i32).clamp(-155, 100);
                    bands += 1;
                }
                NOISE_BT => {
                    sce.sf_idx[idx] =
                        ((3.0 + (sce.pns_ener[idx].log2() * 2.0).ceil()) as i32).clamp(-100, 155);
                    if prevscaler_n == -255 {
                        prevscaler_n = sce.sf_idx[idx];
                    }
                    bands += 1;
                }
                _ => {}
            }
        }
        w += sce.group_len[w] as usize;
    }

    if bands == 0 {
        return;
    }

    // Clip the scalefactor indices.
    let mut w = 0;
    while w < sce.num_windows {
        for g in 0..sce.num_swb {
            let idx = w * 16 + g;
            if sce.zeroes[idx] != 0 {
                continue;
            }
            match sce.band_type[idx] {
                INTENSITY_BT | INTENSITY_BT2 => {
                    prevscaler_i = sce.sf_idx[idx]
                        .clamp(prevscaler_i - SCALE_MAX_DIFF, prevscaler_i + SCALE_MAX_DIFF);
                    sce.sf_idx[idx] = prevscaler_i;
                }
                NOISE_BT => {
                    prevscaler_n = sce.sf_idx[idx]
                        .clamp(prevscaler_n - SCALE_MAX_DIFF, prevscaler_n + SCALE_MAX_DIFF);
                    sce.sf_idx[idx] = prevscaler_n;
                }
                _ => {}
            }
        }
        w += sce.group_len[w] as usize;
    }
}

/// Section data (`encode_band_info`): the trellis sectioner per window
/// group, which also finalizes each band's codebook and zero flags.
fn encode_band_info(bw: &mut BitWriter, sce: &mut SingleChannelElement) {
    set_special_band_scalefactors(sce);
    let mut w = 0;
    while w < sce.num_windows {
        let gl = sce.group_len[w] as usize;
        codebook_trellis_rate(bw, sce, w, gl);
        w += gl;
    }
}

/// Scalefactor data (`encode_scale_factors`).
///
/// Noise bands use their own delta chain, whose first band is written as a
/// 9-bit preamble relative to `global_gain - NOISE_OFFSET` instead of the
/// scalefactor Huffman code; intensity bands chain from an initial zero.
fn encode_scale_factors(bw: &mut BitWriter, sce: &SingleChannelElement) {
    let mut off_sf = sce.sf_idx[0];
    let mut off_pns = sce.sf_idx[0] - NOISE_OFFSET;
    let mut off_is = 0i32;
    let mut noise_flag = 1i32;
    let mut w = 0;
    while w < sce.num_windows {
        for i in 0..sce.max_sfb {
            let idx = w * 16 + i;
            if sce.zeroes[idx] != 0 {
                continue;
            }
            let sf = sce.sf_idx[idx];
            let diff = match sce.band_type[idx] {
                NOISE_BT => {
                    let diff = sf - off_pns;
                    off_pns = sf;
                    if noise_flag > 0 {
                        noise_flag -= 1;
                        bw.put_bits(NOISE_PRE_BITS, (diff + NOISE_PRE) as u32);
                        continue;
                    }
                    diff
                }
                INTENSITY_BT | INTENSITY_BT2 => {
                    let diff = sf - off_is;
                    off_is = sf;
                    diff
                }
                _ => {
                    let diff = sf - off_sf;
                    off_sf = sf;
                    diff
                }
            };
            let sfdiff = diff + SCALE_DIFF_ZERO;
            debug_assert!(
                (0..=120).contains(&sfdiff),
                "scalefactor delta {diff} out of range"
            );
            bw.put_bits(
                SCALEFACTOR_BITS[sfdiff as usize] as u32,
                SCALEFACTOR_CODES[sfdiff as usize],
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
            let bt = sce.band_type[w * 16 + i];
            if sce.zeroes[w * 16 + i] != 0 || bt >= NOISE_BT {
                // Zero, noise and intensity bands carry no spectral bits.
                start += size;
                continue;
            }
            let cb = bt.max(1);
            for w2 in 0..gl {
                let off = start + (w + w2) * 128;
                encode_band(
                    bw,
                    &sce.coeffs[off..off + size],
                    size,
                    sce.sf_idx[w * 16 + i],
                    cb,
                    lambda,
                    sce.window_clipping[w] != 0,
                );
            }
            start += size;
        }
        w += gl;
    }
}

/// `encode_individual_channel` (`aacenc.c`): one channel's ICS payload.
///
/// With a common window the ICS info is written once by the CPE header, so
/// the channel starts directly at its global gain.
pub fn encode_individual_channel(
    bw: &mut BitWriter,
    sce: &mut SingleChannelElement,
    common_window: bool,
    lambda: f32,
) {
    bw.put_bits(8, sce.sf_idx[0] as u32); // global_gain
    if !common_window {
        put_ics_info(bw, sce);
    }
    encode_band_info(bw, sce);
    encode_scale_factors(bw, sce);
    bw.put_bits(1, 0); // pulse_data_present
    bw.put_bits(1, u32::from(sce.tns.present)); // tns_data_present
    encode_tns_info(bw, sce);
    bw.put_bits(1, 0); // gain_control_data_present
    encode_spectral_coeffs(bw, sce, lambda);
}

/// `encode_individual_channel` for a mono SCE, including the 3-bit element
/// header.
pub fn encode_sce(bw: &mut BitWriter, sce: &mut SingleChannelElement, lambda: f32, instance: u8) {
    bw.put_bits(3, 0); // TYPE_SCE
    bw.put_bits(4, instance as u32); // element_instance_tag
    encode_individual_channel(bw, sce, false, lambda);
}

/// `encode_individual_channel` for an LFE element: one channel coded like an
/// SCE under the TYPE_LFE tag.
pub fn encode_lfe(bw: &mut BitWriter, sce: &mut SingleChannelElement, lambda: f32, instance: u8) {
    bw.put_bits(3, 3); // TYPE_LFE
    bw.put_bits(4, instance as u32); // element_instance_tag
    encode_individual_channel(bw, sce, false, lambda);
}

/// `encode_ms_info` (`aacenc.c`), 4.6.8.1 "Joint Coding - M/S Stereo".
fn encode_ms_info(
    bw: &mut BitWriter,
    sce: &SingleChannelElement,
    ms_mode: u8,
    ms_mask: &[bool; 128],
) {
    bw.put_bits(2, ms_mode as u32);
    if ms_mode == 1 {
        let mut w = 0;
        while w < sce.num_windows {
            for i in 0..sce.max_sfb {
                bw.put_bits(1, u32::from(ms_mask[w * 16 + i]));
            }
            w += sce.group_len[w] as usize;
        }
    }
}

/// Encode one channel pair element (TYPE_CPE) with an optional common window
/// and M/S mask (`aacenc.c` element framing).
pub fn encode_cpe(
    bw: &mut BitWriter,
    ch: &mut [SingleChannelElement; 2],
    common_window: bool,
    ms_mode: u8,
    ms_mask: &[bool; 128],
    lambda: f32,
    instance: u8,
) {
    bw.put_bits(3, 1); // TYPE_CPE
    bw.put_bits(4, instance as u32); // element_instance_tag
    bw.put_bits(1, u32::from(common_window));
    if common_window {
        put_ics_info(bw, &ch[0]);
        encode_ms_info(bw, &ch[0], ms_mode, ms_mask);
    }
    for sce in ch.iter_mut() {
        encode_individual_channel(bw, sce, common_window, lambda);
    }
}

/// `bval2bmax` (`aacenc_utils.h`): approximates
/// `exp10f(-3.0f*(0.5f + 0.5f * cosf(FFMIN(b,15.5f) / 15.5f)))`.
fn bval2bmax(b: f32) -> f32 {
    0.001f32 + 0.0035f32 * (b * b * b) / (15.5f32 * 15.5f32 * 15.5f32)
}

/// `ff_init_nextband_map`: chain of non-zero, non-special bands in encoding
/// order (only group starts), used by the scalefactor-delta checks below.
fn init_nextband_map(sce: &SingleChannelElement) -> [u8; 128] {
    let mut nextband = [0u8; 128];
    for (g, v) in nextband.iter_mut().enumerate() {
        *v = g as u8;
    }
    let mut prevband = 0u8;
    let mut w = 0;
    while w < sce.num_windows {
        for g in 0..sce.num_swb {
            let idx = w * 16 + g;
            if sce.zeroes[idx] == 0 && sce.band_type[idx] < RESERVED_BT {
                nextband[prevband as usize] = idx as u8;
                prevband = idx as u8;
            }
        }
        w += sce.group_len[w] as usize;
    }
    nextband[prevband as usize] = prevband; // terminate
    nextband
}

/// `ff_sfdelta_can_replace`: whether band `band` can take `new_sf` without
/// breaking the +/-60 scalefactor delta chain.  `prev_sf` is the scalefactor
/// of the previous non-zero, non-special band in encoding order.
fn sfdelta_can_replace(
    sce: &SingleChannelElement,
    nextband: &[u8; 128],
    prev_sf: i32,
    new_sf: i32,
    band: usize,
) -> bool {
    let next = sce.sf_idx[nextband[band] as usize];
    new_sf >= prev_sf - SCALE_MAX_DIFF
        && new_sf <= prev_sf + SCALE_MAX_DIFF
        && next >= new_sf - SCALE_MAX_DIFF
        && next <= new_sf + SCALE_MAX_DIFF
}

/// `search_for_ms` (`aaccoder.c`): per-band M/S decision.
///
/// For every band of a common-window CPE it compares the cost of coding L/R
/// at the current scalefactors against coding M/S at the smallest of the two
/// scalefactors (boosted by up to three steps on the side channel).  On
/// adopted bands the channel scalefactors and codebooks are replaced with the
/// mid/side ones, exactly like the reference.  Returns the M/S mask indexed by
/// `w*16 + g`.  Bands already carrying PNS (or intensity) keep their band
/// type and scalefactors; the mask then only records their phase.
pub fn search_for_ms(
    ch: &mut [SingleChannelElement; 2],
    psy: &[[PsyBand; 128]; 2],
    ms_mask: &mut [bool; 128],
    is_mask: &[bool; 128],
    lambda: f32,
) {
    let [sce0, sce1] = ch;
    let mslambda = lambda.min(120.0) / 120.0;
    let nextband0 = init_nextband_map(sce0);
    let nextband1 = init_nextband_map(sce1);
    let mut prev_mid = sce0.sf_idx[0];
    let mut prev_side = sce1.sf_idx[0];
    let mut m = [0.0f32; 128];
    let mut s = [0.0f32; 128];
    let mut l34 = [0.0f32; 128];
    let mut r34 = [0.0f32; 128];
    let mut m34 = [0.0f32; 128];
    let mut s34 = [0.0f32; 128];
    let num_windows = sce0.num_windows;
    let num_swb = sce0.num_swb;

    let mut w = 0;
    while w < num_windows {
        let gl = sce0.group_len[w] as usize;
        let mut start = 0usize;
        for g in 0..num_swb {
            let size = sce0.swb_sizes[g] as usize;
            let idx = w * 16 + g;
            let bmax = bval2bmax(g as f32 * 17.0 / num_swb as f32) / 0.0045;
            if !is_mask[idx] {
                ms_mask[idx] = false;
            }
            if sce0.zeroes[idx] == 0 && sce1.zeroes[idx] == 0 && !is_mask[idx] {
                let mut mmax = 0.0f32;
                let mut smax = 0.0f32;
                // Must compute the mid/side SF and book for the whole window
                // group.
                for w2 in 0..gl {
                    let off = start + (w + w2) * 128;
                    for i in 0..size {
                        m[i] = (sce0.coeffs[off + i] + sce1.coeffs[off + i]) * 0.5;
                        s[i] = m[i] - sce1.coeffs[off + i];
                    }
                    abs_pow34(&mut m34[..size], &m[..size]);
                    abs_pow34(&mut s34[..size], &s[..size]);
                    for i in 0..size {
                        mmax = mmax.max(m34[i]);
                        smax = smax.max(s34[i]);
                    }
                }

                for sid_sf_boost in 0..4 {
                    let mut dist1 = 0.0f32;
                    let mut dist2 = 0.0f32;
                    let mut b0 = 0i32;
                    let mut b1 = 0i32;
                    let minidx = sce0.sf_idx[idx].min(sce1.sf_idx[idx]);
                    let mididx = minidx.clamp(0, SCALE_MAX_POS - SCALE_DIV_512);
                    let sididx =
                        (minidx - sid_sf_boost * 3).clamp(0, SCALE_MAX_POS - SCALE_DIV_512);
                    if sce0.band_type[idx] != NOISE_BT
                        && sce1.band_type[idx] != NOISE_BT
                        && (!sfdelta_can_replace(sce0, &nextband0, prev_mid, mididx, idx)
                            || !sfdelta_can_replace(sce1, &nextband1, prev_side, sididx, idx))
                    {
                        // Scalefactor range violation: would decrease quality
                        // unacceptably.
                        continue;
                    }

                    let midcb = find_min_book(mmax, mididx).max(1);
                    let sidcb = find_min_book(smax, sididx).max(1);

                    for w2 in 0..gl {
                        let band0 = &psy[0][(w + w2) * 16 + g];
                        let band1 = &psy[1][(w + w2) * 16 + g];
                        let minthr = band0.threshold.min(band1.threshold);
                        let off = start + (w + w2) * 128;
                        for i in 0..size {
                            m[i] = (sce0.coeffs[off + i] + sce1.coeffs[off + i]) * 0.5;
                            s[i] = m[i] - sce1.coeffs[off + i];
                        }
                        abs_pow34(&mut l34[..size], &sce0.coeffs[off..off + size]);
                        abs_pow34(&mut r34[..size], &sce1.coeffs[off..off + size]);
                        abs_pow34(&mut m34[..size], &m[..size]);
                        abs_pow34(&mut s34[..size], &s[..size]);
                        let bl = quantize_band_cost(
                            &sce0.coeffs[off..off + size],
                            &l34[..size],
                            size,
                            sce0.sf_idx[idx],
                            sce0.band_type[idx],
                            lambda / (band0.threshold + f32::MIN_POSITIVE),
                            f32::INFINITY,
                        );
                        let br = quantize_band_cost(
                            &sce1.coeffs[off..off + size],
                            &r34[..size],
                            size,
                            sce1.sf_idx[idx],
                            sce1.band_type[idx],
                            lambda / (band1.threshold + f32::MIN_POSITIVE),
                            f32::INFINITY,
                        );
                        let bm = quantize_band_cost(
                            &m[..size],
                            &m34[..size],
                            size,
                            mididx,
                            midcb,
                            lambda / (minthr + f32::MIN_POSITIVE),
                            f32::INFINITY,
                        );
                        let bs = quantize_band_cost(
                            &s[..size],
                            &s34[..size],
                            size,
                            sididx,
                            sidcb,
                            mslambda / (minthr * bmax + f32::MIN_POSITIVE),
                            f32::INFINITY,
                        );
                        dist1 += bl.cost + br.cost;
                        dist2 += bm.cost + bs.cost;
                        b0 += bl.bits + br.bits;
                        b1 += bm.bits + bs.bits;
                        dist1 -= (bl.bits + br.bits) as f32;
                        dist2 -= (bm.bits + bs.bits) as f32;
                    }
                    ms_mask[idx] = dist2 <= dist1 && b1 < b0;
                    if ms_mask[idx] {
                        if sce0.band_type[idx] != NOISE_BT && sce1.band_type[idx] != NOISE_BT {
                            sce0.sf_idx[idx] = mididx;
                            sce1.sf_idx[idx] = sididx;
                            sce0.band_type[idx] = midcb;
                            sce1.band_type[idx] = sidcb;
                        } else if (sce0.band_type[idx] != NOISE_BT)
                            ^ (sce1.band_type[idx] != NOISE_BT)
                        {
                            // ms_mask is unneeded and confuses some decoders.
                            ms_mask[idx] = false;
                        }
                        break;
                    } else if b1 > b0 {
                        // More boost won't fix this.
                        break;
                    }
                }
            }
            if sce0.zeroes[idx] == 0 && sce0.band_type[idx] < RESERVED_BT {
                prev_mid = sce0.sf_idx[idx];
            }
            if sce1.zeroes[idx] == 0 && !is_mask[idx] && sce1.band_type[idx] < RESERVED_BT {
                prev_side = sce1.sf_idx[idx];
            }
            start += size;
        }
        w += gl;
    }
}

/// `apply_mid_side_stereo` (`aacenc.c`): rewrite the masked bands as
/// mid/side in place.  The decoder reconstructs `L = M + S`, `R = M - S`, so
/// the encoder stores `M = (L+R)/2` and `S = M - R`.
pub fn apply_mid_side_stereo(
    ch: &mut [SingleChannelElement; 2],
    ms_mask: &[bool; 128],
    is_mask: &[bool; 128],
) {
    let [sce0, sce1] = ch;
    let num_windows = sce0.num_windows;
    let num_swb = sce0.num_swb;
    let mut w = 0;
    while w < num_windows {
        let gl = sce0.group_len[w] as usize;
        for w2 in 0..gl {
            let mut start = (w + w2) * 128;
            for g in 0..num_swb {
                let idx = w * 16 + g;
                // ms_mask also carries the PNS/I-S phase signal, so the
                // transform only runs on plain spectral bands.
                if !ms_mask[idx]
                    || is_mask[idx]
                    || sce0.band_type[idx] >= NOISE_BT
                    || sce1.band_type[idx] >= NOISE_BT
                {
                    start += sce0.swb_sizes[g] as usize;
                    continue;
                }
                for i in 0..sce0.swb_sizes[g] as usize {
                    let l = (sce0.coeffs[start + i] + sce1.coeffs[start + i]) * 0.5;
                    let r = l - sce1.coeffs[start + i];
                    sce0.coeffs[start + i] = l;
                    sce1.coeffs[start + i] = r;
                }
                start += sce0.swb_sizes[g] as usize;
            }
        }
        w += gl;
    }
}

/// `adjust_frame_information`'s CPE part (`aacenc.c`): share `max_sfb`
/// between the channels and derive `ms_mode` from the mask.
pub fn adjust_pair(ch: &mut [SingleChannelElement; 2], ms_mask: &[bool; 128]) -> u8 {
    let max_sfb = ch[0].max_sfb.max(ch[1].max_sfb);
    ch[0].max_sfb = max_sfb;
    ch[1].max_sfb = max_sfb;
    let mut msc = 0usize;
    for w in (0..ch[0].num_windows * 16).step_by(16) {
        for i in 0..max_sfb {
            if ms_mask[w + i] {
                msc += 1;
            }
        }
    }
    if msc == 0 || max_sfb == 0 {
        0
    } else if msc < max_sfb * ch[0].num_windows {
        1
    } else {
        2
    }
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
