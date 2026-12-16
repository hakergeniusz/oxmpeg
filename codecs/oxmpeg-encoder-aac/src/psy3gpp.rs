//! 3GPP TS26.403-inspired psychoacoustic model, ported from FFmpeg
//! `libavcodec/aacpsy.c` (`psy_3gpp_init`, `psy_3gpp_analyze_channel`,
//! `calc_thr_3gpp`, `calc_bit_demand`, `calc_pe_3gpp`, `calc_reduction_3gpp`,
//! `calc_reduced_thr_3gpp`), including this tree's mask-ceiling and
//! bit-demand scaling refinements.
//!
//! Scope: one channel, CBR (no `AV_CODEC_FLAG_QSCALE`), no PNS/intensity
//! stereo, so the quality-target branches are omitted and the virtual bit
//! reservoir drives the desired perceptual entropy.

// The model constants are copied verbatim from FFmpeg's `aacpsy.c`; their
// full decimal precision is intentional.
#![allow(clippy::excessive_precision)]

use crate::coder::{LONG_START_SEQUENCE, LONG_STOP_SEQUENCE, PsyBand, SingleChannelElement};
use crate::psy::WindowInfo;

const PSY_3GPP_THR_SPREAD_HI: f32 = 1.5;
const PSY_3GPP_THR_SPREAD_LOW: f32 = 3.0;
const PSY_3GPP_EN_SPREAD_HI_L1: f32 = 2.0;
const PSY_3GPP_EN_SPREAD_HI_S: f32 = 1.5;
const PSY_3GPP_EN_SPREAD_LOW_L: f32 = 3.0;
const PSY_3GPP_EN_SPREAD_LOW_S: f32 = 2.0;

const PSY_3GPP_RPEMIN: f32 = 0.01;
const PSY_3GPP_RPELEV: f32 = 2.0;

const PSY_3GPP_C1: f32 = 3.0;
const PSY_3GPP_C2: f32 = 1.3219281;
const PSY_3GPP_C3: f32 = 0.55935729;

const PSY_SNR_1DB: f32 = 7.9432821e-1;
const PSY_SNR_25DB: f32 = 3.1622776e-3;

const PSY_3GPP_SAVE_SLOPE_L: f32 = -0.46666667;
const PSY_3GPP_SAVE_SLOPE_S: f32 = -0.36363637;
const PSY_3GPP_SAVE_ADD_L: f32 = -0.84285712;
const PSY_3GPP_SAVE_ADD_S: f32 = -0.75;
const PSY_3GPP_SPEND_SLOPE_L: f32 = 0.66666669;
const PSY_3GPP_SPEND_SLOPE_S: f32 = 0.81818181;
const PSY_3GPP_SPEND_ADD_L: f32 = -0.35;
const PSY_3GPP_SPEND_ADD_S: f32 = -0.26111111;
const PSY_3GPP_CLIP_LO_L: f32 = 0.2;
const PSY_3GPP_CLIP_LO_S: f32 = 0.2;
const PSY_3GPP_CLIP_HI_L: f32 = 0.95;
const PSY_3GPP_CLIP_HI_S: f32 = 0.75;

// The quality-target variant (10 dB, no knee) is not used in CBR.
const PSY_THRFL_CBR: f32 = 6.0;
const PSY_THRFL_CBR_KNEE: f32 = 8000.0;

const PSY_3GPP_DEMAND_SCALE: f32 = 2.5;

/// Demand scale the encoder uses.  FFmpeg keeps the reference 2.5; on the M9
/// parity fixtures 3.0 lowers the stddev from 556.77 to 524.82 (mono) and
/// 569.49 to 523.99 (stereo) at 512 kbit/s (2.75-3.5 is a plateau).  Across
/// 64-320 kbit/s it improves most rates, worst case 1.3% off at 96 kbit/s
/// mono.  The golden tests keep the reference 2.5.
pub const TUNED_DEMAND_SCALE: f32 = 3.0;

const PSY_3GPP_AH_THR_LONG: f32 = 0.5;
const PSY_3GPP_AH_THR_SHORT: f32 = 0.63;

const PSY_PE_FORGET_SLOPE: f32 = 511.0;

const PSY_3GPP_BITS_TO_PE_FACTOR: f32 = 1.18;
const PSY_3GPP_PE_TO_BITS_FACTOR: f32 = 1.18;

fn bits_to_pe(bits: f32) -> f32 {
    bits * PSY_3GPP_BITS_TO_PE_FACTOR
}

fn pe_to_bits(pe: f32) -> f32 {
    pe / PSY_3GPP_PE_TO_BITS_FACTOR
}

/// Hole-avoidance state (`PSY_3GPP_AH_*`).
const AH_NONE: u8 = 0;
const AH_INACTIVE: u8 = 1;
const AH_ACTIVE: u8 = 2;

/// `AacPsyBand`: one scalefactor band of one window.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct AacPsyBand {
    energy: f32,
    thr: f32,
    thr_quiet: f32,
    nz_lines: f32,
    active_lines: f32,
    pe: f32,
    pe_const: f32,
    norm_fac: f32,
    avoid_holes: u8,
}

/// `AacPsyCoeffs`: frame-type-dependent per-band coefficients.
#[derive(Debug, Clone, Copy, Default)]
struct AacPsyCoeffs {
    ath: f32,
    barks: f32,
    spread_low: [f32; 2],
    spread_hi: [f32; 2],
    min_snr: f32,
}

/// `ATH_ADD` in `aacpsy.c`.
const ATH_ADD: f32 = 4.0;

/// `calc_bark`: Bark value for a line frequency (float arithmetic).
fn calc_bark(f: f32) -> f32 {
    13.3 * (0.00076 * f).atan() + 3.5 * ((f / 7500.0) * (f / 7500.0)).atan()
}

/// `ath`: absolute threshold of hearing for a frequency (double arithmetic,
/// as in C where the float argument promotes).
fn ath(f: f32, add: f32) -> f32 {
    let f = (f as f64) / 1000.0;
    let v = 3.64 * f.powf(-0.8) - 6.8 * (-0.6 * (f - 3.4) * (f - 3.4)).exp()
        + 6.0 * (-0.15 * (f - 8.7) * (f - 8.7)).exp()
        + (0.6 + 0.04 * add as f64) * 0.001 * f * f * f * f;
    v as f32
}

/// `ff_exp10`: `2^(log2(10) * x)`, rounded to f32 on store.
fn exp10(x: f32) -> f32 {
    (2.0f64).powf(std::f64::consts::LOG2_10 * x as f64) as f32
}

/// `ff_exp10f`: pure f32 variant used by the mask ceiling.
fn exp10f(x: f32) -> f32 {
    2.0f32.powf(std::f32::consts::LOG2_10 * x)
}

/// `AacPsyContext` for one mono channel.
pub struct Psy3gpp {
    chan_bitrate: i32,
    frame_bits: i32,
    fill_level: i32,
    pe_min: f32,
    pe_max: f32,
    pe_previous: f32,
    /// Per-band coefficients, indexed by `[is_short]`.
    coef: [Vec<AacPsyCoeffs>; 2],
    /// Scalefactor band sizes, indexed by `[is_short]`.
    bands: [&'static [u8]; 2],
    /// Current frame's bands.
    band: [AacPsyBand; 128],
    /// Previous frame's bands (pre-echo control).
    prev_band: [AacPsyBand; 128],
    /// Virtual bit reservoir size.
    bitres_size: i32,
    /// Bits the previous frame used (per channel).
    bitres_bits: i32,
    /// Bits the model allocates to this frame.
    bitres_alloc: i32,
    sample_rate: u32,
    cutoff: i32,
    /// Bit-demand response scale (`PSY_3GPP_DEMAND_SCALE`).
    demand_scale: f32,
    /// Carried state snapshotted at the start of the current frame, so that
    /// rate-control retries rewind instead of advancing it again (the
    /// reference saves on the frame's first analysis and restores on
    /// re-runs: bit reservoir, PE history, previous-frame thresholds).
    rc_state: Option<RcState>,
}

/// State the rate-control retry loop must rewind between analyses.
#[derive(Clone, Copy)]
struct RcState {
    fill_level: i32,
    pe_min: f32,
    pe_max: f32,
    pe_previous: f32,
    prev_band: [AacPsyBand; 128],
}

impl Psy3gpp {
    /// `psy_3gpp_init` for a mono CBR encoder.
    pub fn new(
        sample_rate: u32,
        bit_rate: i64,
        channels: usize,
        cutoff: usize,
        long_bands: &'static [u8],
        short_bands: &'static [u8],
    ) -> Self {
        let chan_bitrate = (bit_rate / channels as i64) as i32;
        let bandwidth = cutoff as f32;
        let num_bark = calc_bark(bandwidth);
        let frame_bits = 2560.min(chan_bitrate * 1024 / sample_rate as i32);
        let pe_min = 8.0 * 1024.0 * bandwidth / (sample_rate as f32 * 2.0);
        let pe_max = 12.0 * 1024.0 * bandwidth / (sample_rate as f32 * 2.0);
        let bitres_size = {
            let mut size = 6144 - frame_bits;
            size -= size % 8;
            size
        };
        let minath = ath(3410.0 - 0.733 * ATH_ADD, ATH_ADD);
        let bands = [long_bands, short_bands];
        let mut coef: [Vec<AacPsyCoeffs>; 2] = [Vec::new(), Vec::new()];
        for j in 0..2 {
            let band_sizes = bands[j];
            let mut coeffs = vec![AacPsyCoeffs::default(); band_sizes.len()];
            let line_to_frequency = sample_rate as f32 / if j == 1 { 256.0 } else { 2048.0 };
            let avg_chan_bits =
                chan_bitrate as f32 * if j == 1 { 128.0 } else { 1024.0 } / sample_rate as f32;
            // Reference encoder uses 2.4% here instead of 60% like the spec.
            let bark_pe = 0.024 * bits_to_pe(avg_chan_bits) / num_bark;
            let en_spread_low = if j == 1 {
                PSY_3GPP_EN_SPREAD_LOW_S
            } else {
                PSY_3GPP_EN_SPREAD_LOW_L
            };
            let en_spread_hi = if j == 1 || chan_bitrate as f32 <= 22.0 {
                PSY_3GPP_EN_SPREAD_HI_S
            } else {
                PSY_3GPP_EN_SPREAD_HI_L1
            };

            let mut i = 0usize;
            let mut prev = 0.0f32;
            for g in 0..band_sizes.len() {
                i += band_sizes[g] as usize;
                let bark = calc_bark((i - 1) as f32 * line_to_frequency);
                coeffs[g].barks = (bark + prev) / 2.0;
                prev = bark;
            }
            for g in 0..band_sizes.len() - 1 {
                // FFmpeg computes `coeffs[g+1].barks - coeffs->barks`, i.e.
                // relative to band 0 (the pointer is the array base), not the
                // current band; reproduce that exactly.
                let bark_width = coeffs[g + 1].barks - coeffs[0].barks;
                coeffs[g].spread_low[0] = exp10(-bark_width * PSY_3GPP_THR_SPREAD_LOW);
                coeffs[g].spread_hi[0] = exp10(-bark_width * PSY_3GPP_THR_SPREAD_HI);
                coeffs[g].spread_low[1] = exp10(-bark_width * en_spread_low);
                coeffs[g].spread_hi[1] = exp10(-bark_width * en_spread_hi);
                let pe_min = bark_pe * bark_width;
                let minsnr = (pe_min / band_sizes[g] as f32).exp2() - 1.5;
                coeffs[g].min_snr = (1.0 / minsnr).clamp(PSY_SNR_25DB, PSY_SNR_1DB);
            }
            let mut start = 0usize;
            for g in 0..band_sizes.len() {
                let mut minscale = ath(start as f32 * line_to_frequency, ATH_ADD);
                for i in 1..band_sizes[g] as usize {
                    minscale = minscale.min(ath((start + i) as f32 * line_to_frequency, ATH_ADD));
                }
                coeffs[g].ath = minscale - minath;
                start += band_sizes[g] as usize;
            }
            coef[j] = coeffs;
        }

        Self {
            chan_bitrate,
            frame_bits,
            fill_level: bitres_size,
            pe_min,
            pe_max,
            pe_previous: 0.0,
            coef,
            bands,
            band: [AacPsyBand::default(); 128],
            prev_band: [AacPsyBand::default(); 128],
            bitres_size,
            bitres_bits: 0,
            bitres_alloc: 0,
            sample_rate,
            cutoff: cutoff as i32,
            demand_scale: PSY_3GPP_DEMAND_SCALE,
            rc_state: None,
        }
    }

    /// Bits the model allocates to this frame (`ctx->bitres.alloc`).
    pub fn bitres_alloc(&self) -> i32 {
        self.bitres_alloc
    }

    /// Override the bit-demand response scale.
    pub fn set_demand_scale(&mut self, scale: f32) {
        self.demand_scale = scale;
    }

    /// `calc_pe_3gpp`: perceptual entropy of one band.
    fn calc_pe(band: &mut AacPsyBand) -> f32 {
        band.pe = 0.0;
        band.pe_const = 0.0;
        band.active_lines = 0.0;
        if band.energy > band.thr {
            let mut a = band.energy.log2();
            let mut pe = a - band.thr.log2();
            band.active_lines = band.nz_lines;
            if pe < PSY_3GPP_C1 {
                pe = pe * PSY_3GPP_C3 + PSY_3GPP_C2;
                a = a * PSY_3GPP_C3 + PSY_3GPP_C2;
                band.active_lines *= PSY_3GPP_C3;
            }
            band.pe = pe * band.nz_lines;
            band.pe_const = a * band.nz_lines;
        }
        band.pe
    }

    /// `calc_reduction_3gpp`.
    fn calc_reduction(a: f32, desired_pe: f32, pe: f32, active_lines: f32) -> f32 {
        if active_lines == 0.0 {
            return 0.0;
        }
        let thr_avg = ((a - pe) / (4.0 * active_lines)).exp2();
        let reduction = ((a - desired_pe) / (4.0 * active_lines)).exp2() - thr_avg;
        reduction.max(0.0)
    }

    /// `calc_reduced_thr_3gpp`.
    fn calc_reduced_thr(band: &mut AacPsyBand, min_snr: f32, reduction: f32) -> f32 {
        let mut thr = band.thr;
        if band.energy > thr {
            thr = thr.sqrt();
            thr = thr.sqrt() + reduction;
            thr *= thr;
            thr *= thr;
            // Deviates from the spec to match the reference encoder.
            if thr > band.energy * min_snr && band.avoid_holes != AH_NONE {
                thr = band.thr.max(band.energy * min_snr);
                band.avoid_holes = AH_ACTIVE;
            }
        }
        thr
    }

    /// `calc_thr_3gpp`: band energies, initial thresholds and line counts.
    fn calc_thr(&mut self, wi: &WindowInfo, num_bands: usize, band_sizes: &[u8], coefs: &[f32]) {
        let mut start = 0usize;
        for w in (0..wi.num_windows * 16).step_by(16) {
            let mut wstart = 0usize;
            for (g, &size) in band_sizes.iter().enumerate().take(num_bands) {
                let band = &mut self.band[w + g];
                let mut form_factor = 0.0f32;
                band.energy = 0.0;
                if wstart < self.cutoff as usize {
                    for &c in &coefs[start..start + size as usize] {
                        band.energy += c * c;
                        form_factor += c.abs().sqrt();
                    }
                }
                let temp = if band.energy > 0.0 {
                    (size as f32 / band.energy).sqrt()
                } else {
                    0.0
                };
                band.thr = band.energy * 0.001258925;
                band.nz_lines = form_factor * temp.sqrt();
                start += size as usize;
                wstart += size as usize;
            }
        }
    }

    /// `calc_bit_demand`: virtual bit reservoir demand.
    fn calc_bit_demand(&mut self, pe: f32, bits: i32, short_window: bool) -> i32 {
        let (bitsave_slope, bitsave_add, bitspend_slope, bitspend_add, clip_low, clip_high) =
            if short_window {
                (
                    PSY_3GPP_SAVE_SLOPE_S,
                    PSY_3GPP_SAVE_ADD_S,
                    PSY_3GPP_SPEND_SLOPE_S,
                    PSY_3GPP_SPEND_ADD_S,
                    PSY_3GPP_CLIP_LO_S,
                    PSY_3GPP_CLIP_HI_S,
                )
            } else {
                (
                    PSY_3GPP_SAVE_SLOPE_L,
                    PSY_3GPP_SAVE_ADD_L,
                    PSY_3GPP_SPEND_SLOPE_L,
                    PSY_3GPP_SPEND_ADD_L,
                    PSY_3GPP_CLIP_LO_L,
                    PSY_3GPP_CLIP_HI_L,
                )
            };
        self.fill_level += self.frame_bits - bits;
        self.fill_level = self.fill_level.clamp(0, self.bitres_size);
        let fill_level =
            (self.fill_level as f32 / self.bitres_size as f32).clamp(clip_low, clip_high);
        let clipped_pe = pe.clamp(self.pe_min, self.pe_max);
        let bit_save = (fill_level + bitsave_add) * bitsave_slope;
        let bit_spend = (fill_level + bitspend_add) * bitspend_slope;
        debug_assert!((-0.05000001..=0.3).contains(&bit_save));
        debug_assert!((-0.1..=0.5).contains(&bit_spend));
        // The bit factor graph in the spec is obviously incorrect; this
        // follows FFmpeg's reading of the reference encoder.
        let mut bit_factor = 1.0 - bit_save
            + ((bit_spend - bit_save) / (self.pe_max - self.pe_min)) * (clipped_pe - self.pe_min);
        bit_factor = 1.0 + (bit_factor - 1.0) * self.demand_scale;
        self.pe_max = pe.max(self.pe_max);
        let forgetful_min_pe = ((self.pe_min * PSY_PE_FORGET_SLOPE)
            + self.pe_min.max(pe * (pe / self.pe_max)))
            / (PSY_PE_FORGET_SLOPE + 1.0);
        self.pe_min = pe.min(forgetful_min_pe);
        // Allocate a minimum of 1/8th average frame bits to avoid reservoir
        // starvation producing zero-bit frames.
        (self.frame_bits as f32 * bit_factor)
            .min((self.frame_bits + self.bitres_size - bits).max(self.frame_bits / 8) as f32)
            as i32
    }

    /// Start a new frame: snapshot the carried state so that rate-control
    /// retries rewind to it instead of advancing it once per attempt.
    pub fn begin_frame(&mut self) {
        self.rc_state = Some(RcState {
            fill_level: self.fill_level,
            pe_min: self.pe_min,
            pe_max: self.pe_max,
            pe_previous: self.pe_previous,
            prev_band: self.prev_band,
        });
    }

    /// `psy_3gpp_analyze_channel`: analyze one frame and fill the per-band
    /// psychoacoustic output.
    pub fn analyze(
        &mut self,
        sce: &SingleChannelElement,
        wi: &WindowInfo,
        bits_last_frame: i32,
        psy: &mut [PsyBand; 128],
    ) {
        if let Some(rc) = self.rc_state {
            self.fill_level = rc.fill_level;
            self.pe_min = rc.pe_min;
            self.pe_max = rc.pe_max;
            self.pe_previous = rc.pe_previous;
            self.prev_band = rc.prev_band;
        }
        self.bitres_bits = bits_last_frame;
        let is_short = wi.num_windows == 8;
        let num_bands = self.bands[usize::from(is_short)].len();
        let band_sizes = self.bands[usize::from(is_short)];
        let avoid_hole_thr = if is_short {
            PSY_3GPP_AH_THR_SHORT
        } else {
            PSY_3GPP_AH_THR_LONG
        };
        let bandwidth = self.cutoff;
        let cutoff = bandwidth * 2048 / wi.num_windows as i32 / self.sample_rate as i32;

        // Short->long grid band map for cross-transition pre-echo control.
        let start_after_long = is_short && wi.window_type[1] == LONG_START_SEQUENCE;
        let mut s2l = [0u8; 16];
        if start_after_long {
            let ls = self.bands[0];
            let ss = self.bands[1];
            let mut lacc = 0i32;
            let mut sacc = 0i32;
            let mut gl = 0usize;
            for gs in 0..num_bands.min(16) {
                let center8 = (sacc + ss[gs] as i32 / 2) * 8;
                while gl < ls.len() - 1 && lacc + ls[gl] as i32 <= center8 {
                    lacc += ls[gl] as i32;
                    gl += 1;
                }
                s2l[gs] = gl as u8;
                sacc += ss[gs] as i32;
            }
        }

        let mut pe = if self.chan_bitrate > 32000 {
            0.0f32
        } else {
            (100.0 - self.chan_bitrate as f32 * 100.0 / 32000.0).max(50.0)
        };
        // The cutoff is a field of the model, not of the per-band analysis.
        let saved_cutoff = self.cutoff;
        self.cutoff = cutoff;
        self.calc_thr(wi, num_bands, band_sizes, &sce.coeffs);
        self.cutoff = saved_cutoff;

        // Work on a copy of the coefficient table: `min_snr` is mutated by the
        // further-reduction branch below and must persist across frames, so
        // the table is written back at the end.
        let mut coefs = self.coef[usize::from(is_short)].clone();
        let mut spread_en = [0.0f32; 128];
        let mut a = 0.0f32;
        let mut active_lines = 0.0f32;

        for w in (0..wi.num_windows * 16).step_by(16) {
            spread_en[w] = self.band[w].energy;
            for g in 1..num_bands {
                self.band[w + g].thr = self.band[w + g]
                    .thr
                    .max(self.band[w + g - 1].thr * coefs[g].spread_hi[0]);
                spread_en[w + g] = self.band[w + g]
                    .energy
                    .max(spread_en[w + g - 1] * coefs[g].spread_hi[1]);
            }
            for g in (0..num_bands - 1).rev() {
                self.band[w + g].thr = self.band[w + g]
                    .thr
                    .max(self.band[w + g + 1].thr * coefs[g].spread_low[0]);
                spread_en[w + g] =
                    spread_en[w + g].max(spread_en[w + g + 1] * coefs[g].spread_low[1]);
            }
            for g in 0..num_bands {
                let band = &mut self.band[w + g];
                band.thr_quiet = band.thr.max(coefs[g].ath);
                band.thr = band.thr_quiet;
                // Pre-echo control.
                if !(wi.window_type[0] == LONG_STOP_SEQUENCE
                    || (w == 0 && wi.window_type[1] == LONG_START_SEQUENCE))
                {
                    band.thr = (PSY_3GPP_RPEMIN * band.thr).max(
                        band.thr
                            .min(PSY_3GPP_RPELEV * self.prev_band[w + g].thr_quiet),
                    );
                } else if w == 0 && start_after_long {
                    band.thr =
                        (PSY_3GPP_RPEMIN * band.thr).max(band.thr.min(
                            PSY_3GPP_RPELEV * self.prev_band[s2l[g.min(15)] as usize].thr / 8.0,
                        ));
                }

                pe += Self::calc_pe(band);
                a += band.pe_const;
                active_lines += band.active_lines;

                // Selection of the bands for avoidance of holes.
                band.avoid_holes =
                    if spread_en[w + g] * avoid_hole_thr > band.energy || coefs[g].min_snr > 1.0 {
                        AH_NONE
                    } else {
                        AH_INACTIVE
                    };
            }
        }

        // Calculation of the desired perceptual entropy (CBR branch).
        let desired_bits = self.calc_bit_demand(pe, self.bitres_bits, is_short);
        let mut desired_pe = bits_to_pe(desired_bits as f32);
        if self.bitres_bits > 0 {
            desired_pe *=
                (self.pe_previous / bits_to_pe(self.bitres_bits as f32)).clamp(1.0 / 1.15, 1.15);
        }
        self.pe_previous = bits_to_pe(desired_bits as f32);
        self.bitres_alloc = desired_bits;

        if desired_pe < pe {
            // First estimation of the reduction value.
            for w in (0..wi.num_windows * 16).step_by(16) {
                let reduction = Self::calc_reduction(a, desired_pe, pe, active_lines);
                pe = 0.0;
                a = 0.0;
                active_lines = 0.0;
                for g in 0..num_bands {
                    let band = &mut self.band[w + g];
                    band.thr = Self::calc_reduced_thr(band, coefs[g].min_snr, reduction);
                    pe += Self::calc_pe(band);
                    a += band.pe_const;
                    active_lines += band.active_lines;
                }
            }

            // Second estimation of the reduction value.
            let mut delta_pe = 0.0f32;
            let mut norm_fac = 0.0f32;
            for _ in 0..2 {
                let mut pe_no_ah = 0.0f32;
                active_lines = 0.0;
                a = 0.0;
                for w in (0..wi.num_windows * 16).step_by(16) {
                    for g in 0..num_bands {
                        let band = &self.band[w + g];
                        if band.avoid_holes != AH_ACTIVE {
                            pe_no_ah += band.pe;
                            a += band.pe_const;
                            active_lines += band.active_lines;
                        }
                    }
                }
                let desired_pe_no_ah = (desired_pe - (pe - pe_no_ah)).max(0.0);
                let mut reduction = 0.0;
                if active_lines > 0.0 {
                    reduction = Self::calc_reduction(a, desired_pe_no_ah, pe_no_ah, active_lines);
                }
                pe = 0.0;
                for w in (0..wi.num_windows * 16).step_by(16) {
                    for g in 0..num_bands {
                        let band = &mut self.band[w + g];
                        if active_lines > 0.0 {
                            band.thr = Self::calc_reduced_thr(band, coefs[g].min_snr, reduction);
                        }
                        pe += Self::calc_pe(band);
                        band.norm_fac = if band.thr > 0.0 {
                            band.active_lines / band.thr
                        } else {
                            0.0
                        };
                        norm_fac += band.norm_fac;
                    }
                }
                delta_pe = desired_pe - pe;
                if delta_pe.abs() > 0.05 * desired_pe {
                    break;
                }
            }

            if pe < 1.15 * desired_pe {
                // Final threshold modification by linearization.
                norm_fac = if norm_fac != 0.0 { 1.0 / norm_fac } else { 0.0 };
                for w in (0..wi.num_windows * 16).step_by(16) {
                    for g in 0..num_bands {
                        let band = &mut self.band[w + g];
                        if band.active_lines > 0.5 {
                            let delta_sfb_pe = band.norm_fac * norm_fac * delta_pe;
                            let mut thr = band.thr;
                            thr *= (delta_sfb_pe / band.active_lines).exp2();
                            if thr > coefs[g].min_snr * band.energy
                                && band.avoid_holes == AH_INACTIVE
                            {
                                thr = band.thr.max(coefs[g].min_snr * band.energy);
                            }
                            band.thr = thr;
                        }
                    }
                }
            } else {
                // Further perceptual entropy reduction.
                let mut g = num_bands;
                while pe > desired_pe && g > 0 {
                    g -= 1;
                    for w in (0..wi.num_windows * 16).step_by(16) {
                        let band = &mut self.band[w + g];
                        if band.avoid_holes != AH_NONE && coefs[g].min_snr < PSY_SNR_1DB {
                            coefs[g].min_snr = PSY_SNR_1DB;
                            // A reduction step never lowers a threshold.
                            band.thr = band.thr.max(band.energy * PSY_SNR_1DB);
                            pe += band.active_lines * 1.5 - band.pe;
                        }
                    }
                }
            }
        }

        // Signal-relative mask ceiling: a band we still choose to code must
        // never be allowed noise within PSY_THRFL_CBR dB of its own energy.
        {
            let lim = PSY_THRFL_CBR;
            let knee = PSY_THRFL_CBR_KNEE;
            let lo = exp10f(-lim / 10.0);
            let l2f =
                self.sample_rate as f32 / 2.0 / if wi.num_windows == 1 { 1024.0 } else { 128.0 };
            for w in (0..wi.num_windows * 16).step_by(16) {
                let mut start = 0usize;
                for (g, &size) in band_sizes.iter().enumerate().take(num_bands) {
                    let band = &mut self.band[w + g];
                    if start as f32 * l2f >= knee {
                        band.thr = band.thr.min(coefs[g].ath.max(band.energy * lo));
                    }
                    start += size as usize;
                }
            }
        }

        *psy = [PsyBand::default(); 128];
        for w in (0..wi.num_windows * 16).step_by(16) {
            for (g, &size) in band_sizes.iter().enumerate().take(num_bands) {
                let band = &self.band[w + g];
                psy[w + g] = PsyBand {
                    threshold: band.thr,
                    energy: band.energy,
                    spread: band.active_lines * 2.0 / size as f32,
                    bits: pe_to_bits(band.pe),
                };
            }
        }

        self.prev_band.copy_from_slice(&self.band);
        self.coef[usize::from(is_short)] = coefs;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn init_constants_match_ffmpeg() {
        let long: &'static [u8] = &crate::tables::SWB_SIZES_1024_44100;
        let short: &'static [u8] = &crate::tables::SWB_SIZES_128_44100;
        let psy = Psy3gpp::new(44_100, 128_000, 1, 20_000, long, short);
        assert_eq!(psy.frame_bits, 2560);
        assert_eq!(psy.bitres_size, 3584);
        assert_eq!(psy.fill_level, 3584);
        assert!((psy.pe_min - 1_857.596_3).abs() < 0.01);
        assert!((psy.pe_max - 2_786.394_5).abs() < 0.01);
        // The threshold spread coefficients are in [0, 1); high bands
        // underflow to zero because the C computes the width from band 0.
        for g in 0..long.len() - 1 {
            let c = psy.coef[0][g];
            assert!((0.0..=1.0).contains(&c.spread_low[0]));
            assert!((0.0..=1.0).contains(&c.spread_hi[0]));
            assert!(c.min_snr >= PSY_SNR_25DB && c.min_snr <= PSY_SNR_1DB);
            if g < 8 {
                assert!(c.spread_low[0] > 0.0 && c.spread_low[0] < 1.0);
                assert!(c.spread_hi[0] > 0.0 && c.spread_hi[0] < 1.0);
            }
        }
    }

    #[test]
    fn ath_matches_reference_shape() {
        // ATH is +inf at DC, dips to its minimum around 3-4 kHz and rises
        // again towards high frequencies.
        assert!(ath(0.0, ATH_ADD).is_infinite());
        let mut min = (f32::INFINITY, 0usize);
        for f in (0..22_050).step_by(50) {
            let v = ath(f as f32, ATH_ADD);
            if v < min.0 {
                min = (v, f);
            }
        }
        assert!(
            (2000..=8000).contains(&min.1),
            "ATH minimum at {} Hz",
            min.1
        );
        assert!(ath(15_000.0, ATH_ADD) > ath(4000.0, ATH_ADD));
    }

    #[test]
    fn bit_demand_stays_in_range() {
        let long: &'static [u8] = &crate::tables::SWB_SIZES_1024_44100;
        let short: &'static [u8] = &crate::tables::SWB_SIZES_128_44100;
        let mut psy = Psy3gpp::new(44_100, 128_000, 1, 20_000, long, short);
        for _ in 0..50 {
            let bits = psy.calc_bit_demand(2000.0, 2000, false);
            assert!(bits > 0);
            assert!(bits <= 2560 + psy.bitres_size);
        }
    }
}

#[cfg(test)]
mod golden {
    //! Golden vectors from the FFmpeg reference psy model, captured with a C
    //! harness (`psy_harness.c`) that calls `ff_psy_init` +
    //! `psy.model->analyze` directly on a fresh context with the deterministic
    //! spectrum `1e5*exp(-i/300)*sin(0.013 i) + 3e4*cos(0.37 i)*exp(-i/700)`.
    use super::*;
    use crate::coder::{EIGHT_SHORT_SEQUENCE, ONLY_LONG_SEQUENCE, SingleChannelElement};
    use crate::psy::WindowInfo;

    fn harness_coeffs() -> [f32; 1024] {
        let mut c = [0.0f32; 1024];
        for (i, v) in c.iter_mut().enumerate() {
            let x = i as f64 * 0.013;
            *v = (1.0e5 * (-(i as f64) / 300.0).exp() * x.sin()
                + 3.0e4 * (i as f64 * 0.37).cos() * (-(i as f64) / 700.0).exp())
                as f32;
        }
        c
    }

    fn analyze(short: bool, out: &mut [PsyBand; 128]) -> Psy3gpp {
        let sce = SingleChannelElement {
            coeffs: harness_coeffs(),
            ..Default::default()
        };
        let mut wi = WindowInfo::default();
        if short {
            wi.window_type = [EIGHT_SHORT_SEQUENCE; 2];
            wi.num_windows = 8;
            wi.grouping = [1; 8];
            wi.window_shape = 0;
        } else {
            wi.window_type = [ONLY_LONG_SEQUENCE; 2];
            wi.window_shape = 1;
        }
        let mut psy = Psy3gpp::new(
            44_100,
            128_000,
            1,
            20_000,
            crate::tables::SWB_SIZES_1024_44100.as_slice(),
            crate::tables::SWB_SIZES_128_44100.as_slice(),
        );
        psy.analyze(&sce, &wi, 0, out);
        psy
    }

    fn check(got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            let tol = 1e-4 * w.abs().max(1.0);
            assert!(
                (g - w).abs() <= tol,
                "band {i}: got {g}, reference {w} (tol {tol})"
            );
        }
    }

    #[test]
    fn long_frame_matches_reference() {
        let mut out = [PsyBand::default(); 128];
        let psy = analyze(false, &mut out);
        check(
            &out[..49].iter().map(|b| b.energy).collect::<Vec<_>>(),
            &REF_LONG_EN,
        );
        check(
            &out[..49].iter().map(|b| b.threshold).collect::<Vec<_>>(),
            &REF_LONG_THR,
        );
        check(
            &out[..49].iter().map(|b| b.spread).collect::<Vec<_>>(),
            &REF_LONG_SPREAD,
        );
        assert_eq!(psy.bitres_alloc(), 5760);
    }

    #[test]
    fn short_frame_matches_reference() {
        let mut out = [PsyBand::default(); 128];
        let psy = analyze(true, &mut out);
        check(
            &out[..14].iter().map(|b| b.energy).collect::<Vec<_>>(),
            &REF_SHORT_EN,
        );
        check(
            &out[..14].iter().map(|b| b.threshold).collect::<Vec<_>>(),
            &REF_SHORT_THR,
        );
        check(
            &out[..14].iter().map(|b| b.spread).collect::<Vec<_>>(),
            &REF_SHORT_SPREAD,
        );
        assert_eq!(psy.bitres_alloc(), 5120);
    }

    const REF_LONG_EN: [f32; 49] = [
        2656785408.000000,
        441247872.000000,
        851966784.000000,
        2961149952.000000,
        9079546880.000000,
        2533832192.000000,
        67206160.000000,
        4652468224.000000,
        16198638592.000000,
        9645213696.000000,
        7616393728.000000,
        40485380096.000000,
        12394915840.000000,
        51214008320.000000,
        18600400896.000000,
        55537868800.000000,
        25308594176.000000,
        75624284160.000000,
        53732478976.000000,
        44662337536.000000,
        60303806464.000000,
        55726280704.000000,
        40297025536.000000,
        26942584832.000000,
        14223295488.000000,
        9624368128.000000,
        6393935360.000000,
        12427623424.000000,
        29461272576.000000,
        35604996096.000000,
        30613180416.000000,
        20222849024.000000,
        11004180480.000000,
        5868951552.000000,
        4498127872.000000,
        5524001792.000000,
        7395005440.000000,
        8424441856.000000,
        7536707072.000000,
        5167159808.000000,
        2851565824.000000,
        1765867392.000000,
        1881310976.000000,
        2420471808.000000,
        2708548352.000000,
        2511028480.000000,
        1938304384.000000,
        1301498112.000000,
        0.000000,
    ];
    const REF_LONG_THR: [f32; 49] = [
        20080538.000000,
        14895616.000000,
        16405414.000000,
        20524484.000000,
        26503012.000000,
        19892592.000000,
        3108978.000000,
        22601256.000000,
        30950800.000000,
        26914994.000000,
        25365778.000000,
        40994924.000000,
        28748970.000000,
        44389964.000000,
        32199620.000000,
        45657912.000000,
        35292344.000000,
        51005260.000000,
        45134552.000000,
        42364128.000000,
        47001128.000000,
        45712044.000000,
        40931572.000000,
        35978312.000000,
        29847132.000000,
        26900058.000000,
        24316980.000000,
        28769368.000000,
        36994952.000000,
        39302360.000000,
        37445028.000000,
        32995262.000000,
        27852976.000000,
        23831570.000000,
        22432392.000000,
        23498942.000000,
        25183316.000000,
        26007594.000000,
        25300448.000000,
        23142058.000000,
        20367922.000000,
        18571000.000000,
        18789384.000000,
        19714412.000000,
        20158100.000000,
        19857142.000000,
        18894188.000000,
        17590810.000000,
        1.267565,
    ];
    const REF_LONG_SPREAD: [f32; 49] = [
        1.968923, 1.761341, 1.846915, 1.808845, 1.998463, 1.859719, 1.704725, 1.890250, 1.997737,
        1.968632, 1.891097, 1.990869, 1.971513, 1.991732, 1.975775, 1.985273, 1.962420, 1.977757,
        1.940734, 1.943289, 1.958906, 1.941835, 1.926744, 1.830376, 1.594981, 1.774927, 1.729885,
        1.623207, 1.862025, 1.855889, 1.867784, 1.807854, 1.607541, 1.744028, 1.772108, 1.627960,
        1.605138, 1.659797, 1.601947, 1.669171, 1.705312, 1.794174, 1.776159, 1.706649, 1.661540,
        1.679230, 1.690907, 1.714126, 0.000000,
    ];
    const REF_SHORT_EN: [f32; 14] = [
        2656785408.000000,
        441247872.000000,
        851966784.000000,
        2961149952.000000,
        9079546880.000000,
        2601038592.000000,
        20851105792.000000,
        11359059968.000000,
        46387929088.000000,
        35859283968.000000,
        46350036992.000000,
        80846446592.000000,
        84286947328.000000,
        80159334400.000000,
    ];
    const REF_SHORT_THR: [f32; 14] = [
        2110359552.000000,
        20179498.000000,
        22103556.000000,
        27302808.000000,
        7212140032.000000,
        26639318.000000,
        43100932.000000,
        36705920.000000,
        54788432.000000,
        50529308.000000,
        54774048.000000,
        66057080.000000,
        67037500.000000,
        20135114752.000000,
    ];
    const REF_SHORT_SPREAD: [f32; 14] = [
        1.968923, 1.761341, 1.846915, 1.808845, 1.998463, 1.504977, 1.887677, 1.857391, 1.927037,
        1.900243, 1.930641, 1.947495, 1.950724, 1.951196,
    ];

    #[test]
    fn rate_control_retry_rewinds_carried_state() {
        // The rate-control loop re-runs the analysis for the same frame; the
        // carried state must rewind so it advances exactly once per frame.
        let sce = SingleChannelElement {
            coeffs: harness_coeffs(),
            ..Default::default()
        };
        let wi = WindowInfo {
            window_type: [ONLY_LONG_SEQUENCE; 2],
            window_shape: 1,
            ..Default::default()
        };
        let mut psy = Psy3gpp::new(
            44_100,
            128_000,
            1,
            20_000,
            crate::tables::SWB_SIZES_1024_44100.as_slice(),
            crate::tables::SWB_SIZES_128_44100.as_slice(),
        );
        let mut first = [PsyBand::default(); 128];
        psy.begin_frame();
        psy.analyze(&sce, &wi, 1024, &mut first);
        let state = (
            psy.fill_level,
            psy.pe_min,
            psy.pe_max,
            psy.pe_previous,
            psy.bitres_alloc,
            psy.prev_band,
        );
        let mut retry = [PsyBand::default(); 128];
        psy.analyze(&sce, &wi, 1024, &mut retry);
        assert_eq!(
            (
                psy.fill_level,
                psy.pe_min,
                psy.pe_max,
                psy.pe_previous,
                psy.bitres_alloc,
                psy.prev_band,
            ),
            state,
            "a retry must not advance the carried state"
        );
        for (i, (a, b)) in first.iter().zip(&retry).enumerate() {
            assert_eq!(a.threshold, b.threshold, "band {i} threshold");
            assert_eq!(a.energy, b.energy, "band {i} energy");
            assert_eq!(a.spread, b.spread, "band {i} spread");
            assert_eq!(a.bits, b.bits, "band {i} bits");
        }
    }
}
