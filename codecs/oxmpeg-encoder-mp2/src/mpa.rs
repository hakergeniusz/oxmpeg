//! MPEG audio layer II frame encoder.
//!
//! Direct port of FFmpeg's `libavcodec/mpegaudioenc.c` (LGPL-2.1-or-later),
//! following the fixed-point (`mp2fixed`) variant so the arithmetic is
//! deterministic across platforms: the analysis filterbank is fixed point,
//! and the quantization divides by the scalefactor with integer shifts and
//! multiplies.

use oxmpeg_core::error::{Error, Result};

use crate::bitwriter::BitWriter;
use crate::filterbank::{AnalysisFilter, P, SBLIMIT};
use crate::psy::PsyModel;
use crate::tables::{
    ALLOC_TABLES, BITRATE_TAB_L2, FIXED_SMR, FREQ_TAB, NB_SCALE_FACTORS, QUANT_BITS, QUANT_SNR,
    QUANT_STEPS, SBLIMIT_TABLE,
};

/// Samples per coded frame (`MPA_FRAME_SIZE`).
pub const MPA_FRAME_SIZE: usize = 1152;

/// Maximum channels of the reference encoder (`MPA_MAX_CHANNELS`).
pub const MPA_MAX_CHANNELS: usize = 2;

/// `MPA_STEREO` / `MPA_JSTEREO` / `MPA_MONO` channel mode codes.
const MPA_STEREO: u32 = 0;
const MPA_JSTEREO: u32 = 1;
const MPA_MONO: u32 = 3;

/// Encoder tuning beyond the reference behavior.
///
/// The defaults reproduce FFmpeg's `mp2fixed` output bit for bit.  Enabling
/// either option leaves the bitstream syntax intact but changes the coding
/// decisions, so byte parity with the reference is intentionally lost.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MpaOptions {
    /// Replace the fixed SMR table with the FFT psychoacoustic model.
    pub psy: bool,
    /// Intensity joint stereo for stereo input (mode extension = bound).
    pub joint_stereo: bool,
}

/// Subband allocation states of `compute_bit_allocation`.
const SB_NOTALLOCATED: u8 = 0;
const SB_ALLOCATED: u8 = 1;
const SB_NOMORE: u8 = 2;

/// Maximum share of a subband's energy that intensity stereo may lose.
const INTENSITY_MAX_RESIDUAL: f64 = 0.1;

/// One encoder's state (`MpegAudioContext`).
pub struct MpaEncoder {
    nb_channels: usize,
    /// 1 if MPEG-2 low bitrate (LSF) is selected.
    lsf: usize,
    bitrate_index: usize,
    freq_index: usize,
    /// Frame size in bits, without padding.
    frame_size: i32,
    frame_frac: i32,
    frame_frac_incr: i32,
    do_padding: bool,
    filter: AnalysisFilter,
    /// `sb_samples[ch][block][slot][subband]`.
    sb_samples: [[[[i32; SBLIMIT]; 12]; 3]; MPA_MAX_CHANNELS],
    /// `scale_factors[ch][subband][block]`.
    scale_factors: [[[u8; 3]; SBLIMIT]; MPA_MAX_CHANNELS],
    /// Scalefactor transmission code per subband.
    scale_code: [[u8; SBLIMIT]; MPA_MAX_CHANNELS],
    sblimit: usize,
    alloc_table: &'static [u8],
    scale_factor_table: [i32; 64],
    scale_factor_shift: [i8; 64],
    scale_factor_mult: [u16; 64],
    scale_diff_table: [u8; 128],
    /// Total number of bits per allocation group.
    total_quant_bits: [u16; 17],
    options: MpaOptions,
    /// FFT psychoacoustic model, when enabled.
    psy: Option<PsyModel>,
    /// First intensity-stereo subband of the current frame (`sblimit` when
    /// joint stereo is off or unused).
    bound: usize,
    /// Joint stereo mode is selected for this stream (constant per stream so
    /// the demuxer's frame probe always sees matching headers).
    joint_mode: bool,
    /// Left share of the sum signal per intensity subband and block.
    intensity_ratio: [[f32; 3]; SBLIMIT],
    /// Scalefactors of the folded sum signal per intensity subband and block,
    /// used for quantization only.
    intensity_sf: [[u8; 3]; SBLIMIT],
}

/// `ff_mpa_l2_select_table`: pick the layer II allocation table.
fn l2_select_table(bitrate: i32, nb_channels: usize, freq: u32, lsf: usize) -> usize {
    let ch_bitrate = bitrate / nb_channels as i32;
    if lsf == 0 {
        if (freq == 48000 && ch_bitrate >= 56) || (56..=80).contains(&ch_bitrate) {
            0
        } else if freq != 48000 && ch_bitrate >= 96 {
            1
        } else if freq != 32000 && ch_bitrate <= 48 {
            2
        } else {
            3
        }
    } else {
        4
    }
}

impl MpaEncoder {
    /// `mpa_encode_init`: validate the parameters and build the tables.
    ///
    /// `bit_rate` 0 selects the reference's default (384 kbit/s for MPEG-1,
    /// 160 kbit/s for MPEG-2 LSF).
    pub fn new(sample_rate: u32, bit_rate: i64, channels: usize) -> Result<Self> {
        Self::with_options(sample_rate, bit_rate, channels, MpaOptions::default())
    }

    /// Like [`MpaEncoder::new`], with explicit tuning options.
    pub fn with_options(
        sample_rate: u32,
        bit_rate: i64,
        channels: usize,
        options: MpaOptions,
    ) -> Result<Self> {
        if channels != 1 && channels != 2 {
            return Err(Error::InvalidArgument);
        }
        let mut bitrate = (bit_rate / 1000) as i32;

        // encoding freq
        let mut lsf = 0usize;
        let mut freq_index = 0usize;
        loop {
            if freq_index >= 3 {
                // The reference asserts here; reject cleanly instead.
                return Err(Error::InvalidArgument);
            }
            if FREQ_TAB[freq_index] == sample_rate {
                break;
            }
            if FREQ_TAB[freq_index] / 2 == sample_rate {
                lsf = 1;
                break;
            }
            freq_index += 1;
        }

        // encoding bitrate & frequency
        let mut bitrate_index = 1usize;
        while bitrate_index < 15 {
            if BITRATE_TAB_L2[lsf][bitrate_index] as i32 == bitrate {
                break;
            }
            bitrate_index += 1;
        }
        if bitrate_index == 15 && bit_rate == 0 {
            bitrate_index = 14;
            bitrate = BITRATE_TAB_L2[lsf][bitrate_index] as i32;
        }
        if bitrate_index == 15 {
            // "bitrate %d is not allowed in mp2"
            return Err(Error::InvalidArgument);
        }

        // compute total header size & pad bit
        // The C expression is (float)(bitrate*1000*1152) / (freq * 8.0): the
        // numerator is rounded to single precision, then promoted to double.
        let a =
            ((bitrate * 1000 * MPA_FRAME_SIZE as i32) as f32) as f64 / (sample_rate as f64 * 8.0);
        let frame_size = (a as i32) * 8;
        let frame_frac_incr = ((a - a.floor()) * 65536.0) as i32;

        // select the right allocation table
        let table = l2_select_table(bitrate, channels, sample_rate, lsf);

        let mut scale_factor_table = [0i32; 64];
        let mut scale_factor_shift = [0i8; 64];
        let mut scale_factor_mult = [0u16; 64];
        for i in 0..64 {
            let mut v = (((3 - i as i32) as f64 / 3.0).exp2() * f64::from(1 << 20)) as i32;
            if v <= 0 {
                v = 1;
            }
            scale_factor_table[i] = v;
            scale_factor_shift[i] = (21 - P as i32 - (i as i32 / 3)) as i8;
            scale_factor_mult[i] = (f64::from(1 << P) * ((i % 3) as f64 / 3.0).exp2()) as u16;
        }

        let mut scale_diff_table = [0u8; 128];
        for i in 0..128 {
            let mut v = i as i32 - 64;
            if v <= -3 {
                v = 0;
            } else if v < 0 {
                v = 1;
            } else if v == 0 {
                v = 2;
            } else if v < 3 {
                v = 3;
            } else {
                v = 4;
            }
            scale_diff_table[i] = v as u8;
        }

        let mut total_quant_bits = [0u16; 17];
        for i in 0..17 {
            let v = QUANT_BITS[i];
            let v = if v < 0 { -v } else { v * 3 };
            total_quant_bits[i] = (12 * v) as u16;
        }

        Ok(Self {
            nb_channels: channels,
            lsf,
            bitrate_index,
            freq_index,
            frame_size,
            frame_frac: 0,
            frame_frac_incr,
            do_padding: false,
            filter: AnalysisFilter::new(),
            sb_samples: [[[[0; SBLIMIT]; 12]; 3]; MPA_MAX_CHANNELS],
            scale_factors: [[[0; 3]; SBLIMIT]; MPA_MAX_CHANNELS],
            scale_code: [[0; SBLIMIT]; MPA_MAX_CHANNELS],
            sblimit: SBLIMIT_TABLE[table],
            alloc_table: ALLOC_TABLES[table],
            scale_factor_table,
            scale_factor_shift,
            scale_factor_mult,
            scale_diff_table,
            total_quant_bits,
            options,
            psy: options.psy.then(|| PsyModel::new(sample_rate)),
            bound: SBLIMIT_TABLE[table],
            joint_mode: false,
            intensity_ratio: [[0.5; 3]; SBLIMIT],
            intensity_sf: [[0; 3]; SBLIMIT],
        })
    }

    /// Number of channels this encoder was opened with.
    pub fn channels(&self) -> usize {
        self.nb_channels
    }

    /// Encode one frame of 1152 interleaved samples into a complete MPEG
    /// audio layer II frame (`mpa_encode_frame`).
    pub fn encode_frame(&mut self, samples: &[i16]) -> Vec<u8> {
        debug_assert_eq!(samples.len(), MPA_FRAME_SIZE * self.nb_channels);
        for ch in 0..self.nb_channels {
            self.filter.filter(
                ch,
                &samples[ch..],
                self.nb_channels,
                &mut self.sb_samples[ch],
            );
        }

        // Per-channel SMR: the FFT model when enabled, else the reference's
        // fixed table.
        let mut smr = [[0i16; SBLIMIT]; MPA_MAX_CHANNELS];
        if let Some(psy) = self.psy.as_mut() {
            for ch in 0..self.nb_channels {
                smr[ch] = psy.smr(ch, samples, self.nb_channels, self.sblimit);
            }
        } else {
            for ch in 0..self.nb_channels {
                self.psycho_acoustic_model(&mut smr[ch]);
            }
        }

        // Intensity joint stereo: choose the bound, fold the upper subbands
        // into their sum signal and score the shared allocation.
        self.joint_mode = self.options.joint_stereo && self.nb_channels == 2;
        self.bound = self.sblimit;
        if self.joint_mode {
            let bound = self.select_bound();
            // Keep the mode constant across frames: when no bound qualifies,
            // signal the highest one and fold anyway (the decoder always
            // shares the allocation above the signalled bound).
            self.bound = if bound < self.sblimit { bound } else { 16 };
            if self.bound < self.sblimit {
                self.fold_intensity(&mut smr);
            }
        }

        for ch in 0..self.nb_channels {
            self.compute_scale_factors(ch);
        }

        let mut bit_alloc = [[0u8; SBLIMIT]; MPA_MAX_CHANNELS];
        let (frame_size, padding) = self.compute_bit_allocation(&smr, &mut bit_alloc);

        self.encode_frame_bits(frame_size, padding, &bit_alloc)
    }

    /// `compute_scale_factors`: derive the scalefactors and their transmission
    /// code for one channel.
    ///
    /// With intensity stereo active, the subbands at or above `bound` are
    /// handled once, from channel 0's sum signal: the sum's scalefactor is
    /// kept for quantization and both channels' transmitted factors are
    /// derived from it and the measured left/right shares.
    fn compute_scale_factors(&mut self, ch: usize) {
        for j in 0..self.sblimit {
            if j >= self.bound {
                if ch == 1 {
                    continue;
                }
                let mut sf_sum = self.compute_block_scale_factors(0, j);
                let _ = Self::pick_scale_code(&mut sf_sum, &self.scale_diff_table);
                self.intensity_sf[j] = sf_sum;
                let mut sf0 = [0u8; 3];
                let mut sf1 = [0u8; 3];
                for k in 0..3 {
                    let a0 = self.intensity_ratio[j][k].clamp(1e-4, 1.0 - 1e-4);
                    let o0 = (-3.0 * a0.log2()).round() as i32;
                    let o1 = (-3.0 * (1.0 - a0).log2()).round() as i32;
                    sf0[k] = (sf_sum[k] as i32 + o0).clamp(0, 62) as u8;
                    sf1[k] = (sf_sum[k] as i32 + o1).clamp(0, 62) as u8;
                }
                self.scale_code[0][j] = Self::pick_scale_code(&mut sf0, &self.scale_diff_table);
                self.scale_factors[0][j] = sf0;
                self.scale_code[1][j] = Self::pick_scale_code(&mut sf1, &self.scale_diff_table);
                self.scale_factors[1][j] = sf1;
                continue;
            }
            let mut sf = self.compute_block_scale_factors(ch, j);
            let code = Self::pick_scale_code(&mut sf, &self.scale_diff_table);
            self.scale_factors[ch][j] = sf;
            self.scale_code[ch][j] = code;
        }
    }

    /// Per-block scalefactor indices of one channel and subband, from the
    /// block's peak sample.
    fn compute_block_scale_factors(&self, ch: usize, j: usize) -> [u8; 3] {
        let mut sf = [0u8; 3];
        for (i, s) in sf.iter_mut().enumerate() {
            // find the max absolute value
            let mut vmax = self.sb_samples[ch][i][0][j].abs();
            for k in 1..12 {
                let v = self.sb_samples[ch][i][k][j].abs();
                if v > vmax {
                    vmax = v;
                }
            }
            // compute the scalefactor index using log 2 computations
            *s = if vmax > 1 {
                let n = 31 - (vmax as u32).leading_zeros() as i32;
                // n is the position of the MSB of vmax; use at most 2
                // compares to find the index
                let mut index = (21 - n) * 3 - 3;
                if index >= 0 {
                    while vmax <= self.scale_factor_table[index as usize + 1] {
                        index += 1;
                    }
                } else {
                    index = 0; // very unlikely case of overflow
                }
                index as u8
            } else {
                62 // value 63 is not allowed
            };
        }
        sf
    }

    /// Transmission factor for a set of three block scalefactors: are they
    /// close enough to each other to be coded in fewer bits?  Harmonizes `sf`
    /// in place, exactly like the reference switch.
    fn pick_scale_code(sf: &mut [u8; 3], scale_diff_table: &[u8; 128]) -> u8 {
        let d1 = scale_diff_table[(sf[0] as i32 - sf[1] as i32 + 64) as usize];
        let d2 = scale_diff_table[(sf[1] as i32 - sf[2] as i32 + 64) as usize];

        // handle the 25 cases (the C switch on d1 * 5 + d2)
        match d1 * 5 + d2 {
            // 0*5+0, 0*5+4, 3*5+4, 4*5+0, 4*5+4
            0 | 4 | 19 | 20 | 24 => 0,
            // 0*5+1, 0*5+2, 4*5+1, 4*5+2
            1 | 2 | 21 | 22 => {
                sf[2] = sf[1];
                3
            }
            // 0*5+3, 4*5+3
            3 | 23 => {
                sf[1] = sf[2];
                3
            }
            // 1*5+0, 1*5+4, 2*5+4
            5 | 9 | 14 => {
                sf[1] = sf[0];
                1
            }
            // 1*5+1, 1*5+2, 2*5+0, 2*5+1, 2*5+2
            6 | 7 | 10 | 11 | 12 => {
                sf[1] = sf[0];
                sf[2] = sf[0];
                2
            }
            // 2*5+3, 3*5+3
            13 | 18 => {
                sf[1] = sf[2];
                sf[0] = sf[1];
                2
            }
            // 3*5+0, 3*5+1, 3*5+2
            15..=17 => {
                sf[0] = sf[1];
                sf[2] = sf[1];
                2
            }
            // 1*5+3
            8 => {
                if sf[0] > sf[2] {
                    sf[0] = sf[2];
                }
                sf[1] = sf[0];
                sf[2] = sf[0];
                2
            }
            // cannot happen (av_assert2(0) in the reference)
            _ => unreachable!(),
        }
    }

    /// `psycho_acoustic_model`: the fixed SMR table, in tenths of a dB.
    fn psycho_acoustic_model(&self, smr: &mut [i16; SBLIMIT]) {
        for i in 0..self.sblimit {
            smr[i] = (FIXED_SMR[i] * 10.0) as i16;
        }
    }

    /// Choose the first intensity-stereo subband: the lowest bound (4, 8, 12
    /// or 16, the values the 2-bit mode extension can signal) above which the
    /// sum signal represents both channels to within 10% of the band energy.
    /// Returns `sblimit` when no bound qualifies.
    fn select_bound(&self) -> usize {
        for &b in &[4usize, 8, 12, 16] {
            if b >= self.sblimit {
                break;
            }
            let mut ok = true;
            for j in b..self.sblimit {
                let (mut el, mut er, mut elr) = (0f64, 0f64, 0f64);
                for k in 0..3 {
                    for l in 0..12 {
                        let l0 = self.sb_samples[0][k][l][j] as f64;
                        let r0 = self.sb_samples[1][k][l][j] as f64;
                        el += l0 * l0;
                        er += r0 * r0;
                        elr += l0 * r0;
                    }
                }
                let etot = el + er;
                if etot < 1.0 {
                    // Silent band: sharing the allocation costs nothing.
                    continue;
                }
                let esum = etot + 2.0 * elr;
                if esum <= 0.0 {
                    ok = false;
                    break;
                }
                // Residual of the best scaled-sum reconstruction.
                let resid = el - (el + elr) * (el + elr) / esum;
                if resid > INTENSITY_MAX_RESIDUAL * etot {
                    ok = false;
                    break;
                }
            }
            if ok {
                return b;
            }
        }
        self.sblimit
    }

    /// Fold the subbands at or above `bound` into their sum signal, record
    /// each block's left share and score the shared allocation by the
    /// louder channel.
    fn fold_intensity(&mut self, smr: &mut [[i16; SBLIMIT]; MPA_MAX_CHANNELS]) {
        for j in self.bound..self.sblimit {
            for k in 0..3 {
                let (mut sl, mut ss) = (0f64, 0f64);
                for l in 0..12 {
                    let l0 = self.sb_samples[0][k][l][j] as f64;
                    let r0 = self.sb_samples[1][k][l][j] as f64;
                    sl += l0 * (l0 + r0);
                    ss += (l0 + r0) * (l0 + r0);
                }
                self.intensity_ratio[j][k] = if ss > 0.0 {
                    (sl / ss).clamp(1e-3, 1.0 - 1e-3) as f32
                } else {
                    0.5
                };
            }
            for k in 0..3 {
                for l in 0..12 {
                    self.sb_samples[0][k][l][j] =
                        self.sb_samples[0][k][l][j].saturating_add(self.sb_samples[1][k][l][j]);
                }
            }
            smr[0][j] = smr[0][j].max(smr[1][j]);
            smr[1][j] = smr[0][j];
        }
    }

    /// `compute_bit_allocation`: greedily maximize the SMR within the frame
    /// budget.  Returns the frame size in bytes and the trailing padding bits.
    fn compute_bit_allocation(
        &mut self,
        smr1: &[[i16; SBLIMIT]; MPA_MAX_CHANNELS],
        bit_alloc: &mut [[u8; SBLIMIT]; MPA_MAX_CHANNELS],
    ) -> (usize, i32) {
        let mut smr = *smr1;
        let mut subband_status = [[SB_NOTALLOCATED; SBLIMIT]; MPA_MAX_CHANNELS];
        *bit_alloc = [[0; SBLIMIT]; MPA_MAX_CHANNELS];

        // compute frame size and padding
        let mut max_frame_size = self.frame_size;
        self.frame_frac += self.frame_frac_incr;
        if self.frame_frac >= 65536 {
            self.frame_frac -= 65536;
            self.do_padding = true;
            max_frame_size += 8;
        } else {
            self.do_padding = false;
        }

        // compute the header + bit alloc size
        let mut current_frame_size = 32i32;
        let mut alloc_pos = 0usize;
        for i in 0..self.sblimit {
            let incr = self.alloc_table[alloc_pos] as i32;
            // Intensity subbands transmit one allocation field for both
            // channels.
            let channels = if i >= self.bound { 1 } else { self.nb_channels } as i32;
            current_frame_size += incr * channels;
            alloc_pos += 1 << incr;
        }

        loop {
            // look for the subband with the largest signal to mask ratio
            let mut max_sb: i32 = -1;
            let mut max_ch = 0usize;
            let mut max_smr = i16::MIN;
            let intensity = self.bound < self.sblimit;
            for ch in 0..self.nb_channels {
                for i in 0..self.sblimit {
                    // Intensity subbands share one allocation and one set of
                    // mantissas, so they are scheduled through channel 0.
                    if ch == 1 && intensity && i >= self.bound {
                        continue;
                    }
                    if smr[ch][i] > max_smr && subband_status[ch][i] != SB_NOMORE {
                        max_smr = smr[ch][i];
                        max_sb = i as i32;
                        max_ch = ch;
                    }
                }
            }
            if max_sb < 0 {
                break;
            }
            let max_sb = max_sb as usize;

            // find alloc table entry
            let mut alloc_pos = 0usize;
            for _ in 0..max_sb {
                alloc_pos += 1 << self.alloc_table[alloc_pos];
            }

            let intensity = self.bound < self.sblimit && max_sb >= self.bound;
            let incr = if subband_status[max_ch][max_sb] == SB_NOTALLOCATED {
                // nothing was coded for this band: add the necessary bits
                let mut incr: i32 =
                    2 + NB_SCALE_FACTORS[self.scale_code[max_ch][max_sb] as usize] as i32 * 6;
                if intensity {
                    // Both channels transmit a scale code and its factors,
                    // but only one set of mantissas.
                    incr += 2 + NB_SCALE_FACTORS[self.scale_code[1][max_sb] as usize] as i32 * 6;
                }
                incr += self.total_quant_bits[self.alloc_table[alloc_pos + 1] as usize] as i32;
                incr
            } else {
                // increment bit allocation
                let b = bit_alloc[max_ch][max_sb] as usize;
                self.total_quant_bits[self.alloc_table[alloc_pos + b + 1] as usize] as i32
                    - self.total_quant_bits[self.alloc_table[alloc_pos + b] as usize] as i32
            };

            if current_frame_size + incr <= max_frame_size {
                // can increase size
                bit_alloc[max_ch][max_sb] += 1;
                let b = bit_alloc[max_ch][max_sb] as usize;
                current_frame_size += incr;
                // decrease smr by the resolution we added
                smr[max_ch][max_sb] = smr1[max_ch][max_sb]
                    - QUANT_SNR[self.alloc_table[alloc_pos + b] as usize] as i16;
                // max allocation size reached?
                if b == (1 << self.alloc_table[alloc_pos]) - 1 {
                    subband_status[max_ch][max_sb] = SB_NOMORE;
                } else {
                    subband_status[max_ch][max_sb] = SB_ALLOCATED;
                }
            } else {
                // cannot increase the size of this subband
                subband_status[max_ch][max_sb] = SB_NOMORE;
            }
        }
        // Intensity subbands decode both channels from channel 0's fields.
        if self.bound < self.sblimit {
            for j in self.bound..self.sblimit {
                bit_alloc[1][j] = bit_alloc[0][j];
            }
        }
        let padding = max_frame_size - current_frame_size;
        debug_assert!(padding >= 0);
        (max_frame_size as usize / 8, padding)
    }

    /// Quantization and writing of the subband samples (`encode_subbands`,
    /// fixed-point variant).
    fn encode_subbands(&self, bw: &mut BitWriter, bit_alloc: &[[u8; SBLIMIT]; MPA_MAX_CHANNELS]) {
        for k in 0..3 {
            for l in (0..12).step_by(3) {
                let mut j = 0usize;
                for i in 0..self.sblimit {
                    let bit_alloc_bits = self.alloc_table[j] as usize;
                    for ch in 0..self.nb_channels {
                        // Intensity subbands code one channel's mantissas.
                        if ch == 1 && i >= self.bound {
                            continue;
                        }
                        let b = bit_alloc[ch][i] as usize;
                        if b != 0 {
                            // encode 3 subband samples of the same subband at a time
                            let qindex = self.alloc_table[j + b] as usize;
                            let steps = QUANT_STEPS[qindex];
                            let mut q = [0i32; 3];

                            for m in 0..3 {
                                let sample = self.sb_samples[ch][k][l + m][i];
                                // divide by scalefactor
                                let e = if ch == 0 && i >= self.bound {
                                    // the sum signal is quantized with its own
                                    // factor; both channels transmit derived ones
                                    self.intensity_sf[i][k] as usize
                                } else {
                                    self.scale_factors[ch][i][k] as usize
                                };
                                let shift = self.scale_factor_shift[e];
                                let mult = self.scale_factor_mult[e] as i32;
                                let mut q1: i32 = if shift < 0 {
                                    sample.wrapping_shl((-shift) as u32)
                                } else {
                                    sample >> shift
                                };
                                q1 = q1.wrapping_mul(mult) >> P;
                                q1 += 1 << P;
                                if q1 < 0 {
                                    q1 = 0;
                                }
                                q[m] = ((q1 as u32).wrapping_mul(steps as u32) >> (P + 1)) as i32;
                                if q[m] >= steps {
                                    q[m] = steps - 1;
                                }
                                debug_assert!((0..steps).contains(&q[m]));
                            }
                            let bits = QUANT_BITS[qindex];
                            if bits < 0 {
                                // group the 3 values to save bits
                                bw.put_bits(
                                    (-bits) as u32,
                                    (q[0] + steps * (q[1] + steps * q[2])) as u32,
                                );
                            } else {
                                bw.put_bits(bits as u32, q[0] as u32);
                                bw.put_bits(bits as u32, q[1] as u32);
                                bw.put_bits(bits as u32, q[2] as u32);
                            }
                        }
                    }
                    // next subband in alloc table
                    j += 1 << bit_alloc_bits;
                }
            }
        }
    }

    /// `encode_frame`: the complete MPEG audio layer II frame.
    fn encode_frame_bits(
        &mut self,
        frame_size: usize,
        padding: i32,
        bit_alloc: &[[u8; SBLIMIT]; MPA_MAX_CHANNELS],
    ) -> Vec<u8> {
        let mut bw = BitWriter::new();

        // header
        bw.put_bits(12, 0xfff);
        bw.put_bits(1, (1 - self.lsf) as u32); // 1 = MPEG-1 ID, 0 = MPEG-2 LSF ID
        bw.put_bits(2, 4 - 2); // layer 2
        bw.put_bits(1, 1); // no error protection
        bw.put_bits(4, self.bitrate_index as u32);
        bw.put_bits(2, self.freq_index as u32);
        bw.put_bits(1, self.do_padding as u32); // use padding
        bw.put_bits(1, 0); // private bit
        let joint = self.joint_mode;
        bw.put_bits(
            2,
            if self.nb_channels == 2 {
                if joint { MPA_JSTEREO } else { MPA_STEREO }
            } else {
                MPA_MONO
            },
        );
        // Mode extension: first intensity subband / 4 - 1.
        bw.put_bits(
            2,
            if joint {
                (self.bound / 4 - 1) as u32
            } else {
                0
            },
        );
        bw.put_bits(1, 0); // no copyright
        bw.put_bits(1, 1); // original
        bw.put_bits(2, 0); // no emphasis

        // bit allocation
        let mut j = 0usize;
        for i in 0..self.sblimit {
            let bit_alloc_bits = self.alloc_table[j] as u32;
            // Intensity subbands transmit one allocation for both channels.
            let channels = if i >= self.bound { 1 } else { self.nb_channels };
            for ch in 0..channels {
                bw.put_bits(bit_alloc_bits, bit_alloc[ch][i] as u32);
            }
            j += 1 << bit_alloc_bits;
        }

        // scale codes
        for i in 0..self.sblimit {
            for ch in 0..self.nb_channels {
                if bit_alloc[ch][i] != 0 {
                    bw.put_bits(2, self.scale_code[ch][i] as u32);
                }
            }
        }

        // scale factors
        for i in 0..self.sblimit {
            for ch in 0..self.nb_channels {
                if bit_alloc[ch][i] != 0 {
                    let sf = &self.scale_factors[ch][i];
                    match self.scale_code[ch][i] {
                        0 => bw.put_bits(
                            18,
                            (sf[0] as u32) << 12 | (sf[1] as u32) << 6 | sf[2] as u32,
                        ),
                        3 | 1 => bw.put_bits(12, (sf[0] as u32) << 6 | sf[2] as u32),
                        2 => bw.put_bits(6, sf[0] as u32),
                        _ => unreachable!(),
                    }
                }
            }
        }

        self.encode_subbands(&mut bw, bit_alloc);

        debug_assert_eq!(bw.bit_count() as i32 + padding, frame_size as i32 * 8);

        // flush, zero-filling the padding
        bw.finish(frame_size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One frame of an interleaved signal.
    fn frame(channels: usize, mut f: impl FnMut(usize, usize) -> i16) -> Vec<i16> {
        let mut out = Vec::with_capacity(MPA_FRAME_SIZE * channels);
        for i in 0..MPA_FRAME_SIZE {
            for c in 0..channels {
                out.push(f(i, c));
            }
        }
        out
    }

    fn options(psy: bool, joint_stereo: bool) -> MpaOptions {
        MpaOptions { psy, joint_stereo }
    }

    #[test]
    fn default_options_equal_new() {
        let samples = frame(2, |i, c| {
            (((i * (c + 1)) as f32 * 0.031).sin() * 9000.0) as i16
        });
        let mut a = MpaEncoder::new(44_100, 128_000, 2).unwrap();
        let mut b = MpaEncoder::with_options(44_100, 128_000, 2, MpaOptions::default()).unwrap();
        for _ in 0..3 {
            assert_eq!(a.encode_frame(&samples), b.encode_frame(&samples));
        }
    }

    #[test]
    fn joint_stereo_folds_identical_channels() {
        let samples = frame(2, |i, _| ((i as f32 * 0.05).sin() * 8000.0) as i16);
        let mut enc = MpaEncoder::with_options(44_100, 128_000, 2, options(false, true)).unwrap();
        let out = enc.encode_frame(&samples);
        assert_eq!(
            u32::from((out[3] >> 6) & 3),
            MPA_JSTEREO,
            "joint stereo mode"
        );
        assert_eq!((out[3] >> 4) & 3, 0, "bound 4 for identical channels");
    }

    #[test]
    fn joint_stereo_uses_highest_bound_for_unrelated_channels() {
        // Two independent broadband channels: sharing the mantissas would
        // lose the whole difference signal, so the fallback bound 16 is
        // signalled instead of an aggressive one.
        let mut state = [1u32, 99u32];
        let samples = frame(2, |_, c| {
            let s = &mut state[c];
            *s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (*s >> 16) as i16
        });
        let mut enc = MpaEncoder::with_options(44_100, 128_000, 2, options(false, true)).unwrap();
        let out = enc.encode_frame(&samples);
        assert_eq!(u32::from((out[3] >> 6) & 3), MPA_JSTEREO, "joint mode");
        assert_eq!((out[3] >> 4) & 3, 3, "bound 16 fallback");
    }

    #[test]
    fn psy_model_changes_the_bitstream() {
        // The model must move bits relative to the fixed table on broadband
        // input; on silence both still produce a valid frame.
        let mut state = 7u32;
        let samples = frame(1, |_, _| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 18) as i16
        });
        let mut base = MpaEncoder::new(44_100, 128_000, 1).unwrap();
        let mut psy = MpaEncoder::with_options(44_100, 128_000, 1, options(true, false)).unwrap();
        let a = base.encode_frame(&samples);
        let b = psy.encode_frame(&samples);
        assert_ne!(a, b);
        assert_eq!(a.len(), b.len());
    }
}
