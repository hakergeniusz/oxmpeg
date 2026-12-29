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
use crate::tables::{
    ALLOC_TABLES, BITRATE_TAB_L2, FIXED_SMR, FREQ_TAB, NB_SCALE_FACTORS, QUANT_BITS, QUANT_SNR,
    QUANT_STEPS, SBLIMIT_TABLE,
};

/// Samples per coded frame (`MPA_FRAME_SIZE`).
pub const MPA_FRAME_SIZE: usize = 1152;

/// Maximum channels of the reference encoder (`MPA_MAX_CHANNELS`).
pub const MPA_MAX_CHANNELS: usize = 2;

/// `MPA_STEREO` / `MPA_MONO` channel mode codes.
const MPA_STEREO: u32 = 0;
const MPA_MONO: u32 = 3;
const MPA_JSTEREO: u32 = 1;

/// Subband allocation states of `compute_bit_allocation`.
const SB_NOTALLOCATED: u8 = 0;
const SB_ALLOCATED: u8 = 1;
const SB_NOMORE: u8 = 2;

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
    /// Mode extension bits for joint stereo intensity bands:
    /// bit 0 = intensity stereo for upper bands, bit 1 = for lower bands; 0 = no joint stereo.
    mode_extension: u8,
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
            mode_extension: 0,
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

        for ch in 0..self.nb_channels {
            self.compute_scale_factors(ch);
        }

        let mut smr = [[0i16; SBLIMIT]; MPA_MAX_CHANNELS];
        for ch in 0..self.nb_channels {
            self.psycho_acoustic_model(&mut smr[ch]);
        }

        let mut bit_alloc = [[0u8; SBLIMIT]; MPA_MAX_CHANNELS];
        let (frame_size, padding) = self.compute_bit_allocation(&smr, &mut bit_alloc);

        self.encode_frame_bits(frame_size, padding, &bit_alloc)
    }

    /// `compute_scale_factors`: derive the scalefactors and their transmission
    /// code for one channel.
    fn compute_scale_factors(&mut self, ch: usize) {
        for j in 0..self.sblimit {
            let sf = &mut self.scale_factors[ch][j];
            for i in 0..3 {
                // find the max absolute value
                let mut vmax = self.sb_samples[ch][i][0][j].abs();
                for k in 1..12 {
                    let v = self.sb_samples[ch][i][k][j].abs();
                    if v > vmax {
                        vmax = v;
                    }
                }
                // compute the scalefactor index using log 2 computations
                let index = if vmax > 1 {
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
                    index
                } else {
                    62 // value 63 is not allowed
                };
                sf[i] = index as u8;
            }

            // compute the transmission factor: are the scalefactors close
            // enough to each other?
            let d1 = self.scale_diff_table[(sf[0] as i32 - sf[1] as i32 + 64) as usize];
            let d2 = self.scale_diff_table[(sf[1] as i32 - sf[2] as i32 + 64) as usize];

            // handle the 25 cases (the C switch on d1 * 5 + d2)
            let code = match d1 * 5 + d2 {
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
            };
            self.scale_code[ch][j] = code;
        }
    }

    /// `psycho_acoustic_model`: the fixed SMR table, in tenths of a dB.
    fn psycho_acoustic_model(&self, smr: &mut [i16; SBLIMIT]) {
        for i in 0..self.sblimit {
            smr[i] = (FIXED_SMR[i] * 10.0) as i16;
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
        for _ in 0..self.sblimit {
            let incr = self.alloc_table[alloc_pos] as i32;
            current_frame_size += incr * self.nb_channels as i32;
            alloc_pos += 1 << incr;
        }

        loop {
            // look for the subband with the largest signal to mask ratio
            let mut max_sb: i32 = -1;
            let mut max_ch = 0usize;
            let mut max_smr = i16::MIN;
            for ch in 0..self.nb_channels {
                for i in 0..self.sblimit {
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

            let incr = if subband_status[max_ch][max_sb] == SB_NOTALLOCATED {
                // nothing was coded for this band: add the necessary bits
                let mut incr: i32 =
                    2 + NB_SCALE_FACTORS[self.scale_code[max_ch][max_sb] as usize] as i32 * 6;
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
                        let b = bit_alloc[ch][i] as usize;
                        if b != 0 {
                            // encode 3 subband samples of the same subband at a time
                            let qindex = self.alloc_table[j + b] as usize;
                            let steps = QUANT_STEPS[qindex];
                            let mut q = [0i32; 3];

                            for m in 0..3 {
                                let sample = self.sb_samples[ch][k][l + m][i];
                                // divide by scalefactor
                                let e = self.scale_factors[ch][i][k] as usize;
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
        bw.put_bits(
            2,
            if self.nb_channels == 2 {
                if self.mode_extension != 0 {
                    MPA_JSTEREO
                } else {
                    MPA_STEREO
                }
            } else {
                MPA_MONO
            },
        );
        bw.put_bits(2, self.mode_extension as u32);
        bw.put_bits(1, 0); // no copyright
        bw.put_bits(1, 1); // original
        bw.put_bits(2, 0); // no emphasis

        // bit allocation
        let mut j = 0usize;
        for i in 0..self.sblimit {
            let bit_alloc_bits = self.alloc_table[j] as u32;
            for ch in 0..self.nb_channels {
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
