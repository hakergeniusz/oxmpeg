//! MPEG audio layer III frame encoder.
//!
//! Follows the Layer II encoder's structure ([`oxmpeg_encoder_mp2`]): the
//! shared polyphase analysis filterbank produces 36 slots of 32 subband
//! samples per frame, the Layer III-specific hybrid stage adds an 18-point
//! MDCT per granule, and the quantization/Huffman stage writes the layer III
//! bitstream (header, side info, main data).
//!
//! Current scope: MPEG-1 only (44.1/48/32 kHz), mono or stereo, long blocks,
//! CBR, M/S and intensity joint stereo.  Each granule/channel gets per-scalefactor-band
//! scalefactors from a minimal psychoacoustic model (band energy relative to
//! the loudest band) and a global gain chosen to spend the frame budget.  The
//! bit reservoir is not used (`main_data_begin` is 0 and every frame is
//! self-contained).  See the crate README for the gaps.

use oxmpeg_core::error::{Error, Result};
use oxmpeg_encoder_mp2::filterbank::{AnalysisFilter, SBLIMIT};

use crate::bitwriter::BitWriter;
use crate::huffman::HuffTables;
use crate::mdct::{MDCT_SIZE, Mdct};
use crate::tables::{
    BAND_SIZE_LONG, BITRATE_TAB_L3, FREQ_TAB, MPA_HUFF_DATA, SCF_COMPRESS_SLEN, SFB_LONG,
};

/// Samples per coded frame (`MPA_FRAME_SIZE`).
pub const MPA_FRAME_SIZE: usize = 1152;

/// Samples per granule.
const GRANULE_SIZE: usize = 576;

/// Maximum channels of the reference encoder (`MPA_MAX_CHANNELS`).
const MPA_MAX_CHANNELS: usize = 2;

/// Bits reserved as ancillary padding at the end of the main data.
const MAIN_DATA_SAFETY_BITS: usize = 64;

/// `mode_extension` bit 1: M/S stereo (`MODE_EXT_MS_STEREO`).  MPEG-1
/// joint stereo has no per-band `ms_used` field (that is MPEG-2 LSF), so the
/// flag applies to the whole frame.
const MODE_EXT_MS: u32 = 2;

/// `mode_extension` bit 0: intensity stereo (`MODE_EXT_I_STEREO`).
const MODE_EXT_IS: u32 = 1;

/// Intensity stereo covers the spectrum above this frequency: the ear is
/// insensitive to the detail it drops there and the saved right-channel bits
/// go to the lower bands.
const IS_FLOOR_HZ: f64 = 8_000.0;

/// Largest least-squares intensity error, relative to the region's energy,
/// at which intensity stereo is still used.
const IS_MAX_ERR: f64 = 0.2;

/// Intensity-stereo panning table of the reference decoder (`is_table` in
/// `mpegaudiodec_float.c`): the left and right gains applied to the left
/// channel's line for right-channel scalefactor `sf`.  Row 0 scales the left
/// output, row 1 the right; `sf == 7` terminates the intensity region.
const IS_TABLE: [[f64; 7]; 2] = [
    [
        0.0, 0.21132487, 0.36602539, 0.5, 0.63397462, 0.78867513, 1.0,
    ],
    [
        1.0, 0.78867513, 0.63397462, 0.5, 0.36602539, 0.21132487, 0.0,
    ],
];

/// Largest quantized magnitude written into a big-value table: table 16
/// (linbits 13) tops out at 15 + 8191.
const MAX_QUANT: f64 = 8190.0;

/// Normalization from the analysis MDCT output to the decoder's
/// dequantization domain.
///
/// The analysis MDCT/decoder IMDCT pair reconstructs `N/2` (=9) copies of the
/// subband samples; `2^20` is the analysis filterbank's fixed-point scale at
/// full scale.  `9 * 2^20` makes a full-scale sine round-trip at unity
/// amplitude through the reference decoder (measured: amplitude 1.0002 at
/// this value) and keeps `global_gain` in the range real MP3 encoders use
/// (roughly 130-180).
const MDCT_GAIN: f64 = 9437184.0; // 9 * 2^20

/// Per-unit scalefactor decisions, fixed for all global-gain candidates.
#[derive(Clone, Copy)]
struct SfPlan {
    sf: [u8; SFB_LONG],
    slen1: u8,
    slen2: u8,
    compress: u8,
}

impl SfPlan {
    /// Choose the cheapest `scalefac_compress` covering the plan's
    /// scalefactors (ISO 11172-3 Table B.5).
    fn select_compress(&mut self) {
        let need1 = bits_needed(self.sf[..11].iter().copied().max().unwrap_or(0));
        let need2 = bits_needed(self.sf[11..].iter().copied().max().unwrap_or(0));
        let mut best = u32::MAX;
        for (c, &(s1, s2)) in SCF_COMPRESS_SLEN.iter().enumerate() {
            if s1 >= need1 && s2 >= need2 {
                let cost = 11 * s1 as u32 + 10 * s2 as u32;
                if cost < best {
                    best = cost;
                    self.compress = c as u8;
                    self.slen1 = s1;
                    self.slen2 = s2;
                }
            }
        }
    }
}

/// One granule/channel's planned bitstream payload.
#[derive(Clone)]
struct UnitPlan {
    bits: BitWriter,
    part2_3_length: u16,
    big_values: u16,
    global_gain: u8,
    scalefac_compress: u8,
    table_select: u8,
    count1table: u8,
}

impl UnitPlan {
    fn empty() -> Self {
        Self {
            bits: BitWriter::new(),
            part2_3_length: 0,
            big_values: 0,
            global_gain: 210,
            scalefac_compress: 0,
            table_select: 0,
            count1table: 0,
        }
    }
}

/// Intensity-stereo plan for one frame.
struct IsPlan {
    /// First band of the intensity region: bands `start..` are not coded in
    /// the right channel.
    start: usize,
    /// Right-channel scalefactor overrides, `[granule][band]`.  Band 20 also
    /// governs band 21, which shares its scalefactor.
    sf: [[u8; SFB_LONG]; 2],
}

/// One encoder's state.
pub struct Mpa3Encoder {
    channels: usize,
    sample_rate: u32,
    freq_index: usize,
    bitrate_index: usize,
    /// Frame size in bytes, without the padding slot.
    frame_size: u32,
    /// Fractional frame-size accumulator, in 1/65536 byte.
    frame_frac: u32,
    frame_frac_incr: u32,
    filter: AnalysisFilter,
    /// Previous granule's 18 subband samples per channel and band, for the
    /// MDCT overlap.
    prev_sb: [[[f64; MDCT_SIZE]; SBLIMIT]; MPA_MAX_CHANNELS],
    mdct: Mdct,
    huff: HuffTables,
    /// Normalization from the analysis MDCT output to the decoder's
    /// dequantization domain (see [`MDCT_GAIN`]).
    mdct_gain: f64,
    /// Scalefactor band of each of the 576 spectral lines (band 21 folds
    /// into 20, which shares its scalefactor).
    sfb_of_line: [u8; GRANULE_SIZE],
}

impl Mpa3Encoder {
    /// Validate the parameters and build the encoder.
    ///
    /// `bit_rate` 0 selects 128 kbit/s.  Only MPEG-1 sample rates are
    /// accepted.
    pub fn new(sample_rate: u32, bit_rate: i64, channels: usize) -> Result<Self> {
        if channels != 1 && channels != 2 {
            return Err(Error::InvalidArgument);
        }
        let freq_index = FREQ_TAB
            .iter()
            .position(|&r| r == sample_rate)
            .ok_or(Error::InvalidArgument)?;

        let bitrate = (bit_rate / 1000) as u16;
        let bitrate_index = if bit_rate == 0 {
            9 // 128 kbit/s
        } else {
            BITRATE_TAB_L3
                .iter()
                .position(|&b| b == bitrate)
                .filter(|&i| i > 0)
                .ok_or(Error::InvalidArgument)?
        };

        // Frame size: 144 * bitrate / sample_rate, computed like the Layer II
        // reference (single-precision numerator, double division).
        let kbps = BITRATE_TAB_L3[bitrate_index] as i32;
        let a = ((kbps * 1000 * MPA_FRAME_SIZE as i32) as f32) as f64 / (sample_rate as f64 * 8.0);
        let frame_size = a as u32;
        let frame_frac_incr = ((a - a.floor()) * 65536.0) as u32;

        // Scalefactor band of every spectral line.
        let widths = BAND_SIZE_LONG[freq_index];
        let mut sfb_of_line = [0u8; GRANULE_SIZE];
        let mut line = 0usize;
        for (band, &w) in widths.iter().enumerate() {
            // The last band has no transmitted scalefactor: the reference
            // decoder always uses 0 for it.
            let b = band.min(SFB_LONG) as u8;
            for _ in 0..w {
                sfb_of_line[line] = b;
                line += 1;
            }
        }
        debug_assert_eq!(line, GRANULE_SIZE);

        Ok(Self {
            channels,
            sample_rate,
            freq_index,
            bitrate_index,
            frame_size,
            frame_frac: 0,
            frame_frac_incr,
            filter: AnalysisFilter::new(),
            prev_sb: [[[0.0; MDCT_SIZE]; SBLIMIT]; MPA_MAX_CHANNELS],
            mdct: Mdct::new(),
            huff: HuffTables::new(),
            mdct_gain: MDCT_GAIN,
            sfb_of_line,
        })
    }

    /// Number of channels this encoder was opened with.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Sample rate this encoder was opened with.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Override the analysis-to-decoder normalization (quality tuning).
    pub fn set_mdct_gain(&mut self, gain: f64) {
        self.mdct_gain = gain;
    }

    /// Encode one frame of 1152 interleaved samples into a complete MPEG-1
    /// Layer III frame.
    pub fn encode_frame(&mut self, samples: &[i16]) -> Vec<u8> {
        debug_assert_eq!(samples.len(), MPA_FRAME_SIZE * self.channels);

        // Pad bit, like the Layer II encoder's frame fraction accumulator.
        self.frame_frac += self.frame_frac_incr;
        let padding = self.frame_frac >= 65536;
        if padding {
            self.frame_frac -= 65536;
        }
        let frame_bytes = self.frame_size as usize + padding as usize;
        let side_info_size = if self.channels == 2 { 32 } else { 17 };
        let main_data_size = frame_bytes - 4 - side_info_size;
        // Keep a few bytes of ancillary space after the last unit: decoders
        // may read a final Huffman code or sign bit past the declared
        // part2_3_length before giving up (the reference tolerates it, strict
        // decoders report an overrun if the frame ends exactly there).
        let capacity = (main_data_size * 8).saturating_sub(MAIN_DATA_SAFETY_BITS);

        // 1. Polyphase analysis: 36 slots of 32 subband samples per channel.
        let mut sb = [[[0i32; SBLIMIT]; 12]; 3];
        let mut slots = [[[0i32; SBLIMIT]; 36]; MPA_MAX_CHANNELS];
        for ch in 0..self.channels {
            self.filter
                .filter(ch, &samples[ch..], self.channels, &mut sb);
            for block in 0..3 {
                for slot in 0..12 {
                    slots[ch][block * 12 + slot] = sb[block][slot];
                }
            }
        }

        // 2. Hybrid filterbank: 18-point MDCT per granule and band.
        let mut lines = [[[0f64; GRANULE_SIZE]; MPA_MAX_CHANNELS]; 2];
        for gr in 0..2 {
            for ch in 0..self.channels {
                for band in 0..SBLIMIT {
                    let mut cur = [0f64; MDCT_SIZE];
                    // The decoder's hybrid synthesis inverts every other time
                    // sample in every other sub-band (frequency inversion,
                    // mpegaudiodec_template.c selects the sign-flipped MDCT
                    // window for odd sub-bands); pre-invert so the inversion
                    // cancels.
                    let inv = band & 1;
                    for (k, c) in cur.iter_mut().enumerate() {
                        *c = slots[ch][gr * 18 + k][band] as f64;
                        if inv == 1 && k & 1 == 1 {
                            *c = -*c;
                        }
                    }
                    let base = band * 18;
                    let mut tmp = [0f64; MDCT_SIZE];
                    self.mdct.process(&self.prev_sb[ch][band], &cur, &mut tmp);
                    lines[gr][ch][base..base + 18].copy_from_slice(&tmp);
                    self.prev_sb[ch][band] = cur;
                }
            }
        }

        // The reference decoder applies the long-block antialiasing
        // butterfly to the dequantized lines before the IMDCT, so undo it
        // here: the lines we quantize must be its input.
        for gr in 0..2 {
            for ch in 0..self.channels {
                antialias_inverse(&mut lines[gr][ch]);
            }
        }

        // The reference decoder's stereo processing (`compute_stereo`)
        // runs after huffman decoding and before antialiasing, so the
        // encoder applies its inverse here, on the antialiased lines.
        //
        // At most one of the two joint-stereo tools is used per frame: with
        // M/S the decoded channels hold mid/side, and intensity stereo -
        // which rebuilds both channels from channel 0 - would then be
        // applied to mid instead of left.  Measured at 128 kbit/s stereo,
        // intensity above 8 kHz beats M/S whenever it applies, so it is
        // tried first and M/S covers the frames it declines.
        let mut mode_ext = 0u32;
        let is = if self.channels == 2 {
            self.is_plan(&lines)
        } else {
            None
        };
        if let Some(p) = &is {
            mode_ext |= MODE_EXT_IS;
            // The right channel's spectral data is not coded in the
            // intensity region: the decoder regenerates it from the left
            // channel and the right channel's scalefactors.
            let first = self.band_offset(p.start);
            for gr in 0..2 {
                lines[gr][1][first..].fill(0.0);
            }
        } else if self.channels == 2 && self.ms_decision(&lines, GRANULE_SIZE) {
            mode_ext |= MODE_EXT_MS;
            // Both reference decoders reconstruct l = (m + s) / sqrt(2)
            // and r = (m - s) / sqrt(2) (FFmpeg halves the dequantized
            // values through a -2 global-gain correction, symphonia applies
            // the factor in its butterfly), so the transform carries the
            // 1/sqrt(2) itself.
            let scale = std::f64::consts::FRAC_1_SQRT_2;
            for gr in 0..2 {
                for i in 0..GRANULE_SIZE {
                    let l = lines[gr][0][i];
                    let r = lines[gr][1][i];
                    lines[gr][0][i] = (l + r) * scale;
                    lines[gr][1][i] = (l - r) * scale;
                }
            }
        }

        // 3. Plan each granule/channel against its share of the frame budget.
        let units = 2 * self.channels;
        let mut plans = [
            [UnitPlan::empty(), UnitPlan::empty()],
            [UnitPlan::empty(), UnitPlan::empty()],
        ];
        let mut used = 0usize;
        let mut main = BitWriter::new();
        let no_override = [0u8; SFB_LONG];
        for gr in 0..2 {
            for ch in 0..self.channels {
                let done = gr * self.channels + ch;
                let budget = capacity.saturating_sub(used) / (units - done);
                let sf_override = match (&is, ch) {
                    (Some(p), 1) => &p.sf[gr],
                    _ => &no_override,
                };
                let plan = self.plan_unit(&lines[gr][ch], budget, sf_override);
                used += plan.bits.bit_count();
                main.append(&plan.bits);
                plans[gr][ch] = plan;
            }
        }

        // 4. Header, side info, main data.
        let mut bw = BitWriter::new();
        self.write_header(&mut bw, padding, mode_ext);
        self.write_side_info(&mut bw, &plans);
        bw.append(&main);
        bw.finish(frame_bytes)
    }

    /// The four-byte MPEG-1 Layer III header.
    fn write_header(&self, bw: &mut BitWriter, padding: bool, mode_ext: u32) {
        bw.put_bits(11, 0x7ff);
        bw.put_bits(2, 3); // MPEG-1
        bw.put_bits(2, 1); // layer III
        bw.put_bits(1, 1); // no CRC
        bw.put_bits(4, self.bitrate_index as u32);
        bw.put_bits(2, self.freq_index as u32);
        bw.put_bits(1, padding as u32);
        bw.put_bits(1, 0); // private bit
        // Stereo always uses joint stereo mode and expresses M/S or intensity
        // through `mode_extension` (an extension of 0 is plain stereo).  The
        // mode field is part of a stream's identity for demuxers, so keeping
        // it constant avoids a mid-stream "format" change when the per-frame
        // stereo decision flips.  Mono is mode 3.
        let mode = if self.channels == 1 { 3 } else { 1 };
        bw.put_bits(2, mode);
        bw.put_bits(2, mode_ext);
        bw.put_bits(1, 0); // copyright
        bw.put_bits(1, 1); // original
        bw.put_bits(2, 0); // emphasis
    }

    /// M/S decision, aggregated over the scalefactor bands of both granules.
    ///
    /// MPEG-1 signals a single M/S flag per frame, so the per-band preference
    /// cannot be transmitted; instead the estimated cost of the two
    /// representations is summed and M/S is enabled when it is lower.  A
    /// band's cost is the sum over its lines of `log2(1 + |x|)`, a proxy for
    /// the Huffman bits the quantizer will spend.  `limit` excludes the lines
    /// covered by the intensity-stereo region.
    fn ms_decision(
        &self,
        lines: &[[[f64; GRANULE_SIZE]; MPA_MAX_CHANNELS]; 2],
        limit: usize,
    ) -> bool {
        let widths = BAND_SIZE_LONG[self.freq_index];
        let mut cost_lr = 0f64;
        let mut cost_ms = 0f64;
        for gr_lines in lines {
            let mut line = 0usize;
            for &w in widths.iter() {
                let end = (line + w as usize).min(limit);
                for i in line..end {
                    let l = gr_lines[0][i];
                    let r = gr_lines[1][i];
                    cost_lr += (1.0 + l.abs()).log2() + (1.0 + r.abs()).log2();
                    cost_ms += (1.0 + (l + r).abs()).log2() + (1.0 + (l - r).abs()).log2();
                }
                line += w as usize;
                if line >= limit {
                    break;
                }
            }
        }
        cost_ms < cost_lr
    }

    /// Offset of the first line of a scalefactor band.
    fn band_offset(&self, band: usize) -> usize {
        BAND_SIZE_LONG[self.freq_index][..band]
            .iter()
            .map(|&w| w as usize)
            .sum()
    }

    /// Intensity-stereo plan, when the top of the spectrum can be rebuilt
    /// from the left channel alone.
    ///
    /// The reference decoder walks the bands from the top down and applies
    /// intensity to every right-channel band that is zero, scaling the left
    /// channel by the panning factor of the band's scalefactor (see
    /// [`IS_TABLE`]).  The encoder therefore zeroes the right channel from
    /// `start` up, stores the panning scalefactors there, and has to make the
    /// walk stop at the boundary: bands between a granule's highest non-zero
    /// right-channel band and `start` get `is_pos` 6, which keeps the left
    /// channel and zeroes the right one (already zero there).
    ///
    /// The region starts at [`IS_FLOOR_HZ`]: up there the ear is insensitive
    /// to the phase and level detail intensity stereo drops, and the saved
    /// right-channel bits go to the lower bands.  It is only used when the
    /// least-squares intensity error of the region over both granules stays
    /// below [`IS_MAX_ERR`] times its energy.
    fn is_plan(&self, lines: &[[[f64; GRANULE_SIZE]; MPA_MAX_CHANNELS]; 2]) -> Option<IsPlan> {
        let widths = BAND_SIZE_LONG[self.freq_index];
        let mut offsets = [0usize; SFB_LONG + 2];
        for b in 0..=SFB_LONG {
            offsets[b + 1] = offsets[b] + widths[b] as usize;
        }
        // First band whose start is at or above `hz`.
        let band_at = |hz: f64| {
            let line = (hz * GRANULE_SIZE as f64 / self.sample_rate as f64) as usize;
            offsets
                .iter()
                .enumerate()
                .take(SFB_LONG + 1)
                .find(|&(_, &off)| off >= line)
                .map_or(SFB_LONG, |(b, _)| b)
        };
        let floor = band_at(IS_FLOOR_HZ);
        if floor == 0 || floor > SFB_LONG - 1 {
            return None;
        }
        // One past the highest non-zero right-channel band, per granule.
        let top = |gr: usize| {
            (0..=SFB_LONG)
                .rev()
                .find(|&b| {
                    lines[gr][1][offsets[b]..offsets[b + 1]]
                        .iter()
                        .any(|&x| x != 0.0)
                })
                .map_or(0, |b| b + 1)
        };
        let tops = [top(0), top(1)];
        if tops == [0, 0] {
            // Nothing is coded in the right channel; intensity saves nothing.
            return None;
        }
        // Least-squares intensity error and energy of the region over both
        // granules.  Band 20 carries the scalefactor of band 21 as well, so
        // it is fitted over both.
        let mut err = 0f64;
        let mut energy = 0f64;
        for b in floor..SFB_LONG {
            let end = if b == SFB_LONG - 1 {
                GRANULE_SIZE
            } else {
                offsets[b + 1]
            };
            for gr in 0..2 {
                let l = &lines[gr][0][offsets[b]..end];
                let r = &lines[gr][1][offsets[b]..end];
                let (_, e) = is_fit(l, r);
                err += e;
                energy += l.iter().chain(r.iter()).map(|x| x * x).sum::<f64>();
            }
        }
        if energy > 0.0 && err > IS_MAX_ERR * energy {
            return None;
        }
        let mut sf = [[0u8; SFB_LONG]; 2];
        for (gr, sf_gr) in sf.iter_mut().enumerate() {
            for (b, sf_b) in sf_gr.iter_mut().enumerate() {
                if b >= floor {
                    let end = if b == SFB_LONG - 1 {
                        GRANULE_SIZE
                    } else {
                        offsets[b + 1]
                    };
                    *sf_b = best_is_sf(
                        &lines[gr][0][offsets[b]..end],
                        &lines[gr][1][offsets[b]..end],
                    );
                } else if b >= tops[gr] {
                    *sf_b = 6;
                }
            }
        }
        Some(IsPlan { start: floor, sf })
    }

    /// MPEG-1 side info: 32 bytes stereo, 17 mono.
    fn write_side_info(&self, bw: &mut BitWriter, plans: &[[UnitPlan; 2]; 2]) {
        bw.put_bits(9, 0); // main_data_begin: no bit reservoir
        bw.put_bits(if self.channels == 2 { 3 } else { 5 }, 0); // private bits
        for _ in 0..self.channels {
            bw.put_bits(4, 0); // scfsi: all scalefactors transmitted
        }
        for gr in 0..2 {
            for ch in 0..self.channels {
                let p = &plans[gr][ch];
                bw.put_bits(12, p.part2_3_length as u32);
                bw.put_bits(9, p.big_values as u32);
                bw.put_bits(8, p.global_gain as u32);
                bw.put_bits(4, p.scalefac_compress as u32);
                bw.put_bits(1, 0); // window_switching_flag: long blocks
                for _ in 0..3 {
                    bw.put_bits(5, p.table_select as u32);
                }
                bw.put_bits(4, 15); // region0_count
                bw.put_bits(3, 7); // region1_count
                bw.put_bits(1, 0); // preflag
                bw.put_bits(1, 0); // scalefac_scale
                bw.put_bits(1, p.count1table as u32);
            }
        }
    }

    /// Plan one granule/channel within `budget` bits.
    ///
    /// The scalefactors first protect the quieter bands (each band is given
    /// up to 14 global-gain units of extra precision relative to the loudest
    /// band).  The global gain is then binary-searched for the smallest value
    /// whose Huffman payload still fits the budget, i.e. the best quality the
    /// budget allows.
    ///
    /// `sf_override` forces minimum scalefactor values per band; the
    /// intensity-stereo right channel uses it to signal the panning of the
    /// bands whose spectral data is not coded.
    fn plan_unit(
        &self,
        lines: &[f64; GRANULE_SIZE],
        budget: usize,
        sf_override: &[u8; SFB_LONG],
    ) -> UnitPlan {
        let budget = budget.min(4095);
        let mut pow43 = [0f64; GRANULE_SIZE];
        for (p, &x) in pow43.iter_mut().zip(lines.iter()) {
            *p = (x.abs() / self.mdct_gain).powf(0.75);
        }
        let max_abs = lines.iter().fold(0.0f64, |m, x| m.max(x.abs())) / self.mdct_gain;
        if max_abs <= f64::MIN_POSITIVE {
            let mut sfp = SfPlan {
                sf: *sf_override,
                slen1: 0,
                slen2: 0,
                compress: 0,
            };
            sfp.select_compress();
            return self.encode_unit(&pow43, lines, 210, &sfp);
        }

        // Band gains: the global gain at which a band's maximum hits the
        // largest representable value.
        let mut band_max = [0f64; SFB_LONG + 1];
        for (i, &p) in pow43.iter().enumerate() {
            let b = self.sfb_of_line[i] as usize;
            if p > band_max[b] {
                band_max[b] = p;
            }
        }
        let mut band_gain = [f64::NEG_INFINITY; SFB_LONG + 1];
        let mut g_ref = f64::NEG_INFINITY;
        for b in 0..=SFB_LONG {
            if band_max[b] > 0.0 {
                band_gain[b] = 210.0 + (16.0 / 3.0) * (band_max[b] / MAX_QUANT).log2();
                g_ref = g_ref.max(band_gain[b]);
            }
        }

        // Fixed scalefactors: quieter bands get more precision, up to the
        // 14-unit (about 21 dB) range of 3-bit scalefactors.
        let mut sfp = SfPlan {
            sf: [0; SFB_LONG],
            slen1: 0,
            slen2: 0,
            compress: 0,
        };
        for b in 0..SFB_LONG {
            if band_gain[b].is_finite() {
                sfp.sf[b] = ((g_ref - band_gain[b]) / 2.0).ceil().clamp(0.0, 7.0) as u8;
            }
            sfp.sf[b] = sfp.sf[b].max(sf_override[b]);
        }
        sfp.select_compress();

        // Search upward for the smallest global gain that fits the budget,
        // starting from the finest useful one: below it every band already
        // saturates the largest table and only costs bits.
        let base = (g_ref).ceil().clamp(0.0, 255.0) as i32;
        let base_plan = self.encode_unit(&pow43, lines, base as u8, &sfp);
        if base_plan.bits.bit_count() <= budget {
            return base_plan;
        }
        let hi_plan = self.encode_unit(&pow43, lines, 255, &sfp);
        if hi_plan.bits.bit_count() > budget {
            return UnitPlan::empty();
        }
        let mut lo = base + 1;
        let mut hi = 255i32;
        let mut best = hi_plan;
        while lo < hi {
            let mid = (lo + hi) / 2;
            let plan = self.encode_unit(&pow43, lines, mid as u8, &sfp);
            if plan.bits.bit_count() <= budget {
                hi = mid;
                best = plan;
            } else {
                lo = mid + 1;
            }
        }
        best
    }

    /// Quantize and Huffman-code one unit at a fixed global gain.
    fn encode_unit(
        &self,
        pow43: &[f64; GRANULE_SIZE],
        lines: &[f64; GRANULE_SIZE],
        gg: u8,
        sfp: &SfPlan,
    ) -> UnitPlan {
        // Per-band multiplier: global gain combined with the band's
        // scalefactor (`scalefac_scale` 0 attenuates 2 gain units per step).
        let base = 2f64.powf(0.75 * (210.0 - gg as f64) / 4.0);
        let mut band_scale = [0f64; SFB_LONG + 1];
        for b in 0..SFB_LONG {
            band_scale[b] = base * 2f64.powf(0.75 * 2.0 * sfp.sf[b] as f64 / 4.0);
        }
        // The last band carries no scalefactor.
        band_scale[SFB_LONG] = base;
        let mut q = [0i32; GRANULE_SIZE];
        for (i, (qi, &p)) in q.iter_mut().zip(pow43.iter()).enumerate() {
            let s = band_scale[self.sfb_of_line[i] as usize];
            let m = (p * s).round().min(MAX_QUANT) as i32;
            // Carry the spectral line's sign into the quantized value.
            *qi = if lines[i] < 0.0 { -m } else { m };
        }

        // Big values: every pair up to the last coefficient above 1.  Kept
        // even so the count1 quads start on a 4-line boundary: the reference
        // decoder stops reading quads past line 572.
        let big_values = match q.iter().rposition(|v| v.unsigned_abs() > 1) {
            Some(i) => (i / 2 + 2) & !1,
            None => 0,
        };

        // Pick the cheapest table that covers the largest magnitude.
        let mut table = 0usize;
        let mut best_cost = u32::MAX;
        for t in 0..32usize {
            if big_values > 0 && MPA_HUFF_DATA[t].0 == 0 {
                continue;
            }
            let max = HuffTables::max_value(t);
            if q[..2 * big_values].iter().any(|v| v.unsigned_abs() > max) {
                continue;
            }
            let mut cost = 0u32;
            let mut ok = true;
            for p in 0..big_values {
                let c =
                    self.huff
                        .pair_cost(t, q[2 * p].unsigned_abs(), q[2 * p + 1].unsigned_abs());
                if c == u32::MAX {
                    ok = false;
                    break;
                }
                cost += c;
            }
            if !ok {
                continue;
            }
            if cost < best_cost {
                best_cost = cost;
                table = t;
            }
        }

        // Count1 region: quads from the end of big values to the last
        // non-zero coefficient.
        let start = 2 * big_values;
        let end = match (start..GRANULE_SIZE).rfind(|&i| q[i] != 0) {
            Some(i) => (i / 4 + 1) * 4,
            None => start,
        };
        let mut count1table = 0usize;
        let mut best_quad = u32::MAX;
        for t in 0..2usize {
            let mut cost = 0u32;
            for i in (start..end).step_by(4) {
                cost += self.huff.quad_cost(t, [q[i], q[i + 1], q[i + 2], q[i + 3]]);
            }
            if cost < best_quad {
                best_quad = cost;
                count1table = t;
            }
        }

        let mut bw = BitWriter::new();
        for (b, &s) in sfp.sf.iter().enumerate() {
            let slen = if b < 11 { sfp.slen1 } else { sfp.slen2 } as u32;
            if slen > 0 {
                bw.put_bits(slen, s as u32);
            }
        }
        for p in 0..big_values {
            let (x, y) = (q[2 * p], q[2 * p + 1]);
            self.huff.put_pair(
                &mut bw,
                table,
                x.unsigned_abs(),
                y.unsigned_abs(),
                x < 0,
                y < 0,
            );
        }
        for i in (start..end).step_by(4) {
            self.huff
                .put_quad(&mut bw, count1table, [q[i], q[i + 1], q[i + 2], q[i + 3]]);
        }

        UnitPlan {
            part2_3_length: bw.bit_count() as u16,
            big_values: big_values as u16,
            global_gain: gg,
            scalefac_compress: sfp.compress,
            table_select: table as u8,
            count1table: count1table as u8,
            bits: bw,
        }
    }
}

/// Antialiasing butterfly coefficients of the reference float decoder
/// (`csa_table`: cosine and sine of the eight rotations).
const ANTIALIAS_CSA: [[f32; 2]; 8] = [
    [0.8574929, -0.5144958],
    [0.881742, -0.471732],
    [0.94962865, -0.31337747],
    [0.9833146, -0.1819132],
    [0.9955178, -0.09457419],
    [0.9991606, -0.040965583],
    [0.9998992, -0.014198569],
    [0.99999315, -0.0036999746],
];

/// Undo the reference decoder's long-block antialiasing: for every band
/// boundary, apply the transpose of its eight 2x2 rotations.
fn antialias_inverse(lines: &mut [f64; GRANULE_SIZE]) {
    for boundary in 0..SBLIMIT - 1 {
        let lo = boundary * 18;
        let hi = lo + 18;
        for (j, &[cs, ca]) in ANTIALIAS_CSA.iter().enumerate() {
            let (cs, ca) = (cs as f64, ca as f64);
            let t0 = lines[lo + 17 - j];
            let t1 = lines[hi + j];
            lines[lo + 17 - j] = t0 * cs + t1 * ca;
            lines[hi + j] = -t0 * ca + t1 * cs;
        }
    }
}

/// Bits needed to represent a scalefactor value.
fn bits_needed(v: u8) -> u8 {
    match v {
        0 => 0,
        1 => 1,
        2..=3 => 2,
        _ => 3,
    }
}

/// Right-channel scalefactor that best reproduces a band through the
/// intensity-stereo table, and the resulting least-squares error.
fn is_fit(l: &[f64], r: &[f64]) -> (u8, f64) {
    let mut best = 6u8;
    let mut best_err = f64::INFINITY;
    for sf in 0..IS_TABLE[0].len() as u8 {
        let v1 = IS_TABLE[0][sf as usize];
        let v2 = IS_TABLE[1][sf as usize];
        let mut err = 0f64;
        for (&lv, &rv) in l.iter().zip(r.iter()) {
            let dl = lv * (1.0 - v1);
            let dr = rv - lv * v2;
            err += dl * dl + dr * dr;
        }
        if err < best_err {
            best_err = err;
            best = sf;
        }
    }
    (best, best_err)
}

/// Right-channel scalefactor that best reproduces a band through the
/// intensity-stereo table.
fn best_is_sf(l: &[f64], r: &[f64]) -> u8 {
    is_fit(l, r).0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intensity_table_is_a_panning_pair() {
        // k_l + k_r = 1 for every intensity position (ISO 11172-3, 2.4.3.4.9.3).
        for sf in 0..IS_TABLE[0].len() {
            let (v1, v2) = (IS_TABLE[0][sf], IS_TABLE[1][sf]);
            assert!((v1 + v2 - 1.0).abs() < 1e-6, "sf {sf}");
        }
    }

    #[test]
    fn best_is_sf_matches_the_level_ratio() {
        let l = [0.5, -0.25, 0.75];
        // Silent right channel: keep the left channel untouched.
        assert_eq!(best_is_sf(&l, &[0.0; 3]), 6);
        // Right as loud as left: the equal split.
        assert_eq!(best_is_sf(&l, &l), 3);
        // Right at the 0.268 table ratio.
        let r: Vec<f64> = l.iter().map(|x| x * 0.268).collect();
        assert_eq!(best_is_sf(&l, &r), 5);
    }
}
