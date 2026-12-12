//! HE-AAC (SBR) decoder, ported from FFmpeg `libavcodec/aacsbr.c`,
//! `libavcodec/aacsbr_template.c` (float paths) and `libavcodec/sbrdsp.c`.
//!
//! Scope: MPEG-4 HE-AAC v1 (SBR, single-rate / dual-rate headers, 32-band QMF,
//! normal and low-power SBR are the same decode path in this reference -
//! FFmpeg does not special-case low-power beyond the header fields it reads),
//! coupled and non-coupled CPE, SCE.  Parametric Stereo (PS) payloads are
//! handed to the PS decoder (`ps.rs`), which turns a mono SCE into two
//! output channels.
//!
//! The 64-point QMF transforms reuse the crate's direct IMDCT with the scale
//! factors FFmpeg passes to `av_tx_init` (validated against libavutil in the
//! module tests).

use crate::bitreader::BitReader;
use crate::imdct::imdct_scaled;
use crate::ps::Ps;
use crate::sbr_tables::{
    SBR_HUFFMAN, SBR_NOISE_TABLE, SBR_OFFSET, SBR_QMF_WINDOW_DS, SBR_QMF_WINDOW_US,
};
use oxmpeg_core::error::{Error, Result};

/// Offset between the HF generated signal and the envelope time borders.
const ENVELOPE_ADJUSTMENT_OFFSET: usize = 2;
/// Noise floor offset (14496-3 sp04 p203).
const NOISE_FLOOR_OFFSET: i32 = 6;
/// `SBR_SYNTHESIS_BUF_SIZE` from `sbr.h`.
const SBR_SYNTHESIS_BUF_SIZE: usize = (1280 - 128) * 2;
/// Number of QMF time slots in a 1024-sample frame.
const NUM_TIME_SLOTS: usize = 16;
/// Low-frequency QMF time slots fed from the previous frame in `sbr_lf_gen`.
const T_HF_GEN: usize = 8;

// AAC element types (ISO/IEC 14496-3 table 4.1).
const TYPE_SCE: u8 = 0;
const TYPE_CPE: u8 = 1;

// SBR extension payload ids (`EXTENSION_ID_*`).
const EXTENSION_ID_PS: u32 = 2;

/// SBR VLC indices (`aacsbr.h`).
const T_HUFFMAN_ENV_1_5DB: usize = 0;
const F_HUFFMAN_ENV_1_5DB: usize = 1;
const T_HUFFMAN_ENV_BAL_1_5DB: usize = 2;
const F_HUFFMAN_ENV_BAL_1_5DB: usize = 3;
const T_HUFFMAN_ENV_3_0DB: usize = 4;
const F_HUFFMAN_ENV_3_0DB: usize = 5;
const T_HUFFMAN_ENV_BAL_3_0DB: usize = 6;
const F_HUFFMAN_ENV_BAL_3_0DB: usize = 7;
const T_HUFFMAN_NOISE_3_0DB: usize = 8;
const T_HUFFMAN_NOISE_BAL_3_0DB: usize = 9;

/// `ceil(log2(index+1))` for the SBR time-border pointer.
const CEIL_LOG2: [u8; 6] = [0, 1, 2, 2, 3, 3];

/// Canonical SBR Huffman decoder.
///
/// FFmpeg builds its VLC tables from `(length, symbol)` pairs with codes
/// assigned in table order (`ff_vlc_init_from_lengths`); this mirrors that
/// assignment and decodes bit by bit, which is exact and fast enough for the
/// small SBR codebooks.
#[derive(Clone)]
pub(crate) struct SbrVlc {
    /// `by_len[len]`: sorted `(code, symbol)` pairs of that code length.
    by_len: Vec<Vec<(u32, i32)>>,
    max_len: usize,
}

impl SbrVlc {
    pub(crate) fn new(offset: i32, table: &[(i32, u8)]) -> Self {
        let mut by_len: Vec<Vec<(u32, i32)>> = vec![Vec::new(); 32];
        let mut code: u64 = 0;
        let mut max_len = 0;
        for &(sym, len) in table {
            if len == 0 {
                continue;
            }
            let len = len as usize;
            by_len[len].push(((code >> (32 - len)) as u32, sym + offset));
            code += 1u64 << (32 - len);
            max_len = max_len.max(len);
        }
        for v in &mut by_len {
            v.sort_unstable();
        }
        Self { by_len, max_len }
    }

    pub(crate) fn decode(&self, br: &mut BitReader<'_>) -> Option<i32> {
        let mut code = 0u32;
        for len in 1..=self.max_len {
            code = (code << 1) | br.get_bits(1);
            let bucket = &self.by_len[len];
            if let Ok(idx) = bucket.binary_search_by_key(&code, |&(c, _)| c) {
                return Some(bucket[idx].1);
            }
        }
        None
    }
}

fn sbr_vlc(idx: usize) -> &'static SbrVlc {
    static TABLES: std::sync::LazyLock<[SbrVlc; 10]> = std::sync::LazyLock::new(|| {
        std::array::from_fn(|i| {
            let (offset, entries) = SBR_HUFFMAN[i];
            SbrVlc::new(offset, entries)
        })
    });
    &TABLES[idx]
}

/// `SpectrumParameters`: header fields that force a reset when they change.
#[derive(Clone, Copy, PartialEq, Eq)]
struct SpectrumParameters {
    bs_start_freq: u8,
    bs_stop_freq: u8,
    bs_xover_band: u8,
    bs_freq_scale: u8,
    bs_alter_scale: u8,
    bs_noise_bands: u8,
}

impl Default for SpectrumParameters {
    fn default() -> Self {
        // `sbr_turnoff` memsets these to -1 so the first header always resets.
        Self {
            bs_start_freq: 0xff,
            bs_stop_freq: 0xff,
            bs_xover_band: 0xff,
            bs_freq_scale: 0xff,
            bs_alter_scale: 0xff,
            bs_noise_bands: 0xff,
        }
    }
}

/// Per-channel SBR data (`SBRData`).
#[derive(Clone)]
struct SbrData {
    // Bitstream data.
    bs_frame_class: u32,
    bs_add_harmonic_flag: u32,
    bs_num_env: usize,
    bs_freq_res: [u8; 9],
    bs_num_noise: usize,
    bs_df_env: [u8; 9],
    bs_df_noise: [u8; 2],
    bs_invf_mode: [[u8; 5]; 2],
    bs_add_harmonic: [u8; 48],
    bs_amp_res: u32,

    // State.
    synthesis_filterbank_samples: [f32; SBR_SYNTHESIS_BUF_SIZE],
    analysis_filterbank_samples: [f32; 1312],
    synthesis_filterbank_samples_offset: i32,
    /// `l_APrev` and `l_A`.
    e_a: [i32; 2],
    /// Chirp factors.
    bw_array: [f32; 5],
    /// QMF values of the original signal, `[buf][time][band * 2]`.
    w: [[[f32; 64]; 32]; 2],
    /// QMF output of the HF adjustor, `[buf][time][band * 2]`.
    y: [[[f32; 128]; 38]; 2],
    ypos: usize,
    g_temp: [[f32; 48]; 42],
    q_temp: [[f32; 48]; 42],
    s_indexmapped: [[u8; 48]; 9],
    /// Envelope scalefactors.
    env_facs_q: [[u8; 48]; 9],
    env_facs: [[f32; 48]; 9],
    /// Noise scalefactors.
    noise_facs_q: [[u8; 5]; 3],
    noise_facs: [[f32; 5]; 3],
    /// Envelope time borders.
    t_env: [u8; 9],
    /// Envelope time border of the last envelope of the previous frame.
    t_env_num_env_old: u8,
    /// Noise time borders.
    t_q: [u8; 3],
    f_indexnoise: usize,
    f_indexsine: usize,
}

impl Default for SbrData {
    fn default() -> Self {
        Self {
            bs_frame_class: 0,
            bs_add_harmonic_flag: 0,
            bs_num_env: 0,
            bs_freq_res: [0; 9],
            bs_num_noise: 0,
            bs_df_env: [0; 9],
            bs_df_noise: [0; 2],
            bs_invf_mode: [[0; 5]; 2],
            bs_add_harmonic: [0; 48],
            bs_amp_res: 0,
            synthesis_filterbank_samples: [0.0; SBR_SYNTHESIS_BUF_SIZE],
            analysis_filterbank_samples: [0.0; 1312],
            synthesis_filterbank_samples_offset: 0,
            e_a: [0; 2],
            bw_array: [0.0; 5],
            w: [[[0.0; 64]; 32]; 2],
            y: [[[0.0; 128]; 38]; 2],
            ypos: 0,
            g_temp: [[0.0; 48]; 42],
            q_temp: [[0.0; 48]; 42],
            s_indexmapped: [[0; 48]; 9],
            env_facs_q: [[0; 48]; 9],
            env_facs: [[0.0; 48]; 9],
            noise_facs_q: [[0; 5]; 3],
            noise_facs: [[0.0; 5]; 3],
            t_env: [0; 9],
            t_env_num_env_old: 0,
            t_q: [0; 3],
            f_indexnoise: 0,
            f_indexsine: 0,
        }
    }
}

/// One SBR element context (`SpectralBandReplication` for SCE or CPE).
pub struct Sbr {
    sample_rate: u32,
    start: bool,
    ready_for_dequant: bool,
    id_aac: u8,
    reset: bool,
    spectrum_params: SpectrumParameters,
    bs_amp_res_header: u32,
    bs_limiter_bands: u32,
    bs_limiter_gains: u32,
    bs_interpol_freq: u32,
    bs_smoothing_mode: u32,
    bs_coupling: u32,
    /// `k[0]`, `k[1]`, `k[2]`.
    k: [i32; 5],
    /// `kx'` and `kx`.
    kx: [i32; 2],
    /// `M'` and `M`.
    m: [i32; 2],
    kx_and_m_pushed: bool,
    n_master: i32,
    data: [SbrData; 2],
    /// `N_Low` and `N_High`.
    n: [i32; 2],
    n_q: i32,
    n_lim: i32,
    f_master: [i32; 49],
    f_tablelow: [i32; 25],
    f_tablehigh: [i32; 49],
    f_tablenoise: [i32; 6],
    f_tablelim: [i32; 30],
    num_patches: usize,
    patch_num_subbands: [i32; 6],
    patch_start_subband: [i32; 6],
    /// QMF low frequency input to the HF generator.
    x_low: [[[f32; 2]; 40]; 32],
    /// QMF output of the HF generator.
    x_high: [[[f32; 2]; 40]; 64],
    /// Reconstructed QMF signal per channel: `[ch][complex][time][band]`.
    x: [[[[f32; 64]; 38]; 2]; 2],
    alpha0: [[f32; 2]; 64],
    alpha1: [[f32; 2]; 64],
    /// Dequantized envelope scalefactors, remapped.
    e_origmapped: [[f32; 48]; 8],
    /// Dequantized noise scalefactors, remapped.
    q_mapped: [[f32; 48]; 8],
    /// Sinusoidal presence, remapped.
    s_mapped: [[u8; 48]; 8],
    /// Estimated envelope.
    e_curr: [[f32; 48]; 8],
    /// Amplitude adjusted noise scalefactors.
    q_m: [[f32; 48]; 8],
    /// Sinusoidal levels.
    s_m: [[f32; 48]; 8],
    gain: [[f32; 48]; 8],
    qmf_filter_scratch: [f32; 320],
    /// Parametric Stereo state (`SpectralBandReplication.ps`).
    ps: Box<Ps>,
}

impl Default for Sbr {
    fn default() -> Self {
        Self::new()
    }
}

impl Sbr {
    pub fn new() -> Self {
        let mut sbr = Self {
            sample_rate: 0,
            start: false,
            ready_for_dequant: false,
            id_aac: 0,
            reset: false,
            spectrum_params: SpectrumParameters::default(),
            bs_amp_res_header: 0,
            bs_limiter_bands: 0,
            bs_limiter_gains: 0,
            bs_interpol_freq: 0,
            bs_smoothing_mode: 0,
            bs_coupling: 0,
            k: [0; 5],
            kx: [0; 2],
            m: [0; 2],
            kx_and_m_pushed: false,
            n_master: 0,
            data: [SbrData::default(), SbrData::default()],
            n: [0; 2],
            n_q: 0,
            n_lim: 0,
            f_master: [0; 49],
            f_tablelow: [0; 25],
            f_tablehigh: [0; 49],
            f_tablenoise: [0; 6],
            f_tablelim: [0; 30],
            num_patches: 0,
            patch_num_subbands: [0; 6],
            patch_start_subband: [0; 6],
            x_low: [[[0.0; 2]; 40]; 32],
            x_high: [[[0.0; 2]; 40]; 64],
            x: [[[[0.0; 64]; 38]; 2]; 2],
            alpha0: [[0.0; 2]; 64],
            alpha1: [[0.0; 2]; 64],
            e_origmapped: [[0.0; 48]; 8],
            q_mapped: [[0.0; 48]; 8],
            s_mapped: [[0; 48]; 8],
            e_curr: [[0.0; 48]; 8],
            q_m: [[0.0; 48]; 8],
            s_m: [[0.0; 48]; 8],
            gain: [[0.0; 48]; 8],
            qmf_filter_scratch: [0.0; 320],
            ps: Box::new(Ps::new()),
        };
        sbr.turnoff();
        for d in &mut sbr.data {
            d.synthesis_filterbank_samples_offset = SBR_SYNTHESIS_BUF_SIZE as i32 - (1280 - 128);
        }
        sbr
    }

    /// Reset all inter-frame state (`ff_aac_sbr_ctx_reset`).
    pub fn reset(&mut self) {
        let id = self.id_aac;
        *self = Self::new();
        self.id_aac = id;
    }

    /// Places SBR in pure upsampling mode (`sbr_turnoff`).
    fn turnoff(&mut self) {
        self.start = false;
        self.ready_for_dequant = false;
        // Typo in the spec: kx' inits to 32.
        self.kx[1] = 32;
        self.m[1] = 0;
        for d in &mut self.data {
            d.e_a[1] = -1;
        }
        self.spectrum_params = SpectrumParameters::default();
    }

    /// Decode one SBR extension payload (`ff_aac_sbr_decode_extension`).
    ///
    /// `br` is positioned after the 4-bit extension type; `cnt` is the FIL
    /// element length in bytes.  `core_sample_rate` is the AAC core rate.
    pub fn decode_extension(
        &mut self,
        br: &mut BitReader<'_>,
        crc: bool,
        cnt: usize,
        id_aac: u8,
        core_sample_rate: u32,
        ps_enabled: bool,
    ) {
        if self.sample_rate == 0 {
            self.sample_rate = 2 * core_sample_rate;
        }

        // Work on a copy of the reader positioned at the payload start while
        // the host reader skips the whole payload (matches the C decoder).
        let mut gb = *br;
        br.skip_bits(cnt * 8 - 4);

        self.reset = false;

        let mut num_sbr_bits = 0usize;
        if crc {
            gb.skip_bits(10); // bs_sbr_crc_bits; CRC check not implemented.
            num_sbr_bits += 10;
        }

        // Save some state from the previous frame.
        self.kx[0] = self.kx[1];
        self.m[0] = self.m[1];
        self.kx_and_m_pushed = true;

        num_sbr_bits += 1;
        if gb.get_bit() {
            // bs_header_flag
            num_sbr_bits += self.read_header(&mut gb);
        }

        if self.reset {
            self.sbr_reset();
        }

        if self.start {
            num_sbr_bits += self.read_data(&mut gb, id_aac, ps_enabled);
        }

        let num_align_bits = ((cnt << 3).wrapping_sub(4).wrapping_sub(num_sbr_bits)) & 7;
        let bytes_read = (num_sbr_bits.wrapping_add(num_align_bits).wrapping_add(4)) >> 3;
        if bytes_read > cnt {
            tracing::warn!(bytes_read, cnt, "SBR overread");
            self.turnoff();
        }
    }

    /// `read_sbr_header`; returns the number of bits consumed.
    fn read_header(&mut self, gb: &mut BitReader<'_>) -> usize {
        let cnt = gb.bits_count();
        let old_spectrum_params = self.spectrum_params;
        let old_bs_limiter_bands = self.bs_limiter_bands;

        self.start = true;
        self.ready_for_dequant = false;

        self.bs_amp_res_header = gb.get_bits(1);
        self.spectrum_params.bs_start_freq = gb.get_bits(4) as u8;
        self.spectrum_params.bs_stop_freq = gb.get_bits(4) as u8;
        self.spectrum_params.bs_xover_band = gb.get_bits(3) as u8;
        gb.skip_bits(2); // bs_reserved

        let bs_header_extra_1 = gb.get_bit();
        let bs_header_extra_2 = gb.get_bit();

        if bs_header_extra_1 {
            self.spectrum_params.bs_freq_scale = gb.get_bits(2) as u8;
            self.spectrum_params.bs_alter_scale = gb.get_bits(1) as u8;
            self.spectrum_params.bs_noise_bands = gb.get_bits(2) as u8;
        } else {
            self.spectrum_params.bs_freq_scale = 2;
            self.spectrum_params.bs_alter_scale = 1;
            self.spectrum_params.bs_noise_bands = 2;
        }

        if old_spectrum_params != self.spectrum_params {
            self.reset = true;
        }

        if bs_header_extra_2 {
            self.bs_limiter_bands = gb.get_bits(2);
            self.bs_limiter_gains = gb.get_bits(2);
            self.bs_interpol_freq = gb.get_bits(1);
            self.bs_smoothing_mode = gb.get_bits(1);
        } else {
            self.bs_limiter_bands = 2;
            self.bs_limiter_gains = 2;
            self.bs_interpol_freq = 1;
            self.bs_smoothing_mode = 1;
        }

        if self.bs_limiter_bands != old_bs_limiter_bands && !self.reset {
            self.make_f_tablelim();
        }

        gb.bits_count() - cnt
    }

    /// Limiter Frequency Band Table (14496-3 sp04 p198).
    fn make_f_tablelim(&mut self) {
        if self.bs_limiter_bands > 0 {
            const BANDS_WARPED: [f32; 3] = [
                1.327_151_7, // 2^(0.49/1.2)
                1.185_092_8, // 2^(0.49/2)
                1.119_871_6, // 2^(0.49/3)
            ];
            let lim_bands_per_octave_warped = BANDS_WARPED[self.bs_limiter_bands as usize - 1];
            let mut patch_borders = [0i32; 7];
            patch_borders[0] = self.kx[1];
            for k in 1..=self.num_patches {
                patch_borders[k] = patch_borders[k - 1] + self.patch_num_subbands[k - 1];
            }

            let n0 = self.n[0] as usize;
            self.f_tablelim[..=n0].copy_from_slice(&self.f_tablelow[..=n0]);
            if self.num_patches > 1 {
                self.f_tablelim[n0 + 1..n0 + 1 + self.num_patches - 1]
                    .copy_from_slice(&patch_borders[1..self.num_patches]);
            }

            self.f_tablelim[..n0 + self.num_patches].sort_unstable();
            self.n_lim = self.n[0] + self.num_patches as i32 - 1;

            let mut i_in = 1usize;
            let mut i_out = 0usize;
            while (i_out as i32) < self.n_lim {
                if i_in >= self.f_tablelim.len() {
                    break;
                }
                let in_val = self.f_tablelim[i_in];
                let out_val = self.f_tablelim[i_out];
                if in_val as f32 >= out_val as f32 * lim_bands_per_octave_warped {
                    i_out += 1;
                    self.f_tablelim[i_out] = self.f_tablelim[i_in];
                    i_in += 1;
                } else if in_val == out_val || !in_table(&patch_borders, self.num_patches, in_val) {
                    i_in += 1;
                    self.n_lim -= 1;
                } else if !in_table(&patch_borders, self.num_patches, out_val) {
                    self.f_tablelim[i_out] = self.f_tablelim[i_in];
                    i_in += 1;
                    self.n_lim -= 1;
                } else {
                    i_out += 1;
                    self.f_tablelim[i_out] = self.f_tablelim[i_in];
                    i_in += 1;
                }
            }
        } else {
            self.f_tablelim[0] = self.f_tablelow[0];
            self.f_tablelim[1] = self.f_tablelow[self.n[0] as usize];
            self.n_lim = 1;
        }
    }

    /// Master Frequency Band Table (14496-3 sp04 p194).
    fn make_f_master(&mut self) -> Result<()> {
        let sample_rate = self.sample_rate;
        let offset_ptr: &[i8; 16] = match sample_rate {
            16000 => &SBR_OFFSET[0],
            22050 => &SBR_OFFSET[1],
            24000 => &SBR_OFFSET[2],
            32000 => &SBR_OFFSET[3],
            44100 | 48000 | 64000 => &SBR_OFFSET[4],
            88200 | 96000 | 128000 | 176400 | 192000 => &SBR_OFFSET[5],
            _ => {
                tracing::warn!(sample_rate, "unsupported sample rate for SBR");
                return Err(Error::InvalidData);
            }
        };

        let temp: u32 = if sample_rate < 32000 {
            3000
        } else if sample_rate < 64000 {
            4000
        } else {
            5000
        };

        let start_min = ((temp << 7) + (sample_rate >> 1)) / sample_rate;
        let stop_min = ((temp << 8) + (sample_rate >> 1)) / sample_rate;

        self.k[0] =
            start_min as i32 + offset_ptr[self.spectrum_params.bs_start_freq as usize] as i32;

        let bs_stop_freq = self.spectrum_params.bs_stop_freq as usize;
        if bs_stop_freq < 14 {
            self.k[2] = stop_min as i32;
            let mut stop_dk = [0i16; 13];
            make_bands(&mut stop_dk, stop_min as i32, 64, 13);
            stop_dk.sort_unstable();
            for &dk in stop_dk.iter().take(bs_stop_freq) {
                self.k[2] += dk as i32;
            }
        } else if bs_stop_freq == 14 {
            self.k[2] = 2 * self.k[0];
        } else if bs_stop_freq == 15 {
            self.k[2] = 3 * self.k[0];
        } else {
            return Err(Error::InvalidData);
        }
        self.k[2] = self.k[2].min(64);

        let max_qmf_subbands: i32 = if sample_rate <= 32000 {
            48
        } else if sample_rate == 44100 {
            35
        } else if sample_rate >= 48000 {
            32
        } else {
            return Err(Error::InvalidData);
        };
        if self.k[2] - self.k[0] > max_qmf_subbands {
            tracing::warn!(n = self.k[2] - self.k[0], "too many QMF subbands");
            return Err(Error::InvalidData);
        }

        if self.spectrum_params.bs_freq_scale == 0 {
            let dk = self.spectrum_params.bs_alter_scale as i32 + 1;
            self.n_master = ((self.k[2] - self.k[0] + (dk & 2)) >> dk) << 1;
            self.check_n_master()?;

            for k in 1..=self.n_master as usize {
                self.f_master[k] = dk;
            }

            let k2diff = self.k[2] - self.k[0] - self.n_master * dk;
            if k2diff < 0 {
                self.f_master[1] -= 1;
                self.f_master[2] -= i32::from(k2diff < -1);
            } else if k2diff != 0 {
                self.f_master[self.n_master as usize] += 1;
            }

            self.f_master[0] = self.k[0];
            for k in 1..=self.n_master as usize {
                self.f_master[k] += self.f_master[k - 1];
            }
        } else {
            let half_bands = 7 - self.spectrum_params.bs_freq_scale as i32; // {1,2,3}
            let two_regions;
            if 49 * self.k[2] > 110 * self.k[0] {
                two_regions = true;
                self.k[1] = 2 * self.k[0];
            } else {
                two_regions = false;
                self.k[1] = self.k[2];
            }

            let num_bands_0 = ((half_bands as f32 * (self.k[1] as f32 / self.k[0] as f32).log2())
                .round_ties_even() as i32)
                * 2;

            if num_bands_0 <= 0 {
                return Err(Error::InvalidData);
            }

            let mut vk0 = [0i16; 49];
            make_bands(
                &mut vk0[1..1 + num_bands_0 as usize],
                self.k[0],
                self.k[1],
                num_bands_0,
            );
            vk0[1..1 + num_bands_0 as usize].sort_unstable();
            let vdk0_max = vk0[num_bands_0 as usize];

            vk0[0] = self.k[0] as i16;
            for k in 1..=num_bands_0 as usize {
                if vk0[k] <= 0 {
                    return Err(Error::InvalidData);
                }
                vk0[k] += vk0[k - 1];
            }

            if two_regions {
                let invwarp = if self.spectrum_params.bs_alter_scale != 0 {
                    0.769_230_8f32
                } else {
                    1.0f32
                };
                let num_bands_1 =
                    ((half_bands as f32 * invwarp * (self.k[2] as f32 / self.k[1] as f32).log2())
                        .round_ties_even() as i32)
                        * 2;

                let mut vk1 = [0i16; 49];
                make_bands(
                    &mut vk1[1..1 + num_bands_1 as usize],
                    self.k[1],
                    self.k[2],
                    num_bands_1,
                );
                let vdk1_min = array_min_int16(&vk1[1..1 + num_bands_1 as usize]);

                if vdk1_min < vdk0_max {
                    vk1[1..1 + num_bands_1 as usize].sort_unstable();
                    let change = (vdk0_max - vk1[1]).min((vk1[num_bands_1 as usize] - vk1[1]) >> 1);
                    vk1[1] += change;
                    vk1[num_bands_1 as usize] -= change;
                }

                vk1[1..1 + num_bands_1 as usize].sort_unstable();

                vk1[0] = self.k[1] as i16;
                for k in 1..=num_bands_1 as usize {
                    if vk1[k] <= 0 {
                        return Err(Error::InvalidData);
                    }
                    vk1[k] += vk1[k - 1];
                }

                self.n_master = num_bands_0 + num_bands_1;
                self.check_n_master()?;
                for k in 0..=num_bands_0 as usize {
                    self.f_master[k] = vk0[k] as i32;
                }
                for k in 0..num_bands_1 as usize {
                    self.f_master[num_bands_0 as usize + 1 + k] = vk1[k + 1] as i32;
                }
            } else {
                self.n_master = num_bands_0;
                self.check_n_master()?;
                for k in 0..=num_bands_0 as usize {
                    self.f_master[k] = vk0[k] as i32;
                }
            }
        }

        Ok(())
    }

    fn check_n_master(&self) -> Result<()> {
        if self.n_master <= 0 {
            return Err(Error::InvalidData);
        }
        if self.spectrum_params.bs_xover_band as i32 >= self.n_master {
            return Err(Error::InvalidData);
        }
        Ok(())
    }

    /// High Frequency Generation - Patch Construction (14496-3 sp04 p216).
    fn hf_calc_npatches(&mut self) -> Result<()> {
        let mut last_k: i32 = -1;
        let mut last_msb: i32 = -1;
        let mut msb = self.k[0];
        let mut usb = self.kx[1];
        let goal_sb = ((1000 << 11) + (self.sample_rate >> 1) as i32) / self.sample_rate as i32;

        self.num_patches = 0;
        let mut k = if goal_sb < self.kx[1] + self.m[1] {
            let mut k = 0usize;
            while self.f_master[k] < goal_sb {
                k += 1;
            }
            k
        } else {
            self.n_master as usize
        };

        loop {
            if k as i32 == last_k && msb == last_msb {
                return Err(Error::InvalidData);
            }
            last_k = k as i32;
            last_msb = msb;
            let mut i = k as i32;
            let mut sb = self.f_master[i as usize];
            let mut odd = (sb + self.k[0]) & 1;
            while sb > self.k[0] - 1 + msb - odd {
                i -= 1;
                sb = self.f_master[i as usize];
                odd = (sb + self.k[0]) & 1;
            }

            if self.num_patches > 5 {
                return Err(Error::InvalidData);
            }

            self.patch_num_subbands[self.num_patches] = (sb - usb).max(0);
            self.patch_start_subband[self.num_patches] =
                self.k[0] - odd - self.patch_num_subbands[self.num_patches];

            if self.patch_num_subbands[self.num_patches] > 0 {
                usb = sb;
                msb = sb;
                self.num_patches += 1;
            } else {
                msb = self.kx[1];
            }

            if self.f_master[k] - sb < 3 {
                k = self.n_master as usize;
            }

            if sb == self.kx[1] + self.m[1] {
                break;
            }
        }

        if self.num_patches > 1 && self.patch_num_subbands[self.num_patches - 1] < 3 {
            self.num_patches -= 1;
        }
        Ok(())
    }

    /// Derived Frequency Band Tables (14496-3 sp04 p197).
    fn make_f_derived(&mut self) -> Result<()> {
        let xover = self.spectrum_params.bs_xover_band as usize;
        self.n[1] = self.n_master - self.spectrum_params.bs_xover_band as i32;
        self.n[0] = (self.n[1] + 1) >> 1;

        for k in 0..=self.n[1] as usize {
            self.f_tablehigh[k] = self.f_master[xover + k];
        }
        self.m[1] = self.f_tablehigh[self.n[1] as usize] - self.f_tablehigh[0];
        self.kx[1] = self.f_tablehigh[0];

        if self.kx[1] + self.m[1] > 64 {
            return Err(Error::InvalidData);
        }
        if self.kx[1] > 32 {
            return Err(Error::InvalidData);
        }

        self.f_tablelow[0] = self.f_tablehigh[0];
        let temp = (self.n[1] & 1) as usize;
        for k in 1..=self.n[0] as usize {
            self.f_tablelow[k] = self.f_tablehigh[2 * k - temp];
        }

        self.n_q = ((self.spectrum_params.bs_noise_bands as f32
            * (self.k[2] as f32 / self.kx[1] as f32).log2())
        .round_ties_even() as i32)
            .max(1);
        if self.n_q > 5 {
            self.n_q = 1;
            return Err(Error::InvalidData);
        }

        self.f_tablenoise[0] = self.f_tablelow[0];
        let mut temp = 0usize;
        for k in 1..=self.n_q as usize {
            temp += (self.n[0] as usize - temp) / (self.n_q as usize + 1 - k);
            self.f_tablenoise[k] = self.f_tablelow[temp];
        }

        self.hf_calc_npatches()?;
        self.make_f_tablelim();

        self.data[0].f_indexnoise = 0;
        self.data[1].f_indexnoise = 0;
        Ok(())
    }

    /// `sbr_reset`.
    fn sbr_reset(&mut self) {
        let err = self.make_f_master().and_then(|_| self.make_f_derived());
        if err.is_err() {
            tracing::warn!("SBR reset failed, switching to pure upsampling mode");
            self.turnoff();
        }
    }

    /// `read_sbr_grid`.
    fn read_grid(&mut self, gb: &mut BitReader<'_>, ch: usize) -> Result<()> {
        let num_time_slots = NUM_TIME_SLOTS;
        let d = &mut self.data[ch];
        let mut bs_pointer: i32 = 0;
        let mut abs_bord_trail = num_time_slots as i32;
        let bs_num_env_old = d.bs_num_env;
        let bs_num_env;

        d.bs_freq_res[0] = d.bs_freq_res[d.bs_num_env];
        d.bs_amp_res = self.bs_amp_res_header;
        d.t_env_num_env_old = d.t_env[bs_num_env_old];

        let bs_frame_class = gb.get_bits(2);
        match bs_frame_class {
            0 => {
                // FIXFIX
                bs_num_env = 1usize << gb.get_bits(2);
                if bs_num_env > 5 {
                    return Err(Error::InvalidData);
                }
                d.bs_num_env = bs_num_env;
                let num_rel_lead = d.bs_num_env - 1;
                if d.bs_num_env == 1 {
                    d.bs_amp_res = 0;
                }
                d.t_env[0] = 0;
                d.t_env[d.bs_num_env] = abs_bord_trail as u8;
                abs_bord_trail = (abs_bord_trail + (bs_num_env as i32 >> 1)) / bs_num_env as i32;
                for i in 0..num_rel_lead {
                    d.t_env[i + 1] = d.t_env[i] + abs_bord_trail as u8;
                }
                d.bs_freq_res[1] = gb.get_bits(1) as u8;
                for i in 1..d.bs_num_env {
                    d.bs_freq_res[i + 1] = d.bs_freq_res[1];
                }
            }
            1 => {
                // FIXVAR
                abs_bord_trail += gb.get_bits(2) as i32;
                let num_rel_trail = gb.get_bits(2) as usize;
                d.bs_num_env = num_rel_trail + 1;
                d.t_env[0] = 0;
                d.t_env[d.bs_num_env] = abs_bord_trail as u8;
                for i in (1..=num_rel_trail).rev() {
                    d.t_env[i] = d.t_env[i + 1]
                        .wrapping_sub((2 * gb.get_bits(2)) as u8)
                        .wrapping_sub(2);
                }
                bs_pointer = gb.get_bits(CEIL_LOG2[d.bs_num_env] as usize) as i32;
                for i in 0..d.bs_num_env {
                    d.bs_freq_res[d.bs_num_env - i] = gb.get_bits(1) as u8;
                }
            }
            2 => {
                // VARFIX
                d.t_env[0] = gb.get_bits(2) as u8;
                let num_rel_lead = gb.get_bits(2) as usize;
                d.bs_num_env = num_rel_lead + 1;
                d.t_env[d.bs_num_env] = abs_bord_trail as u8;
                for i in 0..num_rel_lead {
                    d.t_env[i + 1] = d.t_env[i] + (2 * gb.get_bits(2) + 2) as u8;
                }
                bs_pointer = gb.get_bits(CEIL_LOG2[d.bs_num_env] as usize) as i32;
                for i in 0..d.bs_num_env {
                    d.bs_freq_res[i + 1] = gb.get_bits(1) as u8;
                }
            }
            _ => {
                // VARVAR
                d.t_env[0] = gb.get_bits(2) as u8;
                abs_bord_trail += gb.get_bits(2) as i32;
                let num_rel_lead = gb.get_bits(2) as usize;
                let num_rel_trail = gb.get_bits(2) as usize;
                bs_num_env = num_rel_lead + num_rel_trail + 1;
                if bs_num_env > 5 {
                    return Err(Error::InvalidData);
                }
                d.bs_num_env = bs_num_env;
                d.t_env[d.bs_num_env] = abs_bord_trail as u8;
                for i in 0..num_rel_lead {
                    d.t_env[i + 1] = d.t_env[i] + (2 * gb.get_bits(2) + 2) as u8;
                }
                for i in (bs_num_env - num_rel_trail..bs_num_env).rev() {
                    d.t_env[i] = d.t_env[i + 1]
                        .wrapping_sub((2 * gb.get_bits(2)) as u8)
                        .wrapping_sub(2);
                }
                bs_pointer = gb.get_bits(CEIL_LOG2[d.bs_num_env] as usize) as i32;
                for i in 0..d.bs_num_env {
                    d.bs_freq_res[i + 1] = gb.get_bits(1) as u8;
                }
            }
        }
        d.bs_frame_class = bs_frame_class;

        if bs_pointer > d.bs_num_env as i32 + 1 {
            return Err(Error::InvalidData);
        }

        for i in 1..=d.bs_num_env {
            if d.t_env[i - 1] >= d.t_env[i] {
                return Err(Error::InvalidData);
            }
        }

        d.bs_num_noise = usize::from(d.bs_num_env > 1) + 1;

        d.t_q[0] = d.t_env[0];
        d.t_q[d.bs_num_noise] = d.t_env[d.bs_num_env];
        if d.bs_num_noise > 1 {
            let idx = if d.bs_frame_class == 0 {
                d.bs_num_env >> 1
            } else if d.bs_frame_class & 1 != 0 {
                // FIXVAR or VARVAR
                d.bs_num_env - (bs_pointer - 1).max(1) as usize
            } else {
                // VARFIX
                if bs_pointer == 0 {
                    1
                } else if bs_pointer == 1 {
                    d.bs_num_env - 1
                } else {
                    bs_pointer as usize - 1
                }
            };
            d.t_q[1] = d.t_env[idx];
        }

        d.e_a[0] = -i32::from(d.e_a[1] != bs_num_env_old as i32); // l_APrev
        d.e_a[1] = -1;
        if (d.bs_frame_class & 1 != 0) && bs_pointer != 0 {
            // FIXVAR or VARVAR and bs_pointer != 0
            d.e_a[1] = d.bs_num_env as i32 + 1 - bs_pointer;
        } else if d.bs_frame_class == 2 && bs_pointer > 1 {
            // VARFIX and bs_pointer > 1
            d.e_a[1] = bs_pointer - 1;
        }
        Ok(())
    }

    /// `copy_sbr_grid` for coupled CPE.
    fn copy_grid(&mut self) {
        let (first, rest) = self.data.split_at_mut(1);
        let dst = &mut rest[0];
        let src = &first[0];
        dst.bs_freq_res[0] = dst.bs_freq_res[dst.bs_num_env];
        dst.t_env_num_env_old = dst.t_env[dst.bs_num_env];
        dst.e_a[0] = -i32::from(dst.e_a[1] != dst.bs_num_env as i32);
        dst.bs_freq_res[1..].copy_from_slice(&src.bs_freq_res[1..]);
        dst.t_env = src.t_env;
        dst.t_q = src.t_q;
        dst.bs_num_env = src.bs_num_env;
        dst.bs_amp_res = src.bs_amp_res;
        dst.bs_num_noise = src.bs_num_noise;
        dst.bs_frame_class = src.bs_frame_class;
        dst.e_a[1] = src.e_a[1];
    }

    /// `read_sbr_dtdf`.
    fn read_dtdf(&mut self, gb: &mut BitReader<'_>, ch: usize) {
        let d = &mut self.data[ch];
        for i in 0..d.bs_num_env {
            d.bs_df_env[i] = gb.get_bits(1) as u8;
        }
        for i in 0..d.bs_num_noise {
            d.bs_df_noise[i] = gb.get_bits(1) as u8;
        }
    }

    /// `read_sbr_invf`.
    fn read_invf(&mut self, gb: &mut BitReader<'_>, ch: usize) {
        let n_q = self.n_q as usize;
        let d = &mut self.data[ch];
        d.bs_invf_mode[1] = d.bs_invf_mode[0];
        for i in 0..n_q {
            d.bs_invf_mode[0][i] = gb.get_bits(2) as u8;
        }
    }

    /// `read_sbr_envelope`.
    fn read_envelope(&mut self, gb: &mut BitReader<'_>, ch: usize, elem_ch: usize) -> Result<()> {
        let coupling = self.bs_coupling != 0;
        let n = self.n;
        let odd = (n[1] & 1) as usize;
        let delta = (usize::from(elem_ch == 1 && coupling) + 1) as i32;
        let d = &mut self.data[ch];

        let (bits, t_huff, f_huff) = if coupling && elem_ch == 1 {
            if d.bs_amp_res != 0 {
                (5, T_HUFFMAN_ENV_BAL_3_0DB, F_HUFFMAN_ENV_BAL_3_0DB)
            } else {
                (6, T_HUFFMAN_ENV_BAL_1_5DB, F_HUFFMAN_ENV_BAL_1_5DB)
            }
        } else if d.bs_amp_res != 0 {
            (6, T_HUFFMAN_ENV_3_0DB, F_HUFFMAN_ENV_3_0DB)
        } else {
            (7, T_HUFFMAN_ENV_1_5DB, F_HUFFMAN_ENV_1_5DB)
        };
        let t_huff = sbr_vlc(t_huff);
        let f_huff = sbr_vlc(f_huff);

        for i in 0..d.bs_num_env {
            if d.bs_df_env[i] != 0 {
                if d.bs_freq_res[i + 1] == d.bs_freq_res[i] {
                    for j in 0..n[d.bs_freq_res[i + 1] as usize] as usize {
                        let v = d.env_facs_q[i][j] as i32
                            + delta * t_huff.decode(gb).ok_or(Error::InvalidData)?;
                        if !(0..=127).contains(&v) {
                            return Err(Error::InvalidData);
                        }
                        d.env_facs_q[i + 1][j] = v as u8;
                    }
                } else if d.bs_freq_res[i + 1] != 0 {
                    for j in 0..n[d.bs_freq_res[i + 1] as usize] as usize {
                        // Find k such that f_tablelow[k] <= f_tablehigh[j] < f_tablelow[k+1].
                        let k = (j + odd) >> 1;
                        let v = d.env_facs_q[i][k] as i32
                            + delta * t_huff.decode(gb).ok_or(Error::InvalidData)?;
                        if !(0..=127).contains(&v) {
                            return Err(Error::InvalidData);
                        }
                        d.env_facs_q[i + 1][j] = v as u8;
                    }
                } else {
                    for j in 0..n[d.bs_freq_res[i + 1] as usize] as usize {
                        // Find k such that f_tablehigh[k] == f_tablelow[j].
                        let k = if j != 0 { 2 * j - odd } else { 0 };
                        let v = d.env_facs_q[i][k] as i32
                            + delta * t_huff.decode(gb).ok_or(Error::InvalidData)?;
                        if !(0..=127).contains(&v) {
                            return Err(Error::InvalidData);
                        }
                        d.env_facs_q[i + 1][j] = v as u8;
                    }
                }
            } else {
                d.env_facs_q[i + 1][0] = (delta * gb.get_bits(bits) as i32) as u8;
                for j in 1..n[d.bs_freq_res[i + 1] as usize] as usize {
                    let v = d.env_facs_q[i + 1][j - 1] as i32
                        + delta * f_huff.decode(gb).ok_or(Error::InvalidData)?;
                    if !(0..=127).contains(&v) {
                        return Err(Error::InvalidData);
                    }
                    d.env_facs_q[i + 1][j] = v as u8;
                }
            }
        }

        d.env_facs_q[0] = d.env_facs_q[d.bs_num_env];
        Ok(())
    }

    /// `read_sbr_noise`.
    fn read_noise(&mut self, gb: &mut BitReader<'_>, ch: usize, elem_ch: usize) -> Result<()> {
        let coupling = self.bs_coupling != 0;
        let n_q = self.n_q as usize;
        let delta = (usize::from(elem_ch == 1 && coupling) + 1) as i32;
        let d = &mut self.data[ch];

        let (t_idx, f_idx) = if coupling && elem_ch == 1 {
            (T_HUFFMAN_NOISE_BAL_3_0DB, F_HUFFMAN_ENV_BAL_3_0DB)
        } else {
            (T_HUFFMAN_NOISE_3_0DB, F_HUFFMAN_ENV_3_0DB)
        };
        let t_huff = sbr_vlc(t_idx);
        let f_huff = sbr_vlc(f_idx);

        for i in 0..d.bs_num_noise {
            if d.bs_df_noise[i] != 0 {
                for j in 0..n_q {
                    let v = d.noise_facs_q[i][j] as i32
                        + delta * t_huff.decode(gb).ok_or(Error::InvalidData)?;
                    if !(0..=30).contains(&v) {
                        return Err(Error::InvalidData);
                    }
                    d.noise_facs_q[i + 1][j] = v as u8;
                }
            } else {
                d.noise_facs_q[i + 1][0] = (delta * gb.get_bits(5) as i32) as u8;
                for j in 1..n_q {
                    let v = d.noise_facs_q[i + 1][j - 1] as i32
                        + delta * f_huff.decode(gb).ok_or(Error::InvalidData)?;
                    if !(0..=30).contains(&v) {
                        return Err(Error::InvalidData);
                    }
                    d.noise_facs_q[i + 1][j] = v as u8;
                }
            }
        }

        d.noise_facs_q[0] = d.noise_facs_q[d.bs_num_noise];
        Ok(())
    }

    /// `read_sbr_single_channel_element`.
    fn read_single_channel_element(&mut self, gb: &mut BitReader<'_>) -> Result<()> {
        if gb.get_bit() {
            // bs_data_extra
            gb.skip_bits(4);
        }
        self.read_grid(gb, 0)?;
        self.read_dtdf(gb, 0);
        self.read_invf(gb, 0);
        self.read_envelope(gb, 0, 0)?;
        self.read_noise(gb, 0, 0)?;
        self.data[0].bs_add_harmonic_flag = gb.get_bits(1);
        if self.data[0].bs_add_harmonic_flag != 0 {
            for i in 0..self.n[1] as usize {
                self.data[0].bs_add_harmonic[i] = gb.get_bits(1) as u8;
            }
        }
        Ok(())
    }

    /// `read_sbr_channel_pair_element`.
    fn read_channel_pair_element(&mut self, gb: &mut BitReader<'_>) -> Result<()> {
        if gb.get_bit() {
            // bs_data_extra
            gb.skip_bits(8);
        }

        self.bs_coupling = gb.get_bits(1);
        if self.bs_coupling != 0 {
            self.read_grid(gb, 0)?;
            self.copy_grid();
            self.read_dtdf(gb, 0);
            self.read_dtdf(gb, 1);
            self.read_invf(gb, 0);
            let invf = self.data[0].bs_invf_mode[0];
            self.data[1].bs_invf_mode[1] = self.data[1].bs_invf_mode[0];
            self.data[1].bs_invf_mode[0] = invf;
            self.read_envelope(gb, 0, 0)?;
            self.read_noise(gb, 0, 0)?;
            self.read_envelope(gb, 1, 1)?;
            self.read_noise(gb, 1, 1)?;
        } else {
            self.read_grid(gb, 0)?;
            self.read_grid(gb, 1)?;
            self.read_dtdf(gb, 0);
            self.read_dtdf(gb, 1);
            self.read_invf(gb, 0);
            self.read_invf(gb, 1);
            self.read_envelope(gb, 0, 0)?;
            self.read_envelope(gb, 1, 1)?;
            self.read_noise(gb, 0, 0)?;
            self.read_noise(gb, 1, 1)?;
        }

        for ch in 0..2 {
            self.data[ch].bs_add_harmonic_flag = gb.get_bits(1);
            if self.data[ch].bs_add_harmonic_flag != 0 {
                for i in 0..self.n[1] as usize {
                    self.data[ch].bs_add_harmonic[i] = gb.get_bits(1) as u8;
                }
            }
        }
        Ok(())
    }

    /// `read_sbr_data`; returns bits consumed.
    fn read_data(&mut self, gb: &mut BitReader<'_>, id_aac: u8, ps_enabled: bool) -> usize {
        let cnt = gb.bits_count();
        self.id_aac = id_aac;
        self.ready_for_dequant = true;

        let res = if id_aac == TYPE_SCE {
            self.read_single_channel_element(gb)
        } else if id_aac == TYPE_CPE {
            self.read_channel_pair_element(gb)
        } else {
            Err(Error::InvalidData)
        };
        if res.is_err() {
            self.turnoff();
            return gb.bits_count() - cnt;
        }

        if gb.get_bit() {
            // bs_extended_data
            let mut num_bits_left = gb.get_bits(4) as i32;
            if num_bits_left == 15 {
                num_bits_left += gb.get_bits(8) as i32;
            }
            num_bits_left <<= 3;
            while num_bits_left > 7 {
                num_bits_left -= 2;
                let extension_id = gb.get_bits(2);
                if extension_id == EXTENSION_ID_PS && ps_enabled {
                    // The PS parser consumes what it needs of the payload.
                    num_bits_left -= self.ps.read_data(gb, num_bits_left as usize) as i32;
                } else {
                    // Reserved extension, or PS signalled to be not-present.
                    gb.skip_bits(num_bits_left as usize);
                    num_bits_left = 0;
                }
            }
            if num_bits_left > 0 {
                gb.skip_bits(num_bits_left as usize);
            }
        }

        gb.bits_count() - cnt
    }

    /// Dequantization and stereo decoding (14496-3 sp04 p203).
    fn dequant(&mut self, id_aac: u8) {
        const EXP2_TAB: [f64; 2] = [1.0, std::f64::consts::SQRT_2];
        let n = self.n;
        let n_q = self.n_q as usize;

        if id_aac == TYPE_CPE && self.bs_coupling != 0 {
            let pan_offset = if self.data[0].bs_amp_res != 0 { 12 } else { 24 };
            let [d0, d1] = &mut self.data;
            for e in 1..=d0.bs_num_env {
                for k in 0..n[d0.bs_freq_res[e] as usize] as usize {
                    let (temp1, temp2) = if d0.bs_amp_res != 0 {
                        (
                            exp2fi(d0.env_facs_q[e][k] as i32 + 7),
                            exp2fi(pan_offset - d1.env_facs_q[e][k] as i32),
                        )
                    } else {
                        (
                            (exp2fi((d0.env_facs_q[e][k] >> 1) as i32 + 7) as f64
                                * EXP2_TAB[(d0.env_facs_q[e][k] & 1) as usize])
                                as f32,
                            (exp2fi((pan_offset - d1.env_facs_q[e][k] as i32) >> 1) as f64
                                * EXP2_TAB
                                    [((pan_offset - d1.env_facs_q[e][k] as i32) & 1) as usize])
                                as f32,
                        )
                    };
                    let temp1 = if temp1 > 1e20 { 1.0 } else { temp1 };
                    let fac = temp1 / (1.0 + temp2);
                    d0.env_facs[e][k] = fac;
                    d1.env_facs[e][k] = fac * temp2;
                }
            }
            for e in 1..=d0.bs_num_noise {
                for k in 0..n_q {
                    let temp1 = exp2fi(NOISE_FLOOR_OFFSET - d0.noise_facs_q[e][k] as i32 + 1);
                    let temp2 = exp2fi(12 - d1.noise_facs_q[e][k] as i32);
                    let fac = temp1 / (1.0 + temp2);
                    d0.noise_facs[e][k] = fac;
                    d1.noise_facs[e][k] = fac * temp2;
                }
            }
        } else {
            let nch = usize::from(id_aac == TYPE_CPE) + 1;
            for ch in 0..nch {
                let d = &mut self.data[ch];
                for e in 1..=d.bs_num_env {
                    for k in 0..n[d.bs_freq_res[e] as usize] as usize {
                        d.env_facs[e][k] = if d.bs_amp_res != 0 {
                            exp2fi(d.env_facs_q[e][k] as i32 + 6)
                        } else {
                            (exp2fi((d.env_facs_q[e][k] >> 1) as i32 + 6) as f64
                                * EXP2_TAB[(d.env_facs_q[e][k] & 1) as usize])
                                as f32
                        };
                        if d.env_facs[e][k] > 1e20 {
                            d.env_facs[e][k] = 1.0;
                        }
                    }
                }
                for e in 1..=d.bs_num_noise {
                    for k in 0..n_q {
                        d.noise_facs[e][k] =
                            exp2fi(NOISE_FLOOR_OFFSET - d.noise_facs_q[e][k] as i32);
                    }
                }
            }
        }
    }

    /// High Frequency Generation and Inverse Filtering.
    fn hf_inverse_filter(&mut self) {
        let k0 = self.k[0];
        for k in 0..k0 as usize {
            let x_low = &self.x_low[k];
            let phi = autocorrelate(x_low);

            let dk = phi[2][1][0] * phi[1][0][0]
                - (phi[1][1][0] * phi[1][1][0] + phi[1][1][1] * phi[1][1][1]) / 1.000001f32;

            if dk == 0.0 {
                self.alpha1[k] = [0.0, 0.0];
            } else {
                let temp_real = phi[0][0][0] * phi[1][1][0]
                    - phi[0][0][1] * phi[1][1][1]
                    - phi[0][1][0] * phi[1][0][0];
                let temp_im = phi[0][0][0] * phi[1][1][1] + phi[0][0][1] * phi[1][1][0]
                    - phi[0][1][1] * phi[1][0][0];
                self.alpha1[k] = [temp_real / dk, temp_im / dk];
            }

            if phi[1][0][0] == 0.0 {
                self.alpha0[k] = [0.0, 0.0];
            } else {
                let temp_real = phi[0][0][0]
                    + self.alpha1[k][0] * phi[1][1][0]
                    + self.alpha1[k][1] * phi[1][1][1];
                let temp_im = phi[0][0][1] + self.alpha1[k][1] * phi[1][1][0]
                    - self.alpha1[k][0] * phi[1][1][1];
                self.alpha0[k] = [-temp_real / phi[1][0][0], -temp_im / phi[1][0][0]];
            }

            let a1 = self.alpha1[k];
            let a0 = self.alpha0[k];
            if a1[0] * a1[0] + a1[1] * a1[1] >= 16.0 || a0[0] * a0[0] + a0[1] * a0[1] >= 16.0 {
                self.alpha1[k] = [0.0, 0.0];
                self.alpha0[k] = [0.0, 0.0];
            }
        }
    }

    /// Chirp Factors (14496-3 sp04 p214).
    fn chirp(&mut self, ch: usize) {
        const BW_TAB: [f32; 4] = [0.0, 0.75, 0.9, 0.98];
        let n_q = self.n_q as usize;
        let d = &mut self.data[ch];
        for i in 0..n_q {
            let mut new_bw = if d.bs_invf_mode[0][i] + d.bs_invf_mode[1][i] == 1 {
                0.6
            } else {
                BW_TAB[d.bs_invf_mode[0][i] as usize]
            };
            new_bw = if new_bw < d.bw_array[i] {
                0.75 * new_bw + 0.25 * d.bw_array[i]
            } else {
                0.90625 * new_bw + 0.09375 * d.bw_array[i]
            };
            d.bw_array[i] = if new_bw < 0.015625 { 0.0 } else { new_bw };
        }
    }

    /// High Frequency Generator (14496-3 sp04 p215).
    fn hf_gen(&mut self, ch: usize) {
        let kx1 = self.kx[1];
        let mut g: i32 = 0;
        let mut k = kx1;
        let n_q = self.n_q;
        let t_env = self.data[ch].t_env;
        let bs_num_env = self.data[ch].bs_num_env;
        let bw_array = self.data[ch].bw_array;
        for j in 0..self.num_patches {
            for x in 0..self.patch_num_subbands[j] {
                let p = (self.patch_start_subband[j] + x) as usize;
                while g <= n_q && k >= self.f_tablenoise[g as usize] {
                    g += 1;
                }
                g -= 1;
                if g < 0 {
                    return;
                }
                hf_gen_c(
                    &mut self.x_high[k as usize],
                    &self.x_low[p],
                    self.alpha0[p],
                    self.alpha1[p],
                    bw_array[g as usize],
                    2 * t_env[0] as usize,
                    2 * t_env[bs_num_env] as usize,
                );
                k += 1;
            }
        }
        let end = (self.m[1] + self.kx[1]) as usize;
        if (k as usize) < end {
            for row in &mut self.x_high[k as usize..end] {
                *row = [[0.0; 2]; 40];
            }
        }
    }

    /// High Frequency Adjustment and Mapping (14496-3 sp04 p217).
    fn mapping(&mut self, ch: usize) -> Result<()> {
        let d = &mut self.data[ch];
        for row in &mut d.s_indexmapped[1..8] {
            *row = [0; 48];
        }

        let kx = self.kx[1];
        let mut bad_table = false;
        for e in 0..d.bs_num_env {
            let ilim = self.n[d.bs_freq_res[e + 1] as usize] as usize;
            let table: &[i32] = if d.bs_freq_res[e + 1] != 0 {
                &self.f_tablehigh
            } else {
                &self.f_tablelow
            };

            if kx != table[0] {
                bad_table = true;
                break;
            }
            for i in 0..ilim {
                for m in table[i]..table[i + 1] {
                    self.e_origmapped[e][(m - kx) as usize] = d.env_facs[e + 1][i];
                }
            }

            // bs_num_noise > 1 => 2 noise floors
            let k = usize::from(d.bs_num_noise > 1 && d.t_env[e] >= d.t_q[1]);
            for i in 0..self.n_q as usize {
                for m in self.f_tablenoise[i]..self.f_tablenoise[i + 1] {
                    self.q_mapped[e][(m - kx) as usize] = d.noise_facs[k + 1][i];
                }
            }

            for i in 0..self.n[1] as usize {
                if d.bs_add_harmonic_flag != 0 {
                    let m_midpoint = (self.f_tablehigh[i] + self.f_tablehigh[i + 1]) >> 1;
                    d.s_indexmapped[e + 1][(m_midpoint - kx) as usize] = d.bs_add_harmonic[i]
                        * u8::from(
                            e as i32 >= d.e_a[1]
                                || d.s_indexmapped[0][(m_midpoint - kx) as usize] == 1,
                        );
                }
            }

            for i in 0..ilim {
                let mut additional_sinusoid_present = 0u8;
                for m in table[i]..table[i + 1] {
                    if d.s_indexmapped[e + 1][(m - kx) as usize] != 0 {
                        additional_sinusoid_present = 1;
                        break;
                    }
                }
                for v in
                    &mut self.s_mapped[e][(table[i] - kx) as usize..(table[i + 1] - kx) as usize]
                {
                    *v = additional_sinusoid_present;
                }
            }
        }

        let last = d.bs_num_env;
        d.s_indexmapped[0] = d.s_indexmapped[last];
        if bad_table {
            self.turnoff();
            return Err(Error::InvalidData);
        }
        Ok(())
    }

    /// Estimation of current envelope (14496-3 sp04 p218).
    fn env_estimate(&mut self, ch: usize) {
        let kx1 = self.kx[1];
        let interpol = self.bs_interpol_freq != 0;
        let d = &mut self.data[ch];

        if interpol {
            for e in 0..d.bs_num_env {
                let recip_env_size = 0.5 / (d.t_env[e + 1] - d.t_env[e]) as f32;
                let ilb = d.t_env[e] as usize * 2 + ENVELOPE_ADJUSTMENT_OFFSET;
                let iub = d.t_env[e + 1] as usize * 2 + ENVELOPE_ADJUSTMENT_OFFSET;
                if ilb >= 40 {
                    return;
                }
                for m in 0..self.m[1] as usize {
                    let sum = sum_square(&self.x_high[m + kx1 as usize][ilb..], iub - ilb);
                    self.e_curr[e][m] = sum * recip_env_size;
                }
            }
        } else {
            for e in 0..d.bs_num_env {
                let env_size = 2 * (d.t_env[e + 1] - d.t_env[e]) as usize;
                let ilb = d.t_env[e] as usize * 2 + ENVELOPE_ADJUSTMENT_OFFSET;
                let iub = d.t_env[e + 1] as usize * 2 + ENVELOPE_ADJUSTMENT_OFFSET;
                let table: &[i32] = if d.bs_freq_res[e + 1] != 0 {
                    &self.f_tablehigh
                } else {
                    &self.f_tablelow
                };
                if ilb >= 40 {
                    return;
                }
                for p in 0..self.n[d.bs_freq_res[e + 1] as usize] as usize {
                    let mut sum = 0.0f32;
                    let den = env_size * (table[p + 1] - table[p]) as usize;
                    for k in table[p]..table[p + 1] {
                        sum += sum_square(&self.x_high[k as usize][ilb..], iub - ilb);
                    }
                    sum /= den as f32;
                    for k in table[p]..table[p + 1] {
                        self.e_curr[e][(k - kx1) as usize] = sum;
                    }
                }
            }
        }
    }

    /// Calculation of levels of additional HF signal components and gain.
    fn gain_calc(&mut self, ch: usize) {
        // Max gain limits: -3 dB, 0 dB, 3 dB, inf dB (limiter off).
        const LIMGAIN: [f32; 4] = [0.70795, 1.0, 1.41254, 10000000000.0];
        let e_a = self.data[ch].e_a;
        let s_indexmapped = &self.data[ch].s_indexmapped;
        let limgain = LIMGAIN[self.bs_limiter_gains as usize];

        for e in 0..self.data[ch].bs_num_env {
            let delta = i32::from(!(e as i32 == e_a[1] || e as i32 == e_a[0]));
            for k in 0..self.n_lim as usize {
                let lo = (self.f_tablelim[k] - self.kx[1]) as usize;
                let hi = (self.f_tablelim[k + 1] - self.kx[1]) as usize;
                let mut sum = [0.0f32; 2];
                for m in lo..hi {
                    let temp = self.e_origmapped[e][m] / (1.0 + self.q_mapped[e][m]);
                    self.q_m[e][m] = (temp * self.q_mapped[e][m]).sqrt();
                    self.s_m[e][m] = (temp * s_indexmapped[e + 1][m] as f32).sqrt();
                    self.gain[e][m] = if self.s_mapped[e][m] == 0 {
                        (self.e_origmapped[e][m]
                            / ((1.0 + self.e_curr[e][m])
                                * (1.0 + self.q_mapped[e][m] * delta as f32)))
                            .sqrt()
                    } else {
                        (self.e_origmapped[e][m] * self.q_mapped[e][m]
                            / ((1.0 + self.e_curr[e][m]) * (1.0 + self.q_mapped[e][m])))
                            .sqrt()
                    };
                    self.gain[e][m] += f32::MIN_POSITIVE;
                }
                for m in lo..hi {
                    sum[0] += self.e_origmapped[e][m];
                    sum[1] += self.e_curr[e][m];
                }
                let mut gain_max =
                    limgain * ((f32::EPSILON + sum[0]) / (f32::EPSILON + sum[1])).sqrt();
                gain_max = gain_max.min(100000.0);
                for m in lo..hi {
                    let q_m_max = self.q_m[e][m] * gain_max / self.gain[e][m];
                    self.q_m[e][m] = self.q_m[e][m].min(q_m_max);
                    self.gain[e][m] = self.gain[e][m].min(gain_max);
                }
                sum[0] = 0.0;
                sum[1] = 0.0;
                for m in lo..hi {
                    sum[0] += self.e_origmapped[e][m];
                    sum[1] += self.e_curr[e][m] * self.gain[e][m] * self.gain[e][m]
                        + self.s_m[e][m] * self.s_m[e][m]
                        + if delta != 0 && self.s_m[e][m] == 0.0 {
                            self.q_m[e][m] * self.q_m[e][m]
                        } else {
                            0.0
                        };
                }
                let mut gain_boost = ((f32::EPSILON + sum[0]) / (f32::EPSILON + sum[1])).sqrt();
                gain_boost = gain_boost.min(1.584_893_2);
                for m in lo..hi {
                    self.gain[e][m] *= gain_boost;
                    self.q_m[e][m] *= gain_boost;
                    self.s_m[e][m] *= gain_boost;
                }
            }
        }
    }

    /// Assembling HF Signals (14496-3 sp04 p220).
    fn hf_assemble(&mut self, ch: usize) {
        const H_SMOOTH: [f32; 5] = [
            0.333_333_34,
            0.301_502_82,
            0.218_169_5,
            0.115_163_83,
            0.031_830_5,
        ];
        let h_sl = if self.bs_smoothing_mode == 0 { 4 } else { 0 };
        let kx = self.kx[1] as usize;
        let m_max = self.m[1] as usize;
        let reset = self.reset;
        let d = &mut self.data[ch];
        let ypos = d.ypos;
        let mut indexnoise = d.f_indexnoise;
        let mut indexsine = d.f_indexsine;

        if reset {
            for i in 0..h_sl {
                let dst = i + 2 * d.t_env[0] as usize;
                d.g_temp[dst][..m_max].copy_from_slice(&self.gain[0][..m_max]);
                d.q_temp[dst][..m_max].copy_from_slice(&self.q_m[0][..m_max]);
            }
        } else if h_sl != 0 {
            for i in 0..4 {
                let dst = i + 2 * d.t_env[0] as usize;
                let src = i + 2 * d.t_env_num_env_old as usize;
                let g = d.g_temp[src];
                d.g_temp[dst] = g;
                let q = d.q_temp[src];
                d.q_temp[dst] = q;
            }
        }

        for e in 0..d.bs_num_env {
            for i in 2 * d.t_env[e] as usize..2 * d.t_env[e + 1] as usize {
                d.g_temp[h_sl + i] = self.gain[e];
                d.q_temp[h_sl + i] = self.q_m[e];
            }
        }

        let e_a = d.e_a;
        for e in 0..d.bs_num_env {
            for i in 2 * d.t_env[e] as usize..2 * d.t_env[e + 1] as usize {
                let mut g_filt_tab = [0.0f32; 48];
                let mut q_filt_tab = [0.0f32; 48];
                let (g_filt, q_filt): (&[f32], &[f32]) =
                    if h_sl != 0 && e as i32 != e_a[0] && e as i32 != e_a[1] {
                        let idx1 = i + h_sl;
                        for m in 0..m_max {
                            let mut g = 0.0f32;
                            let mut q = 0.0f32;
                            for j in 0..=h_sl {
                                g += d.g_temp[idx1 - j][m] * H_SMOOTH[j];
                                q += d.q_temp[idx1 - j][m] * H_SMOOTH[j];
                            }
                            g_filt_tab[m] = g;
                            q_filt_tab[m] = q;
                        }
                        (&g_filt_tab[..m_max], &q_filt_tab[..m_max])
                    } else {
                        (&d.g_temp[i + h_sl][..m_max], &d.q_temp[i][..m_max])
                    };

                let y = &mut d.y[ypos][i];
                for m in 0..m_max {
                    let xh = &self.x_high[kx + m][i + ENVELOPE_ADJUSTMENT_OFFSET];
                    y[2 * (kx + m)] = xh[0] * g_filt[m];
                    y[2 * (kx + m) + 1] = xh[1] * g_filt[m];
                }

                if e as i32 != e_a[0] && e as i32 != e_a[1] {
                    hf_apply_noise(
                        &mut d.y[ypos][i][2 * kx..],
                        &self.s_m[e],
                        q_filt,
                        indexnoise,
                        kx,
                        m_max,
                        indexsine,
                    );
                } else {
                    let idx = indexsine & 1;
                    let a = 1 - ((indexsine + (kx & 1)) & 2) as i32;
                    let b = (a ^ (-(idx as i32))) + idx as i32;
                    let out = &mut d.y[ypos][i][2 * kx + idx..];
                    let inp = &self.s_m[e];
                    let mut m = 0usize;
                    while m + 1 < m_max {
                        out[2 * m] += inp[m] * a as f32;
                        out[2 * m + 2] += inp[m + 1] * b as f32;
                        m += 2;
                    }
                    if m_max & 1 != 0 {
                        out[2 * m] += inp[m] * a as f32;
                    }
                }
                indexnoise = (indexnoise + m_max) & 0x1ff;
                indexsine = (indexsine + 1) & 3;
            }
        }

        d.f_indexnoise = indexnoise;
        d.f_indexsine = indexsine;
    }

    /// `sbr_x_gen`: assemble the reconstructed QMF signal for channel `ch`.
    fn x_gen(&mut self, ch: usize) {
        let i_f = NUM_TIME_SLOTS * 2;
        let i_temp = (2 * self.data[ch].t_env_num_env_old as usize).saturating_sub(i_f);
        for k in 0..64 {
            for i in 0..38 {
                self.x[ch][0][i][k] = 0.0;
                self.x[ch][1][i][k] = 0.0;
            }
        }
        let y0 = 1 - self.data[ch].ypos;
        let y1 = self.data[ch].ypos;
        for k in 0..self.kx[0] as usize {
            for i in 0..i_temp {
                self.x[ch][0][i][k] = self.x_low[k][i + ENVELOPE_ADJUSTMENT_OFFSET][0];
                self.x[ch][1][i][k] = self.x_low[k][i + ENVELOPE_ADJUSTMENT_OFFSET][1];
            }
        }
        for k in self.kx[0] as usize..(self.kx[0] + self.m[0]) as usize {
            for i in 0..i_temp {
                self.x[ch][0][i][k] = self.data[ch].y[y0][i + i_f][2 * k];
                self.x[ch][1][i][k] = self.data[ch].y[y0][i + i_f][2 * k + 1];
            }
        }
        for k in 0..self.kx[1] as usize {
            for i in i_temp..38 {
                self.x[ch][0][i][k] = self.x_low[k][i + ENVELOPE_ADJUSTMENT_OFFSET][0];
                self.x[ch][1][i][k] = self.x_low[k][i + ENVELOPE_ADJUSTMENT_OFFSET][1];
            }
        }
        for k in self.kx[1] as usize..(self.kx[1] + self.m[1]) as usize {
            for i in i_temp..i_f {
                self.x[ch][0][i][k] = self.data[ch].y[y1][i][2 * k];
                self.x[ch][1][i][k] = self.data[ch].y[y1][i][2 * k + 1];
            }
        }
    }

    /// Analysis QMF bank (14496-3 sp04 p206).
    fn qmf_analysis(&mut self, ch: usize, input: &[f32; 1024]) {
        let buf_idx = self.data[ch].ypos;
        let x = &mut self.data[ch].analysis_filterbank_samples;
        let z = &mut self.qmf_filter_scratch;
        let w = &mut self.data[ch].w[buf_idx];

        x.copy_within(1024..1024 + 288, 0);
        x[288..1312].copy_from_slice(input);

        let mut xoff = 0usize;
        for slot in w.iter_mut() {
            for j in 0..320 {
                z[j] = SBR_QMF_WINDOW_DS[j] * x[xoff + 319 - j];
            }
            for k in 0..64 {
                z[k] = z[k] + z[k + 64] + z[k + 128] + z[k + 192] + z[k + 256];
            }
            qmf_pre_shuffle(z);
            let mut src = [0.0f32; 64];
            src.copy_from_slice(&z[64..128]);
            imdct_scaled(&src, &mut z[..64], 65536.0);
            qmf_post_shuffle(slot, &z[..64]);
            xoff += 32;
        }
    }

    /// Synthesis QMF bank (14496-3 sp04 p206).
    fn qmf_synthesis(
        x: &mut [[[f32; 64]; 38]; 2],
        output: &mut [f32],
        mdct_buf: &mut [[f32; 64]; 2],
        v0: &mut [f32; SBR_SYNTHESIS_BUF_SIZE],
        v_off: &mut i32,
        downsampled: bool,
    ) {
        let window: &[f32] = if downsampled {
            &SBR_QMF_WINDOW_DS
        } else {
            &SBR_QMF_WINDOW_US
        };
        let div = usize::from(downsampled);
        let step = 128 >> div;
        let mut out_off = 0usize;

        for i in 0..NUM_TIME_SLOTS * 2 {
            if (*v_off as usize) < step {
                let saved_samples = (1280 - 128) >> div;
                v0.copy_within(0..saved_samples, SBR_SYNTHESIS_BUF_SIZE - saved_samples);
                *v_off = (SBR_SYNTHESIS_BUF_SIZE - saved_samples - step) as i32;
            } else {
                *v_off -= step as i32;
            }
            let voff = *v_off as usize;
            let v = &mut v0[voff..];

            if downsampled {
                for n in 0..32 {
                    x[0][i][n] = -x[0][i][n];
                    x[0][i][32 + n] = x[1][i][31 - n];
                }
                imdct_scaled(&x[0][i], &mut mdct_buf[0], -1.0 / (64.0 * 32768.0));
                qmf_deint_neg(v, &mdct_buf[0]);
            } else {
                neg_odd_64(&mut x[1][i]);
                imdct_scaled(&x[0][i], &mut mdct_buf[0], -1.0 / (64.0 * 32768.0));
                imdct_scaled(&x[1][i], &mut mdct_buf[1], -1.0 / (64.0 * 32768.0));
                qmf_deint_bfly(v, &mdct_buf[1], &mdct_buf[0]);
            }

            const V_OFF: [usize; 10] = [0, 192, 256, 448, 512, 704, 768, 960, 1024, 1216];
            const W_OFF: [usize; 10] = [0, 64, 128, 192, 256, 320, 384, 448, 512, 576];
            for j in 0..(64 >> div) {
                output[out_off + j] = v[(V_OFF[0] >> div) + j] * window[(W_OFF[0] >> div) + j];
            }
            for seg in 1..10 {
                for j in 0..(64 >> div) {
                    output[out_off + j] +=
                        v[(V_OFF[seg] >> div) + j] * window[(W_OFF[seg] >> div) + j];
                }
            }
            out_off += 64 >> div;
        }
    }

    /// Apply one SBR element to one AAC element (`ff_aac_sbr_apply`).
    ///
    /// `core` holds the 1024 time samples of each channel from the AAC core;
    /// `out` receives 2048 (or 1024 when downsampled) upsampled samples.
    /// `core` and `out` must have one entry per channel of the element.
    /// Returns the number of samples written per channel.
    pub fn apply(
        &mut self,
        id_aac: u8,
        core: &mut [&mut [f32; 1024]],
        out: &mut [&mut [f32]],
        downsampled: bool,
        ps_enabled: bool,
    ) -> usize {
        let nch = if id_aac == TYPE_CPE { 2 } else { 1 };
        if id_aac != self.id_aac {
            self.turnoff();
        }
        if self.start && !self.ready_for_dequant {
            self.turnoff();
        }

        if !self.kx_and_m_pushed {
            self.kx[0] = self.kx[1];
            self.m[0] = self.m[1];
        } else {
            self.kx_and_m_pushed = false;
        }

        if self.start {
            self.dequant(id_aac);
            self.ready_for_dequant = false;
        }

        for ch in 0..nch {
            self.qmf_analysis(ch, &*core[ch]);
            self.lf_gen(ch);
            self.data[ch].ypos ^= 1;
            if self.start {
                self.hf_inverse_filter();
                self.chirp(ch);
                debug_assert!(self.data[ch].bs_num_env > 0);
                self.hf_gen(ch);
                if self.mapping(ch).is_ok() {
                    self.env_estimate(ch);
                    self.gain_calc(ch);
                    self.hf_assemble(ch);
                }
            }
            self.x_gen(ch);
        }

        // Parametric Stereo: the mono QMF signal in X[0] becomes L/R.  When
        // PS has not started yet the C decoder just duplicates the mono
        // channel and still outputs two channels.
        let mut out_nch = nch;
        if id_aac == TYPE_SCE && ps_enabled {
            if self.ps.started() {
                let top = self.kx[1] + self.m[1];
                let (x0, x1) = self.x.split_at_mut(1);
                self.ps.apply(&mut x0[0], &mut x1[0], top);
            } else {
                let mono = self.x[0];
                self.x[1] = mono;
            }
            out_nch = 2;
        }

        for ch in 0..out_nch {
            let mut mdct_buf = [[0.0f32; 64]; 2];
            Self::qmf_synthesis(
                &mut self.x[ch],
                &mut *out[ch],
                &mut mdct_buf,
                &mut self.data[ch].synthesis_filterbank_samples,
                &mut self.data[ch].synthesis_filterbank_samples_offset,
                downsampled,
            );
        }

        if downsampled { 1024 } else { 2048 }
    }

    /// Generate the subband filtered lowband (`sbr_lf_gen`).
    fn lf_gen(&mut self, ch: usize) {
        let i_f = NUM_TIME_SLOTS * 2;
        let buf_idx = self.data[ch].ypos;
        let kx1 = self.kx[1] as usize;
        let kx0 = self.kx[0] as usize;

        self.x_low.fill([[0.0; 2]; 40]);
        for k in 0..kx1 {
            for i in T_HF_GEN..i_f + T_HF_GEN {
                self.x_low[k][i][0] = self.data[ch].w[buf_idx][i - T_HF_GEN][2 * k];
                self.x_low[k][i][1] = self.data[ch].w[buf_idx][i - T_HF_GEN][2 * k + 1];
            }
        }
        let buf_idx = 1 - buf_idx;
        for k in 0..kx0 {
            for i in 0..T_HF_GEN {
                self.x_low[k][i][0] = self.data[ch].w[buf_idx][i + i_f - T_HF_GEN][2 * k];
                self.x_low[k][i][1] = self.data[ch].w[buf_idx][i + i_f - T_HF_GEN][2 * k + 1];
            }
        }
    }
}

/// `make_bands` from `aacsbr.c`.
fn make_bands(bands: &mut [i16], start: i32, stop: i32, num_bands: i32) {
    let base = (stop as f32 / start as f32).powf(1.0 / num_bands as f32);
    let mut prod = start as f32;
    let mut previous = start;
    for b in bands.iter_mut().take(num_bands as usize - 1) {
        prod *= base;
        let present = prod.round_ties_even() as i32;
        *b = (present - previous) as i16;
        previous = present;
    }
    bands[num_bands as usize - 1] = (stop - previous) as i16;
}

fn array_min_int16(array: &[i16]) -> i16 {
    *array.iter().min().unwrap()
}

fn in_table(table: &[i32], last_el: usize, needle: i32) -> bool {
    table[..=last_el].contains(&needle)
}

/// `exp2fi`: 2^x for integer x, correctly rounded.
fn exp2fi(x: i32) -> f32 {
    if (-126..=128).contains(&x) {
        f32::from_bits(((x + 127) as u32) << 23)
    } else if x > 128 {
        f32::INFINITY
    } else if x > -150 {
        f32::from_bits(1u32 << (x + 149))
    } else {
        0.0
    }
}

fn flip_sign(v: f32) -> f32 {
    f32::from_bits(v.to_bits() ^ 0x8000_0000)
}

/// `sbr_autocorrelate_c`.
fn autocorrelate(x: &[[f32; 2]; 40]) -> [[[f32; 2]; 2]; 3] {
    let mut phi = [[[0.0f32; 2]; 2]; 3];
    let mut real_sum2 = x[0][0] * x[2][0] + x[0][1] * x[2][1];
    let mut imag_sum2 = x[0][0] * x[2][1] - x[0][1] * x[2][0];
    let (mut real_sum1, mut imag_sum1, mut real_sum0) = (0.0f32, 0.0f32, 0.0f32);
    for i in 1..38 {
        real_sum0 += x[i][0] * x[i][0] + x[i][1] * x[i][1];
        real_sum1 += x[i][0] * x[i + 1][0] + x[i][1] * x[i + 1][1];
        imag_sum1 += x[i][0] * x[i + 1][1] - x[i][1] * x[i + 1][0];
        real_sum2 += x[i][0] * x[i + 2][0] + x[i][1] * x[i + 2][1];
        imag_sum2 += x[i][0] * x[i + 2][1] - x[i][1] * x[i + 2][0];
    }
    phi[0][1][0] = real_sum2;
    phi[0][1][1] = imag_sum2;
    phi[2][1][0] = real_sum0 + x[0][0] * x[0][0] + x[0][1] * x[0][1];
    phi[1][0][0] = real_sum0 + x[38][0] * x[38][0] + x[38][1] * x[38][1];
    phi[1][1][0] = real_sum1 + x[0][0] * x[1][0] + x[0][1] * x[1][1];
    phi[1][1][1] = imag_sum1 + x[0][0] * x[1][1] - x[0][1] * x[1][0];
    phi[0][0][0] = real_sum1 + x[38][0] * x[39][0] + x[38][1] * x[39][1];
    phi[0][0][1] = imag_sum1 + x[38][0] * x[39][1] - x[38][1] * x[39][0];
    phi
}

/// `sbr_hf_gen_c` on full rows (the C callers pass rows offset by
/// `ENVELOPE_ADJUSTMENT_OFFSET`; the offsets cancel here).
fn hf_gen_c(
    x_high: &mut [[f32; 2]; 40],
    x_low: &[[f32; 2]; 40],
    alpha0: [f32; 2],
    alpha1: [f32; 2],
    bw: f32,
    start: usize,
    end: usize,
) {
    let alpha = [
        alpha1[0] * bw * bw,
        alpha1[1] * bw * bw,
        alpha0[0] * bw,
        alpha0[1] * bw,
    ];
    for i in start..end {
        // The C callers pass rows offset by ENVELOPE_ADJUSTMENT_OFFSET and
        // index `i - 2 ..= i`; on full rows that is `i + 2` out and `i ..= i + 2`
        // in.
        x_high[i + 2][0] = x_low[i][0] * alpha[0] - x_low[i][1] * alpha[1]
            + x_low[i + 1][0] * alpha[2]
            - x_low[i + 1][1] * alpha[3]
            + x_low[i + 2][0];
        x_high[i + 2][1] = x_low[i][1] * alpha[0]
            + x_low[i][0] * alpha[1]
            + x_low[i + 1][1] * alpha[2]
            + x_low[i + 1][0] * alpha[3]
            + x_low[i + 2][1];
    }
}

/// `sbr_sum_square_c`.
fn sum_square(x: &[[f32; 2]], n: usize) -> f32 {
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut i = 0;
    while i < n {
        sum0 += x[i][0] * x[i][0];
        sum1 += x[i][1] * x[i][1];
        sum0 += x[i + 1][0] * x[i + 1][0];
        sum1 += x[i + 1][1] * x[i + 1][1];
        i += 2;
    }
    sum0 + sum1
}

/// `sbr_qmf_pre_shuffle_c` over `z[0..128]`.
fn qmf_pre_shuffle(z: &mut [f32; 320]) {
    z[64] = z[0];
    z[65] = z[1];
    let mut k = 1;
    while k < 31 {
        z[64 + 2 * k] = flip_sign(z[64 - k]);
        z[64 + 2 * k + 1] = z[k + 1];
        z[64 + 2 * k + 2] = flip_sign(z[63 - k]);
        z[64 + 2 * k + 3] = z[k + 2];
        k += 2;
    }
    z[64 + 2 * 31] = flip_sign(z[64 - 31]);
    z[64 + 2 * 31 + 1] = z[31 + 1];
}

/// `sbr_qmf_post_shuffle_c`.
fn qmf_post_shuffle(w: &mut [f32; 64], z: &[f32]) {
    let mut k = 0;
    while k < 32 {
        w[2 * k] = flip_sign(z[63 - k]);
        w[2 * k + 1] = z[k];
        w[2 * k + 2] = flip_sign(z[62 - k]);
        w[2 * k + 3] = z[k + 1];
        k += 2;
    }
}

/// `sbr_neg_odd_64_c`.
fn neg_odd_64(x: &mut [f32; 64]) {
    let mut i = 1;
    while i < 64 {
        x[i] = flip_sign(x[i]);
        x[i + 2] = flip_sign(x[i + 2]);
        i += 4;
    }
}

/// `sbr_qmf_deint_bfly_c`.
fn qmf_deint_bfly(v: &mut [f32], src0: &[f32; 64], src1: &[f32; 64]) {
    for i in 0..64 {
        v[i] = src0[i] - src1[63 - i];
        v[127 - i] = src0[i] + src1[63 - i];
    }
}

/// `sbr_qmf_deint_neg_c`.
fn qmf_deint_neg(v: &mut [f32], src: &[f32; 64]) {
    for i in 0..32 {
        v[i] = src[63 - 2 * i];
        v[63 - i] = flip_sign(src[63 - 2 * i - 1]);
    }
}

/// `sbr_hf_apply_noise`, one of the four `phi_sign` variants.
fn hf_apply_noise(
    y: &mut [f32],
    s_m: &[f32],
    q_filt: &[f32],
    noise: usize,
    kx: usize,
    m_max: usize,
    variant: usize,
) {
    let phi_sign0 = match variant {
        0 => 1.0,
        1 => 0.0,
        2 => -1.0,
        _ => 0.0,
    };
    let base = 1.0 - 2.0 * (kx & 1) as f32;
    let mut phi_sign1 = match variant {
        0 => 0.0,
        1 => base,
        2 => 0.0,
        _ => -base,
    };
    let mut noise = noise;
    for m in 0..m_max {
        let mut y0 = y[2 * m];
        let mut y1 = y[2 * m + 1];
        noise = (noise + 1) & 0x1ff;
        if s_m[m] != 0.0 {
            y0 += s_m[m] * phi_sign0;
            y1 += s_m[m] * phi_sign1;
        } else {
            y0 += q_filt[m] * SBR_NOISE_TABLE[noise][0];
            y1 += q_filt[m] * SBR_NOISE_TABLE[noise][1];
        }
        y[2 * m] = y0;
        y[2 * m + 1] = y1;
        phi_sign1 = -phi_sign1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp2fi_is_exact_power_of_two() {
        assert_eq!(exp2fi(0), 1.0);
        assert_eq!(exp2fi(1), 2.0);
        assert_eq!(exp2fi(6), 64.0);
        assert_eq!(exp2fi(-1), 0.5);
        assert_eq!(exp2fi(128), f32::from_bits(255 << 23));
        assert_eq!(exp2fi(129), f32::INFINITY);
        assert_eq!(exp2fi(-126), f32::from_bits(1 << 23));
        assert_eq!(exp2fi(-149), f32::from_bits(1));
        assert_eq!(exp2fi(-150), 0.0);
    }

    #[test]
    fn make_bands_spans_the_interval() {
        let mut bands = [0i16; 13];
        make_bands(&mut bands, 8, 64, 13);
        assert_eq!(bands.iter().map(|&b| b as i32).sum::<i32>(), 64 - 8);
        assert!(bands.iter().all(|&b| b > 0));
    }

    #[test]
    fn band_tables_are_consistent() {
        let mut sbr = Sbr::new();
        sbr.sample_rate = 44100;
        sbr.spectrum_params = SpectrumParameters {
            bs_start_freq: 15,
            bs_stop_freq: 10,
            bs_xover_band: 0,
            bs_freq_scale: 1,
            bs_alter_scale: 1,
            bs_noise_bands: 3,
        };
        sbr.make_f_master().expect("master table");
        sbr.make_f_derived().expect("derived tables");

        assert_eq!(sbr.f_master[0], sbr.k[0]);
        assert!(
            sbr.f_master[..=sbr.n_master as usize]
                .windows(2)
                .all(|w| w[0] < w[1])
        );
        assert_eq!(sbr.n[1], sbr.n_master);
        assert_eq!(sbr.kx[1], sbr.f_tablehigh[0]);
        assert_eq!(
            sbr.m[1],
            sbr.f_tablehigh[sbr.n[1] as usize] - sbr.f_tablehigh[0]
        );
        assert!(sbr.kx[1] > 0 && sbr.kx[1] + sbr.m[1] <= 64);
        assert!((1..=5).contains(&sbr.n_q));
        assert!(sbr.num_patches >= 1 && sbr.num_patches <= 6);
        let patch_sum: i32 = sbr.patch_num_subbands[..sbr.num_patches].iter().sum();
        assert!(patch_sum > 0 && patch_sum <= sbr.m[1]);
        assert!((1..=29).contains(&sbr.n_lim));
    }

    #[test]
    fn dequant_matches_exp2_scaling() {
        let mut sbr = Sbr::new();
        sbr.n = [6, 12];
        sbr.n_q = 1;
        sbr.data[0].bs_num_env = 1;
        sbr.data[0].bs_num_noise = 1;
        sbr.data[0].bs_freq_res[1] = 1;
        sbr.data[0].bs_amp_res = 1;
        sbr.data[0].env_facs_q[1] = [3; 48];
        sbr.data[0].noise_facs_q[1][0] = 2;
        sbr.dequant(TYPE_SCE);
        for k in 0..12 {
            assert_eq!(sbr.data[0].env_facs[1][k], exp2fi(3 + 6));
        }
        assert_eq!(sbr.data[0].noise_facs[1][0], exp2fi(NOISE_FLOOR_OFFSET - 2));

        // amp_res = 0 uses half the exponent plus a sqrt(2) factor.
        sbr.data[0].bs_amp_res = 0;
        sbr.data[0].env_facs_q[1] = [3; 48];
        sbr.dequant(TYPE_SCE);
        let want = (exp2fi((3 >> 1) + 6) as f64 * std::f64::consts::SQRT_2) as f32;
        assert_eq!(sbr.data[0].env_facs[1][0], want);
    }

    #[test]
    fn sbr_huffman_tables_decode_their_own_codes() {
        for (offset, entries) in SBR_HUFFMAN {
            let vlc = SbrVlc::new(offset, entries);
            let mut by_len: Vec<Vec<(u32, i32)>> = vec![Vec::new(); 32];
            let mut code = 0u64;
            for &(sym, len) in entries {
                if len == 0 {
                    continue;
                }
                by_len[len as usize].push(((code >> (32 - len as usize)) as u32, sym + offset));
                code += 1u64 << (32 - len as usize);
            }
            for (len, bucket) in by_len.iter().enumerate() {
                for &(c, sym) in bucket {
                    let bits: Vec<u8> = (0..len).rev().map(|i| ((c >> i) & 1) as u8).collect();
                    let mut bytes = vec![0u8; bits.len().div_ceil(8)];
                    for (i, b) in bits.iter().enumerate() {
                        bytes[i / 8] |= b << (7 - i % 8);
                    }
                    let mut br = BitReader::new(&bytes);
                    assert_eq!(vlc.decode(&mut br), Some(sym), "len {len} code {c}");
                }
            }
        }
    }

    #[test]
    fn qmf_analysis_synthesis_preserves_energy() {
        // Drive a 1 kHz sine through the analysis/synthesis QMF pair in pure
        // upsampling mode; after the state warms up one frame must preserve
        // the signal energy (the QMF banks are near perfect reconstruction).
        let mut sbr = Sbr::new();
        sbr.sample_rate = 44100;
        sbr.start = false;

        let mut core = [0.0f32; 1024];
        let mut out = [0.0f32; 2048];
        let freq = 1000.0f32;
        let mut phase = 0.0f32;
        let mut out_energy = 0.0f32;
        for frame in 0..6 {
            let mut in_energy = 0.0f32;
            for v in core.iter_mut() {
                *v = (phase).sin() * 0.5;
                phase += 2.0 * std::f32::consts::PI * freq / 22050.0;
                in_energy += *v * *v;
            }
            let mut core_copy = core;
            let n = {
                let mut c = [&mut core_copy];
                let mut o = [&mut out[..]];
                sbr.apply(TYPE_SCE, &mut c, &mut o, false, false)
            };
            assert_eq!(n, 2048);
            if frame == 5 {
                out_energy = out.iter().map(|v| v * v).sum();
            }
            assert!(in_energy > 0.0);
        }
        // 2x upsampling keeps total energy in the same ballpark.
        let ratio_db = 10.0 * (out_energy / (0.5 * 0.5 * 0.5 * 2048.0)).log10();
        assert!(
            ratio_db.abs() < 6.0,
            "energy ratio {ratio_db} dB out of range"
        );
        assert!(out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn qmf_analysis_impulse_matches_ffmpeg() {
        // Ground truth from FFmpeg's C QMF (libavcodec/aacsbr_template.c
        // sbr_qmf_analysis) on an impulse: x[127] = 1, everything else zero.
        // W[buf_idx][slot] of the first call, slot 0, dumped from ffmpeg_g.
        let mut sbr = Sbr::new();
        sbr.data[0].analysis_filterbank_samples[1024 + 127] = 1.0;
        sbr.qmf_analysis(0, &[0.0; 1024]);

        #[rustfmt::skip]
        let golden: [f32; 64] = [
        f32::from_bits(0xc6b8e645), f32::from_bits(0x43913a1d), f32::from_bits(0xc6b8c9c2), f32::from_bits(0x4459cbfa),
        f32::from_bits(0xc6b890bf), f32::from_bits(0x44b56ca7), f32::from_bits(0xc6b83b47), f32::from_bits(0x44fdd758),
        f32::from_bits(0xc6b7c967), f32::from_bits(0x45230d72), f32::from_bits(0xc6b73b2f), f32::from_bits(0x45471613),
        f32::from_bits(0xc6b690b5), f32::from_bits(0x456b0001), f32::from_bits(0xc6b5ca16), f32::from_bits(0x458762d8),
        f32::from_bits(0xc6b4e76c), f32::from_bits(0x459930d1), f32::from_bits(0xc6b3e8df), f32::from_bits(0x45aae729),
        f32::from_bits(0xc6b2ce91), f32::from_bits(0x45bc8327), f32::from_bits(0xc6b198b3), f32::from_bits(0x45ce0212),
        f32::from_bits(0xc6b04771), f32::from_bits(0x45df613b), f32::from_bits(0xc6aedb00), f32::from_bits(0x45f09df0),
        f32::from_bits(0xc6ad5399), f32::from_bits(0x4600dac5), f32::from_bits(0xc6abb177), f32::from_bits(0x460952b4),
        f32::from_bits(0xc6a9f4dc), f32::from_bits(0x4611b575), f32::from_bits(0xc6a81e0b), f32::from_bits(0x461a01be),
        f32::from_bits(0xc6a62d4d), f32::from_bits(0x46223648), f32::from_bits(0xc6a422f0), f32::from_bits(0x462a51cf),
        f32::from_bits(0xc6a1ff42), f32::from_bits(0x46325312), f32::from_bits(0xc69fc29a), f32::from_bits(0x463a38d5),
        f32::from_bits(0xc69d6d4f), f32::from_bits(0x464201e1), f32::from_bits(0xc69affbe), f32::from_bits(0x4649ad01),
        f32::from_bits(0xc6987a46), f32::from_bits(0x46513909), f32::from_bits(0xc695dd49), f32::from_bits(0x4658a4cd),
        f32::from_bits(0xc6932932), f32::from_bits(0x465fef28), f32::from_bits(0xc6905e68), f32::from_bits(0x466716fd),
        f32::from_bits(0xc68d7d5c), f32::from_bits(0x466e1b2e), f32::from_bits(0xc68a867e), f32::from_bits(0x4674faa8),
        f32::from_bits(0xc6877a44), f32::from_bits(0x467bb45a), f32::from_bits(0xc6845925), f32::from_bits(0x4681239e),
        ];
        let mut err = 0.0f64;
        let mut sig = 0.0f64;
        for (q, (&got, &want)) in sbr.data[0].w[0][0].iter().zip(&golden).enumerate() {
            let want = want as f64;
            let got = got as f64;
            err += (got - want) * (got - want);
            sig += want * want;
            assert!(
                (got - want).abs() <= 1e-3 * want.abs().max(1.0),
                "band {q}: got {got} want {want}"
            );
        }
        let snr = 10.0 * (sig / err).log10();
        assert!(snr > 80.0, "QMF impulse SNR {snr:.1} dB");
    }

    #[test]
    fn qmf_windows_match_ffmpeg() {
        // FFmpeg writes four of these entries as -Q31(...): losing the outer
        // minus was the HE-AAC error floor (21.7 dB before the fix).
        // -0.3611589903 and -0.0132718220 as f32.
        assert_eq!(SBR_QMF_WINDOW_DS[192].to_bits(), 0xbeb8e9d5);
        assert_eq!(SBR_QMF_WINDOW_DS[256].to_bits(), 0xbc59720e);
        assert_eq!(SBR_QMF_WINDOW_US[384].to_bits(), 0xbeb8e9d5);
        assert_eq!(SBR_QMF_WINDOW_US[512].to_bits(), 0xbc59720e);

        // FNV-1a over all f32 bit patterns, starting from 0; expected values
        // computed from libavcodec/aacsbrdata.h.
        fn fnv(vals: &[f32]) -> u32 {
            vals.iter()
                .fold(0u32, |h, v| h.wrapping_mul(16777619) ^ v.to_bits())
        }
        assert_eq!(fnv(&SBR_QMF_WINDOW_DS), 0xce3f146c);
        assert_eq!(fnv(&SBR_QMF_WINDOW_US), 0xc3294fec);
    }

    fn qmf_test_input(core: &mut [f32; 1024]) {
        for (i, v) in core.iter_mut().enumerate() {
            *v = ((i * 7 % 101) as f32 / 101.0 - 0.5) * 0.5;
        }
    }

    /// With PS enabled but not started, the mono channel is duplicated and
    /// two channels are synthesised.
    #[test]
    fn ps_enabled_duplicates_mono_until_ps_starts() {
        let mut sbr = Sbr::new();
        sbr.sample_rate = 44100;
        sbr.start = false;

        let mut core = [0.0f32; 1024];
        qmf_test_input(&mut core);
        let mut out0 = [0.0f32; 2048];
        let mut out1 = [0.0f32; 2048];
        {
            let mut c = [&mut core];
            let mut o = [&mut out0[..], &mut out1[..]];
            sbr.apply(TYPE_SCE, &mut c, &mut o, false, true);
        }
        assert_eq!(out0, out1);
        assert!(out0.iter().all(|v| v.is_finite()));
    }

    /// A PS payload with zero iid/icc yields h11 = h12 = 1 and h21 = h22 = 0,
    /// so both output channels stay equal after the full PS pipeline.
    #[test]
    fn ps_started_zero_params_keeps_channels_equal() {
        let mut sbr = Sbr::new();
        sbr.sample_rate = 44100;
        sbr.start = false;

        // header=1, enable_iid=1, iid_mode=2 (34 bands), enable_icc=0,
        // enable_ext=0, frame_class=0, num_env_idx=1, dt=0, 34 zero deltas
        // (huff_iid_df0 symbol 14 is the one-bit code 0).
        let mut bits: Vec<u8> = vec![1, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0];
        bits.extend_from_slice(&[0; 34]);
        let mut payload = [0u8; 6];
        for (i, &bit) in bits.iter().enumerate() {
            payload[i / 8] |= bit << (7 - i % 8);
        }
        let mut br = BitReader::new(&payload);
        let consumed = sbr.ps.read_data(&mut br, 45);
        assert_eq!(consumed, 45);
        assert!(sbr.ps.started());

        let mut core = [0.0f32; 1024];
        qmf_test_input(&mut core);
        let mut out0 = [0.0f32; 2048];
        let mut out1 = [0.0f32; 2048];
        {
            let mut c = [&mut core];
            let mut o = [&mut out0[..], &mut out1[..]];
            sbr.apply(TYPE_SCE, &mut c, &mut o, false, true);
        }
        assert_eq!(out0, out1);
        assert!(out0.iter().all(|v| v.is_finite()));
    }
}
