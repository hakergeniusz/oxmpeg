//! MPEG-4 Parametric Stereo (PS), ported from FFmpeg `libavcodec/aacps.c`,
//! `libavcodec/aacps_common.c` and `libavcodec/aacpsdsp_template.c` (float
//! paths), with the tables computed exactly as `libavcodec/aacps_tablegen.h`.
//!
//! PS turns a mono SBR signal into two channels in the QMF domain: a hybrid
//! filterbank splits the lowest QMF bands into 32/91 sub-sub-bands, a
//! decorrelator generates a diffuse copy of the mono downmix, and the stereo
//! mixer applies the iid/icc/ipd/opd parameters to produce left and right.
//!
//! Layouts follow the C reference: QMF input `L[2][38][64]` is
//! `[complex][time][band]`, sub-sub-band buffers are `[ssb][time][complex]`.

// The float tables and filter prototypes are transcribed verbatim from
// FFmpeg's table generator; their extra digits are the reference values and
// must not be truncated.
#![allow(clippy::excessive_precision)]

use std::sync::LazyLock;

use crate::bitreader::BitReader;
use crate::sbr::SbrVlc;

pub(crate) const PS_MAX_NUM_ENV: usize = 5;
pub(crate) const PS_MAX_NR_IIDICC: usize = 34;
pub(crate) const PS_MAX_SSB: usize = 91;
pub(crate) const PS_MAX_AP_BANDS: usize = 50;
pub(crate) const PS_QMF_TIME_SLOTS: usize = 32;
pub(crate) const PS_MAX_DELAY: usize = 14;
pub(crate) const PS_AP_LINKS: usize = 3;
pub(crate) const PS_MAX_AP_DELAY: usize = 5;

/// `numQMFSlots` in the C decoder: 32 QMF slots per AAC frame.
const NUM_QMF_SLOTS: usize = 32;

/// One channel of the QMF input/output: `[complex][time][band]`.
pub(crate) type PsQmfChannel = [[[f32; 64]; 38]; 2];
/// Hybrid sub-sub-band buffer: `[ssb][time][complex]`.
type PsBuf = [[[f32; 2]; PS_QMF_TIME_SLOTS]; PS_MAX_SSB];

/// Number of parameter bands addressable by the parameter index, b(k).
const NR_PAR_BANDS: [usize; 2] = [20, 34];
/// Number of bands addressable by the parameter index for ipd/opd.
const NR_IPDOPD_BANDS: [usize; 2] = [11, 17];
/// Number of sub-sub-bands, k.
const NR_BANDS: [usize; 2] = [71, 91];
/// Start band of the all-pass filter decay slope.
const DECAY_CUTOFF: [usize; 2] = [10, 32];
/// Number of all-pass filter bands.
const NR_ALLPASS_BANDS: [usize; 2] = [30, 50];
/// First stereo band using the short one sample delay.
const SHORT_DELAY_BAND: [usize; 2] = [42, 62];

/// `PSCommonContext`: parsed parameters and envelope bookkeeping.
#[derive(Clone)]
pub(crate) struct PsCommon {
    pub start: bool,
    enable_iid: bool,
    iid_quant: bool,
    nr_iid_par: usize,
    nr_ipdopd_par: usize,
    enable_icc: bool,
    icc_mode: usize,
    nr_icc_par: usize,
    enable_ext: bool,
    frame_class: bool,
    num_env_old: usize,
    num_env: usize,
    enable_ipdopd: bool,
    border_position: [i32; PS_MAX_NUM_ENV + 1],
    iid_par: [[i8; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV],
    icc_par: [[i8; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV],
    ipd_par: [[i8; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV],
    opd_par: [[i8; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV],
    is34bands: bool,
    is34bands_old: bool,
}

impl Default for PsCommon {
    fn default() -> Self {
        Self {
            start: false,
            enable_iid: false,
            iid_quant: false,
            nr_iid_par: 0,
            nr_ipdopd_par: 0,
            enable_icc: false,
            icc_mode: 0,
            nr_icc_par: 0,
            enable_ext: false,
            frame_class: false,
            num_env_old: 0,
            num_env: 0,
            enable_ipdopd: false,
            border_position: [0; PS_MAX_NUM_ENV + 1],
            iid_par: [[0; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV],
            icc_par: [[0; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV],
            ipd_par: [[0; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV],
            opd_par: [[0; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV],
            is34bands: false,
            is34bands_old: false,
        }
    }
}

/// `PSContext`: parsed parameters plus the hybrid/decorrelation/mixing state.
#[derive(Clone)]
pub(crate) struct Ps {
    pub common: PsCommon,
    in_buf: [[[f32; 2]; 44]; 5],
    delay: [[[f32; 2]; PS_QMF_TIME_SLOTS + PS_MAX_DELAY]; PS_MAX_SSB],
    ap_delay: [[[[f32; 2]; PS_QMF_TIME_SLOTS + PS_MAX_AP_DELAY]; PS_AP_LINKS]; PS_MAX_AP_BANDS],
    peak_decay_nrg: [f32; 34],
    power_smooth: [f32; 34],
    peak_decay_diff_smooth: [f32; 34],
    h11: [[[f32; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV + 1]; 2],
    h12: [[[f32; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV + 1]; 2],
    h21: [[[f32; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV + 1]; 2],
    h22: [[[f32; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV + 1]; 2],
    lbuf: PsBuf,
    rbuf: PsBuf,
    opd_hist: [i8; PS_MAX_NR_IIDICC],
    ipd_hist: [i8; PS_MAX_NR_IIDICC],
}

impl Default for Ps {
    fn default() -> Self {
        Self::new()
    }
}

impl Ps {
    pub fn new() -> Self {
        Self {
            common: PsCommon::default(),
            in_buf: [[[0.0; 2]; 44]; 5],
            delay: [[[0.0; 2]; PS_QMF_TIME_SLOTS + PS_MAX_DELAY]; PS_MAX_SSB],
            ap_delay: [[[[0.0; 2]; PS_QMF_TIME_SLOTS + PS_MAX_AP_DELAY]; PS_AP_LINKS];
                PS_MAX_AP_BANDS],
            peak_decay_nrg: [0.0; 34],
            power_smooth: [0.0; 34],
            peak_decay_diff_smooth: [0.0; 34],
            h11: [[[0.0; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV + 1]; 2],
            h12: [[[0.0; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV + 1]; 2],
            h21: [[[0.0; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV + 1]; 2],
            h22: [[[0.0; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV + 1]; 2],
            lbuf: [[[0.0; 2]; PS_QMF_TIME_SLOTS]; PS_MAX_SSB],
            rbuf: [[[0.0; 2]; PS_QMF_TIME_SLOTS]; PS_MAX_SSB],
            opd_hist: [0; PS_MAX_NR_IIDICC],
            ipd_hist: [0; PS_MAX_NR_IIDICC],
        }
    }

    /// Whether PS has seen a header (`ps->start`).
    pub fn started(&self) -> bool {
        self.common.start
    }

    /// `ff_ps_read_data`: parse one PS payload from `gb`.
    ///
    /// `bits_left` is the number of bits still available in the SBR extended
    /// data. Returns the number of bits consumed from `gb` (always advances by
    /// at most `bits_left`).
    pub fn read_data(&mut self, gb: &mut BitReader<'_>, bits_left: usize) -> usize {
        let bit_count_start = gb.bits_count();
        // Work on a copy so a parse error can rewind to the payload start.
        let mut gbc = *gb;
        let header = gbc.get_bit();
        if header {
            // enable_ps_header
            self.common.enable_iid = gbc.get_bit();
            if self.common.enable_iid {
                let iid_mode = gbc.get_bits(3) as usize;
                if iid_mode > 5 {
                    return self.read_data_err(gb, bits_left, bit_count_start);
                }
                self.common.nr_iid_par = NR_IIDICC_PAR_TAB[iid_mode];
                self.common.iid_quant = iid_mode > 2;
                self.common.nr_ipdopd_par = NR_IIDOPD_PAR_TAB[iid_mode];
            }
            self.common.enable_icc = gbc.get_bit();
            if self.common.enable_icc {
                let icc_mode = gbc.get_bits(3) as usize;
                if icc_mode > 5 {
                    return self.read_data_err(gb, bits_left, bit_count_start);
                }
                self.common.icc_mode = icc_mode;
                self.common.nr_icc_par = NR_IIDICC_PAR_TAB[icc_mode];
            }
            self.common.enable_ext = gbc.get_bit();
        }

        self.common.frame_class = gbc.get_bit();
        self.common.num_env_old = self.common.num_env;
        self.common.num_env =
            NUM_ENV_TAB[usize::from(self.common.frame_class)][gbc.get_bits(2) as usize] as usize;

        self.common.border_position[0] = -1;
        if self.common.frame_class {
            for e in 1..=self.common.num_env {
                self.common.border_position[e] = gbc.get_bits(5) as i32;
                if self.common.border_position[e] < self.common.border_position[e - 1] {
                    return self.read_data_err(gb, bits_left, bit_count_start);
                }
            }
        } else if self.common.num_env > 0 {
            let log2 = ff_log2(self.common.num_env) as usize;
            for e in 1..=self.common.num_env {
                self.common.border_position[e] = ((e * NUM_QMF_SLOTS) >> log2) as i32 - 1;
            }
        }

        if self.common.enable_iid {
            for e in 0..self.common.num_env {
                let dt = gbc.get_bit();
                let table = if dt {
                    if self.common.iid_quant { 1 } else { 3 }
                } else if self.common.iid_quant {
                    0
                } else {
                    2
                };
                if self.read_iid_data(&mut gbc, table, e, dt) {
                    return self.read_data_err(gb, bits_left, bit_count_start);
                }
            }
        } else {
            self.common.iid_par = [[0; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV];
        }

        if self.common.enable_icc {
            for e in 0..self.common.num_env {
                let dt = gbc.get_bit();
                if self.read_icc_data(&mut gbc, if dt { 5 } else { 4 }, e, dt) {
                    return self.read_data_err(gb, bits_left, bit_count_start);
                }
            }
        } else {
            self.common.icc_par = [[0; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV];
        }

        if self.common.enable_ext {
            let mut cnt = gbc.get_bits(4) as i32;
            if cnt == 15 {
                cnt += gbc.get_bits(8) as i32;
            }
            cnt *= 8;
            while cnt > 7 {
                let ps_extension_id = gbc.get_bits(2);
                cnt -= 2 + self.read_extension_data(&mut gbc, ps_extension_id) as i32;
            }
            if cnt < 0 {
                return self.read_data_err(gb, bits_left, bit_count_start);
            }
            gbc.skip_bits(cnt as usize);
        }

        // Fix up envelopes.
        if self.common.num_env == 0
            || self.common.border_position[self.common.num_env] < NUM_QMF_SLOTS as i32 - 1
        {
            // Create a fake envelope.
            let source = if self.common.num_env > 0 {
                self.common.num_env - 1
            } else {
                self.common.num_env_old.wrapping_sub(1)
            };
            if (source as isize) >= 0 && source != self.common.num_env {
                if self.common.enable_iid {
                    self.common.iid_par[self.common.num_env] = self.common.iid_par[source];
                }
                if self.common.enable_icc {
                    self.common.icc_par[self.common.num_env] = self.common.icc_par[source];
                }
                if self.common.enable_ipdopd {
                    self.common.ipd_par[self.common.num_env] = self.common.ipd_par[source];
                    self.common.opd_par[self.common.num_env] = self.common.opd_par[source];
                }
            }
            if self.common.enable_iid {
                let lim = 7 + 8 * i32::from(self.common.iid_quant);
                for b in 0..self.common.nr_iid_par {
                    if (self.common.iid_par[self.common.num_env][b] as i32).abs() > lim {
                        return self.read_data_err(gb, bits_left, bit_count_start);
                    }
                }
            }
            if self.common.enable_icc {
                for b in 0..self.common.nr_iid_par {
                    if (self.common.icc_par[self.common.num_env][b] as u8) > 7 {
                        return self.read_data_err(gb, bits_left, bit_count_start);
                    }
                }
            }
            self.common.num_env += 1;
            self.common.border_position[self.common.num_env] = NUM_QMF_SLOTS as i32 - 1;
        }

        self.common.is34bands_old = self.common.is34bands;
        if self.common.enable_iid || self.common.enable_icc {
            self.common.is34bands = (self.common.enable_iid && self.common.nr_iid_par == 34)
                || (self.common.enable_icc && self.common.nr_icc_par == 34);
        }

        if !self.common.enable_ipdopd {
            self.common.ipd_par = [[0; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV];
            self.common.opd_par = [[0; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV];
        }

        if header {
            self.common.start = true;
        }

        let bits_consumed = gbc.bits_count() - bit_count_start;
        if bits_consumed <= bits_left {
            gb.skip_bits(bits_consumed);
            bits_consumed
        } else {
            self.read_data_err(gb, bits_left, bit_count_start)
        }
    }

    /// Error path of `ff_ps_read_data`: reset and consume the payload.
    fn read_data_err(
        &mut self,
        gb: &mut BitReader<'_>,
        bits_left: usize,
        bit_count_start: usize,
    ) -> usize {
        self.common.start = false;
        gb.skip_bits(bits_left);
        self.common.iid_par = [[0; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV];
        self.common.icc_par = [[0; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV];
        self.common.ipd_par = [[0; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV];
        self.common.opd_par = [[0; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV];
        let _ = bit_count_start;
        bits_left
    }

    /// `read_iid_data`; returns true on error.
    fn read_iid_data(&mut self, gb: &mut BitReader<'_>, table: usize, e: usize, dt: bool) -> bool {
        let num = self.common.nr_iid_par;
        let vlc = ps_vlc(table);
        let lim = 7 + 8 * i32::from(self.common.iid_quant);
        if dt {
            let e_prev = if e > 0 {
                e - 1
            } else {
                self.common.num_env_old.max(1) - 1
            };
            for b in 0..num {
                let val = self.common.iid_par[e_prev][b] as i32 + vlc.decode(gb).unwrap_or(-1);
                self.common.iid_par[e][b] = val as i8;
                if (self.common.iid_par[e][b] as i32).abs() > lim {
                    return true;
                }
            }
        } else {
            let mut val = 0i32;
            for b in 0..num {
                val += vlc.decode(gb).unwrap_or(-1);
                self.common.iid_par[e][b] = val as i8;
                if (self.common.iid_par[e][b] as i32).abs() > lim {
                    return true;
                }
            }
        }
        false
    }

    /// `read_icc_data`; returns true on error.
    fn read_icc_data(&mut self, gb: &mut BitReader<'_>, table: usize, e: usize, dt: bool) -> bool {
        let num = self.common.nr_icc_par;
        let vlc = ps_vlc(table);
        if dt {
            let e_prev = if e > 0 {
                e - 1
            } else {
                self.common.num_env_old.max(1) - 1
            };
            for b in 0..num {
                let val = self.common.icc_par[e_prev][b] as i32 + vlc.decode(gb).unwrap_or(-1);
                self.common.icc_par[e][b] = val as i8;
                if (self.common.icc_par[e][b] as u8) > 7 {
                    return true;
                }
            }
        } else {
            let mut val = 0i32;
            for b in 0..num {
                val += vlc.decode(gb).unwrap_or(-1);
                self.common.icc_par[e][b] = val as i8;
                if (self.common.icc_par[e][b] as u8) > 7 {
                    return true;
                }
            }
        }
        false
    }

    /// `read_ipdopd_data`; the values are always masked to 3 bits.
    fn read_ipdopd_data(
        &mut self,
        gb: &mut BitReader<'_>,
        ipd: bool,
        table: usize,
        e: usize,
        dt: bool,
    ) {
        let num = self.common.nr_ipdopd_par;
        let vlc = ps_vlc(table);
        let par = if ipd {
            &mut self.common.ipd_par
        } else {
            &mut self.common.opd_par
        };
        if dt {
            let e_prev = if e > 0 {
                e - 1
            } else {
                self.common.num_env_old.max(1) - 1
            };
            for b in 0..num {
                let val = (par[e_prev][b] as i32 + vlc.decode(gb).unwrap_or(-1)) & 0x07;
                par[e][b] = val as i8;
            }
        } else {
            let mut val = 0i32;
            for b in 0..num {
                val += vlc.decode(gb).unwrap_or(-1);
                par[e][b] = (val & 0x07) as i8;
            }
        }
    }

    /// `ps_read_extension_data`; returns bits consumed.
    fn read_extension_data(&mut self, gb: &mut BitReader<'_>, ps_extension_id: u32) -> usize {
        let count = gb.bits_count();
        if ps_extension_id != 0 {
            return 0;
        }
        self.common.enable_ipdopd = gb.get_bit();
        if self.common.enable_ipdopd {
            for e in 0..self.common.num_env {
                let dt = gb.get_bit();
                self.read_ipdopd_data(gb, true, if dt { 7 } else { 6 }, e, dt);
                let dt = gb.get_bit();
                self.read_ipdopd_data(gb, false, if dt { 9 } else { 8 }, e, dt);
            }
        }
        gb.skip_bits(1); // reserved_ps
        gb.bits_count() - count
    }

    /// `ff_ps_apply`: hybrid analysis, decorrelation, stereo processing and
    /// hybrid synthesis. `l`/`r` are `[complex][time][band]`; `top` is the
    /// number of QMF bands carrying signal (`kx[1] + m[1]`).
    pub fn apply(&mut self, l: &mut PsQmfChannel, r: &mut PsQmfChannel, top: i32) {
        let is34 = self.common.is34bands;
        let idx = usize::from(is34);

        let mut top = top as i64 + NR_BANDS[idx] as i64 - 64;
        if top < 0 {
            top = 0;
        }
        let top = top as usize;
        if top < NR_BANDS[idx] {
            for row in self.delay[top..NR_BANDS[idx]].iter_mut() {
                *row = [[0.0; 2]; PS_QMF_TIME_SLOTS + PS_MAX_DELAY];
            }
        }
        if top < NR_ALLPASS_BANDS[idx] {
            for row in self.ap_delay[top..NR_ALLPASS_BANDS[idx]].iter_mut() {
                *row = [[[0.0; 2]; PS_QMF_TIME_SLOTS + PS_MAX_AP_DELAY]; PS_AP_LINKS];
            }
        }

        let mut lbuf = self.lbuf;
        let mut rbuf = self.rbuf;
        self.hybrid_analysis(&mut lbuf, l, is34);
        self.decorrelation(&mut rbuf, &lbuf, is34);
        self.stereo_processing(&mut lbuf, &mut rbuf, is34);
        self.hybrid_synthesis(l, &lbuf, is34);
        self.hybrid_synthesis(r, &rbuf, is34);
        self.lbuf = lbuf;
        self.rbuf = rbuf;
    }

    /// `hybrid_analysis`: split the lowest QMF bands into sub-sub-bands.
    fn hybrid_analysis(&mut self, out: &mut PsBuf, l: &PsQmfChannel, is34: bool) {
        for i in 0..5 {
            for j in 0..38 {
                self.in_buf[i][j + 6][0] = l[0][j][i];
                self.in_buf[i][j + 6][1] = l[1][j][i];
            }
        }
        let len = PS_QMF_TIME_SLOTS;
        if is34 {
            let t = tables();
            hybrid4_8_12_cx(&self.in_buf[0], out, 0, &t.f34_0_12, 12, len);
            hybrid4_8_12_cx(&self.in_buf[1], out, 12, &t.f34_1_8, 8, len);
            hybrid4_8_12_cx(&self.in_buf[2], out, 20, &t.f34_2_4, 4, len);
            hybrid4_8_12_cx(&self.in_buf[3], out, 24, &t.f34_2_4, 4, len);
            hybrid4_8_12_cx(&self.in_buf[4], out, 28, &t.f34_2_4, 4, len);
            hybrid_analysis_ileave(out, l, 27, 5, len);
        } else {
            let t = tables();
            hybrid6_cx(&self.in_buf[0], out, &t.f20_0_8, len);
            hybrid2_re(&self.in_buf[1], out, 6, &G1_Q2, len, true);
            hybrid2_re(&self.in_buf[2], out, 8, &G1_Q2, len, false);
            hybrid_analysis_ileave(out, l, 7, 3, len);
        }
        for i in 0..5 {
            for j in 0..6 {
                self.in_buf[i][j] = self.in_buf[i][j + 32];
            }
        }
    }

    /// `hybrid_synthesis`: merge sub-sub-bands back into QMF bands.
    fn hybrid_synthesis(&self, out: &mut PsQmfChannel, input: &PsBuf, is34: bool) {
        let len = PS_QMF_TIME_SLOTS;
        if is34 {
            for n in 0..len {
                // The C reference memsets the first 5 bands to zero before
                // accumulating; bands 3 and 4 use `+=`.
                for k in 0..5 {
                    out[0][n][k] = 0.0;
                    out[1][n][k] = 0.0;
                }
                out[0][n][0] = input[0][n][0]
                    + input[1][n][0]
                    + input[2][n][0]
                    + input[3][n][0]
                    + input[4][n][0]
                    + input[5][n][0]
                    + input[6][n][0]
                    + input[7][n][0]
                    + input[8][n][0]
                    + input[9][n][0]
                    + input[10][n][0]
                    + input[11][n][0];
                out[1][n][0] = input[0][n][1]
                    + input[1][n][1]
                    + input[2][n][1]
                    + input[3][n][1]
                    + input[4][n][1]
                    + input[5][n][1]
                    + input[6][n][1]
                    + input[7][n][1]
                    + input[8][n][1]
                    + input[9][n][1]
                    + input[10][n][1]
                    + input[11][n][1];
                for i in 0..8 {
                    out[0][n][1] += input[12 + i][n][0];
                    out[1][n][1] += input[12 + i][n][1];
                }
                for i in 0..4 {
                    out[0][n][2] += input[20 + i][n][0];
                    out[1][n][2] += input[20 + i][n][1];
                    out[0][n][3] += input[24 + i][n][0];
                    out[1][n][3] += input[24 + i][n][1];
                    out[0][n][4] += input[28 + i][n][0];
                    out[1][n][4] += input[28 + i][n][1];
                }
            }
            hybrid_synthesis_deint(out, input, 27, 5, len);
        } else {
            for n in 0..len {
                out[0][n][0] = input[0][n][0]
                    + input[1][n][0]
                    + input[2][n][0]
                    + input[3][n][0]
                    + input[4][n][0]
                    + input[5][n][0];
                out[1][n][0] = input[0][n][1]
                    + input[1][n][1]
                    + input[2][n][1]
                    + input[3][n][1]
                    + input[4][n][1]
                    + input[5][n][1];
                out[0][n][1] = input[6][n][0] + input[7][n][0];
                out[1][n][1] = input[6][n][1] + input[7][n][1];
                out[0][n][2] = input[8][n][0] + input[9][n][0];
                out[1][n][2] = input[8][n][1] + input[9][n][1];
            }
            hybrid_synthesis_deint(out, input, 7, 3, len);
        }
    }

    /// `decorrelation`: generate the diffuse right channel from the mono
    /// hybrid signal.
    fn decorrelation(&mut self, out: &mut PsBuf, s: &PsBuf, is34: bool) {
        let idx = usize::from(is34);
        let mut power = [[0.0f32; PS_QMF_TIME_SLOTS]; 34];
        let mut transient_gain = [[0.0f32; PS_QMF_TIME_SLOTS]; 34];
        let k_to_i: &[i8] = if is34 { &K_TO_I_34 } else { &K_TO_I_20 };

        if is34 != self.common.is34bands_old {
            self.peak_decay_nrg = [0.0; 34];
            self.power_smooth = [0.0; 34];
            self.peak_decay_diff_smooth = [0.0; 34];
            self.delay = [[[0.0; 2]; PS_QMF_TIME_SLOTS + PS_MAX_DELAY]; PS_MAX_SSB];
            self.ap_delay =
                [[[[0.0; 2]; PS_QMF_TIME_SLOTS + PS_MAX_AP_DELAY]; PS_AP_LINKS]; PS_MAX_AP_BANDS];
        }

        let n_l = PS_QMF_TIME_SLOTS;
        for k in 0..NR_BANDS[idx] {
            let i = k_to_i[k] as usize;
            for n in 0..n_l {
                power[i][n] += s[k][n][0] * s[k][n][0] + s[k][n][1] * s[k][n][1];
            }
        }

        // Transient detection.
        const TRANSIENT_IMPACT: f32 = 1.5;
        const A_SMOOTH: f32 = 0.25;
        const PEAK_DECAY_FACTOR: f32 = 0.76592833836465;
        for i in 0..NR_PAR_BANDS[idx] {
            for n in 0..n_l {
                let decayed_peak = PEAK_DECAY_FACTOR * self.peak_decay_nrg[i];
                let p = power[i][n];
                self.peak_decay_nrg[i] = decayed_peak.max(p);
                self.power_smooth[i] += A_SMOOTH * (p - self.power_smooth[i]);
                self.peak_decay_diff_smooth[i] +=
                    A_SMOOTH * (self.peak_decay_nrg[i] - p - self.peak_decay_diff_smooth[i]);
                let denom = TRANSIENT_IMPACT * self.peak_decay_diff_smooth[i];
                transient_gain[i][n] = if denom > self.power_smooth[i] {
                    self.power_smooth[i] / denom
                } else {
                    1.0
                };
            }
        }

        // Decorrelation and transient reduction.
        for k in 0..NR_ALLPASS_BANDS[idx] {
            let b = k_to_i[k] as usize;
            let g_decay_slope =
                (1.0 - 0.05 * (k as f32 - DECAY_CUTOFF[idx] as f32)).clamp(0.0, 1.0);
            self.delay[k].copy_within(n_l..n_l + PS_MAX_DELAY, 0);
            self.delay[k][PS_MAX_DELAY..PS_MAX_DELAY + n_l].copy_from_slice(&s[k]);
            for m in 0..PS_AP_LINKS {
                self.ap_delay[k][m].copy_within(n_l..n_l + 5, 0);
            }
            let (out_k, ap_k) = (&mut out[k], &mut self.ap_delay[k]);
            decorrelate(
                out_k,
                &self.delay[k][PS_MAX_DELAY - 2..],
                ap_k,
                tables().phi_fract[idx][k],
                tables().q_fract_allpass[idx][k],
                &transient_gain[b],
                g_decay_slope,
            );
        }
        for k in NR_ALLPASS_BANDS[idx]..SHORT_DELAY_BAND[idx] {
            let i = k_to_i[k] as usize;
            self.delay[k].copy_within(n_l..n_l + PS_MAX_DELAY, 0);
            self.delay[k][PS_MAX_DELAY..PS_MAX_DELAY + n_l].copy_from_slice(&s[k]);
            mul_pair_single(&mut out[k], &self.delay[k], &transient_gain[i]);
        }
        for k in SHORT_DELAY_BAND[idx]..NR_BANDS[idx] {
            let i = k_to_i[k] as usize;
            self.delay[k].copy_within(n_l..n_l + PS_MAX_DELAY, 0);
            self.delay[k][PS_MAX_DELAY..PS_MAX_DELAY + n_l].copy_from_slice(&s[k]);
            mul_pair_single(
                &mut out[k],
                &self.delay[k][PS_MAX_DELAY - 1..],
                &transient_gain[i],
            );
        }
    }

    /// `stereo_processing`: apply iid/icc/ipd/opd and interpolate the mixing
    /// coefficients over each envelope.
    fn stereo_processing(&mut self, l: &mut PsBuf, r: &mut PsBuf, is34: bool) {
        let idx = usize::from(is34);
        let num_env = self.common.num_env;
        let border = self.common.border_position;
        let k_to_i: &[i8] = if is34 { &K_TO_I_34 } else { &K_TO_I_20 };
        let h_lut: &[[[f32; 4]; 8]; 46] = if self.common.icc_mode < 3 {
            &tables().ha
        } else {
            &tables().hb
        };
        let iid_quant = i32::from(self.common.iid_quant);
        let enable_ipdopd = self.common.enable_ipdopd;
        let t = tables();

        let mut iid_mapped = [[0i8; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV];
        let mut icc_mapped = [[0i8; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV];
        let mut ipd_mapped = [[0i8; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV];
        let mut opd_mapped = [[0i8; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV];
        let remap = if is34 { remap34 } else { remap20 };
        remap(
            &mut iid_mapped,
            &self.common.iid_par,
            self.common.nr_iid_par,
            num_env,
            true,
        );
        remap(
            &mut icc_mapped,
            &self.common.icc_par,
            self.common.nr_icc_par,
            num_env,
            true,
        );
        if enable_ipdopd {
            remap(
                &mut ipd_mapped,
                &self.common.ipd_par,
                self.common.nr_ipdopd_par,
                num_env,
                false,
            );
            remap(
                &mut opd_mapped,
                &self.common.opd_par,
                self.common.nr_ipdopd_par,
                num_env,
                false,
            );
        }

        // Remapping of the previous frame's coefficients.
        if self.common.num_env_old > 0 {
            let old = self.common.num_env_old;
            for arr in [&mut self.h11, &mut self.h12, &mut self.h21, &mut self.h22] {
                arr[0][0] = arr[0][old];
                arr[1][0] = arr[1][old];
            }
        }
        if is34 {
            if !self.common.is34bands_old {
                map_val_20_to_34(&mut self.h11[0][0]);
                map_val_20_to_34(&mut self.h11[1][0]);
                map_val_20_to_34(&mut self.h12[0][0]);
                map_val_20_to_34(&mut self.h12[1][0]);
                map_val_20_to_34(&mut self.h21[0][0]);
                map_val_20_to_34(&mut self.h21[1][0]);
                map_val_20_to_34(&mut self.h22[0][0]);
                map_val_20_to_34(&mut self.h22[1][0]);
                self.opd_hist = [0; PS_MAX_NR_IIDICC];
                self.ipd_hist = [0; PS_MAX_NR_IIDICC];
            }
        } else if self.common.is34bands_old {
            map_val_34_to_20(&mut self.h11[0][0]);
            map_val_34_to_20(&mut self.h11[1][0]);
            map_val_34_to_20(&mut self.h12[0][0]);
            map_val_34_to_20(&mut self.h12[1][0]);
            map_val_34_to_20(&mut self.h21[0][0]);
            map_val_34_to_20(&mut self.h21[1][0]);
            map_val_34_to_20(&mut self.h22[0][0]);
            map_val_34_to_20(&mut self.h22[1][0]);
            self.opd_hist = [0; PS_MAX_NR_IIDICC];
            self.ipd_hist = [0; PS_MAX_NR_IIDICC];
        }

        for e in 0..num_env {
            for b in 0..NR_PAR_BANDS[idx] {
                let iid = (iid_mapped[e][b] as i32 + 7 + 23 * iid_quant) as usize;
                let icc = icc_mapped[e][b] as usize;
                let mut h11 = h_lut[iid][icc][0];
                let mut h12 = h_lut[iid][icc][1];
                let mut h21 = h_lut[iid][icc][2];
                let mut h22 = h_lut[iid][icc][3];

                if enable_ipdopd && b < NR_IPDOPD_BANDS[idx] {
                    let opd_idx = self.opd_hist[b] as usize * 8 + opd_mapped[e][b] as usize;
                    let ipd_idx = self.ipd_hist[b] as usize * 8 + ipd_mapped[e][b] as usize;
                    let opd_re = t.pd_re_smooth[opd_idx];
                    let opd_im = t.pd_im_smooth[opd_idx];
                    let ipd_re = t.pd_re_smooth[ipd_idx];
                    let ipd_im = t.pd_im_smooth[ipd_idx];
                    self.opd_hist[b] = (opd_idx & 0x3F) as i8;
                    self.ipd_hist[b] = (ipd_idx & 0x3F) as i8;

                    let ipd_adj_re = opd_re * ipd_re + opd_im * ipd_im;
                    let ipd_adj_im = opd_im * ipd_re - opd_re * ipd_im;
                    let h11i = h11 * opd_im;
                    h11 *= opd_re;
                    let h12i = h12 * ipd_adj_im;
                    h12 *= ipd_adj_re;
                    let h21i = h21 * opd_im;
                    h21 *= opd_re;
                    let h22i = h22 * ipd_adj_im;
                    h22 *= ipd_adj_re;
                    self.h11[1][e + 1][b] = h11i;
                    self.h12[1][e + 1][b] = h12i;
                    self.h21[1][e + 1][b] = h21i;
                    self.h22[1][e + 1][b] = h22i;
                }
                self.h11[0][e + 1][b] = h11;
                self.h12[0][e + 1][b] = h12;
                self.h21[0][e + 1][b] = h21;
                self.h22[0][e + 1][b] = h22;
            }

            for k in 0..NR_BANDS[idx] {
                let start = border[e];
                let stop = border[e + 1];
                let width = 1.0f32 / ((stop - start) as f32).max(1.0);
                let b = k_to_i[k] as usize;
                let mut h = [[0.0f32; 4]; 2];
                let mut h_step = [[0.0f32; 4]; 2];
                h[0][0] = self.h11[0][e][b];
                h[0][1] = self.h12[0][e][b];
                h[0][2] = self.h21[0][e][b];
                h[0][3] = self.h22[0][e][b];
                if enable_ipdopd {
                    let negate = if is34 { (9..=13).contains(&k) } else { k <= 1 };
                    let sign = if negate { -1.0 } else { 1.0 };
                    h[1][0] = sign * self.h11[1][e][b];
                    h[1][1] = sign * self.h12[1][e][b];
                    h[1][2] = sign * self.h21[1][e][b];
                    h[1][3] = sign * self.h22[1][e][b];
                }
                // Interpolation.
                h_step[0][0] = (self.h11[0][e + 1][b] - h[0][0]) * width;
                h_step[0][1] = (self.h12[0][e + 1][b] - h[0][1]) * width;
                h_step[0][2] = (self.h21[0][e + 1][b] - h[0][2]) * width;
                h_step[0][3] = (self.h22[0][e + 1][b] - h[0][3]) * width;
                if enable_ipdopd {
                    h_step[1][0] = (self.h11[1][e + 1][b] - h[1][0]) * width;
                    h_step[1][1] = (self.h12[1][e + 1][b] - h[1][1]) * width;
                    h_step[1][2] = (self.h21[1][e + 1][b] - h[1][2]) * width;
                    h_step[1][3] = (self.h22[1][e + 1][b] - h[1][3]) * width;
                }
                if stop > start {
                    let l = &mut l[k][(1 + start) as usize..(1 + stop) as usize];
                    let r = &mut r[k][(1 + start) as usize..(1 + stop) as usize];
                    if enable_ipdopd {
                        stereo_interpolate_ipdopd(l, r, &h, &h_step);
                    } else {
                        stereo_interpolate(l, r, &h, &h_step);
                    }
                }
            }
        }
    }
}

const NUM_ENV_TAB: [[i8; 4]; 2] = [[0, 1, 2, 4], [1, 2, 3, 4]];
const NR_IIDICC_PAR_TAB: [usize; 6] = [10, 20, 34, 10, 20, 34];
const NR_IIDOPD_PAR_TAB: [usize; 6] = [5, 11, 17, 5, 11, 17];

/// `ff_log2_tab[x]` for the small envelope counts.
fn ff_log2(x: usize) -> u32 {
    debug_assert!(x > 0);
    usize::BITS - 1 - x.leading_zeros()
}

// ---------------------------------------------------------------------------
// Hybrid filterbank helpers (aacps.c / aacpsdsp_template.c).
// ---------------------------------------------------------------------------

/// `hybrid2_re`: split one subband into 2 with the symmetric real filter.
fn hybrid2_re(
    input: &[[f32; 2]; 44],
    out: &mut PsBuf,
    out_start: usize,
    filter: &[f32; 7],
    len: usize,
    reverse: bool,
) {
    for i in 0..len {
        let inp = &input[i..];
        let re_in = filter[6] * inp[6][0];
        let mut re_op = 0.0f32;
        let im_in = filter[6] * inp[6][1];
        let mut im_op = 0.0f32;
        let mut j = 0;
        while j < 6 {
            re_op += filter[j + 1] * (inp[j + 1][0] + inp[12 - j - 1][0]);
            im_op += filter[j + 1] * (inp[j + 1][1] + inp[12 - j - 1][1]);
            j += 2;
        }
        out[out_start + usize::from(reverse)][i][0] = re_in + re_op;
        out[out_start + usize::from(reverse)][i][1] = im_in + im_op;
        out[out_start + usize::from(!reverse)][i][0] = re_in - re_op;
        out[out_start + usize::from(!reverse)][i][1] = im_in - im_op;
    }
}

/// `hybrid_analysis` for one filter (the C function runs on a sliding
/// pointer `in++`, so the input is a slice).
fn hybrid_analysis_one(inbuf: &[[f32; 2]], filter: &[[[f32; 2]; 8]], out: &mut [[f32; 2]]) {
    let mut inre0 = [0.0f32; 6];
    let mut inre1 = [0.0f32; 6];
    let mut inim0 = [0.0f32; 6];
    let mut inim1 = [0.0f32; 6];
    for j in 0..6 {
        inre0[j] = inbuf[j][0] + inbuf[12 - j][0];
        inre1[j] = inbuf[j][1] - inbuf[12 - j][1];
        inim0[j] = inbuf[j][1] + inbuf[12 - j][1];
        inim1[j] = inbuf[j][0] - inbuf[12 - j][0];
    }
    for i in 0..out.len() {
        let mut sum_re = filter[i][6][0] * inbuf[6][0];
        let mut sum_im = filter[i][6][0] * inbuf[6][1];
        for j in 0..6 {
            sum_re += filter[i][j][0] * inre0[j] - filter[i][j][1] * inre1[j];
            sum_im += filter[i][j][0] * inim0[j] + filter[i][j][1] * inim1[j];
        }
        out[i][0] = sum_re;
        out[i][1] = sum_im;
    }
}

/// `hybrid6_cx`.
fn hybrid6_cx(input: &[[f32; 2]], out: &mut PsBuf, filter: &[[[f32; 2]; 8]], len: usize) {
    let mut temp = [[0.0f32; 2]; 8];
    for i in 0..len {
        hybrid_analysis_one(&input[i..], filter, &mut temp);
        out[0][i] = temp[6];
        out[1][i] = temp[7];
        out[2][i] = temp[0];
        out[3][i] = temp[1];
        out[4][i][0] = temp[2][0] + temp[5][0];
        out[4][i][1] = temp[2][1] + temp[5][1];
        out[5][i][0] = temp[3][0] + temp[4][0];
        out[5][i][1] = temp[3][1] + temp[4][1];
    }
}

/// `hybrid4_8_12_cx`.
fn hybrid4_8_12_cx(
    input: &[[f32; 2]],
    out: &mut PsBuf,
    out_start: usize,
    filter: &[[[f32; 2]; 8]],
    n: usize,
    len: usize,
) {
    let mut temp = [[0.0f32; 2]; 12];
    for i in 0..len {
        hybrid_analysis_one(&input[i..], filter, &mut temp[..n]);
        for j in 0..n {
            out[out_start + j][i] = temp[j];
        }
    }
}

/// `hybrid_analysis_ileave`: bands `i..64` go to `out[base + i]`.
fn hybrid_analysis_ileave(
    out: &mut PsBuf,
    l: &PsQmfChannel,
    base: usize,
    start: usize,
    len: usize,
) {
    for i in start..64 {
        for j in 0..len {
            out[base + i][j][0] = l[0][j][i];
            out[base + i][j][1] = l[1][j][i];
        }
    }
}

/// `hybrid_synthesis_deint`: bands `i..64` come back from `input[base + i]`.
fn hybrid_synthesis_deint(
    out: &mut PsQmfChannel,
    input: &PsBuf,
    base: usize,
    start: usize,
    len: usize,
) {
    for i in start..64 {
        for n in 0..len {
            out[0][n][i] = input[base + i][n][0];
            out[1][n][i] = input[base + i][n][1];
        }
    }
}

// ---------------------------------------------------------------------------
// Decorrelation helpers.
// ---------------------------------------------------------------------------

/// `ps_decorrelate_c`.
#[allow(clippy::too_many_arguments)]
fn decorrelate(
    out: &mut [[f32; 2]; PS_QMF_TIME_SLOTS],
    delay: &[[f32; 2]],
    ap_delay: &mut [[[f32; 2]; PS_QMF_TIME_SLOTS + PS_MAX_AP_DELAY]; PS_AP_LINKS],
    phi_fract: [f32; 2],
    q_fract: [[f32; 2]; PS_AP_LINKS],
    transient_gain: &[f32],
    g_decay_slope: f32,
) {
    const A: [f32; PS_AP_LINKS] = [0.65143905753106, 0.56471812200776, 0.48954165955695];
    let ag = A.map(|a| a * g_decay_slope);

    for n in 0..PS_QMF_TIME_SLOTS {
        let mut in_re = delay[n][0] * phi_fract[0] - delay[n][1] * phi_fract[1];
        let mut in_im = delay[n][0] * phi_fract[1] + delay[n][1] * phi_fract[0];
        for m in 0..PS_AP_LINKS {
            let a_re = ag[m] * in_re;
            let a_im = ag[m] * in_im;
            let link_delay_re = ap_delay[m][n + 2 - m][0];
            let link_delay_im = ap_delay[m][n + 2 - m][1];
            let fractional_delay_re = q_fract[m][0];
            let fractional_delay_im = q_fract[m][1];
            let apd_re = in_re;
            let apd_im = in_im;
            in_re = link_delay_re * fractional_delay_re - link_delay_im * fractional_delay_im;
            in_re -= a_re;
            in_im = link_delay_re * fractional_delay_im + link_delay_im * fractional_delay_re;
            in_im -= a_im;
            ap_delay[m][n + 5][0] = apd_re + ag[m] * in_re;
            ap_delay[m][n + 5][1] = apd_im + ag[m] * in_im;
        }
        out[n][0] = transient_gain[n] * in_re;
        out[n][1] = transient_gain[n] * in_im;
    }
}

/// `ps_mul_pair_single_c`.
fn mul_pair_single(dst: &mut [[f32; 2]; PS_QMF_TIME_SLOTS], src0: &[[f32; 2]], src1: &[f32]) {
    for i in 0..PS_QMF_TIME_SLOTS {
        dst[i][0] = src0[i][0] * src1[i];
        dst[i][1] = src0[i][1] * src1[i];
    }
}

// ---------------------------------------------------------------------------
// Stereo mixing helpers.
// ---------------------------------------------------------------------------

/// `ps_stereo_interpolate_c`.
fn stereo_interpolate(
    l: &mut [[f32; 2]],
    r: &mut [[f32; 2]],
    h: &[[f32; 4]; 2],
    h_step: &[[f32; 4]; 2],
) {
    let mut h0 = h[0][0];
    let mut h1 = h[0][1];
    let mut h2 = h[0][2];
    let mut h3 = h[0][3];
    let hs0 = h_step[0][0];
    let hs1 = h_step[0][1];
    let hs2 = h_step[0][2];
    let hs3 = h_step[0][3];

    for n in 0..l.len() {
        let l_re = l[n][0];
        let l_im = l[n][1];
        let r_re = r[n][0];
        let r_im = r[n][1];
        h0 += hs0;
        h1 += hs1;
        h2 += hs2;
        h3 += hs3;
        l[n][0] = h0 * l_re + h2 * r_re;
        l[n][1] = h0 * l_im + h2 * r_im;
        r[n][0] = h1 * l_re + h3 * r_re;
        r[n][1] = h1 * l_im + h3 * r_im;
    }
}

/// `ps_stereo_interpolate_ipdopd_c`.
fn stereo_interpolate_ipdopd(
    l: &mut [[f32; 2]],
    r: &mut [[f32; 2]],
    h: &[[f32; 4]; 2],
    h_step: &[[f32; 4]; 2],
) {
    let mut h00 = h[0][0];
    let mut h10 = h[1][0];
    let mut h01 = h[0][1];
    let mut h11 = h[1][1];
    let mut h02 = h[0][2];
    let mut h12 = h[1][2];
    let mut h03 = h[0][3];
    let mut h13 = h[1][3];
    let hs00 = h_step[0][0];
    let hs10 = h_step[1][0];
    let hs01 = h_step[0][1];
    let hs11 = h_step[1][1];
    let hs02 = h_step[0][2];
    let hs12 = h_step[1][2];
    let hs03 = h_step[0][3];
    let hs13 = h_step[1][3];

    for n in 0..l.len() {
        let l_re = l[n][0];
        let l_im = l[n][1];
        let r_re = r[n][0];
        let r_im = r[n][1];
        h00 += hs00;
        h01 += hs01;
        h02 += hs02;
        h03 += hs03;
        h10 += hs10;
        h11 += hs11;
        h12 += hs12;
        h13 += hs13;

        l[n][0] = h00 * l_re + h02 * r_re - h10 * l_im - h12 * r_im;
        l[n][1] = h00 * l_im + h02 * r_im + h10 * l_re + h12 * r_re;
        r[n][0] = h01 * l_re + h03 * r_re - h11 * l_im - h13 * r_im;
        r[n][1] = h01 * l_im + h03 * r_im + h11 * l_re + h13 * r_re;
    }
}

// ---------------------------------------------------------------------------
// Parameter remapping.
// ---------------------------------------------------------------------------

fn map_idx_10_to_20(
    par_mapped: &mut [i8; PS_MAX_NR_IIDICC],
    par: &[i8; PS_MAX_NR_IIDICC],
    full: bool,
) {
    let mut b = if full {
        9i32
    } else {
        par_mapped[10] = 0;
        4
    };
    while b >= 0 {
        par_mapped[2 * b as usize + 1] = par[b as usize];
        par_mapped[2 * b as usize] = par[b as usize];
        b -= 1;
    }
}

fn map_idx_34_to_20(
    par_mapped: &mut [i8; PS_MAX_NR_IIDICC],
    par: &[i8; PS_MAX_NR_IIDICC],
    full: bool,
) {
    par_mapped[0] = ((2 * par[0] as i32 + par[1] as i32) / 3) as i8;
    par_mapped[1] = ((par[1] as i32 + 2 * par[2] as i32) / 3) as i8;
    par_mapped[2] = ((2 * par[3] as i32 + par[4] as i32) / 3) as i8;
    par_mapped[3] = ((par[4] as i32 + 2 * par[5] as i32) / 3) as i8;
    par_mapped[4] = ((par[6] as i32 + par[7] as i32) / 2) as i8;
    par_mapped[5] = ((par[8] as i32 + par[9] as i32) / 2) as i8;
    par_mapped[6] = par[10];
    par_mapped[7] = par[11];
    par_mapped[8] = ((par[12] as i32 + par[13] as i32) / 2) as i8;
    par_mapped[9] = ((par[14] as i32 + par[15] as i32) / 2) as i8;
    par_mapped[10] = par[16];
    if full {
        par_mapped[11] = par[17];
        par_mapped[12] = par[18];
        par_mapped[13] = par[19];
        par_mapped[14] = ((par[20] as i32 + par[21] as i32) / 2) as i8;
        par_mapped[15] = ((par[22] as i32 + par[23] as i32) / 2) as i8;
        par_mapped[16] = ((par[24] as i32 + par[25] as i32) / 2) as i8;
        par_mapped[17] = ((par[26] as i32 + par[27] as i32) / 2) as i8;
        par_mapped[18] =
            ((par[28] as i32 + par[29] as i32 + par[30] as i32 + par[31] as i32) / 4) as i8;
        par_mapped[19] = ((par[32] as i32 + par[33] as i32) / 2) as i8;
    }
}

fn map_val_34_to_20(par: &mut [f32; PS_MAX_NR_IIDICC]) {
    par[0] = (2.0 * par[0] + par[1]) * 0.33333333;
    par[1] = (par[1] + 2.0 * par[2]) * 0.33333333;
    par[2] = (2.0 * par[3] + par[4]) * 0.33333333;
    par[3] = (par[4] + 2.0 * par[5]) * 0.33333333;
    par[4] = half_sum(par[6], par[7]);
    par[5] = half_sum(par[8], par[9]);
    par[6] = par[10];
    par[7] = par[11];
    par[8] = half_sum(par[12], par[13]);
    par[9] = half_sum(par[14], par[15]);
    par[10] = par[16];
    par[11] = par[17];
    par[12] = par[18];
    par[13] = par[19];
    par[14] = half_sum(par[20], par[21]);
    par[15] = half_sum(par[22], par[23]);
    par[16] = half_sum(par[24], par[25]);
    par[17] = half_sum(par[26], par[27]);
    par[18] = (par[28] + par[29] + par[30] + par[31]) * 0.25;
    par[19] = half_sum(par[32], par[33]);
}

fn map_idx_10_to_34(
    par_mapped: &mut [i8; PS_MAX_NR_IIDICC],
    par: &[i8; PS_MAX_NR_IIDICC],
    full: bool,
) {
    if full {
        par_mapped[33] = par[9];
        par_mapped[32] = par[9];
        par_mapped[31] = par[9];
        par_mapped[30] = par[9];
        par_mapped[29] = par[9];
        par_mapped[28] = par[9];
        par_mapped[27] = par[8];
        par_mapped[26] = par[8];
        par_mapped[25] = par[8];
        par_mapped[24] = par[8];
        par_mapped[23] = par[7];
        par_mapped[22] = par[7];
        par_mapped[21] = par[7];
        par_mapped[20] = par[7];
        par_mapped[19] = par[6];
        par_mapped[18] = par[6];
        par_mapped[17] = par[5];
        par_mapped[16] = par[5];
    } else {
        par_mapped[16] = 0;
    }
    par_mapped[15] = par[4];
    par_mapped[14] = par[4];
    par_mapped[13] = par[4];
    par_mapped[12] = par[4];
    par_mapped[11] = par[3];
    par_mapped[10] = par[3];
    par_mapped[9] = par[2];
    par_mapped[8] = par[2];
    par_mapped[7] = par[2];
    par_mapped[6] = par[2];
    par_mapped[5] = par[1];
    par_mapped[4] = par[1];
    par_mapped[3] = par[1];
    par_mapped[2] = par[0];
    par_mapped[1] = par[0];
    par_mapped[0] = par[0];
}

fn map_idx_20_to_34(
    par_mapped: &mut [i8; PS_MAX_NR_IIDICC],
    par: &[i8; PS_MAX_NR_IIDICC],
    full: bool,
) {
    if full {
        par_mapped[33] = par[19];
        par_mapped[32] = par[19];
        par_mapped[31] = par[18];
        par_mapped[30] = par[18];
        par_mapped[29] = par[18];
        par_mapped[28] = par[18];
        par_mapped[27] = par[17];
        par_mapped[26] = par[17];
        par_mapped[25] = par[16];
        par_mapped[24] = par[16];
        par_mapped[23] = par[15];
        par_mapped[22] = par[15];
        par_mapped[21] = par[14];
        par_mapped[20] = par[14];
        par_mapped[19] = par[13];
        par_mapped[18] = par[12];
        par_mapped[17] = par[11];
    }
    par_mapped[16] = par[10];
    par_mapped[15] = par[9];
    par_mapped[14] = par[9];
    par_mapped[13] = par[8];
    par_mapped[12] = par[8];
    par_mapped[11] = par[7];
    par_mapped[10] = par[6];
    par_mapped[9] = par[5];
    par_mapped[8] = par[5];
    par_mapped[7] = par[4];
    par_mapped[6] = par[4];
    par_mapped[5] = par[3];
    par_mapped[4] = ((par[2] as i32 + par[3] as i32) / 2) as i8;
    par_mapped[3] = par[2];
    par_mapped[2] = par[1];
    par_mapped[1] = ((par[0] as i32 + par[1] as i32) / 2) as i8;
    par_mapped[0] = par[0];
}

fn map_val_20_to_34(par: &mut [f32; PS_MAX_NR_IIDICC]) {
    par[33] = par[19];
    par[32] = par[19];
    par[31] = par[18];
    par[30] = par[18];
    par[29] = par[18];
    par[28] = par[18];
    par[27] = par[17];
    par[26] = par[17];
    par[25] = par[16];
    par[24] = par[16];
    par[23] = par[15];
    par[22] = par[15];
    par[21] = par[14];
    par[20] = par[14];
    par[19] = par[13];
    par[18] = par[12];
    par[17] = par[11];
    par[16] = par[10];
    par[15] = par[9];
    par[14] = par[9];
    par[13] = par[8];
    par[12] = par[8];
    par[11] = par[7];
    par[10] = par[6];
    par[9] = par[5];
    par[8] = par[5];
    par[7] = par[4];
    par[6] = par[4];
    par[5] = par[3];
    par[4] = half_sum(par[2], par[3]);
    par[3] = par[2];
    par[2] = par[1];
    par[1] = half_sum(par[0], par[1]);
}

#[inline]
fn half_sum(x: f32, y: f32) -> f32 {
    (x + y) * 0.5
}

/// `remap34`: remap the parameter indexes to 34 bands when needed.
fn remap34(
    mapped: &mut [[i8; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV],
    par: &[[i8; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV],
    num_par: usize,
    num_env: usize,
    full: bool,
) {
    if num_par == 20 || num_par == 11 {
        for e in 0..num_env {
            map_idx_20_to_34(&mut mapped[e], &par[e], full);
        }
    } else if num_par == 10 || num_par == 5 {
        for e in 0..num_env {
            map_idx_10_to_34(&mut mapped[e], &par[e], full);
        }
    } else {
        mapped[..num_env].copy_from_slice(&par[..num_env]);
    }
}

/// `remap20`: remap the parameter indexes to 20 bands when needed.
fn remap20(
    mapped: &mut [[i8; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV],
    par: &[[i8; PS_MAX_NR_IIDICC]; PS_MAX_NUM_ENV],
    num_par: usize,
    num_env: usize,
    full: bool,
) {
    if num_par == 34 || num_par == 17 {
        for e in 0..num_env {
            map_idx_34_to_20(&mut mapped[e], &par[e], full);
        }
    } else if num_par == 10 || num_par == 5 {
        for e in 0..num_env {
            map_idx_10_to_20(&mut mapped[e], &par[e], full);
        }
    } else {
        mapped[..num_env].copy_from_slice(&par[..num_env]);
    }
}

// ---------------------------------------------------------------------------
// Tables, computed exactly as aacps_tablegen.h.
// ---------------------------------------------------------------------------

struct PsTables {
    pd_re_smooth: [f32; 8 * 8 * 8],
    pd_im_smooth: [f32; 8 * 8 * 8],
    ha: [[[f32; 4]; 8]; 46],
    hb: [[[f32; 4]; 8]; 46],
    f20_0_8: [[[f32; 2]; 8]; 8],
    f34_0_12: [[[f32; 2]; 8]; 12],
    f34_1_8: [[[f32; 2]; 8]; 8],
    f34_2_4: [[[f32; 2]; 8]; 4],
    q_fract_allpass: [[[[f32; 2]; PS_AP_LINKS]; PS_MAX_AP_BANDS]; 2],
    phi_fract: [[[f32; 2]; PS_MAX_AP_BANDS]; 2],
}

fn tables() -> &'static PsTables {
    static TABLES: LazyLock<PsTables> = LazyLock::new(build_tables);
    &TABLES
}

fn make_filters_from_proto(filter: &mut [[[f32; 2]; 8]], proto: &[f32; 7], bands: usize) {
    for (q, row) in filter.iter_mut().enumerate().take(bands) {
        // The prototype has 7 taps; the 8th filter coefficient stays zero.
        for (n, &p) in proto.iter().enumerate() {
            let theta =
                2.0 * std::f64::consts::PI * (q as f64 + 0.5) * (n as f64 - 6.0) / bands as f64;
            row[n][0] = (p as f64 * theta.cos()) as f32;
            row[n][1] = (p as f64 * -theta.sin()) as f32;
        }
    }
}

fn build_tables() -> PsTables {
    const G0_Q8: [f32; 7] = [
        0.00746082949812,
        0.02270420949825,
        0.04546865930473,
        0.07266113929591,
        0.09885108575264,
        0.11793710567217,
        0.125,
    ];
    const G0_Q12: [f32; 7] = [
        0.04081179924692,
        0.03812810994926,
        0.05144908135699,
        0.06399831151592,
        0.07428313801106,
        0.08100347892914,
        0.08333333333333,
    ];
    const G1_Q8: [f32; 7] = [
        0.01565675600122,
        0.03752716391991,
        0.05417891378782,
        0.08417044116767,
        0.10307344158036,
        0.12222452249753,
        0.125,
    ];
    const G2_Q4: [f32; 7] = [
        -0.05908211155639,
        -0.04871498374946,
        0.0,
        0.07778723915851,
        0.16486303567403,
        0.23279856662996,
        0.25,
    ];

    const IPDOPD_SIN: [f32; 8] = [
        0.0,
        std::f32::consts::FRAC_1_SQRT_2,
        1.0,
        std::f32::consts::FRAC_1_SQRT_2,
        0.0,
        -std::f32::consts::FRAC_1_SQRT_2,
        -1.0,
        -std::f32::consts::FRAC_1_SQRT_2,
    ];
    const IPDOPD_COS: [f32; 8] = [
        1.0,
        std::f32::consts::FRAC_1_SQRT_2,
        0.0,
        -std::f32::consts::FRAC_1_SQRT_2,
        -1.0,
        -std::f32::consts::FRAC_1_SQRT_2,
        0.0,
        std::f32::consts::FRAC_1_SQRT_2,
    ];
    const IID_PAR_DEQUANT: [f32; 46] = [
        // iid_par_dequant_default
        0.05623413251903,
        0.12589254117942,
        0.19952623149689,
        0.31622776601684,
        0.44668359215096,
        0.63095734448019,
        0.79432823472428,
        1.0,
        1.25892541179417,
        1.58489319246111,
        2.23872113856834,
        3.16227766016838,
        5.01187233627272,
        7.94328234724282,
        17.7827941003892,
        // iid_par_dequant_fine
        0.00316227766017,
        0.00562341325190,
        0.01,
        0.01778279410039,
        0.03162277660168,
        0.05623413251903,
        0.07943282347243,
        0.11220184543020,
        0.15848931924611,
        0.22387211385683,
        0.31622776601684,
        0.39810717055350,
        0.50118723362727,
        0.63095734448019,
        0.79432823472428,
        1.0,
        1.25892541179417,
        1.58489319246111,
        1.99526231496888,
        2.51188643150958,
        3.16227766016838,
        4.46683592150963,
        6.30957344480193,
        8.91250938133745,
        12.5892541179417,
        17.7827941003892,
        31.6227766016838,
        56.2341325190349,
        100.0,
        177.827941003892,
        316.227766016837,
    ];
    const ICC_INVQ: [f32; 8] = [1.0, 0.937, 0.84118, 0.60092, 0.36764, 0.0, -0.589, -1.0];
    const ACOS_ICC_INVQ: [f32; 8] = [
        0.0,
        0.35685527,
        0.57133466,
        0.92614472,
        1.1943263,
        std::f32::consts::FRAC_PI_2,
        2.2006171,
        std::f32::consts::PI,
    ];
    const F_CENTER_20: [i8; 10] = [-3, -1, 1, 3, 5, 7, 10, 14, 18, 22];
    const F_CENTER_34: [i8; 32] = [
        2, 6, 10, 14, 18, 22, 26, 30, 34, -10, -6, -2, 51, 57, 15, 21, 27, 33, 39, 45, 54, 66, 78,
        42, 102, 66, 78, 90, 102, 114, 126, 90,
    ];
    const FRACTIONAL_DELAY_LINKS: [f32; PS_AP_LINKS] = [0.43, 0.75, 0.347];
    const FRACTIONAL_DELAY_GAIN: f32 = 0.39;

    let mut t = PsTables {
        pd_re_smooth: [0.0; 8 * 8 * 8],
        pd_im_smooth: [0.0; 8 * 8 * 8],
        ha: [[[0.0; 4]; 8]; 46],
        hb: [[[0.0; 4]; 8]; 46],
        f20_0_8: [[[0.0; 2]; 8]; 8],
        f34_0_12: [[[0.0; 2]; 8]; 12],
        f34_1_8: [[[0.0; 2]; 8]; 8],
        f34_2_4: [[[0.0; 2]; 8]; 4],
        q_fract_allpass: [[[[0.0; 2]; PS_AP_LINKS]; PS_MAX_AP_BANDS]; 2],
        phi_fract: [[[0.0; 2]; PS_MAX_AP_BANDS]; 2],
    };

    for pd0 in 0..8 {
        let pd0_re = IPDOPD_COS[pd0];
        let pd0_im = IPDOPD_SIN[pd0];
        for pd1 in 0..8 {
            let pd1_re = IPDOPD_COS[pd1];
            let pd1_im = IPDOPD_SIN[pd1];
            for pd2 in 0..8 {
                let pd2_re = IPDOPD_COS[pd2];
                let pd2_im = IPDOPD_SIN[pd2];
                let re_smooth = 0.25 * pd0_re + 0.5 * pd1_re + pd2_re;
                let im_smooth = 0.25 * pd0_im + 0.5 * pd1_im + pd2_im;
                let pd_mag = 1.0 / (im_smooth as f64).hypot(re_smooth as f64);
                t.pd_re_smooth[pd0 * 64 + pd1 * 8 + pd2] = (re_smooth as f64 * pd_mag) as f32;
                t.pd_im_smooth[pd0 * 64 + pd1 * 8 + pd2] = (im_smooth as f64 * pd_mag) as f32;
            }
        }
    }

    let sqrt2_32 = std::f32::consts::SQRT_2;
    let sqrt1_2_32 = std::f32::consts::FRAC_1_SQRT_2;
    for iid in 0..46 {
        let c = IID_PAR_DEQUANT[iid];
        let c1 = sqrt2_32 / (1.0f32 + c * c).sqrt();
        let c2 = c * c1;
        for icc in 0..8 {
            let alpha = 0.5 * ACOS_ICC_INVQ[icc];
            let beta = alpha * (c1 - c2) * sqrt1_2_32;
            t.ha[iid][icc][0] = c2 * (beta + alpha).cos();
            t.ha[iid][icc][1] = c1 * (beta - alpha).cos();
            t.ha[iid][icc][2] = c2 * (beta + alpha).sin();
            t.ha[iid][icc][3] = c1 * (beta - alpha).sin();

            let rho = ICC_INVQ[icc].max(0.05);
            let mut alpha = 0.5 * (2.0f32 * c * rho).atan2(c * c - 1.0);
            let mut mu = c + 1.0 / c;
            mu = (1.0 + (4.0 * rho * rho - 4.0) / (mu * mu)).sqrt();
            let gamma = ((1.0 - mu) / (1.0 + mu)).sqrt().atan();
            if alpha < 0.0 {
                alpha += std::f32::consts::FRAC_PI_2;
            }
            let alpha_c = alpha.cos();
            let alpha_s = alpha.sin();
            let gamma_c = gamma.cos();
            let gamma_s = gamma.sin();
            t.hb[iid][icc][0] = sqrt2_32 * alpha_c * gamma_c;
            t.hb[iid][icc][1] = sqrt2_32 * alpha_s * gamma_c;
            t.hb[iid][icc][2] = -sqrt2_32 * alpha_s * gamma_s;
            t.hb[iid][icc][3] = sqrt2_32 * alpha_c * gamma_s;
        }
    }

    for k in 0..NR_ALLPASS_BANDS[0] {
        let f_center: f64 = if k < F_CENTER_20.len() {
            F_CENTER_20[k] as f64 * 0.125
        } else {
            k as f64 - 6.5
        };
        for m in 0..PS_AP_LINKS {
            let theta = -std::f64::consts::PI * FRACTIONAL_DELAY_LINKS[m] as f64 * f_center;
            t.q_fract_allpass[0][k][m][0] = theta.cos() as f32;
            t.q_fract_allpass[0][k][m][1] = theta.sin() as f32;
        }
        let theta = -std::f64::consts::PI * FRACTIONAL_DELAY_GAIN as f64 * f_center;
        t.phi_fract[0][k][0] = theta.cos() as f32;
        t.phi_fract[0][k][1] = theta.sin() as f32;
    }
    for k in 0..NR_ALLPASS_BANDS[1] {
        let f_center: f64 = if k < F_CENTER_34.len() {
            F_CENTER_34[k] as f64 / 24.0
        } else {
            k as f64 - 26.5
        };
        for m in 0..PS_AP_LINKS {
            let theta = -std::f64::consts::PI * FRACTIONAL_DELAY_LINKS[m] as f64 * f_center;
            t.q_fract_allpass[1][k][m][0] = theta.cos() as f32;
            t.q_fract_allpass[1][k][m][1] = theta.sin() as f32;
        }
        let theta = -std::f64::consts::PI * FRACTIONAL_DELAY_GAIN as f64 * f_center;
        t.phi_fract[1][k][0] = theta.cos() as f32;
        t.phi_fract[1][k][1] = theta.sin() as f32;
    }

    make_filters_from_proto(&mut t.f20_0_8, &G0_Q8, 8);
    make_filters_from_proto(&mut t.f34_0_12, &G0_Q12, 12);
    make_filters_from_proto(&mut t.f34_1_8, &G1_Q8, 8);
    make_filters_from_proto(&mut t.f34_2_4, &G2_Q4, 4);

    t
}

// ---------------------------------------------------------------------------
// Static bitstream tables (aacpsdata.c).
// ---------------------------------------------------------------------------

/// `g1_Q2`: the symmetric real filter of `hybrid2_re`.
const G1_Q2: [f32; 7] = [
    0.0,
    0.01899487526049,
    0.0,
    -0.07293139167538,
    0.0,
    0.30596630545168,
    0.5,
];

/// Table 8.48.
const K_TO_I_20: [i8; 71] = [
    1, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 14, 15, 15, 15, 16, 16, 16, 16, 17, 17,
    17, 17, 17, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 19, 19, 19, 19, 19, 19, 19, 19, 19,
    19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19,
];

/// Table 8.49.
const K_TO_I_34: [i8; 91] = [
    0, 1, 2, 3, 4, 5, 6, 6, 7, 2, 1, 0, 10, 10, 4, 5, 6, 7, 8, 9, 10, 11, 12, 9, 14, 11, 12, 13,
    14, 15, 16, 13, 16, 17, 18, 19, 20, 21, 22, 22, 23, 23, 24, 24, 25, 25, 26, 26, 27, 27, 27, 28,
    28, 28, 29, 29, 29, 30, 30, 30, 31, 31, 31, 31, 32, 32, 32, 32, 33, 33, 33, 33, 33, 33, 33, 33,
    33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33,
];

/// PS Huffman tables as `(symbol, length)` pairs (`aacps_huff_tabs`).
const PS_HUFFMAN: [&[(i32, u8)]; 10] = [
    // huff_iid_df1 - 61 entries
    &[
        (28, 4),
        (32, 4),
        (29, 3),
        (31, 3),
        (27, 5),
        (33, 5),
        (26, 6),
        (34, 6),
        (25, 7),
        (35, 7),
        (24, 8),
        (36, 8),
        (37, 9),
        (40, 11),
        (19, 12),
        (41, 12),
        (22, 10),
        (38, 10),
        (9, 17),
        (51, 17),
        (11, 17),
        (49, 17),
        (13, 16),
        (47, 16),
        (16, 14),
        (18, 13),
        (42, 13),
        (44, 14),
        (12, 17),
        (48, 17),
        (4, 18),
        (5, 18),
        (2, 18),
        (3, 18),
        (15, 15),
        (21, 11),
        (39, 11),
        (45, 15),
        (8, 18),
        (52, 18),
        (6, 18),
        (7, 18),
        (55, 18),
        (56, 18),
        (53, 18),
        (54, 18),
        (17, 14),
        (43, 14),
        (59, 18),
        (60, 18),
        (57, 18),
        (58, 18),
        (0, 18),
        (1, 18),
        (10, 18),
        (50, 18),
        (14, 16),
        (46, 16),
        (20, 12),
        (23, 10),
        (30, 1),
    ],
    // huff_iid_dt1 - 61 entries
    &[
        (31, 2),
        (26, 7),
        (34, 7),
        (27, 6),
        (33, 6),
        (35, 8),
        (24, 9),
        (36, 9),
        (39, 11),
        (41, 12),
        (9, 15),
        (10, 15),
        (48, 15),
        (49, 15),
        (17, 13),
        (23, 10),
        (37, 10),
        (43, 13),
        (11, 15),
        (12, 15),
        (4, 16),
        (56, 16),
        (2, 16),
        (3, 16),
        (59, 16),
        (60, 16),
        (57, 16),
        (58, 16),
        (0, 16),
        (1, 16),
        (5, 16),
        (55, 16),
        (6, 16),
        (54, 16),
        (13, 15),
        (15, 14),
        (20, 12),
        (40, 12),
        (22, 11),
        (38, 11),
        (45, 14),
        (47, 15),
        (7, 16),
        (53, 16),
        (18, 13),
        (42, 13),
        (16, 14),
        (44, 14),
        (8, 16),
        (52, 16),
        (14, 15),
        (46, 15),
        (50, 16),
        (51, 16),
        (19, 13),
        (21, 12),
        (25, 9),
        (28, 5),
        (32, 5),
        (29, 3),
        (30, 1),
    ],
    // huff_iid_df0 - 29 entries
    &[
        (14, 1),
        (15, 3),
        (13, 3),
        (16, 4),
        (12, 4),
        (17, 5),
        (11, 5),
        (10, 6),
        (18, 6),
        (19, 6),
        (9, 7),
        (20, 8),
        (8, 9),
        (7, 10),
        (21, 11),
        (22, 13),
        (6, 13),
        (23, 14),
        (24, 14),
        (5, 15),
        (25, 15),
        (4, 16),
        (3, 17),
        (0, 17),
        (1, 17),
        (2, 17),
        (26, 17),
        (27, 18),
        (28, 18),
    ],
    // huff_iid_dt0 - 29 entries
    &[
        (14, 1),
        (13, 2),
        (15, 3),
        (12, 4),
        (16, 5),
        (11, 6),
        (17, 7),
        (10, 8),
        (18, 9),
        (9, 10),
        (19, 11),
        (8, 12),
        (20, 13),
        (21, 14),
        (7, 15),
        (22, 17),
        (6, 17),
        (23, 19),
        (0, 19),
        (1, 19),
        (2, 19),
        (3, 20),
        (4, 20),
        (5, 20),
        (24, 20),
        (25, 20),
        (26, 20),
        (27, 20),
        (28, 20),
    ],
    // huff_icc_df - 15 entries
    &[
        (7, 1),
        (8, 2),
        (6, 3),
        (9, 4),
        (5, 5),
        (10, 6),
        (4, 7),
        (11, 8),
        (12, 9),
        (3, 10),
        (13, 11),
        (2, 12),
        (14, 13),
        (1, 14),
        (0, 14),
    ],
    // huff_icc_dt - 15 entries
    &[
        (7, 1),
        (8, 2),
        (6, 3),
        (9, 4),
        (5, 5),
        (10, 6),
        (4, 7),
        (11, 8),
        (3, 9),
        (12, 10),
        (2, 11),
        (13, 12),
        (1, 13),
        (0, 14),
        (14, 14),
    ],
    // huff_ipd_df - 8 entries
    &[
        (1, 3),
        (4, 4),
        (5, 4),
        (3, 4),
        (6, 4),
        (2, 4),
        (7, 4),
        (0, 1),
    ],
    // huff_ipd_dt - 8 entries
    &[
        (5, 4),
        (4, 5),
        (3, 5),
        (2, 4),
        (6, 4),
        (1, 3),
        (7, 3),
        (0, 1),
    ],
    // huff_opd_df - 8 entries
    &[
        (7, 3),
        (1, 3),
        (3, 4),
        (6, 4),
        (2, 4),
        (5, 5),
        (4, 5),
        (0, 1),
    ],
    // huff_opd_dt - 8 entries
    &[
        (5, 4),
        (2, 4),
        (6, 4),
        (4, 5),
        (3, 5),
        (1, 3),
        (7, 3),
        (0, 1),
    ],
];

const PS_HUFF_OFFSET: [i32; 10] = [-30, -30, -14, -14, -7, -7, 0, 0, 0, 0];

fn ps_vlc(idx: usize) -> &'static SbrVlc {
    static TABLES: LazyLock<[SbrVlc; 10]> =
        LazyLock::new(|| std::array::from_fn(|i| SbrVlc::new(PS_HUFF_OFFSET[i], PS_HUFFMAN[i])));
    &TABLES[idx]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Little-endian reader for the C harness dump (`ps_ref.c`).
    struct BinReader<'a> {
        data: &'a [u8],
        pos: usize,
    }

    impl<'a> BinReader<'a> {
        fn new(data: &'a [u8]) -> Self {
            Self { data, pos: 0 }
        }
        fn bytes(&mut self, n: usize) -> &'a [u8] {
            let s = &self.data[self.pos..self.pos + n];
            self.pos += n;
            s
        }
        fn i32(&mut self) -> i32 {
            i32::from_le_bytes(self.bytes(4).try_into().unwrap())
        }
        fn f32s(&mut self, n: usize) -> Vec<f32> {
            self.bytes(4 * n)
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect()
        }
    }

    /// Compare parse state, QMF output and accumulated SNR against the C
    /// reference.  Self-skips when the harness dump is absent.
    #[test]
    fn matches_ffmpeg_reference() {
        let path = std::env::var("PS_REF_FILE")
            .unwrap_or_else(|_| "/var/cache/zstd5/aac-ps/harness/apply_ref.bin".to_string());
        let Ok(data) = std::fs::read(&path) else {
            eprintln!("skipping: no PS reference at {path}");
            return;
        };
        let mut rd = BinReader::new(&data);
        assert_eq!(rd.bytes(8), b"PSREF1\0\0");
        let num_cases = rd.i32();
        let mut signal = 0.0f64;
        let mut noise = 0.0f64;
        let mut max_err = 0.0f32;
        let mut applied = 0usize;

        for case in 0..num_cases {
            let mut ps = Ps::new();
            let num_frames = rd.i32();
            for frame in 0..num_frames {
                let bytes = rd.i32() as usize;
                let payload = rd.bytes(bytes).to_vec();
                let bits_left = rd.i32() as usize;
                let top = rd.i32();

                let mut br = BitReader::new(&payload);
                ps.read_data(&mut br, bits_left);

                let ctx = format!("case {case} frame {frame}");
                assert_eq!(ps.common.start as i32, rd.i32(), "{ctx}: start");
                assert_eq!(ps.common.num_env as i32, rd.i32(), "{ctx}: num_env");
                for e in 0..6 {
                    assert_eq!(ps.common.border_position[e], rd.i32(), "{ctx}: border {e}");
                }
                assert_eq!(ps.common.enable_iid as i32, rd.i32(), "{ctx}: enable_iid");
                assert_eq!(ps.common.iid_quant as i32, rd.i32(), "{ctx}: iid_quant");
                assert_eq!(ps.common.nr_iid_par as i32, rd.i32(), "{ctx}: nr_iid");
                assert_eq!(ps.common.enable_icc as i32, rd.i32(), "{ctx}: enable_icc");
                assert_eq!(ps.common.icc_mode as i32, rd.i32(), "{ctx}: icc_mode");
                assert_eq!(ps.common.nr_icc_par as i32, rd.i32(), "{ctx}: nr_icc");
                assert_eq!(
                    ps.common.enable_ipdopd as i32,
                    rd.i32(),
                    "{ctx}: enable_ipdopd"
                );
                assert_eq!(ps.common.nr_ipdopd_par as i32, rd.i32(), "{ctx}: nr_ipdopd");
                for (name, got, n) in [
                    (
                        "iid",
                        ps.common
                            .iid_par
                            .iter()
                            .flatten()
                            .copied()
                            .collect::<Vec<_>>(),
                        5 * 34,
                    ),
                    (
                        "icc",
                        ps.common
                            .icc_par
                            .iter()
                            .flatten()
                            .copied()
                            .collect::<Vec<_>>(),
                        5 * 34,
                    ),
                    (
                        "ipd",
                        ps.common
                            .ipd_par
                            .iter()
                            .flatten()
                            .copied()
                            .collect::<Vec<_>>(),
                        5 * 34,
                    ),
                    (
                        "opd",
                        ps.common
                            .opd_par
                            .iter()
                            .flatten()
                            .copied()
                            .collect::<Vec<_>>(),
                        5 * 34,
                    ),
                ] {
                    let want: Vec<i8> = rd.bytes(n).iter().map(|&b| b as i8).collect();
                    assert_eq!(got, want, "{ctx}: {name}_par");
                }
                assert_eq!(ps.common.is34bands as i32, rd.i32(), "{ctx}: is34bands");
                assert_eq!(
                    ps.common.is34bands_old as i32,
                    rd.i32(),
                    "{ctx}: is34bands_old"
                );
                let input = rd.f32s(2 * 38 * 64);
                let mut l = [[[0.0f32; 64]; 38]; 2];
                for (i, v) in input.iter().enumerate() {
                    l[i / (38 * 64)][(i / 64) % 38][i % 64] = *v;
                }
                // The C harness seeds R with the same random values as L;
                // hybrid synthesis leaves the unused time slots 32..37
                // untouched, so they are compared too.
                let mut r = l;
                let stage_check = if ps.common.start {
                    Some(ps.clone())
                } else {
                    None
                };
                if ps.common.start {
                    ps.apply(&mut l, &mut r, top);
                    applied += 1;
                } else {
                    r = l;
                }
                if let Some(mut ps2) = stage_check {
                    let is34 = ps2.common.is34bands;
                    let nrb = if is34 { 91 } else { 71 };
                    let nab = if is34 { 50 } else { 30 };
                    let top2 = ((top + nrb as i32 - 64).max(0) as usize).min(nrb);
                    if top2 < nrb {
                        for row in ps2.delay[top2..nrb].iter_mut() {
                            *row = [[0.0; 2]; PS_QMF_TIME_SLOTS + PS_MAX_DELAY];
                        }
                    }
                    if top2 < nab {
                        for row in ps2.ap_delay[top2..nab].iter_mut() {
                            *row = [[[0.0; 2]; PS_QMF_TIME_SLOTS + PS_MAX_AP_DELAY]; PS_AP_LINKS];
                        }
                    }
                    // The scratch buffers persist across frames in the C
                    // reference (they live in PSContext), so carry them too.
                    let mut lbuf = ps2.lbuf;
                    let mut rbuf = ps2.rbuf;
                    let mut l2 = [[[0.0f32; 64]; 38]; 2];
                    for (i, v) in input.iter().enumerate() {
                        l2[i / (38 * 64)][(i / 64) % 38][i % 64] = *v;
                    }
                    ps2.hybrid_analysis(&mut lbuf, &l2, is34);
                    let want: Vec<f32> = rd.f32s(91 * 32 * 2);
                    let got: Vec<f32> = lbuf.iter().flatten().flatten().copied().collect();
                    check_stage(&format!("{ctx} hybrid_analysis"), &got, &want);

                    ps2.decorrelation(&mut rbuf, &lbuf, is34);
                    let want: Vec<f32> = rd.f32s(91 * 32 * 2);
                    let got: Vec<f32> = rbuf.iter().flatten().flatten().copied().collect();
                    check_stage(&format!("{ctx} decorrelation"), &got, &want);

                    ps2.stereo_processing(&mut lbuf, &mut rbuf, is34);
                    ps2.lbuf = lbuf;
                    ps2.rbuf = rbuf;
                    let want_l: Vec<f32> = rd.f32s(91 * 32 * 2);
                    let want_r: Vec<f32> = rd.f32s(91 * 32 * 2);
                    let got_l: Vec<f32> = lbuf.iter().flatten().flatten().copied().collect();
                    let got_r: Vec<f32> = rbuf.iter().flatten().flatten().copied().collect();
                    check_stage(&format!("{ctx} stereo L"), &got_l, &want_l);
                    check_stage(&format!("{ctx} stereo R"), &got_r, &want_r);

                    let mut lout = [[[0.0f32; 64]; 38]; 2];
                    let mut rout = [[[0.0f32; 64]; 38]; 2];
                    ps2.hybrid_synthesis(&mut lout, &lbuf, is34);
                    ps2.hybrid_synthesis(&mut rout, &rbuf, is34);
                    let want_l: Vec<f32> = rd.f32s(2 * 38 * 64);
                    let want_r: Vec<f32> = rd.f32s(2 * 38 * 64);
                    let got_l: Vec<f32> = lout.iter().flatten().flatten().copied().collect();
                    let got_r: Vec<f32> = rout.iter().flatten().flatten().copied().collect();
                    check_stage(&format!("{ctx} synthesis L"), &got_l, &want_l);
                    check_stage(&format!("{ctx} synthesis R"), &got_r, &want_r);
                }

                let l_ref = rd.f32s(2 * 38 * 64);
                let r_ref = rd.f32s(2 * 38 * 64);
                // Only time slots 0..32 are consumed by the QMF synthesis;
                // the C reference leaves slots 32..37 of its buffers stale.
                for (got, want) in l
                    .iter()
                    .flatten()
                    .flatten()
                    .zip(&l_ref)
                    .chain(r.iter().flatten().flatten().zip(&r_ref))
                    .enumerate()
                    .filter(|(i, _)| (i % (38 * 64)) / 64 % 38 < 32)
                    .map(|(_, pair)| pair)
                {
                    let d = (got - want) as f64;
                    noise += d * d;
                    signal += (*want as f64) * (*want as f64);
                    max_err = max_err.max((got - want).abs());
                }
            }
        }
        let snr = 10.0 * (signal / noise).log10();
        eprintln!("PS vs FFmpeg: SNR {snr:.2} dB, max err {max_err:.3e}, {applied} frames applied");
        assert!(applied > 20, "too few applied frames: {applied}");
        assert!(snr > 100.0, "PS SNR {snr:.2} dB too low");
    }

    fn stage_snr(got: &[f32], want: &[f32]) -> (f64, f32) {
        let mut signal = 0.0f64;
        let mut noise = 0.0f64;
        let mut max_err = 0.0f32;
        for (&a, &b) in got.iter().zip(want) {
            let d = (a - b) as f64;
            noise += d * d;
            signal += (b as f64) * (b as f64);
            max_err = max_err.max((a - b).abs());
        }
        (10.0 * (signal / noise).log10(), max_err)
    }

    /// Stage-by-stage comparison with `ps_stages.c` (which calls FFmpeg's
    /// static PS pipeline functions directly).  Self-skips when the dump is
    /// absent.
    #[test]
    fn matches_ffmpeg_stages() {
        let path = std::env::var("PS_STAGE_FILE")
            .unwrap_or_else(|_| "/var/cache/zstd5/aac-ps/harness/stages_ref.bin".to_string());
        let Ok(data) = std::fs::read(&path) else {
            eprintln!("skipping: no PS stage reference at {path}");
            return;
        };
        let mut rd = BinReader::new(&data);
        assert_eq!(rd.bytes(8), b"PSSTG2\0\0");

        for case in 0..2 {
            let is34 = case == 1;
            let mut ps = Ps::new();
            let pc = &mut ps.common;
            pc.start = true;
            pc.enable_iid = true;
            pc.iid_quant = false;
            pc.nr_iid_par = if is34 { 34 } else { 20 };
            pc.nr_ipdopd_par = if is34 { 17 } else { 11 };
            pc.enable_icc = true;
            pc.icc_mode = if is34 { 2 } else { 1 };
            pc.nr_icc_par = if is34 { 34 } else { 20 };
            pc.enable_ipdopd = true;
            pc.num_env = 2;
            pc.num_env_old = 0;
            pc.border_position = [-1, 15, 31, 0, 0, 0];
            pc.is34bands = is34;
            pc.is34bands_old = is34;
            for e in 0..PS_MAX_NUM_ENV {
                for b in 0..PS_MAX_NR_IIDICC {
                    pc.iid_par[e][b] = ((b * 3 + e * 5) % 15) as i8 - 7;
                    pc.icc_par[e][b] = ((b + e) % 8) as i8;
                    pc.ipd_par[e][b] = ((b * 2 + e) % 8) as i8;
                    pc.opd_par[e][b] = ((b + 3 * e) % 8) as i8;
                }
            }

            for frame in 0..2 {
                let tag = format!("case {case} frame {frame}");
                let input = rd.f32s(2 * 38 * 64);
                let mut l = [[[0.0f32; 64]; 38]; 2];
                for (i, v) in input.iter().enumerate() {
                    l[i / (38 * 64)][(i / 64) % 38][i % 64] = *v;
                }

                let mut lbuf = [[[0.0f32; 2]; PS_QMF_TIME_SLOTS]; PS_MAX_SSB];
                ps.hybrid_analysis(&mut lbuf, &l, is34);
                let want: Vec<f32> = rd.f32s(91 * 32 * 2);
                let got: Vec<f32> = lbuf.iter().flatten().flatten().copied().collect();
                check_stage(&format!("{tag} hybrid_analysis"), &got, &want);

                let mut rbuf = [[[0.0f32; 2]; PS_QMF_TIME_SLOTS]; PS_MAX_SSB];
                ps.decorrelation(&mut rbuf, &lbuf, is34);
                let want: Vec<f32> = rd.f32s(91 * 32 * 2);
                let got: Vec<f32> = rbuf.iter().flatten().flatten().copied().collect();
                check_stage(&format!("{tag} decorrelation"), &got, &want);

                ps.stereo_processing(&mut lbuf, &mut rbuf, is34);
                let want_l: Vec<f32> = rd.f32s(91 * 32 * 2);
                let want_r: Vec<f32> = rd.f32s(91 * 32 * 2);
                let got_l: Vec<f32> = lbuf.iter().flatten().flatten().copied().collect();
                let got_r: Vec<f32> = rbuf.iter().flatten().flatten().copied().collect();
                check_stage(&format!("{tag} stereo L"), &got_l, &want_l);
                check_stage(&format!("{tag} stereo R"), &got_r, &want_r);

                let mut lout = [[[0.0f32; 64]; 38]; 2];
                let mut rout = [[[0.0f32; 64]; 38]; 2];
                ps.hybrid_synthesis(&mut lout, &lbuf, is34);
                ps.hybrid_synthesis(&mut rout, &rbuf, is34);
                let want_l: Vec<f32> = rd.f32s(2 * 38 * 64);
                let want_r: Vec<f32> = rd.f32s(2 * 38 * 64);
                let got_l: Vec<f32> = lout.iter().flatten().flatten().copied().collect();
                let got_r: Vec<f32> = rout.iter().flatten().flatten().copied().collect();
                check_stage(&format!("{tag} synthesis L"), &got_l, &want_l);
                check_stage(&format!("{tag} synthesis R"), &got_r, &want_r);
            }
        }
    }

    fn check_stage(name: &str, got: &[f32], want: &[f32]) {
        let (snr, max_err) = stage_snr(got, want);
        let (wi, wd) = got
            .iter()
            .zip(want)
            .enumerate()
            .map(|(i, (a, b))| (i, (a - b).abs()))
            .fold((0, 0.0f32), |acc, x| if x.1 > acc.1 { x } else { acc });
        eprintln!("{name}: SNR {snr:.2} dB max {max_err:.3e} worst {wi} ({wd:.3e})");
        assert!(snr > 100.0, "{name} SNR {snr:.2}");
    }

    /// Best normalized cross-correlation between the roundtrip output of
    /// band `k` and the input, over a range of lags.
    fn best_correlation(
        inp: &PsQmfChannel,
        out: &PsQmfChannel,
        k: usize,
        max_lag: usize,
    ) -> (usize, f32) {
        let mut best = (0usize, 0.0f32);
        for lag in 0..max_lag {
            let mut xy = 0.0f64;
            let mut xx = 0.0f64;
            let mut yy = 0.0f64;
            for comp in 0..2 {
                for t in lag..38 {
                    let a = out[comp][t][k] as f64;
                    let b = inp[comp][t - lag][k] as f64;
                    xy += a * b;
                    xx += a * a;
                    yy += b * b;
                }
            }
            let corr = if xx > 0.0 && yy > 0.0 {
                (xy / (xx * yy).sqrt()) as f32
            } else {
                0.0
            };
            if corr > best.1 {
                best = (lag, corr);
            }
        }
        best
    }

    /// The hybrid analysis/synthesis pair must reconstruct the low QMF bands
    /// (up to a fixed delay) once the filterbank state is warm.
    #[test]
    fn hybrid_filterbank_reconstructs_after_warmup() {
        for is34 in [false, true] {
            let mut ps = Ps::new();
            let nsplit = if is34 { 5 } else { 3 };
            let mut inp = [[[0.0f32; 64]; 38]; 2];
            let mut out = [[[0.0f32; 64]; 38]; 2];
            for frame in 0..8 {
                let mut l = [[[0.0f32; 64]; 38]; 2];
                for (i, chan) in l.iter_mut().enumerate() {
                    for (j, row) in chan.iter_mut().enumerate() {
                        for (k, v) in row.iter_mut().enumerate() {
                            let x = (j * 31 + k * 7 + i * 13 + frame * 3) % 101;
                            *v = (x as f32 / 101.0 - 0.5) * 0.4;
                        }
                    }
                }
                inp = l;
                let mut lbuf = ps.lbuf;
                ps.hybrid_analysis(&mut lbuf, &l, is34);
                ps.hybrid_synthesis(&mut l, &lbuf, is34);
                out = l;
            }
            for k in 0..nsplit {
                let (lag, corr) = best_correlation(&inp, &out, k, 12);
                assert!(
                    corr > 0.99,
                    "is34 {is34} band {k}: lag {lag} correlation {corr}"
                );
            }
        }
    }

    /// A tone placed in one sub-sub-band must stay in that sub-sub-band of
    /// the hybrid analysis output.
    #[test]
    fn hybrid_analysis_keeps_a_tone_in_its_subband() {
        let mut ps = Ps::new();
        // 8 sub-bands over band 0: a complex exponential at the centre of
        // sub-band 0 of the 20-band filterbank.  hybrid6_cx maps the 8-point
        // filterbank's channel 0 to PS sub-band 2.
        let bin = 0usize;
        let mut l = [[[0.0f32; 64]; 38]; 2];
        for (j, row) in l[0].iter_mut().enumerate() {
            let phase = 2.0 * std::f32::consts::PI * (bin as f32 + 0.5) / 8.0 * j as f32;
            row[0] = phase.cos();
        }
        for j in 0..38 {
            let phase = 2.0 * std::f32::consts::PI * (bin as f32 + 0.5) / 8.0 * j as f32;
            l[1][j][0] = phase.sin();
        }
        // Warm up the input history with the same tone.
        for _ in 0..3 {
            let mut lbuf = ps.lbuf;
            ps.hybrid_analysis(&mut lbuf, &l, false);
        }
        let mut lbuf = ps.lbuf;
        ps.hybrid_analysis(&mut lbuf, &l, false);
        let energies: [f32; 8] = std::array::from_fn(|i| {
            (0..10)
                .map(|t| lbuf[i][t][0] * lbuf[i][t][0] + lbuf[i][t][1] * lbuf[i][t][1])
                .sum()
        });
        let max_idx = (0..8)
            .max_by(|&a, &b| energies[a].total_cmp(&energies[b]))
            .unwrap();
        assert_eq!(max_idx, 2, "energies {energies:?}");
    }

    /// Identity mixing matrix leaves the signal untouched.
    #[test]
    fn stereo_interpolate_identity() {
        let mut l = [[0.3f32, -0.2], [0.5, 0.1], [0.0, 0.0]];
        let mut r = [[-0.4f32, 0.6], [0.2, -0.3], [0.1, 0.2]];
        let (l0, r0) = (l, r);
        let h = [[1.0, 0.0, 0.0, 1.0], [0.0; 4]];
        let hs = [[0.0; 4]; 2];
        stereo_interpolate(&mut l, &mut r, &h, &hs);
        assert_eq!(l, l0);
        assert_eq!(r, r0);
    }

    /// Identity mixing matrix with ipd/opd enabled is also a no-op.
    #[test]
    fn stereo_interpolate_ipdopd_identity() {
        let mut l = [[0.3f32, -0.2], [0.5, 0.1]];
        let mut r = [[-0.4f32, 0.6], [0.2, -0.3]];
        let (l0, r0) = (l, r);
        let h = [[1.0, 0.0, 0.0, 1.0], [0.0; 4]];
        let hs = [[0.0; 4]; 2];
        stereo_interpolate_ipdopd(&mut l, &mut r, &h, &hs);
        assert_eq!(l, l0);
        assert_eq!(r, r0);
    }

    /// The interpolation step is applied before the first output sample,
    /// exactly like the C reference (`h0 += hs0; ... use h0`).
    #[test]
    fn stereo_interpolate_applies_step_before_first_sample() {
        let mut l = [[1.0f32, 0.0], [1.0, 0.0]];
        let mut r = [[0.0f32, 0.0], [0.0, 0.0]];
        let h = [[0.0, 0.0, 0.0, 0.0], [0.0; 4]];
        let hs = [[1.0, 0.0, 0.0, 0.0], [0.0; 4]];
        stereo_interpolate(&mut l, &mut r, &h, &hs);
        assert_eq!(l[0][0], 1.0);
        assert_eq!(l[1][0], 2.0);
    }

    /// The smoothed ipd/opd tables are unit-magnitude rotations.
    #[test]
    fn pd_smooth_tables_are_normalized() {
        let t = tables();
        for i in 0..8 * 8 * 8 {
            let mag = (t.pd_re_smooth[i] as f64).hypot(t.pd_im_smooth[i] as f64);
            assert!((mag - 1.0).abs() < 1e-5, "index {i}: magnitude {mag}");
        }
    }

    /// Index remapping keeps the low bands and duplicates them upwards.
    #[test]
    fn map_idx_10_to_20_duplicates_pairs() {
        let mut par = [0i8; PS_MAX_NR_IIDICC];
        for (b, v) in par.iter_mut().enumerate().take(10) {
            *v = b as i8 - 5;
        }
        let mut mapped = [0i8; PS_MAX_NR_IIDICC];
        map_idx_10_to_20(&mut mapped, &par, true);
        for b in 0..10 {
            assert_eq!(mapped[2 * b], par[b]);
            assert_eq!(mapped[2 * b + 1], par[b]);
        }
    }
}
