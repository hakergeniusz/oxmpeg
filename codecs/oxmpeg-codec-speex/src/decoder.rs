//! Speex decoder, ported from FFmpeg `libavcodec/speexdec.c`.
//!
//! The port follows the C source closely: same table lookups, same order of
//! floating-point operations, same fixed-size buffers. Speex is a lossy
//! float codec, so the output is compared to FFmpeg's by SNR rather than
//! bit-exactness, but the arithmetic is kept verbatim to stay as close as
//! possible.

use std::collections::VecDeque;

use oxmpeg_codec::decoder::{CodecParameters, Decoder, DecoderDescriptor};
use oxmpeg_codec::descriptor::{CodecCapabilities, CodecDescriptor, CodecProperties};
use oxmpeg_codec::registry::DecoderFactory;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::ChannelLayout;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame, FrameData, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::sample_format::SampleFormat;

use crate::bitreader::BitReader;
use crate::tables;

const SPEEX_INBAND_STEREO: u32 = 9;

const QMF_ORDER: usize = 64;
pub(crate) const NB_ORDER: usize = 10;
pub(crate) const NB_FRAME_SIZE: usize = 160;
const SB_SUBMODE_BITS: u32 = 3;

pub(crate) const NB_SUBFRAME_SIZE: usize = 40;
pub(crate) const NB_NB_SUBFRAMES: usize = 4;
pub(crate) const NB_PITCH_START: i32 = 17;
pub(crate) const NB_PITCH_END: i32 = 144;

pub(crate) const NB_DEC_BUFFER: usize =
    NB_FRAME_SIZE + 2 * NB_PITCH_END as usize + NB_SUBFRAME_SIZE + 12;
/// `st->exc` offset inside `exc_buf`.
pub(crate) const EXC_IDX: usize = 2 * NB_PITCH_END as usize + NB_SUBFRAME_SIZE + 6;

// LSP helpers (`LSP_*` macros).
fn lsp_linear(i: usize) -> f32 {
    0.25 * i as f32 + 0.25
}
fn lsp_linear_high(i: usize) -> f32 {
    0.3125 * i as f32 + 0.75
}
fn lsp_div_256(x: i8) -> f32 {
    0.00390625 * f32::from(x)
}
fn lsp_div_512(x: i8) -> f32 {
    0.001953125 * f32::from(x)
}
fn lsp_div_1024(x: i8) -> f32 {
    0.0009765625 * f32::from(x)
}

/// `av_clipf()`: `FFMIN(FFMAX(a, amin), amax)`.
pub(crate) fn av_clipf(a: f32, amin: f32, amax: f32) -> f32 {
    a.max(amin).min(amax)
}

// ---------------------------------------------------------------------------
// Sub-mode and mode descriptions
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct LtpParam {
    gain_cdbk: &'static [i8],
    gain_bits: u32,
    pitch_bits: u32,
}

#[derive(Clone, Copy)]
struct SplitCodebookParams {
    subvect_size: usize,
    nb_subvect: usize,
    shape_cb: &'static [i8],
    shape_bits: u32,
    have_sign: bool,
}

#[derive(Clone, Copy)]
enum LspUnquant {
    Lbr,
    Nb,
    High,
}

#[derive(Clone, Copy)]
enum LtpUnquant {
    ForcedPitch,
    Pitch3Tap,
}

#[derive(Clone, Copy)]
enum InnovationUnquant {
    Noise,
    SplitCbShapeSign,
}

struct SpeexSubmode {
    lbr_pitch: i32,
    forced_pitch_gain: i32,
    have_subframe_gain: i32,
    double_codebook: bool,
    lsp_unquant: Option<LspUnquant>,
    ltp_unquant: Option<LtpUnquant>,
    ltp_param: Option<LtpParam>,
    innovation_unquant: Option<InnovationUnquant>,
    innovation_params: Option<SplitCodebookParams>,
    comb_gain: f32,
}

struct SpeexMode {
    mode_id: usize,
    frame_size: usize,
    subframe_size: usize,
    lpc_size: usize,
    folding_gain: f32,
    submodes: [Option<&'static SpeexSubmode>; 9],
    default_submode: usize,
}

const LTP_PARAMS_VLBR: LtpParam = LtpParam {
    gain_cdbk: &tables::GAIN_CDBK_LBR,
    gain_bits: 5,
    pitch_bits: 0,
};
const LTP_PARAMS_LBR: LtpParam = LtpParam {
    gain_cdbk: &tables::GAIN_CDBK_LBR,
    gain_bits: 5,
    pitch_bits: 7,
};
const LTP_PARAMS_MED: LtpParam = LtpParam {
    gain_cdbk: &tables::GAIN_CDBK_LBR,
    gain_bits: 5,
    pitch_bits: 7,
};
const LTP_PARAMS_NB: LtpParam = LtpParam {
    gain_cdbk: &tables::GAIN_CDBK_NB,
    gain_bits: 7,
    pitch_bits: 7,
};

const SPLIT_CB_NB_ULBR: SplitCodebookParams = SplitCodebookParams {
    subvect_size: 20,
    nb_subvect: 2,
    shape_cb: &tables::EXC_20_32_TABLE,
    shape_bits: 5,
    have_sign: false,
};
const SPLIT_CB_NB_VLBR: SplitCodebookParams = SplitCodebookParams {
    subvect_size: 10,
    nb_subvect: 4,
    shape_cb: &tables::EXC_10_16_TABLE,
    shape_bits: 4,
    have_sign: false,
};
const SPLIT_CB_NB_LBR: SplitCodebookParams = SplitCodebookParams {
    subvect_size: 10,
    nb_subvect: 4,
    shape_cb: &tables::EXC_10_32_TABLE,
    shape_bits: 5,
    have_sign: false,
};
const SPLIT_CB_NB_MED: SplitCodebookParams = SplitCodebookParams {
    subvect_size: 8,
    nb_subvect: 5,
    shape_cb: &tables::EXC_8_128_TABLE,
    shape_bits: 7,
    have_sign: false,
};
const SPLIT_CB_NB: SplitCodebookParams = SplitCodebookParams {
    subvect_size: 5,
    nb_subvect: 8,
    shape_cb: &tables::EXC_5_64_TABLE,
    shape_bits: 6,
    have_sign: false,
};
const SPLIT_CB_SB: SplitCodebookParams = SplitCodebookParams {
    subvect_size: 5,
    nb_subvect: 8,
    shape_cb: &tables::EXC_5_256_TABLE,
    shape_bits: 8,
    have_sign: false,
};
const SPLIT_CB_HIGH: SplitCodebookParams = SplitCodebookParams {
    subvect_size: 8,
    nb_subvect: 5,
    shape_cb: &tables::HEXC_TABLE,
    shape_bits: 7,
    have_sign: true,
};
const SPLIT_CB_HIGH_LBR: SplitCodebookParams = SplitCodebookParams {
    subvect_size: 10,
    nb_subvect: 4,
    shape_cb: &tables::HEXC_10_32_TABLE,
    shape_bits: 5,
    have_sign: false,
};

/// 2150 bps "vocoder-like" mode for comfort noise.
static NB_SUBMODE1: SpeexSubmode = SpeexSubmode {
    lbr_pitch: 0,
    forced_pitch_gain: 1,
    have_subframe_gain: 0,
    double_codebook: false,
    lsp_unquant: Some(LspUnquant::Lbr),
    ltp_unquant: Some(LtpUnquant::ForcedPitch),
    ltp_param: None,
    innovation_unquant: Some(InnovationUnquant::Noise),
    innovation_params: None,
    comb_gain: -1.0,
};

/// 5.95 kbps very low bit-rate mode.
static NB_SUBMODE2: SpeexSubmode = SpeexSubmode {
    lbr_pitch: 0,
    forced_pitch_gain: 0,
    have_subframe_gain: 0,
    double_codebook: false,
    lsp_unquant: Some(LspUnquant::Lbr),
    ltp_unquant: Some(LtpUnquant::Pitch3Tap),
    ltp_param: Some(LTP_PARAMS_VLBR),
    innovation_unquant: Some(InnovationUnquant::SplitCbShapeSign),
    innovation_params: Some(SPLIT_CB_NB_VLBR),
    comb_gain: 0.6,
};

/// 8 kbps low bit-rate mode.
static NB_SUBMODE3: SpeexSubmode = SpeexSubmode {
    lbr_pitch: -1,
    forced_pitch_gain: 0,
    have_subframe_gain: 1,
    double_codebook: false,
    lsp_unquant: Some(LspUnquant::Lbr),
    ltp_unquant: Some(LtpUnquant::Pitch3Tap),
    ltp_param: Some(LTP_PARAMS_LBR),
    innovation_unquant: Some(InnovationUnquant::SplitCbShapeSign),
    innovation_params: Some(SPLIT_CB_NB_LBR),
    comb_gain: 0.55,
};

/// 11 kbps medium bit-rate mode.
static NB_SUBMODE4: SpeexSubmode = SpeexSubmode {
    lbr_pitch: -1,
    forced_pitch_gain: 0,
    have_subframe_gain: 1,
    double_codebook: false,
    lsp_unquant: Some(LspUnquant::Lbr),
    ltp_unquant: Some(LtpUnquant::Pitch3Tap),
    ltp_param: Some(LTP_PARAMS_MED),
    innovation_unquant: Some(InnovationUnquant::SplitCbShapeSign),
    innovation_params: Some(SPLIT_CB_NB_MED),
    comb_gain: 0.45,
};

/// 15 kbps high bit-rate mode.
static NB_SUBMODE5: SpeexSubmode = SpeexSubmode {
    lbr_pitch: -1,
    forced_pitch_gain: 0,
    have_subframe_gain: 3,
    double_codebook: false,
    lsp_unquant: Some(LspUnquant::Nb),
    ltp_unquant: Some(LtpUnquant::Pitch3Tap),
    ltp_param: Some(LTP_PARAMS_NB),
    innovation_unquant: Some(InnovationUnquant::SplitCbShapeSign),
    innovation_params: Some(SPLIT_CB_NB),
    comb_gain: 0.25,
};

/// 18.2 kbps high bit-rate mode.
static NB_SUBMODE6: SpeexSubmode = SpeexSubmode {
    lbr_pitch: -1,
    forced_pitch_gain: 0,
    have_subframe_gain: 3,
    double_codebook: false,
    lsp_unquant: Some(LspUnquant::Nb),
    ltp_unquant: Some(LtpUnquant::Pitch3Tap),
    ltp_param: Some(LTP_PARAMS_NB),
    innovation_unquant: Some(InnovationUnquant::SplitCbShapeSign),
    innovation_params: Some(SPLIT_CB_SB),
    comb_gain: 0.15,
};

/// 24.6 kbps high bit-rate mode.
static NB_SUBMODE7: SpeexSubmode = SpeexSubmode {
    lbr_pitch: -1,
    forced_pitch_gain: 0,
    have_subframe_gain: 3,
    double_codebook: true,
    lsp_unquant: Some(LspUnquant::Nb),
    ltp_unquant: Some(LtpUnquant::Pitch3Tap),
    ltp_param: Some(LTP_PARAMS_NB),
    innovation_unquant: Some(InnovationUnquant::SplitCbShapeSign),
    innovation_params: Some(SPLIT_CB_NB),
    comb_gain: 0.05,
};

/// 3.95 kbps very low bit-rate mode.
static NB_SUBMODE8: SpeexSubmode = SpeexSubmode {
    lbr_pitch: 0,
    forced_pitch_gain: 1,
    have_subframe_gain: 0,
    double_codebook: false,
    lsp_unquant: Some(LspUnquant::Lbr),
    ltp_unquant: Some(LtpUnquant::ForcedPitch),
    ltp_param: None,
    innovation_unquant: Some(InnovationUnquant::SplitCbShapeSign),
    innovation_params: Some(SPLIT_CB_NB_ULBR),
    comb_gain: 0.5,
};

static WB_SUBMODE1: SpeexSubmode = SpeexSubmode {
    lbr_pitch: 0,
    forced_pitch_gain: 0,
    have_subframe_gain: 1,
    double_codebook: false,
    lsp_unquant: Some(LspUnquant::High),
    ltp_unquant: None,
    ltp_param: None,
    innovation_unquant: None,
    innovation_params: None,
    comb_gain: -1.0,
};

static WB_SUBMODE2: SpeexSubmode = SpeexSubmode {
    lbr_pitch: 0,
    forced_pitch_gain: 0,
    have_subframe_gain: 1,
    double_codebook: false,
    lsp_unquant: Some(LspUnquant::High),
    ltp_unquant: None,
    ltp_param: None,
    innovation_unquant: Some(InnovationUnquant::SplitCbShapeSign),
    innovation_params: Some(SPLIT_CB_HIGH_LBR),
    comb_gain: -1.0,
};

static WB_SUBMODE3: SpeexSubmode = SpeexSubmode {
    lbr_pitch: 0,
    forced_pitch_gain: 0,
    have_subframe_gain: 1,
    double_codebook: false,
    lsp_unquant: Some(LspUnquant::High),
    ltp_unquant: None,
    ltp_param: None,
    innovation_unquant: Some(InnovationUnquant::SplitCbShapeSign),
    innovation_params: Some(SPLIT_CB_HIGH),
    comb_gain: -1.0,
};

static WB_SUBMODE4: SpeexSubmode = SpeexSubmode {
    lbr_pitch: 0,
    forced_pitch_gain: 0,
    have_subframe_gain: 1,
    double_codebook: true,
    lsp_unquant: Some(LspUnquant::High),
    ltp_unquant: None,
    ltp_param: None,
    innovation_unquant: Some(InnovationUnquant::SplitCbShapeSign),
    innovation_params: Some(SPLIT_CB_HIGH),
    comb_gain: -1.0,
};

static SPEEX_MODES: [SpeexMode; 3] = [
    SpeexMode {
        mode_id: 0,
        frame_size: NB_FRAME_SIZE,
        subframe_size: NB_SUBFRAME_SIZE,
        lpc_size: NB_ORDER,
        folding_gain: 0.0,
        submodes: [
            None,
            Some(&NB_SUBMODE1),
            Some(&NB_SUBMODE2),
            Some(&NB_SUBMODE3),
            Some(&NB_SUBMODE4),
            Some(&NB_SUBMODE5),
            Some(&NB_SUBMODE6),
            Some(&NB_SUBMODE7),
            Some(&NB_SUBMODE8),
        ],
        default_submode: 5,
    },
    SpeexMode {
        mode_id: 1,
        frame_size: NB_FRAME_SIZE,
        subframe_size: NB_SUBFRAME_SIZE,
        lpc_size: 8,
        folding_gain: 0.9,
        submodes: [
            None,
            Some(&WB_SUBMODE1),
            Some(&WB_SUBMODE2),
            Some(&WB_SUBMODE3),
            Some(&WB_SUBMODE4),
            None,
            None,
            None,
            None,
        ],
        default_submode: 3,
    },
    SpeexMode {
        mode_id: 2,
        frame_size: 320,
        subframe_size: 80,
        lpc_size: 8,
        folding_gain: 0.7,
        submodes: [
            None,
            Some(&WB_SUBMODE1),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        ],
        default_submode: 1,
    },
];

// ---------------------------------------------------------------------------
// Decoder state
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct StereoState {
    balance: f32,
    e_ratio: f32,
    smooth_left: f32,
    smooth_right: f32,
}

struct DecoderState {
    mode: &'static SpeexMode,
    mode_id: usize,
    first: bool,
    is_wideband: bool,
    count_lost: i32,
    frame_size: usize,
    subframe_size: usize,
    nb_subframes: usize,
    lpc_size: usize,
    /// Stored like the C decoder but never read in this port (no PLC pitch
    /// reuse): kept to mirror `DecoderState`.
    #[allow(dead_code)]
    last_pitch: i32,
    last_pitch_gain: f32,
    seed: u32,
    encode_submode: bool,
    submode_id: usize,
    lpc_enh_enabled: bool,
    voc_m1: f32,
    voc_m2: f32,
    voc_mean: f32,
    voc_offset: i32,
    highpass_enabled: bool,
    mem_hp: [f32; 2],
    exc_buf: [f32; NB_DEC_BUFFER],
    old_qlsp: [f32; NB_ORDER],
    interp_qlpc: [f32; NB_ORDER],
    mem_sp: [f32; NB_ORDER],
    g0_mem: [f32; QMF_ORDER],
    g1_mem: [f32; QMF_ORDER],
    pi_gain: [f32; NB_NB_SUBFRAMES],
    exc_rms: [f32; NB_NB_SUBFRAMES],
    full_frame_size: usize,
}

impl DecoderState {
    fn new(mode: &'static SpeexMode) -> Self {
        Self {
            mode,
            mode_id: mode.mode_id,
            first: true,
            is_wideband: mode.mode_id > 0,
            count_lost: 0,
            frame_size: mode.frame_size,
            subframe_size: mode.subframe_size,
            nb_subframes: mode.frame_size / mode.subframe_size,
            lpc_size: mode.lpc_size,
            last_pitch: 40,
            last_pitch_gain: 0.0,
            seed: 1000,
            encode_submode: true,
            submode_id: mode.default_submode,
            lpc_enh_enabled: true,
            voc_m1: 0.0,
            voc_m2: 0.0,
            voc_mean: 0.0,
            voc_offset: 0,
            highpass_enabled: mode.mode_id == 0,
            mem_hp: [0.0; 2],
            exc_buf: [0.0; NB_DEC_BUFFER],
            old_qlsp: [0.0; NB_ORDER],
            interp_qlpc: [0.0; NB_ORDER],
            mem_sp: [0.0; NB_ORDER],
            g0_mem: [0.0; QMF_ORDER],
            g1_mem: [0.0; QMF_ORDER],
            pi_gain: [0.0; NB_NB_SUBFRAMES],
            exc_rms: [0.0; NB_NB_SUBFRAMES],
            full_frame_size: (if mode.mode_id > 0 { 2 } else { 1 }) * mode.frame_size,
        }
    }
}

struct SpeexContext {
    rate: i32,
    mode: usize,
    nb_channels: usize,
    /// Configured frame size (samples per channel of one Ogg packet frame).
    frame_size: usize,
    frames_per_packet: usize,
    stereo: StereoState,
    st: [DecoderState; 3],
}

impl SpeexContext {
    fn new(params: &CodecParameters) -> Result<Self> {
        let mut ctx = Self {
            rate: 0,
            mode: 0,
            nb_channels: 0,
            frame_size: 0,
            frames_per_packet: 0,
            stereo: StereoState {
                balance: 1.0,
                e_ratio: 0.5,
                smooth_left: 1.0,
                smooth_right: 1.0,
            },
            st: std::array::from_fn(|m| DecoderState::new(&SPEEX_MODES[m])),
        };
        ctx.init(params)?;
        Ok(ctx)
    }

    fn init(&mut self, params: &CodecParameters) -> Result<()> {
        if params.extradata.len() >= 80 {
            self.parse_extradata(&params.extradata)?;
        } else {
            self.rate = params.sample_rate as i32;
            if self.rate <= 0 {
                return Err(Error::InvalidData);
            }
            self.nb_channels = params.channel_layout.nb_channels as usize;
            if !(1..=2).contains(&self.nb_channels) {
                return Err(Error::InvalidData);
            }
            self.mode = match self.rate {
                8000 => 0,
                16000 => 1,
                _ => 2,
            };
            self.frames_per_packet = 64;
            self.frame_size = NB_FRAME_SIZE << self.mode;
        }
        self.stereo = StereoState {
            balance: 1.0,
            e_ratio: 0.5,
            smooth_left: 1.0,
            smooth_right: 1.0,
        };
        self.st = std::array::from_fn(|m| DecoderState::new(&SPEEX_MODES[m]));
        Ok(())
    }

    /// `parse_speex_extradata()`: the Ogg Speex identification header.
    fn parse_extradata(&mut self, extradata: &[u8]) -> Result<()> {
        let start = find_subslice(extradata, b"Speex   ").ok_or(Error::InvalidData)?;
        let mut pos = start + 28;
        let rd32 = |pos: &mut usize| -> Result<i32> {
            if *pos + 4 > extradata.len() {
                return Err(Error::InvalidData);
            }
            let v = i32::from_le_bytes([
                extradata[*pos],
                extradata[*pos + 1],
                extradata[*pos + 2],
                extradata[*pos + 3],
            ]);
            *pos += 4;
            Ok(v)
        };
        let _version_id = rd32(&mut pos)?;
        pos += 4; // header_size, skipped by av_strnstr + bytestream_get_le32
        self.rate = rd32(&mut pos)?;
        if self.rate <= 0 {
            return Err(Error::InvalidData);
        }
        self.mode = rd32(&mut pos)? as usize;
        if self.mode >= SPEEX_MODES.len() {
            return Err(Error::InvalidData);
        }
        let bitstream_version = rd32(&mut pos)?;
        if bitstream_version != 4 {
            return Err(Error::InvalidData);
        }
        self.nb_channels = rd32(&mut pos)? as usize;
        if !(1..=2).contains(&self.nb_channels) {
            return Err(Error::InvalidData);
        }
        let _bitrate = rd32(&mut pos)?;
        let mut frame_size = rd32(&mut pos)?;
        let shift = if self.mode > 1 { 1 } else { 0 };
        if frame_size < (NB_FRAME_SIZE << shift) as i32 || frame_size > (i32::MAX >> shift) {
            return Err(Error::InvalidData);
        }
        frame_size = (frame_size << shift).min((NB_FRAME_SIZE << self.mode) as i32);
        self.frame_size = frame_size as usize;
        let _vbr = rd32(&mut pos)?;
        self.frames_per_packet = rd32(&mut pos)? as usize;
        if self.frames_per_packet == 0
            || self.frames_per_packet > 64
            || self.frames_per_packet >= (i32::MAX as usize) / self.nb_channels / self.frame_size
        {
            return Err(Error::InvalidData);
        }
        let _extra_headers = rd32(&mut pos)?;
        Ok(())
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

// ---------------------------------------------------------------------------
// Generic DSP helpers
// ---------------------------------------------------------------------------

fn compute_rms(x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for &v in x {
        sum += v * v;
    }
    (0.1 + sum / x.len() as f32).sqrt()
}

fn bw_lpc(gamma: f32, lpc_in: &[f32], lpc_out: &mut [f32], order: usize) {
    let mut tmp = gamma;
    for i in 0..order {
        lpc_out[i] = tmp * lpc_in[i];
        tmp *= gamma;
    }
}

fn iir_mem(x: &[f32], den: &[f32], y: &mut [f32], n: usize, ord: usize, mem: &mut [f32]) {
    for i in 0..n {
        let yi = x[i] + mem[0];
        let nyi = -yi;
        for j in 0..ord - 1 {
            mem[j] = mem[j + 1] + den[j] * nyi;
        }
        mem[ord - 1] = den[ord - 1] * nyi;
        y[i] = yi;
    }
}

pub(crate) fn highpass(x: &[f32], y: &mut [f32], len: usize, mem: &mut [f32; 2], wide: usize) {
    const PCOEF: [[f32; 3]; 2] = [[1.0, -1.92683, 0.93071], [1.0, -1.97226, 0.97332]];
    const ZCOEF: [[f32; 3]; 2] = [[0.96446, -1.92879, 0.96446], [0.98645, -1.97277, 0.98645]];
    let den = PCOEF[wide];
    let num = ZCOEF[wide];
    for i in 0..len {
        let yi = num[0] * x[i] + mem[0];
        mem[0] = mem[1] + num[1] * x[i] - den[1] * yi;
        mem[1] = num[2] * x[i] - den[2] * yi;
        y[i] = yi;
    }
}

fn speex_rand(std: f32, seed: &mut u32) -> f32 {
    let jflone: u32 = 0x3f80_0000;
    let jflmsk: u32 = 0x007f_ffff;
    *seed = (*seed).wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    let ran = jflone | (jflmsk & *seed);
    let mut fran = f32::from_bits(ran);
    fran -= 1.5;
    fran *= std;
    fran
}

/// `gain_3tap_to_1tap()`.
fn gain_3tap_to_1tap(g: &[f32; 3]) -> f32 {
    let g0 = if g[0] > 0.0 { g[0] } else { -0.5 * g[0] };
    let g2 = if g[2] > 0.0 { g[2] } else { -0.5 * g[2] };
    g[1].abs() + g0 + g2
}

/// `inner_prod()` with the C source's 8-way partial accumulation order.
fn inner_prod(x: &[f32], y: &[f32], len: usize) -> f32 {
    let mut sum = 0.0f32;
    let mut i = 0;
    while i < len {
        let mut part = 0.0f32;
        for k in 0..8 {
            part += x[i + k] * y[i + k];
        }
        sum += part;
        i += 8;
    }
    sum
}

/// `inner_prod()` where the second vector starts at `y` inside `buf`.
fn inner_prod_at(buf: &[f32], x: usize, y: isize, len: usize) -> f32 {
    let mut sum = 0.0f32;
    let mut i = 0usize;
    while i < len {
        let mut part = 0.0f32;
        for k in 0..8 {
            let idx = (y + (i + k) as isize) as usize;
            part += buf[x + i + k] * buf[idx];
        }
        sum += part;
        i += 8;
    }
    sum
}

fn sanitize_values(vec: &mut [f32], min_val: f32, max_val: f32, len: usize) {
    for v in vec.iter_mut().take(len) {
        if !v.is_normal() || v.abs() < 1e-8 {
            *v = 0.0;
        } else {
            *v = av_clipf(*v, min_val, max_val);
        }
    }
}

fn signal_mul(x: &mut [f32], scale: f32, len: usize) {
    for v in x.iter_mut().take(len) {
        *v *= scale;
    }
}

// LSP decoding
// ---------------------------------------------------------------------------

fn lsp_unquant_lbr(lsp: &mut [f32], order: usize, gb: &mut BitReader) {
    for i in 0..order {
        lsp[i] = lsp_linear(i);
    }
    let id = gb.get_bits(6) as usize;
    for i in 0..10 {
        lsp[i] += lsp_div_256(tables::CDBK_NB[id * 10 + i]);
    }
    let id = gb.get_bits(6) as usize;
    for i in 0..5 {
        lsp[i] += lsp_div_512(tables::CDBK_NB_LOW1[id * 5 + i]);
    }
    let id = gb.get_bits(6) as usize;
    for i in 0..5 {
        lsp[i + 5] += lsp_div_512(tables::CDBK_NB_HIGH1[id * 5 + i]);
    }
}

fn lsp_unquant_nb(lsp: &mut [f32], order: usize, gb: &mut BitReader) {
    for i in 0..order {
        lsp[i] = lsp_linear(i);
    }
    let id = gb.get_bits(6) as usize;
    for i in 0..10 {
        lsp[i] += lsp_div_256(tables::CDBK_NB[id * 10 + i]);
    }
    let id = gb.get_bits(6) as usize;
    for i in 0..5 {
        lsp[i] += lsp_div_512(tables::CDBK_NB_LOW1[id * 5 + i]);
    }
    let id = gb.get_bits(6) as usize;
    for i in 0..5 {
        lsp[i] += lsp_div_1024(tables::CDBK_NB_LOW2[id * 5 + i]);
    }
    let id = gb.get_bits(6) as usize;
    for i in 0..5 {
        lsp[i + 5] += lsp_div_512(tables::CDBK_NB_HIGH1[id * 5 + i]);
    }
    let id = gb.get_bits(6) as usize;
    for i in 0..5 {
        lsp[i + 5] += lsp_div_1024(tables::CDBK_NB_HIGH2[id * 5 + i]);
    }
}

fn lsp_unquant_high(lsp: &mut [f32], order: usize, gb: &mut BitReader) {
    for i in 0..order {
        lsp[i] = lsp_linear_high(i);
    }
    let id = gb.get_bits(6) as usize;
    for i in 0..order {
        lsp[i] += lsp_div_256(tables::HIGH_LSP_CDBK[id * order + i]);
    }
    let id = gb.get_bits(6) as usize;
    for i in 0..order {
        lsp[i] += lsp_div_512(tables::HIGH_LSP_CDBK2[id * order + i]);
    }
}

fn lsp_unquant(kind: LspUnquant, lsp: &mut [f32], order: usize, gb: &mut BitReader) {
    match kind {
        LspUnquant::Lbr => lsp_unquant_lbr(lsp, order, gb),
        LspUnquant::Nb => lsp_unquant_nb(lsp, order, gb),
        LspUnquant::High => lsp_unquant_high(lsp, order, gb),
    }
}

/// `lsp_interpolate()`.
pub(crate) fn lsp_interpolate(
    old_lsp: &[f32],
    new_lsp: &[f32],
    lsp: &mut [f32],
    len: usize,
    subframe: usize,
    nb_subframes: usize,
    margin: f32,
) {
    let tmp = (1.0 + subframe as f32) / nb_subframes as f32;
    for i in 0..len {
        lsp[i] = (1.0 - tmp) * old_lsp[i] + tmp * new_lsp[i];
        lsp[i] = av_clipf(lsp[i], margin, std::f32::consts::PI - margin);
    }
    for i in 1..len - 1 {
        lsp[i] = lsp[i].max(lsp[i - 1] + margin);
        if lsp[i] > lsp[i + 1] - margin {
            lsp[i] = 0.5 * (lsp[i] + lsp[i + 1] - margin);
        }
    }
}

/// `lsp_to_lpc()`: convert LSP frequencies to LPC coefficients.
pub(crate) fn lsp_to_lpc(freq: &[f32], ak: &mut [f32], lpcrdr: usize) {
    let m = lpcrdr >> 1;
    let mut wp = [0.0f32; 4 * NB_ORDER + 2];
    let mut x_freq = [0.0f32; NB_ORDER];
    let mut xin1 = 1.0f32;
    let mut xin2 = 1.0f32;
    for i in 0..lpcrdr {
        x_freq[i] = -freq[i].cos();
    }
    for j in 0..=lpcrdr {
        let mut i2 = 0;
        for i in 0..m {
            let n0 = i * 4;
            let xout1 = xin1 + 2.0 * x_freq[i2] * wp[n0] + wp[n0 + 1];
            let xout2 = xin2 + 2.0 * x_freq[i2 + 1] * wp[n0 + 2] + wp[n0 + 3];
            wp[n0 + 1] = wp[n0];
            wp[n0 + 3] = wp[n0 + 2];
            wp[n0] = xin1;
            wp[n0 + 2] = xin2;
            xin1 = xout1;
            xin2 = xout2;
            i2 += 2;
        }
        let n0 = (m - 1) * 4;
        let xout1 = xin1 + wp[n0 + 4];
        let xout2 = xin2 - wp[n0 + 5];
        if j > 0 {
            ak[j - 1] = (xout1 + xout2) * 0.5;
        }
        wp[n0 + 4] = xin1;
        wp[n0 + 5] = xin2;
        xin1 = 0.0;
        xin2 = 0.0;
    }
}

// ---------------------------------------------------------------------------
// Excitation decoding
// ---------------------------------------------------------------------------

// The argument list mirrors the C function; splitting it would obscure the port.
#[allow(clippy::too_many_arguments)]
fn forced_pitch_unquant(
    exc_buf: &mut [f32],
    origin: usize,
    exc_out: &mut [f32],
    start: i32,
    mut pitch_coef: f32,
    nsf: usize,
    pitch_val: &mut i32,
    gain_val: &mut [f32; 3],
) {
    debug_assert!(!pitch_coef.is_nan());
    pitch_coef = pitch_coef.min(0.99);
    for i in 0..nsf {
        exc_out[i] = exc_buf[((origin + i) as isize - start as isize) as usize] * pitch_coef;
        exc_buf[origin + i] = exc_out[i];
    }
    *pitch_val = start;
    gain_val[0] = 0.0;
    gain_val[2] = 0.0;
    gain_val[1] = pitch_coef;
}

// The argument list mirrors the C function; splitting it would obscure the port.
#[allow(clippy::too_many_arguments)]
fn pitch_unquant_3tap(
    exc_buf: &mut [f32],
    origin: usize,
    exc_out: &mut [f32],
    start: i32,
    _end: i32,
    _pitch_coef: f32,
    params: LtpParam,
    nsf: usize,
    pitch_val: &mut i32,
    gain_val: &mut [f32; 3],
    gb: &mut BitReader,
    count_lost: i32,
    subframe_offset: i32,
    last_pitch_gain: f32,
    cdbk_offset: usize,
) {
    let gain_cdbk_size = 1usize << params.gain_bits;
    let gain_cdbk = &params.gain_cdbk[4 * gain_cdbk_size * cdbk_offset..];
    let mut pitch = gb.get_bits(params.pitch_bits) as i32;
    pitch += start;
    let gain_index = gb.get_bits(params.gain_bits) as usize;
    let mut gain = [0.0f32; 3];
    gain[0] = 0.015625 * f32::from(gain_cdbk[gain_index * 4]) + 0.5;
    gain[1] = 0.015625 * f32::from(gain_cdbk[gain_index * 4 + 1]) + 0.5;
    gain[2] = 0.015625 * f32::from(gain_cdbk[gain_index * 4 + 2]) + 0.5;

    if count_lost != 0 && pitch > subframe_offset {
        let mut tmp = if count_lost < 4 {
            last_pitch_gain
        } else {
            0.5 * last_pitch_gain
        };
        tmp = tmp.min(0.95);
        let gain_sum = gain_3tap_to_1tap(&gain);
        if gain_sum > tmp && gain_sum > 0.0 {
            let fact = tmp / gain_sum;
            for g in &mut gain {
                *g *= fact;
            }
        }
    }

    *pitch_val = pitch;
    gain_val[0] = gain[0];
    gain_val[1] = gain[1];
    gain_val[2] = gain[2];
    pitch_3tap(exc_buf, origin, exc_out, pitch, &gain, nsf);
}

/// The 3-tap pitch predictor, shared by the decoder and the encoder:
/// for tap `i`, `pp = pitch + 1 - i` and
/// `exc_out[j] += gain[2-i] * exc_buf[origin + j - pp]`, with the second
/// half of each tap reading one pitch period further back when
/// `pp <= j < pp + pitch` (the C source's wrap for short pitches).
pub(crate) fn pitch_3tap(
    exc_buf: &[f32],
    origin: usize,
    exc_out: &mut [f32],
    pitch: i32,
    gain: &[f32; 3],
    nsf: usize,
) {
    exc_out[..nsf].fill(0.0);
    for i in 0..3i32 {
        let pp = pitch + 1 - i;
        let mut tmp1 = nsf as i32;
        if tmp1 > pp {
            tmp1 = pp;
        }
        for j in 0..tmp1.max(0) as usize {
            let idx = (origin as isize + j as isize - pp as isize) as usize;
            exc_out[j] += gain[(2 - i) as usize] * exc_buf[idx];
        }
        let mut tmp3 = nsf as i32;
        if tmp3 > pp + pitch {
            tmp3 = pp + pitch;
        }
        for j in tmp1.max(0) as usize..tmp3.max(0) as usize {
            let idx = (origin as isize + j as isize - pp as isize - pitch as isize) as usize;
            exc_out[j] += gain[(2 - i) as usize] * exc_buf[idx];
        }
    }
}

fn noise_codebook_unquant(exc: &mut [f32], nsf: usize, seed: &mut u32) {
    for e in exc.iter_mut().take(nsf) {
        *e = speex_rand(1.0, seed);
    }
}

fn split_cb_shape_sign_unquant(
    exc: &mut [f32],
    params: SplitCodebookParams,
    _nsf: usize,
    gb: &mut BitReader,
    _seed: &mut u32,
) {
    let mut signs = [0i32; 10];
    let mut ind = [0usize; 10];
    for i in 0..params.nb_subvect {
        signs[i] = if params.have_sign {
            gb.get_bits1() as i32
        } else {
            0
        };
        ind[i] = gb.get_bits(params.shape_bits) as usize;
    }
    for i in 0..params.nb_subvect {
        let s = if signs[i] != 0 { -1.0f32 } else { 1.0 };
        for j in 0..params.subvect_size {
            exc[params.subvect_size * i + j] +=
                s * 0.03125 * f32::from(params.shape_cb[ind[i] * params.subvect_size + j]);
        }
    }
}

// ---------------------------------------------------------------------------
// Pitch enhancement (multicomb) and QMF synthesis
// ---------------------------------------------------------------------------

/// `interp_pitch()`: `exc_buf[origin..]` is the C `exc` pointer.
fn interp_pitch(exc_buf: &[f32], origin: usize, interp: &mut [f32], pitch: i32, len: usize) -> i32 {
    let mut corr = [[0.0f32; 7]; 4];
    for i in 0..7 {
        corr[0][i] = inner_prod_at(
            exc_buf,
            origin,
            origin as isize - pitch as isize - 3 + i as isize,
            len,
        );
    }
    for i in 0..3 {
        for j in 0..7 {
            let i1 = (3 - j as i32).max(0) as usize;
            let i2 = (10 - j as i32).min(7) as usize;
            let mut tmp = 0.0f32;
            for k in i1..i2 {
                tmp += tables::SHIFT_FILT[i * 7 + k] * corr[0][j + k - 3];
            }
            corr[i + 1][j] = tmp;
        }
    }
    let mut maxi = 0usize;
    let mut maxj = 0usize;
    let mut maxcorr = corr[0][0];
    for i in 0..4 {
        for j in 0..7 {
            if corr[i][j] > maxcorr {
                maxcorr = corr[i][j];
                maxi = i;
                maxj = j;
            }
        }
    }
    for i in 0..len {
        let mut tmp = 0.0f32;
        if maxi > 0 {
            for k in 0..7 {
                let idx = (origin as isize + i as isize - (pitch - maxj as i32 + 3) as isize
                    + k as isize
                    - 3) as usize;
                tmp += exc_buf[idx] * tables::SHIFT_FILT[(maxi - 1) * 7 + k];
            }
        } else {
            let idx = (origin as isize + i as isize - (pitch - maxj as i32 + 3) as isize) as usize;
            tmp = exc_buf[idx];
        }
        interp[i] = tmp;
    }
    pitch - maxj as i32 + 3
}

/// `multicomb()`: comb filter enhancer for the narrowband decoder.
fn multicomb(
    exc_buf: &[f32],
    origin: usize,
    new_exc: &mut [f32],
    nsf: usize,
    pitch: i32,
    max_pitch: i32,
    comb_gain: f32,
) {
    let mut iexc = [0.0f32; 4 * NB_SUBFRAME_SIZE];
    let corr_pitch = pitch;

    interp_pitch(exc_buf, origin, &mut iexc, corr_pitch, 80);
    if corr_pitch > max_pitch {
        interp_pitch(exc_buf, origin, &mut iexc[nsf..], 2 * corr_pitch, 80);
    } else {
        interp_pitch(exc_buf, origin, &mut iexc[nsf..], -corr_pitch, 80);
    }

    let iexc0_mag = (1000.0 + inner_prod(&iexc[..nsf], &iexc[..nsf], nsf)).sqrt();
    let iexc1_mag = (1000.0 + inner_prod(&iexc[nsf..], &iexc[nsf..], nsf)).sqrt();
    let exc = &exc_buf[origin..origin + nsf];
    let exc_mag = (1.0 + inner_prod(exc, exc, nsf)).sqrt();
    let corr0 = inner_prod(&iexc[..nsf], exc, nsf);
    let corr1 = inner_prod(&iexc[nsf..], exc, nsf);
    let pgain1 = if corr0 > iexc0_mag * exc_mag {
        1.0
    } else {
        (corr0 / exc_mag) / iexc0_mag
    };
    let pgain2 = if corr1 > iexc1_mag * exc_mag {
        1.0
    } else {
        (corr1 / exc_mag) / iexc1_mag
    };
    let gg1 = exc_mag / iexc0_mag;
    let gg2 = exc_mag / iexc1_mag;
    let (c1, c2) = if comb_gain > 0.0 {
        let c1 = 0.4 * comb_gain + 0.07;
        let c2 = 0.5 + 1.72 * (c1 - 0.07);
        (c1, c2)
    } else {
        (0.0, 0.0)
    };
    let mut g1 = 1.0 - c2 * pgain1 * pgain1;
    let mut g2 = 1.0 - c2 * pgain2 * pgain2;
    g1 = g1.max(c1);
    g2 = g2.max(c1);
    g1 = c1 / g1;
    g2 = c1 / g2;

    let (gain0, gain1) = if corr_pitch > max_pitch {
        (0.7 * g1 * gg1, 0.3 * g2 * gg2)
    } else {
        (0.6 * g1 * gg1, 0.6 * g2 * gg2)
    };
    for i in 0..nsf {
        new_exc[i] = exc[i] + (gain0 * iexc[i]) + (gain1 * iexc[i + nsf]);
    }
    let mut new_ener = compute_rms(&new_exc[..nsf]);
    let mut old_ener = compute_rms(&exc[..nsf]);
    old_ener = old_ener.max(1.0);
    new_ener = new_ener.max(1.0);
    old_ener = old_ener.min(new_ener);
    let ngain = old_ener / new_ener;
    for v in new_exc.iter_mut().take(nsf) {
        *v *= ngain;
    }
}

/// `qmf_synth()`: join the low and high band signals in place.
fn qmf_synth(
    out: &mut [f32],
    frame_size: usize,
    a: &[f32],
    n: usize,
    m: usize,
    mem1: &mut [f32],
    mem2: &mut [f32],
) {
    let m2 = m >> 1;
    let n2 = n >> 1;
    let mut xx1 = vec![0.0f32; n2 + m2];
    let mut xx2 = vec![0.0f32; n2 + m2];

    for i in 0..n2 {
        xx1[i] = out[n2 - 1 - i];
        xx2[i] = out[frame_size + n2 - 1 - i];
    }
    for i in 0..m2 {
        xx1[n2 + i] = mem1[2 * i + 1];
        xx2[n2 + i] = mem2[2 * i + 1];
    }

    for i in (0..n2).step_by(2) {
        let mut y0 = 0.0f32;
        let mut y1 = 0.0f32;
        let mut y2 = 0.0f32;
        let mut y3 = 0.0f32;
        let mut x10 = xx1[n2 - 2 - i];
        let mut x20 = xx2[n2 - 2 - i];

        let mut j = 0usize;
        while j < m2 {
            let a0 = a[2 * j];
            let a1 = a[2 * j + 1];
            let x11 = xx1[n2 - 1 + j - i];
            let x21 = xx2[n2 - 1 + j - i];

            y0 += a0 * (x11 - x21);
            y1 += a1 * (x11 + x21);
            y2 += a0 * (x10 - x20);
            y3 += a1 * (x10 + x20);
            let a0 = a[2 * j + 2];
            let a1 = a[2 * j + 3];
            x10 = xx1[n2 + j - i];
            x20 = xx2[n2 + j - i];

            y0 += a0 * (x10 - x20);
            y1 += a1 * (x10 + x20);
            y2 += a0 * (x11 - x21);
            y3 += a1 * (x11 + x21);
            j += 2;
        }
        out[2 * i] = 2.0 * y0;
        out[2 * i + 1] = 2.0 * y1;
        out[2 * i + 2] = 2.0 * y2;
        out[2 * i + 3] = 2.0 * y3;
    }

    for i in 0..m2 {
        mem1[2 * i + 1] = xx1[i];
        mem2[2 * i + 1] = xx2[i];
    }
}

// ---------------------------------------------------------------------------
// In-band requests
// ---------------------------------------------------------------------------

fn speex_std_stereo(gb: &mut BitReader, stereo: &mut StereoState) {
    let sign = if gb.get_bits1() != 0 { -1.0f32 } else { 1.0 };
    // The C source calls double-precision exp() on a float argument.
    stereo.balance = (f64::from(sign * 0.25 * gb.get_bits(5) as f32)).exp() as f32;
    stereo.e_ratio = tables::E_RATIO_QUANT[gb.get_bits(2) as usize];
}

fn speex_inband_handler(gb: &mut BitReader, stereo: &mut StereoState) {
    let id = gb.get_bits(4);
    if id == SPEEX_INBAND_STEREO {
        speex_std_stereo(gb, stereo);
    } else {
        let adv = if id < 2 {
            1
        } else if id < 8 {
            4
        } else if id < 10 {
            8
        } else if id < 12 {
            16
        } else if id < 14 {
            32
        } else {
            64
        };
        gb.skip_bits(adv);
    }
}

fn speex_default_user_handler(gb: &mut BitReader) {
    let req_size = gb.get_bits(4) as usize;
    gb.skip_bits(5 + 8 * req_size);
}

// ---------------------------------------------------------------------------
// Narrowband decoder (`nb_decode`)
// ---------------------------------------------------------------------------

fn nb_decode(
    st: &mut DecoderState,
    stereo: &mut StereoState,
    gb: &mut BitReader,
    out: &mut [f32],
    mut innov_save: Option<&mut [f32]>,
) -> Result<()> {
    let mut ol_pitch_coef = 0.0f32;
    let mut best_pitch_gain = 0.0f32;
    let mut pitch_average = 0.0f32;
    let mut ol_pitch = 0i32;
    let mut best_pitch = 40i32;
    let mut innov = [0.0f32; NB_SUBFRAME_SIZE];
    let mut exc32 = [0.0f32; NB_SUBFRAME_SIZE];
    let mut interp_qlsp = [0.0f32; NB_ORDER];
    let mut qlsp = [0.0f32; NB_ORDER];
    let mut ak = [0.0f32; NB_ORDER];
    let mut pitch_gain = [0.0f32; 3];

    if st.encode_submode {
        // Search for the next narrowband block (handle requests, skip
        // wideband blocks).
        let m = loop {
            if gb.bits_left() < 5 {
                return Err(Error::InvalidData);
            }
            let mut wideband = gb.get_bits1();
            if wideband != 0 {
                // Skip wideband block (for compatibility).
                let mut submode = gb.get_bits(SB_SUBMODE_BITS) as usize;
                let mut advance = tables::WB_SKIP_TABLE[submode] as i32;
                advance -= SB_SUBMODE_BITS as i32 + 1;
                if advance < 0 {
                    return Err(Error::InvalidData);
                }
                gb.skip_bits(advance as usize);

                if gb.bits_left() < 5 {
                    return Err(Error::InvalidData);
                }
                wideband = gb.get_bits1();
                if wideband != 0 {
                    submode = gb.get_bits(SB_SUBMODE_BITS) as usize;
                    advance = tables::WB_SKIP_TABLE[submode] as i32;
                    advance -= SB_SUBMODE_BITS as i32 + 1;
                    if advance < 0 {
                        return Err(Error::InvalidData);
                    }
                    gb.skip_bits(advance as usize);
                    wideband = gb.get_bits1();
                    if wideband != 0 {
                        return Err(Error::InvalidData);
                    }
                }
            }
            if gb.bits_left() < 4 {
                return Err(Error::InvalidData);
            }
            let m = gb.get_bits(4) as i32;
            if m == 15 {
                // We found a terminator.
                return Err(Error::InvalidData);
            } else if m == 14 {
                // Speex in-band request.
                speex_inband_handler(gb, stereo);
            } else if m == 13 {
                // User in-band request.
                speex_default_user_handler(gb);
            } else if m > 8 {
                return Err(Error::InvalidData);
            } else {
                break m;
            }
        };
        st.submode_id = m as usize;
    }

    // Shift all buffers by one frame.
    st.exc_buf.copy_within(
        NB_FRAME_SIZE..NB_FRAME_SIZE + (2 * NB_PITCH_END as usize + NB_SUBFRAME_SIZE + 12),
        0,
    );

    // Null mode (no transmission): comfort noise, nothing decoded.
    if st.mode.submodes[st.submode_id].is_none() {
        let mut lpc = [0.0f32; NB_ORDER];
        bw_lpc(0.93, &st.interp_qlpc, &mut lpc, NB_ORDER);
        let innov_gain = compute_rms(&st.exc_buf[EXC_IDX..EXC_IDX + NB_FRAME_SIZE]);
        for i in 0..NB_FRAME_SIZE {
            st.exc_buf[EXC_IDX + i] = speex_rand(innov_gain, &mut st.seed);
        }
        let exc: [f32; NB_FRAME_SIZE] = st.exc_buf[EXC_IDX..EXC_IDX + NB_FRAME_SIZE]
            .try_into()
            .unwrap();
        iir_mem(&exc, &lpc, out, NB_FRAME_SIZE, NB_ORDER, &mut st.mem_sp);
        st.count_lost = 0;
        return Ok(());
    }
    let submode = st.mode.submodes[st.submode_id].unwrap();

    // Unquantize LSPs.
    if let Some(kind) = submode.lsp_unquant {
        lsp_unquant(kind, &mut qlsp, NB_ORDER, gb);
    }

    // Damp memory if a frame was lost and the LSP changed too much.
    if st.count_lost != 0 {
        let mut lsp_dist = 0.0f32;
        for i in 0..NB_ORDER {
            lsp_dist += (st.old_qlsp[i] - qlsp[i]).abs();
        }
        // The C source calls double-precision exp() here.
        let arg = -0.2f32 * lsp_dist;
        let fact = (0.6f64 * f64::from(arg).exp()) as f32;
        for i in 0..NB_ORDER {
            st.mem_sp[i] *= fact;
        }
    }

    // Handle first frame and lost-packet case.
    if st.first || st.count_lost != 0 {
        st.old_qlsp = qlsp;
    }

    // Open-loop pitch estimation for low bit-rate pitch coding.
    if submode.lbr_pitch != -1 {
        ol_pitch = NB_PITCH_START + gb.get_bits(7) as i32;
    }
    if submode.forced_pitch_gain != 0 {
        ol_pitch_coef = 0.066667 * gb.get_bits(4) as f32;
    }

    // Global excitation gain.
    let ol_gain = (gb.get_bits(5) as f32 / 3.5).exp();

    for sub in 0..NB_NB_SUBFRAMES {
        let offset = NB_SUBFRAME_SIZE * sub;
        let exc = EXC_IDX + offset;

        st.exc_buf[exc..exc + NB_SUBFRAME_SIZE].fill(0.0);

        // Adaptive codebook contribution.
        let (pit_min, pit_max) = if submode.lbr_pitch != -1 {
            let margin = submode.lbr_pitch;
            if margin != 0 {
                let pit_min = (ol_pitch - margin + 1).max(NB_PITCH_START);
                // Matches the C source: it clamps to NB_PITCH_START, not END.
                let pit_max = (ol_pitch + margin).min(NB_PITCH_START);
                (pit_min, pit_max)
            } else {
                (ol_pitch, ol_pitch)
            }
        } else {
            (NB_PITCH_START, NB_PITCH_END)
        };

        let mut pitch = 0i32;
        match submode.ltp_unquant {
            Some(LtpUnquant::ForcedPitch) => forced_pitch_unquant(
                &mut st.exc_buf,
                exc,
                &mut exc32,
                pit_min,
                ol_pitch_coef,
                NB_SUBFRAME_SIZE,
                &mut pitch,
                &mut pitch_gain,
            ),
            Some(LtpUnquant::Pitch3Tap) => pitch_unquant_3tap(
                &mut st.exc_buf,
                exc,
                &mut exc32,
                pit_min,
                pit_max,
                ol_pitch_coef,
                submode.ltp_param.unwrap(),
                NB_SUBFRAME_SIZE,
                &mut pitch,
                &mut pitch_gain,
                gb,
                st.count_lost,
                offset as i32,
                st.last_pitch_gain,
                0,
            ),
            None => return Err(Error::Bug),
        }

        sanitize_values(&mut exc32, -32000.0, 32000.0, NB_SUBFRAME_SIZE);

        let tmp = gain_3tap_to_1tap(&pitch_gain);

        pitch_average += tmp;
        if (tmp > best_pitch_gain
            && (2 * best_pitch - pitch).abs() >= 3
            && (3 * best_pitch - pitch).abs() >= 4
            && (4 * best_pitch - pitch).abs() >= 5)
            || (tmp > 0.6 * best_pitch_gain
                && ((best_pitch - 2 * pitch).abs() < 3
                    || (best_pitch - 3 * pitch).abs() < 4
                    || (best_pitch - 4 * pitch).abs() < 5))
            || (0.67 * tmp > best_pitch_gain
                && ((2 * best_pitch - pitch).abs() < 3
                    || (3 * best_pitch - pitch).abs() < 4
                    || (4 * best_pitch - pitch).abs() < 5))
        {
            best_pitch = pitch;
            if tmp > best_pitch_gain {
                best_pitch_gain = tmp;
            }
        }

        innov.fill(0.0);

        // Sub-frame gain correction.
        let ener = if submode.have_subframe_gain == 3 {
            let q_energy = gb.get_bits(3) as usize;
            tables::EXC_GAIN_QUANT_SCAL3[q_energy] * ol_gain
        } else if submode.have_subframe_gain == 1 {
            let q_energy = gb.get_bits1() as usize;
            tables::EXC_GAIN_QUANT_SCAL1[q_energy] * ol_gain
        } else {
            ol_gain
        };

        // Fixed codebook contribution.
        match submode.innovation_unquant {
            Some(InnovationUnquant::Noise) => {
                noise_codebook_unquant(&mut innov, NB_SUBFRAME_SIZE, &mut st.seed);
            }
            Some(InnovationUnquant::SplitCbShapeSign) => {
                split_cb_shape_sign_unquant(
                    &mut innov,
                    submode.innovation_params.unwrap(),
                    NB_SUBFRAME_SIZE,
                    gb,
                    &mut st.seed,
                );
            }
            None => return Err(Error::Bug),
        }

        // De-normalize innovation and update excitation.
        signal_mul(&mut innov, ener, NB_SUBFRAME_SIZE);

        // Decode the second codebook (only for some modes).
        if submode.double_codebook {
            let mut innov2 = [0.0f32; NB_SUBFRAME_SIZE];
            match submode.innovation_unquant {
                Some(InnovationUnquant::Noise) => {
                    noise_codebook_unquant(&mut innov2, NB_SUBFRAME_SIZE, &mut st.seed);
                }
                Some(InnovationUnquant::SplitCbShapeSign) => {
                    split_cb_shape_sign_unquant(
                        &mut innov2,
                        submode.innovation_params.unwrap(),
                        NB_SUBFRAME_SIZE,
                        gb,
                        &mut st.seed,
                    );
                }
                None => return Err(Error::Bug),
            }
            signal_mul(&mut innov2, 0.454545 * ener, NB_SUBFRAME_SIZE);
            for i in 0..NB_SUBFRAME_SIZE {
                innov[i] += innov2[i];
            }
        }
        for i in 0..NB_SUBFRAME_SIZE {
            st.exc_buf[exc + i] = exc32[i] + innov[i];
        }
        if let Some(save) = innov_save.as_mut() {
            save[offset..offset + NB_SUBFRAME_SIZE].copy_from_slice(&innov);
        }

        // Vocoder mode.
        if st.submode_id == 1 {
            let mut g = ol_pitch_coef;
            g = av_clipf(1.5 * (g - 0.2), 0.0, 1.0);
            st.exc_buf[exc..exc + NB_SUBFRAME_SIZE].fill(0.0);
            while st.voc_offset < NB_SUBFRAME_SIZE as i32 {
                if st.voc_offset >= 0 {
                    st.exc_buf[exc + st.voc_offset as usize] =
                        (2.0 * ol_pitch as f32).sqrt() * (g * ol_gain);
                }
                st.voc_offset += ol_pitch;
            }
            st.voc_offset -= NB_SUBFRAME_SIZE as i32;
            for i in 0..NB_SUBFRAME_SIZE {
                let exci = st.exc_buf[exc + i];
                st.exc_buf[exc + i] = (0.7 * exci + 0.3 * st.voc_m1)
                    + ((1.0 - 0.85 * g) * innov[i])
                    - 0.15 * g * st.voc_m2;
                st.voc_m1 = exci;
                st.voc_m2 = innov[i];
                st.voc_mean = 0.8 * st.voc_mean + 0.2 * st.exc_buf[exc + i];
                st.exc_buf[exc + i] -= st.voc_mean;
            }
        }
    }

    if st.lpc_enh_enabled && submode.comb_gain > 0.0 && st.count_lost == 0 {
        multicomb(
            &st.exc_buf,
            EXC_IDX - NB_SUBFRAME_SIZE,
            &mut out[..2 * NB_SUBFRAME_SIZE],
            2 * NB_SUBFRAME_SIZE,
            best_pitch,
            40,
            submode.comb_gain,
        );
        multicomb(
            &st.exc_buf,
            EXC_IDX + NB_SUBFRAME_SIZE,
            &mut out[2 * NB_SUBFRAME_SIZE..],
            2 * NB_SUBFRAME_SIZE,
            best_pitch,
            40,
            submode.comb_gain,
        );
    } else {
        out[..NB_FRAME_SIZE].copy_from_slice(
            &st.exc_buf[EXC_IDX - NB_SUBFRAME_SIZE..EXC_IDX - NB_SUBFRAME_SIZE + NB_FRAME_SIZE],
        );
    }

    // If the last packet was lost, re-scale the excitation to obtain the same
    // energy as encoded in ol_gain.
    if st.count_lost != 0 {
        let exc_ener = compute_rms(&st.exc_buf[EXC_IDX..EXC_IDX + NB_FRAME_SIZE]);
        debug_assert!(exc_ener + 1.0 > 0.0);
        let gain = (ol_gain / (exc_ener + 1.0)).min(2.0);
        for i in 0..NB_FRAME_SIZE {
            st.exc_buf[EXC_IDX + i] *= gain;
            out[i] = st.exc_buf[EXC_IDX + i - NB_SUBFRAME_SIZE];
        }
    }

    for sub in 0..NB_NB_SUBFRAMES {
        let offset = NB_SUBFRAME_SIZE * sub;

        lsp_interpolate(
            &st.old_qlsp,
            &qlsp,
            &mut interp_qlsp,
            NB_ORDER,
            sub,
            NB_NB_SUBFRAMES,
            0.002,
        );
        lsp_to_lpc(&interp_qlsp, &mut ak, NB_ORDER);

        // Compute analysis filter at w=pi.
        let mut pi_g = 1.0f32;
        for i in (0..NB_ORDER).step_by(2) {
            pi_g += ak[i + 1] - ak[i];
        }
        st.pi_gain[sub] = pi_g;
        st.exc_rms[sub] =
            compute_rms(&st.exc_buf[EXC_IDX + offset..EXC_IDX + offset + NB_SUBFRAME_SIZE]);

        let sp: [f32; NB_SUBFRAME_SIZE] =
            out[offset..offset + NB_SUBFRAME_SIZE].try_into().unwrap();
        iir_mem(
            &sp,
            &st.interp_qlpc,
            &mut out[offset..offset + NB_SUBFRAME_SIZE],
            NB_SUBFRAME_SIZE,
            NB_ORDER,
            &mut st.mem_sp,
        );

        st.interp_qlpc = ak;
    }

    if st.highpass_enabled {
        let x: [f32; NB_FRAME_SIZE] = out[..NB_FRAME_SIZE].try_into().unwrap();
        highpass(
            &x,
            &mut out[..NB_FRAME_SIZE],
            NB_FRAME_SIZE,
            &mut st.mem_hp,
            if st.is_wideband { 1 } else { 0 },
        );
    }

    // Store the LSPs for interpolation in the next frame.
    st.old_qlsp = qlsp;
    st.count_lost = 0;
    st.last_pitch = best_pitch;
    st.last_pitch_gain = 0.25 * pitch_average;
    st.first = false;
    Ok(())
}

// ---------------------------------------------------------------------------
// Wideband / ultra-wideband decoder (`sb_decode`)
// ---------------------------------------------------------------------------

// The argument list mirrors the C function; splitting it would obscure the port.
#[allow(clippy::too_many_arguments)]
fn sb_decode_in(
    states: &mut [DecoderState],
    stereo: &mut StereoState,
    frame_size_cfg: usize,
    mode_idx: usize,
    gb: &mut BitReader,
    out: &mut [f32],
    packets_left: i32,
    mut innov_save: Option<&mut [f32]>,
) -> Result<()> {
    let (low_states, high_states) = states.split_at_mut(mode_idx);
    let st = &mut high_states[0];
    let mode = st.mode;
    let st_frame_size = st.frame_size;

    let (low_out, high_out) = out.split_at_mut(st_frame_size);

    if st.mode_id > 0 {
        if i64::from(packets_left) * (frame_size_cfg as i64) < 2 * st_frame_size as i64 {
            return Err(Error::InvalidData);
        }
        decode_mode_in(
            low_states,
            stereo,
            frame_size_cfg,
            mode_idx - 1,
            gb,
            low_out,
            packets_left,
            Some(high_out),
        )?;
    }

    if st.encode_submode {
        // Check the "wideband bit".
        let wideband = if gb.bits_left() > 0 {
            gb.show_bits1()
        } else {
            0
        };
        if wideband != 0 {
            // Regular wideband frame, read the submode.
            let _ = gb.get_bits1();
            st.submode_id = gb.get_bits(SB_SUBMODE_BITS) as usize;
        } else {
            // Narrowband frame: "null submode".
            st.submode_id = 0;
        }
        if st.submode_id != 0 && st.mode.submodes[st.submode_id].is_none() {
            return Err(Error::InvalidData);
        }
    }

    // Null mode (no transmission).
    if st.mode.submodes[st.submode_id].is_none() {
        for i in 0..st_frame_size {
            high_out[i] = 1e-15;
        }
        st.first = true;
        let x: Vec<f32> = high_out[..st_frame_size].to_vec();
        iir_mem(
            &x,
            &st.interp_qlpc,
            high_out,
            st_frame_size,
            st.lpc_size,
            &mut st.mem_sp,
        );
        qmf_synth(
            out,
            st_frame_size,
            &tables::H0,
            st.full_frame_size,
            QMF_ORDER,
            &mut st.g0_mem,
            &mut st.g1_mem,
        );
        return Ok(());
    }
    let submode = st.mode.submodes[st.submode_id].unwrap();

    let mut low_pi_gain = [0.0f32; NB_NB_SUBFRAMES];
    let mut low_exc_rms = [0.0f32; NB_NB_SUBFRAMES];
    if st.mode_id > 0 {
        low_pi_gain = low_states[st.mode_id - 1].pi_gain;
        low_exc_rms = low_states[st.mode_id - 1].exc_rms;
    }

    let mut qlsp = [0.0f32; NB_ORDER];
    let mut ak = [0.0f32; NB_ORDER];
    let mut interp_qlsp = [0.0f32; NB_ORDER];

    if let Some(kind) = submode.lsp_unquant {
        lsp_unquant(kind, &mut qlsp, st.lpc_size, gb);
    }

    if st.first {
        st.old_qlsp = qlsp;
    }

    let nb_subframes = st.nb_subframes;
    let subframe_size = st.subframe_size;
    let lpc_size = st.lpc_size;

    for sub in 0..nb_subframes {
        let offset = subframe_size * sub;
        let mut exc = [0.0f32; 80];

        lsp_interpolate(
            &st.old_qlsp,
            &qlsp,
            &mut interp_qlsp,
            lpc_size,
            sub,
            nb_subframes,
            0.05,
        );
        lsp_to_lpc(&interp_qlsp, &mut ak, lpc_size);

        // Response ratio between the low and high filter in the middle of
        // the band (4000 Hz).
        st.pi_gain[sub] = 1.0;
        let mut rh = 1.0f32;
        for i in (0..lpc_size).step_by(2) {
            rh += ak[i + 1] - ak[i];
            st.pi_gain[sub] += ak[i] + ak[i + 1];
        }
        let rl = low_pi_gain[sub];
        let filter_ratio = (rl + 0.01) / (rh + 0.01);

        exc.fill(0.0);

        match submode.innovation_unquant {
            None => {
                let x = gb.get_bits(5);
                let g = (0.125 * (x as f32 - 10.0)).exp() / filter_ratio;
                for i in (0..subframe_size).step_by(2) {
                    exc[i] = mode.folding_gain * high_out[offset + i] * g;
                    exc[i + 1] = -mode.folding_gain * high_out[offset + i + 1] * g;
                }
            }
            Some(kind) => {
                let el = low_exc_rms[sub];
                let mut gc = 0.8736 * tables::GC_QUANT_BOUND[gb.get_bits(4) as usize];
                if subframe_size == 80 {
                    gc *= std::f32::consts::SQRT_2;
                }
                let scale = (gc * el) / filter_ratio;
                match kind {
                    InnovationUnquant::Noise => {
                        noise_codebook_unquant(&mut exc, subframe_size, &mut st.seed);
                    }
                    InnovationUnquant::SplitCbShapeSign => {
                        split_cb_shape_sign_unquant(
                            &mut exc,
                            submode.innovation_params.unwrap(),
                            subframe_size,
                            gb,
                            &mut st.seed,
                        );
                    }
                }
                signal_mul(&mut exc, scale, subframe_size);
                if submode.double_codebook {
                    let mut innov2 = [0.0f32; 80];
                    match kind {
                        InnovationUnquant::Noise => {
                            noise_codebook_unquant(&mut innov2, subframe_size, &mut st.seed);
                        }
                        InnovationUnquant::SplitCbShapeSign => {
                            split_cb_shape_sign_unquant(
                                &mut innov2,
                                submode.innovation_params.unwrap(),
                                subframe_size,
                                gb,
                                &mut st.seed,
                            );
                        }
                    }
                    signal_mul(&mut innov2, 0.4 * scale, subframe_size);
                    for i in 0..subframe_size {
                        exc[i] += innov2[i];
                    }
                }
            }
        }

        if let Some(save) = innov_save.as_mut() {
            save[2 * offset..2 * offset + 2 * subframe_size].fill(0.0);
            for i in 0..subframe_size {
                save[2 * offset + 2 * i] = exc[i];
            }
        }

        let x: Vec<f32> = st.exc_buf[..subframe_size].to_vec();
        iir_mem(
            &x,
            &st.interp_qlpc,
            &mut high_out[offset..offset + subframe_size],
            subframe_size,
            lpc_size,
            &mut st.mem_sp,
        );
        st.exc_buf[..subframe_size].copy_from_slice(&exc[..subframe_size]);
        st.interp_qlpc[..lpc_size].copy_from_slice(&ak[..lpc_size]);
        st.exc_rms[sub] = compute_rms(&st.exc_buf[..subframe_size]);
    }

    qmf_synth(
        out,
        st_frame_size,
        &tables::H0,
        st.full_frame_size,
        QMF_ORDER,
        &mut st.g0_mem,
        &mut st.g1_mem,
    );
    st.old_qlsp = qlsp;
    st.first = false;
    Ok(())
}

/// Dispatch one Speex frame to the narrowband or a wideband layer.
// The argument list mirrors the C function; splitting it would obscure the port.
#[allow(clippy::too_many_arguments)]
fn decode_mode_in(
    states: &mut [DecoderState],
    stereo: &mut StereoState,
    frame_size_cfg: usize,
    mode_idx: usize,
    gb: &mut BitReader,
    out: &mut [f32],
    packets_left: i32,
    innov_save: Option<&mut [f32]>,
) -> Result<()> {
    if mode_idx == 0 {
        nb_decode(&mut states[0], stereo, gb, out, innov_save)
    } else {
        sb_decode_in(
            states,
            stereo,
            frame_size_cfg,
            mode_idx,
            gb,
            out,
            packets_left,
            innov_save,
        )
    }
}

// ---------------------------------------------------------------------------
// Frame-level decode
// ---------------------------------------------------------------------------

fn speex_decode_stereo(data: &mut [f32], frame_size: usize, stereo: &mut StereoState) {
    let balance = stereo.balance;
    let e_ratio = stereo.e_ratio;
    // These two are Q14 with max value just below 2.
    let e_right = 1.0 / (e_ratio * (1.0 + balance)).sqrt();
    let e_left = balance.sqrt() * e_right;

    for i in (0..frame_size).rev() {
        let tmp = data[i];
        stereo.smooth_left = stereo.smooth_left * 0.98 + e_left * 0.02;
        stereo.smooth_right = stereo.smooth_right * 0.98 + e_right * 0.02;
        data[2 * i] = stereo.smooth_left * tmp;
        data[2 * i + 1] = stereo.smooth_right * tmp;
    }
}

fn align4(x: usize) -> usize {
    (x + 3) & !3
}

/// One raw Speex packet decoded to interleaved float samples.
struct DecodedAudio {
    samples: Vec<f32>,
    nb_samples: u32,
}

impl SpeexContext {
    fn decode_packet(&mut self, data: &[u8]) -> Result<DecodedAudio> {
        let mut gb = BitReader::new(data);
        let frames_per_packet = self.frames_per_packet;
        let frame_size = self.frame_size;
        let channels = self.nb_channels;
        // ff_get_buffer() gives FFALIGN(frame_size * fpp, 4) samples per
        // channel; the C decoder writes mono frames at a frame_size stride
        // even when stereo expansion interleaves in place.
        let mut dst = vec![0.0f32; align4(frame_size * frames_per_packet) * channels];

        let mut used = frames_per_packet;
        for i in 0..frames_per_packet {
            decode_mode_in(
                &mut self.st,
                &mut self.stereo,
                frame_size,
                self.mode,
                &mut gb,
                &mut dst[i * frame_size..],
                (frames_per_packet - i) as i32,
                None,
            )?;
            if channels == 2 {
                speex_decode_stereo(&mut dst[i * frame_size..], frame_size, &mut self.stereo);
            }
            if gb.bits_left() < 5 || gb.show_bits(5) == 15 {
                used = i + 1;
                break;
            }
        }

        for v in dst.iter_mut() {
            *v *= 1.0 / 32768.0;
        }
        let nb_samples = frame_size * used;
        dst.truncate(nb_samples * channels);
        Ok(DecodedAudio {
            samples: dst,
            nb_samples: nb_samples as u32,
        })
    }
}

// ---------------------------------------------------------------------------
// Public decoder
// ---------------------------------------------------------------------------

pub struct SpeexDecoder {
    descriptor: CodecDescriptor,
    params: CodecParameters,
    ctx: SpeexContext,
    queue: VecDeque<Frame>,
    draining: bool,
}

impl SpeexDecoder {
    pub fn new(params: CodecParameters) -> Result<Self> {
        if params.codec_id != CodecId::Speex {
            return Err(Error::InvalidData
                .with_context(format!("expected Speex, got {}", params.codec_id.name())));
        }
        let descriptor = CodecDescriptor {
            id: CodecId::Speex,
            media_type: MediaType::Audio,
            name: "speex",
            long_name: "Speex",
            properties: CodecProperties::LOSSY,
            profiles: &[],
        };
        let ctx = SpeexContext::new(&params)?;
        Ok(Self {
            descriptor,
            params,
            ctx,
            queue: VecDeque::new(),
            draining: false,
        })
    }

    fn make_frame(&self, audio: DecodedAudio, packet: &Packet) -> Frame {
        let channels = self.ctx.nb_channels;
        let layout = ChannelLayout::unspec(channels as i32);
        let mut frame = Frame::new_audio(
            audio.nb_samples,
            SampleFormat::Flt,
            self.ctx.rate as u32,
            layout.clone(),
        );
        frame.pts = packet.pts;
        frame.duration = i64::from(audio.nb_samples);

        let mut bytes = Vec::with_capacity(audio.samples.len() * 4);
        for s in &audio.samples {
            bytes.extend_from_slice(&s.to_ne_bytes());
        }
        let linesize = bytes.len();
        frame.data = FrameData::Audio(oxmpeg_core::frame::AudioFrameData {
            planes: vec![FramePlane {
                buffer: Buffer::from_slice(&bytes),
                offset: 0,
                linesize,
            }],
            nb_samples: audio.nb_samples,
            format: SampleFormat::Flt,
            sample_rate: self.ctx.rate as u32,
            channel_layout: layout,
        });
        frame
    }
}

impl Decoder for SpeexDecoder {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<()> {
        let Some(packet) = packet else {
            self.draining = true;
            return Ok(());
        };
        let audio = self.ctx.decode_packet(packet.data.data())?;
        let frame = self.make_frame(audio, packet);
        self.queue.push_back(frame);
        Ok(())
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        if let Some(frame) = self.queue.pop_front() {
            return Ok(frame);
        }
        if self.draining {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.draining = false;
        if let Ok(ctx) = SpeexContext::new(&self.params) {
            self.ctx = ctx;
        }
    }

    fn descriptor(&self) -> &CodecDescriptor {
        &self.descriptor
    }
}

struct SpeexDecoderFactory;

impl DecoderFactory for SpeexDecoderFactory {
    fn descriptor(&self) -> &DecoderDescriptor {
        static DESC: DecoderDescriptor = DecoderDescriptor {
            codec_id: CodecId::Speex,
            name: "speex",
            long_name: "Speex",
            media_type: MediaType::Audio,
            capabilities: CodecCapabilities::DR1.union(CodecCapabilities::CHANNEL_CONF),
            properties: CodecProperties::LOSSY,
            priority: 100,
        };
        &DESC
    }

    fn create(&self, params: CodecParameters) -> Result<Box<dyn Decoder>> {
        Ok(Box::new(SpeexDecoder::new(params)?))
    }
}

inventory::submit!(&SpeexDecoderFactory as &dyn DecoderFactory);
