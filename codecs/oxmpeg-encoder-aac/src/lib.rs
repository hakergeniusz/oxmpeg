#![forbid(unsafe_code)]
//! Native pure-Rust AAC-LC encoder.
//!
//! FFmpeg reference: `libavcodec/aacenc.c`, `libavcodec/aaccoder.c`,
//! `libavcodec/aacpsy.c`, `libavcodec/aacenc_utils.h`,
//! `libavcodec/aacenc_quantization*.h`, `libavcodec/aacencdsp.c`,
//! `libavcodec/aacenctab.c` and `libavcodec/aactab.c` (all
//! LGPL-2.1-or-later).
//!
//! Current scope: up to 8 channels (SCE/CPE/LFE elements, standard channel
//! configurations and PCE), 44.1 kHz, AAC-LC, all four window sequences
//! with sine/KBD windows, TNS, PNS and intensity stereo, no pulse.  The quantizer is FFmpeg's
//! `search_for_quantizers_twoloop` with the `codebook_trellis_rate`
//! sectioner, and the psychoacoustic model is the 3GPP TS26.403-inspired
//! model in `psy3gpp.rs`.

mod bitwriter;
mod coder;
mod is;
mod layout;
mod mdct;
mod pns;
mod psy;
mod psy3gpp;
mod quant;
mod tables;
mod tns;
mod twoloop;
mod windows;

pub use coder::{
    EIGHT_SHORT_SEQUENCE, LONG_START_SEQUENCE, LONG_STOP_SEQUENCE, MAX_SFB_PER_WINDOW, MAX_WINDOWS,
    NUM_SWB_LONG, NUM_SWB_SHORT, ONLY_LONG_SEQUENCE, PsyBand, SingleChannelElement, adjust_pair,
    apply_mid_side_stereo, encode_cpe, encode_lfe, encode_sce, search_for_ms,
    search_for_quantizers_fast,
};
pub use mdct::{MDCT_SCALE, mdct};
pub use psy::{WindowInfo, WindowState, lame_window};
pub use psy3gpp::Psy3gpp;
pub use twoloop::{codebook_trellis_rate, search_for_quantizers_twoloop};
pub use windows::window;

use std::collections::VecDeque;

use oxmpeg_codec::descriptor::{CodecCapabilities, CodecProperties};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder, EncoderDescriptor};
use oxmpeg_codec::registry::EncoderFactory;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::Frame;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::sample_format::SampleFormat;

use crate::bitwriter::BitWriter;
use crate::coder::SingleChannelElement as Sce;
use crate::layout::MAX_CHANNELS;

/// Samples per AAC-LC frame.
pub const FRAME_SIZE: usize = 1024;

/// Default bitrate when the caller does not set one.
pub const DEFAULT_BIT_RATE: i64 = 128_000;

/// The only sample rate supported so far.
pub const SUPPORTED_SAMPLE_RATE: u32 = 44_100;

/// Initial rate-distortion lambda (`s->lambda = 120` in FFmpeg).
const INITIAL_LAMBDA: f32 = 120.0;

/// `CLIP_AVOIDANCE_FACTOR` (`aacenc.h`): attenuation target, the fraction
/// of full scale the loudest window is brought down to.
const CLIP_AVOIDANCE_FACTOR: f32 = 0.95;

/// Full scale of the coded samples.  FFmpeg flags every window peaking
/// above [`CLIP_AVOIDANCE_FACTOR`] (0.95), which covers ordinary full-scale
/// material; measured on this encoder that regresses the decoded SNR without
/// reducing saturation (see `tests/m8_clipping.rs`), so the avoidance engages
/// only once a window exceeds the sample range.
const CLIP_SAMPLE_RANGE: f32 = 1.0;

/// `AAC_CUTOFF_FROM_BITRATE` (`libavcodec/psymodel.h`): the coding bandwidth
/// heuristic used for the psychoacoustic model.
fn aac_cutoff_from_bitrate(bit_rate: i64, channels: usize, sample_rate: u32) -> i64 {
    if bit_rate == 0 {
        return sample_rate as i64 / 2;
    }
    let per_ch = bit_rate / channels as i64;
    let b1 = (per_ch / 5).max(per_ch * 15 / 32 - 5500);
    let b2 = 3000 + per_ch / 4;
    let b3 = 12000 + per_ch / 16;
    b1.min(b2).min(b3).min(22000).min(sample_rate as i64 / 2)
}

/// Build the 3GPP psychoacoustic model for the current rate.
fn new_psy(sample_rate: u32, bit_rate: i64, channels: usize) -> Psy3gpp {
    // FFmpeg derives the psy cutoff from the bitrate when none is set
    // (`AAC_CUTOFF_FROM_BITRATE`, psymodel.h).
    let bandwidth = aac_cutoff_from_bitrate(bit_rate, channels, sample_rate);
    let bandwidth = bandwidth.clamp(8000, sample_rate as i64 / 2) as usize;
    let mut psy = Psy3gpp::new(
        sample_rate,
        bit_rate,
        channels,
        bandwidth,
        &tables::SWB_SIZES_1024_44100,
        &tables::SWB_SIZES_128_44100,
    );
    // Tuned demand scale (280ca7f): the encoder-wide 3.0 replaces the
    // reference 2.5 for every channel, mono/stereo included.
    psy.set_demand_scale(crate::psy3gpp::TUNED_DEMAND_SCALE);
    psy
}

/// Per-packet diagnostic record kept by [`AacEncoder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameLog {
    /// Window sequence of the encoded frame.
    pub window_sequence: u8,
    /// Window grouping (windows per group at group starts).
    pub grouping: [u8; 8],
    /// M/S mode written for the frame: 0 none, 1 per-band mask, 2 all bands.
    pub ms_mode: u8,
    /// Number of scalefactor bands coded as M/S.
    pub ms_bands: u16,
    /// Whether both channels of a CPE shared one ICS (`common_window`).
    pub common_window: bool,
    /// Number of TNS filters accepted per channel.
    pub tns_filters: [u8; 2],
    /// Number of bands coded as perceptual noise, per channel.
    pub pns_bands: [u16; 2],
    /// Number of bands folded into intensity stereo (right channel).
    pub is_bands: u16,
}

/// `apply_only_long_window`.
fn apply_only_long_window(out: &mut [f32; 2 * FRAME_SIZE], audio: &[f32], kb: [bool; 2]) {
    let lwindow = window(FRAME_SIZE, kb[0]);
    let pwindow = window(FRAME_SIZE, kb[1]);
    for i in 0..FRAME_SIZE {
        out[i] = audio[i] * lwindow[i];
        out[FRAME_SIZE + i] = audio[FRAME_SIZE + i] * pwindow[FRAME_SIZE - 1 - i];
    }
}

/// `apply_long_start_window`.
fn apply_long_start_window(out: &mut [f32; 2 * FRAME_SIZE], audio: &[f32], kb: [bool; 2]) {
    let lwindow = window(FRAME_SIZE, kb[1]);
    let swindow = window(128, kb[0]);
    for i in 0..FRAME_SIZE {
        out[i] = audio[i] * lwindow[i];
    }
    out[1024..1024 + 448].copy_from_slice(&audio[1024..1024 + 448]);
    for i in 0..128 {
        out[1024 + 448 + i] = audio[1024 + 448 + i] * swindow[127 - i];
    }
    out[1024 + 576..2048].fill(0.0);
}

/// `apply_long_stop_window`.
fn apply_long_stop_window(out: &mut [f32; 2 * FRAME_SIZE], audio: &[f32], kb: [bool; 2]) {
    let lwindow = window(FRAME_SIZE, kb[0]);
    let swindow = window(128, kb[1]);
    out[0..448].fill(0.0);
    for i in 0..128 {
        out[448 + i] = audio[448 + i] * swindow[i];
    }
    out[576..1024].copy_from_slice(&audio[576..1024]);
    for i in 0..FRAME_SIZE {
        out[FRAME_SIZE + i] = audio[FRAME_SIZE + i] * lwindow[FRAME_SIZE - 1 - i];
    }
}

/// `apply_eight_short_window`.
fn apply_eight_short_window(out: &mut [f32; 2 * FRAME_SIZE], audio: &[f32], kb: [bool; 2]) {
    let swindow = window(128, kb[0]);
    let pwindow = window(128, kb[1]);
    let mut inpos = 448;
    let mut outpos = 0;
    for w in 0..8 {
        let first = if w == 0 { swindow } else { pwindow };
        for i in 0..128 {
            out[outpos + i] = audio[inpos + i] * first[i];
        }
        outpos += 128;
        inpos += 128;
        for i in 0..128 {
            out[outpos + i] = audio[inpos + i] * swindow[127 - i];
        }
        outpos += 128;
    }
}

/// Per-element encoder state, in bitstream order.
struct ElementState {
    /// Element type (`TYPE_SCE`, `TYPE_CPE` or `TYPE_LFE`).
    tag: u8,
    /// Element instance tag written in the element header.
    instance: u8,
    /// Input channel index of each coded channel.
    input: [usize; 2],
    /// Number of coded channels (1 for SCE/LFE, 2 for CPE).
    nch: usize,
    /// Per-channel coder state.
    ch: [Sce; 2],
    /// Block-switching state, one per coded channel.
    window_state: [WindowState; 2],
    /// 3GPP psychoacoustic model, one context per coded channel.
    psy: [Psy3gpp; 2],
    /// Whether both channels of this CPE share one window/ICS.
    common_window: bool,
}

impl ElementState {
    fn new(def: &layout::ElementDef, sample_rate: u32, bit_rate: i64, channels: usize) -> Self {
        let mut window_state = [WindowState::default(), WindowState::default()];
        for ws in &mut window_state {
            ws.set_bitrate(bit_rate, channels);
        }
        Self {
            tag: def.tag,
            instance: def.instance,
            input: def.input,
            nch: def.nch as usize,
            ch: [Sce::default(), Sce::default()],
            window_state,
            psy: [
                new_psy(sample_rate, bit_rate, channels),
                new_psy(sample_rate, bit_rate, channels),
            ],
            common_window: false,
        }
    }
}

/// `AACEncContext` subset for the SCE/CPE/LFE encoder.
pub struct AacEncoder {
    sample_rate: u32,
    bit_rate: i64,
    channels: usize,
    /// Element layout of the input channel layout.
    layout: layout::LayoutDef,
    /// Per-element coder state, in bitstream order.
    elements: Vec<ElementState>,
    /// Per-channel input samples not yet fed into the frame pump.
    input: [Vec<f32>; MAX_CHANNELS],
    /// Per-channel previous 1024 samples (the MDCT overlap half).
    prev: [[f32; FRAME_SIZE]; MAX_CHANNELS],
    /// Current frame waiting for its successor (lookahead), if any.
    cur: Option<[[f32; FRAME_SIZE]; MAX_CHANNELS]>,
    /// Whether `cur` holds real input (FFmpeg's `frame_num != 0`).
    primed: bool,
    draining: bool,
    drained: bool,
    pending: VecDeque<Packet>,
    /// Rate-distortion lambda carried between frames (`s->lambda`).
    lambda: f32,
    /// Presentation timestamp of the next packet, in samples.
    next_pts: i64,
    /// Samples fed by the caller, used to size the padding trim of the last
    /// packet.
    input_samples: u64,
    /// M/S mask of the last encoded frame (`w*16 + g` layout), first CPE.
    ms_mask: [bool; 128],
    /// M/S mode of the last encoded frame, first CPE.
    ms_mode: u8,
    /// Coding bandwidth in Hz (`s->bandwidth`).
    bandwidth: u32,
    /// Bits the previous packet occupied (`s->last_frame_pb_count`).
    last_frame_bits: i32,
    /// Per-packet window decisions, for diagnostics and tests.
    frame_log: Vec<FrameLog>,
    /// Whether TNS is searched and applied (`-aac_tns` in FFmpeg).
    tns_enabled: bool,
    /// Whether perceptual noise substitution is searched (`-aac_pns`).
    pns_enabled: bool,
    /// Stereo PNS correlation gate, or `None` to disable the gate
    /// (see [`pns::stereo_pns_blocked`]).
    pns_stereo_corr: Option<f32>,
    /// Shared PNS LCG state (`s->random_state`), persistent across frames.
    random_state: u32,
    /// Whether intensity stereo is searched (`-aac_is`).
    is_enabled: bool,
    /// Whether near-clipping windows are attenuated and coded
    /// round-to-zero (`avoid_clipping` in FFmpeg; no option there).
    clip_avoidance: bool,
    /// Intensity-stereo mask of the last encoded frame.
    is_mask: [bool; 128],
    /// Rate-control retry count of every packet encoded so far.
    rc_iters: Vec<u8>,
}

impl AacEncoder {
    /// Create an encoder from a builder.
    pub fn new(b: &EncoderBuilder) -> Result<Self> {
        if layout::sample_rate_index(b.sample_rate).is_none() {
            return Err(Error::InvalidArgument);
        }
        let channels = b.channel_layout.nb_channels as usize;
        if channels == 0 || channels > MAX_CHANNELS {
            return Err(Error::InvalidArgument);
        }
        let layout = layout::layout_def(&b.channel_layout).ok_or(Error::InvalidArgument)?;
        let bit_rate = if b.bit_rate > 0 {
            b.bit_rate
        } else {
            DEFAULT_BIT_RATE
        };
        let elements: Vec<ElementState> = layout
            .elements
            .iter()
            .map(|def| ElementState::new(def, b.sample_rate, bit_rate, channels))
            .collect();
        Ok(Self {
            sample_rate: b.sample_rate,
            bit_rate,
            channels,
            layout,
            elements,
            input: std::array::from_fn(|_| Vec::new()),
            prev: [[0.0; FRAME_SIZE]; MAX_CHANNELS],
            cur: None,
            primed: false,
            draining: false,
            drained: false,
            pending: VecDeque::new(),
            lambda: INITIAL_LAMBDA,
            next_pts: 0,
            input_samples: 0,
            ms_mask: [false; 128],
            ms_mode: 0,
            bandwidth: aac_cutoff_from_bitrate(bit_rate, channels, b.sample_rate)
                .clamp(8000, b.sample_rate as i64 / 2) as u32,
            last_frame_bits: 0,
            frame_log: Vec::new(),
            // Measured on the audiogen fixtures at 128/192/512 kbit/s with
            // the M9 stddev metric: TNS moves stddev by at most 0.5% and is
            // slightly worse on mono at 128 kbit/s (2168.96 vs 2159.42), so
            // it is off by default.  FFmpeg's -aac_tns defaults to 1;
            // tests/m4_tns.rs exercises the search with set_tns_enabled(true).
            tns_enabled: false,
            // Measured the same way: PNS helps mono at 128 kbit/s (2127.95
            // vs 2159.42) but badly hurts stereo at 128 kbit/s (4392.13 vs
            // 3035.12), so it stays off by default.  This is not about the M1
            // ffprobe duration bound: PNS's smaller first frame reads 11.2%
            // long there and still passes, and M1's exact duration comes from
            // the demuxer packet timeline.  tests/m5_pns.rs enables it with
            // set_pns_enabled.
            pns_enabled: false,
            pns_stereo_corr: Some(crate::pns::PNS_STEREO_CORR_THRESHOLD),
            random_state: 0x1f2e_3d4c,
            is_enabled: true,
            clip_avoidance: true,
            is_mask: [false; 128],
            rc_iters: Vec::new(),
        })
    }

    /// Window sequence and grouping of every packet encoded so far.
    pub fn frame_log(&self) -> &[FrameLog] {
        &self.frame_log
    }

    /// Rate-control retry count of every packet encoded so far (0 means the
    /// first attempt was already within 10% and the loop broke early).
    pub fn rc_iterations(&self) -> &[u8] {
        &self.rc_iters
    }

    /// Enable or disable temporal noise shaping.  TNS is off by default
    /// here (see `tns_enabled`); FFmpeg exposes the same switch as
    /// `-aac_tns` and defaults it on.
    pub fn set_tns_enabled(&mut self, enabled: bool) {
        self.tns_enabled = enabled;
    }

    /// Enable or disable perceptual noise substitution.  PNS is off by
    /// default here (see `pns_enabled`); FFmpeg exposes the same switch as
    /// `-aac_pns`.
    pub fn set_pns_enabled(&mut self, enabled: bool) {
        self.pns_enabled = enabled;
    }

    /// Set the stereo PNS correlation gate, or `None` to disable it.
    pub fn set_pns_stereo_corr(&mut self, threshold: Option<f32>) {
        self.pns_stereo_corr = threshold;
    }

    /// Enable or disable intensity stereo.  On by default, like FFmpeg's
    /// `-aac_is`.
    pub fn set_is_enabled(&mut self, enabled: bool) {
        self.is_enabled = enabled;
    }

    /// Enable or disable clipping avoidance.  On by default; FFmpeg has no
    /// switch for it.  Exposed so tests can measure the encoded output with
    /// and without it.
    pub fn set_clip_avoidance_enabled(&mut self, enabled: bool) {
        self.clip_avoidance = enabled;
    }

    /// Append one audio frame's samples, converted to per-channel `f32`.
    fn push_frame(&mut self, frame: &Frame) -> Result<()> {
        let audio = frame.audio().ok_or(Error::InvalidData)?;
        if audio.channel_layout.nb_channels as usize != self.channels {
            return Err(Error::InvalidArgument);
        }
        let n = audio.nb_samples as usize;
        match audio.format {
            SampleFormat::Fltp => {
                for (c, input) in self.input.iter_mut().enumerate().take(self.channels) {
                    let plane = audio.planes.get(c).ok_or(Error::InvalidData)?;
                    let data = &plane.buffer.data()[plane.offset..];
                    for v in data.chunks_exact(4).take(n) {
                        input.push(f32::from_ne_bytes(v.try_into().unwrap()));
                    }
                }
            }
            SampleFormat::Flt | SampleFormat::S16 => {
                // Interleaved: one plane holding frame-major samples.
                let plane = audio.planes.first().ok_or(Error::InvalidData)?;
                let data = &plane.buffer.data()[plane.offset..];
                let bytes = if audio.format == SampleFormat::Flt {
                    4
                } else {
                    2
                };
                let stride = bytes * self.channels;
                for sample in data.chunks_exact(stride).take(n) {
                    for c in 0..self.channels {
                        let raw = &sample[c * bytes..(c + 1) * bytes];
                        let v = if bytes == 4 {
                            f32::from_ne_bytes(raw.try_into().unwrap())
                        } else {
                            i16::from_ne_bytes(raw.try_into().unwrap()) as f32 / 32768.0
                        };
                        self.input[c].push(v);
                    }
                }
            }
            _ => return Err(Error::PatchwelcomeNotImplemented),
        }
        self.input_samples += n as u64;
        Ok(())
    }

    /// Feed one 1024-sample block per channel into the pump.
    ///
    /// The priming convention follows M1: the first frame becomes the
    /// overlap half (`prev`) and the first packet encodes `[f0, f1]`, so the
    /// packet timeline matches the M1 test's frame alignment.  `have_la`
    /// mirrors FFmpeg's `la = frame ? ... : NULL`: while draining the
    /// lookahead is unavailable and block switching reuses the previous type.
    fn feed_frame(
        &mut self,
        frame: [[f32; FRAME_SIZE]; MAX_CHANNELS],
        have_la: bool,
    ) -> Result<()> {
        if !self.primed {
            // First frame only primes the overlap buffer.
            self.prev = frame;
            self.primed = true;
            return Ok(());
        }
        match self.cur.replace(frame) {
            None => {}
            Some(cur) => {
                // The lookahead for block switching and short windows is the
                // tail of the current frame plus the next one:
                // `la = samples + 1024 + 512`, per channel.
                let next = self.cur.as_ref().expect("replaced with the new frame");
                let la = have_la.then(|| {
                    let mut la = [[0.0f32; FRAME_SIZE + 512]; MAX_CHANNELS];
                    for c in 0..self.channels {
                        la[c][..512].copy_from_slice(&cur[c][512..]);
                        la[c][512..].copy_from_slice(&next[c]);
                    }
                    la
                });
                self.encode_frame(&cur, la.as_ref())?;
                self.prev = cur;
            }
        }
        Ok(())
    }

    /// Encode every complete 1024-sample frame in `input`.
    fn process_available(&mut self) -> Result<()> {
        while (0..self.channels).all(|c| self.input[c].len() >= FRAME_SIZE) {
            let mut cur = [[0.0f32; FRAME_SIZE]; MAX_CHANNELS];
            for c in 0..self.channels {
                cur[c].copy_from_slice(&self.input[c][..FRAME_SIZE]);
                self.input[c].drain(..FRAME_SIZE);
            }
            self.feed_frame(cur, true)?;
        }
        Ok(())
    }

    /// Flush the tail: a zero-padded partial frame, the held frame and the
    /// final overlap frame.
    fn drain(&mut self) -> Result<()> {
        if self.drained {
            return Ok(());
        }
        if !self.input[0].is_empty() {
            let mut cur = [[0.0f32; FRAME_SIZE]; MAX_CHANNELS];
            let n = self.input[0].len().min(FRAME_SIZE);
            for (c, input) in self.input.iter_mut().enumerate().take(self.channels) {
                let m = input.len().min(n);
                cur[c][..m].copy_from_slice(&input[..m]);
                input.clear();
            }
            self.feed_frame(cur, true)?;
        }
        while let Some(cur) = self.cur.take() {
            self.encode_frame(&cur, None)?;
            self.prev = cur;
        }
        if self.primed {
            // Final overlap half, so the last frame decodes completely.
            self.encode_frame(&[[0.0; FRAME_SIZE]; MAX_CHANNELS], None)?;
        }
        // The last packet carries the padding: everything the coded frames
        // hold beyond the real input samples. There is no priming delay to
        // trim: decoded frame k already reconstructs source frame k (the
        // first frame is only the low-quality warm-up frame).
        let trailing = (self.next_pts as u64).saturating_sub(self.input_samples);
        if let Some(last) = self.pending.back_mut() {
            last.trim_end = trailing.min(u64::from(u32::MAX)) as u32;
        }
        self.drained = true;
        Ok(())
    }

    /// Window + MDCT + quantize + rate control + bitstream for one frame
    /// (`aac_encode_frame` inner body).
    ///
    /// `la` is the block-switching lookahead (`samples + 1024 + 512`), `None`
    /// while draining.
    fn encode_frame(
        &mut self,
        cur: &[[f32; FRAME_SIZE]; MAX_CHANNELS],
        la: Option<&[[f32; FRAME_SIZE + 512]; MAX_CHANNELS]>,
    ) -> Result<()> {
        // Block switching (FFmpeg's LAME-based psy window decision), one
        // state per coded channel.
        let mut wi = [WindowInfo::default(); MAX_CHANNELS];
        for el in &mut self.elements {
            for ch in 0..el.nch {
                let ic = el.input[ch];
                let prev_seq = el.ch[ch].window_sequence;
                wi[ic] =
                    psy::lame_window(&mut el.window_state[ch], la.map(|l| &l[ic][..]), prev_seq);
            }
        }
        // A CPE shares one ICS only when both channels decided the same
        // window sequence, shape and grouping (`aacenc.c`).
        for el in &mut self.elements {
            el.common_window = el.nch == 2
                && wi[el.input[0]].window_type[0] == wi[el.input[1]].window_type[0]
                && wi[el.input[0]].window_shape == wi[el.input[1]].window_shape
                && (0..wi[el.input[0]].num_windows)
                    .all(|w| wi[el.input[0]].grouping[w] == wi[el.input[1]].grouping[w]);
        }

        // Window the 3072-sample buffer (prev | cur | next) and transform.
        // The windowed time-domain frame is kept for the TNS direction
        // decision, the spectrum for the rate-control retries.
        let mut wbufs = [[0.0f32; 2 * FRAME_SIZE]; MAX_CHANNELS];
        for el in &mut self.elements {
            for ch in 0..el.nch {
                let ic = el.input[ch];
                let wbuf = &mut wbufs[ic];
                let kb = [wi[ic].window_shape != 0, el.ch[ch].use_kb_window[0]];
                el.ch[ch].set_window(wi[ic].window_type[0], kb, wi[ic].grouping);
                let mut audio = [0.0f32; 3 * FRAME_SIZE];
                audio[..FRAME_SIZE].copy_from_slice(&self.prev[ic]);
                audio[FRAME_SIZE..2 * FRAME_SIZE].copy_from_slice(&cur[ic]);
                if let Some(la) = la {
                    audio[2 * FRAME_SIZE..].copy_from_slice(&la[ic][512..]);
                }
                // Clipping risk (`aacenc.c`): the peak of the 2048-sample MDCT
                // input, in 2048/num_windows chunks starting every 128 samples
                // (FFmpeg's exact indexing, including its overlap for short
                // windows).  A window above the sample range is coded
                // round-to-zero and the loudest one sets the first-attempt
                // attenuation.
                let mut clip_peak = 0.0f32;
                let wlen = 2 * FRAME_SIZE / el.ch[ch].num_windows;
                for w in 0..el.ch[ch].num_windows {
                    let max = audio[w * 128..w * 128 + wlen]
                        .iter()
                        .fold(0.0f32, |m, &v| m.max(v.abs()));
                    if self.clip_avoidance && max > CLIP_SAMPLE_RANGE {
                        el.ch[ch].window_clipping[w] = 1;
                        clip_peak = clip_peak.max(max);
                    } else {
                        el.ch[ch].window_clipping[w] = 0;
                    }
                }
                el.ch[ch].clip_avoidance_factor = if clip_peak > CLIP_SAMPLE_RANGE {
                    CLIP_AVOIDANCE_FACTOR / clip_peak
                } else {
                    1.0
                };
                match el.ch[ch].window_sequence {
                    ONLY_LONG_SEQUENCE => apply_only_long_window(wbuf, &audio, kb),
                    LONG_START_SEQUENCE => apply_long_start_window(wbuf, &audio, kb),
                    EIGHT_SHORT_SEQUENCE => apply_eight_short_window(wbuf, &audio, kb),
                    _ => apply_long_stop_window(wbuf, &audio, kb),
                }
                if el.ch[ch].window_sequence == EIGHT_SHORT_SEQUENCE {
                    for i in (0..FRAME_SIZE).step_by(128) {
                        mdct(&wbuf[i * 2..i * 2 + 256], &mut el.ch[ch].coeffs[i..i + 128]);
                    }
                } else {
                    mdct(wbuf, &mut el.ch[ch].coeffs);
                }
            }
        }

        // Psychoacoustic analysis, once per coded channel.  The reference
        // hands each channel the previous frame's bit count divided by the
        // channel count.
        let mut bands = [[PsyBand::default(); 128]; MAX_CHANNELS];
        for el in &mut self.elements {
            for ch in 0..el.nch {
                let ic = el.input[ch];
                el.psy[ch].begin_frame();
                el.psy[ch].analyze(
                    &el.ch[ch],
                    &wi[ic],
                    self.last_frame_bits / self.channels as i32,
                    &mut bands[ic],
                );
            }
        }

        // TNS: search and filter the pristine spectrum before quantization,
        // so the quantizer allocates on the coefficients actually coded.  The
        // decoder inverts M/S first and TNS afterwards (aacdec.c applies TNS
        // at output time), which matches this order.  `finalize_bands` raises
        // max_sfb so the decoder's filter range equals the encoder's.
        let mut tns_filters = [0u8; MAX_CHANNELS];
        // Pristine spectra: `psy_pristine` is the reference's pre-TNS input
        // to the psy model, `pristine` the TNS-filtered spectrum the
        // quantizer allocates on.  Every rate-control retry restores from
        // them.
        let mut psy_pristine = [[0.0f32; FRAME_SIZE]; MAX_CHANNELS];
        let mut pristine = [[0.0f32; FRAME_SIZE]; MAX_CHANNELS];
        for el in &mut self.elements {
            for ch in 0..el.nch {
                let ic = el.input[ch];
                psy_pristine[ic] = el.ch[ch].coeffs;
                if self.tns_enabled {
                    let mmm = crate::tns::tns_max_bands(&el.ch[ch]);
                    crate::tns::search_for_tns(&mut el.ch[ch], &bands[ic], &wbufs[ic]);
                    crate::tns::apply_tns(&mut el.ch[ch], mmm);
                    tns_filters[ic] = el.ch[ch]
                        .tns
                        .order
                        .iter()
                        .flatten()
                        .filter(|&&o| o != 0)
                        .count() as u8;
                } else {
                    el.ch[ch].tns = crate::tns::Tns::default();
                }
                pristine[ic] = el.ch[ch].coeffs;
            }
        }

        // Rate control (FFmpeg's ABR branch, the default because
        // bit_rate_tolerance is non-zero): quantize, measure and retry until
        // the frame lands in the bit corridor.  Every retry restores the
        // pristine spectra, re-runs the stateful psy model and re-quantizes;
        // when the frame still overflows the decoder buffer after the lambda
        // retries, the bandwidth is reduced and the frame re-encoded.
        let cap: i32 = 6144 * self.channels as i32 - 3;
        let rate_bits =
            ((self.bit_rate * FRAME_SIZE as i64 / self.sample_rate as i64) as i32).min(cap);
        let mut its = 0i32;
        let mut cutoff = 1024usize;
        let mut bw;
        let n_elements = self.elements.len();
        let mut ms_masks = vec![[false; 128]; n_elements];
        let mut is_masks = vec![[false; 128]; n_elements];
        let mut ms_modes = vec![0u8; n_elements];
        loop {
            if its > 0 {
                // Retry: restore the pristine spectra (PNS and the stereo
                // tools rewrite coefficients in place), re-apply a bandwidth
                // reduction, and re-run the psy model.  Its carried state is
                // rewound to the frame start (see `Psy3gpp::begin_frame`), so
                // it advances exactly once per frame as in the reference.
                if cutoff < 1024 {
                    for el in &mut self.elements {
                        for ch in 0..el.nch {
                            let ic = el.input[ch];
                            let nw = el.ch[ch].num_windows;
                            let len = FRAME_SIZE / nw;
                            let cut = cutoff / nw;
                            for w in 0..nw {
                                psy_pristine[ic][w * len + cut..(w + 1) * len].fill(0.0);
                                pristine[ic][w * len + cut..(w + 1) * len].fill(0.0);
                            }
                        }
                    }
                }
                for el in &mut self.elements {
                    for ch in 0..el.nch {
                        el.ch[ch].coeffs = psy_pristine[el.input[ch]];
                    }
                }
                for el in &mut self.elements {
                    for ch in 0..el.nch {
                        let ic = el.input[ch];
                        el.psy[ch].analyze(
                            &el.ch[ch],
                            &wi[ic],
                            self.last_frame_bits / self.channels as i32,
                            &mut bands[ic],
                        );
                    }
                }
                // The reference clears the PNS/intensity codebooks before
                // each retry; the quantizer only rewrites bands it codes.
                for el in &mut self.elements {
                    for ch in 0..el.nch {
                        for bt in &mut el.ch[ch].band_type {
                            if *bt > coder::RESERVED_BT {
                                *bt = 0;
                            }
                        }
                    }
                }
            }

            // Corridor centre: the psy bit demand scaled by the current
            // lambda (the reference recomputes it on every retry).
            let mut target_bits = 0i32;
            let mut psy_alloc = [0i32; MAX_CHANNELS];
            for el in &mut self.elements {
                for ch in 0..el.nch {
                    let ic = el.input[ch];
                    psy_alloc[ic] = el.psy[ch].bitres_alloc();
                    if psy_alloc[ic] > 0 {
                        target_bits += (psy_alloc[ic] as f32 * (self.lambda / 120.0)) as i32;
                    }
                }
            }
            let too_many = target_bits.max(rate_bits).min(cap);
            let too_few = (rate_bits - rate_bits / 4).max(target_bits).min(too_many);

            bw = BitWriter::with_capacity(1024);
            if self.layout.needs_pce() {
                let sampling_index =
                    layout::sample_rate_index(self.sample_rate).ok_or(Error::InvalidArgument)?;
                layout::write_pce(&mut bw, &self.layout, sampling_index);
            }
            for ei in 0..n_elements {
                ms_masks[ei].fill(false);
                is_masks[ei].fill(false);
                let el = &mut self.elements[ei];
                let pair_bands = [bands[el.input[0]], bands[el.input[el.nch.min(1)]]];
                // Every attempt starts from the pristine spectrum: M/S
                // rewrites the coefficients in place.  Candidacy uses this
                // iteration's lambda; the psy bands are untouched by the
                // quantizer.  Both channels are marked (and the stereo gate
                // applied) before the quantizer, which reads `can_pns` for its
                // noise-band estimates and zeroing pass.
                for ch in 0..el.nch {
                    let ic = el.input[ch];
                    el.ch[ch].coeffs = pristine[ic];
                    // FFmpeg attenuates a near-clipping spectrum once, before
                    // the retry loop, and every retry restores the unattenuated
                    // `pcoeffs`, so the attenuation only survives on the first
                    // attempt.  The round-to-zero window flags persist for all
                    // attempts (they act in `encode_spectral_coeffs`).
                    if its == 0 && self.clip_avoidance {
                        let factor = el.ch[ch].clip_avoidance_factor;
                        if factor < 1.0 {
                            for v in &mut el.ch[ch].coeffs {
                                *v *= factor;
                            }
                        }
                    }
                    if self.pns_enabled {
                        crate::pns::mark_pns(
                            &mut el.ch[ch],
                            &bands[ic],
                            self.lambda,
                            self.sample_rate,
                            self.bandwidth,
                        );
                    } else {
                        el.ch[ch].can_pns = [0; 128];
                    }
                }
                let mut pns_blocked = [false; 128];
                if self.pns_enabled
                    && el.nch == 2
                    && el.common_window
                    && let Some(threshold) = self.pns_stereo_corr
                {
                    pns_blocked = crate::pns::stereo_pns_blocked(&el.ch[0], &el.ch[1], threshold);
                    for sce in &mut el.ch[..2] {
                        for (idx, &blocked) in pns_blocked.iter().enumerate() {
                            if blocked {
                                sce.can_pns[idx] = 0;
                            }
                        }
                    }
                }
                for ch in 0..el.nch {
                    let ic = el.input[ch];
                    search_for_quantizers_twoloop(
                        &mut el.ch[ch],
                        &bands[ic],
                        self.lambda,
                        self.bit_rate,
                        self.sample_rate,
                        self.channels,
                        self.bandwidth,
                        psy_alloc[ic],
                        self.pns_enabled,
                    );
                }
                if self.pns_enabled {
                    for ch in 0..el.nch {
                        crate::pns::search_for_pns(
                            &mut el.ch[ch],
                            &bands[el.input[ch]],
                            self.lambda,
                            self.sample_rate,
                            self.bandwidth,
                            &mut self.random_state,
                            &pns_blocked,
                        );
                    }
                }
                if el.nch == 2 && el.common_window {
                    if self.is_enabled {
                        crate::is::search_for_intensity_stereo(
                            &mut el.ch,
                            &pair_bands,
                            &mut ms_masks[ei],
                            &mut is_masks[ei],
                            self.lambda,
                            self.sample_rate,
                        );
                        crate::is::apply_intensity_stereo(&mut el.ch, &is_masks[ei], &ms_masks[ei]);
                    }
                    search_for_ms(
                        &mut el.ch,
                        &pair_bands,
                        &mut ms_masks[ei],
                        &is_masks[ei],
                        self.lambda,
                    );
                    apply_mid_side_stereo(&mut el.ch, &ms_masks[ei], &is_masks[ei]);
                }
                for ch in 0..el.nch {
                    el.ch[ch].finalize_bands();
                }
                ms_modes[ei] = if el.nch == 2 && el.common_window {
                    adjust_pair(&mut el.ch, &ms_masks[ei])
                } else {
                    0
                };
                match el.tag {
                    layout::TYPE_CPE => encode_cpe(
                        &mut bw,
                        &mut el.ch,
                        el.common_window,
                        ms_modes[ei],
                        &ms_masks[ei],
                        self.lambda,
                        el.instance,
                    ),
                    layout::TYPE_LFE => {
                        encode_lfe(&mut bw, &mut el.ch[0], self.lambda, el.instance)
                    }
                    _ => encode_sce(&mut bw, &mut el.ch[0], self.lambda, el.instance),
                }
            }
            let frame_bits = bw.bit_count() as i32;

            // Still over the decoder buffer after every lambda retry: shed
            // bandwidth and try again (an empty spectrum always fits).
            if frame_bits >= cap && its >= 16 && cutoff > 0 {
                cutoff = cutoff * 3 / 4;
                its += 1;
                continue;
            }

            // Corridor with the ABR hysteresis.
            let too_few_bits = too_few - too_few / 8;
            let too_many_bits = too_many + too_many / 2;
            let retry = its == 0
                || (its < 5 && (frame_bits < too_few_bits || frame_bits > too_many_bits))
                || (frame_bits >= cap && its < 16);
            if !retry {
                break;
            }
            let mut ratio = rate_bits as f32 / frame_bits as f32;
            if frame_bits >= too_few_bits && frame_bits <= too_many_bits {
                // Steady-state Q-scale tracking: adjust slowly.
                ratio = ratio.sqrt().sqrt().clamp(0.9, 1.1);
            } else {
                ratio = ratio.sqrt();
            }
            if frame_bits >= cap {
                self.lambda = self.lambda.min(INITIAL_LAMBDA);
                ratio = ratio.min(0.9f32.min(cap as f32 / frame_bits as f32));
            }
            self.lambda = (self.lambda * ratio).clamp(f32::EPSILON, 65536.0);
            if ratio > 0.9 && ratio < 1.1 {
                break;
            }
            its += 1;
        }
        // A bandwidth-reduced frame leaves lambda at the nominal value.
        if cutoff < 1024 {
            self.lambda = INITIAL_LAMBDA;
        }
        self.rc_iters.push(its.min(255) as u8);

        // End element, byte alignment.
        bw.put_bits(3, 7); // TYPE_END
        bw.align();
        self.last_frame_bits = bw.bit_count() as i32;
        let data = bw.finish();
        self.ms_mask = ms_masks.first().copied().unwrap_or([false; 128]);
        self.ms_mode = ms_modes.first().copied().unwrap_or(0);
        self.is_mask = is_masks.first().copied().unwrap_or([false; 128]);
        let mut is_bands = 0u16;
        let mut pns_bands = [0u16; 2];
        let mut coded_channel = 0usize;
        for el in &self.elements {
            if el.nch == 2 {
                let sce = &el.ch[1];
                let mut w = 0;
                while w < sce.num_windows {
                    for g in 0..sce.max_sfb {
                        let bt = sce.band_type[w * 16 + g];
                        if bt == coder::INTENSITY_BT || bt == coder::INTENSITY_BT2 {
                            is_bands += 1;
                        }
                    }
                    w += sce.group_len[w] as usize;
                }
            }
            for ch in 0..el.nch {
                let sce = &el.ch[ch];
                let mut count = 0u16;
                let mut w = 0;
                while w < sce.num_windows {
                    for g in 0..sce.max_sfb {
                        if sce.band_type[w * 16 + g] == coder::NOISE_BT {
                            count += 1;
                        }
                    }
                    w += sce.group_len[w] as usize;
                }
                if coded_channel < 2 {
                    pns_bands[coded_channel] = count;
                }
                coded_channel += 1;
            }
        }
        let mut tns_log = [0u8; 2];
        let logged = self.channels.min(2);
        tns_log[..logged].copy_from_slice(&tns_filters[..logged]);
        self.frame_log.push(FrameLog {
            window_sequence: wi[0].window_type[0],
            grouping: wi[0].grouping,
            ms_mode: self.ms_mode,
            ms_bands: ms_masks
                .iter()
                .map(|m| m.iter().filter(|&&b| b).count() as u16)
                .sum(),
            common_window: self.elements.iter().any(|e| e.nch == 2 && e.common_window),
            tns_filters: tns_log,
            pns_bands,
            is_bands,
        });

        let mut pkt = Packet::from_slice(&data);
        pkt.pts = self.next_pts;
        pkt.dts = self.next_pts;
        pkt.duration = FRAME_SIZE as i64;
        pkt.flags.insert(PacketFlags::KEY);
        self.next_pts += FRAME_SIZE as i64;
        self.pending.push_back(pkt);
        Ok(())
    }
}
impl Encoder for AacEncoder {
    fn send_frame(&mut self, frame: Option<&Frame>) -> Result<()> {
        match frame {
            Some(frame) => {
                if self.draining {
                    return Err(Error::InvalidArgument);
                }
                self.push_frame(frame)?;
                self.process_available()
            }
            None => {
                self.draining = true;
                self.drain()
            }
        }
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        if let Some(pkt) = self.pending.pop_front() {
            return Ok(pkt);
        }
        if self.draining && self.drained {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }

    /// AudioSpecificConfig for the stream: AAC-LC, 44.1 kHz and the channel
    /// configuration. MP4 stores it as the `esds` DecoderSpecificInfo.
    fn extradata(&self) -> Option<Vec<u8>> {
        // 5 bits object type (2 = AAC-LC), 4 bits sampling frequency index
        // (4 = 44100 Hz), 4 bits channel configuration, then the three
        // GASpecificConfig flags.
        //
        // PCE layouts carry configuration 0 and append the PCE inside the
        // config (`put_audio_specific_config`): decoders read it during
        // initialization, before the first raw block is seen. A bare
        // channel count would instead claim a standard config the stream
        // does not use (e.g. 6 for 5.1(side)).
        let mut bw = BitWriter::new();
        bw.put_bits(5, 2); // AAC-LC
        bw.put_bits(4, 4); // 44100 Hz
        bw.put_bits(4, u32::from(self.layout.chan_config));
        bw.put_bits(1, 0); // frame length: 1024 samples
        bw.put_bits(1, 0); // does not depend on core coder
        bw.put_bits(1, 0); // no extension
        if self.layout.needs_pce() {
            let sampling_index = layout::sample_rate_index(self.sample_rate)?;
            layout::write_pce_body(&mut bw, &self.layout, sampling_index);
        }
        Some(bw.finish())
    }

    fn flush(&mut self) {
        for input in &mut self.input {
            input.clear();
        }
        self.prev = [[0.0; FRAME_SIZE]; MAX_CHANNELS];
        self.cur = None;
        self.primed = false;
        self.draining = false;
        self.drained = false;
        self.pending.clear();
        self.lambda = INITIAL_LAMBDA;
        self.next_pts = 0;
        self.input_samples = 0;
        for el in &mut self.elements {
            for ch in 0..el.nch {
                el.ch[ch].reset();
                el.ch[ch].set_window(ONLY_LONG_SEQUENCE, [false; 2], [1, 0, 0, 0, 0, 0, 0, 0]);
                el.window_state[ch].reset();
                el.window_state[ch].set_bitrate(self.bit_rate, self.channels);
                el.psy[ch] = new_psy(self.sample_rate, self.bit_rate, self.channels);
            }
            el.common_window = false;
        }
        self.ms_mask = [false; 128];
        self.ms_mode = 0;
        self.is_mask = [false; 128];
        self.last_frame_bits = 0;
        self.random_state = 0x1f2e_3d4c;
        self.frame_log.clear();
        self.rc_iters.clear();
    }
}

struct AacEncoderFactory;

impl EncoderFactory for AacEncoderFactory {
    fn descriptor(&self) -> &EncoderDescriptor {
        static DESC: EncoderDescriptor = EncoderDescriptor {
            codec_id: CodecId::Aac,
            name: "aac_native",
            long_name: "AAC (Advanced Audio Coding) [native encoder]",
            media_type: MediaType::Audio,
            capabilities: CodecCapabilities::empty(),
            properties: CodecProperties::LOSSY,
            supported_sample_formats: &[SampleFormat::Fltp, SampleFormat::Flt, SampleFormat::S16],
            supported_pixel_formats: &[],
            priority: 100,
        };
        &DESC
    }

    fn create(&self, builder: EncoderBuilder) -> Result<Box<dyn Encoder>> {
        Ok(Box::new(AacEncoder::new(&builder)?))
    }
}

inventory::submit!(&AacEncoderFactory as &dyn EncoderFactory);
