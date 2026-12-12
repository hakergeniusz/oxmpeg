#![forbid(unsafe_code)]
//! Native pure-Rust AAC-LC encoder.
//!
//! FFmpeg reference: `libavcodec/aacenc.c`, `libavcodec/aaccoder.c`,
//! `libavcodec/aacpsy.c`, `libavcodec/aacenc_utils.h`,
//! `libavcodec/aacenc_quantization*.h`, `libavcodec/aacencdsp.c`,
//! `libavcodec/aacenctab.c` and `libavcodec/aactab.c` (all
//! LGPL-2.1-or-later).
//!
//! Current scope: mono, 44.1 kHz, AAC-LC, all four window sequences with
//! sine/KBD windows, no TNS/PNS/M-S/I-S/pulse.  The quantizer is FFmpeg's
//! `search_for_quantizers_twoloop` with the `codebook_trellis_rate`
//! sectioner, and the psychoacoustic model is the 3GPP TS26.403-inspired
//! model in `psy3gpp.rs`.

mod bitwriter;
mod coder;
mod mdct;
mod psy;
mod psy3gpp;
mod quant;
mod tables;
mod twoloop;
mod windows;

pub use coder::{
    EIGHT_SHORT_SEQUENCE, LONG_START_SEQUENCE, LONG_STOP_SEQUENCE, MAX_SFB_PER_WINDOW, MAX_WINDOWS,
    NUM_SWB_LONG, NUM_SWB_SHORT, ONLY_LONG_SEQUENCE, PsyBand, SingleChannelElement, encode_sce,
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

/// Samples per AAC-LC frame.
pub const FRAME_SIZE: usize = 1024;

/// Default bitrate when the caller does not set one.
pub const DEFAULT_BIT_RATE: i64 = 128_000;

/// The only sample rate supported so far.
pub const SUPPORTED_SAMPLE_RATE: u32 = 44_100;

/// Initial rate-distortion lambda (`s->lambda = 120` in FFmpeg).
const INITIAL_LAMBDA: f32 = 120.0;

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

/// Per-packet diagnostic record kept by [`AacEncoder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameLog {
    /// Window sequence of the encoded frame.
    pub window_sequence: u8,
    /// Window grouping (windows per group at group starts).
    pub grouping: [u8; 8],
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

/// `AACEncContext` subset for the mono encoder.
pub struct AacEncoder {
    sample_rate: u32,
    bit_rate: i64,
    channels: usize,
    /// Input samples not yet fed into the frame pump.
    input: Vec<f32>,
    /// Previous 1024 samples (the MDCT overlap half).
    prev: [f32; FRAME_SIZE],
    /// Current frame waiting for its successor (lookahead), if any.
    cur: Option<[f32; FRAME_SIZE]>,
    /// Whether `cur` holds real input (FFmpeg's `frame_num != 0`).
    primed: bool,
    draining: bool,
    drained: bool,
    pending: VecDeque<Packet>,
    /// Rate-distortion lambda carried between frames (`s->lambda`).
    lambda: f32,
    /// Presentation timestamp of the next packet, in samples.
    next_pts: i64,
    sce: Sce,
    /// Block-switching state.
    window_state: WindowState,
    /// 3GPP psychoacoustic model.
    psy: Psy3gpp,
    /// Coding bandwidth in Hz (`s->bandwidth`).
    bandwidth: u32,
    /// Bits the previous packet occupied (`s->last_frame_pb_count`).
    last_frame_bits: i32,
    /// Per-packet window decisions, for diagnostics and tests.
    frame_log: Vec<FrameLog>,
}

impl AacEncoder {
    /// Create an encoder from a builder.
    pub fn new(b: &EncoderBuilder) -> Result<Self> {
        if b.sample_rate != SUPPORTED_SAMPLE_RATE {
            return Err(Error::InvalidArgument);
        }
        if b.channel_layout.nb_channels != 1 {
            // Mono only so far.
            return Err(Error::InvalidArgument);
        }
        let bit_rate = if b.bit_rate > 0 {
            b.bit_rate
        } else {
            DEFAULT_BIT_RATE
        };
        Ok(Self {
            sample_rate: b.sample_rate,
            bit_rate,
            channels: 1,
            input: Vec::new(),
            prev: [0.0; FRAME_SIZE],
            cur: None,
            primed: false,
            draining: false,
            drained: false,
            pending: VecDeque::new(),
            lambda: INITIAL_LAMBDA,
            next_pts: 0,
            sce: Sce::default(),
            window_state: {
                let mut ws = WindowState::default();
                ws.set_bitrate(bit_rate, 1);
                ws
            },
            psy: Self::new_psy(b.sample_rate, bit_rate, 1),
            bandwidth: {
                let frame_br = bit_rate;
                aac_cutoff_from_bitrate(frame_br, 1, b.sample_rate)
                    .clamp(8000, b.sample_rate as i64 / 2) as u32
            },
            last_frame_bits: 0,
            frame_log: Vec::new(),
        })
    }

    /// Build the 3GPP psychoacoustic model for the current rate.
    fn new_psy(sample_rate: u32, bit_rate: i64, channels: usize) -> Psy3gpp {
        // FFmpeg derives the psy cutoff from the bitrate when none is set
        // (`AAC_CUTOFF_FROM_BITRATE`, psymodel.h).  PNS/intensity stereo are
        // not implemented here, so the 1.15 factor they enable is omitted.
        let frame_br = bit_rate / channels as i64;
        let bandwidth = aac_cutoff_from_bitrate(frame_br, channels, sample_rate);
        let bandwidth = bandwidth.clamp(8000, sample_rate as i64 / 2) as usize;
        Psy3gpp::new(
            sample_rate,
            bit_rate,
            channels,
            bandwidth,
            &tables::SWB_SIZES_1024_44100,
            &tables::SWB_SIZES_128_44100,
        )
    }

    /// Window sequence and grouping of every packet encoded so far.
    pub fn frame_log(&self) -> &[FrameLog] {
        &self.frame_log
    }

    /// Append one audio frame's samples, converted to mono `f32`.
    fn push_frame(&mut self, frame: &Frame) -> Result<()> {
        let audio = frame.audio().ok_or(Error::InvalidData)?;
        if audio.channel_layout.nb_channels != 1 {
            return Err(Error::InvalidArgument);
        }
        let plane = audio.planes.first().ok_or(Error::InvalidData)?;
        let data = &plane.buffer.data()[plane.offset..];
        let n = audio.nb_samples as usize;
        match audio.format {
            SampleFormat::Fltp => {
                for c in data.chunks_exact(4).take(n) {
                    self.input.push(f32::from_ne_bytes(c.try_into().unwrap()));
                }
            }
            SampleFormat::Flt => {
                // Interleaved mono: the same layout as one plane.
                for c in data.chunks_exact(4).take(n) {
                    self.input.push(f32::from_ne_bytes(c.try_into().unwrap()));
                }
            }
            SampleFormat::S16 => {
                for c in data.chunks_exact(2).take(n) {
                    let v = i16::from_ne_bytes(c.try_into().unwrap());
                    self.input.push(v as f32 / 32768.0);
                }
            }
            _ => return Err(Error::PatchwelcomeNotImplemented),
        }
        Ok(())
    }

    /// Feed one 1024-sample block into the pump.
    ///
    /// The priming convention follows M1: the first frame becomes the
    /// overlap half (`prev`) and the first packet encodes `[f0, f1]`, so the
    /// packet timeline matches the M1 test's frame alignment.  `have_la`
    /// mirrors FFmpeg's `la = frame ? ... : NULL`: while draining the
    /// lookahead is unavailable and block switching reuses the previous type.
    fn feed_frame(&mut self, frame: [f32; FRAME_SIZE], have_la: bool) -> Result<()> {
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
                // `la = samples + 1024 + 512`.
                let next = self.cur.as_ref().expect("replaced with the new frame");
                let la = have_la.then(|| {
                    let mut la = vec![0.0f32; FRAME_SIZE + 512];
                    la[..512].copy_from_slice(&cur[512..]);
                    la[512..].copy_from_slice(next);
                    la
                });
                self.encode_frame(&cur, la.as_deref())?;
                self.prev = cur;
            }
        }
        Ok(())
    }

    /// Encode every complete 1024-sample frame in `input`.
    fn process_available(&mut self) -> Result<()> {
        while self.input.len() >= FRAME_SIZE {
            let mut cur = [0.0f32; FRAME_SIZE];
            cur.copy_from_slice(&self.input[..FRAME_SIZE]);
            self.input.drain(..FRAME_SIZE);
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
        if !self.input.is_empty() {
            let mut cur = [0.0f32; FRAME_SIZE];
            let n = self.input.len().min(FRAME_SIZE);
            cur[..n].copy_from_slice(&self.input[..n]);
            self.input.clear();
            self.feed_frame(cur, true)?;
        }
        while let Some(cur) = self.cur.take() {
            self.encode_frame(&cur, None)?;
            self.prev = cur;
        }
        if self.primed {
            // Final overlap half, so the last frame decodes completely.
            self.encode_frame(&[0.0; FRAME_SIZE], None)?;
        }
        self.drained = true;
        Ok(())
    }

    /// Window + MDCT + quantize + rate control + bitstream for one frame
    /// (`aac_encode_frame` inner body for a mono SCE).
    ///
    /// `la` is the block-switching lookahead (`samples + 1024 + 512`), `None`
    /// while draining.
    fn encode_frame(&mut self, cur: &[f32; FRAME_SIZE], la: Option<&[f32]>) -> Result<()> {
        // Block switching (FFmpeg's LAME-based psy window decision).
        let prev_seq = self.sce.window_sequence;
        let wi = psy::lame_window(&mut self.window_state, la, prev_seq);
        let kb = [wi.window_shape != 0, self.sce.use_kb_window[0]];
        self.sce.set_window(wi.window_type[0], kb, wi.grouping);
        self.frame_log.push(FrameLog {
            window_sequence: wi.window_type[0],
            grouping: wi.grouping,
        });

        // Window the 3072-sample buffer (prev | cur | next) and transform.
        let mut audio = [0.0f32; 3 * FRAME_SIZE];
        audio[..FRAME_SIZE].copy_from_slice(&self.prev);
        audio[FRAME_SIZE..2 * FRAME_SIZE].copy_from_slice(cur);
        if let Some(la) = la {
            audio[2 * FRAME_SIZE..].copy_from_slice(&la[512..]);
        }
        let mut wbuf = [0.0f32; 2 * FRAME_SIZE];
        let kb = self.sce.use_kb_window;
        match self.sce.window_sequence {
            ONLY_LONG_SEQUENCE => apply_only_long_window(&mut wbuf, &audio, kb),
            LONG_START_SEQUENCE => apply_long_start_window(&mut wbuf, &audio, kb),
            EIGHT_SHORT_SEQUENCE => apply_eight_short_window(&mut wbuf, &audio, kb),
            _ => apply_long_stop_window(&mut wbuf, &audio, kb),
        }
        if self.sce.window_sequence == EIGHT_SHORT_SEQUENCE {
            for i in (0..FRAME_SIZE).step_by(128) {
                mdct(&wbuf[i * 2..i * 2 + 256], &mut self.sce.coeffs[i..i + 128]);
            }
        } else {
            mdct(&wbuf, &mut self.sce.coeffs);
        }

        // Psychoacoustic analysis.
        let mut psy = [PsyBand::default(); 128];
        self.psy
            .analyze(&self.sce, &wi, self.last_frame_bits, &mut psy);

        // Rate control: quantize, measure and retry until the frame lands in
        // the bit corridor (FFmpeg's ABR branch, the default when
        // bit_rate_tolerance is non-zero).  The psy's bit-reservoir
        // allocation targets the frame size.
        let rate_bits = ((self.bit_rate * FRAME_SIZE as i64 / self.sample_rate as i64) as f32)
            .min(6144.0 * self.channels as f32 - 3.0);
        let target_bits =
            (self.psy.bitres_alloc() as f32 * (self.lambda / 120.0)).min(6144.0 - 3.0);
        let too_many = target_bits.max(rate_bits);
        let too_few = (rate_bits - rate_bits / 4.0).max(target_bits).min(too_many);
        let mut its = 0;
        let mut bw;
        loop {
            search_for_quantizers_twoloop(
                &mut self.sce,
                &psy,
                self.lambda,
                self.bit_rate,
                self.sample_rate,
                self.channels,
                self.bandwidth,
                self.psy.bitres_alloc(),
            );
            self.sce.finalize_bands();

            bw = BitWriter::with_capacity(1024);
            encode_sce(&mut bw, &mut self.sce, self.lambda);
            let frame_bits = bw.bit_count() as f32;
            let cap = 6144.0 * self.channels as f32 - 3.0;

            // Corridor with the ABR hysteresis.
            let too_few_bits = too_few - too_few / 8.0;
            let too_many_bits = too_many + too_many / 2.0;
            let retry = its == 0
                || (its < 5 && (frame_bits < too_few_bits || frame_bits > too_many_bits))
                || (frame_bits >= cap && its < 16);
            if !retry {
                break;
            }
            let mut ratio = rate_bits / frame_bits;
            if frame_bits >= too_few_bits && frame_bits <= too_many_bits {
                // Steady-state Q-scale tracking: adjust slowly.
                ratio = ratio.sqrt().sqrt().clamp(0.9, 1.1);
            } else {
                ratio = ratio.sqrt();
            }
            if frame_bits >= cap {
                self.lambda = self.lambda.min(INITIAL_LAMBDA);
                ratio = ratio.min(0.9f32.min(cap / frame_bits));
            }
            self.lambda = (self.lambda * ratio).clamp(f32::EPSILON, 65536.0);
            if ratio > 0.9 && ratio < 1.1 {
                break;
            }
            its += 1;
        }

        // End element, byte alignment.
        bw.put_bits(3, 7); // TYPE_END
        bw.align();
        self.last_frame_bits = bw.bit_count() as i32;
        let data = bw.finish();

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

    fn flush(&mut self) {
        self.input.clear();
        self.prev = [0.0; FRAME_SIZE];
        self.cur = None;
        self.primed = false;
        self.draining = false;
        self.drained = false;
        self.pending.clear();
        self.lambda = INITIAL_LAMBDA;
        self.next_pts = 0;
        self.sce.reset();
        self.sce
            .set_window(ONLY_LONG_SEQUENCE, [false; 2], [1, 0, 0, 0, 0, 0, 0, 0]);
        self.window_state.reset();
        self.window_state.set_bitrate(self.bit_rate, self.channels);
        self.psy = Self::new_psy(self.sample_rate, self.bit_rate, self.channels);
        self.last_frame_bits = 0;
        self.frame_log.clear();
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
