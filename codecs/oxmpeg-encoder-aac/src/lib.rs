#![forbid(unsafe_code)]
//! Native pure-Rust AAC-LC encoder.
//!
//! FFmpeg reference: `libavcodec/aacenc.c`, `libavcodec/aaccoder.c`,
//! `libavcodec/aacpsy.c`, `libavcodec/aacenc_utils.h`,
//! `libavcodec/aacenc_quantization*.h`, `libavcodec/aacencdsp.c`,
//! `libavcodec/aacenctab.c` and `libavcodec/aactab.c` (all
//! LGPL-2.1-or-later).
//!
//! Current scope: mono, 44.1 kHz, AAC-LC, all four window sequences (long
//! windows with a sine window, eight short windows), no TNS/PNS/M-S/I-S/pulse.
//! The quantizer is FFmpeg's `search_for_quantizers_fast` with the section
//! data written by a simple greedy sectioner instead of the trellis.  The
//! psychoacoustic model still uses the documented threshold shim in `psy.rs`.

mod bitwriter;
mod coder;
mod mdct;
mod psy;
mod quant;
mod tables;

pub use coder::{
    EIGHT_SHORT_SEQUENCE, LONG_START_SEQUENCE, LONG_STOP_SEQUENCE, MAX_SFB_PER_WINDOW, MAX_WINDOWS,
    NUM_SWB_LONG, NUM_SWB_SHORT, ONLY_LONG_SEQUENCE, PsyBand, SingleChannelElement, encode_sce,
    search_for_quantizers_fast,
};
pub use mdct::{MDCT_SCALE, mdct};
pub use psy::{WindowInfo, WindowState, analyze_bands, window_3gpp};

use std::collections::VecDeque;
use std::sync::OnceLock;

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

/// Per-packet diagnostic record kept by [`AacEncoder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameLog {
    /// Window sequence of the encoded frame.
    pub window_sequence: u8,
    /// Window grouping (windows per group at group starts).
    pub grouping: [u8; 8],
}

/// Sine window of length `n` (`ff_sine_window_init`):
/// `sin((i + 0.5) * pi / (2n))`.
fn sine_window(n: usize) -> &'static [f32] {
    static W1024: OnceLock<[f32; FRAME_SIZE]> = OnceLock::new();
    static W128: OnceLock<[f32; 128]> = OnceLock::new();
    match n {
        FRAME_SIZE => W1024.get_or_init(|| {
            let mut w = [0.0f32; FRAME_SIZE];
            for (i, v) in w.iter_mut().enumerate() {
                let angle = (i as f64 + 0.5) * (std::f64::consts::PI / (2.0 * FRAME_SIZE as f64));
                *v = (angle as f32).sin();
            }
            w
        }),
        128 => W128.get_or_init(|| {
            let mut w = [0.0f32; 128];
            for (i, v) in w.iter_mut().enumerate() {
                let angle = (i as f64 + 0.5) * (std::f64::consts::PI / (2.0 * 128.0));
                *v = (angle as f32).sin();
            }
            w
        }),
        _ => panic!("unsupported window length {n}"),
    }
}

/// `apply_only_long_window`.
fn apply_only_long_window(out: &mut [f32; 2 * FRAME_SIZE], audio: &[f32]) {
    let window = sine_window(FRAME_SIZE);
    for i in 0..FRAME_SIZE {
        out[i] = audio[i] * window[i];
        out[FRAME_SIZE + i] = audio[FRAME_SIZE + i] * window[FRAME_SIZE - 1 - i];
    }
}

/// `apply_long_start_window`.
fn apply_long_start_window(out: &mut [f32; 2 * FRAME_SIZE], audio: &[f32]) {
    let lwindow = sine_window(FRAME_SIZE);
    let swindow = sine_window(128);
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
fn apply_long_stop_window(out: &mut [f32; 2 * FRAME_SIZE], audio: &[f32]) {
    let lwindow = sine_window(FRAME_SIZE);
    let swindow = sine_window(128);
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
fn apply_eight_short_window(out: &mut [f32; 2 * FRAME_SIZE], audio: &[f32]) {
    let swindow = sine_window(128);
    let pwindow = sine_window(128);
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
        inpos += 128;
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
            window_state: WindowState::default(),
            frame_log: Vec::new(),
        })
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
        // Block switching (FFmpeg's psy window decision).
        let chan_bitrate = self.bit_rate / self.channels as i64;
        let attack_ratio = if chan_bitrate <= 16000 { 18.0 } else { 10.0 };
        let prev_seq = self.sce.window_sequence;
        let wi = psy::window_3gpp(&mut self.window_state, la, prev_seq, attack_ratio as f32);
        // M2.1 applies sine windows only, so the stream must not claim KBD.
        self.sce
            .set_window(wi.window_type[0], [false; 2], wi.grouping);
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
        match self.sce.window_sequence {
            ONLY_LONG_SEQUENCE => apply_only_long_window(&mut wbuf, &audio),
            LONG_START_SEQUENCE => apply_long_start_window(&mut wbuf, &audio),
            EIGHT_SHORT_SEQUENCE => apply_eight_short_window(&mut wbuf, &audio),
            _ => apply_long_stop_window(&mut wbuf, &audio),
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
        analyze_bands(&self.sce, &mut psy);

        // Rate control: quantize, measure, adjust lambda until the frame fits
        // the nominal per-frame budget (FFmpeg's strict-bitrate branch).
        let rate_bits = (self.bit_rate * FRAME_SIZE as i64 / self.sample_rate as i64) as f32;
        let mut its = 0;
        let mut bw;
        loop {
            search_for_quantizers_fast(
                &mut self.sce,
                &psy,
                self.lambda,
                self.bit_rate,
                self.sample_rate,
                self.channels,
            );
            self.sce.finalize_bands();

            bw = BitWriter::with_capacity(1024);
            encode_sce(&mut bw, &self.sce, self.lambda);
            let frame_bits = bw.bit_count() as f32;
            if rate_bits < frame_bits && its < 16 {
                let ratio = rate_bits / frame_bits;
                self.lambda *= ratio.min(0.9);
                its += 1;
                continue;
            }
            // Reset lambda when a solution is found.
            self.lambda = INITIAL_LAMBDA;
            break;
        }

        // End element, byte alignment.
        bw.put_bits(3, 7); // TYPE_END
        bw.align();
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
