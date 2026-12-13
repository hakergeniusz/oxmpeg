#![forbid(unsafe_code)]
//! Native pure-Rust AAC-LC encoder.
//!
//! FFmpeg reference: `libavcodec/aacenc.c`, `libavcodec/aaccoder.c`,
//! `libavcodec/aacenc_utils.h`, `libavcodec/aacenc_quantization*.h`,
//! `libavcodec/aacencdsp.c`, `libavcodec/aacenctab.c` and
//! `libavcodec/aactab.c` (all LGPL-2.1-or-later).
//!
//! M1 scope: mono, 44.1 kHz, 128 kbit/s, AAC-LC long windows only
//! (`ONLY_LONG_SEQUENCE`, sine window), no TNS/PNS/M-S/I-S/pulse/short
//! windows.  The quantizer is FFmpeg's `search_for_quantizers_fast` with the
//! section data written by a simple greedy sectioner instead of the trellis.
//! The psychoacoustic model is a documented temporary shim (`psy.rs`).

mod bitwriter;
mod coder;
mod mdct;
mod psy;
mod quant;
mod tables;

pub use coder::{NUM_SWB, PsyBand, SingleChannelElement, encode_sce, search_for_quantizers_fast};
pub use mdct::{MDCT_SCALE, mdct};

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
use crate::psy::analyze_bands;

/// Samples per AAC-LC frame.
pub const FRAME_SIZE: usize = 1024;

/// Default bitrate when the caller does not set one.
pub const DEFAULT_BIT_RATE: i64 = 128_000;

/// The only sample rate M1 supports.
pub const SUPPORTED_SAMPLE_RATE: u32 = 44_100;

/// Initial rate-distortion lambda (`s->lambda = 120` in FFmpeg).
const INITIAL_LAMBDA: f32 = 120.0;

/// Sine window `ff_sine_1024` (`ff_sine_window_init`): `sin((i + 0.5) * pi / (2n))`.
fn sine_window() -> &'static [f32; FRAME_SIZE] {
    static W: OnceLock<[f32; FRAME_SIZE]> = OnceLock::new();
    W.get_or_init(|| {
        let mut w = [0.0f32; FRAME_SIZE];
        for (i, v) in w.iter_mut().enumerate() {
            let angle = (i as f64 + 0.5) * (std::f64::consts::PI / (2.0 * FRAME_SIZE as f64));
            *v = (angle as f32).sin();
        }
        w
    })
}

/// `AACEncContext` subset for the M1 encoder.
pub struct AacEncoder {
    sample_rate: u32,
    bit_rate: i64,
    channels: usize,
    /// Input samples not yet forming a full 1024-sample frame.
    input: Vec<f32>,
    /// Previous 1024 samples (the MDCT overlap half).
    prev: [f32; FRAME_SIZE],
    /// Whether `prev` holds real input (FFmpeg's `frame_num != 0`).
    primed: bool,
    draining: bool,
    drained: bool,
    pending: VecDeque<Packet>,
    /// Rate-distortion lambda carried between frames (`s->lambda`).
    lambda: f32,
    /// Presentation timestamp of the next packet, in samples.
    next_pts: i64,
    sce: Sce,
}

impl AacEncoder {
    /// Create an encoder from a builder.
    pub fn new(b: &EncoderBuilder) -> Result<Self> {
        if b.sample_rate != SUPPORTED_SAMPLE_RATE {
            return Err(Error::InvalidArgument);
        }
        if b.channel_layout.nb_channels != 1 {
            // M1: mono only.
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
            primed: false,
            draining: false,
            drained: false,
            pending: VecDeque::new(),
            lambda: INITIAL_LAMBDA,
            next_pts: 0,
            sce: Sce::default(),
        })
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

    /// Encode every complete 1024-sample frame in `input`.
    fn process_available(&mut self) -> Result<()> {
        while self.input.len() >= FRAME_SIZE {
            let mut cur = [0.0f32; FRAME_SIZE];
            cur.copy_from_slice(&self.input[..FRAME_SIZE]);
            self.input.drain(..FRAME_SIZE);
            self.encode_window(&cur)?;
        }
        Ok(())
    }

    /// Flush the tail: a zero-padded partial frame and the final overlap frame.
    fn drain(&mut self) -> Result<()> {
        if self.drained {
            return Ok(());
        }
        if !self.input.is_empty() {
            let mut cur = [0.0f32; FRAME_SIZE];
            let n = self.input.len().min(FRAME_SIZE);
            cur[..n].copy_from_slice(&self.input[..n]);
            self.input.clear();
            self.encode_window(&cur)?;
        }
        if self.primed {
            self.encode_window(&[0.0f32; FRAME_SIZE])?;
        }
        self.drained = true;
        Ok(())
    }

    /// Window + MDCT + quantize + rate control + bitstream for one 1024-sample
    /// frame (`aac_encode_frame` inner body for a mono SCE).
    fn encode_window(&mut self, cur: &[f32; FRAME_SIZE]) -> Result<()> {
        if !self.primed {
            // FFmpeg emits nothing for the first frame: it only primes the
            // overlap buffer (`initial_padding = 1024`).
            self.prev = *cur;
            self.primed = true;
            return Ok(());
        }

        // apply_only_long_window
        let window = sine_window();
        let mut wbuf = [0.0f32; 2 * FRAME_SIZE];
        for i in 0..FRAME_SIZE {
            wbuf[i] = self.prev[i] * window[i];
            wbuf[FRAME_SIZE + i] = cur[i] * window[FRAME_SIZE - 1 - i];
        }
        self.prev = *cur;

        // MDCT and psychoacoustic analysis.
        mdct(&wbuf, &mut self.sce.coeffs);
        let psy = analyze_bands(&self.sce.coeffs, &self.sce.swb_offset);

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
        self.primed = false;
        self.draining = false;
        self.drained = false;
        self.pending.clear();
        self.lambda = INITIAL_LAMBDA;
        self.next_pts = 0;
        self.sce.reset();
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
