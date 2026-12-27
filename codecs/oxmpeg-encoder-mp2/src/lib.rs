#![forbid(unsafe_code)]
//! Native pure-Rust MP2 (MPEG audio layer II) encoder.
//!
//! FFmpeg reference: `libavcodec/mpegaudioenc.c`, with the shared tables from
//! `libavcodec/mpegaudiodata.c`, `mpegaudiodsp_data.c`, `mpegaudiotab.h` and
//! `mpegaudiotabs.h` (all LGPL-2.1-or-later).
//!
//! Scope: mono and stereo, all six MPEG audio sample rates (44.1/48/32 kHz
//! MPEG-1, 22.05/24/16 kHz MPEG-2 LSF), every Layer II bitrate of the
//! specification (or the reference default when none is given), 1152-sample
//! frames.  The arithmetic follows the reference's fixed-point `mp2fixed`
//! variant, so the bitstream is deterministic across platforms and matches
//! FFmpeg's `mp2fixed` encoder bit for bit.
//!
//! The encoder has a 481-sample filterbank delay (`initial_padding` in the
//! reference), reported through the packet timestamps.

mod bitwriter;
pub mod filterbank;
mod mpa;
mod psy;
mod tables;

pub use mpa::{MPA_FRAME_SIZE, MpaEncoder, MpaOptions};

use std::collections::VecDeque;

use oxmpeg_codec::descriptor::{CodecCapabilities, CodecProperties};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder, EncoderDescriptor};
use oxmpeg_codec::registry::EncoderFactory;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::Frame;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags, PacketSideData, PacketSideDataType};
use oxmpeg_core::sample_format::SampleFormat;

/// Encoder delay of the analysis filterbank in samples: the reference's
/// `initial_padding = 512 - 32 + 1`.
pub const INITIAL_PADDING: i64 = 512 - 32 + 1;

/// MP2 encoder: buffers input PCM into 1152-sample frames and codes each one.
pub struct Mp2Encoder {
    core: MpaEncoder,
    sample_rate: u32,
    bit_rate: i64,
    channels: usize,
    options: MpaOptions,
    /// Interleaved S16 samples not yet coded.
    input: Vec<i16>,
    draining: bool,
    drained: bool,
    pending: VecDeque<Packet>,
    /// Presentation timestamp of the next input sample, in samples.
    next_pts: i64,
}

impl Mp2Encoder {
    /// Create an encoder from a builder.
    pub fn new(b: &EncoderBuilder) -> Result<Self> {
        let channels = b.channel_layout.nb_channels as usize;
        let options = MpaOptions {
            psy: b.options.get_i64("psy").unwrap_or(0) != 0,
            joint_stereo: b.options.get_i64("joint_stereo").unwrap_or(0) != 0,
        };
        let core = MpaEncoder::with_options(b.sample_rate, b.bit_rate, channels, options)?;
        Ok(Self {
            core,
            sample_rate: b.sample_rate,
            bit_rate: b.bit_rate,
            channels,
            options,
            input: Vec::new(),
            draining: false,
            drained: false,
            pending: VecDeque::new(),
            next_pts: 0,
        })
    }

    /// Append one audio frame's samples, converted to interleaved S16.
    fn push_frame(&mut self, frame: &Frame) -> Result<()> {
        let audio = frame.audio().ok_or(Error::InvalidData)?;
        if audio.channel_layout.nb_channels as usize != self.channels {
            return Err(Error::InvalidArgument);
        }
        let n = audio.nb_samples as usize;
        match audio.format {
            SampleFormat::S16 => {
                let plane = audio.planes.first().ok_or(Error::InvalidData)?;
                let data = &plane.buffer.data()[plane.offset..];
                let stride = 2 * self.channels;
                for sample in data.chunks_exact(stride).take(n) {
                    for c in 0..self.channels {
                        let raw = &sample[c * 2..(c + 1) * 2];
                        self.input.push(i16::from_ne_bytes(raw.try_into().unwrap()));
                    }
                }
            }
            SampleFormat::Flt | SampleFormat::Fltp => {
                // The reference accepts only S16; convert the float formats so
                // the CLI can feed any decoded audio.
                let mut tmp = vec![0i16; n * self.channels];
                if audio.format == SampleFormat::Fltp {
                    for c in 0..self.channels {
                        let plane = audio.planes.get(c).ok_or(Error::InvalidData)?;
                        let data = &plane.buffer.data()[plane.offset..];
                        for (f, v) in data.chunks_exact(4).take(n).enumerate() {
                            tmp[f * self.channels + c] =
                                float_to_s16(f32::from_ne_bytes(v.try_into().unwrap()));
                        }
                    }
                } else {
                    let plane = audio.planes.first().ok_or(Error::InvalidData)?;
                    let data = &plane.buffer.data()[plane.offset..];
                    let stride = 4 * self.channels;
                    for (f, sample) in data.chunks_exact(stride).take(n).enumerate() {
                        for c in 0..self.channels {
                            let raw = &sample[c * 4..(c + 1) * 4];
                            tmp[f * self.channels + c] =
                                float_to_s16(f32::from_ne_bytes(raw.try_into().unwrap()));
                        }
                    }
                }
                self.input.extend_from_slice(&tmp);
            }
            _ => return Err(Error::PatchwelcomeNotImplemented),
        }
        Ok(())
    }

    /// Encode every complete 1152-sample frame in `input`.
    fn process_available(&mut self) {
        let frame_samples = MPA_FRAME_SIZE * self.channels;
        while self.input.len() >= frame_samples {
            let samples: Vec<i16> = self.input.drain(..frame_samples).collect();
            self.encode_samples(&samples, 0);
        }
    }

    /// Code one frame and queue its packet.  `discard` is the number of
    /// zero-padded samples at the end of the frame (0 for a full frame).
    fn encode_samples(&mut self, samples: &[i16], discard: u32) {
        let data = self.core.encode_frame(samples);
        let mut pkt = Packet::from_slice(&data);
        // FFmpeg: avpkt->pts = frame->pts - initial_padding.
        pkt.pts = self.next_pts - INITIAL_PADDING;
        pkt.dts = pkt.pts;
        pkt.duration = MPA_FRAME_SIZE as i64;
        pkt.flags.insert(PacketFlags::KEY);
        if discard > 0 {
            // Mirror encode.c's last-frame skip-samples side data so the
            // muxer can record the padding in the Xing/LAME tag.
            let mut sd = Vec::with_capacity(10);
            sd.extend_from_slice(&0u32.to_le_bytes()); // skip samples
            sd.extend_from_slice(&discard.to_le_bytes()); // discard padding
            sd.extend_from_slice(&[0, 0]);
            pkt.side_data.push(PacketSideData {
                data_type: PacketSideDataType::SkipSamples,
                data: sd,
            });
            pkt.trim_end = discard;
        }
        self.next_pts += MPA_FRAME_SIZE as i64;
        self.pending.push_back(pkt);
    }

    /// Flush the tail: a zero-padded partial frame, if any.
    fn drain(&mut self) {
        if self.drained {
            return;
        }
        let frame_samples = MPA_FRAME_SIZE * self.channels;
        if !self.input.is_empty() {
            let padded = frame_samples - self.input.len();
            let mut samples = std::mem::take(&mut self.input);
            samples.resize(frame_samples, 0);
            let discard = (padded / self.channels) as u32;
            self.encode_samples(&samples, discard);
        }
        self.drained = true;
    }
}

/// Convert a float sample to S16 with rounding and clipping.
fn float_to_s16(v: f32) -> i16 {
    (v * 32768.0).round().clamp(-32768.0, 32767.0) as i16
}

impl Encoder for Mp2Encoder {
    fn send_frame(&mut self, frame: Option<&Frame>) -> Result<()> {
        match frame {
            Some(frame) => {
                if self.draining {
                    return Err(Error::InvalidArgument);
                }
                self.push_frame(frame)?;
                self.process_available();
                Ok(())
            }
            None => {
                self.draining = true;
                self.drain();
                Ok(())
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
        self.core =
            MpaEncoder::with_options(self.sample_rate, self.bit_rate, self.channels, self.options)
                .expect("parameters were validated at open");
        self.draining = false;
        self.drained = false;
        self.pending.clear();
        self.next_pts = 0;
    }
}

struct Mp2EncoderFactory;

impl EncoderFactory for Mp2EncoderFactory {
    fn descriptor(&self) -> &EncoderDescriptor {
        static DESC: EncoderDescriptor = EncoderDescriptor {
            codec_id: CodecId::Mp2,
            name: "mp2_native",
            long_name: "MP2 (MPEG audio layer 2) [native encoder]",
            media_type: MediaType::Audio,
            capabilities: CodecCapabilities::empty(),
            properties: CodecProperties::LOSSY,
            supported_sample_formats: &[SampleFormat::S16],
            supported_pixel_formats: &[],
            priority: 100,
        };
        &DESC
    }

    fn create(&self, builder: EncoderBuilder) -> Result<Box<dyn Encoder>> {
        Ok(Box::new(Mp2Encoder::new(&builder)?))
    }
}

inventory::submit!(&Mp2EncoderFactory as &dyn EncoderFactory);
