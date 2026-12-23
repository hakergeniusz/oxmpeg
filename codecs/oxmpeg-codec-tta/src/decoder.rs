//! TTA (True Audio) decoder, ported from FFmpeg `libavcodec/tta.c`.
//!
//! The 22-byte `TTA1` header arrives as codec extradata (produced by the TTA
//! demuxer). Each packet is one compressed frame: per channel a hybrid
//! adaptive filter models the signal, a Rice-like adaptive code carries the
//! residual, and a fixed-order predictor plus an inter-channel decorrelation
//! stage reconstruct the PCM samples.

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
use oxmpeg_core::rational::Rational;
use oxmpeg_core::sample_format::SampleFormat;
use tracing::debug;

use crate::bitstream::BitReaderLe;
use crate::data::{TtaChannel, shift1, shift16};

/// Minimum size of the TTA1 header extradata.
const TTA_HEADER_SIZE: usize = 22;

/// `MIN_CACHE_BITS` from FFmpeg's get_bits.h (32-bit cache).
const MIN_CACHE_BITS: u32 = 25;

/// `FORMAT_SIMPLE` / `FORMAT_ENCRYPTED`.
const FORMAT_SIMPLE: u16 = 1;

/// `PRED(x, k)` from tta.c: fixed-order prediction.
#[inline]
fn pred(x: i32, k: u32) -> i32 {
    ((((x as u64) << k).wrapping_sub(x as u64)) >> k) as i32
}

/// `tta_channel_layouts[]` from tta.c, expressed as WAV/AV channel masks.
fn tta_channel_layout(channels: usize) -> ChannelLayout {
    match channels {
        1 => ChannelLayout::mono(),
        2 => ChannelLayout::stereo(),
        3 => ChannelLayout::from_wav_channel_mask(0x0B), // stereo + LFE
        4 => ChannelLayout::from_wav_channel_mask(0x33), // quad
        6 => ChannelLayout::surround_5_1(),              // 5.1 back
        7 => ChannelLayout::from_wav_channel_mask(0x13F), // 5.1 back + back center
        8 => ChannelLayout::from_wav_channel_mask(0xFF), // 7.1 wide
        n => ChannelLayout::unspec(n as i32),
    }
}

/// Native TTA decoder.
pub struct TtaDecoder {
    codec_descriptor: CodecDescriptor,
    channels: usize,
    /// Bytes per sample: 1 (u8), 2 (s16) or 3 (s24 in s32).
    bps: u32,
    sample_rate: u32,
    frame_length: usize,
    last_frame_length: u32,
    sample_format: SampleFormat,
    channel_layout: ChannelLayout,
    time_base: Rational,
    ch_ctx: Vec<TtaChannel>,
    /// Interleaved decode scratch, `frame_length * channels` samples.
    decode_buffer: Vec<i32>,
    output_queue: VecDeque<Frame>,
    draining: bool,
}

impl TtaDecoder {
    /// Create a decoder from stream parameters. The TTA1 header must be in
    /// `params.extradata` (`tta_decode_init` in FFmpeg).
    pub fn new(params: CodecParameters) -> Result<Self> {
        let extradata = &params.extradata;
        if extradata.len() < TTA_HEADER_SIZE {
            return Err(Error::InvalidData);
        }
        if &extradata[0..4] != b"TTA1" {
            return Err(Error::InvalidData);
        }

        let format = u16::from_le_bytes([extradata[4], extradata[5]]);
        if format > 2 {
            debug!(format, "tta: invalid format");
            return Err(Error::InvalidData);
        }
        if format != FORMAT_SIMPLE {
            // u64 CRC of the password seeds the filter state in FFmpeg's
            // encrypted path; not implemented here.
            return Err(Error::InvalidData
                .with_context("encrypted TTA streams are not supported".to_string()));
        }

        let channels = usize::from(u16::from_le_bytes([extradata[6], extradata[7]]));
        let bits_per_raw_sample = u32::from(u16::from_le_bytes([extradata[8], extradata[9]]));
        let sample_rate =
            u32::from_le_bytes([extradata[10], extradata[11], extradata[12], extradata[13]]);
        let data_length =
            u32::from_le_bytes([extradata[14], extradata[15], extradata[16], extradata[17]]);

        if channels == 0 || channels > 16 {
            debug!(channels, "tta: invalid number of channels");
            return Err(Error::InvalidData);
        }
        if sample_rate == 0 {
            return Err(Error::InvalidData);
        }
        // Prevent overflow in frame_length = 256 * sample_rate / 245.
        if sample_rate > 0x7F_FFFF {
            return Err(Error::InvalidData);
        }

        let bps = bits_per_raw_sample.div_ceil(8);
        let sample_format = match bps {
            1 => SampleFormat::U8,
            2 => SampleFormat::S16,
            3 => SampleFormat::S32,
            _ => {
                debug!(bits_per_raw_sample, "tta: unsupported sample format");
                return Err(Error::InvalidData);
            }
        };

        let frame_length = (256 * sample_rate / 245) as usize;
        if frame_length >= u32::MAX as usize / (channels * std::mem::size_of::<i32>()) {
            return Err(Error::InvalidData);
        }
        let last_frame_length = data_length % frame_length as u32;

        let time_base = params.time_base;

        Ok(Self {
            codec_descriptor: CodecDescriptor {
                id: CodecId::Tta,
                media_type: MediaType::Audio,
                name: "tta",
                long_name: "TTA (True Audio)",
                properties: CodecProperties::LOSSLESS,
                profiles: &[],
            },
            channels,
            bps,
            sample_rate,
            frame_length,
            last_frame_length,
            sample_format,
            channel_layout: tta_channel_layout(channels),
            time_base,
            ch_ctx: (0..channels).map(|_| TtaChannel::default()).collect(),
            decode_buffer: Vec::new(),
            output_queue: VecDeque::new(),
            draining: false,
        })
    }

    /// Decode one frame packet (`tta_decode_frame`).
    fn decode_frame(&mut self, data: &[u8], pts: i64) -> Result<()> {
        // FFmpeg verifies the frame CRC only with AV_EF_CRCCHECK in
        // err_recognition, which is off by default; the CRC word at the end
        // of the frame is still skipped below.
        let mut gb = BitReaderLe::new(data);
        let channels = self.channels;

        for ch in &mut self.ch_ctx {
            ch.reset(self.bps);
        }

        let mut framelen = self.frame_length;
        self.decode_buffer.resize(framelen * channels, 0);

        let mut cur_chan = 0usize;
        let mut i: u32 = 0;
        let mut pos = 0usize;
        while pos < framelen * channels {
            let c = &mut self.ch_ctx[cur_chan];

            let mut unary = gb.get_unary(0, gb.bits_left());
            let depth;
            let k;
            if unary == 0 {
                depth = 0;
                k = c.rice.k0;
            } else {
                depth = 1;
                k = c.rice.k1;
                unary -= 1;
            }

            if gb.bits_left() < k as usize {
                debug!("tta: truncated rice code");
                return Err(Error::InvalidData);
            }

            let mut value: i32 = if k > 0 {
                if k > MIN_CACHE_BITS || unary > (i32::MAX as u32) >> k {
                    debug!(k, unary, "tta: invalid rice code");
                    return Err(Error::InvalidData);
                }
                ((unary << k) + gb.get_bits(k)) as i32
            } else {
                unary as i32
            };

            if depth == 1 {
                let rice = &mut c.rice;
                rice.sum1 = rice
                    .sum1
                    .wrapping_add(value as u32)
                    .wrapping_sub(rice.sum1 >> 4);
                if rice.k1 > 0 && rice.sum1 < shift16(rice.k1) {
                    rice.k1 -= 1;
                } else if rice.sum1 > shift16(rice.k1 + 1) {
                    rice.k1 += 1;
                }
                value = value.wrapping_add(shift1(rice.k0) as i32);
            }
            {
                let rice = &mut c.rice;
                rice.sum0 = rice
                    .sum0
                    .wrapping_add(value as u32)
                    .wrapping_sub(rice.sum0 >> 4);
                if rice.k0 > 0 && rice.sum0 < shift16(rice.k0) {
                    rice.k0 -= 1;
                } else if rice.sum0 > shift16(rice.k0 + 1) {
                    rice.k0 += 1;
                }
            }

            // Extract the signed value (zigzag decode).
            value = 1i32.wrapping_add((value >> 1) ^ ((value & 1) - 1));

            // Run the hybrid filter.
            value = c.filter.process(value);

            // Fixed-order prediction.
            value = match self.bps {
                1 => value.wrapping_add(pred(c.predictor, 4)),
                2 | 3 => value.wrapping_add(pred(c.predictor, 5)),
                _ => value.wrapping_add(c.predictor),
            };
            c.predictor = value;
            self.decode_buffer[pos] = value;

            // Flip channels, decorrelating when a full sample is complete.
            if cur_chan < channels - 1 {
                cur_chan += 1;
            } else {
                if channels > 1 {
                    let p = pos;
                    // C pointer arithmetic: r walks from p-1 down to
                    // p-channels+1, so indices are signed.
                    let mut r = p as isize - 1;
                    self.decode_buffer[p] =
                        self.decode_buffer[p].wrapping_add(self.decode_buffer[r as usize] / 2);
                    while r > p as isize - channels as isize {
                        let next = self.decode_buffer[(r + 1) as usize];
                        self.decode_buffer[r as usize] =
                            next.wrapping_sub(self.decode_buffer[r as usize]);
                        r -= 1;
                    }
                }
                cur_chan = 0;
                i += 1;
                // Last frame: the remainder is just the 32-bit frame CRC.
                if i == self.last_frame_length && gb.bits_left() / 8 == 4 {
                    framelen = self.last_frame_length as usize;
                    break;
                }
            }
            pos += 1;
        }

        gb.align();
        if gb.bits_left() < 32 {
            debug!("tta: truncated frame");
            return Err(Error::InvalidData);
        }
        gb.skip_bits(32); // frame CRC

        // Convert to the output sample format.
        let nb_samples = framelen as u32;
        let count = framelen * channels;
        let bytes_per_sample = self.sample_format.bytes_per_sample();
        let mut out = Vec::with_capacity(count * bytes_per_sample);
        match self.bps {
            1 => {
                for &s in &self.decode_buffer[..count] {
                    out.push(s.wrapping_add(0x80) as u8);
                }
            }
            2 => {
                for &s in &self.decode_buffer[..count] {
                    out.extend_from_slice(&(s as i16).to_le_bytes());
                }
            }
            _ => {
                // 24-bit samples are stored left-aligned in 32-bit words.
                for &s in &self.decode_buffer[..count] {
                    out.extend_from_slice(&s.wrapping_mul(256).to_le_bytes());
                }
            }
        }

        let mut frame = Frame::new_audio(
            nb_samples,
            self.sample_format,
            self.sample_rate,
            self.channel_layout.clone(),
        );
        frame.pts = pts;
        frame.best_effort_timestamp = pts;
        frame.duration = i64::from(nb_samples);
        frame.time_base = self.time_base;
        if let FrameData::Audio(ref mut audio) = frame.data {
            audio.planes = vec![FramePlane {
                buffer: Buffer::from_slice(&out),
                offset: 0,
                linesize: out.len(),
            }];
        }
        self.output_queue.push_back(frame);
        Ok(())
    }
}

impl Decoder for TtaDecoder {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<()> {
        let Some(packet) = packet else {
            self.draining = true;
            return Ok(());
        };
        let data = packet.data.data();
        if data.is_empty() {
            return Ok(());
        }
        self.decode_frame(data, packet.pts)
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        if let Some(frame) = self.output_queue.pop_front() {
            return Ok(frame);
        }
        if self.draining {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }

    fn flush(&mut self) {
        self.output_queue.clear();
        self.draining = false;
    }

    fn descriptor(&self) -> &CodecDescriptor {
        &self.codec_descriptor
    }
}

/// Decoder factory.
struct TtaDecoderFactory;

impl DecoderFactory for TtaDecoderFactory {
    fn descriptor(&self) -> &DecoderDescriptor {
        static DESC: DecoderDescriptor = DecoderDescriptor {
            codec_id: CodecId::Tta,
            name: "tta",
            long_name: "TTA (True Audio)",
            media_type: MediaType::Audio,
            capabilities: CodecCapabilities::DR1,
            properties: CodecProperties::LOSSLESS,
            priority: 100,
        };
        &DESC
    }

    fn create(&self, params: CodecParameters) -> Result<Box<dyn Decoder>> {
        Ok(Box::new(TtaDecoder::new(params)?))
    }
}

inventory::submit!(&TtaDecoderFactory as &dyn DecoderFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_codec::registry::find_decoder;

    fn header(channels: u16, bps: u16, rate: u32, samples: u32) -> Vec<u8> {
        let mut h = Vec::new();
        h.extend_from_slice(b"TTA1");
        h.extend_from_slice(&1u16.to_le_bytes());
        h.extend_from_slice(&channels.to_le_bytes());
        h.extend_from_slice(&bps.to_le_bytes());
        h.extend_from_slice(&rate.to_le_bytes());
        h.extend_from_slice(&samples.to_le_bytes());
        h.extend_from_slice(&0u32.to_le_bytes()); // header CRC, unused here
        h
    }

    fn params(extradata: Vec<u8>) -> CodecParameters {
        let mut params = CodecParameters::new(CodecId::Tta, MediaType::Audio);
        params.extradata = extradata;
        params.sample_rate = 44100;
        params
    }

    #[test]
    fn registration() {
        let factory = find_decoder(CodecId::Tta).expect("TTA decoder must be registered");
        assert_eq!(factory.descriptor().name, "tta");
        assert_eq!(factory.descriptor().priority, 100);
        assert_eq!(factory.descriptor().media_type, MediaType::Audio);
    }

    #[test]
    fn init_reads_header_fields() {
        let decoder = TtaDecoder::new(params(header(2, 16, 44100, 44100))).unwrap();
        assert_eq!(decoder.channels, 2);
        assert_eq!(decoder.bps, 2);
        assert_eq!(decoder.sample_format, SampleFormat::S16);
        assert_eq!(decoder.sample_rate, 44100);
        assert_eq!(decoder.frame_length, 44100 * 256 / 245);
        assert_eq!(decoder.channel_layout.nb_channels, 2);

        // 24-bit samples decode to left-aligned S32.
        let decoder = TtaDecoder::new(params(header(2, 24, 48000, 1000))).unwrap();
        assert_eq!(decoder.bps, 3);
        assert_eq!(decoder.sample_format, SampleFormat::S32);

        // 8-bit samples decode to U8.
        let decoder = TtaDecoder::new(params(header(1, 8, 8000, 100))).unwrap();
        assert_eq!(decoder.bps, 1);
        assert_eq!(decoder.sample_format, SampleFormat::U8);
    }

    #[test]
    fn multichannel_layouts() {
        assert_eq!(tta_channel_layout(6).nb_channels, 6);
        assert_eq!(tta_channel_layout(8).nb_channels, 8);
        // 5 channels has no layout in FFmpeg's table.
        assert_eq!(tta_channel_layout(5).nb_channels, 5);
        assert_eq!(tta_channel_layout(5).channels.len(), 0);
        assert_eq!(tta_channel_layout(16).nb_channels, 16);
    }

    #[test]
    fn init_rejects_bad_headers() {
        // Too short.
        assert!(TtaDecoder::new(params(vec![0u8; 10])).is_err());
        // Wrong magic.
        let mut bad = header(2, 16, 44100, 100);
        bad[0] = b'X';
        assert!(TtaDecoder::new(params(bad)).is_err());
        // Unsupported bit depth.
        assert!(TtaDecoder::new(params(header(2, 32, 44100, 100))).is_err());
        // Invalid channel count.
        assert!(TtaDecoder::new(params(header(0, 16, 44100, 100))).is_err());
        assert!(TtaDecoder::new(params(header(17, 16, 44100, 100))).is_err());
        // Invalid sample rate.
        assert!(TtaDecoder::new(params(header(2, 16, 0, 100))).is_err());
        // Encrypted streams need a password path we do not implement.
        let mut encrypted = header(2, 16, 44100, 100);
        encrypted[4..6].copy_from_slice(&2u16.to_le_bytes());
        assert!(TtaDecoder::new(params(encrypted)).is_err());
    }

    #[test]
    fn pred_matches_c_formula() {
        // PRED(x, k) = (int32_t)((((uint64_t)x << k) - x) >> k).
        assert_eq!(pred(0, 5), 0);
        assert_eq!(pred(32, 5), 31); // (32*32 - 32) / 32
        assert_eq!(pred(1, 4), 0); // (16 - 1) >> 4 = 0
        // Negative input goes through 64-bit two's complement.
        assert_eq!(pred(-1, 5), -1);
    }
}
