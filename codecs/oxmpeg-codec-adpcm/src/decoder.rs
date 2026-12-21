//! ADPCM decoders, ported from FFmpeg `libavcodec/adpcm.c`.
//!
//! Two WAV variants are implemented:
//! - `adpcm_ima_wav` (WAVE tag 0x11): 4-bit IMA ADPCM in fixed-size blocks,
//!   each channel carrying a 4-byte block header (16-bit predictor, 8-bit
//!   step index, reserved byte) followed by interleaved nibbles.
//! - `adpcm_ms` (WAVE tag 0x02): Microsoft ADPCM with per-channel block
//!   headers (predictor index, delta, two history samples) and 4-bit
//!   nibbles.
//!
//! FFmpeg's generic decode loop re-feeds the bytes a decoder did not consume,
//! so one demuxed packet can produce several frames. Here a packet is split
//! into `block_align` chunks up front, one frame per block, which reproduces
//! the same frames and PCM.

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
use oxmpeg_core::timestamp::NOPTS_VALUE;
use tracing::debug;

use crate::tables::{ADAPT_COEFF1, ADAPT_COEFF2, ADAPTATION_TABLE, INDEX_TABLE, STEP_TABLE};

/// Largest step index into [`STEP_TABLE`].
const MAX_STEP_INDEX: i32 = 88;

/// FFmpeg's `INT_MAX/768`, the MS ADPCM delta cap.
const MAX_MS_DELTA: i32 = i32::MAX / 768;

#[derive(Clone, Copy)]
enum AdpcmKind {
    ImaWav,
    Ms,
}

/// Per-channel state for IMA ADPCM.
#[derive(Clone, Copy, Default)]
struct ImaState {
    predictor: i32,
    step_index: i32,
}

/// Per-channel state for MS ADPCM.
#[derive(Clone, Copy, Default)]
struct MsState {
    coeff1: i32,
    coeff2: i32,
    idelta: i32,
    sample1: i32,
    sample2: i32,
}

/// `av_clip_int16()`.
#[inline]
fn clip_int16(a: i32) -> i32 {
    a.clamp(i32::from(i16::MIN), i32::from(i16::MAX))
}

/// `ff_adpcm_ima_qt_expand_nibble()`: the 4-bit IMA expansion FFmpeg uses for
/// `adpcm_ima_wav` blocks.
#[inline]
fn ima_expand_nibble(state: &mut ImaState, nibble: u8) -> i16 {
    let step = i32::from(STEP_TABLE[state.step_index as usize]);
    let step_index =
        (state.step_index + i32::from(INDEX_TABLE[nibble as usize])).clamp(0, MAX_STEP_INDEX);

    let mut diff = step >> 3;
    if nibble & 4 != 0 {
        diff += step;
    }
    if nibble & 2 != 0 {
        diff += step >> 1;
    }
    if nibble & 1 != 0 {
        diff += step >> 2;
    }

    let predictor = if nibble & 8 != 0 {
        state.predictor - diff
    } else {
        state.predictor + diff
    };

    state.predictor = clip_int16(predictor);
    state.step_index = step_index;
    state.predictor as i16
}

/// `adpcm_ms_expand_nibble()`.
#[inline]
fn ms_expand_nibble(state: &mut MsState, nibble: u8) -> i16 {
    let nibble_i = i32::from(nibble);
    let mut predictor = state
        .sample1
        .wrapping_mul(state.coeff1)
        .wrapping_add(state.sample2.wrapping_mul(state.coeff2))
        / 64;
    predictor = predictor.wrapping_add(
        if nibble & 0x08 != 0 {
            nibble_i - 0x10
        } else {
            nibble_i
        }
        .wrapping_mul(state.idelta),
    );

    state.sample2 = state.sample1;
    state.sample1 = clip_int16(predictor);
    state.idelta = (i32::from(ADAPTATION_TABLE[nibble as usize]) * state.idelta) >> 8;
    state.idelta = state.idelta.clamp(16, MAX_MS_DELTA);

    state.sample1 as i16
}

/// Native ADPCM decoder for the IMA WAV and Microsoft variants.
pub struct AdpcmDecoder {
    codec_descriptor: CodecDescriptor,
    kind: AdpcmKind,
    channels: usize,
    sample_rate: u32,
    /// Block size in bytes; 0 means "the whole packet is one block".
    block_align: usize,
    channel_layout: ChannelLayout,
    time_base: Rational,
    ima: Vec<ImaState>,
    ms: Vec<MsState>,
    output_queue: VecDeque<Frame>,
    draining: bool,
}

impl AdpcmDecoder {
    fn new(kind: AdpcmKind, params: &CodecParameters) -> Result<Self> {
        let channels = params.channel_layout.nb_channels;
        if channels <= 0 {
            return Err(Error::InvalidData);
        }
        let channels = channels as usize;

        let (codec_id, name, long_name) = match kind {
            AdpcmKind::ImaWav => (CodecId::AdpcmImaWav, "adpcm_ima_wav", "ADPCM IMA WAV"),
            AdpcmKind::Ms => (CodecId::AdpcmMs, "adpcm_ms", "ADPCM Microsoft"),
        };

        // adpcm_decode_init(): per-variant channel limits.
        match kind {
            AdpcmKind::ImaWav => {
                if !(1..=2).contains(&channels) {
                    debug!(channels, "adpcm_ima_wav: invalid number of channels");
                    return Err(Error::InvalidData);
                }
                if !(2..=5).contains(&params.bits_per_coded_sample) {
                    debug!(
                        bits = params.bits_per_coded_sample,
                        "adpcm_ima_wav: invalid bits per sample"
                    );
                    return Err(Error::InvalidData);
                }
                // Only the 4-bit block layout is implemented.
                if params.bits_per_coded_sample != 4 {
                    return Err(Error::InvalidData.with_context(format!(
                        "adpcm_ima_wav: only 4-bit ADPCM is supported, got {} bits",
                        params.bits_per_coded_sample
                    )));
                }
            }
            AdpcmKind::Ms => {
                if !(1..=6).contains(&channels) {
                    debug!(channels, "adpcm_ms: invalid number of channels");
                    return Err(Error::InvalidData);
                }
            }
        }

        let channel_layout = if params.channel_layout.nb_channels == channels as i32 {
            params.channel_layout.clone()
        } else {
            ChannelLayout::unspec(channels as i32)
        };

        Ok(Self {
            codec_descriptor: CodecDescriptor {
                id: codec_id,
                media_type: MediaType::Audio,
                name,
                long_name,
                properties: CodecProperties::INTRA_ONLY.union(CodecProperties::LOSSY),
                profiles: &[],
            },
            kind,
            channels,
            sample_rate: params.sample_rate,
            block_align: params.block_align as usize,
            channel_layout,
            time_base: params.time_base,
            ima: vec![ImaState::default(); channels],
            ms: vec![MsState::default(); channels],
            output_queue: VecDeque::new(),
            draining: false,
        })
    }

    /// Queue one decoded frame of interleaved S16 samples.
    fn push_frame(&mut self, nb_samples: usize, samples: &[i16], pts: i64) {
        let mut pcm = Vec::with_capacity(samples.len() * 2);
        for &s in samples {
            pcm.extend_from_slice(&s.to_le_bytes());
        }

        let mut frame = Frame::new_audio(
            nb_samples as u32,
            SampleFormat::S16,
            self.sample_rate,
            self.channel_layout.clone(),
        );
        frame.pts = pts;
        frame.best_effort_timestamp = pts;
        frame.duration = nb_samples as i64;
        frame.time_base = self.time_base;
        if let FrameData::Audio(ref mut audio) = frame.data {
            audio.planes = vec![FramePlane {
                buffer: Buffer::from_slice(&pcm),
                offset: 0,
                linesize: pcm.len(),
            }];
        }
        self.output_queue.push_back(frame);
    }

    /// One IMA WAV block (`CASE(ADPCM_IMA_WAV)` for 4-bit samples).
    fn decode_ima_block(&mut self, buf: &[u8], pts: i64) -> Result<()> {
        let ch = self.channels;
        if buf.len() < 4 * ch {
            return Err(Error::InvalidData);
        }

        let nb_samples = 1 + (buf.len() - 4 * ch) / (4 * ch) * 8;
        let mut samples = vec![0i16; nb_samples * ch];
        let mut pos = 0usize;

        for (channel, state) in self.ima.iter_mut().enumerate() {
            let predictor = i16::from_le_bytes([buf[pos], buf[pos + 1]]);
            let step_index = buf[pos + 2];
            pos += 4;
            if step_index > MAX_STEP_INDEX as u8 {
                debug!(step_index, channel, "adpcm_ima_wav: invalid step index");
                return Err(Error::InvalidData);
            }
            state.predictor = i32::from(predictor);
            state.step_index = i32::from(step_index);
            samples[channel] = predictor;
        }

        for n in 0..(nb_samples - 1) / 8 {
            for (channel, state) in self.ima.iter_mut().enumerate() {
                for m in (0..8).step_by(2) {
                    let v = *buf.get(pos).ok_or(Error::InvalidData)?;
                    pos += 1;
                    samples[(1 + n * 8 + m) * ch + channel] = ima_expand_nibble(state, v & 0x0F);
                    samples[(1 + n * 8 + m + 1) * ch + channel] = ima_expand_nibble(state, v >> 4);
                }
            }
        }

        self.push_frame(nb_samples, &samples, pts);
        Ok(())
    }

    /// One MS ADPCM block (`CASE(ADPCM_MS)`).
    fn decode_ms_block(&mut self, buf: &[u8], pts: i64) -> Result<()> {
        let ch = self.channels;
        if buf.len() < 6 * ch {
            return Err(Error::InvalidData);
        }
        let nb_samples = (buf.len() - 6 * ch) * 2 / ch;
        // The per-channel block header itself carries two samples.
        if nb_samples < 2 {
            return Err(Error::InvalidData);
        }

        let mut samples = vec![0i16; nb_samples * ch];
        let mut pos = 0usize;

        if ch > 2 {
            // Planar in FFmpeg: each channel has its own header and nibbles.
            for channel in 0..ch {
                let state = &mut self.ms[channel];
                let block_predictor = *buf.get(pos).ok_or(Error::InvalidData)?;
                pos += 1;
                if block_predictor > 6 {
                    debug!(block_predictor, channel, "adpcm_ms: invalid predictor");
                    return Err(Error::InvalidData);
                }
                state.coeff1 = i32::from(ADAPT_COEFF1[block_predictor as usize]);
                state.coeff2 = i32::from(ADAPT_COEFF2[block_predictor as usize]);
                state.idelta = read_i16le(buf, &mut pos)?;
                state.sample1 = read_i16le(buf, &mut pos)?;
                state.sample2 = read_i16le(buf, &mut pos)?;

                samples[channel] = state.sample2 as i16;
                samples[ch + channel] = state.sample1 as i16;
                for n in 0..(nb_samples - 2) / 2 {
                    let byte = *buf.get(pos).ok_or(Error::InvalidData)?;
                    pos += 1;
                    samples[(2 + n * 2) * ch + channel] = ms_expand_nibble(state, byte >> 4);
                    samples[(3 + n * 2) * ch + channel] = ms_expand_nibble(state, byte & 0x0F);
                }
            }
        } else {
            let st = usize::from(ch == 2);
            for channel in 0..ch {
                let block_predictor = *buf.get(pos).ok_or(Error::InvalidData)?;
                pos += 1;
                if block_predictor > 6 {
                    debug!(block_predictor, channel, "adpcm_ms: invalid predictor");
                    return Err(Error::InvalidData);
                }
                self.ms[channel].coeff1 = i32::from(ADAPT_COEFF1[block_predictor as usize]);
                self.ms[channel].coeff2 = i32::from(ADAPT_COEFF2[block_predictor as usize]);
            }
            for state in self.ms.iter_mut().take(ch) {
                state.idelta = read_i16le(buf, &mut pos)?;
            }
            for state in self.ms.iter_mut().take(ch) {
                state.sample1 = read_i16le(buf, &mut pos)?;
            }
            for state in self.ms.iter_mut().take(ch) {
                state.sample2 = read_i16le(buf, &mut pos)?;
            }

            samples[0] = self.ms[0].sample2 as i16;
            let mut out = 1;
            if st == 1 {
                samples[out] = self.ms[1].sample2 as i16;
                out += 1;
            }
            samples[out] = self.ms[0].sample1 as i16;
            out += 1;
            if st == 1 {
                samples[out] = self.ms[1].sample1 as i16;
                out += 1;
            }

            for _ in 0..(nb_samples - 2) >> (1 - st) {
                let byte = *buf.get(pos).ok_or(Error::InvalidData)?;
                pos += 1;
                samples[out] = ms_expand_nibble(&mut self.ms[0], byte >> 4);
                samples[out + 1] = ms_expand_nibble(&mut self.ms[st], byte & 0x0F);
                out += 2;
            }
        }

        self.push_frame(nb_samples, &samples, pts);
        Ok(())
    }

    fn decode_packet(&mut self, data: &[u8], pts: i64) -> Result<()> {
        let block = if self.block_align > 0 {
            self.block_align
        } else {
            data.len()
        };
        if block == 0 {
            return Ok(());
        }

        let mut offset = 0usize;
        let mut first = true;
        while offset < data.len() {
            let end = (offset + block).min(data.len());
            let chunk = &data[offset..end];
            // FFmpeg re-feeds the remainder of a packet with pts cleared.
            let frame_pts = if first { pts } else { NOPTS_VALUE };
            first = false;
            match self.kind {
                AdpcmKind::ImaWav => self.decode_ima_block(chunk, frame_pts)?,
                AdpcmKind::Ms => self.decode_ms_block(chunk, frame_pts)?,
            }
            offset = end;
        }
        Ok(())
    }
}

fn read_i16le(buf: &[u8], pos: &mut usize) -> Result<i32> {
    let bytes = buf.get(*pos..*pos + 2).ok_or(Error::InvalidData)?;
    *pos += 2;
    Ok(i32::from(i16::from_le_bytes([bytes[0], bytes[1]])))
}

impl Decoder for AdpcmDecoder {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<()> {
        let Some(packet) = packet else {
            self.draining = true;
            return Ok(());
        };
        let data = packet.data.data();
        if data.is_empty() {
            return Ok(());
        }
        self.decode_packet(data, packet.pts)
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
        for state in &mut self.ima {
            *state = ImaState::default();
        }
        for state in &mut self.ms {
            *state = MsState::default();
        }
    }

    fn descriptor(&self) -> &CodecDescriptor {
        &self.codec_descriptor
    }
}

/// `adpcm_ima_wav` decoder factory.
struct AdpcmImaWavDecoderFactory;

impl DecoderFactory for AdpcmImaWavDecoderFactory {
    fn descriptor(&self) -> &DecoderDescriptor {
        static DESC: DecoderDescriptor = DecoderDescriptor {
            codec_id: CodecId::AdpcmImaWav,
            name: "adpcm_ima_wav",
            long_name: "ADPCM IMA WAV",
            media_type: MediaType::Audio,
            capabilities: CodecCapabilities::DR1,
            properties: CodecProperties::INTRA_ONLY.union(CodecProperties::LOSSY),
            priority: 100,
        };
        &DESC
    }

    fn create(&self, params: CodecParameters) -> Result<Box<dyn Decoder>> {
        Ok(Box::new(AdpcmDecoder::new(AdpcmKind::ImaWav, &params)?))
    }
}

/// `adpcm_ms` decoder factory.
struct AdpcmMsDecoderFactory;

impl DecoderFactory for AdpcmMsDecoderFactory {
    fn descriptor(&self) -> &DecoderDescriptor {
        static DESC: DecoderDescriptor = DecoderDescriptor {
            codec_id: CodecId::AdpcmMs,
            name: "adpcm_ms",
            long_name: "ADPCM Microsoft",
            media_type: MediaType::Audio,
            capabilities: CodecCapabilities::DR1,
            properties: CodecProperties::INTRA_ONLY.union(CodecProperties::LOSSY),
            priority: 100,
        };
        &DESC
    }

    fn create(&self, params: CodecParameters) -> Result<Box<dyn Decoder>> {
        Ok(Box::new(AdpcmDecoder::new(AdpcmKind::Ms, &params)?))
    }
}

inventory::submit!(&AdpcmImaWavDecoderFactory as &dyn DecoderFactory);
inventory::submit!(&AdpcmMsDecoderFactory as &dyn DecoderFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_codec::registry::find_decoder;

    #[test]
    fn registration() {
        let ima = find_decoder(CodecId::AdpcmImaWav).expect("IMA WAV decoder registered");
        assert_eq!(ima.descriptor().name, "adpcm_ima_wav");
        assert_eq!(ima.descriptor().priority, 100);
        assert_eq!(ima.descriptor().media_type, MediaType::Audio);

        let ms = find_decoder(CodecId::AdpcmMs).expect("MS ADPCM decoder registered");
        assert_eq!(ms.descriptor().name, "adpcm_ms");
        assert_eq!(ms.descriptor().priority, 100);
    }

    #[test]
    fn ima_nibble_expansion() {
        let mut state = ImaState::default();
        // step = 7, delta bits 4/2/1 -> 7 + 3 + 1, predictor 0 + 11.
        assert_eq!(ima_expand_nibble(&mut state, 7), 11);
        assert_eq!(state.predictor, 11);
        assert_eq!(state.step_index, 8);
        // step = 16, index delta -1 -> 7, diff = 2.
        assert_eq!(ima_expand_nibble(&mut state, 0), 13);

        // Predictor is clipped to int16.
        let mut state = ImaState {
            predictor: 32760,
            step_index: 88,
        };
        assert_eq!(ima_expand_nibble(&mut state, 7), 32767);
        let mut state = ImaState {
            predictor: -32760,
            step_index: 88,
        };
        assert_eq!(ima_expand_nibble(&mut state, 0xF), -32768);
    }

    #[test]
    fn ms_nibble_expansion() {
        let mut state = MsState {
            coeff1: 64,
            coeff2: 0,
            idelta: 100,
            sample1: 1000,
            sample2: 0,
        };
        // predictor = 1000 * 64 / 64 + 4 * 100.
        assert_eq!(ms_expand_nibble(&mut state, 4), 1400);
        assert_eq!(state.sample1, 1400);
        assert_eq!(state.sample2, 1000);
        // AdaptationTable[4] = 307: (307 * 100) >> 8.
        assert_eq!(state.idelta, 119);

        // The high bit is the sign: 0xC is -4.
        assert_eq!(ms_expand_nibble(&mut state, 0xC), 1400 - 4 * 119);
    }

    fn params(codec_id: CodecId, channels: i32, block_align: u32) -> CodecParameters {
        let mut params = CodecParameters::new(codec_id, MediaType::Audio);
        params.sample_rate = 8000;
        params.sample_format = SampleFormat::S16;
        params.channel_layout = ChannelLayout::unspec(channels);
        params.block_align = block_align;
        params.bits_per_coded_sample = 4;
        params.time_base = Rational::new(1, 8000);
        params
    }

    #[test]
    fn packet_is_split_into_blocks() {
        // 512 bytes = two 256-byte IMA blocks -> two 505-sample frames. The
        // second frame loses the packet pts, like FFmpeg's re-fed remainder.
        let mut decoder =
            AdpcmDecoder::new(AdpcmKind::ImaWav, &params(CodecId::AdpcmImaWav, 1, 256)).unwrap();
        let mut packet = Packet::new();
        packet.data = Buffer::from_slice(&[0u8; 512]);
        packet.pts = 123;
        decoder.send_packet(Some(&packet)).unwrap();

        let first = decoder.receive_frame().unwrap();
        assert_eq!(first.pts, 123);
        assert_eq!(first.audio().unwrap().planes[0].buffer.size(), 505 * 2);
        let second = decoder.receive_frame().unwrap();
        assert_eq!(second.pts, NOPTS_VALUE);
        assert_eq!(second.audio().unwrap().planes[0].buffer.size(), 505 * 2);
        assert!(matches!(decoder.receive_frame(), Err(Error::Again)));
    }

    #[test]
    fn rejects_invalid_parameters() {
        // IMA WAV is limited to two channels and 4-bit blocks here.
        assert!(
            AdpcmDecoder::new(AdpcmKind::ImaWav, &params(CodecId::AdpcmImaWav, 3, 256)).is_err()
        );
        let mut three_bit = params(CodecId::AdpcmImaWav, 1, 256);
        three_bit.bits_per_coded_sample = 3;
        assert!(AdpcmDecoder::new(AdpcmKind::ImaWav, &three_bit).is_err());
        // MS ADPCM accepts up to six channels.
        assert!(AdpcmDecoder::new(AdpcmKind::Ms, &params(CodecId::AdpcmMs, 7, 256)).is_err());
        assert!(AdpcmDecoder::new(AdpcmKind::Ms, &params(CodecId::AdpcmMs, 6, 1536)).is_ok());
    }
}
