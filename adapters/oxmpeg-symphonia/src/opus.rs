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

use crate::decoder::trim_frame;

/// Opus decoder wrapper using the `rusty-opus` crate.
///
/// Opus always decodes at 48 kHz: that is the codec's internal rate and the
/// rate FFmpeg's Opus decoders output. rusty-opus can additionally downsample
/// to 8/12/16/24 kHz, but a container's declared rate (Matroska
/// `SamplingFrequency`, the OpusHead input rate) describes the signal that was
/// encoded, not the decoded PCM, so it must not select the decoder rate.
struct OpusDecoderWrapper {
    inner: rusty_opus::OpusDecoder,
    pending_packets: VecDeque<Packet>,
    drained: bool,
    sample_rate: u32,
    channels: usize,
    channel_layout: ChannelLayout,
    codec_descriptor: CodecDescriptor,
    /// Reusable decode buffer (f32, interleaved, max frame size).
    decode_buf: Vec<f32>,
    /// Encoder delay from the Opus ID header, converted to output-rate samples.
    /// Container demuxers do not always surface this as packet trim (for
    /// example Matroska's CodecDelay), so the decoder applies it itself.
    pre_skip: u32,
    /// Part of `pre_skip` still to remove from upcoming decoded frames.
    pre_skip_remaining: u32,
    /// Whether the first packet has been inspected for demuxer-supplied trim.
    saw_first_packet: bool,
}

impl OpusDecoderWrapper {
    fn new(params: CodecParameters) -> Result<Self> {
        // Determine channel count. Priority:
        // 1. Explicit channel layout from container
        // 2. Opus ID header in extradata (byte 9 = channel count, per RFC 7845)
        // 3. Default to stereo (most common for Opus)
        let channels = if params.channel_layout.nb_channels > 0 {
            params.channel_layout.nb_channels as usize
        } else if params.extradata.len() >= 10 && &params.extradata[..8] == b"OpusHead" {
            params.extradata[9] as usize
        } else {
            2 // Opus default: stereo
        };
        // rusty-opus supports 1 or 2 channels (mono/stereo).
        // For surround, you'd need OpusMultistreamDecoder.
        if channels > 2 {
            return Err(Error::Other(format!(
                "rusty-opus: only mono/stereo supported, got {channels} channels"
            )));
        }
        let channels = channels.max(1);

        // Opus always decodes at 48 kHz, whatever rate the container declares.
        // FFmpeg's native Opus decoder hardcodes the frame rate to 48000, and
        // its libopus wrapper rounds a declared rate up to a supported one
        // (44.1 kHz -> 48 kHz). rusty-opus rejects everything except
        // 8/12/16/24/48 kHz, so passing a 44.1 kHz container rate through made
        // the decoder fail to open.
        let sample_rate = 48_000;

        // RFC 7845 OpusHead: bytes 10..12 hold the pre-skip in 48 kHz samples,
        // independent of any rate the container declares.
        let pre_skip = if params.extradata.len() >= 12 && &params.extradata[..8] == b"OpusHead" {
            u16::from_le_bytes([params.extradata[10], params.extradata[11]]) as u32
        } else {
            0
        };

        let inner = rusty_opus::OpusDecoder::new(sample_rate as i32, channels)
            .map_err(|e| Error::Other(format!("rusty-opus init: {e}")))?;

        let max_frame = 5760 * channels;

        // Use the resolved channel count for layout
        let channel_layout = if params.channel_layout.nb_channels > 0 {
            params.channel_layout
        } else {
            match channels {
                1 => ChannelLayout::mono(),
                2 => ChannelLayout::stereo(),
                _ => ChannelLayout::unspec(channels as i32),
            }
        };

        Ok(Self {
            inner,
            pending_packets: VecDeque::new(),
            drained: false,
            sample_rate,
            channels,
            channel_layout,
            codec_descriptor: CodecDescriptor {
                id: CodecId::Opus,
                media_type: MediaType::Audio,
                name: "opus",
                long_name: "Opus audio decoder [rusty-opus]",
                properties: CodecProperties::LOSSY,
                profiles: &[],
            },
            decode_buf: vec![0.0f32; max_frame],
            pre_skip,
            pre_skip_remaining: 0,
            saw_first_packet: false,
        })
    }
}

impl Decoder for OpusDecoderWrapper {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<()> {
        match packet {
            Some(pkt) => {
                self.pending_packets.push_back(pkt.clone());
                Ok(())
            }
            None => {
                self.drained = true;
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        if let Some(pkt) = self.pending_packets.pop_front() {
            let data = pkt.data.data();

            let samples_per_channel = self
                .inner
                .decode(data, 5760, &mut self.decode_buf)
                .map_err(|e| Error::Other(format!("rusty-opus decode: {e}")))?;

            let total_samples = samples_per_channel * self.channels;

            // Convert f32 interleaved to bytes
            let mut pcm_bytes = Vec::with_capacity(total_samples * 4);
            for &sample in &self.decode_buf[..total_samples] {
                pcm_bytes.extend_from_slice(&sample.to_ne_bytes());
            }

            let buffer = Buffer::from_slice(&pcm_bytes);
            let plane = FramePlane {
                buffer,
                offset: 0,
                linesize: pcm_bytes.len(),
            };

            let mut frame = Frame::new_audio(
                samples_per_channel as u32,
                SampleFormat::Flt,
                self.sample_rate,
                self.channel_layout.clone(),
            );
            frame.pts = pkt.pts;
            frame.duration = samples_per_channel as i64;

            if let FrameData::Audio(ref mut audio) = frame.data {
                audio.planes = vec![plane];
            }

            // Apply gapless trim. Demuxers do not always expose the Opus
            // ID-header pre-skip as packet trim: Symphonia ignores Matroska's
            // CodecDelay and Oxmpeg's Ogg demuxer emits SkipSamples side data
            // that nothing consumes. Fall back to the ID-header value.
            let mut trim_start = pkt.trim_start as usize;
            let trim_end = pkt.trim_end as usize;
            if !self.saw_first_packet {
                self.saw_first_packet = true;
                // A demuxer-supplied trim means gapless handling is already
                // in place; do not remove the encoder delay twice.
                self.pre_skip_remaining = if pkt.trim_start == 0 {
                    self.pre_skip
                } else {
                    0
                };
            }
            if self.pre_skip_remaining > 0 {
                let take = self.pre_skip_remaining.min(samples_per_channel as u32) as usize;
                trim_start += take;
                self.pre_skip_remaining -= take as u32;
            }
            if trim_start > 0 || trim_end > 0 {
                frame = trim_frame(frame, trim_start, trim_end)?;
            }

            Ok(frame)
        } else if self.drained {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }

    fn flush(&mut self) {
        self.inner = rusty_opus::OpusDecoder::new(self.sample_rate as i32, self.channels)
            .expect("opus decoder reinit");
        self.pending_packets.clear();
        self.drained = false;
        self.pre_skip_remaining = 0;
        self.saw_first_packet = false;
    }

    fn descriptor(&self) -> &CodecDescriptor {
        &self.codec_descriptor
    }
}

// --- Factory registration ---

struct OpusDecoderFactory;

impl DecoderFactory for OpusDecoderFactory {
    fn descriptor(&self) -> &DecoderDescriptor {
        static DESC: DecoderDescriptor = DecoderDescriptor {
            codec_id: CodecId::Opus,
            name: "opus",
            long_name: "Opus audio decoder [rusty-opus]",
            media_type: MediaType::Audio,
            capabilities: CodecCapabilities::empty(),
            properties: CodecProperties::LOSSY,
            priority: 100,
        };
        &DESC
    }

    fn create(&self, params: CodecParameters) -> Result<Box<dyn Decoder>> {
        Ok(Box::new(OpusDecoderWrapper::new(params)?))
    }
}

inventory::submit!(&OpusDecoderFactory as &dyn DecoderFactory);

#[cfg(test)]
mod tests {
    use super::*;

    /// The gapless delay lives in bytes 10..12 of the Opus identification
    /// header (RFC 7845), not in the Matroska or Ogg packet metadata.
    #[test]
    fn pre_skip_is_read_from_id_header() {
        let mut extradata = b"OpusHead".to_vec();
        extradata.extend_from_slice(&[1, 1]); // version, channels
        extradata.extend_from_slice(&312u16.to_le_bytes()); // pre-skip
        extradata.extend_from_slice(&8_000u32.to_le_bytes()); // input rate
        extradata.extend_from_slice(&[0, 0, 0]); // gain, mapping family

        let mut params = CodecParameters::new(CodecId::Opus, MediaType::Audio);
        params.extradata = extradata;
        params.sample_rate = 48_000;

        let decoder = OpusDecoderWrapper::new(params).expect("decoder init");
        assert_eq!(decoder.pre_skip, 312);
    }

    /// A missing or short identification header must not invent a delay.
    #[test]
    fn pre_skip_defaults_to_zero_without_header() {
        let params = CodecParameters::new(CodecId::Opus, MediaType::Audio);
        let decoder = OpusDecoderWrapper::new(params).expect("decoder init");
        assert_eq!(decoder.pre_skip, 0);
    }

    /// A container may declare a rate rusty-opus cannot decode at (44.1 kHz is
    /// the classic case). The decoder must still open at Opus's 48 kHz, and the
    /// pre-skip, which RFC 7845 defines in 48 kHz samples, must not be rescaled
    /// to the declared rate.
    #[test]
    fn declared_44100_rate_opens_at_48k() {
        let mut extradata = b"OpusHead".to_vec();
        extradata.extend_from_slice(&[1, 1]); // version, channels
        extradata.extend_from_slice(&312u16.to_le_bytes()); // pre-skip
        extradata.extend_from_slice(&44_100u32.to_le_bytes()); // input rate
        extradata.extend_from_slice(&[0, 0, 0]); // gain, mapping family

        let mut params = CodecParameters::new(CodecId::Opus, MediaType::Audio);
        params.extradata = extradata;
        params.sample_rate = 44_100;

        let decoder = OpusDecoderWrapper::new(params).expect("decoder init at declared 44.1 kHz");
        assert_eq!(decoder.sample_rate, 48_000);
        assert_eq!(decoder.pre_skip, 312);
    }

    /// Decoded PCM is labelled with the rate it actually has (48 kHz), not the
    /// rate the container declared, so gapless trim and downstream muxers stay
    /// consistent.
    #[test]
    fn decoded_frames_are_48k_for_a_44100_declared_stream() {
        let mut params = CodecParameters::new(CodecId::Opus, MediaType::Audio);
        params.sample_rate = 44_100;
        params.channel_layout = ChannelLayout::mono();
        let mut decoder = OpusDecoderWrapper::new(params).expect("decoder init");

        let mut encoder = rusty_opus::OpusEncoder::new(48_000, 1, rusty_opus::Application::Audio)
            .expect("test encoder");
        let input = vec![0.1f32; 960]; // 20 ms at 48 kHz
        let mut packet = vec![0u8; 4000];
        let len = encoder.encode(&input, 960, &mut packet).expect("encode");

        let mut pkt = Packet::new();
        pkt.data = Buffer::from_slice(&packet[..len]);
        decoder.send_packet(Some(&pkt)).expect("send");
        let frame = decoder.receive_frame().expect("decode");

        match frame.data {
            FrameData::Audio(audio) => {
                assert_eq!(audio.sample_rate, 48_000);
                assert_eq!(audio.nb_samples, 960);
            }
            FrameData::Video(_) => panic!("expected an audio frame"),
        }
    }
}
