use std::collections::VecDeque;

use oxmpeg_codec::decoder::{CodecParameters, Decoder, DecoderDescriptor};
use oxmpeg_codec::descriptor::{CodecCapabilities, CodecDescriptor, CodecProperties};
use oxmpeg_codec::registry::DecoderFactory;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::{
    ChannelLayout, VORBIS_CHANNEL_LAYOUT_OFFSETS, vorbis_channel_layout,
};
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame, FrameData, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::sample_format::SampleFormat;

use crate::decoder::trim_frame;

/// Decoder backing: one plain mono/stereo Opus decoder for mapping family 0,
/// or a multistream decoder for surround (families 1 and 255).
enum InnerDecoder {
    // OpusDecoder is ~11 KiB of state; box it so the enum stays small.
    Single(Box<rusty_opus::OpusDecoder>),
    Multistream(rusty_opus::multistream::OpusMSDecoder),
}

/// The fields of the RFC 7845 OpusHead identification header that select the
/// decoder topology.
struct OpusHead {
    channels: usize,
    mapping_family: u8,
    streams: usize,
    coupled_streams: usize,
    mapping: Vec<u8>,
}

impl OpusHead {
    /// Parse the header, or `None` if it is absent, truncated or malformed.
    fn parse(extradata: &[u8]) -> Option<Self> {
        if extradata.len() < 19 || &extradata[..8] != b"OpusHead" {
            return None;
        }
        // RFC 7845 §5.1: the upper four bits are the major version; only 0
        // is defined and a decoder must reject anything else.
        if extradata[8] >> 4 != 0 {
            return None;
        }
        let channels = extradata[9] as usize;
        if channels == 0 {
            return None;
        }
        let mapping_family = extradata[18];
        let (streams, coupled_streams, mapping) = if mapping_family == 0 {
            if channels > 2 {
                return None;
            }
            (1, channels - 1, (0..channels as u8).collect())
        } else {
            if extradata.len() < 21 + channels {
                return None;
            }
            (
                extradata[19] as usize,
                extradata[20] as usize,
                extradata[21..21 + channels].to_vec(),
            )
        };
        Some(Self {
            channels,
            mapping_family,
            streams,
            coupled_streams,
            mapping,
        })
    }
}

/// Opus decoder wrapper using the `rusty-opus` crate.
///
/// Opus always decodes at 48 kHz: that is the codec's internal rate and the
/// rate FFmpeg's Opus decoders output. rusty-opus can additionally downsample
/// to 8/12/16/24 kHz, but a container's declared rate (Matroska
/// `SamplingFrequency`, the OpusHead input rate) describes the signal that was
/// encoded, not the decoded PCM, so it must not select the decoder rate.
///
/// Surround Opus is coded as a channel-mapping family: an OpusHead with
/// mapping family 1 (Vorbis order) or 255 (discrete) names a set of Opus
/// streams, some coupled (stereo), plus a table mapping output channels onto
/// them. Those go through `rusty_opus::multistream::OpusMSDecoder`.
struct OpusDecoderWrapper {
    inner: InnerDecoder,
    /// Multistream layout, kept so `flush` can rebuild the decoder.
    ms_layout: Option<rusty_opus::multistream::ChannelLayout>,
    pending_packets: VecDeque<Packet>,
    drained: bool,
    sample_rate: u32,
    channels: usize,
    channel_layout: ChannelLayout,
    codec_descriptor: CodecDescriptor,
    /// Reusable decode buffer (f32, interleaved, max frame size).
    decode_buf: Vec<f32>,
    /// Encoder delay from the Opus ID header, in output-rate samples.
    /// Container demuxers do not always surface this as packet trim (for
    /// example Matroska's CodecDelay), so the decoder applies it itself.
    pre_skip: u32,
    /// Samples still to remove from the start of upcoming decoded frames:
    /// the container's start trim when it provides one (it may span several
    /// packets), otherwise the ID-header `pre_skip`.
    start_trim_remaining: u32,
    /// Whether the first packet has been inspected for demuxer-supplied trim.
    saw_first_packet: bool,
}

impl OpusDecoderWrapper {
    fn new(params: CodecParameters) -> Result<Self> {
        let head = OpusHead::parse(&params.extradata);

        // Determine channel count. Priority:
        // 1. Opus ID header in extradata (byte 9 = channel count, per RFC 7845)
        // 2. Explicit channel layout from container
        // 3. Default to stereo (most common for Opus)
        let channels = if let Some(head) = &head {
            head.channels
        } else if params.channel_layout.nb_channels > 0 {
            params.channel_layout.nb_channels as usize
        } else {
            2 // Opus default: stereo
        };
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

        // Select the decoder topology from the OpusHead mapping family:
        //  - 0: one mono/stereo stream (the original path);
        //  - 1: Vorbis surround; OpusHead carries streams/coupled/mapping and
        //    the channels are in Vorbis order, remapped here to FFmpeg order
        //    exactly like libavcodec's `ff_opus_parse_extradata`;
        //  - 255: discrete, application-defined mapping, used as-is.
        let (inner, ms_layout, channel_layout) = match head {
            Some(head) if head.mapping_family != 0 => {
                if head.mapping_family != 1 && head.mapping_family != 255 {
                    return Err(Error::Other(format!(
                        "opus: unsupported channel mapping family {}",
                        head.mapping_family
                    )));
                }
                let mapping = if head.mapping_family == 1 {
                    let offsets = VORBIS_CHANNEL_LAYOUT_OFFSETS
                        .get(head.channels - 1)
                        .ok_or_else(|| {
                            Error::Other(format!(
                                "opus: mapping family 1 supports 1-8 channels, got {}",
                                head.channels
                            ))
                        })?;
                    offsets.iter().map(|&o| head.mapping[o as usize]).collect()
                } else {
                    head.mapping.clone()
                };
                let layout = rusty_opus::multistream::ChannelLayout::new(
                    head.channels,
                    head.streams,
                    head.coupled_streams,
                    mapping,
                )
                .map_err(|e| Error::Other(format!("opus multistream layout: {e}")))?;
                let inner = rusty_opus::multistream::OpusMSDecoder::with_layout(
                    sample_rate as i32,
                    layout.clone(),
                )
                .map_err(|e| Error::Other(format!("rusty-opus multistream init: {e}")))?;
                let channel_layout = if head.mapping_family == 1 {
                    vorbis_channel_layout(head.channels).expect("validated 1-8 channels")
                } else if params.channel_layout.nb_channels as usize == head.channels {
                    params.channel_layout
                } else {
                    ChannelLayout::unspec(head.channels as i32)
                };
                (
                    InnerDecoder::Multistream(inner),
                    Some(layout),
                    channel_layout,
                )
            }
            _ if channels <= 2 => {
                let inner = rusty_opus::OpusDecoder::new(sample_rate as i32, channels)
                    .map_err(|e| Error::Other(format!("rusty-opus init: {e}")))?;
                let channel_layout = if params.channel_layout.nb_channels > 0 {
                    params.channel_layout
                } else {
                    match channels {
                        1 => ChannelLayout::mono(),
                        _ => ChannelLayout::stereo(),
                    }
                };
                (InnerDecoder::Single(Box::new(inner)), None, channel_layout)
            }
            // More than two channels without a usable OpusHead mapping: there
            // is no way to know how streams map onto channels (FFmpeg and
            // libopus reject this too).
            _ => {
                return Err(Error::Other(format!(
                    "opus: {channels} channels require an OpusHead channel mapping"
                )));
            }
        };

        let max_frame = 5760 * channels;

        Ok(Self {
            inner,
            ms_layout,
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
            start_trim_remaining: 0,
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
        loop {
            let Some(pkt) = self.pending_packets.pop_front() else {
                return if self.drained {
                    Err(Error::Eof)
                } else {
                    Err(Error::Again)
                };
            };
            let data = pkt.data.data();

            let samples_per_channel = match &mut self.inner {
                InnerDecoder::Single(dec) => dec.decode(data, 5760, &mut self.decode_buf),
                InnerDecoder::Multistream(dec) => dec.decode(data, 5760, &mut self.decode_buf),
            }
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
            // that nothing consumes. Prefer the container's trim (start and
            // end), and fall back to the ID-header value for the start.
            let (pkt_trim_start, trim_end) = crate::decoder::packet_trim(&pkt);
            if !self.saw_first_packet {
                self.saw_first_packet = true;
                // A demuxer-supplied start trim means gapless handling is
                // already in place; do not remove the encoder delay twice.
                self.start_trim_remaining = if pkt_trim_start == 0 {
                    self.pre_skip
                } else {
                    pkt_trim_start
                };
            } else if pkt_trim_start > self.start_trim_remaining {
                // A new chain link restarts its own pre-skip.
                self.start_trim_remaining = pkt_trim_start;
            }
            let trim_start = self.start_trim_remaining.min(samples_per_channel as u32) as usize;
            self.start_trim_remaining -= trim_start as u32;
            if trim_start > 0 || trim_end > 0 {
                frame = trim_frame(frame, trim_start, trim_end as usize)?;
            }

            // A frame that is entirely codec delay (the pre-skip outlasting the
            // frame, e.g. 2.5 ms frames under a 312-sample pre-skip) carries no
            // output samples: continue with the next packet instead of
            // returning an empty frame.
            if matches!(&frame.data, FrameData::Audio(audio) if audio.nb_samples == 0) {
                continue;
            }
            return Ok(frame);
        }
    }

    fn flush(&mut self) {
        self.inner = match &self.ms_layout {
            Some(layout) => InnerDecoder::Multistream(
                rusty_opus::multistream::OpusMSDecoder::with_layout(
                    self.sample_rate as i32,
                    layout.clone(),
                )
                .expect("opus multistream reinit"),
            ),
            None => InnerDecoder::Single(Box::new(
                rusty_opus::OpusDecoder::new(self.sample_rate as i32, self.channels)
                    .expect("opus decoder reinit"),
            )),
        };
        self.pending_packets.clear();
        self.drained = false;
        self.start_trim_remaining = 0;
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

    /// The Ogg demuxer reports gapless trim as `SkipSamples` side data (start
    /// and end, u32 LE). Consuming only the ID-header pre-skip leaves the
    /// encoder's tail padding in the output.
    #[test]
    fn skip_samples_side_data_trims_start_and_end() {
        use oxmpeg_core::packet::{PacketSideData, PacketSideDataType};

        let mut encoder = rusty_opus::OpusEncoder::new(48_000, 1, rusty_opus::Application::Audio)
            .expect("mono encoder");
        let input = vec![0.1f32; 960];
        let mut packet = vec![0u8; 4000];
        let len = encoder.encode(&input, 960, &mut packet).expect("encode");

        let mut decoder =
            OpusDecoderWrapper::new(params_with_head(without_pre_skip(opus_head(1, 0, &[]))))
                .expect("mono decoder");
        let mut pkt = Packet::new();
        pkt.data = Buffer::from_slice(&packet[..len]);
        let mut side = Vec::new();
        side.extend_from_slice(&100u32.to_le_bytes());
        side.extend_from_slice(&200u32.to_le_bytes());
        pkt.side_data.push(PacketSideData {
            data_type: PacketSideDataType::SkipSamples,
            data: side,
        });
        decoder.send_packet(Some(&pkt)).expect("send");
        let frame = decoder.receive_frame().expect("decode");
        let FrameData::Audio(audio) = frame.data else {
            panic!("expected an audio frame");
        };
        assert_eq!(audio.nb_samples, 960 - 100 - 200);
    }

    /// A start trim can be longer than one packet (RFC 7845 allows any
    /// pre-skip, and Opus packets go down to 120 samples): the remainder must
    /// carry over to the next packet instead of being dropped.
    #[test]
    fn start_trim_spans_packets() {
        let mut decoder =
            OpusDecoderWrapper::new(params_with_head(without_pre_skip(opus_head(1, 0, &[]))))
                .expect("mono decoder");
        let mut packet = vec![0u8; 4000];
        let mut encoder = rusty_opus::OpusEncoder::new(48_000, 1, rusty_opus::Application::Audio)
            .expect("mono encoder");
        let len = encoder
            .encode(&vec![0.1f32; 960], 960, &mut packet)
            .expect("encode");

        // 1200 samples of start trim: all of the first frame and 240 of the
        // second. Send both up front: the first frame is entirely trimmed and
        // main's decoder skips empty frames, so the first returned frame is
        // the second packet minus the 240-sample remainder.
        for i in 0..2 {
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&packet[..len]);
            if i == 0 {
                pkt.trim_start = 1200;
            }
            decoder.send_packet(Some(&pkt)).expect("send");
        }
        let frame = decoder.receive_frame().expect("decode");
        let FrameData::Audio(audio) = frame.data else {
            panic!("expected an audio frame");
        };
        assert_eq!(audio.nb_samples, 720);
        assert_eq!(decoder.receive_frame().unwrap_err(), Error::Again);
    }

    /// Build an OpusHead the way RFC 7845 lays it out.
    fn opus_head(channels: u8, family: u8, table: &[u8]) -> Vec<u8> {
        let mut h = b"OpusHead".to_vec();
        h.push(1); // version
        h.push(channels);
        h.extend_from_slice(&312u16.to_le_bytes()); // pre-skip
        h.extend_from_slice(&48_000u32.to_le_bytes()); // input rate
        h.extend_from_slice(&0i16.to_le_bytes()); // gain
        h.push(family);
        h.extend_from_slice(table);
        h
    }

    /// Clear the pre-skip so decode tests see the full decoded frame.
    fn without_pre_skip(mut head: Vec<u8>) -> Vec<u8> {
        head[10..12].copy_from_slice(&0u16.to_le_bytes());
        head
    }

    fn params_with_head(head: Vec<u8>) -> CodecParameters {
        let mut params = CodecParameters::new(CodecId::Opus, MediaType::Audio);
        params.extradata = head;
        params.sample_rate = 48_000;
        params
    }

    /// Family 0 implies the mono/stereo stream layout; families 1 and 255 read
    /// streams, coupled streams and the mapping table from bytes 19 onward.
    #[test]
    fn opus_head_parses_mapping_families() {
        let mono = OpusHead::parse(&opus_head(1, 0, &[])).expect("mono head");
        assert_eq!(
            (mono.channels, mono.streams, mono.coupled_streams),
            (1, 1, 0)
        );
        assert_eq!(mono.mapping, vec![0]);

        let stereo = OpusHead::parse(&opus_head(2, 0, &[])).expect("stereo head");
        assert_eq!(
            (stereo.channels, stereo.streams, stereo.coupled_streams),
            (2, 1, 1)
        );
        assert_eq!(stereo.mapping, vec![0, 1]);

        let five_one =
            OpusHead::parse(&opus_head(6, 1, &[4, 2, 0, 4, 1, 2, 3, 5])).expect("5.1 head");
        assert_eq!(five_one.mapping_family, 1);
        assert_eq!(
            (
                five_one.channels,
                five_one.streams,
                five_one.coupled_streams
            ),
            (6, 4, 2)
        );
        assert_eq!(five_one.mapping, vec![0, 4, 1, 2, 3, 5]);

        let discrete =
            OpusHead::parse(&opus_head(4, 255, &[2, 0, 1, 255, 0, 1])).expect("255 head");
        assert_eq!(discrete.mapping_family, 255);
        assert_eq!(
            (
                discrete.channels,
                discrete.streams,
                discrete.coupled_streams
            ),
            (4, 2, 0)
        );
        assert_eq!(discrete.mapping, vec![1, 255, 0, 1]);

        // Family 0 is only defined for 1-2 channels; a truncated mapping
        // table and a zero channel count are malformed.
        assert!(OpusHead::parse(&opus_head(6, 0, &[])).is_none());
        assert!(OpusHead::parse(&opus_head(6, 1, &[4, 2, 0, 4, 1])).is_none());
        assert!(OpusHead::parse(&opus_head(0, 0, &[])).is_none());
        assert!(OpusHead::parse(b"OpusTags").is_none());
    }

    /// Family 1 is Vorbis channel order. The decoder must be built with the
    /// mapping reordered to FFmpeg's native order (like
    /// `ff_opus_parse_extradata`) and labelled with the matching layout.
    #[test]
    fn family1_5_1_uses_ffmpeg_channel_order() {
        let decoder =
            OpusDecoderWrapper::new(params_with_head(opus_head(6, 1, &[4, 2, 0, 4, 1, 2, 3, 5])))
                .expect("5.1 decoder");
        assert_eq!(decoder.channels, 6);
        assert_eq!(decoder.channel_layout.nb_channels, 6);
        assert_eq!(decoder.channel_layout.to_string(), "5.1");
        let layout = decoder.ms_layout.expect("multistream layout");
        assert_eq!(layout.nb_streams, 4);
        assert_eq!(layout.nb_coupled_streams, 2);
        // Vorbis [FL, FC, FR, BL, BR, LFE] -> FFmpeg [FL, FR, FC, LFE, BL, BR].
        assert_eq!(layout.mapping, vec![0, 1, 4, 5, 2, 3]);
        assert!(matches!(decoder.inner, InnerDecoder::Multistream(_)));
    }

    /// Family 255 keeps the application-defined mapping untouched, and a
    /// container layout is only kept when it agrees on the channel count.
    #[test]
    fn family255_keeps_explicit_mapping() {
        let decoder =
            OpusDecoderWrapper::new(params_with_head(opus_head(4, 255, &[2, 0, 1, 255, 0, 1])))
                .expect("discrete decoder");
        assert_eq!(decoder.channels, 4);
        assert_eq!(decoder.channel_layout.nb_channels, 4);
        let layout = decoder.ms_layout.expect("multistream layout");
        assert_eq!(layout.mapping, vec![1, 255, 0, 1]);
        assert!(matches!(decoder.inner, InnerDecoder::Multistream(_)));
    }

    /// Without an OpusHead there is no channel mapping for more than two
    /// channels, and unsupported families are rejected.
    #[test]
    fn unmapped_multichannel_is_rejected() {
        let mut params = CodecParameters::new(CodecId::Opus, MediaType::Audio);
        params.channel_layout = ChannelLayout::surround_5_1();
        assert!(OpusDecoderWrapper::new(params).is_err());

        let ambisonic =
            OpusDecoderWrapper::new(params_with_head(opus_head(4, 2, &[2, 2, 0, 1, 2, 3])));
        assert!(ambisonic.is_err());
    }

    /// Decode a real multistream packet: 5.1 encoded by the rusty-opus
    /// multistream encoder, decoded through the wrapper with a family-1
    /// OpusHead. The channel amplitudes come back in FFmpeg order, which
    /// proves both the remux and the Vorbis -> FFmpeg reorder.
    #[test]
    fn family1_5_1_decodes_multistream_packets() {
        // Vorbis order is [FL, FC, FR, BL, BR, LFE]; distinct amplitudes
        // identify each channel after the reorder.
        let amps_vorbis = [0.4f32, 0.1, 0.3, 0.2, 0.05, 0.15];
        let mut encoder = rusty_opus::multistream::OpusMSEncoder::new(
            48_000,
            6,
            1,
            rusty_opus::Application::Audio,
        )
        .expect("5.1 encoder");
        let mut input = vec![0f32; 960 * 6];
        for i in 0..960 {
            let t = i as f32 / 48_000.0;
            for (c, amp) in amps_vorbis.iter().enumerate() {
                input[i * 6 + c] = amp * (2.0 * std::f32::consts::PI * 440.0 * t).sin();
            }
        }
        let packet = encoder.encode(&input, 960).expect("encode 5.1");

        let mut decoder = OpusDecoderWrapper::new(params_with_head(without_pre_skip(opus_head(
            6,
            1,
            &[4, 2, 0, 4, 1, 2, 3, 5],
        ))))
        .expect("5.1 decoder");
        let mut pkt = Packet::new();
        pkt.data = Buffer::from_slice(&packet);
        decoder.send_packet(Some(&pkt)).expect("send");
        let frame = decoder.receive_frame().expect("decode");

        let FrameData::Audio(audio) = frame.data else {
            panic!("expected an audio frame");
        };
        assert_eq!(audio.nb_samples, 960);
        assert_eq!(audio.channel_layout.nb_channels, 6);
        let pcm: Vec<f32> = audio.planes[0]
            .buffer
            .data()
            .chunks_exact(4)
            .map(|b| f32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        assert_eq!(pcm.len(), 960 * 6);

        let rms: Vec<f32> = (0..6)
            .map(|c| {
                let sum: f32 = (0..960).map(|i| pcm[i * 6 + c] * pcm[i * 6 + c]).sum();
                (sum / 960.0).sqrt()
            })
            .collect();
        // FFmpeg order takes Vorbis channel offsets[ch] for output channel ch.
        let offsets = VORBIS_CHANNEL_LAYOUT_OFFSETS[5];
        for i in 0..6 {
            for j in 0..6 {
                let want_i = amps_vorbis[offsets[i] as usize];
                let want_j = amps_vorbis[offsets[j] as usize];
                if want_i > want_j + 0.05 {
                    assert!(
                        rms[i] > rms[j],
                        "channel {i} (rms {}) should be louder than {j} (rms {})",
                        rms[i],
                        rms[j]
                    );
                }
            }
        }
    }

    /// Family 255 can name a channel as silent (mapping 255): it must be
    /// zeroed while the mapped channel carries the decoded audio.
    #[test]
    fn family255_silent_channel_is_zeroed() {
        let mut encoder = rusty_opus::OpusEncoder::new(48_000, 2, rusty_opus::Application::Audio)
            .expect("stereo encoder");
        let input: Vec<f32> = (0..960)
            .flat_map(|i| {
                let s = 0.3 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 48_000.0).sin();
                [s, -s]
            })
            .collect();
        let mut packet = vec![0u8; 4000];
        let len = encoder.encode(&input, 960, &mut packet).expect("encode");

        // One coupled stream, output channel 0 takes its left channel and
        // output channel 1 is silent.
        let mut decoder = OpusDecoderWrapper::new(params_with_head(without_pre_skip(opus_head(
            2,
            255,
            &[1, 1, 0, 255],
        ))))
        .expect("discrete decoder");
        let mut pkt = Packet::new();
        pkt.data = Buffer::from_slice(&packet[..len]);
        decoder.send_packet(Some(&pkt)).expect("send");
        let frame = decoder.receive_frame().expect("decode");

        let FrameData::Audio(audio) = frame.data else {
            panic!("expected an audio frame");
        };
        let pcm: Vec<f32> = audio.planes[0]
            .buffer
            .data()
            .chunks_exact(4)
            .map(|b| f32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let energy_left: f32 = (0..960).map(|i| pcm[i * 2].abs()).sum();
        let energy_silent: f32 = (0..960).map(|i| pcm[i * 2 + 1].abs()).sum();
        assert!(energy_left > 1.0, "mapped channel should carry audio");
        assert_eq!(energy_silent, 0.0, "unmapped channel must be silent");
    }

    /// 2.5 ms frames under a pre-skip longer than one frame: a fully trimmed
    /// frame carries no output samples and must not be returned as an empty
    /// frame - decoding continues with the next queued packet.
    #[test]
    fn fully_trimmed_frames_are_skipped() {
        let mut encoder = rusty_opus::OpusEncoder::new(48_000, 1, rusty_opus::Application::Audio)
            .expect("test encoder");
        let input = vec![0.1f32; 120]; // 2.5 ms at 48 kHz
        let mut packet = vec![0u8; 4000];
        let len = encoder.encode(&input, 120, &mut packet).expect("encode");

        let mut head = without_pre_skip(opus_head(1, 0, &[]));
        head[10..12].copy_from_slice(&120u16.to_le_bytes()); // one frame of pre-skip
        let mut decoder = OpusDecoderWrapper::new(params_with_head(head)).expect("decoder");

        for _ in 0..2 {
            let mut pkt = Packet::new();
            pkt.data = Buffer::from_slice(&packet[..len]);
            decoder.send_packet(Some(&pkt)).expect("send");
        }
        // The first packet is entirely pre-skip, so the first returned frame
        // is the second packet's full 120 samples.
        let frame = decoder.receive_frame().expect("decode");
        let FrameData::Audio(audio) = frame.data else {
            panic!("expected an audio frame");
        };
        assert_eq!(audio.nb_samples, 120);
        assert_eq!(decoder.receive_frame().unwrap_err(), Error::Again);
    }
}
