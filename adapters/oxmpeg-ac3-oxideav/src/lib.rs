#![forbid(unsafe_code)]
//! AC-3 and E-AC-3 adapters backed by the pure-Rust `oxideav-ac3` crate
//! (MIT). No upstream source is copied here: this crate only converts between
//! oxmpeg's and oxideav's frame/packet/parameter types.
//!
//! Both codecs are self-describing syncframes, so no extradata is needed.

use std::collections::VecDeque;

use oxideav_core::{
    AudioFrame as OAudioFrame, CodecId as OCodecId, CodecParameters as OParams,
    Decoder as ODecoder, Encoder as OEncoder, Frame as OFrame, Packet as OPacket,
    SampleFormat as OSample,
};

use oxmpeg_codec::decoder::{CodecParameters as WParams, Decoder as WDecoder};
use oxmpeg_codec::descriptor::{CodecCapabilities, CodecProperties};
use oxmpeg_codec::encoder::{Encoder as WEncoder, EncoderBuilder};
use oxmpeg_codec::registry::{DecoderFactory, EncoderFactory};
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::channel_layout::{Channel, ChannelLayout};
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame as WFrame, FrameData, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet as WPacket, PacketFlags as WPacketFlags};
use oxmpeg_core::rational::Rational;
use oxmpeg_core::sample_format::SampleFormat as WSample;

const NOPTS: i64 = i64::MIN;

fn to_w_error(e: oxideav_core::Error) -> Error {
    match e {
        oxideav_core::Error::NeedMore => Error::Again,
        oxideav_core::Error::Eof => Error::Eof,
        other => Error::Other(other.to_string()),
    }
}

fn layout(channels: u16) -> oxmpeg_core::channel_layout::ChannelLayout {
    use oxmpeg_core::channel_layout::ChannelLayout;
    match channels {
        1 => ChannelLayout::mono(),
        2 => ChannelLayout::stereo(),
        6 => ChannelLayout::surround_5_1(),
        8 => ChannelLayout::surround_7_1(),
        n => ChannelLayout::unspec(n as i32),
    }
}

fn decoder_params(p: &WParams, is_eac3: bool) -> OParams {
    let id = if is_eac3 { "eac3" } else { "ac3" };
    let mut out = OParams::audio(OCodecId::new(id));
    out.sample_rate = Some(if p.sample_rate > 0 {
        p.sample_rate
    } else {
        48_000
    });
    out.channels = Some(p.channel_layout.nb_channels.max(1) as u16);
    out.sample_format = Some(OSample::S16);
    for (k, v) in p.options.iter() {
        out.options.insert(k, v);
    }
    out
}

fn encoder_params(b: &EncoderBuilder) -> OParams {
    let mut p = OParams::audio(OCodecId::new("ac3"));
    p.sample_rate = Some(b.sample_rate);
    p.channels = Some(b.channel_layout.nb_channels.max(1) as u16);
    p.sample_format = Some(OSample::S16);
    p.channel_layout = oxideav_layout(&b.channel_layout);
    if b.bit_rate > 0 {
        p.bit_rate = Some(b.bit_rate as u64);
    }
    for (k, v) in b.options.iter() {
        p.options.insert(k, v);
    }
    p
}

/// Map an oxmpeg channel layout onto oxideav's layout enum. Only the
/// 3-channel case changes encoder behaviour (2.1 vs 3/0), but the full
/// mapping keeps the parameters truthful for every supported count.
fn oxideav_layout(l: &ChannelLayout) -> Option<oxideav_core::ChannelLayout> {
    use oxideav_core::ChannelLayout as OL;
    match l.nb_channels {
        1 => Some(OL::Mono),
        2 => Some(OL::Stereo),
        3 if has_lfe(l) => Some(OL::Stereo21),
        3 => Some(OL::Surround30),
        4 if l.channels.contains(&Channel::BackCenter) => Some(OL::Surround40),
        4 if l.channels.iter().any(|c| is_surround(*c)) => Some(OL::Quad),
        5 => Some(OL::Surround50),
        6 => Some(OL::Surround51),
        _ => None,
    }
}

fn has_lfe(l: &ChannelLayout) -> bool {
    l.channels.contains(&Channel::LowFrequency)
}

fn is_surround(c: Channel) -> bool {
    matches!(
        c,
        Channel::BackLeft
            | Channel::BackRight
            | Channel::SideLeft
            | Channel::SideRight
            | Channel::SurroundDirectLeft
            | Channel::SurroundDirectRight
    )
}

/// AC-3 bitstream channel order (the order the encoder consumes PCM in),
/// expressed as speaker identities. This mirrors FFmpeg's
/// `ac3_enc_channel_map` in `ac3enc.c`: AC-3 stores L,C,R,(Ls,Rs),LFE
/// regardless of the source layout order.
fn ac3_channel_slots(channels: usize, l: &ChannelLayout) -> Vec<Channel> {
    use Channel::*;
    match channels {
        1 => vec![FrontCenter],
        2 => vec![FrontLeft, FrontRight],
        3 if has_lfe(l) => vec![FrontLeft, FrontRight, LowFrequency],
        3 => vec![FrontLeft, FrontCenter, FrontRight],
        4 => vec![FrontLeft, FrontRight, BackLeft, BackRight],
        5 => vec![FrontLeft, FrontCenter, FrontRight, BackLeft, BackRight],
        6 => vec![
            FrontLeft,
            FrontCenter,
            FrontRight,
            BackLeft,
            BackRight,
            LowFrequency,
        ],
        _ => Vec::new(),
    }
}

/// Permutation from AC-3 slot order to source interleaved index, or the
/// identity when the layout cannot be resolved unambiguously (unspecified
/// order, mismatched channel count, missing speaker).
fn ac3_channel_map(channels: usize, l: &ChannelLayout) -> Vec<usize> {
    let identity: Vec<usize> = (0..channels).collect();
    let slots = ac3_channel_slots(channels, l);
    if l.channels.len() != channels || slots.len() != channels {
        return identity;
    }
    let mut map = Vec::with_capacity(channels);
    for slot in slots {
        let found = l.channels.iter().position(|&c| {
            c == slot
                || (is_surround(slot)
                    && is_surround(c)
                    && matches!(
                        (slot, c),
                        (Channel::BackLeft, Channel::SideLeft)
                            | (Channel::BackRight, Channel::SideRight)
                            | (Channel::SideLeft, Channel::BackLeft)
                            | (Channel::SideRight, Channel::BackRight)
                            | (Channel::SurroundDirectLeft, Channel::BackLeft)
                            | (Channel::SurroundDirectLeft, Channel::SideLeft)
                            | (Channel::SurroundDirectRight, Channel::BackRight)
                            | (Channel::SurroundDirectRight, Channel::SideRight)
                    ))
        });
        match found {
            Some(i) if !map.contains(&i) => map.push(i),
            _ => return identity,
        }
    }
    map
}

/// Reorder interleaved S16 samples into AC-3 channel order. `map[slot]` is
/// the source channel index for AC-3 slot `slot`; samples past `samples`
/// (padding) are left untouched at the end.
fn reorder_s16(data: &[u8], channels: usize, samples: usize, map: &[usize]) -> Vec<u8> {
    let frame_bytes = channels * 2;
    let n = samples.min(data.len() / frame_bytes);
    let mut out = Vec::with_capacity(data.len());
    for i in 0..n {
        let base = i * frame_bytes;
        for &src in map {
            let off = base + src * 2;
            out.extend_from_slice(&data[off..off + 2]);
        }
    }
    out.extend_from_slice(&data[n * frame_bytes..]);
    out
}

fn time_base(tb: Rational) -> oxideav_core::TimeBase {
    oxideav_core::TimeBase::new(tb.num.max(1) as i64, tb.den.max(1) as i64)
}

// ---------------------------------------------------------------------------
// Decoder
// ---------------------------------------------------------------------------

struct OxideavAc3Decoder {
    inner: Box<dyn ODecoder>,
    channels: u16,
    eac3: bool,
    /// The oxideav decoder rejects a second packet until its previous output
    /// is pulled, so buffered frames are drained here before the next send.
    frames: VecDeque<WFrame>,
    draining: bool,
}

impl OxideavAc3Decoder {
    fn new(params: WParams, is_eac3: bool) -> Result<Self> {
        let channels = params.channel_layout.nb_channels.max(1) as u16;
        let p = decoder_params(&params, is_eac3);
        let inner = if is_eac3 {
            oxideav_ac3::decoder::make_eac3_decoder(&p)
        } else {
            oxideav_ac3::decoder::make_decoder(&p)
        }
        .map_err(to_w_error)?;
        Ok(Self {
            inner,
            channels,
            eac3: is_eac3,
            frames: VecDeque::new(),
            draining: false,
        })
    }

    fn drain_frames(&mut self) -> Result<()> {
        loop {
            match self.inner.receive_frame() {
                Ok(frame) => {
                    let frame = self.convert_frame(frame)?;
                    self.frames.push_back(frame);
                }
                Err(oxideav_core::Error::NeedMore) | Err(oxideav_core::Error::Eof) => break,
                Err(e) => return Err(to_w_error(e)),
            }
        }
        Ok(())
    }

    fn convert_frame(&self, frame: OFrame) -> Result<WFrame> {
        let OFrame::Audio(a) = frame else {
            return Err(Error::InvalidData);
        };
        let (rate, channels) = self
            .inner
            .output_params()
            .map(|p| {
                (
                    p.sample_rate.unwrap_or(48_000),
                    p.channels.unwrap_or(self.channels),
                )
            })
            .unwrap_or((48_000, self.channels));
        let mut data = Vec::new();
        for plane in a.data {
            data.extend_from_slice(&plane);
        }
        let mut out = WFrame::new_audio(a.samples, WSample::S16, rate, layout(channels));
        out.pts = a.pts.unwrap_or(NOPTS);
        out.duration = a.samples as i64;
        if let FrameData::Audio(audio) = &mut out.data {
            audio.planes = vec![FramePlane {
                buffer: Buffer::from_slice(&data),
                offset: 0,
                linesize: data.len(),
            }];
        }
        Ok(out)
    }
}

impl WDecoder for OxideavAc3Decoder {
    fn send_packet(&mut self, packet: Option<&WPacket>) -> Result<()> {
        self.drain_frames()?;
        match packet {
            Some(pkt) => {
                let mut op =
                    OPacket::new(0, time_base(Rational::new(1, 1)), pkt.data.data().to_vec());
                if pkt.pts != NOPTS {
                    op.pts = Some(pkt.pts);
                }
                if pkt.dts != NOPTS {
                    op.dts = Some(pkt.dts);
                }
                if pkt.duration > 0 {
                    op.duration = Some(pkt.duration);
                }
                self.inner.send_packet(&op).map_err(to_w_error)
            }
            None => {
                if !self.draining {
                    self.draining = true;
                    self.inner.flush().map_err(to_w_error)?;
                }
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<WFrame> {
        if let Some(frame) = self.frames.pop_front() {
            return Ok(frame);
        }
        self.drain_frames()?;
        self.frames.pop_front().ok_or(if self.draining {
            Error::Eof
        } else {
            Error::Again
        })
    }

    fn flush(&mut self) {
        let _ = self.inner.flush();
        self.draining = false;
    }

    fn descriptor(&self) -> &oxmpeg_codec::descriptor::CodecDescriptor {
        static AC3: oxmpeg_codec::descriptor::CodecDescriptor =
            oxmpeg_codec::descriptor::CodecDescriptor {
                id: CodecId::Ac3,
                media_type: MediaType::Audio,
                name: "ac3_oxideav",
                long_name: "AC-3 Audio [pure-Rust oxideav-ac3]",
                properties: CodecProperties::LOSSY,
                profiles: &[],
            };
        static EAC3: oxmpeg_codec::descriptor::CodecDescriptor =
            oxmpeg_codec::descriptor::CodecDescriptor {
                id: CodecId::Eac3,
                media_type: MediaType::Audio,
                name: "eac3_oxideav",
                long_name: "E-AC-3 Audio [pure-Rust oxideav-ac3]",
                properties: CodecProperties::LOSSY,
                profiles: &[],
            };
        if self.eac3 { &EAC3 } else { &AC3 }
    }
}

macro_rules! decoder_factory {
    ($name:ident, $id:expr, $codec_name:literal, $long_name:literal, $eac3:expr) => {
        struct $name;

        impl DecoderFactory for $name {
            fn descriptor(&self) -> &oxmpeg_codec::decoder::DecoderDescriptor {
                static DESC: oxmpeg_codec::decoder::DecoderDescriptor =
                    oxmpeg_codec::decoder::DecoderDescriptor {
                        codec_id: $id,
                        name: $codec_name,
                        long_name: $long_name,
                        media_type: MediaType::Audio,
                        capabilities: CodecCapabilities::empty(),
                        properties: CodecProperties::LOSSY,
                        priority: 40,
                    };
                &DESC
            }

            fn create(&self, params: WParams) -> Result<Box<dyn WDecoder>> {
                Ok(Box::new(OxideavAc3Decoder::new(params, $eac3)?))
            }
        }

        inventory::submit!(&$name as &dyn DecoderFactory);
    };
}

decoder_factory!(
    OxideavAc3DecoderFactory,
    CodecId::Ac3,
    "ac3_oxideav",
    "AC-3 Audio [pure-Rust oxideav-ac3]",
    false
);
decoder_factory!(
    OxideavEac3DecoderFactory,
    CodecId::Eac3,
    "eac3_oxideav",
    "E-AC-3 Audio [pure-Rust oxideav-ac3]",
    true
);

// ---------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------

struct OxideavAc3Encoder {
    inner: Box<dyn OEncoder>,
    pending: VecDeque<WPacket>,
    draining: bool,
}

impl OxideavAc3Encoder {
    fn new(b: &EncoderBuilder, eac3: bool) -> Result<Self> {
        if b.sample_format != WSample::S16 {
            return Err(Error::PatchwelcomeNotImplemented);
        }
        let p = encoder_params(b);
        let inner = if eac3 {
            oxideav_ac3::eac3::encoder::make_encoder(&p)
        } else {
            oxideav_ac3::encoder::make_encoder(&p)
        }
        .map_err(to_w_error)?;
        Ok(Self {
            inner,
            pending: VecDeque::new(),
            draining: false,
        })
    }

    fn drain(&mut self) -> Result<()> {
        loop {
            match self.inner.receive_packet() {
                Ok(pkt) => {
                    let mut out = WPacket::from_slice(&pkt.data);
                    out.stream_index = pkt.stream_index as usize;
                    out.pts = pkt.pts.unwrap_or(NOPTS);
                    out.dts = pkt.dts.or(pkt.pts).unwrap_or(NOPTS);
                    out.duration = pkt.duration.unwrap_or(0);
                    if pkt.flags.keyframe {
                        out.flags.insert(WPacketFlags::KEY);
                    }
                    self.pending.push_back(out);
                }
                Err(oxideav_core::Error::NeedMore) => break,
                Err(oxideav_core::Error::Eof) => break,
                Err(e) => return Err(to_w_error(e)),
            }
        }
        Ok(())
    }
}

impl WEncoder for OxideavAc3Encoder {
    fn send_frame(&mut self, frame: Option<&WFrame>) -> Result<()> {
        match frame {
            Some(frame) => {
                let audio = frame.audio().ok_or(Error::InvalidData)?;
                if audio.format != WSample::S16 {
                    return Err(Error::PatchwelcomeNotImplemented);
                }
                let mut data = Vec::new();
                for plane in &audio.planes {
                    data.extend_from_slice(&plane.buffer.data()[plane.offset..]);
                }
                // The AC-3 encoder consumes channels in bitstream order
                // (L,C,R,Ls,Rs,LFE), while oxmpeg frames are in FFmpeg's
                // native layout order. Remap so 5.0/5.1 content is not
                // silently assigned to the wrong speakers.
                let channels = audio.channel_layout.nb_channels.max(1) as usize;
                let map = ac3_channel_map(channels, &audio.channel_layout);
                if map.iter().enumerate().any(|(i, &src)| i != src) {
                    data = reorder_s16(&data, channels, audio.nb_samples as usize, &map);
                }
                let of = OFrame::Audio(OAudioFrame {
                    samples: audio.nb_samples,
                    pts: if frame.pts == NOPTS {
                        None
                    } else {
                        Some(frame.pts)
                    },
                    data: vec![data],
                });
                self.inner.send_frame(&of).map_err(to_w_error)?;
                self.drain()
            }
            None => {
                if !self.draining {
                    self.draining = true;
                    self.inner.flush().map_err(to_w_error)?;
                }
                self.drain()
            }
        }
    }

    fn receive_packet(&mut self) -> Result<WPacket> {
        if let Some(pkt) = self.pending.pop_front() {
            return Ok(pkt);
        }
        if self.draining {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }

    fn flush(&mut self) {
        self.pending.clear();
        self.draining = false;
    }
}

macro_rules! encoder_factory {
    ($name:ident, $id:expr, $codec_name:literal, $long_name:literal, $eac3:expr) => {
        struct $name;

        impl EncoderFactory for $name {
            fn descriptor(&self) -> &oxmpeg_codec::encoder::EncoderDescriptor {
                static DESC: oxmpeg_codec::encoder::EncoderDescriptor =
                    oxmpeg_codec::encoder::EncoderDescriptor {
                        codec_id: $id,
                        name: $codec_name,
                        long_name: $long_name,
                        media_type: MediaType::Audio,
                        capabilities: CodecCapabilities::empty(),
                        properties: CodecProperties::LOSSY,
                        supported_sample_formats: &[WSample::S16],
                        supported_pixel_formats: &[],
                        priority: 50,
                    };
                &DESC
            }

            fn create(&self, builder: EncoderBuilder) -> Result<Box<dyn WEncoder>> {
                Ok(Box::new(OxideavAc3Encoder::new(&builder, $eac3)?))
            }
        }

        inventory::submit!(&$name as &dyn EncoderFactory);
    };
}

encoder_factory!(
    OxideavAc3EncoderFactory,
    CodecId::Ac3,
    "ac3_oxideav",
    "AC-3 Audio [pure-Rust oxideav-ac3 encoder]",
    false
);
encoder_factory!(
    OxideavEac3EncoderFactory,
    CodecId::Eac3,
    "eac3_oxideav",
    "E-AC-3 Audio [pure-Rust oxideav-ac3 encoder]",
    true
);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_core::channel_layout::ChannelOrder;

    fn layout(channels: Vec<Channel>) -> ChannelLayout {
        ChannelLayout {
            order: ChannelOrder::Native,
            nb_channels: channels.len() as i32,
            channels,
        }
    }

    #[test]
    fn ac3_order_matches_ffmpeg_channel_map() {
        use Channel::*;
        // ac3enc.c ac3_enc_channel_map: SMPTE order -> AC-3 order.
        assert_eq!(
            ac3_channel_map(6, &ChannelLayout::surround_5_1()),
            vec![0, 2, 1, 4, 5, 3]
        );
        assert_eq!(
            ac3_channel_map(
                6,
                &layout(vec![
                    FrontLeft,
                    FrontRight,
                    FrontCenter,
                    LowFrequency,
                    SideLeft,
                    SideRight
                ])
            ),
            vec![0, 2, 1, 4, 5, 3]
        );
        assert_eq!(
            ac3_channel_map(
                5,
                &layout(vec![
                    FrontLeft,
                    FrontRight,
                    FrontCenter,
                    BackLeft,
                    BackRight
                ])
            ),
            vec![0, 2, 1, 3, 4]
        );
        assert_eq!(ac3_channel_map(2, &ChannelLayout::stereo()), vec![0, 1]);
        assert_eq!(
            ac3_channel_map(6, &ChannelLayout::unspec(6)),
            vec![0, 1, 2, 3, 4, 5]
        );
    }

    #[test]
    fn reorder_places_channels_in_ac3_slots() {
        // Two frames of 6 channels; sample value = channel index.
        let mut data = Vec::new();
        for _ in 0..2 {
            for ch in 0..6i16 {
                data.extend_from_slice(&ch.to_le_bytes());
            }
        }
        let out = reorder_s16(&data, 6, 2, &[0, 2, 1, 4, 5, 3]);
        let got: Vec<i16> = out
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(got, vec![0, 2, 1, 4, 5, 3, 0, 2, 1, 4, 5, 3]);
    }

    #[test]
    fn three_channel_layout_is_forwarded() {
        use Channel::*;
        assert_eq!(
            oxideav_layout(&layout(vec![FrontLeft, FrontRight, LowFrequency])),
            Some(oxideav_core::ChannelLayout::Stereo21)
        );
        assert_eq!(
            oxideav_layout(&layout(vec![FrontLeft, FrontRight, FrontCenter])),
            Some(oxideav_core::ChannelLayout::Surround30)
        );
    }
}
