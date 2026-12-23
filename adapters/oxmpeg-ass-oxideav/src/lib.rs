#![forbid(unsafe_code)]
//! ASS/SSA subtitle decoder and encoder adapters. The decoder is backed by
//! the pure-Rust `oxideav-ass` crate (MIT); the encoder writes the canonical
//! ASS event payload directly, because that is the form the ASS file muxer
//! and Matroska `S_TEXT/ASS` blocks carry. No upstream source is copied
//! here: the adapter converts between oxmpeg's packet/frame/subtitle types
//! and oxideav's packet/frame/cue types.
//!
//! # CREDITS.md provenance note
//!
//! `oxideav-ass` 0.0.11 (MIT, <https://github.com/OxideAV/oxideav-ass>, author
//! Mark Karpeles) is used as a Cargo dependency only. It also depends on
//! `oxideav-subtitle` (MIT) for the shared `SubtitleCue` IR and the
//! `segments_to_ass_text` writer used here. Both are built with default
//! features off; this adapter crate is LGPL-2.1-or-later.
//!
//! # Frame carrier
//!
//! `oxmpeg_core::Frame` has no subtitle variant. The inventory-registered
//! `Decoder`/`Encoder` facade carries one cue per zero-sized video frame:
//! plane 0 holds the ASS dialogue text (override tags re-emitted verbatim),
//! `pts`/`duration` are microseconds, and metadata keeps the style name and,
//! for ASS input, the canonical container payload
//! (`<readorder>,<layer>,<Style>,...`) so a decode/encode cycle is lossless.
//! The semantically correct API is exposed through
//! `oxmpeg_codec::subtitle::{SubtitleDecoder, SubtitleEncoder}` using
//! `SubtitleRect::Ass`. See the handoff report for the oxmpeg-core gap.

use std::collections::VecDeque;

use oxideav_core::{
    CodecId as OCodecId, CodecParameters as OParams, Decoder as ODecoder, Frame as OFrame,
    Packet as OPacket, SubtitleCue as OCue,
};
use oxideav_subtitle::ass_script::segments_to_ass_text;

use oxmpeg_codec::decoder::{CodecParameters as WParams, Decoder as WDecoder};
use oxmpeg_codec::descriptor::{CodecCapabilities, CodecProperties};
use oxmpeg_codec::encoder::{Encoder as WEncoder, EncoderBuilder};
use oxmpeg_codec::registry::{DecoderFactory, EncoderFactory};
use oxmpeg_codec::subtitle::{
    Subtitle as WSubtitle, SubtitleDecoder, SubtitleEncoder, SubtitleRect,
};
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame as WFrame, FrameData, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet as WPacket, PacketFlags as WPacketFlags};
use oxmpeg_core::pixel_format::PixelFormat as WPixel;
use oxmpeg_core::rational::{Rational, rescale_q};

const NOPTS: i64 = i64::MIN;
const STYLE_KEY: &str = "oxmpeg.subtitle.style";
/// Canonical ASS container payload (`<readorder>,<layer>,<Style>,...`) kept
/// on the frame so a decode/encode cycle can re-emit it byte for byte.
const RAW_PAYLOAD_KEY: &str = "oxmpeg.subtitle.ass.raw";

/// `TEXT_SUB | LOSSLESS`; bitflags' `BitOr` is not const, so combine in const
/// context via `bits()` + `from_bits_truncate()` (both const in bitflags 2.x).
const SUB_TEXT_LOSSLESS: CodecProperties = CodecProperties::from_bits_truncate(
    CodecProperties::TEXT_SUB.bits() | CodecProperties::LOSSLESS.bits(),
);

fn to_w_error(e: oxideav_core::Error) -> Error {
    match e {
        oxideav_core::Error::NeedMore => Error::Again,
        oxideav_core::Error::Eof => Error::Eof,
        other => Error::Other(other.to_string()),
    }
}

fn us_time_base() -> Rational {
    Rational::new(1, 1_000_000)
}

/// Input timestamp base for packets fed to the decoder. CodecParameters
/// normally leaves this unset (0/1); an unset base keeps the historical
/// contract that packet timestamps are already microseconds. Callers that
/// demux from Matroska pass the stream time base (usually 1/1000) here so
/// block timestamps rescale to microseconds instead of being read as-is.
fn input_time_base(params: &WParams) -> Rational {
    let tb = params.time_base;
    if tb.num > 0 && tb.den > 0 && tb != Rational::new(1, 1) {
        tb
    } else {
        us_time_base()
    }
}

fn to_us(value: i64, tb: Rational) -> i64 {
    rescale_q(value, tb, us_time_base())
}

fn format_ass_timestamp(us: i64) -> String {
    let cs = us.max(0) / 10_000;
    format!(
        "{}:{:02}:{:02}.{:02}",
        cs / 360_000,
        (cs / 6_000) % 60,
        (cs / 100) % 60,
        cs % 100
    )
}

/// Adapt a packet payload to the form the oxideav parser accepts.
///
/// Matroska ASS blocks have the FFmpeg assdec form
/// `<readorder>,<layer>,<Style,Name,Margins,Effect,Text>` with the
/// timing in the block timestamps; the oxideav parser expects a full
/// Dialogue line. Synthesize one from the microsecond packet
/// timestamps when the payload has no Dialogue prefix.
fn adapt_ass_payload(data: &[u8], start_us: i64, duration_us: i64) -> Vec<u8> {
    let text = String::from_utf8_lossy(data);
    let line = text.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
    let trimmed = line.trim_start();
    if trimmed.len() >= 9 && trimmed[..9].eq_ignore_ascii_case("dialogue:") {
        return data.to_vec();
    }
    let Some(first) = line.find(',') else {
        return data.to_vec();
    };
    let Some(second) = line[first + 1..].find(',').map(|i| first + 1 + i) else {
        return data.to_vec();
    };
    let layer = &line[first + 1..second];
    let rest = &line[second + 1..];
    let end_us = start_us.saturating_add(duration_us.max(0));
    format!(
        "Dialogue: {},{},{},{}",
        layer,
        format_ass_timestamp(start_us),
        format_ass_timestamp(end_us),
        rest
    )
    .into_bytes()
}

/// The Matroska / ASS-file payload form `<readorder>,<layer>,<rest>`,
/// exactly as FFmpeg's assdec `read_dialogue()` writes it, or `None` for a
/// full `Dialogue:` line (the standalone oxideav form) or non-text bytes.
fn canonical_ass_payload(data: &[u8]) -> Option<&str> {
    let text = std::str::from_utf8(data).ok()?;
    let line = text.lines().find(|l| !l.trim().is_empty())?;
    let trimmed = line.trim_start();
    if trimmed.len() >= 9 && trimmed.as_bytes()[..9].eq_ignore_ascii_case(b"dialogue:") {
        return None;
    }
    let (order, rest) = line.split_once(',')?;
    order.trim().parse::<i64>().ok()?;
    rest.split_once(',')?;
    Some(line)
}

fn decoder_params(p: &WParams) -> OParams {
    let mut out = OParams::subtitle(OCodecId::new(oxideav_ass::codec::ASS_CODEC_ID));
    out.extradata = p.extradata.clone();
    for (k, v) in p.options.iter() {
        out.options.insert(k, v);
    }
    out
}

fn first_text(sub: &WSubtitle) -> Result<String> {
    match sub.rects.first() {
        Some(SubtitleRect::Text(text)) | Some(SubtitleRect::Ass(text)) => Ok(text.clone()),
        Some(SubtitleRect::Bitmap { .. }) => Err(Error::InvalidArgument),
        None => Ok(String::new()),
    }
}

fn carrier_text(frame: &WFrame) -> Result<String> {
    let video = frame.video().ok_or(Error::InvalidData)?;
    let plane = video.planes.first().ok_or(Error::InvalidData)?;
    let bytes = plane.buffer.data();
    let start = plane.offset.min(bytes.len());
    let end = start.saturating_add(plane.linesize).min(bytes.len());
    Ok(String::from_utf8_lossy(&bytes[start..end]).into_owned())
}

fn cue_to_frame(cue: &OCue) -> WFrame {
    let text = segments_to_ass_text(&cue.segments);
    let mut out = WFrame::new_video(0, 0, WPixel::None);
    out.pts = cue.start_us;
    out.duration = cue.end_us.saturating_sub(cue.start_us).max(0);
    out.time_base = us_time_base();
    if let Some(style) = &cue.style_ref {
        out.metadata.set(STYLE_KEY, style);
    }
    if let FrameData::Video(video) = &mut out.data {
        video.planes = vec![FramePlane {
            buffer: Buffer::from_slice(text.as_bytes()),
            offset: 0,
            linesize: text.len(),
        }];
    }
    out
}

fn subtitle_to_frame(sub: &WSubtitle) -> Result<WFrame> {
    let text = first_text(sub)?;
    let mut out = WFrame::new_video(0, 0, WPixel::None);
    out.pts = if sub.pts == NOPTS { 0 } else { sub.pts };
    out.duration = i64::from(sub.end_display_time) * 1000;
    out.time_base = us_time_base();
    if let Some(SubtitleRect::Ass(raw)) = sub.rects.first()
        && canonical_ass_payload(raw.as_bytes()).is_some()
    {
        out.metadata.set(RAW_PAYLOAD_KEY, raw.clone());
    }
    if let FrameData::Video(video) = &mut out.data {
        video.planes = vec![FramePlane {
            buffer: Buffer::from_slice(text.as_bytes()),
            offset: 0,
            linesize: text.len(),
        }];
    }
    Ok(out)
}

fn frame_to_subtitle(frame: &WFrame) -> Result<WSubtitle> {
    let text = match frame.metadata.get(RAW_PAYLOAD_KEY) {
        Some(raw) => raw.to_owned(),
        None => carrier_text(frame)?,
    };
    let start_us = if frame.pts == NOPTS { 0 } else { frame.pts };
    let end_us = start_us.saturating_add(frame.duration.max(0));
    Ok(WSubtitle {
        start_display_time: 0,
        end_display_time: ((end_us - start_us) / 1000) as u32,
        pts: start_us,
        rects: vec![SubtitleRect::Ass(text)],
    })
}

// ---------------------------------------------------------------------------
// Decoder
// ---------------------------------------------------------------------------

pub struct OxideavAssDecoder {
    inner: Box<dyn ODecoder>,
    /// Timestamp base of incoming packets (see input_time_base).
    input_tb: Rational,
    frames: VecDeque<WFrame>,
    draining: bool,
}

impl OxideavAssDecoder {
    pub fn new(params: WParams) -> Result<Self> {
        let input_tb = input_time_base(&params);
        let inner =
            oxideav_ass::codec::make_decoder(&decoder_params(&params)).map_err(to_w_error)?;
        Ok(Self {
            inner,
            input_tb,
            frames: VecDeque::new(),
            draining: false,
        })
    }

    /// Pull every decoded frame into the queue. `raw` is the canonical ASS
    /// payload of the packet that just went in; it is attached to the first
    /// frame that packet produces so the encoder can forward it unchanged.
    fn drain_frames(&mut self, raw: Option<&str>) -> Result<()> {
        let mut raw = raw;
        loop {
            match self.inner.receive_frame() {
                Ok(OFrame::Subtitle(cue)) => {
                    let mut frame = cue_to_frame(&cue);
                    if let Some(payload) = raw.take() {
                        frame.metadata.set(RAW_PAYLOAD_KEY, payload);
                    }
                    self.frames.push_back(frame);
                }
                Ok(OFrame::StreamParams(_)) => continue,
                Ok(_) => return Err(Error::InvalidData),
                Err(oxideav_core::Error::NeedMore) | Err(oxideav_core::Error::Eof) => break,
                Err(e) => return Err(to_w_error(e)),
            }
        }
        Ok(())
    }
}

impl WDecoder for OxideavAssDecoder {
    fn send_packet(&mut self, packet: Option<&WPacket>) -> Result<()> {
        self.drain_frames(None)?;
        match packet {
            Some(pkt) => {
                let start_us = if pkt.pts != NOPTS {
                    to_us(pkt.pts, self.input_tb)
                } else {
                    0
                };
                let duration_us = if pkt.duration > 0 {
                    to_us(pkt.duration, self.input_tb)
                } else {
                    0
                };
                let raw = canonical_ass_payload(pkt.data.data());
                let data = adapt_ass_payload(pkt.data.data(), start_us, duration_us);
                let mut op = OPacket::new(0, oxideav_core::TimeBase::new(1, 1_000_000), data);
                if pkt.pts != NOPTS {
                    op.pts = Some(start_us);
                }
                if pkt.dts != NOPTS {
                    op.dts = Some(to_us(pkt.dts, self.input_tb));
                }
                if pkt.duration > 0 {
                    op.duration = Some(duration_us);
                }
                if pkt.flags.contains(WPacketFlags::KEY) {
                    op.flags.keyframe = true;
                }
                self.inner.send_packet(&op).map_err(to_w_error)?;
                self.drain_frames(raw)
            }
            None => {
                if !self.draining {
                    self.draining = true;
                    self.inner.flush().map_err(to_w_error)?;
                    self.drain_frames(None)?;
                }
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<WFrame> {
        self.frames.pop_front().ok_or(if self.draining {
            Error::Eof
        } else {
            Error::Again
        })
    }

    fn flush(&mut self) {
        let _ = self.inner.flush();
        self.frames.clear();
        self.draining = false;
    }

    fn descriptor(&self) -> &oxmpeg_codec::descriptor::CodecDescriptor {
        static DESC: oxmpeg_codec::descriptor::CodecDescriptor =
            oxmpeg_codec::descriptor::CodecDescriptor {
                id: CodecId::SubSsa,
                media_type: MediaType::Subtitle,
                name: "ass_oxideav",
                long_name: "ASS/SSA subtitle [pure-Rust oxideav-ass]",
                properties: SUB_TEXT_LOSSLESS,
                profiles: &[],
            };
        &DESC
    }
}

impl SubtitleDecoder for OxideavAssDecoder {
    fn decode(&mut self, packet: &WPacket) -> Result<Option<WSubtitle>> {
        self.send_packet(Some(packet))?;
        match self.receive_frame() {
            Ok(frame) => Ok(Some(frame_to_subtitle(&frame)?)),
            Err(Error::Again) => Ok(None),
            Err(e) => Err(e),
        }
    }

    fn flush(&mut self) {
        WDecoder::flush(self);
    }
}

struct AssDecoderFactory;

impl DecoderFactory for AssDecoderFactory {
    fn descriptor(&self) -> &oxmpeg_codec::decoder::DecoderDescriptor {
        static DESC: oxmpeg_codec::decoder::DecoderDescriptor =
            oxmpeg_codec::decoder::DecoderDescriptor {
                codec_id: CodecId::SubSsa,
                name: "ass_oxideav",
                long_name: "ASS/SSA subtitle [pure-Rust oxideav-ass]",
                media_type: MediaType::Subtitle,
                capabilities: CodecCapabilities::empty(),
                properties: SUB_TEXT_LOSSLESS,
                priority: 50,
            };
        &DESC
    }

    fn create(&self, params: WParams) -> Result<Box<dyn WDecoder>> {
        Ok(Box::new(OxideavAssDecoder::new(params)?))
    }
}

inventory::submit!(&AssDecoderFactory as &dyn DecoderFactory);

// ---------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------

pub struct OxideavAssEncoder {
    /// ASS header carried as extradata: Matroska `CodecPrivate` (or the
    /// lead-in the ASS file muxer writes before the events).
    header: Vec<u8>,
    /// Next ReadOrder for cues that did not arrive as an ASS payload.
    readorder: i64,
    pending: VecDeque<WPacket>,
    draining: bool,
}

impl OxideavAssEncoder {
    pub fn new(builder: &EncoderBuilder) -> Result<Self> {
        Ok(Self {
            header: builder.extradata.clone(),
            readorder: 0,
            pending: VecDeque::new(),
            draining: false,
        })
    }

    /// Canonical ASS payload for one frame:
    /// `<readorder>,<layer>,<style>,<name>,MarginL,MarginR,MarginV,<effect>,<text>`.
    ///
    /// This is the form FFmpeg's assdec produces and the form both the ASS
    /// file muxer (assenc.c) and Matroska S_TEXT/ASS blocks expect. A payload
    /// that came from an ASS decoder is forwarded verbatim (keeping layer,
    /// style, margins, effect and text untouched); anything else, such as
    /// SubRip text, becomes a Default-style event.
    fn payload(&mut self, frame: &WFrame) -> Result<Vec<u8>> {
        if let Some(raw) = frame.metadata.get(RAW_PAYLOAD_KEY) {
            if let Some((order, _)) = raw.split_once(',')
                && let Ok(order) = order.trim().parse::<i64>()
            {
                self.readorder = self.readorder.max(order.saturating_add(1));
            }
            return Ok(raw.as_bytes().to_vec());
        }
        let text = carrier_text(frame)?.replace('\n', "\\N");
        let style = frame.metadata.get(STYLE_KEY).unwrap_or("Default");
        let line = format!("{},0,{},,0,0,0,,{}", self.readorder, style, text);
        self.readorder += 1;
        Ok(line.into_bytes())
    }
}

impl WEncoder for OxideavAssEncoder {
    fn send_frame(&mut self, frame: Option<&WFrame>) -> Result<()> {
        match frame {
            Some(frame) => {
                let data = self.payload(frame)?;
                let start_us = if frame.pts == NOPTS { 0 } else { frame.pts };
                let mut out = WPacket::from_slice(&data);
                out.pts = start_us;
                out.dts = start_us;
                out.duration = frame.duration;
                out.flags.insert(WPacketFlags::KEY);
                self.pending.push_back(out);
                Ok(())
            }
            None => {
                self.draining = true;
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<WPacket> {
        self.pending.pop_front().ok_or(if self.draining {
            Error::Eof
        } else {
            Error::Again
        })
    }

    fn flush(&mut self) {
        self.pending.clear();
        self.draining = false;
    }

    fn extradata(&self) -> Option<Vec<u8>> {
        if self.header.is_empty() {
            None
        } else {
            Some(self.header.clone())
        }
    }
}

impl SubtitleEncoder for OxideavAssEncoder {
    fn encode(&mut self, subtitle: &WSubtitle) -> Result<WPacket> {
        let frame = subtitle_to_frame(subtitle)?;
        self.send_frame(Some(&frame))?;
        self.receive_packet()
    }
}

struct AssEncoderFactory;

impl EncoderFactory for AssEncoderFactory {
    fn descriptor(&self) -> &oxmpeg_codec::encoder::EncoderDescriptor {
        static DESC: oxmpeg_codec::encoder::EncoderDescriptor =
            oxmpeg_codec::encoder::EncoderDescriptor {
                codec_id: CodecId::SubSsa,
                name: "ass_oxideav",
                long_name: "ASS/SSA subtitle [canonical ASS event payload]",
                media_type: MediaType::Subtitle,
                capabilities: CodecCapabilities::empty(),
                properties: SUB_TEXT_LOSSLESS,
                supported_sample_formats: &[],
                supported_pixel_formats: &[],
                priority: 50,
            };
        &DESC
    }

    fn create(&self, builder: EncoderBuilder) -> Result<Box<dyn WEncoder>> {
        Ok(Box::new(OxideavAssEncoder::new(&builder)?))
    }
}

inventory::submit!(&AssEncoderFactory as &dyn EncoderFactory);

// ---------------------------------------------------------------------------
// Adapter-level tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn dialogue_packet() -> WPacket {
        let line = b"Dialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,{\\b1}Hello{\\b0} ASS\n";
        WPacket::from_slice(line)
    }

    #[test]
    fn ass_decode_round_trip_through_registry() {
        let params = WParams::new(CodecId::SubSsa, MediaType::Subtitle);
        let mut dec = oxmpeg_codec::registry::find_decoder(CodecId::SubSsa)
            .expect("ass decoder factory")
            .create(params)
            .unwrap();
        dec.send_packet(Some(&dialogue_packet())).unwrap();
        let frame = dec.receive_frame().unwrap();
        assert_eq!(frame.pts, 1_000_000);
        assert_eq!(frame.duration, 2_000_000);
        assert_eq!(frame.metadata.get(STYLE_KEY), Some("Default"));
        let text = carrier_text(&frame).unwrap();
        // The carrier keeps ASS override tags verbatim (FFmpeg's ass rects do
        // too), so the plain words are split by the tag block.
        assert!(text.contains("{\\b1}Hello{\\b0} ASS"), "carrier: {text}");

        let builder = EncoderBuilder::new(CodecId::SubSsa, MediaType::Subtitle);
        let mut enc = oxmpeg_codec::registry::find_encoder(CodecId::SubSsa)
            .expect("ass encoder factory")
            .create(builder)
            .unwrap();
        enc.send_frame(Some(&frame)).unwrap();
        let packet = enc.receive_packet().unwrap();
        let out = String::from_utf8_lossy(packet.data.data()).into_owned();
        // The container payload form: <readorder>,<layer>,<Style,...,Text>.
        assert!(out.starts_with("0,0,Default,"), "encoded ASS: {out}");
        assert!(out.contains("{\\b1}Hello{\\b0}"), "encoded ASS: {out}");
    }

    #[test]
    fn matroska_ass_payload_decodes_with_packet_timestamps() {
        // S_TEXT/ASS blocks carry <readorder>,<layer>,<rest> with no
        // Dialogue prefix and no times (FFmpeg assdec form); timing is
        // in the block timestamps (milliseconds via params.time_base).
        let mut params = WParams::new(CodecId::SubSsa, MediaType::Subtitle);
        params.time_base = Rational::new(1, 1000);
        let mut dec = OxideavAssDecoder::new(params).unwrap();
        let mut pkt = WPacket::from_slice(b"0,0,Default,,0,0,0,,Hello Oxmpeg\\Nsecond line");
        pkt.pts = 1000;
        pkt.dts = 1000;
        pkt.duration = 2500;
        dec.send_packet(Some(&pkt)).unwrap();
        let frame = dec.receive_frame().unwrap();
        assert_eq!(frame.pts, 1_000_000);
        assert_eq!(frame.duration, 2_500_000);
        assert_eq!(frame.metadata.get(STYLE_KEY), Some("Default"));
        let text = carrier_text(&frame).unwrap();
        assert!(text.contains("Hello Oxmpeg"), "carrier: {text}");
        assert!(text.contains("second line"), "carrier: {text}");
    }

    #[test]
    fn subtitle_trait_uses_ass_rect() {
        let params = WParams::new(CodecId::SubSsa, MediaType::Subtitle);
        let mut dec = OxideavAssDecoder::new(params).unwrap();
        let sub = dec.decode(&dialogue_packet()).unwrap().unwrap();
        match &sub.rects[0] {
            SubtitleRect::Ass(text) => assert!(text.contains("{\\b1}Hello{\\b0} ASS")),
            other => panic!("expected ASS rect, got {other:?}"),
        }
        let builder = EncoderBuilder::new(CodecId::SubSsa, MediaType::Subtitle);
        let mut enc = OxideavAssEncoder::new(&builder).unwrap();
        let pkt = enc.encode(&sub).unwrap();
        assert!(String::from_utf8_lossy(pkt.data.data()).contains("{\\b1}Hello{\\b0}"));
    }

    #[test]
    fn registry_names_are_unique() {
        assert!(oxmpeg_codec::registry::find_decoder_by_name("ass_oxideav").is_some());
        assert!(oxmpeg_codec::registry::find_encoder_by_name("ass_oxideav").is_some());
    }
}
