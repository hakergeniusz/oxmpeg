//! The `dvdsub` decoder: SPU reassembly, bounding-box crop, forced/menu
//! filtering, and conversion to an RGBA carrier frame or a structured
//! [`Subtitle`].

use std::collections::VecDeque;

use oxmpeg_codec::decoder::{CodecParameters, Decoder, DecoderDescriptor};
use oxmpeg_codec::descriptor::{CodecCapabilities, CodecDescriptor, CodecProperties};
use oxmpeg_codec::registry::DecoderFactory;
use oxmpeg_codec::subtitle::{Subtitle, SubtitleDecoder, SubtitleRect};
use oxmpeg_core::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame, FrameData, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::{Rational, rescale_q};
use tracing::debug;

use crate::spu::{
    SpuContext, SpuResult, SpuSubtitle, decode_spu, find_smallest_bounding_rectangle, parse_palette,
};

/// FFmpeg `DVDSubContext.buf` size: the SPU reassembly buffer.
const MAX_SPU_PACKET_SIZE: usize = 0x10000;

/// Metadata key: rectangle x position on the video canvas.
pub const METADATA_X: &str = "oxmpeg.subtitle.x";
/// Metadata key: rectangle y position on the video canvas.
pub const METADATA_Y: &str = "oxmpeg.subtitle.y";
/// Metadata key: start display time in milliseconds.
pub const METADATA_START_DISPLAY_TIME: &str = "oxmpeg.subtitle.start_display_time";
/// Metadata key: end display time in milliseconds.
pub const METADATA_END_DISPLAY_TIME: &str = "oxmpeg.subtitle.end_display_time";
/// Metadata key: "1" when the subpicture is a menu (FFmpeg forced flag).
pub const METADATA_FORCED: &str = "oxmpeg.subtitle.forced";

/// DVD subtitle decoder.
pub struct DvdSubDecoder {
    ctx: SpuContext,
    /// Partial SPU packet cached across `send_packet` calls.
    pending: Vec<u8>,
    forced_subs_only: bool,
    time_base: Rational,
    frames: VecDeque<Frame>,
    draining: bool,
}

impl DvdSubDecoder {
    /// Create a decoder from stream parameters.
    ///
    /// Extradata may hold `palette: ...` and `size: WxH` lines (as produced
    /// by a VobSub `.idx` header). The `palette`, `ifo_palette` and
    /// `forced_subs_only` codec options match FFmpeg's AVOptions.
    pub fn new(params: &CodecParameters) -> Result<Self> {
        let mut ctx = SpuContext::default();
        parse_extradata(&mut ctx, &params.extradata);

        if let Some(ifo) = params.options.get("ifo_palette") {
            // FFmpeg ignores IFO errors and keeps the previous palette.
            if let Some(palette) = crate::ifo::parse_ifo_palette(std::path::Path::new(ifo)) {
                ctx.palette = palette;
                ctx.has_palette = true;
            } else {
                debug!(ifo, "dvdsub: failed to read palette from IFO file");
            }
        }
        if let Some(palette) = params.options.get("palette") {
            ctx.has_palette = true;
            ctx.palette = parse_palette(palette);
        }
        let forced_subs_only = params.options.get_bool("forced_subs_only").unwrap_or(false);

        debug!(
            has_palette = ctx.has_palette,
            forced_subs_only, "dvdsub opened"
        );
        Ok(Self {
            ctx,
            pending: Vec::new(),
            forced_subs_only,
            time_base: params.time_base,
            frames: VecDeque::new(),
            draining: false,
        })
    }

    /// Feed one packet through FFmpeg's cached-buffer state machine and
    /// return the raw SPU result.
    fn process(&mut self, data: &[u8]) -> SpuResult {
        if !self.pending.is_empty() {
            if data.len() >= MAX_SPU_PACKET_SIZE - self.pending.len() {
                debug!("dvdsub: too large SPU packet, aborting reassembly");
                self.pending.clear();
                return SpuResult::Invalid;
            }
            self.pending.extend_from_slice(data);
            let outcome = decode_spu(&mut self.ctx, &self.pending);
            if outcome != SpuResult::Again {
                self.pending.clear();
            }
            outcome
        } else {
            let outcome = decode_spu(&mut self.ctx, data);
            if outcome == SpuResult::Again {
                if data.len() >= MAX_SPU_PACKET_SIZE {
                    debug!("dvdsub: too large SPU packet, aborting reassembly");
                    return SpuResult::Invalid;
                }
                self.pending.extend_from_slice(data);
            }
            outcome
        }
    }

    /// Apply the post-decode filters FFmpeg runs in `dvdsub_decode`
    /// (crop for non-menu subtitles, then the forced-only filter).
    fn finish(&self, outcome: SpuResult) -> Option<SpuSubtitle> {
        let SpuResult::Subtitle {
            mut subtitle,
            is_menu,
        } = outcome
        else {
            return None;
        };
        if !is_menu {
            let rect = subtitle.rects.first_mut()?;
            if !find_smallest_bounding_rectangle(&self.ctx, rect) {
                debug!("dvdsub: empty rectangle after cropping");
                return None;
            }
        }
        if self.forced_subs_only && !subtitle.rects.first().is_some_and(|r| r.forced) {
            debug!("dvdsub: dropping non-forced subtitle");
            return None;
        }
        Some(subtitle)
    }

    /// Decode one packet and queue the RGBA carrier frame, if any.
    fn decode_to_frame(&mut self, packet: &Packet) {
        let outcome = self.process(packet.data.data());
        let Some(subtitle) = self.finish(outcome) else {
            return;
        };
        if let Some(frame) = subtitle_to_frame(&subtitle, packet.pts, self.time_base) {
            self.frames.push_back(frame);
        }
    }
}

impl Decoder for DvdSubDecoder {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<()> {
        match packet {
            Some(packet) => {
                self.draining = false;
                self.decode_to_frame(packet);
                Ok(())
            }
            None => {
                self.draining = true;
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        self.frames.pop_front().ok_or(if self.draining {
            Error::Eof
        } else {
            Error::Again
        })
    }

    fn flush(&mut self) {
        self.pending.clear();
        self.frames.clear();
        self.draining = false;
    }

    fn descriptor(&self) -> &CodecDescriptor {
        &DVDSUB_DESCRIPTOR
    }
}

impl SubtitleDecoder for DvdSubDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Option<Subtitle>> {
        let outcome = self.process(packet.data.data());
        Ok(self
            .finish(outcome)
            .map(|subtitle| spu_to_subtitle(&subtitle, packet.pts)))
    }

    fn flush(&mut self) {
        self.pending.clear();
        self.frames.clear();
        self.draining = false;
    }
}

/// Parse `palette:` and `size:` lines out of decoder extradata.
fn parse_extradata(ctx: &mut SpuContext, extradata: &[u8]) {
    let Ok(text) = std::str::from_utf8(extradata) else {
        return;
    };
    for line in text.split(['\n', '\r']) {
        if let Some(rest) = line.strip_prefix("palette:") {
            ctx.has_palette = true;
            ctx.palette = parse_palette(rest);
        } else if line.starts_with("size:") {
            // FFmpeg sets the codec context dimensions here; the output
            // rectangle is sized from the SPU itself, so nothing else to do.
        }
    }
}

/// Convert the SPU rectangle into the palette-indexed [`Subtitle`] shape.
fn spu_to_subtitle(subtitle: &SpuSubtitle, pts: i64) -> Subtitle {
    Subtitle {
        start_display_time: subtitle.start_display_time,
        end_display_time: subtitle.end_display_time,
        pts,
        rects: subtitle
            .rects
            .iter()
            .map(|rect| SubtitleRect::Bitmap {
                x: rect.x,
                y: rect.y,
                width: rect.w,
                height: rect.h,
                data: rect.bitmap.clone(),
                palette: rect.palette.clone(),
            })
            .collect(),
    }
}

/// Expand the palette-indexed rectangle into an RGBA video frame carrying
/// its position and display times in metadata.
fn subtitle_to_frame(subtitle: &SpuSubtitle, pts: i64, time_base: Rational) -> Option<Frame> {
    let rect = subtitle.rects.first()?;
    if rect.w == 0 || rect.h == 0 {
        return None;
    }
    let w = rect.w as usize;
    let h = rect.h as usize;
    let mut rgba = vec![0u8; w * h * 4];
    for (i, px) in rgba.chunks_exact_mut(4).enumerate() {
        let argb = rect
            .palette
            .get(rect.bitmap[i] as usize)
            .copied()
            .unwrap_or(0);
        px[0] = ((argb >> 16) & 0xff) as u8;
        px[1] = ((argb >> 8) & 0xff) as u8;
        px[2] = (argb & 0xff) as u8;
        px[3] = (argb >> 24) as u8;
    }

    let mut frame = Frame::new_video(rect.w, rect.h, PixelFormat::Rgba);
    frame.pts = pts;
    frame.time_base = time_base;
    if time_base.num > 0 && time_base.den > 0 {
        let duration_ms = i64::from(
            subtitle
                .end_display_time
                .saturating_sub(subtitle.start_display_time),
        );
        frame.duration = rescale_q(duration_ms, Rational::new(1, 1000), time_base);
    }
    frame.metadata.set(METADATA_X, rect.x.to_string());
    frame.metadata.set(METADATA_Y, rect.y.to_string());
    frame.metadata.set(
        METADATA_START_DISPLAY_TIME,
        subtitle.start_display_time.to_string(),
    );
    frame.metadata.set(
        METADATA_END_DISPLAY_TIME,
        subtitle.end_display_time.to_string(),
    );
    if rect.forced {
        frame.metadata.set(METADATA_FORCED, "1");
    }
    if let FrameData::Video(video) = &mut frame.data {
        video.planes = vec![FramePlane {
            buffer: Buffer::from_slice(&rgba),
            offset: 0,
            linesize: w * 4,
        }];
    }
    Some(frame)
}

static DVDSUB_DESCRIPTOR: CodecDescriptor = CodecDescriptor {
    id: CodecId::SubDvdSubtitle,
    media_type: MediaType::Subtitle,
    name: "dvdsub",
    long_name: "DVD subtitles",
    properties: CodecProperties::BITMAP_SUB,
    profiles: &[],
};

struct DvdSubDecoderFactory;

impl DecoderFactory for DvdSubDecoderFactory {
    fn descriptor(&self) -> &DecoderDescriptor {
        static DESCRIPTOR: DecoderDescriptor = DecoderDescriptor {
            codec_id: CodecId::SubDvdSubtitle,
            name: "dvdsub",
            long_name: "DVD subtitles",
            media_type: MediaType::Subtitle,
            capabilities: CodecCapabilities::empty(),
            properties: CodecProperties::BITMAP_SUB,
            // Native port: outranks the oxideav adapter (priority 40).
            priority: 100,
        };
        &DESCRIPTOR
    }

    fn create(&self, params: CodecParameters) -> Result<Box<dyn Decoder>> {
        Ok(Box::new(DvdSubDecoder::new(&params)?))
    }
}

static DVDSUB_DECODER_FACTORY: DvdSubDecoderFactory = DvdSubDecoderFactory;
inventory::submit!(&DVDSUB_DECODER_FACTORY as &dyn DecoderFactory);
