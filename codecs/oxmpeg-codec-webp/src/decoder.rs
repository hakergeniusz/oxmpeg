// WebP still-image decoder: RIFF container dispatch plus the lossy
// (VP8 keyframe) and lossless (VP8L) paths.
//
// Translated from FFmpeg's libavcodec/webp.c (`webp_decode_frame`,
// `vp8_lossy_decode_frame`, `vp8_lossy_decode_alpha`). The lossy path
// reuses the native VP8 decoder exactly as FFmpeg reuses
// `ff_vp8_decode_frame` with `actually_webp` set: a WebP VP8 chunk is a
// plain VP8 keyframe bitstream and must be intra-only. Animated WebP
// (ANIM/ANMF) is reported as not implemented; see container.rs.
// LGPL-2.1-or-later, same as FFmpeg.

use std::collections::VecDeque;

use oxmpeg_codec::decoder::{CodecParameters, Decoder, DecoderDescriptor};
use oxmpeg_codec::descriptor::{CodecCapabilities, CodecDescriptor, CodecProperties};
use oxmpeg_codec::registry::DecoderFactory;
use oxmpeg_codec_vp8::Vp8Decoder;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{
    ColorRange, ColorSpace, Frame, FrameData, FrameFlags, FramePlane, PictureType,
};
use oxmpeg_core::frame_side_data::{FrameSideData, FrameSideDataType};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::pixel_format::PixelFormat;
use tracing::warn;

use crate::container::{self, ParsedWebp};
use crate::vp8l;

/// Native WebP still-image decoder.
pub struct WebpDecoder {
    params: CodecParameters,
    output_queue: VecDeque<Frame>,
    draining: bool,
    codec_descriptor: CodecDescriptor,
    sub: SubframeDecoder,
}

impl WebpDecoder {
    pub fn new(params: CodecParameters) -> Result<Self> {
        let sub = SubframeDecoder::new(&params);
        Ok(Self {
            params,
            output_queue: VecDeque::new(),
            draining: false,
            codec_descriptor: CodecDescriptor {
                id: CodecId::Webp,
                media_type: MediaType::Video,
                name: "webp",
                long_name: "WebP image",
                properties: CodecProperties::INTRA_ONLY | CodecProperties::LOSSY,
                profiles: &[],
            },
            sub,
        })
    }

    fn decode_still(&mut self, data: &[u8], pts: i64) -> Result<Frame> {
        let parsed = container::parse(data)?;
        if parsed.animated {
            return Err(Error::PatchwelcomeNotImplemented
                .with_context("webp: animated WebP is not supported yet"));
        }

        let mut frame = if let Some(vp8_data) = parsed.vp8 {
            let mut frame = self.sub.decode_lossy(vp8_data, pts)?;
            check_canvas(
                &parsed,
                frame.video().map_or(0, |v| v.width),
                frame.video().map_or(0, |v| v.height),
            );
            if let Some(alpha) = parsed.alpha.filter(|a| a.is_supported()) {
                let (w, h) = frame.video().map_or((0, 0), |v| (v.width, v.height));
                let plane = SubframeDecoder::decode_alpha_plane(&alpha, w, h)?;
                if let FrameData::Video(video) = &mut frame.data {
                    video.format = PixelFormat::Yuva420p;
                    video.planes.push(FramePlane {
                        buffer: Buffer::from_slice(&plane),
                        offset: 0,
                        linesize: w as usize,
                    });
                }
            }
            frame
        } else if let Some(vp8l_data) = parsed.vp8l {
            let image = vp8l::decode_lossless(vp8l_data)?;
            check_canvas(&parsed, image.width, image.height);
            let mut frame = Frame::new_video(image.width, image.height, PixelFormat::Argb);
            frame.pts = pts;
            frame.best_effort_timestamp = pts;
            frame.time_base = self.params.time_base;
            frame.flags = FrameFlags::KEY;
            if let FrameData::Video(video) = &mut frame.data {
                video.planes.push(FramePlane {
                    buffer: Buffer::from_slice(&image.argb),
                    offset: 0,
                    linesize: image.width as usize * 4,
                });
                video.picture_type = PictureType::I;
                // ARGB frames carry full-range RGB by definition.
                video.color_range = ColorRange::Jpeg;
                video.color_space = ColorSpace::Rgb;
            }
            frame
        } else {
            return Err(Error::InvalidData.with_context("webp: image data not found"));
        };

        attach_metadata(&mut frame, &parsed);
        Ok(frame)
    }
}

/// Shared still-subframe decoding used by both the still decoder and
/// the animated decoder: lossy VP8 keyframes through the native VP8
/// decoder (exactly as FFmpeg reuses its VP8 decode with keyframe
/// enforcement) and ALPH alpha planes (raw or VP8L).
pub(crate) struct SubframeDecoder {
    params: CodecParameters,
    vp8: Option<Vp8Decoder>,
}

impl SubframeDecoder {
    pub(crate) fn new(params: &CodecParameters) -> Self {
        Self {
            params: params.clone(),
            vp8: None,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.vp8 = None;
    }

    fn vp8_decoder(&mut self) -> Result<&mut Vp8Decoder> {
        if self.vp8.is_none() {
            let mut vp8_params = self.params.clone();
            vp8_params.codec_id = CodecId::Vp8;
            self.vp8 = Some(Vp8Decoder::new(vp8_params)?);
        }
        Ok(self.vp8.as_mut().expect("vp8 decoder just created"))
    }

    pub(crate) fn decode_lossy(&mut self, frame_data: &[u8], pts: i64) -> Result<Frame> {
        // The VP8 frame tag's first bit marks keyframes; FFmpeg rejects
        // non-keyframe VP8 chunks in WebP outright.
        if frame_data.first().is_none_or(|tag| tag & 1 != 0) {
            return Err(Error::InvalidData.with_context("webp: VP8 chunk is not a keyframe"));
        }
        let mut packet = Packet::from_slice(frame_data);
        packet.pts = pts;
        packet.dts = pts;
        packet.duration = 1;
        packet.flags = PacketFlags::KEY;
        let decoder = self.vp8_decoder()?;
        decoder.send_packet(Some(&packet))?;
        decoder.receive_frame()
    }

    pub(crate) fn decode_alpha_plane(
        alpha: &container::AlphaChunk<'_>,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>> {
        let w = width as usize;
        let h = height as usize;
        let mut plane = match alpha.compression {
            0 => {
                if alpha.data.len() < w * h {
                    return Err(Error::InvalidData.with_context("webp: raw ALPHA chunk too small"));
                }
                alpha.data[..w * h].to_vec()
            }
            1 => vp8l::decode_alpha_lossless(alpha.data, width, height)?,
            _ => {
                return Err(Error::InvalidData.with_context("webp: unsupported ALPHA compression"));
            }
        };
        vp8l::apply_alpha_filter(&mut plane, w, h, alpha.filter);
        Ok(plane)
    }
}

fn check_canvas(parsed: &ParsedWebp<'_>, width: u32, height: u32) {
    if let Some(canvas) = parsed.vp8x
        && (canvas.width != width || canvas.height != height)
    {
        warn!(
            canvas_width = canvas.width,
            canvas_height = canvas.height,
            width,
            height,
            "webp: canvas size mismatch"
        );
    }
}

fn attach_metadata(frame: &mut Frame, parsed: &ParsedWebp<'_>) {
    if let Some(icc) = parsed.iccp {
        frame.side_data.push(FrameSideData {
            data_type: FrameSideDataType::IccProfile,
            data: icc.to_vec(),
        });
    }
    if let Some(exif) = parsed.exif {
        // Raw EXIF payload; oxmpeg does not parse TIFF/EXIF structure.
        frame.side_data.push(FrameSideData {
            data_type: FrameSideDataType::Exif,
            data: exif.to_vec(),
        });
    }
    if let Some(xmp) = parsed.xmp {
        frame
            .metadata
            .set("xmp", String::from_utf8_lossy(xmp).into_owned());
    }
}

impl Decoder for WebpDecoder {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<()> {
        match packet {
            None => {
                self.draining = true;
                Ok(())
            }
            Some(pkt) => {
                let frame = self.decode_still(pkt.data.data(), pkt.pts)?;
                self.output_queue.push_back(frame);
                Ok(())
            }
        }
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
        self.sub.reset();
    }

    fn descriptor(&self) -> &CodecDescriptor {
        &self.codec_descriptor
    }
}

struct WebpDecoderFactory;

impl DecoderFactory for WebpDecoderFactory {
    fn descriptor(&self) -> &DecoderDescriptor {
        static DESC: DecoderDescriptor = DecoderDescriptor {
            codec_id: CodecId::Webp,
            name: "webp",
            long_name: "WebP image",
            media_type: MediaType::Video,
            capabilities: CodecCapabilities::DR1,
            properties: CodecProperties::INTRA_ONLY,
            priority: 100,
        };
        &DESC
    }

    fn create(&self, params: CodecParameters) -> Result<Box<dyn Decoder>> {
        Ok(Box::new(WebpDecoder::new(params)?))
    }
}

inventory::submit!(&WebpDecoderFactory as &dyn DecoderFactory);

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(data: &[u8]) -> Result<Frame> {
        let params = CodecParameters::new(CodecId::Webp, MediaType::Video);
        let mut decoder = WebpDecoder::new(params)?;
        let packet = Packet::from_slice(data);
        decoder.send_packet(Some(&packet))?;
        decoder.receive_frame()
    }

    #[test]
    fn rejects_non_webp_and_empty_riff() {
        assert!(decode(b"not a webp file at all").is_err());
        // Valid RIFF/WEBP shell with no image chunk.
        let mut data = Vec::new();
        data.extend_from_slice(b"RIFF");
        data.extend_from_slice(&4u32.to_le_bytes());
        data.extend_from_slice(b"WEBP");
        assert!(decode(&data).is_err());
    }

    #[test]
    fn rejects_animated_webp_cleanly() {
        let mut vp8x = vec![container::VP8X_FLAG_ANIMATION, 0, 0, 0];
        vp8x.extend_from_slice(&0u32.to_le_bytes()[..3]);
        vp8x.extend_from_slice(&0u32.to_le_bytes()[..3]);
        let mut body = Vec::new();
        body.extend_from_slice(b"WEBP");
        body.extend_from_slice(b"VP8X");
        body.extend_from_slice(&(vp8x.len() as u32).to_le_bytes());
        body.extend_from_slice(&vp8x);
        let mut data = Vec::new();
        data.extend_from_slice(b"RIFF");
        data.extend_from_slice(&(body.len() as u32).to_le_bytes());
        data.extend_from_slice(&body);
        let err = decode(&data).unwrap_err();
        assert!(
            matches!(err.root_cause(), Error::PatchwelcomeNotImplemented),
            "unexpected error: {err}"
        );
    }
}
