#![forbid(unsafe_code)]
//! TIFF still-image codec for oxmpeg (native, pure Rust).
//!
//! A packet is one complete TIFF file, mirroring FFmpeg's `image2` demuxer
//! feeding the `tiff` decoder: the decoder turns the file into one frame.
//! The port follows `libavcodec/tiff.c` (tag walk, `init_image`,
//! `tiff_unpack_strip`) and `libavcodec/lzw.c`.
//!
//! Baseline coverage:
//! - both byte orders (`II` little-endian, `MM` big-endian), first IFD only
//! - strip-based images (RowsPerStrip, one or many strips)
//! - compression: none (1), CCITT RLE (2), Group 3 (3), Group 4 (4),
//!   LZW (5), Deflate (8 and Adobe 32946), PackBits (32773)
//! - photometric interpretation: white-is-zero (0), black-is-zero (1),
//!   RGB (2), palette (3), separated/CMYK (5), YCbCr (6)
//! - 8 and 16 bits per sample, plus sub-byte palette depths (1/2/4)
//! - PlanarConfiguration 1 (interleaved), predictor 2, FillOrder 1 and 2
//! - output pixel formats follow FFmpeg's mapping exactly: `monoblack`,
//!   `pal8`, `gray8`, `gray16le/be`, `ya8`, `ya16le/be`, `rgb24`, `rgb0`,
//!   `rgba`, `rgb48le/be`, `rgba64le/be`, and the planar YUV formats
//!   `yuv444p`, `yuv422p`, `yuv411p`, `yuv440p`, `yuv420p`, `yuv410p`
//!
//! Known gaps: tiled images, PlanarConfiguration 2, Lab photometrics, JPEG
//! and LZMA compression, DNG, and additional IFDs (pages/sub-images).

use std::collections::VecDeque;

use oxmpeg_codec::decoder::{CodecParameters, Decoder, DecoderDescriptor};
use oxmpeg_codec::descriptor::{CodecCapabilities, CodecDescriptor, CodecProperties};
use oxmpeg_codec::registry::DecoderFactory;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::Frame;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;

mod decode;
mod faxcompr;
mod ifd;
mod lzw;
#[cfg(test)]
mod tests;

pub use decode::decode_tiff;

/// Little-endian TIFF magic (`II`, 42).
pub const TIFF_MAGIC_LE: [u8; 4] = *b"II*\0";
/// Big-endian TIFF magic (`MM`, 42).
pub const TIFF_MAGIC_BE: [u8; 4] = *b"MM\0*";

/// Header information sniffed from the first IFD.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageInfo {
    pub width: u32,
    pub height: u32,
    /// Pixel format the decoder will produce, or `PixelFormat::None` when
    /// the layout is not supported by this baseline.
    pub pixel_format: PixelFormat,
}

/// Best-effort header information for a complete TIFF file.
pub fn probe_image_info(data: &[u8]) -> Option<ImageInfo> {
    decode::probe_image_info(data)
}

struct TiffDecoder {
    descriptor: CodecDescriptor,
    pending: VecDeque<Frame>,
    drained: bool,
}

impl TiffDecoder {
    fn new() -> Self {
        Self {
            descriptor: CodecDescriptor {
                id: CodecId::Tiff,
                media_type: MediaType::Video,
                name: "tiff",
                long_name: "TIFF image",
                properties: CodecProperties::INTRA_ONLY.union(CodecProperties::LOSSLESS),
                profiles: &[],
            },
            pending: VecDeque::new(),
            drained: false,
        }
    }
}

impl Decoder for TiffDecoder {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<()> {
        match packet {
            Some(pkt) => {
                let mut frame = decode_tiff(pkt.data.data())?;
                frame.pts = pkt.pts;
                frame.pkt_dts = pkt.dts;
                frame.duration = pkt.duration;
                frame.best_effort_timestamp = pkt.pts;
                self.pending.push_back(frame);
                Ok(())
            }
            None => {
                self.drained = true;
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        if let Some(frame) = self.pending.pop_front() {
            Ok(frame)
        } else if self.drained {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }

    fn flush(&mut self) {
        self.pending.clear();
        self.drained = false;
    }

    fn descriptor(&self) -> &CodecDescriptor {
        &self.descriptor
    }
}

struct TiffDecoderFactory;

impl DecoderFactory for TiffDecoderFactory {
    fn descriptor(&self) -> &DecoderDescriptor {
        static DESC: DecoderDescriptor = DecoderDescriptor {
            codec_id: CodecId::Tiff,
            name: "tiff",
            long_name: "TIFF image",
            media_type: MediaType::Video,
            capabilities: CodecCapabilities::DR1,
            properties: CodecProperties::INTRA_ONLY.union(CodecProperties::LOSSLESS),
            priority: 100,
        };
        &DESC
    }

    fn create(&self, _params: CodecParameters) -> Result<Box<dyn Decoder>> {
        Ok(Box::new(TiffDecoder::new()))
    }
}

inventory::submit!(&TiffDecoderFactory as &dyn DecoderFactory);

#[cfg(test)]
mod registration_tests {
    use super::*;
    use oxmpeg_codec::registry::find_decoder;

    #[test]
    fn decoder_is_registered_for_tiff() {
        let factory = find_decoder(CodecId::Tiff).expect("tiff decoder registered");
        assert_eq!(factory.descriptor().name, "tiff");
        assert_eq!(factory.descriptor().media_type, MediaType::Video);
    }
}
