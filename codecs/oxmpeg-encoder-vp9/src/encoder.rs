//! The `Encoder` implementation and its registry factory.

use std::collections::VecDeque;

use oxmpeg_codec::descriptor::{CodecCapabilities, CodecProperties};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder, EncoderDescriptor};
use oxmpeg_codec::registry::EncoderFactory;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::Frame;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::pixel_format::PixelFormat;

use crate::header::{write_compressed_header, write_uncompressed_header};
use crate::tile::write_tile;

/// Native VP9 encoder.
///
/// M0 produces one intra keyframe per input frame: a single tile of 64x64
/// superblocks coded as PARTITION_NONE with DC prediction and no residual.
pub struct Vp9Encoder {
    /// Frame width from the builder; 0 means "take it from the input frame".
    width: u32,
    /// Frame height from the builder; 0 means "take it from the input frame".
    height: u32,
    pending: VecDeque<Frame>,
    draining: bool,
}

impl Vp9Encoder {
    /// Create an encoder from a registry builder.
    pub fn new(builder: &EncoderBuilder) -> Result<Self> {
        if !matches!(
            builder.pixel_format,
            PixelFormat::Yuv420p | PixelFormat::None
        ) {
            return Err(Error::InvalidArgument);
        }
        Ok(Self {
            width: builder.width,
            height: builder.height,
            pending: VecDeque::new(),
            draining: false,
        })
    }

    /// Resolve the frame geometry: the builder dimensions win when set.
    fn geometry(&self, frame: &Frame) -> Result<(u32, u32)> {
        let video = frame.video().ok_or(Error::InvalidArgument)?;
        if video.format != PixelFormat::Yuv420p {
            return Err(Error::InvalidArgument);
        }
        let width = if self.width == 0 {
            video.width
        } else {
            self.width
        };
        let height = if self.height == 0 {
            video.height
        } else {
            self.height
        };
        if width == 0 || height == 0 || video.width != width || video.height != height {
            return Err(Error::InvalidArgument);
        }
        Ok((width, height))
    }

    /// Code one keyframe: uncompressed header, compressed header, tile data.
    fn encode_keyframe(&self, frame: &Frame) -> Result<Vec<u8>> {
        let (width, height) = self.geometry(frame)?;
        let compressed = write_compressed_header();
        let tile = write_tile(width, height);
        let mut data = write_uncompressed_header(width, height, compressed.len() as u16);
        data.extend_from_slice(&compressed);
        data.extend_from_slice(&tile);
        Ok(data)
    }
}

impl Encoder for Vp9Encoder {
    fn send_frame(&mut self, frame: Option<&Frame>) -> Result<()> {
        match frame {
            Some(frame) => {
                self.geometry(frame)?;
                self.pending.push_back(frame.clone());
                Ok(())
            }
            None => {
                self.draining = true;
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        let Some(frame) = self.pending.pop_front() else {
            return if self.draining {
                Err(Error::Eof)
            } else {
                Err(Error::Again)
            };
        };
        let data = self.encode_keyframe(&frame)?;
        let mut packet = Packet::from_slice(&data);
        packet.pts = frame.pts;
        packet.dts = frame.pts;
        packet.duration = frame.duration;
        packet.flags = PacketFlags::KEY;
        Ok(packet)
    }

    fn flush(&mut self) {
        self.pending.clear();
        self.draining = false;
    }
}

/// Registry entry for the native VP9 encoder.
struct Vp9EncoderFactory;

impl EncoderFactory for Vp9EncoderFactory {
    fn descriptor(&self) -> &EncoderDescriptor {
        static DESC: EncoderDescriptor = EncoderDescriptor {
            codec_id: CodecId::Vp9,
            name: "vp9",
            long_name: "VP9 encoder (native)",
            media_type: MediaType::Video,
            capabilities: CodecCapabilities::empty(),
            properties: CodecProperties::empty(),
            supported_sample_formats: &[],
            supported_pixel_formats: &[PixelFormat::Yuv420p],
            priority: 100,
        };
        &DESC
    }

    fn create(&self, builder: EncoderBuilder) -> Result<Box<dyn Encoder>> {
        Ok(Box::new(Vp9Encoder::new(&builder)?))
    }
}

inventory::submit!(&Vp9EncoderFactory as &dyn EncoderFactory);
