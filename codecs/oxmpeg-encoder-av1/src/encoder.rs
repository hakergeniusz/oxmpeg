//! The `Encoder` implementation and its registry factory.
//!
//! Every frame is an AV1 keyframe in the reduced still picture form: the
//! whole frame is covered by a raster-order walk of 64x64 superblocks and a
//! recursive partition tree that splits to 8x8, with DC intra prediction and
//! lossless quantisation, so the decoder reconstructs a uniform mid-grey
//! picture. The pixel content of the input is validated for geometry but not
//! yet coded; residual coding is the next milestone. The bitstream is
//! assembled from [`crate::obu`] (headers) and [`crate::tile`] (entropy-coded
//! tile symbols).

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

use crate::obu::{
    OBU_FRAME, OBU_SEQUENCE_HEADER, OBU_TEMPORAL_DELIMITER, frame_header, sequence_header,
    write_obu,
};
use crate::tile::{dimensions_supported, encode_keyframe_tile};

/// Native AV1 encoder.
///
/// M3 emits one lossless intra keyframe per input frame: every 64x64
/// superblock in raster order, partitioned down to 8x8 leaves, each coded
/// with `skip = 1` and DC prediction. Input must be 8-bit 4:2:0.
pub struct Av1Encoder {
    /// Frame width from the builder; 0 means "take it from the input frame".
    width: u32,
    /// Frame height from the builder; 0 means "take it from the input frame".
    height: u32,
    pending: VecDeque<Frame>,
    draining: bool,
}

impl Av1Encoder {
    /// Create an encoder from a registry builder.
    pub fn new(builder: &EncoderBuilder) -> Result<Self> {
        if !matches!(
            builder.pixel_format,
            PixelFormat::Yuv420p | PixelFormat::None
        ) {
            return Err(Error::InvalidArgument);
        }
        tracing::warn!(
            "AV1 M3 encoder emits DC-only keyframes: input pixels are validated but not coded"
        );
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
        if video.width != width || video.height != height || !dimensions_supported(width, height) {
            return Err(Error::InvalidArgument);
        }
        Ok((width, height))
    }

    /// Encode one keyframe as a raw OBU stream: temporal delimiter, sequence
    /// header and a frame OBU carrying the header and the tile data.
    fn encode_frame(&self, frame: &Frame) -> Result<Vec<u8>> {
        let (width, height) = self.geometry(frame)?;
        let mut out = Vec::new();
        // Empty payload; marks the start of a coded video sequence.
        write_obu(&mut out, OBU_TEMPORAL_DELIMITER, &[]);
        write_obu(
            &mut out,
            OBU_SEQUENCE_HEADER,
            &sequence_header(width, height),
        );
        let mut payload = frame_header(width, height);
        payload.extend_from_slice(&encode_keyframe_tile(width, height));
        write_obu(&mut out, OBU_FRAME, &payload);
        Ok(out)
    }
}

impl Encoder for Av1Encoder {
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
        let data = self.encode_frame(&frame)?;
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

/// Registry entry for the native AV1 encoder.
struct Av1EncoderFactory;

impl EncoderFactory for Av1EncoderFactory {
    fn descriptor(&self) -> &EncoderDescriptor {
        static DESC: EncoderDescriptor = EncoderDescriptor {
            codec_id: CodecId::Av1,
            name: "av1",
            long_name: "AV1 encoder (native)",
            media_type: MediaType::Video,
            capabilities: CodecCapabilities::empty(),
            properties: CodecProperties::LOSSY,
            supported_sample_formats: &[],
            supported_pixel_formats: &[PixelFormat::Yuv420p],
            priority: 100,
        };
        &DESC
    }

    fn create(&self, builder: EncoderBuilder) -> Result<Box<dyn Encoder>> {
        Ok(Box::new(Av1Encoder::new(&builder)?))
    }
}

inventory::submit!(&Av1EncoderFactory as &dyn EncoderFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_codec::decoder::CodecParameters;
    use oxmpeg_codec::registry::DecoderFactory as _;
    use oxmpeg_core::buffer::Buffer;
    use oxmpeg_core::frame::FramePlane;

    /// A 4:2:0 frame with a deterministic pattern per plane.
    fn test_frame(width: u32, height: u32) -> Frame {
        let mut frame = Frame::new_video(width, height, PixelFormat::Yuv420p);
        let video = frame.video_mut().unwrap();
        let (cw, ch) = (width.div_ceil(2), height.div_ceil(2));
        for (w, h, seed) in [(width, height, 0usize), (cw, ch, 7), (cw, ch, 13)] {
            let mut data = Vec::with_capacity((w * h) as usize);
            for y in 0..h as usize {
                for x in 0..w as usize {
                    data.push((((x * 3 + y * 5 + seed) % 251) + 2) as u8);
                }
            }
            video.planes.push(FramePlane {
                buffer: Buffer::from_slice(&data),
                offset: 0,
                linesize: w as usize,
            });
        }
        frame
    }

    /// A non-uniform 4:2:0 gradient: each plane ramps in both axes.
    fn gradient_frame(width: u32, height: u32) -> Frame {
        let mut frame = Frame::new_video(width, height, PixelFormat::Yuv420p);
        let video = frame.video_mut().unwrap();
        let (cw, ch) = (width.div_ceil(2), height.div_ceil(2));
        for (index, (pw, ph)) in [(width, height), (cw, ch), (cw, ch)]
            .into_iter()
            .enumerate()
        {
            let mut data = Vec::with_capacity((pw * ph) as usize);
            for y in 0..ph as usize {
                for x in 0..pw as usize {
                    data.push(((x * 2 + y * 3 + index * 40) % 256) as u8);
                }
            }
            video.planes.push(FramePlane {
                buffer: Buffer::from_slice(&data),
                offset: 0,
                linesize: pw as usize,
            });
        }
        frame
    }

    /// Encode one frame with the native encoder and return the OBU stream.
    fn encode_frame(frame: &Frame) -> Vec<u8> {
        let video = frame.video().unwrap();
        let mut builder = EncoderBuilder::new(CodecId::Av1, MediaType::Video);
        builder.width = video.width;
        builder.height = video.height;
        builder.pixel_format = PixelFormat::Yuv420p;
        let mut enc = Av1Encoder::new(&builder).unwrap();
        enc.send_frame(Some(frame)).unwrap();
        enc.send_frame(None).unwrap();
        enc.receive_packet().unwrap().data.data().to_vec()
    }

    fn encode_one(width: u32, height: u32) -> Vec<u8> {
        encode_frame(&test_frame(width, height))
    }

    /// Decode an OBU stream with the AV1 decoder this workspace ships
    /// (`oxmpeg-rav1d`) and check the picture geometry.
    fn decode_with_rav1d(stream: &[u8], width: u32, height: u32) -> Frame {
        let factory = oxmpeg_rav1d::Rav1dAv1DecoderFactory;
        let params = CodecParameters::new(CodecId::Av1, MediaType::Video);
        let mut dec = factory.create(params).unwrap();
        let mut packet = Packet::from_slice(stream);
        packet.pts = 0;
        dec.send_packet(Some(&packet)).unwrap();
        dec.send_packet(None).unwrap();
        let frame = dec.receive_frame().unwrap();

        let video = frame.video().unwrap();
        assert_eq!((video.width, video.height), (width, height));
        assert_eq!(video.format, PixelFormat::Yuv420p);
        frame
    }

    /// Tightly packed Y/U/V planes of a 4:2:0 frame.
    fn packed420(frame: &Frame) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let video = frame.video().unwrap();
        let (cw, ch) = (video.width.div_ceil(2), video.height.div_ceil(2));
        let plane = |index: usize, pw: u32, ph: u32| -> Vec<u8> {
            let p = &video.planes[index];
            let data = p.buffer.data();
            let mut out = Vec::with_capacity((pw * ph) as usize);
            for row in 0..ph as usize {
                let start = p.offset + row * p.linesize;
                out.extend_from_slice(&data[start..start + pw as usize]);
            }
            out
        };
        (
            plane(0, video.width, video.height),
            plane(1, cw, ch),
            plane(2, cw, ch),
        )
    }

    /// Decode the encoded stream with rav1d and require a uniform mid-grey
    /// 4:2:0 picture.
    fn check_decodes_with_rav1d(width: u32, height: u32) {
        let stream = encode_one(width, height);
        let frame = decode_with_rav1d(&stream, width, height);
        let (y, u, v) = packed420(&frame);
        for (name, plane) in [("Y", &y), ("U", &u), ("V", &v)] {
            assert!(
                plane.iter().all(|&p| p == 128),
                "{width}x{height} plane {name} is not uniform 128"
            );
        }
    }

    #[test]
    fn keyframe_decodes_with_rav1d() {
        // Multi-superblock frames, the M1 single-superblock sizes and odd
        // edges on either axis.
        for (width, height) in [
            (128, 96),
            (128, 64),
            (64, 128),
            (65, 65),
            (64, 64),
            (33, 64),
            (64, 33),
            (40, 40),
            (1, 1),
            (17, 9),
        ] {
            check_decodes_with_rav1d(width, height);
        }
    }

    /// The gradient proof frame: a non-uniform 128x96 source must encode,
    /// decode with rav1d and produce a finite (not infinite) PSNR - the
    /// DC-only milestone reproduces flat grey, not the gradient.
    #[test]
    fn gradient_128x96_decodes_with_finite_psnr() {
        let (width, height) = (128u32, 96u32);
        let frame = gradient_frame(width, height);
        let stream = encode_frame(&frame);
        let decoded = decode_with_rav1d(&stream, width, height);
        let (source_y, _, _) = packed420(&frame);
        let (decoded_y, _, _) = packed420(&decoded);
        let mse = source_y
            .iter()
            .zip(&decoded_y)
            .map(|(a, b)| {
                let d = f64::from(*a) - f64::from(*b);
                d * d
            })
            .sum::<f64>()
            / source_y.len() as f64;
        let psnr = 10.0 * (255.0 * 255.0 / mse).log10();
        assert!(
            psnr.is_finite(),
            "gradient must not be reproduced exactly at M3, got PSNR {psnr}"
        );
        assert!(mse > 0.0);
        // Every block is DC over 128 neighbours, so the picture is flat grey.
        assert!(decoded_y.iter().all(|&p| p == 128));
        eprintln!("128x96 gradient: luma PSNR {psnr:.2} dB");
    }

    #[test]
    fn rejects_unsupported_geometry() {
        // A single tile cannot span more than 2304 superblocks.
        let mut builder = EncoderBuilder::new(CodecId::Av1, MediaType::Video);
        builder.width = 4096;
        builder.height = 4096;
        builder.pixel_format = PixelFormat::Yuv420p;
        let mut enc = Av1Encoder::new(&builder).unwrap();
        assert_eq!(
            enc.send_frame(Some(&test_frame(4096, 4096))),
            Err(Error::InvalidArgument)
        );
        // A single tile is at most 64 superblocks wide.
        let mut builder = EncoderBuilder::new(CodecId::Av1, MediaType::Video);
        builder.width = 4097;
        builder.height = 64;
        builder.pixel_format = PixelFormat::Yuv420p;
        let mut enc = Av1Encoder::new(&builder).unwrap();
        assert_eq!(
            enc.send_frame(Some(&test_frame(4097, 64))),
            Err(Error::InvalidArgument)
        );
    }

    #[test]
    fn output_is_obu_stream() {
        let stream = encode_one(64, 64);
        // Temporal delimiter, sequence header, frame.
        assert_eq!(stream[0], 0x12); // temporal delimiter OBU
        assert_eq!(stream[1], 0x00);
        assert_eq!(stream[2], 0x0a); // sequence header OBU
        assert_eq!(stream[10], 0x32); // frame OBU after the 6-byte sequence header
    }
}
