//! The `Encoder` implementation and its registry factory.
//!
//! Every frame is an AV1 keyframe in the reduced still picture form: one
//! 64x64 superblock. Flat (all-128) frames of the 64x64 class keep the M1
//! form - a single `PARTITION_NONE` block with `skip = 1`, DC prediction and
//! lossless quantisation - so a decoder reconstructs a uniform mid-grey
//! picture. Any other frame is coded with a quantised DCT residual (M2):
//! `base_q_idx = 20`, per-transform-block DC prediction from the already
//! reconstructed neighbours, and coefficient tokens with the specification's
//! context derivation and eob signalling. Luma transforms are 16x16 in a
//! 64x64 block (dimensions `33..=64`) and 4x4 in a 16x16 block (dimensions
//! `9..=16`). Chroma carries no residual yet. The bitstream is assembled from
//! [`crate::obu`] (headers) and [`crate::tile`] (entropy-coded tile symbols).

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
    OBU_FRAME, OBU_SEQUENCE_HEADER, OBU_TEMPORAL_DELIMITER, frame_header, frame_header_residual,
    sequence_header, write_obu,
};
use crate::tile::{BASE_Q_IDX, dimensions_supported, encode_keyframe_tile};

/// Native AV1 encoder.
///
/// Emits one intra keyframe per input frame: a single 64x64 superblock in one
/// tile, coded as `PARTITION_NONE`. Flat frames of the 64x64 class are
/// lossless DC-only; other frames carry a DC-predicted, quantised DCT residual
/// in luma (16x16 transforms for `33..=64` frames, 4x4 transforms for
/// `9..=16` frames). Input must be 8-bit 4:2:0; chroma is not coded yet.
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
            "AV1 M2 encoder codes luma residuals only: chroma is reconstructed at the DC value"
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
        let video = frame.video().ok_or(Error::InvalidArgument)?;
        let plane = &video.planes[0];
        let data = plane.buffer.data();
        let mut luma = Vec::with_capacity((width * height) as usize);
        for row in 0..height as usize {
            let start = plane.offset + row * plane.linesize;
            luma.extend_from_slice(&data[start..start + width as usize]);
        }
        let flat = luma.iter().all(|&p| p == 128);
        // The M1 lossless header form only applies to flat frames of the 64x64
        // class; the 16x16 class always uses the residual header.
        let small = width <= 16 && height <= 16;
        let mut out = Vec::new();
        // Empty payload; marks the start of a coded video sequence.
        write_obu(&mut out, OBU_TEMPORAL_DELIMITER, &[]);
        write_obu(
            &mut out,
            OBU_SEQUENCE_HEADER,
            &sequence_header(width, height),
        );
        let mut payload = if flat && !small {
            frame_header(width, height)
        } else {
            frame_header_residual(width, height, BASE_Q_IDX)
        };
        payload.extend_from_slice(&encode_keyframe_tile(&luma, width, height));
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

    /// A 4:2:0 frame built from one luma sample per pixel and neutral chroma.
    fn frame_from_luma(width: u32, height: u32, sample: impl Fn(u32, u32) -> u8) -> Frame {
        let mut frame = Frame::new_video(width, height, PixelFormat::Yuv420p);
        let video = frame.video_mut().unwrap();
        let mut luma = Vec::with_capacity((width * height) as usize);
        for y in 0..height {
            for x in 0..width {
                luma.push(sample(x, y));
            }
        }
        video.planes.push(FramePlane {
            buffer: Buffer::from_slice(&luma),
            offset: 0,
            linesize: width as usize,
        });
        for size in [width.div_ceil(2) * height.div_ceil(2); 2] {
            video.planes.push(FramePlane {
                buffer: Buffer::from_slice(&vec![128u8; size as usize]),
                offset: 0,
                linesize: width.div_ceil(2) as usize,
            });
        }
        frame
    }

    /// A gradient: horizontal ramp plus a vertical tilt, clipped to u8.
    fn gradient_frame(width: u32, height: u32) -> Frame {
        frame_from_luma(width, height, |x, y| {
            ((x * 4 + y * 2) as i32).min(255) as u8
        })
    }

    fn encode(frame: &Frame) -> Vec<u8> {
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

    /// Decode a stream with the AV1 decoder this workspace ships
    /// (`oxmpeg-rav1d`).
    fn decode_with_rav1d(stream: &[u8]) -> Frame {
        let factory = oxmpeg_rav1d::Rav1dAv1DecoderFactory;
        let params = CodecParameters::new(CodecId::Av1, MediaType::Video);
        let mut dec = factory.create(params).unwrap();
        let mut packet = Packet::from_slice(stream);
        packet.pts = 0;
        dec.send_packet(Some(&packet)).unwrap();
        dec.send_packet(None).unwrap();
        dec.receive_frame().unwrap()
    }

    /// Peak signal-to-noise ratio of the decoded luma plane against the
    /// source luma plane, in dB.
    fn luma_psnr(source: &Frame, decoded: &Frame) -> f64 {
        let s = source.video().unwrap();
        let d = decoded.video().unwrap();
        assert_eq!((s.width, s.height), (d.width, d.height));
        let sp = &s.planes[0];
        let dp = &d.planes[0];
        let sdata = sp.buffer.data();
        let ddata = dp.buffer.data();
        let mut mse = 0.0f64;
        for row in 0..s.height as usize {
            for x in 0..s.width as usize {
                let a = sdata[sp.offset + row * sp.linesize + x] as f64;
                let b = ddata[dp.offset + row * dp.linesize + x] as f64;
                mse += (a - b) * (a - b);
            }
        }
        mse /= (s.width * s.height) as f64;
        if mse == 0.0 {
            return f64::INFINITY;
        }
        10.0 * (255.0 * 255.0 / mse).log10()
    }

    /// A flat frame stays on the M1 path and decodes to uniform mid-grey.
    #[test]
    fn grey_frame_decodes_with_rav1d() {
        // Full superblock, odd edges on either axis, and a non-multiple size.
        for (width, height) in [(64, 64), (33, 64), (64, 33), (40, 40)] {
            let frame = frame_from_luma(width, height, |_, _| 128);
            let decoded = decode_with_rav1d(&encode(&frame));
            let video = decoded.video().unwrap();
            assert_eq!((video.width, video.height), (width, height));
            for (index, plane) in video.planes.iter().enumerate() {
                let data = plane.buffer.data();
                let (pw, ph) = if index == 0 {
                    (width, height)
                } else {
                    (width.div_ceil(2), height.div_ceil(2))
                };
                for row in 0..ph as usize {
                    for x in 0..pw as usize {
                        assert_eq!(
                            data[plane.offset + row * plane.linesize + x],
                            128,
                            "{width}x{height} plane {index} at ({x}, {row})"
                        );
                    }
                }
            }
        }
    }

    /// A gradient is really coded: the residual path round trips through
    /// rav1d with a finite, high PSNR.
    #[test]
    fn gradient_decodes_with_finite_psnr() {
        for (width, height) in [(64, 64), (40, 40), (33, 64)] {
            let frame = gradient_frame(width, height);
            let decoded = decode_with_rav1d(&encode(&frame));
            let psnr = luma_psnr(&frame, &decoded);
            println!("{width}x{height}: PSNR {psnr}");
            assert!(psnr.is_finite(), "{width}x{height}: PSNR {psnr}");
            assert!(psnr > 30.0, "{width}x{height}: PSNR {psnr} dB");
        }
    }

    /// The 16x16 class codes 4x4 transforms and round trips through rav1d.
    #[test]
    fn small_frame_gradient_decodes_with_finite_psnr() {
        for (width, height) in [(16, 16), (12, 10), (9, 16)] {
            let frame = gradient_frame(width, height);
            let decoded = decode_with_rav1d(&encode(&frame));
            let psnr = luma_psnr(&frame, &decoded);
            println!("{width}x{height}: PSNR {psnr}");
            assert!(psnr.is_finite(), "{width}x{height}: PSNR {psnr}");
        }
        // Per 4x4 block detail for the full-size case.
        let frame = gradient_frame(16, 16);
        let decoded = decode_with_rav1d(&encode(&frame));
        let s = frame.video().unwrap();
        let d = decoded.video().unwrap();
        for by in 0..4 {
            let mut line = String::new();
            for bx in 0..4 {
                let mut mse = 0.0;
                for i in 0..4 {
                    for j in 0..4 {
                        let a = s.planes[0].buffer.data()
                            [(by * 4 + i) * s.planes[0].linesize + bx * 4 + j]
                            as f64;
                        let b = d.planes[0].buffer.data()
                            [(by * 4 + i) * d.planes[0].linesize + bx * 4 + j]
                            as f64;
                        mse += (a - b) * (a - b);
                    }
                }
                mse /= 16.0;
                let psnr = if mse == 0.0 {
                    f64::INFINITY
                } else {
                    10.0 * (255.0 * 255.0 / mse).log10()
                };
                line += &format!("({bx},{by})={psnr:.1} ");
            }
            println!("{line}");
        }
    }

    /// A flat frame in the 16x16 class takes the all-skip coefficient path
    /// and reconstructs uniform mid-grey.
    #[test]
    fn small_frame_grey_decodes_to_mid_grey() {
        let frame = frame_from_luma(16, 16, |_, _| 128);
        let decoded = decode_with_rav1d(&encode(&frame));
        let video = decoded.video().unwrap();
        for plane in &video.planes {
            assert!(plane.buffer.data().iter().all(|&p| p == 128));
        }
    }

    #[test]
    fn rejects_unsupported_geometry() {
        let mut builder = EncoderBuilder::new(CodecId::Av1, MediaType::Video);
        builder.width = 32;
        builder.height = 64;
        builder.pixel_format = PixelFormat::Yuv420p;
        let mut enc = Av1Encoder::new(&builder).unwrap();
        assert_eq!(
            enc.send_frame(Some(&gradient_frame(32, 64))),
            Err(Error::InvalidArgument)
        );
    }

    #[test]
    fn output_is_obu_stream() {
        let stream = encode(&frame_from_luma(64, 64, |_, _| 128));
        // Temporal delimiter, sequence header, frame.
        assert_eq!(stream[0], 0x12); // temporal delimiter OBU
        assert_eq!(stream[1], 0x00);
        assert_eq!(stream[2], 0x0a); // sequence header OBU
        assert_eq!(stream[10], 0x32); // frame OBU after the 6-byte sequence header
    }

    /// Write the gradient bitstream and its source YUV to `$OXMPEG_DUMP_DIR`
    /// for the external decoder proof (dav1d, FFmpeg, libaom). Ignored by
    /// default; run with `--ignored`.
    #[test]
    #[ignore]
    fn dump_gradient_for_external_decoders() {
        let Ok(dir) = std::env::var("OXMPEG_DUMP_DIR") else {
            return;
        };
        let frame = gradient_frame(64, 64);
        std::fs::write(format!("{dir}/gradient.av1"), encode(&frame)).unwrap();
        let video = frame.video().unwrap();
        let mut yuv = Vec::new();
        for (index, plane) in video.planes.iter().enumerate() {
            let (pw, ph) = if index == 0 {
                (video.width, video.height)
            } else {
                (video.width.div_ceil(2), video.height.div_ceil(2))
            };
            for row in 0..ph as usize {
                let start = plane.offset + row * plane.linesize;
                yuv.extend_from_slice(&plane.buffer.data()[start..start + pw as usize]);
            }
        }
        std::fs::write(format!("{dir}/gradient.yuv"), yuv).unwrap();

        // The M1 grey case must stay decodable.
        let frame = frame_from_luma(64, 64, |_, _| 128);
        std::fs::write(format!("{dir}/grey.av1"), encode(&frame)).unwrap();
        let grey = vec![128u8; 64 * 64 * 3 / 2];
        std::fs::write(format!("{dir}/grey.yuv"), grey).unwrap();
    }
}
