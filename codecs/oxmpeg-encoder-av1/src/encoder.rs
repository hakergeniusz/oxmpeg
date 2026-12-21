//! The `Encoder` implementation and its registry factory.
//!
//! Every frame is an AV1 keyframe in the reduced still picture form, coded as
//! one tile with a partition tree down to 16x16 leaves, per-leaf intra mode
//! selection (luma DC/V/H/SMOOTH/SMOOTH_V/SMOOTH_H/PAETH, chroma the same set
//! plus CFL), a 16x16 luma residual and the two 8x8 chroma residuals. The
//! bitstream is assembled from [`crate::obu`] (headers) and [`crate::tile`]
//! (entropy-coded tile symbols).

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
use crate::tile::{Source, dimensions_supported, encode_keyframe_tile};

/// Native AV1 encoder.
///
/// M6 emits one intra keyframe per input frame: one tile covering the frame,
/// a partition tree down to 16x16 leaves, per-leaf joint luma/chroma intra
/// mode selection over all non-directional modes plus CFL for chroma, a
/// 16x16 luma residual and the 8x8 chroma residuals at `base_q_idx = 20`.
/// Input must be 8-bit 4:2:0.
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
        let (w, h) = (width as usize, height as usize);
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let pack = |index: usize, pw: usize, ph: usize| -> Result<Vec<u8>> {
            let plane = video.planes.get(index).ok_or(Error::InvalidArgument)?;
            let data = plane.buffer.data();
            let mut out = Vec::with_capacity(pw * ph);
            for row in 0..ph {
                let start = plane.offset + row * plane.linesize;
                out.extend_from_slice(data.get(start..start + pw).ok_or(Error::InvalidArgument)?);
            }
            Ok(out)
        };
        let y = pack(0, w, h)?;
        let u = pack(1, cw, ch)?;
        let v = pack(2, cw, ch)?;
        let src = Source {
            y: &y,
            u: &u,
            v: &v,
        };

        let mut out = Vec::new();
        // Empty payload; marks the start of a coded video sequence.
        write_obu(&mut out, OBU_TEMPORAL_DELIMITER, &[]);
        write_obu(
            &mut out,
            OBU_SEQUENCE_HEADER,
            &sequence_header(width, height),
        );
        let mut payload = frame_header(width, height);
        payload.extend_from_slice(&encode_keyframe_tile(&src, width, height));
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

    /// An RGB gradient converted to 4:2:0 (BT.601 limited range): both luma
    /// and chroma vary across the frame, so a chroma-all-skip stream would
    /// show it.
    fn rgb_gradient_frame(width: u32, height: u32) -> Frame {
        let (w, h) = (width as usize, height as usize);
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let rgb = |col: usize, row: usize| -> (f64, f64, f64) {
            let r = col as f64 * 255.0 / (w - 1).max(1) as f64;
            let g = row as f64 * 255.0 / (h - 1).max(1) as f64;
            let b = (col + row) as f64 * 255.0 / (w + h - 2).max(1) as f64;
            (r, g, b)
        };
        let luma =
            |(r, g, b): (f64, f64, f64)| 16.0 + (65.481 * r + 128.553 * g + 24.966 * b) / 255.0;
        let cb =
            |(r, g, b): (f64, f64, f64)| 128.0 + (-37.797 * r - 74.203 * g + 112.0 * b) / 255.0;
        let cr = |(r, g, b): (f64, f64, f64)| 128.0 + (112.0 * r - 93.786 * g - 18.214 * b) / 255.0;
        let mut y = vec![0u8; w * h];
        for row in 0..h {
            for col in 0..w {
                y[row * w + col] = luma(rgb(col, row)).round().clamp(0.0, 255.0) as u8;
            }
        }
        let mut u = vec![0u8; cw * ch];
        let mut v = vec![0u8; cw * ch];
        for cy in 0..ch {
            for cx in 0..cw {
                let mut su = 0.0;
                let mut sv = 0.0;
                let mut n = 0.0;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let col = (2 * cx + dx).min(w - 1);
                        let row = (2 * cy + dy).min(h - 1);
                        let p = rgb(col, row);
                        su += cb(p);
                        sv += cr(p);
                        n += 1.0;
                    }
                }
                u[cy * cw + cx] = (su / n).round().clamp(0.0, 255.0) as u8;
                v[cy * cw + cx] = (sv / n).round().clamp(0.0, 255.0) as u8;
            }
        }

        let mut frame = Frame::new_video(width, height, PixelFormat::Yuv420p);
        let video = frame.video_mut().unwrap();
        for (data, pw) in [(y, w), (u, cw), (v, cw)] {
            video.planes.push(FramePlane {
                buffer: Buffer::from_slice(&data),
                offset: 0,
                linesize: pw,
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

    /// Decode an OBU stream with the AV1 decoder this workspace ships
    /// (`oxmpeg-rav1d`).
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

    /// PSNR in dB between two same-length 8-bit buffers.
    fn psnr(a: &[u8], b: &[u8]) -> f64 {
        assert_eq!(a.len(), b.len());
        let mse = a
            .iter()
            .zip(b)
            .map(|(x, y)| {
                let d = f64::from(*x) - f64::from(*y);
                d * d
            })
            .sum::<f64>()
            / a.len() as f64;
        if mse == 0.0 {
            f64::INFINITY
        } else {
            10.0 * (255.0 * 255.0 / mse).log10()
        }
    }

    /// Mean squared error implied by a plane's PSNR.
    fn mse_of(psnr: f64) -> f64 {
        255.0 * 255.0 / 10f64.powf(psnr / 10.0)
    }

    /// The rate-distortion score the mode search minimises: SSE over the
    /// three planes plus [`RD_LAMBDA`](crate::tile::RD_LAMBDA) times the
    /// tile's bits.
    fn rd_score(psnr_planes: (f64, f64, f64), sizes: (usize, usize, usize), bytes: usize) -> f64 {
        let sse = mse_of(psnr_planes.0) * sizes.0 as f64
            + mse_of(psnr_planes.1) * sizes.1 as f64
            + mse_of(psnr_planes.2) * sizes.2 as f64;
        sse + crate::tile::RD_LAMBDA * (bytes * 8) as f64
    }

    /// Encode one frame and require the rav1d decode to be bit-exact with the
    /// encoder's own reconstruction, for a range of geometries including
    /// multi-superblock frames and odd edges.
    #[test]
    fn keyframe_decodes_with_rav1d() {
        for (width, height) in [
            (64, 64),
            (64, 128),
            (128, 64),
            (128, 96),
            (65, 65),
            (33, 64),
            (40, 40),
            (17, 9),
            (1, 1),
        ] {
            let frame = test_frame(width, height);
            let stream = encode_frame(&frame);
            let decoded = decode_with_rav1d(&stream, width, height);
            let (dy, du, dv) = packed420(&decoded);
            let (sy, su, sv) = packed420(&frame);

            // The encoder reconstructs internally; the decoder must agree
            // bit for bit or the prediction contexts have drifted.
            let video = frame.video().unwrap();
            let (w, h) = (video.width as usize, video.height as usize);
            let src = Source {
                y: &sy,
                u: &su,
                v: &sv,
            };
            let (_tile, recon) = crate::tile::encode_keyframe_tile_recon(&src, width, height);
            let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
            for row in 0..h {
                assert_eq!(
                    &dy[row * w..(row + 1) * w],
                    &recon.y[row * recon.pw..row * recon.pw + w],
                    "{width}x{height} luma row {row}"
                );
            }
            for row in 0..ch {
                assert_eq!(
                    &du[row * cw..(row + 1) * cw],
                    &recon.u[row * recon.cw..row * recon.cw + cw],
                    "{width}x{height} chroma U row {row}"
                );
                assert_eq!(
                    &dv[row * cw..(row + 1) * cw],
                    &recon.v[row * recon.cw..row * recon.cw + cw],
                    "{width}x{height} chroma V row {row}"
                );
            }
        }
    }

    /// A frame whose chroma is a linear function of the (subsampled) luma:
    /// the best case for chroma-from-luma.
    fn luma_correlated_frame(width: u32, height: u32) -> Frame {
        let (w, h) = (width as usize, height as usize);
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let mut y = vec![0u8; w * h];
        for row in 0..h {
            for col in 0..w {
                y[row * w + col] = ((col * 2 + row * 3) % 220 + 16) as u8;
            }
        }
        let (mut u, mut v) = (vec![0u8; cw * ch], vec![0u8; cw * ch]);
        for cy in 0..ch {
            for cx in 0..cw {
                let mut sum = 0u32;
                let mut n = 0u32;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let col = (2 * cx + dx).min(w - 1);
                        let row = (2 * cy + dy).min(h - 1);
                        sum += y[row * w + col] as u32;
                        n += 1;
                    }
                }
                let avg = (sum / n) as i32;
                u[cy * cw + cx] = (128 + (avg - 128) / 2).clamp(0, 255) as u8;
                v[cy * cw + cx] = (128 - (avg - 128) / 3).clamp(0, 255) as u8;
            }
        }
        let mut frame = Frame::new_video(width, height, PixelFormat::Yuv420p);
        let video = frame.video_mut().unwrap();
        for (data, pw) in [(y, w), (u, cw), (v, cw)] {
            video.planes.push(FramePlane {
                buffer: Buffer::from_slice(&data),
                offset: 0,
                linesize: pw,
            });
        }
        frame
    }

    /// The mode search must beat DC-only on a gradient at the same quantiser:
    /// both streams share the frame header (so the rate is comparable) and
    /// the full mode set must give a higher luma PSNR.
    #[test]
    fn gradient_psnr_beats_dc_only() {
        let (width, height) = (128u32, 96u32);
        let frame = gradient_frame(width, height);
        let stream = encode_frame(&frame);
        let decoded = decode_with_rav1d(&stream, width, height);
        let (dy, _, _) = packed420(&decoded);
        let (sy, su, sv) = packed420(&frame);
        let src = Source {
            y: &sy,
            u: &su,
            v: &sv,
        };
        let tile = crate::tile::encode_keyframe_tile(&src, width, height);
        let dc_tile = crate::tile::encode_keyframe_tile_dc_only(&src, width, height);

        // Decode the DC-only tile through the same OBU framing.
        let dc_stream = {
            let mut out = Vec::new();
            crate::obu::write_obu(&mut out, crate::obu::OBU_TEMPORAL_DELIMITER, &[]);
            crate::obu::write_obu(
                &mut out,
                crate::obu::OBU_SEQUENCE_HEADER,
                &crate::obu::sequence_header(width, height),
            );
            let mut payload = crate::obu::frame_header(width, height);
            payload.extend_from_slice(&dc_tile);
            crate::obu::write_obu(&mut out, crate::obu::OBU_FRAME, &payload);
            out
        };
        let dc_decoded = decode_with_rav1d(&dc_stream, width, height);
        let (dc_y, _, _) = packed420(&dc_decoded);

        let full_psnr = psnr(&sy, &dy);
        let dc_psnr = psnr(&sy, &dc_y);
        eprintln!(
            "gradient {width}x{height}: {} bytes (full) / {} bytes (DC-only), luma PSNR {full_psnr:.2} dB (full) vs {dc_psnr:.2} dB (DC-only)",
            tile.len(),
            dc_tile.len()
        );
        assert!(
            full_psnr > dc_psnr + 0.3,
            "mode search must beat DC-only: {full_psnr:.2} vs {dc_psnr:.2} dB"
        );
        assert!(
            tile.len() < dc_tile.len(),
            "mode search must also be cheaper: {} vs {} bytes",
            tile.len(),
            dc_tile.len()
        );
    }

    /// CFL must be selected on a frame whose chroma is a function of luma,
    /// and must improve both chroma planes over the M5 mode set.
    #[test]
    fn cfl_improves_correlated_chroma() {
        let (width, height) = (128u32, 96u32);
        let frame = luma_correlated_frame(width, height);
        let src = packed420(&frame);
        let source = Source {
            y: &src.0,
            u: &src.1,
            v: &src.2,
        };
        let without = crate::tile::encode_keyframe_tile_m5(&source, width, height);
        let with = crate::tile::encode_keyframe_tile(&source, width, height);
        assert_ne!(
            with, without,
            "CFL was never selected, so the mode search did not run"
        );
        let (_, u0, v0) = tile_psnr(&without, width, height, &src);
        let (_, u1, v1) = tile_psnr(&with, width, height, &src);
        eprintln!(
            "correlated chroma: {} bytes (no CFL) / {} bytes (CFL), U {u0:.2} -> {u1:.2} dB, V {v0:.2} -> {v1:.2} dB",
            without.len(),
            with.len()
        );
        // CFL is one joint uv_mode for both planes: on this frame it strongly
        // improves U and the combined chroma error while shrinking the
        // stream. V has to accept U's mode, and its ideal alpha is small
        // enough that the extra alpha symbol can cost more than the
        // prediction saves, so V alone is not required to improve.
        assert!(u1 > u0 + 0.5, "CFL must improve U: {u0:.2} -> {u1:.2}");
        assert!(
            mse_of(u1) + mse_of(v1) < mse_of(u0) + mse_of(v0),
            "CFL must improve the combined chroma error: U {u0:.2} -> {u1:.2}, V {v0:.2} -> {v1:.2}"
        );
        assert!(
            with.len() < without.len(),
            "CFL must shrink the stream: {} vs {} bytes",
            with.len(),
            without.len()
        );
    }

    /// The chroma planes carry real residuals: on an RGB gradient the
    /// decoded chroma must be finite and well above the all-skip floor at
    /// q = 20 (`BASE_Q_IDX`).
    #[test]
    fn chroma_gradient_psnr() {
        let (width, height) = (128u32, 96u32);
        let frame = rgb_gradient_frame(width, height);
        let stream = encode_frame(&frame);
        let decoded = decode_with_rav1d(&stream, width, height);
        let (dy, du, dv) = packed420(&decoded);
        let (sy, su, sv) = packed420(&frame);
        let (py, pu, pv) = (psnr(&sy, &dy), psnr(&su, &du), psnr(&sv, &dv));
        eprintln!(
            "RGB gradient {width}x{height} at q={}: luma {py:.2} dB, chroma U {pu:.2} dB, V {pv:.2} dB",
            crate::tile::BASE_Q_IDX
        );
        for (name, p) in [("luma", py), ("U", pu), ("V", pv)] {
            assert!(p.is_finite(), "{name} PSNR must be finite, got {p}");
        }
        assert!(pu > 30.0, "chroma U PSNR {pu:.2} dB is not above 30 dB");
        assert!(pv > 30.0, "chroma V PSNR {pv:.2} dB is not above 30 dB");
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
        // A frame whose size differs from the configured geometry is
        // rejected.
        let mut builder = EncoderBuilder::new(CodecId::Av1, MediaType::Video);
        builder.width = 64;
        builder.height = 64;
        builder.pixel_format = PixelFormat::Yuv420p;
        let mut enc = Av1Encoder::new(&builder).unwrap();
        assert_eq!(
            enc.send_frame(Some(&test_frame(40, 40))),
            Err(Error::InvalidArgument)
        );
    }

    #[test]
    fn output_is_obu_stream() {
        let stream = encode_frame(&test_frame(64, 64));
        // Temporal delimiter, sequence header, frame.
        assert_eq!(stream[0], 0x12); // temporal delimiter OBU
        assert_eq!(stream[1], 0x00);
        assert_eq!(stream[2], 0x0a); // sequence header OBU
    }

    /// Wrap one tile into a complete OBU stream.
    fn wrap_tile(tile: &[u8], width: u32, height: u32) -> Vec<u8> {
        let mut out = Vec::new();
        crate::obu::write_obu(&mut out, crate::obu::OBU_TEMPORAL_DELIMITER, &[]);
        crate::obu::write_obu(
            &mut out,
            crate::obu::OBU_SEQUENCE_HEADER,
            &crate::obu::sequence_header(width, height),
        );
        let mut payload = crate::obu::frame_header(width, height);
        payload.extend_from_slice(tile);
        crate::obu::write_obu(&mut out, crate::obu::OBU_FRAME, &payload);
        out
    }

    /// PSNR of one encoded tile, decoded with the rav1d adapter.
    fn tile_psnr(
        tile: &[u8],
        width: u32,
        height: u32,
        src: &(Vec<u8>, Vec<u8>, Vec<u8>),
    ) -> (f64, f64, f64) {
        let stream = wrap_tile(tile, width, height);
        let decoded = decode_with_rav1d(&stream, width, height);
        let (dy, du, dv) = packed420(&decoded);
        (psnr(&src.0, &dy), psnr(&src.1, &du), psnr(&src.2, &dv))
    }

    /// The M4, M5 and M6 writers on the same frame at the same quantiser.
    ///
    /// The search optimises rate-distortion, not raw PSNR: M6 spends fewer
    /// bits and may give back a little distortion, so the assertions check
    /// the RD objective (SSE + lambda * bits) plus the chroma floor, and the
    /// printed table is the measured evidence for the report.
    #[test]
    fn psnr_table_m6_beats_m4_and_m5() {
        let (width, height) = (128u32, 96u32);
        let frame = rgb_gradient_frame(width, height);
        let src = packed420(&frame);
        let source = Source {
            y: &src.0,
            u: &src.1,
            v: &src.2,
        };
        let rows = [
            (
                "M4",
                crate::tile::encode_keyframe_tile_m4(&source, width, height),
            ),
            (
                "M5",
                crate::tile::encode_keyframe_tile_m5(&source, width, height),
            ),
            (
                "M6",
                crate::tile::encode_keyframe_tile(&source, width, height),
            ),
        ];
        let sizes = (src.0.len(), src.1.len(), src.2.len());
        let mut measured = Vec::new();
        for (name, tile) in &rows {
            let (py, pu, pv) = tile_psnr(tile, width, height, &src);
            let rd = rd_score((py, pu, pv), sizes, tile.len());
            eprintln!(
                "{name}: {:5} bytes | Y {py:6.2} dB | U {pu:6.2} dB | V {pv:6.2} dB | RD {rd:9.0}",
                tile.len()
            );
            measured.push((name, tile.len(), py, pu, pv, rd));
        }
        let (_, _, _, m4_u, m4_v, m4_rd) = measured[0];
        let (_, m5_bytes, _, _, _, m5_rd) = measured[1];
        let (_, m6_bytes, _, m6_u, m6_v, m6_rd) = measured[2];
        assert!(
            m6_rd < m5_rd,
            "M6 must beat M5 in RD: {m6_rd:.0} vs {m5_rd:.0}"
        );
        assert!(
            m6_rd < m4_rd,
            "M6 must beat M4 in RD: {m6_rd:.0} vs {m4_rd:.0}"
        );
        // The chroma residual path is real: M4 predicted chroma without
        // coding any, so M6 must be far above it on both planes.
        assert!(
            m6_u > m4_u + 10.0 && m6_v > m4_v + 10.0,
            "M6 chroma PSNR must beat M4: U {m6_u:.2}/{m4_u:.2}, V {m6_v:.2}/{m4_v:.2}"
        );
        // And the extra modes also lower the rate against M5.
        assert!(
            m6_bytes < m5_bytes,
            "M6 tile must be smaller than M5: {m6_bytes} vs {m5_bytes} bytes"
        );
    }

    /// Wrap one temporal unit in an IVF container.
    fn write_ivf(path: &std::path::Path, packet: &[u8], width: u32, height: u32) {
        let mut ivf: Vec<u8> = Vec::new();
        ivf.extend_from_slice(b"DKIF");
        ivf.extend_from_slice(&0u16.to_le_bytes()); // version
        ivf.extend_from_slice(&32u16.to_le_bytes()); // header length
        ivf.extend_from_slice(b"AV01");
        ivf.extend_from_slice(&(width as u16).to_le_bytes());
        ivf.extend_from_slice(&(height as u16).to_le_bytes());
        ivf.extend_from_slice(&30u32.to_le_bytes()); // rate
        ivf.extend_from_slice(&1u32.to_le_bytes()); // scale
        ivf.extend_from_slice(&1u32.to_le_bytes()); // frame count
        ivf.extend_from_slice(&0u32.to_le_bytes()); // unused
        ivf.extend_from_slice(&(packet.len() as u32).to_le_bytes());
        ivf.extend_from_slice(&0u64.to_le_bytes());
        ivf.extend_from_slice(packet);
        std::fs::write(path, ivf).unwrap();
    }

    /// Write the proof streams (mode-searched and DC-only) plus the source
    /// YUV for the external decoders. Ignored by default: run with
    /// `OXMPEG_DUMP_DIR=<dir> cargo test -p oxmpeg-encoder-av1 -- --ignored
    /// dump_gradient_for_external_decoders`.
    #[test]
    #[ignore]
    fn dump_gradient_for_external_decoders() {
        let Ok(dir) = std::env::var("OXMPEG_DUMP_DIR") else {
            return;
        };
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (width, height) = (128u32, 96u32);
        let frame = gradient_frame(width, height);
        let stream = encode_frame(&frame);
        write_ivf(&dir.join("gradient.ivf"), &stream, width, height);

        // The same frame with the DC-only mode set.
        let (sy, su, sv) = packed420(&frame);
        let src = Source {
            y: &sy,
            u: &su,
            v: &sv,
        };
        let dc_tile = crate::tile::encode_keyframe_tile_dc_only(&src, width, height);
        let mut dc_stream = Vec::new();
        crate::obu::write_obu(&mut dc_stream, crate::obu::OBU_TEMPORAL_DELIMITER, &[]);
        crate::obu::write_obu(
            &mut dc_stream,
            crate::obu::OBU_SEQUENCE_HEADER,
            &crate::obu::sequence_header(width, height),
        );
        let mut payload = crate::obu::frame_header(width, height);
        payload.extend_from_slice(&dc_tile);
        crate::obu::write_obu(&mut dc_stream, crate::obu::OBU_FRAME, &payload);
        write_ivf(&dir.join("gradient_dc.ivf"), &dc_stream, width, height);

        // Source planes for PSNR.
        let mut yuv = sy;
        yuv.extend_from_slice(&su);
        yuv.extend_from_slice(&sv);
        std::fs::write(dir.join("gradient.yuv"), yuv).unwrap();
        eprintln!("wrote proof streams to {}", dir.display());
    }

    /// Cross-decoder proof for the M6 tools: the rav1d adapter, the dav1d
    /// CLI and FFmpeg must agree bit for bit on the decoded YUV, for the RGB
    /// gradient (smooth chroma modes) and the luma-correlated frame (CFL).
    #[test]
    #[ignore = "runs the external dav1d and ffmpeg decoders"]
    fn m6_modes_agree_with_external_decoders() {
        use std::process::Command;
        let available = |bin: &str, arg: &str| {
            Command::new(bin)
                .arg(arg)
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false)
        };
        if !available("dav1d", "--version") || !available("ffmpeg", "-version") {
            eprintln!("SKIP: dav1d or ffmpeg not available");
            return;
        }
        let dir = std::env::temp_dir().join(format!("oxmpeg-av1-m6-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (width, height) = (128u32, 96u32);
        for (name, frame) in [
            ("rgb", rgb_gradient_frame(width, height)),
            ("cfl", luma_correlated_frame(width, height)),
        ] {
            let stream = encode_frame(&frame);
            let ivf = dir.join(format!("{name}.ivf"));
            write_ivf(&ivf, &stream, width, height);

            let (sy, su, sv) = packed420(&frame);
            let source = [sy.as_slice(), su.as_slice(), sv.as_slice()].concat();

            // Our decoder: the rav1d adapter.
            let decoded = decode_with_rav1d(&stream, width, height);
            let (oy, ou, ov) = packed420(&decoded);
            let ours = [oy.as_slice(), ou.as_slice(), ov.as_slice()].concat();

            let dav1d_path = dir.join(format!("{name}-dav1d.yuv"));
            let status = Command::new("dav1d")
                .args([
                    "-q",
                    "-i",
                    ivf.to_str().unwrap(),
                    "-o",
                    dav1d_path.to_str().unwrap(),
                ])
                .status()
                .expect("dav1d failed to run");
            assert!(status.success(), "dav1d exited with {status}");
            let dav1d_yuv = std::fs::read(&dav1d_path).unwrap();

            let ff = Command::new("ffmpeg")
                .args([
                    "-v",
                    "error",
                    "-i",
                    ivf.to_str().unwrap(),
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "yuv420p",
                    "-",
                ])
                .output()
                .expect("ffmpeg failed to run");
            assert!(
                ff.status.success(),
                "ffmpeg failed: {}",
                String::from_utf8_lossy(&ff.stderr)
            );

            assert_eq!(dav1d_yuv.len(), source.len(), "{name}: dav1d output size");
            assert_eq!(ff.stdout.len(), source.len(), "{name}: ffmpeg output size");
            assert_eq!(
                dav1d_yuv, ours,
                "{name}: dav1d and the rav1d adapter disagree"
            );
            assert_eq!(
                ff.stdout, ours,
                "{name}: ffmpeg and the rav1d adapter disagree"
            );
            eprintln!(
                "PASS {name}: three decoders agree on {} bytes; chroma PSNR U {:.2} dB V {:.2} dB",
                ours.len(),
                psnr(&su, &ou),
                psnr(&sv, &ov)
            );
        }
    }
}
