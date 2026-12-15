//! The `Encoder` implementation and its registry factory.

use std::collections::VecDeque;

use oxmpeg_codec::descriptor::{CodecCapabilities, CodecProperties};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder, EncoderDescriptor};
use oxmpeg_codec::registry::EncoderFactory;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::pixel_format::PixelFormat;

use oxmpeg_codec_vp9::refs::MvRefPair;

use crate::header::{
    write_compressed_header, write_compressed_header_inter, write_uncompressed_header,
    write_uncompressed_header_inter,
};
use crate::residual::{ReconFrame, SourceFrame};
use crate::tile::{InterFrame, write_tile};

/// Default `base_q_idx` when the `qp` option is absent (the M0 value).
const DEFAULT_QP: u8 = 60;

/// Whether MVs are coded at 1/8-pel precision. The encoder's MV search uses
/// the full eighth-pel grid, so the hp bit is always available.
const HIGH_PRECISION_MV: bool = true;

/// Native VP9 encoder.
///
/// The first input frame is an intra keyframe; every later frame is an inter
/// P-frame predicting from the previous reconstruction (single LAST
/// reference, ZEROMV / NEARESTMV / NEWMV with a searched MV, intra blocks
/// still allowed by the RD choice). Each frame is a single tile of 64x64
/// superblocks with a searched partition tree, searched intra modes (all ten
/// bitstream modes), per-block RD transform-size search and a quantised
/// residual.
pub struct Vp9Encoder {
    /// Frame width from the builder; 0 means "take it from the input frame".
    width: u32,
    /// Frame height from the builder; 0 means "take it from the input frame".
    height: u32,
    /// Base quantiser index (`base_q_idx`), 1..=255.
    qp: u8,
    /// Whether the per-block RD search may pick 8x8 transforms
    /// (`tx_mode = TX_MODE_SELECT`). Off forces 4x4 only.
    tx_select: bool,
    /// Lambda scale (percent) for the transform-size part of the RD search.
    tx_lambda_pct: u32,
    /// Whether frames after the first may be coded as inter P-frames. Off
    /// forces every frame to be an intra keyframe (the M4 behaviour).
    inter: bool,
    pending: VecDeque<Frame>,
    draining: bool,
    /// Filtered reconstruction of the last coded frame (the LAST reference).
    reference: Option<ReconFrame>,
    /// Last frame's MV grid, the temporal predictor for the next frame.
    prev_mv_grid: Option<Vec<MvRefPair>>,
    /// Column count of `prev_mv_grid` in 4x4 units.
    prev_cols_4x4: usize,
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
        let qp = match builder.options.get_i64("qp") {
            None => DEFAULT_QP,
            Some(v) => u8::try_from(v).map_err(|_| Error::InvalidArgument)?,
        };
        // base_q_idx 0 selects lossless, which uses a different header layout
        // and the WHT inverse transform; not supported yet.
        if qp == 0 {
            return Err(Error::InvalidArgument);
        }
        let tx_select = builder.options.get_i64("tx_select").unwrap_or(1) != 0;
        let tx_lambda_pct = builder
            .options
            .get_i64("tx_lambda_pct")
            .unwrap_or(100)
            .clamp(0, 10000) as u32;
        let inter = builder.options.get_i64("inter").unwrap_or(1) != 0;
        Ok(Self {
            width: builder.width,
            height: builder.height,
            qp,
            tx_select,
            tx_lambda_pct,
            inter,
            pending: VecDeque::new(),
            draining: false,
            reference: None,
            prev_mv_grid: None,
            prev_cols_4x4: 0,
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

    /// Borrow the frame's three planes as tight source rows.
    fn source<'a>(&self, frame: &'a Frame, width: u32, height: u32) -> Result<SourceFrame<'a>> {
        let video = frame.video().ok_or(Error::InvalidArgument)?;
        let y = video.planes.first().ok_or(Error::InvalidArgument)?;
        let u = video.planes.get(1).ok_or(Error::InvalidArgument)?;
        let v = video.planes.get(2).ok_or(Error::InvalidArgument)?;
        let uv_w = (width as usize).div_ceil(2);
        let uv_h = (height as usize).div_ceil(2);
        let check = |plane: &FramePlane, w: usize, h: usize| -> Result<()> {
            let data = plane.buffer.data();
            if plane.linesize < w
                || plane.offset > data.len()
                || plane.offset + (h - 1) * plane.linesize + w > data.len()
            {
                return Err(Error::InvalidArgument);
            }
            Ok(())
        };
        check(y, width as usize, height as usize)?;
        check(u, uv_w, uv_h)?;
        check(v, uv_w, uv_h)?;
        Ok(SourceFrame {
            y: &y.buffer.data()[y.offset..],
            u: &u.buffer.data()[u.offset..],
            v: &v.buffer.data()[v.offset..],
            y_stride: y.linesize,
            u_stride: u.linesize,
            v_stride: v.linesize,
            width: width as usize,
            height: height as usize,
            uv_width: uv_w,
            uv_height: uv_h,
        })
    }

    /// Code one frame: the first is an intra keyframe, every later one an
    /// inter frame predicting from the previous reconstruction.
    ///
    /// Returns the frame bytes and whether the frame is a keyframe.
    fn encode_frame(&mut self, frame: &Frame) -> Result<(Vec<u8>, bool)> {
        let (width, height) = self.geometry(frame)?;
        let src = self.source(frame, width, height)?;
        let reference = if self.inter {
            self.reference.take()
        } else {
            None
        };
        let (mut data, tile, is_key) = match &reference {
            None => {
                let compressed = write_compressed_header(self.tx_select);
                let tile = write_tile(
                    width,
                    height,
                    self.qp,
                    &src,
                    self.tx_select,
                    self.tx_lambda_pct,
                    None,
                );
                let mut data = write_uncompressed_header(
                    width,
                    height,
                    compressed.len() as u16,
                    self.qp,
                    tile.filter_level,
                );
                data.extend_from_slice(&compressed);
                data.extend_from_slice(&tile.data);
                (data, tile, true)
            }
            Some(reference) => {
                let inter = InterFrame {
                    reference,
                    prev_mv_grid: self.prev_mv_grid.as_deref(),
                    prev_cols_4x4: self.prev_cols_4x4,
                };
                let compressed = write_compressed_header_inter(self.tx_select, HIGH_PRECISION_MV);
                let tile = write_tile(
                    width,
                    height,
                    self.qp,
                    &src,
                    self.tx_select,
                    self.tx_lambda_pct,
                    Some(&inter),
                );
                let mut data = write_uncompressed_header_inter(
                    width,
                    height,
                    compressed.len() as u16,
                    self.qp,
                    tile.filter_level,
                    HIGH_PRECISION_MV,
                );
                data.extend_from_slice(&compressed);
                data.extend_from_slice(&tile.data);
                (data, tile, false)
            }
        };
        // A frame whose last byte is in 0xc0..=0xff is read as a VP9
        // superframe marker plus index by decoders (libvpx, FFmpeg), which
        // then reject the frame. One zero padding byte keeps it out of the
        // marker range and is ignored as trailing data.
        if data.last().is_some_and(|&b| b & 0xe0 == 0xc0) {
            data.push(0);
        }
        self.prev_mv_grid = Some(tile.mv_grid);
        self.prev_cols_4x4 = width.div_ceil(8) as usize * 2;
        self.reference = Some(tile.recon);
        Ok((data, is_key))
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
        let (data, is_key) = self.encode_frame(&frame)?;
        let mut packet = Packet::from_slice(&data);
        packet.pts = frame.pts;
        packet.dts = frame.pts;
        packet.duration = frame.duration;
        packet.flags = if is_key {
            PacketFlags::KEY
        } else {
            PacketFlags::empty()
        };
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

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_codec::decoder::{CodecParameters, Decoder as _};
    use oxmpeg_codec_vp9::decoder::Vp9Decoder;
    use oxmpeg_core::buffer::Buffer;

    /// Gradient frame shifted `shift` pixels right (edge-replicated), so the
    /// second frame has real motion for the MV search to find.
    fn shifted_frame(width: u32, height: u32, shift: usize) -> Frame {
        let mut frame = Frame::new_video(width, height, PixelFormat::Yuv420p);
        let video = frame.video_mut().unwrap();
        let cw = width.div_ceil(2);
        let ch = height.div_ceil(2);
        for (w, h) in [(width, height), (cw, ch), (cw, ch)] {
            let mut data = Vec::with_capacity((w * h) as usize);
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let sx = (x + shift).min(w as usize - 1);
                    data.push(((sx + y) & 0xff) as u8);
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

    /// Encode two frames and check that the P-frame's closed-loop
    /// reconstruction equals the decoder's output for the bitstream.
    fn check_inter_closed_loop(width: u32, height: u32, qp: u8) {
        let mut builder = EncoderBuilder::new(CodecId::Vp9, MediaType::Video);
        builder.width = width;
        builder.height = height;
        builder.pixel_format = PixelFormat::Yuv420p;
        builder.options.set("qp", qp.to_string());
        let mut enc = Vp9Encoder::new(&builder).unwrap();

        let frames = [
            shifted_frame(width, height, 0),
            shifted_frame(width, height, 2),
        ];
        let mut packets = Vec::new();
        for frame in &frames {
            enc.send_frame(Some(frame)).unwrap();
            packets.push(enc.receive_packet().unwrap());
        }
        assert_eq!(packets[0].flags & PacketFlags::KEY, PacketFlags::KEY);
        assert_eq!(packets[1].flags & PacketFlags::KEY, PacketFlags::empty());

        let params = CodecParameters::new(CodecId::Vp9, MediaType::Video);
        let mut dec = Vp9Decoder::new(params).unwrap();
        let mut decoded = Vec::new();
        for packet in &packets {
            dec.send_packet(Some(packet)).unwrap();
            dec.send_packet(None).unwrap();
            decoded.push(dec.receive_frame().unwrap());
        }

        // The encoder's reference after the P frame is its closed-loop recon.
        let recon = enc.reference.as_ref().expect("reference after two frames");
        let video = decoded[1].video().unwrap();
        let uv_w = (width as usize).div_ceil(2);
        let uv_h = (height as usize).div_ceil(2);
        for (index, pw, ph) in [
            (0usize, width as usize, height as usize),
            (1, uv_w, uv_h),
            (2, uv_w, uv_h),
        ] {
            let plane = &video.planes[index];
            let (data, stride) = match index {
                0 => (&recon.y.data, recon.y.stride),
                1 => (&recon.u.data, recon.u.stride),
                _ => (&recon.v.data, recon.v.stride),
            };
            for row in 0..ph {
                for x in 0..pw {
                    let dec = plane.buffer.data()[plane.offset + row * plane.linesize + x];
                    let enc = data[row * stride + x];
                    assert_eq!(
                        dec, enc,
                        "{width}x{height} plane {index} mismatch at ({x}, {row})"
                    );
                }
            }
        }
    }

    #[test]
    fn inter_frame_closed_loop_matches_decoder() {
        check_inter_closed_loop(320, 240, 60);
    }

    /// Odd dimensions exercise the frame-edge partition and clipping rules.
    #[test]
    fn inter_frame_closed_loop_odd_size() {
        check_inter_closed_loop(65, 65, 90);
    }
}
