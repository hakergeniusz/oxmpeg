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

use crate::header::{write_compressed_header, write_uncompressed_header};
use crate::residual::SourceFrame;
use crate::tile::write_tile;

/// Default `base_q_idx` when the `qp` option is absent (the M0 value).
const DEFAULT_QP: u8 = 60;

/// Native VP9 encoder.
///
/// Produces one intra keyframe per input frame: a single tile of 64x64
/// superblocks with 4x4 transforms, a searched partition tree, searched luma
/// and chroma intra modes (all ten bitstream modes) and a quantised residual.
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
        Ok(Self {
            width: builder.width,
            height: builder.height,
            qp,
            tx_select,
            tx_lambda_pct,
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

    /// Code one keyframe: uncompressed header, compressed header, tile data.
    fn encode_keyframe(&self, frame: &Frame) -> Result<Vec<u8>> {
        let (width, height) = self.geometry(frame)?;
        let src = self.source(frame, width, height)?;
        let compressed = write_compressed_header(self.tx_select);
        let tile = write_tile(
            width,
            height,
            self.qp,
            &src,
            self.tx_select,
            self.tx_lambda_pct,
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
        // A frame whose last byte is in 0xc0..=0xff is read as a VP9
        // superframe marker plus index by decoders (libvpx, FFmpeg), which
        // then reject the frame. One zero padding byte keeps it out of the
        // marker range and is ignored as trailing data.
        if data.last().is_some_and(|&b| b & 0xe0 == 0xc0) {
            data.push(0);
        }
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
