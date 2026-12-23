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

use oxmpeg_codec_vp9::data::DEFAULT_COEF_PROBS;
use oxmpeg_codec_vp9::header::default_prob_context;
use oxmpeg_codec_vp9::prob::{CoefProbArray, adapt_probs};
use oxmpeg_codec_vp9::refs::MvRefPair;
use oxmpeg_codec_vp9::types::{CompPredMode, ProbContext};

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
    /// Superblock size in pixels for the partition search: 64 (the VP9
    /// bitstream's fixed superblock) or 32, which forces the 64x64 root to
    /// split once so every coded block lives in a 32x32 quadrant. The tile
    /// geometry stays 64x64 either way; this only constrains the tree.
    sb_size: u32,
    /// Distortion-per-bit weighting mode for the RD searches: 1 = libvpx
    /// qindex formula scaled to SSE units (default), 0 = legacy (`0.85 * ac_quant^2`).
    rd_lambda: u64,
    /// Whether the partition planner scores each candidate with the exact RD
    /// block search (1) or the cheap prediction-SSE ranking (0, default).
    part_rd: u64,
    /// Whether frames after the first may be coded as inter P-frames. Off
    /// forces every frame to be an intra keyframe (the M4 behaviour).
    inter: bool,
    /// Whether probability adaptation is enabled (`refresh_frame_context`).
    adapt: bool,
    /// Long-term GOLDEN reference (slot 1), refreshed every
    /// `golden_interval` frames.
    golden: Option<ReconFrame>,
    /// Frames between GOLDEN refreshes; 0 disables GOLDEN entirely (it is
    /// never searched, signalled or refreshed).
    golden_interval: usize,
    /// Frames coded since the GOLDEN reference was last refreshed.
    frames_since_golden: usize,
    /// Saved probability context for frame_context_idx 0, the context the
    /// decoder carries from frame to frame.
    prob_ctx: ProbContext,
    /// Saved coefficient probability context.
    coef_ctx: CoefProbArray,
    /// Whether the previous frame was a keyframe (selects the adaptation
    /// update factor, FFmpeg vp9prob.c:48).
    last_was_keyframe: bool,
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
        let rd_lambda = builder
            .options
            .get_i64("rd_lambda")
            .unwrap_or(1)
            .clamp(0, 1) as u64;
        // Measured on two FATE clips at two QPs, forcing the root split
        // improved BD-rate by 3.6-6.2% (and won at every point), so 32 is the
        // default; 64 restores the unconstrained 64x64 root search.
        let sb_size = match builder.options.get_i64("sb_size").unwrap_or(32) {
            32 => 32,
            64 => 64,
            _ => return Err(Error::InvalidArgument),
        };
        let part_rd = builder.options.get_i64("part_rd").unwrap_or(0).clamp(0, 1) as u64;
        let inter = builder.options.get_i64("inter").unwrap_or(1) != 0;
        let adapt = builder.options.get_i64("adapt").unwrap_or(1) != 0;
        let golden_interval = builder
            .options
            .get_i64("golden_interval")
            .unwrap_or(8)
            .clamp(0, 1000) as usize;
        Ok(Self {
            width: builder.width,
            height: builder.height,
            qp,
            tx_select,
            tx_lambda_pct,
            sb_size,
            rd_lambda,
            part_rd,
            inter,
            adapt,
            golden: None,
            golden_interval,
            frames_since_golden: 0,
            prob_ctx: default_prob_context(),
            coef_ctx: DEFAULT_COEF_PROBS,
            last_was_keyframe: false,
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
        let is_key = reference.is_none();
        // A keyframe resets every saved probability context to the defaults
        // (FFmpeg vp9.c:891-902).
        if is_key {
            self.prob_ctx = default_prob_context();
            self.coef_ctx = DEFAULT_COEF_PROBS;
        }
        // Reference slots used by this frame: LAST is slot 0, GOLDEN slot 1
        // (ALTREF is never used and points at LAST). `golden_interval = 0`
        // disables GOLDEN entirely: the slot is neither searched nor
        // refreshed. Otherwise the golden reference is refreshed every
        // `golden_interval` frames, so the refresh flag is decided up front.
        let golden_enabled = self.golden_interval > 0;
        let golden_available = golden_enabled && !is_key && self.golden.is_some();
        let ref_idx = [0u8, if golden_available { 1 } else { 0 }, 0];
        let refresh_golden =
            !is_key && golden_enabled && self.frames_since_golden + 1 >= self.golden_interval;
        let refresh_flags = if refresh_golden { 0x03u8 } else { 0x01 };
        let golden = if golden_available {
            self.golden.as_ref()
        } else {
            None
        };
        let (mut data, tile) = match &reference {
            None => {
                let compressed = write_compressed_header(self.tx_select);
                let tile = write_tile(
                    width,
                    height,
                    self.qp,
                    &src,
                    self.tx_select,
                    self.tx_lambda_pct,
                    self.sb_size,
                    self.rd_lambda,
                    self.part_rd,
                    None,
                    &self.prob_ctx,
                    &self.coef_ctx,
                );
                let mut data = write_uncompressed_header(
                    width,
                    height,
                    compressed.len() as u16,
                    self.qp,
                    tile.filter_level,
                    self.adapt,
                );
                data.extend_from_slice(&compressed);
                data.extend_from_slice(&tile.data);
                (data, tile)
            }
            Some(reference) => {
                let inter = InterFrame {
                    reference,
                    golden,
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
                    self.sb_size,
                    self.rd_lambda,
                    self.part_rd,
                    Some(&inter),
                    &self.prob_ctx,
                    &self.coef_ctx,
                );
                let mut data = write_uncompressed_header_inter(
                    width,
                    height,
                    compressed.len() as u16,
                    self.qp,
                    tile.filter_level,
                    HIGH_PRECISION_MV,
                    self.adapt,
                    refresh_flags,
                    ref_idx,
                );
                data.extend_from_slice(&compressed);
                data.extend_from_slice(&tile.data);
                (data, tile)
            }
        };
        // Adapt the saved context from this frame's symbol counts, exactly as
        // the decoder will (FFmpeg vp9.c:1833 / vp9prob.c). The header sent no
        // probability updates, so the saved context is the frame's context.
        if self.adapt {
            adapt_probs(
                &mut self.prob_ctx,
                &mut self.coef_ctx,
                &tile.counts,
                is_key,
                self.last_was_keyframe,
                HIGH_PRECISION_MV,
                false, // interpolation filter is fixed, not switchable
                self.tx_select,
                CompPredMode::SingleRef,
            );
        }
        self.last_was_keyframe = is_key;
        // Keep the GOLDEN reference in sync with the reference slots: a
        // keyframe refreshes every slot, and inter frames refresh it every
        // `golden_interval` frames. With `golden_interval = 0` GOLDEN is
        // disabled, so the slot stays unpopulated and the counter frozen.
        if is_key || refresh_golden {
            self.golden = if golden_enabled {
                Some(tile.recon.clone())
            } else {
                None
            };
            self.frames_since_golden = 0;
        } else if golden_enabled {
            self.frames_since_golden += 1;
        }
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

    /// Compare the decoder's output frame against the encoder's closed-loop
    /// reconstruction, plane by plane.
    fn assert_recon_matches(decoded: &Frame, recon: &ReconFrame, width: u32, height: u32) {
        let video = decoded.video().unwrap();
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

    /// Encode a frame chain and check every frame's closed-loop
    /// reconstruction against the decoder's output for the emitted bitstream.
    /// With adaptation enabled, one diverged probability count desynchronises
    /// the arithmetic decoder on the next frame, so this doubles as the
    /// adaptation test.
    fn check_stream_closed_loop(width: u32, height: u32, qp: u8, frames: usize, adapt: bool) {
        check_stream_closed_loop_opts(width, height, qp, frames, adapt, 64);
    }

    fn check_stream_closed_loop_opts(
        width: u32,
        height: u32,
        qp: u8,
        frames: usize,
        adapt: bool,
        sb_size: u32,
    ) {
        let mut builder = EncoderBuilder::new(CodecId::Vp9, MediaType::Video);
        builder.width = width;
        builder.height = height;
        builder.pixel_format = PixelFormat::Yuv420p;
        builder.options.set("qp", qp.to_string());
        builder.options.set("adapt", u8::from(adapt).to_string());
        builder.options.set("sb_size", sb_size.to_string());
        let mut enc = Vp9Encoder::new(&builder).unwrap();

        let params = CodecParameters::new(CodecId::Vp9, MediaType::Video);
        let mut dec = Vp9Decoder::new(params).unwrap();

        for index in 0..frames {
            let frame = shifted_frame(width, height, index % 7);
            enc.send_frame(Some(&frame)).unwrap();
            let packet = enc.receive_packet().unwrap();
            let expected_key = if index == 0 {
                PacketFlags::KEY
            } else {
                PacketFlags::empty()
            };
            assert_eq!(
                packet.flags & PacketFlags::KEY,
                expected_key,
                "frame {index}"
            );

            dec.send_packet(Some(&packet)).unwrap();
            dec.send_packet(None).unwrap();
            let decoded = dec.receive_frame().unwrap();
            let recon = enc.reference.as_ref().expect("reference after each frame");
            assert_recon_matches(&decoded, recon, width, height);
        }
    }

    #[test]
    fn inter_frame_closed_loop_matches_decoder() {
        check_stream_closed_loop(320, 240, 60, 2, false);
    }

    /// Odd dimensions exercise the frame-edge partition and clipping rules.
    #[test]
    fn inter_frame_closed_loop_odd_size() {
        check_stream_closed_loop(65, 65, 90, 2, false);
    }

    /// Adaptation on: the saved probability context evolves frame to frame.
    #[test]
    fn inter_frame_chain_with_adaptation_matches_decoder() {
        check_stream_closed_loop(320, 240, 60, 6, true);
    }

    #[test]
    fn inter_frame_chain_odd_size_with_adaptation_matches_decoder() {
        check_stream_closed_loop(65, 65, 90, 4, true);
    }

    /// `sb_size = 32` forces the 64x64 root to split; the stream still decodes
    /// to the closed-loop reconstruction. Any other size is rejected.
    #[test]
    fn sb_size_32_closed_loop_and_invalid_rejected() {
        check_stream_closed_loop_opts(320, 240, 60, 3, true, 32);
        let mut builder = EncoderBuilder::new(CodecId::Vp9, MediaType::Video);
        builder.width = 64;
        builder.height = 64;
        builder.pixel_format = PixelFormat::Yuv420p;
        builder.options.set("sb_size", "16");
        assert!(matches!(
            Vp9Encoder::new(&builder),
            Err(Error::InvalidArgument)
        ));
    }

    /// `golden_interval = 0` disables GOLDEN: the slot is never populated,
    /// not even by the keyframe that refreshes every reference slot.
    #[test]
    fn golden_interval_zero_leaves_golden_empty() {
        let mut builder = EncoderBuilder::new(CodecId::Vp9, MediaType::Video);
        builder.width = 64;
        builder.height = 64;
        builder.pixel_format = PixelFormat::Yuv420p;
        builder.options.set("golden_interval", "0");
        let mut enc = Vp9Encoder::new(&builder).unwrap();
        for index in 0..3 {
            let frame = shifted_frame(64, 64, index % 7);
            enc.send_frame(Some(&frame)).unwrap();
            enc.receive_packet().unwrap();
            assert!(enc.golden.is_none(), "GOLDEN populated after frame {index}");
        }
    }
}
