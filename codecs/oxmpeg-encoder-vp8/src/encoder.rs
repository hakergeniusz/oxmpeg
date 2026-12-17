//! The `Encoder` implementation and its registry factory.
//!
//! Every frame is a VP8 keyframe: all macroblocks are intra 16x16 with DC
//! prediction for luma and chroma, and the quantised residual is coded with
//! the default token probabilities. The macroblock loop mirrors the decoder's
//! `decode_frame` (prediction, coefficient decode, inverse transform) and
//! reconstructs in a closed loop with the decoder's own prediction and IDCT
//! functions, so the encoder's reference is exactly what a decoder builds.

use std::collections::VecDeque;

use oxmpeg_codec::descriptor::{CodecCapabilities, CodecProperties};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder, EncoderDescriptor};
use oxmpeg_codec::registry::EncoderFactory;
use oxmpeg_codec_vp8::data::{
    PRED8X8C_PROB_INTRA, PRED8X8C_TREE, PRED16X16_PROB_INTRA, PRED16X16_TREE_INTRA, ZIGZAG_SCAN,
};
use oxmpeg_codec_vp8::header::initial_probabilities;
use oxmpeg_codec_vp8::idct;
use oxmpeg_codec_vp8::intra_pred::{check_intra_pred8x8, pred_block};
use oxmpeg_codec_vp8::recon::FrameBuffer;
use oxmpeg_codec_vp8::types::{DC_PRED8x8, QMat};
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::pixel_format::PixelFormat;

use crate::bool_encoder::BoolEncoder;
use crate::header::{SKIP_PROB, assemble_frame, dimensions_supported, write_header};
use crate::quant::{dequantize, qmat_for, quantize};
use crate::tokens::write_block;
use crate::transform::{fdct4x4, fwht4x4};

/// Default quantiser index when the `qp` option is absent.
const DEFAULT_QP: u8 = 32;

/// Read-only view of one source plane with edge extension.
struct PlaneView<'a> {
    data: &'a [u8],
    stride: usize,
    width: usize,
    height: usize,
}

impl PlaneView<'_> {
    /// Sample with the last row/column repeated outside the visible area, so
    /// partially covered edge macroblocks code a small residual.
    fn get(&self, x: usize, y: usize) -> u8 {
        let x = x.min(self.width.saturating_sub(1));
        let y = y.min(self.height.saturating_sub(1));
        self.data[y * self.stride + x]
    }
}

/// Validate one frame plane and borrow its rows.
fn plane_view<'a>(plane: &'a FramePlane, w: usize, h: usize) -> Result<PlaneView<'a>> {
    let data = plane.buffer.data();
    if w == 0
        || h == 0
        || plane.linesize < w
        || plane.offset > data.len()
        || plane.offset + (h - 1) * plane.linesize + w > data.len()
    {
        return Err(Error::InvalidArgument);
    }
    Ok(PlaneView {
        data: &data[plane.offset..],
        stride: plane.linesize,
        width: w,
        height: h,
    })
}

/// Native VP8 encoder.
///
/// M1 supports keyframes only: intra 16x16 DC prediction, a single
/// coefficient partition, no loop filter, no segmentation, default token
/// probabilities and a quantised 4x4 DCT + luma WHT residual. Input is
/// YUV 4:2:0.
pub struct Vp8Encoder {
    /// Frame width from the builder; 0 means "take it from the input frame".
    width: u32,
    /// Frame height from the builder; 0 means "take it from the input frame".
    height: u32,
    /// Base quantiser index (`yac_qi`), 0..=127.
    qp: u8,
    pending: VecDeque<Frame>,
    draining: bool,
}

impl Vp8Encoder {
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
        if qp > 127 {
            return Err(Error::InvalidArgument);
        }
        Ok(Self {
            width: builder.width,
            height: builder.height,
            qp,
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

    /// Encode one keyframe from `frame`, returning the frame bytes and the
    /// closed-loop reconstruction.
    fn encode_frame(&self, frame: &Frame) -> Result<(Vec<u8>, FrameBuffer)> {
        let (width, height) = self.geometry(frame)?;
        let video = frame.video().ok_or(Error::InvalidArgument)?;
        let (w, h) = (width as usize, height as usize);
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let planes = &video.planes;
        if planes.len() < 3 {
            return Err(Error::InvalidArgument);
        }
        let src_y = plane_view(&planes[0], w, h)?;
        let src_u = plane_view(&planes[1], cw, ch)?;
        let src_v = plane_view(&planes[2], cw, ch)?;

        let qmat = qmat_for(self.qp);
        let probs = initial_probabilities();

        let mut header = BoolEncoder::new();
        write_header(&mut header, self.qp);
        let mut coeff = BoolEncoder::new();

        let mut recon = FrameBuffer::new(w, h);
        let mb_w = w.div_ceil(16);
        let mb_h = h.div_ceil(16);
        let mut top_nnz = vec![[0u8; 9]; mb_w];

        for mb_y in 0..mb_h {
            let mut left_nnz = [0u8; 9];
            for mb_x in 0..mb_w {
                self.encode_mb(
                    mb_x,
                    mb_y,
                    &src_y,
                    &src_u,
                    &src_v,
                    &qmat,
                    &probs.token,
                    &mut header,
                    &mut coeff,
                    &mut recon,
                    &mut top_nnz,
                    &mut left_nnz,
                );
            }
        }

        Ok((
            assemble_frame(width, height, &header.finish(), &coeff.finish()),
            recon,
        ))
    }

    /// Code one macroblock: predict, transform, quantise, tokenise and
    /// reconstruct in place. Mirrors the decoder's per-MB path.
    #[allow(clippy::too_many_arguments)]
    fn encode_mb(
        &self,
        mb_x: usize,
        mb_y: usize,
        src_y: &PlaneView<'_>,
        src_u: &PlaneView<'_>,
        src_v: &PlaneView<'_>,
        qmat: &QMat,
        token_probs: &[[[[u8; 11]; 3]; 16]; 4],
        header: &mut BoolEncoder,
        coeff: &mut BoolEncoder,
        recon: &mut FrameBuffer,
        top_nnz: &mut [[u8; 9]],
        left_nnz: &mut [u8; 9],
    ) {
        let y_stride = recon.stride_y;
        let uv_stride = recon.stride_uv;
        let y_base = recon.base_y() + mb_y * 16 * y_stride + mb_x * 16;
        let uv_base = recon.base_uv() + mb_y * 8 * uv_stride + mb_x * 8;

        // --- Intra 16x16 DC prediction (luma and chroma), exactly as the
        // decoder's `intra_predict` for `mb.mode < MODE_I4x4`.
        let mode = check_intra_pred8x8(DC_PRED8x8, mb_x, mb_y);
        pred_block(&mut recon.y, y_base, y_stride, 16, mode, false);
        pred_block(&mut recon.u, uv_base, uv_stride, 8, mode, true);
        pred_block(&mut recon.v, uv_base, uv_stride, 8, mode, true);

        // --- Luma residual and forward DCT.
        let mut dct = [[[0i32; 16]; 4]; 4];
        for by in 0..4 {
            for bx in 0..4 {
                let mut block = [0i16; 16];
                for yy in 0..4 {
                    for xx in 0..4 {
                        let sx = mb_x * 16 + bx * 4 + xx;
                        let sy = mb_y * 16 + by * 4 + yy;
                        let p = recon.y[y_base + (by * 4 + yy) * y_stride + bx * 4 + xx];
                        block[yy * 4 + xx] = src_y.get(sx, sy) as i16 - p as i16;
                    }
                }
                dct[by][bx] = fdct4x4(&block);
            }
        }

        // --- Luma DC through the WHT (the separate Y2 block).
        let mut dc = [0i32; 16];
        for by in 0..4 {
            for bx in 0..4 {
                dc[4 * by + bx] = dct[by][bx][0];
            }
        }
        let y2 = fwht4x4(&dc);
        let mut y2q = [0i32; 16];
        for i in 0..16 {
            let q = qmat.luma_dc_qmul[usize::from(i != 0)];
            y2q[i] = quantize(y2[ZIGZAG_SCAN[i] as usize], q);
        }

        // --- Luma AC, in scan order (position 0 is the WHT DC).
        let mut acq = [[[0i32; 16]; 4]; 4];
        for by in 0..4 {
            for bx in 0..4 {
                for i in 1..16 {
                    let nat = ZIGZAG_SCAN[i] as usize;
                    acq[by][bx][i] = quantize(dct[by][bx][nat], qmat.luma_qmul[1]);
                }
            }
        }

        // --- Chroma residual: four 4x4 blocks per plane, DC coded in-block.
        let mut chroma_q = [[[[0i32; 16]; 2]; 2]; 2];
        for (ch, src) in [src_u, src_v].into_iter().enumerate() {
            for by in 0..2 {
                for bx in 0..2 {
                    let mut block = [0i16; 16];
                    for yy in 0..4 {
                        for xx in 0..4 {
                            let sx = mb_x * 8 + bx * 4 + xx;
                            let sy = mb_y * 8 + by * 4 + yy;
                            let p =
                                recon.u_or_v(ch)[uv_base + (by * 4 + yy) * uv_stride + bx * 4 + xx];
                            block[yy * 4 + xx] = src.get(sx, sy) as i16 - p as i16;
                        }
                    }
                    let d = fdct4x4(&block);
                    for i in 0..16 {
                        let q = qmat.chroma_qmul[usize::from(i != 0)];
                        chroma_q[ch][by][bx][i] = quantize(d[ZIGZAG_SCAN[i] as usize], q);
                    }
                }
            }
        }

        // --- Skip decision: no coded coefficient anywhere in the MB.
        let skip = y2q.iter().all(|&v| v == 0)
            && acq.iter().flatten().flatten().all(|&v| v == 0)
            && chroma_q
                .iter()
                .flatten()
                .flatten()
                .flatten()
                .all(|&v| v == 0);

        // --- Header bits: skip flag, luma DC mode, chroma DC mode.
        header.put(skip, SKIP_PROB);
        write_tree(header, &PRED16X16_TREE_INTRA, &PRED16X16_PROB_INTRA, 0);
        write_tree(header, &PRED8X8C_TREE, &PRED8X8C_PROB_INTRA, 0);

        let mut luma_nz = [[0usize; 4]; 4];
        let mut chroma_nz = [[[0usize; 2]; 2]; 2];
        let mut blocks = [[[0i16; 16]; 4]; 4];
        let mut block_dc = false;
        let mut y2_nnz = 0;

        if !skip {
            // --- Y2 tokens.
            let ctx = top_nnz[mb_x][8] as usize + left_nnz[8] as usize;
            y2_nnz = write_block(coeff, &token_probs[1], &y2q, 0, ctx);
            block_dc = y2_nnz != 0;
            top_nnz[mb_x][8] = u8::from(block_dc);
            left_nnz[8] = u8::from(block_dc);

            // --- Luma AC tokens.
            for by in 0..4 {
                for bx in 0..4 {
                    let ctx = left_nnz[by] as usize + top_nnz[mb_x][bx] as usize;
                    let nnz = write_block(coeff, &token_probs[0], &acq[by][bx], 1, ctx);
                    luma_nz[by][bx] = nnz + usize::from(block_dc);
                    top_nnz[mb_x][bx] = u8::from(nnz != 0);
                    left_nnz[by] = u8::from(nnz != 0);
                }
            }

            // --- Chroma tokens (U then V, 2x2 blocks each).
            for ch in 0..2 {
                for by in 0..2 {
                    for bx in 0..2 {
                        let li = 4 + ch + 2 * by;
                        let ti = 4 + ch + 2 * bx;
                        let ctx = left_nnz[li] as usize + top_nnz[mb_x][ti] as usize;
                        let nnz =
                            write_block(coeff, &token_probs[2], &chroma_q[ch][by][bx], 0, ctx);
                        chroma_nz[ch][by][bx] = nnz;
                        top_nnz[mb_x][ti] = u8::from(nnz != 0);
                        left_nnz[li] = u8::from(nnz != 0);
                    }
                }
            }
        } else {
            // FFmpeg's skip path clears only indices 0..8, and index 8 only
            // when this MB would not have had a separate DC block (mirrors
            // `decode_frame`; 16x16 DC always has one).
            left_nnz[0..8].fill(0);
            top_nnz[mb_x][0..8].fill(0);
            left_nnz[8] = 0;
            top_nnz[mb_x][8] = 0;
        }

        // --- Closed-loop reconstruction, in the decoder's order.
        if !skip {
            if block_dc {
                let mut dc_block = [0i16; 16];
                for i in 0..16 {
                    let q = qmat.luma_dc_qmul[usize::from(i != 0)];
                    dc_block[ZIGZAG_SCAN[i] as usize] = dequantize(y2q[i], q);
                }
                if y2_nnz == 1 {
                    idct::luma_dc_wht_dc(&mut blocks, &mut dc_block);
                } else {
                    idct::luma_dc_wht(&mut blocks, &mut dc_block);
                }
            }
            for by in 0..4 {
                for bx in 0..4 {
                    let mut block = [0i16; 16];
                    block[0] = blocks[by][bx][0];
                    for i in 1..16 {
                        let nat = ZIGZAG_SCAN[i] as usize;
                        block[nat] = dequantize(acq[by][bx][i], qmat.luma_qmul[1]);
                    }
                    let base = y_base + by * 4 * y_stride + bx * 4;
                    let nz = luma_nz[by][bx];
                    if nz == 1 {
                        idct::idct_dc_add(
                            &mut recon.y,
                            base % y_stride,
                            base / y_stride,
                            y_stride,
                            &mut block,
                        );
                    } else if nz > 1 {
                        idct::idct_add(
                            &mut recon.y,
                            base % y_stride,
                            base / y_stride,
                            y_stride,
                            &mut block,
                        );
                    }
                }
            }
            for ch in 0..2 {
                for by in 0..2 {
                    for bx in 0..2 {
                        let mut block = [0i16; 16];
                        for i in 0..16 {
                            block[ZIGZAG_SCAN[i] as usize] = dequantize(
                                chroma_q[ch][by][bx][i],
                                qmat.chroma_qmul[usize::from(i != 0)],
                            );
                        }
                        let nz = chroma_nz[ch][by][bx];
                        let base = uv_base + by * 4 * uv_stride + bx * 4;
                        if nz == 1 {
                            idct::idct_dc_add(
                                recon.u_or_v(ch),
                                base % uv_stride,
                                base / uv_stride,
                                uv_stride,
                                &mut block,
                            );
                        } else if nz > 1 {
                            idct::idct_add(
                                recon.u_or_v(ch),
                                base % uv_stride,
                                base / uv_stride,
                                uv_stride,
                                &mut block,
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Write a symbol through a VP8 binary tree (`vp89_rac_get_tree`'s inverse).
fn write_tree(c: &mut BoolEncoder, tree: &[[i8; 2]], probs: &[u8], symbol: i8) {
    let mut i = 0usize;
    loop {
        let branch = if contains(tree, tree[i][0], symbol) {
            0usize
        } else {
            debug_assert!(contains(tree, tree[i][1], symbol));
            1
        };
        c.put(branch == 1, probs[i]);
        let next = tree[i][branch];
        if next <= 0 {
            debug_assert_eq!(-next, symbol);
            return;
        }
        i = next as usize;
    }
}

/// Whether `node`'s subtree contains `symbol` (leaf entries are `-symbol`).
fn contains(tree: &[[i8; 2]], node: i8, symbol: i8) -> bool {
    if node <= 0 {
        return -node == symbol;
    }
    let node = node as usize;
    contains(tree, tree[node][0], symbol) || contains(tree, tree[node][1], symbol)
}

impl Encoder for Vp8Encoder {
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
        let (data, _recon) = self.encode_frame(&frame)?;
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

/// Registry entry for the native VP8 encoder.
struct Vp8EncoderFactory;

impl EncoderFactory for Vp8EncoderFactory {
    fn descriptor(&self) -> &EncoderDescriptor {
        static DESC: EncoderDescriptor = EncoderDescriptor {
            codec_id: CodecId::Vp8,
            name: "vp8",
            long_name: "VP8 encoder (native)",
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
        Ok(Box::new(Vp8Encoder::new(&builder)?))
    }
}

inventory::submit!(&Vp8EncoderFactory as &dyn EncoderFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_codec::decoder::{CodecParameters, Decoder as _};
    use oxmpeg_codec_vp8::decoder::Vp8Decoder;
    use oxmpeg_core::buffer::Buffer;
    use oxmpeg_core::frame::FramePlane;

    /// A frame with a different deterministic pattern per plane.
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

    /// Encode one keyframe and require the decoder's output to equal the
    /// encoder's closed-loop reconstruction, pixel for pixel.
    fn check_closed_loop(width: u32, height: u32, qp: u8) {
        let mut builder = EncoderBuilder::new(CodecId::Vp8, MediaType::Video);
        builder.width = width;
        builder.height = height;
        builder.pixel_format = PixelFormat::Yuv420p;
        builder.options.set("qp", qp.to_string());
        let enc = Vp8Encoder::new(&builder).unwrap();

        let frame = test_frame(width, height);
        let (data, recon) = enc.encode_frame(&frame).unwrap();

        let params = CodecParameters::new(CodecId::Vp8, MediaType::Video);
        let mut dec = Vp8Decoder::new(params).unwrap();
        let mut packet = Packet::from_slice(&data);
        packet.pts = 0;
        dec.send_packet(Some(&packet)).unwrap();
        dec.send_packet(None).unwrap();
        let decoded = dec.receive_frame().unwrap();

        let video = decoded.video().unwrap();
        assert_eq!((video.width, video.height), (width, height));
        let (w, h) = (width as usize, height as usize);
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        for (index, pw, ph) in [(0usize, w, h), (1, cw, ch), (2, cw, ch)] {
            let plane = &video.planes[index];
            let (data, stride, base) = match index {
                0 => (&recon.y, recon.stride_y, recon.base_y()),
                1 => (&recon.u, recon.stride_uv, recon.base_uv()),
                _ => (&recon.v, recon.stride_uv, recon.base_uv()),
            };
            for row in 0..ph {
                for x in 0..pw {
                    let dec = plane.buffer.data()[plane.offset + row * plane.linesize + x];
                    let enc = data[base + row * stride + x];
                    assert_eq!(
                        dec, enc,
                        "{width}x{height} qp {qp} plane {index} mismatch at ({x}, {row})"
                    );
                }
            }
        }
    }

    #[test]
    fn keyframe_closed_loop_matches_decoder() {
        check_closed_loop(320, 240, 32);
    }

    #[test]
    fn keyframe_closed_loop_odd_size() {
        check_closed_loop(33, 17, 32);
    }

    #[test]
    fn keyframe_closed_loop_extreme_quantisers() {
        // qp 0 is near-lossless, 127 is the coarsest step.
        check_closed_loop(64, 48, 0);
        check_closed_loop(64, 48, 127);
    }
}
