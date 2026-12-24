//! MPEG-2 video encoder.
//!
//! FFmpeg reference: `libavcodec/mpeg12enc.c` (headers, macroblock and block
//! entropy coding) with the encode loop, DCT/quantisation and motion
//! compensation from `libavcodec/mpegvideo_enc.c`, `motion_est.c` and
//! `mpegvideo_motion.c` (all LGPL-2.1-or-later).
//!
//! Scope (M1/M2):
//! - MPEG-2 (not MPEG-1) elementary streams: sequence header + extension,
//!   GOP header, picture header + coding extension, one slice per
//!   macroblock row.
//! - `yuv420p` and `yuv422p` input, frame pictures, progressive sequence,
//!   frame-predicted frame DCT (`frame_pred_frame_dct = 1`).
//! - I and P pictures (no B pictures, `M = 1`): P macroblocks are either
//!   skipped, frame-predicted with one motion vector (half-pel), or coded
//!   intra when the intra cost wins.
//! - Fixed quantiser (`qscale` option) or a simple per-frame CBR feedback
//!   controller driven by `bit_rate`.
//! - Intra quantiser matrix is the MPEG-1 default, transmitted in the
//!   sequence header; non-intra matrix is flat 16.

use std::collections::VecDeque;

use oxmpeg_codec::descriptor::{CodecCapabilities, CodecProperties};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder, EncoderDescriptor};
use oxmpeg_codec::registry::EncoderFactory;
use oxmpeg_codec_mpeg12::idct;
use oxmpeg_codec_mpegvideo::tables::{
    MPEG1_DEFAULT_INTRA_MATRIX, MPEG1_DEFAULT_NON_INTRA_MATRIX, MPEG12_FRAME_RATE, ZIGZAG_DIRECT,
};
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::Frame;
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::pixel_format::PixelFormat;
use oxmpeg_core::rational::Rational;

use crate::bitwriter::BitWriter;
use crate::dct::{self, QuantCtx};
use crate::me::{estimate_motion, intra_ssd, mc_block};
use crate::picture::{YuvPicture, coded_dims};
use crate::vlc_encode::{self, EncTables};

/// Supported pixel formats.
pub const SUPPORTED_PIXEL_FORMATS: &[PixelFormat] = &[PixelFormat::Yuv420p, PixelFormat::Yuv422p];

const SEQ_START_CODE: u32 = 0x0000_01b3;
const EXT_START_CODE: u32 = 0x0000_01b5;
const GOP_START_CODE: u32 = 0x0000_01b8;
const PICTURE_START_CODE: u32 = 0x0000_0100;
const SLICE_MIN_START_CODE: u32 = 0x0000_0101;

const PICT_I: u32 = 1;
const PICT_P: u32 = 2;

/// Motion vector `f_code`: 7 gives the widest range the syntax allows
/// without extra motion_vector range extension, matching FFmpeg's MPEG-2
/// encoder default.
const F_CODE: i32 = 7;

/// Encoder configuration derived from the builder.
#[derive(Debug, Clone)]
pub struct EncoderConfig {
    pub width: usize,
    pub height: usize,
    pub mb_width: usize,
    pub mb_height: usize,
    /// 1 = 4:2:0, 2 = 4:2:2.
    pub chroma_format: u8,
    pub chroma_y_shift: bool,
    pub fps: Rational,
    pub bit_rate: i64,
    pub gop_size: usize,
    /// Fixed quantiser, or `None` for the bit-rate feedback controller.
    pub qscale: Option<i32>,
    pub intra_dc_precision: u8,
}

impl EncoderConfig {
    fn from_builder(b: &EncoderBuilder) -> Result<Self> {
        let width = b.width as usize;
        let height = b.height as usize;
        // The sequence header codes 12 bits plus a 2-bit extension for each
        // dimension, so 16383 is the largest representable size.
        if !(16..=16383).contains(&width) || !(16..=16383).contains(&height) {
            return Err(Error::InvalidArgument);
        }
        let (chroma_format, chroma_y_shift) = match b.pixel_format {
            PixelFormat::Yuv420p | PixelFormat::Yuvj420p => (1u8, true),
            PixelFormat::Yuv422p | PixelFormat::Yuvj422p => (2u8, false),
            _ => return Err(Error::InvalidArgument),
        };
        let (cw, ch) = coded_dims(width, height);
        let fps = if b.time_base.num > 0 && b.time_base.den > 0 {
            Rational::new(b.time_base.den, b.time_base.num)
        } else {
            Rational::new(25, 1)
        };
        let qscale = parse_opt(&b.options, &["qscale", "q", "qp"]).map(|v| v.clamp(1, 31) as i32);
        let gop_size = parse_opt(&b.options, &["gop_size", "g"])
            .map(|v| v.max(1) as usize)
            .unwrap_or(12);
        let intra_dc_precision = parse_opt(&b.options, &["intra_dc_precision", "dc"])
            .map(|v| v.clamp(0, 3) as u8)
            .unwrap_or(0);
        Ok(Self {
            width,
            height,
            mb_width: cw / 16,
            mb_height: ch / 16,
            chroma_format,
            chroma_y_shift,
            fps,
            bit_rate: b.bit_rate,
            gop_size,
            qscale,
            intra_dc_precision,
        })
    }

    /// Index into the MPEG-2 frame-rate table, or 3 (25 fps) as fallback.
    fn frame_rate_index(&self) -> u32 {
        MPEG12_FRAME_RATE
            .iter()
            .position(|&(num, den)| {
                i64::from(self.fps.num) * i64::from(den) == i64::from(self.fps.den) * i64::from(num)
                    && num != 0
            })
            .map(|i| i as u32)
            .unwrap_or(3)
    }

    fn frame_rate(&self) -> Rational {
        let (num, den) = MPEG12_FRAME_RATE[self.frame_rate_index() as usize];
        Rational::new(i32::from(num), i32::from(den))
    }
}

fn parse_opt(options: &oxmpeg_codec::options::CodecOptions, keys: &[&str]) -> Option<i64> {
    keys.iter()
        .find_map(|k| options.get(k))
        .and_then(|v| v.trim().parse::<i64>().ok())
}

/// Per-slice entropy state (FFmpeg `MPVEncContext` fields that reset at a
/// slice boundary).
struct SliceState {
    last_dc: [i32; 3],
    last_mv: [i32; 2],
    skip_run: i32,
}

/// MPEG-2 video encoder state.
pub struct Mpeg12Encoder {
    cfg: EncoderConfig,
    tables: EncTables,
    pending: VecDeque<Frame>,
    draining: bool,
    frame_count: usize,
    /// Reconstructed reference picture (previous frame).
    recon: YuvPicture,
    /// Scratch picture for the frame currently being coded.
    cur: YuvPicture,
    /// Current quantiser scale (`qscale` option or rate-control output).
    qscale: i32,
}

impl Mpeg12Encoder {
    pub fn new(b: &EncoderBuilder) -> Result<Self> {
        let cfg = EncoderConfig::from_builder(b)?;
        let qscale = cfg.qscale.unwrap_or(4);
        let (w, h) = (cfg.mb_width * 16, cfg.mb_height * 16);
        let y_shift = cfg.chroma_y_shift;
        Ok(Self {
            cfg,
            tables: EncTables::new(),
            pending: VecDeque::new(),
            draining: false,
            frame_count: 0,
            recon: YuvPicture::new(w, h, y_shift),
            cur: YuvPicture::new(w, h, y_shift),
            qscale,
        })
    }

    /// The picture reconstructed from the most recently encoded frame.
    ///
    /// Exposed for quality diagnostics and tests; the encoder itself only
    /// uses it as the motion-compensation reference for the next frame.
    pub fn reconstructed(&self) -> &YuvPicture {
        &self.recon
    }

    /// Whether a frame's pixel format and dimensions fit the configured
    /// encoder layout. The macroblock geometry assumes exactly the
    /// configured size and 4:2:0/4:2:2 chroma siting.
    fn frame_matches_config(&self, frame: &Frame) -> bool {
        let Some(video) = frame.video() else {
            return false;
        };
        if video.width as usize != self.cfg.width || video.height as usize != self.cfg.height {
            return false;
        }
        let is_420 = matches!(video.format, PixelFormat::Yuv420p | PixelFormat::Yuvj420p);
        let is_422 = matches!(video.format, PixelFormat::Yuv422p | PixelFormat::Yuvj422p);
        match self.cfg.chroma_format {
            1 => is_420,
            2 => is_422,
            _ => false,
        }
    }

    /// Update the quantiser after coding a frame with the simple CBR
    /// feedback controller used when no fixed `qscale` was requested.
    fn update_rate_control(&mut self, frame_bits: usize) {
        if self.cfg.qscale.is_some() || self.cfg.bit_rate <= 0 {
            return;
        }
        let fps = self.cfg.frame_rate();
        let fps_num = i64::from(fps.num.max(1));
        let target = (self.cfg.bit_rate * i64::from(fps.den)) / fps_num;
        if target <= 0 {
            return;
        }
        let bits = frame_bits as i64;
        if bits > target * 11 / 10 {
            self.qscale = (self.qscale + 1).min(31);
        } else if bits < target * 9 / 10 {
            self.qscale = (self.qscale - 1).max(2);
        }
    }

    /// Encode one complete picture into an elementary-stream packet.
    fn encode_picture(&mut self, frame: &Frame) -> Result<Vec<u8>> {
        let cfg = &self.cfg;
        let coded_w = cfg.mb_width * 16;
        let coded_h = cfg.mb_height * 16;
        let src = YuvPicture::from_frame(frame, coded_w, coded_h).ok_or(Error::InvalidArgument)?;

        let gop_pos = self.frame_count % cfg.gop_size;
        let pict_type = if gop_pos == 0 { PICT_I } else { PICT_P };
        let mut w = BitWriter::new();

        if gop_pos == 0 {
            self.write_sequence_header(&mut w);
            let time_code = self.frame_count as u32;
            self.write_gop_header(&mut w, time_code);
        }
        self.write_picture_header(&mut w, gop_pos as u32, pict_type);
        self.write_slices(&mut w, &src, pict_type)?;

        let data = w.finish();
        tracing::debug!(
            frame = self.frame_count,
            pict_type,
            qscale = self.qscale,
            bytes = data.len(),
            "mpeg12 encoded picture"
        );
        self.cur.pad_edges();
        std::mem::swap(&mut self.recon, &mut self.cur);
        self.update_rate_control(data.len() * 8);
        self.frame_count += 1;
        Ok(data)
    }

    /// Sequence header + sequence extension (FFmpeg `mpeg1_encode_sequence_header`).
    fn write_sequence_header(&self, w: &mut BitWriter) {
        let cfg = &self.cfg;
        w.start_code(SEQ_START_CODE);
        w.put_bits(12, cfg.width as u32 & 0xFFF);
        w.put_bits(12, cfg.height as u32 & 0xFFF);
        w.put_bits(4, 1); // aspect ratio 1:1
        w.put_bits(4, cfg.frame_rate_index());
        // bit_rate_value: 18 bits, in units of 400 bits/s (0x3FFFF = VBR).
        let bitrate_code = if cfg.bit_rate > 0 {
            (((cfg.bit_rate + 399) / 400) as u32).min(0x3FFFF)
        } else {
            0x3FFFF
        };
        w.put_bits(18, bitrate_code);
        w.put_bits(1, 1); // marker
        let vbv_buffer_size = 112u32; // 112 * 16 kbit
        w.put_bits(10, vbv_buffer_size);
        w.put_bits(1, 0); // constrained parameters
        // Quantiser matrices, transmitted in zigzag order.
        w.put_bits(1, 1);
        for &i in &ZIGZAG_DIRECT {
            w.put_bits(8, u32::from(MPEG1_DEFAULT_INTRA_MATRIX[i as usize]));
        }
        w.put_bits(1, 1);
        for &i in &ZIGZAG_DIRECT {
            w.put_bits(8, u32::from(MPEG1_DEFAULT_NON_INTRA_MATRIX[i as usize]));
        }

        // Sequence extension.
        w.start_code(EXT_START_CODE);
        w.put_bits(4, 1); // sequence extension id
        // escape(1) + profile(3) + level(4): Main profile @ Main level.
        w.put_bits(8, 0x48);
        w.put_bits(1, 1); // progressive_sequence
        w.put_bits(2, u32::from(cfg.chroma_format));
        w.put_bits(2, (cfg.width as u32 >> 12) & 3);
        w.put_bits(2, (cfg.height as u32 >> 12) & 3);
        w.put_bits(12, bitrate_code >> 18);
        w.put_bits(1, 1); // marker
        w.put_bits(8, vbv_buffer_size >> 10);
        w.put_bits(1, 0); // low_delay
        w.put_bits(2, 0); // frame_rate_extension_n
        w.put_bits(5, 0); // frame_rate_extension_d
    }

    /// GOP header (FFmpeg `mpeg1_encode_sequence_header` tail).
    fn write_gop_header(&self, w: &mut BitWriter, time_code: u32) {
        let fps = self.cfg.frame_rate();
        let fps = ((fps.num + fps.den / 2) / fps.den).max(1) as u32;
        w.start_code(GOP_START_CODE);
        w.put_bits(1, 0); // drop frame flag
        w.put_bits(5, (time_code / (fps * 3600)) % 24);
        w.put_bits(6, (time_code / (fps * 60)) % 60);
        w.put_bits(1, 1); // marker
        w.put_bits(6, (time_code / fps) % 60);
        w.put_bits(6, time_code % fps);
        w.put_bits(1, 1); // closed GOP
        w.put_bits(1, 0); // broken link
    }

    /// Picture header + picture coding extension.
    fn write_picture_header(&self, w: &mut BitWriter, temporal_ref: u32, pict_type: u32) {
        let cfg = &self.cfg;
        w.start_code(PICTURE_START_CODE);
        w.put_bits(10, temporal_ref & 0x3FF);
        w.put_bits(3, pict_type);
        w.put_bits(16, 0xFFFF); // vbv_delay (no VBV model)
        if pict_type == PICT_P {
            w.put_bits(1, 0); // half-pel coordinates
            w.put_bits(3, F_CODE as u32); // forward_f_code (MPEG-2 ignores it)
        }
        w.put_bits(1, 0); // extra_bit_picture

        // Picture coding extension.
        w.start_code(EXT_START_CODE);
        w.put_bits(4, 8); // picture coding extension id
        if pict_type == PICT_P {
            w.put_bits(4, F_CODE as u32);
            w.put_bits(4, F_CODE as u32);
        } else {
            w.put_bits(8, 255);
        }
        w.put_bits(8, 255); // backward f_code (no B pictures)
        w.put_bits(2, u32::from(cfg.intra_dc_precision));
        w.put_bits(2, 3); // picture_structure: frame
        w.put_bits(1, 0); // top_field_first / no repeat (progressive)
        w.put_bits(1, 1); // frame_pred_frame_dct
        w.put_bits(1, 0); // concealment_motion_vectors
        w.put_bits(1, 0); // q_scale_type (linear)
        w.put_bits(1, 0); // intra_vlc_format
        w.put_bits(1, 0); // alternate_scan
        w.put_bits(1, 0); // repeat_first_field
        w.put_bits(1, u32::from(cfg.chroma_format == 1)); // chroma_420_type
        w.put_bits(1, 1); // progressive_frame
        w.put_bits(1, 0); // composite_display_flag
    }

    /// One slice per macroblock row.
    fn write_slices(&mut self, w: &mut BitWriter, src: &YuvPicture, pict_type: u32) -> Result<()> {
        let quant = QuantCtx::new(
            self.qscale,
            &MPEG1_DEFAULT_INTRA_MATRIX,
            &MPEG1_DEFAULT_NON_INTRA_MATRIX,
            self.cfg.intra_dc_precision,
        );
        let dc_init = 128i32 << self.cfg.intra_dc_precision;
        // MPEG-2 pictures taller than 2800 lines carry the macroblock row as a
        // 7-bit slice_vertical_position in the start code plus a 3-bit
        // slice_vertical_position_extension.  See ISO/IEC 13818-2 6.2.3.2 and
        // FFmpeg mpegvideo_enc.c:put_slice_header().
        let tall = self.cfg.height > 2800;
        for mb_y in 0..self.cfg.mb_height {
            if tall {
                w.start_code(SLICE_MIN_START_CODE + ((mb_y as u32) & 127));
                // slice_vertical_position_extension (3 bits): mb_y >> 7
                w.put_bits(3, ((mb_y as u32) >> 7) & 7);
            } else {
                w.start_code(SLICE_MIN_START_CODE + mb_y as u32);
            }
            w.put_bits(5, self.qscale as u32);
            w.put_bits(1, 0); // extra_bit_slice
            let mut st = SliceState {
                last_dc: [dc_init; 3],
                last_mv: [0, 0],
                skip_run: 0,
            };
            for mb_x in 0..self.cfg.mb_width {
                if pict_type == PICT_I {
                    vlc_encode::write_mb_addr(w, 0);
                    w.put_bits(1, 1); // macroblock_type: intra
                    self.encode_intra_mb(w, src, &quant, mb_x, mb_y, &mut st.last_dc)?;
                } else {
                    self.encode_p_mb(w, src, &quant, mb_x, mb_y, &mut st)?;
                }
            }
        }
        Ok(())
    }

    /// Extract one 8x8 macroblock block from the source.
    ///
    /// Returns `(pixels, plane, x, y)` where `plane` selects the block's
    /// plane (0 = Y, 1 = U, 2 = V) and `(x, y)` is its origin in that plane.
    fn mb_block(
        &self,
        src: &YuvPicture,
        n: usize,
        mb_x: usize,
        mb_y: usize,
    ) -> ([i16; 64], usize, usize, usize) {
        let mut b = [0i16; 64];
        let (plane, x, y) = self.block_pos(n, mb_x, mb_y);
        let stride = src.plane_stride(plane);
        let idx = src.plane_index(plane, x, y);
        let data = match plane {
            0 => &src.y,
            1 => &src.u,
            _ => &src.v,
        };
        for r in 0..8 {
            for c in 0..8 {
                b[r * 8 + c] = i16::from(data[idx + r * stride + c]);
            }
        }
        (b, plane, x, y)
    }

    /// `(plane, x, y)` of block `n` of the macroblock at `(mb_x, mb_y)`.
    fn block_pos(&self, n: usize, mb_x: usize, mb_y: usize) -> (usize, usize, usize) {
        if n < 4 {
            (0, mb_x * 16 + (n % 2) * 8, mb_y * 16 + (n / 2) * 8)
        } else {
            let bi = n - 4;
            if self.cfg.chroma_y_shift {
                (if bi == 0 { 1 } else { 2 }, mb_x * 8, mb_y * 8)
            } else {
                (
                    if bi.is_multiple_of(2) { 1 } else { 2 },
                    mb_x * 8,
                    // 4:2:2 chroma has the luma height, so a chroma
                    // macroblock spans 16 rows starting at mb_y * 16 and its
                    // two blocks are stacked (decoder.rs places them the
                    // same way).
                    mb_y * 16 + (bi / 2) * 8,
                )
            }
        }
    }

    fn plane_mut(&mut self, plane: usize) -> (&mut [u8], usize) {
        match plane {
            0 => (&mut self.cur.y, self.cur.stride),
            1 => (&mut self.cur.u, self.cur.uv_stride),
            _ => (&mut self.cur.v, self.cur.uv_stride),
        }
    }

    /// Code and reconstruct one intra macroblock.
    fn encode_intra_mb(
        &mut self,
        w: &mut BitWriter,
        src: &YuvPicture,
        quant: &QuantCtx,
        mb_x: usize,
        mb_y: usize,
        last_dc: &mut [i32; 3],
    ) -> Result<()> {
        let block_count = 4 + (1usize << self.cfg.chroma_format);
        for n in 0..block_count {
            let (pixels, plane, px, py) = self.mb_block(src, n, mb_x, mb_y);
            let mut dct_block = pixels;
            dct::fdct(&mut dct_block);
            let (q, last) = quant.quant_intra(&dct_block);
            vlc_encode::encode_block(w, &q, last, true, n, last_dc, &self.tables);
            let deq = quant.dequant_intra(&q, &MPEG1_DEFAULT_INTRA_MATRIX);
            let off = self.cur.plane_index(plane, px, py);
            let (dest_plane, stride) = self.plane_mut(plane);
            idct::idct_put(&deq, &mut dest_plane[off..], stride);
        }
        Ok(())
    }

    /// Motion-compensate the current macroblock from the reference into the
    /// reconstruction buffer.
    fn mc_into_cur(&mut self, mv: (i32, i32), mb_x: usize, mb_y: usize) {
        let stride = self.cur.stride;
        let uv_stride = self.cur.uv_stride;
        let x0 = mb_x * 16;
        let y0 = mb_y * 16;
        let off_y = self.cur.plane_index(0, x0, y0);
        mc_block(
            &self.recon.y,
            self.recon.stride,
            x0 as isize,
            y0 as isize,
            mv.0,
            mv.1,
            &mut self.cur.y[off_y..],
            stride,
            16,
            16,
        );
        let (cmx, cmy) = if self.cfg.chroma_y_shift {
            (mv.0 / 2, mv.1 / 2)
        } else {
            (mv.0 / 2, mv.1)
        };
        let (cw, ch) = if self.cfg.chroma_y_shift {
            (8, 8)
        } else {
            (8, 16)
        };
        let cx = mb_x * 8;
        // 4:2:0 chroma is half-height (mb_y * 8); 4:2:2 chroma has the luma
        // height, so its macroblock starts at mb_y * 16 like the decoder's
        // uvsrc_y.
        let cy = if self.cfg.chroma_y_shift {
            mb_y * 8
        } else {
            mb_y * 16
        };
        let off_c = self.cur.plane_index(1, cx, cy);
        mc_block(
            &self.recon.u,
            self.recon.uv_stride,
            cx as isize,
            cy as isize,
            cmx,
            cmy,
            &mut self.cur.u[off_c..],
            uv_stride,
            cw,
            ch,
        );
        mc_block(
            &self.recon.v,
            self.recon.uv_stride,
            cx as isize,
            cy as isize,
            cmx,
            cmy,
            &mut self.cur.v[off_c..],
            uv_stride,
            cw,
            ch,
        );
    }

    /// Encode one macroblock of a P picture (FFmpeg `mpeg1_encode_mb` for
    /// `PICTURE_TYPE_P`).
    fn encode_p_mb(
        &mut self,
        w: &mut BitWriter,
        src: &YuvPicture,
        quant: &QuantCtx,
        mb_x: usize,
        mb_y: usize,
        st: &mut SliceState,
    ) -> Result<()> {
        let x0 = mb_x * 16;
        let y0 = mb_y * 16;
        let first_mb = mb_x == 0;
        let last_mb = mb_x == self.cfg.mb_width - 1;

        let mv = estimate_motion(src, &self.recon, x0, y0, (st.last_mv[0], st.last_mv[1]), 16);
        let intra_cost = intra_ssd(src, x0, y0);
        let inter_cost = ssd_16x16(src, &self.recon, x0, y0, mv.x, mv.y);
        let use_intra = intra_cost < inter_cost;

        if use_intra {
            vlc_encode::write_mb_addr(w, st.skip_run);
            st.skip_run = 0;
            w.put_bits(5, 0x03); // macroblock_type: intra
            st.last_mv = [0, 0];
            self.encode_intra_mb(w, src, quant, mb_x, mb_y, &mut st.last_dc)?;
            return Ok(());
        }

        // Inter: quantise all blocks first so the coded block pattern is known.
        self.mc_into_cur((mv.x, mv.y), mb_x, mb_y);
        let block_count = 4 + (1usize << self.cfg.chroma_format);
        let mut qblocks = [[0i16; 64]; 12];
        let mut lasts = [-1i32; 12];
        let mut cbp = 0u32;
        for n in 0..block_count {
            let (pixels, plane, bx, by) = self.mb_block(src, n, mb_x, mb_y);
            let stride = self.cur.plane_stride(plane);
            let idx = self.cur.plane_index(plane, bx, by);
            let data = match plane {
                0 => &self.cur.y,
                1 => &self.cur.u,
                _ => &self.cur.v,
            };
            let mut residual = [0i16; 64];
            for r in 0..8 {
                for c in 0..8 {
                    residual[r * 8 + c] = pixels[r * 8 + c] - i16::from(data[idx + r * stride + c]);
                }
            }
            dct::fdct(&mut residual);
            let (q, last) = quant.quant_inter(&residual);
            qblocks[n] = q;
            lasts[n] = last;
            if last >= 0 {
                cbp |= 1 << (block_count - 1 - n);
            }
        }

        // Skipped macroblock: no residual and zero motion away from the
        // slice edges (the last MB of a slice may not be skipped in MPEG-2).
        // The DC predictors restart at every non-intra macroblock,
        // skipped ones included (mpeg12dec.c does the same).
        st.last_dc = [128i32 << self.cfg.intra_dc_precision; 3];

        if cbp == 0 && mv.x == 0 && mv.y == 0 && !first_mb && !last_mb {
            st.skip_run += 1;
            st.last_mv = [0, 0];
            return Ok(());
        }

        vlc_encode::write_mb_addr(w, st.skip_run);
        st.skip_run = 0;

        if cbp != 0 {
            if mv.x == 0 && mv.y == 0 {
                w.put_bits(2, 1); // macroblock_pattern
            } else {
                w.put_bits(1, 1); // macroblock_motion_forward + pattern
            }
        } else {
            w.put_bits(3, 1); // macroblock_motion_forward
        }

        if mv.x != 0 || mv.y != 0 || cbp == 0 {
            vlc_encode::write_motion(w, mv.x - st.last_mv[0], F_CODE);
            vlc_encode::write_motion(w, mv.y - st.last_mv[1], F_CODE);
        }
        st.last_mv = [mv.x, mv.y];

        if cbp != 0 {
            vlc_encode::write_mb_pattern(w, cbp, self.cfg.chroma_y_shift);
        }

        for n in 0..block_count {
            if cbp & (1 << (block_count - 1 - n)) != 0 {
                vlc_encode::encode_block(
                    w,
                    &qblocks[n],
                    lasts[n],
                    false,
                    n,
                    &mut st.last_dc,
                    &self.tables,
                );
                let deq = quant.dequant_inter(&qblocks[n], &MPEG1_DEFAULT_NON_INTRA_MATRIX);
                let (plane, bx, by) = self.block_pos(n, mb_x, mb_y);
                let off = self.cur.plane_index(plane, bx, by);
                let (dest_plane, stride) = self.plane_mut(plane);
                idct::idct_add(&deq, &mut dest_plane[off..], stride);
            }
        }
        Ok(())
    }
}

/// SSD between the source block and the reference displaced by `(mx, my)`.
fn ssd_16x16(src: &YuvPicture, refp: &YuvPicture, x0: usize, y0: usize, mx: i32, my: i32) -> u32 {
    let sx = x0 as isize + (mx >> 1) as isize;
    let sy = y0 as isize + (my >> 1) as isize;
    let fx = (mx & 1) as usize;
    let fy = (my & 1) as usize;
    let mut ssd = 0u32;
    for row in 0..16 {
        for col in 0..16 {
            let a = i32::from(src.y[src.y_index((x0 + col) as isize, (y0 + row) as isize)]);
            let b = crate::me::interp(
                &refp.y,
                refp.stride,
                sx + col as isize,
                sy + row as isize,
                fx,
                fy,
            );
            let d = a - b;
            ssd += (d * d) as u32;
        }
    }
    ssd
}

impl Encoder for Mpeg12Encoder {
    fn send_frame(&mut self, frame: Option<&Frame>) -> Result<()> {
        match frame {
            Some(f) => {
                if !f.is_video() || !self.frame_matches_config(f) {
                    return Err(Error::InvalidArgument);
                }
                self.pending.push_back(f.clone());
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
        let is_key = self.frame_count.is_multiple_of(self.cfg.gop_size);
        let data = self.encode_picture(&frame)?;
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
        // Force the next picture to be an I picture: the reference buffers
        // still hold the pre-flush pictures, and a P picture would predict
        // from a stale reference.
        self.frame_count = 0;
    }
}

struct Mpeg12EncoderFactory;

impl EncoderFactory for Mpeg12EncoderFactory {
    fn descriptor(&self) -> &EncoderDescriptor {
        static DESC: EncoderDescriptor = EncoderDescriptor {
            codec_id: CodecId::Mpeg2video,
            name: "mpeg2video",
            long_name: "MPEG-2 video (native)",
            media_type: MediaType::Video,
            capabilities: CodecCapabilities::empty(),
            properties: CodecProperties::from_bits_truncate(CodecProperties::LOSSY.bits()),
            supported_sample_formats: &[],
            supported_pixel_formats: SUPPORTED_PIXEL_FORMATS,
            priority: 100,
        };
        &DESC
    }

    fn create(&self, builder: EncoderBuilder) -> Result<Box<dyn Encoder>> {
        Ok(Box::new(Mpeg12Encoder::new(&builder)?))
    }
}

inventory::submit!(&Mpeg12EncoderFactory as &dyn EncoderFactory);

#[cfg(test)]
mod tests {
    use super::*;

    fn builder(width: u32, height: u32) -> EncoderBuilder {
        let mut b = EncoderBuilder::new(CodecId::Mpeg2video, MediaType::Video);
        b.width = width;
        b.height = height;
        b.pixel_format = PixelFormat::Yuv420p;
        b.time_base = Rational::new(1, 25);
        b
    }

    #[test]
    fn cbr_rate_control_tracks_the_target() {
        let mut b = builder(64, 48);
        b.bit_rate = 100_000; // 4000 bits per frame at 25 fps
        let mut enc = Mpeg12Encoder::new(&b).unwrap();
        assert_eq!(enc.qscale, 4);
        // Over target: raise.
        enc.update_rate_control(10_000);
        assert_eq!(enc.qscale, 5);
        // Under target: lower.
        enc.update_rate_control(100);
        assert_eq!(enc.qscale, 4);
        // Within +-10%: unchanged.
        enc.update_rate_control(4000);
        assert_eq!(enc.qscale, 4);
        // Clamped at both ends.
        for _ in 0..40 {
            enc.update_rate_control(1 << 20);
        }
        assert_eq!(enc.qscale, 31);
        for _ in 0..40 {
            enc.update_rate_control(0);
        }
        assert_eq!(enc.qscale, 2);
    }

    #[test]
    fn fixed_qscale_disables_rate_control() {
        let mut b = builder(64, 48);
        b.bit_rate = 100_000;
        b.options.set("qscale", "6");
        let mut enc = Mpeg12Encoder::new(&b).unwrap();
        enc.update_rate_control(1_000_000);
        assert_eq!(enc.qscale, 6);
    }

    #[test]
    fn rejects_dimensions_the_sequence_header_cannot_code() {
        // 14-bit fields: 16383 is the maximum, 16384 must be rejected.
        assert!(Mpeg12Encoder::new(&builder(16384, 16)).is_err());
        assert!(Mpeg12Encoder::new(&builder(16, 16384)).is_err());
        assert!(Mpeg12Encoder::new(&builder(16383, 16)).is_ok());
    }

    #[test]
    fn negative_dc_precision_clamps_to_zero() {
        let mut b = builder(64, 48);
        b.options.set("intra_dc_precision", "-1");
        let enc = Mpeg12Encoder::new(&b).unwrap();
        assert_eq!(enc.cfg.intra_dc_precision, 0);
    }

    #[test]
    fn tall_frame_uses_slice_vertical_position_extension() {
        use oxmpeg_codec::decoder::{CodecParameters, Decoder};
        use oxmpeg_codec::encoder::Encoder;
        use oxmpeg_codec_mpeg12::Mpeg12Decoder;
        use oxmpeg_core::buffer::Buffer;
        use oxmpeg_core::frame::{
            ColorRange, ColorSpace, Frame, FrameData, FramePlane, PictureType, VideoFrameData,
        };
        use oxmpeg_core::media_type::MediaType;
        use oxmpeg_core::{ChromaLocation, ColorPrimaries, ColorTransferCharacteristic};

        // 2816 lines = 176 macroblock rows, so mb_y reaches 175 which exceeds
        // the 7-bit slice_vertical_position field (max 174).  The encoder must
        // emit the 3-bit slice_vertical_position_extension instead of
        // overflowing into reserved slice start codes (0x000001B0..0x000001FF).
        let width = 16u32;
        let height = 2816u32;
        let mut b = builder(width, height);
        b.options.set("qscale", "2");
        let mut enc = Mpeg12Encoder::new(&b).unwrap();

        let mut frame = Frame::new_video(width, height, PixelFormat::Yuv420p);
        let mut luma = vec![128u8; (width * height) as usize];
        for y in 0..height as usize {
            for x in 0..width as usize {
                luma[y * width as usize + x] = ((x * 7 + y * 3) & 0xFF) as u8;
            }
        }
        let cb = vec![128u8; ((width / 2) * (height / 2)) as usize];
        let cr = vec![128u8; ((width / 2) * (height / 2)) as usize];
        frame.data = FrameData::Video(VideoFrameData {
            planes: vec![
                FramePlane {
                    buffer: Buffer::from_slice(&luma),
                    offset: 0,
                    linesize: width as usize,
                },
                FramePlane {
                    buffer: Buffer::from_slice(&cb),
                    offset: 0,
                    linesize: (width / 2) as usize,
                },
                FramePlane {
                    buffer: Buffer::from_slice(&cr),
                    offset: 0,
                    linesize: (width / 2) as usize,
                },
            ],
            width,
            height,
            format: PixelFormat::Yuv420p,
            picture_type: PictureType::None,
            color_range: ColorRange::Unspecified,
            color_space: ColorSpace::Unspecified,
            color_primaries: ColorPrimaries::Unspecified,
            color_trc: ColorTransferCharacteristic::Unspecified,
            chroma_location: ChromaLocation::Unspecified,
            sample_aspect_ratio: Rational::new(0, 1),
            crop_top: 0,
            crop_bottom: 0,
            crop_left: 0,
            crop_right: 0,
        });

        enc.send_frame(Some(&frame)).unwrap();
        let pkt = enc.receive_packet().unwrap();
        let data = pkt.data.data();

        let mut i = 0usize;
        let mut saw_last_row = false;
        while i + 3 < data.len() {
            if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
                let code = data[i + 3];
                assert!(
                    matches!(code, 0x00 | 0x01..=0xAF | 0xB2 | 0xB3 | 0xB5 | 0xB7 | 0xB8),
                    "reserved or unexpected start code 0x000001{code:02X} at byte {i}"
                );
                // Row 175 is encoded as slice_vertical_position 47 (175 & 127)
                // with a 3-bit extension of 1, not as start code 0xB0.
                if code == (1 + (175u8 & 127)) && i + 4 < data.len() {
                    let ext = data[i + 4] >> 5;
                    if ext == (175u8 >> 7) {
                        saw_last_row = true;
                    }
                }
                i += 4;
            } else {
                i += 1;
            }
        }
        assert!(
            saw_last_row,
            "did not see slice for macroblock row 175 with extension=1"
        );

        // Roundtrip through the native MPEG-2 decoder.
        let mut params = CodecParameters::new(CodecId::Mpeg2video, MediaType::Video);
        params.width = width;
        params.height = height;
        let mut dec = Mpeg12Decoder::new(&params).unwrap();
        dec.send_packet(Some(&pkt)).unwrap();
        dec.send_packet(None).unwrap();
        let out = dec.receive_frame().unwrap();
        let v = out.video().unwrap();
        assert_eq!(v.width, width);
        assert_eq!(v.height, height);
    }
}
