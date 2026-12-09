//! HEVC/H.265 IDR intra encoder with transform-coded intra pictures.
//!
//! Every picture is a single-slice IDR_W_RADL picture made of 16x16 CTBs.
//! Each CTB is one unsplit 16x16 coding unit coded as 2Nx2N intra with one
//! 16x16 luma transform block and two 8x8 chroma transform blocks
//! (`max_transform_hierarchy_depth_intra = 0`, so the transform tree never
//! splits). Luma and chroma prediction modes are chosen per CTB, residuals
//! are forward-transformed, quantised and coded with the CABAC residual
//! syntax of H.265 7.3.8.11. I_PCM (7.3.8.7) is kept as a lossless fallback
//! for `qp = 0` and as a forced mode.
//!
//! The reconstruction loop uses the decoder's own kernels for inverse
//! transform and intra prediction, so the encoder's prediction buffer holds
//! exactly the samples the decoder will reconstruct bit for bit.

use std::collections::VecDeque;

use oxmpeg_codec::descriptor::{CodecCapabilities, CodecProperties};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder, EncoderDescriptor};
use oxmpeg_codec::registry::EncoderFactory;
use oxmpeg_codec_hevc_cabac::ScanType;
use oxmpeg_codec_hevc_cabac::tables::{HEVC_CONTEXTS, INIT_VALUES, ctx};
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame, FramePlane, VideoFrameData};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::pixel_format::PixelFormat;

use crate::bitwriter::BitWriter;
use crate::cabac::{CabacEncoder, init_context};
use crate::coeff::{self, ResidualInfo, ResidualParams};
use crate::intra::{self, Picture};
use crate::nal::{NAL_TYPE_IDR_W_RADL, NAL_TYPE_PPS, NAL_TYPE_SPS, NAL_TYPE_VPS, nal_to_annexb};
use crate::params::{CTB_SIZE, EncoderParams};
use crate::transform::{self, chroma_qp};

/// Chroma samples per CTB side for 4:2:0.
const CHROMA_CTB: usize = CTB_SIZE as usize / 2;
/// `log2` of the luma transform block size (one per CTB).
const LUMA_LOG2: u32 = 4;
/// `log2` of the chroma transform block size.
const CHROMA_LOG2: u32 = 3;
/// Quantiser used when the caller sets no `qp` option.
const DEFAULT_QP: i32 = 26;

/// Tightly packed 8-bit 4:2:0 planes of one picture.
struct PackedPlanes {
    luma: Vec<u8>,
    cb: Vec<u8>,
    cr: Vec<u8>,
}

impl PackedPlanes {
    /// Copy the visible area of `video` into packed planes.
    fn from_frame(video: &VideoFrameData) -> Result<Self> {
        if video.format != PixelFormat::Yuv420p {
            return Err(Error::InvalidArgument);
        }
        if video.planes.len() < 3 {
            return Err(Error::InvalidData);
        }
        let chroma_w = video.width.div_ceil(2);
        let chroma_h = video.height.div_ceil(2);
        Ok(Self {
            luma: pack_plane(&video.planes[0], video.width, video.height)?,
            cb: pack_plane(&video.planes[1], chroma_w, chroma_h)?,
            cr: pack_plane(&video.planes[2], chroma_w, chroma_h)?,
        })
    }
}

/// Copy one plane's visible `width` x `height` samples, dropping line padding.
fn pack_plane(plane: &FramePlane, width: u32, height: u32) -> Result<Vec<u8>> {
    let width = width as usize;
    let height = height as usize;
    if width == 0 || height == 0 || plane.linesize < width {
        return Err(Error::InvalidData);
    }
    let src = plane.buffer.data();
    let start = plane.offset;
    let needed = (height - 1) * plane.linesize + width;
    if start + needed > src.len() {
        return Err(Error::InvalidData);
    }
    let mut dst = Vec::with_capacity(width * height);
    for y in 0..height {
        let row = &src[start + y * plane.linesize..start + y * plane.linesize + width];
        dst.extend_from_slice(row);
    }
    Ok(dst)
}

/// One coded transform block: quantised levels plus the decoder-visible
/// analysis of them.
struct CodedBlock {
    levels: Vec<i32>,
    info: Option<ResidualInfo>,
    /// Reconstructed samples (prediction plus inverse-transformed residual).
    recon: Vec<u16>,
}

/// Per-picture coding state of the slice data writer.
struct SliceCoder<'a> {
    params: &'a EncoderParams,
    planes: &'a PackedPlanes,
    qp: i32,
    force_pcm: bool,
    pcm_fallback: bool,
    bw: BitWriter,
    cabac: CabacEncoder,
    ctx: [u8; HEVC_CONTEXTS],
    pic: Picture,
    /// Luma intra modes at 8x8 granularity, for MPM derivation.
    ipm: Vec<u8>,
    min_pu_width: usize,
}

impl<'a> SliceCoder<'a> {
    fn new(
        params: &'a EncoderParams,
        planes: &'a PackedPlanes,
        qp: i32,
        force_pcm: bool,
        pcm_fallback: bool,
        ctb_count: u32,
    ) -> Self {
        let mut ctx = [0u8; HEVC_CONTEXTS];
        for (i, &init) in INIT_VALUES[0].iter().enumerate() {
            ctx[i] = init_context(init, qp);
        }
        let min_pu_width = params.width as usize >> 3;
        let min_pu_height = params.height as usize >> 3;
        Self {
            params,
            planes,
            qp,
            force_pcm,
            pcm_fallback,
            bw: BitWriter::with_capacity(16 + ctb_count as usize * 128),
            cabac: CabacEncoder::new(),
            ctx,
            pic: Picture::new(params.width as usize, params.height as usize),
            ipm: vec![1u8; min_pu_width * min_pu_height],
            min_pu_width,
        }
    }

    fn encode_bin(&mut self, ctx_idx: usize, bin: bool) {
        self.cabac
            .encode_bin(&mut self.bw, &mut self.ctx[ctx_idx], bin);
    }

    fn encode_bypass(&mut self, bin: bool) {
        self.cabac.encode_bypass(&mut self.bw, bin);
    }

    fn encode_bypass_bits(&mut self, value: u32, count: u32) {
        self.cabac.encode_bypass_bits(&mut self.bw, value, count);
    }

    /// Code the whole picture's slice data and return the RBSP bytes.
    fn encode_picture(&mut self) -> Vec<u8> {
        let ctb_count = self.params.ctb_width * self.params.ctb_height;
        let mut ctb = 0u32;
        for ctb_y in 0..self.params.ctb_height {
            for ctb_x in 0..self.params.ctb_width {
                let x0 = ctb_x as usize * CTB_SIZE as usize;
                let y0 = ctb_y as usize * CTB_SIZE as usize;
                self.encode_ctb(x0, y0);
                ctb += 1;
                self.cabac.encode_terminate(&mut self.bw, ctb == ctb_count);
            }
        }
        // rbsp_slice_segment_trailing_bits(): the terminate-1 flush already
        // wrote the stop bit; only alignment zeros remain.
        self.bw.byte_align_zero();
        std::mem::take(&mut self.bw).into_bytes()
    }

    /// One coding tree block: a single unsplit coding unit.
    fn encode_ctb(&mut self, x0: usize, y0: usize) {
        if self.force_pcm || self.qp <= 0 {
            self.encode_pcm(x0, y0);
            return;
        }
        let (luma_mode, luma) = self.choose_luma(x0, y0);
        let (chroma_idx, cb, cr) = self.choose_chroma(x0, y0, luma_mode);
        // I_PCM fallback: 3072 raw sample bits (8 bits per sample) against the
        // residual's distortion and rate. `lambda^2 = 0.85 * 2^((qp-12)/3)`.
        if self.pcm_fallback && self.prefer_pcm(x0, y0, &luma, &cb, &cr) {
            self.encode_pcm(x0, y0);
            return;
        }

        // coding_unit(): part_mode = PART_2Nx2N (one bin at the minimum CB
        // size), then pcm_flag = 0.
        self.encode_bin(ctx::PART_MODE_OFFSET, true);
        self.cabac.encode_terminate(&mut self.bw, false);

        self.encode_luma_mode(x0, y0, luma_mode);
        self.encode_chroma_mode(chroma_idx);

        // transform_tree(): cbf_cb, cbf_cr, cbf_luma at depth 0.
        self.encode_bin(ctx::CBF_CB_CR_OFFSET, cb.info.is_some());
        self.encode_bin(ctx::CBF_CB_CR_OFFSET, cr.info.is_some());
        self.encode_bin(ctx::CBF_LUMA_OFFSET + 1, luma.info.is_some());

        // transform_unit(): luma, Cb, Cr residuals in that order.
        if let Some(info) = luma.info {
            coeff::encode_residual(
                &mut self.bw,
                &mut self.cabac,
                &mut self.ctx,
                &luma.levels,
                &ResidualParams {
                    c_idx: 0,
                    log2_trafo_size: LUMA_LOG2,
                    scan_idx: ScanType::Diag,
                },
                &info,
            );
        }
        for (c_idx, block) in [(1usize, &cb), (2usize, &cr)] {
            if let Some(info) = block.info {
                coeff::encode_residual(
                    &mut self.bw,
                    &mut self.cabac,
                    &mut self.ctx,
                    &block.levels,
                    &ResidualParams {
                        c_idx,
                        log2_trafo_size: CHROMA_LOG2,
                        scan_idx: ScanType::Diag,
                    },
                    &info,
                );
            }
        }

        // Reconstruction: the decoder predicts each plane before adding its
        // residual, so store the final samples for all three planes.
        self.pic
            .store_block(0, x0, y0, CTB_SIZE as usize, &luma.recon);
        self.pic
            .store_block(1, x0 / 2, y0 / 2, CHROMA_CTB, &cb.recon);
        self.pic
            .store_block(2, x0 / 2, y0 / 2, CHROMA_CTB, &cr.recon);
        intra::update_ipm(&mut self.ipm, self.min_pu_width, x0, y0, luma_mode);
    }

    /// Rate-distortion choice of I_PCM over transform-coded intra for one CTB.
    ///
    /// PCM costs 8 bits per sample and reconstructs exactly; the intra path
    /// costs its nonzero coefficients and leaves `sse` behind.
    fn prefer_pcm(
        &self,
        x0: usize,
        y0: usize,
        luma: &CodedBlock,
        cb: &CodedBlock,
        cr: &CodedBlock,
    ) -> bool {
        let stride = self.params.width as usize;
        let cstride = stride / 2;
        let c = y0 / 2 * cstride + x0 / 2;
        let mut sse = intra::sse(
            &self.planes.luma[y0 * stride + x0..],
            stride,
            &luma.recon,
            CTB_SIZE as usize,
        ) + intra::sse(&self.planes.cb[c..], cstride, &cb.recon, CHROMA_CTB)
            + intra::sse(&self.planes.cr[c..], cstride, &cr.recon, CHROMA_CTB);
        sse = sse.max(1);
        let nz = |b: &CodedBlock| b.levels.iter().filter(|&&v| v != 0).count() as u64;
        let bits = 24 + 2 * (nz(luma) + nz(cb) + nz(cr));
        let lambda2 = 0.85 * 2f64.powf((f64::from(self.qp) - 12.0) / 3.0);
        let pcm_cost = lambda2 * (8.0 * 384.0 + 16.0);
        let intra_cost = sse as f64 + lambda2 * bits as f64;
        pcm_cost < intra_cost
    }

    /// I_PCM fallback (H.265 7.3.8.7): no prediction, no transform.
    fn encode_pcm(&mut self, x0: usize, y0: usize) {
        self.encode_bin(ctx::PART_MODE_OFFSET, true);
        self.cabac.encode_terminate(&mut self.bw, true);
        self.bw.byte_align_zero();
        self.put_pcm_samples(x0, y0);
        // The PCM samples were raw bytes; re-arm the engine.
        self.cabac = CabacEncoder::new();
        // hls_pcm_sample(): the CU's samples are the source; the mode map is
        // reset to DC by intra_defaults().
        let luma_stride = self.params.width as usize;
        let chroma_stride = luma_stride / 2;
        for y in 0..CTB_SIZE as usize {
            for x in 0..CTB_SIZE as usize {
                let v = self.planes.luma[(y0 + y) * luma_stride + x0 + x];
                self.pic.set_sample(0, x0 + x, y0 + y, u16::from(v));
            }
        }
        for (c_idx, plane) in [(1usize, &self.planes.cb), (2usize, &self.planes.cr)] {
            for y in 0..CHROMA_CTB {
                for x in 0..CHROMA_CTB {
                    let v = plane[(y0 / 2 + y) * chroma_stride + x0 / 2 + x];
                    self.pic
                        .set_sample(c_idx, x0 / 2 + x, y0 / 2 + y, u16::from(v));
                }
            }
        }
        for j in 0..2 {
            for i in 0..2 {
                let idx = ((y0 >> 3) + j) * self.min_pu_width + (x0 >> 3) + i;
                if let Some(v) = self.ipm.get_mut(idx) {
                    *v = 1;
                }
            }
        }
    }

    /// `pcm_sample()` (H.265 7.3.8.7): luma block, then Cb and Cr blocks.
    fn put_pcm_samples(&mut self, x0: usize, y0: usize) {
        let luma_stride = self.params.width as usize;
        let chroma_stride = luma_stride / 2;
        for y in 0..CTB_SIZE as usize {
            let row = (y0 + y) * luma_stride + x0;
            for &sample in &self.planes.luma[row..row + CTB_SIZE as usize] {
                self.bw.put_bits(u32::from(sample), 8);
            }
        }
        for plane in [&self.planes.cb, &self.planes.cr] {
            for y in 0..CHROMA_CTB {
                let row = (y0 / 2 + y) * chroma_stride + x0 / 2;
                for &sample in &plane[row..row + CHROMA_CTB] {
                    self.bw.put_bits(u32::from(sample), 8);
                }
            }
        }
    }

    /// Pick the luma mode among all 35 by SAD, then refine the best few by
    /// squared error after transform and quantisation.
    fn choose_luma(&self, x0: usize, y0: usize) -> (u8, CodedBlock) {
        let stride = self.params.width as usize;
        let src = &self.planes.luma[y0 * stride + x0..];
        let mut cands: [(u32, u8); 4] = [(u32::MAX, 0); 4];
        for mode in 0..35u8 {
            let pred = intra::predict_tu(&self.pic, 0, x0, y0, LUMA_LOG2, mode);
            let score = intra::sad(src, stride, &pred, CTB_SIZE as usize);
            let slot = cands
                .iter()
                .position(|&(s, _)| score < s)
                .unwrap_or(cands.len() - 1);
            if score < cands[slot].0 {
                for k in (slot + 1..cands.len()).rev() {
                    cands[k] = cands[k - 1];
                }
                cands[slot] = (score, mode);
            }
        }
        let mut best: Option<(u64, u8, CodedBlock)> = None;
        for &(_, mode) in &cands {
            let block = self.code_luma_block(x0, y0, mode);
            let score = intra::sse(src, stride, &block.recon, CTB_SIZE as usize);
            if best.as_ref().is_none_or(|&(s, _, _)| score < s) {
                best = Some((score, mode, block));
            }
        }
        let (_, mode, block) = best.expect("35 modes evaluated");
        (mode, block)
    }

    /// Transform-code one luma block for a fixed prediction mode.
    fn code_luma_block(&self, x0: usize, y0: usize, mode: u8) -> CodedBlock {
        let stride = self.params.width as usize;
        let pred = intra::predict_tu(&self.pic, 0, x0, y0, LUMA_LOG2, mode);
        let src = &self.planes.luma[y0 * stride + x0..];
        code_block(src, stride, &pred, LUMA_LOG2, self.qp)
    }

    /// Pick the signalled chroma mode index (0..4) by SAD over both planes.
    fn choose_chroma(&self, x0: usize, y0: usize, luma_mode: u8) -> (u8, CodedBlock, CodedBlock) {
        let stride = self.params.width as usize / 2;
        let cx = x0 / 2;
        let cy = y0 / 2;
        let mut best_idx = 4u8;
        let mut best_sad = u32::MAX;
        for idx in 0..5u8 {
            let mode = intra::chroma_mode_from_idx(luma_mode, idx);
            let pred_cb = intra::predict_tu(&self.pic, 1, x0, y0, LUMA_LOG2, mode);
            let pred_cr = intra::predict_tu(&self.pic, 2, x0, y0, LUMA_LOG2, mode);
            let score = intra::sad(
                &self.planes.cb[cy * stride + cx..],
                stride,
                &pred_cb,
                CHROMA_CTB,
            ) + intra::sad(
                &self.planes.cr[cy * stride + cx..],
                stride,
                &pred_cr,
                CHROMA_CTB,
            );
            if score < best_sad {
                best_sad = score;
                best_idx = idx;
            }
        }
        let mode = intra::chroma_mode_from_idx(luma_mode, best_idx);
        let qp_c = chroma_qp(self.qp);
        let pred_cb = intra::predict_tu(&self.pic, 1, x0, y0, LUMA_LOG2, mode);
        let cb = code_block(
            &self.planes.cb[cy * stride + cx..],
            stride,
            &pred_cb,
            CHROMA_LOG2,
            qp_c,
        );
        let pred_cr = intra::predict_tu(&self.pic, 2, x0, y0, LUMA_LOG2, mode);
        let cr = code_block(
            &self.planes.cr[cy * stride + cx..],
            stride,
            &pred_cr,
            CHROMA_LOG2,
            qp_c,
        );
        (best_idx, cb, cr)
    }

    /// prev_intra_luma_pred_flag, then mpm_idx or rem_intra_luma_pred_mode.
    fn encode_luma_mode(&mut self, x0: usize, y0: usize, mode: u8) {
        let cands = intra::mpm_candidates(&self.ipm, self.min_pu_width, x0, y0, y0 > 0, x0 > 0);
        if let Some(idx) = cands.iter().position(|&c| c == mode) {
            self.encode_bin(ctx::PREV_INTRA_LUMA_PRED_FLAG_OFFSET, true);
            for i in 0..2 {
                let bin = idx > i;
                self.encode_bypass(bin);
                if !bin {
                    break;
                }
            }
        } else {
            self.encode_bin(ctx::PREV_INTRA_LUMA_PRED_FLAG_OFFSET, false);
            let mut sorted = cands;
            sorted.sort_unstable();
            let less = sorted.iter().filter(|&&c| c < mode).count() as u32;
            self.encode_bypass_bits(u32::from(mode) - less, 5);
        }
    }

    /// intra_chroma_pred_mode: one context bin plus two bypass bins.
    fn encode_chroma_mode(&mut self, idx: u8) {
        if idx == 4 {
            self.encode_bin(ctx::INTRA_CHROMA_PRED_MODE_OFFSET, false);
        } else {
            self.encode_bin(ctx::INTRA_CHROMA_PRED_MODE_OFFSET, true);
            self.encode_bypass_bits(u32::from(idx), 2);
        }
    }
}

/// Transform-code one block: forward transform, quantisation, analysis and
/// decoder-exact reconstruction.
fn code_block(src: &[u8], stride: usize, pred: &[u16], log2: u32, qp: i32) -> CodedBlock {
    let size = 1usize << log2;
    let residual: Vec<i32> = (0..size * size)
        .map(|i| i32::from(src[(i / size) * stride + i % size]) - i32::from(pred[i]))
        .collect();
    let fdct = transform::forward(&residual, log2);
    let levels = transform::quantize(&fdct, log2, qp);
    let info = coeff::analyse(&levels, log2, ScanType::Diag);
    let recon_residual = match info {
        Some(info) => transform::reconstruct(&levels, log2, qp, 8, info.max_xy, info.col_limit),
        None => vec![0i16; size * size],
    };
    let recon: Vec<u16> = pred
        .iter()
        .zip(recon_residual.iter())
        .map(|(&p, &r)| (i32::from(p) + i32::from(r)).clamp(0, 255) as u16)
        .collect();
    CodedBlock {
        levels,
        info,
        recon,
    }
}

/// HEVC Main-profile intra encoder producing Annex B IDR pictures.
pub struct HevcEncoder {
    params: EncoderParams,
    qp: i32,
    force_pcm: bool,
    pcm_fallback: bool,
    /// Reconstruction of the last encoded picture (test diagnostics).
    #[cfg(test)]
    last_recon: Option<[Vec<u8>; 3]>,
    pending: VecDeque<Frame>,
    draining: bool,
    vps_rbsp: Vec<u8>,
    sps_rbsp: Vec<u8>,
    pps_rbsp: Vec<u8>,
}

impl HevcEncoder {
    pub fn new(builder: &EncoderBuilder) -> Result<Self> {
        if builder.width == 0 || builder.height == 0 {
            return Err(Error::InvalidArgument);
        }
        if !matches!(
            builder.pixel_format,
            PixelFormat::None | PixelFormat::Yuv420p
        ) {
            return Err(Error::InvalidArgument);
        }
        let params = EncoderParams::new(builder.width, builder.height)?;
        let qp = match builder.options.get_i64("qp") {
            Some(qp) => i32::try_from(qp.clamp(0, 51)).map_err(|_| Error::InvalidArgument)?,
            None => DEFAULT_QP,
        };
        let force_pcm = matches!(builder.options.get("intra"), Some("pcm")) || qp <= 0;
        let pcm_fallback = builder.options.get_bool("pcm_fallback").unwrap_or(true);
        Ok(Self {
            vps_rbsp: params.vps_rbsp(),
            sps_rbsp: params.sps_rbsp(),
            pps_rbsp: params.pps_rbsp(),
            params,
            qp,
            force_pcm,
            pcm_fallback,
            #[cfg(test)]
            last_recon: None,
            pending: VecDeque::new(),
            draining: false,
        })
    }

    /// Slice header (H.265 7.3.6.1) for the IDR I slice, followed by the
    /// CABAC slice data (7.3.8.1).
    fn slice_rbsp(&mut self, planes: &PackedPlanes) -> Vec<u8> {
        let ctb_count = self.params.ctb_width * self.params.ctb_height;
        let mut bw = BitWriter::with_capacity(32);
        // slice_segment_header()
        bw.put_bit(true); // first_slice_segment_in_pic_flag
        bw.put_bit(false); // no_output_of_prior_pics_flag (IRAP)
        bw.put_ue(0); // slice_pic_parameter_set_id
        bw.put_ue(2); // slice_type: I
        bw.put_se(self.qp - 26); // slice_qp_delta (init_qp_minus26 = 0)
        bw.byte_alignment();

        let mut writer = SliceCoder::new(
            &self.params,
            planes,
            self.qp,
            self.force_pcm,
            self.pcm_fallback,
            ctb_count,
        );
        let slice_data = writer.encode_picture();
        #[cfg(test)]
        {
            self.last_recon = Some(writer.pic.to_u8_planes());
        }

        let mut out = bw.into_bytes();
        out.extend_from_slice(&slice_data);
        out
    }

    fn encode_frame(&mut self, frame: &Frame) -> Result<Packet> {
        let video = frame.video().ok_or(Error::InvalidData)?;
        if video.width != self.params.width || video.height != self.params.height {
            return Err(Error::InvalidArgument);
        }
        let planes = PackedPlanes::from_frame(video)?;
        let slice_rbsp = self.slice_rbsp(&planes);

        let mut data = Vec::with_capacity(
            self.vps_rbsp.len() + self.sps_rbsp.len() + self.pps_rbsp.len() + slice_rbsp.len() + 64,
        );
        data.extend_from_slice(&nal_to_annexb(NAL_TYPE_VPS, &self.vps_rbsp));
        data.extend_from_slice(&nal_to_annexb(NAL_TYPE_SPS, &self.sps_rbsp));
        data.extend_from_slice(&nal_to_annexb(NAL_TYPE_PPS, &self.pps_rbsp));
        data.extend_from_slice(&nal_to_annexb(NAL_TYPE_IDR_W_RADL, &slice_rbsp));

        let mut packet = Packet::from_slice(&data);
        packet.pts = frame.pts;
        packet.dts = frame.pts;
        packet.duration = frame.duration;
        packet.flags = PacketFlags::KEY;
        Ok(packet)
    }
}

impl Encoder for HevcEncoder {
    fn send_frame(&mut self, frame: Option<&Frame>) -> Result<()> {
        match frame {
            Some(frame) => {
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
        if let Some(frame) = self.pending.pop_front() {
            self.encode_frame(&frame)
        } else if self.draining {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }

    fn flush(&mut self) {
        self.pending.clear();
        self.draining = false;
    }
}

struct HevcEncoderFactory;

impl EncoderFactory for HevcEncoderFactory {
    fn descriptor(&self) -> &EncoderDescriptor {
        static DESC: EncoderDescriptor = EncoderDescriptor {
            codec_id: CodecId::Hevc,
            name: "hevc",
            long_name: "HEVC / H.265 intra encoder",
            media_type: MediaType::Video,
            capabilities: CodecCapabilities::empty(),
            properties: CodecProperties::INTRA_ONLY,
            supported_sample_formats: &[],
            supported_pixel_formats: &[PixelFormat::Yuv420p],
            priority: 100,
        };
        &DESC
    }

    fn create(&self, builder: EncoderBuilder) -> Result<Box<dyn Encoder>> {
        Ok(Box::new(HevcEncoder::new(&builder)?))
    }
}

inventory::submit!(&HevcEncoderFactory as &dyn EncoderFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_codec::decoder::{CodecParameters, Decoder};
    use oxmpeg_codec_hevc::HevcDecoder;
    use oxmpeg_core::frame::FramePlane;

    fn frame(width: u32, height: u32, f: impl Fn(u32, u32) -> u8) -> Frame {
        let mut frame = Frame::new_video(width, height, PixelFormat::Yuv420p);
        let video = frame.video_mut().unwrap();
        let cw = width.div_ceil(2);
        let ch = height.div_ceil(2);
        for (w, h, g) in [
            (width, height, &f as &dyn Fn(u32, u32) -> u8),
            (cw, ch, &f),
            (cw, ch, &f),
        ] {
            let mut data = Vec::with_capacity((w * h) as usize);
            for y in 0..h {
                for x in 0..w {
                    data.push(g(x, y));
                }
            }
            video.planes.push(FramePlane {
                buffer: oxmpeg_core::buffer::Buffer::from_slice(&data),
                offset: 0,
                linesize: w as usize,
            });
        }
        frame
    }

    fn builder(width: u32, height: u32, qp: i64) -> EncoderBuilder {
        let mut b = EncoderBuilder::new(CodecId::Hevc, MediaType::Video);
        b.width = width;
        b.height = height;
        b.pixel_format = PixelFormat::Yuv420p;
        b.options.set("qp", qp.to_string());
        b
    }

    fn encode_packet(enc: &mut HevcEncoder, f: &Frame) -> Vec<u8> {
        enc.send_frame(Some(f)).unwrap();
        enc.send_frame(None).unwrap();
        let pkt = enc.receive_packet().unwrap();
        pkt.data.data().to_vec()
    }

    fn decode(annexb: &[u8]) -> Frame {
        let params = CodecParameters::new(CodecId::Hevc, MediaType::Video);
        let mut dec = HevcDecoder::new(params).unwrap();
        let mut pkt = oxmpeg_core::packet::Packet::from_slice(annexb);
        pkt.pts = 0;
        dec.send_packet(Some(&pkt)).unwrap();
        dec.send_packet(None).unwrap();
        dec.receive_frame().unwrap()
    }

    #[test]
    fn flat_frame_decodes_flat() {
        let f = frame(16, 16, |_, _| 128);
        let mut enc = HevcEncoder::new(&builder(16, 16, 26)).unwrap();
        let data = encode_packet(&mut enc, &f);
        let dec = decode(&data);
        let v = dec.video().unwrap();
        let p = &v.planes[0];
        let bytes = p.buffer.data();
        assert!(
            bytes[p.offset..p.offset + 16]
                .iter()
                .all(|&s| s.abs_diff(128) <= 3)
        );
    }

    /// The encoder's prediction-loop reconstruction must equal the samples
    /// the decoder produces, sample for sample, on a multi-CTB picture.
    #[test]
    fn reconstruction_matches_decoder() {
        let f = frame(64, 48, |x, y| ((x * 5 + y * 11) % 256) as u8);
        let mut enc = HevcEncoder::new(&builder(64, 48, 26)).unwrap();
        let data = encode_packet(&mut enc, &f);
        let dec = decode(&data);
        let recon = enc.last_recon.as_ref().unwrap();
        let v = dec.video().unwrap();
        for c in 0..3 {
            let p = &v.planes[c];
            let bytes = p.buffer.data();
            let shift = usize::from(c > 0);
            let w = (v.width as usize) >> shift;
            let h = (v.height as usize) >> shift;
            for y in 0..h {
                for x in 0..w {
                    let dv = bytes[p.offset + y * p.linesize + x];
                    let rv = recon[c][y * w + x];
                    assert_eq!(dv, rv, "plane {c} ({x},{y})");
                }
            }
        }
    }

    /// A lower QP must reconstruct closer to the source than a higher one.
    #[test]
    fn lower_qp_reduces_error() {
        let f = frame(64, 48, |x, y| ((x * 7 + y * 13) % 256) as u8);
        let mut errors = Vec::new();
        for qp in [40i64, 26] {
            let mut enc = HevcEncoder::new(&builder(64, 48, qp)).unwrap();
            let data = encode_packet(&mut enc, &f);
            let dec = decode(&data);
            let v = dec.video().unwrap();
            let mut sse = 0u64;
            let src = f.video().unwrap();
            for c in 0..3 {
                let p = &v.planes[c];
                let sp = &src.planes[c];
                let bytes = p.buffer.data();
                let sbytes = sp.buffer.data();
                let shift = usize::from(c > 0);
                let w = (v.width as usize) >> shift;
                let h = (v.height as usize) >> shift;
                for y in 0..h {
                    for x in 0..w {
                        let a = i64::from(sbytes[sp.offset + y * sp.linesize + x]);
                        let b = i64::from(bytes[p.offset + y * p.linesize + x]);
                        sse += ((a - b) * (a - b)) as u64;
                    }
                }
            }
            errors.push(sse);
        }
        assert!(
            errors[1] < errors[0],
            "QP 26 SSE {} vs QP 40 SSE {}",
            errors[1],
            errors[0]
        );
    }
}
