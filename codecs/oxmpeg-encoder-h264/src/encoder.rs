//! H.264/AVC encoder: single-slice IDR I pictures followed by P pictures
//! that predict from the previous reconstruction, with CAVLC (Baseline or
//! High profile) or CABAC (Main profile) entropy coding.
//!
//! The first picture is an IDR I picture; later pictures are P pictures
//! unless the `gop` option asks for periodic IDRs. P macroblocks are coded as
//! P_Skip, P_L0_16x16 or I_16x16 (with an I_PCM fallback), chosen by a
//! rate-distortion comparison. Parameter sets are repeated before every IDR
//! picture so each IDR is independently decodable. Output is Annex B
//! (start-code delimited NAL units).

use std::collections::VecDeque;

use oxmpeg_codec::descriptor::{CodecCapabilities, CodecProperties};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder, EncoderDescriptor};
use oxmpeg_codec::registry::EncoderFactory;
use oxmpeg_codec_h264::deblock::{self, MbDeblockInfo, PictureBuffer, SliceDeblockParams};
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame, VideoFrameData};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::pixel_format::PixelFormat;

use crate::bitwriter::BitWriter;
use crate::cabac_syntax::CabacSlice;
use crate::mb::{IntraModes, MbCoder, PcmMode};
use crate::nal::{
    NAL_TYPE_IDR, NAL_TYPE_NON_IDR, NAL_TYPE_PPS, NAL_TYPE_SPS, nal_to_annexb, nal_to_raw,
};
use crate::params::EncoderParams;
use crate::picture::PaddedPlanes;
use crate::rate_control::{RateControl, resolve_bitrate, resolve_fps};

/// Default quantization parameter.
const DEFAULT_QP: u8 = 26;

/// QP the PPS `pic_init_qp_minus26 = 0` makes the slice QP base.
const SLICE_QP_BASE: i32 = 26;

/// frame_num and pic_order_cnt modulus: the SPS signals
/// `log2_max_frame_num_minus4 = 0` and `log2_max_pic_order_cnt_lsb_minus4 = 0`.
const MAX_FRAME_NUM: u32 = 16;

/// A refined P_8x8 picture must reconstruct at least this percentage better
/// (after deblocking) than the plain P_8x8 choice to be kept.
const REFINE_MARGIN_PCT: u64 = 95;

/// One picture being encoded: the padded source and the reconstructed samples
/// that prediction reads from.
struct Picture {
    source: PaddedPlanes,
    recon: PaddedPlanes,
}

impl Picture {
    fn new(video: &VideoFrameData, mb_width: u32, mb_height: u32) -> Result<Self> {
        let source = PaddedPlanes::from_frame(video, mb_width, mb_height)?;
        let recon = source.clone();
        Ok(Self { source, recon })
    }
}

/// H.264 Baseline encoder producing Annex B IDR and P pictures.
pub struct H264Encoder {
    params: EncoderParams,
    /// Picture quantization parameter for the next picture. With rate
    /// control this is recomputed from the base QP before every picture.
    qp: u8,
    /// Requested target bitrate in bits/s; `None` keeps the QP fixed.
    target_bitrate: Option<u64>,
    /// Frame rate the bitrate target is split into bits per frame.
    frame_rate: f64,
    /// Bitrate rate controller, when a target bitrate was requested.
    rate_control: Option<RateControl>,
    /// Code every macroblock as I_PCM (lossless, all pictures IDR).
    force_pcm: bool,
    /// Allow the rate-distortion I_PCM fallback for I_16x16 macroblocks.
    pcm_fallback: bool,
    /// Distinguishes consecutive IDR pictures (H.264 7.4.3).
    idr_pic_id: u32,
    /// Distance between IDR pictures; 0 keeps a single IDR at the start.
    gop: u32,
    /// Code slices with CABAC (Main profile) instead of CAVLC.
    cabac: bool,
    /// Whether P macroblocks may use 8x8 partitions (P_8x8).
    p8x8: bool,
    /// Whether P macroblocks may use 16x8 / 8x16 partitions.
    p16x8: bool,
    /// Whether P_8x8 partitions may be split into 8x4, 4x8 or 4x4
    /// sub-partitions by rate-distortion comparison.
    p8x8_sub: bool,
    /// Whether the in-loop deblocking filter runs (and is signalled).
    deblock: bool,
    /// Intra modes offered to the rate-distortion decision.
    intra: IntraModes,
    /// Whether the High profile PPS `transform_8x8_mode_flag` is signalled.
    transform_8x8_mode: bool,
    /// Pictures encoded so far.
    frame_index: u32,
    /// `frame_num` of the next picture (H.264 7.4.3).
    frame_num: u32,
    /// `pic_order_cnt_lsb` of the next picture.
    poc_lsb: u32,
    /// Reconstruction of the previous picture, the P-slice reference.
    reference: Option<PaddedPlanes>,
    pending: VecDeque<Frame>,
    draining: bool,
    /// Parameter set RBSPs, written once per session.
    sps_rbsp: Vec<u8>,
    pps_rbsp: Vec<u8>,
}

impl H264Encoder {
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
            Some(qp) => u8::try_from(qp.clamp(0, 51)).map_err(|_| Error::InvalidArgument)?,
            None => DEFAULT_QP,
        };
        let force_pcm = match builder.options.get("intra") {
            Some("pcm") => true,
            Some("i16x16") | None => false,
            Some(_) => return Err(Error::InvalidArgument),
        };
        // `intra = i16x16` restricts the intra coder to I_16x16; otherwise the
        // I_NxN modes are enabled by their own options.
        let restricted = matches!(builder.options.get("intra"), Some("i16x16"));
        let i4x4 = !restricted && builder.options.get_bool("i4x4").unwrap_or(true);
        let i8x8 = !restricted && builder.options.get_bool("i8x8").unwrap_or(false);
        let pcm_fallback = builder.options.get_bool("pcm_fallback").unwrap_or(true);
        let p8x8 = builder.options.get_bool("p8x8").unwrap_or(true);
        let p8x8_sub = builder.options.get_bool("p8x8_sub").unwrap_or(true);
        let p16x8 = builder.options.get_bool("p16x8").unwrap_or(true);
        let deblock = builder.options.get_bool("deblock").unwrap_or(true);
        let gop = match builder.options.get_i64("gop") {
            Some(gop) if gop >= 0 => u32::try_from(gop).map_err(|_| Error::InvalidArgument)?,
            Some(_) => return Err(Error::InvalidArgument),
            None => 0,
        };

        let cabac = match builder.options.get("entropy") {
            Some("cavlc") | None => false,
            Some("cabac") => true,
            Some(_) => return Err(Error::InvalidArgument),
        };
        if cabac && force_pcm {
            // I_PCM in CABAC slices is not implemented by this encoder.
            return Err(Error::InvalidArgument);
        }
        // CABAC coding here covers the 4x4-transform modes only (see the
        // cabac_syntax module), so it always signals the Main profile: the
        // I_8x8 transform and with it the High profile stay CAVLC-only.
        let i8x8 = i8x8 && !cabac;

        // Rate control (see rate_control.rs): a target bitrate turns the
        // fixed `qp` into the base QP the controller adjusts around.
        let target_bitrate = resolve_bitrate(builder)?;
        let frame_rate = resolve_fps(builder)?;
        let rate_control = target_bitrate.map(|br| RateControl::new(br, frame_rate, qp));

        let mut params = params;
        params.high_profile = i8x8;
        params.cabac = cabac;
        let sps_rbsp = params.sps_rbsp();
        let pps_rbsp = params.pps_rbsp();
        Ok(Self {
            params,
            qp,
            target_bitrate,
            frame_rate,
            rate_control,
            force_pcm,
            pcm_fallback,
            cabac,
            idr_pic_id: 0,
            gop,
            p8x8,
            p16x8,
            p8x8_sub,
            deblock,
            intra: IntraModes { i4x4, i8x8 },
            transform_8x8_mode: i8x8,
            frame_index: 0,
            frame_num: 0,
            poc_lsb: 0,
            reference: None,
            pending: VecDeque::new(),
            draining: false,
            sps_rbsp,
            pps_rbsp,
        })
    }

    /// How I_PCM may be used in this session.
    fn pcm_mode(&self) -> PcmMode {
        if self.force_pcm {
            PcmMode::Force
        } else if self.pcm_fallback {
            PcmMode::Fallback
        } else {
            PcmMode::Off
        }
    }

    /// Slice header for an IDR I slice (H.264 7.3.3).
    fn slice_header_idr(&self, bw: &mut BitWriter, filter: bool) {
        bw.put_ue(0); // first_mb_in_slice
        bw.put_ue(7); // slice_type: I, and all slices of the picture have this type
        bw.put_ue(0); // pic_parameter_set_id
        bw.put_bits(0, 4); // frame_num: must be 0 for an IDR picture
        bw.put_ue(self.idr_pic_id); // idr_pic_id
        bw.put_bits(0, 4); // pic_order_cnt_lsb: PicOrderCnt is 0 for IDR
        // dec_ref_pic_marking(), IdrPicFlag = 1
        bw.put_bit(false); // no_output_of_prior_pics_flag
        bw.put_bit(false); // long_term_reference_flag
        bw.put_se(i32::from(self.qp) - SLICE_QP_BASE); // slice_qp_delta
        self.put_deblocking_header(bw, filter);
    }

    /// Whether the in-loop deblocking filter may run for this session.
    ///
    /// Forced I_PCM mode always disables it: I_PCM is documented as lossless,
    /// and the deblocking filter would modify the reconstructed samples.
    fn deblock_enabled(&self) -> bool {
        self.deblock && !self.force_pcm
    }

    /// `disable_deblocking_filter_idc` and the offset fields that follow it
    /// (H.264 7.3.3).
    fn put_deblocking_header(&self, bw: &mut BitWriter, filter: bool) {
        if !filter {
            bw.put_ue(1); // disable_deblocking_filter_idc: filter disabled
        } else {
            bw.put_ue(0); // disable_deblocking_filter_idc: filter enabled
            bw.put_se(0); // slice_alpha_c0_offset_div2
            bw.put_se(0); // slice_beta_offset_div2
        }
    }

    /// Slice header for a non-IDR P slice with one active reference and no
    /// list modification (H.264 7.3.3).
    fn slice_header_p(&self, bw: &mut BitWriter, filter: bool) {
        bw.put_ue(0); // first_mb_in_slice
        bw.put_ue(0); // slice_type: P, and all slices of the picture have this type
        bw.put_ue(0); // pic_parameter_set_id
        bw.put_bits(self.frame_num, 4); // frame_num
        bw.put_bits(self.poc_lsb, 4); // pic_order_cnt_lsb
        bw.put_bit(false); // num_ref_idx_active_override_flag: PPS default (1)
        bw.put_bit(false); // ref_pic_list_modification_flag_l0
        // dec_ref_pic_marking(), IdrPicFlag = 0: sliding window
        bw.put_bit(false); // adaptive_ref_pic_marking_mode_flag
        if self.cabac {
            bw.put_ue(0); // cabac_init_idc: P/B init table 0
        }
        bw.put_se(i32::from(self.qp) - SLICE_QP_BASE); // slice_qp_delta
        self.put_deblocking_header(bw, filter);
    }

    /// Align the slice header with `cabac_alignment_one_bit` (H.264 7.3.3).
    fn cabac_align(bw: &mut BitWriter) {
        while !bw.is_byte_aligned() {
            bw.put_bit(true);
        }
    }

    /// One IDR I picture: every macroblock is I_16x16 or I_PCM.
    fn i_slice_rbsp(&self, picture: &mut Picture, filter: bool) -> (Vec<u8>, Vec<MbDeblockInfo>) {
        let mut bw = BitWriter::with_capacity(
            16 + (self.params.mb_width * self.params.mb_height) as usize * 384,
        );
        self.slice_header_idr(&mut bw, filter);
        let pcm = self.pcm_mode();
        let mut coder = MbCoder::new(
            self.params.mb_width as usize,
            self.params.mb_height as usize,
            self.qp,
            self.p8x8,
            self.p8x8_sub,
            self.p16x8,
            self.intra,
            self.transform_8x8_mode,
        );
        if self.cabac {
            Self::cabac_align(&mut bw);
            let mut cabac = CabacSlice::new(
                self.params.mb_width as usize,
                self.params.mb_height as usize,
                self.qp,
                true,
                0,
            );
            let total = self.params.mb_width * self.params.mb_height;
            let mut coded = 0;
            for mb_y in 0..self.params.mb_height as usize {
                for mb_x in 0..self.params.mb_width as usize {
                    coder.encode_mb_cabac(
                        &mut cabac,
                        &picture.source,
                        &mut picture.recon,
                        mb_x,
                        mb_y,
                    );
                    coded += 1;
                    cabac.end_of_slice(coded == total);
                }
            }
            let mut data = bw.into_bytes();
            data.extend(cabac.finish());
            return (data, coder.deblock_info());
        }
        for mb_y in 0..self.params.mb_height as usize {
            for mb_x in 0..self.params.mb_width as usize {
                coder.encode_mb(
                    &mut bw,
                    &picture.source,
                    &mut picture.recon,
                    mb_x,
                    mb_y,
                    pcm,
                );
            }
        }
        bw.rbsp_trailing_bits();
        (bw.into_bytes(), coder.deblock_info())
    }

    /// One P picture: every macroblock is P_Skip, P_L0_16x16, P_8x8 or intra,
    /// with skip runs coded as `mb_skip_run` (H.264 7.3.4). Returns the slice
    /// RBSP and the deblock info of the reconstruction that was kept.
    ///
    /// When P_8x8 is enabled and selected somewhere, the picture is also coded
    /// without 8x8 partitions and the reconstruction with the lower squared
    /// error is kept: at a fixed QP, a rate-distortion win that reconstructs
    /// worse would lower PSNR. Sub-partition refinement then has to beat that
    /// choice by a margin on the deblocked output, because a marginal win can
    /// drift the reference without paying for itself on later pictures.
    fn p_slice_rbsp(&self, picture: &mut Picture, filter: bool) -> (Vec<u8>, Vec<MbDeblockInfo>) {
        let recon_start = picture.recon.clone();
        let (rbsp, used_p8x8, used_p16x8, info) =
            self.p_slice_pass(picture, self.p8x8, false, self.p16x8, filter);
        let mut best = (rbsp, picture.recon.clone(), info);
        let mut best_ssd = self.visible_ssd(&picture.source, &best.1);
        // At a fixed QP, a rate-distortion partition win that reconstructs
        // worse would lower PSNR. Fall back to the coarser coding whenever it
        // reconstructs better: first without 8x8 partitions, then without
        // 16x8/8x16 as well (plain 16x16 inter).
        let mut best_used_p16x8 = used_p16x8;
        if self.p8x8 && used_p8x8 {
            picture.recon = recon_start.clone();
            let (rbsp, _, used16, info) =
                self.p_slice_pass(picture, false, false, self.p16x8, filter);
            let ssd = self.visible_ssd(&picture.source, &picture.recon);
            if ssd < best_ssd {
                best_ssd = ssd;
                best = (rbsp, picture.recon.clone(), info);
                best_used_p16x8 = used16;
            }
        }
        if self.p16x8 && best_used_p16x8 {
            picture.recon = recon_start.clone();
            let (rbsp, _, _, info) = self.p_slice_pass(picture, false, false, false, filter);
            let ssd = self.visible_ssd(&picture.source, &picture.recon);
            if ssd < best_ssd {
                best_ssd = ssd;
                best = (rbsp, picture.recon.clone(), info);
            }
        }
        if self.p8x8_sub && used_p8x8 {
            picture.recon = recon_start;
            let (rbsp, _, _, info) = self.p_slice_pass(picture, true, true, self.p16x8, filter);
            let recon = picture.recon.clone();
            let ssd = self.visible_ssd(&picture.source, &recon);
            let ssd_out = self.deblocked_ssd(&picture.source, &recon, &info, filter);
            let best_out = self.deblocked_ssd(&picture.source, &best.1, &best.2, filter);
            // Both the pre-filter error and the deblocked output must improve,
            // the latter by a margin.
            if ssd < best_ssd && ssd_out * 100 < best_out * REFINE_MARGIN_PCT {
                best = (rbsp, recon, info);
            }
        }
        picture.recon = best.1;
        (best.0, best.2)
    }

    /// Squared error of the reconstruction after in-loop deblocking, i.e. of
    /// the picture a decoder outputs.
    fn deblocked_ssd(
        &self,
        source: &PaddedPlanes,
        recon: &PaddedPlanes,
        mb_info: &[MbDeblockInfo],
        filter: bool,
    ) -> u64 {
        if !filter {
            return self.visible_ssd(source, recon);
        }
        let mut filtered = recon.clone();
        self.deblock_picture(&mut filtered, mb_info);
        self.visible_ssd(source, &filtered)
    }

    /// One coding pass over a P picture, returning the slice RBSP, whether
    /// P_8x8 was used and the per-MB deblock info.
    fn p_slice_pass(
        &self,
        picture: &mut Picture,
        allow_p8x8: bool,
        sub_p8x8: bool,
        allow_p16x8: bool,
        filter: bool,
    ) -> (Vec<u8>, bool, bool, Vec<MbDeblockInfo>) {
        let mut bw = BitWriter::with_capacity(
            16 + (self.params.mb_width * self.params.mb_height) as usize * 384,
        );
        self.slice_header_p(&mut bw, filter);
        let pcm = self.pcm_mode();
        let mut coder = MbCoder::new(
            self.params.mb_width as usize,
            self.params.mb_height as usize,
            self.qp,
            allow_p8x8,
            sub_p8x8,
            allow_p16x8,
            self.intra,
            self.transform_8x8_mode,
        );
        let reference = self
            .reference
            .as_ref()
            .expect("a P picture is only coded after a reference picture");
        if self.cabac {
            Self::cabac_align(&mut bw);
            let mut cabac = CabacSlice::new(
                self.params.mb_width as usize,
                self.params.mb_height as usize,
                self.qp,
                false,
                0,
            );
            let total = self.params.mb_width * self.params.mb_height;
            let mut coded = 0;
            for mb_y in 0..self.params.mb_height as usize {
                for mb_x in 0..self.params.mb_width as usize {
                    coder.encode_p_mb_cabac(
                        &mut cabac,
                        &picture.source,
                        &mut picture.recon,
                        reference,
                        mb_x,
                        mb_y,
                    );
                    coded += 1;
                    cabac.end_of_slice(coded == total);
                }
            }
            let mut data = bw.into_bytes();
            data.extend(cabac.finish());
            return (data, false, coder.used_p16x8(), coder.deblock_info());
        }
        let mut skip_run = 0u32;
        for mb_y in 0..self.params.mb_height as usize {
            for mb_x in 0..self.params.mb_width as usize {
                skip_run = coder.encode_p_mb(
                    &mut bw,
                    &picture.source,
                    &mut picture.recon,
                    reference,
                    mb_x,
                    mb_y,
                    pcm,
                    skip_run,
                );
            }
        }
        if skip_run > 0 {
            bw.put_ue(skip_run);
        }
        bw.rbsp_trailing_bits();
        (
            bw.into_bytes(),
            coder.used_p8x8(),
            coder.used_p16x8(),
            coder.deblock_info(),
        )
    }

    /// Applies the in-loop deblocking filter to a reconstructed picture.
    ///
    /// The decoder's own implementation runs over a `PictureBuffer`, so the
    /// planes are moved into one (same stride: macroblock width times 16/8)
    /// and back. `SliceDeblockParams::default()` is exactly what the emitted
    /// slice header signals: filter enabled, zero alpha/beta offsets, no
    /// chroma QP offset, 8-bit.
    fn deblock_picture(&self, recon: &mut PaddedPlanes, mb_info: &[MbDeblockInfo]) {
        let mb_width = self.params.mb_width;
        let mb_height = self.params.mb_height;
        let mut pic = PictureBuffer {
            y: std::mem::take(&mut recon.luma),
            u: std::mem::take(&mut recon.cb),
            v: std::mem::take(&mut recon.cr),
            y_stride: mb_width as usize * 16,
            uv_stride: mb_width as usize * 8,
            width: mb_width * 16,
            height: mb_height * 16,
            mb_width,
            mb_height,
            ..PictureBuffer::empty()
        };
        let slice_params = [SliceDeblockParams::default()];
        let slice_table = vec![0u16; mb_info.len()];
        for mb_y in 0..mb_height {
            deblock::deblock_row(
                &mut pic,
                mb_info,
                &slice_table,
                &slice_params,
                mb_y,
                mb_width,
            );
        }
        recon.luma = pic.y;
        recon.cb = pic.u;
        recon.cr = pic.v;
    }

    /// Squared error between source and reconstruction over the visible
    /// picture area; the macroblock padding is not part of the PSNR.
    fn visible_ssd(&self, source: &PaddedPlanes, recon: &PaddedPlanes) -> u64 {
        let stride = self.params.mb_width as usize * 16;
        let chroma_stride = self.params.mb_width as usize * 8;
        let width = self.params.width as usize;
        let height = self.params.height as usize;
        let mut ssd = 0u64;
        for y in 0..height {
            for x in 0..width {
                let idx = y * stride + x;
                ssd += u64::from(source.luma[idx].abs_diff(recon.luma[idx])).pow(2);
            }
        }
        for y in 0..height.div_ceil(2) {
            for x in 0..width.div_ceil(2) {
                let idx = y * chroma_stride + x;
                ssd += u64::from(source.cb[idx].abs_diff(recon.cb[idx])).pow(2);
                ssd += u64::from(source.cr[idx].abs_diff(recon.cr[idx])).pow(2);
            }
        }
        ssd
    }

    /// QP currently in effect for the next picture.
    pub fn current_qp(&self) -> u8 {
        self.qp
    }

    /// Requested target bitrate in bits/s, if rate control is enabled.
    pub fn target_bitrate(&self) -> Option<u64> {
        self.target_bitrate
    }

    /// Mean bitrate actually produced so far, in bits/s, if rate control is
    /// enabled and at least one picture has been coded.
    pub fn achieved_bitrate(&self) -> Option<f64> {
        let rc = self.rate_control.as_ref()?;
        rc.achieved_bitrate(self.frame_rate)
    }

    fn encode_frame(&mut self, frame: &Frame) -> Result<Packet> {
        // Rate control sets this picture's QP from the sizes of the pictures
        // coded so far; the first picture keeps the base QP.
        if let Some(rc) = &self.rate_control {
            self.qp = rc.qp_for_next();
        }
        let video = frame.video().ok_or(Error::InvalidData)?;
        if video.width != self.params.width || video.height != self.params.height {
            return Err(Error::InvalidArgument);
        }
        let mut picture = Picture::new(video, self.params.mb_width, self.params.mb_height)?;
        let is_idr = self.force_pcm
            || self.reference.is_none()
            || (self.gop > 0 && self.frame_index.is_multiple_of(self.gop));

        let mut data = Vec::with_capacity(
            self.sps_rbsp.len() + self.pps_rbsp.len() + 64 + picture.source.luma.len() / 8,
        );
        if is_idr {
            data.extend_from_slice(&nal_to_annexb(3, NAL_TYPE_SPS, &self.sps_rbsp));
            data.extend_from_slice(&nal_to_annexb(3, NAL_TYPE_PPS, &self.pps_rbsp));
        }
        let filter = self.deblock_enabled();
        let (slice_rbsp, mb_info) = if is_idr {
            let coded = self.i_slice_rbsp(&mut picture, filter);
            self.idr_pic_id ^= 1;
            self.frame_num = 1;
            self.poc_lsb = 2;
            coded
        } else {
            let coded = self.p_slice_rbsp(&mut picture, filter);
            self.frame_num = (self.frame_num + 1) % MAX_FRAME_NUM;
            self.poc_lsb = (self.poc_lsb + 2) % MAX_FRAME_NUM;
            coded
        };
        // In-loop deblocking: the reference for later pictures is the
        // filtered reconstruction, exactly what a decoder stores. The
        // picture's own intra prediction already ran on the unfiltered
        // samples, matching the decoder's one-row-delayed filtering.
        if filter {
            self.deblock_picture(&mut picture.recon, &mb_info);
        }
        data.extend_from_slice(&nal_to_annexb(
            2,
            if is_idr {
                NAL_TYPE_IDR
            } else {
                NAL_TYPE_NON_IDR
            },
            &slice_rbsp,
        ));

        self.frame_index += 1;
        self.reference = Some(picture.recon);

        // The coded size includes parameter sets on IDR pictures, as it
        // would in the stream a muxer writes.
        if let Some(rc) = &mut self.rate_control {
            rc.record((data.len() * 8) as u64);
        }

        let mut packet = Packet::from_slice(&data);
        packet.pts = frame.pts;
        packet.dts = frame.pts;
        packet.duration = frame.duration;
        packet.flags = if is_idr {
            PacketFlags::KEY
        } else {
            PacketFlags::empty()
        };
        Ok(packet)
    }
}

impl Encoder for H264Encoder {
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

    fn extradata(&self) -> Option<Vec<u8>> {
        // avcC decoder configuration record (ISO/IEC 14496-15 5.3.3.1).
        let sps_nal = nal_to_raw(3, NAL_TYPE_SPS, &self.sps_rbsp);
        let pps_nal = nal_to_raw(3, NAL_TYPE_PPS, &self.pps_rbsp);
        let mut out = Vec::with_capacity(11 + sps_nal.len() + pps_nal.len());
        out.push(1); // configurationVersion
        out.push(if self.params.high_profile {
            100
        } else if self.cabac {
            77
        } else {
            66
        });
        out.push(0); // profile_compatibility
        out.push(self.params.level_idc); // AVCLevelIndication
        out.push(0xFF); // reserved (6) | lengthSizeMinusOne = 3
        out.push(0xE1); // reserved (3) | numOfSequenceParameterSets = 1
        out.extend_from_slice(&(sps_nal.len() as u16).to_be_bytes());
        out.extend_from_slice(&sps_nal);
        out.push(1); // numOfPictureParameterSets
        out.extend_from_slice(&(pps_nal.len() as u16).to_be_bytes());
        out.extend_from_slice(&pps_nal);
        Some(out)
    }
}

struct H264EncoderFactory;

impl EncoderFactory for H264EncoderFactory {
    fn descriptor(&self) -> &EncoderDescriptor {
        static DESC: EncoderDescriptor = EncoderDescriptor {
            codec_id: CodecId::H264,
            name: "h264",
            long_name: "H.264 / AVC encoder",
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
        Ok(Box::new(H264Encoder::new(&builder)?))
    }
}

inventory::submit!(&H264EncoderFactory as &dyn EncoderFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_codec::decoder::{CodecParameters, Decoder};
    use oxmpeg_codec_h264::decoder::H264Decoder;
    use oxmpeg_core::buffer::Buffer;
    use oxmpeg_core::frame::{Frame, FramePlane};

    /// One plane of the synthetic test picture: dimensions plus a sample
    /// generator `f(x, y, t)`.
    type PlanePattern = (u32, u32, fn(u32, u32, u32) -> u8);

    /// A deterministic YUV 4:2:0 test picture that pans with `t`, so P
    /// pictures see real motion and a mix of skip, inter and intra MBs.
    fn test_frame(width: u32, height: u32, t: u32) -> Frame {
        let mut frame = Frame::new_video(width, height, PixelFormat::Yuv420p);
        let video = frame.video_mut().unwrap();
        let planes: [PlanePattern; 3] = [
            (width, height, |x, y, t| {
                (x.wrapping_mul(7) ^ y.wrapping_mul(13) ^ t.wrapping_mul(29) ^ ((x + t) * (y + 1)))
                    as u8
            }),
            (width / 2, height / 2, |x, y, t| {
                (x * 3 + y * 5 + t * 11) as u8
            }),
            (width / 2, height / 2, |x, y, t| (x + y * 2 + t * 7) as u8),
        ];
        for (w, h, f) in planes {
            let mut data = Vec::with_capacity((w * h) as usize);
            for y in 0..h {
                for x in 0..w {
                    data.push(f(x, y, t));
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

    /// Encodes five pictures at QP 40 (where the deblocking filter is
    /// active), returning the decoded frames and the encoder's reference
    /// reconstruction after each picture.
    fn encode_and_decode(deblock: bool, i8x8: bool) -> (Vec<Frame>, Vec<PaddedPlanes>, u32, u32) {
        const W: u32 = 48;
        const H: u32 = 32;
        let mut builder = EncoderBuilder::new(CodecId::H264, MediaType::Video);
        builder.width = W;
        builder.height = H;
        builder.pixel_format = PixelFormat::Yuv420p;
        builder.options.set("qp", "40");
        if !deblock {
            builder.options.set("deblock", "0");
        }
        if i8x8 {
            builder.options.set("i8x8", "1");
        }
        let mut enc = H264Encoder::new(&builder).unwrap();
        let mut dec =
            H264Decoder::new(CodecParameters::new(CodecId::H264, MediaType::Video)).unwrap();

        let mut packets = Vec::new();
        let mut references = Vec::new();
        for t in 0..5u32 {
            let frame = test_frame(W, H, t);
            let packet = enc.encode_frame(&frame).unwrap();
            let mut pkt = Packet::from_slice(packet.data.data());
            pkt.pts = i64::from(t);
            packets.push(pkt);
            references.push(enc.reference.clone().unwrap());
        }

        let mut decoded = Vec::new();
        for pkt in &packets {
            dec.send_packet(Some(pkt)).unwrap();
            while let Ok(frame) = dec.receive_frame() {
                decoded.push(frame);
            }
        }
        dec.send_packet(None).unwrap();
        while let Ok(frame) = dec.receive_frame() {
            decoded.push(frame);
        }
        assert_eq!(decoded.len(), references.len());
        (decoded, references, W, H)
    }

    /// The three planes of a decoded frame as tightly packed yuv420p.
    fn packed(frame: &Frame) -> Vec<u8> {
        let video = frame.video().unwrap();
        let mut out = Vec::new();
        for plane_idx in 0..3usize {
            let plane = &video.planes[plane_idx];
            let (w, h) = if plane_idx == 0 {
                (video.width as usize, video.height as usize)
            } else {
                (
                    video.width.div_ceil(2) as usize,
                    video.height.div_ceil(2) as usize,
                )
            };
            for y in 0..h {
                for x in 0..w {
                    out.push(plane.buffer.data()[plane.offset + y * plane.linesize + x]);
                }
            }
        }
        out
    }

    /// Compare one decoded frame with the encoder's reference reconstruction.
    fn assert_reference_matches(
        frame: &Frame,
        reference: &PaddedPlanes,
        t: usize,
        width: u32,
        height: u32,
    ) {
        let luma_stride = (width as usize).div_ceil(16) * 16;
        let chroma_stride = luma_stride / 2;
        let video = frame.video().unwrap();
        let plane = &video.planes[0];
        for y in 0..height as usize {
            for x in 0..width as usize {
                let d = plane.buffer.data()[plane.offset + y * plane.linesize + x];
                assert_eq!(
                    d,
                    reference.luma[y * luma_stride + x],
                    "frame {t} luma ({x},{y})"
                );
            }
        }
        for (plane_idx, source) in [(1usize, &reference.cb), (2, &reference.cr)] {
            let plane = &video.planes[plane_idx];
            for y in 0..(height / 2) as usize {
                for x in 0..(width / 2) as usize {
                    let d = plane.buffer.data()[plane.offset + y * plane.linesize + x];
                    assert_eq!(
                        d,
                        source[y * chroma_stride + x],
                        "frame {t} plane {plane_idx} ({x},{y})"
                    );
                }
            }
        }
    }

    /// The encoder's reference reconstruction (deblocked in-loop) must equal
    /// what the decoder reconstructs from the same bitstream, picture by
    /// picture: that is what keeps P pictures predicting from the samples the
    /// decoder sees. Checked with the filter on and off.
    #[test]
    fn deblocked_reference_matches_decoder_reconstruction() {
        let (on_decoded, on_refs, width, height) = encode_and_decode(true, false);
        let (off_decoded, off_refs, _, _) = encode_and_decode(false, false);

        // The filter must actually alter this content, otherwise the
        // comparison would be vacuous.
        let changed = on_decoded
            .iter()
            .zip(&off_decoded)
            .any(|(a, b)| packed(a) != packed(b));
        assert!(changed, "deblocking did not alter the decoded picture");

        for (decoded, references) in [(&on_decoded, &on_refs), (&off_decoded, &off_refs)] {
            for (t, (frame, reference)) in decoded.iter().zip(references).enumerate() {
                assert_reference_matches(frame, reference, t, width, height);
            }
        }
    }

    /// Same invariant with the High profile 8x8 transform enabled: the
    /// encoder's reference must stay equal to the decoder's reconstruction,
    /// including the 8x8-transform deblocking edges.
    #[test]
    fn i8x8_reference_matches_decoder_reconstruction() {
        for deblock in [true, false] {
            let (decoded, references, width, height) = encode_and_decode(deblock, true);
            for (t, (frame, reference)) in decoded.iter().zip(&references).enumerate() {
                assert_reference_matches(frame, reference, t, width, height);
            }
        }
    }
}
