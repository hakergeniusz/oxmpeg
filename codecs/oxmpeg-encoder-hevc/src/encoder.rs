//! HEVC/H.265 encoder with IDR intra and P inter pictures.
//!
//! The first picture is a single-slice IDR_W_RADL intra picture; later
//! pictures are single-slice P pictures that predict from the previous
//! reconstructions (the SPS short-term RPS lists the last `refs` pictures,
//! active in L0 in POC order; `refs` defaults to one).
//! Pictures are made of 16x16 CTBs, each a coding quadtree of 16x16 and 8x8
//! coding units:
//!
//! - intra CUs are 2Nx2N with one luma transform block and half-size chroma
//!   blocks (`max_transform_hierarchy_depth_intra = 0`), or NxN at the 8x8
//!   minimum CB (four 4x4 luma PUs, one 4x4 chroma block per plane) when the
//!   rate-distortion comparison prefers it;
//! - inter CUs are P_L0_16x16 (`part_mode = PART_2Nx2N`), either merge/skip
//!   (candidate list derived exactly like the decoder's) or AMVP (MVP from
//!   the AMVP candidate list, signalled MVD), with luma/chroma motion
//!   compensation through the decoder's DSP kernels;
//! - each P CTB picks intra or inter by rate-distortion cost.
//!
//! Residuals are forward-transformed, quantised and coded with the CABAC
//! residual syntax of H.265 7.3.8.11. The reconstruction loop uses the
//! decoder's own kernels for inverse transform, intra prediction and motion
//! compensation, so the encoder's prediction buffer holds exactly the
//! samples the decoder will reconstruct bit for bit.
//!
//! I_PCM (7.3.8.7) is kept as a lossless fallback for `qp = 0` and as a forced
//! mode; forced-PCM sessions stay intra-only (every picture is an IDR).

use std::collections::{BTreeMap, VecDeque};

use oxmpeg_codec::descriptor::{CodecCapabilities, CodecProperties};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder, EncoderDescriptor};
use oxmpeg_codec::registry::EncoderFactory;
use oxmpeg_codec_hevc::filter::{boundary_strengths, filter_picture};
use oxmpeg_codec_hevc::picture::{PAD as HEVC_PAD, Picture as HevcPicture};
use oxmpeg_codec_hevc_cabac::ScanType;
use oxmpeg_codec_hevc_cabac::tables::{HEVC_CONTEXTS, INIT_VALUES, ctx};
use oxmpeg_codec_hevc_dsp::sao::{SaoParams, SaoType};
use oxmpeg_codec_hevc_ps::{Pps, SliceHeader, SliceType, Sps, parse_pps, parse_sps};
use oxmpeg_codec_hevc_refs::{
    HevcFrame, L0, L1, Mv, MvField, MvFieldTable, NeighbourAvailability, NeighbourCtbFlags,
    PartMode, PredFlag, RefGeometry, RefPicList, TemporalCtx, set_neighbour_available,
};
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame, FramePlane, VideoFrameData};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::pixel_format::PixelFormat;

use crate::bitwriter::BitWriter;
use crate::cabac::{CabacEncoder, init_context};
use crate::coeff::{self, ResidualInfo, ResidualParams};
use crate::inter::{self, Block, MvCtx, PredBlock, RefPicture};
use crate::intra::{self, Picture};
use crate::nal::{
    NAL_TYPE_IDR_W_RADL, NAL_TYPE_PPS, NAL_TYPE_SPS, NAL_TYPE_TRAIL_R, NAL_TYPE_VPS, nal_to_annexb,
};
use crate::params::{CTB_SIZE, EncoderParams};
use crate::rate_control::{
    RateControl, resolve_bitrate, resolve_fps, resolve_i_qp_offset, resolve_vbv,
};
use crate::sao::{self, SaoPlan};
use crate::transform::{self, chroma_qp};

/// Chroma samples per CTB side for 4:2:0.
const CHROMA_CTB: usize = CTB_SIZE as usize / 2;
/// Inter partition of one CU, the alternatives the RD search compares.
/// `P2Nx2N` is the only partition H.265 allows above the minimum CB unless
/// asymmetric motion partitions are enabled; the four `Amp*` variants are
/// then allowed too (never at the minimum CB size).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InterPart {
    P2Nx2N,
    P2NxN,
    PNx2N,
    Amp2NxnU,
    Amp2NxnD,
    AmpNLx2N,
    AmpNRx2N,
}

impl InterPart {
    fn is_2n2n(self) -> bool {
        self == InterPart::P2Nx2N
    }
}

/// Intra part-mode policy (`intra_part` option): RD choice (default), or a
/// forced mode for tests and A/B comparisons.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IntraPart {
    Auto,
    Force2Nx2N,
    ForceNxN,
}
/// Quantiser used when the caller sets no `qp` option.
const DEFAULT_QP: i32 = 26;
/// `log2` of the CTB size.
const CTB_LOG2: u32 = 4;
/// Maximum number of merge candidates (`five_minus_max_num_merge_cand = 0`).
const MAX_MERGE_CAND: u32 = 5;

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

/// The chosen intra coding of one CTB: the signalled modes and their blocks.
struct IntraCoding {
    luma_mode: u8,
    luma: CodedBlock,
    chroma_idx: u8,
    cb: CodedBlock,
    cr: CodedBlock,
}

/// Best explicit-AMVP alternative for one PU in one reference list.
struct AmvpChoice {
    ref_idx: usize,
    mv: Mv,
    mvp_flag: bool,
    mvd: Mv,
    pred: PredBlock,
    sse: u64,
    /// Approximate syntax cost in bins (MVD, ref_idx, mvp flag).
    penalty: f64,
}

/// Setup for one picture's slice data writer.
struct SliceSetup<'a> {
    params: &'a EncoderParams,
    planes: &'a PackedPlanes,
    qp: i32,
    force_pcm: bool,
    pcm_fallback: bool,
    /// True for the non-IDR P slice.
    p_slice: bool,
    /// Reconstructed reference pictures in L0 order (index 0 is the most
    /// recent, POC-1). Empty for an IDR picture.
    references: &'a [RefPicture],
    geo: &'a RefGeometry,
    /// Parsed SPS/PPS of the stream being written (for deblocking).
    sps: &'a Sps,
    pps: &'a Pps,
    sh: SliceHeader,
    rpl: [RefPicList; 2],
    /// SAO parameters to code and apply, `None` for the analysis pass.
    sao: Option<SaoPlan>,
    /// Intra part-mode policy.
    intra_part: IntraPart,
}

/// Per-picture coding state of the slice data writer.
///
/// Cloned for rate-distortion trials: every field is part of the decoder's
/// parse state (CABAC engine and contexts, written bits, reconstruction,
/// neighbour maps), so a trial encodes into an isolated copy and the winner
/// is kept by swapping the copy back in.
#[derive(Clone)]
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
    p_slice: bool,
    references: &'a [RefPicture],
    rpl: [RefPicList; 2],
    /// Per-PU motion-vector fields of the current picture (decoder's `tab_mvf`).
    mvf: MvFieldTable,
    /// Per minimum-CB skip flags (decoder's `skip_flag`).
    skip_flags: Vec<u8>,
    geo: &'a RefGeometry,
    sps: &'a Sps,
    pps: &'a Pps,
    sh: SliceHeader,
    min_cb_width: usize,
    /// Per minimum-TB luma CBF (decoder's `cbf_luma`).
    cbf_luma: Vec<u8>,
    /// Per minimum-PU PCM map (decoder's `is_pcm`).
    is_pcm: Vec<u8>,
    /// Per minimum-CB coding-tree depth (decoder's `tab_ct_depth`).
    ct_depth: Vec<u8>,
    /// Boundary-strength calls the decoder makes while parsing this picture,
    /// in coding order: `(x, y, log2_trafo_size)`.
    cu_events: Vec<(usize, usize, u32)>,
    /// SAO parameters to code and apply, `None` for the analysis pass.
    sao: Option<SaoPlan>,
    /// Intra part-mode policy.
    intra_part: IntraPart,
}

impl<'a> SliceCoder<'a> {
    fn new(setup: SliceSetup<'a>, ctb_count: u32) -> Self {
        let qp = setup.qp;
        // I/P/B slices use initType 0/1/2 (9.3.2.2); cabac_init_flag is 0.
        let init_type = match setup.sh.slice_type {
            SliceType::I => 0,
            SliceType::P => 1,
            SliceType::B => 2,
        };
        let mut ctx = [0u8; HEVC_CONTEXTS];
        for (i, &init) in INIT_VALUES[init_type].iter().enumerate() {
            ctx[i] = init_context(init, qp);
        }
        let min_pu_width = setup.params.width as usize >> setup.sps.log2_min_pu_size;
        let min_pu_height = setup.params.height as usize >> setup.sps.log2_min_pu_size;
        let min_cb_width = setup.params.width as usize >> setup.sps.log2_min_cb_size;
        let min_cb_height = setup.params.height as usize >> setup.sps.log2_min_cb_size;
        let min_tb_width = setup.sps.min_tb_width as usize;
        let min_tb_height = setup.sps.min_tb_height as usize;
        Self {
            params: setup.params,
            planes: setup.planes,
            qp,
            force_pcm: setup.force_pcm,
            pcm_fallback: setup.pcm_fallback,
            bw: BitWriter::with_capacity(16 + ctb_count as usize * 128),
            cabac: CabacEncoder::new(),
            ctx,
            pic: Picture::new(setup.params.width as usize, setup.params.height as usize),
            ipm: vec![1u8; min_pu_width * min_pu_height],
            min_pu_width,
            p_slice: setup.p_slice,
            references: setup.references,
            rpl: setup.rpl,
            mvf: MvFieldTable::new(min_pu_width, min_pu_height),
            skip_flags: vec![0u8; min_cb_width * min_cb_height],
            geo: setup.geo,
            sps: setup.sps,
            pps: setup.pps,
            sh: setup.sh,
            min_cb_width,
            cbf_luma: vec![0u8; min_tb_width * min_tb_height],
            is_pcm: vec![0u8; (min_pu_width + 1) * (min_pu_height + 1)],
            ct_depth: vec![0u8; min_cb_width * min_cb_height],
            cu_events: Vec::new(),
            sao: setup.sao,
            intra_part: setup.intra_part,
        }
    }

    /// Written-bit count plus the CABAC engine's pending fractional bits.
    fn rate_state(&self) -> (usize, f64) {
        (self.bw.bits_written(), self.cabac.pending_cost())
    }

    /// Bits spent since `before`, as a fractional rate for RD costs.
    fn rate_delta(&self, before: (usize, f64)) -> f64 {
        (self.bw.bits_written() - before.0) as f64 + (self.cabac.pending_cost() - before.1)
    }

    /// Squared error of the stored reconstruction against the source over
    /// one CU (all three planes).
    fn cu_sse(&self, x0: usize, y0: usize, log2: u32) -> u64 {
        let size = 1usize << log2;
        let csize = size >> 1;
        let stride = self.params.width as usize;
        let cstride = stride / 2;
        let mut sse = plane_sse(
            &self.planes.luma[y0 * stride + x0..],
            stride,
            &self.pic.planes[0],
            self.pic.widths[0],
            x0,
            y0,
            size,
            size,
        );
        for (c, src) in [(1usize, &self.planes.cb), (2, &self.planes.cr)] {
            sse += plane_sse(
                &src[(y0 / 2) * cstride + x0 / 2..],
                cstride,
                &self.pic.planes[c],
                self.pic.widths[c],
                x0 / 2,
                y0 / 2,
                csize,
                csize,
            );
        }
        sse
    }

    /// Fill the per-minimum-CB depth map over one CU, like the decoder's
    /// `set_ct_depth`.
    fn set_ct_depth(&mut self, x0: usize, y0: usize, log2: u32, depth: u8) {
        let log2_min_cb = self.sps.log2_min_cb_size;
        let n = (1usize << log2) >> log2_min_cb;
        let x_cb = x0 >> log2_min_cb;
        let y_cb = y0 >> log2_min_cb;
        for j in 0..n {
            for i in 0..n {
                if let Some(v) = self
                    .ct_depth
                    .get_mut((y_cb + j) * self.min_cb_width + x_cb + i)
                {
                    *v = depth;
                }
            }
        }
    }

    /// Depth of the minimum CB containing `(x, y)`, 0 when unavailable
    /// (the decoder's `ct_depth_at`).
    fn ct_depth_at(&self, x: isize, y: isize) -> u8 {
        if x < 0 || y < 0 {
            return 0;
        }
        let s = self.sps.log2_min_cb_size;
        let x_cb = (x as usize) >> s;
        let y_cb = (y as usize) >> s;
        self.ct_depth
            .get(y_cb * self.min_cb_width + x_cb)
            .copied()
            .unwrap_or(0)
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
                self.write_sao_params(ctb as usize, ctb_x > 0, ctb_y > 0);
                if self.p_slice {
                    self.encode_coding_tree(x0, y0, CTB_LOG2, 0);
                } else {
                    self.encode_ctb_i(x0, y0);
                }
                ctb += 1;
                self.cabac.encode_terminate(&mut self.bw, ctb == ctb_count);
            }
        }
        if !self.sh.disable_deblocking_filter_flag || self.sao.is_some() {
            self.apply_filters();
        }
        // rbsp_slice_segment_trailing_bits(): the terminate-1 flush already
        // wrote the stop bit; only alignment zeros remain.
        self.bw.byte_align_zero();
        std::mem::take(&mut self.bw).into_bytes()
    }

    /// Run the decoder's in-loop filters over this picture's reconstruction:
    /// deblocking, then sample adaptive offset.
    ///
    /// Deblocking is normative and reads the reconstructed samples plus the
    /// per-4x4 boundary strengths, so the encoder rebuilds the tables the
    /// decoder derives while parsing this picture (QP, CU depth, skip and PCM
    /// maps, luma CBF, motion fields) and then calls the decoder's own
    /// `boundary_strengths` + `filter_picture`. SAO parameters chosen for this
    /// picture are handed to the same filter, which applies them after
    /// deblocking exactly like the decoder. The filtered samples are both the
    /// output reconstruction and the reference for the next picture, so
    /// encoder and decoder stay bit-identical.
    fn apply_filters(&mut self) {
        let sps = self.sps;
        let pps = self.pps;
        let width = self.pic.widths[0];
        let height = self.pic.heights[0];
        let ctb_count = (sps.ctb_width * sps.ctb_height) as usize;
        let mut dpic = HevcPicture::new(
            self.sh.poc,
            width,
            height,
            8,
            sps.chroma_format_idc,
            sps.min_cb_width as usize,
            sps.min_cb_height as usize,
            sps.min_tb_width as usize,
            sps.min_tb_height as usize,
            sps.min_pu_width as usize,
            sps.min_pu_height as usize,
            ctb_count,
        );
        for c in 0..3 {
            let (pw, ph) = dpic.plane_size[c];
            for y in 0..ph {
                let src = &self.pic.planes[c][y * self.pic.widths[c]..][..pw];
                let dst = (y + HEVC_PAD) * dpic.stride[c] + HEVC_PAD;
                dpic.planes[c][dst..dst + pw].copy_from_slice(src);
            }
        }
        dpic.qp_y_tab.fill(self.qp);
        dpic.skip_flag.copy_from_slice(&self.skip_flags);
        dpic.cbf_luma.copy_from_slice(&self.cbf_luma);
        dpic.is_pcm.copy_from_slice(&self.is_pcm);
        dpic.tab_ct_depth.copy_from_slice(&self.ct_depth);
        dpic.tab_mvf = self.mvf.clone();
        dpic.tab_slice_address.fill(0);
        dpic.tab_rpl.fill(self.rpl);
        dpic.deblock_beta.fill(self.sh.beta_offset);
        dpic.deblock_tc.fill(self.sh.tc_offset);
        dpic.deblock_disabled
            .fill(u8::from(self.sh.disable_deblocking_filter_flag));
        dpic.filter_slice_edges
            .fill(self.sh.slice_loop_filter_across_slices_enabled_flag);
        if let Some(plan) = &self.sao {
            dpic.sao.clone_from(plan);
        }

        // The decoder derives boundary strengths while parsing: once per CU
        // for CUs without a transform tree (skip / no residual / PCM), once
        // per leaf TU otherwise. `cu_events` recorded exactly the calls the
        // written syntax implies. With deblocking disabled the strengths stay
        // zero and the deblock pass of `filter_picture` is a no-op, but SAO
        // still has to run.
        if !self.sh.disable_deblocking_filter_flag {
            for &(x, y, log2) in &self.cu_events {
                boundary_strengths(
                    &mut dpic,
                    sps,
                    &self.rpl,
                    x as i32,
                    y as i32,
                    log2,
                    true,
                    Some(pps),
                );
            }
        }
        filter_picture(&mut dpic, sps, pps, &self.rpl)
            .expect("valid deblock parameters for this picture");

        for c in 0..3 {
            let (pw, ph) = dpic.plane_size[c];
            for y in 0..ph {
                let src = (y + HEVC_PAD) * dpic.stride[c] + HEVC_PAD;
                let filtered = &dpic.planes[c][src..src + pw];
                self.pic.planes[c][y * self.pic.widths[c]..][..pw].copy_from_slice(filtered);
            }
        }
    }

    /// Choose SAO parameters per CTB and component from the deblocked
    /// reconstruction against the source, minimising distortion plus a rate
    /// penalty. PCM CTBs are left unfiltered: the decoder restores their
    /// samples around SAO anyway.
    fn decide_sao(&self) -> SaoPlan {
        let ctb_width = self.params.ctb_width as usize;
        let ctb_height = self.params.ctb_height as usize;
        let luma_stride = self.params.width as usize;
        let chroma_stride = luma_stride / 2;
        let ctb = CTB_SIZE as usize;
        let lambda2 = self.lambda2();
        let mut plan = vec![SaoParams::default(); ctb_width * ctb_height];
        for ctb_y in 0..ctb_height {
            for ctb_x in 0..ctb_width {
                let rs = ctb_y * ctb_width + ctb_x;
                let x0 = ctb_x * ctb;
                let y0 = ctb_y * ctb;
                let min_pu = self.sps.log2_min_pu_size;
                if self.is_pcm[(y0 >> min_pu) * self.min_pu_width + (x0 >> min_pu)] != 0 {
                    continue;
                }
                let region = |c: usize, x0: usize, y0: usize, size: usize| sao::Region {
                    rec: &self.pic.planes[c],
                    rec_stride: self.pic.widths[c],
                    rec_width: self.pic.widths[c],
                    rec_height: self.pic.heights[c],
                    src: match c {
                        0 => &self.planes.luma,
                        1 => &self.planes.cb,
                        _ => &self.planes.cr,
                    },
                    src_stride: if c == 0 { luma_stride } else { chroma_stride },
                    x0,
                    y0,
                    width: size.min(self.pic.widths[c] - x0),
                    height: size.min(self.pic.heights[c] - y0),
                };
                let luma = region(0, x0, y0, ctb);
                let cb = region(1, x0 / 2, y0 / 2, CHROMA_CTB);
                let cr = region(2, x0 / 2, y0 / 2, CHROMA_CTB);
                let mut params = SaoParams::default();
                sao::decide_luma(&luma, lambda2).write_into(&mut params, 0);
                let (cb_choice, cr_choice) = sao::decide_chroma(&cb, &cr, lambda2);
                cb_choice.write_into(&mut params, 1);
                cr_choice.write_into(&mut params, 2);
                for c in 0..3 {
                    params
                        .compute_offset_vals(c, 0)
                        .expect("valid SAO component index");
                }
                plan[rs] = params;
            }
        }
        plan
    }

    /// `sao_param()` (H.265 7.3.8.3) for one CTB, from the pre-decided plan.
    ///
    /// Merge flags are written when the decided parameters equal the left or
    /// upper CTB's; a merged CTB then codes no further syntax.
    fn write_sao_params(&mut self, rs: usize, left: bool, up: bool) {
        let ctb_width = self.params.ctb_width as usize;
        let (cur, left_params, up_params) = match &self.sao {
            Some(plan) => (
                plan[rs].clone(),
                (left && !rs.is_multiple_of(ctb_width)).then(|| plan[rs - 1].clone()),
                (up && rs / ctb_width > 0).then(|| plan[rs - ctb_width].clone()),
            ),
            None => return,
        };
        let flags = self.sh.slice_sample_adaptive_offset_flag;
        let mut merge_left = false;
        let mut merge_up = false;
        if flags[0] || flags[1] {
            if let Some(l) = left_params {
                merge_left = cur == l;
                self.encode_bin(ctx::SAO_MERGE_FLAG_OFFSET, merge_left);
            }
            if let Some(u) = up_params
                && !merge_left
            {
                merge_up = cur == u;
                self.encode_bin(ctx::SAO_MERGE_FLAG_OFFSET, merge_up);
            }
        }
        if merge_left || merge_up {
            return;
        }
        for c_idx in 0..3 {
            if !flags[c_idx] {
                continue;
            }
            let sao_type = cur.type_idx[c_idx];
            if c_idx != 2 {
                let coded = sao_type != SaoType::NotApplied;
                self.encode_bin(ctx::SAO_TYPE_IDX_OFFSET, coded);
                if coded {
                    self.encode_bypass(sao_type == SaoType::Edge);
                }
            }
            if sao_type == SaoType::NotApplied {
                continue;
            }
            for i in 0..4 {
                self.write_sao_offset_abs(cur.offset_abs[c_idx][i]);
            }
            if sao_type == SaoType::Band {
                for i in 0..4 {
                    if cur.offset_abs[c_idx][i] != 0 {
                        self.encode_bypass(cur.offset_sign[c_idx][i] != 0);
                    }
                }
                self.encode_bypass_bits(u32::from(cur.band_position[c_idx]), 5);
            } else if c_idx != 2 {
                self.encode_bypass_bits(u32::from(cur.eo_class[c_idx]), 2);
            }
        }
    }

    /// Truncated-unary `sao_offset_abs` (cMax 7 at 8 bits).
    fn write_sao_offset_abs(&mut self, value: i32) {
        for _ in 0..value {
            self.encode_bypass(true);
        }
        if value < sao::MAX_OFFSET {
            self.encode_bypass(false);
        }
    }

    /// One IDR intra coding tree block.
    fn encode_ctb_i(&mut self, x0: usize, y0: usize) {
        if self.force_pcm || self.qp <= 0 {
            self.encode_pcm(x0, y0);
            self.set_ct_depth(x0, y0, CTB_LOG2, 0);
            self.cu_events.push((x0, y0, CTB_LOG2));
            return;
        }
        self.encode_coding_tree(x0, y0, CTB_LOG2, 0);
    }

    /// Recursive coding quadtree (H.265 7.3.8.4) with a rate-distortion
    /// choice at every depth: code the whole CU, or split it into four
    /// children. Both alternatives are encoded on a scratch copy of the full
    /// parse state (CABAC engine and contexts, bits, reconstruction and
    /// neighbour maps), so their costs are exact and the loser is discarded.
    fn encode_coding_tree(&mut self, x0: usize, y0: usize, log2: u32, depth: u32) {
        if log2 == self.sps.log2_min_cb_size {
            self.encode_cu(x0, y0, log2, depth);
            return;
        }
        // split_cu_flag context (8.4.3): whether the left/above minimum CB
        // belongs to a deeper coding tree than this node.
        let left_deeper =
            x0 > 0 && u32::from(self.ct_depth_at(x0 as isize - 1, y0 as isize)) > depth;
        let above_deeper =
            y0 > 0 && u32::from(self.ct_depth_at(x0 as isize, y0 as isize - 1)) > depth;
        let lambda2 = self.lambda2();

        // Alternative 1: the whole CU.
        let saved = self.clone();
        let rate0 = self.rate_state();
        self.encode_bin(
            ctx::SPLIT_CODING_UNIT_FLAG_OFFSET + left_deeper as usize + above_deeper as usize,
            false,
        );
        self.encode_cu(x0, y0, log2, depth);
        let cost_whole = self.cu_sse(x0, y0, log2) as f64 + lambda2 * self.rate_delta(rate0);
        let state_whole = self.clone();

        // Alternative 2: split into four children coded in z-order.
        *self = saved;
        let rate0 = self.rate_state();
        self.encode_bin(
            ctx::SPLIT_CODING_UNIT_FLAG_OFFSET + left_deeper as usize + above_deeper as usize,
            true,
        );
        let half = (1usize << log2) >> 1;
        let mut distortion = 0u64;
        for (dx, dy) in [(0, 0), (half, 0), (0, half), (half, half)] {
            self.encode_coding_tree(x0 + dx, y0 + dy, log2 - 1, depth + 1);
            distortion += self.cu_sse(x0 + dx, y0 + dy, log2 - 1);
        }
        let cost_split = distortion as f64 + lambda2 * self.rate_delta(rate0);

        if cost_whole <= cost_split {
            *self = state_whole;
        }
    }

    /// Code one coding unit and record the parse state the decoder will have
    /// after it (coding-tree depth and the boundary-strength call).
    fn encode_cu(&mut self, x0: usize, y0: usize, log2: u32, depth: u32) {
        // Each leaf coder records the boundary-strength calls the written
        // syntax implies (one per leaf transform unit).
        if self.p_slice {
            self.encode_cu_p(x0, y0, log2);
        } else {
            self.encode_cu_i(x0, y0, log2);
        }
        self.set_ct_depth(x0, y0, log2, depth as u8);
    }

    /// One IDR intra coding unit.
    fn encode_cu_i(&mut self, x0: usize, y0: usize, log2: u32) {
        if log2 == self.sps.log2_min_cb_size {
            self.encode_intra_min_cb(x0, y0, log2);
            return;
        }
        let (luma_mode, luma) = self.choose_luma(x0, y0, log2);
        let (chroma_idx, cb, cr) = self.choose_chroma(x0, y0, log2, luma_mode);
        let pcm_allowed =
            log2 >= self.sps.pcm.log2_min_pcm_cb_size && log2 <= self.sps.pcm.log2_max_pcm_cb_size;
        // I_PCM fallback: 8 bits per sample against the residual's distortion
        // and rate. `lambda^2 = 0.85 * 2^((qp-12)/3)`.
        if pcm_allowed && self.pcm_fallback && self.prefer_pcm(x0, y0, &luma, &cb, &cr) {
            self.encode_pcm(x0, y0);
            self.cu_events.push((x0, y0, log2));
            return;
        }

        // coding_unit(): above the minimum CB size intra part_mode is inferred
        // to PART_2Nx2N, so only pcm_flag follows.
        if pcm_allowed {
            self.cabac.encode_terminate(&mut self.bw, false);
        }

        self.encode_intra_body(
            x0,
            y0,
            log2,
            IntraCoding {
                luma_mode,
                luma,
                chroma_idx,
                cb,
                cr,
            },
        );
    }

    /// The intra CU payload after `part_mode`/`pcm_flag`.
    fn encode_intra_body(&mut self, x0: usize, y0: usize, log2: u32, coding: IntraCoding) {
        let IntraCoding {
            luma_mode,
            luma,
            chroma_idx,
            cb,
            cr,
        } = coding;
        let size = 1usize << log2;
        let csize = size >> 1;
        self.encode_luma_mode(x0, y0, luma_mode);
        self.encode_chroma_mode(chroma_idx);
        let chroma_mode = intra::chroma_mode_from_idx(luma_mode, chroma_idx);
        self.encode_residual_tree(
            x0,
            y0,
            log2,
            &luma,
            &cb,
            &cr,
            false,
            scan_for_mode(luma_mode, log2),
            scan_for_mode(chroma_mode, log2),
        );

        // Reconstruction: the decoder predicts each plane before adding its
        // residual, so store the final samples for all three planes.
        self.pic.store_block(0, x0, y0, size, &luma.recon);
        self.pic.store_block(1, x0 / 2, y0 / 2, csize, &cb.recon);
        self.pic.store_block(2, x0 / 2, y0 / 2, csize, &cr.recon);
        intra::update_ipm(
            &mut self.ipm,
            self.min_pu_width,
            self.sps.log2_min_pu_size,
            x0,
            y0,
            log2,
            luma_mode,
        );
        // One leaf transform unit: one boundary-strength call.
        self.cu_events.push((x0, y0, log2));
    }

    /// Intra part-mode rate-distortion choice at the minimum CB size (8x8),
    /// where H.265 allows PART_NxN: code the CU as 2Nx2N or as four 4x4 PUs.
    ///
    /// Both alternatives run on cloned parse state, so the winner keeps exact
    /// rate and reconstruction and the loser is discarded.
    fn encode_intra_min_cb(&mut self, x0: usize, y0: usize, log2: u32) {
        match self.intra_part {
            IntraPart::Force2Nx2N => {
                self.encode_intra_2nx2n_part(x0, y0, log2);
                return;
            }
            IntraPart::ForceNxN => {
                self.encode_intra_nxn(x0, y0, log2);
                return;
            }
            IntraPart::Auto => {}
        }
        let lambda2 = self.lambda2();
        let saved = self.clone();

        let rate0 = self.rate_state();
        self.encode_intra_2nx2n_part(x0, y0, log2);
        let cost_2nx2n = self.cu_sse(x0, y0, log2) as f64 + lambda2 * self.rate_delta(rate0);
        let state_2nx2n = self.clone();

        *self = saved;
        let rate0 = self.rate_state();
        self.encode_intra_nxn(x0, y0, log2);
        let cost_nxn = self.cu_sse(x0, y0, log2) as f64 + lambda2 * self.rate_delta(rate0);

        if cost_2nx2n <= cost_nxn {
            *self = state_2nx2n;
        }
    }

    /// One intra 2Nx2N CU at the minimum CB size: part_mode bin 1 (2Nx2N),
    /// then the usual luma/chroma mode decision and single transform tree.
    fn encode_intra_2nx2n_part(&mut self, x0: usize, y0: usize, log2: u32) {
        let (luma_mode, luma) = self.choose_luma(x0, y0, log2);
        let (chroma_idx, cb, cr) = self.choose_chroma(x0, y0, log2, luma_mode);
        self.encode_bin(ctx::PART_MODE_OFFSET, true);
        self.encode_intra_body(
            x0,
            y0,
            log2,
            IntraCoding {
                luma_mode,
                luma,
                chroma_idx,
                cb,
                cr,
            },
        );
    }

    /// One intra NxN CU (8.4.1), only possible at the minimum CB size: four
    /// 4x4 luma PUs with their own modes and a 4x4 chroma transform block per
    /// plane. The transform tree is the decoder's intra_split shape: the luma
    /// TU is forced to split at depth 0, and the chroma residual is coded with
    /// the last 4x4 luma TU.
    fn encode_intra_nxn(&mut self, x0: usize, y0: usize, log2: u32) {
        debug_assert_eq!(log2, self.sps.log2_min_cb_size);
        self.encode_bin(ctx::PART_MODE_OFFSET, false);
        let pu_log2 = log2 - 1;
        let pu = 1usize << pu_log2;
        let offsets = [(0usize, 0usize), (pu, 0), (0, pu), (pu, pu)];

        // Luma PUs in z order. Each mode is chosen against the neighbours
        // already reconstructed, then the PU is stored so the next one
        // predicts from it; the mode map is updated per PU for MPM derivation,
        // exactly like the decoder's luma_intra_pred_mode().
        let mut modes = [0u8; 4];
        let mut cands = [[0u8; 3]; 4];
        let mut blocks: Vec<CodedBlock> = Vec::with_capacity(4);
        for (k, &(dx, dy)) in offsets.iter().enumerate() {
            let (px, py) = (x0 + dx, y0 + dy);
            cands[k] = intra::mpm_candidates(
                &self.ipm,
                self.min_pu_width,
                self.sps.log2_min_pu_size,
                px,
                py,
                py > 0,
                px > 0,
            );
            let (mode, block) = self.choose_luma(px, py, pu_log2);
            self.pic.store_block(0, px, py, pu, &block.recon);
            intra::update_ipm(
                &mut self.ipm,
                self.min_pu_width,
                self.sps.log2_min_pu_size,
                px,
                py,
                pu_log2,
                mode,
            );
            modes[k] = mode;
            blocks.push(block);
        }
        // intra_prediction_unit(): every prev flag first, then one mode each.
        for k in 0..4 {
            self.encode_bin(
                ctx::PREV_INTRA_LUMA_PRED_FLAG_OFFSET,
                cands[k].contains(&modes[k]),
            );
        }
        for k in 0..4 {
            self.encode_luma_mode_cands(cands[k], modes[k]);
        }

        // One chroma mode for the CU, derived from the first luma PU
        // (8.4.1.2.1); its 4x4 blocks cover the whole CU.
        let (chroma_idx, cb, cr) = self.choose_chroma(x0, y0, log2, modes[0]);
        let chroma_mode = intra::chroma_mode_from_idx(modes[0], chroma_idx);
        self.encode_chroma_mode(chroma_idx);

        // transform_tree() at depth 0: chroma CBFs, then the forced luma
        // split into four 4x4 TUs. Depth-1 cbf_luma uses context offset 0.
        self.encode_bin(ctx::CBF_CB_CR_OFFSET, cb.info.is_some());
        self.encode_bin(ctx::CBF_CB_CR_OFFSET, cr.info.is_some());
        for (k, &(dx, dy)) in offsets.iter().enumerate() {
            let (px, py) = (x0 + dx, y0 + dy);
            let cbf_luma = blocks[k].info.is_some();
            self.encode_bin(ctx::CBF_LUMA_OFFSET, cbf_luma);
            if let Some(info) = blocks[k].info {
                self.encode_residual_block(
                    &blocks[k].levels,
                    &info,
                    0,
                    pu_log2,
                    scan_for_mode(modes[k], pu_log2),
                );
                self.mark_cbf_luma(px, py, pu_log2);
            }
            if k == 3 {
                for (c_idx, block) in [(1usize, &cb), (2usize, &cr)] {
                    if let Some(info) = block.info {
                        self.encode_residual_block(
                            &block.levels,
                            &info,
                            c_idx,
                            pu_log2,
                            scan_for_mode(chroma_mode, pu_log2),
                        );
                    }
                }
            }
            self.cu_events.push((px, py, pu_log2));
        }
        self.pic.store_block(1, x0 / 2, y0 / 2, pu, &cb.recon);
        self.pic.store_block(2, x0 / 2, y0 / 2, pu, &cr.recon);
    }

    /// One P-slice coding unit: intra or inter, chosen by RD cost.
    fn encode_cu_p(&mut self, x0: usize, y0: usize, log2: u32) {
        self.encode_cu_p_rd(x0, y0, log2);
    }

    /// flags (8.4.3), from the CTB neighbour flags.
    fn skip_inc(&self, x0: usize, y0: usize) -> usize {
        let x_ctb = (x0 / CTB_SIZE as usize) as i32;
        let y_ctb = (y0 / CTB_SIZE as usize) as i32;
        let flags = self.ctb_flags(x_ctb, y_ctb);
        let log2_min_cb = self.sps.log2_min_cb_size;
        let x_cb = x0 >> log2_min_cb;
        let y_cb = y0 >> log2_min_cb;
        let left_avail = flags.ctb_left_flag || (x0 & (CTB_SIZE as usize - 1)) != 0;
        let up_avail = flags.ctb_up_flag || (y0 & (CTB_SIZE as usize - 1)) != 0;
        let left_skip = left_avail && self.skip_at(x_cb, y_cb, -1, 0);
        let above_skip = up_avail && self.skip_at(x_cb, y_cb, 0, -1);
        left_skip as usize + above_skip as usize
    }

    /// Exact-RD decision for a P CU: the inter partitions the size allows
    /// (2Nx2N, 2NxN and Nx2N everywhere, the four AMP modes above the minimum
    /// CB when amp_enabled_flag is set) against the intra part modes. Every
    /// alternative is fully coded on a scratch copy of the parse state, so
    /// its rate is the real written bit count and its distortion the real
    /// reconstruction error; the winner's state is kept. Ties keep the
    /// earlier (simpler) alternative.
    fn encode_cu_p_rd(&mut self, x0: usize, y0: usize, log2: u32) {
        let lambda2 = self.lambda2();
        let skip_inc = self.skip_inc(x0, y0);
        let saved = self.clone();
        let mut best_cost = f64::INFINITY;
        let mut best_state: Option<Self> = None;

        let mut parts = vec![InterPart::P2Nx2N, InterPart::P2NxN, InterPart::PNx2N];
        // AMP needs a CU above the minimum CB size (7.3.8.5).
        if log2 > self.sps.log2_min_cb_size && self.sps.amp_enabled {
            parts.extend([
                InterPart::Amp2NxnU,
                InterPart::Amp2NxnD,
                InterPart::AmpNLx2N,
                InterPart::AmpNRx2N,
            ]);
        }
        for part in parts {
            *self = saved.clone();
            let rate0 = self.rate_state();
            self.code_inter_cu(x0, y0, log2, part, skip_inc);
            let cost = self.cu_sse(x0, y0, log2) as f64 + lambda2 * self.rate_delta(rate0);
            if cost < best_cost {
                best_cost = cost;
                best_state = Some(self.clone());
            }
        }

        let intra_alts: &[IntraPart] = match self.intra_part {
            IntraPart::Force2Nx2N => &[IntraPart::Force2Nx2N],
            IntraPart::ForceNxN => &[IntraPart::ForceNxN],
            IntraPart::Auto => &[IntraPart::Force2Nx2N, IntraPart::ForceNxN],
        };
        for &alt in intra_alts {
            // NxN intra exists only at the minimum CB size.
            if log2 > self.sps.log2_min_cb_size && alt == IntraPart::ForceNxN {
                continue;
            }
            *self = saved.clone();
            let rate0 = self.rate_state();
            self.encode_bin(ctx::SKIP_FLAG_OFFSET + skip_inc, false);
            self.encode_bin(ctx::PRED_MODE_FLAG_OFFSET, true);
            if log2 > self.sps.log2_min_cb_size {
                // Above the minimum CB intra part_mode is inferred 2Nx2N (no
                // bin); pcm_flag follows when the size allows PCM.
                let pcm_allowed = log2 >= self.sps.pcm.log2_min_pcm_cb_size
                    && log2 <= self.sps.pcm.log2_max_pcm_cb_size;
                let (luma_mode, luma) = self.choose_luma(x0, y0, log2);
                let (chroma_idx, cb, cr) = self.choose_chroma(x0, y0, log2, luma_mode);
                if pcm_allowed {
                    self.cabac.encode_terminate(&mut self.bw, false);
                }
                self.encode_intra_body(
                    x0,
                    y0,
                    log2,
                    IntraCoding {
                        luma_mode,
                        luma,
                        chroma_idx,
                        cb,
                        cr,
                    },
                );
            } else {
                match alt {
                    IntraPart::ForceNxN => self.encode_intra_nxn(x0, y0, log2),
                    _ => self.encode_intra_2nx2n_part(x0, y0, log2),
                }
            }
            let cost = self.cu_sse(x0, y0, log2) as f64 + lambda2 * self.rate_delta(rate0);
            if cost < best_cost {
                best_cost = cost;
                best_state = Some(self.clone());
            }
        }

        *self = best_state.expect("the 2Nx2N inter alternative is always coded");
    }

    /// Code one inter CU with the given PU partition.
    ///
    /// Each PU derives its own merge and AMVP candidates from the
    /// decoder-exact rules (\`oxmpeg-codec-hevc-refs\`), stores its motion field
    /// before the next PU is parsed (the decoder does the same, so later PUs
    /// see earlier ones), and contributes its motion-compensated prediction to
    /// the CU. The transform tree follows the partition: 2Nx2N keeps one TU at
    /// the CU size, every other partition forces the inter transform split
    /// (\`max_transform_hierarchy_depth_inter = 0\`), so a minimum-size CU codes
    /// four 4x4 luma TUs and the chroma residual rides on the last one.
    fn code_inter_cu(&mut self, x0: usize, y0: usize, log2: u32, part: InterPart, skip_inc: usize) {
        if self.sh.slice_type == SliceType::B {
            self.code_inter_cu_b(x0, y0, log2, part, skip_inc);
            return;
        }
        let size = 1usize << log2;
        let csize = size >> 1;
        let stride = self.params.width as usize;
        let cstride = stride / 2;
        let flags = self.ctb_flags(
            (x0 / CTB_SIZE as usize) as i32,
            (y0 / CTB_SIZE as usize) as i32,
        );
        let lambda2 = self.lambda2();
        let quarter = size / 4;
        // PU geometry exactly like the decoder's hls_coding_unit: nU/nD split
        // the 2NxN pair at a quarter from the top/bottom, nL/nR the Nx2N pair
        // at a quarter from the left/right.
        let (pu_list, pu_count, part_mode) = match part {
            InterPart::P2Nx2N => (
                [(x0, y0, size, size), (0, 0, 0, 0)],
                1usize,
                PartMode::N2Nx2N,
            ),
            InterPart::P2NxN => (
                [
                    (x0, y0, size, size / 2),
                    (x0, y0 + size / 2, size, size / 2),
                ],
                2,
                PartMode::N2xN,
            ),
            InterPart::PNx2N => (
                [
                    (x0, y0, size / 2, size),
                    (x0 + size / 2, y0, size / 2, size),
                ],
                2,
                PartMode::Nx2N,
            ),
            InterPart::Amp2NxnU => (
                [
                    (x0, y0, size, quarter),
                    (x0, y0 + quarter, size, size - quarter),
                ],
                2,
                PartMode::N2xnU,
            ),
            InterPart::Amp2NxnD => (
                [
                    (x0, y0, size, size - quarter),
                    (x0, y0 + size - quarter, size, quarter),
                ],
                2,
                PartMode::N2xnD,
            ),
            InterPart::AmpNLx2N => (
                [
                    (x0, y0, quarter, size),
                    (x0 + quarter, y0, size - quarter, size),
                ],
                2,
                PartMode::NLx2N,
            ),
            InterPart::AmpNRx2N => (
                [
                    (x0, y0, size - quarter, size),
                    (x0 + size - quarter, y0, quarter, size),
                ],
                2,
                PartMode::NRx2N,
            ),
        };

        struct PuChoice {
            merge: bool,
            merge_idx: usize,
            /// L0 reference index, coded only on the AMVP path.
            ref_idx: usize,
            mvd: Mv,
            mvp_flag: bool,
        }
        let mut choices: Vec<PuChoice> = Vec::with_capacity(pu_count);
        let mut luma_pred = vec![0u16; size * size];
        let mut cb_pred = vec![0u16; csize * csize];
        let mut cr_pred = vec![0u16; csize * csize];

        for (idx, &(px, py, pw, ph)) in pu_list[..pu_count].iter().enumerate() {
            // The decoder derives neighbour availability per PU, from the
            // PU's own geometry.
            let na = set_neighbour_available(
                px as i32, py as i32, pw as i32, ph as i32, CTB_LOG2, flags,
            );
            // Merge candidates: derive each index exactly like the decoder,
            // then score its motion-compensated prediction.
            let mut merge_mvs: Vec<Mv> = Vec::new();
            let mut best_merge: Option<(usize, MvField, PredBlock, u64)> = None;
            {
                let temporal = self.temporal_ctx();
                let mvc = MvCtx {
                    geo: self.geo,
                    na,
                    mvf: &self.mvf,
                    rpl: &self.rpl,
                    sh: &self.sh,
                    temporal: temporal.as_ref(),
                };
                for mi in 0..self.sh.max_num_merge_cand as usize {
                    let field = inter::merge_candidate(
                        &mvc, px as i32, py as i32, pw as i32, ph as i32, part_mode, idx, log2,
                        x0 as i32, y0 as i32, mi,
                    );
                    if !field.pred_flag.has_l0() {
                        continue;
                    }
                    let mv = field.mv[0];
                    merge_mvs.push(mv);
                    // A merge candidate carries its own reference index, so
                    // it is compensated from the picture it points at.
                    // Candidates naming a not-yet-existing reference (the
                    // first inter pictures) are kept in the list but never
                    // chosen: the encoder cannot predict them.
                    let Some(reference) = self.reference(L0, field.ref_idx[0].max(0) as usize)
                    else {
                        continue;
                    };
                    let pred = inter::mc_predict(reference, mv, Block::new(px, py, pw, ph));
                    let sse = self.pred_sse_block(&pred, px, py, pw, ph);
                    if best_merge.as_ref().is_none_or(|c| sse < c.3) {
                        best_merge = Some((mi, field, pred, sse));
                    }
                }
            }
            let (merge_idx, merge_field, merge_pred, merge_sse) =
                best_merge.expect("zero merge candidate always exists");

            // AMVP: motion search against every reference available so far,
            // charging the ref_idx syntax to the RD penalty, then keep the
            // best list index. The MVP derivation is per reference index,
            // exactly like the decoder's luma_mv_mvp_mode.
            let src_luma = &self.planes.luma[py * stride + px..];
            let block = Block::new(px, py, pw, ph);
            let num_refs = self.sh.nb_refs[L0] as usize;
            let mut best_amvp: Option<(usize, Mv, bool, Mv, PredBlock, u64, f64)> = None;
            for ref_idx in 0..num_refs {
                let Some(reference) = self.reference(L0, ref_idx) else {
                    continue;
                };
                let target = inter::motion_estimate(src_luma, stride, reference, &merge_mvs, block);
                let mvp = {
                    let temporal = self.temporal_ctx();
                    let mvc = MvCtx {
                        geo: self.geo,
                        na,
                        mvf: &self.mvf,
                        rpl: &self.rpl,
                        sh: &self.sh,
                        temporal: temporal.as_ref(),
                    };
                    inter::amvp_candidates(
                        &mvc, px as i32, py as i32, pw as i32, ph as i32, ref_idx, L0,
                    )
                };
                let dist = |a: Mv, b: Mv| -> i32 {
                    i32::from(a.x.wrapping_sub(b.x)).abs() + i32::from(a.y.wrapping_sub(b.y)).abs()
                };
                let (mvp_flag, mvp_sel) = if dist(target, mvp[0]) <= dist(target, mvp[1]) {
                    (false, mvp[0])
                } else {
                    (true, mvp[1])
                };
                let mvd = Mv {
                    x: target.x.wrapping_sub(mvp_sel.x),
                    y: target.y.wrapping_sub(mvp_sel.y),
                };
                let pred = inter::mc_predict(reference, target, block);
                let sse = self.pred_sse_block(&pred, px, py, pw, ph);
                let penalty = 4.0
                    + f64::from(mvd_bits(mvd))
                    + f64::from(ref_idx_bins(ref_idx, num_refs))
                    + if mvp_flag { 1.0 } else { 0.0 };
                let better = best_amvp
                    .as_ref()
                    .is_none_or(|c| sse as f64 + lambda2 * penalty < c.5 as f64 + lambda2 * c.6);
                if better {
                    best_amvp = Some((ref_idx, target, mvp_flag, mvd, pred, sse, penalty));
                }
            }
            let (amvp_ref_idx, target, mvp_flag, mvd, amvp_pred, amvp_sse, amvp_penalty) =
                best_amvp.expect("a P slice has at least one reference");
            // Prefer merge unless AMVP pays for its MVD with a clearly better
            // prediction.
            let merge_penalty = 2.0 + merge_idx as f64;
            let use_merge = merge_sse as f64 + lambda2 * merge_penalty
                <= amvp_sse as f64 + lambda2 * amvp_penalty;
            let pred = if use_merge { merge_pred } else { amvp_pred };
            let field = if use_merge {
                merge_field
            } else {
                MvField {
                    mv: [target, Mv::ZERO],
                    ref_idx: [amvp_ref_idx as i8, 0],
                    pred_flag: PredFlag::L0,
                }
            };
            // Compose the CU prediction from this PU's prediction.
            for yy in 0..ph {
                for xx in 0..pw {
                    luma_pred[(py - y0 + yy) * size + px - x0 + xx] = pred.luma[yy * pw + xx];
                }
            }
            let (cpw, cph) = (pw / 2, ph / 2);
            for yy in 0..cph {
                for xx in 0..cpw {
                    cb_pred[(py / 2 - y0 / 2 + yy) * csize + px / 2 - x0 / 2 + xx] =
                        pred.cb[yy * cpw + xx];
                    cr_pred[(py / 2 - y0 / 2 + yy) * csize + px / 2 - x0 / 2 + xx] =
                        pred.cr[yy * cpw + xx];
                }
            }
            // The decoder stores the PU's field before parsing the next PU.
            self.store_mvf_block(px, py, pw, ph, field);
            choices.push(PuChoice {
                merge: use_merge,
                merge_idx,
                ref_idx: amvp_ref_idx,
                mvd,
                mvp_flag,
            });
        }

        // Residuals. 2Nx2N keeps the single CU-sized luma TU with CU-sized
        // chroma; every other partition forces the depth-0 split, so four
        // child luma TUs are coded (8x8 for a 16x16 CU, 4x4 at the minimum).
        // Child TUs of 8x8 or more carry their own 4x4 chroma; 4x4 children
        // share one CU-sized chroma block coded with the last TU.
        let qp_c = chroma_qp(self.qp);
        let child_log2 = log2 - 1;
        let child_size = 1usize << child_log2;
        let mut luma_blocks: Vec<CodedBlock> = Vec::new();
        let mut cb_blocks: Vec<CodedBlock> = Vec::new();
        let mut cr_blocks: Vec<CodedBlock> = Vec::new();
        if part.is_2n2n() {
            luma_blocks.push(code_block(
                &self.planes.luma[y0 * stride + x0..],
                stride,
                &luma_pred,
                log2,
                self.qp,
                ScanType::Diag,
                0,
                false,
            ));
            cb_blocks.push(code_block(
                &self.planes.cb[(y0 / 2) * cstride + x0 / 2..],
                cstride,
                &cb_pred,
                log2 - 1,
                qp_c,
                ScanType::Diag,
                1,
                false,
            ));
            cr_blocks.push(code_block(
                &self.planes.cr[(y0 / 2) * cstride + x0 / 2..],
                cstride,
                &cr_pred,
                log2 - 1,
                qp_c,
                ScanType::Diag,
                2,
                false,
            ));
        } else {
            for k in 0..4usize {
                let tx = x0 + (k & 1) * child_size;
                let ty = y0 + (k >> 1) * child_size;
                let mut pred = vec![0u16; child_size * child_size];
                for yy in 0..child_size {
                    for xx in 0..child_size {
                        pred[yy * child_size + xx] =
                            luma_pred[(ty - y0 + yy) * size + tx - x0 + xx];
                    }
                }
                luma_blocks.push(code_block(
                    &self.planes.luma[ty * stride + tx..],
                    stride,
                    &pred,
                    child_log2,
                    self.qp,
                    ScanType::Diag,
                    0,
                    false,
                ));
                if child_log2 > 2 {
                    let cchild = child_size / 2;
                    let mut cpred_cb = vec![0u16; cchild * cchild];
                    let mut cpred_cr = vec![0u16; cchild * cchild];
                    for yy in 0..cchild {
                        for xx in 0..cchild {
                            cpred_cb[yy * cchild + xx] =
                                cb_pred[(ty / 2 - y0 / 2 + yy) * csize + tx / 2 - x0 / 2 + xx];
                            cpred_cr[yy * cchild + xx] =
                                cr_pred[(ty / 2 - y0 / 2 + yy) * csize + tx / 2 - x0 / 2 + xx];
                        }
                    }
                    cb_blocks.push(code_block(
                        &self.planes.cb[(ty / 2) * cstride + tx / 2..],
                        cstride,
                        &cpred_cb,
                        child_log2 - 1,
                        qp_c,
                        ScanType::Diag,
                        1,
                        false,
                    ));
                    cr_blocks.push(code_block(
                        &self.planes.cr[(ty / 2) * cstride + tx / 2..],
                        cstride,
                        &cpred_cr,
                        child_log2 - 1,
                        qp_c,
                        ScanType::Diag,
                        2,
                        false,
                    ));
                }
            }
            if child_log2 == 2 {
                // 4x4 luma children: no child chroma syntax, the CU's chroma
                // residual is coded with the last TU at the chroma origin.
                cb_blocks.push(code_block(
                    &self.planes.cb[(y0 / 2) * cstride + x0 / 2..],
                    cstride,
                    &cb_pred,
                    log2 - 1,
                    qp_c,
                    ScanType::Diag,
                    1,
                    false,
                ));
                cr_blocks.push(code_block(
                    &self.planes.cr[(y0 / 2) * cstride + x0 / 2..],
                    cstride,
                    &cr_pred,
                    log2 - 1,
                    qp_c,
                    ScanType::Diag,
                    2,
                    false,
                ));
            }
        }
        let all_zero = luma_blocks.iter().all(|b| b.info.is_none())
            && cb_blocks.iter().all(|b| b.info.is_none())
            && cr_blocks.iter().all(|b| b.info.is_none());
        // A merge 2Nx2N CU with no residual is coded as a skip CU, which has
        // no transform tree at all.
        let skip = part.is_2n2n() && choices[0].merge && all_zero;

        self.encode_bin(ctx::SKIP_FLAG_OFFSET + skip_inc, skip);
        if skip {
            self.encode_merge_idx(choices[0].merge_idx);
        } else {
            self.encode_bin(ctx::PRED_MODE_FLAG_OFFSET, false);
            self.encode_part_mode(part, log2);
            for choice in &choices {
                self.encode_bin(ctx::MERGE_FLAG_OFFSET, choice.merge);
                if choice.merge {
                    self.encode_merge_idx(choice.merge_idx);
                } else {
                    if self.sh.nb_refs[L0] > 1 {
                        self.encode_ref_idx_lx(choice.ref_idx, self.sh.nb_refs[L0] as usize);
                    }
                    self.encode_mvd(choice.mvd);
                    self.encode_bin(ctx::MVP_LX_FLAG_OFFSET, choice.mvp_flag);
                }
            }
            let merged_2n2n = part.is_2n2n() && choices[0].merge;
            // rqt_root_cbf is inferred 1 for a merge 2Nx2N CU (7.3.8.5).
            if !merged_2n2n {
                self.encode_bin(ctx::NO_RESIDUAL_DATA_FLAG_OFFSET, !all_zero);
            }
            if merged_2n2n || !all_zero {
                if part.is_2n2n() {
                    self.encode_residual_tree(
                        x0,
                        y0,
                        log2,
                        &luma_blocks[0],
                        &cb_blocks[0],
                        &cr_blocks[0],
                        true,
                        ScanType::Diag,
                        ScanType::Diag,
                    );
                } else {
                    self.encode_inter_tt_split(x0, y0, log2, &luma_blocks, &cb_blocks, &cr_blocks);
                }
            }
        }

        // Reconstruction. With no coded residual the reconstruction is the
        // prediction itself (\`code_block\` returns it unchanged).
        if part.is_2n2n() {
            self.store_inter(
                x0,
                y0,
                log2,
                &luma_blocks[0].recon,
                &cb_blocks[0].recon,
                &cr_blocks[0].recon,
            );
        } else {
            let mut luma_rec = luma_pred;
            for (k, block) in luma_blocks.iter().enumerate() {
                let ox = (k & 1) * child_size;
                let oy = (k >> 1) * child_size;
                for yy in 0..child_size {
                    for xx in 0..child_size {
                        luma_rec[(oy + yy) * size + ox + xx] = block.recon[yy * child_size + xx];
                    }
                }
            }
            let mut cb_rec = vec![0u16; csize * csize];
            let mut cr_rec = vec![0u16; csize * csize];
            if child_log2 > 2 {
                let cchild = child_size / 2;
                for (k, (cb_b, cr_b)) in cb_blocks.iter().zip(cr_blocks.iter()).enumerate() {
                    let ox = (k & 1) * cchild;
                    let oy = (k >> 1) * cchild;
                    for yy in 0..cchild {
                        for xx in 0..cchild {
                            cb_rec[(oy + yy) * csize + ox + xx] = cb_b.recon[yy * cchild + xx];
                            cr_rec[(oy + yy) * csize + ox + xx] = cr_b.recon[yy * cchild + xx];
                        }
                    }
                }
            } else {
                cb_rec.clone_from(&cb_blocks[0].recon);
                cr_rec.clone_from(&cr_blocks[0].recon);
            }
            self.store_inter(x0, y0, log2, &luma_rec, &cb_rec, &cr_rec);
        }
        self.set_skip(x0, y0, log2, skip);
        if part.is_2n2n() || skip || all_zero {
            self.cu_events.push((x0, y0, log2));
        } else {
            for k in 0..4usize {
                self.cu_events.push((
                    x0 + (k & 1) * child_size,
                    y0 + (k >> 1) * child_size,
                    child_log2,
                ));
            }
        }
    }

    /// The reference picture a `(list, ref_idx)` pair names through this
    /// slice's reference lists. `None` when the entry is not active or the
    /// picture is not in the DPB.
    fn reference(&self, list: usize, ref_idx: usize) -> Option<&RefPicture> {
        if ref_idx >= self.rpl[list].nb_refs {
            return None;
        }
        let poc = self.rpl[list].list[ref_idx];
        self.references.iter().find(|r| r.poc() == poc)
    }

    /// Collocated context for temporal MVP, the decoder's `make_temporal`:
    /// the collocated picture is `rpl[collocated_list][collocated_ref_idx]`
    /// of this slice and its motion field is read at each PU's position.
    fn temporal_ctx(&self) -> Option<TemporalCtx<'_>> {
        if !self.sh.slice_temporal_mvp_enabled_flag {
            return None;
        }
        let list = self.sh.collocated_list;
        let idx = self.sh.collocated_ref_idx as usize;
        if idx >= self.rpl[list].nb_refs {
            return None;
        }
        let poc = self.rpl[list].list[idx];
        let reference = self.references.iter().find(|r| r.poc() == poc)?;
        Some(TemporalCtx {
            poc: self.sh.poc,
            col_frame: &reference.frame,
            col_mvf: &reference.frame.tab_mvf,
            cur_rpl: &self.rpl,
            collocated_list: list,
            temporal_mvp_enabled: true,
        })
    }

    /// Motion compensation of one stored motion field, honouring its
    /// prediction direction and per-list reference indices.
    fn mc_field(&self, field: MvField, block: Block) -> PredBlock {
        if field.pred_flag == PredFlag::BI {
            inter::mc_predict_bi(
                self.reference(L0, field.ref_idx[0].max(0) as usize)
                    .expect("bi merge candidate references are in the DPB"),
                field.mv[0],
                self.reference(L1, field.ref_idx[1].max(0) as usize)
                    .expect("bi merge candidate references are in the DPB"),
                field.mv[1],
                block,
            )
        } else if field.pred_flag.has_l0() {
            inter::mc_predict(
                self.reference(L0, field.ref_idx[0].max(0) as usize)
                    .expect("L0 merge candidate reference is in the DPB"),
                field.mv[0],
                block,
            )
        } else {
            inter::mc_predict(
                self.reference(L1, field.ref_idx[1].max(0) as usize)
                    .expect("L1 merge candidate reference is in the DPB"),
                field.mv[1],
                block,
            )
        }
    }

    /// Best AMVP alternative for one PU in one reference list: motion search
    /// against every available reference (starting from that list's merge
    /// MVs), MVP derivation per reference index, scored by SSD plus the
    /// syntax the choice spends.
    #[allow(clippy::too_many_arguments)] // PU geometry and list state, mirrors the C helpers
    fn amvp_search_list(
        &self,
        na: NeighbourAvailability,
        px: usize,
        py: usize,
        pw: usize,
        ph: usize,
        list: usize,
        predictors: &[Mv],
    ) -> Option<AmvpChoice> {
        let stride = self.params.width as usize;
        let num_refs = self.sh.nb_refs[list] as usize;
        let src_luma = &self.planes.luma[py * stride + px..];
        let block = Block::new(px, py, pw, ph);
        let mut best: Option<AmvpChoice> = None;
        for ref_idx in 0..num_refs {
            let Some(reference) = self.reference(list, ref_idx) else {
                continue;
            };
            let target = inter::motion_estimate(src_luma, stride, reference, predictors, block);
            let mvp = {
                let temporal = self.temporal_ctx();
                let mvc = MvCtx {
                    geo: self.geo,
                    na,
                    mvf: &self.mvf,
                    rpl: &self.rpl,
                    sh: &self.sh,
                    temporal: temporal.as_ref(),
                };
                inter::amvp_candidates(
                    &mvc, px as i32, py as i32, pw as i32, ph as i32, ref_idx, list,
                )
            };
            let dist = |a: Mv, b: Mv| -> i32 {
                i32::from(a.x.wrapping_sub(b.x)).abs() + i32::from(a.y.wrapping_sub(b.y)).abs()
            };
            let (mvp_flag, mvp_sel) = if dist(target, mvp[0]) <= dist(target, mvp[1]) {
                (false, mvp[0])
            } else {
                (true, mvp[1])
            };
            let mvd = Mv {
                x: target.x.wrapping_sub(mvp_sel.x),
                y: target.y.wrapping_sub(mvp_sel.y),
            };
            let pred = inter::mc_predict(reference, target, block);
            let sse = self.pred_sse_block(&pred, px, py, pw, ph);
            let penalty = f64::from(mvd_bits(mvd))
                + f64::from(ref_idx_bins(ref_idx, num_refs))
                + if mvp_flag { 1.0 } else { 0.0 };
            let better = best.as_ref().is_none_or(|c| {
                sse as f64 + self.lambda2() * penalty < c.sse as f64 + self.lambda2() * c.penalty
            });
            if better {
                best = Some(AmvpChoice {
                    ref_idx,
                    mv: target,
                    mvp_flag,
                    mvd,
                    pred,
                    sse,
                    penalty,
                });
            }
        }
        best
    }

    /// Code one inter CU of a B slice with the given PU partition.
    ///
    /// Each PU chooses between the merge list (entries may be L0, L1 or bi)
    /// and explicit AMVP for L0, L1 or bi-prediction. Both lists come from
    /// the same past references (low-delay B), and bi-prediction averages
    /// the two motion-compensated predictions exactly like the decoder's
    /// bi_luma/bi_chroma.
    fn code_inter_cu_b(
        &mut self,
        x0: usize,
        y0: usize,
        log2: u32,
        part: InterPart,
        skip_inc: usize,
    ) {
        #[derive(Clone, Copy, PartialEq)]
        enum PuSel {
            Merge,
            L0,
            L1,
            Bi,
        }
        struct PuChoice {
            merge: bool,
            merge_idx: usize,
            inter: PredFlag,
            ref_idx: [usize; 2],
            mvd: [Mv; 2],
            mvp_flag: [bool; 2],
            pw: usize,
            ph: usize,
        }
        let size = 1usize << log2;
        let csize = size >> 1;
        let stride = self.params.width as usize;
        let cstride = stride / 2;
        let flags = self.ctb_flags(
            (x0 / CTB_SIZE as usize) as i32,
            (y0 / CTB_SIZE as usize) as i32,
        );
        let lambda2 = self.lambda2();
        let quarter = size / 4;
        let (pu_list, pu_count, part_mode) = match part {
            InterPart::P2Nx2N => (
                [(x0, y0, size, size), (0, 0, 0, 0)],
                1usize,
                PartMode::N2Nx2N,
            ),
            InterPart::P2NxN => (
                [
                    (x0, y0, size, size / 2),
                    (x0, y0 + size / 2, size, size / 2),
                ],
                2,
                PartMode::N2xN,
            ),
            InterPart::PNx2N => (
                [
                    (x0, y0, size / 2, size),
                    (x0 + size / 2, y0, size / 2, size),
                ],
                2,
                PartMode::Nx2N,
            ),
            InterPart::Amp2NxnU => (
                [
                    (x0, y0, size, quarter),
                    (x0, y0 + quarter, size, size - quarter),
                ],
                2,
                PartMode::N2xnU,
            ),
            InterPart::Amp2NxnD => (
                [
                    (x0, y0, size, size - quarter),
                    (x0, y0 + size - quarter, size, quarter),
                ],
                2,
                PartMode::N2xnD,
            ),
            InterPart::AmpNLx2N => (
                [
                    (x0, y0, quarter, size),
                    (x0 + quarter, y0, size - quarter, size),
                ],
                2,
                PartMode::NLx2N,
            ),
            InterPart::AmpNRx2N => (
                [
                    (x0, y0, size - quarter, size),
                    (x0 + size - quarter, y0, quarter, size),
                ],
                2,
                PartMode::NRx2N,
            ),
        };

        let mut choices: Vec<PuChoice> = Vec::with_capacity(pu_count);
        let mut luma_pred = vec![0u16; size * size];
        let mut cb_pred = vec![0u16; csize * csize];
        let mut cr_pred = vec![0u16; csize * csize];

        for (idx, &(px, py, pw, ph)) in pu_list[..pu_count].iter().enumerate() {
            let na = set_neighbour_available(
                px as i32, py as i32, pw as i32, ph as i32, CTB_LOG2, flags,
            );
            let block = Block::new(px, py, pw, ph);

            // Merge candidates carry their own direction and reference
            // indices; references that do not exist yet are kept in the list
            // but cannot be predicted.
            let mut merge_l0: Vec<Mv> = Vec::new();
            let mut merge_l1: Vec<Mv> = Vec::new();
            let mut best_merge: Option<(usize, MvField, PredBlock, u64)> = None;
            {
                let temporal = self.temporal_ctx();
                let mvc = MvCtx {
                    geo: self.geo,
                    na,
                    mvf: &self.mvf,
                    rpl: &self.rpl,
                    sh: &self.sh,
                    temporal: temporal.as_ref(),
                };
                for mi in 0..self.sh.max_num_merge_cand as usize {
                    let field = inter::merge_candidate(
                        &mvc, px as i32, py as i32, pw as i32, ph as i32, part_mode, idx, log2,
                        x0 as i32, y0 as i32, mi,
                    );
                    if field.pred_flag.is_intra() {
                        continue;
                    }
                    let ref_ok = |list: usize| -> bool {
                        self.reference(list, field.ref_idx[list].max(0) as usize)
                            .is_some()
                    };
                    if field.pred_flag.has_l0() && !ref_ok(L0) {
                        continue;
                    }
                    if field.pred_flag.has_l1() && !ref_ok(L1) {
                        continue;
                    }
                    if field.pred_flag.has_l0() {
                        merge_l0.push(field.mv[0]);
                    }
                    if field.pred_flag.has_l1() {
                        merge_l1.push(field.mv[1]);
                    }
                    let pred = self.mc_field(field, block);
                    let sse = self.pred_sse_block(&pred, px, py, pw, ph);
                    if best_merge.as_ref().is_none_or(|c| sse < c.3) {
                        best_merge = Some((mi, field, pred, sse));
                    }
                }
            }
            let (merge_idx, merge_field, merge_pred, merge_sse) =
                best_merge.expect("zero merge candidate always exists");

            let a0 = self.amvp_search_list(na, px, py, pw, ph, L0, &merge_l0);
            let a1 = self.amvp_search_list(na, px, py, pw, ph, L1, &merge_l1);
            // 4x8 and 8x4 PUs can only signal L0 or L1, never bi (7.3.8.6).
            let bi = match (&a0, &a1) {
                (Some(l0), Some(l1)) if pw + ph != 12 => match (
                    self.reference(L0, l0.ref_idx),
                    self.reference(L1, l1.ref_idx),
                ) {
                    (Some(r0), Some(r1)) => {
                        let pred = inter::mc_predict_bi(r0, l0.mv, r1, l1.mv, block);
                        let sse = self.pred_sse_block(&pred, px, py, pw, ph);
                        let penalty = l0.penalty
                            + l1.penalty
                            + f64::from(inter_pred_bins(pw, ph, PredFlag::BI));
                        Some((pred, sse, penalty))
                    }
                    _ => None,
                },
                _ => None,
            };

            // Cheapest direction; the penalties approximate the syntax each
            // path spends (merge_idx, inter_pred_idc, ref_idx, MVD, MVP flag).
            let mut best_sel = PuSel::Merge;
            let mut best_cost = merge_sse as f64 + lambda2 * (2.0 + merge_idx as f64);
            if let Some(l0) = &a0 {
                let cost = l0.sse as f64
                    + lambda2
                        * (4.0 + f64::from(inter_pred_bins(pw, ph, PredFlag::L0)) + l0.penalty);
                if cost < best_cost {
                    best_cost = cost;
                    best_sel = PuSel::L0;
                }
            }
            if let Some(l1) = &a1 {
                let cost = l1.sse as f64
                    + lambda2
                        * (4.0 + f64::from(inter_pred_bins(pw, ph, PredFlag::L1)) + l1.penalty);
                if cost < best_cost {
                    best_cost = cost;
                    best_sel = PuSel::L1;
                }
            }
            if let Some((_, sse, penalty)) = &bi {
                let cost = *sse as f64 + lambda2 * (4.0 + *penalty);
                if cost < best_cost {
                    best_sel = PuSel::Bi;
                }
            }
            let (pred, field, choice) = match best_sel {
                PuSel::Merge => (
                    merge_pred,
                    merge_field,
                    PuChoice {
                        merge: true,
                        merge_idx,
                        inter: merge_field.pred_flag,
                        ref_idx: [0; 2],
                        mvd: [Mv::ZERO; 2],
                        mvp_flag: [false; 2],
                        pw,
                        ph,
                    },
                ),
                PuSel::L0 => {
                    let l0 = a0.expect("selected AMVP L0");
                    (
                        l0.pred,
                        MvField {
                            mv: [l0.mv, Mv::ZERO],
                            ref_idx: [l0.ref_idx as i8, 0],
                            pred_flag: PredFlag::L0,
                        },
                        PuChoice {
                            merge: false,
                            merge_idx: 0,
                            inter: PredFlag::L0,
                            ref_idx: [l0.ref_idx, 0],
                            mvd: [l0.mvd, Mv::ZERO],
                            mvp_flag: [l0.mvp_flag, false],
                            pw,
                            ph,
                        },
                    )
                }
                PuSel::L1 => {
                    let l1 = a1.expect("selected AMVP L1");
                    (
                        l1.pred,
                        MvField {
                            mv: [Mv::ZERO, l1.mv],
                            ref_idx: [0, l1.ref_idx as i8],
                            pred_flag: PredFlag::L1,
                        },
                        PuChoice {
                            merge: false,
                            merge_idx: 0,
                            inter: PredFlag::L1,
                            ref_idx: [0, l1.ref_idx],
                            mvd: [Mv::ZERO, l1.mvd],
                            mvp_flag: [false, l1.mvp_flag],
                            pw,
                            ph,
                        },
                    )
                }
                PuSel::Bi => {
                    let l0 = a0.expect("bi-prediction needs L0");
                    let l1 = a1.expect("bi-prediction needs L1");
                    let (pred, _, _) = bi.expect("bi-prediction was scored");
                    (
                        pred,
                        MvField {
                            mv: [l0.mv, l1.mv],
                            ref_idx: [l0.ref_idx as i8, l1.ref_idx as i8],
                            pred_flag: PredFlag::BI,
                        },
                        PuChoice {
                            merge: false,
                            merge_idx: 0,
                            inter: PredFlag::BI,
                            ref_idx: [l0.ref_idx, l1.ref_idx],
                            mvd: [l0.mvd, l1.mvd],
                            mvp_flag: [l0.mvp_flag, l1.mvp_flag],
                            pw,
                            ph,
                        },
                    )
                }
            };
            for yy in 0..ph {
                for xx in 0..pw {
                    luma_pred[(py - y0 + yy) * size + px - x0 + xx] = pred.luma[yy * pw + xx];
                }
            }
            let (cpw, cph) = (pw / 2, ph / 2);
            for yy in 0..cph {
                for xx in 0..cpw {
                    cb_pred[(py / 2 - y0 / 2 + yy) * csize + px / 2 - x0 / 2 + xx] =
                        pred.cb[yy * cpw + xx];
                    cr_pred[(py / 2 - y0 / 2 + yy) * csize + px / 2 - x0 / 2 + xx] =
                        pred.cr[yy * cpw + xx];
                }
            }
            self.store_mvf_block(px, py, pw, ph, field);
            choices.push(choice);
        }

        // Residuals, exactly like the P path: 2Nx2N keeps one CU-sized TU,
        // any other partition forces the depth-0 transform split.
        let qp_c = chroma_qp(self.qp);
        let child_log2 = log2 - 1;
        let child_size = 1usize << child_log2;
        let mut luma_blocks: Vec<CodedBlock> = Vec::new();
        let mut cb_blocks: Vec<CodedBlock> = Vec::new();
        let mut cr_blocks: Vec<CodedBlock> = Vec::new();
        if part.is_2n2n() {
            luma_blocks.push(code_block(
                &self.planes.luma[y0 * stride + x0..],
                stride,
                &luma_pred,
                log2,
                self.qp,
                ScanType::Diag,
                0,
                false,
            ));
            cb_blocks.push(code_block(
                &self.planes.cb[(y0 / 2) * cstride + x0 / 2..],
                cstride,
                &cb_pred,
                log2 - 1,
                qp_c,
                ScanType::Diag,
                1,
                false,
            ));
            cr_blocks.push(code_block(
                &self.planes.cr[(y0 / 2) * cstride + x0 / 2..],
                cstride,
                &cr_pred,
                log2 - 1,
                qp_c,
                ScanType::Diag,
                2,
                false,
            ));
        } else {
            for k in 0..4usize {
                let tx = x0 + (k & 1) * child_size;
                let ty = y0 + (k >> 1) * child_size;
                let mut pred = vec![0u16; child_size * child_size];
                for yy in 0..child_size {
                    for xx in 0..child_size {
                        pred[yy * child_size + xx] =
                            luma_pred[(ty - y0 + yy) * size + tx - x0 + xx];
                    }
                }
                luma_blocks.push(code_block(
                    &self.planes.luma[ty * stride + tx..],
                    stride,
                    &pred,
                    child_log2,
                    self.qp,
                    ScanType::Diag,
                    0,
                    false,
                ));
                if child_log2 > 2 {
                    let cchild = child_size / 2;
                    let mut cpred_cb = vec![0u16; cchild * cchild];
                    let mut cpred_cr = vec![0u16; cchild * cchild];
                    for yy in 0..cchild {
                        for xx in 0..cchild {
                            cpred_cb[yy * cchild + xx] =
                                cb_pred[(ty / 2 - y0 / 2 + yy) * csize + tx / 2 - x0 / 2 + xx];
                            cpred_cr[yy * cchild + xx] =
                                cr_pred[(ty / 2 - y0 / 2 + yy) * csize + tx / 2 - x0 / 2 + xx];
                        }
                    }
                    cb_blocks.push(code_block(
                        &self.planes.cb[(ty / 2) * cstride + tx / 2..],
                        cstride,
                        &cpred_cb,
                        child_log2 - 1,
                        qp_c,
                        ScanType::Diag,
                        1,
                        false,
                    ));
                    cr_blocks.push(code_block(
                        &self.planes.cr[(ty / 2) * cstride + tx / 2..],
                        cstride,
                        &cpred_cr,
                        child_log2 - 1,
                        qp_c,
                        ScanType::Diag,
                        2,
                        false,
                    ));
                }
            }
            if child_log2 == 2 {
                cb_blocks.push(code_block(
                    &self.planes.cb[(y0 / 2) * cstride + x0 / 2..],
                    cstride,
                    &cb_pred,
                    log2 - 1,
                    qp_c,
                    ScanType::Diag,
                    1,
                    false,
                ));
                cr_blocks.push(code_block(
                    &self.planes.cr[(y0 / 2) * cstride + x0 / 2..],
                    cstride,
                    &cr_pred,
                    log2 - 1,
                    qp_c,
                    ScanType::Diag,
                    2,
                    false,
                ));
            }
        }
        let all_zero = luma_blocks.iter().all(|b| b.info.is_none())
            && cb_blocks.iter().all(|b| b.info.is_none())
            && cr_blocks.iter().all(|b| b.info.is_none());
        let skip = part.is_2n2n() && choices[0].merge && all_zero;

        self.encode_bin(ctx::SKIP_FLAG_OFFSET + skip_inc, skip);
        if skip {
            self.encode_merge_idx(choices[0].merge_idx);
        } else {
            self.encode_bin(ctx::PRED_MODE_FLAG_OFFSET, false);
            self.encode_part_mode(part, log2);
            for choice in &choices {
                self.encode_bin(ctx::MERGE_FLAG_OFFSET, choice.merge);
                if choice.merge {
                    self.encode_merge_idx(choice.merge_idx);
                } else {
                    self.encode_inter_pred_idc(choice.inter, choice.pw, choice.ph, log2);
                    for list in [L0, L1] {
                        let present = if list == L0 {
                            choice.inter.has_l0()
                        } else {
                            choice.inter.has_l1()
                        };
                        if !present {
                            continue;
                        }
                        if self.sh.nb_refs[list] > 1 {
                            self.encode_ref_idx_lx(
                                choice.ref_idx[list],
                                self.sh.nb_refs[list] as usize,
                            );
                        }
                        self.encode_mvd(choice.mvd[list]);
                        self.encode_bin(ctx::MVP_LX_FLAG_OFFSET, choice.mvp_flag[list]);
                    }
                }
            }
            let merged_2n2n = part.is_2n2n() && choices[0].merge;
            if !merged_2n2n {
                self.encode_bin(ctx::NO_RESIDUAL_DATA_FLAG_OFFSET, !all_zero);
            }
            if merged_2n2n || !all_zero {
                if part.is_2n2n() {
                    self.encode_residual_tree(
                        x0,
                        y0,
                        log2,
                        &luma_blocks[0],
                        &cb_blocks[0],
                        &cr_blocks[0],
                        true,
                        ScanType::Diag,
                        ScanType::Diag,
                    );
                } else {
                    self.encode_inter_tt_split(x0, y0, log2, &luma_blocks, &cb_blocks, &cr_blocks);
                }
            }
        }

        // Reconstruction, exactly like the P path.
        if part.is_2n2n() {
            self.store_inter(
                x0,
                y0,
                log2,
                &luma_blocks[0].recon,
                &cb_blocks[0].recon,
                &cr_blocks[0].recon,
            );
        } else {
            let mut luma_rec = luma_pred;
            for (k, block) in luma_blocks.iter().enumerate() {
                let ox = (k & 1) * child_size;
                let oy = (k >> 1) * child_size;
                for yy in 0..child_size {
                    for xx in 0..child_size {
                        luma_rec[(oy + yy) * size + ox + xx] = block.recon[yy * child_size + xx];
                    }
                }
            }
            let mut cb_rec = vec![0u16; csize * csize];
            let mut cr_rec = vec![0u16; csize * csize];
            if child_log2 > 2 {
                let cchild = child_size / 2;
                for (k, (cb_b, cr_b)) in cb_blocks.iter().zip(cr_blocks.iter()).enumerate() {
                    let ox = (k & 1) * cchild;
                    let oy = (k >> 1) * cchild;
                    for yy in 0..cchild {
                        for xx in 0..cchild {
                            cb_rec[(oy + yy) * csize + ox + xx] = cb_b.recon[yy * cchild + xx];
                            cr_rec[(oy + yy) * csize + ox + xx] = cr_b.recon[yy * cchild + xx];
                        }
                    }
                }
            } else {
                cb_rec.clone_from(&cb_blocks[0].recon);
                cr_rec.clone_from(&cr_blocks[0].recon);
            }
            self.store_inter(x0, y0, log2, &luma_rec, &cb_rec, &cr_rec);
        }
        self.set_skip(x0, y0, log2, skip);
        if part.is_2n2n() || skip || all_zero {
            self.cu_events.push((x0, y0, log2));
        } else {
            for k in 0..4usize {
                self.cu_events.push((
                    x0 + (k & 1) * child_size,
                    y0 + (k >> 1) * child_size,
                    child_log2,
                ));
            }
        }
    }

    /// inter_pred_idc (7.3.8.6): one bin for 4x8/8x4 PUs (L0/L1 only), else
    /// one bin for bi and a second bin to separate L0 from L1.
    fn encode_inter_pred_idc(&mut self, pred: PredFlag, pw: usize, ph: usize, log2: u32) {
        let depth = (CTB_LOG2 - log2) as usize;
        if pw + ph == 12 {
            self.encode_bin(ctx::INTER_PRED_IDC_OFFSET + 4, pred.has_l1());
            return;
        }
        if pred == PredFlag::BI {
            self.encode_bin(ctx::INTER_PRED_IDC_OFFSET + depth, true);
            return;
        }
        self.encode_bin(ctx::INTER_PRED_IDC_OFFSET + depth, false);
        self.encode_bin(ctx::INTER_PRED_IDC_OFFSET + 4, pred.has_l1());
    }

    /// part_mode() (H.265 7.3.8.5) for an inter CU, mirroring the decoder's
    /// decode_part_mode: one bin at the minimum CB size, two above it, and
    /// the AMP binarisation when amp_enabled_flag is set.
    fn encode_part_mode(&mut self, part: InterPart, log2: u32) {
        if part.is_2n2n() {
            self.encode_bin(ctx::PART_MODE_OFFSET, true);
            return;
        }
        self.encode_bin(ctx::PART_MODE_OFFSET, false);
        if log2 == self.sps.log2_min_cb_size || !self.sps.amp_enabled {
            self.encode_bin(ctx::PART_MODE_OFFSET + 1, part == InterPart::P2NxN);
            return;
        }
        let vertical = matches!(
            part,
            InterPart::P2NxN | InterPart::Amp2NxnU | InterPart::Amp2NxnD
        );
        self.encode_bin(ctx::PART_MODE_OFFSET + 1, vertical);
        match part {
            InterPart::P2NxN | InterPart::PNx2N => {
                self.encode_bin(ctx::PART_MODE_OFFSET + 3, true);
            }
            InterPart::Amp2NxnU | InterPart::AmpNLx2N => {
                self.encode_bin(ctx::PART_MODE_OFFSET + 3, false);
                self.encode_bypass(false);
            }
            InterPart::Amp2NxnD | InterPart::AmpNRx2N => {
                self.encode_bin(ctx::PART_MODE_OFFSET + 3, false);
                self.encode_bypass(true);
            }
            InterPart::P2Nx2N => unreachable!("2Nx2N returns early"),
        }
    }

    /// Transform tree of an inter CU coded with a partition other than
    /// 2Nx2N.
    ///
    /// \`max_transform_hierarchy_depth_inter = 0\` makes the depth-0 split
    /// inferred (7.3.8.8), so the split flag is never written: the depth-0
    /// chroma CBFs are coded first, then each of the four child TUs codes its
    /// own luma CBF and residual.
    ///
    /// The chroma residual follows the child TU size. For 8x8 children (a
    /// 16x16 CU) each child is a chroma TU of its own: its 4x4 chroma CBFs
    /// are coded after the depth-0 ones (and only when the depth-0 CBF is
    /// set), and its 4x4 chroma residual sits at the child's chroma origin.
    /// For 4x4 children (the 8x8 CU) no child chroma syntax exists, so the
    /// chroma residual is coded with the last luma TU at the CU's chroma
    /// origin. cb/cr hold four blocks for the 8x8-child case and one for the
    /// 4x4-child case.
    fn encode_inter_tt_split(
        &mut self,
        x0: usize,
        y0: usize,
        log2: u32,
        luma: &[CodedBlock],
        cb: &[CodedBlock],
        cr: &[CodedBlock],
    ) {
        let child_log2 = log2 - 1;
        let child_size = 1usize << child_log2;
        let per_child_chroma = child_log2 > 2;
        let cbf_cb0 = if per_child_chroma {
            cb.iter().any(|b| b.info.is_some())
        } else {
            cb[0].info.is_some()
        };
        let cbf_cr0 = if per_child_chroma {
            cr.iter().any(|b| b.info.is_some())
        } else {
            cr[0].info.is_some()
        };
        self.encode_bin(ctx::CBF_CB_CR_OFFSET, cbf_cb0);
        self.encode_bin(ctx::CBF_CB_CR_OFFSET, cbf_cr0);
        for (k, block) in luma.iter().enumerate() {
            let (tx, ty) = (x0 + (k & 1) * child_size, y0 + (k >> 1) * child_size);
            // A child chroma TU codes its CBF only under a set parent CBF, at
            // trafo_depth 1 (7.3.8.8).
            if per_child_chroma {
                if cbf_cb0 {
                    self.encode_bin(ctx::CBF_CB_CR_OFFSET + 1, cb[k].info.is_some());
                }
                if cbf_cr0 {
                    self.encode_bin(ctx::CBF_CB_CR_OFFSET + 1, cr[k].info.is_some());
                }
            }
            // trafo_depth 1: cbf_luma uses context offset 0.
            self.encode_bin(ctx::CBF_LUMA_OFFSET, block.info.is_some());
            if let Some(info) = &block.info {
                self.encode_residual_block(&block.levels, info, 0, child_log2, ScanType::Diag);
                self.mark_cbf_luma(tx, ty, child_log2);
            }
            if per_child_chroma {
                for (c_idx, block) in [(1usize, &cb[k]), (2usize, &cr[k])] {
                    if let Some(info) = &block.info {
                        self.encode_residual_block(
                            &block.levels,
                            info,
                            c_idx,
                            child_log2 - 1,
                            ScanType::Diag,
                        );
                    }
                }
            } else if k == luma.len() - 1 {
                for (c_idx, block) in [(1usize, &cb[0]), (2usize, &cr[0])] {
                    if let Some(info) = &block.info {
                        self.encode_residual_block(&block.levels, info, c_idx, 2, ScanType::Diag);
                    }
                }
            }
            self.cu_events.push((tx, ty, child_log2));
        }
    }

    /// SSE of a PU prediction against the source over the PU's rectangle.
    fn pred_sse_block(&self, pred: &PredBlock, x0: usize, y0: usize, w: usize, h: usize) -> u64 {
        let stride = self.params.width as usize;
        let cstride = stride / 2;
        plane_sse(
            &self.planes.luma[y0 * stride + x0..],
            stride,
            &pred.luma,
            w,
            0,
            0,
            w,
            h,
        ) + plane_sse(
            &self.planes.cb[(y0 / 2) * cstride + x0 / 2..],
            cstride,
            &pred.cb,
            w / 2,
            0,
            0,
            w / 2,
            h / 2,
        ) + plane_sse(
            &self.planes.cr[(y0 / 2) * cstride + x0 / 2..],
            cstride,
            &pred.cr,
            w / 2,
            0,
            0,
            w / 2,
            h / 2,
        )
    }

    /// The CTB neighbour flags for a single-slice, single-tile picture
    /// (mirror of the decoder's `hls_decode_neighbour`).
    fn ctb_flags(&self, x_ctb: i32, y_ctb: i32) -> NeighbourCtbFlags {
        let ctb_width = self.params.ctb_width as i32;
        let rs = y_ctb * ctb_width + x_ctb;
        NeighbourCtbFlags {
            ctb_left_flag: x_ctb > 0 && rs > 0,
            ctb_up_flag: y_ctb > 0 && rs >= ctb_width,
            ctb_up_right_flag: y_ctb > 0 && rs + 1 >= ctb_width,
            ctb_up_left_flag: x_ctb > 0 && y_ctb > 0 && rs > ctb_width,
            end_of_tiles_x: self.params.width as i32,
            end_of_tiles_y: ((y_ctb + 1) * CTB_SIZE as i32).min(self.params.height as i32),
        }
    }

    fn skip_at(&self, x_cb: usize, y_cb: usize, dx: isize, dy: isize) -> bool {
        let x = x_cb as isize + dx;
        let y = y_cb as isize + dy;
        if x < 0 || y < 0 {
            return false;
        }
        self.skip_flags
            .get(y as usize * self.min_cb_width + x as usize)
            .copied()
            .unwrap_or(0)
            != 0
    }

    /// Fill the per-minimum-CB skip map over one CU, like the decoder's
    /// `fill_skip`.
    fn set_skip(&mut self, x0: usize, y0: usize, log2: u32, skip: bool) {
        let log2_min_cb = self.sps.log2_min_cb_size;
        let n = (1usize << log2) >> log2_min_cb;
        let x_cb = x0 >> log2_min_cb;
        let y_cb = y0 >> log2_min_cb;
        for j in 0..n {
            for i in 0..n {
                if let Some(v) = self
                    .skip_flags
                    .get_mut((y_cb + j) * self.min_cb_width + x_cb + i)
                {
                    *v = u8::from(skip);
                }
            }
        }
    }

    /// Store a P_L0 motion field for every minimum-PU entry of one PU of
    /// `w` x `h` luma samples.
    fn store_mvf_block(&mut self, x0: usize, y0: usize, w: usize, h: usize, field: MvField) {
        let min_pu = self.sps.log2_min_pu_size;
        let nw = w >> min_pu;
        let nh = h >> min_pu;
        let x_pu = x0 >> min_pu;
        let y_pu = y0 >> min_pu;
        for j in 0..nh {
            for i in 0..nw {
                if let Some(f) = self.mvf.get_mut(x_pu + i, y_pu + j) {
                    *f = field;
                }
            }
        }
    }

    /// Store inter reconstruction samples and reset the intra mode map to DC
    /// (the decoder's `intra_defaults` for inter/skip CUs).
    fn store_inter(
        &mut self,
        x0: usize,
        y0: usize,
        log2: u32,
        luma: &[u16],
        cb: &[u16],
        cr: &[u16],
    ) {
        let size = 1usize << log2;
        let csize = size >> 1;
        self.pic.store_block(0, x0, y0, size, luma);
        self.pic.store_block(1, x0 / 2, y0 / 2, csize, cb);
        self.pic.store_block(2, x0 / 2, y0 / 2, csize, cr);
        let min_pu = self.sps.log2_min_pu_size;
        let n = size >> min_pu;
        for j in 0..n {
            for i in 0..n {
                let idx = ((y0 >> min_pu) + j) * self.min_pu_width + (x0 >> min_pu) + i;
                if let Some(v) = self.ipm.get_mut(idx) {
                    *v = 1;
                }
            }
        }
    }

    /// `lambda^2` used by the rate-distortion decisions.
    fn lambda2(&self) -> f64 {
        0.85 * 2f64.powf((f64::from(self.qp) - 12.0) / 3.0)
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
        // hls_pcm_sample() marks the PCM CU in is_pcm when the SPS says
        // pcm_loop_filter_disabled, so deblock and SAO leave it untouched.
        if self.sps.pcm.pcm_loop_filter_disabled {
            let log2_min_pu = self.sps.log2_min_pu_size;
            for y in 0..CTB_SIZE as usize {
                for x in 0..CTB_SIZE as usize {
                    let px = (x0 + x) >> log2_min_pu;
                    let py = (y0 + y) >> log2_min_pu;
                    if let Some(v) = self.is_pcm.get_mut(py * self.min_pu_width + px) {
                        *v = 1;
                    }
                }
            }
        }
        let min_pu = self.sps.log2_min_pu_size;
        let n = (CTB_SIZE as usize) >> min_pu;
        for j in 0..n {
            for i in 0..n {
                let idx = ((y0 >> min_pu) + j) * self.min_pu_width + (x0 >> min_pu) + i;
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

    /// CTB neighbour flags of the CTB containing `(x0, y0)`.
    fn na_flags(&self, x0: usize, y0: usize) -> NeighbourCtbFlags {
        self.ctb_flags(
            (x0 / CTB_SIZE as usize) as i32,
            (y0 / CTB_SIZE as usize) as i32,
        )
    }

    /// Pick the luma mode among all 35 by SAD, then refine the best few by
    /// squared error after transform and quantisation.
    fn choose_luma(&self, x0: usize, y0: usize, log2: u32) -> (u8, CodedBlock) {
        let stride = self.params.width as usize;
        let size = 1usize << log2;
        let flags = self.na_flags(x0, y0);
        let src = &self.planes.luma[y0 * stride + x0..];
        let mut cands: [(u32, u8); 4] = [(u32::MAX, 0); 4];
        for mode in 0..35u8 {
            let pred = intra::predict_tu(&self.pic, self.geo, flags, 0, x0, y0, log2, mode);
            let score = intra::sad(src, stride, &pred, size);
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
            let block = self.code_luma_block(x0, y0, log2, mode);
            let score = intra::sse(src, stride, &block.recon, size);
            if best.as_ref().is_none_or(|&(s, _, _)| score < s) {
                best = Some((score, mode, block));
            }
        }
        let (_, mode, block) = best.expect("35 modes evaluated");
        (mode, block)
    }

    /// Transform-code one luma block for a fixed prediction mode.
    fn code_luma_block(&self, x0: usize, y0: usize, log2: u32, mode: u8) -> CodedBlock {
        let stride = self.params.width as usize;
        let flags = self.na_flags(x0, y0);
        let pred = intra::predict_tu(&self.pic, self.geo, flags, 0, x0, y0, log2, mode);
        let src = &self.planes.luma[y0 * stride + x0..];
        code_block(
            src,
            stride,
            &pred,
            log2,
            self.qp,
            scan_for_mode(mode, log2),
            0,
            true,
        )
    }

    /// Pick the signalled chroma mode index (0..4) by SAD over both planes.
    fn choose_chroma(
        &self,
        x0: usize,
        y0: usize,
        log2: u32,
        luma_mode: u8,
    ) -> (u8, CodedBlock, CodedBlock) {
        let stride = self.params.width as usize / 2;
        let cx = x0 / 2;
        let cy = y0 / 2;
        let csize = (1usize << log2) >> 1;
        let clog2 = log2 - 1;
        let mut best_idx = 4u8;
        let mut best_sad = u32::MAX;
        let flags = self.na_flags(x0, y0);
        for idx in 0..5u8 {
            let mode = intra::chroma_mode_from_idx(luma_mode, idx);
            let pred_cb = intra::predict_tu(&self.pic, self.geo, flags, 1, x0, y0, log2, mode);
            let pred_cr = intra::predict_tu(&self.pic, self.geo, flags, 2, x0, y0, log2, mode);
            let score = intra::sad(&self.planes.cb[cy * stride + cx..], stride, &pred_cb, csize)
                + intra::sad(&self.planes.cr[cy * stride + cx..], stride, &pred_cr, csize);
            if score < best_sad {
                best_sad = score;
                best_idx = idx;
            }
        }
        let mode = intra::chroma_mode_from_idx(luma_mode, best_idx);
        let qp_c = chroma_qp(self.qp);
        let scan_c = scan_for_mode(mode, log2);
        let pred_cb = intra::predict_tu(&self.pic, self.geo, flags, 1, x0, y0, log2, mode);
        let cb = code_block(
            &self.planes.cb[cy * stride + cx..],
            stride,
            &pred_cb,
            clog2,
            qp_c,
            scan_c,
            1,
            true,
        );
        let pred_cr = intra::predict_tu(&self.pic, self.geo, flags, 2, x0, y0, log2, mode);
        let cr = code_block(
            &self.planes.cr[cy * stride + cx..],
            stride,
            &pred_cr,
            clog2,
            qp_c,
            scan_c,
            2,
            true,
        );
        (best_idx, cb, cr)
    }

    /// prev_intra_luma_pred_flag, then mpm_idx or rem_intra_luma_pred_mode.
    fn encode_luma_mode(&mut self, x0: usize, y0: usize, mode: u8) {
        let cands = intra::mpm_candidates(
            &self.ipm,
            self.min_pu_width,
            self.sps.log2_min_pu_size,
            x0,
            y0,
            y0 > 0,
            x0 > 0,
        );
        self.encode_bin(ctx::PREV_INTRA_LUMA_PRED_FLAG_OFFSET, cands.contains(&mode));
        self.encode_luma_mode_cands(cands, mode);
    }

    /// mpm_idx or rem_intra_luma_pred_mode for one PU, given the MPM candidates
    /// derived from the mode map at the PU's parse time (the prev flag is
    /// already written).
    fn encode_luma_mode_cands(&mut self, cands: [u8; 3], mode: u8) {
        if let Some(idx) = cands.iter().position(|&c| c == mode) {
            for i in 0..2 {
                let bin = idx > i;
                self.encode_bypass(bin);
                if !bin {
                    break;
                }
            }
        } else {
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

    /// transform_tree() for the unsplit 16x16 luma / 8x8 chroma TUs.
    ///
    /// For inter CUs at depth 0 the luma CBF is only coded when a chroma CBF
    /// is present; otherwise it is inferred to 1 (7.3.8.8), which callers
    /// guarantee by only entering the tree with a nonzero luma residual.
    #[allow(clippy::too_many_arguments)]
    fn encode_residual_tree(
        &mut self,
        x0: usize,
        y0: usize,
        log2: u32,
        luma: &CodedBlock,
        cb: &CodedBlock,
        cr: &CodedBlock,
        inter: bool,
        scan_luma: ScanType,
        scan_chroma: ScanType,
    ) {
        self.encode_bin(ctx::CBF_CB_CR_OFFSET, cb.info.is_some());
        self.encode_bin(ctx::CBF_CB_CR_OFFSET, cr.info.is_some());
        let cbf_luma = luma.info.is_some();
        if !inter || cb.info.is_some() || cr.info.is_some() {
            self.encode_bin(ctx::CBF_LUMA_OFFSET + 1, cbf_luma);
        } else {
            debug_assert!(
                cbf_luma,
                "inter TU without chroma CBF must have luma coefficients"
            );
        }
        if let Some(info) = luma.info {
            self.encode_residual_block(&luma.levels, &info, 0, log2, scan_luma);
            // hls_transform_tree() marks every minimum TB of a luma TU with
            // a coded residual; deblocking reads this map for its bs=1 test.
            self.mark_cbf_luma(x0, y0, log2);
        }
        for (c_idx, block) in [(1usize, cb), (2usize, cr)] {
            if let Some(info) = block.info {
                self.encode_residual_block(&block.levels, &info, c_idx, log2 - 1, scan_chroma);
            }
        }
    }

    fn encode_residual_block(
        &mut self,
        levels: &[i32],
        info: &ResidualInfo,
        c_idx: usize,
        log2: u32,
        scan: ScanType,
    ) {
        coeff::encode_residual(
            &mut self.bw,
            &mut self.cabac,
            &mut self.ctx,
            levels,
            &ResidualParams {
                c_idx,
                log2_trafo_size: log2,
                scan_idx: scan,
            },
            info,
        );
    }

    /// Mark the minimum-TB luma CBF map over one coded luma TU, mirroring the
    /// decoder's `hls_transform_tree` fill of `pic.cbf_luma`.
    fn mark_cbf_luma(&mut self, x0: usize, y0: usize, log2: u32) {
        let min_tb_log2 = self.sps.log2_min_tb_size;
        let n = 1usize << (log2 - min_tb_log2);
        let tx = x0 >> min_tb_log2;
        let ty = y0 >> min_tb_log2;
        let stride = self.sps.min_tb_width as usize;
        for j in 0..n {
            for i in 0..n {
                if let Some(v) = self.cbf_luma.get_mut((ty + j) * stride + tx + i) {
                    *v = 1;
                }
            }
        }
    }

    /// ref_idx_lx (7.3.8.6): truncated unary, the first two bins context
    /// coded, the rest bypass - the mirror of the decoder's
    /// `decode_ref_idx_lx` (which uses the L0 contexts for both lists).
    fn encode_ref_idx_lx(&mut self, idx: usize, num_refs: usize) {
        let max = num_refs - 1;
        let max_ctx = max.min(2);
        let mut i = 0;
        while i < max_ctx {
            let bin = i < idx;
            self.encode_bin(ctx::REF_IDX_L0_OFFSET + i, bin);
            if !bin {
                return;
            }
            i += 1;
        }
        if i == 2 {
            while i < max {
                let bin = i < idx;
                self.encode_bypass(bin);
                if !bin {
                    return;
                }
                i += 1;
            }
        }
    }

    /// merge_idx: truncated unary, first bin context-coded.
    fn encode_merge_idx(&mut self, idx: usize) {
        let max = self.sh.max_num_merge_cand as usize;
        if idx == 0 {
            self.encode_bin(ctx::MERGE_IDX_OFFSET, false);
            return;
        }
        self.encode_bin(ctx::MERGE_IDX_OFFSET, true);
        for _ in 1..idx {
            self.encode_bypass(true);
        }
        if idx < max - 1 {
            self.encode_bypass(false);
        }
    }

    /// mvd_coding() (7.3.8.9) for both components.
    fn encode_mvd(&mut self, mvd: Mv) {
        let ax = u32::from(mvd.x.unsigned_abs());
        let ay = u32::from(mvd.y.unsigned_abs());
        self.encode_bin(ctx::ABS_MVD_GREATER0_FLAG_OFFSET, ax > 0);
        self.encode_bin(ctx::ABS_MVD_GREATER0_FLAG_OFFSET, ay > 0);
        if ax > 0 {
            self.encode_bin(ctx::ABS_MVD_GREATER1_FLAG_OFFSET + 1, ax > 1);
        }
        if ay > 0 {
            self.encode_bin(ctx::ABS_MVD_GREATER1_FLAG_OFFSET + 1, ay > 1);
        }
        for (a, negative) in [(ax, mvd.x < 0), (ay, mvd.y < 0)] {
            if a >= 2 {
                // mvd_decode(): `n - 1` prefix ones, a terminating zero, then
                // `n` suffix bits with n = floor(log2(a)).
                let n = 31 - a.leading_zeros();
                for _ in 0..n - 1 {
                    self.encode_bypass(true);
                }
                self.encode_bypass(false);
                let suffix = a - (1 << n);
                for k in (0..n).rev() {
                    self.encode_bypass(suffix & (1 << k) != 0);
                }
            }
            if a >= 1 {
                self.encode_bypass(negative);
            }
        }
    }
}

/// Residual scan for an intra transform block: when the luma TU is smaller
/// than 16x16, the decoder picks the vertical scan for angular modes 6..14
/// and the horizontal scan for 22..30 (FFmpeg's `hls_transform_unit`), for
/// luma and chroma alike. Everything else uses the diagonal scan.
fn scan_for_mode(mode: u8, log2: u32) -> ScanType {
    if log2 < 4 {
        if (6..=14).contains(&mode) {
            return ScanType::Vert;
        }
        if (22..=30).contains(&mode) {
            return ScanType::Horiz;
        }
    }
    ScanType::Diag
}

/// Squared error between a source region and a region of a strided
/// reconstruction plane.
#[allow(clippy::too_many_arguments)]
fn plane_sse(
    src: &[u8],
    src_stride: usize,
    rec: &[u16],
    rec_stride: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
) -> u64 {
    let mut sum = 0u64;
    for j in 0..h {
        for i in 0..w {
            let e =
                i64::from(src[j * src_stride + i]) - i64::from(rec[(y + j) * rec_stride + x + i]);
            sum += (e * e) as u64;
        }
    }
    sum
}

/// Rough CABAC cost of an MVD pair, for RD comparisons only.
/// Number of CABAC bins `inter_pred_idc` spends: one for 4x8/8x4 PUs (only
/// L0 or L1), one for bi, two otherwise.
fn inter_pred_bins(pw: usize, ph: usize, pred: PredFlag) -> u32 {
    if pw + ph == 12 || pred == PredFlag::BI {
        1
    } else {
        2
    }
}

/// Number of CABAC bins `ref_idx_lx` spends on `idx` with `num_refs` active
/// references, matching [`SliceCoder::encode_ref_idx_lx`].
fn ref_idx_bins(idx: usize, num_refs: usize) -> u32 {
    let max = num_refs - 1;
    let max_ctx = max.min(2);
    let mut bins = 0;
    let mut i = 0;
    while i < max_ctx && i < idx {
        bins += 1;
        i += 1;
    }
    if i < max_ctx {
        bins += 1; // terminating zero
    } else if i == 2 {
        while i < max && i < idx {
            bins += 1;
            i += 1;
        }
        if i < max {
            bins += 1; // terminating zero
        }
    }
    bins
}

fn mvd_bits(mvd: Mv) -> u32 {
    let comp = |v: i16| -> u32 {
        let a = u32::from(v.unsigned_abs());
        if a == 0 {
            2
        } else if a == 1 {
            3
        } else {
            3 + (32 - a.leading_zeros()) * 2
        }
    };
    comp(mvd.x) + comp(mvd.y)
}

/// Transform-code one block: forward transform, quantisation, analysis and
/// decoder-exact reconstruction.
#[allow(clippy::too_many_arguments)] // mirrors the decoder's residual reconstruction inputs
fn code_block(
    src: &[u8],
    stride: usize,
    pred: &[u16],
    log2: u32,
    qp: i32,
    scan: ScanType,
    c_idx: usize,
    is_intra: bool,
) -> CodedBlock {
    let size = 1usize << log2;
    let residual: Vec<i32> = (0..size * size)
        .map(|i| i32::from(src[(i / size) * stride + i % size]) - i32::from(pred[i]))
        .collect();
    let fdct = transform::forward(&residual, log2);
    let levels = transform::quantize(&fdct, log2, qp);
    let info = coeff::analyse(&levels, log2, scan);
    let recon_residual = match info {
        Some(info) => transform::reconstruct(
            &levels,
            log2,
            qp,
            8,
            info.max_xy,
            info.col_limit,
            c_idx,
            is_intra,
        ),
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

/// HEVC Main-profile encoder producing Annex B pictures (IDR intra first,
/// then P pictures).
pub struct HevcEncoder {
    params: EncoderParams,
    sps: Sps,
    pps: Pps,
    geo: RefGeometry,
    /// QP of the picture being coded (base QP plus rate control and the
    /// per-level pyramid offset).
    qp: i32,
    /// The configured QP, before rate control and per-level offsets.
    base_qp: i32,
    /// QP added per B pyramid level when `hier` is on.
    hier_qp_offset: i32,
    /// Requested target bitrate in bits/s; `None` keeps the QP fixed.
    target_bitrate: Option<u64>,
    /// Bitrate rate controller, when a target bitrate was requested.
    rate_control: Option<RateControl>,
    force_pcm: bool,
    pcm_fallback: bool,
    /// Intra part-mode policy.
    intra_part: IntraPart,
    /// B pictures between reference pictures (0 keeps every inter picture P).
    b_frames: usize,
    /// Index of the collocated picture in the collocated reference list.
    collocated_ref_idx: u32,
    /// Pyramid reordering: a future reference is coded before the B pictures
    /// between it and the previous reference, so L1 points forward.
    reorder: bool,
    /// Hierarchical B pyramid period (0 = off): anchors every `hier`
    /// pictures with B pictures recursively between them.
    hier: u32,
    /// Frames waiting to be coded, in coding order, with their display POC
    /// and pyramid level (0 for anchors).
    ready: VecDeque<(Frame, i32, u8)>,
    /// One display-order frame held back until its future reference arrives
    /// (single-level reordering only).
    held: Option<(Frame, i32)>,
    /// Frames buffered until the next anchor closes their pyramid interval,
    /// keyed by display POC.
    pyramid: BTreeMap<i32, Frame>,
    /// Display index of the next input picture.
    poc: i32,
    /// Reconstructed reference pictures in L0 order: index 0 is the most
    /// recent picture (POC-1), index 1 the one before it, and so on, up to
    /// `params.refs` entries.
    references: Vec<RefPicture>,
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
        let mut params = EncoderParams::new(builder.width, builder.height)?;
        params.deblock = builder.options.get_bool("deblock").unwrap_or(true);
        let offset =
            |key: &str| -> i32 { builder.options.get_i64(key).unwrap_or(0).clamp(-6, 6) as i32 };
        params.deblock_beta_div2 = offset("deblock_beta");
        params.deblock_tc_div2 = offset("deblock_tc");
        let qp = match builder.options.get_i64("qp") {
            Some(qp) => i32::try_from(qp.clamp(0, 51)).map_err(|_| Error::InvalidArgument)?,
            None => DEFAULT_QP,
        };
        let force_pcm = matches!(builder.options.get("intra"), Some("pcm")) || qp <= 0;
        let pcm_fallback = builder.options.get_bool("pcm_fallback").unwrap_or(true);
        let intra_part = match builder.options.get("intra_part") {
            Some("2nx2n") => IntraPart::Force2Nx2N,
            Some("nxn") => IntraPart::ForceNxN,
            _ => IntraPart::Auto,
        };
        // Rate control (see rate_control.rs): a target bitrate turns the
        // fixed `qp` into the base QP the controller adjusts around.
        let target_bitrate = resolve_bitrate(builder)?;
        let rate_control = match target_bitrate {
            Some(bitrate) => {
                let mut rc = RateControl::new(
                    bitrate,
                    resolve_fps(builder)?,
                    qp,
                    resolve_i_qp_offset(builder),
                );
                if let Some(vbv) = resolve_vbv(builder, bitrate)? {
                    rc = rc.with_vbv(vbv);
                }
                Some(rc)
            }
            None => None,
        };
        // SAO is pointless on lossless PCM-only sessions.
        params.sao = builder.options.get_bool("sao").unwrap_or(true) && !force_pcm;
        params.amp = builder.options.get_bool("amp").unwrap_or(true);
        // Reference pictures kept in the DPB. The SPS RPS, the PPS active
        // counts and the encoder's own reference buffer all follow this.
        params.refs = builder.options.get_i64("refs").unwrap_or(1).clamp(1, 4) as usize;
        // Temporal MVP (collocated picture merge/AMVP candidate).
        params.tmvp = builder.options.get_bool("tmvp").unwrap_or(true);
        let b_frames = builder.options.get_i64("bframes").unwrap_or(0).clamp(0, 3) as usize;
        let collocated_ref_idx = builder
            .options
            .get_i64("collocated")
            .unwrap_or(0)
            .clamp(0, 3) as u32;
        // Pyramid reordering: code the future reference first and the B in
        // between second, so L1 points at a genuinely future picture.
        let reorder = builder.options.get_bool("reorder").unwrap_or(false);
        // Hierarchical B pyramids: an anchor every `hier` pictures with the
        // B levels recursively between two anchors. Periods 4 and 8 are
        // supported; anything else leaves the encoder on the flat schedule.
        let hier = match builder.options.get_i64("hier") {
            Some(period @ (4 | 8)) => period as u32,
            _ => 0,
        };
        let hier_qp_offset = builder
            .options
            .get_i64("hier_qp_offset")
            .unwrap_or(0)
            .clamp(-6, 6) as i32;
        params.hier = hier;
        params.reorder = reorder || hier > 0;
        let vps_rbsp = params.vps_rbsp();
        let sps_rbsp = params.sps_rbsp();
        let pps_rbsp = params.pps_rbsp();
        // Parse our own parameter sets: the merge/AMVP derivations consume the
        // same typed SPS/PPS the decoder builds from this stream.
        let sps = parse_sps(&sps_rbsp, 0).map_err(|_| Error::InvalidArgument)?;
        let pps = parse_pps(&pps_rbsp, &sps).map_err(|_| Error::InvalidArgument)?;
        let geo = RefGeometry::from_ps(&sps, &pps);
        Ok(Self {
            params,
            sps,
            pps,
            geo,
            qp,
            base_qp: qp,
            hier_qp_offset,
            target_bitrate,
            rate_control,
            force_pcm,
            pcm_fallback,
            intra_part,
            b_frames,
            collocated_ref_idx,
            reorder,
            hier,
            ready: VecDeque::new(),
            held: None,
            pyramid: BTreeMap::new(),
            poc: 0,
            references: Vec::new(),
            #[cfg(test)]
            last_recon: None,
            pending: VecDeque::new(),
            draining: false,
            vps_rbsp,
            sps_rbsp,
            pps_rbsp,
        })
    }

    /// QP of the last coded picture: the rate controller's choice when rate
    /// control is enabled, the fixed `qp` otherwise.
    pub fn current_qp(&self) -> i32 {
        self.qp
    }

    /// Requested target bitrate in bits/s, if rate control is enabled.
    pub fn target_bitrate(&self) -> Option<u64> {
        self.target_bitrate
    }

    /// Mean bitrate actually produced so far, in bits/s, if rate control is
    /// enabled and at least one picture has been coded.
    pub fn achieved_bitrate(&self) -> Option<f64> {
        self.rate_control.as_ref()?.achieved_bitrate()
    }

    /// Slice header (H.265 7.3.6.1) for an IDR I slice, followed by the CABAC
    /// slice data (7.3.8.1). Returns the RBSP and the reconstruction.
    fn idr_slice_rbsp(&mut self, planes: &PackedPlanes) -> Vec<u8> {
        let ctb_count = self.params.ctb_width * self.params.ctb_height;
        let mut bw = BitWriter::with_capacity(32);
        // slice_segment_header()
        bw.put_bit(true); // first_slice_segment_in_pic_flag
        bw.put_bit(false); // no_output_of_prior_pics_flag (IRAP)
        bw.put_ue(0); // slice_pic_parameter_set_id
        bw.put_ue(2); // slice_type: I
        if self.params.sao {
            bw.put_bit(true); // slice_sao_luma_flag
            bw.put_bit(true); // slice_sao_chroma_flag
        }
        bw.put_se(self.qp - 26); // slice_qp_delta (init_qp_minus26 = 0)
        bw.byte_alignment();

        // The decoder derives these from the PPS: deblocking_filter_override
        // is disabled, so the slice inherits the PPS filter settings.
        let sh = SliceHeader {
            first_slice_in_pic_flag: true,
            slice_type: SliceType::I,
            slice_qp: self.qp,
            slice_qp_delta: self.qp - 26,
            slice_sample_adaptive_offset_flag: [self.params.sao; 3],
            disable_deblocking_filter_flag: self.pps.disable_dbf,
            beta_offset: self.pps.beta_offset,
            tc_offset: self.pps.tc_offset,
            slice_loop_filter_across_slices_enabled_flag: self
                .pps
                .seq_loop_filter_across_slices_enabled_flag,
            ..Default::default()
        };
        let make_setup = |sao_plan: Option<SaoPlan>| SliceSetup {
            params: &self.params,
            planes,
            qp: self.qp,
            force_pcm: self.force_pcm,
            pcm_fallback: self.pcm_fallback,
            p_slice: false,
            references: &[],
            geo: &self.geo,
            sps: &self.sps,
            pps: &self.pps,
            sh: sh.clone(),
            rpl: [RefPicList::default(); 2],
            sao: sao_plan,
            intra_part: self.intra_part,
        };
        let (slice_data, recon, mvf) = if self.params.sao {
            // Analysis pass without SAO syntax, then a final pass that codes
            // the parameters chosen from the deblocked reconstruction.
            let plan = {
                let mut probe = SliceCoder::new(make_setup(None), ctb_count);
                let _ = probe.encode_picture();
                probe.decide_sao()
            };
            let mut writer = SliceCoder::new(make_setup(Some(plan)), ctb_count);
            let data = writer.encode_picture();
            (data, writer.pic, writer.mvf)
        } else {
            let mut writer = SliceCoder::new(make_setup(None), ctb_count);
            let data = writer.encode_picture();
            (data, writer.pic, writer.mvf)
        };
        #[cfg(test)]
        {
            self.last_recon = Some(recon.to_u8_planes());
        }
        // An IDR flushes the DPB: it becomes the only reference. Its motion
        // field is all INTRA and it has no reference lists, exactly like the
        // decoder's DPB frame for an I slice.
        self.references.clear();
        self.references.insert(
            0,
            RefPicture::from_picture(
                &recon,
                HevcFrame {
                    poc: 0,
                    tab_mvf: mvf,
                    ..Default::default()
                },
            ),
        );
        self.references.truncate(self.params.refs);

        let mut out = bw.into_bytes();
        out.extend_from_slice(&slice_data);
        out
    }

    /// Slice header and slice data of an inter picture (P or B) predicting
    /// from `self.references`.
    fn inter_slice_rbsp(
        &mut self,
        planes: &PackedPlanes,
        slice_type: SliceType,
        poc: i32,
    ) -> Vec<u8> {
        let b_slice = slice_type == SliceType::B;
        let references = std::mem::take(&mut self.references);
        let ctb_count = self.params.ctb_width * self.params.ctb_height;
        let mut rpl = [RefPicList::default(); 2];
        // Short-term RPS entries as (POC, used_by_curr_pic): negative deltas
        // in L0 order, then positive deltas in L1 order. The order is the one
        // the decoder's slice_rpl rebuilds ST_CURR_BEF / ST_CURR_AFT from, so
        // the encoder's lists and the decoder's agree entry for entry.
        let mut neg: Vec<(i32, bool)> = Vec::new();
        let mut pos: Vec<(i32, bool)> = Vec::new();
        let use_sps_rps;
        // Pictures the decoder must still hold after this one (hier mode).
        let mut keep: Vec<i32> = Vec::new();
        if self.hier > 0 {
            // Hierarchical pyramid: both lists are the pictures around this
            // one in display order (closest first). The RPS also keeps what
            // later pictures of the open interval will still reference,
            // marked unused so those pictures stay in the DPB without
            // joining a list.
            let mut past: Vec<i32> = references
                .iter()
                .map(|r| r.poc())
                .filter(|&p| p < poc)
                .collect();
            past.sort_by_key(|&p| poc - p);
            past.truncate(1);
            let mut future: Vec<i32> = references
                .iter()
                .map(|r| r.poc())
                .filter(|&p| p > poc)
                .collect();
            future.sort_by_key(|&p| p - poc);
            future.truncate(1);
            keep = self.keep_set(poc, &past, &future);
            // Only already decoded pictures can be named by this RPS.
            let avail: Vec<i32> = references.iter().map(|r| r.poc()).collect();
            for &p in keep
                .iter()
                .rev()
                .filter(|&&p| p < poc && avail.contains(&p))
            {
                neg.push((p, past.contains(&p)));
            }
            for &p in keep.iter().filter(|&&p| p > poc && avail.contains(&p)) {
                pos.push((p, future.contains(&p)));
            }
            for &(p, used) in &neg {
                if used {
                    rpl[L0].list[rpl[L0].nb_refs] = p;
                    rpl[L0].nb_refs += 1;
                }
            }
            for &(p, used) in &pos {
                if used {
                    rpl[L1].list[rpl[L1].nb_refs] = p;
                    rpl[L1].nb_refs += 1;
                }
            }
            use_sps_rps = false;
        } else if self.reorder {
            // Pyramid order: L0 is every past picture (closest first), L1 the
            // future reference, exactly the list order the decoder's
            // slice_rpl builds from ST_CURR_BEF / ST_CURR_AFT.
            let mut past: Vec<i32> = references
                .iter()
                .map(|r| r.poc())
                .filter(|&p| p < poc)
                .collect();
            past.sort_by_key(|&p| poc - p);
            past.truncate(self.params.refs);
            let mut future: Vec<i32> = references
                .iter()
                .map(|r| r.poc())
                .filter(|&p| p > poc)
                .collect();
            future.sort_by_key(|&p| p - poc);
            future.truncate(1);
            for &p in &past {
                neg.push((p, true));
            }
            for &p in &future {
                pos.push((p, true));
            }
            for (i, &p) in past.iter().enumerate() {
                rpl[L0].list[i] = p;
            }
            rpl[L0].nb_refs = past.len();
            for (i, &p) in future.iter().enumerate() {
                rpl[L1].list[i] = p;
            }
            rpl[L1].nb_refs = future.len();
            use_sps_rps = false;
        } else {
            // L0 is the short-term RPS in order: [poc-1, poc-2, ...]. Until
            // `refs` pictures exist the slice header carries a shorter RPS of
            // its own: FFmpeg refuses a non-IRAP slice that names a picture
            // missing from the DPB, so the early pictures may only reference
            // what exists.
            let active = references.len().min(self.params.refs);
            use_sps_rps = active == self.params.refs;
            for (i, reference) in references.iter().enumerate() {
                rpl[L0].list[i] = reference.poc();
            }
            rpl[L0].nb_refs = active;
            if b_slice {
                // No positive pictures in the RPS, so slice_rpl builds L1
                // from ST_CURR_BEF as well: L1 is L0 entry for entry.
                rpl[L1] = rpl[L0];
            }
            for &p in &rpl[L0].list[..active] {
                neg.push((p, true));
            }
        }
        // Temporal MVP needs a collocated picture with a real motion field:
        // the IDR is the only intra picture, so every picture after the first
        // P has one. A B picture takes it from L1 (the future reference, the
        // one HM picks for B slices), everything else from L0.
        let collocated_list = if b_slice && rpl[L1].nb_refs > 0 {
            L1
        } else {
            L0
        };
        let tmvp = self.params.tmvp && poc >= 2 && rpl[collocated_list].nb_refs >= 1;
        let collocated_ref_idx = self
            .collocated_ref_idx
            .min(rpl[collocated_list].nb_refs.saturating_sub(1) as u32);
        let short_term_rps = if use_sps_rps {
            self.sps.st_rps.first().cloned()
        } else {
            let mut rps = oxmpeg_codec_hevc_ps::ShortTermRps {
                num_negative_pics: neg.len() as u32,
                num_delta_pocs: (neg.len() + pos.len()) as u32,
                ..Default::default()
            };
            for (i, &(p, used)) in neg.iter().enumerate() {
                rps.delta_poc[i] = p - poc;
                if used {
                    rps.used |= 1 << i;
                }
            }
            for (i, &(p, used)) in pos.iter().enumerate() {
                let k = neg.len() + i;
                rps.delta_poc[k] = p - poc;
                if used {
                    rps.used |= 1 << k;
                }
            }
            Some(rps)
        };
        let poc_bits = self.sps.log2_max_poc_lsb;
        let poc_lsb = (poc as u32) & ((1 << poc_bits) - 1);
        let sh = SliceHeader {
            first_slice_in_pic_flag: true,
            slice_type,
            pic_order_cnt_lsb: poc_lsb,
            poc,
            short_term_rps,
            slice_temporal_mvp_enabled_flag: tmvp,
            collocated_list,
            collocated_ref_idx,
            nb_refs: [
                rpl[L0].nb_refs as u32,
                if b_slice { rpl[L1].nb_refs as u32 } else { 0 },
            ],
            mvd_l1_zero_flag: false,
            max_num_merge_cand: MAX_MERGE_CAND,
            slice_qp: self.qp,
            slice_qp_delta: self.qp - 26,
            slice_sample_adaptive_offset_flag: [self.params.sao; 3],
            disable_deblocking_filter_flag: self.pps.disable_dbf,
            beta_offset: self.pps.beta_offset,
            tc_offset: self.pps.tc_offset,
            slice_loop_filter_across_slices_enabled_flag: self
                .pps
                .seq_loop_filter_across_slices_enabled_flag,
            ..Default::default()
        };

        let mut bw = BitWriter::with_capacity(32);
        bw.put_bit(true); // first_slice_segment_in_pic_flag
        // No no_output_of_prior_pics_flag: not an IRAP picture.
        bw.put_ue(0); // slice_pic_parameter_set_id
        bw.put_ue(if b_slice { 0 } else { 1 }); // slice_type: B = 0, P = 1
        bw.put_bits(poc_lsb, poc_bits); // slice_pic_order_cnt_lsb
        if use_sps_rps {
            bw.put_bit(true); // short_term_ref_pic_set_sps_flag
        // One short-term RPS in the SPS: no short_term_ref_pic_set_idx
        // bits.
        } else {
            bw.put_bit(false);
            // short_term_ref_pic_set(stRpsIdx = num_short_term_ref_pic_sets):
            // stRpsIdx != 0, so the prediction flag comes first.
            bw.put_bit(false); // inter_ref_pic_set_prediction_flag
            bw.put_ue(neg.len() as u32); // num_negative_pics
            bw.put_ue(pos.len() as u32); // num_positive_pics
            let mut prev = 0i32;
            for &(p, used) in &neg {
                let delta = p - poc;
                bw.put_ue((prev - delta - 1) as u32); // delta_poc_s0_minus1
                prev = delta;
                bw.put_bit(used); // used_by_curr_pic_s0_flag
            }
            let mut prev = 0i32;
            for &(p, used) in &pos {
                let delta = p - poc;
                bw.put_ue((delta - prev - 1) as u32); // delta_poc_s1_minus1
                prev = delta;
                bw.put_bit(used); // used_by_curr_pic_s1_flag
            }
        }
        if self.params.tmvp {
            bw.put_bit(tmvp); // slice_temporal_mvp_enabled_flag
        }
        if self.params.sao {
            bw.put_bit(true); // slice_sao_luma_flag
            bw.put_bit(true); // slice_sao_chroma_flag
        }
        if use_sps_rps {
            bw.put_bit(false); // num_ref_idx_active_override_flag (PPS default)
        } else {
            bw.put_bit(true); // num_ref_idx_active_override_flag
            bw.put_ue(rpl[L0].nb_refs as u32 - 1); // num_ref_idx_l0_active_minus1
            if b_slice {
                bw.put_ue(rpl[L1].nb_refs as u32 - 1); // num_ref_idx_l1_active_minus1
            }
        }
        if b_slice {
            bw.put_bit(false); // mvd_l1_zero_flag: every L1 MVD is coded
        }
        if tmvp {
            if b_slice {
                bw.put_bit(collocated_list == L0); // collocated_from_l0_flag
            }
            if sh.nb_refs[collocated_list] > 1 {
                bw.put_ue(collocated_ref_idx); // collocated_ref_idx
            }
        }
        bw.put_ue(0); // five_minus_max_num_merge_cand
        bw.put_se(self.qp - 26); // slice_qp_delta
        bw.byte_alignment();

        let make_setup = |sao_plan: Option<SaoPlan>| SliceSetup {
            params: &self.params,
            planes,
            qp: self.qp,
            force_pcm: false,
            pcm_fallback: false,
            p_slice: true,
            references: &references,
            geo: &self.geo,
            sps: &self.sps,
            pps: &self.pps,
            sh: sh.clone(),
            rpl,
            sao: sao_plan,
            intra_part: self.intra_part,
        };
        let (slice_data, recon, mvf) = if self.params.sao {
            // Analysis pass without SAO syntax, then a final pass that codes
            // the parameters chosen from the deblocked reconstruction.
            let plan = {
                let mut probe = SliceCoder::new(make_setup(None), ctb_count);
                let _ = probe.encode_picture();
                probe.decide_sao()
            };
            let mut writer = SliceCoder::new(make_setup(Some(plan)), ctb_count);
            let data = writer.encode_picture();
            (data, writer.pic, writer.mvf)
        } else {
            let mut writer = SliceCoder::new(make_setup(None), ctb_count);
            let data = writer.encode_picture();
            (data, writer.pic, writer.mvf)
        };
        #[cfg(test)]
        {
            self.last_recon = Some(recon.to_u8_planes());
        }
        // The new picture joins the DPB. Its DPB frame carries the motion
        // field and reference lists temporal MVP will read.
        self.references = references;
        self.references.insert(
            0,
            RefPicture::from_picture(
                &recon,
                HevcFrame {
                    poc,
                    tab_mvf: mvf,
                    rpl: vec![rpl],
                    rpl_tab: vec![0; ctb_count as usize],
                    ..Default::default()
                },
            ),
        );
        if self.hier > 0 {
            // The RPS of this picture is exactly what the decoder keeps (it
            // releases everything else), and the picture itself stays until
            // a later RPS drops it.
            self.references
                .retain(|r| r.poc() == poc || keep.contains(&r.poc()));
            self.references.sort_by_key(|r| std::cmp::Reverse(r.poc()));
        } else if self.reorder {
            // Keep a window of `refs` past pictures around the future one.
            self.references.sort_by_key(|r| std::cmp::Reverse(r.poc()));
            self.references.truncate(self.params.refs + 1);
        } else {
            self.references.truncate(self.params.refs);
        }

        let mut out = bw.into_bytes();
        out.extend_from_slice(&slice_data);
        out
    }

    /// POCs the RPS of the picture at `poc` must keep in the DPB: its own
    /// list entries plus every picture the not-yet-coded pictures of the open
    /// pyramid interval will need. A future picture can only reference its
    /// nearest already-coded neighbour on each side, so keeping those is
    /// enough; anything else is released exactly like the decoder releases
    /// pictures missing from the RPS.
    /// Pyramid coding order for the interval `(lo, hi]`, `hi` already
    /// emitted as the anchor: recursively the midpoint, then the two halves.
    /// `mid` gets `level`, its children `level + 1`.
    fn emit_pyramid(&self, lo: i32, hi: i32, level: u8, out: &mut Vec<(i32, u8)>) {
        if hi - lo <= 1 {
            return;
        }
        let mid = (lo + hi) / 2;
        out.push((mid, level));
        self.emit_pyramid(lo, mid, level + 1, out);
        self.emit_pyramid(mid, hi, level + 1, out);
    }

    fn keep_set(&self, poc: i32, past: &[i32], future: &[i32]) -> Vec<i32> {
        let mut keep: Vec<i32> = past.iter().chain(future).copied().collect();
        let mut coded: Vec<i32> = self.references.iter().map(|r| r.poc()).collect();
        coded.push(poc);
        for entry in &self.ready {
            let q = entry.1;
            let mut lo: Option<i32> = None;
            let mut hi: Option<i32> = None;
            for &c in &coded {
                if c < q && lo.is_none_or(|l| c > l) {
                    lo = Some(c);
                }
                if c > q && hi.is_none_or(|h| c < h) {
                    hi = Some(c);
                }
            }
            keep.extend(lo);
            keep.extend(hi);
            coded.push(q);
        }
        keep.sort_unstable();
        keep.dedup();
        keep
    }

    fn encode_frame(&mut self, frame: &Frame, poc: i32, level: u8) -> Result<Packet> {
        let video = frame.video().ok_or(Error::InvalidData)?;
        if video.width != self.params.width || video.height != self.params.height {
            return Err(Error::InvalidArgument);
        }
        let planes = PackedPlanes::from_frame(video)?;
        let idr = self.references.is_empty() || self.force_pcm;
        // Rate control picks this picture's QP from the sizes of the
        // pictures coded so far; the first picture keeps the base QP. In a
        // pyramid the B level adds its offset on top: deeper (less referenced)
        // pictures are cheaper, so they spend fewer bits for the same
        // distortion budget.
        let base_qp = if let Some(rc) = &self.rate_control {
            rc.qp_for_picture(idr)
        } else {
            self.base_qp
        };
        let level_offset = if self.hier > 0 {
            self.hier_qp_offset * i32::from(level)
        } else {
            0
        };
        self.qp = (base_qp + level_offset).clamp(0, 51);
        // Inter picture type. Without reordering: a repeating B...B P pattern
        // when `bframes` is set (low-delay B, both lists from already coded
        // pictures). With reordering: odd pictures are B between the previous
        // and the next even picture, which was coded first; a final odd
        // picture with no future reference stays P. In a pyramid every
        // non-anchor level is B when both sides are coded.
        let b_slice = if self.hier > 0 {
            !idr && level > 0 && self.references.iter().any(|r| r.poc() > poc)
        } else if self.reorder {
            !idr && poc % 2 == 1 && self.references.iter().any(|r| r.poc() > poc)
        } else {
            !idr && self.b_frames > 0
                && poc >= 2
                && ((poc as usize - 2) % (self.b_frames + 1) < self.b_frames)
        };
        let (slice_rbsp, nal_type) = if idr {
            (self.idr_slice_rbsp(&planes), NAL_TYPE_IDR_W_RADL)
        } else {
            let slice_type = if b_slice { SliceType::B } else { SliceType::P };
            (
                self.inter_slice_rbsp(&planes, slice_type, poc),
                NAL_TYPE_TRAIL_R,
            )
        };

        let mut data = Vec::with_capacity(
            self.vps_rbsp.len() + self.sps_rbsp.len() + self.pps_rbsp.len() + slice_rbsp.len() + 64,
        );
        // Parameter sets precede IDR pictures only: repeating them before a P
        // picture would make decoders treat the SPS as a new sequence and
        // flush the reference DPB.
        if idr {
            data.extend_from_slice(&nal_to_annexb(NAL_TYPE_VPS, &self.vps_rbsp));
            data.extend_from_slice(&nal_to_annexb(NAL_TYPE_SPS, &self.sps_rbsp));
            data.extend_from_slice(&nal_to_annexb(NAL_TYPE_PPS, &self.pps_rbsp));
        }
        data.extend_from_slice(&nal_to_annexb(nal_type, &slice_rbsp));

        // The coded size includes parameter sets on IDR pictures, as it
        // would in the stream a muxer writes.
        if let Some(rc) = &mut self.rate_control {
            rc.record((data.len() as u64) * 8);
        }

        let mut packet = Packet::from_slice(&data);
        packet.pts = frame.pts;
        packet.dts = frame.pts;
        packet.duration = frame.duration;
        packet.flags = if idr {
            PacketFlags::KEY
        } else {
            PacketFlags::empty()
        };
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
        loop {
            if let Some((frame, poc, level)) = self.ready.pop_front() {
                return self.encode_frame(&frame, poc, level);
            }
            if let Some(frame) = self.pending.pop_front() {
                let poc = self.poc;
                self.poc += 1;
                if self.hier > 0 {
                    // Hierarchical schedule: buffer frames until the anchor
                    // that closes their interval arrives, then emit the whole
                    // interval in pyramid order.
                    if poc == 0 {
                        return self.encode_frame(&frame, 0, 0);
                    }
                    self.pyramid.insert(poc, frame);
                    let period = self.hier as i32;
                    if poc % period == 0 {
                        let lo = poc - period;
                        let mut order = vec![(poc, 0u8)];
                        self.emit_pyramid(lo, poc, 1, &mut order);
                        for (p, level) in order {
                            if let Some(f) = self.pyramid.remove(&p) {
                                self.ready.push_back((f, p, level));
                            }
                        }
                    }
                    continue;
                }
                if !self.reorder {
                    return self.encode_frame(&frame, poc, 0);
                }
                // Pyramid schedule: the IDR is coded at once, an odd picture
                // is held until its future reference arrives, and an even
                // picture is coded together with the held B before it.
                if poc == 0 {
                    return self.encode_frame(&frame, 0, 0);
                }
                if poc % 2 == 1 {
                    self.held = Some((frame, poc));
                    continue;
                }
                self.ready.push_back((frame, poc, 0));
                if let Some((held, hpoc)) = self.held.take() {
                    self.ready.push_back((held, hpoc, 0));
                }
                continue;
            }
            if self.draining {
                if self.hier > 0 {
                    // Tail shorter than one pyramid interval: code the
                    // highest remaining POC first, then the rest in
                    // descending display order so every picture has its
                    // future reference coded before it.
                    let mut pocs: Vec<i32> = self.pyramid.keys().copied().collect();
                    pocs.sort_unstable_by(|a, b| b.cmp(a));
                    for (i, p) in pocs.into_iter().enumerate() {
                        if let Some(f) = self.pyramid.remove(&p) {
                            self.ready.push_back((f, p, u8::from(i > 0)));
                        }
                    }
                    if !self.ready.is_empty() {
                        continue;
                    }
                } else if let Some((held, hpoc)) = self.held.take() {
                    self.ready.push_back((held, hpoc, 0));
                    continue;
                }
                return Err(Error::Eof);
            }
            return Err(Error::Again);
        }
    }

    fn flush(&mut self) {
        self.pending.clear();
        self.ready.clear();
        self.held = None;
        self.pyramid.clear();
        self.draining = false;
        self.references.clear();
        self.poc = 0;
    }
}

struct HevcEncoderFactory;

impl EncoderFactory for HevcEncoderFactory {
    fn descriptor(&self) -> &EncoderDescriptor {
        static DESC: EncoderDescriptor = EncoderDescriptor {
            codec_id: CodecId::Hevc,
            name: "hevc",
            long_name: "HEVC / H.265 encoder",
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
        Ok(Box::new(HevcEncoder::new(&builder)?))
    }
}

inventory::submit!(&HevcEncoderFactory as &dyn EncoderFactory);

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_codec::decoder::{CodecParameters, Decoder};
    use oxmpeg_codec_hevc::HevcDecoder;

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

    /// Compare the decoded visible samples with the encoder's last
    /// reconstruction, plane by plane.
    fn assert_recon_matches(dec: &Frame, recon: &[Vec<u8>; 3]) {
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

    /// The encoder's prediction-loop reconstruction must equal the samples
    /// the decoder produces, sample for sample, on a multi-CTB picture.
    #[test]
    fn reconstruction_matches_decoder() {
        let f = frame(64, 48, |x, y| ((x * 5 + y * 11) % 256) as u8);
        let mut enc = HevcEncoder::new(&builder(64, 48, 26)).unwrap();
        let data = encode_packet(&mut enc, &f);
        let dec = decode(&data);
        assert_recon_matches(&dec, enc.last_recon.as_ref().unwrap());
    }

    /// Both intra part modes must reconstruct exactly like the decoder.
    #[test]
    fn forced_intra_part_modes_match_decoder() {
        let f = frame(64, 48, |x, y| ((x * 5 + y * 11) % 256) as u8);
        for part in ["2nx2n", "nxn"] {
            let mut b = builder(64, 48, 26);
            b.options.set("intra_part", part);
            let mut enc = HevcEncoder::new(&b).unwrap();
            let data = encode_packet(&mut enc, &f);
            let dec = decode(&data);
            assert_recon_matches(&dec, enc.last_recon.as_ref().unwrap());
        }
    }

    /// Forced NxN must reconstruct exactly like the decoder at every picture
    /// size, with and without in-loop filters: 4x4 intra luma TUs have their
    /// own inverse transform (H.265 8.6.4.2), easy to miss.
    #[test]
    fn forced_nxn_reconstruction_matches_decoder_at_all_sizes() {
        for (w, h) in [(16u32, 16u32), (32, 16), (64, 48)] {
            for filters in [false, true] {
                let f = frame(w, h, |x, y| ((x * 5 + y * 11) % 256) as u8);
                let mut b = builder(w, h, 26);
                b.options.set("intra_part", "nxn");
                if !filters {
                    b.options.set("deblock", "0");
                    b.options.set("sao", "0");
                }
                let mut enc = HevcEncoder::new(&b).unwrap();
                let data = encode_packet(&mut enc, &f);
                let dec = decode(&data);
                assert_recon_matches(&dec, enc.last_recon.as_ref().unwrap());
            }
        }
    }

    /// With both in-loop filters off, the stored reconstruction is pure
    /// prediction plus residual: it must match the decoder exactly.
    #[test]
    fn reconstruction_matches_decoder_without_filters() {
        let f = frame(64, 48, |x, y| ((x * 5 + y * 11) % 256) as u8);
        let mut b = builder(64, 48, 26);
        b.options.set("deblock", "0");
        b.options.set("sao", "0");
        let mut enc = HevcEncoder::new(&b).unwrap();
        let data = encode_packet(&mut enc, &f);
        let dec = decode(&data);
        assert_recon_matches(&dec, enc.last_recon.as_ref().unwrap());
    }

    /// Encode `frames` as one packet per picture and decode them the same
    /// way (a packet holding several access units is not a supported input
    /// shape), returning the last decoded frame.
    fn encode_decode_sequence(enc: &mut HevcEncoder, frames: &[&Frame]) -> Frame {
        let packets: Vec<Vec<u8>> = frames
            .iter()
            .map(|f| encode_packet(enc, f))
            .collect::<Vec<_>>();
        let params = CodecParameters::new(CodecId::Hevc, MediaType::Video);
        let mut dec = HevcDecoder::new(params).unwrap();
        for (pts, data) in packets.iter().enumerate() {
            let mut pkt = oxmpeg_core::packet::Packet::from_slice(data);
            pkt.pts = pts as i64;
            dec.send_packet(Some(&pkt)).unwrap();
        }
        dec.send_packet(None).unwrap();
        let mut last = None;
        loop {
            let Ok(f) = dec.receive_frame() else { break };
            last = Some(f);
        }
        last.expect("every picture decoded")
    }

    /// Forced NxN must also reconstruct exactly in an inter picture, where
    /// the intra candidate competes with inter coding.
    #[test]
    fn forced_nxn_p_slice_reconstruction_matches_decoder() {
        let f1 = frame(64, 48, |x, y| ((x * 5 + y * 11) % 256) as u8);
        let f2 = frame(64, 48, |x, y| ((x * 9 + y * 3 + 7) % 256) as u8);
        for filters in [false, true] {
            let mut b = builder(64, 48, 34);
            b.options.set("intra_part", "nxn");
            if !filters {
                b.options.set("deblock", "0");
                b.options.set("sao", "0");
            }
            let mut enc = HevcEncoder::new(&b).unwrap();
            let dec = encode_decode_sequence(&mut enc, &[&f1, &f2]);
            assert_recon_matches(&dec, enc.last_recon.as_ref().unwrap());
        }
    }

    /// Inter reconstruction without in-loop filters: isolates prediction and
    /// residual coding from the filter tables.
    #[test]
    fn p_slice_reconstruction_matches_decoder_without_filters() {
        let f1 = frame(64, 48, |x, y| ((x * 5 + y * 11) % 256) as u8);
        let f2 = frame(64, 48, |x, y| ((x * 9 + y * 3 + 7) % 256) as u8);
        let mut b = builder(64, 48, 34);
        b.options.set("deblock", "0");
        b.options.set("sao", "0");
        let mut enc = HevcEncoder::new(&b).unwrap();
        let dec = encode_decode_sequence(&mut enc, &[&f1, &f2]);
        assert_recon_matches(&dec, enc.last_recon.as_ref().unwrap());
    }

    /// The same bit-identity must hold for an inter picture, whose
    /// reconstruction depends on the deblocked reference picture.
    #[test]
    fn p_slice_reconstruction_matches_decoder() {
        let f1 = frame(64, 48, |x, y| ((x * 5 + y * 11) % 256) as u8);
        let f2 = frame(64, 48, |x, y| ((x * 9 + y * 3 + 7) % 256) as u8);
        let mut enc = HevcEncoder::new(&builder(64, 48, 34)).unwrap();
        let dec = encode_decode_sequence(&mut enc, &[&f1, &f2]);
        assert_recon_matches(&dec, enc.last_recon.as_ref().unwrap());
    }

    /// Multiple L0 references must reconstruct bit-exactly too, including
    /// the first inter picture where the RPS names more references than the
    /// DPB holds yet.
    #[test]
    fn p_slice_multi_ref_reconstruction_matches_decoder() {
        let frames: Vec<Frame> = (0..4)
            .map(|i| frame(64, 48, move |x, y| ((x * 5 + y * 11 + i * 23) % 256) as u8))
            .collect();
        let refs: Vec<&Frame> = frames.iter().collect();
        for refs_opt in [2i64, 3] {
            let mut b = builder(64, 48, 34);
            b.options.set("refs", refs_opt.to_string());
            let mut enc = HevcEncoder::new(&b).unwrap();
            let dec = encode_decode_sequence(&mut enc, &refs);
            assert_recon_matches(&dec, enc.last_recon.as_ref().unwrap());
        }
    }

    /// B pictures (L0/L1 from past references) must reconstruct bit-exactly,
    /// including bi-predicted and L1-only PUs.
    #[test]
    fn b_slice_reconstruction_matches_decoder() {
        let frames: Vec<Frame> = (0..5)
            .map(|i| frame(64, 48, move |x, y| ((x * 7 + y * 5 + i * 31) % 256) as u8))
            .collect();
        let refs: Vec<&Frame> = frames.iter().collect();
        for bframes in [1i64, 2] {
            for qp in [22i64, 34] {
                let mut b = builder(64, 48, qp);
                b.options.set("refs", "2");
                b.options.set("bframes", bframes.to_string());
                let mut enc = HevcEncoder::new(&b).unwrap();
                let dec = encode_decode_sequence(&mut enc, &refs);
                assert_recon_matches(&dec, enc.last_recon.as_ref().unwrap());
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

    /// SAO is in-loop: the encoder's filtered reconstruction must equal the
    /// decoder's output and must not increase the error at equal QP.
    #[test]
    fn sao_reduces_reconstruction_error() {
        let f = frame(64, 48, |x, y| ((x * 5 + y * 11) % 256) as u8);
        let mut errors = Vec::new();
        for sao in ["0", "1"] {
            let mut b = builder(64, 48, 26);
            b.options.set("sao", sao);
            let mut enc = HevcEncoder::new(&b).unwrap();
            let data = encode_packet(&mut enc, &f);
            let dec = decode(&data);
            assert_recon_matches(&dec, enc.last_recon.as_ref().unwrap());
            let v = dec.video().unwrap();
            let src = f.video().unwrap();
            let mut sse = 0u64;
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
                        let d = a - i64::from(bytes[p.offset + y * p.linesize + x]);
                        sse += (d * d) as u64;
                    }
                }
            }
            errors.push(sse);
        }
        assert!(
            errors[1] <= errors[0],
            "SAO increased SSE: {} -> {}",
            errors[0],
            errors[1]
        );
    }

    /// SAO must still run (and match the decoder) when deblocking is off.
    #[test]
    fn sao_without_deblock_matches_decoder() {
        let f = frame(64, 48, |x, y| ((x * 5 + y * 11) % 256) as u8);
        let mut b = builder(64, 48, 26);
        b.options.set("deblock", "0");
        let mut enc = HevcEncoder::new(&b).unwrap();
        let data = encode_packet(&mut enc, &f);
        let dec = decode(&data);
        assert_recon_matches(&dec, enc.last_recon.as_ref().unwrap());
    }

    /// SAO and PCM fallback in the same picture: PCM CTBs are restored by the
    /// decoder's SAO pass, the others are filtered, and the encoder's
    /// reconstruction must follow both rules.
    #[test]
    fn sao_with_pcm_fallback_matches_decoder() {
        let f = frame(64, 48, |x, y| ((x * 37 + y * 17) % 256) as u8);
        let mut b = builder(64, 48, 1);
        b.options.set("pcm_fallback", "1");
        let mut enc = HevcEncoder::new(&b).unwrap();
        let data = encode_packet(&mut enc, &f);
        let dec = decode(&data);
        assert_recon_matches(&dec, enc.last_recon.as_ref().unwrap());
    }
}
