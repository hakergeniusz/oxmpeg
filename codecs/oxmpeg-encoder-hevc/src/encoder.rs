//! HEVC/H.265 encoder with IDR intra, P and B inter pictures.
//!
//! The first picture is a single-slice IDR_W_RADL intra picture; later
//! anchors are single-slice P pictures and, with the `bframes` option, the
//! pictures between two anchors are B pictures (IBBP with a B pyramid). The
//! short-term RPS of every inter slice carries exactly the pictures its
//! L0/L1 lists need; B slices activate two entries per list, enable temporal
//! MVP and rely on the SPS reorder fields for display-order output.
//! Pictures are made of 16x16 CTBs, each one unsplit 16x16 coding unit:
//!
//! - intra CUs are 2Nx2N, with a residual quadtree that splits the 16x16
//!   luma transform block into 8x8 TUs (and the 8x8 chroma block into 4x4
//!   chroma TUs) when rate-distortion says so, down to 4x4 TUs with
//!   `tu_depth = 2` (the 4x4 chroma is then carried to the last child);
//!   `max_transform_hierarchy_depth_intra` signals the depth;
//! - inter CUs are 16x16, either merge/skip (candidate list derived exactly
//!   like the decoder's, temporal candidate included) or AMVP (MVP per list
//!   from the AMVP candidate list, signalled MVD), with L0, L1 or averaged
//!   bi-prediction through the decoder's DSP kernels;
//! - B-slice CUs additionally RD-compare the sub-CU partitions 2NxN, Nx2N
//!   and NxN against 2Nx2N: each PU is decided in z-scan order (its own
//!   merge/AMVP list, direction and vectors), and a non-2Nx2N part mode
//!   splits the transform tree by inference (7.3.8.8) into four 8x8 luma
//!   TUs with 4x4 chroma TUs;
//! - each inter CTB picks intra or inter, and the merge/AMVP and prediction
//!   direction, by rate-distortion cost.
//!
//! Residuals are forward-transformed, quantised and coded with the CABAC
//! residual syntax of H.265 7.3.8.11. The reconstruction loop uses the
//! decoder's own kernels for inverse transform, intra prediction and motion
//! compensation, so the encoder's prediction buffer holds exactly the
//! samples the decoder will reconstruct bit for bit.
//!
//! I_PCM (7.3.8.7) is kept as a lossless fallback for `qp = 0` and as a forced
//! mode; forced-PCM sessions stay intra-only (every picture is an IDR).

use std::collections::VecDeque;

use oxmpeg_codec::descriptor::{CodecCapabilities, CodecProperties};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder, EncoderDescriptor};
use oxmpeg_codec::registry::EncoderFactory;
use oxmpeg_codec_hevc::filter::{boundary_strengths, filter_picture};
use oxmpeg_codec_hevc::picture::{PAD as HEVC_PAD, Picture as HevcPicture};
use oxmpeg_codec_hevc_cabac::tables::{HEVC_CONTEXTS, INIT_VALUES, ctx};
use oxmpeg_codec_hevc_cabac::{InterPredIdc, ScanType};
use oxmpeg_codec_hevc_dsp::sao::{SaoParams, SaoType};
use oxmpeg_codec_hevc_ps::{Pps, ShortTermRps, SliceHeader, SliceType, Sps, parse_pps, parse_sps};
use oxmpeg_codec_hevc_refs::{
    HevcFrame, L0, L1, Mv, MvField, MvFieldTable, NeighbourCtbFlags, PartMode, PredFlag,
    RefGeometry, RefPicList, TemporalCtx, set_neighbour_available,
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
    PictureKind, RateControl, resolve_b_qp_offset, resolve_bitrate, resolve_fps,
    resolve_i_qp_offset, resolve_vbv,
};
use crate::sao::{self, CtbStats, SaoPlan};
use crate::transform::{self, chroma_qp};

/// Chroma samples per CTB side for 4:2:0.
const CHROMA_CTB: usize = CTB_SIZE as usize / 2;
/// `log2` of the luma transform block size (one per CTB).
const LUMA_LOG2: u32 = 4;
/// `log2` of the chroma transform block size.
const CHROMA_LOG2: u32 = 3;
/// Quantiser used when the caller sets no `qp` option.
const DEFAULT_QP: i32 = 26;
/// `log2` of the CTB size, the only CU depth the encoder emits.
const CTB_LOG2: u32 = 4;
/// Maximum number of merge candidates (`five_minus_max_num_merge_cand = 0`).
const MAX_MERGE_CAND: u32 = 5;
/// Maximum number of past references a B picture signals per list. Two past
/// entries plus the future anchor make ref_idx > 0 select a distinct picture.
const MAX_B_NEG: usize = 2;
/// Maximum number of references kept per list for the explicit-prediction RD.
const MAX_EXPLICIT_REFS: usize = 2;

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

/// The chosen intra coding of one CTB: the signalled modes.
struct IntraCoding {
    luma_mode: u8,
    chroma_idx: u8,
}

/// Prediction source of one CU's transform tree.
enum TuPred<'a> {
    /// Intra: every TU predicts itself with the CU's signalled modes.
    Intra { luma_mode: u8, chroma_mode: u8 },
    /// Inter: motion compensation already produced the CU-sized prediction.
    Inter {
        cu_x: usize,
        cu_y: usize,
        luma: &'a [u16],
        cb: &'a [u16],
        cr: &'a [u16],
    },
}

/// One node of the residual quadtree chosen for a CU.
struct TuPlan {
    x: usize,
    y: usize,
    log2: u32,
    split: bool,
    /// OR of the chroma CBFs in this subtree (coded at this node when the
    /// syntax allows).
    cbf_cb: bool,
    cbf_cr: bool,
    children: Vec<TuPlan>,
    luma: Option<CodedBlock>,
    cb: Option<CodedBlock>,
    cr: Option<CodedBlock>,
    /// Squared error of this node's own reconstruction against the source:
    /// a leaf's luma plus chroma, or the carried chroma of a split 8x8 node.
    /// Split nodes add their children's cost on top.
    sse: f64,
}

impl TuPlan {
    /// True when nothing in this subtree has a coded coefficient.
    fn all_zero(&self) -> bool {
        !self.cbf_cb
            && !self.cbf_cr
            && self.luma.as_ref().is_none_or(|b| b.info.is_none())
            && self.cb.as_ref().is_none_or(|b| b.info.is_none())
            && self.cr.as_ref().is_none_or(|b| b.info.is_none())
            && self.children.iter().all(TuPlan::all_zero)
    }
}

/// The chosen explicit AMVP coding of one CTB: direction, motion field,
/// prediction and the per-list MVD/MVP flag the syntax codes.
struct ExplicitChoice {
    ip: InterPredIdc,
    field: MvField,
    pred: PredBlock,
    sse: u64,
    bits: u32,
    mvd: [Mv; 2],
    mvp_flag: [bool; 2],
}

/// One reconstructed reference picture in the encoder's DPB, with the motion
/// field and reference lists that later pictures derive temporal candidates
/// from.
struct RefEntry {
    pic: RefPicture,
    mvf: MvFieldTable,
    frame: HevcFrame,
    /// True for I/P anchor pictures: the only pictures later slices reference.
    anchor: bool,
}

/// One prediction unit of a 16x16 inter CU: offset inside the CU, size and
/// the part index the merge/AMVP derivation takes.
#[derive(Clone, Copy)]
struct PuSpec {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    idx: usize,
}

/// The sub-CU inter partition shapes the B search may choose (all but the
/// 2Nx2N default, which the main path already decides).
#[derive(Clone, Copy, PartialEq, Eq)]
enum PartChoice {
    N2xN,
    Nx2N,
    NxN,
}

impl PartChoice {
    /// The decoder-side part mode the merge/AMVP derivation consumes.
    fn mapper(self) -> PartMode {
        match self {
            PartChoice::N2xN => PartMode::N2xN,
            PartChoice::Nx2N => PartMode::Nx2N,
            PartChoice::NxN => PartMode::NxN,
        }
    }

    /// The PUs of a 16x16 CU in coding (z-scan) order.
    fn pus(self) -> &'static [PuSpec] {
        const N2XN: &[PuSpec] = &[
            PuSpec {
                x: 0,
                y: 0,
                w: 16,
                h: 8,
                idx: 0,
            },
            PuSpec {
                x: 0,
                y: 8,
                w: 16,
                h: 8,
                idx: 1,
            },
        ];
        const NX2N: &[PuSpec] = &[
            PuSpec {
                x: 0,
                y: 0,
                w: 8,
                h: 16,
                idx: 0,
            },
            PuSpec {
                x: 8,
                y: 0,
                w: 8,
                h: 16,
                idx: 1,
            },
        ];
        const NXN: &[PuSpec] = &[
            PuSpec {
                x: 0,
                y: 0,
                w: 8,
                h: 8,
                idx: 0,
            },
            PuSpec {
                x: 8,
                y: 0,
                w: 8,
                h: 8,
                idx: 1,
            },
            PuSpec {
                x: 0,
                y: 8,
                w: 8,
                h: 8,
                idx: 2,
            },
            PuSpec {
                x: 8,
                y: 8,
                w: 8,
                h: 8,
                idx: 3,
            },
        ];
        match self {
            PartChoice::N2xN => N2XN,
            PartChoice::Nx2N => NX2N,
            PartChoice::NxN => NXN,
        }
    }

    /// CABAC bins of `part_mode` (7.3.8.5) at the minimum CB size.
    fn mode_bins(self) -> u32 {
        match self {
            PartChoice::N2xN => 2,
            PartChoice::Nx2N | PartChoice::NxN => 3,
        }
    }
}

/// The chosen coding of one inter PU.
struct PuCoding {
    merge: bool,
    merge_idx: usize,
    ip: InterPredIdc,
    field: MvField,
    pred: PredBlock,
    bits: f64,
    mvd: [Mv; 2],
    mvp_flag: [bool; 2],
}

/// One leaf of the split transform tree: an 8x8 luma TU with its 4x4 chroma
/// TUs, used to estimate the residual cost of a split part mode.
struct SplitTu {
    luma: CodedBlock,
    cb: CodedBlock,
    cr: CodedBlock,
    /// Squared error of this leaf's reconstruction against the source.
    sse: u64,
}

/// The chosen coding of a split-partition CU.
struct SplitChoice {
    part: PartChoice,
    pus: Vec<(PuSpec, PuCoding)>,
    /// Assembled CU prediction (16x16 luma, 8x8 chroma) for the planner.
    luma: Vec<u16>,
    cb: Vec<u16>,
    cr: Vec<u16>,
    cost: f64,
}

/// Setup for one picture's slice data writer.
struct SliceSetup<'a> {
    params: &'a EncoderParams,
    planes: &'a PackedPlanes,
    qp: i32,
    force_pcm: bool,
    pcm_fallback: bool,
    slice_type: SliceType,
    /// Active reference pictures of each list, in list order.
    ref_pics: [Vec<&'a RefPicture>; 2],
    /// Collocated picture and its motion field for temporal MVP.
    temporal_col: Option<(&'a HevcFrame, &'a MvFieldTable)>,
    geo: &'a RefGeometry,
    /// Parsed SPS/PPS of the stream being written (for deblocking).
    sps: &'a Sps,
    pps: &'a Pps,
    sh: SliceHeader,
    rpl: [RefPicList; 2],
    /// SAO parameters to code and apply, `None` for the analysis pass.
    sao: Option<SaoPlan>,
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
    slice_type: SliceType,
    ref_pics: [Vec<&'a RefPicture>; 2],
    temporal_col: Option<(&'a HevcFrame, &'a MvFieldTable)>,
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
    /// Maximum transform-tree depth for this picture (`max_transform_
    /// hierarchy_depth_intra`/`_inter`).
    max_tu_depth: u32,
    /// Boundary-strength calls the decoder will make while parsing this
    /// picture, in coding order: `(x, y, log2_trafo_size)`.
    tu_events: Vec<(usize, usize, u32)>,
    /// SAO parameters to code and apply, `None` for the analysis pass.
    sao: Option<SaoPlan>,
}

impl<'a> SliceCoder<'a> {
    fn new(setup: SliceSetup<'a>, ctb_count: u32) -> Self {
        let qp = setup.qp;
        // initType = 2 - slice_type (9.3.2.2: I -> 0, P -> 1, B -> 2);
        // cabac_init_flag is 0.
        let init_type = 2 - setup.slice_type as usize;
        let mut ctx = [0u8; HEVC_CONTEXTS];
        for (i, &init) in INIT_VALUES[init_type].iter().enumerate() {
            ctx[i] = init_context(init, qp);
        }
        let min_pu_width = setup.params.width as usize >> 3;
        let min_pu_height = setup.params.height as usize >> 3;
        let min_cb_width = setup.params.width as usize >> CTB_LOG2;
        let min_cb_height = setup.params.height as usize >> CTB_LOG2;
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
            slice_type: setup.slice_type,
            ref_pics: setup.ref_pics,
            temporal_col: setup.temporal_col,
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
            max_tu_depth: setup.params.tu_depth,
            tu_events: Vec::new(),
            sao: setup.sao,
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
    ///
    /// `sao_stats` carries the analysis pass's per-CTB distortion statistics
    /// when SAO is on: each CTB's parameters are then decided by exact
    /// rate-distortion while its syntax is written.
    fn encode_picture(&mut self, sao_stats: Option<&[CtbStats]>) -> Vec<u8> {
        let ctb_count = self.params.ctb_width * self.params.ctb_height;
        let mut ctb = 0u32;
        for ctb_y in 0..self.params.ctb_height {
            for ctb_x in 0..self.params.ctb_width {
                let x0 = ctb_x as usize * CTB_SIZE as usize;
                let y0 = ctb_y as usize * CTB_SIZE as usize;
                self.write_sao_params(ctb as usize, ctb_x > 0, ctb_y > 0, sao_stats);
                match self.slice_type {
                    SliceType::I => self.encode_ctb_i(x0, y0),
                    SliceType::P | SliceType::B => self.encode_ctb_inter(x0, y0),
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

        // The decoder derives boundary strengths while parsing this picture:
        // once per CU for CUs without a transform tree (skip / no residual /
        // PCM), once per leaf TU otherwise. `tu_events` recorded exactly the
        // calls the write pass's syntax implies.
        if !self.sh.disable_deblocking_filter_flag {
            for &(x, y, log2) in &self.tu_events {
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

    /// Gather per-CTB SAO distortion statistics from the deblocked
    /// reconstruction against the source. PCM CTBs keep empty statistics:
    /// the decoder restores their samples around SAO anyway.
    fn sao_stats(&self) -> Vec<CtbStats> {
        let ctb_width = self.params.ctb_width as usize;
        let ctb_height = self.params.ctb_height as usize;
        let luma_stride = self.params.width as usize;
        let chroma_stride = luma_stride / 2;
        let ctb = CTB_SIZE as usize;
        let mut stats = vec![CtbStats::default(); ctb_width * ctb_height];
        for ctb_y in 0..ctb_height {
            for ctb_x in 0..ctb_width {
                let rs = ctb_y * ctb_width + ctb_x;
                let x0 = ctb_x * ctb;
                let y0 = ctb_y * ctb;
                if self.is_pcm[(y0 >> 3) * self.min_pu_width + (x0 >> 3)] != 0 {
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
                stats[rs] = sao::ctb_stats(
                    &region(0, x0, y0, ctb),
                    &region(1, x0 / 2, y0 / 2, CHROMA_CTB),
                    &region(2, x0 / 2, y0 / 2, CHROMA_CTB),
                );
            }
        }
        stats
    }

    /// `sao_param()` (H.265 7.3.8.3) for one CTB.
    ///
    /// With per-CTB statistics from the analysis pass the parameters are
    /// decided here by exact rate-distortion: every candidate's syntax,
    /// merge flags included, is trial-coded on a clone of the CABAC state.
    /// The plan always holds a CTB's *effective* parameters (a merged CTB's
    /// are its neighbour's), because later CTBs merge against what the
    /// decoder will use.
    fn write_sao_params(
        &mut self,
        rs: usize,
        left: bool,
        up: bool,
        sao_stats: Option<&[CtbStats]>,
    ) {
        let ctb_width = self.params.ctb_width as usize;
        if self.sao.is_none() {
            return;
        }
        let left_params = (left && !rs.is_multiple_of(ctb_width))
            .then(|| self.sao.as_ref().expect("checked above")[rs - 1].clone());
        let up_params = (up && rs / ctb_width > 0)
            .then(|| self.sao.as_ref().expect("checked above")[rs - ctb_width].clone());
        if let Some(stats) = sao_stats {
            let x0 = (rs % ctb_width) * CTB_SIZE as usize;
            let y0 = (rs / ctb_width) * CTB_SIZE as usize;
            let pcm = self.is_pcm[(y0 >> 3) * self.min_pu_width + (x0 >> 3)] != 0;
            if !pcm
                && let Some(chosen) =
                    self.decide_ctb_sao(&stats[rs], left_params.as_ref(), up_params.as_ref())
            {
                self.sao.as_mut().expect("checked above")[rs] = chosen;
            }
        }
        let cur = self.sao.as_ref().expect("checked above")[rs].clone();
        if left_params.as_ref().is_some_and(|l| cur == *l) {
            self.sao.as_mut().expect("checked above")[rs] =
                left_params.clone().expect("merge implies left");
        } else if up_params.as_ref().is_some_and(|u| cur == *u) {
            self.sao.as_mut().expect("checked above")[rs] =
                up_params.clone().expect("merge implies up");
        }
        let flags = self.sh.slice_sample_adaptive_offset_flag;
        Self::write_sao_syntax(
            &mut self.cabac,
            &mut self.ctx,
            &mut self.bw,
            &cur,
            left_params.as_ref(),
            up_params.as_ref(),
            flags,
        );
    }

    /// Exact rate-distortion choice of one CTB's SAO parameters. `left` and
    /// `up` are the neighbours' effective parameters, already decided, so
    /// merging is scored against its true syntax cost.
    fn decide_ctb_sao(
        &self,
        stats: &CtbStats,
        left: Option<&SaoParams>,
        up: Option<&SaoParams>,
    ) -> Option<SaoParams> {
        let lambda2 = self.lambda2();
        let flags = self.sh.slice_sample_adaptive_offset_flag;
        let mut candidates: Vec<(f64, SaoParams)> = Vec::new();
        for luma in sao::luma_candidates(stats, lambda2) {
            for (cb, cr) in sao::chroma_candidates(stats, lambda2) {
                let mut params = SaoParams::default();
                luma.write_into(&mut params, 0);
                cb.write_into(&mut params, 1);
                cr.write_into(&mut params, 2);
                for c in 0..3 {
                    params
                        .compute_offset_vals(c, 0)
                        .expect("valid SAO component index");
                }
                candidates.push((luma.dist + cb.dist + cr.dist, params));
            }
        }
        for p in left.into_iter().chain(up) {
            candidates.push((stats.distortion(p), p.clone()));
        }
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut best: Option<(f64, SaoParams)> = None;
        for (dist, params) in candidates {
            // Sorted by distortion and rate is nonnegative: nothing later can
            // beat the best cost.
            if best.as_ref().is_some_and(|(cost, _)| dist >= *cost) {
                break;
            }
            let rate = self.sao_rate(&params, left, up, flags);
            let cost = dist + lambda2 * rate;
            if best.as_ref().is_none_or(|(c, _)| cost < *c) {
                best = Some((cost, params));
            }
        }
        best.map(|(_, p)| p)
    }

    /// Exact cost in bits of coding one CTB's SAO syntax, measured on a
    /// clone of the current CABAC state (contexts and arithmetic coder).
    fn sao_rate(
        &self,
        params: &SaoParams,
        left: Option<&SaoParams>,
        up: Option<&SaoParams>,
        flags: [bool; 3],
    ) -> f64 {
        let mut cabac = self.cabac.clone();
        let mut ctx = self.ctx;
        let mut bw = BitWriter::default();
        let before = cabac.pending_cost();
        Self::write_sao_syntax(&mut cabac, &mut ctx, &mut bw, params, left, up, flags);
        bw.bits_written() as f64 + cabac.pending_cost() - before
    }

    /// `sao_param()` syntax for one CTB: merge flags derived from equality
    /// with the neighbour's effective parameters, then the per-component
    /// type, offsets and band position or edge class.
    fn write_sao_syntax(
        cabac: &mut CabacEncoder,
        ctx: &mut [u8; HEVC_CONTEXTS],
        bw: &mut BitWriter,
        cur: &SaoParams,
        left: Option<&SaoParams>,
        up: Option<&SaoParams>,
        flags: [bool; 3],
    ) {
        let merge_left = left.is_some_and(|l| cur == l);
        let merge_up = !merge_left && up.is_some_and(|u| cur == u);
        if flags[0] || flags[1] {
            if left.is_some() {
                cabac.encode_bin(bw, &mut ctx[ctx::SAO_MERGE_FLAG_OFFSET], merge_left);
            }
            if up.is_some() && !merge_left {
                cabac.encode_bin(bw, &mut ctx[ctx::SAO_MERGE_FLAG_OFFSET], merge_up);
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
                cabac.encode_bin(bw, &mut ctx[ctx::SAO_TYPE_IDX_OFFSET], coded);
                if coded {
                    cabac.encode_bypass(bw, sao_type == SaoType::Edge);
                }
            }
            if sao_type == SaoType::NotApplied {
                continue;
            }
            for i in 0..4 {
                Self::write_sao_offset_abs(cabac, bw, cur.offset_abs[c_idx][i]);
            }
            if sao_type == SaoType::Band {
                for i in 0..4 {
                    if cur.offset_abs[c_idx][i] != 0 {
                        cabac.encode_bypass(bw, cur.offset_sign[c_idx][i] != 0);
                    }
                }
                cabac.encode_bypass_bits(bw, u32::from(cur.band_position[c_idx]), 5);
            } else if c_idx != 2 {
                cabac.encode_bypass_bits(bw, u32::from(cur.eo_class[c_idx]), 2);
            }
        }
    }

    /// Truncated-unary `sao_offset_abs` (cMax 7 at 8 bits).
    fn write_sao_offset_abs(cabac: &mut CabacEncoder, bw: &mut BitWriter, value: i32) {
        for _ in 0..value {
            cabac.encode_bypass(bw, true);
        }
        if value < sao::MAX_OFFSET {
            cabac.encode_bypass(bw, false);
        }
    }

    /// One IDR intra coding tree block: a single unsplit coding unit.
    fn encode_ctb_i(&mut self, x0: usize, y0: usize) {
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

        self.encode_intra_body(
            x0,
            y0,
            IntraCoding {
                luma_mode,
                chroma_idx,
            },
        );
    }

    /// The intra CU payload after `part_mode`/`pcm_flag`.
    fn encode_intra_body(&mut self, x0: usize, y0: usize, coding: IntraCoding) {
        let IntraCoding {
            luma_mode,
            chroma_idx,
            ..
        } = coding;
        self.encode_luma_mode(x0, y0, luma_mode);
        self.encode_chroma_mode(chroma_idx);
        let pred = TuPred::Intra {
            luma_mode,
            chroma_mode: intra::chroma_mode_from_idx(luma_mode, chroma_idx),
        };
        let plan = self.plan_tu(x0, y0, CTB_LOG2, 0, &pred, (false, false));
        self.write_tu(
            &plan,
            0,
            (false, false),
            false,
            Some((
                luma_mode,
                intra::chroma_mode_from_idx(luma_mode, chroma_idx),
            )),
        );
        intra::update_ipm(&mut self.ipm, self.min_pu_width, x0, y0, luma_mode);
    }

    /// Squared error of one PU prediction against the source.
    fn block_sse(&self, pred: &PredBlock, x0: usize, y0: usize, w: usize, h: usize) -> u64 {
        let stride = self.params.width as usize;
        let cstride = stride / 2;
        rect_sse(
            &self.planes.luma[y0 * stride + x0..],
            stride,
            &pred.luma,
            w,
            h,
        ) + rect_sse(
            &self.planes.cb[(y0 / 2) * cstride + x0 / 2..],
            cstride,
            &pred.cb,
            w / 2,
            h / 2,
        ) + rect_sse(
            &self.planes.cr[(y0 / 2) * cstride + x0 / 2..],
            cstride,
            &pred.cr,
            w / 2,
            h / 2,
        )
    }

    /// Choose merge or AMVP, and the prediction direction/references/vectors,
    /// for one PU of a split CU. `mvf` carries the PU fields already coded in
    /// this CU, exactly like the decoder's `tab_mvf` at this point.
    fn choose_pu(
        &self,
        cu_x: usize,
        cu_y: usize,
        spec: PuSpec,
        part: PartChoice,
        mvf: &MvFieldTable,
        flags: NeighbourCtbFlags,
    ) -> PuCoding {
        let x0 = cu_x + spec.x;
        let y0 = cu_y + spec.y;
        let (w, h) = (spec.w, spec.h);
        let na = set_neighbour_available(x0 as i32, y0 as i32, w as i32, h as i32, CTB_LOG2, flags);
        let block = Block::new(x0, y0, w, h);
        let b_slice = self.slice_type == SliceType::B;
        let nb_lists = if b_slice { 2 } else { 1 };
        let stride = self.params.width as usize;

        // Merge candidates: derive each index exactly like the decoder (the
        // PU's own part mode, index and size), then score its prediction.
        let mut merge_mvs: [Vec<Mv>; 2] = [Vec::new(), Vec::new()];
        let mut best_merge: Option<(usize, MvField, PredBlock, u64)> = None;
        {
            let temporal = self.temporal_ctx();
            let mvc = MvCtx {
                geo: self.geo,
                na,
                mvf,
                rpl: &self.rpl,
                sh: &self.sh,
                temporal: temporal.as_ref(),
            };
            for idx in 0..self.sh.max_num_merge_cand as usize {
                let field = inter::merge_candidate(
                    &mvc,
                    part.mapper(),
                    spec.idx,
                    x0 as i32,
                    y0 as i32,
                    w as i32,
                    h as i32,
                    CTB_LOG2,
                    cu_x as i32,
                    cu_y as i32,
                    idx,
                );
                if field.pred_flag.is_intra() {
                    continue;
                }
                let Some(pred) = inter::mc_predict_field(self.field_refs(field), field, block)
                else {
                    continue;
                };
                if field.pred_flag.has_l0() {
                    merge_mvs[0].push(field.mv[0]);
                }
                if field.pred_flag.has_l1() {
                    merge_mvs[1].push(field.mv[1]);
                }
                let sse = self.block_sse(&pred, x0, y0, w, h);
                if best_merge.as_ref().is_none_or(|c| sse < c.3) {
                    best_merge = Some((idx, field, pred, sse));
                }
            }
        }
        let (merge_idx, merge_field, merge_pred, merge_sse) =
            best_merge.expect("zero merge candidate always exists");

        // Per-list motion search over the active references, keeping the best
        // two of each list so bi pairs can combine real alternatives.
        let src_luma = &self.planes.luma[y0 * stride + x0..];
        let mut ref_cands: [Vec<(u32, Mv, u64)>; 2] = [Vec::new(), Vec::new()];
        for list in 0..nb_lists {
            for (ri, reference) in self.ref_pics[list].iter().enumerate() {
                if ri as u32 >= self.sh.nb_refs[list] {
                    break;
                }
                let mv =
                    inter::motion_estimate(src_luma, stride, reference, &merge_mvs[list], block);
                let pred = inter::mc_predict_luma(reference, mv, block);
                let ssd = rect_sse(src_luma, stride, &pred, w, h);
                ref_cands[list].push((ri as u32, mv, ssd));
            }
            ref_cands[list].sort_unstable_by_key(|&(_, _, ssd)| ssd);
            ref_cands[list].truncate(MAX_EXPLICIT_REFS);
        }

        let ref_bits = |idx: u32, n: u32| -> u32 {
            if n <= 1 {
                0
            } else if idx + 1 >= n {
                idx
            } else {
                idx + 1
            }
        };

        let mut best_explicit: Option<ExplicitChoice> = None;
        let mut best_cost = f64::INFINITY;
        {
            let temporal = self.temporal_ctx();
            let mvc = MvCtx {
                geo: self.geo,
                na,
                mvf,
                rpl: &self.rpl,
                sh: &self.sh,
                temporal: temporal.as_ref(),
            };
            let dist = |a: Mv, b: Mv| -> i32 {
                i32::from(a.x.wrapping_sub(b.x)).abs() + i32::from(a.y.wrapping_sub(b.y)).abs()
            };
            let mvp_mvd = |list: usize, ref_idx: u32, mv: Mv| -> (Mv, bool) {
                let mvp = inter::amvp_candidates(
                    &mvc,
                    x0 as i32,
                    y0 as i32,
                    w as i32,
                    h as i32,
                    list,
                    ref_idx as i8,
                );
                let (flag, sel) = if dist(mv, mvp[0]) <= dist(mv, mvp[1]) {
                    (false, mvp[0])
                } else {
                    (true, mvp[1])
                };
                (
                    Mv {
                        x: mv.x.wrapping_sub(sel.x),
                        y: mv.y.wrapping_sub(sel.y),
                    },
                    flag,
                )
            };
            let mut eval = |ip: InterPredIdc, r0: (u32, Mv, u64), r1: (u32, Mv, u64)| {
                let mut field = MvField {
                    pred_flag: match ip {
                        InterPredIdc::PredL0 => PredFlag::L0,
                        InterPredIdc::PredL1 => PredFlag::L1,
                        InterPredIdc::PredBi => PredFlag::BI,
                    },
                    ..Default::default()
                };
                let mut mvd = [Mv::ZERO; 2];
                let mut mvp_flag = [false; 2];
                let mut bits = match ip {
                    InterPredIdc::PredL0 | InterPredIdc::PredL1 => 4,
                    InterPredIdc::PredBi => 8,
                };
                for (list, cand) in [(L0, r0), (L1, r1)] {
                    let used = match list {
                        L0 => field.pred_flag.has_l0(),
                        _ => field.pred_flag.has_l1(),
                    };
                    if !used {
                        continue;
                    }
                    field.ref_idx[list] = cand.0 as i8;
                    field.mv[list] = cand.1;
                }
                if ip == InterPredIdc::PredBi {
                    let (mv0, mv1) = inter::refine_bipred(
                        (
                            self.ref_pics[0][r0.0 as usize],
                            self.ref_pics[1][r1.0 as usize],
                        ),
                        (field.mv[0], field.mv[1]),
                        src_luma,
                        stride,
                        block,
                    );
                    field.mv = [mv0, mv1];
                }
                for list in 0..nb_lists {
                    let used = match list {
                        L0 => field.pred_flag.has_l0(),
                        _ => field.pred_flag.has_l1(),
                    };
                    if !used {
                        continue;
                    }
                    let (m, flag) = mvp_mvd(list, field.ref_idx[list] as u32, field.mv[list]);
                    mvd[list] = m;
                    mvp_flag[list] = flag;
                    bits +=
                        ref_bits(field.ref_idx[list] as u32, self.sh.nb_refs[list]) + mvd_bits(m);
                }
                let Some(pred) = inter::mc_predict_field(self.field_refs(field), field, block)
                else {
                    return;
                };
                let sse = self.block_sse(&pred, x0, y0, w, h);
                let cost = sse as f64 + self.lambda2() * f64::from(bits);
                if cost < best_cost {
                    best_cost = cost;
                    best_explicit = Some(ExplicitChoice {
                        ip,
                        field,
                        pred,
                        sse,
                        bits,
                        mvd,
                        mvp_flag,
                    });
                }
            };
            for &c0 in &ref_cands[0] {
                eval(InterPredIdc::PredL0, c0, c0);
            }
            if b_slice {
                for &c1 in &ref_cands[1] {
                    eval(InterPredIdc::PredL1, c1, c1);
                }
                for &c0 in &ref_cands[0] {
                    for &c1 in &ref_cands[1] {
                        eval(InterPredIdc::PredBi, c0, c1);
                    }
                }
            }
        }
        let explicit = best_explicit.expect("L0 prediction always available");
        let merge_penalty = 2.0 + merge_idx as f64;
        let use_merge = merge_sse as f64 + self.lambda2() * merge_penalty
            <= explicit.sse as f64 + self.lambda2() * f64::from(explicit.bits);
        if use_merge {
            PuCoding {
                merge: true,
                merge_idx,
                ip: InterPredIdc::PredL0,
                field: merge_field,
                pred: merge_pred,
                bits: merge_penalty,
                mvd: [Mv::ZERO; 2],
                mvp_flag: [false; 2],
            }
        } else {
            PuCoding {
                merge: false,
                merge_idx: 0,
                ip: explicit.ip,
                field: explicit.field,
                pred: explicit.pred,
                bits: f64::from(explicit.bits),
                mvd: explicit.mvd,
                mvp_flag: explicit.mvp_flag,
            }
        }
    }

    /// Transform-code the four 8x8 luma / 4x4 chroma TUs of a split CU. The
    /// transform tree is split by inference (7.3.8.8: an inter CU whose
    /// part_mode is not 2Nx2N with max_transform_hierarchy_depth_inter 0).
    fn code_split_tus(
        &self,
        x0: usize,
        y0: usize,
        pred_luma: &[u16],
        pred_cb: &[u16],
        pred_cr: &[u16],
    ) -> [SplitTu; 4] {
        let stride = self.params.width as usize;
        let cstride = stride / 2;
        let qp_c = chroma_qp(self.qp);
        let ctb = CTB_SIZE as usize;
        std::array::from_fn(|k| {
            let dx = (k & 1) * 8;
            let dy = (k >> 1) * 8;
            let luma_pred = pack_rect(&pred_luma[dy * ctb + dx..], ctb, 8, 8);
            let luma = code_block(
                &self.planes.luma[(y0 + dy) * stride + x0 + dx..],
                stride,
                &luma_pred,
                3,
                self.qp,
                ScanType::Diag,
                false,
            );
            let cx = dx / 2;
            let cy = dy / 2;
            let cb_pred = pack_rect(&pred_cb[cy * CHROMA_CTB + cx..], CHROMA_CTB, 4, 4);
            let cb = code_block(
                &self.planes.cb[(y0 / 2 + cy) * cstride + x0 / 2 + cx..],
                cstride,
                &cb_pred,
                2,
                qp_c,
                ScanType::Diag,
                false,
            );
            let cr_pred = pack_rect(&pred_cr[cy * CHROMA_CTB + cx..], CHROMA_CTB, 4, 4);
            let cr = code_block(
                &self.planes.cr[(y0 / 2 + cy) * cstride + x0 / 2 + cx..],
                cstride,
                &cr_pred,
                2,
                qp_c,
                ScanType::Diag,
                false,
            );
            let mut sse = intra::sse(
                &self.planes.luma[(y0 + dy) * stride + x0 + dx..],
                stride,
                &luma.recon,
                8,
            );
            sse += intra::sse(
                &self.planes.cb[(y0 / 2 + cy) * cstride + x0 / 2 + cx..],
                cstride,
                &cb.recon,
                4,
            );
            sse += intra::sse(
                &self.planes.cr[(y0 / 2 + cy) * cstride + x0 / 2 + cx..],
                cstride,
                &cr.recon,
                4,
            );
            SplitTu { luma, cb, cr, sse }
        })
    }

    /// RD search over the B-slice sub-CU partitions of one 16x16 CU.
    /// Each PU is decided in z-scan order against the PU fields already
    /// stored in the trial motion field, mirroring the decoder's parse
    /// order. The residual of the winner is coded under the split
    /// transform tree the chosen part mode implies.
    fn search_split_modes(&self, x0: usize, y0: usize) -> Option<SplitChoice> {
        if self.slice_type != SliceType::B || !self.params.subcu_parts {
            return None;
        }
        let flags = self.ctb_flags(
            (x0 / CTB_SIZE as usize) as i32,
            (y0 / CTB_SIZE as usize) as i32,
        );
        let lambda2 = self.lambda2();
        let ctb = CTB_SIZE as usize;
        let mut best: Option<SplitChoice> = None;
        for part in [PartChoice::N2xN, PartChoice::Nx2N, PartChoice::NxN] {
            let mut mvf = self.mvf.clone();
            let mut luma = vec![0u16; ctb * ctb];
            let mut cb = vec![0u16; CHROMA_CTB * CHROMA_CTB];
            let mut cr = vec![0u16; CHROMA_CTB * CHROMA_CTB];
            let mut pus = Vec::new();
            let mut bits = f64::from(part.mode_bins());
            for &spec in part.pus() {
                let coding = self.choose_pu(x0, y0, spec, part, &mvf, flags);
                store_field(
                    &mut mvf,
                    x0 + spec.x,
                    y0 + spec.y,
                    spec.w,
                    spec.h,
                    coding.field,
                );
                copy_rect(
                    &coding.pred.luma,
                    spec.w,
                    &mut luma,
                    ctb,
                    spec.x,
                    spec.y,
                    spec.w,
                    spec.h,
                );
                copy_rect(
                    &coding.pred.cb,
                    spec.w / 2,
                    &mut cb,
                    CHROMA_CTB,
                    spec.x / 2,
                    spec.y / 2,
                    spec.w / 2,
                    spec.h / 2,
                );
                copy_rect(
                    &coding.pred.cr,
                    spec.w / 2,
                    &mut cr,
                    CHROMA_CTB,
                    spec.x / 2,
                    spec.y / 2,
                    spec.w / 2,
                    spec.h / 2,
                );
                bits += coding.bits;
                pus.push((spec, coding));
            }
            let tus = self.code_split_tus(x0, y0, &luma, &cb, &cr);
            // The distortion of a split candidate is its reconstruction error,
            // like the 2Nx2N and intra costs: the prediction SSE alone cannot
            // tell how much of it the quantised residual will remove.
            let sse: u64 = tus.iter().map(|t| t.sse).sum();
            let nz: u64 = tus
                .iter()
                .map(|t| nonzero(&t.luma) + nonzero(&t.cb) + nonzero(&t.cr))
                .sum();
            let any_cb = tus.iter().any(|t| t.cb.info.is_some());
            let any_cr = tus.iter().any(|t| t.cr.info.is_some());
            // skip, pred_mode, rqt_root_cbf, parent chroma CBFs, leaf luma
            // CBFs, and the child chroma CBFs when their parent is coded.
            let tree_bins =
                3.0 + 2.0 + 4.0 + if any_cb { 4.0 } else { 0.0 } + if any_cr { 4.0 } else { 0.0 };
            let cost = sse as f64 + lambda2 * (bits + tree_bins + 2.0 * nz as f64);
            if best.as_ref().is_none_or(|b| cost < b.cost) {
                best = Some(SplitChoice {
                    part,
                    pus,
                    luma,
                    cb,
                    cr,
                    cost,
                });
            }
        }
        best
    }

    /// Write a split-partition CU: skip/pred_mode/part_mode, every PU's
    /// merge or AMVP syntax, rqt_root_cbf and the split transform tree.
    fn write_split_mode(&mut self, x0: usize, y0: usize, skip_inc: usize, choice: SplitChoice) {
        // The forced root split (7.3.8.8 inter_split inference) goes through
        // the same residual quadtree planner as the 2Nx2N path: it leaves the
        // exact reconstruction in the picture, and `write_tu` records the
        // boundary-strength events the decoder derives from the syntax.
        let pred_tu = TuPred::Inter {
            cu_x: x0,
            cu_y: y0,
            luma: &choice.luma,
            cb: &choice.cb,
            cr: &choice.cr,
        };
        let plan = self.plan_tu_forced(x0, y0, CTB_LOG2, &pred_tu);
        let all_zero = plan.all_zero();
        self.encode_bin(ctx::SKIP_FLAG_OFFSET + skip_inc, false);
        self.encode_bin(ctx::PRED_MODE_FLAG_OFFSET, false);
        self.encode_bin(ctx::PART_MODE_OFFSET, false);
        self.encode_bin(ctx::PART_MODE_OFFSET + 1, choice.part == PartChoice::N2xN);
        if choice.part != PartChoice::N2xN {
            self.encode_bin(ctx::PART_MODE_OFFSET + 2, choice.part == PartChoice::Nx2N);
        }
        for (spec, coding) in &choice.pus {
            self.encode_bin(ctx::MERGE_FLAG_OFFSET, coding.merge);
            if coding.merge {
                self.encode_merge_idx(coding.merge_idx);
            } else {
                self.encode_inter_pred_idc(coding.ip);
                for list in 0..2 {
                    let used = match list {
                        L0 => coding.field.pred_flag.has_l0(),
                        _ => coding.field.pred_flag.has_l1(),
                    };
                    if !used {
                        continue;
                    }
                    if self.sh.nb_refs[list] > 1 {
                        self.encode_ref_idx(
                            coding.field.ref_idx[list] as u32,
                            self.sh.nb_refs[list],
                        );
                    }
                    self.encode_mvd(coding.mvd[list]);
                    self.encode_bin(ctx::MVP_LX_FLAG_OFFSET, coding.mvp_flag[list]);
                }
            }
            store_field(
                &mut self.mvf,
                x0 + spec.x,
                y0 + spec.y,
                spec.w,
                spec.h,
                coding.field,
            );
        }
        self.encode_bin(ctx::NO_RESIDUAL_DATA_FLAG_OFFSET, !all_zero);
        if all_zero {
            // A CU without a transform tree still gets one boundary-strength
            // derivation in the decoder (rqt_root_cbf = 0 path).
            self.tu_events.push((x0, y0, CTB_LOG2));
        } else {
            self.write_tu(&plan, 0, (false, false), true, None);
        }
        self.set_skip(x0, y0, false);
        self.reset_ipm(x0, y0);
    }

    /// One inter coding tree block (P or B slice): intra or inter, chosen by
    /// RD cost, and for inter the merge/AMVP and prediction-direction choice
    /// as well.
    fn encode_ctb_inter(&mut self, x0: usize, y0: usize) {
        let x_ctb = (x0 / CTB_SIZE as usize) as i32;
        let y_ctb = (y0 / CTB_SIZE as usize) as i32;
        let flags = self.ctb_flags(x_ctb, y_ctb);
        let na = set_neighbour_available(
            x0 as i32,
            y0 as i32,
            CTB_SIZE as i32,
            CTB_SIZE as i32,
            CTB_LOG2,
            flags,
        );
        let x_cb = x0 >> CTB_LOG2;
        let y_cb = y0 >> CTB_LOG2;
        let left_avail = flags.ctb_left_flag || (x0 & (CTB_SIZE as usize - 1)) != 0;
        let up_avail = flags.ctb_up_flag || (y0 & (CTB_SIZE as usize - 1)) != 0;
        let left_skip = left_avail && self.skip_at(x_cb, y_cb, -1, 0);
        let above_skip = up_avail && self.skip_at(x_cb, y_cb, 0, -1);
        let skip_inc = left_skip as usize + above_skip as usize;

        let stride = self.params.width as usize;
        let cstride = stride / 2;
        let size = CTB_SIZE as usize;
        let block = Block::new(x0, y0, size, size);
        let b_slice = self.slice_type == SliceType::B;
        let nb_lists = if b_slice { 2 } else { 1 };

        // Intra candidate.
        let (luma_mode, luma_i) = self.choose_luma(x0, y0);
        let (chroma_idx, cb_i, cr_i) = self.choose_chroma(x0, y0, luma_mode);
        let intra_sse = intra::sse(
            &self.planes.luma[y0 * stride + x0..],
            stride,
            &luma_i.recon,
            size,
        ) + intra::sse(
            &self.planes.cb[(y0 / 2) * cstride + x0 / 2..],
            cstride,
            &cb_i.recon,
            CHROMA_CTB,
        ) + intra::sse(
            &self.planes.cr[(y0 / 2) * cstride + x0 / 2..],
            cstride,
            &cr_i.recon,
            CHROMA_CTB,
        );
        let intra_nz = nonzero(&luma_i) + nonzero(&cb_i) + nonzero(&cr_i);
        let lambda2 = self.lambda2();
        let intra_cost = intra_sse as f64 + lambda2 * (24.0 + 2.0 * intra_nz as f64);

        // Merge candidates: derive each index exactly like the decoder, then
        // score its motion-compensated prediction (L0, L1 or bi).
        let mut merge_mvs: [Vec<Mv>; 2] = [Vec::new(), Vec::new()];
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
            for idx in 0..self.sh.max_num_merge_cand as usize {
                let field = inter::merge_candidate(
                    &mvc,
                    PartMode::N2Nx2N,
                    0,
                    x0 as i32,
                    y0 as i32,
                    size as i32,
                    size as i32,
                    CTB_LOG2,
                    x0 as i32,
                    y0 as i32,
                    idx,
                );
                if field.pred_flag.is_intra() {
                    continue;
                }
                let Some(pred) = inter::mc_predict_field(self.field_refs(field), field, block)
                else {
                    continue;
                };
                if field.pred_flag.has_l0() {
                    merge_mvs[0].push(field.mv[0]);
                }
                if field.pred_flag.has_l1() {
                    merge_mvs[1].push(field.mv[1]);
                }
                let sse = self.pred_sse(&pred, x0, y0);
                if best_merge.as_ref().is_none_or(|c| sse < c.3) {
                    best_merge = Some((idx, field, pred, sse));
                }
            }
        }
        let (merge_idx, merge_field, merge_pred, merge_sse) =
            best_merge.expect("zero merge candidate always exists");

        // Per-list motion search over every active reference. The best two
        // references of each list are kept (by luma SSD) so the direction RD
        // can compare bi pairs, not only the per-list winner.
        let src_luma = &self.planes.luma[y0 * stride + x0..];
        let mut ref_cands: [Vec<(u32, Mv, u64)>; 2] = [Vec::new(), Vec::new()];
        for list in 0..nb_lists {
            for (ri, reference) in self.ref_pics[list].iter().enumerate() {
                if ri as u32 >= self.sh.nb_refs[list] {
                    break;
                }
                let mv =
                    inter::motion_estimate(src_luma, stride, reference, &merge_mvs[list], block);
                let pred = inter::mc_predict_luma(reference, mv, block);
                let ssd = intra::sse(src_luma, stride, &pred, size);
                ref_cands[list].push((ri as u32, mv, ssd));
            }
            ref_cands[list].sort_unstable_by_key(|&(_, _, ssd)| ssd);
            ref_cands[list].truncate(MAX_EXPLICIT_REFS);
        }

        // Rate cost of ref_idx_lx: truncated unary, idx bins plus one when a
        // smaller index is still possible.
        let ref_bits = |idx: u32, n: u32| -> u32 {
            if n <= 1 {
                0
            } else if idx + 1 >= n {
                idx
            } else {
                idx + 1
            }
        };

        // Best explicit prediction by RD. B may pick L0, L1 or bi; P only L0.
        // Every kept reference combination is tried, so ref_idx > 0 is a real
        // choice and not the same prediction under another index.
        let mut best_explicit: Option<ExplicitChoice> = None;
        let mut best_cost = f64::INFINITY;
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
            let dist = |a: Mv, b: Mv| -> i32 {
                i32::from(a.x.wrapping_sub(b.x)).abs() + i32::from(a.y.wrapping_sub(b.y)).abs()
            };
            // MVP flag choice and MVD of one (list, ref_idx, vector).
            let mvp_mvd = |list: usize, ref_idx: u32, mv: Mv| -> (Mv, bool) {
                let mvp = inter::amvp_candidates(
                    &mvc,
                    x0 as i32,
                    y0 as i32,
                    size as i32,
                    size as i32,
                    list,
                    ref_idx as i8,
                );
                let (flag, sel) = if dist(mv, mvp[0]) <= dist(mv, mvp[1]) {
                    (false, mvp[0])
                } else {
                    (true, mvp[1])
                };
                (
                    Mv {
                        x: mv.x.wrapping_sub(sel.x),
                        y: mv.y.wrapping_sub(sel.y),
                    },
                    flag,
                )
            };
            let mut eval = |ip: InterPredIdc, r0: (u32, Mv, u64), r1: (u32, Mv, u64)| {
                let mut field = MvField {
                    pred_flag: match ip {
                        InterPredIdc::PredL0 => PredFlag::L0,
                        InterPredIdc::PredL1 => PredFlag::L1,
                        InterPredIdc::PredBi => PredFlag::BI,
                    },
                    ..Default::default()
                };
                let mut mvd = [Mv::ZERO; 2];
                let mut mvp_flag = [false; 2];
                let mut bits = match ip {
                    InterPredIdc::PredL0 | InterPredIdc::PredL1 => 4,
                    InterPredIdc::PredBi => 8,
                };
                for (list, cand) in [(L0, r0), (L1, r1)] {
                    let used = match list {
                        L0 => field.pred_flag.has_l0(),
                        _ => field.pred_flag.has_l1(),
                    };
                    if !used {
                        continue;
                    }
                    field.ref_idx[list] = cand.0 as i8;
                    field.mv[list] = cand.1;
                }
                if ip == InterPredIdc::PredBi {
                    // The two lists were searched independently; the coded
                    // signal is their average, so refine the pair jointly and
                    // re-derive the MVP of each refined vector.
                    let (mv0, mv1) = inter::refine_bipred(
                        (
                            self.ref_pics[0][r0.0 as usize],
                            self.ref_pics[1][r1.0 as usize],
                        ),
                        (field.mv[0], field.mv[1]),
                        src_luma,
                        stride,
                        block,
                    );
                    field.mv = [mv0, mv1];
                }
                for list in 0..nb_lists {
                    let used = match list {
                        L0 => field.pred_flag.has_l0(),
                        _ => field.pred_flag.has_l1(),
                    };
                    if !used {
                        continue;
                    }
                    let (m, flag) = mvp_mvd(list, field.ref_idx[list] as u32, field.mv[list]);
                    mvd[list] = m;
                    mvp_flag[list] = flag;
                    bits +=
                        ref_bits(field.ref_idx[list] as u32, self.sh.nb_refs[list]) + mvd_bits(m);
                }
                let Some(pred) = inter::mc_predict_field(self.field_refs(field), field, block)
                else {
                    return;
                };
                let sse = self.pred_sse(&pred, x0, y0);
                let cost = sse as f64 + lambda2 * f64::from(bits);
                if cost < best_cost {
                    best_cost = cost;
                    best_explicit = Some(ExplicitChoice {
                        ip,
                        field,
                        pred,
                        sse,
                        bits,
                        mvd,
                        mvp_flag,
                    });
                }
            };
            for &c0 in &ref_cands[0] {
                eval(InterPredIdc::PredL0, c0, c0);
            }
            if b_slice {
                for &c1 in &ref_cands[1] {
                    eval(InterPredIdc::PredL1, c1, c1);
                }
                for &c0 in &ref_cands[0] {
                    for &c1 in &ref_cands[1] {
                        eval(InterPredIdc::PredBi, c0, c1);
                    }
                }
            }
        }
        let explicit = best_explicit.expect("L0 prediction always available");
        // Prefer merge unless explicit prediction pays for its MVDs with a
        // clearly better prediction.
        let merge_penalty = 2.0 + merge_idx as f64;
        let use_merge = merge_sse as f64 + lambda2 * merge_penalty
            <= explicit.sse as f64 + lambda2 * f64::from(explicit.bits);
        let (field, pred, pred_sse, pred_bits) = if use_merge {
            (merge_field, merge_pred, merge_sse, merge_penalty)
        } else {
            (
                explicit.field,
                explicit.pred,
                explicit.sse,
                f64::from(explicit.bits),
            )
        };

        // Residual of the chosen inter prediction.
        let qp_c = chroma_qp(self.qp);
        let luma = code_block(
            src_luma,
            stride,
            &pred.luma,
            LUMA_LOG2,
            self.qp,
            ScanType::Diag,
            false,
        );
        let cb = code_block(
            &self.planes.cb[(y0 / 2) * cstride + x0 / 2..],
            cstride,
            &pred.cb,
            CHROMA_LOG2,
            qp_c,
            ScanType::Diag,
            false,
        );
        let cr = code_block(
            &self.planes.cr[(y0 / 2) * cstride + x0 / 2..],
            cstride,
            &pred.cr,
            CHROMA_LOG2,
            qp_c,
            ScanType::Diag,
            false,
        );
        let all_zero = luma.info.is_none() && cb.info.is_none() && cr.info.is_none();
        let inter_nz = nonzero(&luma) + nonzero(&cb) + nonzero(&cr);
        // For B CUs the distortion is the reconstruction error, like the intra
        // cost: the prediction SSE alone cannot tell how much of it the
        // quantised residual will actually remove. A skipped CU has no
        // residual, so its reconstruction is the prediction and the two
        // coincide. P CUs keep the prediction SSE (their branch carries the
        // matching P-path change).
        let distortion = if b_slice {
            self.recon_sse(x0, y0, &luma, &cb, &cr)
        } else {
            pred_sse
        };
        // A merge 2Nx2N CU with no residual is coded as a skip CU, which has
        // no transform tree at all.
        let skip = use_merge && all_zero;
        let inter_cost = if skip {
            distortion as f64 + lambda2 * (3.0 + merge_idx as f64)
        } else {
            distortion as f64 + lambda2 * (8.0 + pred_bits + 2.0 * inter_nz as f64)
        };

        // Sub-CU B partitions: each candidate is fully re-decided (PUs in
        // z-scan order, split transform tree) and only replaces the 2Nx2N
        // choice when its RD cost is lower.
        if let Some(choice) = self.search_split_modes(x0, y0)
            && choice.cost < inter_cost.min(intra_cost)
        {
            self.write_split_mode(x0, y0, skip_inc, choice);
            return;
        }

        if inter_cost < intra_cost {
            let pred_tu = TuPred::Inter {
                cu_x: x0,
                cu_y: y0,
                luma: &pred.luma,
                cb: &pred.cb,
                cr: &pred.cr,
            };
            let plan = self.plan_tu(x0, y0, CTB_LOG2, 0, &pred_tu, (false, false));
            let all_zero = plan.all_zero();
            let skip = use_merge && all_zero;
            self.encode_bin(ctx::SKIP_FLAG_OFFSET + skip_inc, skip);
            if skip {
                self.encode_merge_idx(merge_idx);
                self.store_inter(x0, y0, &pred.luma, &pred.cb, &pred.cr);
                self.tu_events.push((x0, y0, CTB_LOG2));
            } else {
                self.encode_bin(ctx::PRED_MODE_FLAG_OFFSET, false);
                self.encode_bin(ctx::PART_MODE_OFFSET, true);
                self.encode_bin(ctx::MERGE_FLAG_OFFSET, use_merge);
                if use_merge {
                    self.encode_merge_idx(merge_idx);
                } else {
                    if b_slice {
                        self.encode_inter_pred_idc(explicit.ip);
                    }
                    for list in 0..nb_lists {
                        let used = match list {
                            L0 => field.pred_flag.has_l0(),
                            _ => field.pred_flag.has_l1(),
                        };
                        if !used {
                            continue;
                        }
                        if self.sh.nb_refs[list] > 1 {
                            self.encode_ref_idx(field.ref_idx[list] as u32, self.sh.nb_refs[list]);
                        }
                        self.encode_mvd(explicit.mvd[list]);
                        self.encode_bin(ctx::MVP_LX_FLAG_OFFSET, explicit.mvp_flag[list]);
                    }
                    self.encode_bin(ctx::NO_RESIDUAL_DATA_FLAG_OFFSET, !all_zero);
                }
                if use_merge || !all_zero {
                    self.write_tu(&plan, 0, (false, false), true, None);
                } else {
                    self.tu_events.push((x0, y0, CTB_LOG2));
                }
                // The planner left the exact per-TU reconstruction in the
                // picture; only the intra mode map still needs the decoder's
                // inter defaults.
                self.reset_ipm(x0, y0);
            }
            self.store_mvf(x0, y0, field);
            self.set_skip(x0, y0, skip);
        } else {
            self.encode_bin(ctx::SKIP_FLAG_OFFSET + skip_inc, false);
            self.encode_bin(ctx::PRED_MODE_FLAG_OFFSET, true);
            self.encode_bin(ctx::PART_MODE_OFFSET, true);
            self.cabac.encode_terminate(&mut self.bw, false); // pcm_flag
            self.encode_intra_body(
                x0,
                y0,
                IntraCoding {
                    luma_mode,
                    chroma_idx,
                },
            );
            self.set_skip(x0, y0, false);
        }
    }

    /// The L0/L1 reference pictures of a field's reference indices, clamped
    /// to the active list sizes.
    fn field_refs(&self, field: MvField) -> [Option<&RefPicture>; 2] {
        let pick = |list: usize| -> Option<&RefPicture> {
            let pics = &self.ref_pics[list];
            if pics.is_empty() {
                return None;
            }
            let idx = usize::try_from(field.ref_idx[list]).unwrap_or(0);
            Some(pics[idx.min(pics.len() - 1)])
        };
        [pick(0), pick(1)]
    }

    /// Collocated context for temporal MVP, if this slice enables it.
    fn temporal_ctx(&self) -> Option<TemporalCtx<'_>> {
        let (frame, mvf) = self.temporal_col?;
        Some(TemporalCtx {
            poc: self.sh.poc,
            col_frame: frame,
            col_mvf: mvf,
            cur_rpl: &self.rpl,
            collocated_list: self.sh.collocated_list,
            temporal_mvp_enabled: self.sh.slice_temporal_mvp_enabled_flag,
        })
    }

    /// inter_pred_idc for a 2Nx2N PU at CT depth 0.
    fn encode_inter_pred_idc(&mut self, ip: InterPredIdc) {
        match ip {
            InterPredIdc::PredBi => self.encode_bin(ctx::INTER_PRED_IDC_OFFSET, true),
            InterPredIdc::PredL0 | InterPredIdc::PredL1 => {
                self.encode_bin(ctx::INTER_PRED_IDC_OFFSET, false);
                self.encode_bin(ctx::INTER_PRED_IDC_OFFSET + 4, ip == InterPredIdc::PredL1);
            }
        }
    }

    /// ref_idx_lx: context-coded truncated unary, then bypass bins past 2.
    fn encode_ref_idx(&mut self, idx: u32, num_refs: u32) {
        let max = num_refs - 1;
        let max_ctx = max.min(2);
        let mut i = 0;
        while i < max_ctx {
            let bin = i < idx;
            self.encode_bin(ctx::REF_IDX_L0_OFFSET + i as usize, bin);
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

    fn set_skip(&mut self, x0: usize, y0: usize, skip: bool) {
        let idx = (y0 >> CTB_LOG2) * self.min_cb_width + (x0 >> CTB_LOG2);
        if let Some(v) = self.skip_flags.get_mut(idx) {
            *v = u8::from(skip);
        }
    }

    /// Store an inter motion field for every 8x8 PU entry of the 16x16 CU.
    fn store_mvf(&mut self, x0: usize, y0: usize, field: MvField) {
        let x_pu = x0 >> 3;
        let y_pu = y0 >> 3;
        for j in 0..2 {
            for i in 0..2 {
                if let Some(f) = self.mvf.get_mut(x_pu + i, y_pu + j) {
                    *f = field;
                }
            }
        }
    }

    /// Store inter reconstruction samples and reset the intra mode map to DC
    /// (the decoder's `intra_defaults` for inter/skip CUs).
    fn store_inter(&mut self, x0: usize, y0: usize, luma: &[u16], cb: &[u16], cr: &[u16]) {
        self.pic.store_block(0, x0, y0, CTB_SIZE as usize, luma);
        self.pic.store_block(1, x0 / 2, y0 / 2, CHROMA_CTB, cb);
        self.pic.store_block(2, x0 / 2, y0 / 2, CHROMA_CTB, cr);
        self.reset_ipm(x0, y0);
    }

    /// Reset the intra mode map over one CU to DC (the decoder's
    /// `intra_defaults` after an inter/skip CU).
    fn reset_ipm(&mut self, x0: usize, y0: usize) {
        for j in 0..2 {
            for i in 0..2 {
                let idx = ((y0 >> 3) + j) * self.min_pu_width + (x0 >> 3) + i;
                if let Some(v) = self.ipm.get_mut(idx) {
                    *v = 1;
                }
            }
        }
    }

    fn pred_sse(&self, pred: &PredBlock, x0: usize, y0: usize) -> u64 {
        let stride = self.params.width as usize;
        let cstride = stride / 2;
        intra::sse(
            &self.planes.luma[y0 * stride + x0..],
            stride,
            &pred.luma,
            CTB_SIZE as usize,
        ) + intra::sse(
            &self.planes.cb[(y0 / 2) * cstride + x0 / 2..],
            cstride,
            &pred.cb,
            CHROMA_CTB,
        ) + intra::sse(
            &self.planes.cr[(y0 / 2) * cstride + x0 / 2..],
            cstride,
            &pred.cr,
            CHROMA_CTB,
        )
    }

    /// Squared error of one coded CU reconstruction against the source.
    fn recon_sse(
        &self,
        x0: usize,
        y0: usize,
        luma: &CodedBlock,
        cb: &CodedBlock,
        cr: &CodedBlock,
    ) -> u64 {
        let stride = self.params.width as usize;
        let cstride = stride / 2;
        intra::sse(
            &self.planes.luma[y0 * stride + x0..],
            stride,
            &luma.recon,
            CTB_SIZE as usize,
        ) + intra::sse(
            &self.planes.cb[(y0 / 2) * cstride + x0 / 2..],
            cstride,
            &cb.recon,
            CHROMA_CTB,
        ) + intra::sse(
            &self.planes.cr[(y0 / 2) * cstride + x0 / 2..],
            cstride,
            &cr.recon,
            CHROMA_CTB,
        )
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
        // The decoder derives boundary strengths for the PCM CU in
        // hls_pcm_sample() (hls_transform_tree never runs for it).
        self.tu_events.push((x0, y0, CTB_LOG2));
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
            let pred = intra::predict_tu(&self.pic, self.sps, self.geo, 0, x0, y0, LUMA_LOG2, mode);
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
        let pred = intra::predict_tu(&self.pic, self.sps, self.geo, 0, x0, y0, LUMA_LOG2, mode);
        let src = &self.planes.luma[y0 * stride + x0..];
        code_block(
            src,
            stride,
            &pred,
            LUMA_LOG2,
            self.qp,
            ScanType::Diag,
            false,
        )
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
            let pred_cb =
                intra::predict_tu(&self.pic, self.sps, self.geo, 1, x0, y0, LUMA_LOG2, mode);
            let pred_cr =
                intra::predict_tu(&self.pic, self.sps, self.geo, 2, x0, y0, LUMA_LOG2, mode);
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
        let pred_cb = intra::predict_tu(&self.pic, self.sps, self.geo, 1, x0, y0, LUMA_LOG2, mode);
        let cb = code_block(
            &self.planes.cb[cy * stride + cx..],
            stride,
            &pred_cb,
            CHROMA_LOG2,
            qp_c,
            ScanType::Diag,
            false,
        );
        let pred_cr = intra::predict_tu(&self.pic, self.sps, self.geo, 2, x0, y0, LUMA_LOG2, mode);
        let cr = code_block(
            &self.planes.cr[cy * stride + cx..],
            stride,
            &pred_cr,
            CHROMA_LOG2,
            qp_c,
            ScanType::Diag,
            false,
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

    /// Decide the residual quadtree of one CU by RD cost and leave the
    /// winning reconstruction in `self.pic`.
    ///
    /// Both shapes are tried on a scratch copy of the reconstruction picture
    /// so later TUs predict from the earlier ones exactly like the decoder's
    /// z-order walk; the loser's samples are rolled back.
    fn plan_tu(
        &mut self,
        x0: usize,
        y0: usize,
        log2: u32,
        depth: u32,
        pred: &TuPred<'_>,
        parent_cbf: (bool, bool),
    ) -> TuPlan {
        let saved = self.pic.clone();
        let leaf = self.try_tu_leaf(x0, y0, log2, pred);
        let leaf_cost = self.tu_cost(&leaf, depth, parent_cbf);
        if depth >= self.max_tu_depth || log2 <= self.sps.log2_min_tb_size {
            return leaf;
        }
        self.pic = saved.clone();
        let half = 1usize << (log2 - 1);
        let mut children = Vec::with_capacity(4);
        // The node's chroma CBFs are only known after its children are
        // planned; assuming they are set slightly overestimates the split's
        // rate when they are not, which is the conservative direction.
        for (dx, dy) in [(0, 0), (half, 0), (0, half), (half, half)] {
            children.push(self.plan_tu(x0 + dx, y0 + dy, log2 - 1, depth + 1, pred, (true, true)));
        }
        // An 8x8 node splits into 4x4 children, which are too small to code
        // chroma: it is coded once here and emitted at the last child, like
        // the decoder's hls_transform_unit blk_idx == 3 path.
        let (cb, cr, chroma_sse) = if log2 == 3 {
            self.try_tu_chroma(x0, y0, log2, pred)
        } else {
            (None, None, 0)
        };
        let split = TuPlan {
            x: x0,
            y: y0,
            log2,
            split: true,
            cbf_cb: if log2 == 3 {
                cb.as_ref().is_some_and(|b| b.info.is_some())
            } else {
                children.iter().any(|c| c.cbf_cb)
            },
            cbf_cr: if log2 == 3 {
                cr.as_ref().is_some_and(|b| b.info.is_some())
            } else {
                children.iter().any(|c| c.cbf_cr)
            },
            children,
            luma: None,
            cb,
            cr,
            sse: chroma_sse as f64,
        };
        if self.tu_cost(&split, depth, parent_cbf) < leaf_cost {
            return split;
        }
        self.pic = saved;
        self.commit_tu(&leaf);
        leaf
    }

    /// Plan the transform tree of a CU whose part mode forces the root split
    /// (7.3.8.8: `inter_split` is inferred when an inter CU's part_mode is not
    /// 2Nx2N and `max_transform_hierarchy_depth_inter` is 0).
    fn plan_tu_forced(&mut self, x0: usize, y0: usize, log2: u32, pred: &TuPred<'_>) -> TuPlan {
        let half = 1usize << (log2 - 1);
        let mut children = Vec::with_capacity(4);
        for (dx, dy) in [(0, 0), (half, 0), (0, half), (half, half)] {
            children.push(self.plan_tu(x0 + dx, y0 + dy, log2 - 1, 1, pred, (true, true)));
        }
        TuPlan {
            x: x0,
            y: y0,
            log2,
            split: true,
            cbf_cb: children.iter().any(|c| c.cbf_cb),
            cbf_cr: children.iter().any(|c| c.cbf_cr),
            children,
            luma: None,
            cb: None,
            cr: None,
            sse: 0.0,
        }
    }

    /// Code one candidate leaf (prediction, transform, quantisation,
    /// reconstruction) and store its reconstruction into the trial picture.
    fn try_tu_leaf(&mut self, x0: usize, y0: usize, log2: u32, pred: &TuPred<'_>) -> TuPlan {
        let stride = self.params.width as usize;
        let size = 1usize << log2;
        let scan_luma = match *pred {
            TuPred::Intra { luma_mode, .. } => scan_for_mode(luma_mode, log2),
            TuPred::Inter { .. } => ScanType::Diag,
        };
        let pred_luma = match *pred {
            TuPred::Intra { luma_mode, .. } => {
                intra::predict_tu(&self.pic, self.sps, self.geo, 0, x0, y0, log2, luma_mode)
            }
            TuPred::Inter {
                cu_x, cu_y, luma, ..
            } => sub_block(luma, CTB_SIZE as usize, x0 - cu_x, y0 - cu_y, size),
        };
        let luma = code_block(
            &self.planes.luma[y0 * stride + x0..],
            stride,
            &pred_luma,
            log2,
            self.qp,
            scan_luma,
            matches!(pred, TuPred::Intra { .. }) && log2 == 2,
        );
        let (cb, cr, chroma_sse) = self.try_tu_chroma(x0, y0, log2, pred);
        let mut sse = intra::sse(
            &self.planes.luma[y0 * stride + x0..],
            stride,
            &luma.recon,
            size,
        );
        sse += chroma_sse;
        self.pic.store_block(0, x0, y0, size, &luma.recon);
        TuPlan {
            x: x0,
            y: y0,
            log2,
            split: false,
            cbf_cb: cb.as_ref().is_some_and(|b| b.info.is_some()),
            cbf_cr: cr.as_ref().is_some_and(|b| b.info.is_some()),
            children: Vec::new(),
            luma: Some(luma),
            cb,
            cr,
            sse: sse as f64,
        }
    }

    /// Code the chroma of one TU (when the luma block is larger than the
    /// minimum chroma transform, i.e. `log2 > 2`), store its reconstruction
    /// and return the blocks with their squared error.
    fn try_tu_chroma(
        &mut self,
        x0: usize,
        y0: usize,
        log2: u32,
        pred: &TuPred<'_>,
    ) -> (Option<CodedBlock>, Option<CodedBlock>, u64) {
        if log2 <= 2 {
            return (None, None, 0);
        }
        let cstride = self.params.width as usize / 2;
        let size = 1usize << (log2 - 1);
        let qp_c = chroma_qp(self.qp);
        let (scan_chroma, pred_cb, pred_cr) = match *pred {
            TuPred::Intra { chroma_mode, .. } => (
                scan_for_mode(chroma_mode, log2),
                intra::predict_tu(&self.pic, self.sps, self.geo, 1, x0, y0, log2, chroma_mode),
                intra::predict_tu(&self.pic, self.sps, self.geo, 2, x0, y0, log2, chroma_mode),
            ),
            TuPred::Inter {
                cu_x, cu_y, cb, cr, ..
            } => (
                ScanType::Diag,
                sub_block(cb, CHROMA_CTB, (x0 - cu_x) / 2, (y0 - cu_y) / 2, size),
                sub_block(cr, CHROMA_CTB, (x0 - cu_x) / 2, (y0 - cu_y) / 2, size),
            ),
        };
        let cb = code_block(
            &self.planes.cb[(y0 / 2) * cstride + x0 / 2..],
            cstride,
            &pred_cb,
            log2 - 1,
            qp_c,
            scan_chroma,
            false,
        );
        let cr = code_block(
            &self.planes.cr[(y0 / 2) * cstride + x0 / 2..],
            cstride,
            &pred_cr,
            log2 - 1,
            qp_c,
            scan_chroma,
            false,
        );
        let mut sse = intra::sse(
            &self.planes.cb[(y0 / 2) * cstride + x0 / 2..],
            cstride,
            &cb.recon,
            size,
        );
        sse += intra::sse(
            &self.planes.cr[(y0 / 2) * cstride + x0 / 2..],
            cstride,
            &cr.recon,
            size,
        );
        self.pic.store_block(1, x0 / 2, y0 / 2, size, &cb.recon);
        self.pic.store_block(2, x0 / 2, y0 / 2, size, &cr.recon);
        (Some(cb), Some(cr), sse)
    }

    /// Store a plan's reconstruction into the picture (after a losing trial
    /// rolled it back).
    fn commit_tu(&mut self, plan: &TuPlan) {
        if plan.split {
            for child in &plan.children {
                self.commit_tu(child);
            }
            // Carried chroma of an 8x8 node is coded after its last child.
            let size = 1usize << (plan.log2 - 1);
            if let Some(block) = &plan.cb {
                self.pic
                    .store_block(1, plan.x / 2, plan.y / 2, size, &block.recon);
            }
            if let Some(block) = &plan.cr {
                self.pic
                    .store_block(2, plan.x / 2, plan.y / 2, size, &block.recon);
            }
            return;
        }
        let size = 1usize << plan.log2;
        if let Some(block) = &plan.luma {
            self.pic.store_block(0, plan.x, plan.y, size, &block.recon);
        }
        if let Some(block) = &plan.cb {
            self.pic
                .store_block(1, plan.x / 2, plan.y / 2, size / 2, &block.recon);
        }
        if let Some(block) = &plan.cr {
            self.pic
                .store_block(2, plan.x / 2, plan.y / 2, size / 2, &block.recon);
        }
    }

    /// RD cost of a planned subtree: squared error plus `lambda^2` times a
    /// bin-count estimate (split/CBF flags plus per-block coefficient cost).
    fn tu_cost(&self, plan: &TuPlan, depth: u32, parent_cbf: (bool, bool)) -> f64 {
        let lambda2 = self.lambda2();
        let mut cost = plan.sse;
        let mut bits = 0.0;
        let chroma = plan.log2 > 2;
        let can_split = depth < self.max_tu_depth && plan.log2 > self.sps.log2_min_tb_size;
        if can_split {
            bits += 1.0; // split_transform_flag
        }
        if chroma {
            if depth == 0 || parent_cbf.0 {
                bits += 1.5; // cbf_cb
            }
            if depth == 0 || parent_cbf.1 {
                bits += 1.5; // cbf_cr
            }
        }
        if plan.split {
            for child in &plan.children {
                cost += self.tu_cost(child, depth + 1, (plan.cbf_cb, plan.cbf_cr));
            }
            // Coefficient cost of chroma carried at an 8x8 split node.
            for block in [&plan.cb, &plan.cr].into_iter().flatten() {
                if block.info.is_some() {
                    let nz = block.levels.iter().filter(|&&v| v != 0).count() as f64;
                    bits += 6.0 + 2.0 * nz;
                }
            }
        } else {
            bits += 1.5; // cbf_luma
            for block in [&plan.luma, &plan.cb, &plan.cr].into_iter().flatten() {
                if block.info.is_some() {
                    let nz = block.levels.iter().filter(|&&v| v != 0).count() as f64;
                    bits += 6.0 + 2.0 * nz;
                }
            }
        }
        cost + lambda2 * bits
    }

    /// `transform_tree()` (7.3.8.8) for one planned subtree of a CU.
    ///
    /// `inter` selects the luma-CBF inference of inter CUs at depth 0; the
    /// callers only enter the tree when some CBF is set. `modes` carries the
    /// CU's intra luma/chroma modes for the mode-dependent scan selection.
    fn write_tu(
        &mut self,
        plan: &TuPlan,
        depth: u32,
        parent_cbf: (bool, bool),
        inter: bool,
        modes: Option<(u8, u8)>,
    ) {
        let log2 = plan.log2;
        let chroma = log2 > 2;
        let can_split = depth < self.max_tu_depth && log2 > self.sps.log2_min_tb_size;
        if can_split {
            self.encode_bin(
                ctx::SPLIT_TRANSFORM_FLAG_OFFSET + 5 - log2 as usize,
                plan.split,
            );
        }
        if chroma {
            if depth == 0 || parent_cbf.0 {
                self.encode_bin(ctx::CBF_CB_CR_OFFSET + depth as usize, plan.cbf_cb);
            }
            if depth == 0 || parent_cbf.1 {
                self.encode_bin(ctx::CBF_CB_CR_OFFSET + depth as usize, plan.cbf_cr);
            }
        }
        if plan.split {
            for child in &plan.children {
                self.write_tu(child, depth + 1, (plan.cbf_cb, plan.cbf_cr), inter, modes);
            }
            // Chroma carried by an 8x8 split node is coded at its last 4x4
            // child (H.265 7.3.8.8 via hls_transform_unit's blk_idx == 3).
            if plan.log2 == 3 {
                let scan_chroma = match modes {
                    Some((_, chroma_mode)) => scan_for_mode(chroma_mode, plan.log2 - 1),
                    None => ScanType::Diag,
                };
                for (c_idx, block) in [(1usize, &plan.cb), (2usize, &plan.cr)] {
                    if let Some(b) = block
                        && let Some(info) = b.info
                    {
                        self.encode_residual_block(
                            &b.levels,
                            &info,
                            c_idx,
                            plan.log2 - 1,
                            scan_chroma,
                        );
                    }
                }
            }
            return;
        }
        // residual_coding() scan selection (7.3.8.11): intra TUs below 16x16
        // use the vertical/horizontal scans for the angular mode ranges.
        let (scan_luma, scan_chroma) = match modes {
            Some((luma_mode, chroma_mode)) => (
                scan_for_mode(luma_mode, log2),
                scan_for_mode(chroma_mode, log2),
            ),
            None => (ScanType::Diag, ScanType::Diag),
        };
        let cbf_luma = plan.luma.as_ref().is_some_and(|b| b.info.is_some());
        if !inter || depth != 0 || plan.cbf_cb || plan.cbf_cr {
            self.encode_bin(ctx::CBF_LUMA_OFFSET + usize::from(depth == 0), cbf_luma);
        } else {
            debug_assert!(
                cbf_luma,
                "inter TU without chroma CBF must have luma coefficients"
            );
        }
        if let Some(block) = &plan.luma
            && let Some(info) = block.info
        {
            self.encode_residual_block(&block.levels, &info, 0, log2, scan_luma);
            // hls_transform_tree() marks every minimum TB of a luma TU with
            // a coded residual; deblocking reads this map for its bs=1 test.
            self.mark_cbf_luma(plan.x, plan.y, log2);
        }
        if chroma {
            for (c_idx, block) in [(1usize, &plan.cb), (2usize, &plan.cr)] {
                if let Some(b) = block
                    && let Some(info) = b.info
                {
                    self.encode_residual_block(&b.levels, &info, c_idx, log2 - 1, scan_chroma);
                }
            }
        }
        self.tu_events.push((plan.x, plan.y, log2));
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

/// Sum of squared differences between a source rectangle and a packed
/// prediction block of the same shape.
fn rect_sse(src: &[u8], stride: usize, pred: &[u16], w: usize, h: usize) -> u64 {
    let mut sum = 0u64;
    for y in 0..h {
        for x in 0..w {
            let e = i64::from(src[y * stride + x]) - i64::from(pred[y * w + x]);
            sum += (e * e) as u64;
        }
    }
    sum
}

/// Copy a packed `w` x `h` block out of a strided plane.
fn pack_rect(src: &[u16], stride: usize, w: usize, h: usize) -> Vec<u16> {
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        out.extend_from_slice(&src[y * stride..y * stride + w]);
    }
    out
}

/// Copy a packed block into a strided plane at `(x, y)`.
// Explicit source/destination geometry keeps every call site a plain
// rectangle copy instead of a struct dance.
#[allow(clippy::too_many_arguments)]
fn copy_rect(
    src: &[u16],
    src_w: usize,
    dst: &mut [u16],
    dst_w: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
) {
    for j in 0..h {
        dst[(y + j) * dst_w + x..][..w].copy_from_slice(&src[j * src_w..][..w]);
    }
}

/// Store a PU's motion field over its area of a minimum-PU grid.
fn store_field(mvf: &mut MvFieldTable, x0: usize, y0: usize, w: usize, h: usize, field: MvField) {
    let x_pu = x0 >> 3;
    let y_pu = y0 >> 3;
    for j in 0..(h >> 3) {
        for i in 0..(w >> 3) {
            if let Some(f) = mvf.get_mut(x_pu + i, y_pu + j) {
                *f = field;
            }
        }
    }
}

/// Count nonzero quantised levels in a block.
fn nonzero(block: &CodedBlock) -> u64 {
    block.levels.iter().filter(|&&v| v != 0).count() as u64
}

/// Rough CABAC cost of an MVD pair, for RD comparisons only.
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

/// Copy one `size`x`size` sub-block out of a prediction plane.
fn sub_block(buf: &[u16], buf_stride: usize, x: usize, y: usize, size: usize) -> Vec<u16> {
    let mut out = Vec::with_capacity(size * size);
    for j in 0..size {
        out.extend_from_slice(&buf[(y + j) * buf_stride + x..][..size]);
    }
    out
}

/// Scan order of a residual block (7.3.8.11): intra TUs below 16x16 use the
/// vertical/horizontal scans for the angular intra mode ranges.
fn scan_for_mode(mode: u8, log2: u32) -> ScanType {
    if log2 >= 4 {
        return ScanType::Diag;
    }
    if (6..=14).contains(&mode) {
        ScanType::Vert
    } else if (22..=30).contains(&mode) {
        ScanType::Horiz
    } else {
        ScanType::Diag
    }
}

/// Transform-code one block: forward transform, quantisation, analysis and
/// decoder-exact reconstruction.
fn code_block(
    src: &[u8],
    stride: usize,
    pred: &[u16],
    log2: u32,
    qp: i32,
    scan: ScanType,
    intra_luma_4x4: bool,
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
            intra_luma_4x4,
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
    qp: i32,
    /// Requested target bitrate in bits/s; `None` keeps the QP fixed.
    target_bitrate: Option<u64>,
    /// Bitrate rate controller, when a target bitrate was requested.
    rate_control: Option<RateControl>,
    force_pcm: bool,
    pcm_fallback: bool,
    /// POC (= display index) of the next picture to encode.
    next_poc: i32,
    /// Reconstructed anchor pictures, the DPB references of later slices.
    refs: Vec<RefEntry>,
    /// B pictures held back until their future anchor is coded.
    hold: VecDeque<(i32, Frame)>,
    /// Coded packets waiting to be delivered, in coding order.
    out_queue: VecDeque<Packet>,
    /// B pictures per anchor interval (0 = P-only low delay).
    bframes: u32,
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
                    resolve_b_qp_offset(builder),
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
        // Residual quadtree depth: 0 keeps one TU per CU, 1 splits 16x16 into
        // 8x8 TUs, 2 also splits 8x8 into 4x4 TUs (chroma carried to the last
        // 4x4 child, like the decoder's hls_transform_unit blk_idx == 3 path).
        params.tu_depth = builder
            .options
            .get_i64("tu_depth")
            .map(|v| v.clamp(0, 2) as u32)
            .unwrap_or(1);
        // B pictures between anchors (IBBP). Forced-PCM sessions stay
        // intra-only: every picture is an IDR.
        let bframes = if force_pcm {
            0
        } else {
            builder.options.get_i64("bframes").unwrap_or(0).clamp(0, 3) as u32
        };
        params.bframes = bframes;
        params.subcu_parts = builder.options.get_bool("subcu_parts").unwrap_or(true);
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
            target_bitrate,
            rate_control,
            force_pcm,
            pcm_fallback,
            next_poc: 0,
            refs: Vec::new(),
            hold: VecDeque::new(),
            out_queue: VecDeque::new(),
            bframes,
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

    /// The nearest picture (anchor or B) with a POC below `poc`: the past
    /// reference of a B picture in the pyramid.
    fn ref_before(&self, poc: i32) -> Option<i32> {
        self.refs
            .iter()
            .filter(|e| e.pic.poc < poc)
            .map(|e| e.pic.poc)
            .max()
    }

    /// The nearest anchor with a POC above `poc`.
    fn anchor_after(&self, poc: i32) -> Option<i32> {
        self.refs
            .iter()
            .filter(|e| e.anchor && e.pic.poc > poc)
            .map(|e| e.pic.poc)
            .min()
    }

    /// Store one reconstructed picture in the reference DPB. Only anchors
    /// stay: this encoder never references a B picture again.
    fn finish_picture(
        &mut self,
        recon: Picture,
        poc: i32,
        slice_type: SliceType,
        mvf: MvFieldTable,
        rpl: [RefPicList; 2],
    ) {
        #[cfg(test)]
        {
            self.last_recon = Some(recon.to_u8_planes());
        }
        let ctb_count = (self.params.ctb_width * self.params.ctb_height) as usize;
        let mut frame = HevcFrame {
            id: u64::from(poc as u32) + 1,
            poc,
            ..Default::default()
        };
        frame.rpl = vec![rpl];
        frame.rpl_tab = vec![0; ctb_count];
        self.refs.push(RefEntry {
            pic: RefPicture::from_picture(&recon, poc),
            mvf,
            frame,
            anchor: slice_type != SliceType::B,
        });
        // Keep the current mini-GOP's pictures: anchors plus the B pictures
        // that later B pictures of the pyramid predict from.
        let newest = self.refs.iter().map(|e| e.pic.poc).max().unwrap_or(0);
        let horizon = newest - (self.bframes as i32 + 1);
        self.refs.retain(|e| e.pic.poc >= horizon);
    }

    /// Slice header (H.265 7.3.6.1) for an IDR I slice, followed by the CABAC
    /// slice data (7.3.8.1).
    fn idr_slice_rbsp(&mut self, planes: &PackedPlanes, poc: i32) -> Vec<u8> {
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
            slice_type: SliceType::I,
            ref_pics: [Vec::new(), Vec::new()],
            temporal_col: None,
            geo: &self.geo,
            sps: &self.sps,
            pps: &self.pps,
            sh: sh.clone(),
            rpl: [RefPicList::default(); 2],
            sao: sao_plan,
        };
        let (slice_data, recon, mvf) = if self.params.sao {
            // Analysis pass without SAO syntax, then a final pass that decides
            // and codes each CTB's parameters by exact rate-distortion against
            // the deblocked reconstruction.
            let stats = {
                let mut probe = SliceCoder::new(make_setup(None), ctb_count);
                let _ = probe.encode_picture(None);
                probe.sao_stats()
            };
            let plan = vec![SaoParams::default(); ctb_count as usize];
            let mut writer = SliceCoder::new(make_setup(Some(plan)), ctb_count);
            let data = writer.encode_picture(Some(&stats));
            (data, writer.pic, writer.mvf)
        } else {
            let mut writer = SliceCoder::new(make_setup(None), ctb_count);
            let data = writer.encode_picture(None);
            (data, writer.pic, writer.mvf)
        };
        self.finish_picture(recon, poc, SliceType::I, mvf, [RefPicList::default(); 2]);

        let mut out = bw.into_bytes();
        out.extend_from_slice(&slice_data);
        out
    }

    /// Slice header and slice data of a P or B picture.
    ///
    /// `before` is the POC of the past anchor; `after` the future anchor of a
    /// B picture. The short-term RPS carries every entry both lists need, and
    /// the L0/L1 lists are built exactly as the decoder's `slice_rpl` builds
    /// them from that RPS.
    fn inter_slice_rbsp(
        &mut self,
        planes: &PackedPlanes,
        poc: i32,
        slice_type: SliceType,
        before: i32,
        after: Option<i32>,
    ) -> Vec<u8> {
        let refs = std::mem::take(&mut self.refs);
        let ctb_count = self.params.ctb_width * self.params.ctb_height;
        let b_slice = slice_type == SliceType::B;
        let use_sps_rps = !b_slice && self.bframes == 0;

        // Past references on the DPB, nearest first. The DPB keeps the
        // current mini-GOP's pictures, so a B picture can predict from the
        // earlier B of its pyramid and from the previous anchor. At most two
        // negative entries are signalled: with the future anchor, L0 then
        // carries two distinct past pictures, so ref_idx > 0 selects a
        // different reference instead of the same pair swapped. P pictures
        // keep a single reference.
        let mut neg: Vec<i32> = if b_slice {
            refs.iter()
                .filter(|e| e.pic.poc < poc)
                .map(|e| e.pic.poc)
                .collect()
        } else {
            vec![before]
        };
        neg.sort_unstable_by(|a, b| b.cmp(a));
        neg.dedup();
        neg.truncate(MAX_B_NEG);
        if neg.is_empty() {
            neg.push(before);
        }
        let pos: Vec<i32> = after.into_iter().collect();
        let nb_refs: [u32; 2] = if b_slice {
            let n = (neg.len() + pos.len()) as u32;
            [n, n]
        } else {
            [1, 0]
        };

        // L0 = ST_CURR_BEF then ST_CURR_AFT; L1 = ST_CURR_AFT then
        // ST_CURR_BEF (8-8, 8-10).
        let l0: Vec<i32> = neg.iter().chain(pos.iter()).copied().collect();
        let l1: Vec<i32> = pos.iter().chain(neg.iter()).copied().collect();
        let mut rpl = [RefPicList::default(); 2];
        for (list, entries) in [(L0, &l0), (L1, &l1)] {
            for (i, &p) in entries.iter().enumerate() {
                rpl[list].list[i] = p;
            }
            rpl[list].nb_refs = (nb_refs[list] as usize).min(entries.len());
        }

        let mut delta_poc = [0i32; 32];
        for (i, &p) in neg.iter().enumerate() {
            delta_poc[i] = p - poc;
        }
        for (i, &p) in pos.iter().enumerate() {
            delta_poc[neg.len() + i] = p - poc;
        }
        let st_rps = ShortTermRps {
            num_negative_pics: neg.len() as u32,
            num_delta_pocs: (neg.len() + pos.len()) as u32,
            used: (1u32 << (neg.len() + pos.len())) - 1,
            delta_poc,
            ..Default::default()
        };

        // Temporal MVP (and its collocated picture) is only used by B slices.
        let temporal = b_slice;
        let sh = SliceHeader {
            first_slice_in_pic_flag: true,
            slice_type,
            pic_order_cnt_lsb: (poc & 15) as u32,
            poc,
            short_term_rps: if use_sps_rps {
                self.sps.st_rps.first().cloned()
            } else {
                Some(st_rps.clone())
            },
            slice_temporal_mvp_enabled_flag: temporal,
            nb_refs,
            max_num_merge_cand: MAX_MERGE_CAND,
            mvd_l1_zero_flag: false,
            collocated_list: L0,
            collocated_ref_idx: 0,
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
        bw.put_ue(0); // slice_pic_parameter_set_id
        bw.put_ue(match slice_type {
            SliceType::B => 0,
            SliceType::P => 1,
            SliceType::I => 2,
        });
        bw.put_bits((poc & 15) as u32, 4); // slice_pic_order_cnt_lsb
        if use_sps_rps {
            bw.put_bit(true); // short_term_ref_pic_set_sps_flag
        // One short-term RPS in the SPS: no short_term_ref_pic_set_idx bits.
        } else {
            bw.put_bit(false); // short_term_ref_pic_set_sps_flag
            // The SPS has one RPS, so the prediction flag is present.
            bw.put_bit(false); // inter_ref_pic_set_prediction_flag
            bw.put_ue(neg.len() as u32); // num_negative_pics
            bw.put_ue(pos.len() as u32); // num_positive_pics
            let mut prev = 0i32;
            for &p in &neg {
                let delta = (poc - p) + prev;
                bw.put_ue((delta - 1) as u32); // delta_poc_s0_minus1
                bw.put_bit(true); // used_by_curr_pic_s0_flag
                prev -= delta;
            }
            prev = 0;
            for &p in &pos {
                let delta = (p - poc) - prev;
                bw.put_ue((delta - 1) as u32); // delta_poc_s1_minus1
                bw.put_bit(true); // used_by_curr_pic_s1_flag
                prev += delta;
            }
        }
        if self.sps.temporal_mvp_enabled {
            bw.put_bit(temporal); // slice_temporal_mvp_enabled_flag
        }
        if self.params.sao {
            bw.put_bit(true); // slice_sao_luma_flag
            bw.put_bit(true); // slice_sao_chroma_flag
        }
        // num_ref_idx_active_override_flag: only when a count differs from
        // the PPS defaults (1 for L0, and L1 for B slices).
        let override_flag = nb_refs[0] != self.pps.num_ref_idx_l0_default_active
            || (b_slice && nb_refs[1] != self.pps.num_ref_idx_l1_default_active);
        bw.put_bit(override_flag);
        if override_flag {
            bw.put_ue(nb_refs[0] - 1); // num_ref_idx_l0_active_minus1
            if b_slice {
                bw.put_ue(nb_refs[1] - 1); // num_ref_idx_l1_active_minus1
            }
        }
        if b_slice {
            bw.put_bit(false); // mvd_l1_zero_flag
        }
        // cabac_init_present_flag is false in the PPS: no cabac_init_flag.
        if temporal {
            bw.put_bit(true); // collocated_from_l0_flag: collocated_list = L0
            if sh.nb_refs[L0] > 1 {
                bw.put_ue(0); // collocated_ref_idx
            }
        }
        bw.put_ue(0); // five_minus_max_num_merge_cand
        bw.put_se(self.qp - 26); // slice_qp_delta
        bw.byte_alignment();

        // The active pictures of each list, in list order: the decoder's
        // rpl_tmp entries. (rpl's unused tail is zero, and POC 0 is a real
        // reference, so it must not be scanned.)
        let ref_pics: [Vec<&RefPicture>; 2] = std::array::from_fn(|list| {
            let entries = if list == L0 { &l0 } else { &l1 };
            entries
                .iter()
                .map(|&p| {
                    &refs
                        .iter()
                        .find(|e| e.pic.poc == p)
                        .expect("reference present in the DPB")
                        .pic
                })
                .collect()
        });
        let temporal_col = if temporal {
            let col_poc = rpl[sh.collocated_list].list[sh.collocated_ref_idx as usize];
            refs.iter()
                .find(|e| e.pic.poc == col_poc)
                .map(|e| (&e.frame, &e.mvf))
        } else {
            None
        };
        let make_setup = |sao_plan: Option<SaoPlan>| SliceSetup {
            params: &self.params,
            planes,
            qp: self.qp,
            force_pcm: false,
            pcm_fallback: false,
            slice_type,
            ref_pics: ref_pics.clone(),
            temporal_col,
            geo: &self.geo,
            sps: &self.sps,
            pps: &self.pps,
            sh: sh.clone(),
            rpl,
            sao: sao_plan,
        };
        let (slice_data, recon, mvf) = if self.params.sao {
            // Analysis pass without SAO syntax, then a final pass that decides
            // and codes each CTB's parameters by exact rate-distortion against
            // the deblocked reconstruction.
            let stats = {
                let mut probe = SliceCoder::new(make_setup(None), ctb_count);
                let _ = probe.encode_picture(None);
                probe.sao_stats()
            };
            let plan = vec![SaoParams::default(); ctb_count as usize];
            let mut writer = SliceCoder::new(make_setup(Some(plan)), ctb_count);
            let data = writer.encode_picture(Some(&stats));
            (data, writer.pic, writer.mvf)
        } else {
            let mut writer = SliceCoder::new(make_setup(None), ctb_count);
            let data = writer.encode_picture(None);
            (data, writer.pic, writer.mvf)
        };
        self.refs = refs;
        self.finish_picture(recon, poc, slice_type, mvf, rpl);

        let mut out = bw.into_bytes();
        out.extend_from_slice(&slice_data);
        out
    }

    /// Code one picture of the stream and return its packet.
    fn encode_picture(&mut self, frame: &Frame, poc: i32, kind: SliceType) -> Result<Packet> {
        let video = frame.video().ok_or(Error::InvalidData)?;
        if video.width != self.params.width || video.height != self.params.height {
            return Err(Error::InvalidArgument);
        }
        let planes = PackedPlanes::from_frame(video)?;
        let idr = kind == SliceType::I;
        // Rate control picks this picture's QP from the sizes of the
        // pictures coded so far; the first picture keeps the base QP.
        if let Some(rc) = &self.rate_control {
            let rc_kind = match kind {
                SliceType::I => PictureKind::I,
                SliceType::P => PictureKind::P,
                SliceType::B => PictureKind::B,
            };
            self.qp = rc.qp_for_picture(rc_kind);
        }
        let (slice_rbsp, nal_type) = match kind {
            SliceType::I => (self.idr_slice_rbsp(&planes, poc), NAL_TYPE_IDR_W_RADL),
            SliceType::P => {
                let before = self.ref_before(poc).ok_or(Error::InvalidData)?;
                (
                    self.inter_slice_rbsp(&planes, poc, SliceType::P, before, None),
                    NAL_TYPE_TRAIL_R,
                )
            }
            SliceType::B => {
                let before = self.ref_before(poc).ok_or(Error::InvalidData)?;
                let after = self.anchor_after(poc).ok_or(Error::InvalidData)?;
                (
                    self.inter_slice_rbsp(&planes, poc, SliceType::B, before, Some(after)),
                    NAL_TYPE_TRAIL_R,
                )
            }
        };

        let mut data = Vec::with_capacity(
            self.vps_rbsp.len() + self.sps_rbsp.len() + self.pps_rbsp.len() + slice_rbsp.len() + 64,
        );
        // Parameter sets precede IDR pictures only: repeating them before an
        // inter picture would make decoders treat the SPS as a new sequence
        // and flush the reference DPB.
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

    /// Code the held B pictures once their future anchor exists. At drain
    /// time (no future anchor left) they fall back to P pictures.
    fn encode_held(&mut self) -> Result<()> {
        loop {
            let Some(poc) = self.hold.front().map(|t| t.0) else {
                return Ok(());
            };
            let has_future = self.anchor_after(poc).is_some();
            if !has_future && !self.draining {
                return Ok(());
            }
            let (poc, frame) = self.hold.pop_front().ok_or(Error::Bug)?;
            let kind = if has_future {
                SliceType::B
            } else {
                SliceType::P
            };
            let packet = self.encode_picture(&frame, poc, kind)?;
            self.out_queue.push_back(packet);
        }
    }
}

impl Encoder for HevcEncoder {
    fn send_frame(&mut self, frame: Option<&Frame>) -> Result<()> {
        match frame {
            Some(frame) => {
                // A new frame after a drain restarts the GOP: the held B
                // pictures may still get their future anchor.
                self.draining = false;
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
            if let Some(packet) = self.out_queue.pop_front() {
                return Ok(packet);
            }
            if let Some(frame) = self.pending.pop_front() {
                let poc = self.next_poc;
                self.next_poc += 1;
                // Anchors close a mini-GOP; the frames between two anchors are
                // B pictures, held until the future anchor is coded.
                let is_anchor = self.bframes == 0 || poc % (self.bframes as i32 + 1) == 0;
                if is_anchor {
                    let kind = if self.refs.is_empty() || self.force_pcm {
                        SliceType::I
                    } else {
                        SliceType::P
                    };
                    let packet = self.encode_picture(&frame, poc, kind)?;
                    self.out_queue.push_back(packet);
                    self.encode_held()?;
                } else {
                    self.hold.push_back((poc, frame));
                }
                continue;
            }
            if self.draining {
                self.encode_held()?;
                if let Some(packet) = self.out_queue.pop_front() {
                    return Ok(packet);
                }
                return Err(Error::Eof);
            }
            return Err(Error::Again);
        }
    }

    fn flush(&mut self) {
        self.pending.clear();
        self.hold.clear();
        self.out_queue.clear();
        self.draining = false;
        self.refs.clear();
        self.next_poc = 0;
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

    /// Decode one packet per coded picture, the way a demuxer delivers access
    /// units. A whole multi-picture stream in one packet is rejected after the
    /// first picture (FFmpeg's "two first slices in the same frame" rule), so
    /// multi-picture tests must deliver packets separately. Returns the last
    /// picture in display order, which for this encoder is the last coded one.
    fn decode_packets(packets: &[Vec<u8>]) -> Frame {
        let params = CodecParameters::new(CodecId::Hevc, MediaType::Video);
        let mut dec = HevcDecoder::new(params).unwrap();
        for data in packets {
            let mut pkt = oxmpeg_core::packet::Packet::from_slice(data);
            pkt.pts = 0;
            dec.send_packet(Some(&pkt)).unwrap();
        }
        dec.send_packet(None).unwrap();
        let mut last = None;
        while let Ok(f) = dec.receive_frame() {
            last = Some(f);
        }
        last.expect("all pictures decoded")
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

    /// A residual quadtree split must keep the encoder's prediction loop
    /// bit-identical with the decoder.
    #[test]
    fn tu_split_reconstruction_matches_decoder() {
        for (w, h) in [(16u32, 16u32), (32, 16), (16, 32), (32, 32), (64, 48)] {
            let f = frame(w, h, |x, y| ((x * 5 + y * 11) % 256) as u8);
            let mut b = builder(w, h, 26);
            b.options.set("tu_depth", "1");
            let mut enc = HevcEncoder::new(&b).unwrap();
            let data = encode_packet(&mut enc, &f);
            let dec = decode(&data);
            assert_recon_matches(&dec, enc.last_recon.as_ref().unwrap());
        }
    }

    /// The 8x8 -> 4x4 split carries chroma at the last 4x4 child; the
    /// prediction loop must still match the decoder bit for bit.
    #[test]
    fn tu_split2_reconstruction_matches_decoder() {
        for (w, h) in [(16u32, 16u32), (32, 16), (16, 32), (32, 32), (64, 48)] {
            let f = frame(w, h, |x, y| ((x * 5 + y * 11) % 256) as u8);
            let mut b = builder(w, h, 26);
            b.options.set("tu_depth", "2");
            let mut enc = HevcEncoder::new(&b).unwrap();
            let data = encode_packet(&mut enc, &f);
            let dec = decode(&data);
            assert_recon_matches(&dec, enc.last_recon.as_ref().unwrap());
        }
    }

    /// The same bit-identity must hold for an inter picture, whose
    /// reconstruction depends on the deblocked reference picture.
    #[test]
    fn p_slice_reconstruction_matches_decoder() {
        let f1 = frame(64, 48, |x, y| ((x * 5 + y * 11) % 256) as u8);
        let f2 = frame(64, 48, |x, y| ((x * 9 + y * 3 + 7) % 256) as u8);
        let mut enc = HevcEncoder::new(&builder(64, 48, 34)).unwrap();
        let packets = [encode_packet(&mut enc, &f1), encode_packet(&mut enc, &f2)];
        let dec = decode_packets(&packets);
        assert_recon_matches(&dec, enc.last_recon.as_ref().unwrap());
    }

    /// The prediction loop of a B GOP must still match the decoder sample for
    /// sample: last_recon is the last coded picture, which is also the last
    /// one in display order.
    #[test]
    fn b_slice_reconstruction_matches_decoder() {
        let f = |t: u32| frame(64, 48, move |x, y| ((x * (5 + t) + y * 11) % 256) as u8);
        let mut b = builder(64, 48, 30);
        b.options.set("bframes", "2");
        let mut enc = HevcEncoder::new(&b).unwrap();
        let mut packets = Vec::new();
        for t in 0..8 {
            enc.send_frame(Some(&f(t))).unwrap();
            while let Ok(p) = enc.receive_packet() {
                packets.push(p.data.data().to_vec());
            }
        }
        enc.send_frame(None).unwrap();
        while let Ok(p) = enc.receive_packet() {
            packets.push(p.data.data().to_vec());
        }
        let dec = decode_packets(&packets);
        assert_recon_matches(&dec, enc.last_recon.as_ref().unwrap());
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

    #[test]
    fn tmp_debug_sao_b() {
        for sao in ["0", "1"] {
            for bframes in ["0", "2"] {
                let f = |t: u32| frame(64, 48, move |x, y| ((x * (5 + t) + y * 11) % 256) as u8);
                let mut b = builder(64, 48, 30);
                b.options.set("bframes", bframes);
                b.options.set("sao", sao);
                let mut enc = HevcEncoder::new(&b).unwrap();
                let mut packets = Vec::new();
                for t in 0..8 {
                    enc.send_frame(Some(&f(t))).unwrap();
                    while let Ok(p) = enc.receive_packet() {
                        packets.push(p.data.data().to_vec());
                    }
                }
                enc.send_frame(None).unwrap();
                while let Ok(p) = enc.receive_packet() {
                    packets.push(p.data.data().to_vec());
                }
                let dec = decode_packets(&packets);
                let v = dec.video().unwrap();
                let recon = enc.last_recon.as_ref().unwrap();
                let mut first = None;
                'outer: for c in 0..3 {
                    let p = &v.planes[c];
                    let bytes = p.buffer.data();
                    let shift = usize::from(c > 0);
                    let w = (v.width as usize) >> shift;
                    let h = (v.height as usize) >> shift;
                    for y in 0..h {
                        for x in 0..w {
                            let dv = bytes[p.offset + y * p.linesize + x];
                            if dv != recon[c][y * w + x] {
                                first = Some((c, x, y, dv, recon[c][y * w + x]));
                                break 'outer;
                            }
                        }
                    }
                }
                eprintln!("sao={sao} bframes={bframes} first_mismatch={first:?}");
            }
        }
    }
}
