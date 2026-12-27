//! HEVC/H.265 encoder with IDR intra, P and B inter pictures.
//!
//! The first picture is an IDR_W_RADL intra picture; later
//! anchors are P pictures and, with the `bframes` option, the
//! pictures between two anchors are B pictures (IBBP with a B pyramid). With
//! the `slices` option a picture is split into independent slice segments
//! along CTB rows, each its own NAL unit with its own CABAC engine and
//! context initialisation. The
//! short-term RPS of every inter slice carries exactly the pictures its
//! L0/L1 lists need; B slices activate two entries per list, enable temporal
//! MVP and rely on the SPS reorder fields for display-order output.
//! Pictures are made of CTBs (32x32 by default, 16 or 64 selectable), each
//! coded by a recursive coding quadtree with an RD choice at every depth:
//!
//! - a CU is coded as 2Nx2N intra, with a residual quadtree that splits the
//!   CU's luma transform block into smaller TUs (and the chroma block along
//!   with it) when rate-distortion says so, down to 4x4 TUs with
//!   `tu_depth = 2` (the 4x4 chroma is then carried to the last child);
//!   `max_transform_hierarchy_depth_intra` signals the depth;
//! - inter CUs are 2Nx2N (`part_mode = PART_2Nx2N`), either merge/skip
//!   (candidate list derived exactly like the decoder's, temporal candidate
//!   included) or AMVP (MVP per list from the AMVP candidate list, signalled
//!   MVD), with L0, L1 or averaged bi-prediction through the decoder's DSP
//!   kernels;
//! - each inter CU picks intra or inter, and the merge/AMVP and prediction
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
use oxmpeg_codec_hevc_ps::{
    MAX_REFS, Pps, PredWeightTable, ShortTermRps, SliceHeader, SliceType, Sps, parse_pps, parse_sps,
};
use oxmpeg_codec_hevc_refs::{
    HevcFrame, L0, L1, Mv, MvField, MvFieldTable, NeighbourCtbFlags, PredFlag, RefGeometry,
    RefPicList, TemporalCtx, set_neighbour_available,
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
use crate::inter::{self, Block, MvCtx, PredBlock, RefPicture, WeightStats};
use crate::intra::{self, Picture};
use crate::nal::{
    NAL_TYPE_IDR_W_RADL, NAL_TYPE_PPS, NAL_TYPE_SPS, NAL_TYPE_TRAIL_R, NAL_TYPE_VPS, nal_to_annexb,
};
use crate::params::{EncoderParams, SubpelSearch};
use crate::rate_control::{
    PictureKind, RateControl, resolve_b_qp_offset, resolve_bitrate, resolve_fps,
    resolve_i_qp_offset, resolve_vbv,
};
use crate::sao::{self, SaoPlan};
use crate::transform::{self, chroma_qp};

/// Quantiser used when the caller sets no `qp` option.
const DEFAULT_QP: i32 = 26;
/// Maximum number of merge candidates (`five_minus_max_num_merge_cand = 0`).
const MAX_MERGE_CAND: u32 = 5;
/// Largest coding unit the intra prediction and DSP kernels support (32x32),
/// so a 64x64 CTB always splits at least once.
const MAX_CU_LOG2: u32 = 5;
/// Default number of past references searched per list: the behaviour the
/// encoder had before the `refs` option existed.
const DEFAULT_MAX_REFS: u32 = 2;
/// Upper bound of the `refs` option: the DPB declaration and ref_idx syntax
/// stay small, and three past pictures plus a future anchor fit MAX_REFS.
const MAX_REFS_OPTION: u32 = 3;
/// Half-range of the per-picture deblocking offset search, in div2 units:
/// the full slice header syntax range (H.265 7.3.6.1, -6..=6).
const DEBLOCK_SEARCH_RANGE: i32 = 6;

/// Intra part-mode policy (`intra_part` option): RD choice (default), or a
/// forced mode for tests and A/B comparisons.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IntraPart {
    Auto,
    Force2Nx2N,
    ForceNxN,
}

/// Intra mode decision policy (`intra_rd` option).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IntraRd {
    /// Shortlist the 35 luma modes by SAD, then refine the best few by
    /// squared error. The historical decision.
    SadRefine,
    /// SAD shortlist refined by exact rate-distortion cost (SSE plus
    /// `lambda^2` times the estimated residual and mode-signalling bits).
    RdRefine,
    /// `RdRefine` with the MPM candidates always in the refine set: SAD can
    /// drop them even though they are the cheapest modes to signal.
    MpmRdRefine,
    /// `MpmRdRefine` plus full-RD chroma mode decision.
    MpmRdChroma,
    /// Full rate-distortion decision: every mode is transform-coded and
    /// scored by SSE plus `lambda^2` times its estimated bits, including the
    /// MPM-aware mode signalling.
    Full,
}

/// Tightly packed 8-bit 4:2:0 planes of one picture.
struct PackedPlanes {
    luma: Vec<u8>,
    cb: Vec<u8>,
    cr: Vec<u8>,
}

impl PackedPlanes {
    /// Copy the visible area of `video` into packed planes padded to the
    /// coded size (`coded_width` x `coded_height`, whole CTBs). Padding
    /// replicates the edge samples: the conformance window crops it away
    /// on display, and smooth extension keeps the prediction of the last
    /// visible column/row sane.
    fn from_frame(video: &VideoFrameData, coded_width: u32, coded_height: u32) -> Result<Self> {
        if video.format != PixelFormat::Yuv420p {
            return Err(Error::InvalidArgument);
        }
        if video.planes.len() < 3 {
            return Err(Error::InvalidData);
        }
        if coded_width < video.width || coded_height < video.height {
            return Err(Error::InvalidArgument);
        }
        let chroma_w = video.width.div_ceil(2);
        let chroma_h = video.height.div_ceil(2);
        Ok(Self {
            luma: pack_plane(
                &video.planes[0],
                video.width,
                video.height,
                coded_width,
                coded_height,
            )?,
            cb: pack_plane(
                &video.planes[1],
                chroma_w,
                chroma_h,
                coded_width / 2,
                coded_height / 2,
            )?,
            cr: pack_plane(
                &video.planes[2],
                chroma_w,
                chroma_h,
                coded_width / 2,
                coded_height / 2,
            )?,
        })
    }
}

/// Copy one plane's visible `src_width` x `src_height` samples into a
/// packed `dst_width` x `dst_height` plane, dropping line padding and
/// edge-replicating any rows/columns beyond the source.
fn pack_plane(
    plane: &FramePlane,
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
) -> Result<Vec<u8>> {
    let src_width = src_width as usize;
    let src_height = src_height as usize;
    let dst_width = dst_width as usize;
    let dst_height = dst_height as usize;
    if src_width == 0
        || src_height == 0
        || dst_width < src_width
        || dst_height < src_height
        || plane.linesize < src_width
    {
        return Err(Error::InvalidData);
    }
    let src = plane.buffer.data();
    let start = plane.offset;
    let needed = (src_height - 1) * plane.linesize + src_width;
    if start + needed > src.len() {
        return Err(Error::InvalidData);
    }
    let mut dst = Vec::with_capacity(dst_width * dst_height);
    for y in 0..dst_height {
        let src_y = y.min(src_height - 1);
        let row = &src[start + src_y * plane.linesize..start + src_y * plane.linesize + src_width];
        dst.extend_from_slice(row);
        if dst_width > src_width {
            let edge = row[src_width - 1];
            dst.resize(dst.len() + (dst_width - src_width), edge);
        }
    }
    Ok(dst)
}

/// One coded transform block: quantised levels plus the decoder-visible
/// analysis of them.
struct CodedBlock {
    levels: Vec<i32>,
    info: Option<ResidualInfo>,
    /// The block codes `transform_skip_flag = 1` (only possible when the PPS
    /// enables transform skip and the block is small enough).
    transform_skip: bool,
    /// Reconstructed samples (prediction plus inverse-transformed residual).
    recon: Vec<u16>,
}

/// The chosen intra coding of one CTB: the signalled modes.
struct IntraCoding {
    luma_mode: u8,
    chroma_idx: u8,
}

/// Prediction source of one CU's transform tree.
#[derive(Clone, Copy)]
enum TuPred<'a> {
    /// Intra: every TU predicts itself with the CU's signalled modes.
    Intra { luma_mode: u8, chroma_mode: u8 },
    /// Intra NxN at the minimum CB: the luma mode of each 4x4 PU in z order,
    /// which forces the transform tree to split like the decoder's
    /// intra_split.
    IntraNxn { modes: [u8; 4], chroma_mode: u8 },
    /// Inter: motion compensation already produced the CU-sized prediction.
    Inter {
        cu_x: usize,
        cu_y: usize,
        /// CU size, the stride geometry of the prediction blocks.
        log2: u32,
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
    /// The split was forced by intra NxN's intra_split, so no
    /// split_transform_flag is coded for this node.
    forced_split: bool,
    /// Intra luma/chroma modes of this node, for residual scan selection
    /// (0 = diagonal for inter).
    luma_mode: u8,
    chroma_mode: u8,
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

/// Rate-only CABAC shadow for RD cost estimates.
///
/// It starts from a coder's context models and arithmetic interval at a
/// decision point and prices candidate syntax by running the real encoder
/// functions into a scratch bit writer: every bin's cost comes from the
/// actual context state through the arithmetic interval subdivision, not
/// from a constant bits-per-symbol guess. The coder itself is never touched.
struct RateProbe {
    cabac: CabacEncoder,
    ctx: [u8; HEVC_CONTEXTS],
    bw: BitWriter,
    /// `pending_cost()` of the engine the probe was created from, so
    /// [`Self::bits`] reports only what the probe spent.
    start_pending: f64,
    /// PPS `transform_skip_enabled_flag`.
    transform_skip_enabled: bool,
    /// PPS `log2_max_transform_skip_block_size`.
    log2_max_transform_skip_block_size: u32,
}

impl RateProbe {
    /// `transform_skip_max` is the PPS limit from
    /// [`Encoder::transform_skip_max_log2`], `None` when the PPS disables
    /// transform skip.
    fn new(
        cabac: &CabacEncoder,
        ctx: [u8; HEVC_CONTEXTS],
        transform_skip_max: Option<u32>,
    ) -> Self {
        let (transform_skip_enabled, log2_max_transform_skip_block_size) = match transform_skip_max
        {
            Some(max) => (true, max),
            None => (false, 0),
        };
        Self {
            cabac: cabac.clone(),
            ctx,
            bw: BitWriter::default(),
            start_pending: cabac.pending_cost(),
            transform_skip_enabled,
            log2_max_transform_skip_block_size,
        }
    }

    fn bin(&mut self, idx: usize, bin: bool) {
        self.cabac.encode_bin(&mut self.bw, &mut self.ctx[idx], bin);
    }

    /// CABAC cost of one block's residual syntax at the probe's current
    /// context state. The context models adapt exactly as in the real write.
    fn residual(&mut self, block: &CodedBlock, c_idx: usize, log2: u32, scan: ScanType) -> f64 {
        let Some(info) = block.info else {
            return 0.0;
        };
        let bw_before = self.bw.bits_written();
        let pending_before = self.cabac.pending_cost();
        coeff::encode_residual(
            &mut self.bw,
            &mut self.cabac,
            &mut self.ctx,
            &block.levels,
            &ResidualParams {
                c_idx,
                log2_trafo_size: log2,
                scan_idx: scan,
                transform_skip_enabled: self.transform_skip_enabled,
                log2_max_transform_skip_block_size: self.log2_max_transform_skip_block_size,
                transform_skip: block.transform_skip,
            },
            &info,
        );
        (self.bw.bits_written() - bw_before) as f64 + (self.cabac.pending_cost() - pending_before)
    }

    /// Fractional bits the probe has spent since it was created.
    fn bits(&self) -> f64 {
        self.bw.bits_written() as f64 + (self.cabac.pending_cost() - self.start_pending)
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

/// Slice segment header fields shared by every segment of one picture
/// (H.265 7.3.6.1).
///
/// The encoder emits independent slice segments only (the PPS keeps
/// `dependent_slice_segments_enabled_flag` 0), so every segment repeats the
/// full picture-level header: `slice_type`, the POC/RPS of a non-IDR picture,
/// the SAO flags, the reference-list overrides, the weight table, merge
/// candidates and the QP delta. Only the first flag and the segment address
/// differ between segments, so the shared part is built once and replayed.
#[derive(Clone)]
struct SliceHeaderPlan {
    /// IRAP NAL unit: `no_output_of_prior_pics_flag` follows the first flag.
    irap: bool,
    pps_id: u32,
    /// `slice_segment_address` width: `ceil(log2(PicSizeInCtbsY))`.
    addr_bits: u32,
    /// Everything from `slice_type` through `slice_qp_delta`.
    tail: BitWriter,
}

impl SliceHeaderPlan {
    /// Write one slice segment header up to (and including)
    /// `byte_alignment()`.
    fn write(&self, bw: &mut BitWriter, slice_start_rs: u32) {
        let first = slice_start_rs == 0;
        bw.put_bit(first); // first_slice_segment_in_pic_flag
        if self.irap {
            bw.put_bit(false); // no_output_of_prior_pics_flag
        }
        bw.put_ue(self.pps_id); // slice_pic_parameter_set_id
        if !first {
            // slice_segment_address, in CTB raster scan order.
            bw.put_bits(slice_start_rs, self.addr_bits);
        }
        bw.append(&self.tail);
        bw.byte_alignment();
    }
}

/// Width of `slice_segment_address`: `ceil(log2(PicSizeInCtbsY))` bits, the
/// same length the decoder reads (FFmpeg's `av_ceil_log2(ctb_width*ctb_height)`).
fn slice_addr_bits(ctb_count: u32) -> u32 {
    32 - (ctb_count.max(1) - 1).leading_zeros()
}

/// Total payload bytes of a picture's slice segments.
fn rbsp_bytes(data: &[Vec<u8>]) -> usize {
    data.iter().map(Vec::len).sum()
}

/// Prepend each slice segment's header (7.3.6.1) to its CABAC slice data
/// (7.3.8.1), producing one RBSP per segment.
fn assemble_slices(plan: &SliceHeaderPlan, starts: &[u32], data: Vec<Vec<u8>>) -> Vec<Vec<u8>> {
    debug_assert_eq!(starts.len(), data.len());
    starts
        .iter()
        .zip(data)
        .map(|(&start, data)| {
            let mut bw = BitWriter::with_capacity(16 + data.len());
            plan.write(&mut bw, start);
            let mut rbsp = bw.into_bytes();
            rbsp.extend_from_slice(&data);
            rbsp
        })
        .collect()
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
    /// First CTB (raster scan address) of each slice segment, ascending.
    /// `[0]` is always 0; one segment covers the CTB rows between two entries.
    slice_starts: Vec<u32>,
    /// SAO parameters to code and apply, `None` for the analysis pass.
    sao: Option<SaoPlan>,
    /// Intra part-mode policy.
    intra_part: IntraPart,
    /// Intra mode decision policy.
    intra_rd: IntraRd,
    /// Gather weighted-prediction statistics (analysis pass only).
    collect_weights: bool,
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
    /// Per minimum-CB coding-tree depth (decoder's `tab_ct_depth`).
    ct_depth: Vec<u8>,
    /// Maximum transform-tree depth for this picture (`max_transform_
    /// hierarchy_depth_intra`/`_inter`).
    max_tu_depth: u32,
    /// Boundary-strength calls the decoder will make while parsing this
    /// picture, in coding order: `(x, y, log2_trafo_size)`.
    tu_events: Vec<(usize, usize, u32)>,
    /// First CTB (raster scan address) of each slice segment, ascending.
    slice_starts: Vec<u32>,
    /// Raster address of the current slice segment's first CTB
    /// (`SliceAddrRs`): neighbour availability is relative to it.
    slice_start_rs: usize,
    /// Index of the current slice segment in `slice_starts`.
    slice_idx: usize,
    /// Per-CTB `SliceAddrRs` of the picture (the decoder's
    /// `tab_slice_address`), read by the deblocking boundary strengths.
    slice_addr_tab: Vec<i32>,
    /// SAO parameters to code and apply, `None` for the analysis pass.
    sao: Option<SaoPlan>,
    /// Intra part-mode policy.
    intra_part: IntraPart,
    /// Intra mode decision policy.
    intra_rd: IntraRd,
    /// Gather weighted-prediction statistics (analysis pass only).
    collect_weights: bool,
    /// Running least-squares sums per list and reference.
    weight_stats: WeightStats,
}

impl<'a> SliceCoder<'a> {
    /// `log2` of the CTB size signalled in this session's SPS.
    fn ctb_log2(&self) -> u32 {
        self.sps.log2_ctb_size
    }

    /// CTB side in luma samples.
    fn ctb_size(&self) -> usize {
        1usize << self.sps.log2_ctb_size
    }

    fn new(setup: SliceSetup<'a>, ctb_count: u32) -> Self {
        let qp = setup.qp;
        let min_pu_width = setup.params.width as usize >> setup.sps.log2_min_pu_size;
        let min_pu_height = setup.params.height as usize >> setup.sps.log2_min_pu_size;
        let min_cb_width = setup.params.width as usize >> setup.sps.log2_min_cb_size;
        let min_cb_height = setup.params.height as usize >> setup.sps.log2_min_cb_size;
        let min_tb_width = setup.sps.min_tb_width as usize;
        let min_tb_height = setup.sps.min_tb_height as usize;
        let mut coder = Self {
            params: setup.params,
            planes: setup.planes,
            qp,
            force_pcm: setup.force_pcm,
            pcm_fallback: setup.pcm_fallback,
            bw: BitWriter::with_capacity(16 + ctb_count as usize * 128),
            cabac: CabacEncoder::new(),
            ctx: [0u8; HEVC_CONTEXTS],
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
            ct_depth: vec![0u8; min_cb_width * min_cb_height],
            max_tu_depth: setup.params.tu_depth,
            tu_events: Vec::new(),
            slice_starts: setup.slice_starts,
            slice_start_rs: 0,
            slice_idx: 0,
            slice_addr_tab: vec![-1; ctb_count as usize],
            sao: setup.sao,
            intra_part: setup.intra_part,
            intra_rd: setup.intra_rd,
            collect_weights: setup.collect_weights,
            weight_stats: WeightStats::default(),
        };
        coder.init_ctx();
        coder
    }

    /// Initialise the CABAC context models for an independent slice segment
    /// (H.265 9.3.2.2): `initType = 2 - slice_type` (I -> 0, P -> 1, B -> 2)
    /// and `cabac_init_flag` 0. Every independent segment restarts from these
    /// initial states, exactly like the decoder's `ff_hevc_cabac_init`.
    fn init_ctx(&mut self) {
        let init_type = 2 - self.slice_type as usize;
        for (i, &init) in INIT_VALUES[init_type].iter().enumerate() {
            self.ctx[i] = init_context(init, self.qp);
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

    fn encode_terminate(&mut self, bin: bool) {
        self.cabac.encode_terminate(&mut self.bw, bin);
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

    /// Squared error of the whole reconstruction against the source.
    fn picture_sse(&self) -> u64 {
        let stride = self.params.width as usize;
        let cstride = stride / 2;
        let w = stride;
        let h = self.params.height as usize;
        let mut sse = plane_sse(
            &self.planes.luma,
            stride,
            &self.pic.planes[0],
            self.pic.widths[0],
            0,
            0,
            w,
            h,
        );
        for (c, src) in [(1usize, &self.planes.cb), (2, &self.planes.cr)] {
            sse += plane_sse(
                src,
                cstride,
                &self.pic.planes[c],
                self.pic.widths[c],
                0,
                0,
                w / 2,
                h / 2,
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

    /// Start a slice segment at raster CTB `rs`: open a fresh bit writer,
    /// restart the arithmetic coder and re-initialise the context models
    /// (independent segment).
    fn begin_slice(&mut self, rs: usize) {
        self.slice_start_rs = rs;
        self.bw = BitWriter::with_capacity(64 + self.params.ctb_width as usize * 128);
        self.cabac = CabacEncoder::new();
        self.init_ctx();
    }

    /// Code the picture's slice data and return the CABAC bytes of each slice
    /// segment (the caller prepends each segment header and wraps it in a NAL
    /// unit).
    ///
    /// One independent slice segment starts at every entry of `slice_starts`.
    /// A segment ends with `end_of_slice_segment_flag = 1` (the terminate-1
    /// flush), the CABAC engine is byte-aligned and closed, and the next
    /// segment begins with its own arithmetic coder and initial context
    /// states.
    fn encode_picture(&mut self) -> Vec<Vec<u8>> {
        let ctb_count = self.params.ctb_width * self.params.ctb_height;
        let ctb_size = self.ctb_size();
        let mut ends: Vec<u32> = self.slice_starts[1..].to_vec();
        ends.push(ctb_count);
        let mut out = Vec::with_capacity(self.slice_starts.len());
        self.slice_idx = 0;
        self.begin_slice(0);
        for ctb in 0..ctb_count {
            let ctb_x = ctb % self.params.ctb_width;
            let ctb_y = ctb / self.params.ctb_width;
            let x0 = ctb_x as usize * ctb_size;
            let y0 = ctb_y as usize * ctb_size;
            self.slice_addr_tab[ctb as usize] = self.slice_start_rs as i32;
            let flags = self.ctb_flags(ctb_x as i32, ctb_y as i32);
            self.write_sao_params(ctb as usize, flags.ctb_left_flag, flags.ctb_up_flag);
            self.encode_ctb(x0, y0);
            let slice_end = ctb + 1 == ends[self.slice_idx];
            self.encode_terminate(slice_end);
            if slice_end {
                // rbsp_slice_segment_trailing_bits(): the terminate-1 flush
                // already wrote the stop bit; only alignment zeros remain.
                self.bw.byte_align_zero();
                out.push(std::mem::take(&mut self.bw).into_bytes());
                self.slice_idx += 1;
                if self.slice_idx < self.slice_starts.len() {
                    let next = self.slice_starts[self.slice_idx] as usize;
                    self.begin_slice(next);
                }
            }
        }
        if !self.sh.disable_deblocking_filter_flag || self.sao.is_some() {
            self.apply_filters();
        }
        out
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
        dpic.tab_slice_address.copy_from_slice(&self.slice_addr_tab);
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
            if self.params.deblock_search {
                let (beta, tc) = self.pick_deblock_offsets(&mut dpic);
                self.sh.beta_offset = beta;
                self.sh.tc_offset = tc;
                dpic.deblock_beta.fill(beta);
                dpic.deblock_tc.fill(tc);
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

    /// The deblocking offsets chosen for this picture (already doubled, the
    /// units the slice header signals in div2).
    fn deblock_offsets(&self) -> (i32, i32) {
        (self.sh.beta_offset, self.sh.tc_offset)
    }

    /// Pick the deblocking offset pair of this picture: run the real filter
    /// with every candidate pair over the coded reconstruction and keep the
    /// SSD-minimal one.
    ///
    /// Boundary strengths come from the coded picture, so intra, residual and
    /// motion edges all weigh in. The pair is signalled in this picture's
    /// slice header (the offsets are syntax, not a coding decision: the slice
    /// data does not depend on them).
    fn pick_deblock_offsets(&self, pic: &mut HevcPicture) -> (i32, i32) {
        let mut sps = self.sps.clone();
        // Measure the deblocked samples only; SAO is decided afterwards.
        sps.sao_enabled = false;
        let saved = pic.planes.clone();
        let mut best = self.deblock_offsets();
        let mut best_sse = self.deblocked_sse(pic, &sps, best);
        pic.planes.clone_from(&saved);
        for beta_div2 in -DEBLOCK_SEARCH_RANGE..=DEBLOCK_SEARCH_RANGE {
            for tc_div2 in -DEBLOCK_SEARCH_RANGE..=DEBLOCK_SEARCH_RANGE {
                let cand = (2 * beta_div2, 2 * tc_div2);
                if cand == best {
                    continue;
                }
                let sse = self.deblocked_sse(pic, &sps, cand);
                pic.planes.clone_from(&saved);
                if sse < best_sse {
                    best_sse = sse;
                    best = cand;
                }
            }
        }
        best
    }

    /// Squared error of the source against `pic` deblocked with `offsets`.
    /// Leaves `pic`'s samples filtered; the caller restores them.
    fn deblocked_sse(&self, pic: &mut HevcPicture, sps: &Sps, offsets: (i32, i32)) -> u64 {
        pic.deblock_beta.fill(offsets.0);
        pic.deblock_tc.fill(offsets.1);
        filter_picture(pic, sps, self.pps, &self.rpl)
            .expect("valid deblock parameters for this picture");
        let luma_stride = self.params.width as usize;
        let mut sse = 0u64;
        for c in 0..3 {
            let (pw, ph) = pic.plane_size[c];
            let stride = if c == 0 { luma_stride } else { luma_stride / 2 };
            let src = match c {
                0 => &self.planes.luma,
                1 => &self.planes.cb,
                _ => &self.planes.cr,
            };
            for y in 0..ph {
                let s = &src[y * stride..][..pw];
                let d = &pic.planes[c][(y + HEVC_PAD) * pic.stride[c] + HEVC_PAD..][..pw];
                for (&a, &b) in s.iter().zip(d) {
                    let e = i32::from(a) - i32::from(b);
                    sse += (e * e) as u64;
                }
            }
        }
        sse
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
        let ctb = self.ctb_size();
        let chroma_ctb = ctb / 2;
        // SAO is an in-loop filter, so its distortion reduction also carries
        // into the reference pictures of later frames; the picture lambda
        // (calibrated on residual coding) under-weights it. The 0.5 scale was
        // measured over 3 clips x 4 QPs: -2.3% mean BD-rate (0.35 and 0.25 are
        // within noise of it, 1.25 and 1.5 lose 0.5-1.7%).
        let lambda2 = self.lambda2() * self.params.sao_lambda_scale;
        let mut plan = vec![SaoParams::default(); ctb_width * ctb_height];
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
                let luma = region(0, x0, y0, ctb);
                let cb = region(1, x0 / 2, y0 / 2, chroma_ctb);
                let cr = region(2, x0 / 2, y0 / 2, chroma_ctb);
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

    /// One coding tree block: forced PCM, or the recursive coding quadtree.
    fn encode_ctb(&mut self, x0: usize, y0: usize) {
        let log2 = self.ctb_log2();
        if self.slice_type == SliceType::I && (self.force_pcm || self.qp <= 0) {
            self.encode_pcm(x0, y0);
            self.set_ct_depth(x0, y0, log2, 0);
            self.tu_events.push((x0, y0, log2));
            return;
        }
        self.encode_coding_tree(x0, y0, log2, 0);
    }

    /// Recursive coding quadtree (H.265 7.3.8.4) with a rate-distortion choice
    /// at every depth: code the whole CU, or split it into four children.
    /// Both alternatives are encoded on a scratch copy of the full parse state
    /// (CABAC engine and contexts, bits, reconstruction and neighbour maps),
    /// so their costs are exact and the loser is discarded.
    fn encode_coding_tree(&mut self, x0: usize, y0: usize, log2: u32, depth: u32) {
        if log2 == self.sps.log2_min_cb_size {
            self.encode_cu(x0, y0, log2, depth);
            return;
        }
        // split_cu_flag context (8.4.3): whether the left/above minimum CB
        // belongs to a deeper coding tree than this node. A slice boundary
        // makes those neighbours unavailable, exactly like the decoder's
        // `hls_coding_quadtree` gating on the CTB flags.
        let ctb_size = self.ctb_size();
        let flags = self.ctb_flags((x0 / ctb_size) as i32, (y0 / ctb_size) as i32);
        let x0b = x0 & (ctb_size - 1);
        let y0b = y0 & (ctb_size - 1);
        let left_deeper = (flags.ctb_left_flag || x0b != 0)
            && u32::from(self.ct_depth_at(x0 as isize - 1, y0 as isize)) > depth;
        let above_deeper = (flags.ctb_up_flag || y0b != 0)
            && u32::from(self.ct_depth_at(x0 as isize, y0 as isize - 1)) > depth;
        let split_ctx =
            ctx::SPLIT_CODING_UNIT_FLAG_OFFSET + left_deeper as usize + above_deeper as usize;
        // The intra prediction and DSP kernels top out at 32x32, so a 64x64
        // node is always split (the split flag is still explicit).
        let must_split = log2 > MAX_CU_LOG2;
        // A search-depth cap codes the whole CU: the split flag is still
        // present above the minimum CB size, just always 0.
        if must_split || depth >= self.params.max_cu_depth {
            self.encode_bin(split_ctx, must_split);
            if must_split {
                let half = (1usize << log2) >> 1;
                for (dx, dy) in [(0, 0), (half, 0), (0, half), (half, half)] {
                    self.encode_coding_tree(x0 + dx, y0 + dy, log2 - 1, depth + 1);
                }
            } else {
                self.encode_cu(x0, y0, log2, depth);
            }
            return;
        }
        let lambda2 = self.lambda2();

        // Alternative 1: the whole CU.
        let saved = self.clone();
        let rate0 = self.rate_state();
        self.encode_bin(split_ctx, false);
        self.encode_cu(x0, y0, log2, depth);
        let cost_whole = self.cu_sse(x0, y0, log2) as f64 + lambda2 * self.rate_delta(rate0);
        let state_whole = self.clone();

        // Alternative 2: split into four children coded in z-order.
        *self = saved;
        let rate0 = self.rate_state();
        self.encode_bin(split_ctx, true);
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
    /// after it (coding-tree depth and boundary-strength events).
    fn encode_cu(&mut self, x0: usize, y0: usize, log2: u32, depth: u32) {
        if self.slice_type == SliceType::I {
            self.encode_cu_i(x0, y0, log2);
        } else {
            self.encode_cu_inter(x0, y0, log2, depth);
        }
        self.set_ct_depth(x0, y0, log2, depth as u8);
    }

    /// One intra coding unit.
    fn encode_cu_i(&mut self, x0: usize, y0: usize, log2: u32) {
        if log2 == self.sps.log2_min_cb_size {
            self.encode_intra_min_cb(x0, y0, log2);
            return;
        }
        let (luma_mode, luma) = self.choose_luma(x0, y0, log2);
        let (chroma_idx, cb, cr) = self.choose_chroma(x0, y0, log2, luma_mode);
        // I_PCM fallback: 3072 raw sample bits (8 bits per sample) against the
        // residual's distortion and rate, at the picture's `lambda^2`
        // (`rd_lambda2`).
        if log2 == self.ctb_log2() && self.pcm_fallback && self.prefer_pcm(x0, y0, &luma, &cb, &cr)
        {
            self.encode_pcm(x0, y0);
            self.tu_events.push((x0, y0, log2));
            return;
        }

        // coding_unit(): above the minimum CB size intra part_mode is inferred
        // to PART_2Nx2N, so only pcm_flag follows.
        if log2 == self.ctb_log2() {
            self.encode_terminate(false);
        }

        self.encode_intra_body(
            x0,
            y0,
            log2,
            IntraCoding {
                luma_mode,
                chroma_idx,
            },
        );
    }

    /// The intra CU payload after `part_mode`/`pcm_flag`.
    fn encode_intra_body(&mut self, x0: usize, y0: usize, log2: u32, coding: IntraCoding) {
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
        let plan = self.plan_tu(x0, y0, log2, 0, &pred, (false, false));
        self.write_tu(&plan, 0, (false, false), false);
        intra::update_ipm(
            &mut self.ipm,
            self.min_pu_width,
            self.sps.log2_min_pu_size,
            x0,
            y0,
            log2,
            luma_mode,
        );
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

    /// One intra 2Nx2N CU at the minimum CB size: part_mode bin 1, then the
    /// usual mode decision and transform tree.
    fn encode_intra_2nx2n_part(&mut self, x0: usize, y0: usize, log2: u32) {
        let (luma_mode, _) = self.choose_luma(x0, y0, log2);
        let (chroma_idx, _, _) = self.choose_chroma(x0, y0, log2, luma_mode);
        self.encode_bin(ctx::PART_MODE_OFFSET, true);
        self.encode_intra_body(
            x0,
            y0,
            log2,
            IntraCoding {
                luma_mode,
                chroma_idx,
            },
        );
    }

    /// One intra NxN CU (8.4.1), only possible at the minimum CB size: four
    /// 4x4 luma PUs with their own modes and a 4x4 chroma transform block per
    /// plane. The transform tree is the decoder's intra_split shape (forced
    /// in `plan_tu`), with the chroma residual coded at the last luma TU.
    fn encode_intra_nxn(&mut self, x0: usize, y0: usize, log2: u32) {
        debug_assert_eq!(log2, self.sps.log2_min_cb_size);
        self.encode_bin(ctx::PART_MODE_OFFSET, false);
        let pu_log2 = log2 - 1;
        let pu = 1usize << pu_log2;
        let offsets = [(0usize, 0usize), (pu, 0), (0, pu), (pu, pu)];

        // Luma PUs in z order. Each mode is chosen against the neighbours
        // reconstructed so far and the mode map is updated per PU, exactly
        // like the decoder's luma_intra_pred_mode(); the picture is rolled
        // back afterwards because the transform-tree planner re-predicts the
        // children itself.
        let pic_before = self.pic.clone();
        let mut modes = [0u8; 4];
        let mut cands = [[0u8; 3]; 4];
        for (k, &(dx, dy)) in offsets.iter().enumerate() {
            let (px, py) = (x0 + dx, y0 + dy);
            let (up, left) = self.pu_neighbour_avail(px, py);
            cands[k] = intra::mpm_candidates(
                &self.ipm,
                self.min_pu_width,
                self.sps.log2_min_pu_size,
                self.sps.log2_ctb_size,
                px,
                py,
                up,
                left,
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
        }
        self.pic = pic_before;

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
        // (8.4.1.2.1).
        let (chroma_idx, _, _) = self.choose_chroma(x0, y0, log2, modes[0]);
        let chroma_mode = intra::chroma_mode_from_idx(modes[0], chroma_idx);
        self.encode_chroma_mode(chroma_idx);

        let pred = TuPred::IntraNxn { modes, chroma_mode };
        let plan = self.plan_tu(x0, y0, log2, 0, &pred, (false, false));
        self.write_tu(&plan, 0, (false, false), false);
    }

    /// One inter coding tree block (P or B slice): intra or inter, chosen by
    /// RD cost, and for inter the merge/AMVP and prediction-direction choice
    /// as well.
    fn encode_cu_inter(&mut self, x0: usize, y0: usize, log2: u32, ct_depth: u32) {
        let ctb_size = self.ctb_size();
        let ctb_log2 = self.ctb_log2();
        let x_ctb = (x0 / ctb_size) as i32;
        let y_ctb = (y0 / ctb_size) as i32;
        let flags = self.ctb_flags(x_ctb, y_ctb);
        let size = 1usize << log2;
        let na = set_neighbour_available(
            x0 as i32,
            y0 as i32,
            size as i32,
            size as i32,
            ctb_log2,
            flags,
        );
        let x_cb = x0 >> self.sps.log2_min_cb_size;
        let y_cb = y0 >> self.sps.log2_min_cb_size;
        let left_avail = flags.ctb_left_flag || (x0 & (ctb_size - 1)) != 0;
        let up_avail = flags.ctb_up_flag || (y0 & (ctb_size - 1)) != 0;
        let left_skip = left_avail && self.skip_at(x_cb, y_cb, -1, 0);
        let above_skip = up_avail && self.skip_at(x_cb, y_cb, 0, -1);
        let skip_inc = left_skip as usize + above_skip as usize;

        let stride = self.params.width as usize;
        let cstride = stride / 2;
        let csize = size >> 1;
        let block = Block::new(x0, y0, size, size);
        let b_slice = self.slice_type == SliceType::B;
        let nb_lists = if b_slice { 2 } else { 1 };

        // Intra candidate.
        let (luma_mode, luma_i) = self.choose_luma(x0, y0, log2);
        let (chroma_idx, cb_i, cr_i) = self.choose_chroma(x0, y0, log2, luma_mode);
        let intra_sse = intra::sse(
            &self.planes.luma[y0 * stride + x0..],
            stride,
            &luma_i.recon,
            size,
        ) + intra::sse(
            &self.planes.cb[(y0 / 2) * cstride + x0 / 2..],
            cstride,
            &cb_i.recon,
            csize,
        ) + intra::sse(
            &self.planes.cr[(y0 / 2) * cstride + x0 / 2..],
            cstride,
            &cr_i.recon,
            csize,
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
                let field =
                    inter::merge_candidate(&mvc, x0 as i32, y0 as i32, size as i32, log2, idx);
                if field.pred_flag.is_intra() {
                    continue;
                }
                let Some(pred) = inter::mc_predict_field(
                    self.field_refs(field),
                    field,
                    block,
                    self.sh.pred_weight_table.as_ref(),
                ) else {
                    continue;
                };
                if field.pred_flag.has_l0() {
                    merge_mvs[0].push(field.mv[0]);
                }
                if field.pred_flag.has_l1() {
                    merge_mvs[1].push(field.mv[1]);
                }
                let sse = self.pred_sse(&pred, x0, y0, log2);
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
                let mut mv = inter::motion_estimate(
                    src_luma,
                    stride,
                    reference,
                    &merge_mvs[list],
                    block,
                    self.params.me_subpel,
                );
                // Weighted trials re-run the fractional refinement under
                // the weight table: the search above minimises unweighted
                // SSD, whose optimum shifts when the coded prediction is
                // scaled and offset. Only the quarter-pel neighbourhood is
                // re-scored; the explicit RD evaluation below still has
                // the final word on mode and reference choice.
                if let Some(table) = &self.sh.pred_weight_table {
                    let weighted_ssd = |mv: Mv| -> Option<u64> {
                        let mut field = MvField {
                            pred_flag: if list == L0 {
                                PredFlag::L0
                            } else {
                                PredFlag::L1
                            },
                            ..Default::default()
                        };
                        field.ref_idx[list] = ri as i8;
                        field.mv[list] = mv;
                        let refs = self.field_refs(field);
                        inter::mc_predict_field(refs, field, block, Some(table))
                            .map(|pred| intra::sse(src_luma, stride, &pred.luma, size))
                    };
                    if let Some(mut best) = weighted_ssd(mv) {
                        for (dx, dy) in [
                            (1i16, 0i16),
                            (-1, 0),
                            (0, 1),
                            (0, -1),
                            (1, 1),
                            (1, -1),
                            (-1, 1),
                            (-1, -1),
                        ] {
                            let cand = Mv {
                                x: mv.x.wrapping_add(dx),
                                y: mv.y.wrapping_add(dy),
                            };
                            if let Some(ssd) = weighted_ssd(cand)
                                && ssd < best
                            {
                                best = ssd;
                                mv = cand;
                            }
                        }
                    }
                }
                // The analysis pass also fits the weighted-prediction model
                // on this reference's actual MC prediction, whatever mode the
                // CTB ends up choosing: a fade can make intra win everywhere
                // while the inter prediction is still the best weight source.
                let weighted = if self.collect_weights {
                    let mut field = MvField {
                        pred_flag: if list == L0 {
                            PredFlag::L0
                        } else {
                            PredFlag::L1
                        },
                        ..Default::default()
                    };
                    field.ref_idx[list] = ri as i8;
                    field.mv[list] = mv;
                    let pred = {
                        let refs = self.field_refs(field);
                        inter::mc_predict_field(refs, field, block, None)
                    };
                    if let Some(pred) = &pred {
                        accumulate_weight_stats(
                            &mut self.weight_stats,
                            self.planes,
                            stride,
                            list,
                            ri as i8,
                            pred,
                            x0,
                            y0,
                            log2,
                        );
                    }
                    pred.map(|p| p.luma)
                } else {
                    None
                };
                let luma = weighted.unwrap_or_else(|| inter::mc_predict_luma(reference, mv, block));
                let ssd = intra::sse(src_luma, stride, &luma, size);
                ref_cands[list].push((ri as u32, mv, ssd));
            }
            ref_cands[list].sort_unstable_by_key(|&(_, _, ssd)| ssd);
            ref_cands[list].truncate(self.params.max_refs as usize);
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
                let Some(pred) = inter::mc_predict_field(
                    self.field_refs(field),
                    field,
                    block,
                    self.sh.pred_weight_table.as_ref(),
                ) else {
                    return;
                };
                let sse = self.pred_sse(&pred, x0, y0, log2);
                // P slices have one list, so the reference choice can afford
                // the real thing: quantise the residual and use its coded
                // distortion and rate. A farther reference that predicts
                // better but codes worse is then not chosen. B keeps the
                // prediction proxy (its ref/ref pairs are evaluated many
                // times).
                let cost = if b_slice {
                    sse as f64 + lambda2 * f64::from(bits)
                } else {
                    let qp_c = chroma_qp(self.qp);
                    let luma = code_block(
                        src_luma,
                        stride,
                        &pred.luma,
                        log2,
                        self.qp,
                        ScanType::Diag,
                        false,
                        self.transform_skip_max_log2(),
                    );
                    let cb = code_block(
                        &self.planes.cb[(y0 / 2) * cstride + x0 / 2..],
                        cstride,
                        &pred.cb,
                        log2 - 1,
                        qp_c,
                        ScanType::Diag,
                        false,
                        self.transform_skip_max_log2(),
                    );
                    let cr = code_block(
                        &self.planes.cr[(y0 / 2) * cstride + x0 / 2..],
                        cstride,
                        &pred.cr,
                        log2 - 1,
                        qp_c,
                        ScanType::Diag,
                        false,
                        self.transform_skip_max_log2(),
                    );
                    let dist = intra::sse(
                        &self.planes.luma[y0 * stride + x0..],
                        stride,
                        &luma.recon,
                        size,
                    ) + intra::sse(
                        &self.planes.cb[(y0 / 2) * cstride + x0 / 2..],
                        cstride,
                        &cb.recon,
                        size / 2,
                    ) + intra::sse(
                        &self.planes.cr[(y0 / 2) * cstride + x0 / 2..],
                        cstride,
                        &cr.recon,
                        size / 2,
                    );
                    let nz = nonzero(&luma) + nonzero(&cb) + nonzero(&cr);
                    dist as f64 + lambda2 * (f64::from(bits) + 2.0 * nz as f64)
                };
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
            log2,
            self.qp,
            ScanType::Diag,
            false,
            self.transform_skip_max_log2(),
        );
        let cb = code_block(
            &self.planes.cb[(y0 / 2) * cstride + x0 / 2..],
            cstride,
            &pred.cb,
            log2 - 1,
            qp_c,
            ScanType::Diag,
            false,
            self.transform_skip_max_log2(),
        );
        let cr = code_block(
            &self.planes.cr[(y0 / 2) * cstride + x0 / 2..],
            cstride,
            &pred.cr,
            log2 - 1,
            qp_c,
            ScanType::Diag,
            false,
            self.transform_skip_max_log2(),
        );
        let all_zero = luma.info.is_none() && cb.info.is_none() && cr.info.is_none();
        let inter_nz = nonzero(&luma) + nonzero(&cb) + nonzero(&cr);
        // A merge 2Nx2N CU with no residual is coded as a skip CU, which has
        // no transform tree at all, so its reconstruction is the prediction.
        let skip = use_merge && all_zero;
        // The intra candidate is priced with its reconstruction SSE, so the
        // inter candidate is too: the prediction-only SSE ignores the residual
        // that is actually coded and already reconstructed above.
        let inter_dist = if skip {
            pred_sse
        } else {
            intra::sse(src_luma, stride, &luma.recon, size)
                + intra::sse(
                    &self.planes.cb[(y0 / 2) * cstride + x0 / 2..],
                    cstride,
                    &cb.recon,
                    csize,
                )
                + intra::sse(
                    &self.planes.cr[(y0 / 2) * cstride + x0 / 2..],
                    cstride,
                    &cr.recon,
                    csize,
                )
        };
        let inter_cost = if skip {
            inter_dist as f64 + lambda2 * (3.0 + merge_idx as f64)
        } else {
            inter_dist as f64 + lambda2 * (8.0 + pred_bits + 2.0 * inter_nz as f64)
        };

        if inter_cost < intra_cost {
            let pred_tu = TuPred::Inter {
                cu_x: x0,
                cu_y: y0,
                log2,
                luma: &pred.luma,
                cb: &pred.cb,
                cr: &pred.cr,
            };
            let plan = self.plan_tu(x0, y0, log2, 0, &pred_tu, (false, false));
            let all_zero = plan.all_zero();
            let skip = use_merge && all_zero;
            self.encode_bin(ctx::SKIP_FLAG_OFFSET + skip_inc, skip);
            if skip {
                self.encode_merge_idx(merge_idx);
                self.store_inter(x0, y0, log2, &pred.luma, &pred.cb, &pred.cr);
                self.tu_events.push((x0, y0, log2));
            } else {
                self.encode_bin(ctx::PRED_MODE_FLAG_OFFSET, false);
                self.encode_bin(ctx::PART_MODE_OFFSET, true);
                self.encode_bin(ctx::MERGE_FLAG_OFFSET, use_merge);
                if use_merge {
                    self.encode_merge_idx(merge_idx);
                } else {
                    if b_slice {
                        self.encode_inter_pred_idc(explicit.ip, ct_depth);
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
                    self.write_tu(&plan, 0, (false, false), true);
                } else {
                    self.tu_events.push((x0, y0, log2));
                }
                // The planner left the exact per-TU reconstruction in the
                // picture; only the intra mode map still needs the decoder's
                // inter defaults.
                self.reset_ipm(x0, y0, log2);
            }
            self.store_mvf(x0, y0, log2, field);
            self.set_skip(x0, y0, log2, skip);
        } else {
            self.encode_bin(ctx::SKIP_FLAG_OFFSET + skip_inc, false);
            self.encode_bin(ctx::PRED_MODE_FLAG_OFFSET, true);
            if log2 == self.sps.log2_min_cb_size {
                self.encode_intra_min_cb(x0, y0, log2);
            } else {
                if log2 == self.ctb_log2() {
                    self.encode_terminate(false); // pcm_flag
                }
                self.encode_intra_body(
                    x0,
                    y0,
                    log2,
                    IntraCoding {
                        luma_mode,
                        chroma_idx,
                    },
                );
            }
            self.set_skip(x0, y0, log2, false);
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

    /// inter_pred_idc for a 2Nx2N PU at coding-tree depth `ct_depth` (the
    /// first bin's context is indexed by it).
    fn encode_inter_pred_idc(&mut self, ip: InterPredIdc, ct_depth: u32) {
        match ip {
            InterPredIdc::PredBi => {
                self.encode_bin(ctx::INTER_PRED_IDC_OFFSET + ct_depth as usize, true);
            }
            InterPredIdc::PredL0 | InterPredIdc::PredL1 => {
                self.encode_bin(ctx::INTER_PRED_IDC_OFFSET + ct_depth as usize, false);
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

    /// Whether the left/above neighbours of the PU at `(x0, y0)` are
    /// available for intra mode prediction (MPM derivation): the CTB flags
    /// plus the position inside the CTB, mirroring the decoder's
    /// `luma_intra_pred_mode`. Returns `(up, left)`.
    fn pu_neighbour_avail(&self, x0: usize, y0: usize) -> (bool, bool) {
        let flags = self.na_flags(x0, y0);
        let mask = self.ctb_size() - 1;
        (
            flags.ctb_up_flag || (y0 & mask) != 0,
            flags.ctb_left_flag || (x0 & mask) != 0,
        )
    }

    /// CTB neighbour flags of the CTB containing `(x0, y0)`.
    fn na_flags(&self, x0: usize, y0: usize) -> NeighbourCtbFlags {
        let ctb = self.ctb_size();
        self.ctb_flags((x0 / ctb) as i32, (y0 / ctb) as i32)
    }

    /// The CTB neighbour flags for the current picture and slice segment
    /// (mirror of the decoder's `hls_decode_neighbour`): the left/above
    /// neighbours are unavailable at a slice boundary, exactly as the
    /// decoder derives them from `CtbAddrRs - SliceAddrRs`.
    fn ctb_flags(&self, x_ctb: i32, y_ctb: i32) -> NeighbourCtbFlags {
        let ctb_width = self.params.ctb_width as i32;
        let rs = y_ctb * ctb_width + x_ctb;
        let rs_in_slice = rs - self.slice_start_rs as i32;
        NeighbourCtbFlags {
            ctb_left_flag: x_ctb > 0 && rs_in_slice > 0,
            ctb_up_flag: y_ctb > 0 && rs_in_slice >= ctb_width,
            ctb_up_right_flag: y_ctb > 0 && rs_in_slice + 1 >= ctb_width,
            ctb_up_left_flag: x_ctb > 0 && y_ctb > 0 && rs_in_slice > ctb_width,
            end_of_tiles_x: self.params.width as i32,
            end_of_tiles_y: ((y_ctb + 1) * self.ctb_size() as i32).min(self.params.height as i32),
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

    /// Store a motion field for every minimum-PU entry of one CU.
    fn store_mvf(&mut self, x0: usize, y0: usize, log2: u32, field: MvField) {
        let min_pu = self.sps.log2_min_pu_size;
        let n = (1usize << log2) >> min_pu;
        let x_pu = x0 >> min_pu;
        let y_pu = y0 >> min_pu;
        for j in 0..n {
            for i in 0..n {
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
        self.reset_ipm(x0, y0, log2);
    }

    /// Reset the intra mode map over one CU to DC (the decoder's
    /// `intra_defaults` after an inter/skip CU).
    fn reset_ipm(&mut self, x0: usize, y0: usize, log2: u32) {
        let min_pu = self.sps.log2_min_pu_size;
        let n = (1usize << log2) >> min_pu;
        for j in 0..n {
            for i in 0..n {
                let idx = ((y0 >> min_pu) + j) * self.min_pu_width + (x0 >> min_pu) + i;
                if let Some(v) = self.ipm.get_mut(idx) {
                    *v = 1;
                }
            }
        }
    }

    fn pred_sse(&self, pred: &PredBlock, x0: usize, y0: usize, log2: u32) -> u64 {
        let stride = self.params.width as usize;
        let cstride = stride / 2;
        let size = 1usize << log2;
        let csize = size >> 1;
        intra::sse(
            &self.planes.luma[y0 * stride + x0..],
            stride,
            &pred.luma,
            size,
        ) + intra::sse(
            &self.planes.cb[(y0 / 2) * cstride + x0 / 2..],
            cstride,
            &pred.cb,
            csize,
        ) + intra::sse(
            &self.planes.cr[(y0 / 2) * cstride + x0 / 2..],
            cstride,
            &pred.cr,
            csize,
        )
    }

    /// `lambda^2` used by the rate-distortion decisions.
    fn lambda2(&self) -> f64 {
        rd_lambda2(self.qp)
    }

    /// Largest transform block (as `log2`) that codes the transform_skip_flag,
    /// when the PPS enables transform skip.
    fn transform_skip_max_log2(&self) -> Option<u32> {
        self.pps
            .transform_skip_enabled_flag
            .then_some(self.pps.log2_max_transform_skip_block_size)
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
        let ctb = self.ctb_size();
        let chroma_ctb = ctb / 2;
        let mut sse = intra::sse(
            &self.planes.luma[y0 * stride + x0..],
            stride,
            &luma.recon,
            ctb,
        ) + intra::sse(&self.planes.cb[c..], cstride, &cb.recon, chroma_ctb)
            + intra::sse(&self.planes.cr[c..], cstride, &cr.recon, chroma_ctb);
        sse = sse.max(1);
        let nz = |b: &CodedBlock| b.levels.iter().filter(|&&v| v != 0).count() as u64;
        let bits = 24 + 2 * (nz(luma) + nz(cb) + nz(cr));
        let lambda2 = rd_lambda2(self.qp);
        // 8-bit samples of a 4:2:0 CTB (luma plus two half-size chroma
        // planes) plus the pcm_alignment_zero_bit run.
        let samples = (ctb * ctb * 3 / 2) as f64;
        let pcm_cost = lambda2 * (8.0 * samples + 16.0);
        let intra_cost = sse as f64 + lambda2 * bits as f64;
        pcm_cost < intra_cost
    }

    /// I_PCM fallback (H.265 7.3.8.7): no prediction, no transform.
    fn encode_pcm(&mut self, x0: usize, y0: usize) {
        let ctb = self.ctb_size();
        let chroma_ctb = ctb / 2;
        self.encode_bin(ctx::PART_MODE_OFFSET, true);
        self.encode_terminate(true);
        self.bw.byte_align_zero();
        self.put_pcm_samples(x0, y0);
        // The decoder derives boundary strengths for the PCM CU in
        // hls_pcm_sample() (hls_transform_tree never runs for it).
        self.tu_events.push((x0, y0, self.ctb_log2()));
        // The PCM samples were raw bytes; re-arm the engine.
        self.cabac = CabacEncoder::new();
        // hls_pcm_sample(): the CU's samples are the source; the mode map is
        // reset to DC by intra_defaults().
        let luma_stride = self.params.width as usize;
        let chroma_stride = luma_stride / 2;
        for y in 0..ctb {
            for x in 0..ctb {
                let v = self.planes.luma[(y0 + y) * luma_stride + x0 + x];
                self.pic.set_sample(0, x0 + x, y0 + y, u16::from(v));
            }
        }
        for (c_idx, plane) in [(1usize, &self.planes.cb), (2usize, &self.planes.cr)] {
            for y in 0..chroma_ctb {
                for x in 0..chroma_ctb {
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
            for y in 0..ctb {
                for x in 0..ctb {
                    let px = (x0 + x) >> log2_min_pu;
                    let py = (y0 + y) >> log2_min_pu;
                    if let Some(v) = self.is_pcm.get_mut(py * self.min_pu_width + px) {
                        *v = 1;
                    }
                }
            }
        }
        let min_pu = self.sps.log2_min_pu_size;
        let n = ctb >> min_pu;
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
        let ctb = self.ctb_size();
        let chroma_ctb = ctb / 2;
        let luma_stride = self.params.width as usize;
        let chroma_stride = luma_stride / 2;
        for y in 0..ctb {
            let row = (y0 + y) * luma_stride + x0;
            for &sample in &self.planes.luma[row..row + ctb] {
                self.bw.put_bits(u32::from(sample), 8);
            }
        }
        for plane in [&self.planes.cb, &self.planes.cr] {
            for y in 0..chroma_ctb {
                let row = (y0 / 2 + y) * chroma_stride + x0 / 2;
                for &sample in &plane[row..row + chroma_ctb] {
                    self.bw.put_bits(u32::from(sample), 8);
                }
            }
        }
    }

    /// Pick the luma mode by the configured [`IntraRd`] policy.
    fn choose_luma(&self, x0: usize, y0: usize, log2: u32) -> (u8, CodedBlock) {
        match self.intra_rd {
            IntraRd::SadRefine => self.choose_luma_sad(x0, y0, log2),
            IntraRd::RdRefine => self.choose_luma_refine(x0, y0, log2, false),
            IntraRd::MpmRdRefine | IntraRd::MpmRdChroma => {
                self.choose_luma_refine(x0, y0, log2, true)
            }
            IntraRd::Full => self.choose_luma_rd(x0, y0, log2),
        }
    }

    /// SAD shortlist (plus the MPM candidates when `include_mpm`) scored by
    /// exact rate-distortion cost instead of pure squared error.
    fn choose_luma_refine(
        &self,
        x0: usize,
        y0: usize,
        log2: u32,
        include_mpm: bool,
    ) -> (u8, CodedBlock) {
        let stride = self.params.width as usize;
        let size = 1usize << log2;
        let flags = self.na_flags(x0, y0);
        let src = &self.planes.luma[y0 * stride + x0..];
        let mut shortlist: [(u32, u8); 4] = [(u32::MAX, 0); 4];
        for mode in 0..35u8 {
            let pred = intra::predict_tu(&self.pic, self.geo, flags, 0, x0, y0, log2, mode);
            let score = intra::sad(src, stride, &pred, size);
            let slot = shortlist
                .iter()
                .position(|&(s, _)| score < s)
                .unwrap_or(shortlist.len() - 1);
            if score < shortlist[slot].0 {
                for k in (slot + 1..shortlist.len()).rev() {
                    shortlist[k] = shortlist[k - 1];
                }
                shortlist[slot] = (score, mode);
            }
        }
        let mpm = intra::mpm_candidates(
            &self.ipm,
            self.min_pu_width,
            self.sps.log2_min_pu_size,
            self.sps.log2_ctb_size,
            x0,
            y0,
            y0 > 0,
            x0 > 0,
        );
        let mut modes: Vec<u8> = Vec::with_capacity(7);
        for &(_, m) in &shortlist {
            if !modes.contains(&m) {
                modes.push(m);
            }
        }
        if include_mpm {
            for m in mpm {
                if !modes.contains(&m) {
                    modes.push(m);
                }
            }
        }
        let lambda2 = self.lambda2();
        let mut best: Option<(f64, u8, CodedBlock)> = None;
        for mode in modes {
            let block = self.code_luma_block(x0, y0, log2, mode);
            let dist = intra::sse(src, stride, &block.recon, size) as f64;
            let bits = self.luma_mode_cost(mode, mpm) + Self::block_bits(&block, 1.5);
            let cost = dist + lambda2 * bits;
            if best.as_ref().is_none_or(|&(c, _, _)| cost < c) {
                best = Some((cost, mode, block));
            }
        }
        let (_, mode, block) = best.expect("shortlist is never empty");
        (mode, block)
    }

    /// `rem_intra_luma_pred_mode` for a non-MPM mode: the mode value with
    /// the three MPM modes removed from the alphabet (7.3.8.5).
    fn rem_mode(mode: u8, cands: [u8; 3]) -> u32 {
        let mut sorted = cands;
        sorted.sort_unstable();
        let less = sorted.iter().filter(|&&c| c < mode).count() as u32;
        u32::from(mode) - less
    }

    /// Exact CABAC cost of one luma mode's signalling from the current
    /// engine state: the prev flag, then the unary MPM index or the 5-bit
    /// remainder.
    fn luma_mode_cost(&self, mode: u8, cands: [u8; 3]) -> f64 {
        let mut cabac = self.cabac.clone();
        let mut contexts = self.ctx;
        let mut bw = self.bw.clone();
        let before = (bw.bits_written(), cabac.pending_cost());
        let mpm = cands.iter().position(|&c| c == mode);
        cabac.encode_bin(
            &mut bw,
            &mut contexts[ctx::PREV_INTRA_LUMA_PRED_FLAG_OFFSET],
            mpm.is_some(),
        );
        match mpm {
            Some(idx) => {
                for i in 0..2 {
                    let bin = idx > i;
                    cabac.encode_bypass(&mut bw, bin);
                    if !bin {
                        break;
                    }
                }
            }
            None => cabac.encode_bypass_bits(&mut bw, Self::rem_mode(mode, cands), 5),
        }
        (bw.bits_written() - before.0) as f64 + (cabac.pending_cost() - before.1)
    }

    /// Exact CABAC cost of `intra_chroma_pred_mode` for one signalled index.
    fn chroma_mode_cost(&self, idx: u8) -> f64 {
        let mut cabac = self.cabac.clone();
        let mut contexts = self.ctx;
        let mut bw = self.bw.clone();
        let before = (bw.bits_written(), cabac.pending_cost());
        if idx == 4 {
            cabac.encode_bin(
                &mut bw,
                &mut contexts[ctx::INTRA_CHROMA_PRED_MODE_OFFSET],
                false,
            );
        } else {
            cabac.encode_bin(
                &mut bw,
                &mut contexts[ctx::INTRA_CHROMA_PRED_MODE_OFFSET],
                true,
            );
            cabac.encode_bypass_bits(&mut bw, u32::from(idx), 2);
        }
        (bw.bits_written() - before.0) as f64 + (cabac.pending_cost() - before.1)
    }

    /// Estimated bits of one coded block's residual syntax: its CBF flag plus
    /// the coefficient model shared with [`Self::tu_cost`].
    fn block_bits(block: &CodedBlock, cbf_bit: f64) -> f64 {
        match block.info {
            Some(_) => {
                let nz = block.levels.iter().filter(|&&v| v != 0).count() as f64;
                cbf_bit + 6.0 + 2.0 * nz
            }
            None => cbf_bit,
        }
    }

    /// Full-RD luma mode decision: transform-code every mode and minimise
    /// SSE + lambda^2 * estimated bits (residual plus MPM-aware signalling).
    fn choose_luma_rd(&self, x0: usize, y0: usize, log2: u32) -> (u8, CodedBlock) {
        let stride = self.params.width as usize;
        let size = 1usize << log2;
        let src = &self.planes.luma[y0 * stride + x0..];
        let cands = intra::mpm_candidates(
            &self.ipm,
            self.min_pu_width,
            self.sps.log2_min_pu_size,
            self.sps.log2_ctb_size,
            x0,
            y0,
            y0 > 0,
            x0 > 0,
        );
        let lambda2 = self.lambda2();
        let mut best: Option<(f64, u8, CodedBlock)> = None;
        for mode in 0..35u8 {
            let block = self.code_luma_block(x0, y0, log2, mode);
            let dist = intra::sse(src, stride, &block.recon, size) as f64;
            let bits = self.luma_mode_cost(mode, cands) + Self::block_bits(&block, 1.5);
            let cost = dist + lambda2 * bits;
            if best.as_ref().is_none_or(|&(c, _, _)| cost < c) {
                best = Some((cost, mode, block));
            }
        }
        let (_, mode, block) = best.expect("35 modes evaluated");
        (mode, block)
    }

    /// Pick the luma mode among all 35 by SAD, then refine the best few by
    /// squared error after transform and quantisation.
    fn choose_luma_sad(&self, x0: usize, y0: usize, log2: u32) -> (u8, CodedBlock) {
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
            log2 == 2,
            self.transform_skip_max_log2(),
        )
    }

    /// Pick the signalled chroma mode index (0..4) by the configured policy.
    fn choose_chroma(
        &self,
        x0: usize,
        y0: usize,
        log2: u32,
        luma_mode: u8,
    ) -> (u8, CodedBlock, CodedBlock) {
        match self.intra_rd {
            IntraRd::SadRefine | IntraRd::RdRefine | IntraRd::MpmRdRefine => {
                self.choose_chroma_sad(x0, y0, log2, luma_mode)
            }
            IntraRd::MpmRdChroma | IntraRd::Full => self.choose_chroma_rd(x0, y0, log2, luma_mode),
        }
    }

    /// Full-RD chroma mode decision over the five signalled indices.
    fn choose_chroma_rd(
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
        let flags = self.na_flags(x0, y0);
        let qp_c = chroma_qp(self.qp);
        let lambda2 = self.lambda2();
        let mut best: Option<(f64, u8, CodedBlock, CodedBlock)> = None;
        for idx in 0..5u8 {
            let mode = intra::chroma_mode_from_idx(luma_mode, idx);
            let scan = scan_for_mode(mode, log2);
            let pred_cb = intra::predict_tu(&self.pic, self.geo, flags, 1, x0, y0, log2, mode);
            let pred_cr = intra::predict_tu(&self.pic, self.geo, flags, 2, x0, y0, log2, mode);
            let cb = code_block(
                &self.planes.cb[cy * stride + cx..],
                stride,
                &pred_cb,
                clog2,
                qp_c,
                scan,
                false,
                self.transform_skip_max_log2(),
            );
            let cr = code_block(
                &self.planes.cr[cy * stride + cx..],
                stride,
                &pred_cr,
                clog2,
                qp_c,
                scan,
                false,
                self.transform_skip_max_log2(),
            );
            let dist = (intra::sse(
                &self.planes.cb[cy * stride + cx..],
                stride,
                &cb.recon,
                csize,
            ) + intra::sse(
                &self.planes.cr[cy * stride + cx..],
                stride,
                &cr.recon,
                csize,
            )) as f64;
            let bits = self.chroma_mode_cost(idx)
                + Self::block_bits(&cb, 1.5)
                + Self::block_bits(&cr, 1.5);
            let cost = dist + lambda2 * bits;
            if best.as_ref().is_none_or(|&(c, _, _, _)| cost < c) {
                best = Some((cost, idx, cb, cr));
            }
        }
        let (_, idx, cb, cr) = best.expect("5 chroma modes evaluated");
        (idx, cb, cr)
    }

    /// Pick the signalled chroma mode index (0..4) by SAD over both planes.
    fn choose_chroma_sad(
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
        let flags = self.na_flags(x0, y0);
        let mut best_idx = 4u8;
        let mut best_sad = u32::MAX;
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
            false,
            self.transform_skip_max_log2(),
        );
        let pred_cr = intra::predict_tu(&self.pic, self.geo, flags, 2, x0, y0, log2, mode);
        let cr = code_block(
            &self.planes.cr[cy * stride + cx..],
            stride,
            &pred_cr,
            clog2,
            qp_c,
            scan_c,
            false,
            self.transform_skip_max_log2(),
        );
        (best_idx, cb, cr)
    }

    /// prev_intra_luma_pred_flag, then mpm_idx or rem_intra_luma_pred_mode.
    fn encode_luma_mode(&mut self, x0: usize, y0: usize, mode: u8) {
        let (up, left) = self.pu_neighbour_avail(x0, y0);
        let cands = intra::mpm_candidates(
            &self.ipm,
            self.min_pu_width,
            self.sps.log2_min_pu_size,
            self.sps.log2_ctb_size,
            x0,
            y0,
            up,
            left,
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
            self.encode_bypass_bits(Self::rem_mode(mode, cands), 5);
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
        // Intra NxN forces the luma split at the CU root, like the decoder's
        // intra_split (max_transform_hierarchy_depth_intra + 1).
        let force_split = matches!(pred, TuPred::IntraNxn { .. }) && log2 == 3;
        let inter = matches!(pred, TuPred::Inter { .. });
        let saved = self.pic.clone();
        let mut leaf = None;
        let mut leaf_cost = f64::INFINITY;
        // A CU larger than the maximum transform block cannot code a single
        // leaf TU: hls_transform_tree infers split_transform_flag = 1 above
        // MaxTbLog2SizeY (H.265 7.3.8.8), so only the split alternative runs.
        if !force_split && log2 <= self.sps.log2_max_trafo_size {
            let l = self.try_tu_leaf(x0, y0, log2, pred);
            leaf_cost = self.tu_cost(&l, depth, parent_cbf, inter);
            if depth >= self.max_tu_depth || log2 <= self.sps.log2_min_tb_size {
                return l;
            }
            leaf = Some(l);
        }
        self.pic = saved.clone();
        let half = 1usize << (log2 - 1);
        let mut children = Vec::with_capacity(4);
        // The node's chroma CBFs are only known after its children are
        // planned; assuming they are set slightly overestimates the split's
        // rate when they are not, which is the conservative direction.
        for (idx, (dx, dy)) in [(0, 0), (half, 0), (0, half), (half, half)]
            .into_iter()
            .enumerate()
        {
            let child_pred = match *pred {
                TuPred::IntraNxn { modes, chroma_mode } => TuPred::Intra {
                    luma_mode: modes[idx],
                    chroma_mode,
                },
                other => other,
            };
            children.push(self.plan_tu(
                x0 + dx,
                y0 + dy,
                log2 - 1,
                depth + 1,
                &child_pred,
                (true, true),
            ));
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
            // An intra NxN root split and every split above the maximum
            // transform block are inferred by the decoder, never written.
            forced_split: force_split || log2 > self.sps.log2_max_trafo_size,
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
            luma_mode: match *pred {
                TuPred::Intra { luma_mode, .. } => luma_mode,
                TuPred::IntraNxn { modes, .. } => modes[0],
                TuPred::Inter { .. } => 0,
            },
            chroma_mode: match *pred {
                TuPred::Intra { chroma_mode, .. } | TuPred::IntraNxn { chroma_mode, .. } => {
                    chroma_mode
                }
                TuPred::Inter { .. } => 0,
            },
        };
        if force_split || self.tu_cost(&split, depth, parent_cbf, inter) < leaf_cost {
            return split;
        }
        let leaf = leaf.expect("a non-forced node planned a leaf");
        self.pic = saved;
        self.commit_tu(&leaf);
        leaf
    }

    /// Code one candidate leaf (prediction, transform, quantisation,
    /// reconstruction) and store its reconstruction into the trial picture.
    fn try_tu_leaf(&mut self, x0: usize, y0: usize, log2: u32, pred: &TuPred<'_>) -> TuPlan {
        let stride = self.params.width as usize;
        let size = 1usize << log2;
        let (luma_mode, chroma_mode, intra) = match *pred {
            TuPred::Intra {
                luma_mode,
                chroma_mode,
            } => (luma_mode, chroma_mode, true),
            TuPred::IntraNxn { modes, chroma_mode } => (modes[0], chroma_mode, true),
            TuPred::Inter { .. } => (0, 0, false),
        };
        let scan_luma = scan_for_mode(luma_mode, log2);
        let pred_luma = if intra {
            let flags = self.na_flags(x0, y0);
            intra::predict_tu(&self.pic, self.geo, flags, 0, x0, y0, log2, luma_mode)
        } else {
            match *pred {
                TuPred::Inter {
                    cu_x,
                    cu_y,
                    log2: cu_log2,
                    luma,
                    ..
                } => sub_block(luma, 1usize << cu_log2, x0 - cu_x, y0 - cu_y, size),
                _ => unreachable!("non-intra prediction"),
            }
        };
        let luma = code_block(
            &self.planes.luma[y0 * stride + x0..],
            stride,
            &pred_luma,
            log2,
            self.qp,
            scan_luma,
            intra && log2 == 2,
            self.transform_skip_max_log2(),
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
            forced_split: false,
            cbf_cb: cb.as_ref().is_some_and(|b| b.info.is_some()),
            cbf_cr: cr.as_ref().is_some_and(|b| b.info.is_some()),
            children: Vec::new(),
            luma: Some(luma),
            cb,
            cr,
            sse: sse as f64,
            luma_mode,
            chroma_mode,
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
            TuPred::Intra { chroma_mode, .. } | TuPred::IntraNxn { chroma_mode, .. } => {
                let flags = self.na_flags(x0, y0);
                (
                    scan_for_mode(chroma_mode, log2),
                    intra::predict_tu(&self.pic, self.geo, flags, 1, x0, y0, log2, chroma_mode),
                    intra::predict_tu(&self.pic, self.geo, flags, 2, x0, y0, log2, chroma_mode),
                )
            }
            TuPred::Inter {
                cu_x,
                cu_y,
                log2: cu_log2,
                cb,
                cr,
                ..
            } => (
                ScanType::Diag,
                sub_block(
                    cb,
                    1usize << (cu_log2 - 1),
                    (x0 - cu_x) / 2,
                    (y0 - cu_y) / 2,
                    size,
                ),
                sub_block(
                    cr,
                    1usize << (cu_log2 - 1),
                    (x0 - cu_x) / 2,
                    (y0 - cu_y) / 2,
                    size,
                ),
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
            self.transform_skip_max_log2(),
        );
        let cr = code_block(
            &self.planes.cr[(y0 / 2) * cstride + x0 / 2..],
            cstride,
            &pred_cr,
            log2 - 1,
            qp_c,
            scan_chroma,
            false,
            self.transform_skip_max_log2(),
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

    /// RD cost of a planned subtree: squared error plus `lambda^2` times the
    /// exact CABAC cost of its syntax, priced through a [`RateProbe`] at the
    /// current context state (split/CBF flags and every residual block).
    fn tu_cost(&self, plan: &TuPlan, depth: u32, parent_cbf: (bool, bool), inter: bool) -> f64 {
        let mut probe = RateProbe::new(&self.cabac, self.ctx, self.transform_skip_max_log2());
        self.tu_cost_rec(plan, depth, parent_cbf, inter, &mut probe);
        plan.sse + self.lambda2() * probe.bits()
    }

    /// Walk one planned subtree in the exact syntax order of [`Self::write_tu`],
    /// pricing every bin and residual block into `probe`.
    fn tu_cost_rec(
        &self,
        plan: &TuPlan,
        depth: u32,
        parent_cbf: (bool, bool),
        inter: bool,
        probe: &mut RateProbe,
    ) {
        let log2 = plan.log2;
        let chroma = log2 > 2;
        let can_split =
            depth < self.max_tu_depth && log2 > self.sps.log2_min_tb_size && !plan.forced_split;
        if can_split {
            probe.bin(
                ctx::SPLIT_TRANSFORM_FLAG_OFFSET + 5 - log2 as usize,
                plan.split,
            );
        }
        if chroma {
            if depth == 0 || parent_cbf.0 {
                probe.bin(ctx::CBF_CB_CR_OFFSET + depth as usize, plan.cbf_cb);
            }
            if depth == 0 || parent_cbf.1 {
                probe.bin(ctx::CBF_CB_CR_OFFSET + depth as usize, plan.cbf_cr);
            }
        }
        if plan.split {
            for child in &plan.children {
                self.tu_cost_rec(child, depth + 1, (plan.cbf_cb, plan.cbf_cr), inter, probe);
            }
            // Chroma carried at an 8x8 split node is coded at its last 4x4
            // child, after the children's syntax.
            if plan.log2 == 3 {
                let scan_chroma = scan_for_mode(plan.chroma_mode, plan.log2 - 1);
                for (c_idx, block) in [(1usize, &plan.cb), (2usize, &plan.cr)] {
                    if let Some(b) = block {
                        probe.residual(b, c_idx, plan.log2 - 1, scan_chroma);
                    }
                }
            }
            return;
        }
        let scan_luma = scan_for_mode(plan.luma_mode, log2);
        let scan_chroma = scan_for_mode(plan.chroma_mode, log2);
        let cbf_luma = plan.luma.as_ref().is_some_and(|b| b.info.is_some());
        if !inter || depth != 0 || plan.cbf_cb || plan.cbf_cr {
            probe.bin(ctx::CBF_LUMA_OFFSET + usize::from(depth == 0), cbf_luma);
        }
        if let Some(block) = &plan.luma {
            probe.residual(block, 0, log2, scan_luma);
        }
        if chroma {
            for (c_idx, block) in [(1usize, &plan.cb), (2usize, &plan.cr)] {
                if let Some(b) = block {
                    probe.residual(b, c_idx, log2 - 1, scan_chroma);
                }
            }
        }
    }

    /// `transform_tree()` (7.3.8.8) for one planned subtree of a CU.
    ///
    /// `inter` selects the luma-CBF inference of inter CUs at depth 0; the
    /// callers only enter the tree when some CBF is set. Each node carries its
    /// intra luma/chroma modes for the mode-dependent scan selection.
    fn write_tu(&mut self, plan: &TuPlan, depth: u32, parent_cbf: (bool, bool), inter: bool) {
        let log2 = plan.log2;
        let chroma = log2 > 2;
        let can_split =
            depth < self.max_tu_depth && log2 > self.sps.log2_min_tb_size && !plan.forced_split;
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
                self.write_tu(child, depth + 1, (plan.cbf_cb, plan.cbf_cr), inter);
            }
            // Chroma carried by an 8x8 split node is coded at its last 4x4
            // child (H.265 7.3.8.8 via hls_transform_unit's blk_idx == 3).
            if plan.log2 == 3 {
                let scan_chroma = scan_for_mode(plan.chroma_mode, plan.log2 - 1);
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
                            b.transform_skip,
                        );
                    }
                }
            }
            return;
        }
        // residual_coding() scan selection (7.3.8.11): intra TUs below 16x16
        // use the vertical/horizontal scans for the angular mode ranges.
        let scan_luma = scan_for_mode(plan.luma_mode, log2);
        let scan_chroma = scan_for_mode(plan.chroma_mode, log2);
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
            self.encode_residual_block(
                &block.levels,
                &info,
                0,
                log2,
                scan_luma,
                block.transform_skip,
            );
            // hls_transform_tree() marks every minimum TB of a luma TU with
            // a coded residual; deblocking reads this map for its bs=1 test.
            self.mark_cbf_luma(plan.x, plan.y, log2);
        }
        if chroma {
            for (c_idx, block) in [(1usize, &plan.cb), (2usize, &plan.cr)] {
                if let Some(b) = block
                    && let Some(info) = b.info
                {
                    self.encode_residual_block(
                        &b.levels,
                        &info,
                        c_idx,
                        log2 - 1,
                        scan_chroma,
                        b.transform_skip,
                    );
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
        transform_skip: bool,
    ) {
        let (transform_skip_enabled, log2_max_transform_skip_block_size) =
            match self.transform_skip_max_log2() {
                Some(max) => (true, max),
                None => (false, 0),
            };
        coeff::encode_residual(
            &mut self.bw,
            &mut self.cabac,
            &mut self.ctx,
            levels,
            &ResidualParams {
                c_idx,
                log2_trafo_size: log2,
                scan_idx: scan,
                transform_skip_enabled,
                log2_max_transform_skip_block_size,
                transform_skip,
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

/// `lambda^2` of the rate-distortion trade-off at `qp`.
///
/// The cost is SSE plus `lambda^2` times CABAC bits, so this has the
/// SSE-domain shape of the HEVC reference software's lambda
/// (`0.57 * 2^((QP-12)/3)`). The scale was measured over 3 clips x 4 QPs:
/// 0.57 gains -2.11% BD-rate but regresses the B-GOP-over-P-only test to
/// +1.64%, 0.65 gains -1.38% with that test at -8.91%, and 1.2 loses 2.02%.
/// The former constant was 0.85, carried over from the H.264 encoder's
/// SAD-domain lambda without converting it to the SSE domain.
fn rd_lambda2(qp: i32) -> f64 {
    0.65 * 2f64.powf((f64::from(qp) - 12.0) / 3.0)
}

/// Bits of a `ue(v)` field.
fn ue_bits(v: u32) -> f64 {
    let n = u64::from(v) + 1;
    (63 - n.leading_zeros()) as f64 * 2.0 + 1.0
}

/// Bits of an `se(v)` field: a `ue` of the mapped unsigned code.
fn se_bits(v: i32) -> f64 {
    let code = if v <= 0 {
        (-i64::from(v) * 2) as u32
    } else {
        (i64::from(v) * 2 - 1) as u32
    };
    ue_bits(code)
}

/// Bits `pred_weight_table` spends on `t`: denominators, flags and the
/// values of every signalled weight and offset.
fn table_bits(t: &PredWeightTable, nb_refs: [u32; 2], b_slice: bool) -> f64 {
    let luma_base = 1i32 << t.luma_log2_weight_denom;
    let chroma_base = 1i32 << t.chroma_log2_weight_denom;
    let mut bits = ue_bits(t.luma_log2_weight_denom)
        + se_bits(t.chroma_log2_weight_denom as i32 - t.luma_log2_weight_denom as i32);
    let lists = if b_slice { 2 } else { 1 };
    for list in 0..lists {
        for i in 0..nb_refs[list] as usize {
            let (luma_flag, chroma_flag) = weight_flags(t, list, i);
            bits += 2.0;
            let (lw, lo, cw, co) = if list == L0 {
                (
                    t.luma_weight_l0[i],
                    t.luma_offset_l0[i],
                    t.chroma_weight_l0[i],
                    t.chroma_offset_l0[i],
                )
            } else {
                (
                    t.luma_weight_l1[i],
                    t.luma_offset_l1[i],
                    t.chroma_weight_l1[i],
                    t.chroma_offset_l1[i],
                )
            };
            if luma_flag {
                bits += se_bits(lw - luma_base) + se_bits(lo);
            }
            if chroma_flag {
                for (j, &w) in cw.iter().enumerate() {
                    bits += se_bits(w - chroma_base)
                        + se_bits(co[j] + ((128 * w) >> t.chroma_log2_weight_denom) - 128);
                }
            }
        }
    }
    bits
}

/// The luma and chroma weight flags `pred_weight_table` codes for one list
/// and reference index: a weight or offset is only coded when it differs
/// from the inferred identity value.
fn weight_flags(t: &PredWeightTable, list: usize, i: usize) -> (bool, bool) {
    let luma_base = 1 << t.luma_log2_weight_denom;
    let chroma_base = 1 << t.chroma_log2_weight_denom;
    let (lw, lo, cw, co) = if list == L0 {
        (
            t.luma_weight_l0[i],
            t.luma_offset_l0[i],
            t.chroma_weight_l0[i],
            t.chroma_offset_l0[i],
        )
    } else {
        (
            t.luma_weight_l1[i],
            t.luma_offset_l1[i],
            t.chroma_weight_l1[i],
            t.chroma_offset_l1[i],
        )
    };
    (
        lw != luma_base || lo != 0,
        (0..2).any(|j| cw[j] != chroma_base || co[j] != 0),
    )
}

/// True when the table signals no explicit weight or offset, so weighted
/// motion compensation reproduces the unweighted samples exactly.
fn weight_table_is_identity(t: &PredWeightTable) -> bool {
    (0..2).all(|list| (0..MAX_REFS).all(|i| weight_flags(t, list, i) == (false, false)))
}

/// Fractional bits of the estimated luma and chroma weights.
const WEIGHT_DENOM: u32 = 5;

/// The inferred weight table: every reference keeps the identity weight.
fn identity_weight_table() -> PredWeightTable {
    let base = 1i32 << WEIGHT_DENOM;
    let mut t = PredWeightTable {
        luma_log2_weight_denom: WEIGHT_DENOM,
        chroma_log2_weight_denom: WEIGHT_DENOM,
        ..Default::default()
    };
    for i in 0..MAX_REFS {
        t.luma_weight_l0[i] = base;
        t.luma_weight_l1[i] = base;
        t.chroma_weight_l0[i] = [base; 2];
        t.chroma_weight_l1[i] = [base; 2];
    }
    t
}

/// Quantised weighted-prediction table for one picture, from the least
/// squares fitted during the analysis pass.
///
/// Every reference gets a weight only when its squared-error gain pays for
/// the `pred_weight_table` bits it costs (plus a small RD margin); the rest
/// keep the inferred identity values. `luma_weight` and `chroma_weight`
/// entries hold the actual fixed-point weight, offsets the actual integer
/// offset, exactly as the decoder derives them.
fn estimate_weight_table(
    stats: &WeightStats,
    nb_refs: [u32; 2],
    b_slice: bool,
    lambda2: f64,
) -> PredWeightTable {
    let luma_base = 1i32 << WEIGHT_DENOM;
    let chroma_base = 1i32 << WEIGHT_DENOM;
    let mut t = identity_weight_table();
    // The spec allows delta_luma_weight/chroma in [-128, 127], so the
    // fixed-point weight may exceed twice the identity value on strong
    // fades; the RD decision keeps noise amplification in check.
    let quantize = |a: f64, denom: u32| -> i32 {
        let base = 1i32 << denom;
        ((a * f64::from(base)).round() as i32).clamp(0, base + 127)
    };
    let lists = if b_slice { 2 } else { 1 };
    for list in 0..lists {
        for i in 0..nb_refs[list] as usize {
            let mut luma = (luma_base, 0i32);
            if let Some(est) = stats.luma[list][i].estimate() {
                let w = quantize(est.a, WEIGHT_DENOM);
                let o = (est.b.round() as i32).clamp(-128, 127);
                let bits = se_bits(w - luma_base) + se_bits(o) + 1.0;
                // A well-aligned fit must pay for its bits; the global-gain
                // fallback only needs to be clearly away from identity, since
                // its in-sample squared error is not the right measure.
                let worth = if est.corr >= 0.5 {
                    est.sse_identity - est.sse_weighted > lambda2 * (bits + 2.0)
                } else {
                    (est.a - 1.0).abs() > 0.1
                };
                // A one-step weight or offset is inside the estimate's
                // noise: not worth the bits or an RD trial.
                if worth && ((w - luma_base).abs() > 1 || o.abs() > 1) {
                    luma = (w, o);
                }
            }
            let mut chroma = [(chroma_base, 0i32); 2];
            let mut chroma_gain = 0.0;
            let mut chroma_bits = 1.0;
            let mut chroma_worth = false;
            for (comp, slot) in chroma.iter_mut().enumerate() {
                let Some(est) = stats.chroma[list][i][comp].estimate() else {
                    continue;
                };
                let w = quantize(est.a, WEIGHT_DENOM);
                let o = (est.b.round() as i32).clamp(-128, 127);
                if (w - chroma_base).abs() <= 1 && o.abs() <= 1 {
                    continue;
                }
                let worth = if est.corr >= 0.5 {
                    let gain = est.sse_identity - est.sse_weighted;
                    chroma_gain += gain;
                    gain > 0.0
                } else {
                    (est.a - 1.0).abs() > 0.1
                };
                if worth {
                    *slot = (w, o);
                    chroma_worth = true;
                    chroma_bits +=
                        se_bits(w - chroma_base) + se_bits(o + ((128 * w) >> WEIGHT_DENOM) - 128);
                }
            }
            if !chroma_worth || (chroma_gain > 0.0 && chroma_gain <= lambda2 * (chroma_bits + 2.0))
            {
                chroma = [(chroma_base, 0); 2];
            }
            if list == L0 {
                t.luma_weight_l0[i] = luma.0;
                t.luma_offset_l0[i] = luma.1;
                t.chroma_weight_l0[i] = [chroma[0].0, chroma[1].0];
                t.chroma_offset_l0[i] = [chroma[0].1, chroma[1].1];
            } else {
                t.luma_weight_l1[i] = luma.0;
                t.luma_offset_l1[i] = luma.1;
                t.chroma_weight_l1[i] = [chroma[0].0, chroma[1].0];
                t.chroma_offset_l1[i] = [chroma[0].1, chroma[1].1];
            }
        }
    }
    t
}

/// `pred_weight_table()` (H.265 7.3.6.2) of `t`, in the decoder's order and
/// with the decoder's inference: an unset flag leaves the weight at
/// `1 << denom` and the offset at zero.
fn write_pred_weight_table(
    bw: &mut BitWriter,
    t: &PredWeightTable,
    nb_refs: [u32; 2],
    b_slice: bool,
) {
    bw.put_ue(t.luma_log2_weight_denom);
    bw.put_se(t.chroma_log2_weight_denom as i32 - t.luma_log2_weight_denom as i32);
    let luma_base = 1i32 << t.luma_log2_weight_denom;
    let chroma_base = 1i32 << t.chroma_log2_weight_denom;
    let lists = if b_slice { 2 } else { 1 };
    for list in 0..lists {
        let n = nb_refs[list] as usize;
        for i in 0..n {
            bw.put_bit(weight_flags(t, list, i).0);
        }
        for i in 0..n {
            bw.put_bit(weight_flags(t, list, i).1);
        }
        for i in 0..n {
            let (luma_flag, chroma_flag) = weight_flags(t, list, i);
            let (lw, lo, cw, co) = if list == L0 {
                (
                    t.luma_weight_l0[i],
                    t.luma_offset_l0[i],
                    t.chroma_weight_l0[i],
                    t.chroma_offset_l0[i],
                )
            } else {
                (
                    t.luma_weight_l1[i],
                    t.luma_offset_l1[i],
                    t.chroma_weight_l1[i],
                    t.chroma_offset_l1[i],
                )
            };
            if luma_flag {
                bw.put_se(lw - luma_base);
                bw.put_se(lo);
            }
            if chroma_flag {
                for (j, &w) in cw.iter().enumerate() {
                    bw.put_se(w - chroma_base);
                    // Inverse of the decoder's offset derivation.
                    bw.put_se(co[j] + ((128 * w) >> t.chroma_log2_weight_denom) - 128);
                }
            }
        }
    }
}

/// Accumulate one reference candidate's least-squares sums: the actual
/// motion-compensated prediction of the candidate against the source.
#[allow(clippy::too_many_arguments)]
fn accumulate_weight_stats(
    stats: &mut WeightStats,
    planes: &PackedPlanes,
    stride: usize,
    list: usize,
    idx: i8,
    pred: &PredBlock,
    x0: usize,
    y0: usize,
    log2: u32,
) {
    let size = 1usize << log2;
    let csize = size >> 1;
    let cstride = stride / 2;
    let idx = (idx.max(0) as usize).min(MAX_REFS - 1);
    stats.luma[list][idx].add(
        &planes.luma[y0 * stride + x0..],
        stride,
        &pred.luma,
        size,
        size,
        size,
    );
    stats.chroma[list][idx][0].add(
        &planes.cb[(y0 / 2) * cstride + x0 / 2..],
        cstride,
        &pred.cb,
        csize,
        csize,
        csize,
    );
    stats.chroma[list][idx][1].add(
        &planes.cr[(y0 / 2) * cstride + x0 / 2..],
        cstride,
        &pred.cr,
        csize,
        csize,
        csize,
    );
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

/// Squared error between a residual and its reconstruction.
fn residual_sse(residual: &[i32], recon: &[i16]) -> f64 {
    residual
        .iter()
        .zip(recon)
        .map(|(&r, &c)| {
            let e = i64::from(r) - i64::from(c);
            (e * e) as f64
        })
        .sum()
}

/// Transform-code one block: forward transform, quantisation, analysis and
/// decoder-exact reconstruction.
///
/// `ts_max_log2` is the PPS transform-skip limit
/// (`log2_max_transform_skip_block_size`) when `transform_skip_enabled_flag`
/// is set. Blocks up to that size code the flag bin, so each is also tried
/// without the transform and the lower-RD candidate wins.
#[allow(clippy::too_many_arguments)] // geometry, QP, scan and transform-skip limit
fn code_block(
    src: &[u8],
    stride: usize,
    pred: &[u16],
    log2: u32,
    qp: i32,
    scan: ScanType,
    intra_luma_4x4: bool,
    ts_max_log2: Option<u32>,
) -> CodedBlock {
    let size = 1usize << log2;
    let residual: Vec<i32> = (0..size * size)
        .map(|i| i32::from(src[(i / size) * stride + i % size]) - i32::from(pred[i]))
        .collect();
    let fdct = transform::forward(&residual, log2);
    let dct_levels = transform::quantize(&fdct, log2, qp);
    let dct_info = coeff::analyse(&dct_levels, log2, scan);
    let dct_residual = match dct_info {
        Some(info) => transform::reconstruct(
            &dct_levels,
            log2,
            qp,
            8,
            info.max_xy,
            info.col_limit,
            intra_luma_4x4,
        ),
        None => vec![0i16; size * size],
    };
    let (mut levels, mut info, mut transform_skip, mut recon_residual) =
        (dct_levels, dct_info, false, dct_residual);

    if ts_max_log2.is_some_and(|max| log2 <= max) {
        let lambda2 = rd_lambda2(qp);
        let skip_levels = transform::quantize_skip(&residual, qp);
        if let Some(skip_info) = coeff::analyse(&skip_levels, log2, scan) {
            let skip_residual = transform::reconstruct_skip(&skip_levels, log2, qp, 8);
            let nz_dct = levels.iter().filter(|&&v| v != 0).count() as f64;
            let nz_skip = skip_levels.iter().filter(|&&v| v != 0).count() as f64;
            // Both candidates code the flag bin (0 or 1), so it is left out
            // of the comparison; the coefficient rate is approximated like
            // the transform-tree cost does (2 bins per nonzero level).
            let cost_dct = residual_sse(&residual, &recon_residual) + lambda2 * 2.0 * nz_dct;
            let cost_skip = residual_sse(&residual, &skip_residual) + lambda2 * 2.0 * nz_skip;
            if cost_skip < cost_dct {
                levels = skip_levels;
                info = Some(skip_info);
                transform_skip = true;
                recon_residual = skip_residual;
            }
        }
    }
    let recon: Vec<u16> = pred
        .iter()
        .zip(recon_residual.iter())
        .map(|(&p, &r)| (i32::from(p) + i32::from(r)).clamp(0, 255) as u16)
        .collect();
    CodedBlock {
        levels,
        info,
        transform_skip,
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
    /// The configured QP, before the per-picture offsets.
    base_qp: i32,
    /// Per-B-level QP offsets: index = B index within the mini-GOP.
    b_level_qp: Vec<i32>,
    /// QP offset applied to anchor P pictures.
    anchor_qp: i32,
    /// B pictures coded since the last anchor (the current B level).
    b_index: u32,
    /// Requested target bitrate in bits/s; `None` keeps the QP fixed.
    target_bitrate: Option<u64>,
    /// Bitrate rate controller, when a target bitrate was requested.
    rate_control: Option<RateControl>,
    force_pcm: bool,
    pcm_fallback: bool,
    /// Intra part-mode policy.
    intra_part: IntraPart,
    /// Intra mode decision policy.
    intra_rd: IntraRd,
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
    /// First CTB (raster scan address) of each slice segment of a picture:
    /// one independent segment per group of CTB rows (`slices` option).
    slice_starts: Vec<u32>,
    /// Reconstruction of the last encoded picture (test diagnostics).
    #[cfg(test)]
    last_recon: Option<[Vec<u8>; 3]>,
    /// QP of every coded picture, in coding order (test diagnostics).
    #[cfg(test)]
    qp_trace: Vec<i32>,
    pending: VecDeque<Frame>,
    draining: bool,
    vps_rbsp: Vec<u8>,
    sps_rbsp: Vec<u8>,
    pps_rbsp: Vec<u8>,
    /// PPS 1 with the weighted-prediction flags, when the option is on.
    pps_weighted_rbsp: Option<Vec<u8>>,
    /// PPS 1 has been sent in-band (it is written lazily, before the first
    /// picture that actually uses weighted prediction).
    pps_weighted_sent: bool,
    /// The picture being coded selected PPS 1.
    use_weighted_pps: bool,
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
        // Coding-tree geometry: CTB size (16/32/64) and the maximum RD split
        // depth below it. The defaults are the measured best (32 CTB, full
        // search down to the 8x8 minimum coding block).
        let ctu_size = match builder.options.get_i64("ctu_size") {
            Some(v) => u32::try_from(v).map_err(|_| Error::InvalidArgument)?,
            None => crate::params::CTB_SIZE,
        };
        let mut params = EncoderParams::with_ctu_size(builder.width, builder.height, ctu_size)?;
        let full_depth = params.full_cu_depth();
        params.max_cu_depth = match builder.options.get_i64("max_cu_depth") {
            Some(v) => v.clamp(0, i64::from(full_depth)) as u32,
            None => full_depth,
        };
        params.deblock = builder.options.get_bool("deblock").unwrap_or(true);
        let offset =
            |key: &str| -> i32 { builder.options.get_i64(key).unwrap_or(0).clamp(-6, 6) as i32 };
        params.deblock_beta_div2 = offset("deblock_beta");
        params.deblock_tc_div2 = offset("deblock_tc");
        // Per-picture offsets are searched unless the caller pins them.
        let manual_offsets = builder.options.get("deblock_beta").is_some()
            || builder.options.get("deblock_tc").is_some();
        params.deblock_search = builder
            .options
            .get_bool("deblock_search")
            .unwrap_or(!manual_offsets);
        let qp = match builder.options.get_i64("qp") {
            Some(qp) => i32::try_from(qp.clamp(0, 51)).map_err(|_| Error::InvalidArgument)?,
            None => DEFAULT_QP,
        };
        // Per-picture QP offsets for fixed-QP coding: a hierarchical B
        // allocation (`b_level_qp`, one offset per B of the mini-GOP) and
        // anchor prioritisation (`anchor_qp`). The defaults are the measured
        // RD-best point on the encoder's test clips.
        let b_level_qp: Vec<i32> = builder
            .options
            .get("b_level_qp")
            .map(|spec| {
                spec.split(',')
                    .filter_map(|v| v.trim().parse::<i64>().ok())
                    .map(|v| v.clamp(-6, 6) as i32)
                    .collect()
            })
            .unwrap_or_else(|| vec![2, 4]);
        let anchor_qp = builder
            .options
            .get_i64("anchor_qp")
            .unwrap_or(-1)
            .clamp(-6, 6) as i32;
        let force_pcm = matches!(builder.options.get("intra"), Some("pcm")) || qp <= 0;
        let pcm_fallback = builder.options.get_bool("pcm_fallback").unwrap_or(true);
        let intra_part = match builder.options.get("intra_part") {
            Some("2nx2n") => IntraPart::Force2Nx2N,
            Some("nxn") => IntraPart::ForceNxN,
            _ => IntraPart::Auto,
        };
        let intra_rd = match builder.options.get("intra_rd") {
            Some("full") => IntraRd::Full,
            Some("refine") => IntraRd::RdRefine,
            Some("mpm") => IntraRd::MpmRdRefine,
            Some("mpm_chroma") => IntraRd::MpmRdChroma,
            _ => IntraRd::SadRefine,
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
        params.sao_lambda_scale = builder.options.get_f64("sao_lambda_scale").unwrap_or(0.5);
        // Weighted prediction: the PPS enables it for P and B slices, and
        // each picture estimates its weights before coding.
        params.weighted_pred = builder.options.get_bool("weighted_pred").unwrap_or(false);
        // Transform skip for 4x4 residual blocks: the PPS codes the flag and
        // each block picks the lower-RD of transform and no transform.
        params.transform_skip = builder.options.get_bool("transform_skip").unwrap_or(false);
        // Sub-pel motion refinement: the default keeps the historical
        // positive-quadrant SSD search bit-exact; `full` runs the complete
        // half-pel then quarter-pel SATD neighbourhood.
        params.me_subpel = match builder.options.get("me_subpel") {
            Some("full") => SubpelSearch::Full,
            _ => SubpelSearch::Legacy,
        };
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
        // Slice segmentation: up to one independent slice segment per CTB row,
        // balanced over the picture height. `slices = 1` is one slice per
        // picture; more than `ctb_height` rows cannot start more segments.
        let slices = builder
            .options
            .get_i64("slices")
            .unwrap_or(1)
            .clamp(1, i64::from(params.ctb_height)) as u32;
        let slice_starts: Vec<u32> = (0..slices)
            .map(|i| i * params.ctb_height / slices * params.ctb_width)
            .collect();
        // Past references kept per list. 1 is the single-reference encoder,
        // 2 the historical default, 3 the deepest setting the DPB declaration
        // and ref_idx syntax are sized for.
        params.max_refs = builder
            .options
            .get_i64("refs")
            .unwrap_or(i64::from(DEFAULT_MAX_REFS))
            .clamp(1, i64::from(MAX_REFS_OPTION)) as u32;
        let vps_rbsp = params.vps_rbsp();
        let sps_rbsp = params.sps_rbsp();
        let pps_rbsp = params.pps_rbsp(0, false);
        // When weighted prediction is enabled, a second PPS carries the
        // weighted flags: a picture whose estimated weights lose the RD
        // comparison keeps using PPS 0 and pays nothing for the feature.
        let pps_weighted_rbsp = params.weighted_pred.then(|| params.pps_rbsp(1, true));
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
            b_level_qp,
            anchor_qp,
            b_index: 0,
            target_bitrate,
            rate_control,
            force_pcm,
            pcm_fallback,
            intra_part,
            intra_rd,
            next_poc: 0,
            refs: Vec::new(),
            hold: VecDeque::new(),
            out_queue: VecDeque::new(),
            bframes,
            slice_starts,
            #[cfg(test)]
            last_recon: None,
            #[cfg(test)]
            qp_trace: Vec::new(),
            pending: VecDeque::new(),
            draining: false,
            vps_rbsp,
            sps_rbsp,
            pps_rbsp,
            pps_weighted_rbsp,
            pps_weighted_sent: false,
            use_weighted_pps: false,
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

    /// QP offset of B level `level`: the configured entry, or the last one
    /// once the list runs out.
    fn b_level_offset(&self, level: usize) -> i32 {
        match self.b_level_qp.get(level) {
            Some(&offset) => offset,
            None => self.b_level_qp.last().copied().unwrap_or(0),
        }
    }

    /// QP of the picture about to be coded: the configured QP plus the
    /// hierarchical B and anchor offsets. Rate control picks its own base QP
    /// instead.
    fn picture_qp(&mut self, kind: SliceType) -> i32 {
        let offset = match kind {
            SliceType::B => {
                let level = self.b_index as usize;
                self.b_index += 1;
                self.b_level_offset(level)
            }
            SliceType::P => {
                self.b_index = 0;
                // Without B pictures the anchor offset has nothing to
                // prioritise: every picture is an anchor.
                if self.bframes > 0 { self.anchor_qp } else { 0 }
            }
            SliceType::I => {
                self.b_index = 0;
                0
            }
        };
        (self.base_qp + offset).clamp(0, 51)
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
        // that later B pictures of the pyramid predict from, and at least
        // `refs` past pictures for multi-reference prediction.
        let newest = self.refs.iter().map(|e| e.pic.poc).max().unwrap_or(0);
        let keep = (self.bframes + 2).max(self.params.max_refs);
        let horizon = newest - (keep as i32 - 1);
        self.refs.retain(|e| e.pic.poc >= horizon);
    }

    /// `slice_deblocking_filter_override_flag` and, when it is set, the
    /// overridden deblocking parameters (H.265 7.3.6.1).
    ///
    /// The offsets are a property of the filtered picture, not of the slice
    /// data, so the caller writes this after coding the picture and before
    /// `byte_alignment`.
    fn write_deblock_header(&self, bw: &mut BitWriter, disable: bool, offsets: (i32, i32)) {
        if !self.pps.deblocking_filter_control_present_flag
            || !self.pps.deblocking_filter_override_enabled_flag
        {
            return;
        }
        let override_flag = disable != self.pps.disable_dbf
            || offsets.0 != self.pps.beta_offset
            || offsets.1 != self.pps.tc_offset;
        bw.put_bit(override_flag);
        if override_flag {
            bw.put_bit(disable); // slice_deblocking_filter_disabled_flag
            if !disable {
                bw.put_se(offsets.0 / 2); // slice_beta_offset_div2
                bw.put_se(offsets.1 / 2); // slice_tc_offset_div2
            }
        }
    }

    /// Slice headers (H.265 7.3.6.1) and CABAC slice data (7.3.8.1) of an IDR
    /// I picture: one independent slice segment per entry of `slice_starts`,
    /// each returned as its own RBSP (the caller wraps each in a NAL unit).
    fn idr_slice_rbsp(&mut self, planes: &PackedPlanes, poc: i32) -> Vec<Vec<u8>> {
        let ctb_count = self.params.ctb_width * self.params.ctb_height;
        let mut tail = BitWriter::with_capacity(8);
        tail.put_ue(2); // slice_type: I
        if self.params.sao {
            tail.put_bit(true); // slice_sao_luma_flag
            tail.put_bit(true); // slice_sao_chroma_flag
        }
        tail.put_se(self.qp - 26); // slice_qp_delta (init_qp_minus26 = 0)
        let mut header = SliceHeaderPlan {
            irap: true,
            pps_id: 0,
            addr_bits: slice_addr_bits(ctb_count),
            tail,
        };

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
            slice_starts: self.slice_starts.clone(),
            sao: sao_plan,
            intra_part: self.intra_part,
            intra_rd: self.intra_rd,
            collect_weights: false,
        };
        let (slice_data, recon, mvf, deblock) = if self.params.sao {
            // Analysis pass without SAO syntax, then a final pass that codes
            // the parameters chosen from the deblocked reconstruction.
            let plan = {
                let mut probe = SliceCoder::new(make_setup(None), ctb_count);
                let _ = probe.encode_picture();
                probe.decide_sao()
            };
            let mut writer = SliceCoder::new(make_setup(Some(plan)), ctb_count);
            let data = writer.encode_picture();
            let deblock = writer.deblock_offsets();
            (data, writer.pic, writer.mvf, deblock)
        } else {
            let mut writer = SliceCoder::new(make_setup(None), ctb_count);
            let data = writer.encode_picture();
            let deblock = writer.deblock_offsets();
            (data, writer.pic, writer.mvf, deblock)
        };
        self.finish_picture(recon, poc, SliceType::I, mvf, [RefPicList::default(); 2]);

        // The header comes last: the deblocking offsets are only known once
        // the picture has been coded and filtered.
        self.write_deblock_header(&mut header.tail, sh.disable_deblocking_filter_flag, deblock);

        assemble_slices(&header, &self.slice_starts, slice_data)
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
    ) -> Vec<Vec<u8>> {
        let refs = std::mem::take(&mut self.refs);
        let ctb_count = self.params.ctb_width * self.params.ctb_height;
        let b_slice = slice_type == SliceType::B;

        // Past references on the DPB, nearest first. The DPB keeps the
        // current mini-GOP's pictures, so a B picture can predict from the
        // earlier B of its pyramid and from the previous anchor. Up to
        // `refs` negative entries are signalled: with the future anchor, L0
        // then carries distinct past pictures, so ref_idx > 0 selects a
        // different reference instead of the same pair swapped.
        let mut neg: Vec<i32> = refs
            .iter()
            .filter(|e| e.pic.poc < poc)
            .map(|e| e.pic.poc)
            .collect();
        if neg.is_empty() {
            neg.push(before);
        }
        neg.sort_unstable_by(|a, b| b.cmp(a));
        neg.dedup();
        neg.truncate(self.params.max_refs as usize);
        if neg.is_empty() {
            neg.push(before);
        }
        let pos: Vec<i32> = after.into_iter().collect();
        // The SPS RPS carries exactly one past picture: use it only when that
        // is all this slice references.
        let use_sps_rps = !b_slice && self.bframes == 0 && neg.len() == 1 && pos.is_empty();
        let nb_refs: [u32; 2] = if b_slice {
            let n = (neg.len() + pos.len()) as u32;
            [n, n]
        } else {
            [neg.len() as u32, 0]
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
        let mut sh = SliceHeader {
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
        let make_setup =
            |sao_plan: Option<SaoPlan>, sh: &SliceHeader, collect_weights: bool| SliceSetup {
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
                slice_starts: self.slice_starts.clone(),
                sao: sao_plan,
                intra_part: self.intra_part,
                intra_rd: self.intra_rd,
                collect_weights,
            };

        // Analysis pass: SAO parameters and weighted-prediction statistics
        // come from one unweighted encode of the picture.
        let weighted = self.params.weighted_pred;
        let probe = if self.params.sao || weighted {
            let mut probe = SliceCoder::new(make_setup(None, &sh, weighted), ctb_count);
            let data = probe.encode_picture();
            Some((probe, data))
        } else {
            None
        };
        let probe_stats = probe.as_ref().map(|(p, _)| p.weight_stats);

        // One RD cost for every candidate, in the units the CTB decisions
        // use (SSE + lambda^2 * rate): the slice-data bits of the encode
        // that would actually be emitted, plus the header differential of
        // a weighted slice (table bits and the wider ue(pps_id): ue(0) is
        // one bit, ue(1) is three).
        let lambda2 = rd_lambda2(self.qp);
        let rd_cost = |data_len: usize, sse: u64, table: Option<&PredWeightTable>| -> f64 {
            let header = match table {
                Some(t) => table_bits(t, nb_refs, b_slice) + 2.0,
                None => 0.0,
            };
            sse as f64 + lambda2 * (data_len as f64 * 8.0 + header)
        };

        // Turn a no-SAO encode into the candidate that would be emitted:
        // with SAO on, derive the plan from this candidate's own deblocked
        // reconstruction and re-encode with it, so the comparison uses
        // post-SAO distortion and the real SAO syntax bits instead of the
        // pre-SAO reconstruction (the weighted trial used to inherit the
        // unweighted probe's SAO plan).
        macro_rules! finalize_candidate {
            ($coder:expr, $data:expr, $table:expr) => {{
                let table: Option<PredWeightTable> = $table;
                let coder = $coder;
                if self.params.sao {
                    let plan = coder.decide_sao();
                    let mut sh_f = sh.clone();
                    sh_f.pred_weight_table = table.clone();
                    let mut writer =
                        SliceCoder::new(make_setup(Some(plan), &sh_f, false), ctb_count);
                    let data = writer.encode_picture();
                    let cost = rd_cost(rbsp_bytes(&data), writer.picture_sse(), table.as_ref());
                    let deblock = writer.deblock_offsets();
                    (cost, data, writer.pic, writer.mvf, deblock)
                } else {
                    let cost = rd_cost(rbsp_bytes(&$data), coder.picture_sse(), table.as_ref());
                    let deblock = coder.deblock_offsets();
                    (cost, $data, coder.pic, coder.mvf, deblock)
                }
            }};
        }

        // The unweighted candidate exactly as it would be emitted.
        let (base_cost, base_data, base_pic, base_mvf, base_deblock) = match probe {
            Some((probe_coder, probe_data)) => finalize_candidate!(probe_coder, probe_data, None),
            None => {
                let mut coder = SliceCoder::new(make_setup(None, &sh, false), ctb_count);
                let data = coder.encode_picture();
                finalize_candidate!(coder, data, None)
            }
        };

        // Weighted prediction: estimate the weights from the analysis pass,
        // then keep them only when a real encode with them beats the
        // unweighted candidate as emitted. One re-estimation iteration:
        // the first weighted encode also collects statistics under the
        // first table's coding decisions (its raw MC samples are still
        // what the least-squares fit regresses), and the refitted table
        // competes as a second candidate on the same cost.
        let mut weighted_best = None;
        if weighted {
            let stats = probe_stats.expect("analysis pass ran");
            let table = estimate_weight_table(&stats, nb_refs, b_slice, lambda2);
            if !weight_table_is_identity(&table) {
                let mut sh_w = sh.clone();
                sh_w.pred_weight_table = Some(table.clone());
                let mut trial = SliceCoder::new(make_setup(None, &sh_w, true), ctb_count);
                let data = trial.encode_picture();
                let stats2 = trial.weight_stats;
                let (cost, data, pic, mvf, deblock) =
                    finalize_candidate!(trial, data, Some(table.clone()));
                weighted_best = Some((cost, table.clone(), data, pic, mvf, deblock));
                let table2 = estimate_weight_table(&stats2, nb_refs, b_slice, lambda2);
                if !weight_table_is_identity(&table2) && table2 != table {
                    let mut sh_w2 = sh.clone();
                    sh_w2.pred_weight_table = Some(table2.clone());
                    let mut trial2 = SliceCoder::new(make_setup(None, &sh_w2, false), ctb_count);
                    let data2 = trial2.encode_picture();
                    let (cost2, data2, pic2, mvf2, deblock2) =
                        finalize_candidate!(trial2, data2, Some(table2.clone()));
                    if weighted_best.as_ref().is_none_or(|best| cost2 < best.0) {
                        weighted_best = Some((cost2, table2, data2, pic2, mvf2, deblock2));
                    }
                }
            }
        }

        // 0 selects the plain PPS, 1 the weighted one.
        let mut pps_id = 0u32;
        let (slice_data, recon, mvf, deblock) = match weighted_best {
            Some((cost, table, data, pic, mvf, deblock)) if cost < base_cost => {
                sh.pred_weight_table = Some(table);
                pps_id = 1;
                (data, pic, mvf, deblock)
            }
            _ => (base_data, base_pic, base_mvf, base_deblock),
        };
        // The header signals the offsets the emitted encode chose.
        sh.beta_offset = deblock.0;
        sh.tc_offset = deblock.1;

        // Shared slice segment header fields (7.3.6.1): every independent
        // segment of this picture repeats them, with the weight table chosen
        // above. The first flag and the segment address are written per
        // segment by `assemble_slices`.
        let mut bw = BitWriter::with_capacity(32);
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
        if let Some(t) = &sh.pred_weight_table {
            write_pred_weight_table(&mut bw, t, nb_refs, b_slice);
        }
        bw.put_ue(0); // five_minus_max_num_merge_cand
        bw.put_se(self.qp - 26); // slice_qp_delta
        self.write_deblock_header(&mut bw, sh.disable_deblocking_filter_flag, deblock);
        let header = SliceHeaderPlan {
            irap: false,
            pps_id,
            addr_bits: slice_addr_bits(ctb_count),
            tail: bw,
        };

        // slice_data/recon/mvf came from the winning candidate above: the
        // encode that was compared is the encode that is emitted.
        self.refs = refs;
        self.use_weighted_pps = pps_id == 1;
        self.finish_picture(recon, poc, slice_type, mvf, rpl);

        assemble_slices(&header, &self.slice_starts, slice_data)
    }

    /// Code one picture of the stream and return its packet.
    fn encode_picture(&mut self, frame: &Frame, poc: i32, kind: SliceType) -> Result<Packet> {
        let video = frame.video().ok_or(Error::InvalidData)?;
        if video.width != self.params.source_width || video.height != self.params.source_height {
            return Err(Error::InvalidArgument);
        }
        let planes = PackedPlanes::from_frame(video, self.params.width, self.params.height)?;
        let idr = kind == SliceType::I;
        // Rate control picks this picture's QP from the sizes of the
        // pictures coded so far; the first picture keeps the base QP.
        // Without it the fixed QP is offset per picture: B level and anchor
        // priority.
        if let Some(rc) = &self.rate_control {
            let rc_kind = match kind {
                SliceType::I => PictureKind::I,
                SliceType::P => PictureKind::P,
                SliceType::B => PictureKind::B,
            };
            self.qp = rc.qp_for_picture(rc_kind);
        } else {
            self.qp = self.picture_qp(kind);
        }
        #[cfg(test)]
        self.qp_trace.push(self.qp);
        let (slice_rbsps, nal_type) = match kind {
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

        let slice_len: usize = slice_rbsps.iter().map(Vec::len).sum();
        let mut data = Vec::with_capacity(
            self.vps_rbsp.len() + self.sps_rbsp.len() + self.pps_rbsp.len() + slice_len + 64,
        );
        // Parameter sets precede IDR pictures only: repeating them before an
        // inter picture would make decoders treat the SPS as a new sequence
        // and flush the reference DPB.
        if idr {
            data.extend_from_slice(&nal_to_annexb(NAL_TYPE_VPS, &self.vps_rbsp));
            data.extend_from_slice(&nal_to_annexb(NAL_TYPE_SPS, &self.sps_rbsp));
            data.extend_from_slice(&nal_to_annexb(NAL_TYPE_PPS, &self.pps_rbsp));
        }
        // The weighted PPS is written lazily, right before the first slice
        // that references it: content that never benefits pays nothing.
        if self.use_weighted_pps
            && !self.pps_weighted_sent
            && let Some(pps) = &self.pps_weighted_rbsp
        {
            data.extend_from_slice(&nal_to_annexb(NAL_TYPE_PPS, pps));
            self.pps_weighted_sent = true;
        }
        // One VCL NAL unit per slice segment of the picture.
        for rbsp in &slice_rbsps {
            data.extend_from_slice(&nal_to_annexb(nal_type, rbsp));
        }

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
    /// reconstruction, plane by plane. The reconstruction planes cover the
    /// whole coded picture, so the visible region is read with the coded
    /// luma stride (`coded_width`), which may exceed the visible width when
    /// the source is not CTB-aligned.
    fn assert_recon_matches(dec: &Frame, recon: &[Vec<u8>; 3], coded_width: u32) {
        let v = dec.video().unwrap();
        for c in 0..3 {
            let p = &v.planes[c];
            let bytes = p.buffer.data();
            let shift = usize::from(c > 0);
            let w = (v.width as usize) >> shift;
            let h = (v.height as usize) >> shift;
            let stride = (coded_width as usize) >> shift;
            for y in 0..h {
                for x in 0..w {
                    let dv = bytes[p.offset + y * p.linesize + x];
                    let rv = recon[c][y * stride + x];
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
        assert_recon_matches(&dec, enc.last_recon.as_ref().unwrap(), enc.params.width);
    }

    /// Squared error of the source against a reconstruction, all planes.
    fn recon_sse(f: &Frame, recon: &[Vec<u8>; 3]) -> u64 {
        let v = f.video().unwrap();
        let mut sse = 0u64;
        for (c, p) in v.planes.iter().enumerate() {
            let shift = usize::from(c > 0);
            let w = (v.width as usize) >> shift;
            let h = (v.height as usize) >> shift;
            let bytes = p.buffer.data();
            for y in 0..h {
                for x in 0..w {
                    let a = i32::from(bytes[p.offset + y * p.linesize + x]);
                    let b = i32::from(recon[c][y * w + x]);
                    sse += ((a - b) * (a - b)) as u64;
                }
            }
        }
        sse
    }

    /// The offset search minimises the deblocked SSD, so it can never lose
    /// to the fixed zero offsets, and the signalled offsets must still decode
    /// to the encoder's own reconstruction.
    #[test]
    fn deblock_search_never_loses_to_fixed_offsets() {
        let content = |x: u32, y: u32| ((x * 5 + y * 11) % 256) as u8;
        let mut fixed_b = builder(64, 48, 32);
        fixed_b.options.set("deblock_search", "0");
        let mut fixed = HevcEncoder::new(&fixed_b).unwrap();
        let fixed_data = encode_packet(&mut fixed, &frame(64, 48, content));
        let fixed_sse = recon_sse(&frame(64, 48, content), fixed.last_recon.as_ref().unwrap());

        let mut searched = HevcEncoder::new(&builder(64, 48, 32)).unwrap();
        let searched_data = encode_packet(&mut searched, &frame(64, 48, content));
        let searched_sse = recon_sse(
            &frame(64, 48, content),
            searched.last_recon.as_ref().unwrap(),
        );
        eprintln!(
            "fixed SSE {fixed_sse} ({} bytes), searched SSE {searched_sse} ({} bytes)",
            fixed_data.len(),
            searched_data.len()
        );
        assert!(searched_sse <= fixed_sse);
        let dec = decode(&searched_data);
        assert_recon_matches(
            &dec,
            searched.last_recon.as_ref().unwrap(),
            searched.params.width,
        );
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
            assert_recon_matches(&dec, enc.last_recon.as_ref().unwrap(), enc.params.width);
        }
    }

    /// Larger coding tree blocks (and a capped split search) must keep the
    /// encoder's prediction loop bit-identical with the decoder.
    #[test]
    fn ctu_size_reconstruction_matches_decoder() {
        for ctu in [32u32, 64] {
            for (w, h) in [(64u32, 64u32), (128, 96), (48, 40)] {
                for depth in ["0", "1", "9"] {
                    let f = frame(w, h, |x, y| ((x * 7 + y * 13) % 256) as u8);
                    let mut b = builder(w, h, 26);
                    b.options.set("ctu_size", ctu.to_string());
                    b.options.set("max_cu_depth", depth);
                    let mut enc = HevcEncoder::new(&b).unwrap();
                    let data = encode_packet(&mut enc, &f);
                    let dec = decode(&data);
                    assert_recon_matches(&dec, enc.last_recon.as_ref().unwrap(), enc.params.width);
                }
            }
        }
    }

    /// Every intra mode decision policy must keep the prediction loop
    /// bit-exact.
    #[test]
    fn intra_rd_reconstruction_matches_decoder() {
        for policy in ["full", "refine", "mpm", "mpm_chroma"] {
            for (w, h) in [(16u32, 16u32), (32, 16), (16, 32), (32, 32), (64, 48)] {
                let f = frame(w, h, |x, y| ((x * 5 + y * 11) % 256) as u8);
                let mut b = builder(w, h, 26);
                b.options.set("intra_rd", policy);
                let mut enc = HevcEncoder::new(&b).unwrap();
                let data = encode_packet(&mut enc, &f);
                let dec = decode(&data);
                assert_recon_matches(&dec, enc.last_recon.as_ref().unwrap(), enc.params.width);
            }
        }
    }

    /// `rem_intra_luma_pred_mode` removes the MPM modes from the alphabet.
    #[test]
    fn rem_mode_skips_mpm_values() {
        let cands = [5u8, 1, 26];
        assert_eq!(SliceCoder::rem_mode(0, cands), 0);
        assert_eq!(SliceCoder::rem_mode(1, cands), 1); // MPM itself: not coded this way
        assert_eq!(SliceCoder::rem_mode(2, cands), 1);
        assert_eq!(SliceCoder::rem_mode(7, cands), 5);
        assert_eq!(SliceCoder::rem_mode(34, cands), 31);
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
            assert_recon_matches(&dec, enc.last_recon.as_ref().unwrap(), enc.params.width);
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
        assert_recon_matches(&dec, enc.last_recon.as_ref().unwrap(), enc.params.width);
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
        assert_recon_matches(&dec, enc.last_recon.as_ref().unwrap(), enc.params.width);
    }

    /// Weighted prediction keeps the prediction loop bit-identical with the
    /// decoder: the PPS enables the weight table, and the decoder applies it
    /// through its own weighted motion-compensation kernels.
    #[test]
    fn weighted_p_slice_reconstruction_matches_decoder() {
        let f1 = frame(64, 48, |x, y| ((x * 5 + y * 11) % 256) as u8);
        // A fade of the same texture: the least-squares estimate is far from
        // the identity weight.
        let f2 = frame(64, 48, |x, y| (((x * 5 + y * 11) % 256) / 2) as u8);
        let f3 = frame(64, 48, |x, y| ((x * 3 + y * 7) % 200) as u8);
        let mut b = builder(64, 48, 30);
        b.options.set("weighted_pred", "1");
        let mut enc = HevcEncoder::new(&b).unwrap();
        let packets = [
            encode_packet(&mut enc, &f1),
            encode_packet(&mut enc, &f2),
            encode_packet(&mut enc, &f3),
        ];
        let dec = decode_packets(&packets);
        assert_recon_matches(&dec, enc.last_recon.as_ref().unwrap(), enc.params.width);
    }

    /// The same bit-identity for a B GOP with weighted bi-prediction.
    #[test]
    fn weighted_b_slice_reconstruction_matches_decoder() {
        let f = |t: u32| frame(64, 48, move |x, y| ((x * (5 + t) + y * 11) % 256) as u8);
        let mut b = builder(64, 48, 26);
        b.options.set("weighted_pred", "1");
        b.options.set("bframes", "2");
        let mut enc = HevcEncoder::new(&b).unwrap();
        let mut packets = Vec::new();
        for t in 0..6 {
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
        assert_recon_matches(&dec, enc.last_recon.as_ref().unwrap(), enc.params.width);
    }

    /// The estimated table carries a fitted global gain and offset.
    #[test]
    fn weight_table_estimates_a_gain_and_offset() {
        let mut stats = WeightStats::default();
        let pred: Vec<u16> = (0..32 * 32).map(|i| (40 + (i % 80)) as u16).collect();
        let src: Vec<u8> = pred
            .iter()
            .map(|&p| (2 * i32::from(p) + 5).clamp(0, 255) as u8)
            .collect();
        stats.luma[0][0].add(&src, 32, &pred, 32, 32, 32);
        let t = estimate_weight_table(&stats, [1, 0], false, 0.0);
        assert_eq!(t.luma_weight_l0[0], 2 << WEIGHT_DENOM);
        assert_eq!(t.luma_offset_l0[0], 5);
        // An unused reference keeps the inferred identity.
        assert_eq!(t.luma_weight_l0[1], 1 << WEIGHT_DENOM);
        assert_eq!(t.luma_offset_l0[1], 0);
        assert!(weight_table_is_identity(&identity_weight_table()));
        assert!(!weight_table_is_identity(&t));
    }

    /// Encode 12 frames with a B pyramid; returns the packets, the QP of each
    /// coded picture in coding order and the last reconstruction.
    fn encode_qp_trace(b: &EncoderBuilder) -> (Vec<Vec<u8>>, Vec<i32>, [Vec<u8>; 3]) {
        let f = |t: u32| frame(64, 48, move |x, y| ((x * (5 + t) + y * 11) % 256) as u8);
        let mut enc = HevcEncoder::new(b).unwrap();
        let mut packets = Vec::new();
        for t in 0..12 {
            enc.send_frame(Some(&f(t))).unwrap();
            while let Ok(p) = enc.receive_packet() {
                packets.push(p.data.data().to_vec());
            }
        }
        enc.send_frame(None).unwrap();
        while let Ok(p) = enc.receive_packet() {
            packets.push(p.data.data().to_vec());
        }
        let recon = enc.last_recon.take().unwrap();
        (packets, enc.qp_trace, recon)
    }

    /// Per-B-level QP offsets apply in coding order and reset at each anchor;
    /// every picture still reconstructs exactly like the decoder.
    #[test]
    fn b_level_qp_offsets_and_reconstruction() {
        let mut b = builder(64, 48, 30);
        b.options.set("bframes", "3");
        b.options.set("b_level_qp", "0,2,4");
        b.options.set("anchor_qp", "0");
        let (packets, qps, recon) = encode_qp_trace(&b);
        // Coding order: I0, P4, B(0), B(+2), B(+4), P8, B(0), B(+2), B(+4):
        // the trailing B pictures are drained as P anchors.
        assert_eq!(qps, [30, 30, 30, 32, 34, 30, 30, 32, 34, 30, 30, 30]);
        let dec = decode_packets(&packets);
        assert_recon_matches(&dec, &recon, b.width);
    }

    /// The measured default allocation: the first B of a mini-GOP 2 QP above
    /// the base, later B pictures 4, anchors one below.
    #[test]
    fn default_b_qp_allocation() {
        let mut b = builder(64, 48, 30);
        b.options.set("bframes", "3");
        let (packets, qps, recon) = encode_qp_trace(&b);
        assert_eq!(qps, [30, 29, 32, 34, 34, 29, 32, 34, 34, 29, 29, 29]);
        let dec = decode_packets(&packets);
        assert_recon_matches(&dec, &recon, b.width);
    }

    /// The `refs` option sets the reference depth: the default is two past
    /// references, 1 and 3 change the stream, and every picture still
    /// reconstructs exactly like the decoder.
    #[test]
    fn refs_option_selects_reference_depth() {
        let f = |t: u32| {
            frame(64, 48, move |x, y| {
                ((x * (5 + t) + y * 11 + t * 17) % 256) as u8
            })
        };
        let encode = |refs: Option<&str>| -> Vec<Vec<u8>> {
            let mut b = builder(64, 48, 30);
            if let Some(r) = refs {
                b.options.set("refs", r);
            }
            let mut enc = HevcEncoder::new(&b).unwrap();
            let mut packets = Vec::new();
            for t in 0..10 {
                enc.send_frame(Some(&f(t))).unwrap();
                while let Ok(p) = enc.receive_packet() {
                    packets.push(p.data.data().to_vec());
                }
            }
            enc.send_frame(None).unwrap();
            while let Ok(p) = enc.receive_packet() {
                packets.push(p.data.data().to_vec());
            }
            packets
        };
        let default = encode(None);
        let two = encode(Some("2"));
        assert_eq!(default, two, "the default is two references");
        let one = encode(Some("1"));
        let three = encode(Some("3"));
        assert_ne!(one, default, "refs=1 must drop the second reference");
        assert_ne!(three, default, "refs=3 must add a third reference");
        decode_packets(&one);
        decode_packets(&three);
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
            assert_recon_matches(&dec, enc.last_recon.as_ref().unwrap(), enc.params.width);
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

    /// A size that is not a CTB multiple is coded at the padded CTB size
    /// and cropped back by the conformance window: the decoder reports the
    /// source dimensions and its samples equal the encoder reconstruction
    /// over the visible area (encoder recon planes are coded-size, so the
    /// comparison uses the coded stride).
    #[test]
    fn non_ctb_multiple_size_crops_back_to_source() {
        for (w, h) in [(34u32, 18u32), (322, 242), (48, 34), (18, 18)] {
            let f = frame(w, h, |x, y| ((x * 5 + y * 11) % 256) as u8);
            let mut enc = HevcEncoder::new(&builder(w, h, 26)).unwrap();
            let data = encode_packet(&mut enc, &f);
            let dec = decode(&data);
            let v = dec.video().unwrap();
            assert_eq!((v.width, v.height), (w, h), "{w}x{h}");
            let recon = enc.last_recon.as_ref().unwrap();
            let coded_w = enc.params.width as usize;
            for c in 0..3 {
                let p = &v.planes[c];
                let bytes = p.buffer.data();
                let shift = usize::from(c > 0);
                let vw = (w as usize) >> shift;
                let vh = (h as usize) >> shift;
                let coded_stride = coded_w >> shift;
                for y in 0..vh {
                    for x in 0..vw {
                        assert_eq!(
                            bytes[p.offset + y * p.linesize + x],
                            recon[c][y * coded_stride + x],
                            "{w}x{h} plane {c} ({x},{y})"
                        );
                    }
                }
            }
        }
    }

    /// Odd source sizes display at the nearest even size (the 4:2:0
    /// conformance crop unit is 2 luma samples), still coding cleanly.
    #[test]
    fn odd_size_floors_to_even_visible_size() {
        let (w, h) = (33u32, 17u32);
        let f = frame(w, h, |x, y| ((x * 5 + y * 11) % 256) as u8);
        let mut enc = HevcEncoder::new(&builder(w, h, 26)).unwrap();
        let data = encode_packet(&mut enc, &f);
        let dec = decode(&data);
        let v = dec.video().unwrap();
        assert_eq!((v.width, v.height), (32, 16));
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
        assert_recon_matches(&dec, enc.last_recon.as_ref().unwrap(), enc.params.width);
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
        assert_recon_matches(&dec, enc.last_recon.as_ref().unwrap(), enc.params.width);
    }

    /// The rate probe must price a residual block exactly like the real
    /// CABAC writer spends bits on it, context adaptation included.
    #[test]
    fn rate_probe_matches_real_residual_coding() {
        let qp = 32;
        let mut ctx = [0u8; HEVC_CONTEXTS];
        for (i, &init) in INIT_VALUES[0].iter().enumerate() {
            ctx[i] = init_context(init, qp);
        }
        let mut levels = vec![0i32; 16 * 16];
        for (pos, level) in [
            (0usize, 3i32),
            (5, -1),
            (17, 2),
            (90, 7),
            (200, -4),
            (255, 1),
        ] {
            levels[pos] = level;
        }
        let info = coeff::analyse(&levels, 4, ScanType::Diag).expect("non-zero block");
        let cabac = CabacEncoder::new();
        let start = cabac.pending_cost();
        let mut probe = RateProbe::new(&cabac, ctx, None);
        let block = CodedBlock {
            levels: levels.clone(),
            info: Some(info),
            transform_skip: false,
            recon: Vec::new(),
        };
        let estimated = probe.residual(&block, 0, 4, ScanType::Diag);

        let mut bw = BitWriter::default();
        let mut real_cabac = cabac;
        let mut real_ctx = ctx;
        coeff::encode_residual(
            &mut bw,
            &mut real_cabac,
            &mut real_ctx,
            &levels,
            &ResidualParams {
                c_idx: 0,
                log2_trafo_size: 4,
                scan_idx: ScanType::Diag,
                transform_skip_enabled: false,
                log2_max_transform_skip_block_size: 0,
                transform_skip: false,
            },
            &info,
        );
        let real = bw.bits_written() as f64 + (real_cabac.pending_cost() - start);
        assert!(
            (estimated - real).abs() < 1e-9,
            "probe estimated {estimated} bits, writer spent {real}"
        );
    }

    /// Split an Annex B packet into NAL units (two-byte header included).
    fn nal_units(annexb: &[u8]) -> Vec<Vec<u8>> {
        oxmpeg_codec_hevc_ps::annex_b_split(annexb)
            .into_iter()
            .map(<[u8]>::to_vec)
            .collect()
    }

    /// Number of VCL NAL units (one per slice segment) in a packet.
    fn vcl_count(annexb: &[u8]) -> usize {
        nal_units(annexb)
            .iter()
            .filter(|nal| {
                oxmpeg_codec_hevc_ps::parse_nal_header(nal)
                    .is_ok_and(|(h, _)| h.nal_unit_type.is_vcl())
            })
            .count()
    }

    /// `slices` splits a picture into independent slice segments along CTB
    /// rows: each picture carries `min(slices, CTB rows)` VCL NAL units and
    /// every stream still reconstructs exactly like the decoder.
    #[test]
    fn slice_segmentation_reconstruction_matches_decoder() {
        for (w, h) in [(64u32, 48u32), (32, 64)] {
            for slices in [1i64, 2, 4] {
                let f = frame(w, h, |x, y| ((x * 5 + y * 11) % 256) as u8);
                let mut b = builder(w, h, 26);
                b.options.set("slices", slices.to_string());
                let mut enc = HevcEncoder::new(&b).unwrap();
                let ctb_rows = i64::from(enc.params.ctb_height);
                let data = encode_packet(&mut enc, &f);
                let dec = decode(&data);
                assert_recon_matches(&dec, enc.last_recon.as_ref().unwrap(), enc.params.width);
                assert_eq!(
                    vcl_count(&data),
                    slices.min(ctb_rows) as usize,
                    "{w}x{h} slices={slices}"
                );
            }
        }
    }

    /// Slice segmentation holds for P and B pictures (and weighted slices,
    /// whose weight table each segment repeats): every picture of the
    /// sequence reconstructs exactly like the decoder.
    #[test]
    fn multi_slice_inter_reconstruction_matches_decoder() {
        for (bframes, weighted) in [("2", "0"), ("0", "1"), ("2", "1")] {
            let mut b = builder(64, 48, 30);
            b.options.set("bframes", bframes);
            b.options.set("weighted_pred", weighted);
            b.options.set("slices", "2");
            let (packets, _, recon) = encode_qp_trace(&b);
            let dec = decode_packets(&packets);
            assert_recon_matches(&dec, &recon, b.width);
            // Every coded picture carries two slice segments (2 CTB rows,
            // split as row 0 | row 1).
            for packet in &packets {
                assert_eq!(
                    vcl_count(packet),
                    2,
                    "bframes={bframes} weighted={weighted}"
                );
            }
        }
    }

    /// The slice segment headers of an IDR and a P picture parse back with the
    /// expected segment addresses (the first CTB of each row group), no
    /// dependent segments, and the picture-level fields repeated per segment.
    #[test]
    fn slice_headers_parse_with_row_addresses() {
        use oxmpeg_codec_hevc_ps::{
            ParamSets, SliceHeaderParams, SliceType as PsSliceType, annex_b_split, ebsp_to_rbsp,
            parse_nal_header,
        };

        let f = |t: u32| frame(64, 48, move |x, y| ((x * (5 + t) + y * 11) % 256) as u8);
        let mut b = builder(64, 48, 26);
        b.options.set("slices", "2");
        let mut enc = HevcEncoder::new(&b).unwrap();
        let packets = [
            encode_packet(&mut enc, &f(0)),
            encode_packet(&mut enc, &f(1)),
        ];

        let mut ps = ParamSets::new();
        let mut prev_sh = None;
        let mut parsed = Vec::new();
        for packet in &packets {
            let mut pic = Vec::new();
            for nal in annex_b_split(packet) {
                let (header, ebsp) = parse_nal_header(nal).unwrap();
                if !header.nal_unit_type.is_vcl() {
                    ps.decode_nal(nal).unwrap();
                    continue;
                }
                let rbsp = ebsp_to_rbsp(ebsp);
                let sh = ps
                    .parse_slice_header(
                        &rbsp,
                        0,
                        header,
                        SliceHeaderParams {
                            poc_tid0: 0,
                            last_eos: false,
                            slice_initialized: prev_sh.is_some(),
                            prev_sh: prev_sh.as_ref(),
                        },
                    )
                    .unwrap();
                pic.push(sh.clone());
                prev_sh = Some(sh);
            }
            parsed.push(pic);
        }

        // 64x48 is 2x2 CTBs; two segments cover row 0 then row 1, in both
        // the IDR and the P picture.
        assert_eq!(parsed.len(), 2);
        for (idx, pic) in parsed.iter().enumerate() {
            assert_eq!(pic.len(), 2, "picture {idx}");
            for (k, sh) in pic.iter().enumerate() {
                assert_eq!(
                    sh.first_slice_in_pic_flag,
                    k == 0,
                    "picture {idx} segment {k}"
                );
                assert!(!sh.dependent_slice_segment_flag);
                assert_eq!(sh.slice_segment_addr, if k == 0 { 0 } else { 2 });
                assert_eq!(sh.slice_addr, sh.slice_segment_addr);
                assert_eq!(
                    sh.slice_type,
                    if idx == 0 {
                        PsSliceType::I
                    } else {
                        PsSliceType::P
                    }
                );
                // All segments of a picture share the picture-level state.
                assert_eq!(sh.poc, pic[0].poc);
                assert_eq!(sh.slice_qp, pic[0].slice_qp);
            }
        }
    }
}
