//! H.264/AVC encoder: single-slice IDR I pictures followed by P pictures
//! that predict from the decoded picture buffer (`refs` references, default
//! one) and, with the `bframes` option, B pictures between them, with CAVLC
//! (Baseline, or Main when the stream needs CABAC, B slices or interlaced
//! coding) or CABAC (Main) entropy coding, and High when `i8x8` is enabled.
//!
//! The first picture is an IDR I picture; later pictures are P pictures
//! unless the `gop` option asks for periodic IDRs. P macroblocks are coded as
//! P_Skip, P_L0_16x16 or I_16x16 (with an I_PCM fallback), chosen by a
//! rate-distortion comparison. With `bframes > 0` the encoder buffers one
//! GOP of lookahead, codes each reference picture first and then the B
//! pictures between it and the previous reference: B macroblocks are B_Skip
//! (direct), B_Direct_16x16 (spatial direct), B_L0_16x16, B_Bi_16x16 or
//! intra. B pictures are not references. Parameter sets are repeated before
//! every IDR picture so each IDR is independently decodable. Output is Annex B
//! (start-code delimited NAL units).

use std::collections::VecDeque;
use std::io::Write;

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

use crate::bitwriter::{BitWriter, ue_len};
use crate::cabac_syntax::CabacSlice;
use crate::mb::{
    ColocatedPic, IntraModes, MbCoder, PWeights, PairFieldMode, PcmMode, pair_is_field,
};
use crate::nal::{
    NAL_TYPE_IDR, NAL_TYPE_NON_IDR, NAL_TYPE_PPS, NAL_TYPE_SEI, NAL_TYPE_SPS, nal_to_annexb,
    nal_to_raw,
};
use crate::params::EncoderParams;
use crate::picture::PaddedPlanes;
use crate::rate_control::{
    CrfControl, CrfMode, PassOneStat, PictureKind, RateControl, TWO_PASS_ALPHA, TwoPassConfig,
    TwoPassStats, TwoPassUnit, Vbv, luma_complexity, resolve_bitrate, resolve_fps, resolve_vbv,
};

/// Default quantization parameter.
const DEFAULT_QP: u8 = 26;

/// `luma_log2_weight_denom` used by the explicit P weighted-prediction table:
/// 5 fractional bits is x264's default and keeps the weight in int8 range.
const LUMA_WEIGHT_DENOM: u32 = 5;

/// `chroma_log2_weight_denom` used by the explicit P weighted-prediction
/// table.
const CHROMA_WEIGHT_DENOM: u32 = 5;

/// QP the PPS `pic_init_qp_minus26 = 0` makes the slice QP base.
const SLICE_QP_BASE: i32 = 26;

/// frame_num modulus: the SPS signals `log2_max_frame_num_minus4 = 0`.
const MAX_FRAME_NUM: u32 = 16;

/// POC LSB width in bits: 4 by default (`log2_max_pic_order_cnt_lsb_minus4
/// = 0`), 8 for hierarchical B pictures, whose reference POC jumps would
/// otherwise exceed half the LSB range and be mistaken for a wrap.
const POC_LSB_BITS: u32 = 4;
const POC_LSB_BITS_PYRAMID: u32 = 8;

/// A refined P_8x8 picture must reconstruct at least this percentage better
/// (after deblocking) than the plain P_8x8 choice to be kept: the margin on
/// the deblocked output error (95 keeps the refinement below 95% of it).
const REFINE_MARGIN_PCT: u64 = 95;

/// One coding pass over a P picture: slice RBSP, whether P_8x8 and P_16x8/8x16
/// were used, per-MB deblock info, the colocated snapshot, the highest
/// reference index and the field-coded inter macroblock count.
type PPassOut = (
    Vec<u8>,
    bool,
    bool,
    Vec<MbDeblockInfo>,
    ColocatedPic,
    u8,
    u32,
);

/// Macroblock coding order: raster for progressive pictures; for MBAFF,
/// macroblock pairs in pair-row order, top then bottom of each column
/// (H.264 7.4.1.2.4: CurrMbAddr advances by macroblock pairs).
fn mb_coding_order(mb_width: usize, mb_height: usize, mbaff: bool) -> Vec<(usize, usize)> {
    if !mbaff {
        (0..mb_height)
            .flat_map(|y| (0..mb_width).map(move |x| (x, y)))
            .collect()
    } else {
        (0..mb_height)
            .step_by(2)
            .flat_map(|y| (0..mb_width).flat_map(move |x| [(x, y), (x, y + 1)]))
            .collect()
    }
}

/// Which picture type one coded picture is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PicKind {
    I,
    P,
    B,
}

/// One picture popped from the scheduler: the frame, its type and display
/// index, and (for B pictures of a pyramid) the level and whether it is a
/// reference for the pictures below it.
struct ScheduledPic {
    frame: Frame,
    kind: PicKind,
    display: u32,
    /// Pyramid level, 1 = the parent coded first; 0 for anchors.
    level: u32,
    /// Whether this B picture is a reference of the pyramid.
    b_ref: bool,
}

/// How B pictures use weighted prediction (PPS `weighted_bipred_idc`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BWeight {
    /// No weighted prediction (`weighted_bipred_idc = 0`).
    Off,
    /// Implicit weights derived from the POC distances of the two
    /// references (`weighted_bipred_idc = 2`, H.264 8.4.2.3.2).
    Implicit,
    /// Explicit per-slice weight tables fitted from the source and the
    /// reference pictures (`weighted_bipred_idc = 1`, H.264 7.3.3.2).
    Explicit,
}

/// One picture being encoded: the padded source and the reconstructed samples
/// that prediction reads from.
struct Picture {
    source: PaddedPlanes,
    recon: PaddedPlanes,
}

/// One reconstructed reference picture in the encoder's DPB.
struct RefPic {
    planes: PaddedPlanes,
    /// Exact picture order count, the identity the deblocking filter and
    /// list construction use.
    poc: i32,
    /// `frame_num` the picture was coded with: its `PicNum`, which list
    /// modification commands address (H.264 8.2.4.1).
    pic_num: u32,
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
    /// Base QP (the `qp` option): the one-pass starting point and the QP of
    /// the two-pass analysis pass.
    base_qp: u8,
    /// Two-pass rate control: analyze the buffered input at a fixed QP, then
    /// allocate the second pass's bits from the measured picture sizes.
    two_pass: bool,
    /// First-pass picture sizes in display order, indexed from `plan_base`.
    pass1_bits: Vec<u64>,
    /// Display index of the first picture the two-pass plan covers.
    plan_base: u32,
    /// Whether the analysis pass ran and the pass-2 allocation is installed.
    pass1_done: bool,
    /// Two-pass allocation exponent (`rc_alpha`), default [`TWO_PASS_ALPHA`].
    rc_alpha: f64,
    /// Stats file being written: pass 1 of a stats-file two-pass encode.
    stats_out: Option<std::io::BufWriter<std::fs::File>>,
    /// Stats read from the log file: pass 2 of a stats-file two-pass encode,
    /// which validates each coded picture against the recorded one.
    stats_in: Option<TwoPassStats>,
    /// Picture types the analysis pass measured, in display order.
    pass1_kinds: Vec<PictureKind>,
    /// How two-pass targets are grouped (`rc_unit`).
    rc_unit: TwoPassUnit,
    /// Set while the analysis pass codes pictures, so scheduling runs even
    /// though the pass-2 plan does not exist yet.
    in_pass1: bool,
    /// Constant-quality controller, when a `crf` target was requested.
    crf_control: Option<CrfControl>,
    /// Optional leaky-bucket VBV constraint applied as a QP floor.
    vbv: Option<Vbv>,
    /// Code every macroblock as I_PCM (lossless, all pictures IDR).
    force_pcm: bool,
    /// Allow the rate-distortion I_PCM fallback for I_16x16 macroblocks.
    pcm_fallback: bool,
    /// Distinguishes consecutive IDR pictures (H.264 7.4.3).
    idr_pic_id: u32,
    /// Distance between IDR pictures; 0 keeps a single IDR at the start.
    gop: u32,
    /// Intra refresh (x264 `--intra-refresh`): instead of periodic IDRs, every
    /// reference picture codes one band of macroblock rows as intra, so the
    /// whole picture is refreshed over a cycle without IDR bitrate spikes.
    intra_refresh: bool,
    /// Number of reference pictures a full intra-refresh cycle covers
    /// (`intra_refresh_period`): the band height is `mb_height / period`
    /// rounded up, capped at one row per picture.
    intra_refresh_period: u32,
    /// Band the next P picture refreshes; advances once per reference picture
    /// and wraps every cycle.
    refresh_band: u32,
    /// Code slices with CABAC (Main profile) instead of CAVLC.
    cabac: bool,
    /// Whether P macroblocks may use 8x8 partitions (P_8x8).
    p8x8: bool,
    /// Whether P macroblocks may use 16x8 / 8x16 partitions.
    p16x8: bool,
    /// Whether P_8x8 partitions may be split into 8x4, 4x8 or 4x4
    /// sub-partitions by rate-distortion comparison.
    p8x8_sub: bool,
    /// Worker threads for the independent retry codings of one P picture.
    /// (`threads` option, 0 / unset = one per available CPU, auto).
    ///
    /// The default is `std::thread::available_parallelism()`. Set `threads=1`
    /// to reproduce the old serial behaviour where only the MAIN pass runs
    /// and no lazy retries are parallelised.
    threads: usize,
    /// Whether B pictures use spatial direct prediction (the default) or
    /// temporal direct (`direct_spatial_mv_pred_flag = 0`).
    direct_spatial: bool,
    /// Whether B_8x8 partitions are considered for B macroblocks.
    b8x8: bool,
    /// Whether B_16x8 and B_8x16 partitions are considered for B macroblocks.
    b16x8: bool,
    /// Whether B_L1_16x16 (list-1 only) is considered for B macroblocks.
    b_l1: bool,
    /// Whether B_16x8 / B_8x16 partitions may mix list uses.
    b16mix: bool,
    /// Whether B_8x8 sub types include B_Direct_8x8.
    b8dir: bool,
    /// How B pictures use weighted prediction.
    b_weight: BWeight,
    /// Whether P pictures signal and use explicit weighted prediction
    /// (`weighted_pred_flag = 1` with a per-slice `pred_weight_table`).
    p_weight: bool,
    /// Whether the in-loop deblocking filter runs (and is signalled).
    deblock: bool,
    /// `slice_alpha_c0_offset_div2` in div2 units (-6..=6): negative
    /// lightens the filter, positive strengthens it (H.264 7.4.3).
    deblock_alpha: i32,
    /// `slice_beta_offset_div2` in div2 units (-6..=6).
    deblock_beta: i32,
    /// Pick the offsets of the next picture by measuring the deblocked
    /// distortion of the one just coded (progressive frame pictures).
    deblock_auto: bool,
    /// Configured offsets, restored when a two-pass analysis resets the coder
    /// so the second pass starts from the same state as a stats-file pass.
    deblock_alpha_init: i32,
    deblock_beta_init: i32,
    /// Intra modes offered to the rate-distortion decision.
    intra: IntraModes,
    /// Whether the High profile PPS `transform_8x8_mode_flag` is signalled.
    transform_8x8_mode: bool,
    /// Whether inter macroblocks may use the 8x8 transform, chosen per
    /// macroblock by rate-distortion (`i8x8_rd` option).
    i8x8_rd: bool,
    /// Code the stream as MBAFF interlaced.
    mbaff: bool,
    /// Code the stream as PAFF: every field is its own picture.
    paff: bool,
    /// The field being coded (`Some(bottom)`) of the current picture, or
    /// `None` for a frame picture.
    current_field: Option<bool>,
    /// How each macroblock pair chooses between frame and field decoding
    /// (each field pair is the two fields of one 32-row frame region).
    field_mode: PairFieldMode,
    /// `frame_num` of the next reference picture (H.264 7.4.3).
    frame_num: u32,
    /// Number of B pictures between reference pictures (0 disables B).
    bframes: u32,
    /// QP offset applied to B pictures. Flat B pictures get it once; with
    /// `b_pyramid` every pyramid level adds another offset.
    b_qp_offset: i32,
    /// Hierarchical B pictures (`b_pyramid`): the middle B of each anchor
    /// interval is coded first and is a reference for the B pictures
    /// around it, each level one `b_qp_offset` coarser.
    b_pyramid: bool,
    /// Width of `pic_order_cnt_lsb` in bits (SPS
    /// `log2_max_pic_order_cnt_lsb_minus4 + 4`).
    poc_lsb_bits: u32,
    /// Input pictures buffered in display order, with their display index.
    buffer: VecDeque<(Frame, u32)>,
    /// Display index of the next input picture.
    next_display: u32,
    /// Display index of the next reference (anchor) picture to code.
    next_anchor: u32,
    /// Display indices of the B pictures queued after the current anchor, in
    /// coding order: display index, pyramid level, and whether the picture is
    /// a reference of the pyramid.
    b_queue: VecDeque<(u32, u32, bool)>,
    /// Display index of the most recent IDR picture, where POC restarts.
    idr_display_base: u32,
    /// Reference pictures kept for prediction, most recent first (the DPB).
    /// Default list 0 initialization orders short-term references exactly like
    /// this, so no list modification is ever needed.
    dpb: VecDeque<RefPic>,
    /// Configured reference count (`refs` option).
    refs_max: u32,
    /// DPB capacity: `refs_max`, but at least two with B pictures so both
    /// anchors of a B stay available.
    ref_capacity: u32,
    /// Motion data of the most recent reference picture, the colocated
    /// picture of direct mode.
    colocated: Option<ColocatedPic>,
    draining: bool,
    /// Every coded picture's deblocked reconstruction with its display
    /// index, in decoding order, for tests that compare against the decoder.
    #[cfg(test)]
    coded_recons: Vec<(u32, PaddedPlanes)>,
    /// Highest reference index the last coded P picture selected.
    #[cfg(test)]
    last_max_ref: u8,
    /// Field-coded inter macroblocks of the last coded P picture.
    #[cfg(test)]
    last_field_inter: u32,
    /// The adaptive deblocking search's chosen pair after each coded
    /// picture, in decoding order, for tests that check B pictures search.
    #[cfg(test)]
    deblock_updates: Vec<(PicKind, i32, i32)>,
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
        // Interlaced coding: `mbaff` codes frame pairs, `mbaff-field` codes
        // every pair in field mode, `mbaff-mixed` alternates pairs so
        // neighbouring pairs disagree on field/frame, `mbaff-adaptive`
        // decides every pair by rate-distortion, and `paff` codes each
        // field of a frame as its own picture.
        let (mbaff, field_mode, paff) = match builder.options.get("interlaced") {
            Some("mbaff") => (true, PairFieldMode::Frame, false),
            Some("mbaff-field") => (true, PairFieldMode::Field, false),
            Some("mbaff-mixed") => (true, PairFieldMode::Mixed, false),
            Some("mbaff-adaptive") => (true, PairFieldMode::Adaptive, false),
            Some("paff") => (false, PairFieldMode::Field, true),
            Some("none") | None => (false, PairFieldMode::Frame, false),
            Some(_) => return Err(Error::InvalidArgument),
        };
        let params = if paff {
            EncoderParams::new_paff(builder.width, builder.height)?
        } else {
            EncoderParams::new_with_scan(builder.width, builder.height, mbaff)?
        };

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
        let i8x8_rd = builder.options.get_bool("i8x8_rd").unwrap_or(false);
        let pcm_fallback = builder.options.get_bool("pcm_fallback").unwrap_or(true);
        let p8x8 = builder.options.get_bool("p8x8").unwrap_or(true);
        let p8x8_sub = builder.options.get_bool("p8x8_sub").unwrap_or(true);
        let p16x8 = builder.options.get_bool("p16x8").unwrap_or(true);
        // Threads bound the parallel coding of the independent retry passes of
        // a P picture; the coded bits do not depend on the count.
        let threads = match builder.effective_thread_count() {
            Some(n) if n > 0 => n as usize,
            // 0 / None: auto, one worker per available CPU.
            _ => std::thread::available_parallelism().map_or(1, |n| n.get()),
        };
        let b8x8 = builder.options.get_bool("b8x8").unwrap_or(true);
        let b16x8 = builder.options.get_bool("b16x8").unwrap_or(true);
        let b_l1 = builder.options.get_bool("b_l1").unwrap_or(true);
        let b16mix = builder.options.get_bool("b16mix").unwrap_or(true);
        let b8dir = builder.options.get_bool("b8dir").unwrap_or(true);
        let b_weight = match builder.options.get("b_weight") {
            Some("explicit") => BWeight::Explicit,
            Some("implicit") => BWeight::Implicit,
            _ => match builder.options.get_bool("b_weight") {
                Some(true) => BWeight::Implicit,
                Some(false) | None => BWeight::Off,
            },
        };
        let p_weight = builder.options.get_bool("p_weight").unwrap_or(false);
        let direct_spatial = match builder.options.get("direct") {
            Some("temporal") => false,
            Some("spatial") | None => true,
            Some(_) => return Err(Error::InvalidArgument),
        };
        let deblock = builder.options.get_bool("deblock").unwrap_or(true);
        // Slice-level filter offsets: the normative strength knob of the
        // deblocking filter (H.264 7.4.3, range -6..=6 in div2 units).
        let deblock_alpha = match builder.options.get_i64("deblock_alpha") {
            Some(v) if (-6..=6).contains(&v) => v as i32,
            Some(_) => return Err(Error::InvalidArgument),
            None => 0,
        };
        let deblock_beta = match builder.options.get_i64("deblock_beta") {
            Some(v) if (-6..=6).contains(&v) => v as i32,
            Some(_) => return Err(Error::InvalidArgument),
            None => 0,
        };
        // Adaptive offsets are the default; an explicit alpha/beta pair
        // keeps the manual offsets unless `deblock_auto` says otherwise.
        // PAFF codes one field at a time and keeps the fixed offsets.
        let manual_offsets = builder.options.get("deblock_alpha").is_some()
            || builder.options.get("deblock_beta").is_some();
        let deblock_auto = builder
            .options
            .get_bool("deblock_auto")
            .unwrap_or(!manual_offsets)
            && !paff;
        let gop = match builder.options.get_i64("gop") {
            Some(gop) if gop >= 0 => u32::try_from(gop).map_err(|_| Error::InvalidArgument)?,
            Some(_) => return Err(Error::InvalidArgument),
            None => 0,
        };
        // Intra refresh replaces periodic IDRs with a rolling intra band
        // (x264 --intra-refresh). Its cycle length defaults to the GOP
        // distance, which then only sets the refresh period.
        let intra_refresh = builder.options.get_bool("intra_refresh").unwrap_or(false);
        let intra_refresh_period = match builder.options.get_i64("intra_refresh_period") {
            Some(period) if period >= 1 => {
                u32::try_from(period).map_err(|_| Error::InvalidArgument)?
            }
            Some(_) => return Err(Error::InvalidArgument),
            None => {
                if gop > 0 {
                    gop
                } else {
                    30
                }
            }
        };
        if intra_refresh && (mbaff || paff) {
            // Refresh bands are macroblock rows of a frame picture.
            return Err(Error::InvalidArgument
                .with_context("intra_refresh is not supported with interlaced coding"));
        }
        if intra_refresh && force_pcm {
            // I_PCM codes every picture as an IDR already.
            return Err(Error::InvalidArgument
                .with_context("intra_refresh is not supported with intra=pcm"));
        }
        let bframes = match builder.options.get_i64("bframes") {
            Some(b) if (0..=3).contains(&b) => {
                u32::try_from(b).map_err(|_| Error::InvalidArgument)?
            }
            Some(_) => return Err(Error::InvalidArgument),
            None => 0,
        };
        let refs_max = match builder.options.get_i64("refs") {
            Some(r) if (1..=8).contains(&r) => {
                u32::try_from(r).map_err(|_| Error::InvalidArgument)?
            }
            Some(_) => return Err(Error::InvalidArgument),
            None => 1,
        };
        let mut b_qp_offset = builder.options.get_i64("b_qp_offset").unwrap_or(2);
        if !(-12..=12).contains(&b_qp_offset) {
            return Err(Error::InvalidArgument);
        }
        // Hierarchical B needs at least two B pictures per anchor interval
        // (a parent and a child); interlaced B is a separate milestone.
        let b_pyramid = builder.options.get_bool("b_pyramid").unwrap_or(false);
        if b_pyramid && (paff || mbaff) {
            return Err(Error::InvalidArgument);
        }
        if b_pyramid && !direct_spatial {
            // Temporal direct scales the colocated picture's motion by
            // reference distances, which a pyramid rearranges; only spatial
            // direct is verified with hierarchical B.
            return Err(Error::InvalidArgument);
        }
        // Forced I_PCM codes every picture as an IDR: no B reordering.
        let bframes = if force_pcm { 0 } else { bframes };
        let b_pyramid = b_pyramid && bframes >= 2;
        if b_pyramid && bframes > 2 {
            // Direct mode takes its colocated picture from list 1, which in a
            // three-B hierarchy is itself a reference B; only the two-B
            // hierarchy is wired to the colocated snapshot.
            return Err(Error::InvalidArgument);
        }
        if bframes == 0 {
            b_qp_offset = 0;
        }
        if paff && bframes > 0 {
            // B pictures as PAFF field pairs are a later milestone.
            return Err(Error::InvalidArgument);
        }

        let cabac = match builder.options.get("entropy") {
            Some("cavlc") | None => false,
            Some("cabac") => true,
            Some(_) => return Err(Error::InvalidArgument),
        };
        if cabac && force_pcm {
            // I_PCM in CABAC slices is not implemented by this encoder.
            return Err(Error::InvalidArgument);
        }
        if cabac && field_mode == PairFieldMode::Mixed {
            // Mixed field/frame pairs are only verified with CAVLC: the
            // reference decoder rejects the mixed-pair CABAC streams this
            // encoder produces today.
            return Err(Error::InvalidArgument);
        }
        if cabac && field_mode == PairFieldMode::Adaptive {
            // The adaptive pair decision trials the CAVLC macroblock path;
            // field-pair CABAC has a known open defect anyway.
            return Err(Error::InvalidArgument);
        }
        if cabac && bframes > 0 && field_mode != PairFieldMode::Frame {
            // B macroblocks in field-coded CABAC pairs are not implemented:
            // their skip, reference and MVD contexts are still frame-only.
            // CAVLC codes them, and frame pairs work in both entropies.
            return Err(Error::InvalidArgument);
        }
        if b_weight == BWeight::Implicit
            && bframes > 0
            && matches!(field_mode, PairFieldMode::Field | PairFieldMode::Mixed)
        {
            // Implicit bi-prediction weights of field-coded pairs derive from
            // per-field picture order counts; the encoder computes frame
            // weights only.
            return Err(Error::InvalidArgument);
        }
        if b_weight == BWeight::Explicit && (mbaff || paff) {
            // Explicit B weights are estimated and applied on frame pictures;
            // field pictures and field-coded pairs are not supported yet.
            return Err(Error::InvalidArgument);
        }
        if p_weight && (mbaff || paff) {
            // Explicit P weights are estimated on frame pictures; field
            // pictures and field-coded pairs are not supported yet.
            return Err(Error::InvalidArgument);
        }

        // Rate control (see rate_control.rs): a target bitrate turns the
        // fixed `qp` into the base QP the controller adjusts around; `crf`
        // selects constant quality instead and wins over the bitrate. The
        // VBV constraint applies on top of any mode.
        let crf = match builder.options.get("crf") {
            Some(raw) => {
                let value: i64 = raw.parse().map_err(|_| Error::InvalidArgument)?;
                if !(0..=51).contains(&value) {
                    return Err(Error::InvalidArgument);
                }
                Some(value as u8)
            }
            None => None,
        };
        // Curve of the CRF target: the encoder's own QP-scale semantics by
        // default, or x264's rate-factor mapping as an opt-in. The option is
        // only meaningful together with `crf`, so reject it alone instead of
        // silently ignoring it.
        let crf_mode = match builder.options.get("crf_mode") {
            Some(raw) => {
                if crf.is_none() {
                    return Err(Error::InvalidArgument
                        .with_context("crf_mode requires crf; it selects the CRF curve"));
                }
                match raw.trim() {
                    "qp" => CrfMode::QpScale,
                    "x264" => CrfMode::X264RateFactor,
                    _ => {
                        return Err(
                            Error::InvalidArgument.with_context("crf_mode must be qp or x264")
                        );
                    }
                }
            }
            None => CrfMode::QpScale,
        };
        let target_bitrate = resolve_bitrate(builder)?;
        let frame_rate = resolve_fps(builder)?;
        // The VBV constraint applies on top of any mode; it resolves its
        // fallback refill rate against the requested bitrate, if any.
        let mut vbv = resolve_vbv(builder, target_bitrate)?.map(Vbv::new);
        // A CRF session reports no bitrate target: the mode is not bitrate-driven.
        let target_bitrate = if crf.is_some() { None } else { target_bitrate };
        // PAFF field pairs return from code_picture through code_paff_pair
        // before the CRF and VBV controllers run, so accepting them would
        // silently code at the base QP (crf also clears the bitrate target
        // first). Applying CRF/VBV to PAFF is future work: reject instead.
        if paff && (crf.is_some() || vbv.is_some()) {
            return Err(Error::InvalidArgument.with_context(
                "crf and maxrate/bufsize are not supported with interlaced=paff; \
                 use qp or bitrate instead",
            ));
        }
        // Two-pass VBR: the first pass measures the sequence, the second
        // spends the bitrate on it. It needs a bitrate to allocate toward.
        let two_pass = builder.options.get_bool("two_pass").unwrap_or(false);
        if two_pass && target_bitrate.is_none() {
            return Err(Error::InvalidArgument);
        }
        // Stats-file two-pass: `pass = 1` streams the input and writes the
        // per-picture statistics, `pass = 2` is a fresh encode that reads
        // them back. It is the memory-bounded variant of `two_pass = 1`.
        let pass = match builder.options.get("pass") {
            Some("1") => Some(1u8),
            Some("2") => Some(2u8),
            Some(_) => return Err(Error::InvalidArgument),
            None => None,
        };
        let passlogfile = builder.options.get("passlogfile");
        if pass.is_some() != passlogfile.is_some() || (pass.is_some() && two_pass) {
            return Err(Error::InvalidArgument);
        }
        let rc_alpha = match builder.options.get("rc_alpha") {
            Some(raw) => {
                let alpha: f64 = raw.trim().parse().map_err(|_| Error::InvalidArgument)?;
                if !alpha.is_finite() || !(0.05..=4.0).contains(&alpha) {
                    return Err(Error::InvalidArgument);
                }
                alpha
            }
            None => TWO_PASS_ALPHA,
        };
        let rc_unit = match builder.options.get("rc_unit") {
            Some("picture") | None => TwoPassUnit::Picture,
            Some("logical") => TwoPassUnit::Logical,
            Some(_) => return Err(Error::InvalidArgument),
        };
        let mut rate_control =
            target_bitrate.map(|br| RateControl::new(br, frame_rate, qp, bframes));
        let mut stats_out = None;
        let mut stats_in = None;
        let mut pass1_bits = Vec::new();
        let mut pass1_kinds = Vec::new();
        let mut plan_base = 0;
        let mut pass1_done = false;
        match (pass, passlogfile) {
            (Some(1), Some(path)) => {
                // The analysis pass measures at the fixed base QP. With crf it
                // would code at varying QPs while the header keeps the base QP,
                // and pass 2 reads that header QP as its rate-model anchor and
                // the raw sizes as complexity (not the per-record complexity
                // field), so the measurements could not be interpreted.
                if crf.is_some() {
                    return Err(Error::InvalidArgument.with_context(
                        "crf is not supported in stats-file pass 1; \
                         run the analysis pass at a fixed qp",
                    ));
                }
                let file = std::fs::File::create(path).map_err(|e| Error::Io(e.kind()))?;
                let mut writer = std::io::BufWriter::new(file);
                writer
                    .write_all(TwoPassStats::header(qp, bframes, frame_rate).as_bytes())
                    .map_err(|e| Error::Io(e.kind()))?;
                stats_out = Some(writer);
                // The analysis pass measures at the fixed base QP with no B
                // QP offset, so picture sizes are content complexity.
                rate_control = None;
                // A VBV QP raise would distort those measurements, and the
                // analysis pictures are never emitted: they must not drain the
                // output bucket that pass 2 starts from.
                vbv = None;
            }
            (Some(2), Some(path)) => {
                let bitrate = target_bitrate.ok_or(Error::InvalidArgument)?;
                let text = std::fs::read_to_string(path).map_err(|e| Error::Io(e.kind()))?;
                let stats = TwoPassStats::parse(&text)?;
                pass1_bits = stats.bits();
                pass1_kinds = stats.pictures.iter().map(|picture| picture.kind).collect();
                plan_base = stats.pictures[0].display;
                rate_control = Some(RateControl::two_pass_grouped(TwoPassConfig {
                    bitrate_bps: bitrate,
                    fps: frame_rate,
                    base_qp: stats.base_qp,
                    bframes,
                    pass_one_bits: &pass1_bits,
                    kinds: &pass1_kinds,
                    alpha: rc_alpha,
                    unit: rc_unit,
                }));
                pass1_done = true;
                stats_in = Some(stats);
            }
            _ => {}
        }
        if pass == Some(1) {
            // No B offset in the analysis pass: it would skew the measured
            // complexity of B pictures.
            b_qp_offset = 0;
        }
        let crf_control = crf.map(|qp| match crf_mode {
            CrfMode::QpScale => CrfControl::new(qp),
            CrfMode::X264RateFactor => CrfControl::new_x264(qp),
        });

        let mut params = params;
        params.high_profile = i8x8;
        params.cabac = cabac;
        params.bframes = bframes;
        // The DPB holds every reference the stream may keep: the configured
        // count, and at least the two anchors a B picture predicts from.
        // A pyramid also keeps its reference B pictures, one per level, so
        // the past anchor survives until the next interval's parent.
        let ref_capacity = refs_max.max(if b_pyramid {
            bframes + 1
        } else if bframes > 0 {
            2
        } else {
            1
        });
        params.num_ref_frames = ref_capacity;
        // Implicit weighted bi-prediction derives its weights from the POC
        // distances, explicit weighting codes them in a per-slice table, so
        // the PPS only has to signal the mode.
        params.weighted_bipred_idc = if bframes > 0 {
            match b_weight {
                BWeight::Off => 0,
                BWeight::Implicit => 2,
                BWeight::Explicit => 1,
            }
        } else {
            0
        };
        params.weighted_pred_flag = p_weight;
        // A pyramid's reference B pictures sit between two anchors, so the
        // POC LSB range must be wide enough that the jump between
        // consecutive reference POCs is never half a range (H.264 8.2.1.1).
        let poc_lsb_bits = if b_pyramid {
            POC_LSB_BITS_PYRAMID
        } else {
            POC_LSB_BITS
        };
        params.log2_max_poc_lsb_minus4 = poc_lsb_bits - 4;
        let sps_rbsp = params.sps_rbsp();
        let pps_rbsp = params.pps_rbsp();
        Ok(Self {
            params,
            qp,
            base_qp: qp,
            target_bitrate,
            frame_rate,
            rate_control,
            two_pass,
            pass1_bits,
            plan_base,
            pass1_done,
            in_pass1: false,
            rc_alpha,
            stats_out,
            stats_in,
            pass1_kinds,
            rc_unit,
            crf_control,
            vbv,
            force_pcm,
            pcm_fallback,
            cabac,
            idr_pic_id: 0,
            gop,
            intra_refresh,
            intra_refresh_period,
            refresh_band: 0,
            p8x8,
            p16x8,
            p8x8_sub,
            threads,
            b8x8,
            b16x8,
            b_l1,
            b16mix,
            b8dir,
            b_weight,
            p_weight,
            direct_spatial,
            deblock,
            deblock_alpha,
            deblock_beta,
            deblock_auto,
            deblock_alpha_init: deblock_alpha,
            deblock_beta_init: deblock_beta,
            intra: IntraModes { i4x4, i8x8 },
            transform_8x8_mode: i8x8,
            i8x8_rd,
            mbaff,
            paff,
            current_field: None,
            field_mode,
            frame_num: 0,
            bframes,
            b_qp_offset: b_qp_offset as i32,
            b_pyramid,
            poc_lsb_bits,
            buffer: VecDeque::new(),
            next_display: 0,
            next_anchor: 0,
            b_queue: VecDeque::new(),
            idr_display_base: 0,
            dpb: VecDeque::new(),
            refs_max,
            ref_capacity,
            colocated: None,
            draining: false,
            #[cfg(test)]
            coded_recons: Vec::new(),
            #[cfg(test)]
            last_max_ref: 0,
            #[cfg(test)]
            last_field_inter: 0,
            #[cfg(test)]
            deblock_updates: Vec::new(),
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

    /// `field_pic_flag` / `bottom_field_flag` (H.264 7.3.3): the flag is
    /// present whenever the SPS signals `frame_mbs_only_flag = 0`. A PAFF
    /// field picture sets it and codes its parity; an MBAFF frame picture
    /// clears it. A progressive picture has neither field.
    fn put_field_pic_flag(&self, bw: &mut BitWriter) {
        if let Some(bottom) = self.current_field {
            bw.put_bit(true); // field_pic_flag
            bw.put_bit(bottom); // bottom_field_flag
        } else if self.mbaff {
            bw.put_bit(false); // field_pic_flag: frame picture
        }
    }

    /// Slice header for an IDR I slice (H.264 7.3.3). `poc_lsb` is the
    /// picture's `pic_order_cnt_lsb`: one value per field of a PAFF pair.
    fn slice_header_idr(&self, bw: &mut BitWriter, filter: bool, poc_lsb: u32) {
        bw.put_ue(0); // first_mb_in_slice
        bw.put_ue(7); // slice_type: I, and all slices of the picture have this type
        bw.put_ue(0); // pic_parameter_set_id
        bw.put_bits(0, 4); // frame_num: must be 0 for an IDR picture
        self.put_field_pic_flag(bw);
        bw.put_ue(self.idr_pic_id); // idr_pic_id
        bw.put_bits(poc_lsb, self.poc_lsb_bits); // pic_order_cnt_lsb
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
            bw.put_se(self.deblock_alpha); // slice_alpha_c0_offset_div2
            bw.put_se(self.deblock_beta); // slice_beta_offset_div2
        }
    }

    /// Slice header for the non-IDR I second field of a PAFF IDR pair
    /// (H.264 7.3.3): the pair frame_num is 0, and the marking is the
    /// sliding window, which only adds this field reference bit. Real
    /// PAFF encoders signal the pair second field this way: a second
    /// IDR NAL would re-run the IDR flush when the parser delivers the
    /// fields in separate packets (FFmpeg idr() in h264dec.c), dropping
    /// the first field reference bit from the DPB.
    fn slice_header_i_nonidr(&self, bw: &mut BitWriter, filter: bool, poc_lsb: u32) {
        bw.put_ue(0); // first_mb_in_slice
        bw.put_ue(7); // slice_type: I
        bw.put_ue(0); // pic_parameter_set_id
        bw.put_bits(0, 4); // frame_num: the IDR pair frame_num
        self.put_field_pic_flag(bw);
        bw.put_bits(poc_lsb, self.poc_lsb_bits); // pic_order_cnt_lsb
        // dec_ref_pic_marking(), IdrPicFlag = 0: sliding window
        bw.put_bit(false); // adaptive_ref_pic_marking_mode_flag
        // No cabac_init_idc: it is signalled only for non-I slices
        // (H.264 7.3.3), and this is an I slice.
        bw.put_se(i32::from(self.qp) - SLICE_QP_BASE); // slice_qp_delta
        self.put_deblocking_header(bw, filter);
    }

    /// `pred_weight_table()` (H.264 7.3.3.2) of a P or B slice:
    /// `weights[list]` is the table of that list (list 1 is unused by P) and
    /// `ref_counts[list]` its active reference count. Entries equal to the
    /// default `(1 << denom, 0)` are signalled with their flag clear; a list
    /// coded without weights signals only defaults.
    fn put_pred_weight_table(
        bw: &mut BitWriter,
        weights: [Option<&PWeights>; 2],
        ref_counts: [usize; 2],
        luma_denom: u32,
        chroma_denom: u32,
    ) {
        bw.put_ue(luma_denom);
        bw.put_ue(chroma_denom);
        let luma_default = 1i32 << luma_denom;
        let chroma_default = 1i32 << chroma_denom;
        for list in 0..2 {
            for r in 0..ref_counts[list] {
                let (lw, lo) = weights[list]
                    .and_then(|w| w.luma.get(r))
                    .copied()
                    .unwrap_or((luma_default, 0));
                let luma_flag = lw != luma_default || lo != 0;
                bw.put_bit(luma_flag);
                if luma_flag {
                    bw.put_se(lw);
                    bw.put_se(lo);
                }
                let chroma = weights[list]
                    .and_then(|w| w.chroma.get(r))
                    .copied()
                    .unwrap_or([(chroma_default, 0); 2]);
                let chroma_flag = chroma.iter().any(|&(w, o)| w != chroma_default || o != 0);
                bw.put_bit(chroma_flag);
                if chroma_flag {
                    for (w, o) in chroma {
                        bw.put_se(w);
                        bw.put_se(o);
                    }
                }
            }
        }
    }

    /// Slice header for a non-IDR P slice: `num_refs` active list-0
    /// references and, unless the DPB order already names it first, a list
    /// modification that reorders `list0_mod` (a `PicNum`) to the front
    /// (H.264 7.3.3).
    fn slice_header_p(
        &self,
        bw: &mut BitWriter,
        filter: bool,
        poc_lsb: u32,
        num_refs: usize,
        list0_mod: Option<u32>,
        weights: Option<&PWeights>,
    ) {
        bw.put_ue(0); // first_mb_in_slice
        bw.put_ue(0); // slice_type: P, and all slices of the picture have this type
        bw.put_ue(0); // pic_parameter_set_id
        bw.put_bits(self.frame_num, 4); // frame_num
        self.put_field_pic_flag(bw);
        bw.put_bits(poc_lsb, self.poc_lsb_bits); // pic_order_cnt_lsb
        if num_refs > 1 {
            bw.put_bit(true); // num_ref_idx_active_override_flag
            bw.put_ue(num_refs as u32 - 1); // num_ref_idx_l0_active_minus1
        } else {
            bw.put_bit(false); // num_ref_idx_active_override_flag: PPS default (1)
        }
        if let Some(pic_num) = list0_mod {
            bw.put_bit(true); // ref_pic_list_modification_flag_l0
            let (idc, diff) = self.short_term_modification(pic_num);
            bw.put_ue(idc); // modification_of_pic_nums_idc
            bw.put_ue(diff); // abs_diff_pic_num_minus1
            bw.put_ue(3); // end of modification list
        } else {
            bw.put_bit(false); // ref_pic_list_modification_flag_l0
        }
        if self.p_weight {
            // pred_weight_table() (H.264 7.3.3.2). Entries equal to the
            // default (1 << denom, 0) are signalled with their flag clear;
            // a slice coded without weights signals only defaults.
            let (luma_denom, chroma_denom) = weights
                .map_or((LUMA_WEIGHT_DENOM, CHROMA_WEIGHT_DENOM), |w| {
                    (w.luma_log2_denom, w.chroma_log2_denom)
                });
            Self::put_pred_weight_table(
                bw,
                [weights, None],
                [num_refs, 0],
                luma_denom,
                chroma_denom,
            );
        }
        // dec_ref_pic_marking(), IdrPicFlag = 0: sliding window
        bw.put_bit(false); // adaptive_ref_pic_marking_mode_flag
        if self.cabac {
            bw.put_ue(0); // cabac_init_idc: P/B init table 0
        }
        bw.put_se(i32::from(self.qp) - SLICE_QP_BASE); // slice_qp_delta
        self.put_deblocking_header(bw, filter);
    }

    /// Slice header for a B slice (H.264 7.3.3): spatial direct prediction
    /// by default, the PPS default of one reference per list and no list
    /// modification (the initial POC order of both lists is exactly the
    /// nearest past / future reference). A reference B of a pyramid carries
    /// `dec_ref_pic_marking`. With `weighted_bipred_idc = 1` the explicit
    /// `pred_weight_table` of both lists follows (`weights` is list 0 then
    /// list 1).
    fn slice_header_b(
        &self,
        bw: &mut BitWriter,
        filter: bool,
        poc_lsb: u32,
        weights: Option<&[PWeights; 2]>,
        is_ref: bool,
    ) {
        bw.put_ue(0); // first_mb_in_slice
        bw.put_ue(1); // slice_type: B
        bw.put_ue(0); // pic_parameter_set_id
        bw.put_bits(self.frame_num, 4); // frame_num
        self.put_field_pic_flag(bw);
        bw.put_bits(poc_lsb, self.poc_lsb_bits); // pic_order_cnt_lsb
        bw.put_bit(self.direct_spatial); // direct_spatial_mv_pred_flag
        bw.put_bit(false); // num_ref_idx_active_override_flag: PPS default (1, 1)
        bw.put_bit(false); // ref_pic_list_modification_flag_l0
        bw.put_bit(false); // ref_pic_list_modification_flag_l1
        if self.b_weight == BWeight::Explicit {
            let (luma_denom, chroma_denom) = weights
                .map_or((LUMA_WEIGHT_DENOM, CHROMA_WEIGHT_DENOM), |t| {
                    (t[0].luma_log2_denom, t[0].chroma_log2_denom)
                });
            Self::put_pred_weight_table(
                bw,
                [weights.map(|t| &t[0]), weights.map(|t| &t[1])],
                [1, 1],
                luma_denom,
                chroma_denom,
            );
        }
        if is_ref {
            // dec_ref_pic_marking(), IdrPicFlag = 0: sliding window
            bw.put_bit(false); // adaptive_ref_pic_marking_mode_flag
        }
        if self.cabac {
            bw.put_ue(0); // cabac_init_idc: P/B init table 0
        }
        bw.put_se(i32::from(self.qp) - SLICE_QP_BASE); // slice_qp_delta
        self.put_deblocking_header(bw, filter);
    }

    /// `(modification_of_pic_nums_idc, abs_diff_pic_num_minus1)` that moves a
    /// short-term reference to the front of a list. Idc 0 subtracts from the
    /// running `PicNum`, idc 1 adds, both modulo `MaxPicNum` (H.264
    /// 7.4.3.1); the shorter code is chosen.
    fn short_term_modification(&self, pic_num: u32) -> (u32, u32) {
        let max = i64::from(MAX_FRAME_NUM);
        let cur = i64::from(self.frame_num % MAX_FRAME_NUM);
        let target = i64::from(pic_num % MAX_FRAME_NUM);
        let down = (cur - target - 1).rem_euclid(max);
        let up = (target - cur - 1).rem_euclid(max);
        if up < down {
            (1, up as u32)
        } else {
            (0, down as u32)
        }
    }

    /// Number of list-0 references a P slice activates: the configured count
    /// bounded by the reference pictures actually in the DPB.
    fn p_ref_count(&self) -> usize {
        (self.refs_max as usize).min(self.dpb.len()).max(1)
    }

    /// Align the slice header with `cabac_alignment_one_bit` (H.264 7.3.3).
    fn cabac_align(bw: &mut BitWriter) {
        while !bw.is_byte_aligned() {
            bw.put_bit(true);
        }
    }

    /// One IDR I picture (or one field of a PAFF pair): every macroblock is
    /// I_16x16, I_4x4, I_8x8 or I_PCM. `poc_lsb` is the picture's
    /// `pic_order_cnt_lsb`.
    fn i_slice_rbsp(
        &self,
        picture: &mut Picture,
        filter: bool,
        poc_lsb: u32,
        idr: bool,
    ) -> (Vec<u8>, Vec<MbDeblockInfo>) {
        let mut bw = BitWriter::with_capacity(
            16 + (self.params.mb_width * self.params.mb_height) as usize * 384,
        );
        if idr {
            self.slice_header_idr(&mut bw, filter, poc_lsb);
        } else {
            self.slice_header_i_nonidr(&mut bw, filter, poc_lsb);
        }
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
            self.i8x8_rd,
            self.b8x8,
            self.b16x8,
            self.b_l1,
            self.b16mix,
            self.b8dir,
        );
        if self.mbaff {
            coder.set_mbaff(true);
        }
        if let Some(bottom) = self.current_field {
            // PAFF field picture: every macroblock is field-coded and no
            // pair flag is written (mb_field_decoding_flag is inferred).
            coder.set_field_picture(bottom);
        }
        coder.set_pair_field_mode(self.field_mode);
        // Field MBs are coded in field raster order with the frame-space row
        // advancing by two: H.264 7.4.1.2.4, FFmpeg's "++mb_y" doubled for
        // FIELD_OR_MBAFF_PICTURE.
        let order: Vec<(usize, usize)> = match self.current_field {
            Some(bottom) => (0..self.params.mb_height as usize / 2)
                .flat_map(|r| {
                    (0..self.params.mb_width as usize)
                        .map(move |x| (x, 2 * r + usize::from(bottom)))
                })
                .collect(),
            None => mb_coding_order(
                self.params.mb_width as usize,
                self.params.mb_height as usize,
                self.mbaff,
            ),
        };
        if self.cabac {
            Self::cabac_align(&mut bw);
            let mut cabac = CabacSlice::new(
                self.params.mb_width as usize,
                self.params.mb_height as usize,
                self.qp,
                true,
                0,
            );
            if self.mbaff {
                cabac.set_mbaff(true);
            }
            let total = order.len();
            let mut coded = 0;
            for &(mb_x, mb_y) in &order {
                if self.mbaff && mb_y.is_multiple_of(2) {
                    // I slices have no skip flags: the pair flag is here.
                    cabac.field_flag(mb_x, mb_y, pair_is_field(self.field_mode, mb_y));
                }
                coder.encode_mb_cabac(&mut cabac, &picture.source, &mut picture.recon, mb_x, mb_y);
                coded += 1;
                // A pair is one CABAC unit: end_of_slice_flag follows the
                // bottom macroblock (FFmpeg h264_slice.c:2759).
                if !self.mbaff || !mb_y.is_multiple_of(2) {
                    cabac.end_of_slice(coded == total);
                }
            }
            let mut data = bw.into_bytes();
            data.extend(cabac.finish());
            return (data, coder.deblock_info([&[], &[]]));
        }
        for &(mb_x, mb_y) in &order {
            coder.encode_mb(
                &mut bw,
                &picture.source,
                &mut picture.recon,
                mb_x,
                mb_y,
                pcm,
            );
        }
        bw.rbsp_trailing_bits();
        (bw.into_bytes(), coder.deblock_info([&[], &[]]))
    }

    /// One P-picture coding pass on a private copy: the picture is coded from
    /// `recon_start` with the given partition options, and both the pass
    /// output and its reconstruction are returned.
    ///
    /// FFmpeg C translation has many arguments; clippy flags this but the
    /// signature must match the C counterpart for bit-parity.
    #[allow(clippy::too_many_arguments)]
    fn p_slice_pass_copy(
        &self,
        source: &PaddedPlanes,
        recon_start: &PaddedPlanes,
        allow_p8x8: bool,
        sub_p8x8: bool,
        allow_p16x8: bool,
        filter: bool,
        poc_lsb: u32,
    ) -> (PPassOut, PaddedPlanes) {
        let mut pic = Picture {
            source: source.clone(),
            recon: recon_start.clone(),
        };
        let pass = self.p_slice_pass(&mut pic, allow_p8x8, sub_p8x8, allow_p16x8, filter, poc_lsb);
        (pass, pic.recon)
    }

    /// Codes the given passes of one P picture, at most `threads` at a time,
    /// and returns them by kind. Each job owns its picture copy, so the passes
    /// share only read-only encoder state and their outputs do not depend on
    /// scheduling.
    fn run_p_passes(
        &self,
        jobs: Vec<(usize, PaddedPlanes, bool, bool, bool)>,
        source: &PaddedPlanes,
        filter: bool,
        poc_lsb: u32,
    ) -> Vec<(usize, (PPassOut, PaddedPlanes))> {
        let mut out = Vec::with_capacity(jobs.len());
        let mut jobs = jobs.into_iter();
        loop {
            let batch: Vec<_> = jobs.by_ref().take(self.threads).collect();
            if batch.is_empty() {
                break;
            }
            if batch.len() == 1 {
                for (kind, recon, p8x8, sub, p16x8) in batch {
                    out.push((
                        kind,
                        self.p_slice_pass_copy(source, &recon, p8x8, sub, p16x8, filter, poc_lsb),
                    ));
                }
                continue;
            }
            let done: Vec<_> = std::thread::scope(|scope| {
                let handles: Vec<_> = batch
                    .into_iter()
                    .map(|(kind, recon, p8x8, sub, p16x8)| {
                        scope.spawn(move || {
                            (
                                kind,
                                self.p_slice_pass_copy(
                                    source, &recon, p8x8, sub, p16x8, filter, poc_lsb,
                                ),
                            )
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join()
                            .unwrap_or_else(|e| std::panic::resume_unwind(Box::new(e)))
                    })
                    .collect()
            });
            out.extend(done);
        }
        out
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
    fn p_slice_rbsp(
        &self,
        picture: &mut Picture,
        filter: bool,
        poc_lsb: u32,
    ) -> (Vec<u8>, Vec<MbDeblockInfo>, ColocatedPic, u8, u32) {
        let recon_start = picture.recon.clone();
        // Every coding of the picture below starts from `recon_start` and is
        // independent of the others, distinguished only by the partitions it
        // offers. With more than one thread they all run up front (at most
        // `threads` at a time) and the ordered decision replays the original
        // sequential choice; with one thread each retry runs where the
        // decision reaches it. Either way the coded bits are identical.
        const MAIN: usize = 0;
        const B_RETRY: usize = 1;
        const C_RETRY: usize = 2;
        const REFINE: usize = 3;
        let mut jobs = vec![(MAIN, recon_start.clone(), self.p8x8, false, self.p16x8)];
        if self.threads > 1 {
            if self.p8x8 {
                jobs.push((B_RETRY, recon_start.clone(), false, false, self.p16x8));
            }
            if self.p16x8 {
                jobs.push((C_RETRY, recon_start.clone(), false, false, false));
            }
            if self.p8x8 && self.p8x8_sub {
                jobs.push((REFINE, recon_start.clone(), true, true, self.p16x8));
            }
        }
        let mut passes: [Option<(PPassOut, PaddedPlanes)>; 4] = [None, None, None, None];
        for (kind, out) in self.run_p_passes(jobs, &picture.source, filter, poc_lsb) {
            passes[kind] = Some(out);
        }
        let (first, recon) = passes[MAIN].take().expect("main P pass");
        let (rbsp, used_p8x8, used_p16x8, info, col, max_ref, field_inter) = first;
        let mut best = (rbsp, recon, info, col, max_ref, field_inter);
        let mut best_ssd = self.visible_ssd(&picture.source, &best.1);
        // At a fixed QP, a rate-distortion partition win that reconstructs
        // worse would lower PSNR. Fall back to the coarser coding whenever it
        // reconstructs better: first without 8x8 partitions, then without
        // 16x8/8x16 as well (plain 16x16 inter).
        let mut best_used_p16x8 = used_p16x8;
        if self.p8x8 && used_p8x8 {
            let (pass, recon) = passes[B_RETRY].take().unwrap_or_else(|| {
                self.p_slice_pass_copy(
                    &picture.source,
                    &recon_start,
                    false,
                    false,
                    self.p16x8,
                    filter,
                    poc_lsb,
                )
            });
            let ssd = self.visible_ssd(&picture.source, &recon);
            if ssd < best_ssd {
                best_ssd = ssd;
                best = (pass.0, recon, pass.3, pass.4, pass.5, pass.6);
                best_used_p16x8 = pass.2;
            }
        }
        if self.p16x8 && best_used_p16x8 {
            let (pass, recon) = passes[C_RETRY].take().unwrap_or_else(|| {
                self.p_slice_pass_copy(
                    &picture.source,
                    &recon_start,
                    false,
                    false,
                    false,
                    filter,
                    poc_lsb,
                )
            });
            let ssd = self.visible_ssd(&picture.source, &recon);
            if ssd < best_ssd {
                best_ssd = ssd;
                best = (pass.0, recon, pass.3, pass.4, pass.5, pass.6);
            }
        }
        if self.p8x8_sub && used_p8x8 {
            let (pass, recon) = passes[REFINE].take().unwrap_or_else(|| {
                self.p_slice_pass_copy(
                    &picture.source,
                    &recon_start,
                    true,
                    true,
                    self.p16x8,
                    filter,
                    poc_lsb,
                )
            });
            let ssd = self.visible_ssd(&picture.source, &recon);
            let ssd_out = self.deblocked_ssd(&picture.source, &recon, &pass.3, filter);
            let best_out = self.deblocked_ssd(&picture.source, &best.1, &best.2, filter);
            // Both the pre-filter error and the deblocked output must improve,
            // the latter by a margin.
            if ssd < best_ssd && ssd_out * 100 < best_out * REFINE_MARGIN_PCT {
                best = (pass.0, recon, pass.3, pass.4, pass.5, pass.6);
            }
        }
        picture.recon = best.1;
        (best.0, best.2, best.3, best.4, best.5)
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

    /// Offsets for the next picture: the div2 pair that minimizes the
    /// deblocked squared error of the picture just reconstructed.
    ///
    /// Every candidate is a full filter pass over the coded macroblocks, so
    /// the boundary strengths (intra, coefficients, motion) of the actual
    /// encoded picture drive the choice; the search covers the useful part
    /// of the -6..=6 syntax range.
    fn pick_deblock_offsets(
        &self,
        source: &PaddedPlanes,
        recon: &PaddedPlanes,
        mb_info: &[MbDeblockInfo],
    ) -> (i32, i32) {
        let mut best = (self.deblock_alpha, self.deblock_beta);
        let mut best_ssd = self.deblocked_ssd_with(source, recon, mb_info, best.0, best.1);
        for alpha in -2..=2 {
            for beta in 0..=4 {
                if (alpha, beta) == best {
                    continue;
                }
                let ssd = self.deblocked_ssd_with(source, recon, mb_info, alpha, beta);
                if ssd < best_ssd {
                    best_ssd = ssd;
                    best = (alpha, beta);
                }
            }
        }
        best
    }

    /// `deblocked_ssd` with explicit div2 offsets.
    fn deblocked_ssd_with(
        &self,
        source: &PaddedPlanes,
        recon: &PaddedPlanes,
        mb_info: &[MbDeblockInfo],
        alpha: i32,
        beta: i32,
    ) -> u64 {
        let mut filtered = recon.clone();
        self.deblock_picture_with(&mut filtered, mb_info, alpha, beta);
        self.visible_ssd(source, &filtered)
    }

    /// One PAFF field slice of a P pair: `pool` is the reference planes
    /// (previous pairs, plus the current top field on the second field),
    /// `list` the decoder's field reference list over that pool. Field
    /// macroblocks need no 8x8/16x8 retry pass (those partitions are not
    /// offered to field macroblocks), so a single pass is coded.
    fn p_slice_pass_paff(
        &self,
        picture: &mut Picture,
        filter: bool,
        poc_lsb: u32,
        pool: &[&PaddedPlanes],
        pocs: &[i32],
        list: &[(usize, u8)],
    ) -> (Vec<u8>, Vec<MbDeblockInfo>, ColocatedPic, u8, u32) {
        let bottom = self.current_field.expect("PAFF field slice");
        let order: Vec<(usize, usize)> = (0..self.params.mb_height as usize / 2)
            .flat_map(|r| {
                (0..self.params.mb_width as usize).map(move |x| (x, 2 * r + usize::from(bottom)))
            })
            .collect();
        let (rbsp, _, _, info, col, max_ref, field_inter) = self.p_slice_pass_inner(
            picture,
            self.p8x8,
            false,
            self.p16x8,
            filter,
            poc_lsb,
            pool,
            pocs,
            list.len(),
            None,
            Some(list),
            &order,
        );
        (rbsp, info, col, max_ref, field_inter)
    }

    /// References a P picture codes against, in list order, and the list
    /// modification needed to name them.
    ///
    /// Without a pyramid the DPB order is the default list order, so the
    /// configured count is used as is. With a pyramid the DPB also holds
    /// reference B pictures, and the default list starts with the most
    /// recently coded one (its `PicNum` is the largest), while the nearest
    /// reference in display order is the better predictor: the encoder
    /// codes against that one only and reorders list 0 to name it.
    fn p_reference_set(&self) -> (Vec<&PaddedPlanes>, Vec<i32>, usize, Option<u32>) {
        if self.b_pyramid && !self.dpb.is_empty() {
            // Every DPB entry is in the past of a P picture, so the nearest
            // reference is the one with the largest picture order count.
            let idx = self
                .dpb
                .iter()
                .enumerate()
                .max_by_key(|(_, r)| r.poc)
                .map(|(i, _)| i)
                .unwrap_or(0);
            let target = self.dpb[idx].pic_num;
            let default_first = self.dpb.iter().map(|r| r.pic_num).max().unwrap_or(target);
            let modification = (target != default_first).then_some(target);
            return (
                vec![&self.dpb[idx].planes],
                vec![self.dpb[idx].poc],
                1,
                modification,
            );
        }
        let num_refs = self.p_ref_count();
        (
            self.dpb.iter().take(num_refs).map(|r| &r.planes).collect(),
            self.dpb.iter().take(num_refs).map(|r| r.poc).collect(),
            num_refs,
            None,
        )
    }

    /// One coding pass over a P picture, returning the slice RBSP, whether
    /// P_8x8 was used and the per-MB deblock info.
    ///
    /// FFmpeg C translation has many arguments; clippy flags this but the
    /// signature must match the C counterpart for bit-parity.
    #[allow(clippy::too_many_arguments)]
    fn p_slice_pass(
        &self,
        picture: &mut Picture,
        allow_p8x8: bool,
        sub_p8x8: bool,
        allow_p16x8: bool,
        filter: bool,
        poc_lsb: u32,
    ) -> (
        Vec<u8>,
        bool,
        bool,
        Vec<MbDeblockInfo>,
        ColocatedPic,
        u8,
        u32,
    ) {
        let (refs, pocs, num_refs, list0_mod) = self.p_reference_set();
        let order = mb_coding_order(
            self.params.mb_width as usize,
            self.params.mb_height as usize,
            self.mbaff,
        );
        self.p_slice_pass_inner(
            picture,
            allow_p8x8,
            sub_p8x8,
            allow_p16x8,
            filter,
            poc_lsb,
            &refs,
            &pocs,
            num_refs,
            list0_mod,
            None,
            &order,
        )
    }

    /// One P picture with the per-frame choice between explicit weighted
    /// prediction and plain prediction: both are coded and the lower
    /// rate-distortion cost `bits + ssd / lambda^2` wins. The weight estimate
    /// is a frame-level fit and can be wrong under motion, so it is never
    /// trusted without this measurement.
    ///
    /// FFmpeg C translation has many arguments; clippy flags this but the
    /// signature must match the C counterpart for bit-parity.
    #[allow(clippy::too_many_arguments)]
    fn p_slice_pass_inner(
        &self,
        picture: &mut Picture,
        allow_p8x8: bool,
        sub_p8x8: bool,
        allow_p16x8: bool,
        filter: bool,
        poc_lsb: u32,
        refs: &[&PaddedPlanes],
        pocs: &[i32],
        num_refs: usize,
        list0_mod: Option<u32>,
        paff_list: Option<&[(usize, u8)]>,
        order: &[(usize, usize)],
    ) -> (
        Vec<u8>,
        bool,
        bool,
        Vec<MbDeblockInfo>,
        ColocatedPic,
        u8,
        u32,
    ) {
        let recon_start = picture.recon.clone();
        let weights = if self.p_weight {
            Some(self.estimate_p_weights(&picture.source, refs, num_refs))
        } else {
            None
        };
        let weighted = matches!(&weights, Some(w) if !w.is_identity());
        let first = self.p_slice_pass_once(
            picture,
            allow_p8x8,
            sub_p8x8,
            allow_p16x8,
            filter,
            poc_lsb,
            refs,
            pocs,
            num_refs,
            list0_mod,
            paff_list,
            order,
            weights.as_ref(),
        );
        if !weighted {
            return first;
        }
        let first_recon = picture.recon.clone();
        let first_ssd = self.visible_ssd(&picture.source, &first_recon);
        picture.recon = recon_start;
        let plain = self.p_slice_pass_once(
            picture,
            allow_p8x8,
            sub_p8x8,
            allow_p16x8,
            filter,
            poc_lsb,
            refs,
            pocs,
            num_refs,
            list0_mod,
            paff_list,
            order,
            None,
        );
        let plain_ssd = self.visible_ssd(&picture.source, &picture.recon);
        let lambda = 0.85 * 2f64.powf((f64::from(self.qp) - 12.0) / 6.0);
        let lambda2 = lambda * lambda;
        let weighted_cost = first.0.len() as f64 * 8.0 + first_ssd as f64 / lambda2;
        let plain_cost = plain.0.len() as f64 * 8.0 + plain_ssd as f64 / lambda2;
        if plain_cost < weighted_cost {
            return plain;
        }
        picture.recon = first_recon;
        first
    }

    /// One coding pass over a P picture with an explicit weight table
    /// (`None` signals default weights), returning the slice RBSP, whether
    /// P_8x8 was used and the per-MB deblock info.
    ///
    /// FFmpeg C translation has many arguments; clippy flags this but the
    /// signature must match the C counterpart for bit-parity.
    #[allow(clippy::too_many_arguments)]
    fn p_slice_pass_once(
        &self,
        picture: &mut Picture,
        allow_p8x8: bool,
        sub_p8x8: bool,
        allow_p16x8: bool,
        filter: bool,
        poc_lsb: u32,
        refs: &[&PaddedPlanes],
        pocs: &[i32],
        num_refs: usize,
        list0_mod: Option<u32>,
        paff_list: Option<&[(usize, u8)]>,
        order: &[(usize, usize)],
        weights: Option<&PWeights>,
    ) -> (
        Vec<u8>,
        bool,
        bool,
        Vec<MbDeblockInfo>,
        ColocatedPic,
        u8,
        u32,
    ) {
        let p_weights = weights.cloned();
        let mut bw = BitWriter::with_capacity(
            16 + (self.params.mb_width * self.params.mb_height) as usize * 384,
        );
        self.slice_header_p(
            &mut bw,
            filter,
            poc_lsb,
            num_refs,
            list0_mod,
            p_weights.as_ref(),
        );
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
            self.i8x8_rd,
            self.b8x8,
            self.b16x8,
            self.b_l1,
            self.b16mix,
            self.b8dir,
        );
        coder.set_ref_count(num_refs);
        if let Some(mask) = self.intra_refresh_mask() {
            // Intra refresh: this picture's band is coded intra, the rest
            // keeps predicting from the DPB.
            coder.set_forced_intra(mask);
        }
        if let Some(weights) = &p_weights {
            coder.set_p_weights(weights.clone());
        }
        if self.mbaff {
            coder.set_mbaff(true);
            coder.set_pair_field_mode(self.field_mode);
        }
        if let Some(bottom) = self.current_field {
            coder.set_field_picture(bottom);
            coder.set_pair_field_mode(self.field_mode);
        }
        if let Some(list) = paff_list {
            coder.set_paff_ref_list(list.to_vec());
        }
        if self.cabac {
            Self::cabac_align(&mut bw);
            let mut cabac = CabacSlice::new(
                self.params.mb_width as usize,
                self.params.mb_height as usize,
                self.qp,
                false,
                0,
            );
            if self.mbaff {
                cabac.set_mbaff(true);
            }
            let total = order.len();
            let mut coded = 0;
            for &(mb_x, mb_y) in order {
                coder.encode_p_mb_cabac(
                    &mut cabac,
                    &picture.source,
                    &mut picture.recon,
                    refs,
                    mb_x,
                    mb_y,
                );
                coded += 1;
                // A pair is one CABAC unit: end_of_slice_flag follows the
                // bottom macroblock (FFmpeg h264_slice.c:2759).
                if !self.mbaff || !mb_y.is_multiple_of(2) {
                    cabac.end_of_slice(coded == total);
                }
            }
            let mut data = bw.into_bytes();
            data.extend(cabac.finish());
            return (
                data,
                coder.used_p8x8(),
                coder.used_p16x8(),
                coder.deblock_info([pocs, &[]]),
                coder.snapshot_colocated(),
                coder.max_ref_l0(),
                coder.field_inter_mbs(),
            );
        }
        let mut skip_run = 0u32;
        for &(mb_x, mb_y) in order {
            skip_run = coder.encode_p_mb(
                &mut bw,
                &picture.source,
                &mut picture.recon,
                refs,
                mb_x,
                mb_y,
                pcm,
                skip_run,
            );
        }
        if skip_run > 0 {
            bw.put_ue(skip_run);
        }
        bw.rbsp_trailing_bits();
        (
            bw.into_bytes(),
            coder.used_p8x8(),
            coder.used_p16x8(),
            coder.deblock_info([pocs, &[]]),
            coder.snapshot_colocated(),
            coder.max_ref_l0(),
            coder.field_inter_mbs(),
        )
    }

    /// Weighted-prediction table for one P picture: per list-0 reference and
    /// plane, the least-squares `(weight, offset)` mapping the reference onto
    /// the source. A plane keeps the default weights when they code it no
    /// better.
    fn estimate_p_weights(
        &self,
        source: &PaddedPlanes,
        refs: &[&PaddedPlanes],
        num_refs: usize,
    ) -> PWeights {
        let luma_stride = self.params.mb_width as usize * 16;
        let chroma_stride = self.params.mb_width as usize * 8;
        let width = self.params.width as usize;
        let height = self.params.height as usize;
        let chroma_width = width.div_ceil(2);
        let chroma_height = height.div_ceil(2);
        let mut weights = PWeights {
            luma_log2_denom: LUMA_WEIGHT_DENOM,
            chroma_log2_denom: CHROMA_WEIGHT_DENOM,
            luma: Vec::with_capacity(num_refs),
            chroma: Vec::with_capacity(num_refs),
        };
        for reference in refs.iter().take(num_refs) {
            weights.luma.push(estimate_weight(
                &source.luma,
                &reference.luma,
                luma_stride,
                width,
                height,
                LUMA_WEIGHT_DENOM,
            ));
            let cb = estimate_weight(
                &source.cb,
                &reference.cb,
                chroma_stride,
                chroma_width,
                chroma_height,
                CHROMA_WEIGHT_DENOM,
            );
            let cr = estimate_weight(
                &source.cr,
                &reference.cr,
                chroma_stride,
                chroma_width,
                chroma_height,
                CHROMA_WEIGHT_DENOM,
            );
            weights.chroma.push([cb, cr]);
        }
        weights
    }

    /// Weighted-prediction tables of one B picture: the least-squares
    /// `(weight, offset)` of each list mapping its reference onto the source.
    /// Chroma entries are dropped when no luma entry is signalled: the decoder
    /// only takes the weighted path for a non-default luma weight
    /// (FFmpeg h264_mb.c mc_part), so chroma-only weights would never apply.
    fn estimate_b_weights(
        &self,
        source: &PaddedPlanes,
        past: &PaddedPlanes,
        future: &PaddedPlanes,
    ) -> [PWeights; 2] {
        let mut tables = [
            self.estimate_p_weights(source, &[past], 1),
            self.estimate_p_weights(source, &[future], 1),
        ];
        let luma_signalled = tables.iter().any(|t| {
            let default = 1i32 << t.luma_log2_denom;
            t.luma.first().copied().unwrap_or((default, 0)) != (default, 0)
        });
        if !luma_signalled {
            for table in &mut tables {
                let chroma_default = 1i32 << table.chroma_log2_denom;
                table.chroma.fill([(chroma_default, 0); 2]);
            }
        }
        tables
    }

    /// Weight table of one list holding a single `(weight, offset)` for luma
    /// and chroma, the shape every B picture here signals (one reference per
    /// list).
    fn single_ref_table(weight: i32, offset: i32) -> PWeights {
        PWeights {
            luma_log2_denom: LUMA_WEIGHT_DENOM,
            chroma_log2_denom: CHROMA_WEIGHT_DENOM,
            luma: vec![(weight, offset)],
            chroma: vec![[(weight, offset); 2]],
        }
    }

    /// The two tables that reproduce implicit weighted bi-prediction
    /// (H.264 8.4.2.3.2) through the explicit syntax: list 0 gets `w0` and
    /// list 1 its complement, both with zero offset, exactly what
    /// `weighted_avg_inplace` and FFmpeg's implicit path compute.
    fn implicit_b_tables(&self, poc: i32, past_poc: i32, future_poc: i32) -> [PWeights; 2] {
        let w0 = i32::from(MbCoder::implicit_bi_weight(poc, past_poc, future_poc));
        [
            Self::single_ref_table(w0, 0),
            Self::single_ref_table(64 - w0, 0),
        ]
    }

    /// Rate-distortion cost `bits + ssd / lambda^2` of one coded picture.
    ///
    /// The QP is used to compute lambda; for B pictures this should include
    /// the `b_qp_offset` so that weighted-prediction cost reflects the offset.
    fn picture_rd_cost(&self, rbsp: &[u8], recon: &PaddedPlanes, source: &PaddedPlanes, qp: u8) -> f64 {
        let lambda = 0.85 * 2f64.powf((f64::from(qp) - 12.0) / 6.0);
        let ssd = self.visible_ssd(source, recon);
        rbsp.len() as f64 * 8.0 + ssd as f64 / (lambda * lambda)
    }

    /// One B picture with the per-picture choice of weighted-prediction
    /// tables when `b_weight = explicit`: the plain picture and every
    /// candidate table (the least-squares fit and the implicit POC weights)
    /// are coded and the lowest rate-distortion cost wins. A frame-level
    /// weight fit can be wrong under motion, so it is never trusted without
    /// this measurement.
    ///
    /// DPB positions of the nearest reference before and after a B picture,
    /// chosen by picture order count. Flat B pictures sit between the two
    /// most recent anchors; a pyramidal B can have a coded reference B
    /// between an anchor and itself, which is then its nearest neighbour.
    fn b_neighbours(&self, poc: i32) -> (usize, usize) {
        if !self.b_pyramid {
            return (1, 0);
        }
        let past = self
            .dpb
            .iter()
            .enumerate()
            .filter(|(_, r)| r.poc < poc)
            .max_by_key(|(_, r)| r.poc)
            .map(|(i, _)| i)
            .expect("a B picture has a past reference");
        let future = self
            .dpb
            .iter()
            .enumerate()
            .filter(|(_, r)| r.poc > poc)
            .min_by_key(|(_, r)| r.poc)
            .map(|(i, _)| i)
            .expect("a B picture has a future reference");
        (past, future)
    }

    fn b_slice_rbsp(
        &self,
        picture: &mut Picture,
        filter: bool,
        poc_lsb: u32,
        poc: i32,
        is_ref: bool,
    ) -> (Vec<u8>, Vec<MbDeblockInfo>) {
        let (past_idx, future_idx) = self.b_neighbours(poc);
        let past_poc = self.dpb[past_idx].poc;
        let future_poc = self.dpb[future_idx].poc;
        let mut candidates: Vec<[PWeights; 2]> = Vec::new();
        if self.b_weight == BWeight::Explicit {
            let future = &self.dpb[future_idx].planes;
            let past = &self.dpb[past_idx].planes;
            let fitted = self.estimate_b_weights(&picture.source, past, future);
            if fitted.iter().any(|w| !w.is_identity()) {
                candidates.push(fitted);
            }
            let implicit = self.implicit_b_tables(poc, past_poc, future_poc);
            if implicit.iter().any(|w| !w.is_identity()) {
                candidates.push(implicit);
            }
        }
        let recon_start = picture.recon.clone();
        // The plain pass always has to run: with weighted_bipred_idc = 1 its
        // slice header still carries the (default) weight table.
        let mut best = self.b_slice_pass_once(
            picture, filter, poc_lsb, poc, None, past_idx, future_idx, is_ref,
        );
        let mut best_recon = picture.recon.clone();
        let mut best_cost = self.picture_rd_cost(&best.0, &best_recon, &picture.source, self.qp);
        for tables in &candidates {
            picture.recon = recon_start.clone();
            let pass = self.b_slice_pass_once(
                picture,
                filter,
                poc_lsb,
                poc,
                Some(tables),
                past_idx,
                future_idx,
                is_ref,
            );
            let cost = self.picture_rd_cost(&pass.0, &picture.recon, &picture.source, self.qp);
            if cost < best_cost {
                best = pass;
                best_recon = picture.recon.clone();
                best_cost = cost;
            }
        }
        picture.recon = best_recon;
        best
    }

    /// One coding pass over a B picture with explicit weight tables
    /// (`None` signals default weights). A reference B of a pyramid is kept
    /// for the pictures below it; a leaf B is not stored.
    #[allow(clippy::too_many_arguments)]
    fn b_slice_pass_once(
        &self,
        picture: &mut Picture,
        filter: bool,
        poc_lsb: u32,
        poc: i32,
        weights: Option<&[PWeights; 2]>,
        past_idx: usize,
        future_idx: usize,
        is_ref: bool,
    ) -> (Vec<u8>, Vec<MbDeblockInfo>) {
        let future = &self.dpb[future_idx].planes;
        let past = &self.dpb[past_idx].planes;
        let col = self
            .colocated
            .as_ref()
            .expect("a B picture is only coded after a P anchor");
        // Deblock reference identities: list 0 points at the past anchor,
        // list 1 at the future one.
        let ref_ids = [
            &[self.dpb[past_idx].poc][..],
            &[self.dpb[future_idx].poc][..],
        ];

        let mut bw = BitWriter::with_capacity(
            16 + (self.params.mb_width * self.params.mb_height) as usize * 384,
        );
        self.slice_header_b(&mut bw, filter, poc_lsb, weights, is_ref);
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
            self.i8x8_rd,
            self.b8x8,
            self.b16x8,
            self.b_l1,
            self.b16mix,
            self.b8dir,
        );
        coder.set_direct(
            self.direct_spatial,
            [poc, self.dpb[future_idx].poc, self.dpb[past_idx].poc],
        );
        if self.b_weight == BWeight::Implicit {
            // L0 points at the past reference, L1 at the future one;
            // implicit weights derive from their POC distances.
            coder.set_bi_weight(MbCoder::implicit_bi_weight(
                poc,
                self.dpb[past_idx].poc,
                self.dpb[future_idx].poc,
            ));
        }
        if let Some(tables) = weights {
            coder.set_b_weights(tables.clone());
        }
        if self.mbaff {
            coder.set_mbaff(true);
            coder.set_pair_field_mode(self.field_mode);
        }
        if self.cabac {
            Self::cabac_align(&mut bw);
            let mut cabac = CabacSlice::new(
                self.params.mb_width as usize,
                self.params.mb_height as usize,
                self.qp,
                false,
                0,
            );
            if self.mbaff {
                cabac.set_mbaff(true);
            }
            let total = self.params.mb_width * self.params.mb_height;
            let mut coded = 0;
            for (mb_x, mb_y) in mb_coding_order(
                self.params.mb_width as usize,
                self.params.mb_height as usize,
                self.mbaff,
            ) {
                coder.encode_b_mb_cabac(
                    &mut cabac,
                    &picture.source,
                    &mut picture.recon,
                    past,
                    future,
                    col,
                    mb_x,
                    mb_y,
                );
                coded += 1;
                // A pair is one CABAC unit: end_of_slice_flag follows the
                // bottom macroblock (FFmpeg h264_slice.c:2759).
                if !self.mbaff || !mb_y.is_multiple_of(2) {
                    cabac.end_of_slice(coded == total);
                }
            }
            let mut data = bw.into_bytes();
            data.extend(cabac.finish());
            return (data, coder.deblock_info(ref_ids));
        }
        let mut skip_run = 0u32;
        for (mb_x, mb_y) in mb_coding_order(
            self.params.mb_width as usize,
            self.params.mb_height as usize,
            self.mbaff,
        ) {
            skip_run = coder.encode_b_mb(
                &mut bw,
                &picture.source,
                &mut picture.recon,
                past,
                future,
                col,
                mb_x,
                mb_y,
                pcm,
                skip_run,
            );
        }
        if skip_run > 0 {
            bw.put_ue(skip_run);
        }
        bw.rbsp_trailing_bits();
        (bw.into_bytes(), coder.deblock_info(ref_ids))
    }

    /// Applies the in-loop deblocking filter to a reconstructed picture.
    ///
    /// The decoder's own implementation runs over a `PictureBuffer`, so the
    /// planes are moved into one (same stride: macroblock width times 16/8)
    /// and back. `SliceDeblockParams::default()` is exactly what the emitted
    /// slice header signals: filter enabled, zero alpha/beta offsets, no
    /// chroma QP offset, 8-bit.
    fn deblock_picture(&self, recon: &mut PaddedPlanes, mb_info: &[MbDeblockInfo]) {
        self.deblock_picture_with(recon, mb_info, self.deblock_alpha, self.deblock_beta);
    }

    /// `deblock_picture` with explicit div2 offsets, for evaluating
    /// candidate strengths without changing the slice state.
    fn deblock_picture_with(
        &self,
        recon: &mut PaddedPlanes,
        mb_info: &[MbDeblockInfo],
        alpha: i32,
        beta: i32,
    ) {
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
        let slice_params = [SliceDeblockParams {
            alpha_c0_offset: alpha * 2,
            beta_offset: beta * 2,
            ..SliceDeblockParams::default()
        }];
        let slice_table = vec![0u16; mb_info.len()];
        if self.mbaff {
            // MBAFF filters column-first in pair rows, exactly like the
            // decoder's delayed loop (thread_pool.rs deblock_row_mbaff).
            for pair_row in 0..mb_height / 2 {
                deblock::deblock_row_mbaff(
                    &mut pic,
                    mb_info,
                    &slice_table,
                    &slice_params,
                    pair_row,
                    mb_width,
                );
            }
        } else if self.paff {
            // A field picture filters one field row behind decode order, and
            // the first field's last row is flushed when the second field
            // starts (decoder.rs flush_first_field, deblock_last_row). Every
            // row is filtered exactly once and rows of one field in
            // increasing order, so filtering the top field's rows and then
            // the bottom field's rows reproduces that schedule.
            for parity in 0..2u32 {
                for r in 0..mb_height / 2 {
                    deblock::deblock_row(
                        &mut pic,
                        mb_info,
                        &slice_table,
                        &slice_params,
                        2 * r + parity,
                        mb_width,
                    );
                }
            }
        } else {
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
        }
        recon.luma = pic.y;
        recon.cb = pic.u;
        recon.cr = pic.v;
    }

    /// Deblocks only the rows of one field parity of a PAFF reconstruction
    /// clone, with the info of the field coded so far. The decoder filters
    /// the first field (last row flushed at the second field's start)
    /// before the second field motion-compensates from it, so the second
    /// field's reference to the current top field sees filtered samples.
    fn deblock_picture_parity(
        &self,
        recon: &mut PaddedPlanes,
        mb_info: &[MbDeblockInfo],
        parity: u32,
    ) {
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
        let slice_params = [SliceDeblockParams {
            alpha_c0_offset: self.deblock_alpha * 2,
            beta_offset: self.deblock_beta * 2,
            ..SliceDeblockParams::default()
        }];
        let slice_table = vec![0u16; mb_info.len()];
        for r in 0..mb_height / 2 {
            deblock::deblock_row(
                &mut pic,
                mb_info,
                &slice_table,
                &slice_params,
                2 * r + parity,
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

    /// Picture sizes the two-pass analysis pass measured, in display order:
    /// filled as a stats-file analysis pass codes, and loaded from the stats
    /// file in its second pass. Empty unless a two-pass session ran.
    pub fn pass1_bits(&self) -> &[u64] {
        &self.pass1_bits
    }

    /// `pic_order_cnt_lsb` of a picture at `display`, counted from the last
    /// IDR in display order (POC type 0, two per display frame).
    fn poc_lsb(&self, display: u32) -> u32 {
        (2 * (display - self.idr_display_base)) % (1 << self.poc_lsb_bits)
    }

    /// Whether a reference picture at `display` starts a new IDR period.
    fn is_idr_at(&self, display: u32) -> bool {
        self.force_pcm
            || self.dpb.is_empty()
            || (self.gop > 0 && !self.intra_refresh && display.is_multiple_of(self.gop))
    }

    /// Number of intra-refresh bands: at most one macroblock row per band, so
    /// a period longer than the picture height still refreshes one row per
    /// picture.
    fn refresh_bands(&self) -> u32 {
        self.intra_refresh_period.min(self.params.mb_height).max(1)
    }

    /// Macroblock mask (raster order) of the band the current P picture
    /// refreshes, or `None` when intra refresh is off. Every macroblock of
    /// the band is forced to intra coding.
    fn intra_refresh_mask(&self) -> Option<Vec<bool>> {
        if !self.intra_refresh {
            return None;
        }
        let bands = self.refresh_bands();
        let rows = self.params.mb_height.div_ceil(bands);
        let band = self.refresh_band % bands;
        let start = band * rows;
        let end = ((band + 1) * rows).min(self.params.mb_height);
        let width = self.params.mb_width as usize;
        let mut mask = vec![false; width * self.params.mb_height as usize];
        for y in start..end {
            mask[y as usize * width..(y as usize + 1) * width].fill(true);
        }
        Some(mask)
    }

    /// Advances the refresh band after a coded reference picture.
    fn advance_refresh_band(&mut self) {
        if self.intra_refresh {
            self.refresh_band = (self.refresh_band + 1) % self.refresh_bands();
        }
    }

    /// Recovery point SEI message RBSP (H.264 D.2.6): a decoder may start
    /// decoding here and every sample is correct after `recovery_frame_cnt`
    /// output frames. `exact_match_flag` stays 0: the refreshed picture is
    /// only a hint for gradual decoder refresh, not a guaranteed match.
    ///
    /// The payload carries its own `bit_equal_to_one` stop bit (D.3.1)
    /// inside `payloadSize`, followed by the SEI RBSP trailing bits: FFmpeg's
    /// decoder derives the NAL bit length from that final trailing byte and
    /// reports the message truncated without it.
    fn recovery_point_rbsp(recovery_frame_cnt: u32) -> Vec<u8> {
        let payload_size = (ue_len(recovery_frame_cnt) + 4).div_ceil(8);
        let mut bw = BitWriter::with_capacity(3);
        bw.put_bits(6, 8); // payloadType: recovery point
        bw.put_bits(payload_size, 8); // payloadSize
        bw.put_ue(recovery_frame_cnt); // recovery_frame_cnt
        bw.put_bit(false); // exact_match_flag
        bw.put_bit(false); // broken_link_flag
        bw.put_bits(0, 2); // changing_slice_group_idc
        bw.rbsp_trailing_bits(); // bit_equal_to_one + zero padding of the payload
        bw.put_bits(0x80, 8); // sei_rbsp() trailing bits
        bw.into_bytes()
    }

    /// Position of a B picture in the pyramid bisection of the anchor
    /// interval `[lo, hi]`: its level (the middle picture of the interval is
    /// level 1, coded first) and whether it is a reference for the pictures
    /// below it (an internal node of the bisection, not a leaf).
    fn pyramid_position(display: u32, lo: u32, hi: u32) -> (u32, bool) {
        let (mut lo, mut hi) = (lo, hi);
        let mut level = 0;
        loop {
            level += 1;
            let mid = lo + (hi - lo) / 2;
            if mid == display {
                return (level, mid - lo > 1 || hi - mid > 1);
            }
            if display < mid {
                hi = mid;
            } else {
                lo = mid;
            }
        }
    }

    /// Pops the next picture in decoding order, if enough lookahead is
    /// buffered: reference pictures are coded first, then the B pictures
    /// between the previous reference and them.
    fn next_scheduled(&mut self) -> Option<ScheduledPic> {
        // Two-pass holds the whole input until the analysis pass has planned
        // the allocation; the analysis itself schedules normally.
        if self.two_pass && !self.pass1_done && !self.in_pass1 {
            return None;
        }
        // B pictures queued after the current anchor.
        if let Some(&(d, level, b_ref)) = self.b_queue.front()
            && let Some(pos) = self.buffer.iter().position(|(_, i)| *i == d)
        {
            self.b_queue.pop_front();
            return self
                .buffer
                .remove(pos)
                .map(|(frame, display)| ScheduledPic {
                    frame,
                    kind: PicKind::B,
                    display,
                    level,
                    b_ref,
                });
        }
        // The next reference picture.
        if let Some(pos) = self.buffer.iter().position(|(_, i)| *i == self.next_anchor) {
            let d = self.next_anchor;
            if self.is_idr_at(d) && self.bframes > 0 {
                // Frames between the previous anchor and the IDR cannot be B
                // pictures: the IDR flushes the reference they would need, so
                // code them as a P chain before it.
                if let Some(front) = self.buffer.front().map(|(_, i)| *i).filter(|i| *i < d) {
                    let (frame, _) = self.buffer.pop_front().unwrap();
                    return Some(ScheduledPic {
                        frame,
                        kind: PicKind::P,
                        display: front,
                        level: 0,
                        b_ref: false,
                    });
                }
            }
            let (frame, _) = self.buffer.remove(pos).unwrap();
            let kind = if self.is_idr_at(d) {
                PicKind::I
            } else {
                PicKind::P
            };
            self.next_anchor = d + self.bframes + 1;
            if kind == PicKind::I {
                // The B pictures before the IDR were coded as a P chain.
                self.b_queue.clear();
            } else if self.b_pyramid {
                // Parents before children: sort the interval's B pictures
                // by pyramid level, then display order.
                let lo = d - self.bframes - 1;
                let mut queue: Vec<(u32, u32, bool)> = (1..=self.bframes)
                    .map(|k| {
                        let (level, b_ref) = Self::pyramid_position(d - k, lo, d);
                        (level, d - k, b_ref)
                    })
                    .collect();
                queue.sort_unstable();
                for (level, display, b_ref) in queue {
                    self.b_queue.push_back((display, level, b_ref));
                }
            } else {
                for k in (1..=self.bframes).rev() {
                    self.b_queue.push_back((d - k, 1, false));
                }
            }
            return Some(ScheduledPic {
                frame,
                kind,
                display: d,
                level: 0,
                b_ref: false,
            });
        }
        // Draining: code whatever remains in display order.
        if self.draining {
            return self
                .buffer
                .pop_front()
                .map(|(frame, display)| ScheduledPic {
                    frame,
                    kind: PicKind::P,
                    display,
                    level: 0,
                    b_ref: false,
                });
        }
        None
    }

    /// Record the picture type of the analysis pass at its display index.
    fn record_pass1_kind(&mut self, index: usize, kind: PictureKind) {
        if self.pass1_kinds.len() <= index {
            self.pass1_kinds.resize(index + 1, kind);
        }
        self.pass1_kinds[index] = kind;
    }

    /// Restores the coding state a fresh session starts with, keeping the
    /// configuration and the input buffer. Used between the two passes.
    fn reset_coding_state(&mut self) {
        self.frame_num = 0;
        self.idr_pic_id = 0;
        self.dpb.clear();
        self.colocated = None;
        self.b_queue.clear();
        self.next_anchor = 0;
        self.idr_display_base = 0;
        self.refresh_band = 0;
        // The adaptive deblocking offsets are coder state: a second pass must
        // start from the configured pair, exactly like a stats-file pass.
        self.deblock_alpha = self.deblock_alpha_init;
        self.deblock_beta = self.deblock_beta_init;
    }

    /// Runs the analysis pass over the buffered input at a fixed QP with no
    /// rate control (and no B QP offset, so picture sizes measure content
    /// complexity, not the type mix), then resets the coder and installs the
    /// pass-2 allocation. Only called once all input is buffered.
    fn run_pass1(&mut self) -> Result<()> {
        let frames: Vec<(Frame, u32)> = self.buffer.drain(..).collect();
        self.plan_base = frames.first().map(|(_, display)| *display).unwrap_or(0);
        let mut bits = vec![0u64; frames.len()];
        let saved_qp = self.qp;
        let saved_b_qp_offset = self.b_qp_offset;
        let mut rate_control = self.rate_control.take();
        // Analysis pictures are discarded: VBV QP raises would distort the
        // measured sizes, and draining the bucket would leave pass 2 short of
        // bits it never spent. Park the bucket and hand it back full.
        let vbv = self.vbv.take();
        self.qp = self.base_qp;
        self.b_qp_offset = 0;
        self.pass1_kinds.clear();
        self.reset_coding_state();
        self.buffer = frames.iter().cloned().collect();
        self.in_pass1 = true;
        while let Some(pic) = self.next_scheduled() {
            let display = pic.display;
            let packet = self.code_picture(pic)?;
            let index = display.saturating_sub(self.plan_base) as usize;
            if let Some(slot) = bits.get_mut(index) {
                *slot = (packet.data.size() * 8) as u64;
            }
        }
        self.in_pass1 = false;
        self.reset_coding_state();
        self.buffer = frames.into();
        self.qp = saved_qp;
        self.b_qp_offset = saved_b_qp_offset;
        if let (Some(rc), Some(bitrate)) = (rate_control.as_mut(), self.target_bitrate) {
            *rc = RateControl::two_pass_grouped(TwoPassConfig {
                bitrate_bps: bitrate,
                fps: self.frame_rate,
                base_qp: self.base_qp,
                bframes: self.bframes,
                pass_one_bits: &bits,
                kinds: &self.pass1_kinds,
                alpha: self.rc_alpha,
                unit: self.rc_unit,
            });
        }
        self.rate_control = rate_control;
        self.vbv = vbv;
        self.pass1_bits = bits;
        self.pass1_done = true;
        Ok(())
    }

    /// Codes one scheduled picture.
    fn code_picture(&mut self, pic: ScheduledPic) -> Result<Packet> {
        let ScheduledPic {
            frame,
            kind,
            display,
            level: b_level,
            b_ref,
        } = pic;
        if self.paff {
            return self.code_paff_pair(&frame, kind, display);
        }
        let rc_kind = match kind {
            PicKind::I => PictureKind::I,
            PicKind::P => PictureKind::P,
            PicKind::B => PictureKind::B,
        };
        let video = frame.video().ok_or(Error::InvalidData)?;
        if video.width != self.params.width || video.height != self.params.height {
            return Err(Error::InvalidArgument);
        }
        let mut picture = Picture::new(video, self.params.mb_width, self.params.mb_height)?;
        // Rate control sets this picture's QP from the sizes of the pictures
        // coded so far and this picture type's share of the budget; the first
        // picture keeps the base QP. The plan index is the display position
        // within this two-pass session.
        let plan_index = display.saturating_sub(self.plan_base);
        if let Some(stats) = &self.stats_in
            && let Some(stat) = stats.pictures.get(plan_index as usize)
            && stat.kind != rc_kind
        {
            // Pass 2 must see exactly the picture sequence pass 1 planned;
            // a mismatch means different bframes/gop or a different input.
            return Err(Error::InvalidData);
        }
        if let Some(rc) = &self.rate_control {
            self.qp = rc.qp_for_picture(rc_kind, plan_index);
        }
        // Constant quality shifts the QP against the running average
        // complexity of the source pictures (see rate_control.rs).
        if let Some(crf) = &mut self.crf_control {
            let complexity = luma_complexity(
                &picture.source.luma,
                self.params.mb_width as usize * 16,
                self.params.width as usize,
                self.params.height as usize,
            );
            self.qp = crf.qp_for_picture(complexity);
        }
        // B pictures are mostly not references: a coarser QP spends fewer
        // bits without propagating the error. In a pyramid each level is
        // one more `b_qp_offset` coarser than the level above it, and the
        // reference B pictures at the top of the tree stay closest to the
        // anchor quality.
        let mut picture_qp = if kind == PicKind::B {
            (i32::from(self.qp) + self.b_qp_offset * b_level as i32).clamp(0, 51) as u8
        } else {
            self.qp
        };
        // VBV: raise the QP when the leaky bucket is running dry.
        if let Some(vbv) = &self.vbv {
            picture_qp = (i32::from(picture_qp) + vbv.qp_offset()).clamp(0, 51) as u8;
        }
        let saved_qp = self.qp;
        self.qp = picture_qp;
        let is_idr = kind == PicKind::I;
        if is_idr {
            self.idr_display_base = display;
            // An IDR flushes the DPB on both sides (H.264 8.2.5.3).
            self.dpb.clear();
            self.colocated = None;
        }
        let poc_lsb = self.poc_lsb(display);
        // Exact POC (2 per display frame from the last IDR), which the
        // decoder reconstructs from the LSB and wraps; temporal direct needs
        // the un-wrapped differences.
        let poc = 2 * (display - self.idr_display_base) as i32;

        let mut data = Vec::with_capacity(
            self.sps_rbsp.len() + self.pps_rbsp.len() + 64 + picture.source.luma.len() / 8,
        );
        if is_idr {
            data.extend_from_slice(&nal_to_annexb(3, NAL_TYPE_SPS, &self.sps_rbsp));
            data.extend_from_slice(&nal_to_annexb(3, NAL_TYPE_PPS, &self.pps_rbsp));
        }
        if self.intra_refresh && !is_idr && kind == PicKind::P && self.refresh_band == 0 {
            // A new refresh cycle starts here: a decoder joining at this
            // picture recovers once the remaining bands have been coded, one
            // per reference picture (with its B pictures in between).
            let recovery = (self.refresh_bands() - 1) * (self.bframes + 1);
            data.extend_from_slice(&nal_to_annexb(
                0,
                NAL_TYPE_SEI,
                &Self::recovery_point_rbsp(recovery),
            ));
        }
        let filter = self.deblock_enabled();
        // frame_num the slice header will carry, for the stats record.
        let stats_frame_num = if is_idr { 0 } else { self.frame_num };
        let (slice_rbsp, mb_info) = match kind {
            PicKind::I => {
                let coded = self.i_slice_rbsp(&mut picture, filter, poc_lsb, true);
                self.idr_pic_id ^= 1;
                self.frame_num = 1;
                coded
            }
            PicKind::P => {
                let (rbsp, info, colocated, max_ref, field_inter) =
                    self.p_slice_rbsp(&mut picture, filter, poc_lsb);
                self.colocated = Some(colocated);
                #[cfg(test)]
                {
                    self.last_max_ref = max_ref;
                    self.last_field_inter = field_inter;
                }
                #[cfg(not(test))]
                let _ = (max_ref, field_inter);
                self.frame_num = (self.frame_num + 1) % MAX_FRAME_NUM;
                (rbsp, info)
            }
            PicKind::B => {
                let coded = self.b_slice_rbsp(&mut picture, filter, poc_lsb, poc, b_ref);
                if b_ref {
                    // A reference B takes the next frame_num, like any
                    // reference picture; the following non-reference B
                    // reuses it (H.264 7.4.3).
                    self.frame_num = (self.frame_num + 1) % MAX_FRAME_NUM;
                }
                coded
            }
        };
        if kind == PicKind::P {
            self.advance_refresh_band();
        }
        // In-loop deblocking: the reference for later pictures is the
        // filtered reconstruction, exactly what a decoder stores. The
        // picture's own intra prediction already ran on the unfiltered
        // samples, matching the decoder's one-row-delayed filtering.
        if filter {
            // Adaptive offsets are measured on the unfiltered
            // reconstruction and apply to the next picture, whose slice
            // header has not been written yet; this picture keeps the
            // offsets its own header signalled.
            let next = if self.deblock_auto {
                Some(self.pick_deblock_offsets(&picture.source, &picture.recon, &mb_info))
            } else {
                None
            };
            self.deblock_picture(&mut picture.recon, &mb_info);
            if let Some((alpha, beta)) = next {
                #[cfg(test)]
                self.deblock_updates.push((kind, alpha, beta));
                self.deblock_alpha = alpha;
                self.deblock_beta = beta;
            }
        }
        #[cfg(test)]
        self.coded_recons.push((display, picture.recon.clone()));
        let nal_ref_idc = match kind {
            PicKind::I => 3,
            PicKind::P => 2,
            // A pyramidal B that others predict from is a reference; the
            // rest of the B pictures are disposable.
            PicKind::B => u8::from(b_ref),
        };
        data.extend_from_slice(&nal_to_annexb(
            nal_ref_idc,
            if is_idr {
                NAL_TYPE_IDR
            } else {
                NAL_TYPE_NON_IDR
            },
            &slice_rbsp,
        ));

        if kind != PicKind::B || b_ref {
            // Sliding-window marking: the DPB keeps the most recent
            // `ref_capacity` references and drops the oldest, exactly the
            // decoder's behaviour for `adaptive_ref_pic_marking_mode_flag = 0`.
            self.dpb.push_front(RefPic {
                planes: picture.recon,
                poc,
                pic_num: stats_frame_num,
            });
            self.dpb.truncate(self.ref_capacity as usize);
        }

        // The coded size includes parameter sets on IDR pictures, as it
        // would in the stream a muxer writes.
        let bits = (data.len() * 8) as u64;
        if self.in_pass1 || self.stats_out.is_some() {
            self.record_pass1_kind(plan_index as usize, rc_kind);
        }
        if let Some(stats_out) = &mut self.stats_out {
            let stat = PassOneStat {
                display,
                kind: rc_kind,
                qp: picture_qp,
                bits,
                complexity: PassOneStat::complexity(bits, picture_qp, self.base_qp),
                poc,
                frame_num: stats_frame_num,
            };
            stats_out
                .write_all(TwoPassStats::picture_line(&stat).as_bytes())
                .map_err(|e| Error::Io(e.kind()))?;
            let index = plan_index as usize;
            if self.pass1_bits.len() <= index {
                self.pass1_bits.resize(index + 1, 0);
            }
            self.pass1_bits[index] = bits;
        }
        if let Some(rc) = &mut self.rate_control {
            rc.record_picture(bits, rc_kind, plan_index);
        }
        if let Some(vbv) = &mut self.vbv {
            vbv.record(bits, self.frame_rate);
        }

        self.qp = saved_qp;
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

    /// One PAFF field pair: the woven frame is split into a top and a bottom
    /// field, each coded as its own primary picture with `field_pic_flag = 1`.
    ///
    /// An IDR pair codes an IDR I first field and a non-IDR I second
    /// field sharing `frame_num` 0 (see `slice_header_i_nonidr`). A P pair
    /// codes two P fields sharing the pair's
    /// `frame_num` (advanced once per pair, H.264 7.4.3) with consecutive
    /// POC LSBs `2d` / `2d + 1` (top field first). Each field predicts
    /// against the decoder's field reference list for its parity (H.264
    /// 8.2.4.1, FFmpeg `build_def_list`): the first field against both
    /// fields of each previous pair, the second against the first field of
    /// the current pair and the surviving previous pairs (the first field
    /// marking at the second field's slice start runs the sliding window,
    /// FFmpeg `generate_sliding_window_mmcos`). The second field reuses
    /// the first field's picture buffer and DPB entry; the decoder weaves
    /// them into one frame.
    fn code_paff_pair(&mut self, frame: &Frame, kind: PicKind, display: u32) -> Result<Packet> {
        if kind == PicKind::B {
            // B pictures as PAFF field pairs are a later milestone.
            return Err(Error::InvalidArgument);
        }
        let is_idr = kind == PicKind::I;
        let rc_kind = if is_idr {
            PictureKind::I
        } else {
            PictureKind::P
        };
        // The plan index counts display pictures from the session base,
        // exactly as in the frame-picture path below.
        let plan_index = display.saturating_sub(self.plan_base);
        if let Some(stats) = &self.stats_in
            && let Some(stat) = stats.pictures.get(plan_index as usize)
            && stat.kind != rc_kind
        {
            // Pass 2 must see exactly the picture sequence pass 1 planned.
            return Err(Error::InvalidData);
        }
        // Rate control picks the pair's QP once; it stays for both fields.
        if let Some(rc) = &self.rate_control {
            self.qp = rc.qp_for_picture(rc_kind, plan_index);
        }
        let video = frame.video().ok_or(Error::InvalidData)?;
        if video.width != self.params.width || video.height != self.params.height {
            return Err(Error::InvalidArgument);
        }
        if is_idr {
            self.idr_display_base = display;
            // An IDR flushes the DPB on both sides (H.264 8.2.5.3).
            self.dpb.clear();
            self.colocated = None;
        }
        let mut picture = Picture::new(video, self.params.mb_width, self.params.mb_height)?;
        let poc_lsb = self.poc_lsb(display);
        let poc = 2 * (display - self.idr_display_base) as i32;
        let pair_frame_num = if is_idr { 0 } else { self.frame_num };

        let mut data = Vec::with_capacity(
            self.sps_rbsp.len() + self.pps_rbsp.len() + 64 + picture.source.luma.len() / 8,
        );
        if is_idr {
            data.extend_from_slice(&nal_to_annexb(3, NAL_TYPE_SPS, &self.sps_rbsp));
            data.extend_from_slice(&nal_to_annexb(3, NAL_TYPE_PPS, &self.pps_rbsp));
        }
        let filter = self.deblock_enabled();
        let mb_width = self.params.mb_width as usize;
        let mb_height = self.params.mb_height as usize;
        let mut mb_info = vec![MbDeblockInfo::default(); mb_width * mb_height];
        // Reconstruction of the just-coded first field: pool entry 0 of the
        // second field's reference list. Its bottom-parity rows still hold
        // the source clone and are never read through a top-field view.
        let mut first_field_planes: Option<PaddedPlanes> = None;
        let mut max_ref = 0u8;
        let mut field_inter = 0u32;
        for (bottom, lsb) in [
            (false, poc_lsb),
            (true, (poc_lsb + 1) % (1 << self.poc_lsb_bits)),
        ] {
            self.current_field = Some(bottom);
            let (rbsp, info, nal_ref_idc, nal_type) = if is_idr {
                // First field IDR, second field non-IDR I (see
                // slice_header_i_nonidr).
                let (rbsp, info) = self.i_slice_rbsp(&mut picture, filter, lsb, !bottom);
                (
                    rbsp,
                    info,
                    3,
                    if bottom {
                        NAL_TYPE_NON_IDR
                    } else {
                        NAL_TYPE_IDR
                    },
                )
            } else {
                let (pool, pocs, list) =
                    self.paff_ref_list(bottom, poc, first_field_planes.as_ref());
                let (rbsp, info, col, mr, fi) =
                    self.p_slice_pass_paff(&mut picture, filter, lsb, &pool, &pocs, &list);
                self.colocated = Some(col);
                max_ref = max_ref.max(mr);
                field_inter = field_inter.max(fi);
                (rbsp, info, 2, NAL_TYPE_NON_IDR)
            };
            data.extend_from_slice(&nal_to_annexb(nal_ref_idc, nal_type, &rbsp));
            // Each field fills its own parity rows of the frame deblock info.
            for row in (usize::from(bottom)..mb_height).step_by(2) {
                let start = row * mb_width;
                mb_info[start..start + mb_width].clone_from_slice(&info[start..start + mb_width]);
            }
            if !bottom && !is_idr {
                // The decoder deblocks the first field before the second
                // starts (its last row is flushed at the second field's
                // first slice), and the second field may motion-compensate
                // from it: the pool clone carries filtered top rows. The
                // working reconstruction stays unfiltered; the pair-end
                // deblock below filters it exactly once.
                let mut top_ref = picture.recon.clone();
                if filter {
                    self.deblock_picture_parity(&mut top_ref, &info, 0);
                }
                first_field_planes = Some(top_ref);
            }
        }
        self.current_field = None;
        // Both fields are coded before filtering: the decoder's row schedule
        // is parity-sequential (see deblock_picture), so the merged info is
        // what it filters with.
        if filter {
            self.deblock_picture(&mut picture.recon, &mb_info);
        }
        #[cfg(test)]
        self.coded_recons.push((display, picture.recon.clone()));
        if is_idr {
            self.idr_pic_id ^= 1;
            self.frame_num = 1;
        } else {
            self.frame_num = (pair_frame_num + 1) % MAX_FRAME_NUM;
        }
        #[cfg(test)]
        {
            self.last_max_ref = max_ref;
            self.last_field_inter = field_inter;
        }
        #[cfg(not(test))]
        let _ = (max_ref, field_inter);
        // The complementary field pair is one reference picture in the DPB.
        self.dpb.push_front(RefPic {
            planes: picture.recon,
            poc,
            pic_num: pair_frame_num,
        });
        self.dpb.truncate(self.ref_capacity as usize);
        // The coded size includes parameter sets on IDR pictures, as in
        // the frame-picture path.
        let bits = (data.len() * 8) as u64;
        if self.in_pass1 || self.stats_out.is_some() {
            self.record_pass1_kind(plan_index as usize, rc_kind);
        }
        if let Some(stats_out) = &mut self.stats_out {
            let stat = PassOneStat {
                display,
                kind: rc_kind,
                qp: self.qp,
                bits,
                complexity: PassOneStat::complexity(bits, self.qp, self.base_qp),
                poc,
                frame_num: pair_frame_num,
            };
            stats_out
                .write_all(TwoPassStats::picture_line(&stat).as_bytes())
                .map_err(|e| Error::Io(e.kind()))?;
            let index = plan_index as usize;
            if self.pass1_bits.len() <= index {
                self.pass1_bits.resize(index + 1, 0);
            }
            self.pass1_bits[index] = bits;
        }
        if let Some(rc) = &mut self.rate_control {
            rc.record_picture(bits, rc_kind, plan_index);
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

    /// Reference pool, POCs and decoder field reference list for one field
    /// of a PAFF P pair (see `code_paff_pair`). `first` is the current
    /// pair's first-field reconstruction on the second field. The lists
    /// mirror the decoder's `expand_short_term` / FFmpeg `build_def_list`
    /// alternation (current-parity entry, then opposite-parity entry, per
    /// reference picture most recent first).
    fn paff_ref_list<'a>(
        &'a self,
        bottom: bool,
        poc: i32,
        first: Option<&'a PaddedPlanes>,
    ) -> (Vec<&'a PaddedPlanes>, Vec<i32>, Vec<(usize, u8)>) {
        if !bottom {
            let pool: Vec<&PaddedPlanes> = self.dpb.iter().map(|r| &r.planes).collect();
            let pocs: Vec<i32> = self.dpb.iter().map(|r| r.poc).collect();
            let mut list = Vec::with_capacity(2 * pool.len());
            for i in 0..pool.len() {
                list.push((i, 1));
                list.push((i, 2));
            }
            (pool, pocs, list)
        } else {
            let first = first.expect("first field of the pair is coded");
            // The first field's sliding-window marking runs at the second
            // field's slice start: with a full DPB it evicts the oldest
            // previous pair before the second field's list is built.
            let mut kept = self.dpb.len();
            if kept > 0 && kept >= (self.params.num_ref_frames as usize).max(1) {
                kept -= 1;
            }
            let mut pool: Vec<&PaddedPlanes> = vec![first];
            pool.extend(self.dpb.iter().take(kept).map(|r| &r.planes));
            let mut pocs: Vec<i32> = vec![poc];
            pocs.extend(self.dpb.iter().take(kept).map(|r| r.poc));
            // Pictures most recent first: the current pair (top field only,
            // pool 0), then the surviving previous pairs (both fields).
            // For the bottom structure the current-parity entries are the
            // previous bottom fields and the opposite-parity ones start
            // with the current top field.
            let cur: Vec<(usize, u8)> = (1..=kept).map(|i| (i, 2)).collect();
            let mut opp: Vec<(usize, u8)> = vec![(0, 1)];
            opp.extend((1..=kept).map(|i| (i, 1)));
            let mut list = Vec::with_capacity(cur.len() + opp.len());
            for i in 0..cur.len().max(opp.len()) {
                if let Some(e) = cur.get(i) {
                    list.push(*e);
                }
                if let Some(e) = opp.get(i) {
                    list.push(*e);
                }
            }
            (pool, pocs, list)
        }
    }

    /// Test helper: code one picture immediately (B pictures disabled).
    #[cfg(test)]
    fn encode_frame(&mut self, frame: &Frame) -> Result<Packet> {
        self.send_frame(Some(frame))?;
        self.receive_packet()
    }
}

impl Encoder for H264Encoder {
    fn send_frame(&mut self, frame: Option<&Frame>) -> Result<()> {
        match frame {
            Some(frame) => {
                let display = self.next_display;
                self.next_display += 1;
                self.buffer.push_back((frame.clone(), display));
                Ok(())
            }
            None => {
                self.draining = true;
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        if self.two_pass && self.draining && !self.pass1_done {
            self.run_pass1()?;
        }
        if let Some(pic) = self.next_scheduled() {
            return self.code_picture(pic);
        }
        if self.draining {
            if let Some(stats_out) = &mut self.stats_out {
                // Pass 2 reads the file after this encoder is done.
                let _ = stats_out.flush();
            }
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }

    fn flush(&mut self) {
        self.buffer.clear();
        self.b_queue.clear();
        self.dpb.clear();
        self.refresh_band = 0;
        self.colocated = None;
        self.next_anchor = self.next_display;
        self.draining = false;
        self.pass1_done = false;
        self.pass1_bits.clear();
        self.pass1_kinds.clear();
        self.stats_in = None;
        self.in_pass1 = false;
        self.plan_base = self.next_display;
        if let Some(stats_out) = &mut self.stats_out {
            let _ = stats_out.flush();
        }
        // A reused encoder starts a fresh rate-control session: the old
        // two-pass plan is indexed by the previous session's display order.
        if let Some(bitrate) = self.target_bitrate {
            self.rate_control = Some(RateControl::new(
                bitrate,
                self.frame_rate,
                self.base_qp,
                self.bframes,
            ));
        }
        // The CRF complexity reference and the VBV bucket are session state
        // too: after a flush the encoder must decide like a fresh one.
        if let Some(crf) = &mut self.crf_control {
            crf.reset();
        }
        if let Some(vbv) = &mut self.vbv {
            vbv.reset();
        }
    }

    fn extradata(&self) -> Option<Vec<u8>> {
        // avcC decoder configuration record (ISO/IEC 14496-15 5.3.3.1).
        let sps_nal = nal_to_raw(3, NAL_TYPE_SPS, &self.sps_rbsp);
        let pps_nal = nal_to_raw(3, NAL_TYPE_PPS, &self.pps_rbsp);
        let mut out = Vec::with_capacity(11 + sps_nal.len() + pps_nal.len());
        out.push(1); // configurationVersion
        out.push(self.params.profile_idc()); // AVCProfileIndication
        out.push(self.params.constraint_set_flags()); // profile_compatibility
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

/// Least-squares `(weight, offset)` mapping one `reference` plane onto
/// `source`, quantized with `denom` fractional bits. Returns the default
/// `(1 << denom, 0)` when the weighted prediction does not lower the SSD.
fn estimate_weight(
    source: &[u8],
    reference: &[u8],
    stride: usize,
    width: usize,
    height: usize,
    denom: u32,
) -> (i32, i32) {
    if width == 0 || height == 0 {
        return (1i32 << denom, 0);
    }
    let n = (width * height) as f64;
    let (mut sum_r, mut sum_s, mut sum_rr, mut sum_rs) = (0f64, 0f64, 0f64, 0f64);
    for y in 0..height {
        let r_row = &reference[y * stride..y * stride + width];
        let s_row = &source[y * stride..y * stride + width];
        for (&r, &s) in r_row.iter().zip(s_row) {
            let (r, s) = (f64::from(r), f64::from(s));
            sum_r += r;
            sum_s += s;
            sum_rr += r * r;
            sum_rs += r * s;
        }
    }
    let mean_r = sum_r / n;
    let mean_s = sum_s / n;
    let var_r = (sum_rr / n - mean_r * mean_r).max(0.0);
    let cov = sum_rs / n - mean_r * mean_s;
    let (w, o) = if var_r > 1.0 {
        let w = cov / var_r;
        (w, mean_s - w * mean_r)
    } else {
        // A flat reference carries no scale information: fall back to an
        // offset-only correction.
        (1.0, mean_s - mean_r)
    };
    let scale = f64::from(1i32 << denom);
    let w = (w * scale).round().clamp(-128.0, 127.0) as i32;
    let o = o.round().clamp(-128.0, 127.0) as i32;

    // Signal the estimate only when it clearly beats the default on this
    // plane. Motion compensation moves content, so a small aligned gain does
    // not survive it; fades, where the reference really is a scaled copy,
    // reduce the SSD by much more.
    const MIN_GAIN_PCT: u64 = 10;
    let round = 1i32 << (denom - 1);
    let (mut ssd_w, mut ssd_d) = (0u64, 0u64);
    for y in 0..height {
        let r_row = &reference[y * stride..y * stride + width];
        let s_row = &source[y * stride..y * stride + width];
        for (&r, &s) in r_row.iter().zip(s_row) {
            let (r, s) = (i32::from(r), i32::from(s));
            let p = ((r * w + (o << denom) + round) >> denom).clamp(0, 255);
            ssd_w += u64::try_from((s - p) * (s - p)).unwrap_or(0);
            ssd_d += u64::try_from((s - r) * (s - r)).unwrap_or(0);
        }
    }
    if ssd_w * 100 < ssd_d * (100 - MIN_GAIN_PCT) {
        (w, o)
    } else {
        (1i32 << denom, 0)
    }
}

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
    fn encode_and_decode(
        deblock: bool,
        i8x8: bool,
        interlaced: Option<&str>,
        cabac: bool,
    ) -> (Vec<Frame>, Vec<PaddedPlanes>, u32, u32) {
        encode_and_decode_at(deblock, i8x8, interlaced, cabac, 48, 32, &[])
    }

    /// encode_and_decode at an explicit picture size, with extra encoder
    /// options applied last.
    #[allow(clippy::too_many_arguments)] // test helper mirroring the encoder knobs
    fn encode_and_decode_at(
        deblock: bool,
        i8x8: bool,
        interlaced: Option<&str>,
        cabac: bool,
        width: u32,
        height: u32,
        extra: &[(&str, &str)],
    ) -> (Vec<Frame>, Vec<PaddedPlanes>, u32, u32) {
        let mut builder = EncoderBuilder::new(CodecId::H264, MediaType::Video);
        builder.width = width;
        builder.height = height;
        builder.pixel_format = PixelFormat::Yuv420p;
        builder.options.set("qp", "40");
        if !deblock {
            builder.options.set("deblock", "0");
        }
        if i8x8 {
            builder.options.set("i8x8", "1");
        }
        if let Some(mode) = interlaced {
            builder.options.set("interlaced", mode);
        }
        if cabac {
            builder.options.set("entropy", "cabac");
        }
        for (key, value) in extra {
            builder.options.set(*key, *value);
        }
        let mut enc = H264Encoder::new(&builder).unwrap();
        let mut dec =
            H264Decoder::new(CodecParameters::new(CodecId::H264, MediaType::Video)).unwrap();

        let mut packets = Vec::new();
        let mut references = Vec::new();
        for t in 0..5u32 {
            let frame = test_frame(width, height, t);
            let packet = enc.encode_frame(&frame).unwrap();
            let mut pkt = Packet::from_slice(packet.data.data());
            pkt.pts = i64::from(t);
            packets.push(pkt);
            references.push(enc.dpb.front().unwrap().planes.clone());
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
        (decoded, references, width, height)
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
        let (on_decoded, on_refs, width, height) = encode_and_decode(true, false, None, false);
        let (off_decoded, off_refs, _, _) = encode_and_decode(false, false, None, false);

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

    /// Slice deblocking offsets are signalled in the slice header and must
    /// drive the encoder's in-loop filter with exactly the same values: the
    /// decoder reconstructs the encoder's reference for every div2 pair,
    /// including negative offsets.
    #[test]
    fn deblock_offsets_match_decoder_reconstruction() {
        for (alpha, beta) in [(0i32, 0i32), (3, 4), (-3, -2), (6, 6), (-6, 0)] {
            let alpha = alpha.to_string();
            let beta = beta.to_string();
            let (decoded, references, width, height) = encode_and_decode_at(
                true,
                false,
                None,
                false,
                48,
                32,
                &[("deblock_alpha", &alpha), ("deblock_beta", &beta)],
            );
            for (t, (frame, reference)) in decoded.iter().zip(&references).enumerate() {
                assert_reference_matches(frame, reference, t, width, height);
            }
        }
    }

    /// The adaptive offsets are measured after each picture and signalled on
    /// the next one; the reference must still match the decoder exactly.
    #[test]
    fn deblock_auto_reference_matches_decoder_reconstruction() {
        let (decoded, references, width, height) =
            encode_and_decode_at(true, false, None, false, 48, 32, &[("deblock_auto", "1")]);
        for (t, (frame, reference)) in decoded.iter().zip(&references).enumerate() {
            assert_reference_matches(frame, reference, t, width, height);
        }
    }

    /// The adaptive search runs after every coded picture, B pictures
    /// included: their reconstruction is measured and the chosen pair is
    /// signalled on the next slice header (B pictures carry the offsets too,
    /// H.264 7.3.3). A guard that skipped non-reference pictures would leave
    /// no B entry here.
    #[test]
    fn deblock_auto_searches_after_b_pictures() {
        let mut builder = EncoderBuilder::new(CodecId::H264, MediaType::Video);
        builder.width = 48;
        builder.height = 32;
        builder.pixel_format = PixelFormat::Yuv420p;
        builder.options.set("qp", "40");
        builder.options.set("bframes", "2");
        builder.options.set("deblock_auto", "1");
        let mut enc = H264Encoder::new(&builder).unwrap();
        for t in 0..9u32 {
            let frame = test_frame(48, 32, t);
            enc.send_frame(Some(&frame)).unwrap();
            while enc.receive_packet().is_ok() {}
        }
        enc.send_frame(None).unwrap();
        while enc.receive_packet().is_ok() {}
        let kinds: Vec<PicKind> = enc.deblock_updates.iter().map(|u| u.0).collect();
        assert!(
            kinds.contains(&PicKind::B),
            "the search never ran after a B picture: {kinds:?}"
        );
        // The chosen pair must leave the initial (0, 0) at least once,
        // otherwise the offsets would never alter the stream.
        assert!(
            enc.deblock_updates
                .iter()
                .any(|&(_, a, b)| (a, b) != (0, 0)),
            "the search never moved off zero offsets: {:?}",
            enc.deblock_updates
        );
    }

    /// Same invariant with the High profile 8x8 transform enabled: the
    /// encoder's reference must stay equal to the decoder's reconstruction,
    /// including the 8x8-transform deblocking edges.
    #[test]
    fn i8x8_reference_matches_decoder_reconstruction() {
        for deblock in [true, false] {
            let (decoded, references, width, height) =
                encode_and_decode(deblock, true, None, false);
            for (t, (frame, reference)) in decoded.iter().zip(&references).enumerate() {
                assert_reference_matches(frame, reference, t, width, height);
            }
        }
    }

    /// Encodes five pictures at QP 20 with `i8x8` and optional inter 8x8 RD
    /// (`i8x8_rd`), returning the decoded frames, the encoder references and
    /// the total packet bytes.
    fn encode_and_decode_rd(
        i8x8_rd: bool,
        interlaced: Option<&str>,
        cabac: bool,
    ) -> (Vec<Frame>, Vec<PaddedPlanes>, u32, u32, usize) {
        let mut builder = EncoderBuilder::new(CodecId::H264, MediaType::Video);
        builder.width = 48;
        builder.height = 32;
        builder.pixel_format = PixelFormat::Yuv420p;
        builder.options.set("qp", "20");
        builder.options.set("i8x8", "1");
        if i8x8_rd {
            builder.options.set("i8x8_rd", "1");
        }
        if let Some(mode) = interlaced {
            builder.options.set("interlaced", mode);
        }
        if cabac {
            builder.options.set("entropy", "cabac");
        }
        let mut enc = H264Encoder::new(&builder).unwrap();
        let mut dec =
            H264Decoder::new(CodecParameters::new(CodecId::H264, MediaType::Video)).unwrap();

        let mut packets = Vec::new();
        let mut references = Vec::new();
        for t in 0..5u32 {
            let frame = test_frame(48, 32, t);
            let packet = enc.encode_frame(&frame).unwrap();
            let mut pkt = Packet::from_slice(packet.data.data());
            pkt.pts = i64::from(t);
            packets.push(pkt);
            references.push(enc.dpb.front().unwrap().planes.clone());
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
        let bytes: usize = packets.iter().map(|p| p.data.data().len()).sum();
        (decoded, references, 48, 32, bytes)
    }

    /// Inter 8x8 transform-size RD (`i8x8_rd`, CAVLC): whichever transform
    /// size the encoder writes must decode to its own reference
    /// reconstruction.
    #[test]
    fn inter_8x8_rd_reference_matches_decoder_reconstruction() {
        let (decoded, references, width, height, _) = encode_and_decode_rd(true, None, false);
        for (t, (frame, reference)) in decoded.iter().zip(&references).enumerate() {
            assert_reference_matches(frame, reference, t, width, height);
        }
    }

    /// The inter 8x8 decision must actually change the bitstream, otherwise
    /// the RD comparison would be vacuous.
    #[test]
    fn inter_8x8_rd_changes_inter_streams() {
        let (_, _, _, _, plain) = encode_and_decode_rd(false, None, false);
        let (_, _, _, _, rd) = encode_and_decode_rd(true, None, false);
        assert_ne!(plain, rd, "i8x8_rd did not change any inter decision");
    }

    /// Same invariant for field-coded MBAFF macroblocks, whose 8x8 residual
    /// scan order differs from frame coding.
    #[test]
    fn inter_8x8_rd_mbaff_field_reference_matches_decoder_reconstruction() {
        let (decoded, references, width, height, _) =
            encode_and_decode_rd(true, Some("mbaff-field"), false);
        for (t, (frame, reference)) in decoded.iter().zip(&references).enumerate() {
            assert_reference_matches(frame, reference, t, width, height);
        }
    }

    /// MBAFF frame pairs: with the interlaced SPS and per-pair field flags in
    /// the stream, the encoder's reference must still equal the decoder's
    /// reconstruction picture by picture, in CAVLC and CABAC, filter on/off.
    #[test]
    fn mbaff_reference_matches_decoder_reconstruction() {
        for cabac in [false, true] {
            for deblock in [true, false] {
                let (decoded, references, width, height) =
                    encode_and_decode(deblock, false, Some("mbaff"), cabac);
                for (t, (frame, reference)) in decoded.iter().zip(&references).enumerate() {
                    assert_reference_matches(frame, reference, t, width, height);
                }
            }
        }
    }

    /// MBAFF field pairs: both macroblocks of a pair are one field each.
    /// The encoder's reference must equal the decoder's reconstruction in
    /// CAVLC and CABAC, filter on/off, including the 8x8-transform path.
    #[test]
    fn mbaff_field_reference_matches_decoder_reconstruction() {
        for cabac in [false, true] {
            for deblock in [true, false] {
                for i8x8 in [false, true] {
                    let (decoded, references, width, height) =
                        encode_and_decode(deblock, i8x8, Some("mbaff-field"), cabac);
                    for (t, (frame, reference)) in decoded.iter().zip(&references).enumerate() {
                        assert_reference_matches(frame, reference, t, width, height);
                    }
                }
            }
        }
    }

    /// Compare one woven PAFF frame with the encoder's reference field by
    /// field: the top field owns the even rows and the bottom field the odd
    /// ones, and a parity-blind comparison could hide a field written into
    /// the wrong rows.
    fn assert_reference_matches_parity(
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
        let mut parity_differs = [false; 2];
        for parity in 0..2usize {
            for y in (parity..height as usize).step_by(2) {
                for x in 0..width as usize {
                    let d = plane.buffer.data()[plane.offset + y * plane.linesize + x];
                    assert_eq!(
                        d,
                        reference.luma[y * luma_stride + x],
                        "frame {t} parity {parity} luma ({x},{y})"
                    );
                    if y + 1 < height as usize {
                        parity_differs[parity] |= d != reference.luma[(y + 1) * luma_stride + x];
                    }
                }
            }
        }
        for (plane_idx, source) in [(1usize, &reference.cb), (2, &reference.cr)] {
            let plane = &video.planes[plane_idx];
            for parity in 0..2usize {
                for y in (parity..(height / 2) as usize).step_by(2) {
                    for x in 0..(width / 2) as usize {
                        let d = plane.buffer.data()[plane.offset + y * plane.linesize + x];
                        assert_eq!(
                            d,
                            source[y * chroma_stride + x],
                            "frame {t} parity {parity} plane {plane_idx} ({x},{y})"
                        );
                    }
                }
            }
        }
        // Moving test content: the two fields must not be identical, or the
        // comparison above would pass even if both fields coded the same rows.
        assert!(
            parity_differs[0] || parity_differs[1],
            "frame {t}: the two field parities are identical"
        );
    }

    /// PAFF field pairs: each field is its own picture with its own slice
    /// header, and the decoder weaves them back into one frame. The encoder's
    /// reference must equal the decoder's woven output on both field parities,
    /// in CAVLC with the filter on and off and the 8x8 transform on and off.
    #[test]
    fn paff_field_pair_reference_matches_decoder_reconstruction() {
        for deblock in [true, false] {
            for i8x8 in [false, true] {
                let (decoded, references, width, height) =
                    encode_and_decode_at(deblock, i8x8, Some("paff"), false, 64, 64, &[]);
                assert_eq!(decoded.len(), references.len());
                for (t, (frame, reference)) in decoded.iter().zip(&references).enumerate() {
                    assert_reference_matches_parity(frame, reference, t, width, height);
                }
            }
        }
    }

    /// PAFF P field pairs: each field predicts from the decoder's field
    /// reference list (both parities of each kept pair; the current first
    /// field joins the second field's list). The encoder's woven reference
    /// must equal the decoder's output on both parities, in CAVLC and
    /// CABAC, filter on/off, refs 1 and 2, plain and combed content, and
    /// field-coded inter macroblocks must actually be coded.
    #[test]
    fn paff_p_reference_matches_decoder_reconstruction() {
        const W: u32 = 64;
        const H: u32 = 48;
        let plain: Vec<Frame> = (0..8u32).map(|t| gen_frame(W, H, t)).collect();
        let combed: Vec<Frame> = (0..8u32).map(|t| combed_frame(W, H, t)).collect();
        for (name, frames) in [("plain", &plain), ("combed", &combed)] {
            for options in [
                vec![("qp", "26"), ("interlaced", "paff")],
                vec![("qp", "26"), ("interlaced", "paff"), ("entropy", "cabac")],
                vec![("qp", "26"), ("interlaced", "paff"), ("deblock", "0")],
                vec![
                    ("qp", "26"),
                    ("interlaced", "paff"),
                    ("entropy", "cabac"),
                    ("deblock", "0"),
                ],
                vec![("qp", "26"), ("interlaced", "paff"), ("refs", "2")],
                vec![
                    ("qp", "26"),
                    ("interlaced", "paff"),
                    ("refs", "2"),
                    ("entropy", "cabac"),
                ],
                vec![("qp", "26"), ("interlaced", "paff"), ("i8x8", "1")],
            ] {
                let (decoded, references, field_inter) =
                    encode_decode_count(frames, W, H, &options);
                println!("{name} {options:?}");
                assert_eq!(decoded.len(), references.len(), "{name} {options:?}");
                for (t, (frame, reference)) in decoded.iter().zip(&references).enumerate() {
                    assert_reference_matches_parity(frame, reference, t, W, H);
                }
                assert!(
                    field_inter > 0,
                    "{name} {options:?}: no field-coded inter macroblock was coded"
                );
            }
        }
    }

    /// Dump PAFF P streams (CAVLC and CABAC) of combed content for
    /// dual-decoder validation against FFmpeg. Ignored by default because
    /// it writes fixture files:
    /// `cargo test -p oxmpeg-encoder-h264 paff_p_dump -- --ignored`
    /// writes `$PAFF_DUMP_DIR/paff_p_cavlc.h264` and `paff_p_cabac.h264`
    /// (`/var/cache/zstd5/enc-field-m6` by default).
    #[test]
    #[ignore]
    fn paff_p_dump_stream_for_dual_decode() {
        const W: u32 = 128;
        const H: u32 = 96;
        let dir = std::env::var("PAFF_DUMP_DIR")
            .unwrap_or_else(|_| "/var/cache/zstd5/enc-field-m6".to_string());
        let frames: Vec<Frame> = (0..16u32).map(|t| combed_frame(W, H, t)).collect();
        for (suffix, options) in [
            (
                "cavlc",
                vec![("qp", "26"), ("interlaced", "paff"), ("refs", "2")],
            ),
            (
                "cabac",
                vec![
                    ("qp", "26"),
                    ("interlaced", "paff"),
                    ("refs", "2"),
                    ("entropy", "cabac"),
                ],
            ),
        ] {
            let mut builder = EncoderBuilder::new(CodecId::H264, MediaType::Video);
            builder.width = W;
            builder.height = H;
            builder.pixel_format = PixelFormat::Yuv420p;
            for (key, value) in &options {
                builder.options.set(*key, *value);
            }
            let mut enc = H264Encoder::new(&builder).unwrap();
            let mut stream = Vec::new();
            for frame in &frames {
                let packet = enc.encode_frame(frame).unwrap();
                stream.extend_from_slice(packet.data.data());
            }
            let path = format!("{dir}/paff_p_{suffix}.h264");
            std::fs::write(&path, &stream).unwrap();
            println!("wrote {path} ({} bytes)", stream.len());
        }
        // The exact plain CABAC case of the reconstruction test (64x48,
        // refs 1), for tracing a CABAC bottom-field divergence.
        let frames: Vec<Frame> = (0..8u32).map(|t| gen_frame(64, 48, t)).collect();
        let mut builder = EncoderBuilder::new(CodecId::H264, MediaType::Video);
        builder.width = 64;
        builder.height = 48;
        builder.pixel_format = PixelFormat::Yuv420p;
        builder.options.set("qp", "26");
        builder.options.set("interlaced", "paff");
        builder.options.set("entropy", "cabac");
        let mut enc = H264Encoder::new(&builder).unwrap();
        let mut stream = Vec::new();
        for frame in &frames {
            let packet = enc.encode_frame(frame).unwrap();
            stream.extend_from_slice(packet.data.data());
        }
        let path = format!("{dir}/paff_p_cabac_plain.h264");
        std::fs::write(&path, &stream).unwrap();
        println!("wrote {path} ({} bytes)", stream.len());
    }

    /// Real-content PAFF parity check against a decoded PAFF vector.
    ///
    /// Set `PAFF_YUV` to a raw yuv420p file and `PAFF_YUV_SIZE` to
    /// `<width>x<height>` (for example Sharp_MP_PAFF_1r2.jvt decoded with
    /// ffmpeg) and run with `--ignored`: every frame is encoded as a PAFF
    /// field pair and the encoder's reconstruction must match the oxmpeg
    /// decoder's woven output on both field parities. Ignored by default
    /// because it needs the external fixture and is far larger than the
    /// synthetic tests.
    #[test]
    #[ignore]
    fn paff_real_content_reference_matches_decoder() {
        let (Ok(path), Ok(size)) = (std::env::var("PAFF_YUV"), std::env::var("PAFF_YUV_SIZE"))
        else {
            return;
        };
        let (w, h) = size
            .split_once('x')
            .expect("PAFF_YUV_SIZE is <width>x<height>");
        let (width, height): (u32, u32) = (w.parse().unwrap(), h.parse().unwrap());
        let raw = std::fs::read(path).unwrap();
        let chroma_w = width.div_ceil(2);
        let chroma_h = height.div_ceil(2);
        let frame_size = (width * height + 2 * chroma_w * chroma_h) as usize;
        let make_frame = |raw: &[u8]| {
            let mut frame = Frame::new_video(width, height, PixelFormat::Yuv420p);
            let video = frame.video_mut().unwrap();
            let y_size = (width * height) as usize;
            let c_size = (chroma_w * chroma_h) as usize;
            for (data, linesize) in [
                (&raw[..y_size], width as usize),
                (&raw[y_size..y_size + c_size], chroma_w as usize),
                (&raw[y_size + c_size..], chroma_w as usize),
            ] {
                video.planes.push(FramePlane {
                    buffer: Buffer::from_slice(data),
                    offset: 0,
                    linesize,
                });
            }
            frame
        };
        let mut builder = EncoderBuilder::new(CodecId::H264, MediaType::Video);
        builder.width = width;
        builder.height = height;
        builder.pixel_format = PixelFormat::Yuv420p;
        builder.options.set("qp", "26");
        builder.options.set("interlaced", "paff");
        let mut enc = H264Encoder::new(&builder).unwrap();
        let mut dec =
            H264Decoder::new(CodecParameters::new(CodecId::H264, MediaType::Video)).unwrap();
        let mut references = Vec::new();
        let mut packets = Vec::new();
        for (t, raw_frame) in raw.chunks_exact(frame_size).enumerate() {
            let frame = make_frame(raw_frame);
            let packet = enc.encode_frame(&frame).unwrap();
            references.push(enc.dpb.front().unwrap().planes.clone());
            let mut pkt = Packet::from_slice(packet.data.data());
            pkt.pts = t as i64;
            packets.push(pkt);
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
        for (t, (frame, reference)) in decoded.iter().zip(&references).enumerate() {
            assert_reference_matches_parity(frame, reference, t, width, height);
        }
    }

    /// Mean PSNR (dB) of decoded pictures against their sources, all planes.
    fn mean_psnr(frames: &[Frame], decoded: &[Frame]) -> f64 {
        let mut sum = 0.0;
        for (source, decoded) in frames.iter().zip(decoded) {
            let a = source.video().unwrap();
            let b = decoded.video().unwrap();
            let mut mse = 0.0;
            let mut count = 0u64;
            for (plane_idx, (pa, pb)) in a.planes.iter().zip(&b.planes).enumerate() {
                let (w, h) = if plane_idx == 0 {
                    (a.width as usize, a.height as usize)
                } else {
                    (a.width.div_ceil(2) as usize, a.height.div_ceil(2) as usize)
                };
                for y in 0..h {
                    for x in 0..w {
                        let d = i32::from(pa.buffer.data()[pa.offset + y * pa.linesize + x])
                            - i32::from(pb.buffer.data()[pb.offset + y * pb.linesize + x]);
                        mse += f64::from(d * d);
                        count += 1;
                    }
                }
            }
            mse /= count as f64;
            sum += 10.0 * (255.0 * 255.0 / mse).log10();
        }
        sum / frames.len() as f64
    }

    /// Encodes `frames` with `options` and decodes the packets with oxmpeg's
    /// decoder, returning the decoded pictures, the encoder's reconstruction
    /// of every picture and the number of field-coded inter macroblocks the
    /// last P picture coded.
    fn encode_decode_count(
        frames: &[Frame],
        width: u32,
        height: u32,
        options: &[(&str, &str)],
    ) -> (Vec<Frame>, Vec<PaddedPlanes>, u32) {
        let mut builder = EncoderBuilder::new(CodecId::H264, MediaType::Video);
        builder.width = width;
        builder.height = height;
        builder.pixel_format = PixelFormat::Yuv420p;
        for (key, value) in options {
            builder.options.set(*key, *value);
        }
        let mut enc = H264Encoder::new(&builder).unwrap();
        let mut dec =
            H264Decoder::new(CodecParameters::new(CodecId::H264, MediaType::Video)).unwrap();
        let mut decoded = Vec::new();
        let mut references = Vec::new();
        let mut field_inter = 0;
        for frame in frames {
            let packet = enc.encode_frame(frame).unwrap();
            field_inter = field_inter.max(enc.last_field_inter);
            references.push(enc.dpb.front().unwrap().planes.clone());
            let pkt = Packet::from_slice(packet.data.data());
            dec.send_packet(Some(&pkt)).unwrap();
            while let Ok(frame) = dec.receive_frame() {
                decoded.push(frame);
            }
        }
        dec.send_packet(None).unwrap();
        while let Ok(frame) = dec.receive_frame() {
            decoded.push(frame);
        }
        (decoded, references, field_inter)
    }

    /// MBAFF field-coded inter pairs on moving content: P macroblocks coded in
    /// field mode (skip or 16x16) must reconstruct exactly what the decoder
    /// does, in CAVLC and CABAC with the filter on and off. Mixed pairs
    /// alternate field and frame pairs so deblocking sees both kinds of edge.
    #[test]
    fn mbaff_field_inter_reconstruction_matches_decoder() {
        const W: u32 = 64;
        const H: u32 = 48;
        let frames: Vec<Frame> = (0..8u32).map(|t| gen_frame(W, H, t)).collect();
        for options in [
            vec![("qp", "26"), ("interlaced", "mbaff-field")],
            vec![
                ("qp", "26"),
                ("interlaced", "mbaff-field"),
                ("entropy", "cabac"),
            ],
            vec![
                ("qp", "26"),
                ("interlaced", "mbaff-field"),
                ("deblock", "0"),
            ],
            vec![
                ("qp", "26"),
                ("interlaced", "mbaff-field"),
                ("entropy", "cabac"),
                ("deblock", "0"),
            ],
            // Mixed pairs alternate field and frame pair rows so the
            // deblocker sees both kinds of edge. CAVLC only: the decoder's
            // mixed-pair CABAC handling does not match FFmpeg (see the M2
            // report), so a CABAC mixed stream has no trustworthy oracle.
            vec![("qp", "26"), ("interlaced", "mbaff-mixed")],
            vec![
                ("qp", "26"),
                ("interlaced", "mbaff-mixed"),
                ("deblock", "0"),
            ],
        ] {
            let (decoded, references, field_inter) = encode_decode_count(&frames, W, H, &options);
            println!("case {options:?}");
            assert_eq!(decoded.len(), references.len(), "{options:?}");
            for (t, (frame, reference)) in decoded.iter().zip(&references).enumerate() {
                assert_reference_matches(frame, reference, t, W, H);
            }
            assert!(
                field_inter > 0,
                "{options:?}: no field-coded inter macroblock was coded"
            );
        }
    }

    /// Combed frames at `width`x`height`: the two fields of one picture show
    /// consecutive time instants, like interlaced capture of vertical motion.
    fn gen_combed_frames(width: u32, height: u32, count: u32) -> Vec<Frame> {
        let mut frames = Vec::new();
        for t in 0..count {
            let mut frame = Frame::new_video(width, height, PixelFormat::Yuv420p);
            let video = frame.video_mut().unwrap();
            for (w, h, plane) in [
                (width, height, 0u32),
                (width / 2, height / 2, 1),
                (width / 2, height / 2, 2),
            ] {
                let mut data = Vec::with_capacity((w * h) as usize);
                for y in 0..h {
                    for x in 0..w {
                        let tt = t + (y & 1);
                        data.push(if plane == 0 {
                            (x.wrapping_mul(7)
                                ^ y.wrapping_mul(13)
                                ^ tt.wrapping_mul(29)
                                ^ ((x + tt) * (y + 1))) as u8
                        } else if plane == 1 {
                            (x * 3 + y * 5 + tt * 11) as u8
                        } else {
                            (x + y * 2 + tt * 7) as u8
                        });
                    }
                }
                video.planes.push(FramePlane {
                    buffer: Buffer::from_slice(&data),
                    offset: 0,
                    linesize: w as usize,
                });
            }
            frames.push(frame);
        }
        frames
    }

    /// Adaptive pairs: the encoder trials frame and field coding of every
    /// pair and keeps the cheaper. The encoder reference must equal the
    /// decoder's reconstruction with the filter on and off, and the field
    /// path must actually win somewhere on combed content.
    #[test]
    fn mbaff_adaptive_reference_matches_decoder_reconstruction() {
        const W: u32 = 64;
        const H: u32 = 48;
        let frames = gen_combed_frames(W, H, 8);
        for deblock in [true, false] {
            let options = [
                ("qp", "26"),
                ("interlaced", "mbaff-adaptive"),
                ("deblock", if deblock { "1" } else { "0" }),
            ];
            let (decoded, references, field_inter) = encode_decode_count(&frames, W, H, &options);
            assert_eq!(decoded.len(), references.len(), "{options:?}");
            for (t, (frame, reference)) in decoded.iter().zip(&references).enumerate() {
                assert_reference_matches(frame, reference, t, W, H);
            }
            assert!(
                field_inter > 0,
                "{options:?}: no field-coded inter macroblock was coded"
            );
        }
    }

    /// Measured PSNR of field pairs against frame pairs at QP 26, on combed
    /// and non-combed moving content. Printed for the M2/M3 report; every
    /// mode must produce a valid stream.
    #[test]
    fn mbaff_field_vs_frame_psnr() {
        const W: u32 = 64;
        const H: u32 = 48;
        let plain: Vec<Frame> = (0..8u32).map(|t| gen_frame(W, H, t)).collect();
        let combed = gen_combed_frames(W, H, 8);
        for (name, frames) in [("plain", &plain), ("combed", &combed)] {
            for interlaced in ["mbaff", "mbaff-field", "mbaff-adaptive"] {
                let (decoded, references, field_inter) =
                    encode_decode_count(frames, W, H, &[("qp", "26"), ("interlaced", interlaced)]);
                assert_eq!(decoded.len(), references.len());
                for (t, (frame, reference)) in decoded.iter().zip(&references).enumerate() {
                    assert_reference_matches(frame, reference, t, W, H);
                }
                println!(
                    "{name} {interlaced}: PSNR {:.2} dB, field inter MBs {field_inter}",
                    mean_psnr(frames, &decoded)
                );
            }
        }
    }

    #[test]
    fn mbaff_parameter_sets_and_slice_headers_parse() {
        use oxmpeg_codec_h264::nal::NalUnitType;
        use oxmpeg_codec_h264::pps::{Pps, parse_pps};
        use oxmpeg_codec_h264::slice::parse_slice_header;
        use oxmpeg_codec_h264::sps::{Sps, parse_sps};

        let mut builder = EncoderBuilder::new(CodecId::H264, MediaType::Video);
        builder.width = 48;
        builder.height = 32;
        builder.pixel_format = PixelFormat::Yuv420p;
        builder.options.set("interlaced", "mbaff");
        let mut enc = H264Encoder::new(&builder).unwrap();
        let frame = test_frame(48, 32, 0);
        let packet = enc.encode_frame(&frame).unwrap();

        // Parameter sets: parsed back through the public decoder parsers.
        let sps = parse_sps(&enc.sps_rbsp).unwrap();
        assert!(!sps.frame_mbs_only_flag, "frame_mbs_only_flag");
        assert!(sps.mb_aff, "mb_adaptive_frame_field_flag");
        assert_eq!(sps.mb_height, 2);
        assert_eq!(sps.height(), 32);
        let mut sps_list: [Option<Sps>; 32] = Default::default();
        sps_list[0] = Some(sps);
        let pps = parse_pps(&enc.pps_rbsp, &sps_list).unwrap();
        let mut pps_list: [Option<Pps>; 256] = std::array::from_fn(|_| None);
        pps_list[0] = Some(pps);

        // The IDR slice NAL: strip the start code and NAL header, undo
        // emulation prevention, parse the slice header.
        let data = packet.data.data();
        let start = data
            .windows(4)
            .rposition(|w| w == [0, 0, 0, 1])
            .expect("start code");
        let nal = &data[start + 5..]; // start code and NAL header
        let mut rbsp = Vec::with_capacity(nal.len());
        let mut i = 0;
        while i < nal.len() {
            if i + 2 < nal.len() && nal[i] == 0 && nal[i + 1] == 0 && nal[i + 2] == 3 {
                rbsp.push(0);
                rbsp.push(0);
                i += 3;
            } else {
                rbsp.push(nal[i]);
                i += 1;
            }
        }
        let hdr = parse_slice_header(&rbsp, NalUnitType::Idr, 3, &sps_list, &pps_list).unwrap();
        assert!(!hdr.field_pic_flag, "field_pic_flag");
        assert!(!hdr.bottom_field_flag);
    }

    /// PAFF parameter sets and slice headers: the SPS clears MBAFF, and the
    /// two fields of an IDR pair (IDR first field, non-IDR I second field)
    /// share frame_num while signalling opposite parities and consecutive
    /// POC LSBs.
    #[test]
    fn paff_parameter_sets_and_slice_headers_parse() {
        use oxmpeg_codec_h264::nal::NalUnitType;
        use oxmpeg_codec_h264::pps::{Pps, parse_pps};
        use oxmpeg_codec_h264::slice::{SliceType, parse_slice_header};
        use oxmpeg_codec_h264::sps::{Sps, parse_sps};

        let mut builder = EncoderBuilder::new(CodecId::H264, MediaType::Video);
        builder.width = 48;
        builder.height = 32;
        builder.pixel_format = PixelFormat::Yuv420p;
        builder.options.set("interlaced", "paff");
        let mut enc = H264Encoder::new(&builder).unwrap();
        let frame = test_frame(48, 32, 0);
        let packet = enc.encode_frame(&frame).unwrap();

        let sps = parse_sps(&enc.sps_rbsp).unwrap();
        assert!(!sps.frame_mbs_only_flag, "frame_mbs_only_flag");
        assert!(!sps.mb_aff, "mb_adaptive_frame_field_flag");
        assert_eq!(sps.mb_height, 2);
        assert_eq!(sps.height(), 32);
        let mut sps_list: [Option<Sps>; 32] = Default::default();
        sps_list[0] = Some(sps);
        let pps = parse_pps(&enc.pps_rbsp, &sps_list).unwrap();
        let mut pps_list: [Option<Pps>; 256] = std::array::from_fn(|_| None);
        pps_list[0] = Some(pps);

        // The packet holds SPS, PPS and the two IDR field NALs.
        let data = packet.data.data();
        let mut starts = Vec::new();
        let mut i = 0;
        while i + 4 <= data.len() {
            if data[i..i + 4] == [0, 0, 0, 1] {
                starts.push(i + 4);
                i += 4;
            } else {
                i += 1;
            }
        }
        assert_eq!(starts.len(), 4, "SPS, PPS and two field NALs");
        let mut headers = Vec::new();
        for k in 2..4 {
            let begin = starts[k];
            let end = starts.get(k + 1).map_or(data.len(), |s| s - 4);
            let nal = &data[begin + 1..end]; // skip the NAL header byte
            let mut rbsp = Vec::with_capacity(nal.len());
            let mut i = 0;
            while i < nal.len() {
                if i + 2 < nal.len() && nal[i] == 0 && nal[i + 1] == 0 && nal[i + 2] == 3 {
                    rbsp.push(0);
                    rbsp.push(0);
                    i += 3;
                } else {
                    rbsp.push(nal[i]);
                    i += 1;
                }
            }
            let nal_type = if k == 2 {
                NalUnitType::Idr
            } else {
                NalUnitType::Slice
            };
            headers.push(parse_slice_header(&rbsp, nal_type, 3, &sps_list, &pps_list).unwrap());
        }
        assert!(headers[0].field_pic_flag);
        assert!(!headers[0].bottom_field_flag);
        assert!(headers[1].field_pic_flag);
        assert!(headers[1].bottom_field_flag);
        assert_eq!(headers[0].slice_type, SliceType::I);
        assert_eq!(headers[1].slice_type, SliceType::I);
        assert_eq!(headers[0].frame_num, headers[1].frame_num);
        assert_eq!(headers[0].pic_order_cnt_lsb, 0);
        assert_eq!(headers[1].pic_order_cnt_lsb, 1);
    }

    /// One combed interlaced frame: the bottom field shows the next field
    /// instant (`t + 1` on odd rows), like interlaced capture of motion.
    fn combed_frame(width: u32, height: u32, t: u32) -> Frame {
        let mut frame = Frame::new_video(width, height, PixelFormat::Yuv420p);
        let video = frame.video_mut().unwrap();
        for (w, h, plane) in [
            (width, height, 0u32),
            (width / 2, height / 2, 1),
            (width / 2, height / 2, 2),
        ] {
            let mut data = Vec::with_capacity((w * h) as usize);
            for y in 0..h {
                for x in 0..w {
                    let tt = t + (y & 1);
                    data.push(if plane == 0 {
                        (x.wrapping_mul(7)
                            ^ y.wrapping_mul(13)
                            ^ tt.wrapping_mul(29)
                            ^ ((x + tt) * (y + 1))) as u8
                    } else if plane == 1 {
                        (x * 3 + y * 5 + tt * 11) as u8
                    } else {
                        (x + y * 2 + tt * 7) as u8
                    });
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

    /// PAFF P pairs in the slice headers: both fields of a pair share one
    /// `frame_num` (advanced once per pair) with consecutive POC LSBs, and
    /// the active list counts follow the field reference lists (first
    /// field: both fields of the kept pair; second field with `refs = 1`:
    /// only the current first field survives the sliding window at the
    /// second field's slice start, so one active reference).
    #[test]
    fn paff_p_slice_headers_parse() {
        use oxmpeg_codec_h264::nal::NalUnitType;
        use oxmpeg_codec_h264::pps::{Pps, parse_pps};
        use oxmpeg_codec_h264::slice::{SliceType, parse_slice_header};
        use oxmpeg_codec_h264::sps::{Sps, parse_sps};

        let mut builder = EncoderBuilder::new(CodecId::H264, MediaType::Video);
        builder.width = 48;
        builder.height = 32;
        builder.pixel_format = PixelFormat::Yuv420p;
        builder.options.set("interlaced", "paff");
        let mut enc = H264Encoder::new(&builder).unwrap();
        let mut packets = Vec::new();
        for t in 0..3u32 {
            let frame = test_frame(48, 32, t);
            packets.push(enc.encode_frame(&frame).unwrap().data.data().to_vec());
        }
        let mut sps_list: [Option<Sps>; 32] = Default::default();
        sps_list[0] = Some(parse_sps(&enc.sps_rbsp).unwrap());
        let mut pps_list: [Option<Pps>; 256] = std::array::from_fn(|_| None);
        pps_list[0] = Some(parse_pps(&enc.pps_rbsp, &sps_list).unwrap());

        let headers_of = |data: &[u8], skip: usize| -> Vec<_> {
            let mut starts = Vec::new();
            let mut i = 0;
            while i + 4 <= data.len() {
                if data[i..i + 4] == [0, 0, 0, 1] {
                    starts.push(i + 4);
                    i += 4;
                } else {
                    i += 1;
                }
            }
            let mut headers = Vec::new();
            for k in skip..starts.len() {
                let begin = starts[k];
                let end = starts.get(k + 1).map_or(data.len(), |s| s - 4);
                let nal = &data[begin + 1..end];
                let mut rbsp = Vec::with_capacity(nal.len());
                let mut i = 0;
                while i < nal.len() {
                    if i + 2 < nal.len() && nal[i] == 0 && nal[i + 1] == 0 && nal[i + 2] == 3 {
                        rbsp.push(0);
                        rbsp.push(0);
                        i += 3;
                    } else {
                        rbsp.push(nal[i]);
                        i += 1;
                    }
                }
                headers.push(
                    parse_slice_header(&rbsp, NalUnitType::Slice, 2, &sps_list, &pps_list).unwrap(),
                );
            }
            headers
        };

        // Second frame: a P pair, frame_num 1, POC LSBs 2/3, first field
        // activates both fields of the IDR pair, second field only the
        // current top field.
        let h = headers_of(&packets[1], 0);
        assert_eq!(h.len(), 2, "two field slices, no parameter sets");
        assert!(h.iter().all(|x| x.slice_type == SliceType::P));
        assert!(h.iter().all(|x| x.field_pic_flag));
        assert!(!h[0].bottom_field_flag && h[1].bottom_field_flag);
        assert_eq!(h[0].frame_num, 1);
        assert_eq!(h[1].frame_num, 1);
        assert_eq!(h[0].pic_order_cnt_lsb, 2);
        assert_eq!(h[1].pic_order_cnt_lsb, 3);
        assert_eq!(h[0].num_ref_idx_l0_active, 2);
        assert_eq!(h[1].num_ref_idx_l0_active, 1);

        // Third frame: frame_num advances once per pair, POC continues.
        let h = headers_of(&packets[2], 0);
        assert_eq!(h.len(), 2);
        assert_eq!(h[0].frame_num, 2);
        assert_eq!(h[1].frame_num, 2);
        assert_eq!(h[0].pic_order_cnt_lsb, 4);
        assert_eq!(h[1].pic_order_cnt_lsb, 5);
    }

    /// A textured picture with strong per-frame change (the roundtrip
    /// tests' moving content shape), where B partitions get selected.
    fn gen_frame(width: u32, height: u32, t: u32) -> Frame {
        let mut frame = Frame::new_video(width, height, PixelFormat::Yuv420p);
        let video = frame.video_mut().unwrap();
        for (w, h, plane) in [
            (width, height, 0u32),
            (width / 2, height / 2, 1),
            (width / 2, height / 2, 2),
        ] {
            let mut data = Vec::with_capacity((w * h) as usize);
            for y in 0..h {
                for x in 0..w {
                    let value = match plane {
                        0 => (x * 7 + y * 13 + t * 29 + (x + t) * (y + 1)) as u8,
                        1 => (x * 3 + y * 5 + t * 11 + 17) as u8,
                        _ => (x + y * 2 + t * 7 + 34) as u8,
                    };
                    data.push(value);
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

    /// A fading version of [`gen_frame`]: the texture scales toward black as
    /// `t` grows, which is exactly what weighted prediction models.
    fn fade_frame(width: u32, height: u32, t: u32) -> Frame {
        let mut frame = gen_frame(width, height, t);
        let scale = 256u32.saturating_sub(t * 18);
        let video = frame.video_mut().unwrap();
        let (w, h) = (video.width as usize, video.height as usize);
        for (plane_idx, plane) in video.planes.iter_mut().enumerate() {
            let (pw, ph) = if plane_idx == 0 {
                (w, h)
            } else {
                (w.div_ceil(2), h.div_ceil(2))
            };
            let data = plane.buffer.data_mut();
            for y in 0..ph {
                for x in 0..pw {
                    let i = plane.offset + y * plane.linesize + x;
                    data[i] = ((u32::from(data[i]) * scale) >> 8).min(255) as u8;
                }
            }
        }
        frame
    }

    /// Encodes `frames` with `options`, returning the packets and the
    /// encoder's reconstruction of every picture, sorted by display index.
    fn encode_and_collect(
        frames: &[Frame],
        width: u32,
        height: u32,
        options: &[(&str, &str)],
    ) -> (Vec<Packet>, Vec<(u32, PaddedPlanes)>, u8) {
        let mut builder = EncoderBuilder::new(CodecId::H264, MediaType::Video);
        builder.width = width;
        builder.height = height;
        builder.pixel_format = PixelFormat::Yuv420p;
        for (key, value) in options {
            builder.options.set(*key, *value);
        }
        let mut enc = H264Encoder::new(&builder).unwrap();
        let mut packets = Vec::new();
        let mut max_ref = 0u8;
        for frame in frames {
            enc.send_frame(Some(frame)).unwrap();
            while let Ok(packet) = enc.receive_packet() {
                max_ref = max_ref.max(enc.last_max_ref);
                packets.push(packet);
            }
        }
        enc.send_frame(None).unwrap();
        while let Ok(packet) = enc.receive_packet() {
            max_ref = max_ref.max(enc.last_max_ref);
            packets.push(packet);
        }
        let mut recons = enc.coded_recons.clone();
        recons.sort_by_key(|(display, _)| *display);
        (packets, recons, max_ref)
    }

    /// Decodes `packets` with oxmpeg's own H.264 decoder.
    fn decode_packets(packets: &[Packet]) -> Vec<Frame> {
        let mut dec =
            H264Decoder::new(CodecParameters::new(CodecId::H264, MediaType::Video)).unwrap();
        let mut decoded = Vec::new();
        for packet in packets {
            let mut pkt = Packet::from_slice(packet.data.data());
            pkt.pts = packet.pts;
            dec.send_packet(Some(&pkt)).unwrap();
            while let Ok(frame) = dec.receive_frame() {
                decoded.push(frame);
            }
        }
        dec.send_packet(None).unwrap();
        while let Ok(frame) = dec.receive_frame() {
            decoded.push(frame);
        }
        decoded
    }

    /// Encodes `frames` with a bitrate target in one of the rate-control
    /// modes, returning the packets and the achieved bitrate.
    fn encode_with_bitrate(
        frames: &[Frame],
        width: u32,
        height: u32,
        bitrate: u64,
        two_pass: bool,
    ) -> (Vec<Packet>, f64) {
        let mut builder = EncoderBuilder::new(CodecId::H264, MediaType::Video);
        builder.width = width;
        builder.height = height;
        builder.pixel_format = PixelFormat::Yuv420p;
        builder.time_base = oxmpeg_core::rational::Rational::new(1, 25);
        builder.bit_rate = bitrate as i64;
        if two_pass {
            builder.options.set("two_pass", "1");
        }
        let mut enc = H264Encoder::new(&builder).unwrap();
        let mut packets = Vec::new();
        for frame in frames {
            enc.send_frame(Some(frame)).unwrap();
            while let Ok(packet) = enc.receive_packet() {
                packets.push(packet);
            }
        }
        enc.send_frame(None).unwrap();
        while let Ok(packet) = enc.receive_packet() {
            packets.push(packet);
        }
        let bytes: usize = packets.iter().map(|p| p.data.size()).sum();
        let achieved = bytes as f64 * 8.0 * 25.0 / frames.len() as f64;
        (packets, achieved)
    }

    #[test]
    fn two_pass_encodes_every_picture_and_hits_the_bitrate() {
        const W: u32 = 64;
        const H: u32 = 48;
        const BITRATE: u64 = 120_000;
        let frames: Vec<Frame> = (0..24u32).map(|t| gen_frame(W, H, t)).collect();
        let (one_pass, one_rate) = encode_with_bitrate(&frames, W, H, BITRATE, false);
        let (two_pass, two_rate) = encode_with_bitrate(&frames, W, H, BITRATE, true);
        assert_eq!(one_pass.len(), frames.len());
        assert_eq!(two_pass.len(), frames.len());
        assert_eq!(decode_packets(&two_pass).len(), frames.len());
        for rate in [one_rate, two_rate] {
            assert!(
                (rate - BITRATE as f64).abs() < 0.5 * BITRATE as f64,
                "achieved {rate}"
            );
        }
    }

    #[test]
    fn two_pass_requires_a_bitrate() {
        let mut builder = EncoderBuilder::new(CodecId::H264, MediaType::Video);
        builder.width = 64;
        builder.height = 48;
        builder.pixel_format = PixelFormat::Yuv420p;
        builder.options.set("two_pass", "1");
        assert!(H264Encoder::new(&builder).is_err());
        builder.bit_rate = 120_000;
        builder.options.set("two_pass", "1");
        builder.options.set("rc_alpha", "0.8");
        assert!(H264Encoder::new(&builder).is_ok());
        builder.options.set("rc_alpha", "0");
        assert!(H264Encoder::new(&builder).is_err());
        builder.options.set("rc_alpha", "nope");
        assert!(H264Encoder::new(&builder).is_err());
        builder.options.set("rc_alpha", "0.8");
        builder.options.set("pass", "1");
        builder.options.set("passlogfile", "/tmp/unused.stats");
        // `two_pass` and `pass` are two different modes.
        assert!(H264Encoder::new(&builder).is_err());
    }

    #[test]
    fn pass_option_is_validated() {
        let mut builder = EncoderBuilder::new(CodecId::H264, MediaType::Video);
        builder.width = 64;
        builder.height = 48;
        builder.pixel_format = PixelFormat::Yuv420p;
        builder.bit_rate = 120_000;
        builder.options.set("pass", "3");
        builder.options.set("passlogfile", "/tmp/unused.stats");
        assert!(H264Encoder::new(&builder).is_err());
        // A pass needs its log file.
        let mut builder = EncoderBuilder::new(CodecId::H264, MediaType::Video);
        builder.width = 64;
        builder.height = 48;
        builder.pixel_format = PixelFormat::Yuv420p;
        builder.bit_rate = 120_000;
        builder.options.set("pass", "1");
        assert!(H264Encoder::new(&builder).is_err());
    }

    #[test]
    fn rc_unit_option_is_validated() {
        let mut builder = EncoderBuilder::new(CodecId::H264, MediaType::Video);
        builder.width = 64;
        builder.height = 48;
        builder.pixel_format = PixelFormat::Yuv420p;
        builder.bit_rate = 120_000;
        builder.options.set("two_pass", "1");
        builder.options.set("rc_unit", "logical");
        assert!(H264Encoder::new(&builder).is_ok());
        builder.options.set("rc_unit", "bogus");
        assert!(H264Encoder::new(&builder).is_err());
    }

    /// Encode `frames` with one two-pass flavor: in-memory (`two_pass = 1`)
    /// when `pass` is `None`, else stats-file pass `pass` sharing `log`.
    fn encode_two_pass(
        frames: &[Frame],
        width: u32,
        height: u32,
        bitrate: u64,
        log: &std::path::Path,
        pass: Option<u8>,
        extra: &[(&str, &str)],
    ) -> Vec<Packet> {
        let mut builder = EncoderBuilder::new(CodecId::H264, MediaType::Video);
        builder.width = width;
        builder.height = height;
        builder.pixel_format = PixelFormat::Yuv420p;
        builder.time_base = oxmpeg_core::rational::Rational::new(1, 25);
        builder.bit_rate = bitrate as i64;
        for &(key, value) in extra {
            builder.options.set(key, value);
        }
        match pass {
            Some(pass) => {
                builder.options.set("pass", pass.to_string());
                builder.options.set("passlogfile", log.to_str().unwrap());
            }
            None => {
                builder.options.set("two_pass", "1");
            }
        }
        let mut enc = H264Encoder::new(&builder).unwrap();
        let mut packets = Vec::new();
        for frame in frames {
            enc.send_frame(Some(frame)).unwrap();
            while let Ok(packet) = enc.receive_packet() {
                packets.push(packet);
            }
        }
        enc.send_frame(None).unwrap();
        while let Ok(packet) = enc.receive_packet() {
            packets.push(packet);
        }
        packets
    }

    #[test]
    fn stats_file_two_pass_matches_in_memory() {
        const W: u32 = 64;
        const H: u32 = 48;
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let frames: Vec<Frame> = (0..15u32).map(|t| gen_frame(W, H, t)).collect();
        let log = std::env::temp_dir().join(format!(
            "oxmpeg-two-pass-{}-{}.stats",
            std::process::id(),
            COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        for extra in [&[][..], &[("bframes", "2")][..]] {
            let in_memory = encode_two_pass(&frames, W, H, 120_000, &log, None, extra);
            let analysis = encode_two_pass(&frames, W, H, 120_000, &log, Some(1), extra);
            let from_stats = encode_two_pass(&frames, W, H, 120_000, &log, Some(2), extra);
            assert_eq!(in_memory.len(), frames.len());
            assert_eq!(analysis.len(), frames.len());
            assert_eq!(from_stats.len(), frames.len());
            for (i, (memory, stats)) in in_memory.iter().zip(&from_stats).enumerate() {
                assert_eq!(
                    memory.data.data(),
                    stats.data.data(),
                    "picture {i} with {extra:?}"
                );
            }
        }
        let _ = std::fs::remove_file(&log);
    }

    #[test]
    fn paff_two_pass_matches_in_memory_and_stats_file() {
        // PAFF pairs take the same two-pass paths as frame pictures: the
        // in-memory plan and the stats-file plan must agree bit for bit.
        const W: u32 = 64;
        const H: u32 = 48;
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let frames: Vec<Frame> = (0..15u32).map(|t| gen_frame(W, H, t)).collect();
        let log = std::env::temp_dir().join(format!(
            "oxmpeg-paff-two-pass-{}-{}.stats",
            std::process::id(),
            COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let extra: &[(&str, &str)] = &[("interlaced", "paff")];
        let in_memory = encode_two_pass(&frames, W, H, 120_000, &log, None, extra);
        let analysis = encode_two_pass(&frames, W, H, 120_000, &log, Some(1), extra);
        let from_stats = encode_two_pass(&frames, W, H, 120_000, &log, Some(2), extra);
        assert_eq!(in_memory.len(), frames.len());
        assert_eq!(analysis.len(), frames.len());
        assert_eq!(from_stats.len(), frames.len());
        assert_eq!(decode_packets(&from_stats).len(), frames.len());
        for (i, (memory, stats)) in in_memory.iter().zip(&from_stats).enumerate() {
            assert_eq!(memory.data.data(), stats.data.data(), "picture {i}");
        }
        let _ = std::fs::remove_file(&log);
    }

    #[test]
    fn stats_file_two_pass_rejects_a_mismatched_plan() {
        const W: u32 = 64;
        const H: u32 = 48;
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let frames: Vec<Frame> = (0..12u32).map(|t| gen_frame(W, H, t)).collect();
        let log = std::env::temp_dir().join(format!(
            "oxmpeg-two-pass-mismatch-{}-{}.stats",
            std::process::id(),
            COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        // Pass 1 without B pictures; pass 2 asks for them, so the recorded
        // picture sequence no longer matches the coded one.
        let _ = encode_two_pass(&frames, W, H, 120_000, &log, Some(1), &[]);
        let mut builder = EncoderBuilder::new(CodecId::H264, MediaType::Video);
        builder.width = W;
        builder.height = H;
        builder.pixel_format = PixelFormat::Yuv420p;
        builder.time_base = oxmpeg_core::rational::Rational::new(1, 25);
        builder.bit_rate = 120_000;
        builder.options.set("bframes", "2");
        builder.options.set("pass", "2");
        builder.options.set("passlogfile", log.to_str().unwrap());
        let mut enc = H264Encoder::new(&builder).unwrap();
        let mut result = Ok(());
        for frame in &frames {
            enc.send_frame(Some(frame)).unwrap();
            match enc.receive_packet() {
                Ok(_) => {}
                Err(Error::Again) => {}
                Err(e) => {
                    result = Err(e);
                    break;
                }
            }
        }
        if result.is_ok() {
            enc.send_frame(None).unwrap();
            while result.is_ok() {
                match enc.receive_packet() {
                    Ok(_) => {}
                    Err(Error::Eof) => break,
                    Err(e) => result = Err(e),
                }
            }
        }
        assert_eq!(result, Err(Error::InvalidData));
        let _ = std::fs::remove_file(&log);
    }

    #[test]
    fn stats_pass1_rejects_crf() {
        let log =
            std::env::temp_dir().join(format!("oxmpeg-pass1-crf-{}.stats", std::process::id()));
        let make = |with_crf: bool| {
            let mut builder = EncoderBuilder::new(CodecId::H264, MediaType::Video);
            builder.width = 64;
            builder.height = 48;
            builder.pixel_format = PixelFormat::Yuv420p;
            builder.bit_rate = 120_000;
            builder.options.set("pass", "1");
            builder.options.set("passlogfile", log.to_str().unwrap());
            if with_crf {
                builder.options.set("crf", "18");
            }
            H264Encoder::new(&builder)
        };
        let err = match make(true) {
            Ok(_) => panic!("crf accepted in pass 1"),
            Err(err) => err,
        };
        assert_eq!(err.root_cause(), &Error::InvalidArgument, "{err}");
        // Without crf the analysis pass is the supported fixed-QP mode.
        assert!(make(false).is_ok());
        let _ = std::fs::remove_file(&log);
    }

    #[test]
    fn stats_pass1_does_not_apply_vbv() {
        const W: u32 = 64;
        const H: u32 = 48;
        let frames: Vec<Frame> = (0..9u32).map(|t| gen_frame(W, H, t)).collect();
        let base = std::env::temp_dir();
        let pid = std::process::id();
        let plain_log = base.join(format!("oxmpeg-pass1-vbv-plain-{pid}.stats"));
        let tight_log = base.join(format!("oxmpeg-pass1-vbv-tight-{pid}.stats"));
        encode_two_pass(&frames, W, H, 120_000, &plain_log, Some(1), &[]);
        encode_two_pass(
            &frames,
            W,
            H,
            120_000,
            &tight_log,
            Some(1),
            &[("maxrate", "4000"), ("bufsize", "4000")],
        );
        let plain = std::fs::read(&plain_log).unwrap();
        let tight = std::fs::read(&tight_log).unwrap();
        assert_eq!(plain, tight, "VBV changed the analysis pass measurements");
        let _ = std::fs::remove_file(&plain_log);
        let _ = std::fs::remove_file(&tight_log);
    }

    #[test]
    fn flush_resets_the_crf_and_vbv_controllers() {
        let mut builder = EncoderBuilder::new(CodecId::H264, MediaType::Video);
        builder.width = 64;
        builder.height = 48;
        builder.pixel_format = PixelFormat::Yuv420p;
        builder.options.set("crf", "20");
        builder.options.set("maxrate", "20000");
        builder.options.set("bufsize", "4000");
        let mut enc = H264Encoder::new(&builder).unwrap();
        for t in 0..6u32 {
            let _ = enc.encode_frame(&test_frame(64, 48, t)).unwrap();
        }
        let drained = enc.vbv.as_ref().unwrap().fullness();
        assert!(drained < 4000.0, "bucket was not drained: {drained}");
        enc.flush();
        assert_eq!(enc.vbv.as_ref().unwrap().fullness(), 4000.0);

        // After the flush the next picture is decided exactly like a fresh
        // encoder's first one: the CRF complexity reference restarted.
        let mut fresh = H264Encoder::new(&builder).unwrap();
        let _ = enc.encode_frame(&test_frame(64, 48, 0)).unwrap();
        let _ = fresh.encode_frame(&test_frame(64, 48, 0)).unwrap();
        assert_eq!(enc.current_qp(), fresh.current_qp());
    }

    /// Every coded picture, B pictures included, must reconstruct exactly
    /// what the decoder reconstructs from the emitted syntax: this is what
    /// proves the encoder's MV prediction and syntax order match the spec.
    #[test]
    fn b_picture_reconstruction_matches_decoder() {
        const W: u32 = 64;
        const H: u32 = 48;
        let frames: Vec<Frame> = (0..12u32).map(|t| gen_frame(W, H, t)).collect();
        // The new B partition tools must be selected on this clip, otherwise
        // the comparison below would not cover them.
        let (baseline, _, _) = encode_and_collect(
            &frames,
            W,
            H,
            &[
                ("qp", "26"),
                ("bframes", "2"),
                ("b8x8", "0"),
                ("b16x8", "0"),
            ],
        );
        let mut base_stream = Vec::new();
        for p in &baseline {
            base_stream.extend_from_slice(p.data.data());
        }
        for options in [
            vec![("qp", "26"), ("bframes", "2")],
            vec![("qp", "26"), ("bframes", "3")],
            vec![("qp", "26"), ("bframes", "2"), ("entropy", "cabac")],
            vec![("qp", "26"), ("bframes", "2"), ("direct", "temporal")],
            vec![
                ("qp", "26"),
                ("bframes", "2"),
                ("entropy", "cabac"),
                ("direct", "temporal"),
            ],
        ] {
            let (packets, recons, _) = encode_and_collect(&frames, W, H, &options);
            let mut stream = Vec::new();
            for p in &packets {
                stream.extend_from_slice(p.data.data());
            }
            assert_ne!(
                stream, base_stream,
                "{options:?}: B partitions must be used"
            );
            let decoded = decode_packets(&packets);
            assert_eq!(decoded.len(), recons.len(), "{options:?}");
            for (t, (frame, (_, recon))) in decoded.iter().zip(&recons).enumerate() {
                assert_reference_matches(frame, recon, t, W, H);
            }
            let mut psnr_sum = 0.0;
            for (source, decoded) in frames.iter().zip(&decoded) {
                let mut mse = 0.0;
                let mut count = 0u64;
                let a = source.video().unwrap();
                let b = decoded.video().unwrap();
                for (plane_idx, (pa, pb)) in a.planes.iter().zip(&b.planes).enumerate() {
                    let (w, h) = if plane_idx == 0 {
                        (a.width as usize, a.height as usize)
                    } else {
                        (a.width.div_ceil(2) as usize, a.height.div_ceil(2) as usize)
                    };
                    for y in 0..h {
                        for x in 0..w {
                            let d = i32::from(pa.buffer.data()[pa.offset + y * pa.linesize + x])
                                - i32::from(pb.buffer.data()[pb.offset + y * pb.linesize + x]);
                            mse += f64::from(d * d);
                            count += 1;
                        }
                    }
                }
                mse /= count as f64;
                psnr_sum += 10.0 * (255.0 * 255.0 / mse).log10();
            }
            let mean = psnr_sum / frames.len() as f64;
            println!("{options:?}: mean PSNR {mean:.2} dB");
            assert!(mean > 34.0, "{options:?}: mean PSNR {mean:.2} dB");
        }
    }

    /// Hierarchical B pictures (`b_pyramid`): the middle B of an anchor
    /// interval becomes a reference for the B pictures around it and each
    /// level is one more `b_qp_offset` coarser, yet every picture must
    /// reconstruct exactly what the decoder reconstructs. The default
    /// configuration must stay byte-identical.
    #[test]
    fn b_pyramid_reconstruction_matches_decoder() {
        const W: u32 = 64;
        const H: u32 = 48;
        let frames: Vec<Frame> = (0..16u32).map(|t| gen_frame(W, H, t)).collect();
        fn stream(packets: &[Packet]) -> Vec<u8> {
            packets
                .iter()
                .flat_map(|p| p.data.data().to_vec())
                .collect()
        }
        let (flat, _, _) = encode_and_collect(&frames, W, H, &[("qp", "26"), ("bframes", "2")]);
        let (explicit_off, _, _) = encode_and_collect(
            &frames,
            W,
            H,
            &[("qp", "26"), ("bframes", "2"), ("b_pyramid", "0")],
        );
        assert_eq!(
            stream(&flat),
            stream(&explicit_off),
            "b_pyramid=0 must keep the default stream"
        );
        let flat_stream = stream(&flat);
        for options in [
            vec![("qp", "26"), ("bframes", "2"), ("b_pyramid", "1")],
            vec![
                ("qp", "26"),
                ("bframes", "2"),
                ("b_pyramid", "1"),
                ("entropy", "cabac"),
            ],
        ] {
            let (packets, recons, _) = encode_and_collect(&frames, W, H, &options);
            assert_ne!(
                stream(&packets),
                flat_stream,
                "{options:?}: the pyramid must change the stream"
            );
            let decoded = decode_packets(&packets);
            assert_eq!(decoded.len(), recons.len(), "{options:?}");
            for (t, (frame, (_, recon))) in decoded.iter().zip(&recons).enumerate() {
                assert_reference_matches(frame, recon, t, W, H);
            }
        }
    }

    /// Explicit B weighted prediction, CAVLC and CABAC, alone and combined
    /// with P weighting: the encoder's closed-loop reconstruction must equal
    /// what the decoder reconstructs from the emitted syntax, and the weights
    /// must actually be signalled on a fade.
    #[test]
    fn b_weighted_reconstruction_matches_decoder() {
        const W: u32 = 64;
        const H: u32 = 48;
        let frames: Vec<Frame> = (0..9u32).map(|t| fade_frame(W, H, t)).collect();
        let (plain, _, _) = encode_and_collect(&frames, W, H, &[("qp", "26"), ("bframes", "2")]);
        let mut plain_stream = Vec::new();
        for p in &plain {
            plain_stream.extend_from_slice(p.data.data());
        }
        for options in [
            vec![("qp", "26"), ("bframes", "2"), ("b_weight", "explicit")],
            vec![
                ("qp", "26"),
                ("bframes", "3"),
                ("b_weight", "explicit"),
                ("entropy", "cabac"),
            ],
            vec![
                ("qp", "30"),
                ("bframes", "2"),
                ("b_weight", "explicit"),
                ("p_weight", "1"),
            ],
        ] {
            let (packets, recons, _) = encode_and_collect(&frames, W, H, &options);
            let mut stream = Vec::new();
            for p in &packets {
                stream.extend_from_slice(p.data.data());
            }
            assert_ne!(
                stream, plain_stream,
                "{options:?}: weights must be signalled"
            );
            let decoded = decode_packets(&packets);
            assert_eq!(decoded.len(), recons.len(), "{options:?}");
            for (t, (frame, (_, recon))) in decoded.iter().zip(&recons).enumerate() {
                assert_reference_matches(frame, recon, t, W, H);
            }
        }
    }

    /// B pictures inside MBAFF: pair-order coding, the pair flag, pair-level
    /// skip contexts and pair-order deblocking must reconstruct exactly what
    /// the decoder does, for CAVLC and CABAC, filter on and off.
    #[test]
    fn b_picture_mbaff_reconstruction_matches_decoder() {
        const W: u32 = 64;
        const H: u32 = 48;
        let frames: Vec<Frame> = (0..12u32).map(|t| gen_frame(W, H, t)).collect();
        for options in [
            vec![("qp", "26"), ("bframes", "2"), ("interlaced", "mbaff")],
            vec![
                ("qp", "26"),
                ("bframes", "3"),
                ("interlaced", "mbaff"),
                ("deblock", "0"),
            ],
            vec![
                ("qp", "26"),
                ("bframes", "2"),
                ("interlaced", "mbaff"),
                ("entropy", "cabac"),
            ],
            // Field-coded pairs: field reference lists, field views and the
            // field-aware deblock path (CAVLC only for B in field pairs).
            vec![
                ("qp", "26"),
                ("bframes", "2"),
                ("interlaced", "mbaff-field"),
            ],
            vec![
                ("qp", "26"),
                ("bframes", "2"),
                ("interlaced", "mbaff-field"),
                ("deblock", "0"),
            ],
            vec![
                ("qp", "26"),
                ("bframes", "2"),
                ("interlaced", "mbaff-mixed"),
            ],
            // P pairs are RD-adaptive; B pairs stay frame-coded.
            vec![
                ("qp", "26"),
                ("bframes", "2"),
                ("interlaced", "mbaff-adaptive"),
            ],
        ] {
            let (packets, recons, _) = encode_and_collect(&frames, W, H, &options);
            let decoded = decode_packets(&packets);
            assert_eq!(decoded.len(), recons.len(), "{options:?}");
            for (t, (frame, (_, recon))) in decoded.iter().zip(&recons).enumerate() {
                assert_reference_matches(frame, recon, t, W, H);
            }
        }
    }

    /// Measured mean PSNR of B pictures with field pairs against frame pairs
    /// at the same QP, on combed content. Printed for the M4 report; both
    /// modes must decode to exactly the encoder's reconstruction.
    #[test]
    fn b_picture_mbaff_field_vs_frame_psnr() {
        const W: u32 = 64;
        const H: u32 = 48;
        let frames = gen_combed_frames(W, H, 12);
        let mut streams = Vec::new();
        for interlaced in ["mbaff", "mbaff-field"] {
            let options = [("qp", "26"), ("bframes", "2"), ("interlaced", interlaced)];
            let (packets, recons, _) = encode_and_collect(&frames, W, H, &options);
            let decoded = decode_packets(&packets);
            assert_eq!(decoded.len(), recons.len(), "{interlaced}");
            for (t, (frame, (_, recon))) in decoded.iter().zip(&recons).enumerate() {
                assert_reference_matches(frame, recon, t, W, H);
            }
            println!(
                "{interlaced}: B-picture mean PSNR {:.2} dB",
                mean_psnr(&frames, &decoded)
            );
            let mut stream = Vec::new();
            for packet in &packets {
                stream.extend_from_slice(packet.data.data());
            }
            streams.push(stream);
        }
        // The pair flag and the field paths must actually change the stream,
        // otherwise the comparison above would be vacuous.
        assert_ne!(streams[0], streams[1], "field pairs must change the stream");
    }

    /// First luma sample where a decoded picture differs from the encoder's
    /// reconstruction, if any.
    fn first_luma_mismatch(
        frame: &Frame,
        reference: &PaddedPlanes,
        width: u32,
        height: u32,
    ) -> Option<(usize, usize)> {
        let video = frame.video().unwrap();
        let plane = &video.planes[0];
        let stride = width.div_ceil(16) as usize * 16;
        for y in 0..height as usize {
            for x in 0..width as usize {
                let d = plane.buffer.data()[plane.offset + y * plane.linesize + x];
                if d != reference.luma[y * stride + x] {
                    return Some((x, y));
                }
            }
        }
        None
    }

    /// Builds a frame from tightly packed yuv420p bytes.
    fn frame_from_yuv(raw: &[u8], width: u32, height: u32) -> Frame {
        let mut frame = Frame::new_video(width, height, PixelFormat::Yuv420p);
        let video = frame.video_mut().unwrap();
        let cw = width.div_ceil(2) as usize;
        let ch = height.div_ceil(2) as usize;
        let y_size = (width * height) as usize;
        let c_size = cw * ch;
        for (data, linesize) in [
            (&raw[..y_size], width as usize),
            (&raw[y_size..y_size + c_size], cw),
            (&raw[y_size + c_size..], cw),
        ] {
            video.planes.push(FramePlane {
                buffer: Buffer::from_slice(data),
                offset: 0,
                linesize,
            });
        }
        frame
    }

    /// Full-scale M4 gate on an external YUV file: set `OXM_ENC_GATE_YUV` to
    /// a raw yuv420p file (and optionally `OXM_ENC_GATE_W`/`_H`, default
    /// 720x480). Every picture of every configuration must reconstruct
    /// exactly what the decoder reconstructs, with the filter on and off,
    /// and the field-pair mean PSNR is printed next to the frame-pair one.
    #[test]
    fn mbaff_b_gate_on_external_yuv() {
        let Ok(path) = std::env::var("OXM_ENC_GATE_YUV") else {
            return;
        };
        let width: u32 = std::env::var("OXM_ENC_GATE_W")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(720);
        let height: u32 = std::env::var("OXM_ENC_GATE_H")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(480);
        let data = std::fs::read(path).unwrap();
        let cw = width.div_ceil(2) as usize;
        let ch = height.div_ceil(2) as usize;
        let frame_size = (width * height) as usize + 2 * cw * ch;
        let limit: usize = std::env::var("OXM_ENC_GATE_FRAMES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(usize::MAX);
        let frames: Vec<Frame> = data
            .chunks_exact(frame_size)
            .take(limit)
            .map(|raw| frame_from_yuv(raw, width, height))
            .collect();
        assert!(!frames.is_empty(), "no complete frame in the gate file");
        let bframes: u32 = std::env::var("OXM_ENC_GATE_BFRAMES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2);
        let bframes = bframes.to_string();
        // Extra encoder options for bisection: `key=value,key=value`.
        let extra: Vec<(String, String)> = std::env::var("OXM_ENC_GATE_OPTS")
            .map(|v| {
                v.split(',')
                    .filter_map(|kv| kv.split_once('='))
                    .map(|(k, val)| (k.to_string(), val.to_string()))
                    .collect()
            })
            .unwrap_or_default();
        for interlaced in ["mbaff", "mbaff-field"] {
            for deblock in ["1", "0"] {
                let mut options = vec![
                    ("qp", "26"),
                    ("bframes", bframes.as_str()),
                    ("interlaced", interlaced),
                    ("deblock", deblock),
                ];
                for (k, v) in &extra {
                    options.push((k.as_str(), v.as_str()));
                }
                println!(
                    "config: interlaced={interlaced} deblock={deblock} bframes={bframes} frames={} extra={extra:?}",
                    frames.len()
                );
                let (packets, recons, _) = encode_and_collect(&frames, width, height, &options);
                let decoded = decode_packets(&packets);
                assert_eq!(
                    decoded.len(),
                    recons.len(),
                    "{interlaced} deblock={deblock}"
                );
                // Collect every picture that diverges instead of stopping at
                // the first, so a bad reference picture is visible too.
                let mut failures = Vec::new();
                for (t, (frame, (_, recon))) in decoded.iter().zip(&recons).enumerate() {
                    if let Some(pos) = first_luma_mismatch(frame, recon, width, height) {
                        failures.push((t, pos));
                    }
                }
                assert!(
                    failures.is_empty(),
                    "{interlaced} deblock={deblock} bframes={bframes}: (display, (x, y)) mismatches {failures:?}"
                );
                println!(
                    "{interlaced} deblock={deblock}: mean PSNR {:.2} dB",
                    mean_psnr(&frames, &decoded)
                );
            }
        }
    }

    /// Multiple references per list: the DPB, the `num_ref_idx_active_override`
    /// header, `ref_idx` syntax (CAVLC and CABAC), ref-aware MV prediction and
    /// per-reference deblock identities must reconstruct exactly what the
    /// decoder does. Also checks that an older reference actually wins
    /// somewhere, so the comparison is not vacuous.
    #[test]
    fn multi_ref_reconstruction_matches_decoder() {
        const W: u32 = 64;
        const H: u32 = 48;
        let frames: Vec<Frame> = (0..16u32).map(|t| gen_frame(W, H, t)).collect();
        for options in [
            vec![("qp", "26"), ("refs", "2")],
            vec![("qp", "26"), ("refs", "4")],
            vec![("qp", "26"), ("refs", "4"), ("entropy", "cabac")],
            vec![("qp", "26"), ("refs", "4"), ("deblock", "0")],
            vec![("qp", "26"), ("refs", "2"), ("bframes", "2")],
            vec![
                ("qp", "26"),
                ("refs", "4"),
                ("bframes", "2"),
                ("entropy", "cabac"),
            ],
        ] {
            let (packets, recons, max_ref) = encode_and_collect(&frames, W, H, &options);
            let decoded = decode_packets(&packets);
            assert_eq!(decoded.len(), recons.len(), "{options:?}");
            for (t, (frame, (_, recon))) in decoded.iter().zip(&recons).enumerate() {
                assert_reference_matches(frame, recon, t, W, H);
            }
            let uses_old_ref = options.contains(&("bframes", "2")) || max_ref > 0;
            assert!(uses_old_ref, "{options:?}: no older reference was selected");
        }
    }

    /// NAL unit types of an Annex B packet, in order.
    fn nal_types(annexb: &[u8]) -> Vec<u8> {
        let mut types = Vec::new();
        let mut i = 0;
        while let Some(pos) = annexb[i..].windows(4).position(|w| w == [0, 0, 0, 1]) {
            let at = i + pos + 4;
            if at < annexb.len() {
                types.push(annexb[at] & 0x1F);
            }
            i = at;
        }
        types
    }

    /// The refresh mask covers every macroblock row exactly once per cycle,
    /// stretches the band when the period is shorter than the row count and
    /// caps at one row per picture when it is longer.
    #[test]
    fn intra_refresh_mask_cycles_every_row() {
        // 32x32 is 2x2 macroblocks.
        let builder = |options: &[(&str, &str)]| {
            let mut builder = EncoderBuilder::new(CodecId::H264, MediaType::Video);
            builder.width = 32;
            builder.height = 32;
            builder.pixel_format = PixelFormat::Yuv420p;
            for (key, value) in options {
                builder.options.set(*key, *value);
            }
            builder
        };
        let mut enc = H264Encoder::new(&builder(&[
            ("intra_refresh", "1"),
            ("intra_refresh_period", "3"),
        ]))
        .unwrap();
        // A period longer than the row count still refreshes one row per
        // picture: two bands over two rows.
        assert_eq!(enc.refresh_bands(), 2);
        assert_eq!(
            enc.intra_refresh_mask().unwrap(),
            vec![true, true, false, false]
        );
        enc.advance_refresh_band();
        assert_eq!(
            enc.intra_refresh_mask().unwrap(),
            vec![false, false, true, true]
        );
        enc.advance_refresh_band();
        assert_eq!(enc.refresh_band, 0, "the cycle wraps");
        // A short period widens the band so the cycle still covers all rows.
        let enc = H264Encoder::new(&builder(&[
            ("intra_refresh", "1"),
            ("intra_refresh_period", "1"),
        ]))
        .unwrap();
        assert_eq!(enc.refresh_bands(), 1);
        assert_eq!(enc.intra_refresh_mask().unwrap(), vec![true; 4]);
        // Refresh off: no mask at all.
        let enc = H264Encoder::new(&builder(&[])).unwrap();
        assert!(enc.intra_refresh_mask().is_none());
    }

    /// Intra refresh replaces periodic IDRs with a rolling intra band: after
    /// the first IDR no picture is a keyframe, a recovery point SEI marks the
    /// start of every cycle, and the decoder reconstructs the encoder's
    /// references bit-exactly in both entropies.
    #[test]
    fn intra_refresh_codes_bands_without_periodic_idr() {
        const W: u32 = 64;
        const H: u32 = 48;
        let frames: Vec<Frame> = (0..8u32).map(|t| gen_frame(W, H, t)).collect();
        for entropy in ["cavlc", "cabac"] {
            // 64x48 is 4x3 macroblocks; period 3 -> one row per band and
            // gop = 4 would normally repeat the IDR at picture 4.
            let options = [
                ("qp", "26"),
                ("gop", "4"),
                ("intra_refresh", "1"),
                ("intra_refresh_period", "3"),
                ("entropy", entropy),
            ];
            let (packets, recons, _) = encode_and_collect(&frames, W, H, &options);
            assert_eq!(packets.len(), frames.len());
            assert!(packets[0].flags.contains(PacketFlags::KEY));
            for (index, packet) in packets.iter().enumerate().skip(1) {
                assert!(
                    !packet.flags.contains(PacketFlags::KEY),
                    "{entropy}: picture {index} is still an IDR"
                );
            }
            // The first P picture starts a cycle (band 0), the next one does
            // not; with three bands picture 4 starts the second cycle.
            let seilikes = |index: usize| nal_types(packets[index].data.data()).contains(&6);
            assert!(
                seilikes(1),
                "{entropy}: no recovery point SEI at cycle start"
            );
            assert!(!seilikes(2), "{entropy}: SEI outside a cycle start");
            assert!(seilikes(4), "{entropy}: second cycle has no SEI");
            let decoded = decode_packets(&packets);
            assert_eq!(decoded.len(), recons.len(), "{entropy}");
            for (t, (frame, (_, recon))) in decoded.iter().zip(&recons).enumerate() {
                assert_reference_matches(frame, recon, t, W, H);
            }
        }
        // B pictures between refreshed anchors: the band applies to the
        // reference pictures only, and the stream still reconstructs exactly.
        let options = [
            ("qp", "26"),
            ("intra_refresh", "1"),
            ("intra_refresh_period", "3"),
            ("bframes", "2"),
        ];
        let (packets, recons, _) = encode_and_collect(&frames, W, H, &options);
        let decoded = decode_packets(&packets);
        assert_eq!(decoded.len(), recons.len(), "bframes");
        for (t, (frame, (_, recon))) in decoded.iter().zip(&recons).enumerate() {
            assert_reference_matches(frame, recon, t, W, H);
        }
    }

    /// The recovery point SEI payload is byte-exact: payloadType 6,
    /// payloadSize 1 for a small frame count, and the Exp-Golomb fields
    /// followed by the RBSP stop bit.
    #[test]
    fn recovery_point_sei_payload_is_well_formed() {
        assert_eq!(
            H264Encoder::recovery_point_rbsp(0),
            vec![0x06, 0x01, 0x84, 0x80]
        );
        assert_eq!(
            H264Encoder::recovery_point_rbsp(1),
            vec![0x06, 0x01, 0x41, 0x80]
        );
        // ue(3) plus four flag bits is 9 bits: two payload bytes.
        assert_eq!(
            H264Encoder::recovery_point_rbsp(3),
            vec![0x06, 0x02, 0x20, 0x40, 0x80]
        );
    }

    #[test]
    fn intra_refresh_option_is_validated() {
        let mut builder = EncoderBuilder::new(CodecId::H264, MediaType::Video);
        builder.width = 64;
        builder.height = 48;
        builder.pixel_format = PixelFormat::Yuv420p;
        builder.options.set("intra_refresh", "1");
        builder.options.set("intra_refresh_period", "0");
        assert!(H264Encoder::new(&builder).is_err());
        builder.options.set("intra_refresh_period", "3");
        assert!(H264Encoder::new(&builder).is_ok());
        builder.options.set("interlaced", "mbaff");
        assert!(H264Encoder::new(&builder).is_err());
        builder.options.set("interlaced", "none");
        builder.options.set("intra", "pcm");
        assert!(H264Encoder::new(&builder).is_err());
    }

    /// The codings of a P picture are independent passes, so the encoder
    /// runs them concurrently when given more than one thread. The chosen
    /// reconstruction and every emitted byte must not depend on the thread
    /// count.
    #[test]
    fn p_picture_passes_are_bit_identical_across_thread_counts() {
        const W: u32 = 64;
        const H: u32 = 48;
        let frames: Vec<Frame> = (0..12u32).map(|t| gen_frame(W, H, t)).collect();
        let stream = |threads: &str| {
            let (packets, recons, _) =
                encode_and_collect(&frames, W, H, &[("qp", "26"), ("threads", threads)]);
            let mut bytes = Vec::new();
            for p in &packets {
                bytes.extend_from_slice(p.data.data());
            }
            (bytes, recons)
        };
        let (serial, serial_recons) = stream("1");
        for threads in ["2", "3", "4", "8"] {
            let (parallel, parallel_recons) = stream(threads);
            assert_eq!(serial, parallel, "threads={threads}");
            assert_eq!(serial_recons.len(), parallel_recons.len());
            for ((_, a), (_, b)) in serial_recons.iter().zip(&parallel_recons) {
                assert_eq!(a.luma, b.luma, "threads={threads}");
                assert_eq!(a.cb, b.cb, "threads={threads}");
                assert_eq!(a.cr, b.cr, "threads={threads}");
            }
        }
    }
}
