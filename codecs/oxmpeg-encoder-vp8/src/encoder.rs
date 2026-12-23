//! The `Encoder` implementation and its registry factory.
//!
//! Keyframes are intra 16x16 with DC prediction for luma and chroma.
//! Interframes (P-frames) predict each macroblock from LAST, GOLDEN or ALTREF
//! with a 16x16 MV partition, signalled through the reference tree as
//! ZEROMV, NEARMV or NEWMV, where the MV comes from a full-pel + half-pel SAD
//! search on every distinct reference. GOLDEN and ALTREF are refreshed
//! periodically and on scene changes, mirroring the decoder's slot
//! bookkeeping. Residuals are coded with the default token probabilities, then
//! the in-loop deblocking filter runs over the reconstruction (its level
//! chosen per frame by an SSE search). The macroblock loop mirrors the
//! decoder's `decode_frame` and reconstructs in a closed loop with the
//! decoder's own prediction and IDCT functions, so the encoder's reference is
//! exactly what a decoder builds.

use std::collections::VecDeque;

use oxmpeg_codec::descriptor::{CodecCapabilities, CodecProperties};
use oxmpeg_codec::encoder::{Encoder, EncoderBuilder, EncoderDescriptor};
use oxmpeg_codec::registry::EncoderFactory;
use oxmpeg_codec_vp8::coeff::MbState;
use oxmpeg_codec_vp8::data::{
    MODE_CONTEXTS, PRED8X8C_PROB_INTRA, PRED8X8C_TREE, PRED16X16_PROB_INTRA, PRED16X16_TREE_INTRA,
    ZIGZAG_SCAN,
};
use oxmpeg_codec_vp8::header::initial_probabilities;
use oxmpeg_codec_vp8::idct;
use oxmpeg_codec_vp8::intra_pred::{check_intra_pred8x8, pred_block};
use oxmpeg_codec_vp8::loopfilter::{self, MacroblockState};
use oxmpeg_codec_vp8::mb::{clamp_mv, mv_bounds, mv_predictors};
use oxmpeg_codec_vp8::mc::mc_part;
use oxmpeg_codec_vp8::recon::FrameBuffer;
use oxmpeg_codec_vp8::types::{
    DC_PRED8x8, FrameType, MVMODE_SPLIT, Mv, MvBounds, Probabilities, QMat, SPLITMVMODE_NONE,
};
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame, FramePlane};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::{Packet, PacketFlags};
use oxmpeg_core::pixel_format::PixelFormat;

use crate::bool_encoder::BoolEncoder;
use crate::header::{
    GOLDEN_PROB, INTRA_PROB, LAST_PROB, SKIP_PROB, assemble_frame, assemble_inter_frame,
    dimensions_supported, write_header, write_inter_header,
};
use crate::me;
use crate::quant::{dequantize, qmat_for, quantize};
use crate::tokens::write_block;
use crate::transform::{fdct4x4, fwht4x4};

/// Default quantiser index when the `qp` option is absent.
const DEFAULT_QP: u8 = 32;

/// Refresh GOLDEN every this many P-frames (also refreshed on a scene change).
const GOLDEN_PERIOD: u64 = 8;
/// Refresh ALTREF every this many P-frames, offset from GOLDEN so the two
/// slots never hold the same frame.
const ALTREF_PERIOD: u64 = 8;
/// Phase of the ALTREF refresh inside `ALTREF_PERIOD`.
const ALTREF_OFFSET: u64 = 4;

/// Mean absolute luma difference (source vs LAST) that counts as a scene
/// change and refreshes GOLDEN.
const SCENE_CHANGE_MAD: f64 = 18.0;

/// Largest magnitude of one MV delta component the MV tree can express:
/// the coded bits give a value up to 1023, plus the implicit +8.
const MAX_MV_DELTA: i32 = 1023;

/// One reference slot: a reconstructed frame plus a generation id, so slots
/// that still hold the same frame are searched once.
#[derive(Clone)]
struct RefFrame {
    id: u64,
    buf: FrameBuffer,
}

/// The decoder's reference slots (`Current` is unused by the encoder).
#[derive(Default)]
struct RefSlots {
    slots: [Option<RefFrame>; 4],
}

impl RefSlots {
    fn get(&self, frame_type: FrameType) -> Option<&RefFrame> {
        self.slots[frame_type.index()].as_ref()
    }

    fn set(&mut self, frame_type: FrameType, frame: &FrameBuffer, id: u64) {
        self.slots[frame_type.index()] = Some(RefFrame {
            id,
            buf: frame.clone(),
        });
    }

    fn clear(&mut self) {
        self.slots = Default::default();
    }
}

/// Whether one MV delta component is representable by the MV tree.
fn mv_delta_representable(v: i32) -> bool {
    v.unsigned_abs() <= MAX_MV_DELTA as u32
}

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

/// Quantised residual of one macroblock, ready for token coding.
struct MbResidual {
    skip: bool,
    y2q: [i32; 16],
    acq: [[[i32; 16]; 4]; 4],
    chroma_q: [[[[i32; 16]; 2]; 2]; 2],
}

/// Non-zero counts produced while writing the token stream; they drive the
/// reconstruction exactly like the decoder's `non_zero_count_cache`.
struct CodedCoeffs {
    luma_nz: [[usize; 4]; 4],
    chroma_nz: [[[usize; 2]; 2]; 2],
    block_dc: bool,
    y2_nnz: usize,
}

/// How the chosen MV is signalled in the macroblock header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MvCoding {
    /// No MV bits: the MV is predicted as zero.
    Zero,
    /// The first near-MV predictor.
    Near1,
    /// The second near-MV predictor (after the decoder's swap).
    Near2,
    /// A new MV, coded as `delta` from `near_mv[pick]`.
    New { pick: usize, delta: Mv },
}

impl MvCoding {
    /// The decoder's `mb.mode` for this coding.
    fn mode(self) -> u8 {
        match self {
            Self::Zero => oxmpeg_codec_vp8::types::MVMODE_ZERO,
            _ => oxmpeg_codec_vp8::types::MVMODE_MV,
        }
    }

    /// The MV the decoder will reconstruct.
    fn mv(self, near_mv: &[Mv; 4], bounds: &MvBounds) -> Mv {
        match self {
            Self::Zero => Mv::new(0, 0),
            Self::Near1 => clamp_mv(bounds, near_mv[1]),
            Self::Near2 => clamp_mv(bounds, near_mv[2]),
            Self::New { pick, delta } => {
                let base = clamp_mv(bounds, near_mv[pick]);
                // Same narrowing as the decoder's `mb.mv.x + dx` clamp.
                Mv::new(
                    (base.x as i32 + delta.x as i32).clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                    (base.y as i32 + delta.y as i32).clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                )
            }
        }
    }
}

/// Loop filter selection, from the `loop_filter` option.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LoopFilter {
    /// Search the level that minimises reconstruction SSE on every frame.
    Auto,
    /// Never filter.
    Off,
    /// Fixed filter level, 1..=63.
    Level(u8),
}

impl LoopFilter {
    /// Parse `loop_filter`: `auto` (default), `off`, or a level 0..=63.
    fn parse(value: Option<&str>) -> Result<Self> {
        match value {
            None | Some("auto") => Ok(Self::Auto),
            Some("off") => Ok(Self::Off),
            Some(v) => {
                let level: u8 = v.parse().map_err(|_| Error::InvalidArgument)?;
                match level {
                    0 => Ok(Self::Off),
                    1..=63 => Ok(Self::Level(level)),
                    _ => Err(Error::InvalidArgument),
                }
            }
        }
    }
}

/// Native VP8 encoder.
///
/// The first frame (and any frame whose size changes) is a keyframe: intra
/// 16x16 DC prediction. Later frames are interferrames predicted from LAST,
/// GOLDEN or ALTREF per macroblock (a 16x16 MV partition, signalled through
/// the reference and MV-mode trees), with a full-pel + half-pel SAD search on
/// every distinct reference. GOLDEN and ALTREF are refreshed periodically and
/// on scene changes. Residuals use the default token probabilities and a
/// quantised 4x4 DCT + luma WHT transform, followed by the in-loop deblocking
/// filter (level chosen per frame by an SSE search unless the `loop_filter`
/// option pins it). Input is YUV 4:2:0.
pub struct Vp8Encoder {
    /// Frame width from the builder; 0 means "take it from the input frame".
    width: u32,
    /// Frame height from the builder; 0 means "take it from the input frame".
    height: u32,
    /// Base quantiser index (`yac_qi`), 0..=127.
    qp: u8,
    /// How the per-frame loop filter level is chosen.
    loop_filter: LoopFilter,
    pending: VecDeque<Frame>,
    draining: bool,
    /// Reference slots, mirroring the decoder's bookkeeping.
    refs: RefSlots,
    /// Generation id for the next reference frame.
    next_ref_id: u64,
    /// P-frames since the last keyframe (drives the refresh cadence).
    inter_index: u64,
    /// Whether GOLDEN/ALTREF search and refresh is enabled (`multi_ref` option).
    multi_ref: bool,
    /// Macroblock count per reference type, for tests and tuning.
    ref_use: [u64; 4],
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
        let multi_ref = builder.options.get_i64("multi_ref").is_none_or(|v| v != 0);
        let loop_filter = LoopFilter::parse(builder.options.get("loop_filter"))?;
        Ok(Self {
            width: builder.width,
            height: builder.height,
            qp,
            loop_filter,
            pending: VecDeque::new(),
            draining: false,
            refs: RefSlots::default(),
            next_ref_id: 0,
            inter_index: 0,
            multi_ref,
            ref_use: [0; 4],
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

    /// Encode one frame, returning the frame bytes and the closed-loop
    /// reconstruction. The first frame after creation (or after a size
    /// change) is a keyframe, every later one a P-frame.
    fn encode_frame(&mut self, frame: &Frame) -> Result<(Vec<u8>, FrameBuffer)> {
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

        let inter = self
            .refs
            .get(FrameType::Previous)
            .is_some_and(|r| r.buf.width == w && r.buf.height == h);
        let (refresh_golden, refresh_altref) = if inter {
            self.plan_refresh(&src_y)
        } else {
            (false, false)
        };

        // First pass without filtering: its reconstruction and macroblock
        // state drive the filter-level decision.
        let (data, recon, states) = self.encode_pass(&src_y, &src_u, &src_v, inter, 0);
        let level = match self.loop_filter {
            LoopFilter::Off => 0,
            LoopFilter::Level(level) => level,
            LoopFilter::Auto => choose_filter_level(&recon, &states, &src_y, w, h),
        };
        let (data, recon) = if level == 0 {
            (data, recon)
        } else {
            // The level lives in the header, so the frame is coded again with
            // it. Macroblock decisions are deterministic and unchanged.
            let (data, mut recon, _) = self.encode_pass(&src_y, &src_u, &src_v, inter, level);
            apply_loop_filter(&mut recon, &states, level);
            (data, recon)
        };

        // Reference bookkeeping, mirroring `vp78_decode_frame`, applied once
        // to the final reconstruction. LAST always becomes this frame;
        // GOLDEN/ALTREF only when refreshed; a keyframe refreshes every slot.
        let id = self.next_ref_id;
        self.next_ref_id += 1;
        if inter {
            for mb in &states {
                self.ref_use[mb.ref_frame.index()] += 1;
            }
            self.refs.set(FrameType::Previous, &recon, id);
            if refresh_golden {
                self.refs.set(FrameType::Golden, &recon, id);
            }
            if refresh_altref {
                self.refs.set(FrameType::AltRef, &recon, id);
            }
            self.inter_index += 1;
        } else {
            // A keyframe refreshes every reference (the header sets
            // update_golden/update_altref to Current), exactly like the
            // decoder's bookkeeping.
            for frame_type in [FrameType::Previous, FrameType::Golden, FrameType::AltRef] {
                self.refs.set(frame_type, &recon, id);
            }
            self.inter_index = 0;
        }

        Ok((data, recon))
    }

    /// Code one complete frame at `filter_level`, returning the bitstream,
    /// the unfiltered reconstruction and the per-MB loop filter state.
    fn encode_pass(
        &self,
        src_y: &PlaneView<'_>,
        src_u: &PlaneView<'_>,
        src_v: &PlaneView<'_>,
        inter: bool,
        filter_level: u8,
    ) -> (Vec<u8>, FrameBuffer, Vec<MacroblockState>) {
        let (w, h) = (src_y.width, src_y.height);
        let qmat = qmat_for(self.qp);
        let mut probs = initial_probabilities();
        probs.intra = INTRA_PROB;
        probs.last = LAST_PROB;
        probs.golden = GOLDEN_PROB;
        probs.mbskip = SKIP_PROB;

        let mut header = BoolEncoder::new();
        let mut coeff = BoolEncoder::new();
        let mut recon = FrameBuffer::new(w, h);
        let mb_w = w.div_ceil(16);
        let mb_h = h.div_ceil(16);
        let mut top_nnz = vec![[0u8; 9]; mb_w];
        let mut states = Vec::with_capacity(mb_w * mb_h);

        let data = if inter {
            recon.is_keyframe = false;
            let (refresh_golden, refresh_altref) = self.plan_refresh(src_y);
            // All references are past frames, so no MV sign flips are needed.
            let sign_bias = [0i8; 4];
            write_inter_header(
                &mut header,
                self.qp,
                filter_level,
                refresh_golden,
                refresh_altref,
                sign_bias,
            );
            let mut mb_grid = vec![MbState::default(); mb_w * mb_h];
            for mb_y in 0..mb_h {
                let mut left_nnz = [0u8; 9];
                for mb_x in 0..mb_w {
                    self.encode_inter_mb(
                        mb_x,
                        mb_y,
                        mb_w,
                        mb_h,
                        src_y,
                        src_u,
                        src_v,
                        &qmat,
                        &probs,
                        &self.refs,
                        &sign_bias,
                        &mut header,
                        &mut coeff,
                        &mut recon,
                        &mut top_nnz,
                        &mut left_nnz,
                        &mut mb_grid,
                    );
                }
            }
            states.extend(mb_grid.iter().map(|mb| MacroblockState {
                skip: mb.skip,
                mode: mb.mode,
                ref_frame: mb.ref_frame,
                segment: mb.segment,
            }));
            assemble_inter_frame(&header.finish(), &coeff.finish())
        } else {
            recon.is_keyframe = true;
            write_header(&mut header, self.qp, filter_level);
            for mb_y in 0..mb_h {
                let mut left_nnz = [0u8; 9];
                for mb_x in 0..mb_w {
                    let skip = self.encode_mb(
                        mb_x,
                        mb_y,
                        src_y,
                        src_u,
                        src_v,
                        &qmat,
                        &probs.token,
                        &mut header,
                        &mut coeff,
                        &mut recon,
                        &mut top_nnz,
                        &mut left_nnz,
                    );
                    states.push(MacroblockState {
                        skip,
                        mode: DC_PRED8x8,
                        ref_frame: FrameType::Current,
                        segment: 0,
                    });
                }
            }
            assemble_frame(w as u32, h as u32, &header.finish(), &coeff.finish())
        };
        (data, recon, states)
    }

    /// Choose which reference slots this P-frame refreshes. GOLDEN and ALTREF
    /// are refreshed on a fixed cadence with different phases, so at any time
    /// the encoder holds references of different ages; GOLDEN is also
    /// refreshed on a scene change. Nothing is refreshed when the `multi_ref`
    /// option is off.
    fn plan_refresh(&self, src_y: &PlaneView<'_>) -> (bool, bool) {
        if !self.multi_ref {
            return (false, false);
        }
        let scene_change = self
            .refs
            .get(FrameType::Previous)
            .is_some_and(|r| luma_mad(src_y, &r.buf) > SCENE_CHANGE_MAD);
        let golden = scene_change || self.inter_index % GOLDEN_PERIOD == GOLDEN_PERIOD - 1;
        let altref =
            !golden && (self.inter_index + ALTREF_OFFSET) % ALTREF_PERIOD == ALTREF_PERIOD - 1;
        (golden, altref)
    }

    /// Code one keyframe macroblock: predict intra 16x16 DC, transform,
    /// quantise, tokenise and reconstruct in place. Mirrors the decoder's
    /// per-MB path. Returns whether the macroblock was coded as a skip.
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
    ) -> bool {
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

        let residual = self.transform_mb(mb_x, mb_y, src_y, src_u, src_v, qmat, recon);

        // --- Header bits: skip flag, luma DC mode, chroma DC mode.
        header.put(residual.skip, SKIP_PROB);
        write_tree(header, &PRED16X16_TREE_INTRA, &PRED16X16_PROB_INTRA, 0);
        write_tree(header, &PRED8X8C_TREE, &PRED8X8C_PROB_INTRA, 0);

        if !residual.skip {
            let coded = self.write_coeffs(&residual, token_probs, coeff, top_nnz, left_nnz, mb_x);
            self.reconstruct_mb(&residual, &coded, qmat, recon, mb_x, mb_y);
        } else {
            reset_skip_nnz(left_nnz, top_nnz, mb_x);
        }
        residual.skip
    }

    /// Code one inter macroblock: pick a reference and an MV, predict with a
    /// 16x16 partition, signal reference and mode, then code the residual like
    /// a keyframe.
    #[allow(clippy::too_many_arguments)]
    fn encode_inter_mb(
        &self,
        mb_x: usize,
        mb_y: usize,
        mb_w: usize,
        mb_h: usize,
        src_y: &PlaneView<'_>,
        src_u: &PlaneView<'_>,
        src_v: &PlaneView<'_>,
        qmat: &QMat,
        probs: &Probabilities,
        refs: &RefSlots,
        sign_bias: &[i8; 4],
        header: &mut BoolEncoder,
        coeff: &mut BoolEncoder,
        recon: &mut FrameBuffer,
        top_nnz: &mut [[u8; 9]],
        left_nnz: &mut [u8; 9],
        mb_grid: &mut [MbState],
    ) {
        let mb_xy = mb_y * mb_w + mb_x;
        let dummy = MbState::default();
        let left = if mb_x > 0 {
            mb_grid[mb_xy - 1].clone()
        } else {
            dummy.clone()
        };
        let top = if mb_y > 0 {
            mb_grid[mb_xy - mb_w].clone()
        } else {
            dummy.clone()
        };
        let topleft = if mb_x > 0 && mb_y > 0 {
            mb_grid[mb_xy - mb_w - 1].clone()
        } else {
            dummy
        };

        // --- MV predictors, exactly as `vp8_decode_mvs` derives them. The
        // search seeds use LAST; the chosen reference's predictors are
        // recomputed below because they depend on the sign bias.
        let (search_near, _) = mv_predictors(sign_bias, FrameType::Previous, &left, &top, &topleft);
        let bounds = mv_bounds(mb_w, mb_h, mb_x, mb_y);

        // --- Reference selection and motion search: every distinct available
        // reference is searched on the luma block, LAST first so ties keep the
        // cheap mode.
        let mut source = [0u8; 256];
        for y in 0..16 {
            for x in 0..16 {
                source[y * 16 + x] = src_y.get(mb_x * 16 + x, mb_y * 16 + y);
            }
        }
        let zero = Mv::new(0, 0);
        let near1 = clamp_mv(&bounds, search_near[1]);
        let near2 = clamp_mv(&bounds, search_near[2]);
        // GOLDEN/ALTREF cost one more mode bit than LAST; require that much
        // SAD improvement before paying it.
        let ref_penalty = (qmat.luma_qmul[1] as u32) / 2;
        let mut seen = [u64::MAX; 3];
        let mut seen_n = 0usize;
        let mut best: Option<(FrameType, Mv, u32)> = None;
        let candidates: &[FrameType] = if self.multi_ref {
            &[FrameType::Previous, FrameType::Golden, FrameType::AltRef]
        } else {
            &[FrameType::Previous]
        };
        for &frame_type in candidates {
            let Some(slot) = refs.get(frame_type) else {
                continue;
            };
            if slot.buf.width != recon.width || slot.buf.height != recon.height {
                continue;
            }
            if seen[..seen_n].contains(&slot.id) {
                continue;
            }
            seen[seen_n] = slot.id;
            seen_n += 1;
            let (mv, sad) = me::search(&source, &slot.buf, mb_x, mb_y, &[zero, near1, near2]);
            let cost = sad
                + if frame_type == FrameType::Previous {
                    0
                } else {
                    ref_penalty
                };
            if best.is_none_or(|(_, _, best_cost)| cost < best_cost) {
                best = Some((frame_type, mv, cost));
            }
        }
        let (ref_frame, best_mv, _) = best.unwrap_or((FrameType::Previous, zero, 0));
        let reference = &refs
            .get(ref_frame)
            .expect("selected reference is present")
            .buf;
        let (near_mv, cnt) = mv_predictors(sign_bias, ref_frame, &left, &top, &topleft);
        let coding = choose_mv_coding(best_mv, &near_mv, &cnt, &bounds);
        let mv = coding.mv(&near_mv, &bounds);

        // --- Inter prediction into `recon` (mirrors `predict_inter`'s
        // 16x16 partition, including chroma).
        let x_off = mb_x << 4;
        let y_off = mb_y << 4;
        let y_stride = recon.stride_y;
        let uv_stride = recon.stride_uv;
        let by = recon.base_y();
        let buv = recon.base_uv();
        let pw = (reference.width + 15) & !15;
        let ph = (reference.height + 15) & !15;
        mc_part(
            &mut recon.y[by..],
            &mut recon.u[buv..],
            &mut recon.v[buv..],
            y_stride,
            uv_stride,
            &reference.y[reference.base_y()..],
            &reference.u[reference.base_uv()..],
            &reference.v[reference.base_uv()..],
            reference.stride_y,
            reference.stride_uv,
            pw,
            ph,
            x_off,
            y_off,
            0,
            0,
            16,
            16,
            mv,
            true,
            // The encoder only emits profile 0.
            0,
        );

        let residual = self.transform_mb(mb_x, mb_y, src_y, src_u, src_v, qmat, recon);

        // --- Header bits: skip flag, inter MB, reference tree, MV mode.
        header.put(residual.skip, probs.mbskip);
        header.put(true, probs.intra);
        match ref_frame {
            FrameType::Previous => header.put(false, probs.last),
            FrameType::Golden => {
                header.put(true, probs.last);
                header.put(false, probs.golden);
            }
            FrameType::AltRef => {
                header.put(true, probs.last);
                header.put(true, probs.golden);
            }
            FrameType::Current => unreachable!("inter MB must use an inter reference"),
        }
        write_mv_mode(
            header,
            probs,
            coding,
            &cnt,
            left.mode,
            top.mode,
            topleft.mode,
        );

        if !residual.skip {
            let coded = self.write_coeffs(&residual, &probs.token, coeff, top_nnz, left_nnz, mb_x);
            self.reconstruct_mb(&residual, &coded, qmat, recon, mb_x, mb_y);
        } else {
            reset_skip_nnz(left_nnz, top_nnz, mb_x);
        }

        let mut bmv = [Mv::new(0, 0); 16];
        bmv[0] = mv;
        mb_grid[mb_xy] = MbState {
            skip: residual.skip,
            mode: coding.mode(),
            ref_frame,
            partitioning: SPLITMVMODE_NONE,
            mv,
            bmv,
            ..MbState::default()
        };
    }

    /// Transform and quantise the residual between `src` and the prediction
    /// already written into `recon`.
    // Mirrors the decoder's per-MB argument list.
    #[allow(clippy::too_many_arguments)]
    fn transform_mb(
        &self,
        mb_x: usize,
        mb_y: usize,
        src_y: &PlaneView<'_>,
        src_u: &PlaneView<'_>,
        src_v: &PlaneView<'_>,
        qmat: &QMat,
        recon: &FrameBuffer,
    ) -> MbResidual {
        let y_stride = recon.stride_y;
        let uv_stride = recon.stride_uv;
        let y_base = recon.base_y() + mb_y * 16 * y_stride + mb_x * 16;
        let uv_base = recon.base_uv() + mb_y * 8 * uv_stride + mb_x * 8;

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
                            let plane = if ch == 0 { &recon.u } else { &recon.v };
                            let p = plane[uv_base + (by * 4 + yy) * uv_stride + bx * 4 + xx];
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
        MbResidual {
            skip,
            y2q,
            acq,
            chroma_q,
        }
    }

    /// Write the coefficient tokens for one macroblock, returning the
    /// non-zero counts the reconstruction needs.
    #[allow(clippy::too_many_arguments)]
    fn write_coeffs(
        &self,
        residual: &MbResidual,
        token_probs: &[[[[u8; 11]; 3]; 16]; 4],
        coeff: &mut BoolEncoder,
        top_nnz: &mut [[u8; 9]],
        left_nnz: &mut [u8; 9],
        mb_x: usize,
    ) -> CodedCoeffs {
        let mut coded = CodedCoeffs {
            luma_nz: [[0usize; 4]; 4],
            chroma_nz: [[[0usize; 2]; 2]; 2],
            block_dc: false,
            y2_nnz: 0,
        };

        // --- Y2 tokens.
        let ctx = top_nnz[mb_x][8] as usize + left_nnz[8] as usize;
        coded.y2_nnz = write_block(coeff, &token_probs[1], &residual.y2q, 0, ctx);
        coded.block_dc = coded.y2_nnz != 0;
        top_nnz[mb_x][8] = u8::from(coded.block_dc);
        left_nnz[8] = u8::from(coded.block_dc);

        // --- Luma AC tokens.
        for by in 0..4 {
            for bx in 0..4 {
                let ctx = left_nnz[by] as usize + top_nnz[mb_x][bx] as usize;
                let nnz = write_block(coeff, &token_probs[0], &residual.acq[by][bx], 1, ctx);
                coded.luma_nz[by][bx] = nnz + usize::from(coded.block_dc);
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
                    let nnz = write_block(
                        coeff,
                        &token_probs[2],
                        &residual.chroma_q[ch][by][bx],
                        0,
                        ctx,
                    );
                    coded.chroma_nz[ch][by][bx] = nnz;
                    top_nnz[mb_x][ti] = u8::from(nnz != 0);
                    left_nnz[li] = u8::from(nnz != 0);
                }
            }
        }
        coded
    }

    /// Add the coded residual back into the prediction, in the decoder's
    /// order (`idct_mb` after the Y2 WHT).
    fn reconstruct_mb(
        &self,
        residual: &MbResidual,
        coded: &CodedCoeffs,
        qmat: &QMat,
        recon: &mut FrameBuffer,
        mb_x: usize,
        mb_y: usize,
    ) {
        let y_stride = recon.stride_y;
        let uv_stride = recon.stride_uv;
        let y_base = recon.base_y() + mb_y * 16 * y_stride + mb_x * 16;
        let uv_base = recon.base_uv() + mb_y * 8 * uv_stride + mb_x * 8;

        if coded.block_dc {
            let mut dc_block = [0i16; 16];
            for i in 0..16 {
                let q = qmat.luma_dc_qmul[usize::from(i != 0)];
                dc_block[ZIGZAG_SCAN[i] as usize] = dequantize(residual.y2q[i], q);
            }
            let mut blocks = [[[0i16; 16]; 4]; 4];
            if coded.y2_nnz == 1 {
                idct::luma_dc_wht_dc(&mut blocks, &mut dc_block);
            } else {
                idct::luma_dc_wht(&mut blocks, &mut dc_block);
            }
            for by in 0..4 {
                for bx in 0..4 {
                    let mut block = [0i16; 16];
                    block[0] = blocks[by][bx][0];
                    for i in 1..16 {
                        let nat = ZIGZAG_SCAN[i] as usize;
                        block[nat] = dequantize(residual.acq[by][bx][i], qmat.luma_qmul[1]);
                    }
                    let base = y_base + by * 4 * y_stride + bx * 4;
                    let nz = coded.luma_nz[by][bx];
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
        } else {
            for by in 0..4 {
                for bx in 0..4 {
                    let mut block = [0i16; 16];
                    for i in 1..16 {
                        let nat = ZIGZAG_SCAN[i] as usize;
                        block[nat] = dequantize(residual.acq[by][bx][i], qmat.luma_qmul[1]);
                    }
                    let base = y_base + by * 4 * y_stride + bx * 4;
                    let nz = coded.luma_nz[by][bx];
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
        }
        for ch in 0..2 {
            for by in 0..2 {
                for bx in 0..2 {
                    let mut block = [0i16; 16];
                    for i in 0..16 {
                        block[ZIGZAG_SCAN[i] as usize] = dequantize(
                            residual.chroma_q[ch][by][bx][i],
                            qmat.chroma_qmul[usize::from(i != 0)],
                        );
                    }
                    let nz = coded.chroma_nz[ch][by][bx];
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

/// Mean absolute luma difference between the source and a reference frame,
/// sampled every other pixel. Used only for scene-change detection.
fn luma_mad(src: &PlaneView<'_>, reference: &FrameBuffer) -> f64 {
    let (w, h) = (reference.width, reference.height);
    let base = reference.base_y();
    let mut sum = 0u64;
    let mut count = 0u64;
    for y in (0..h).step_by(2) {
        for x in (0..w).step_by(2) {
            let a = i32::from(src.get(x, y));
            let b = i32::from(reference.y[base + y * reference.stride_y + x]);
            sum += (a - b).unsigned_abs() as u64;
            count += 1;
        }
    }
    sum as f64 / count.max(1) as f64
}

/// Run the decoder's loop filter over a reconstruction, macroblock by
/// macroblock in raster order, exactly as `Vp8Decoder` does after decoding a
/// frame. Sharpness is fixed at 0 and there are no per-MB deltas.
fn apply_loop_filter(recon: &mut FrameBuffer, states: &[MacroblockState], level: u8) {
    if level == 0 {
        return;
    }
    let mb_w = recon.width.div_ceil(16);
    let mb_h = recon.height.div_ceil(16);
    let keyframe = recon.is_keyframe;
    let (stride_y, stride_uv) = (recon.stride_y, recon.stride_uv);
    let (base_y, base_uv) = (recon.base_y(), recon.base_uv());
    let (y, u, v) = (&mut recon.y, &mut recon.u, &mut recon.v);
    for mb_y in 0..mb_h {
        for mb_x in 0..mb_w {
            let f = loopfilter::frame_filter_strength(level, 0, &states[mb_y * mb_w + mb_x]);
            loopfilter::filter_mb(
                y, u, v, stride_y, stride_uv, base_y, base_uv, mb_x, mb_y, f, false, keyframe,
            );
        }
    }
}

/// Pick the loop filter level whose filtered reconstruction is closest to the
/// source, measured as luma SSE. Levels are searched coarse to fine because
/// every trial runs the real filter over the whole frame.
fn choose_filter_level(
    recon: &FrameBuffer,
    states: &[MacroblockState],
    src: &PlaneView<'_>,
    w: usize,
    h: usize,
) -> u8 {
    let mut best_sse = luma_sse(recon, src, w, h);
    let mut best_level = 0u8;
    for level in [8u8, 16, 24, 32, 40, 48, 56, 63] {
        let mut trial = recon.clone();
        apply_loop_filter(&mut trial, states, level);
        let sse = luma_sse(&trial, src, w, h);
        if sse < best_sse {
            best_sse = sse;
            best_level = level;
        }
    }
    let lo = best_level.saturating_sub(7).max(1);
    let hi = (best_level + 7).min(63);
    for level in lo..=hi {
        let mut trial = recon.clone();
        apply_loop_filter(&mut trial, states, level);
        let sse = luma_sse(&trial, src, w, h);
        if sse < best_sse {
            best_sse = sse;
            best_level = level;
        }
    }
    best_level
}

/// Sum of squared luma differences over the visible frame area.
fn luma_sse(recon: &FrameBuffer, src: &PlaneView<'_>, w: usize, h: usize) -> u64 {
    let mut sum = 0u64;
    let base = recon.base_y();
    for y in 0..h {
        for x in 0..w {
            let d = i32::from(recon.y[base + y * recon.stride_y + x]) - i32::from(src.get(x, y));
            sum += (d * d) as u64;
        }
    }
    sum
}

/// Clear the neighbour non-zero contexts on the decoder's skip path:
/// indices 0..8 always, index 8 (the separate luma DC predictor) when the MB
/// would have had a DC block - i.e. not I4x4 and not SPLIT. Both the keyframe
/// 16x16 path and the 16x16 inter partition qualify.
fn reset_skip_nnz(left_nnz: &mut [u8; 9], top_nnz: &mut [[u8; 9]], mb_x: usize) {
    left_nnz[0..8].fill(0);
    top_nnz[mb_x][0..8].fill(0);
    left_nnz[8] = 0;
    top_nnz[mb_x][8] = 0;
}

/// Pick the cheapest signalling for `mv` that reconstructs it exactly.
fn choose_mv_coding(mv: Mv, near_mv: &[Mv; 4], cnt: &[u8; 4], bounds: &MvBounds) -> MvCoding {
    if mv.is_zero() {
        return MvCoding::Zero;
    }
    if mv == clamp_mv(bounds, near_mv[1]) {
        return MvCoding::Near1;
    }
    if mv == clamp_mv(bounds, near_mv[2]) {
        return MvCoding::Near2;
    }
    // NEWMV adds the delta to `near_mv[pick]`, with the decoder's pick rule.
    let pick = usize::from(cnt[1] >= cnt[0]);
    let base = clamp_mv(bounds, near_mv[pick]);
    let dx = mv.x as i32 - base.x as i32;
    let dy = mv.y as i32 - base.y as i32;
    if !mv_delta_representable(dx) || !mv_delta_representable(dy) {
        // Not representable from this predictor; zero is always available.
        return MvCoding::Zero;
    }
    MvCoding::New {
        pick,
        delta: Mv::new(dx as i16, dy as i16),
    }
}

/// Write the MV-mode bits, the inverse of `vp8_decode_mvs`'s reads.
fn write_mv_mode(
    c: &mut BoolEncoder,
    probs: &Probabilities,
    coding: MvCoding,
    cnt: &[u8; 4],
    left_mode: u8,
    top_mode: u8,
    topleft_mode: u8,
) {
    let ctx0 = MODE_CONTEXTS[cnt[0] as usize][0];
    match coding {
        MvCoding::Zero => c.put(false, ctx0),
        MvCoding::Near1 => {
            c.put(true, ctx0);
            c.put(false, MODE_CONTEXTS[cnt[1] as usize][1]);
        }
        MvCoding::Near2 => {
            c.put(true, ctx0);
            c.put(true, MODE_CONTEXTS[cnt[1] as usize][1]);
            c.put(false, MODE_CONTEXTS[cnt[2] as usize][2]);
        }
        MvCoding::New { delta, .. } => {
            c.put(true, ctx0);
            c.put(true, MODE_CONTEXTS[cnt[1] as usize][1]);
            c.put(true, MODE_CONTEXTS[cnt[2] as usize][2]);
            let split_cnt =
                (u8::from(left_mode == MVMODE_SPLIT) + u8::from(top_mode == MVMODE_SPLIT)) * 2
                    + u8::from(topleft_mode == MVMODE_SPLIT);
            c.put(false, MODE_CONTEXTS[split_cnt as usize][3]);
            write_mv_component(c, &probs.mvc[0], delta.y as i32);
            write_mv_component(c, &probs.mvc[1], delta.x as i32);
        }
    }
}

/// Write one MV component: the inverse of `read_mv_component`.
fn write_mv_component(c: &mut BoolEncoder, p: &[u8; 19], value: i32) {
    let magnitude = value.unsigned_abs();
    debug_assert!(mv_delta_representable(value));
    if magnitude == 0 {
        // Small tree, all zero bits.
        c.put(false, p[0]);
        c.put(false, p[2]);
        c.put(false, p[3]);
        c.put(false, p[4]);
        return;
    }
    if magnitude < 8 {
        // Small tree: 4-bit, 2-bit, 1-bit.
        c.put(false, p[0]);
        let b1 = (magnitude >> 2) & 1 == 1;
        c.put(b1, p[2]);
        let idx = if b1 { 6 } else { 3 };
        let b2 = (magnitude >> 1) & 1 == 1;
        c.put(b2, p[idx]);
        let b3 = magnitude & 1 == 1;
        c.put(b3, p[idx + 1 + usize::from(b2)]);
    } else {
        // Large tree: bits 0..2 and 4..9; bit 3 comes from the implicit +8.
        c.put(true, p[0]);
        // The coded bits cannot carry bit 3, so pick a base with it clear:
        // above 16 the decoder adds 8 back only when the p[12] bit says so.
        let rest = if magnitude & 8 == 0 {
            magnitude
        } else {
            magnitude - 8
        };
        for i in 0..3 {
            c.put((rest >> i) & 1 == 1, p[9 + i]);
        }
        for i in (4..=9).rev() {
            c.put((rest >> i) & 1 == 1, p[9 + i]);
        }
        // Below 16 the decoder always adds 8; from 16 up the bit decides.
        if rest & 0xfff0 != 0 {
            c.put(magnitude != rest, p[12]);
        }
    }
    c.put(value < 0, p[1]);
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
        let (data, recon) = self.encode_frame(&frame)?;
        let mut packet = Packet::from_slice(&data);
        packet.pts = frame.pts;
        packet.dts = frame.pts;
        packet.duration = frame.duration;
        packet.flags = if recon.is_keyframe {
            PacketFlags::KEY
        } else {
            PacketFlags::empty()
        };
        Ok(packet)
    }

    fn flush(&mut self) {
        self.pending.clear();
        self.draining = false;
        self.refs.clear();
        self.inter_index = 0;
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

    /// Frame `t` of a synthetic motion sequence: the whole texture pans by
    /// (2, 1) luma pixels per frame, so inter prediction has real work to do.
    fn motion_frame(width: u32, height: u32, t: usize) -> Frame {
        let mut frame = Frame::new_video(width, height, PixelFormat::Yuv420p);
        let video = frame.video_mut().unwrap();
        let (cw, ch) = (width.div_ceil(2), height.div_ceil(2));
        for (w, h, seed) in [(width, height, 0usize), (cw, ch, 7), (cw, ch, 13)] {
            let mut data = Vec::with_capacity((w * h) as usize);
            let (sx_off, sy_off) = (2 * t, t);
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let sx = x + sx_off;
                    let sy = y + sy_off;
                    let base = ((sx * 5 + sy * 3 + seed) % 200) as i32 + 20;
                    let square =
                        i32::from((sx as i32 - 20).abs() < 10 && (sy as i32 - 16).abs() < 8) * 30;
                    data.push((base + square).min(255) as u8);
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

    /// Decode one packet with a fresh decoder and compare the planes with the
    /// encoder's closed-loop reconstruction.
    fn assert_matches_decoder(dec: &mut Vp8Decoder, data: &[u8], recon: &FrameBuffer, what: &str) {
        let mut packet = Packet::from_slice(data);
        packet.pts = 0;
        dec.send_packet(Some(&packet)).unwrap();
        let decoded = dec.receive_frame().unwrap();
        let video = decoded.video().unwrap();
        let (w, h) = (recon.width, recon.height);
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
                    assert_eq!(dec, enc, "{what} plane {index} mismatch at ({x}, {row})");
                }
            }
        }
    }

    fn encoder(width: u32, height: u32, qp: u8) -> Vp8Encoder {
        encoder_opts(width, height, qp, &[])
    }

    fn encoder_opts(width: u32, height: u32, qp: u8, options: &[(&str, &str)]) -> Vp8Encoder {
        let mut builder = EncoderBuilder::new(CodecId::Vp8, MediaType::Video);
        builder.width = width;
        builder.height = height;
        builder.pixel_format = PixelFormat::Yuv420p;
        builder.options.set("qp", qp.to_string());
        for (key, value) in options {
            builder.options.set(*key, *value);
        }
        Vp8Encoder::new(&builder).unwrap()
    }

    /// Parse the loop filter level the encoder signalled for one packet.
    fn signalled_filter_level(data: &[u8], width: u32, height: u32) -> u8 {
        use oxmpeg_codec_vp8::header::{decode_frame_header, initial_probabilities};
        use oxmpeg_codec_vp8::types::{LfDelta, Segmentation};
        decode_frame_header(
            data,
            &initial_probabilities(),
            &LfDelta::default(),
            &Segmentation::default(),
            width,
            height,
        )
        .unwrap()
        .info
        .filter_level
    }

    #[test]
    fn loop_filter_option_parses() {
        assert_eq!(LoopFilter::parse(None).unwrap(), LoopFilter::Auto);
        assert_eq!(LoopFilter::parse(Some("auto")).unwrap(), LoopFilter::Auto);
        assert_eq!(LoopFilter::parse(Some("off")).unwrap(), LoopFilter::Off);
        assert_eq!(LoopFilter::parse(Some("0")).unwrap(), LoopFilter::Off);
        assert_eq!(
            LoopFilter::parse(Some("32")).unwrap(),
            LoopFilter::Level(32)
        );
        assert!(LoopFilter::parse(Some("64")).is_err());
        assert!(LoopFilter::parse(Some("bogus")).is_err());
    }

    /// The level the encoder decides on reaches the bitstream, and `off`
    /// signals level 0.
    #[test]
    fn loop_filter_level_is_signalled() {
        let frame = test_frame(64, 48);
        let mut off = encoder_opts(64, 48, 32, &[("loop_filter", "off")]);
        let (data, _) = off.encode_frame(&frame).unwrap();
        assert_eq!(signalled_filter_level(&data, 64, 48), 0);

        let mut fixed = encoder_opts(64, 48, 32, &[("loop_filter", "16")]);
        let (data, _) = fixed.encode_frame(&frame).unwrap();
        assert_eq!(signalled_filter_level(&data, 64, 48), 16);
    }

    /// Filtering must raise the decoded quality of a P-frame sequence at a
    /// comparable size.
    #[test]
    fn loop_filter_improves_sequence_psnr() {
        let (w, h) = (96u32, 64u32);
        let frames: Vec<Frame> = (0..6).map(|t| motion_frame(w, h, t)).collect();
        let run = |lf: &str| -> (usize, f64) {
            let mut enc = encoder_opts(w, h, 72, &[("loop_filter", lf)]);
            let params = CodecParameters::new(CodecId::Vp8, MediaType::Video);
            let mut dec = Vp8Decoder::new(params).unwrap();
            let mut bytes = 0;
            let mut psnr = 0f64;
            for frame in &frames {
                let (data, _) = enc.encode_frame(frame).unwrap();
                bytes += data.len();
                if lf == "auto" {
                    assert!(
                        signalled_filter_level(&data, w, h) > 0,
                        "auto must filter this sequence"
                    );
                }
                dec.send_packet(Some(&Packet::from_slice(&data))).unwrap();
                psnr += psnr_y(frame, &dec.receive_frame().unwrap());
            }
            (bytes, psnr / frames.len() as f64)
        };
        let (off_bytes, off_psnr) = run("off");
        let (auto_bytes, auto_psnr) = run("auto");
        println!(
            "loop filter: off {off_bytes} bytes {off_psnr:.2} dB, \
             auto {auto_bytes} bytes {auto_psnr:.2} dB"
        );
        assert!(
            auto_psnr > off_psnr + 0.5,
            "filtered {auto_psnr:.2} dB vs unfiltered {off_psnr:.2} dB"
        );
        assert!(
            auto_bytes * 100 < off_bytes * 105,
            "filtered {auto_bytes} bytes vs unfiltered {off_bytes} bytes"
        );
    }

    /// Encode one keyframe and require the decoder's output to equal the
    /// encoder's closed-loop reconstruction, pixel for pixel.
    fn check_closed_loop(width: u32, height: u32, qp: u8) {
        let mut enc = encoder(width, height, qp);
        let frame = test_frame(width, height);
        let (data, recon) = enc.encode_frame(&frame).unwrap();

        let params = CodecParameters::new(CodecId::Vp8, MediaType::Video);
        let mut dec = Vp8Decoder::new(params).unwrap();
        assert_matches_decoder(
            &mut dec,
            &data,
            &recon,
            &format!("{width}x{height} qp {qp}"),
        );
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

    /// FNV-1a over the encoded bytes, to lock the keyframe bitstream.
    fn fnv1a(data: &[u8]) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for &byte in data {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        hash
    }

    /// The keyframe bitstream is locked so unintended coding changes are
    /// caught. These hashes were re-recorded when the loop filter became the
    /// default (the previous values came from the merged M1 encoder, which
    /// never filtered).
    #[test]
    fn keyframe_bitstream_is_stable() {
        for (w, h, qp, want_hash, want_len) in [
            (320u32, 240u32, 32u8, 0xec3f_3d3b_d8f0_274bu64, 29296usize),
            (33, 17, 32, 0x9e7d_f927_01b6_77a8, 204),
            (64, 48, 0, 0xa239_8792_9424_9671, 3158),
            (64, 48, 127, 0x283e_e2e4_4108_56e4, 227),
        ] {
            let mut enc = encoder(w, h, qp);
            let (data, _) = enc.encode_frame(&test_frame(w, h)).unwrap();
            assert_eq!(data.len(), want_len, "{w}x{h} qp{qp} length");
            assert_eq!(fnv1a(&data), want_hash, "{w}x{h} qp{qp} bitstream");
        }
    }

    /// Every MV component the encoder can emit must read back identically.
    #[test]
    fn mv_component_roundtrips() {
        use oxmpeg_codec_vp8::bool_decoder::BoolDecoder;
        use oxmpeg_codec_vp8::data::MV_DEFAULT_PROB;
        use oxmpeg_codec_vp8::mb::read_mv_component;
        for p in &MV_DEFAULT_PROB {
            for magnitude in 0..=MAX_MV_DELTA {
                if !mv_delta_representable(magnitude) {
                    continue;
                }
                for value in [magnitude, -magnitude] {
                    let mut enc = BoolEncoder::new();
                    write_mv_component(&mut enc, p, value);
                    let data = enc.finish();
                    let mut dec = BoolDecoder::new(&data).unwrap();
                    assert_eq!(read_mv_component(&mut dec, p), value, "magnitude {value}");
                }
            }
        }
    }

    /// P-frames must decode to what the encoder reconstructed, frame after
    /// frame, including the reference chain between them.
    #[test]
    fn inter_frames_closed_loop() {
        for qp in [0u8, 32, 127] {
            let (w, h) = (64u32, 48u32);
            let mut enc = encoder(w, h, qp);
            let params = CodecParameters::new(CodecId::Vp8, MediaType::Video);
            let mut dec = Vp8Decoder::new(params).unwrap();
            for t in 0..5 {
                let frame = motion_frame(w, h, t);
                let (data, recon) = enc.encode_frame(&frame).unwrap();
                if t > 0 {
                    assert_eq!(data[0] & 1, 1, "qp{qp} frame {t} must be an interframe");
                }
                assert_matches_decoder(&mut dec, &data, &recon, &format!("qp{qp} frame {t}"));
            }
        }
    }

    /// The same closed loop across frame sizes, including a partially
    /// covered edge macroblock and a full-size frame.
    /// Every loop-filter setting must keep the encoder's reference equal to
    /// the decoder's output: the filter is part of the reconstruction.
    #[test]
    fn loop_filter_levels_closed_loop() {
        let (w, h) = (64u32, 48u32);
        let frames: Vec<Frame> = (0..4).map(|t| motion_frame(w, h, t)).collect();
        for lf in ["off", "auto", "1", "16", "63"] {
            let mut enc = encoder_opts(w, h, 40, &[("loop_filter", lf)]);
            let params = CodecParameters::new(CodecId::Vp8, MediaType::Video);
            let mut dec = Vp8Decoder::new(params).unwrap();
            for frame in &frames {
                let (data, recon) = enc.encode_frame(frame).unwrap();
                assert_matches_decoder(&mut dec, &data, &recon, &format!("loop filter {lf}"));
            }
        }
    }

    #[test]
    fn inter_frames_closed_loop_sizes() {
        for (w, h) in [(33u32, 17u32), (320, 240)] {
            let mut enc = encoder(w, h, 32);
            let params = CodecParameters::new(CodecId::Vp8, MediaType::Video);
            let mut dec = Vp8Decoder::new(params).unwrap();
            for t in 0..3 {
                let frame = motion_frame(w, h, t);
                let (data, recon) = enc.encode_frame(&frame).unwrap();
                if t > 0 {
                    assert_eq!(data[0] & 1, 1, "{w}x{h} frame {t} must be an interframe");
                }
                assert_matches_decoder(&mut dec, &data, &recon, &format!("{w}x{h} frame {t}"));
            }
        }
    }

    /// A flushed encoder must restart on the keyframe path.
    #[test]
    fn flush_restarts_with_a_keyframe() {
        let (w, h) = (64u32, 48u32);
        let mut enc = encoder(w, h, 32);
        let (key, _) = enc.encode_frame(&motion_frame(w, h, 0)).unwrap();
        assert_eq!(key[0] & 1, 0, "first frame is a keyframe");
        let (p, _) = enc.encode_frame(&motion_frame(w, h, 1)).unwrap();
        assert_eq!(p[0] & 1, 1, "second frame is a P-frame");

        enc.flush();
        let (again, _) = enc.encode_frame(&motion_frame(w, h, 2)).unwrap();
        assert_eq!(again[0] & 1, 0, "after flush the next frame is a keyframe");

        let mut fresh = encoder(w, h, 32);
        let (want, _) = fresh.encode_frame(&motion_frame(w, h, 2)).unwrap();
        assert_eq!(again, want, "flush restores the initial encoder state");
    }

    /// An unchanged frame codes as skip macroblocks with zero MVs: a tiny
    /// P-frame that decodes to an exact copy.
    #[test]
    fn static_frame_codes_as_skip_p_frame() {
        let (w, h) = (64u32, 48u32);
        let frame = motion_frame(w, h, 0);
        let mut enc = encoder(w, h, 32);
        let (key, _) = enc.encode_frame(&frame).unwrap();
        let (p, _recon) = enc.encode_frame(&frame).unwrap();
        assert_eq!(p[0] & 1, 1);
        assert!(
            p.len() * 4 < key.len(),
            "P-frame {} bytes should be far below keyframe {} bytes",
            p.len(),
            key.len()
        );

        let params = CodecParameters::new(CodecId::Vp8, MediaType::Video);
        let mut dec = Vp8Decoder::new(params).unwrap();
        let mut first = Packet::from_slice(&key);
        first.pts = 0;
        dec.send_packet(Some(&first)).unwrap();
        let decoded_key = dec.receive_frame().unwrap();
        let mut second = Packet::from_slice(&p);
        second.pts = 1;
        dec.send_packet(Some(&second)).unwrap();
        let decoded_p = dec.receive_frame().unwrap();
        let key_psnr = psnr_y(&frame, &decoded_key);
        let p_psnr = psnr_y(&frame, &decoded_p);
        println!("static frame: key {key_psnr:.2} dB, P {p_psnr:.2} dB");
        assert!(p_psnr > 30.0, "P-frame fidelity {p_psnr:.2} dB");
        assert!(
            p_psnr >= key_psnr - 1.0,
            "P-frame {p_psnr:.2} dB should stay close to the keyframe {key_psnr:.2} dB"
        );
    }

    /// Peak signal-to-noise ratio of a decoded frame against its source.
    fn psnr_y(source: &Frame, decoded: &Frame) -> f64 {
        let (src, dec) = (source.video().unwrap(), decoded.video().unwrap());
        let (w, h) = (src.width as usize, src.height as usize);
        let mut sum = 0f64;
        for y in 0..h {
            for x in 0..w {
                let a = src.planes[0].buffer.data()
                    [src.planes[0].offset + y * src.planes[0].linesize + x]
                    as f64;
                let b = dec.planes[0].buffer.data()
                    [dec.planes[0].offset + y * dec.planes[0].linesize + x]
                    as f64;
                sum += (a - b) * (a - b);
            }
        }
        let mse = sum / (w * h) as f64;
        10.0 * (255.0 * 255.0 / mse).log10()
    }

    /// Frame with a flat textured background and a bright 24x24 square at
    /// `pos` (or no square). The square is big enough to cover whole MBs.
    fn square_frame(width: u32, height: u32, pos: Option<(usize, usize)>) -> Frame {
        let mut frame = Frame::new_video(width, height, PixelFormat::Yuv420p);
        let video = frame.video_mut().unwrap();
        let (cw, ch) = (width.div_ceil(2), height.div_ceil(2));
        for (w, h, seed) in [(width, height, 0usize), (cw, ch, 7), (cw, ch, 13)] {
            let mut data = Vec::with_capacity((w * h) as usize);
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let mut v = ((x * 3 + y * 5 + seed) % 60) as i32 + 40;
                    if let Some((px, py)) = pos
                        && x >= px
                        && x < px + 24
                        && y >= py
                        && y < py + 24
                    {
                        v = 220;
                    }
                    data.push(v as u8);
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

    /// GOLDEN and ALTREF must actually be selected, and every frame of the
    /// chain must stay decoder-identical while macroblocks reference them.
    ///
    /// The square sits at (40, 8) for the keyframe, moves to (8, 24) for
    /// frames 1..=4 (ALTREF is refreshed after frame 4), returns to (40, 8)
    /// at frame 5 where GOLDEN still holds the keyframe, and goes back to
    /// (8, 24) at frame 6 where ALTREF is the exact match.
    #[test]
    fn multi_ref_selects_golden_and_altref() {
        let (w, h) = (64u32, 48u32);
        let positions = [
            Some((40usize, 8usize)),
            Some((8, 24)),
            Some((8, 24)),
            Some((8, 24)),
            Some((8, 24)),
            Some((40, 8)),
            Some((8, 24)),
            Some((8, 24)),
        ];
        let mut enc = encoder(w, h, 32);
        let params = CodecParameters::new(CodecId::Vp8, MediaType::Video);
        let mut dec = Vp8Decoder::new(params).unwrap();
        for (t, pos) in positions.iter().enumerate() {
            let frame = square_frame(w, h, *pos);
            let (data, recon) = enc.encode_frame(&frame).unwrap();
            if t > 0 {
                assert_eq!(data[0] & 1, 1, "frame {t} must be an interframe");
            }
            assert_matches_decoder(&mut dec, &data, &recon, &format!("frame {t}"));
        }
        assert!(
            enc.ref_use[FrameType::Golden.index()] > 0,
            "GOLDEN was never selected: {:?}",
            enc.ref_use
        );
        assert!(
            enc.ref_use[FrameType::AltRef.index()] > 0,
            "ALTREF was never selected: {:?}",
            enc.ref_use
        );
    }

    /// With the `multi_ref` option off, P-frames stay LAST-only (the A/B
    /// baseline) and still decode exactly.
    #[test]
    fn multi_ref_off_keeps_last_only() {
        let (w, h) = (64u32, 48u32);
        let mut enc = encoder_opts(w, h, 32, &[("multi_ref", "0")]);
        let params = CodecParameters::new(CodecId::Vp8, MediaType::Video);
        let mut dec = Vp8Decoder::new(params).unwrap();
        for t in 0..12 {
            let frame = motion_frame(w, h, t);
            let (data, recon) = enc.encode_frame(&frame).unwrap();
            if t > 0 {
                assert_eq!(data[0] & 1, 1, "frame {t} must be an interframe");
            }
            assert_matches_decoder(&mut dec, &data, &recon, &format!("frame {t}"));
        }
        assert_eq!(enc.ref_use[FrameType::Golden.index()], 0);
        assert_eq!(enc.ref_use[FrameType::AltRef.index()], 0);
        assert!(enc.ref_use[FrameType::Previous.index()] > 0);
    }

    /// P-frames must beat all-keyframes at a matched byte budget: for the
    /// same (or fewer) bytes the decoded sequence is closer to the source.
    #[test]
    fn inter_frames_beat_all_keyframes_at_matched_bytes() {
        let (w, h) = (96u32, 64u32);
        let frames: Vec<Frame> = (0..6).map(|t| motion_frame(w, h, t)).collect();

        // P-frames: one encoder for the whole sequence.
        let mut enc = encoder(w, h, 32);
        let mut p_packets = Vec::new();
        for frame in &frames {
            let (data, _) = enc.encode_frame(frame).unwrap();
            p_packets.push(data);
        }
        let p_total: usize = p_packets.iter().map(|d| d.len()).sum();
        let mut p_psnr = 0f64;
        {
            let params = CodecParameters::new(CodecId::Vp8, MediaType::Video);
            let mut dec = Vp8Decoder::new(params).unwrap();
            for (frame, data) in frames.iter().zip(&p_packets) {
                dec.send_packet(Some(&Packet::from_slice(data))).unwrap();
                p_psnr += psnr_y(frame, &dec.receive_frame().unwrap());
            }
        }
        p_psnr /= frames.len() as f64;

        // All keyframes: a fresh encoder per frame, so each is intra. Sweep
        // the quantiser and keep the byte count closest to the P budget.
        let mut best_key: Option<(usize, f64, u8)> = None;
        let mut rows = Vec::new();
        for qp in [32u8, 40, 48, 56, 64, 72, 80] {
            let mut bytes = 0usize;
            let mut psnr = 0f64;
            let params = CodecParameters::new(CodecId::Vp8, MediaType::Video);
            let mut dec = Vp8Decoder::new(params).unwrap();
            for frame in &frames {
                let mut one = encoder(w, h, qp);
                let (data, _) = one.encode_frame(frame).unwrap();
                bytes += data.len();
                dec.send_packet(Some(&Packet::from_slice(&data))).unwrap();
                psnr += psnr_y(frame, &dec.receive_frame().unwrap());
            }
            psnr /= frames.len() as f64;
            rows.push((qp, bytes, psnr));
            let closer = best_key.is_none_or(|(b, _, _)| {
                (bytes as i64 - p_total as i64).unsigned_abs()
                    < (b as i64 - p_total as i64).unsigned_abs()
            });
            if closer {
                best_key = Some((bytes, psnr, qp));
            }
        }
        let (key_bytes, key_psnr, key_qp) = best_key.unwrap();

        println!("seq {w}x{h} {} frames at qp32", frames.len());
        println!("| mode | qp | bytes | luma PSNR |");
        for (qp, bytes, psnr) in &rows {
            println!("| all-key | {qp} | {bytes} | {psnr:.2} dB |");
        }
        println!(
            "| P (1 key + {}) | 32 | {p_total} | {p_psnr:.2} dB |",
            frames.len() - 1
        );
        assert!(
            p_psnr > key_psnr,
            "P-frames {p_psnr:.2} dB must beat all-keyframes {key_psnr:.2} dB (qp{key_qp}, {key_bytes} bytes) at ~{p_total} bytes"
        );
    }
}
