//! Inter prediction for the HEVC P-slice encoder.
//!
//! Reference pictures are kept with the same 16-sample padding as
//! `oxmpeg-codec-hevc`'s decoded pictures, so motion compensation can reuse the
//! decoder's DSP kernels (`oxmpeg-codec-hevc-dsp`) directly: the encoder's
//! prediction loop then sees exactly the samples the decoder will produce.
//! Merge and AMVP candidate derivation mirrors the decoder through
//! `oxmpeg-codec-hevc-refs`.

use oxmpeg_codec_hevc_dsp::inter::{
    McParams, bi_chroma, bi_luma, put_chroma, put_luma, uni_chroma, uni_luma,
};
use oxmpeg_codec_hevc_ps::SliceHeader;
use oxmpeg_codec_hevc_refs::{
    HevcFrame, L0, Mv, MvField, MvFieldTable, MvpParams, NeighbourAvailability, PartMode,
    RefGeometry, RefPicList, TemporalCtx, luma_mv_merge_mode, luma_mv_mvp_mode,
};

use crate::intra::Picture;

/// Padding around reference planes, matching `oxmpeg-codec-hevc`'s `Picture`.
pub const PAD: usize = 16;

/// One reconstructed picture kept as the reference for the next P slice.
pub struct RefPicture {
    pub width: usize,
    pub height: usize,
    /// Plane samples with [`PAD`] samples of edge-replicated padding.
    pub planes: [Vec<u16>; 3],
    pub strides: [usize; 3],
    /// POC, per-PU motion field and reference lists of this picture: the
    /// collocated data temporal MVP reads (the decoder's DPB frame).
    pub frame: HevcFrame,
}

impl RefPicture {
    /// Display order POC of the picture.
    pub fn poc(&self) -> i32 {
        self.frame.poc
    }
}

/// Edge-replicate one plane into a padded buffer.
fn pad_plane(src: &[u16], width: usize, height: usize) -> (Vec<u16>, usize) {
    let stride = width + 2 * PAD;
    let mut out = vec![0u16; stride * (height + 2 * PAD)];
    for y in 0..height + 2 * PAD {
        let sy = (y as isize - PAD as isize).clamp(0, height as isize - 1) as usize;
        for x in 0..stride {
            let sx = (x as isize - PAD as isize).clamp(0, width as isize - 1) as usize;
            out[y * stride + x] = src[sy * width + sx];
        }
    }
    (out, stride)
}

impl RefPicture {
    /// Pad a reconstructed picture's planes for motion compensation.
    ///
    /// `frame` is the picture's motion field and reference lists as the
    /// decoder stores them in its DPB frame; its POC is the picture's POC.
    pub fn from_picture(pic: &Picture, frame: HevcFrame) -> Self {
        let mut planes = [Vec::new(), Vec::new(), Vec::new()];
        let mut strides = [0usize; 3];
        for c in 0..3 {
            let (p, s) = pad_plane(&pic.planes[c], pic.widths[c], pic.heights[c]);
            planes[c] = p;
            strides[c] = s;
        }
        Self {
            width: pic.widths[0],
            height: pic.heights[0],
            planes,
            strides,
            frame,
        }
    }

    /// One sample at picture coordinates, edge-clamped.
    #[inline]
    pub fn sample(&self, c: usize, x: i32, y: i32) -> u16 {
        let (w, h) = if c == 0 {
            (self.width, self.height)
        } else {
            (self.width / 2, self.height / 2)
        };
        let x = x.clamp(0, w as i32 - 1) as usize;
        let y = y.clamp(0, h as i32 - 1) as usize;
        self.planes[c][(y + PAD) * self.strides[c] + x + PAD]
    }
}

/// Geometry of one prediction block inside the current picture.
#[derive(Clone, Copy)]
pub struct Block {
    pub x0: usize,
    pub y0: usize,
    pub w: usize,
    pub h: usize,
}

impl Block {
    pub fn new(x0: usize, y0: usize, w: usize, h: usize) -> Self {
        Self { x0, y0, w, h }
    }
}

/// Motion-compensated prediction of one prediction unit.
pub struct PredBlock {
    pub luma: Vec<u16>,
    pub cb: Vec<u16>,
    pub cr: Vec<u16>,
}

/// Luma-only MC, for motion estimation.
pub fn mc_predict_luma(reference: &RefPicture, mv: Mv, block: Block) -> Vec<u16> {
    let Block { x0, y0, w, h } = block;
    let params = McParams::new(8, (mv.x & 3) as usize, (mv.y & 3) as usize)
        .expect("quarter-pel fractions are valid");
    let mut luma = vec![0u16; w * h];
    uni_luma(
        &mut luma,
        w,
        &reference.planes[0],
        reference.strides[0],
        w,
        h,
        (PAD + x0) as i64 + i64::from(mv.x >> 2),
        (PAD + y0) as i64 + i64::from(mv.y >> 2),
        params,
    )
    .expect("reference picture is padded for every filter tap");
    luma
}

/// Full 4:2:0 MC of one PU: luma plus both chroma planes.
pub fn mc_predict(reference: &RefPicture, mv: Mv, block: Block) -> PredBlock {
    let Block { x0, y0, w, h } = block;
    let luma = mc_predict_luma(reference, mv, block);
    let (cw, ch) = (w / 2, h / 2);
    // Chroma fractional part and integer origin (8.5.3.3.3): the 4:2:0
    // shifts are hshift = vshift = 1, so the luma quarter-pel MV becomes a
    // 1/8 chroma-pel position.
    let mx = (i32::from(mv.x) & 7) as usize;
    let my = (i32::from(mv.y) & 7) as usize;
    let params = McParams::new(8, mx, my).expect("eighth-pel fractions are valid");
    let mut cb = vec![0u16; cw * ch];
    let mut cr = vec![0u16; cw * ch];
    for (plane, dst) in [(1usize, &mut cb), (2usize, &mut cr)] {
        uni_chroma(
            dst,
            cw,
            &reference.planes[plane],
            reference.strides[plane],
            cw,
            ch,
            (PAD + x0 / 2) as i64 + i64::from(mv.x >> 3),
            (PAD + y0 / 2) as i64 + i64::from(mv.y >> 3),
            params,
        )
        .expect("reference picture is padded for every filter tap");
    }
    PredBlock { luma, cb, cr }
}

/// Sum of absolute differences of a luma block at an integer-pel offset.
fn sad_at(reference: &RefPicture, source: &[u8], stride: usize, block: Block, mv: Mv) -> u32 {
    let Block { x0, y0, w, h } = block;
    let (mv_x, mv_y) = (i32::from(mv.x), i32::from(mv.y));
    let mut sum = 0u32;
    for y in 0..h {
        for x in 0..w {
            let r = reference.sample(0, x0 as i32 + mv_x + x as i32, y0 as i32 + mv_y + y as i32);
            sum += u32::from(source[y * stride + x].abs_diff(r as u8));
        }
    }
    sum
}

/// Squared error of a luma prediction against the source.
fn ssd_luma(source: &[u8], stride: usize, pred: &[u16], w: usize, h: usize) -> u64 {
    let mut sum = 0u64;
    for y in 0..h {
        for x in 0..w {
            let e = i64::from(source[y * stride + x]) - i64::from(pred[y * w + x]);
            sum += (e * e) as u64;
        }
    }
    sum
}

/// Integer diamond search followed by a quarter-pel refinement.
///
/// Starts from the merge/zero predictors, walks the integer-pel grid while
/// the luma SAD improves, then evaluates all 16 quarter-pel positions around
/// the best integer vector with the real MC kernel and picks the lowest SSD.
pub fn motion_estimate(
    source: &[u8],
    stride: usize,
    reference: &RefPicture,
    predictors: &[Mv],
    block: Block,
) -> Mv {
    let mut best = Mv::ZERO;
    let mut best_sad = sad_at(reference, source, stride, block, Mv::ZERO);
    for p in predictors {
        let cand = Mv {
            x: p.x >> 2,
            y: p.y >> 2,
        };
        let sad = sad_at(reference, source, stride, block, cand);
        if sad < best_sad {
            best_sad = sad;
            best = Mv {
                x: cand.x << 2,
                y: cand.y << 2,
            };
        }
    }
    // Diamond search on the integer-pel grid.
    let mut steps = 0;
    loop {
        let mut improved = false;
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
                x: best.x + (dx << 2),
                y: best.y + (dy << 2),
            };
            if cand.x.unsigned_abs() > 128 || cand.y.unsigned_abs() > 128 {
                continue;
            }
            let sad = sad_at(
                reference,
                source,
                stride,
                block,
                Mv {
                    x: cand.x >> 2,
                    y: cand.y >> 2,
                },
            );
            if sad < best_sad {
                best_sad = sad;
                best = cand;
                improved = true;
            }
        }
        steps += 1;
        if !improved || steps >= 24 {
            break;
        }
    }
    // Quarter-pel refinement with the real interpolation filter.
    let mut best_ssd = ssd_luma(
        source,
        stride,
        &mc_predict_luma(reference, best, block),
        block.w,
        block.h,
    );
    let mut best_frac = best;
    for fy in 1..4i16 {
        for fx in 1..4i16 {
            let cand = Mv {
                x: best.x + fx,
                y: best.y + fy,
            };
            let pred = mc_predict_luma(reference, cand, block);
            let ssd = ssd_luma(source, stride, &pred, block.w, block.h);
            if ssd < best_ssd {
                best_ssd = ssd;
                best_frac = cand;
            }
        }
    }
    best_frac
}

/// Everything the merge and AMVP derivations read from the stream state.
pub struct MvCtx<'a> {
    pub geo: &'a RefGeometry,
    pub na: NeighbourAvailability,
    pub mvf: &'a MvFieldTable,
    pub rpl: &'a [RefPicList; 2],
    pub sh: &'a SliceHeader,
    /// Collocated context for temporal MVP, `None` when the slice has no
    /// usable collocated picture.
    pub temporal: Option<&'a TemporalCtx<'a>>,
}

/// Merge candidate `idx` exactly as the decoder derives it for this PU:
/// `part_mode`/`part_idx` select the partition-dependent neighbour rules
/// and `(cu_x, cu_y)` is the parent CU origin.
#[allow(clippy::too_many_arguments)]
pub fn merge_candidate(
    ctx: &MvCtx<'_>,
    x0: i32,
    y0: i32,
    n_pb_w: i32,
    n_pb_h: i32,
    part_mode: PartMode,
    part_idx: usize,
    log2_cb_size: u32,
    cu_x: i32,
    cu_y: i32,
    idx: usize,
) -> MvField {
    luma_mv_merge_mode(
        ctx.geo,
        ctx.na,
        ctx.mvf,
        ctx.rpl,
        ctx.sh,
        part_mode,
        part_idx,
        x0,
        y0,
        n_pb_w,
        n_pb_h,
        log2_cb_size,
        cu_x,
        cu_y,
        idx,
        ctx.temporal,
    )
}

/// The two AMVP candidates for `list` at reference index `ref_idx`, exactly
/// as the decoder derives them for a PU of size `n_pb_w` x `n_pb_h`.
pub fn amvp_candidates(
    ctx: &MvCtx<'_>,
    x0: i32,
    y0: i32,
    n_pb_w: i32,
    n_pb_h: i32,
    ref_idx: usize,
    list: usize,
) -> [Mv; 2] {
    let params = MvpParams {
        geo: ctx.geo,
        na: ctx.na,
        cur_mvf: ctx.mvf,
        cur_rpl: ctx.rpl,
        poc: ctx.sh.poc,
        temporal: ctx.temporal,
    };
    let mut out = [Mv::ZERO; 2];
    for (flag, slot) in out.iter_mut().enumerate() {
        let mut field = MvField {
            ref_idx: [0, 0],
            pred_flag: if list == L0 {
                oxmpeg_codec_hevc_refs::PredFlag::L0
            } else {
                oxmpeg_codec_hevc_refs::PredFlag::L1
            },
            ..Default::default()
        };
        field.ref_idx[list] = ref_idx as i8;
        luma_mv_mvp_mode(&params, x0, y0, n_pb_w, n_pb_h, &mut field, flag, list);
        *slot = field.mv[list];
    }
    out
}

/// 14-bit luma prediction of one reference at `mv` (FFmpeg's
/// `put_hevc_qpel`), the domain the bi-prediction average runs in.
fn luma_14bit(reference: &RefPicture, mv: Mv, block: Block) -> Vec<i16> {
    let Block { x0, y0, w, h } = block;
    let params = McParams::new(8, (mv.x & 3) as usize, (mv.y & 3) as usize)
        .expect("quarter-pel fractions are valid");
    let mut out = vec![0i16; h * oxmpeg_codec_hevc_dsp::MAX_PB_SIZE];
    put_luma(
        &mut out,
        oxmpeg_codec_hevc_dsp::MAX_PB_SIZE,
        &reference.planes[0],
        reference.strides[0],
        w,
        h,
        (PAD + x0) as i64 + i64::from(mv.x >> 2),
        (PAD + y0) as i64 + i64::from(mv.y >> 2),
        params,
    )
    .expect("reference picture is padded for every filter tap");
    out
}

/// 14-bit chroma prediction of one reference at `mv`.
fn chroma_14bit(reference: &RefPicture, plane: usize, mv: Mv, block: Block) -> Vec<i16> {
    let Block { x0, y0, w, h } = block;
    let (cw, ch) = (w / 2, h / 2);
    let params = McParams::new(
        8,
        (i32::from(mv.x) & 7) as usize,
        (i32::from(mv.y) & 7) as usize,
    )
    .expect("eighth-pel fractions are valid");
    let mut out = vec![0i16; ch * oxmpeg_codec_hevc_dsp::MAX_PB_SIZE];
    put_chroma(
        &mut out,
        oxmpeg_codec_hevc_dsp::MAX_PB_SIZE,
        &reference.planes[plane],
        reference.strides[plane],
        cw,
        ch,
        (PAD + x0 / 2) as i64 + i64::from(mv.x >> 3),
        (PAD + y0 / 2) as i64 + i64::from(mv.y >> 3),
        params,
    )
    .expect("reference picture is padded for every filter tap");
    out
}

/// Bi-predicted MC of one PU: L0 at `mv0` from `r0`, L1 at `mv1` from `r1`,
/// averaged exactly like the decoder's `bi_luma`/`bi_chroma` (both 14-bit
/// predictions summed, rounded and clipped).
pub fn mc_predict_bi(
    r0: &RefPicture,
    mv0: Mv,
    r1: &RefPicture,
    mv1: Mv,
    block: Block,
) -> PredBlock {
    let Block { x0, y0, w, h } = block;
    let first = luma_14bit(r0, mv0, block);
    let mut luma = vec![0u16; w * h];
    let params = McParams::new(8, (mv1.x & 3) as usize, (mv1.y & 3) as usize)
        .expect("quarter-pel fractions are valid");
    bi_luma(
        &mut luma,
        w,
        &r1.planes[0],
        r1.strides[0],
        &first,
        oxmpeg_codec_hevc_dsp::MAX_PB_SIZE,
        w,
        h,
        (PAD + x0) as i64 + i64::from(mv1.x >> 2),
        (PAD + y0) as i64 + i64::from(mv1.y >> 2),
        params,
    )
    .expect("reference picture is padded for every filter tap");
    let (cw, ch) = (w / 2, h / 2);
    let mut cb = vec![0u16; cw * ch];
    let mut cr = vec![0u16; cw * ch];
    for (plane, dst) in [(1usize, &mut cb), (2usize, &mut cr)] {
        let first = chroma_14bit(r0, plane, mv0, block);
        let params = McParams::new(
            8,
            (i32::from(mv1.x) & 7) as usize,
            (i32::from(mv1.y) & 7) as usize,
        )
        .expect("eighth-pel fractions are valid");
        bi_chroma(
            dst,
            cw,
            &r1.planes[plane],
            r1.strides[plane],
            &first,
            oxmpeg_codec_hevc_dsp::MAX_PB_SIZE,
            cw,
            ch,
            (PAD + x0 / 2) as i64 + i64::from(mv1.x >> 3),
            (PAD + y0 / 2) as i64 + i64::from(mv1.y >> 3),
            params,
        )
        .expect("reference picture is padded for every filter tap");
    }
    PredBlock { luma, cb, cr }
}
