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
    L0, Mv, MvField, MvFieldTable, MvpParams, NeighbourAvailability, PartMode, PredFlag,
    RefGeometry, RefPicList, TemporalCtx, luma_mv_merge_mode, luma_mv_mvp_mode,
};

use crate::intra::Picture;

/// Padding around reference planes, matching `oxmpeg-codec-hevc`'s `Picture`.
pub const PAD: usize = 16;

/// One reconstructed picture kept as the reference for the next P slice.
pub struct RefPicture {
    pub poc: i32,
    pub width: usize,
    pub height: usize,
    /// Plane samples with [`PAD`] samples of edge-replicated padding.
    pub planes: [Vec<u16>; 3],
    pub strides: [usize; 3],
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
    pub fn from_picture(pic: &Picture, poc: i32) -> Self {
        let mut planes = [Vec::new(), Vec::new(), Vec::new()];
        let mut strides = [0usize; 3];
        for c in 0..3 {
            let (p, s) = pad_plane(&pic.planes[c], pic.widths[c], pic.heights[c]);
            planes[c] = p;
            strides[c] = s;
        }
        Self {
            poc,
            width: pic.widths[0],
            height: pic.heights[0],
            planes,
            strides,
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

/// Full 4:2:0 MC of one PU for a decoder-visible [`MvField`]: L0 or L1
/// uni-prediction, or the averaged bi-prediction of both lists. `refs` are
/// the active L0/L1 reference pictures at the field's reference indices.
///
/// The bi-prediction path mirrors the decoder's `mc_block` exactly: filter
/// L0 into the 14-bit intermediate domain, then average with L1 (8.5.3.3.4).
pub fn mc_predict_field(
    refs: [Option<&RefPicture>; 2],
    field: MvField,
    block: Block,
) -> Option<PredBlock> {
    let Block { x0, y0, w, h } = block;
    let (cw, ch) = (w / 2, h / 2);
    let mut luma = vec![0u16; w * h];
    let mut cb = vec![0u16; cw * ch];
    let mut cr = vec![0u16; cw * ch];
    let luma_origin = |mv: Mv| {
        (
            (PAD + x0) as i64 + i64::from(mv.x >> 2),
            (PAD + y0) as i64 + i64::from(mv.y >> 2),
        )
    };
    let chroma_origin = |mv: Mv| {
        (
            (PAD + x0 / 2) as i64 + i64::from(mv.x >> 3),
            (PAD + y0 / 2) as i64 + i64::from(mv.y >> 3),
        )
    };
    let luma_params = |mv: Mv| {
        McParams::new(
            8,
            (i32::from(mv.x) & 3) as usize,
            (i32::from(mv.y) & 3) as usize,
        )
        .expect("quarter-pel fractions are valid")
    };
    let chroma_params = |mv: Mv| {
        McParams::new(
            8,
            (i32::from(mv.x) & 7) as usize,
            (i32::from(mv.y) & 7) as usize,
        )
        .expect("eighth-pel fractions are valid")
    };
    let mv0 = field.mv[0];
    let mv1 = field.mv[1];
    match field.pred_flag {
        PredFlag::L0 => {
            let r0 = refs[0]?;
            let (rx, ry) = luma_origin(mv0);
            uni_luma(
                &mut luma,
                w,
                &r0.planes[0],
                r0.strides[0],
                w,
                h,
                rx,
                ry,
                luma_params(mv0),
            )
            .ok()?;
            for (plane, dst) in [(1usize, &mut cb), (2usize, &mut cr)] {
                let (rx, ry) = chroma_origin(mv0);
                uni_chroma(
                    dst,
                    cw,
                    &r0.planes[plane],
                    r0.strides[plane],
                    cw,
                    ch,
                    rx,
                    ry,
                    chroma_params(mv0),
                )
                .ok()?;
            }
        }
        PredFlag::L1 => {
            let r1 = refs[1]?;
            let (rx, ry) = luma_origin(mv1);
            uni_luma(
                &mut luma,
                w,
                &r1.planes[0],
                r1.strides[0],
                w,
                h,
                rx,
                ry,
                luma_params(mv1),
            )
            .ok()?;
            for (plane, dst) in [(1usize, &mut cb), (2usize, &mut cr)] {
                let (rx, ry) = chroma_origin(mv1);
                uni_chroma(
                    dst,
                    cw,
                    &r1.planes[plane],
                    r1.strides[plane],
                    cw,
                    ch,
                    rx,
                    ry,
                    chroma_params(mv1),
                )
                .ok()?;
            }
        }
        PredFlag::BI => {
            let r0 = refs[0]?;
            let r1 = refs[1]?;
            let (rx0, ry0) = luma_origin(mv0);
            let (rx1, ry1) = luma_origin(mv1);
            let mut first = vec![0i16; h * w];
            put_luma(
                &mut first,
                w,
                &r0.planes[0],
                r0.strides[0],
                w,
                h,
                rx0,
                ry0,
                luma_params(mv0),
            )
            .ok()?;
            bi_luma(
                &mut luma,
                w,
                &r1.planes[0],
                r1.strides[0],
                &first,
                w,
                w,
                h,
                rx1,
                ry1,
                luma_params(mv1),
            )
            .ok()?;
            for (plane, dst) in [(1usize, &mut cb), (2usize, &mut cr)] {
                let (rx0, ry0) = chroma_origin(mv0);
                let (rx1, ry1) = chroma_origin(mv1);
                let mut first = vec![0i16; ch * cw];
                put_chroma(
                    &mut first,
                    cw,
                    &r0.planes[plane],
                    r0.strides[plane],
                    cw,
                    ch,
                    rx0,
                    ry0,
                    chroma_params(mv0),
                )
                .ok()?;
                bi_chroma(
                    dst,
                    cw,
                    &r1.planes[plane],
                    r1.strides[plane],
                    &first,
                    cw,
                    cw,
                    ch,
                    rx1,
                    ry1,
                    chroma_params(mv1),
                )
                .ok()?;
            }
        }
        _ => return None,
    }
    Some(PredBlock { luma, cb, cr })
}

/// SSD of a bi-predicted luma block: `first` is the already filtered block
/// of the fixed list, `moving` the reference of the candidate MV.
fn bi_luma_ssd(
    first: &[i16],
    moving: &RefPicture,
    mv: Mv,
    source: &[u8],
    stride: usize,
    block: Block,
) -> Option<u64> {
    let Block { x0, y0, w, h } = block;
    let params = McParams::new(
        8,
        (i32::from(mv.x) & 3) as usize,
        (i32::from(mv.y) & 3) as usize,
    )
    .expect("quarter-pel fractions are valid");
    let mut pred = vec![0u16; w * h];
    bi_luma(
        &mut pred,
        w,
        &moving.planes[0],
        moving.strides[0],
        first,
        w,
        w,
        h,
        (PAD + x0) as i64 + i64::from(mv.x >> 2),
        (PAD + y0) as i64 + i64::from(mv.y >> 2),
        params,
    )
    .ok()?;
    let mut ssd = 0u64;
    for y in 0..h {
        for x in 0..w {
            let e = i64::from(source[y * stride + x]) - i64::from(pred[y * w + x]);
            ssd += (e * e) as u64;
        }
    }
    Some(ssd)
}

/// Joint quarter-pel refinement of a bi-predicted MV pair: each list's motion
/// search only minimises its own prediction error, but the coded signal is
/// their average, so both vectors are re-optimised against the bi-predicted
/// luma. One vector is refined while the other stays fixed, alternating.
pub fn refine_bipred(
    refs: (&RefPicture, &RefPicture),
    mvs: (Mv, Mv),
    source: &[u8],
    stride: usize,
    block: Block,
) -> (Mv, Mv) {
    const STEPS: [(i16, i16); 8] = [
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
        (1, 1),
        (1, -1),
        (-1, 1),
        (-1, -1),
    ];
    let Block { x0, y0, w, h } = block;
    let mut pair = mvs;
    for pass in 0..2 {
        let (fixed_ref, fixed_mv, moving_ref, moving_mv, slot) = if pass % 2 == 0 {
            (refs.1, pair.1, refs.0, pair.0, 0)
        } else {
            (refs.0, pair.0, refs.1, pair.1, 1)
        };
        let params = McParams::new(
            8,
            (i32::from(fixed_mv.x) & 3) as usize,
            (i32::from(fixed_mv.y) & 3) as usize,
        )
        .expect("quarter-pel fractions are valid");
        let mut first = vec![0i16; w * h];
        if put_luma(
            &mut first,
            w,
            &fixed_ref.planes[0],
            fixed_ref.strides[0],
            w,
            h,
            (PAD + x0) as i64 + i64::from(fixed_mv.x >> 2),
            (PAD + y0) as i64 + i64::from(fixed_mv.y >> 2),
            params,
        )
        .is_err()
        {
            break;
        }
        let Some(mut best) = bi_luma_ssd(&first, moving_ref, moving_mv, source, stride, block)
        else {
            break;
        };
        for (dx, dy) in STEPS {
            let cand = Mv {
                x: moving_mv.x.wrapping_add(dx),
                y: moving_mv.y.wrapping_add(dy),
            };
            if let Some(ssd) = bi_luma_ssd(&first, moving_ref, cand, source, stride, block)
                && ssd < best
            {
                best = ssd;
                if slot == 0 {
                    pair.0 = cand;
                } else {
                    pair.1 = cand;
                }
            }
        }
    }
    pair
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
    /// Collocated context for the temporal candidate, when the slice enables
    /// temporal MVP.
    pub temporal: Option<&'a TemporalCtx<'a>>,
}

/// Merge candidate `idx` exactly as the decoder derives it for this PU.
#[allow(clippy::too_many_arguments)]
pub fn merge_candidate(
    ctx: &MvCtx<'_>,
    part_mode: PartMode,
    part_idx: usize,
    x0: i32,
    y0: i32,
    n_pb_w: i32,
    n_pb_h: i32,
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

/// The two AMVP candidates for list `lx` at `ref_idx`, exactly as the decoder
/// derives them.
#[allow(clippy::too_many_arguments)]
pub fn amvp_candidates(
    ctx: &MvCtx<'_>,
    x0: i32,
    y0: i32,
    n_pb_w: i32,
    n_pb_h: i32,
    lx: usize,
    ref_idx: i8,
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
            pred_flag: if lx == L0 { PredFlag::L0 } else { PredFlag::L1 },
            ..Default::default()
        };
        field.ref_idx[lx] = ref_idx;
        luma_mv_mvp_mode(&params, x0, y0, n_pb_w, n_pb_h, &mut field, flag, lx);
        *slot = field.mv[lx];
    }
    out
}
