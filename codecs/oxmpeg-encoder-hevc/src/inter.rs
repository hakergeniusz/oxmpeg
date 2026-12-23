//! Inter prediction for the HEVC P-slice encoder.
//!
//! Reference pictures are kept with the same 16-sample padding as
//! `oxmpeg-codec-hevc`'s decoded pictures, so motion compensation can reuse the
//! decoder's DSP kernels (`oxmpeg-codec-hevc-dsp`) directly: the encoder's
//! prediction loop then sees exactly the samples the decoder will produce.
//! Merge and AMVP candidate derivation mirrors the decoder through
//! `oxmpeg-codec-hevc-refs`.

use oxmpeg_codec_hevc_dsp::inter::{
    BiWeight, McParams, UniWeight, bi_chroma, bi_luma, bi_w_chroma, bi_w_luma, put_chroma,
    put_luma, uni_chroma, uni_luma, uni_w_chroma, uni_w_luma,
};
use oxmpeg_codec_hevc_ps::{MAX_REFS, PredWeightTable, SliceHeader};
use oxmpeg_codec_hevc_refs::{
    L0, L1, Mv, MvField, MvFieldTable, MvpParams, NeighbourAvailability, PartMode, PredFlag,
    RefGeometry, RefPicList, TemporalCtx, luma_mv_merge_mode, luma_mv_mvp_mode,
};

use crate::intra::Picture;
use crate::params::SubpelSearch;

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

/// Clamp a signalled reference index into the weight-table arrays.
#[inline]
fn ref_slot(idx: i8) -> usize {
    (idx.max(0) as usize).min(MAX_REFS - 1)
}

/// The decoder's luma `UniWeight` of one list and reference index, `None`
/// when the slice carries no weight table.
fn luma_uni_weight(pwt: Option<&PredWeightTable>, list: usize, idx: usize) -> Option<UniWeight> {
    let t = pwt?;
    let (wx, ox) = if list == L0 {
        (t.luma_weight_l0[idx], t.luma_offset_l0[idx])
    } else {
        (t.luma_weight_l1[idx], t.luma_offset_l1[idx])
    };
    Some(UniWeight {
        denom: t.luma_log2_weight_denom as u8,
        wx,
        ox,
    })
}

/// The decoder's chroma `UniWeight` of one list, reference index and
/// component (`comp` 0 = Cb, 1 = Cr).
fn chroma_uni_weight(
    pwt: Option<&PredWeightTable>,
    list: usize,
    idx: usize,
    comp: usize,
) -> Option<UniWeight> {
    let t = pwt?;
    let (wx, ox) = if list == L0 {
        (t.chroma_weight_l0[idx][comp], t.chroma_offset_l0[idx][comp])
    } else {
        (t.chroma_weight_l1[idx][comp], t.chroma_offset_l1[idx][comp])
    };
    Some(UniWeight {
        denom: t.chroma_log2_weight_denom as u8,
        wx,
        ox,
    })
}

/// The decoder's luma `BiWeight` for an L0/L1 reference-index pair.
fn luma_bi_weight(pwt: Option<&PredWeightTable>, idx0: usize, idx1: usize) -> Option<BiWeight> {
    let t = pwt?;
    Some(BiWeight {
        denom: t.luma_log2_weight_denom as u8,
        wx0: t.luma_weight_l0[idx0],
        wx1: t.luma_weight_l1[idx1],
        ox: t.luma_offset_l0[idx0] + t.luma_offset_l1[idx1],
    })
}

/// The decoder's chroma `BiWeight` for an L0/L1 reference-index pair and
/// component.
fn chroma_bi_weight(
    pwt: Option<&PredWeightTable>,
    idx0: usize,
    idx1: usize,
    comp: usize,
) -> Option<BiWeight> {
    let t = pwt?;
    Some(BiWeight {
        denom: t.chroma_log2_weight_denom as u8,
        wx0: t.chroma_weight_l0[idx0][comp],
        wx1: t.chroma_weight_l1[idx1][comp],
        ox: t.chroma_offset_l0[idx0][comp] + t.chroma_offset_l1[idx1][comp],
    })
}

/// Running least-squares sums of one reference's (prediction, source)
/// sample pairs, used to estimate weighted-prediction parameters.
#[derive(Clone, Copy, Default)]
pub struct WeightSums {
    /// Number of samples.
    pub n: u64,
    /// Sum of predictions.
    pub sp: i64,
    /// Sum of source samples.
    pub ss: i64,
    /// Sum of squared predictions.
    pub spp: i64,
    /// Sum of prediction times source.
    pub sps: i64,
    /// Sum of squared source samples.
    pub sss: i64,
}

/// A fitted `source ~= a * prediction + b` model and the squared error of
/// the unweighted and fitted predictions over the same samples.
#[derive(Clone, Copy)]
pub struct WeightEstimate {
    pub a: f64,
    pub b: f64,
    /// Correlation of prediction and source: near 1 when the motion
    /// compensation is aligned, near 0 when it is not.
    pub corr: f64,
    pub sse_identity: f64,
    pub sse_weighted: f64,
}

impl WeightSums {
    /// Accumulate one `w` x `h` block.
    pub fn add(
        &mut self,
        source: &[u8],
        source_stride: usize,
        pred: &[u16],
        pred_stride: usize,
        w: usize,
        h: usize,
    ) {
        for y in 0..h {
            for x in 0..w {
                let p = i64::from(pred[y * pred_stride + x]);
                let s = i64::from(source[y * source_stride + x]);
                self.n += 1;
                self.sp += p;
                self.ss += s;
                self.spp += p * p;
                self.sps += p * s;
                self.sss += s * s;
            }
        }
    }

    /// Least-squares fit of the model, or `None` when the samples are too
    /// few or the prediction is constant.
    pub fn estimate(&self) -> Option<WeightEstimate> {
        if self.n < 64 {
            return None;
        }
        let n = self.n as f64;
        let sp = self.sp as f64;
        let ss = self.ss as f64;
        let spp = self.spp as f64;
        let sps = self.sps as f64;
        let sss = self.sss as f64;
        let var_p = spp - sp * sp / n;
        let var_s = sss - ss * ss / n;
        if var_p <= 1e-9 || var_s <= 1e-9 {
            return None;
        }
        let cov = sps - sp * ss / n;
        let corr = cov / (var_p * var_s).sqrt();
        // Least squares is exact when the prediction is aligned with the
        // source, but its slope is noise when it is not: a misaligned
        // reference (a dark fade frame searched with SAD) then gets a slope
        // near zero that flattens the prediction. With weak correlation,
        // assume a global gain instead - the standard-deviation ratio, which
        // is exactly right for a fade - and let the picture-level RD trial
        // reject it when it does not pay.
        let (a, b) = if corr >= 0.5 {
            let det = n * spp - sp * sp;
            if det.abs() < 1e-9 {
                return None;
            }
            let a = (n * sps - sp * ss) / det;
            (a, (ss - a * sp) / n)
        } else {
            let a = (var_s / var_p).sqrt();
            (a, (ss - a * sp) / n)
        };
        if !a.is_finite() || !b.is_finite() {
            return None;
        }
        let sse_identity = sss - 2.0 * sps + spp;
        let sse_weighted =
            sss - 2.0 * a * sps - 2.0 * b * ss + a * a * spp + 2.0 * a * b * sp + n * b * b;
        Some(WeightEstimate {
            a,
            b,
            corr,
            sse_identity,
            sse_weighted,
        })
    }
}

/// Per-list/reference weight statistics gathered during a picture's
/// analysis pass: luma and both chroma components.
#[derive(Clone, Copy, Default)]
pub struct WeightStats {
    pub luma: [[WeightSums; MAX_REFS]; 2],
    pub chroma: [[[WeightSums; 2]; MAX_REFS]; 2],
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
/// With a weight table (`pred_weight_table`), the weighted DSP variants the
/// decoder selects for weighted slices replace the plain ones.
pub fn mc_predict_field(
    refs: [Option<&RefPicture>; 2],
    field: MvField,
    block: Block,
    pwt: Option<&PredWeightTable>,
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
    let idx0 = ref_slot(field.ref_idx[0]);
    let idx1 = ref_slot(field.ref_idx[1]);
    match field.pred_flag {
        PredFlag::L0 => {
            let r0 = refs[0]?;
            let (rx, ry) = luma_origin(mv0);
            let params = luma_params(mv0);
            match luma_uni_weight(pwt, L0, idx0) {
                Some(weight) => uni_w_luma(
                    &mut luma,
                    w,
                    &r0.planes[0],
                    r0.strides[0],
                    w,
                    h,
                    rx,
                    ry,
                    params,
                    weight,
                )
                .ok()?,
                None => uni_luma(
                    &mut luma,
                    w,
                    &r0.planes[0],
                    r0.strides[0],
                    w,
                    h,
                    rx,
                    ry,
                    params,
                )
                .ok()?,
            }
            for (comp, plane, dst) in [(0usize, 1usize, &mut cb), (1, 2, &mut cr)] {
                let (rx, ry) = chroma_origin(mv0);
                let params = chroma_params(mv0);
                match chroma_uni_weight(pwt, L0, idx0, comp) {
                    Some(weight) => uni_w_chroma(
                        dst,
                        cw,
                        &r0.planes[plane],
                        r0.strides[plane],
                        cw,
                        ch,
                        rx,
                        ry,
                        params,
                        weight,
                    )
                    .ok()?,
                    None => uni_chroma(
                        dst,
                        cw,
                        &r0.planes[plane],
                        r0.strides[plane],
                        cw,
                        ch,
                        rx,
                        ry,
                        params,
                    )
                    .ok()?,
                }
            }
        }
        PredFlag::L1 => {
            let r1 = refs[1]?;
            let (rx, ry) = luma_origin(mv1);
            let params = luma_params(mv1);
            match luma_uni_weight(pwt, L1, idx1) {
                Some(weight) => uni_w_luma(
                    &mut luma,
                    w,
                    &r1.planes[0],
                    r1.strides[0],
                    w,
                    h,
                    rx,
                    ry,
                    params,
                    weight,
                )
                .ok()?,
                None => uni_luma(
                    &mut luma,
                    w,
                    &r1.planes[0],
                    r1.strides[0],
                    w,
                    h,
                    rx,
                    ry,
                    params,
                )
                .ok()?,
            }
            for (comp, plane, dst) in [(0usize, 1usize, &mut cb), (1, 2, &mut cr)] {
                let (rx, ry) = chroma_origin(mv1);
                let params = chroma_params(mv1);
                match chroma_uni_weight(pwt, L1, idx1, comp) {
                    Some(weight) => uni_w_chroma(
                        dst,
                        cw,
                        &r1.planes[plane],
                        r1.strides[plane],
                        cw,
                        ch,
                        rx,
                        ry,
                        params,
                        weight,
                    )
                    .ok()?,
                    None => uni_chroma(
                        dst,
                        cw,
                        &r1.planes[plane],
                        r1.strides[plane],
                        cw,
                        ch,
                        rx,
                        ry,
                        params,
                    )
                    .ok()?,
                }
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
            let params = luma_params(mv1);
            match luma_bi_weight(pwt, idx0, idx1) {
                Some(weight) => bi_w_luma(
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
                    params,
                    weight,
                )
                .ok()?,
                None => bi_luma(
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
                    params,
                )
                .ok()?,
            }
            for (comp, plane, dst) in [(0usize, 1usize, &mut cb), (1, 2, &mut cr)] {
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
                let params = chroma_params(mv1);
                match chroma_bi_weight(pwt, idx0, idx1, comp) {
                    Some(weight) => bi_w_chroma(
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
                        params,
                        weight,
                    )
                    .ok()?,
                    None => bi_chroma(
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
                        params,
                    )
                    .ok()?,
                }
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

/// Sum of absolute transformed differences: a 4x4 Hadamard on every 4x4
/// block of the residual, then the sum of the absolute coefficients.
///
/// Unlike SSD, a flat residual that only shifted by a fraction of a sample
/// concentrates into few coefficients, so SATD ranks sub-pel candidates by
/// what the transform will actually have to code instead of by raw energy.
fn satd_luma(source: &[u8], stride: usize, pred: &[u16], w: usize, h: usize) -> u64 {
    debug_assert!(
        w.is_multiple_of(4) && h.is_multiple_of(4),
        "SATD blocks are 4x4 aligned"
    );
    let mut sum = 0u64;
    for by in (0..h).step_by(4) {
        for bx in (0..w).step_by(4) {
            let mut blk = [0i32; 16];
            for y in 0..4 {
                for x in 0..4 {
                    blk[y * 4 + x] = i32::from(source[(by + y) * stride + bx + x])
                        - i32::from(pred[(by + y) * w + bx + x]);
                }
            }
            // Rows, then columns of the 4x4 Hadamard.
            for row in blk.chunks_exact_mut(4) {
                let (a0, a1, a2, a3) = (
                    row[0] + row[1],
                    row[0] - row[1],
                    row[2] + row[3],
                    row[2] - row[3],
                );
                row[0] = a0 + a2;
                row[1] = a1 + a3;
                row[2] = a0 - a2;
                row[3] = a1 - a3;
            }
            for col in 0..4 {
                let (a0, a1, a2, a3) = (
                    blk[col] + blk[4 + col],
                    blk[col] - blk[4 + col],
                    blk[8 + col] + blk[12 + col],
                    blk[8 + col] - blk[12 + col],
                );
                blk[col] = a0 + a2;
                blk[4 + col] = a1 + a3;
                blk[8 + col] = a0 - a2;
                blk[12 + col] = a1 - a3;
            }
            sum += blk.iter().map(|v| u64::from(v.unsigned_abs())).sum::<u64>();
        }
    }
    sum
}

/// SATD of the luma prediction at a quarter-pel vector.
fn satd_at(reference: &RefPicture, source: &[u8], stride: usize, block: Block, mv: Mv) -> u64 {
    let pred = mc_predict_luma(reference, mv, block);
    satd_luma(source, stride, &pred, block.w, block.h)
}

/// The eight half-pel neighbours (2 quarter-pel units) of a vector.
const HALF_PEL_STEPS: [(i16, i16); 8] = [
    (2, 0),
    (-2, 0),
    (0, 2),
    (0, -2),
    (2, 2),
    (2, -2),
    (-2, 2),
    (-2, -2),
];

/// The eight quarter-pel neighbours (1 quarter-pel unit) of a vector.
const QUARTER_PEL_STEPS: [(i16, i16); 8] = [
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
];

/// Full sub-pel refinement around the integer best: the eight half-pel
/// neighbours, then the eight quarter-pel neighbours of the half-pel winner,
/// both scored by SATD.
fn refine_subpel_full(
    reference: &RefPicture,
    source: &[u8],
    stride: usize,
    block: Block,
    integer: Mv,
) -> Mv {
    let mut best = integer;
    let mut best_satd = satd_at(reference, source, stride, block, integer);
    let mut base = integer;
    for (dx, dy) in HALF_PEL_STEPS {
        let cand = Mv {
            x: base.x.wrapping_add(dx),
            y: base.y.wrapping_add(dy),
        };
        let satd = satd_at(reference, source, stride, block, cand);
        if satd < best_satd {
            best_satd = satd;
            best = cand;
        }
    }
    base = best;
    for (dx, dy) in QUARTER_PEL_STEPS {
        let cand = Mv {
            x: base.x.wrapping_add(dx),
            y: base.y.wrapping_add(dy),
        };
        let satd = satd_at(reference, source, stride, block, cand);
        if satd < best_satd {
            best_satd = satd;
            best = cand;
        }
    }
    best
}

/// Integer diamond search followed by a sub-pel refinement.
///
/// Starts from the merge/zero predictors, walks the integer-pel grid while
/// the luma SAD improves, then refines the fractional part with the real MC
/// kernel: [`SubpelSearch::Legacy`] scores the nine quarter-pel positions of
/// the positive quadrant by SSD, [`SubpelSearch::Full`] the complete half-pel
/// and quarter-pel neighbourhood by SATD.
pub fn motion_estimate(
    source: &[u8],
    stride: usize,
    reference: &RefPicture,
    predictors: &[Mv],
    block: Block,
    subpel: SubpelSearch,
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
    // Sub-pel refinement with the real interpolation filter.
    match subpel {
        SubpelSearch::Legacy => {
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
        SubpelSearch::Full => refine_subpel_full(reference, source, stride, block, best),
    }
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
pub fn merge_candidate(
    ctx: &MvCtx<'_>,
    x0: i32,
    y0: i32,
    n_pb_w: i32,
    log2_cb_size: u32,
    idx: usize,
) -> MvField {
    luma_mv_merge_mode(
        ctx.geo,
        ctx.na,
        ctx.mvf,
        ctx.rpl,
        ctx.sh,
        PartMode::N2Nx2N,
        0,
        x0,
        y0,
        n_pb_w,
        n_pb_w,
        log2_cb_size,
        x0,
        y0,
        idx,
        ctx.temporal,
    )
}

/// The two AMVP candidates for list `lx` at `ref_idx` and PU width
/// `n_pb_w`, exactly as the decoder derives them.
pub fn amvp_candidates(
    ctx: &MvCtx<'_>,
    x0: i32,
    y0: i32,
    n_pb_w: i32,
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
        luma_mv_mvp_mode(&params, x0, y0, n_pb_w, n_pb_w, &mut field, flag, lx);
        *slot = field.mv[lx];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Accumulate a `w` x `h` block whose samples come from `f`.
    fn sums(w: usize, h: usize, f: impl Fn(usize, usize) -> (u8, u16)) -> WeightSums {
        let mut source = vec![0u8; w * h];
        let mut pred = vec![0u16; w * h];
        for y in 0..h {
            for x in 0..w {
                let (s, p) = f(x, y);
                source[y * w + x] = s;
                pred[y * w + x] = p;
            }
        }
        let mut sums = WeightSums::default();
        sums.add(&source, w, &pred, w, w, h);
        sums
    }

    /// An aligned prediction is fitted exactly by least squares.
    #[test]
    fn estimate_recovers_an_aligned_gain_and_offset() {
        let sums = sums(32, 32, |x, y| {
            let p = 40 + ((x * 3 + y * 5) % 80) as u16;
            let s = (2 * i32::from(p) + 10).clamp(0, 255) as u8;
            (s, p)
        });
        let est = sums.estimate().expect("enough samples");
        assert!(est.corr > 0.99, "corr {}", est.corr);
        assert!((est.a - 2.0).abs() < 0.05, "a {}", est.a);
        assert!((est.b - 10.0).abs() < 1.0, "b {}", est.b);
    }

    /// A misaligned prediction keeps the global gain: the standard-deviation
    /// ratio, not the noise slope least squares would fit.
    #[test]
    fn estimate_falls_back_to_the_gain_when_uncorrelated() {
        // Two unrelated hashed patterns with different contrast.
        let h = |x: usize, y: usize| -> u32 {
            let mut v = (x as u32)
                .wrapping_mul(374_761_393)
                .wrapping_add((y as u32).wrapping_mul(668_265_263));
            v = (v ^ (v >> 13)).wrapping_mul(1_274_126_177);
            v ^ (v >> 16)
        };
        let sums = sums(64, 64, |x, y| {
            let p = 30 + (h(x, y) % 60) as u16;
            let s = (20 + (h(x + 7, y + 3) % 40) * 3) as u8;
            (s, p)
        });
        let est = sums.estimate().expect("enough samples");
        assert!(est.corr < 0.5, "corr {}", est.corr);
        let n = sums.n as f64;
        let var_p = sums.spp as f64 - (sums.sp as f64).powi(2) / n;
        let var_s = sums.sss as f64 - (sums.ss as f64).powi(2) / n;
        let want = (var_s / var_p).sqrt();
        assert!((est.a - want).abs() < 0.2, "a {} want ~{want}", est.a);
        assert!(
            (est.a - 1.0).abs() > 0.5,
            "a {} must follow the contrast, not the noise slope",
            est.a
        );
    }

    /// Too few samples or a constant prediction give no estimate.
    #[test]
    fn estimate_needs_enough_varying_samples() {
        let small = sums(4, 4, |x, _| (x as u8, x as u16));
        assert!(small.estimate().is_none());
        let flat = sums(16, 16, |_, _| (100, 100));
        assert!(flat.estimate().is_none());
    }

    /// A textured reference picture with an integer pattern in luma.
    fn textured_reference(width: usize, height: usize) -> RefPicture {
        let mut pic = Picture::new(width, height);
        for y in 0..height {
            for x in 0..width {
                pic.planes[0][y * width + x] = ((x * 37 + y * 91 + x * y * 13) % 256) as u16;
            }
        }
        RefPicture::from_picture(&pic, 0)
    }

    /// SATD is zero for a perfect prediction and grows with the error.
    #[test]
    fn satd_is_zero_only_for_an_exact_prediction() {
        let source: Vec<u8> = (0..16).map(|i| (i * 11) as u8).collect();
        let exact: Vec<u16> = source.iter().map(|&s| u16::from(s)).collect();
        assert_eq!(satd_luma(&source, 4, &exact, 4, 4), 0);
        let shifted: Vec<u16> = source.iter().map(|&s| u16::from(s) + 3).collect();
        assert!(satd_luma(&source, 4, &shifted, 4, 4) > 0);
    }

    /// The full refinement recovers the half-pel shift it was given.
    #[test]
    fn full_subpel_recovers_a_half_pel_shift() {
        let block = Block::new(0, 0, 16, 16);
        let reference = textured_reference(32, 32);
        let want = Mv { x: 2, y: 2 };
        let pred = mc_predict_luma(&reference, want, block);
        let source: Vec<u8> = pred.iter().map(|&p| p as u8).collect();
        assert_eq!(
            refine_subpel_full(&reference, &source, block.w, block, Mv::ZERO),
            want
        );
    }

    /// The full refinement improves on the integer vector and stays in the
    /// quarter-pel neighbourhood it is allowed to search.
    #[test]
    fn full_subpel_improves_integer_and_stays_local() {
        let block = Block::new(4, 4, 16, 16);
        let reference = textured_reference(32, 32);
        let pred = mc_predict_luma(&reference, Mv { x: 2, y: -2 }, block);
        let source: Vec<u8> = pred.iter().map(|&p| p as u8).collect();
        let integer = Mv::ZERO;
        let got = refine_subpel_full(&reference, &source, block.w, block, integer);
        assert!(
            satd_at(&reference, &source, block.w, block, got)
                < satd_at(&reference, &source, block.w, block, integer)
        );
        assert!((got.x - integer.x).abs() <= 3 && (got.y - integer.y).abs() <= 3);
    }
}
