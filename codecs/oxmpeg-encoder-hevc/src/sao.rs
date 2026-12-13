//! Sample adaptive offset (SAO) decision for the HEVC encoder.
//!
//! SAO is signalled per CTB at the start of its slice-data syntax: up to two
//! merge flags, then per component a type (not applied / band / edge), four
//! offset magnitudes with optional signs, and either a band position or an
//! edge class (H.265 7.3.8.3). The encoder picks, for every CTB and component,
//! the parameters that minimise reconstructed-vs-source distortion plus a
//! rate penalty, and the in-loop filter (the decoder's own implementation)
//! then applies them to the output and reference picture.
//!
//! This module only gathers the distortion statistics of a CTB and proposes
//! candidate parameter sets from them; the exact CABAC cost of each
//! candidate's syntax (including merge flags) is measured by the slice-data
//! writer, which owns the arithmetic-coder state.

use oxmpeg_codec_hevc_dsp::sao::{SaoParams, SaoType};

/// Maximum `sao_offset_abs` for 8-bit samples: `(1 << (8 - 5)) - 1`.
pub const MAX_OFFSET: i32 = 7;
/// Number of sample-value bands at 8 bits: `1 << (8 - 5)`.
const BANDS: usize = 32;
/// `EDGE_IDX` from the DSP edge filter: offset slot of a `cmp` sum.
const EDGE_IDX: [usize; 5] = [1, 2, 0, 3, 4];

/// Per-CTB SAO parameters of one picture, in raster (CTB) order.
pub type SaoPlan = Vec<SaoParams>;

/// One rectangular CTB region of one component: the reconstructed samples
/// (with the whole plane for neighbour access) and the matching source area.
pub struct Region<'a> {
    pub rec: &'a [u16],
    pub rec_stride: usize,
    pub rec_width: usize,
    pub rec_height: usize,
    pub src: &'a [u8],
    pub src_stride: usize,
    pub x0: usize,
    pub y0: usize,
    pub width: usize,
    pub height: usize,
}

/// The SAO parameters chosen for one component and their distortion.
pub struct Choice {
    pub type_idx: SaoType,
    pub offset_abs: [i32; 4],
    pub offset_sign: [i32; 4],
    pub band_position: u8,
    pub eo_class: u8,
    /// Squared error of this component after filtering.
    pub dist: f64,
}

impl Choice {
    fn none(dist: f64) -> Self {
        Self {
            type_idx: SaoType::NotApplied,
            offset_abs: [0; 4],
            offset_sign: [0; 4],
            band_position: 0,
            eo_class: 0,
            dist,
        }
    }

    /// Copy this component's chosen syntax into a CTB's parameter struct.
    ///
    /// Cr's type and edge class are inferred from Cb (7.3.8.3), so they are
    /// always taken from the already-written Cb component.
    pub fn write_into(&self, params: &mut SaoParams, c_idx: usize) {
        if c_idx == 2 {
            params.type_idx[2] = params.type_idx[1];
            params.eo_class[2] = params.eo_class[1];
        } else {
            params.type_idx[c_idx] = self.type_idx;
            params.eo_class[c_idx] = self.eo_class;
        }
        params.offset_abs[c_idx] = self.offset_abs;
        params.offset_sign[c_idx] = self.offset_sign;
        params.band_position[c_idx] = self.band_position;
    }
}

/// Per-band sample counts and signed errors `src - rec` of one component.
#[derive(Clone, Default)]
pub struct BandStats {
    count: [u32; BANDS],
    sum_err: [i64; BANDS],
}

/// Per-offset-slot sample counts and signed errors of one edge class.
#[derive(Clone, Copy, Default)]
pub struct EdgeStats {
    count: [u32; 5],
    sum_err: [i64; 5],
}

/// Distortion statistics of one CTB: the unfiltered squared error per
/// component plus the per-class counts and errors every band/edge offset
/// acts on. Enough to score any parameter set without the samples.
#[derive(Clone, Default)]
pub struct CtbStats {
    base_sse: [u64; 3],
    band: [BandStats; 3],
    edge: [[EdgeStats; 4]; 3],
}

/// Distortion reduction of applying offset `v` to a class of `n` samples
/// whose signed error sums to `sum`: `2*v*sum - n*v^2`, the offset-dependent
/// part of `sum((e - v)^2)`.
fn gain(n: u32, sum: i64, v: i32) -> i64 {
    if n == 0 || v == 0 {
        return 0;
    }
    let v64 = i64::from(v);
    2 * v64 * sum - i64::from(n) * v64 * v64
}

#[inline]
fn cmp(a: i32, b: i32) -> i32 {
    i32::from(a > b) - i32::from(a < b)
}

/// Bins of the truncated-unary `sao_offset_abs` (cMax = [`MAX_OFFSET`]).
fn unary_bins(v: i32) -> f64 {
    if v >= MAX_OFFSET {
        f64::from(v)
    } else {
        f64::from(v) + 1.0
    }
}

impl Region<'_> {
    /// Reconstructed sample with the picture border replicated, matching the
    /// neighbour samples the SAO edge filter sees away from CTB edges.
    fn rec_at(&self, x: isize, y: isize) -> i32 {
        let cx = x.clamp(0, self.rec_width as isize - 1) as usize;
        let cy = y.clamp(0, self.rec_height as isize - 1) as usize;
        i32::from(self.rec[cy * self.rec_stride + cx])
    }

    fn src_at(&self, x: usize, y: usize) -> i32 {
        i32::from(self.src[(self.y0 + y) * self.src_stride + self.x0 + x])
    }

    /// Sum of squared differences of the unfiltered reconstruction.
    pub fn base_sse(&self) -> u64 {
        let mut sse = 0u64;
        for y in 0..self.height {
            for x in 0..self.width {
                let d =
                    self.src_at(x, y) - self.rec_at((self.x0 + x) as isize, (self.y0 + y) as isize);
                sse += (d * d) as u64;
            }
        }
        sse
    }

    /// Per-band sample counts and signed errors `src - rec`.
    fn band_stats(&self) -> BandStats {
        let mut stats = BandStats::default();
        for y in 0..self.height {
            for x in 0..self.width {
                let rec = self.rec_at((self.x0 + x) as isize, (self.y0 + y) as isize);
                let class = ((rec >> 3) & (BANDS as i32 - 1)) as usize;
                stats.count[class] += 1;
                stats.sum_err[class] += i64::from(self.src_at(x, y) - rec);
            }
        }
        stats
    }

    /// Per-offset-slot sample counts and signed errors for one edge class.
    fn edge_stats(&self, eo: u8) -> EdgeStats {
        let (ax, ay, bx, by): (isize, isize, isize, isize) = match eo {
            0 => (-1, 0, 1, 0),
            1 => (0, -1, 0, 1),
            2 => (-1, -1, 1, 1),
            _ => (1, -1, -1, 1),
        };
        let mut stats = EdgeStats::default();
        for y in 0..self.height {
            for x in 0..self.width {
                let cx = (self.x0 + x) as isize;
                let cy = (self.y0 + y) as isize;
                let center = self.rec_at(cx, cy);
                let a = self.rec_at(cx + ax, cy + ay);
                let b = self.rec_at(cx + bx, cy + by);
                let idx = EDGE_IDX[(2 + cmp(center, a) + cmp(center, b)) as usize];
                stats.count[idx] += 1;
                stats.sum_err[idx] += i64::from(self.src_at(x, y) - center);
            }
        }
        stats
    }
}

impl CtbStats {
    /// Squared error of the CTB after applying `params` to every component.
    pub fn distortion(&self, params: &SaoParams) -> f64 {
        let mut total = 0i64;
        for c in 0..3 {
            let base = self.base_sse[c] as i64;
            let d = match params.type_idx[c] {
                SaoType::Band => {
                    let p = usize::from(params.band_position[c]);
                    let mut g = 0;
                    for k in 0..4 {
                        let class = (p + k) & (BANDS - 1);
                        g += gain(
                            self.band[c].count[class],
                            self.band[c].sum_err[class],
                            i32::from(params.offset_val[c][k + 1]),
                        );
                    }
                    base - g
                }
                SaoType::Edge => {
                    let eo = usize::from(params.eo_class[c]);
                    let mut g = 0;
                    for j in 1..5 {
                        g += gain(
                            self.edge[c][eo].count[j],
                            self.edge[c][eo].sum_err[j],
                            i32::from(params.offset_val[c][j]),
                        );
                    }
                    base - g
                }
                _ => base,
            };
            total += d;
        }
        total as f64
    }
}

/// Gather the SAO statistics of one CTB (luma and both chroma components).
pub fn ctb_stats(luma: &Region, cb: &Region, cr: &Region) -> CtbStats {
    let mut stats = CtbStats {
        base_sse: [luma.base_sse(), cb.base_sse(), cr.base_sse()],
        ..CtbStats::default()
    };
    for (c, region) in [luma, cb, cr].into_iter().enumerate() {
        stats.band[c] = region.band_stats();
        for (eo, edge) in stats.edge[c].iter_mut().enumerate() {
            *edge = region.edge_stats(eo as u8);
        }
    }
    stats
}

/// Best band-offset candidate of one component, or `None` when no band
/// position helps.
fn band_choice(stats: &BandStats, base: u64, lambda2: f64) -> Option<Choice> {
    let mut best: Option<(f64, Choice)> = None;
    for p in 0..BANDS {
        let mut abs = [0i32; 4];
        let mut sign = [0i32; 4];
        let mut total_gain = 0i64;
        let mut bins = 5.0; // sao_band_position
        for k in 0..4 {
            let class = (p + k) & (BANDS - 1);
            let n = stats.count[class];
            if n == 0 {
                continue;
            }
            let mean = stats.sum_err[class] as f64 / f64::from(n);
            let v = (mean.round() as i32).clamp(-MAX_OFFSET, MAX_OFFSET);
            let g = gain(n, stats.sum_err[class], v);
            let b = unary_bins(v.abs()) + 1.0; // unary magnitude + sign
            if g as f64 > lambda2 * b {
                abs[k] = v.abs();
                sign[k] = i32::from(v < 0);
                total_gain += g;
                bins += b;
            }
        }
        let dist = base as f64 - total_gain as f64;
        let score = dist + lambda2 * bins;
        if best.as_ref().is_none_or(|b| score < b.0) {
            best = Some((
                score,
                Choice {
                    type_idx: SaoType::Band,
                    offset_abs: abs,
                    offset_sign: sign,
                    band_position: p as u8,
                    eo_class: 0,
                    dist,
                },
            ));
        }
    }
    best.map(|b| b.1)
}

/// Edge-offset candidate of one component for one edge class.
fn edge_choice(stats: &EdgeStats, base: u64, eo: u8, lambda2: f64) -> Choice {
    let mut abs = [0i32; 4];
    let mut total_gain = 0i64;
    for j in 1..5usize {
        let n = stats.count[j];
        if n == 0 {
            continue;
        }
        let mean = stats.sum_err[j] as f64 / f64::from(n);
        // Slots 1 and 2 carry the positive offsets, 3 and 4 the negative ones
        // (`saoOffsetVal`, H.265 7.4.9.3).
        let v = if j <= 2 {
            (mean.round() as i32).clamp(0, MAX_OFFSET)
        } else {
            (mean.round() as i32).clamp(-MAX_OFFSET, 0)
        };
        let g = gain(n, stats.sum_err[j], v);
        let b = unary_bins(v.abs());
        if g as f64 > lambda2 * b {
            abs[j - 1] = v.abs();
            total_gain += g;
        }
    }
    Choice {
        type_idx: SaoType::Edge,
        offset_abs: abs,
        offset_sign: [0; 4],
        band_position: 0,
        eo_class: eo,
        dist: base as f64 - total_gain as f64,
    }
}

/// Luma candidates of one CTB: no SAO, then the best band position and the
/// four edge classes.
pub fn luma_candidates(stats: &CtbStats, lambda2: f64) -> Vec<Choice> {
    let base = stats.base_sse[0];
    let mut out = vec![Choice::none(base as f64)];
    if let Some(band) = band_choice(&stats.band[0], base, lambda2) {
        out.push(band);
    }
    for eo in 0..4u8 {
        out.push(edge_choice(&stats.edge[0][eo as usize], base, eo, lambda2));
    }
    out
}

/// Chroma candidate pairs of one CTB: Cb and Cr share the type and edge
/// class (7.3.8.3), so they are proposed together.
pub fn chroma_candidates(stats: &CtbStats, lambda2: f64) -> Vec<(Choice, Choice)> {
    let (base_cb, base_cr) = (stats.base_sse[1], stats.base_sse[2]);
    let mut out = vec![(Choice::none(base_cb as f64), Choice::none(base_cr as f64))];
    if let (Some(band_cb), Some(band_cr)) = (
        band_choice(&stats.band[1], base_cb, lambda2),
        band_choice(&stats.band[2], base_cr, lambda2),
    ) {
        out.push((band_cb, band_cr));
    }
    for eo in 0..4u8 {
        out.push((
            edge_choice(&stats.edge[1][eo as usize], base_cb, eo, lambda2),
            edge_choice(&stats.edge[2][eo as usize], base_cr, eo, lambda2),
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(v: &[u8]) -> Vec<u16> {
        v.iter().map(|&s| u16::from(s)).collect()
    }

    fn region8<'a>(rec: &'a [u16], src: &'a [u8]) -> Region<'a> {
        Region {
            rec,
            rec_stride: 8,
            rec_width: 8,
            rec_height: 8,
            src,
            src_stride: 8,
            x0: 0,
            y0: 0,
            width: 8,
            height: 8,
        }
    }

    fn params_of(luma: &Choice, cb: &Choice, cr: &Choice) -> SaoParams {
        let mut params = SaoParams::default();
        luma.write_into(&mut params, 0);
        cb.write_into(&mut params, 1);
        cr.write_into(&mut params, 2);
        for c in 0..3 {
            params.compute_offset_vals(c, 0).unwrap();
        }
        params
    }

    #[test]
    fn unary_bins_match_truncated_unary() {
        assert_eq!(unary_bins(0), 1.0);
        assert_eq!(unary_bins(1), 2.0);
        assert_eq!(unary_bins(6), 7.0);
        assert_eq!(unary_bins(7), 7.0); // cMax: no terminating zero
    }

    /// A plane whose samples all sit in one band must choose a band offset
    /// that corrects that band, and the statistics must predict the
    /// distortion exactly.
    #[test]
    fn band_offset_lowers_distortion() {
        // rec 100 everywhere, src 104: class 100>>3 = 12, error +4.
        let rec: Vec<u16> = vec![100; 8 * 8];
        let src = vec![104u8; 8 * 8];
        let region = region8(&rec, &src);
        let stats = ctb_stats(&region, &region, &region);
        let cands = luma_candidates(&stats, 1.0);
        let best = cands
            .iter()
            .min_by(|a, b| a.dist.total_cmp(&b.dist))
            .unwrap();
        assert_eq!(best.type_idx, SaoType::Band);
        let k = (12 - i32::from(best.band_position)).rem_euclid(BANDS as i32) as usize;
        assert!(k < 4, "class 12 is in the chosen band");
        assert_eq!(best.offset_abs[k], 4);
        assert_eq!(best.offset_sign[k], 0);
        // Predicted distortion equals the directly filtered squared error of
        // every component (the chroma planes here are copies of the luma one,
        // left unfiltered).
        let params = params_of(best, &Choice::none(0.0), &Choice::none(0.0));
        let mut sse = 0i64;
        for y in 0..8 {
            for x in 0..8 {
                let v = i32::from(rec[y * 8 + x]) + i32::from(params.offset_val[0][k + 1]);
                let d = i32::from(src[y * 8 + x]) - v;
                sse += i64::from(d * d);
            }
        }
        let chroma = 2 * region.base_sse() as i64;
        assert_eq!(stats.distortion(&params), (sse + chroma) as f64);
    }

    /// A checkerboard error: bright samples are local maxima and dark ones
    /// local minima, so the edge class with both a positive and a negative
    /// offset lowers distortion. The two values sit far apart in the sample
    /// range, so no single band window can correct both.
    #[test]
    fn edge_offset_lowers_distortion() {
        let mut rec = Vec::new();
        let mut src = Vec::new();
        for y in 0..8 {
            for x in 0..8 {
                rec.push(if (x + y) % 2 == 0 { 30u16 } else { 220 });
                src.push(125u8);
            }
        }
        let rec = rec;
        let region = region8(&rec, &src);
        let stats = ctb_stats(&region, &region, &region);
        let cands = luma_candidates(&stats, 1.0);
        let best = cands
            .iter()
            .min_by(|a, b| a.dist.total_cmp(&b.dist))
            .unwrap();
        assert_eq!(best.type_idx, SaoType::Edge);
        assert_eq!(best.offset_abs[0], MAX_OFFSET); // dark samples pushed up
        assert_eq!(best.offset_abs[3], MAX_OFFSET); // bright samples pushed down
    }

    /// With no error there is nothing to gain: no SAO offsets are proposed.
    #[test]
    fn flat_region_has_no_gain() {
        let rec = rec(&[128; 16 * 16]);
        let src = vec![128u8; 16 * 16];
        let region = region8(&rec, &src);
        let stats = ctb_stats(&region, &region, &region);
        let params = params_of(&Choice::none(0.0), &Choice::none(0.0), &Choice::none(0.0));
        assert_eq!(stats.distortion(&params), 0.0);
        for c in luma_candidates(&stats, 10.0) {
            assert_eq!(c.offset_abs, [0; 4]);
        }
    }

    /// Chroma shares one type: Cr always inherits Cb's type and edge class.
    #[test]
    fn chroma_shares_type() {
        let rec_cb: Vec<u16> = vec![100; 8 * 8];
        let rec_cr: Vec<u16> = vec![100; 8 * 8];
        let src_cb = vec![104u8; 8 * 8];
        let src_cr = vec![96u8; 8 * 8];
        let cb = region8(&rec_cb, &src_cb);
        let cr = region8(&rec_cr, &src_cr);
        let stats = ctb_stats(&cb, &cb, &cr);
        for (cb_choice, cr_choice) in chroma_candidates(&stats, 1.0) {
            assert_eq!(cb_choice.type_idx, cr_choice.type_idx);
            assert_eq!(cb_choice.eo_class, cr_choice.eo_class);
            let mut params = SaoParams::default();
            cb_choice.write_into(&mut params, 1);
            cr_choice.write_into(&mut params, 2);
            assert_eq!(params.type_idx[1], params.type_idx[2]);
            assert_eq!(params.eo_class[1], params.eo_class[2]);
        }
    }

    /// Slot 2 of an edge class carries a positive offset (H.265 7.4.9.3): a
    /// class whose samples are all a bit below the source must get a positive
    /// offset there, never a negative one.
    #[test]
    fn edge_slot_two_is_positive() {
        // Every sample is a local minimum along the horizontal axis with one
        // neighbour equal and the other larger: cmp sum = -1 -> slot 2.
        let mut rec = Vec::new();
        let src = vec![110u8; 8 * 8];
        for _ in 0..8 {
            for x in 0..8 {
                rec.push(if x == 0 { 100u16 } else { 100 + x as u16 });
            }
        }
        let region = region8(&rec, &src);
        let stats = ctb_stats(&region, &region, &region);
        let e = edge_choice(&stats.edge[0][0], 0, 0, 0.0);
        assert_eq!(e.offset_abs[1], 7, "slot 2 pushed up by the mean error");
    }
}
