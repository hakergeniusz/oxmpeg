//! Sample adaptive offset (SAO) decision for the HEVC encoder.
//!
//! SAO is signalled per CTB at the start of its slice-data syntax: up to two
//! merge flags, then per component a type (not applied / band / edge), four
//! offset magnitudes with optional signs, and either a band position or an
//! edge class (H.265 7.3.8.3). The encoder picks, for every CTB and component,
//! the parameters that minimise reconstructed-vs-source distortion plus a
//! rate penalty, and the in-loop filter (the decoder's own implementation)
//! then applies them to the output and reference picture.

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

/// The SAO parameters chosen for one component and their RD cost.
pub struct Choice {
    pub type_idx: SaoType,
    pub offset_abs: [i32; 4],
    pub offset_sign: [i32; 4],
    pub band_position: u8,
    pub eo_class: u8,
    /// Distortion after filtering plus `lambda2` times this component's bins
    /// (the shared type / edge-class bins are added by the caller).
    cost: f64,
}

impl Choice {
    fn none(cost: f64) -> Self {
        Self {
            type_idx: SaoType::NotApplied,
            offset_abs: [0; 4],
            offset_sign: [0; 4],
            band_position: 0,
            eo_class: 0,
            cost,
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
    fn band_stats(&self) -> ([u32; BANDS], [i64; BANDS]) {
        let mut count = [0u32; BANDS];
        let mut sum_err = [0i64; BANDS];
        for y in 0..self.height {
            for x in 0..self.width {
                let rec = self.rec_at((self.x0 + x) as isize, (self.y0 + y) as isize);
                let class = ((rec >> 3) & (BANDS as i32 - 1)) as usize;
                count[class] += 1;
                sum_err[class] += i64::from(self.src_at(x, y) - rec);
            }
        }
        (count, sum_err)
    }

    /// Best band-offset candidate, or `None` when no band position helps.
    fn best_band(&self, lambda2: f64) -> Option<Choice> {
        let base = self.base_sse() as f64;
        let (count, sum_err) = self.band_stats();
        let mut best: Option<Choice> = None;
        for p in 0..BANDS {
            let mut abs = [0i32; 4];
            let mut sign = [0i32; 4];
            let mut gain = 0.0;
            let mut bins = 5.0; // sao_band_position
            for k in 0..4 {
                let c = (p + k) & (BANDS - 1);
                let n = count[c];
                if n == 0 {
                    continue;
                }
                let mean = sum_err[c] as f64 / n as f64;
                let v = (mean.round() as i32).clamp(-MAX_OFFSET, MAX_OFFSET);
                if v == 0 {
                    continue;
                }
                let g = 2.0 * v as f64 * sum_err[c] as f64 - n as f64 * f64::from(v * v);
                let b = unary_bins(v.abs()) + 1.0; // unary magnitude + sign
                if g > lambda2 * b {
                    abs[k] = v.abs();
                    sign[k] = i32::from(v < 0);
                    gain += g;
                    bins += b;
                }
            }
            let cost = base - gain + lambda2 * bins;
            if best.as_ref().is_none_or(|c| cost < c.cost) {
                best = Some(Choice {
                    type_idx: SaoType::Band,
                    offset_abs: abs,
                    offset_sign: sign,
                    band_position: p as u8,
                    eo_class: 0,
                    cost,
                });
            }
        }
        best
    }

    /// Per-edge-category sample counts and signed errors for one edge class.
    fn edge_stats(&self, eo: u8) -> ([u32; 5], [i64; 5]) {
        let (ax, ay, bx, by): (isize, isize, isize, isize) = match eo {
            0 => (-1, 0, 1, 0),
            1 => (0, -1, 0, 1),
            2 => (-1, -1, 1, 1),
            _ => (1, -1, -1, 1),
        };
        let mut count = [0u32; 5];
        let mut sum_err = [0i64; 5];
        for y in 0..self.height {
            for x in 0..self.width {
                let cx = (self.x0 + x) as isize;
                let cy = (self.y0 + y) as isize;
                let center = self.rec_at(cx, cy);
                let a = self.rec_at(cx + ax, cy + ay);
                let b = self.rec_at(cx + bx, cy + by);
                let idx = EDGE_IDX[(2 + cmp(center, a) + cmp(center, b)) as usize];
                count[idx] += 1;
                sum_err[idx] += i64::from(self.src_at(x, y) - center);
            }
        }
        (count, sum_err)
    }

    /// Edge-offset candidate for one edge class.
    fn edge(&self, eo: u8, lambda2: f64) -> Choice {
        let base = self.base_sse() as f64;
        let (count, sum_err) = self.edge_stats(eo);
        let mut abs = [0i32; 4];
        let mut gain = 0.0;
        let mut bins = 0.0;
        for j in 1..5usize {
            let n = count[j];
            if n == 0 {
                continue;
            }
            let mean = sum_err[j] as f64 / n as f64;
            // Slot 1 is the positive offset; slots 2..4 are negative.
            let v = if j == 1 {
                (mean.round() as i32).clamp(0, MAX_OFFSET)
            } else {
                (mean.round() as i32).clamp(-MAX_OFFSET, 0)
            };
            if v == 0 {
                continue;
            }
            let g = 2.0 * v as f64 * sum_err[j] as f64 - n as f64 * f64::from(v * v);
            let b = unary_bins(v.abs());
            if g > lambda2 * b {
                abs[j - 1] = v.abs();
                gain += g;
                bins += b;
            }
        }
        Choice {
            type_idx: SaoType::Edge,
            offset_abs: abs,
            offset_sign: [0; 4],
            band_position: 0,
            eo_class: eo,
            cost: base - gain + lambda2 * bins,
        }
    }
}

/// Choose the luma SAO parameters of one CTB. Adds the two `sao_type_idx`
/// bins (one context bin, one bypass) that luma writes for itself.
pub fn decide_luma(region: &Region, lambda2: f64) -> Choice {
    let mut best = Choice::none(region.base_sse() as f64);
    if let Some(band) = region.best_band(lambda2)
        && band.cost + lambda2 * 2.0 < best.cost
    {
        best = band;
    }
    for eo in 0..4u8 {
        let edge = region.edge(eo, lambda2);
        if edge.cost + lambda2 * 4.0 < best.cost {
            best = edge;
        }
    }
    best
}

/// Choose the chroma SAO parameters of one CTB jointly: Cb and Cr share the
/// type, and an edge class, while offsets and band positions are signalled
/// per component.
pub fn decide_chroma(cb: &Region, cr: &Region, lambda2: f64) -> (Choice, Choice) {
    let mut best_cost = cb.base_sse() as f64 + cr.base_sse() as f64;
    let mut best = (Choice::none(0.0), Choice::none(0.0));
    if let (Some(band_cb), Some(band_cr)) = (cb.best_band(lambda2), cr.best_band(lambda2)) {
        // Only Cb writes the sao_type_idx bins.
        let cost = band_cb.cost + band_cr.cost + lambda2 * 2.0;
        if cost < best_cost {
            best_cost = cost;
            best = (band_cb, band_cr);
        }
    }
    for eo in 0..4u8 {
        let edge_cb = cb.edge(eo, lambda2);
        let edge_cr = cr.edge(eo, lambda2);
        // Only Cb writes the sao_type_idx and sao_eo_class bins.
        let cost = edge_cb.cost + edge_cr.cost + lambda2 * 4.0;
        if cost < best_cost {
            best_cost = cost;
            best = (edge_cb, edge_cr);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(v: &[u8]) -> Vec<u16> {
        v.iter().map(|&s| u16::from(s)).collect()
    }

    #[test]
    fn unary_bins_match_truncated_unary() {
        assert_eq!(unary_bins(0), 1.0);
        assert_eq!(unary_bins(1), 2.0);
        assert_eq!(unary_bins(6), 7.0);
        assert_eq!(unary_bins(7), 7.0); // cMax: no terminating zero
    }

    /// A plane whose samples all sit in one band must choose a band offset
    /// that corrects that band (the position can start anywhere in the run of
    /// empty bands before it).
    #[test]
    fn band_offset_lowers_distortion() {
        // rec 100 everywhere, src 104: class 100>>3 = 12, error +4.
        let rec: Vec<u16> = vec![100; 8 * 8];
        let src = vec![104u8; 8 * 8];
        let region = Region {
            rec: &rec,
            rec_stride: 8,
            rec_width: 8,
            rec_height: 8,
            src: &src,
            src_stride: 8,
            x0: 0,
            y0: 0,
            width: 8,
            height: 8,
        };
        let c = decide_luma(&region, 1.0);
        assert_eq!(c.type_idx, SaoType::Band);
        let k = (12 - i32::from(c.band_position)).rem_euclid(BANDS as i32) as usize;
        assert!(k < 4, "class 12 is in the chosen band");
        assert_eq!(c.offset_abs[k], 4);
        assert_eq!(c.offset_sign[k], 0);
        assert!(c.cost < region.base_sse() as f64);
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
        let region = Region {
            rec: &rec,
            rec_stride: 8,
            rec_width: 8,
            rec_height: 8,
            src: &src,
            src_stride: 8,
            x0: 0,
            y0: 0,
            width: 8,
            height: 8,
        };
        let c = decide_luma(&region, 1.0);
        assert_eq!(c.type_idx, SaoType::Edge);
        assert_eq!(c.offset_abs[0], MAX_OFFSET); // dark samples pushed up
        assert_eq!(c.offset_abs[3], MAX_OFFSET); // bright samples pushed down
        assert!(c.cost < region.base_sse() as f64);
    }

    /// With no error there is nothing to gain: no SAO is chosen.
    #[test]
    fn flat_region_chooses_none() {
        let rec = rec(&[128; 16 * 16]);
        let src = vec![128u8; 16 * 16];
        let region = Region {
            rec: &rec,
            rec_stride: 16,
            rec_width: 16,
            rec_height: 16,
            src: &src,
            src_stride: 16,
            x0: 0,
            y0: 0,
            width: 16,
            height: 16,
        };
        let c = decide_luma(&region, 10.0);
        assert_eq!(c.type_idx, SaoType::NotApplied);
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

    /// Chroma shares one type: Cr always inherits Cb's type and edge class.
    #[test]
    fn chroma_shares_type() {
        let rec_cb: Vec<u16> = vec![100; 8 * 8];
        let rec_cr: Vec<u16> = vec![100; 8 * 8];
        let src_cb = vec![104u8; 8 * 8];
        let src_cr = vec![96u8; 8 * 8];
        let (cb, cr) = decide_chroma(&region8(&rec_cb, &src_cb), &region8(&rec_cr, &src_cr), 1.0);
        assert_eq!(cb.type_idx, cr.type_idx);
        assert_eq!(cb.eo_class, cr.eo_class);
        let mut params = SaoParams::default();
        cb.write_into(&mut params, 1);
        cr.write_into(&mut params, 2);
        assert_eq!(params.type_idx[1], params.type_idx[2]);
        assert_eq!(params.eo_class[1], params.eo_class[2]);
    }
}
