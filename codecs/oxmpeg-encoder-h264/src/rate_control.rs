//! Bitrate-based rate control for the H.264 encoder.
//!
//! VBV-lite model with per-picture-type allocation: a picture's share of
//! the frame budget is `PICTURE_WEIGHT` times the average picture of the
//! current B-frame mix, so I pictures may spend the most, B pictures the
//! least. The QP handed out for a picture is the anchor QP shifted by
//! `-6 * log2(share)` (bits scale as `2^(-qp/6)`), and the size fed back is
//! normalized to the average picture, so the anchor tracks the target
//! regardless of which picture type just finished:
//!
//! ```text
//! qp += clamp(K * log2(ema_normalized_bits / target_bits_per_frame), -6, +6)
//! ```
//!
//! clamped to 0..=51, with K = 3. Integral action drives the long-run
//! average onto the target without assuming a particular rate-vs-QP slope
//! for the content; the per-step clamp keeps one outlier (typically the
//! first IDR) from jumping the QP. The first picture uses the `qp` option
//! (the base QP); there is no measurement yet. With no target bitrate the
//! controller is absent and QP stays fixed at the base value.
//!
//! Two-pass VBR (`two_pass = 1`, still requiring a target bitrate) replaces
//! that feedback with a plan: a first pass codes the whole sequence at the
//! base QP and records each picture's size as its complexity; the second
//! pass allocates the sequence budget as `complexity^alpha` and derives each
//! picture's QP from the pass-1 rate curve (see [`TwoPassPlan`]). The
//! remaining-budget rescale keeps the total on target without the one-pass
//! loop's per-picture oscillation.

use oxmpeg_codec::encoder::EncoderBuilder;
use oxmpeg_core::error::{Error, Result};

/// Gain of the log-domain integral QP correction (see module docs).
pub const RC_GAIN: f64 = 3.0;
/// Largest QP change rate control may apply after one picture.
pub const MAX_QP_STEP: f64 = 6.0;
/// Weight of the newest picture in the moving average of picture sizes.
pub const EMA_ALPHA: f64 = 0.25;
/// Assumed frame rate when neither an option nor a usable time base says so.
pub const DEFAULT_FPS: f64 = 25.0;
/// Exponent of the two-pass complexity-to-bits curve: a picture twice as hard
/// as another gets `2^TWO_PASS_ALPHA` times its bits, so quality is smoothed
/// rather than held constant.
pub const TWO_PASS_ALPHA: f64 = 0.6;
/// Largest QP offset a picture's bit share may ask for relative to the
/// anchor, so one outlier picture cannot saturate the H.264 QP range.
pub const TWO_PASS_MAX_QP_OFFSET: f64 = 12.0;
/// Bounds of a two-pass picture target as a multiple of the average picture,
/// before the allocation is renormalized.
pub const TWO_PASS_MIN_SHARE: f64 = 0.1;
pub const TWO_PASS_MAX_SHARE: f64 = 5.0;
/// Bounds of the remaining-budget rescale applied to a two-pass picture
/// target, so one outlier cannot starve or blow up the rest of the sequence.
pub const TWO_PASS_MIN_SCALE: f64 = 0.25;
pub const TWO_PASS_MAX_SCALE: f64 = 4.0;
/// Floor of a two-pass picture target, in bits, to keep `log2(c / t)` finite.
pub const TWO_PASS_MIN_TARGET: f64 = 100.0;

/// Which picture type one coded picture is, for the bit allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PictureKind {
    I,
    P,
    B,
}

/// Relative bit cost of one picture type (I, P, B), before normalization
/// by the mix average. Reference pictures carry the quality forward, B
/// pictures only themselves, so they get the smallest share.
pub const PICTURE_WEIGHT: [f64; 3] = [1.5, 1.0, 0.6];

impl PictureKind {
    fn index(self) -> usize {
        match self {
            PictureKind::I => 0,
            PictureKind::P => 1,
            PictureKind::B => 2,
        }
    }
}

/// Parse a frame-rate option value: `30`, `29.97` or `30000/1001`.
pub fn parse_fps(value: &str) -> Result<f64> {
    let value = value.trim();
    let fps = match value.split_once('/') {
        Some((num, den)) => {
            let num: f64 = num.trim().parse().map_err(|_| Error::InvalidArgument)?;
            let den: f64 = den.trim().parse().map_err(|_| Error::InvalidArgument)?;
            if den == 0.0 {
                return Err(Error::InvalidArgument);
            }
            num / den
        }
        None => value.parse().map_err(|_| Error::InvalidArgument)?,
    };
    if !fps.is_finite() || fps <= 0.0 {
        return Err(Error::InvalidArgument);
    }
    Ok(fps)
}

/// Resolve the target bitrate (bits/s): `EncoderBuilder::bit_rate` wins,
/// then the `bitrate` / `target_bitrate` codec options.
pub fn resolve_bitrate(builder: &EncoderBuilder) -> Result<Option<u64>> {
    if builder.bit_rate < 0 {
        return Err(Error::InvalidArgument);
    }
    if builder.bit_rate > 0 {
        return Ok(Some(builder.bit_rate as u64));
    }
    for key in ["bitrate", "target_bitrate"] {
        if let Some(raw) = builder.options.get(key) {
            let bps: i64 = raw.parse().map_err(|_| Error::InvalidArgument)?;
            if bps <= 0 {
                return Err(Error::InvalidArgument);
            }
            return Ok(Some(bps as u64));
        }
    }
    Ok(None)
}

/// Resolve the frame rate (fps): `framerate` / `fps` option first, then a
/// `1/N` builder time base with N <= 480 (the raw-input convention), then
/// [`DEFAULT_FPS`]. A stream time base such as 1/90000 is not a frame rate,
/// so it falls through to the default instead of targeting ~0 bits/frame.
pub fn resolve_fps(builder: &EncoderBuilder) -> Result<f64> {
    for key in ["framerate", "fps"] {
        if let Some(raw) = builder.options.get(key) {
            return parse_fps(raw);
        }
    }
    let tb = builder.time_base;
    if tb.num == 1 && (1..=480).contains(&tb.den) {
        return Ok(f64::from(tb.den));
    }
    Ok(DEFAULT_FPS)
}

/// Per-session rate controller; see the module docs for the model.
#[derive(Debug, Clone)]
pub struct RateControl {
    target_bits_per_frame: f64,
    /// Weight of one average picture in the current B-frame mix: the
    /// weighted mean of a P picture and its B pictures.
    mix_weight: f64,
    /// QP state before rounding, integral in the log-domain error.
    current_qp: f64,
    ema_bits: Option<f64>,
    frames: u64,
    total_bits: u64,
    /// Two-pass plan and its running state, when a first pass planned the
    /// allocation; `None` keeps the one-pass model.
    two_pass: Option<TwoPassPlan>,
}

/// State of the second pass of two-pass VBR.
///
/// Each picture's QP comes from a rate model anchored at the first pass:
/// a picture the first pass coded at `analysis_qp` in `c` bits is coded in
/// `t` bits at `analysis_qp + 6 * log2(c / t)` (size scales as
/// `2^(-qp/6)`). The target `t` is the planned allocation rescaled by the
/// remaining budget, so an overspending picture is paid back by the rest of
/// the sequence instead of being chased by a global QP average.
#[derive(Debug, Clone)]
struct TwoPassPlan {
    /// Pass-1 picture sizes at `analysis_qp`: each picture's complexity.
    complexity: Vec<u64>,
    /// Planned bit target of each picture; sums to `total_target`.
    targets: Vec<f64>,
    /// QP the first pass measured the complexity at.
    analysis_qp: u8,
    /// Bits the plan may spend over the whole sequence.
    total_target: f64,
    /// Bits spent by coded pictures so far.
    spent: f64,
    /// Planned bits of the pictures coded so far.
    planned_spent: f64,
}

impl TwoPassPlan {
    /// Effective target of the picture at `index`: its planned share
    /// rescaled to spend exactly the remaining budget over the remaining
    /// plan. `None` past the end of the plan.
    fn effective_target(&self, index: u32) -> Option<f64> {
        let &planned = self.targets.get(index as usize)?;
        let remaining_budget = self.total_target - self.spent;
        let remaining_plan = self.total_target - self.planned_spent;
        let scale = if remaining_plan > 0.0 {
            (remaining_budget / remaining_plan).clamp(TWO_PASS_MIN_SCALE, TWO_PASS_MAX_SCALE)
        } else {
            1.0
        };
        Some((planned * scale).max(TWO_PASS_MIN_TARGET))
    }
}

impl RateControl {
    /// `bframes` is the number of B pictures between references; it sets
    /// the average picture weight the per-type shares are normalized by.
    pub fn new(bitrate_bps: u64, fps: f64, base_qp: u8, bframes: u32) -> Self {
        let mix_weight =
            (PICTURE_WEIGHT[1] + f64::from(bframes) * PICTURE_WEIGHT[2]) / f64::from(bframes + 1);
        let target_bits_per_frame = bitrate_bps as f64 / fps;
        Self {
            target_bits_per_frame,
            mix_weight,
            current_qp: f64::from(base_qp),
            ema_bits: None,
            frames: 0,
            total_bits: 0,
            two_pass: None,
        }
    }

    /// Pass-2 controller for two-pass VBR: the first pass coded the whole
    /// sequence at `analysis_qp` and recorded each picture's size, which
    /// allocates the second pass's bits.
    ///
    /// A picture of pass-1 size `c` gets a share of the total budget
    /// proportional to `c^alpha` (see [`TWO_PASS_ALPHA`]), clamped to
    /// [`TWO_PASS_MIN_SHARE`]..[`TWO_PASS_MAX_SHARE`] of the average picture
    /// and renormalized to the exact total. The second pass derives each
    /// picture's QP from the pass-1 rate curve and the remaining budget (see
    /// [`TwoPassPlan`]), so the total converges on the sequence budget
    /// without the one-pass controller's per-picture oscillation.
    pub fn two_pass(
        bitrate_bps: u64,
        fps: f64,
        base_qp: u8,
        bframes: u32,
        pass_one_bits: &[u64],
        alpha: f64,
    ) -> Self {
        let mut rc = Self::new(bitrate_bps, fps, base_qp, bframes);
        if pass_one_bits.is_empty() {
            return rc;
        }
        let average = rc.target_bits_per_frame;
        let total_target = average * pass_one_bits.len() as f64;
        let min_target = average * TWO_PASS_MIN_SHARE;
        let max_target = average * TWO_PASS_MAX_SHARE;
        let weights: Vec<f64> = pass_one_bits
            .iter()
            .map(|&bits| (bits.max(1) as f64).powf(alpha))
            .collect();
        let weight_sum: f64 = weights.iter().sum();
        let mut targets: Vec<f64> = weights
            .iter()
            .map(|w| (total_target * w / weight_sum).clamp(min_target, max_target))
            .collect();
        // Clamping moved the total; renormalize so the plan spends exactly
        // the sequence budget.
        let clamped_sum: f64 = targets.iter().sum();
        if clamped_sum > 0.0 {
            let scale = total_target / clamped_sum;
            for t in &mut targets {
                *t *= scale;
            }
        }
        rc.two_pass = Some(TwoPassPlan {
            complexity: pass_one_bits.to_vec(),
            targets,
            analysis_qp: base_qp,
            total_target,
            spent: 0.0,
            planned_spent: 0.0,
        });
        rc
    }

    /// Whether a first pass planned this controller's allocation.
    pub fn is_two_pass(&self) -> bool {
        self.two_pass.is_some()
    }

    /// Bit target of one picture of `kind` at plan index `index` (display
    /// order): the planned target under two-pass control, else its share of
    /// the frame budget.
    pub fn picture_target(&self, kind: PictureKind, index: u32) -> f64 {
        if let Some(plan) = &self.two_pass
            && let Some(target) = plan.effective_target(index)
        {
            return target;
        }
        self.target_bits_per_frame * PICTURE_WEIGHT[kind.index()] / self.mix_weight
    }

    /// QP for the next picture of `kind` at plan index `index`: the rate
    /// model QP under two-pass control, else the anchor shifted by the
    /// picture's bit share.
    pub fn qp_for_picture(&self, kind: PictureKind, index: u32) -> u8 {
        if let Some(plan) = &self.two_pass
            && let Some(target) = plan.effective_target(index)
        {
            let complexity = plan.complexity[index as usize].max(1) as f64;
            let qp = f64::from(plan.analysis_qp) + 6.0 * (complexity / target).log2();
            return qp.round().clamp(0.0, 51.0) as u8;
        }
        let target = self.picture_target(kind, index);
        let offset = (-6.0 * (target / self.target_bits_per_frame).log2())
            .clamp(-TWO_PASS_MAX_QP_OFFSET, TWO_PASS_MAX_QP_OFFSET);
        (self.current_qp + offset).round().clamp(0.0, 51.0) as u8
    }

    /// QP for the next picture, assuming an average (P) picture.
    pub fn qp_for_next(&self) -> u8 {
        self.qp_for_picture(PictureKind::P, 0)
    }

    /// Record one coded picture of `bits` bits and adjust the anchor QP.
    pub fn record(&mut self, bits: u64) {
        self.record_picture(bits, PictureKind::P, 0);
    }

    /// Record one coded picture of `kind` of `bits` bits at plan index
    /// `index` and adjust the anchor QP: the size is normalized to an
    /// average picture first, so a cheap B picture does not drag the whole
    /// stream's QP down.
    pub fn record_picture(&mut self, bits: u64, kind: PictureKind, index: u32) {
        if let Some(plan) = &mut self.two_pass
            && let Some(&planned) = plan.targets.get(index as usize)
        {
            plan.spent += bits as f64;
            plan.planned_spent += planned;
            self.frames += 1;
            self.total_bits += bits;
            return;
        }
        let target = self.picture_target(kind, index);
        let normalized = bits as f64 * self.target_bits_per_frame / target.max(1.0);
        let ema = match self.ema_bits {
            None => normalized,
            Some(ema) => EMA_ALPHA * normalized + (1.0 - EMA_ALPHA) * ema,
        };
        self.ema_bits = Some(ema);
        let delta = (RC_GAIN * (ema.max(1.0) / self.target_bits_per_frame).log2())
            .clamp(-MAX_QP_STEP, MAX_QP_STEP);
        self.current_qp = (self.current_qp + delta).clamp(0.0, 51.0);
        self.frames += 1;
        self.total_bits += bits;
    }

    /// Pictures recorded so far.
    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// Mean achieved bitrate over the pictures recorded so far, in bits/s.
    /// `None` before the first picture.
    pub fn achieved_bitrate(&self, fps: f64) -> Option<f64> {
        if self.frames == 0 {
            None
        } else {
            Some(self.total_bits as f64 * fps / self.frames as f64)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_core::codec_id::CodecId;
    use oxmpeg_core::media_type::MediaType;

    #[test]
    fn first_picture_uses_base_qp() {
        let rc = RateControl::new(100_000, 25.0, 26, 0);
        assert_eq!(rc.qp_for_next(), 26);
    }

    #[test]
    fn overspending_raises_qp_and_underspending_lowers_it() {
        // Target 4000 bits/frame. A 16000-bit moving average is 4x target:
        // delta = 3 * log2(4) = +6 QP (the per-step clamp bound).
        let mut rc = RateControl::new(100_000, 25.0, 26, 0);
        rc.record(16_000);
        assert_eq!(rc.qp_for_next(), 32);
        // A 1000-bit average is 1/4 target: delta = -6 QP.
        let mut rc = RateControl::new(100_000, 25.0, 26, 0);
        rc.record(1_000);
        assert_eq!(rc.qp_for_next(), 20);
    }

    #[test]
    fn adjustments_accumulate_integrally() {
        // Two consecutive 4x-target pictures move QP by 6 each time.
        let mut rc = RateControl::new(100_000, 25.0, 26, 0);
        rc.record(16_000);
        rc.record(16_000);
        assert_eq!(rc.qp_for_next(), 38);
    }

    #[test]
    fn on_target_keeps_qp() {
        let mut rc = RateControl::new(100_000, 25.0, 30, 0);
        rc.record(4_000);
        assert_eq!(rc.qp_for_next(), 30);
    }

    #[test]
    fn qp_is_clamped_to_the_h264_range() {
        let mut rc = RateControl::new(100_000, 25.0, 26, 0);
        rc.record(1_000_000_000);
        assert_eq!(rc.qp_for_next(), 32); // One clamped step first.
        for _ in 0..10 {
            rc.record(1_000_000_000);
        }
        assert_eq!(rc.qp_for_next(), 51);
        let mut rc = RateControl::new(100_000, 25.0, 26, 0);
        rc.record(1);
        for _ in 0..10 {
            rc.record(1);
        }
        assert_eq!(rc.qp_for_next(), 0);
    }

    #[test]
    fn moving_average_decays_an_idr_spike() {
        let mut rc = RateControl::new(100_000, 25.0, 26, 0);
        rc.record(40_000); // IDR spike: 10x target.
        let after_spike = rc.qp_for_next();
        assert!(after_spike > 26);
        for _ in 0..40 {
            rc.record(4_000); // Steady on-target pictures.
        }
        // The error decays to zero, so the QP stops moving (integral
        // action holds the correction), instead of staying pinned high.
        let settled = rc.qp_for_next();
        for _ in 0..10 {
            rc.record(4_000);
        }
        assert_eq!(rc.qp_for_next(), settled);
        assert_eq!(rc.frames(), 51);
    }

    #[test]
    fn picture_types_get_proportional_shares() {
        // With two B pictures per anchor, B pictures get the highest QP
        // (smallest share), I pictures the lowest.
        let rc = RateControl::new(100_000, 25.0, 26, 2);
        let i = rc.qp_for_picture(PictureKind::I, 0);
        let p = rc.qp_for_picture(PictureKind::P, 0);
        let b = rc.qp_for_picture(PictureKind::B, 0);
        assert!(i < p && p < b, "I {i} P {p} B {b}");
        // One P and its two B pictures spend exactly three frame targets.
        let mix = (rc.picture_target(PictureKind::P, 0)
            + 2.0 * rc.picture_target(PictureKind::B, 0))
            / 3.0;
        assert!((mix - rc.target_bits_per_frame).abs() < 1e-9);
    }

    #[test]
    fn b_picture_sizes_are_normalized_before_the_update() {
        // The same raw size is a bigger overspend for a B picture (smaller
        // budget), so it raises the anchor more than a P picture would.
        let mut p = RateControl::new(100_000, 25.0, 26, 2);
        p.record_picture(16_000, PictureKind::P, 0);
        let mut b = RateControl::new(100_000, 25.0, 26, 2);
        b.record_picture(16_000, PictureKind::B, 0);
        assert!(b.current_qp > p.current_qp);
    }

    #[test]
    fn two_pass_plan_spends_the_sequence_budget() {
        let bits = [40_000, 4_000, 4_000, 8_000, 2_000];
        let rc = RateControl::two_pass(100_000, 25.0, 26, 0, &bits, TWO_PASS_ALPHA);
        assert!(rc.is_two_pass());
        let total: f64 = (0..bits.len() as u32)
            .map(|i| rc.picture_target(PictureKind::P, i))
            .sum();
        let expected = 4_000.0 * bits.len() as f64;
        assert!(
            (total - expected).abs() < 1e-6 * expected,
            "{total} vs {expected}"
        );
    }

    #[test]
    fn two_pass_gives_harder_pictures_more_bits() {
        let bits = [2_000, 20_000];
        let rc = RateControl::two_pass(100_000, 25.0, 26, 0, &bits, TWO_PASS_ALPHA);
        assert!(rc.picture_target(PictureKind::P, 1) > rc.picture_target(PictureKind::P, 0));
    }

    #[test]
    fn two_pass_alpha_one_is_constant_quality() {
        // alpha = 1 allocates bits in proportion to complexity, which the
        // rate model codes at one QP for every picture.
        let bits = [2_000, 8_000, 20_000, 1_000];
        let rc = RateControl::two_pass(100_000, 25.0, 26, 0, &bits, 1.0);
        let q0 = rc.qp_for_picture(PictureKind::P, 0);
        for i in 1..bits.len() as u32 {
            assert_eq!(rc.qp_for_picture(PictureKind::P, i), q0, "picture {i}");
        }
    }

    #[test]
    fn two_pass_qp_follows_the_rate_model() {
        // Every picture measured 16000 bits but is planned 4000: 4x too
        // many bits is 6 * log2(4) = 12 QP above the analysis QP.
        let bits = [16_000u64; 2];
        let rc = RateControl::two_pass(100_000, 25.0, 26, 0, &bits, 1.0);
        assert_eq!(rc.qp_for_picture(PictureKind::P, 0), 38);
    }

    #[test]
    fn two_pass_spend_pulls_later_targets_down() {
        let bits = [4_000u64; 4];
        let mut rc = RateControl::two_pass(100_000, 25.0, 26, 0, &bits, 0.6);
        let before = rc.picture_target(PictureKind::P, 1);
        rc.record_picture(12_000, PictureKind::P, 0);
        let after = rc.picture_target(PictureKind::P, 1);
        assert!(after < before);
        // Only the unspent budget remains for the last three pictures.
        let total: f64 = (1..4).map(|i| rc.picture_target(PictureKind::P, i)).sum();
        assert!((total - 4_000.0).abs() < 1e-6, "{total}");
    }

    #[test]
    fn two_pass_extreme_shares_stay_bounded() {
        let bits = [1, 1_000_000];
        let rc = RateControl::two_pass(100_000, 25.0, 26, 0, &bits, TWO_PASS_ALPHA);
        let trivial = rc.picture_target(PictureKind::P, 0);
        let hard = rc.picture_target(PictureKind::P, 1);
        // The trivial picture never gets more than the average, and the
        // hard one gets far more, without saturating the QP range alone.
        assert!(
            trivial < 4_000.0 && hard > trivial * 10.0,
            "{trivial} {hard}"
        );
        assert!(hard <= 4_000.0 * TWO_PASS_MAX_SHARE * (1.0 + 1e-9));
        let total = trivial + hard;
        assert!((total - 8_000.0).abs() < 1e-6, "{total}");
    }

    #[test]
    fn two_pass_missing_index_falls_back_to_type_shares() {
        let rc = RateControl::two_pass(100_000, 25.0, 26, 0, &[4_000], TWO_PASS_ALPHA);
        assert_eq!(
            rc.picture_target(PictureKind::I, 7),
            rc.target_bits_per_frame * PICTURE_WEIGHT[0] / rc.mix_weight
        );
    }

    #[test]
    fn two_pass_records_its_own_spend() {
        let bits = [4_000u64; 2];
        let mut rc = RateControl::two_pass(100_000, 25.0, 26, 0, &bits, TWO_PASS_ALPHA);
        rc.record_picture(4_000, PictureKind::P, 0);
        assert_eq!(rc.frames(), 1);
        assert_eq!(rc.achieved_bitrate(25.0), Some(100_000.0));
    }

    #[test]
    fn fps_parsing() {
        assert_eq!(parse_fps("30").unwrap(), 30.0);
        assert!((parse_fps("29.97").unwrap() - 29.97).abs() < 1e-9);
        assert!((parse_fps("30000/1001").unwrap() - 29.970_029_97).abs() < 1e-6);
        assert!(parse_fps("0").is_err());
        assert!(parse_fps("1/0").is_err());
        assert!(parse_fps("abc").is_err());
    }

    #[test]
    fn bitrate_resolution_prefers_the_builder_field() {
        let mut b = EncoderBuilder::new(CodecId::H264, MediaType::Video);
        assert_eq!(resolve_bitrate(&b).unwrap(), None);
        b.options.set("bitrate", "250000");
        assert_eq!(resolve_bitrate(&b).unwrap(), Some(250_000));
        b.bit_rate = 400_000;
        assert_eq!(resolve_bitrate(&b).unwrap(), Some(400_000));
        b.bit_rate = -1;
        assert!(resolve_bitrate(&b).is_err());
    }
}
