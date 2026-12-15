//! Rate control for the H.264 encoder: bitrate targeting, constant quality
//! ("CRF") and an optional VBV constraint.
//!
//! # Bitrate mode (`bitrate` / `target_bitrate`)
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
//! # Constant-quality mode (`crf`)
//!
//! `crf` (0..=51) is this encoder's own quality target on the QP scale - the
//! QP an average-complexity picture is coded at - and is *not* x264's rate
//! factor; no bit-exactness with x264 is claimed. Each picture's
//! spatial complexity `C` (the mean absolute luma gradient, see
//! [`luma_complexity`]) shifts the QP against a running average `C_ref`:
//!
//! ```text
//! qp = clamp(crf - QCOMP * 6 * log2(C / C_ref), crf - 6, crf + 6)
//! ```
//!
//! with `C_ref` an exponential moving average (alpha 1/4) of `log2(C)`,
//! seeded by the first picture, and QCOMP = 0.6. A picture twice as complex
//! as the running average is coded 3.6 QP finer, half as complex 3.6 QP
//! coarser; the final clamp to 0..=51 also applies. Because the reference
//! tracks the stream, the average QP stays near `crf`, so quality tracks the
//! target without a bitrate target. The B-picture `b_qp_offset` still
//! applies on top, and `crf` wins over `bitrate` when both are set.
//!
//! # VBV (`maxrate` / `bufsize`)
//!
//! An optional leaky-bucket constraint, independent of the mode: the bucket
//! starts full at `bufsize` bits, refills at `maxrate` bits/s (one frame's
//! worth per coded picture) and drains by each picture's size. Below half
//! full, the picture QP is raised by `3 * log2(half_full / fullness)` QP,
//! capped at 9, to keep the bucket from underflowing. With only a `bufsize`
//! the refill rate is `maxrate`, else `bitrate`, else one bucket per second;
//! with only a `maxrate` the bucket holds one second.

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
/// Complexity compensation exponent of the CRF mode: QP moves by
/// `-QCOMP * 6` per octave of complexity relative to the running average.
pub const QCOMP: f64 = 0.6;
/// Largest QP offset the CRF complexity term may apply in either direction.
pub const CRF_MAX_QP_OFFSET: f64 = 6.0;
/// Gain of the VBV protective term, in QP per octave of buffer deficit.
pub const VBV_GAIN: f64 = 3.0;
/// Largest QP raise the VBV protective term may apply.
pub const VBV_MAX_QP_OFFSET: f64 = 9.0;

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
}

impl RateControl {
    /// `bframes` is the number of B pictures between references; it sets
    /// the average picture weight the per-type shares are normalized by.
    pub fn new(bitrate_bps: u64, fps: f64, base_qp: u8, bframes: u32) -> Self {
        let mix_weight =
            (PICTURE_WEIGHT[1] + f64::from(bframes) * PICTURE_WEIGHT[2]) / f64::from(bframes + 1);
        Self {
            target_bits_per_frame: bitrate_bps as f64 / fps,
            mix_weight,
            current_qp: f64::from(base_qp),
            ema_bits: None,
            frames: 0,
            total_bits: 0,
        }
    }

    /// Bit target of one picture of `kind`: its share of the frame budget.
    pub fn picture_target(&self, kind: PictureKind) -> f64 {
        self.target_bits_per_frame * PICTURE_WEIGHT[kind.index()] / self.mix_weight
    }

    /// QP for the next picture of `kind`: the base QP until the first
    /// measurement, then the anchor shifted by the picture's bit share.
    pub fn qp_for_picture(&self, kind: PictureKind) -> u8 {
        let share = PICTURE_WEIGHT[kind.index()] / self.mix_weight;
        let offset = -6.0 * share.log2();
        (self.current_qp + offset).round().clamp(0.0, 51.0) as u8
    }

    /// QP for the next picture, assuming an average (P) picture.
    pub fn qp_for_next(&self) -> u8 {
        self.qp_for_picture(PictureKind::P)
    }

    /// Record one coded picture of `bits` bits and adjust the anchor QP.
    pub fn record(&mut self, bits: u64) {
        self.record_picture(bits, PictureKind::P);
    }

    /// Record one coded picture of `kind` of `bits` bits and adjust the
    /// anchor QP: the size is normalized to an average picture first, so a
    /// cheap B picture does not drag the whole stream's QP down.
    pub fn record_picture(&mut self, bits: u64, kind: PictureKind) {
        let normalized = bits as f64 * self.mix_weight / PICTURE_WEIGHT[kind.index()];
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

/// Spatial complexity of a luma plane: the mean absolute gradient
/// (`|p(x,y) - p(x-1,y)| + |p(x,y) - p(x,y-1)|`) over the visible
/// `width` x `height` area of a `stride`-wide buffer. 1.0 (the neutral value
/// for a log-domain measure) when the area is empty or the buffer too small.
pub fn luma_complexity(luma: &[u8], stride: usize, width: usize, height: usize) -> f64 {
    if width == 0 || height == 0 || width > stride || luma.len() < stride * height {
        return 1.0;
    }
    let mut sum: u64 = 0;
    for y in 0..height {
        let row = &luma[y * stride..y * stride + width];
        sum += row
            .windows(2)
            .map(|w| u64::from(w[0].abs_diff(w[1])))
            .sum::<u64>();
        if y > 0 {
            let prev = &luma[(y - 1) * stride..(y - 1) * stride + width];
            sum += row
                .iter()
                .zip(prev)
                .map(|(a, b)| u64::from(a.abs_diff(*b)))
                .sum::<u64>();
        }
    }
    sum as f64 / (width * height) as f64
}

/// Constant-quality ("CRF") controller; see the module docs for the model.
#[derive(Debug, Clone)]
pub struct CrfControl {
    /// Quality target on the QP scale the adaptation moves around.
    base_qp: f64,
    /// Running average of `log2(complexity)`, seeded by the first picture.
    log2_ref: Option<f64>,
    /// QP handed out for the last picture, before the B-picture offset.
    last_qp: u8,
}

impl CrfControl {
    /// Controller targeting `base_qp` for an average-complexity picture.
    pub fn new(base_qp: u8) -> Self {
        Self {
            base_qp: f64::from(base_qp),
            log2_ref: None,
            last_qp: base_qp,
        }
    }

    /// QP for a picture of the given spatial complexity: the target shifted
    /// against the running average complexity, clamped to the target +-6 and
    /// to 0..=51. Updates the running average with this picture.
    pub fn qp_for_picture(&mut self, complexity: f64) -> u8 {
        let log2_c = complexity.max(1.0).log2();
        let reference = *self.log2_ref.get_or_insert(log2_c);
        let offset =
            (-QCOMP * 6.0 * (log2_c - reference)).clamp(-CRF_MAX_QP_OFFSET, CRF_MAX_QP_OFFSET);
        self.log2_ref = Some(EMA_ALPHA * log2_c + (1.0 - EMA_ALPHA) * reference);
        self.last_qp = (self.base_qp + offset).round().clamp(0.0, 51.0) as u8;
        self.last_qp
    }
}

/// VBV parameters resolved from the builder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VbvConfig {
    /// Maximum bits per second the bucket refills at.
    pub maxrate_bps: u64,
    /// Bucket size in bits.
    pub bufsize_bits: u64,
}

/// Resolve the optional VBV constraint from `vbv_maxrate` / `maxrate` and
/// `vbv_bufsize` / `bufsize`. With only a buffer size the refill rate is the
/// target bitrate when one is set, else one bucket per second; with only a
/// maximum rate the bucket holds one second.
pub fn resolve_vbv(
    builder: &EncoderBuilder,
    bitrate_bps: Option<u64>,
) -> Result<Option<VbvConfig>> {
    let get = |keys: &[&str]| -> Result<Option<u64>> {
        for key in keys {
            if let Some(raw) = builder.options.get(key) {
                let value: i64 = raw.parse().map_err(|_| Error::InvalidArgument)?;
                if value <= 0 {
                    return Err(Error::InvalidArgument);
                }
                return Ok(Some(value as u64));
            }
        }
        Ok(None)
    };
    let maxrate = get(&["vbv_maxrate", "maxrate"])?;
    let bufsize = get(&["vbv_bufsize", "bufsize"])?;
    Ok(match (maxrate, bufsize) {
        (None, None) => None,
        (Some(maxrate), None) => Some(VbvConfig {
            maxrate_bps: maxrate,
            bufsize_bits: maxrate,
        }),
        (None, Some(bufsize)) => Some(VbvConfig {
            maxrate_bps: bitrate_bps.unwrap_or(bufsize),
            bufsize_bits: bufsize,
        }),
        (Some(maxrate), Some(bufsize)) => Some(VbvConfig {
            maxrate_bps: maxrate,
            bufsize_bits: bufsize,
        }),
    })
}

/// Leaky-bucket VBV state; see the module docs.
#[derive(Debug, Clone)]
pub struct Vbv {
    maxrate_bps: f64,
    bufsize_bits: f64,
    /// Bits in the bucket after the last recorded picture.
    fullness: f64,
}

impl Vbv {
    /// A full bucket of `config.bufsize_bits`.
    pub fn new(config: VbvConfig) -> Self {
        Self {
            maxrate_bps: config.maxrate_bps as f64,
            bufsize_bits: config.bufsize_bits as f64,
            fullness: config.bufsize_bits as f64,
        }
    }

    /// Drain one coded picture of `bits` bits and refill the bucket for its
    /// time slot at `fps`.
    pub fn record(&mut self, bits: u64, fps: f64) {
        let inflow = self.maxrate_bps / fps;
        self.fullness = (self.fullness + inflow - bits as f64).clamp(0.0, self.bufsize_bits);
    }

    /// QP raise protecting the bucket: zero at or above half full, growing
    /// as it empties, capped at [`VBV_MAX_QP_OFFSET`].
    pub fn qp_offset(&self) -> i32 {
        let setpoint = self.bufsize_bits / 2.0;
        (VBV_GAIN * (setpoint / self.fullness.max(1.0)).log2()).clamp(0.0, VBV_MAX_QP_OFFSET) as i32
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
        let i = rc.qp_for_picture(PictureKind::I);
        let p = rc.qp_for_picture(PictureKind::P);
        let b = rc.qp_for_picture(PictureKind::B);
        assert!(i < p && p < b, "I {i} P {p} B {b}");
        // One P and its two B pictures spend exactly three frame targets.
        let mix =
            (rc.picture_target(PictureKind::P) + 2.0 * rc.picture_target(PictureKind::B)) / 3.0;
        assert!((mix - rc.target_bits_per_frame).abs() < 1e-9);
    }

    #[test]
    fn b_picture_sizes_are_normalized_before_the_update() {
        // The same raw size is a bigger overspend for a B picture (smaller
        // budget), so it raises the anchor more than a P picture would.
        let mut p = RateControl::new(100_000, 25.0, 26, 2);
        p.record_picture(16_000, PictureKind::P);
        let mut b = RateControl::new(100_000, 25.0, 26, 2);
        b.record_picture(16_000, PictureKind::B);
        assert!(b.current_qp > p.current_qp);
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

    // -----------------------------------------------------------------------
    // CRF (constant quality)
    // -----------------------------------------------------------------------

    #[test]
    fn crf_first_picture_uses_the_target() {
        let mut crf = CrfControl::new(26);
        assert_eq!(crf.qp_for_picture(12.0), 26);
        assert_eq!(crf.base_qp as u8, 26);
    }

    #[test]
    fn crf_qp_is_monotonic_in_the_target() {
        // Same complexity sequence, three targets: every picture of a
        // higher-crf run is coded at a higher (or equal) QP.
        let complexities = [20.0, 80.0, 5.0, 40.0, 10.0, 10.0];
        let run = |crf: u8| {
            let mut c = CrfControl::new(crf);
            complexities.map(|x| c.qp_for_picture(x)).to_vec()
        };
        let low = run(18);
        let mid = run(26);
        let high = run(34);
        for i in 0..complexities.len() {
            assert!(
                low[i] <= mid[i] && mid[i] <= high[i],
                "picture {i}: {low:?} {mid:?} {high:?}"
            );
            assert_eq!(
                high[i] - low[i],
                16,
                "picture {i}: targets 16 apart must stay 16 apart"
            );
        }
    }

    #[test]
    fn crf_spends_more_on_complex_pictures_and_less_on_simple_ones() {
        let mut crf = CrfControl::new(26);
        crf.qp_for_picture(10.0); // seeds the running average at 10
        // Twice the running average: -0.6*6*log2(2) = -3.6 QP.
        assert_eq!(crf.qp_for_picture(20.0), 22);
        // Half: +3.6 QP (30.5 rounds either way).
        assert!((30..=31).contains(&crf.qp_for_picture(5.0)));
        // Extreme ratios clamp at +-6.
        assert_eq!(crf.qp_for_picture(10_000.0), 20);
        assert_eq!(crf.qp_for_picture(0.0), 32);
    }

    #[test]
    fn crf_clamps_to_the_h264_qp_range() {
        let mut low = CrfControl::new(2);
        low.qp_for_picture(10.0);
        assert_eq!(low.qp_for_picture(10_000.0), 0);
        let mut high = CrfControl::new(50);
        high.qp_for_picture(10.0);
        assert_eq!(high.qp_for_picture(0.0), 51);
    }

    #[test]
    fn crf_steady_content_stays_at_the_target() {
        // A constant-complexity stream keeps QP at the target: the running
        // average absorbs any one-off deviation.
        let mut crf = CrfControl::new(30);
        for _ in 0..50 {
            assert_eq!(crf.qp_for_picture(25.0), 30);
        }
        assert_eq!(crf.last_qp, 30);
    }

    #[test]
    fn luma_complexity_measures_gradient_energy() {
        // Flat plane: no gradient at all.
        assert_eq!(luma_complexity(&[7u8; 64], 8, 8, 8), 0.0);
        // One vertical step per row: every row contributes one 255 edge.
        let step: Vec<u8> = (0..8)
            .flat_map(|_| [0u8, 0, 0, 0, 255, 255, 255, 255])
            .collect();
        let expected = 255.0 * 8.0 / 64.0;
        let got = luma_complexity(&step, 8, 8, 8);
        assert!((got - expected).abs() < 1e-9, "{got} vs {expected}");
        // Degenerate inputs are neutral.
        assert_eq!(luma_complexity(&[], 0, 0, 0), 1.0);
    }

    // -----------------------------------------------------------------------
    // VBV
    // -----------------------------------------------------------------------

    fn vbv_config(maxrate: u64, bufsize: u64) -> VbvConfig {
        VbvConfig {
            maxrate_bps: maxrate,
            bufsize_bits: bufsize,
        }
    }

    #[test]
    fn vbv_bucket_drains_and_refills() {
        // 100 kbit/s at 25 fps: 4000 bits inflow per picture, bucket 4000.
        let mut vbv = Vbv::new(vbv_config(100_000, 4_000));
        vbv.record(4_000, 25.0);
        assert_eq!(vbv.fullness, 4_000.0);
        // A huge picture drains the bucket to empty instead of negative.
        vbv.record(1_000_000, 25.0);
        assert_eq!(vbv.fullness, 0.0);
        // It refills one frame at a time.
        vbv.record(0, 25.0);
        assert_eq!(vbv.fullness, 4_000.0);
    }

    #[test]
    fn vbv_raises_qp_only_below_the_setpoint() {
        // Bucket 8000 bits, half full = 4000, 4000 bits refill per frame.
        let mut vbv = Vbv::new(vbv_config(100_000, 8_000));
        assert_eq!(vbv.qp_offset(), 0); // full
        vbv.record(8_000, 25.0); // exactly half full: at the setpoint
        assert_eq!(vbv.fullness, 4_000.0);
        assert_eq!(vbv.qp_offset(), 0);
        vbv.record(6_000, 25.0); // quarter full: 3*log2(2) = 3 QP
        assert_eq!(vbv.qp_offset(), 3);
        vbv.record(1_000_000, 25.0); // empty: capped at 9 QP
        assert_eq!(vbv.qp_offset(), 9);
    }

    #[test]
    fn vbv_resolution_from_options() {
        let mut b = EncoderBuilder::new(CodecId::H264, MediaType::Video);
        assert_eq!(resolve_vbv(&b, None).unwrap(), None);
        // maxrate alone: the bucket holds one second.
        b.options.set("maxrate", "300000");
        assert_eq!(
            resolve_vbv(&b, None).unwrap(),
            Some(vbv_config(300_000, 300_000))
        );
        // bufsize alone: refill at the target bitrate when there is one.
        b.options = Default::default();
        b.options.set("bufsize", "600000");
        assert_eq!(
            resolve_vbv(&b, Some(200_000)).unwrap(),
            Some(vbv_config(200_000, 600_000))
        );
        // ... or one bucket per second without one.
        assert_eq!(
            resolve_vbv(&b, None).unwrap(),
            Some(vbv_config(600_000, 600_000))
        );
        // Both, with the vbv-prefixed spellings.
        b.options = Default::default();
        b.options.set("vbv_maxrate", "150000");
        b.options.set("vbv_bufsize", "450000");
        assert_eq!(
            resolve_vbv(&b, None).unwrap(),
            Some(vbv_config(150_000, 450_000))
        );
        // Non-positive or unparsable values are rejected.
        b.options = Default::default();
        b.options.set("maxrate", "0");
        assert!(resolve_vbv(&b, None).is_err());
        b.options.set("maxrate", "abc");
        assert!(resolve_vbv(&b, None).is_err());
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
