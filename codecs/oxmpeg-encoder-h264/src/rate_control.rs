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
//! Two-pass VBR (`two_pass = 1`, still requiring a target bitrate) replaces
//! that feedback with a plan: a first pass codes the whole sequence at the
//! base QP and records each picture's size as its complexity; the second
//! pass allocates the sequence budget as `complexity^alpha` and derives each
//! picture's QP from the pass-1 rate curve (see [`TwoPassPlan`]). The
//! remaining-budget rescale keeps the total on target without the one-pass
//! loop's per-picture oscillation. `rc_alpha` overrides the allocation
//! exponent [`TWO_PASS_ALPHA`], and `rc_unit` groups the allocation into
//! logical pictures (see [`TwoPassUnit`]).
//!
//! The stats-file variant (`pass = 1` / `pass = 2` with `passlogfile`) runs
//! the same analysis as two independent encodes: pass 1 streams its input and
//! writes each picture's record (type, QP, bits, complexity, POC,
//! `frame_num`) to the log file, and pass 2 is a fresh encode that reads the
//! file and installs the same [`TwoPassPlan`], so neither pass holds the
//! sequence in memory. Pass 1 is a pure analysis pass: it rejects `crf`
//! (pass 2 anchors on the header QP and reads raw sizes) and ignores the VBV
//! constraint, whose QP raises would distort the measurements and whose
//! bucket belongs to the emitted pass 2 output.
//!
//! # Constant-quality mode (`crf`)
//!
//! `crf` (0..=51) is a quality target, applied along one of two curves
//! selected by `crf_mode`. Each picture's spatial complexity `C` (the mean
//! absolute luma gradient, see [`luma_complexity`]) is compared against a
//! running average `C_ref`: an exponential moving average (alpha 1/4) of
//! `log2(C)`, seeded by the first picture.
//!
//! The default curve (`crf_mode=qp`, [`CrfMode::QpScale`]) is this
//! encoder's own QP-scale target - the QP an average-complexity picture is
//! coded at - and is *not* x264's rate factor:
//!
//! ```text
//! qp = clamp(crf - QCOMP * 6 * log2(C / C_ref), crf - 6, crf + 6)
//! ```
//!
//! with QCOMP = 0.6. A picture twice as complex as the running average is
//! coded 3.6 QP finer, half as complex 3.6 QP coarser; the final clamp to
//! 0..=51 also applies.
//!
//! The opt-in `crf_mode=x264` curve ([`CrfMode::X264RateFactor`]) treats
//! `crf` as x264's rate factor instead: a quality knob in x264's linearized
//! quantizer domain, where `qscale = 0.85 * 2^((qp - 12) / 6)`
//! ([`x264_qp2qscale`]). x264's CRF maps a picture's complexity to a qscale
//! by
//!
//! ```text
//! qscale = qp2qscale(crf) * (C / C_ref)^(1 - qcompress)
//! qp     = qscale2qp(qscale)
//!        = crf + 6 * (1 - qcompress) * log2(C / C_ref)
//! ```
//!
//! with x264's default qcompress = 0.6 ([`X264_QCOMPRESS`]), clamped to
//! 0..=51. The sign is the opposite of the QP-scale curve: a picture twice
//! as complex as the average is coded 2.4 QP coarser (and still spends more
//! bits), half as complex 2.4 QP finer - the constant-ratefactor compromise
//! between constant quality (qcompress 1) and constant bitrate (0). Our
//! `C` is a spatial gradient, not x264's blurred SATD complexity, and x264
//! also runs MB-tree, adaptive quantization and predictor feedback on top,
//! so the curve shape matches while no bit-exactness with x264 is claimed.
//!
//! Because the reference tracks the stream, the average QP stays near
//! `crf` in both modes, so quality tracks the target without a bitrate
//! target. The B-picture `b_qp_offset` still applies on top, and `crf` wins
//! over `bitrate` when both are set. PAFF field coding bypasses this
//! controller, so the encoder rejects `crf` together with
//! `interlaced=paff` instead of silently ignoring it.
//!
//! # VBV (`maxrate` / `bufsize`)
//!
//! An optional leaky-bucket constraint, independent of the mode: the bucket
//! starts full at `bufsize` bits, refills at `maxrate` bits/s (one frame's
//! worth per coded picture) and drains by each picture's size. Below half
//! full, the picture QP is raised by `3 * log2(half_full / fullness)` QP,
//! capped at 9, to keep the bucket from underflowing. With only a `bufsize`
//! the refill rate is `maxrate`, else `bitrate`, else one bucket per second;
//! with only a `maxrate` the bucket holds one second. The constraint is
//! best effort, not a hard cap, and it is not applied to PAFF field coding
//! (rejected) or to analysis pictures (parked, since they are discarded).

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
/// Complexity compensation exponent of the CRF mode: QP moves by
/// `-QCOMP * 6` per octave of complexity relative to the running average.
pub const QCOMP: f64 = 0.6;
/// Largest QP offset the CRF complexity term may apply in either direction.
pub const CRF_MAX_QP_OFFSET: f64 = 6.0;
/// Base of x264's linearized quantizer scale: its `qp2qscale` maps QP 12
/// (8-bit) to a qscale of 0.85 (`ratecontrol.c`).
pub const X264_QSCALE_OFFSET: f64 = 0.85;
/// QP at which x264's qscale equals [`X264_QSCALE_OFFSET`] (8-bit, so the
/// `QP_BD_OFFSET` term is zero).
pub const X264_QP_OFFSET: f64 = 12.0;
/// x264's default `f_qcompress`: 0 is constant bitrate (qscale proportional
/// to complexity), 1 is constant quality (qscale independent of complexity).
pub const X264_QCOMPRESS: f64 = 0.6;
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

    /// One-letter tag of this picture type in a stats file.
    pub fn tag(self) -> char {
        match self {
            PictureKind::I => 'I',
            PictureKind::P => 'P',
            PictureKind::B => 'B',
        }
    }

    fn from_tag(tag: &str) -> Option<Self> {
        match tag {
            "I" => Some(PictureKind::I),
            "P" => Some(PictureKind::P),
            "B" => Some(PictureKind::B),
            _ => None,
        }
    }
}

/// Magic word of the first line of a two-pass stats file.
pub const TWO_PASS_STATS_MAGIC: &str = "oxmpeg-two-pass-stats";

/// One picture's record from the two-pass analysis pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PassOneStat {
    /// Display index within the two-pass session.
    pub display: u32,
    /// Picture type the analysis pass coded.
    pub kind: PictureKind,
    /// QP the analysis pass coded the picture at.
    pub qp: u8,
    /// Coded size in bits, parameter sets included on IDR pictures.
    pub bits: u64,
    /// Size normalized to the analysis QP (see [`PassOneStat::complexity`]).
    pub complexity: f64,
    /// Exact picture order count.
    pub poc: i32,
    /// `frame_num` the picture's slice header carried.
    pub frame_num: u32,
}

impl PassOneStat {
    /// Complexity of a picture coded in `bits` bits at `qp`, normalized to
    /// `base_qp`: `bits * 2^((qp - base_qp) / 6)`, since size scales as
    /// `2^(-qp/6)`.
    pub fn complexity(bits: u64, qp: u8, base_qp: u8) -> f64 {
        bits.max(1) as f64 * 2f64.powf((f64::from(qp) - f64::from(base_qp)) / 6.0)
    }
}

/// Contents of a two-pass stats file: the analysis-pass configuration plus
/// one record per coded picture, in display order.
#[derive(Debug, Clone, PartialEq)]
pub struct TwoPassStats {
    /// QP the analysis pass coded at; the rate model's anchor.
    pub base_qp: u8,
    /// B pictures between references the analysis pass used.
    pub bframes: u32,
    /// Frame rate the analysis pass assumed.
    pub fps: f64,
    /// One record per picture, sorted by display index and contiguous from
    /// the first picture's index.
    pub pictures: Vec<PassOneStat>,
}

impl TwoPassStats {
    /// Header line of a stats file, written before any picture record.
    pub fn header(base_qp: u8, bframes: u32, fps: f64) -> String {
        // `{}` is the shortest representation that parses back exactly.
        format!("# {TWO_PASS_STATS_MAGIC} v1 base_qp={base_qp} bframes={bframes} fps={fps}\n")
    }

    /// One picture record line, written as the analysis pass codes it.
    pub fn picture_line(stat: &PassOneStat) -> String {
        format!(
            "{} {} {} {} {} {} {}\n",
            stat.display,
            stat.kind.tag(),
            stat.qp,
            stat.bits,
            stat.complexity,
            stat.poc,
            stat.frame_num
        )
    }

    /// Parse a stats file written by [`TwoPassStats::header`] and
    /// [`TwoPassStats::picture_line`].
    pub fn parse(text: &str) -> Result<Self> {
        let mut base_qp = None;
        let mut bframes = None;
        let mut fps = None;
        let mut saw_magic = false;
        let mut pictures: Vec<PassOneStat> = Vec::new();
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            if let Some(comment) = line.strip_prefix('#') {
                let mut words = comment.split_whitespace();
                if words.next() == Some(TWO_PASS_STATS_MAGIC) {
                    saw_magic = true;
                }
                for word in words {
                    let Some((key, value)) = word.split_once('=') else {
                        continue;
                    };
                    match key {
                        "base_qp" => {
                            base_qp = Some(value.parse::<u8>().map_err(|_| Error::InvalidData)?)
                        }
                        "bframes" => {
                            bframes = Some(value.parse::<u32>().map_err(|_| Error::InvalidData)?)
                        }
                        "fps" => {
                            let parsed: f64 = value.parse().map_err(|_| Error::InvalidData)?;
                            if !parsed.is_finite() || parsed <= 0.0 {
                                return Err(Error::InvalidData);
                            }
                            fps = Some(parsed);
                        }
                        _ => {}
                    }
                }
                continue;
            }
            let mut fields = line.split_whitespace();
            let display: u32 = fields
                .next()
                .ok_or(Error::InvalidData)?
                .parse()
                .map_err(|_| Error::InvalidData)?;
            let kind = PictureKind::from_tag(fields.next().ok_or(Error::InvalidData)?)
                .ok_or(Error::InvalidData)?;
            let qp: u8 = fields
                .next()
                .ok_or(Error::InvalidData)?
                .parse()
                .map_err(|_| Error::InvalidData)?;
            if qp > 51 {
                return Err(Error::InvalidData);
            }
            let bits: u64 = fields
                .next()
                .ok_or(Error::InvalidData)?
                .parse()
                .map_err(|_| Error::InvalidData)?;
            let complexity: f64 = fields
                .next()
                .ok_or(Error::InvalidData)?
                .parse()
                .map_err(|_| Error::InvalidData)?;
            if !complexity.is_finite() || complexity <= 0.0 {
                return Err(Error::InvalidData);
            }
            let poc: i32 = fields
                .next()
                .ok_or(Error::InvalidData)?
                .parse()
                .map_err(|_| Error::InvalidData)?;
            let frame_num: u32 = fields
                .next()
                .ok_or(Error::InvalidData)?
                .parse()
                .map_err(|_| Error::InvalidData)?;
            if fields.next().is_some() {
                return Err(Error::InvalidData);
            }
            pictures.push(PassOneStat {
                display,
                kind,
                qp,
                bits,
                complexity,
                poc,
                frame_num,
            });
        }
        if !saw_magic || pictures.is_empty() {
            return Err(Error::InvalidData);
        }
        pictures.sort_by_key(|picture| picture.display);
        let first = pictures[0].display;
        for (i, picture) in pictures.iter().enumerate() {
            if picture.display != first + i as u32 {
                return Err(Error::InvalidData);
            }
        }
        Ok(Self {
            base_qp: base_qp.ok_or(Error::InvalidData)?,
            bframes: bframes.unwrap_or(0),
            fps: fps.unwrap_or(DEFAULT_FPS),
            pictures,
        })
    }

    /// Coded sizes in display order, the complexity list of
    /// [`RateControl::two_pass`].
    pub fn bits(&self) -> Vec<u64> {
        self.pictures.iter().map(|picture| picture.bits).collect()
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
    /// Planned bit target of each picture; sums to `total_target`.
    targets: Vec<f64>,
    /// Complexity the QP model sees per picture: the picture itself, or its
    /// logical unit's total.
    model_complexity: Vec<f64>,
    /// Target the QP model sees per picture (before the remaining-budget
    /// rescale): the picture's own, or its logical unit's.
    model_targets: Vec<f64>,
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
    /// Remaining-budget rescale applied to the targets of the next picture.
    fn scale(&self) -> f64 {
        let remaining_budget = self.total_target - self.spent;
        let remaining_plan = self.total_target - self.planned_spent;
        if remaining_plan > 0.0 {
            (remaining_budget / remaining_plan).clamp(TWO_PASS_MIN_SCALE, TWO_PASS_MAX_SCALE)
        } else {
            1.0
        }
    }

    /// Effective target of the picture at `index`: its planned share
    /// rescaled to spend exactly the remaining budget over the remaining
    /// plan. `None` past the end of the plan.
    fn effective_target(&self, index: u32) -> Option<f64> {
        let &planned = self.targets.get(index as usize)?;
        Some((planned * self.scale()).max(TWO_PASS_MIN_TARGET))
    }

    /// QP the rate model asks for the picture at `index`: its model
    /// complexity against the rescaled model target.
    fn qp(&self, index: u32) -> Option<u8> {
        let complexity = *self.model_complexity.get(index as usize)?;
        let target =
            (*self.model_targets.get(index as usize)? * self.scale()).max(TWO_PASS_MIN_TARGET);
        let qp = f64::from(self.analysis_qp) + 6.0 * (complexity / target).log2();
        Some(qp.round().clamp(0.0, 51.0) as u8)
    }
}

/// Allocate `total` bits across `weights`, clamping entry `i` to
/// `[min(i), max(i)]` and renormalizing afterwards so the entries still sum
/// to exactly `total`.
fn allocate(
    weights: &[f64],
    total: f64,
    min: impl Fn(usize) -> f64,
    max: impl Fn(usize) -> f64,
) -> Vec<f64> {
    let weight_sum: f64 = weights.iter().sum();
    if weights.is_empty() || weight_sum <= 0.0 {
        return vec![0.0; weights.len()];
    }
    let mut targets: Vec<f64> = weights
        .iter()
        .enumerate()
        .map(|(i, w)| (total * w / weight_sum).clamp(min(i), max(i)))
        .collect();
    let clamped_sum: f64 = targets.iter().sum();
    if clamped_sum > 0.0 {
        let scale = total / clamped_sum;
        for target in &mut targets {
            *target *= scale;
        }
    }
    targets
}

/// Everything one two-pass allocation plan is built from.
#[derive(Debug, Clone, Copy)]
pub struct TwoPassConfig<'a> {
    /// Target bitrate in bits/s.
    pub bitrate_bps: u64,
    /// Frame rate, which turns the bitrate into bits per picture.
    pub fps: f64,
    /// QP the analysis pass coded at, the rate model's anchor.
    pub base_qp: u8,
    /// B pictures between references, which sets the one-pass fallback
    /// weights.
    pub bframes: u32,
    /// Coded size of every analysis-pass picture, in display order.
    pub pass_one_bits: &'a [u64],
    /// Picture type of every analysis-pass picture, in display order; may be
    /// empty, which forces per-picture allocation.
    pub kinds: &'a [PictureKind],
    /// Exponent of the complexity-to-bits curve.
    pub alpha: f64,
    /// Per-picture or per-logical-picture allocation.
    pub unit: TwoPassUnit,
}

impl<'a> TwoPassConfig<'a> {
    /// Per-picture allocation without picture types.
    pub fn pictures(
        bitrate_bps: u64,
        fps: f64,
        base_qp: u8,
        bframes: u32,
        pass_one_bits: &'a [u64],
        alpha: f64,
    ) -> Self {
        Self {
            bitrate_bps,
            fps,
            base_qp,
            bframes,
            pass_one_bits,
            kinds: &[],
            alpha,
            unit: TwoPassUnit::Picture,
        }
    }
}

/// How two-pass targets are grouped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TwoPassUnit {
    /// Every picture is allocated on its own.
    Picture,
    /// A reference picture and the B pictures that follow it in display
    /// order form one logical picture: the group's total complexity sets one
    /// QP for all of them, and the B QP offset differentiates within it.
    Logical,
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
        Self::two_pass_grouped(TwoPassConfig::pictures(
            bitrate_bps,
            fps,
            base_qp,
            bframes,
            pass_one_bits,
            alpha,
        ))
    }

    /// Two-pass allocation from a full [`TwoPassConfig`]: grouped into
    /// logical pictures when its `unit` is [`TwoPassUnit::Logical`] and
    /// `kinds` describes every picture in display order, so a reference
    /// picture and the B pictures that follow it form one unit whose total
    /// complexity sets one QP for the group. Falls back to per-picture
    /// allocation when a kind is missing.
    pub fn two_pass_grouped(config: TwoPassConfig<'_>) -> Self {
        let TwoPassConfig {
            bitrate_bps,
            fps,
            base_qp,
            bframes,
            pass_one_bits,
            kinds,
            alpha,
            unit,
        } = config;
        let mut rc = Self::new(bitrate_bps, fps, base_qp, bframes);
        if pass_one_bits.is_empty() {
            return rc;
        }
        let average = rc.target_bits_per_frame;
        let total_target = average * pass_one_bits.len() as f64;
        let min_target = average * TWO_PASS_MIN_SHARE;
        let max_target = average * TWO_PASS_MAX_SHARE;
        let (targets, model_complexity, model_targets) =
            if unit == TwoPassUnit::Logical && kinds.len() == pass_one_bits.len() {
                // Group display order into [anchor, following B pictures]
                // ranges. The first picture is always an anchor in practice.
                let mut units: Vec<(usize, usize)> = Vec::new();
                let mut start = 0;
                for (i, &kind) in kinds.iter().enumerate() {
                    if i > start && kind != PictureKind::B {
                        units.push((start, i));
                        start = i;
                    }
                }
                units.push((start, kinds.len()));
                let complexities: Vec<f64> = units
                    .iter()
                    .map(|&(s, e)| pass_one_bits[s..e].iter().map(|&b| b.max(1) as f64).sum())
                    .collect();
                let weights: Vec<f64> = complexities.iter().map(|c| c.powf(alpha)).collect();
                // Clamp a unit against the average picture times its size.
                let unit_targets = allocate(
                    &weights,
                    total_target,
                    |u| min_target * units[u].1.saturating_sub(units[u].0) as f64,
                    |u| max_target * units[u].1.saturating_sub(units[u].0) as f64,
                );
                let mut targets = vec![0.0; pass_one_bits.len()];
                let mut model_complexity = vec![0.0; pass_one_bits.len()];
                let mut model_targets = vec![0.0; pass_one_bits.len()];
                for (u, &(s, e)) in units.iter().enumerate() {
                    let member_weights: Vec<f64> = pass_one_bits[s..e]
                        .iter()
                        .map(|&bits| (bits.max(1) as f64).powf(alpha))
                        .collect();
                    let member_sum: f64 = member_weights.iter().sum();
                    for i in s..e {
                        let share = if member_sum > 0.0 {
                            member_weights[i - s] / member_sum
                        } else {
                            1.0 / (e - s) as f64
                        };
                        targets[i] = unit_targets[u] * share;
                        model_complexity[i] = complexities[u];
                        model_targets[i] = unit_targets[u];
                    }
                }
                (targets, model_complexity, model_targets)
            } else {
                let weights: Vec<f64> = pass_one_bits
                    .iter()
                    .map(|&bits| (bits.max(1) as f64).powf(alpha))
                    .collect();
                let targets = allocate(&weights, total_target, |_| min_target, |_| max_target);
                let model_complexity = pass_one_bits
                    .iter()
                    .map(|&bits| bits.max(1) as f64)
                    .collect();
                let model_targets = targets.clone();
                (targets, model_complexity, model_targets)
            };
        rc.two_pass = Some(TwoPassPlan {
            targets,
            model_complexity,
            model_targets,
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
            && let Some(qp) = plan.qp(index)
        {
            return qp;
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

/// x264's QP-to-qscale mapping (`qp2qscale` in ratecontrol.c):
/// `qscale = 0.85 * 2^((qp - 12) / 6)` for 8-bit video.
pub fn x264_qp2qscale(qp: f64) -> f64 {
    X264_QSCALE_OFFSET * 2f64.powf((qp - X264_QP_OFFSET) / 6.0)
}

/// x264's qscale-to-QP mapping (`qscale2qp`), the inverse of
/// [`x264_qp2qscale`]: `qp = 12 + 6 * log2(qscale / 0.85)`.
pub fn x264_qscale2qp(qscale: f64) -> f64 {
    X264_QP_OFFSET + 6.0 * (qscale / X264_QSCALE_OFFSET).log2()
}

/// Curve a [`CrfControl`] applies to turn the `crf` target into picture QPs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CrfMode {
    /// This encoder's own QP-scale target (the default): complex pictures
    /// get a finer QP, clamped to the target +-6.
    #[default]
    QpScale,
    /// x264's rate-factor semantics: `crf` is a rate factor in x264's
    /// qscale domain, so complex pictures get a coarser QP (and more bits),
    /// following `crf + 6 * (1 - qcompress) * log2(C / C_ref)`.
    X264RateFactor,
}

/// Constant-quality ("CRF") controller; see the module docs for the model.
#[derive(Debug, Clone)]
pub struct CrfControl {
    /// Quality target the adaptation moves around: a QP or an x264 rate
    /// factor depending on `mode`.
    base_qp: f64,
    /// Running average of `log2(complexity)`, seeded by the first picture.
    log2_ref: Option<f64>,
    /// QP handed out for the last picture, before the B-picture offset.
    last_qp: u8,
    /// Curve applied to the target.
    mode: CrfMode,
}

impl CrfControl {
    /// Controller targeting `base_qp` for an average-complexity picture,
    /// with the default QP-scale curve.
    pub fn new(base_qp: u8) -> Self {
        Self::with_mode(base_qp, CrfMode::QpScale)
    }

    /// Controller targeting `base_qp` for an average-complexity picture,
    /// with x264's rate-factor curve.
    pub fn new_x264(base_qp: u8) -> Self {
        Self::with_mode(base_qp, CrfMode::X264RateFactor)
    }

    /// Controller targeting `base_qp` for an average-complexity picture,
    /// along an explicit curve.
    fn with_mode(base_qp: u8, mode: CrfMode) -> Self {
        Self {
            base_qp: f64::from(base_qp),
            log2_ref: None,
            last_qp: base_qp,
            mode,
        }
    }

    /// QP for a picture of the given spatial complexity, shifted against the
    /// running average complexity along [`CrfMode`]: clamped to the target
    /// +-6 in [`CrfMode::QpScale`], and to 0..=51 in both modes. Updates the
    /// running average with this picture.
    pub fn qp_for_picture(&mut self, complexity: f64) -> u8 {
        let log2_c = complexity.max(1.0).log2();
        let reference = *self.log2_ref.get_or_insert(log2_c);
        let qp = match self.mode {
            CrfMode::QpScale => {
                let offset = (-QCOMP * 6.0 * (log2_c - reference))
                    .clamp(-CRF_MAX_QP_OFFSET, CRF_MAX_QP_OFFSET);
                self.base_qp + offset
            }
            CrfMode::X264RateFactor => {
                // x264's get_qscale for CRF: qscale = qp2qscale(rate factor)
                // * (C / C_ref)^(1 - qcompress), with the rate factor's
                // reference complexity folded into qp2qscale(crf).
                let qscale = x264_qp2qscale(self.base_qp)
                    * 2f64.powf((1.0 - X264_QCOMPRESS) * (log2_c - reference));
                x264_qscale2qp(qscale)
            }
        };
        self.log2_ref = Some(EMA_ALPHA * log2_c + (1.0 - EMA_ALPHA) * reference);
        self.last_qp = qp.round().clamp(0.0, 51.0) as u8;
        self.last_qp
    }

    /// Forget the running complexity reference, so the next session starts
    /// exactly like a freshly built controller.
    pub fn reset(&mut self) {
        self.log2_ref = None;
        self.last_qp = self.base_qp.round().clamp(0.0, 51.0) as u8;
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

    /// Refill the bucket to its configured size, discarding the spending
    /// recorded by a previous session.
    pub fn reset(&mut self) {
        self.fullness = self.bufsize_bits;
    }

    /// Bits in the bucket after the last recorded picture (for tests).
    #[cfg(test)]
    pub(crate) fn fullness(&self) -> f64 {
        self.fullness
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
    fn stats_file_roundtrips() {
        let stats = TwoPassStats {
            base_qp: 26,
            bframes: 2,
            fps: 25.0,
            pictures: vec![
                PassOneStat {
                    display: 0,
                    kind: PictureKind::I,
                    qp: 26,
                    bits: 4_000,
                    complexity: 4_000.0,
                    poc: 0,
                    frame_num: 0,
                },
                PassOneStat {
                    display: 1,
                    kind: PictureKind::B,
                    qp: 28,
                    bits: 800,
                    complexity: 800.0 * 2f64.powf(2.0 / 6.0),
                    poc: 4,
                    frame_num: 1,
                },
            ],
        };
        let mut text = TwoPassStats::header(stats.base_qp, stats.bframes, stats.fps);
        for picture in &stats.pictures {
            text.push_str(&TwoPassStats::picture_line(picture));
        }
        let parsed = TwoPassStats::parse(&text).unwrap();
        assert_eq!(parsed, stats);
        assert_eq!(parsed.bits(), vec![4_000, 800]);
    }

    #[test]
    fn stats_parse_rejects_garbage() {
        assert!(TwoPassStats::parse("").is_err());
        // Unknown picture type.
        assert!(
            TwoPassStats::parse("# oxmpeg-two-pass-stats v1 base_qp=26\n0 X 26 100 100.0 0 0\n")
                .is_err()
        );
        // Non-contiguous display indices.
        assert!(
            TwoPassStats::parse(
                "# oxmpeg-two-pass-stats v1 base_qp=26\n0 I 26 100 100.0 0 0\n2 P 26 100 100.0 2 1\n"
            )
            .is_err()
        );
        // Missing magic.
        assert!(TwoPassStats::parse("0 I 26 100 100.0 0 0\n").is_err());
    }

    #[test]
    fn logical_units_share_one_qp_per_group() {
        let bits = [10_000u64, 1_000, 1_000, 40_000, 1_000, 1_000];
        let kinds = [
            PictureKind::I,
            PictureKind::B,
            PictureKind::B,
            PictureKind::P,
            PictureKind::B,
            PictureKind::B,
        ];
        let rc = RateControl::two_pass_grouped(TwoPassConfig {
            bitrate_bps: 100_000,
            fps: 25.0,
            base_qp: 26,
            bframes: 2,
            pass_one_bits: &bits,
            kinds: &kinds,
            alpha: TWO_PASS_ALPHA,
            unit: TwoPassUnit::Logical,
        });
        // Every picture of a unit gets the unit's QP.
        for member in [1, 2] {
            assert_eq!(
                rc.qp_for_picture(PictureKind::I, 0),
                rc.qp_for_picture(PictureKind::B, member)
            );
        }
        for member in [4, 5] {
            assert_eq!(
                rc.qp_for_picture(PictureKind::P, 3),
                rc.qp_for_picture(PictureKind::B, member)
            );
        }
        // The harder unit gets the higher QP.
        assert!(rc.qp_for_picture(PictureKind::P, 3) > rc.qp_for_picture(PictureKind::I, 0));
        // Unit targets still spend the whole sequence budget.
        let total: f64 = (0..6).map(|i| rc.picture_target(PictureKind::P, i)).sum();
        assert!((total - 4_000.0 * 6.0).abs() < 1e-6, "{total}");
        // Without kinds the logical request falls back to per-picture.
        let fallback = RateControl::two_pass_grouped(TwoPassConfig {
            bitrate_bps: 100_000,
            fps: 25.0,
            base_qp: 26,
            bframes: 2,
            pass_one_bits: &bits,
            kinds: &[],
            alpha: TWO_PASS_ALPHA,
            unit: TwoPassUnit::Logical,
        });
        let picture = RateControl::two_pass(100_000, 25.0, 26, 2, &bits, TWO_PASS_ALPHA);
        for i in 0..6 {
            assert_eq!(
                fallback.qp_for_picture(PictureKind::P, i),
                picture.qp_for_picture(PictureKind::P, i)
            );
        }
    }

    #[test]
    fn two_pass_alpha_changes_the_allocation() {
        let bits = [2_000, 8_000, 20_000, 1_000];
        let flat = RateControl::two_pass(100_000, 25.0, 26, 0, &bits, 0.4);
        let steep = RateControl::two_pass(100_000, 25.0, 26, 0, &bits, 0.8);
        // A steeper exponent gives the hardest picture a larger share.
        assert!(steep.picture_target(PictureKind::P, 2) > flat.picture_target(PictureKind::P, 2));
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
    fn x264_qscale_mapping_matches_x264() {
        // x264: qp2qscale(12) = 0.85 and qscale2qp(0.85) = 12 (8-bit).
        assert!((x264_qp2qscale(12.0) - 0.85).abs() < 1e-12);
        assert!((x264_qscale2qp(0.85) - 12.0).abs() < 1e-12);
        // Each six QP doubles the qscale.
        assert!((x264_qp2qscale(18.0) - 2.0 * x264_qp2qscale(12.0)).abs() < 1e-12);
        for qp in [0.0, 6.0, 12.0, 23.0, 26.0, 40.0, 51.0] {
            let round = x264_qscale2qp(x264_qp2qscale(qp));
            assert!((round - qp).abs() < 1e-9, "qp {qp} -> {round}");
        }
    }

    #[test]
    fn x264_crf_follows_the_rate_factor_curve() {
        // x264's CRF: qscale = qp2qscale(crf) * (C / C_ref)^(1 - qcompress),
        // so QP = crf + 6*(1-qcompress)*log2(C / C_ref). A fresh controller
        // seeds C_ref on the first picture, so 40 vs 10 is exactly 4x.
        let mut crf = CrfControl::new_x264(26);
        assert_eq!(crf.qp_for_picture(10.0), 26);
        let expected = 26.0 + 6.0 * (1.0 - X264_QCOMPRESS) * (40.0f64 / 10.0).log2();
        assert_eq!(crf.qp_for_picture(40.0), expected.round() as u8);
        // 2.4 QP per octave: 4x is +4.8, rounds to 31.
        assert_eq!(expected.round() as u8, 31);
        // The qscale path and the closed-form QP agree exactly.
        let qscale = x264_qp2qscale(26.0) * (4.0f64).powf(1.0 - X264_QCOMPRESS);
        assert!((x264_qscale2qp(qscale) - expected).abs() < 1e-9);
    }

    #[test]
    fn x264_crf_tracks_complexity_in_the_opposite_direction() {
        // Twice the running average complexity: the x264 curve coarsens the
        // picture (it will still spend more bits), the QP-scale curve refines
        // it.
        let mut x264 = CrfControl::new_x264(26);
        let mut qp_scale = CrfControl::new(26);
        assert_eq!(x264.qp_for_picture(10.0), 26);
        assert_eq!(qp_scale.qp_for_picture(10.0), 26);
        let x264_qp = x264.qp_for_picture(20.0);
        let qp_scale_qp = qp_scale.qp_for_picture(20.0);
        assert_eq!(x264_qp, 28); // 26 + 2.4
        assert_eq!(qp_scale_qp, 22); // 26 - 3.6 rounds to 22
        assert!(x264_qp > 26 && qp_scale_qp < 26);
    }

    #[test]
    fn x264_crf_clamps_to_the_h264_qp_range() {
        let mut high = CrfControl::new_x264(49);
        high.qp_for_picture(10.0);
        assert_eq!(high.qp_for_picture(10_000.0), 51);
        let mut low = CrfControl::new_x264(2);
        low.qp_for_picture(10.0);
        assert_eq!(low.qp_for_picture(0.0), 0);
    }

    #[test]
    fn crf_mode_selects_the_curve() {
        assert_eq!(CrfMode::default(), CrfMode::QpScale);
        assert_ne!(CrfMode::QpScale, CrfMode::X264RateFactor);
        // The same complexity step moves the two curves in opposite
        // directions around the target.
        let mut qp_scale = CrfControl::new(26);
        let mut x264 = CrfControl::new_x264(26);
        qp_scale.qp_for_picture(10.0);
        x264.qp_for_picture(10.0);
        assert!(qp_scale.qp_for_picture(40.0) < 26);
        assert!(x264.qp_for_picture(40.0) > 26);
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
    fn crf_reset_restarts_the_complexity_reference() {
        let mut crf = CrfControl::new(26);
        crf.qp_for_picture(10.0);
        crf.qp_for_picture(10_000.0);
        assert!(crf.log2_ref.is_some());
        crf.reset();
        assert_eq!(crf.log2_ref, None);
        assert_eq!(crf.last_qp, 26);
        // The first picture after a reset seeds the reference again instead
        // of being adapted against the previous session's average.
        assert_eq!(crf.qp_for_picture(500.0), 26);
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
    fn vbv_reset_refills_the_bucket() {
        let mut vbv = Vbv::new(vbv_config(100_000, 8_000));
        vbv.record(1_000_000, 25.0);
        assert_eq!(vbv.fullness, 0.0);
        assert_eq!(vbv.qp_offset(), 9);
        vbv.reset();
        assert_eq!(vbv.fullness, 8_000.0);
        assert_eq!(vbv.qp_offset(), 0);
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
