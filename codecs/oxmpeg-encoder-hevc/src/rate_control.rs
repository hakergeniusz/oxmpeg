//! Bitrate-based rate control for the HEVC encoder.
//!
//! Per-picture feedback: the target for one picture is
//! `target_bits_per_frame = bitrate / framerate`. Coded picture sizes feed an
//! exponential moving average (alpha 1/4, so an IDR spike decays over a few
//! pictures instead of pinning the QP), and after each picture the QP moves by
//! the log-domain error of that average:
//!
//! ```text
//! qp += clamp(K * log2(ema_bits / target_bits_per_frame), -6, +6)
//! ```
//!
//! clamped to 1..=51. QP 0 is the encoder's lossless I_PCM fallback, which
//! rate control never selects: at 8 bits per sample it would blow any
//! bitrate target. Integral action drives the long-run average onto the
//! target without assuming a rate-vs-QP slope for the content; the per-step
//! clamp keeps one outlier (typically the first IDR) from jumping the QP.
//!
//! I pictures are coded `i_qp_offset` QP away from the controller's base QP
//! (default -2, i.e. finer): they are references for every later picture, so
//! spending a little more on them pays off downstream. B pictures are coded
//! `b_qp_offset` QP away (default +3, i.e. coarser): nothing predicts from
//! them, so at equal rate their quality can be traded for bits the anchors
//! spend better. The controller state still tracks the base QP, and the
//! feedback sees each picture's true cost, so a coarser B picture lowers the
//! base QP for the anchors that follow it.
//!
//! An optional VBV model adds a soft leaky-bucket constraint: a bucket of
//! `vbv_bufsize` bits drains by each picture and refills at `vbv_maxrate`
//! bits per second. While the bucket is below half full, the QP correction
//! gains a proportional term that pushes QP up so it refills; a healthy
//! bucket adds nothing.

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
/// Lowest QP rate control may choose (QP 0 is the lossless I_PCM fallback).
pub const MIN_QP: i32 = 1;
/// Highest QP rate control may choose.
pub const MAX_QP: i32 = 51;
/// Default I-picture QP offset, in QP units.
pub const DEFAULT_I_QP_OFFSET: i32 = -2;
/// Default B-picture QP offset, in QP units. Measured on 192-frame 176x144
/// clips at QP 26/30/34/40 rate points: +3 gains 0.54..0.75 dB over no offset
/// at +0.4..0.9% bits, while +4 adds only ~0.07 dB for another ~0.5% bits.
pub const DEFAULT_B_QP_OFFSET: i32 = 3;
/// Largest magnitude of a picture-type QP offset.
pub const MAX_QP_OFFSET: i32 = 12;

/// Which picture type one coded picture is, for the QP offsets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PictureKind {
    I,
    P,
    B,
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
/// `1/N` builder time base with 2 <= N <= 480 (the raw-input convention; a
/// 1/1 time base is the builder default, not a frame rate), then
/// [`DEFAULT_FPS`]. A stream time base such as 1/90000 is not a frame rate,
/// so it falls through to the default instead of targeting ~0 bits/frame.
pub fn resolve_fps(builder: &EncoderBuilder) -> Result<f64> {
    for key in ["framerate", "fps"] {
        if let Some(raw) = builder.options.get(key) {
            return parse_fps(raw);
        }
    }
    let tb = builder.time_base;
    if tb.num == 1 && (2..=480).contains(&tb.den) {
        return Ok(f64::from(tb.den));
    }
    Ok(DEFAULT_FPS)
}

/// Resolve the I-picture QP offset: `i_qp_offset` option, clamped to
/// `-MAX_QP_OFFSET..=MAX_QP_OFFSET`, default [`DEFAULT_I_QP_OFFSET`].
pub fn resolve_i_qp_offset(builder: &EncoderBuilder) -> i32 {
    resolve_qp_offset(builder, "i_qp_offset", DEFAULT_I_QP_OFFSET)
}

/// Resolve the B-picture QP offset: `b_qp_offset` option, clamped to
/// `-MAX_QP_OFFSET..=MAX_QP_OFFSET`, default [`DEFAULT_B_QP_OFFSET`].
pub fn resolve_b_qp_offset(builder: &EncoderBuilder) -> i32 {
    resolve_qp_offset(builder, "b_qp_offset", DEFAULT_B_QP_OFFSET)
}

fn resolve_qp_offset(builder: &EncoderBuilder, key: &str, default: i32) -> i32 {
    builder
        .options
        .get_i64(key)
        .unwrap_or(i64::from(default))
        .clamp(-i64::from(MAX_QP_OFFSET), i64::from(MAX_QP_OFFSET)) as i32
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
/// target bitrate; with only a maximum rate the bucket holds one second.
pub fn resolve_vbv(builder: &EncoderBuilder, bitrate_bps: u64) -> Result<Option<VbvConfig>> {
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
            maxrate_bps: bitrate_bps,
            bufsize_bits: bufsize,
        }),
        (Some(maxrate), Some(bufsize)) => Some(VbvConfig {
            maxrate_bps: maxrate,
            bufsize_bits: bufsize,
        }),
    })
}

/// Soft VBV leaky bucket; see the module docs.
#[derive(Debug, Clone)]
struct Vbv {
    maxrate_bps: f64,
    bufsize_bits: f64,
    /// Bits in the bucket after the last picture.
    fullness: f64,
}

impl Vbv {
    fn new(config: VbvConfig) -> Self {
        Self {
            maxrate_bps: config.maxrate_bps as f64,
            bufsize_bits: config.bufsize_bits as f64,
            fullness: config.bufsize_bits as f64,
        }
    }

    /// Bits the bucket gains between two pictures.
    fn inflow(&self, fps: f64) -> f64 {
        self.maxrate_bps / fps
    }
}

/// Per-session rate controller; see the module docs for the model.
#[derive(Debug, Clone)]
pub struct RateControl {
    target_bits_per_frame: f64,
    fps: f64,
    /// QP state before rounding, integral in the log-domain error.
    current_qp: f64,
    ema_bits: Option<f64>,
    frames: u64,
    total_bits: u64,
    i_qp_offset: i32,
    b_qp_offset: i32,
    vbv: Option<Vbv>,
}

impl RateControl {
    /// Controller for `bitrate_bps` at `fps`, starting from `base_qp` and
    /// coding I pictures `i_qp_offset` and B pictures `b_qp_offset` QP off
    /// the base.
    pub fn new(
        bitrate_bps: u64,
        fps: f64,
        base_qp: i32,
        i_qp_offset: i32,
        b_qp_offset: i32,
    ) -> Self {
        Self {
            target_bits_per_frame: bitrate_bps as f64 / fps,
            fps,
            current_qp: f64::from(base_qp),
            ema_bits: None,
            frames: 0,
            total_bits: 0,
            i_qp_offset: i_qp_offset.clamp(-MAX_QP_OFFSET, MAX_QP_OFFSET),
            b_qp_offset: b_qp_offset.clamp(-MAX_QP_OFFSET, MAX_QP_OFFSET),
            vbv: None,
        }
    }

    /// Attach the soft VBV constraint.
    pub fn with_vbv(mut self, config: VbvConfig) -> Self {
        self.vbv = Some(Vbv::new(config));
        self
    }

    /// QP for the next picture: the base QP until the first measurement, plus
    /// the picture-type offset (I or B pictures; P pictures use the base).
    pub fn qp_for_picture(&self, kind: PictureKind) -> i32 {
        let offset = match kind {
            PictureKind::I => self.i_qp_offset,
            PictureKind::P => 0,
            PictureKind::B => self.b_qp_offset,
        };
        (self.current_qp.round() as i32 + offset).clamp(MIN_QP, MAX_QP)
    }

    /// Record one coded picture of `bits` bits and adjust the QP.
    pub fn record(&mut self, bits: u64) {
        let bits = bits as f64;
        let ema = match self.ema_bits {
            None => bits,
            Some(ema) => EMA_ALPHA * bits + (1.0 - EMA_ALPHA) * ema,
        };
        self.ema_bits = Some(ema);
        let mut error = (ema.max(1.0) / self.target_bits_per_frame).log2();
        if let Some(vbv) = &mut self.vbv {
            let inflow = vbv.inflow(self.fps);
            let before = vbv.fullness + inflow;
            vbv.fullness = (before - bits).clamp(0.0, vbv.bufsize_bits);
            // Protective level term: below half full, raise QP so the bucket
            // refills; a healthy bucket adds nothing (the bitrate term alone
            // then owns the long-run average).
            let setpoint = vbv.bufsize_bits / 2.0;
            error += (setpoint / vbv.fullness.max(1.0)).log2().clamp(0.0, 3.0);
        }
        let delta = (RC_GAIN * error).clamp(-MAX_QP_STEP, MAX_QP_STEP);
        self.current_qp = (self.current_qp + delta).clamp(MIN_QP as f64, MAX_QP as f64);
        self.frames += 1;
        self.total_bits += bits as u64;
    }

    /// Pictures recorded so far.
    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// Mean achieved bitrate over the pictures recorded so far, in bits/s.
    /// `None` before the first picture.
    pub fn achieved_bitrate(&self) -> Option<f64> {
        if self.frames == 0 {
            None
        } else {
            Some(self.total_bits as f64 * self.fps / self.frames as f64)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_core::codec_id::CodecId;
    use oxmpeg_core::media_type::MediaType;

    fn builder() -> EncoderBuilder {
        EncoderBuilder::new(CodecId::Hevc, MediaType::Video)
    }

    #[test]
    fn first_picture_uses_base_qp() {
        let rc = RateControl::new(100_000, 25.0, 26, DEFAULT_I_QP_OFFSET, DEFAULT_B_QP_OFFSET);
        assert_eq!(rc.qp_for_picture(PictureKind::P), 26);
    }

    #[test]
    fn overspending_raises_qp_and_underspending_lowers_it() {
        // Target 4000 bits/frame. A 16000-bit moving average is 4x target:
        // delta = 3 * log2(4) = +6 QP (the per-step clamp bound).
        let mut rc = RateControl::new(100_000, 25.0, 26, 0, 0);
        rc.record(16_000);
        assert_eq!(rc.qp_for_picture(PictureKind::P), 32);
        // A 1000-bit average is 1/4 target: delta = -6 QP.
        let mut rc = RateControl::new(100_000, 25.0, 26, 0, 0);
        rc.record(1_000);
        assert_eq!(rc.qp_for_picture(PictureKind::P), 20);
    }

    #[test]
    fn adjustments_accumulate_integrally() {
        // Two consecutive 4x-target pictures move QP by 6 each time.
        let mut rc = RateControl::new(100_000, 25.0, 26, 0, 0);
        rc.record(16_000);
        rc.record(16_000);
        assert_eq!(rc.qp_for_picture(PictureKind::P), 38);
    }

    #[test]
    fn on_target_keeps_qp() {
        let mut rc = RateControl::new(100_000, 25.0, 30, 0, 0);
        rc.record(4_000);
        assert_eq!(rc.qp_for_picture(PictureKind::P), 30);
    }

    #[test]
    fn qp_is_clamped_to_the_lossy_range() {
        let mut rc = RateControl::new(100_000, 25.0, 26, 0, 0);
        rc.record(1_000_000_000);
        assert_eq!(rc.qp_for_picture(PictureKind::P), 32); // One clamped step first.
        for _ in 0..10 {
            rc.record(1_000_000_000);
        }
        assert_eq!(rc.qp_for_picture(PictureKind::P), MAX_QP);
        // QP 0 (lossless I_PCM) is never selected.
        let mut rc = RateControl::new(100_000, 25.0, 26, 0, 0);
        rc.record(1);
        for _ in 0..10 {
            rc.record(1);
        }
        assert_eq!(rc.qp_for_picture(PictureKind::P), MIN_QP);
    }

    #[test]
    fn i_picture_offset_applies_to_idr_only_and_clamps() {
        let rc = RateControl::new(100_000, 25.0, 26, -2, 0);
        assert_eq!(rc.qp_for_picture(PictureKind::I), 24);
        assert_eq!(rc.qp_for_picture(PictureKind::P), 26);
        // Near the bottom of the range the offset saturates at MIN_QP.
        let rc = RateControl::new(100_000, 25.0, 2, -12, 0);
        assert_eq!(rc.qp_for_picture(PictureKind::I), MIN_QP);
        assert_eq!(rc.qp_for_picture(PictureKind::P), 2);
    }

    #[test]
    fn b_picture_offset_applies_to_b_pictures_only_and_clamps() {
        let rc = RateControl::new(100_000, 25.0, 26, -2, 2);
        assert_eq!(rc.qp_for_picture(PictureKind::B), 28);
        assert_eq!(rc.qp_for_picture(PictureKind::P), 26);
        assert_eq!(rc.qp_for_picture(PictureKind::I), 24);
        // Near the top of the range the offset saturates at MAX_QP.
        let rc = RateControl::new(100_000, 25.0, 50, 0, 12);
        assert_eq!(rc.qp_for_picture(PictureKind::B), MAX_QP);
        // Near the bottom it saturates at MIN_QP.
        let rc = RateControl::new(100_000, 25.0, 2, 12, -12);
        assert_eq!(rc.qp_for_picture(PictureKind::B), MIN_QP);
    }

    #[test]
    fn moving_average_decays_an_idr_spike() {
        let mut rc = RateControl::new(100_000, 25.0, 26, 0, 0);
        rc.record(40_000); // IDR spike: 10x target.
        let after_spike = rc.qp_for_picture(PictureKind::P);
        assert!(after_spike > 26);
        for _ in 0..40 {
            rc.record(4_000); // Steady on-target pictures.
        }
        // The error decays to zero, so the QP stops moving (integral action
        // holds the correction), instead of staying pinned high.
        let settled = rc.qp_for_picture(PictureKind::P);
        for _ in 0..10 {
            rc.record(4_000);
        }
        assert_eq!(rc.qp_for_picture(PictureKind::P), settled);
        assert_eq!(rc.frames(), 51);
    }

    #[test]
    fn vbv_bucket_drains_and_refills() {
        // 100 kbit/s, 25 fps: 4000 bits/frame inflow; bucket 4000 bits.
        let mut rc = RateControl::new(100_000, 25.0, 26, 0, 0).with_vbv(VbvConfig {
            maxrate_bps: 100_000,
            bufsize_bits: 4_000,
        });
        rc.record(4_000);
        assert_eq!(rc.vbv.as_ref().unwrap().fullness, 4_000.0);
        // A huge picture drains the bucket to empty instead of going negative.
        rc.record(1_000_000);
        assert_eq!(rc.vbv.as_ref().unwrap().fullness, 0.0);
    }

    #[test]
    fn vbv_low_buffer_raises_qp_beyond_the_bitrate_term() {
        // Same picture size with and without VBV: a nearly drained bucket
        // must add a positive correction on top of the bitrate term.
        let bits = 7_900; // Just under target plus one bucket refill.
        let mut plain = RateControl::new(100_000, 25.0, 26, 0, 0);
        let mut with = RateControl::new(100_000, 25.0, 26, 0, 0).with_vbv(VbvConfig {
            maxrate_bps: 100_000,
            bufsize_bits: 4_000,
        });
        plain.record(bits);
        with.record(bits);
        assert!(with.qp_for_picture(PictureKind::P) > plain.qp_for_picture(PictureKind::P));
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
        let mut b = builder();
        assert_eq!(resolve_bitrate(&b).unwrap(), None);
        b.options.set("bitrate", "250000");
        assert_eq!(resolve_bitrate(&b).unwrap(), Some(250_000));
        b.bit_rate = 400_000;
        assert_eq!(resolve_bitrate(&b).unwrap(), Some(400_000));
        b.bit_rate = -1;
        assert!(resolve_bitrate(&b).is_err());
    }

    #[test]
    fn fps_resolution_order() {
        let mut b = builder();
        assert_eq!(resolve_fps(&b).unwrap(), DEFAULT_FPS);
        b.time_base = oxmpeg_core::rational::Rational::new(1, 30);
        assert_eq!(resolve_fps(&b).unwrap(), 30.0);
        b.options.set("fps", "24000/1001");
        assert!((resolve_fps(&b).unwrap() - 23.976_023_976).abs() < 1e-6);
    }

    #[test]
    fn vbv_resolution_defaults() {
        let mut b = builder();
        assert_eq!(resolve_vbv(&b, 600_000).unwrap(), None);
        // Buffer size alone: refill at the target bitrate.
        b.options.set("bufsize", "120000");
        assert_eq!(
            resolve_vbv(&b, 600_000).unwrap(),
            Some(VbvConfig {
                maxrate_bps: 600_000,
                bufsize_bits: 120_000
            })
        );
        // Max rate alone: one second of bucket.
        let mut b = builder();
        b.options.set("maxrate", "800000");
        assert_eq!(
            resolve_vbv(&b, 600_000).unwrap(),
            Some(VbvConfig {
                maxrate_bps: 800_000,
                bufsize_bits: 800_000
            })
        );
        b.options.set("vbv_maxrate", "900000");
        b.options.set("vbv_bufsize", "180000");
        assert_eq!(
            resolve_vbv(&b, 600_000).unwrap(),
            Some(VbvConfig {
                maxrate_bps: 900_000,
                bufsize_bits: 180_000
            })
        );
        b.options.set("vbv_bufsize", "0");
        assert!(resolve_vbv(&b, 600_000).is_err());
    }

    #[test]
    fn i_qp_offset_resolution_clamps() {
        let mut b = builder();
        assert_eq!(resolve_i_qp_offset(&b), DEFAULT_I_QP_OFFSET);
        b.options.set("i_qp_offset", "4");
        assert_eq!(resolve_i_qp_offset(&b), 4);
        b.options.set("i_qp_offset", "-99");
        assert_eq!(resolve_i_qp_offset(&b), -MAX_QP_OFFSET);
    }

    #[test]
    fn b_qp_offset_resolution_clamps() {
        let mut b = builder();
        assert_eq!(resolve_b_qp_offset(&b), DEFAULT_B_QP_OFFSET);
        b.options.set("b_qp_offset", "-3");
        assert_eq!(resolve_b_qp_offset(&b), -3);
        b.options.set("b_qp_offset", "99");
        assert_eq!(resolve_b_qp_offset(&b), MAX_QP_OFFSET);
    }
}
