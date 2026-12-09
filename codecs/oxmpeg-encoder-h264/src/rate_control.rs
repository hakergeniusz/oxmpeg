//! Bitrate-based rate control for the H.264 encoder.
//!
//! VBV-lite model: the target for one picture is
//! `target_bits_per_frame = bitrate / framerate`. Picture sizes feed an
//! exponential moving average (alpha 1/4, so an IDR spike decays over a
//! few pictures instead of pinning the QP). After each picture the QP is
//! adjusted integrally by the log-domain error of that average:
//!
//! ```text
//! qp += clamp(K * log2(ema_bits / target_bits_per_frame), -6, +6)
//! ```
//!
//! clamped to 0..=51, with K = 3. Integral action drives the long-run
//! average onto the target without assuming a particular rate-vs-QP slope
//! for the content; the per-step clamp keeps one outlier (typically the
//! first IDR) from jumping the QP. The first picture uses the `qp` option
//! (the base QP); there is no measurement yet. With no target bitrate the
//! controller is absent and QP stays fixed at the base value.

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
    /// QP state before rounding, integral in the log-domain error.
    current_qp: f64,
    ema_bits: Option<f64>,
    frames: u64,
    total_bits: u64,
}

impl RateControl {
    pub fn new(bitrate_bps: u64, fps: f64, base_qp: u8) -> Self {
        Self {
            target_bits_per_frame: bitrate_bps as f64 / fps,
            current_qp: f64::from(base_qp),
            ema_bits: None,
            frames: 0,
            total_bits: 0,
        }
    }

    /// QP for the next picture: the base QP until the first measurement.
    pub fn qp_for_next(&self) -> u8 {
        self.current_qp.round().clamp(0.0, 51.0) as u8
    }

    /// Record one coded picture of `bits` bits and adjust the QP.
    pub fn record(&mut self, bits: u64) {
        let bits = bits as f64;
        let ema = match self.ema_bits {
            None => bits,
            Some(ema) => EMA_ALPHA * bits + (1.0 - EMA_ALPHA) * ema,
        };
        self.ema_bits = Some(ema);
        let delta = (RC_GAIN * (ema.max(1.0) / self.target_bits_per_frame).log2())
            .clamp(-MAX_QP_STEP, MAX_QP_STEP);
        self.current_qp = (self.current_qp + delta).clamp(0.0, 51.0);
        self.frames += 1;
        self.total_bits += bits as u64;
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
        let rc = RateControl::new(100_000, 25.0, 26);
        assert_eq!(rc.qp_for_next(), 26);
    }

    #[test]
    fn overspending_raises_qp_and_underspending_lowers_it() {
        // Target 4000 bits/frame. A 16000-bit moving average is 4x target:
        // delta = 3 * log2(4) = +6 QP (the per-step clamp bound).
        let mut rc = RateControl::new(100_000, 25.0, 26);
        rc.record(16_000);
        assert_eq!(rc.qp_for_next(), 32);
        // A 1000-bit average is 1/4 target: delta = -6 QP.
        let mut rc = RateControl::new(100_000, 25.0, 26);
        rc.record(1_000);
        assert_eq!(rc.qp_for_next(), 20);
    }

    #[test]
    fn adjustments_accumulate_integrally() {
        // Two consecutive 4x-target pictures move QP by 6 each time.
        let mut rc = RateControl::new(100_000, 25.0, 26);
        rc.record(16_000);
        rc.record(16_000);
        assert_eq!(rc.qp_for_next(), 38);
    }

    #[test]
    fn on_target_keeps_qp() {
        let mut rc = RateControl::new(100_000, 25.0, 30);
        rc.record(4_000);
        assert_eq!(rc.qp_for_next(), 30);
    }

    #[test]
    fn qp_is_clamped_to_the_h264_range() {
        let mut rc = RateControl::new(100_000, 25.0, 26);
        rc.record(1_000_000_000);
        assert_eq!(rc.qp_for_next(), 32); // One clamped step first.
        for _ in 0..10 {
            rc.record(1_000_000_000);
        }
        assert_eq!(rc.qp_for_next(), 51);
        let mut rc = RateControl::new(100_000, 25.0, 26);
        rc.record(1);
        for _ in 0..10 {
            rc.record(1);
        }
        assert_eq!(rc.qp_for_next(), 0);
    }

    #[test]
    fn moving_average_decays_an_idr_spike() {
        let mut rc = RateControl::new(100_000, 25.0, 26);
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
