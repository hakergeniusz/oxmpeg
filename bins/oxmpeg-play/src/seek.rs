//! Seek support shared by the player and its scripted test harness.
//!
//! The player follows ffplay's serial mechanism: a seek bumps a global
//! serial, packets and decoded frames keep the serial they were produced
//! under, and consumers discard anything older than the current serial.
//! The pieces here do not depend on the GPU or the audio device, so they
//! can be exercised headlessly by unit tests and by `--seek-test`.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use oxmpeg_core::rational::Rational;

/// A consumer-side view of the playback serial.
///
/// The read thread bumps the serial after a successful demuxer seek; every
/// packet is tagged with the serial that was current when it was read, and
/// decoded frames inherit their packet's serial. Accepting only the current
/// serial is what discards the frames and audio buffered before the seek.
#[derive(Clone)]
pub struct SerialGate {
    serial: Arc<AtomicU64>,
}

impl SerialGate {
    pub fn new(serial: Arc<AtomicU64>) -> Self {
        Self { serial }
    }

    /// The serial a consumer should currently accept.
    pub fn current(&self) -> u64 {
        self.serial.load(Ordering::Acquire)
    }

    /// Whether data tagged with `serial` still belongs to the current epoch.
    pub fn accepts(&self, serial: u64) -> bool {
        serial == self.current()
    }

    /// Advance to a new epoch (read thread only, after a successful seek).
    pub fn bump(&self) -> u64 {
        self.serial.fetch_add(1, Ordering::AcqRel) + 1
    }
}

/// Clamp an absolute seek target into the known media range.
///
/// `duration` is in seconds; a non-positive duration means "unknown" and only
/// the lower bound is applied.
pub fn clamp_target(target: f64, duration: f64) -> f64 {
    let target = if target.is_finite() { target } else { 0.0 };
    let target = target.max(0.0);
    if duration > 0.0 && target > duration {
        duration
    } else {
        target
    }
}

/// Convert seconds to a timestamp in `time_base` units.
pub fn seconds_to_timestamp(secs: f64, time_base: Rational) -> i64 {
    if time_base.num <= 0 || time_base.den <= 0 || !secs.is_finite() {
        return 0;
    }
    (secs * f64::from(time_base.den) / f64::from(time_base.num)) as i64
}

/// Measurements collected for one seek epoch (the span between two seeks).
#[derive(Debug, Default, Clone, PartialEq)]
pub struct EpochStats {
    /// Video frames accepted from the epoch's serial.
    pub frames: usize,
    /// PTS of the first accepted video frame.
    pub first_pts: Option<f64>,
    /// PTS of the last accepted video frame.
    pub last_pts: Option<f64>,
    /// PTS of the first accepted audio chunk.
    pub first_audio_pts: Option<f64>,
    /// PTS of the last accepted audio chunk.
    pub last_audio_pts: Option<f64>,
    /// Frames that arrived with an older serial and were discarded.
    pub stale_frames: usize,
    /// Accepted frames whose PTS went backwards.
    pub out_of_order: usize,
    /// Largest |video pts - latest audio pts| seen once both had data.
    pub max_av_delta: f64,
}

/// Per-epoch verifier used by the scripted seek test.
///
/// It mirrors the player's filtering rule (accept only the current serial)
/// and records what a broken serial gate or a broken seek would look like:
/// stale frames, non-monotonic timestamps, and A/V PTS drift.
pub struct EpochVerifier {
    current: u64,
    last_audio_pts: Option<f64>,
    stats: EpochStats,
}

impl EpochVerifier {
    pub fn new(serial: u64) -> Self {
        Self {
            current: serial,
            last_audio_pts: None,
            stats: EpochStats::default(),
        }
    }

    /// Record a video frame delivered by the decode thread.
    ///
    /// Returns true when the frame belongs to the current epoch.
    pub fn on_video(&mut self, serial: u64, pts: f64) -> bool {
        if serial != self.current {
            self.stats.stale_frames += 1;
            return false;
        }
        self.stats.frames += 1;
        if self.stats.first_pts.is_none() {
            self.stats.first_pts = Some(pts);
        }
        if let Some(last) = self.stats.last_pts
            && pts + 1e-6 < last
        {
            self.stats.out_of_order += 1;
        }
        self.stats.last_pts = Some(pts);
        if let Some(audio) = self.last_audio_pts {
            self.stats.max_av_delta = self.stats.max_av_delta.max((pts - audio).abs());
        }
        true
    }

    /// Record an audio chunk delivered by the decode thread.
    pub fn on_audio(&mut self, serial: u64, pts: f64) {
        if serial != self.current {
            return;
        }
        if self.stats.first_audio_pts.is_none() {
            self.stats.first_audio_pts = Some(pts);
        }
        self.stats.last_audio_pts = Some(pts);
        self.last_audio_pts = Some(pts);
        if let Some(video) = self.stats.last_pts {
            self.stats.max_av_delta = self.stats.max_av_delta.max((video - pts).abs());
        }
    }

    /// Finish the epoch and return its measurements.
    pub fn finish(self) -> EpochStats {
        self.stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    fn gate() -> SerialGate {
        SerialGate::new(Arc::new(AtomicU64::new(0)))
    }

    #[test]
    fn gate_accepts_only_the_current_serial() {
        let gate = gate();
        assert!(gate.accepts(0));
        assert!(!gate.accepts(1));
        assert_eq!(gate.bump(), 1);
        assert!(!gate.accepts(0));
        assert!(gate.accepts(1));
        gate.bump();
        assert!(!gate.accepts(1));
        assert!(gate.accepts(2));
    }

    #[test]
    fn clamp_target_bounds_both_ends() {
        assert_eq!(clamp_target(-3.0, 20.0), 0.0);
        assert_eq!(clamp_target(5.0, 20.0), 5.0);
        assert_eq!(clamp_target(25.0, 20.0), 20.0);
        assert_eq!(clamp_target(25.0, 0.0), 25.0);
        assert_eq!(clamp_target(f64::NAN, 20.0), 0.0);
    }

    #[test]
    fn seconds_to_timestamp_uses_the_time_base() {
        assert_eq!(seconds_to_timestamp(2.0, Rational::new(1, 1000)), 2000);
        assert_eq!(seconds_to_timestamp(1.5, Rational::new(1, 30)), 45);
        assert_eq!(seconds_to_timestamp(2.0, Rational::new(0, 1)), 0);
    }

    #[test]
    fn verifier_rejects_stale_serials_and_flags_backwards_pts() {
        let mut v = EpochVerifier::new(3);
        v.on_video(3, 10.0);
        v.on_video(2, 1.0); // stale: counted, never accepted
        v.on_video(3, 10.5);
        v.on_video(3, 10.25); // backwards
        let stats = v.finish();
        assert_eq!(stats.frames, 3);
        assert_eq!(stats.stale_frames, 1);
        assert_eq!(stats.first_pts, Some(10.0));
        assert_eq!(stats.last_pts, Some(10.25));
        assert_eq!(stats.out_of_order, 1);
    }

    #[test]
    fn verifier_measures_av_delta() {
        let mut v = EpochVerifier::new(0);
        v.on_audio(0, 5.0);
        v.on_video(0, 5.2);
        v.on_audio(0, 5.4);
        v.on_video(0, 5.1);
        let stats = v.finish();
        // Deltas: 5.2-5.0 = 0.2, |5.2-5.4| = 0.2, |5.1-5.4| = 0.3.
        assert!((stats.max_av_delta - 0.3).abs() < 1e-9);
    }

    #[test]
    fn verifier_starts_a_fresh_epoch_after_a_seek() {
        let mut v = EpochVerifier::new(0);
        v.on_video(0, 1.0);
        v.on_video(0, 2.0);
        let first = v.finish();

        let mut v = EpochVerifier::new(1);
        v.on_video(1, 9.0);
        v.on_video(0, 2.5); // in-flight frame from before the seek
        let second = v.finish();

        assert_eq!(first.frames, 2);
        assert_eq!(second.frames, 1);
        assert_eq!(second.stale_frames, 1);
        assert_eq!(second.first_pts, Some(9.0));
    }
}
