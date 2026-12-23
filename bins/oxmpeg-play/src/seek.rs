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

/// Convert a timestamp in `time_base` units to seconds.
pub fn timestamp_to_seconds(ts: i64, time_base: Rational) -> f64 {
    if time_base.num <= 0 || time_base.den <= 0 {
        return 0.0;
    }
    ts as f64 * f64::from(time_base.num) / f64::from(time_base.den)
}

/// Index of the chapter containing `pos` (seconds), or `None` before the
/// first chapter.
///
/// Mirrors ffplay's `current_chapter()`, which walks the chapters in
/// container order and returns `i - 1` (so -1 before the first one). The
/// caller only needs the "which chapter are we in" answer, so the -1 is
/// modelled as `None`.
pub fn current_chapter(starts: &[f64], pos: f64) -> Option<usize> {
    let mut i = 0;
    while i < starts.len() && pos >= starts[i] {
        i += 1;
    }
    i.checked_sub(1)
}

/// Target of ffplay's `seek_chapter(index)`: the chapter index clamped to the
/// list and its start time, or `None` when the index is past the last chapter
/// (ffplay returns without seeking there).
pub fn chapter_target(starts: &[f64], index: isize) -> Option<(usize, f64)> {
    let index = index.max(0) as usize;
    starts.get(index).map(|&start| (index, start))
}

/// Display-side pause and frame-step state.
///
/// Mirrors the `paused`/`step` pair of ffplay flags: a seek while paused
/// unpauses and shows exactly one frame (`step_to_next_frame`), and the next
/// displayed frame re-pauses playback. `toggle` is a user pause/unpause and
/// cancels a pending step.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PauseState {
    paused: bool,
    step: bool,
}

impl PauseState {
    pub fn is_paused(&self) -> bool {
        self.paused
    }

    /// Whether a one-frame step is in flight.
    pub fn is_stepping(&self) -> bool {
        self.step
    }

    /// ffplay's `toggle_pause()`: flip pause and cancel a pending step.
    pub fn toggle(&mut self) {
        self.paused = !self.paused;
        self.step = false;
    }

    /// ffplay's `step_to_next_frame()`: if paused, unpause, then show one frame.
    pub fn step_to_next_frame(&mut self) {
        self.paused = false;
        self.step = true;
    }

    /// ffplay's read-thread seek completion: `if (is->paused)
    /// step_to_next_frame(is)`.
    pub fn on_seeked(&mut self) {
        if self.paused {
            self.step_to_next_frame();
        }
    }

    /// ffplay's `video_refresh()` tail: `if (is->step && !is->paused)
    /// stream_toggle_pause(is)`. Returns true when the step just re-paused
    /// playback (the caller then applies the pause side effects).
    pub fn on_frame_displayed(&mut self) -> bool {
        if self.step && !self.paused {
            self.paused = true;
            return true;
        }
        false
    }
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
    fn timestamp_to_seconds_inverts_seconds_to_timestamp() {
        let tb = Rational::new(1, 1000);
        assert!((timestamp_to_seconds(2000, tb) - 2.0).abs() < 1e-9);
        assert!((timestamp_to_seconds(seconds_to_timestamp(1.5, tb), tb) - 1.5).abs() < 1e-9);
        assert_eq!(timestamp_to_seconds(5, Rational::new(0, 1)), 0.0);
    }

    #[test]
    fn current_chapter_matches_ffplay() {
        let starts = [0.0, 5.0, 12.0];
        assert_eq!(current_chapter(&starts, -1.0), None);
        assert_eq!(current_chapter(&starts, 0.0), Some(0));
        assert_eq!(current_chapter(&starts, 4.999), Some(0));
        assert_eq!(current_chapter(&starts, 5.0), Some(1));
        assert_eq!(current_chapter(&starts, 19.0), Some(2));
        assert_eq!(current_chapter(&[], 3.0), None);
    }

    #[test]
    fn chapter_target_clamps_like_ffplay() {
        let starts = [0.0, 5.0, 12.0];
        // PageUp from before the first chapter: current -1, +1 -> chapter 0.
        assert_eq!(chapter_target(&starts, -1 + 1), Some((0, 0.0)));
        // PageDown from chapter 0: index -1 clamps to 0 (ffplay seeks to 0 again).
        assert_eq!(chapter_target(&starts, 0 - 1), Some((0, 0.0)));
        assert_eq!(chapter_target(&starts, 1 + 1), Some((2, 12.0)));
        // Past the last chapter: ffplay returns without seeking.
        assert_eq!(chapter_target(&starts, 2 + 1), None);
        assert_eq!(chapter_target(&[], 0), None);
    }

    #[test]
    fn next_chapter_seek_lands_on_the_chapter_start() {
        let starts = [0.0, 5.0, 12.0];
        // PageUp while chapter 0 plays: current + 1 resolves to chapter 1's
        // exact start, which is the timestamp the handler seeks to.
        let current = current_chapter(&starts, 3.2).unwrap() as isize;
        assert_eq!(chapter_target(&starts, current + 1), Some((1, 5.0)));
        // PageDown from chapter 1 goes back to chapter 0's start.
        let current = current_chapter(&starts, 6.0).unwrap() as isize;
        assert_eq!(chapter_target(&starts, current - 1), Some((0, 0.0)));
        // From before the first chapter, PageUp still lands on chapter 0.
        let current = current_chapter(&starts, -1.0)
            .map(|i| i as isize)
            .unwrap_or(-1);
        assert_eq!(chapter_target(&starts, current + 1), Some((0, 0.0)));
    }

    #[test]
    fn pause_state_matches_ffplay_step_semantics() {
        let mut p = PauseState::default();
        assert!(!p.is_paused());

        // Seek while playing: nothing changes.
        p.on_seeked();
        assert!(!p.is_paused());
        assert!(!p.is_stepping());

        // Pause, then seek: unpause and step exactly one frame.
        p.toggle();
        assert!(p.is_paused());
        p.on_seeked();
        assert!(!p.is_paused());
        assert!(p.is_stepping());

        // The displayed frame re-pauses; the step flag stays set like ffplay.
        assert!(p.on_frame_displayed());
        assert!(p.is_paused());
        assert!(!p.on_frame_displayed());

        // A user toggle clears the step.
        p.toggle();
        assert!(!p.is_paused());
        assert!(!p.is_stepping());
    }

    #[test]
    fn step_key_unpauses_only_when_paused() {
        let mut p = PauseState::default();
        p.step_to_next_frame();
        assert!(!p.is_paused());
        assert!(p.is_stepping());
        assert!(p.on_frame_displayed());
        assert!(p.is_paused());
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
