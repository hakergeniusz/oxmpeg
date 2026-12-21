//! Monotonic clock helpers.
//!
//! Intervals and timeouts must be measured with [`Instant`] (monotonic), never
//! with [`SystemTime`](std::time::SystemTime): the wall clock jumps on NTP
//! steps and manual changes, so an elapsed time computed from it can go
//! backwards, expire early, or never expire. FFmpeg draws the same line
//! between `av_gettime_relative()` (monotonic) and `av_gettime()` (wall
//! clock), see `libavutil/time.c`.

use std::time::{Duration, Instant};

/// A monotonic deadline.
///
/// Backed by an [`Instant`], so it is immune to wall-clock jumps, and built
/// with checked arithmetic, so an oversized timeout cannot panic in
/// `Instant`'s `Add` implementation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Deadline(Option<Instant>);

impl Deadline {
    /// No deadline: it never expires.
    pub(crate) const NEVER: Self = Self(None);

    /// A deadline `timeout` from now.
    ///
    /// A timeout too large to represent as an `Instant` becomes
    /// [`Deadline::NEVER`] instead of panicking.
    pub(crate) fn after(timeout: Duration) -> Self {
        Self(Instant::now().checked_add(timeout))
    }

    /// Whether the deadline has passed.
    pub(crate) fn expired(self) -> bool {
        self.0.is_some_and(|deadline| Instant::now() >= deadline)
    }

    /// Time left before the deadline, or `None` when there is no deadline or
    /// it has already passed.
    pub(crate) fn remaining(self) -> Option<Duration> {
        self.0?.checked_duration_since(Instant::now())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oversized_timeout_never_expires_instead_of_panicking() {
        // `Instant::now() + Duration::MAX` panics; the deadline must not.
        assert_eq!(Deadline::after(Duration::MAX), Deadline::NEVER);
        assert!(!Deadline::NEVER.expired());
        assert_eq!(Deadline::NEVER.remaining(), None);
    }

    #[test]
    fn deadline_counts_down_monotonically() {
        let deadline = Deadline::after(Duration::from_secs(60));
        assert!(!deadline.expired());
        let left = deadline.remaining().expect("deadline is in the future");
        assert!(left <= Duration::from_secs(60));
        assert!(!left.is_zero());
    }

    #[test]
    fn zero_timeout_is_already_expired() {
        let deadline = Deadline::after(Duration::ZERO);
        assert!(deadline.expired());
        assert_eq!(deadline.remaining(), None);
    }
}
