//! Threading support for the HEVC decoder.
//!
//! Entropy decode stays serial: one [`crate::decoder::CtuDecoder`] owns the
//! picture and the CABAC state while walking CTBs in tile-scan order, so WPP
//! row threads or frame-level threads would first need a shared-picture
//! rewrite of every prediction and reconstruction path (the H.264 decoder's
//! `shared_picture.rs` model). The post-decode filter stage is different:
//! deblocking and SAO for CTB `(row, col)` only read what the row above has
//! already finished (FFmpeg's one-CTB delay), so `filter.rs` runs it as a
//! CTB-row wavefront guarded by [`RowProgress`].
//!
//! `OXMPEG_THREADS` selects the worker count, the same variable the H.264
//! decoder reads: `1` forces the serial path, `0`/unset means auto (up to
//! `MAX_FILTER_THREADS`), and any other value is clamped.

use std::sync::atomic::{AtomicUsize, Ordering};

/// Upper bound on filter worker threads. The filter stage saturates well
/// before this; the cap only keeps `OXMPEG_THREADS=64` from spawning 64
/// threads on a small picture.
pub(crate) const MAX_FILTER_THREADS: usize = 8;

/// Number of filter worker threads to use.
///
/// Reads `OXMPEG_THREADS` (1 = single-threaded, 0 or unset = auto).
pub(crate) fn decode_thread_count() -> usize {
    if let Some(n) = std::env::var("OXMPEG_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        // 0 means auto, exactly like the H.264 decoder.
        if n != 0 {
            return n.clamp(1, MAX_FILTER_THREADS);
        }
    }
    std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, MAX_FILTER_THREADS))
        .unwrap_or(2)
}

/// Per-CTB-row progress for the filter wavefront.
///
/// `progress[row]` is the number of CTBs of `row` that have been fully
/// filtered. A worker handling CTB `(row, col)` waits until
/// `progress[row - 1] >= col + 2` (clamped to the row length): the row above
/// has finished the CTBs whose samples, saved SAO borders and SAO parameters
/// the current CTB can read or write (FFmpeg's `SHIFT_CTB_WPP` delay of two
/// CTBs; see `hevcdec.c:hls_decode_entry_wpp`).
pub(crate) struct RowProgress {
    rows: Vec<AtomicUsize>,
    ctb_width: usize,
}

impl RowProgress {
    pub(crate) fn new(rows: usize, ctb_width: usize) -> Self {
        Self {
            rows: (0..rows).map(|_| AtomicUsize::new(0)).collect(),
            ctb_width,
        }
    }

    /// Wait until CTB `(row, col)` may start, per the wavefront contract.
    pub(crate) fn wait(&self, row: usize, col: usize) {
        if row == 0 {
            return;
        }
        let need = (col + 2).min(self.ctb_width);
        let above = &self.rows[row - 1];
        let mut spins = 0u32;
        while above.load(Ordering::Acquire) < need {
            if spins < 128 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::yield_now();
            }
        }
    }

    /// Publish that CTB `(row, col)` is fully filtered.
    pub(crate) fn publish(&self, row: usize, col: usize) {
        self.rows[row].store(col + 1, Ordering::Release);
    }

    /// Unblock every waiter on `row` after an error aborted it.
    pub(crate) fn abort(&self, row: usize) {
        self.rows[row].store(self.ctb_width, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thread_count_clamps() {
        // The env var is process-wide; this only checks the parser shape of
        // the explicit branch through a temporary value.
        let parsed = |v: &str| -> Option<usize> {
            v.parse::<usize>()
                .ok()
                .filter(|&n| n != 0)
                .map(|n| n.clamp(1, MAX_FILTER_THREADS))
        };
        assert_eq!(parsed("1"), Some(1));
        assert_eq!(parsed("0"), None);
        assert_eq!(parsed("4"), Some(4));
        assert_eq!(parsed("64"), Some(MAX_FILTER_THREADS));
    }

    #[test]
    fn row_progress_wavefront() {
        let p = RowProgress::new(3, 4);
        // Row 0 never waits.
        p.wait(0, 0);
        p.publish(0, 0);
        p.publish(0, 1);
        // Row 1, col 0 needs row 0 through col 1.
        p.wait(1, 0);
        // A later column needs more of the row above; abort unblocks it.
        p.abort(0);
        p.wait(1, 3);
    }
}
