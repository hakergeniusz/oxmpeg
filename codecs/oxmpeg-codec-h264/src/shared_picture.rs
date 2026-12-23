#![deny(unsafe_op_in_unsafe_fn)]
#![allow(unsafe_code)] // verified FFmpeg-derived SIMD/FFI/tile-threading kernels
// Thread-safe picture with row-level progress tracking for frame-level threading.
//
// One writer thread decodes rows top-to-bottom, calling `publish_row()` after
// each MB row. Reader threads (decoding later frames) call `wait_for_row()`
// before accessing reference pixels.
//
// Reference: FFmpeg libavcodec/pthread_frame.c (ff_thread_report_progress,
// ff_thread_await_progress), OXMPEG_SYNTHESIS.md §4 (hybrid spin→condvar).

use std::cell::UnsafeCell;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use crate::deblock::PictureBuffer;

/// Progress sentinel: all rows decoded + deblocked.
pub const PROGRESS_COMPLETE: i32 = i32::MAX;

// ---------------------------------------------------------------------------
// BufferPool — reuse PictureBuffer allocations across frames
// ---------------------------------------------------------------------------

/// Geometry and sample format requested from the buffer pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PictureFormat {
    pub width: u32,
    pub height: u32,
    pub mb_width: u32,
    pub mb_height: u32,
    pub uv_fill: u8,
    pub bit_depth: u8,
    pub chroma_format_idc: u8,
}

/// Pool of reusable PictureBuffers to avoid per-frame malloc/free.
///
/// Lives on `H264Decoder`. On resolution change, the pool is flushed
/// (mismatched buffers are dropped, not recycled).
pub struct BufferPool {
    free: Vec<PictureBuffer>,
    width: u32,
    height: u32,
    bit_depth: u8,
    chroma_format_idc: u8,
}

impl Default for BufferPool {
    fn default() -> Self {
        Self::new()
    }
}

impl BufferPool {
    pub fn new() -> Self {
        Self {
            free: Vec::new(),
            width: 0,
            height: 0,
            bit_depth: 8,
            chroma_format_idc: 1,
        }
    }

    /// Acquire a buffer of the given dimensions, pre-filled with `y_fill` / `uv_fill`.
    /// Returns a pooled buffer if one is available and dimensions match;
    /// otherwise allocates fresh.
    pub fn acquire(&mut self, format: PictureFormat) -> PictureBuffer {
        let PictureFormat {
            width,
            height,
            mb_width,
            mb_height,
            uv_fill,
            bit_depth,
            chroma_format_idc,
        } = format;

        // Resolution or sample-format change: flush all pooled buffers.
        if width != self.width
            || height != self.height
            || bit_depth != self.bit_depth
            || chroma_format_idc != self.chroma_format_idc
        {
            self.free.clear();
            self.width = width;
            self.height = height;
            self.bit_depth = bit_depth;
            self.chroma_format_idc = chroma_format_idc;
        }

        // Chroma geometry from H.264 Table 6-1. 4:2:2 has full chroma height;
        // 4:4:4 has full chroma width as well.
        let (shift_w, shift_h) = match chroma_format_idc {
            1 => (1, 1),
            2 => (1, 0),
            3 => (0, 0),
            _ => (1, 1),
        };
        let uv_stride = (width >> shift_w) as usize;
        let uv_height = (height >> shift_h) as usize;

        // Mid-grey for high bit depth is 1 << (bit_depth - 1), not 128.
        let uv_fill16 = if bit_depth > 8 {
            1u16 << (bit_depth - 1)
        } else {
            u16::from(uv_fill)
        };

        if let Some(mut buf) = self.free.pop() {
            // Reuse: fill with zeros (luma) and uv_fill (chroma)
            buf.y.fill(0);
            buf.u.fill(uv_fill);
            buf.v.fill(uv_fill);
            if buf.is_high_depth() {
                buf.y16.fill(0);
                buf.u16.fill(uv_fill16);
                buf.v16.fill(uv_fill16);
            }
            buf
        } else {
            // Fresh allocation. High bit depths also get full-precision planes.
            let y_stride = width as usize;
            let (y16, u16, v16) = if bit_depth > 8 {
                (
                    vec![0u16; y_stride * height as usize],
                    vec![uv_fill16; uv_stride * uv_height],
                    vec![uv_fill16; uv_stride * uv_height],
                )
            } else {
                (Vec::new(), Vec::new(), Vec::new())
            };
            PictureBuffer {
                y: vec![0u8; y_stride * height as usize],
                u: vec![uv_fill; uv_stride * uv_height],
                v: vec![uv_fill; uv_stride * uv_height],
                y16,
                u16,
                v16,
                y_stride,
                uv_stride,
                width,
                height,
                mb_width,
                mb_height,
                bit_depth,
                chroma_format_idc,
            }
        }
    }

    /// Return a buffer to the pool for reuse.
    pub fn reclaim(&mut self, buf: PictureBuffer) {
        // Only keep buffers that match current dimensions
        if buf.width == self.width
            && buf.height == self.height
            && buf.bit_depth == self.bit_depth
            && buf.chroma_format_idc == self.chroma_format_idc
            && !buf.y.is_empty()
        {
            self.free.push(buf);
        }
    }
}

/// Thread-safe picture with row-level progress tracking.
///
/// SAFETY: Concurrent access is mediated by `row_progress`:
/// - Writer has exclusive access to rows > row_progress
/// - Readers may access rows <= row_progress.load(Acquire)
///
/// The `UnsafeCell` is needed because the decoder writes individual rows and
/// publishes progress while reference-frame readers consume published rows on
/// other threads. Every access goes through the `unsafe fn` accessors below,
/// which document the row-level contract callers must uphold.
pub struct SharedPicture {
    data: UnsafeCell<PictureBuffer>,
    /// Per-field row progress in frame MB rows: `[0]` top field, `[1]` bottom
    /// field. `-1` = nothing published, `PROGRESS_COMPLETE` = done.
    ///
    /// PAFF fields are decoded one after the other into the same frame buffer:
    /// the top field owns even MB rows and the bottom field odd rows. A single
    /// counter would have to regress when the other field takes over (the
    /// bottom field starts at row 1 after the top field published the last even
    /// row), and readers blocked on the regressed value hung (HCHP3_HHI_A).
    /// Two counters, one per parity, never regress; both are additionally
    /// max-stored so `mark_complete()` racing a field publish cannot lower them.
    row_progress: [AtomicI32; 2],
    mb_height: u32,
    // For blocking wait when spin is insufficient
    progress_mutex: Mutex<()>,
    progress_cond: Condvar,
    /// If set, the buffer returns to this pool when the last Arc drops.
    return_to: Option<Arc<Mutex<BufferPool>>>,
}

// SAFETY: `PictureBuffer` contains only owned `Vec`s and integer fields, so
// it is itself `Send + Sync`. The `UnsafeCell<PictureBuffer>` is reachable
// only through `data()` / `data_mut()`, which are `unsafe fn` with an explicit
// row-level contract: the writer publishes rows with a `Release` store and
// readers observe them with `Acquire` loads (or block on the condvar), so no
// two threads ever touch the same byte concurrently. `Mutex`, `Condvar` and
// `Arc<Mutex<BufferPool>>` are thread-safe by construction. The known
// whole-struct aliasing limitation of this design is recorded in
// docs/SAFETY_AUDIT.md.
unsafe impl Sync for SharedPicture {}

impl SharedPicture {
    pub fn new(pic: PictureBuffer) -> Arc<Self> {
        let mb_height = pic.mb_height;
        Arc::new(Self {
            data: UnsafeCell::new(pic),
            row_progress: [AtomicI32::new(-1), AtomicI32::new(-1)],
            mb_height,
            progress_mutex: Mutex::new(()),
            progress_cond: Condvar::new(),
            return_to: None,
        })
    }

    /// Create a SharedPicture that returns its buffer to `pool` on drop.
    pub fn new_pooled(pic: PictureBuffer, pool: &Arc<Mutex<BufferPool>>) -> Arc<Self> {
        let mb_height = pic.mb_height;
        Arc::new(Self {
            data: UnsafeCell::new(pic),
            row_progress: [AtomicI32::new(-1), AtomicI32::new(-1)],
            mb_height,
            progress_mutex: Mutex::new(()),
            progress_cond: Condvar::new(),
            return_to: Some(Arc::clone(pool)),
        })
    }

    /// Get a shared reference to the inner PictureBuffer.
    ///
    /// # Safety
    ///
    /// Caller must only access pixel rows that have been published
    /// (rows <= self.row_progress.load(Ordering::Acquire)). For fully-complete
    /// pictures (PROGRESS_COMPLETE), all access is safe.
    ///
    /// `UnsafeCell::get()` on a live `&self` returns a non-null, aligned
    /// pointer to the initialized `PictureBuffer` owned by this allocation;
    /// the borrow of `self` keeps it alive for as long as the returned
    /// reference can be used. The returned `&PictureBuffer` must not coexist
    /// with a `&mut PictureBuffer` from `data_mut()` on the same picture.
    pub unsafe fn data(&self) -> &PictureBuffer {
        // SAFETY: `self.data.get()` is never null and the pointee was fully
        // initialized by `new` / `new_pooled`. The caller upholds the row
        // protocol above, and the borrow checker ties the reference to
        // `&self`, so the buffer cannot be freed while it is in use.
        unsafe { &*self.data.get() }
    }

    /// Get a mutable reference to the inner PictureBuffer.
    ///
    /// # Safety
    ///
    /// Caller must be the sole writer, accessing rows > row_progress.
    /// Only the decode thread for this picture should call this.
    /// This returns `&mut` from `&self` via `UnsafeCell`, which is the
    /// standard interior mutability pattern for concurrent data structures.
    ///
    /// The pointer is non-null and aligned because the buffer is owned by
    /// `self`. The returned `&mut PictureBuffer` must not overlap any live
    /// `&PictureBuffer` obtained from `data()` on the same picture.
    // Justification: returning `&mut` from `&self` is the documented
    // sole-writer capability for the row-level decode protocol. The method is
    // `unsafe`, so callers explicitly opt into that contract.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn data_mut(&self) -> &mut PictureBuffer {
        // SAFETY: as above. `UnsafeCell` is the only legal way to hand out
        // mutable access through a shared reference; the caller guarantees
        // no other shared or mutable reference to this buffer is live.
        unsafe { &mut *self.data.get() }
    }

    /// Called by decode thread after completing MB row `row` of a frame
    /// picture (both fields of that row are final).
    pub fn publish_row(&self, row: i32) {
        self.publish_row_parity(row, 3);
    }

    /// Called by decode thread after completing field row `row` (a frame MB
    /// row) of a PAFF picture. `bottom` selects the field parity counter.
    pub fn publish_field_row(&self, row: i32, bottom: bool) {
        self.publish_row_parity(row, if bottom { 2 } else { 1 });
    }

    /// Mark one field of a PAFF picture as fully decoded + deblocked.
    pub fn mark_field_complete(&self, bottom: bool) {
        self.publish_field_row(PROGRESS_COMPLETE, bottom);
    }

    /// Publish `row` for the fields selected by the `parity` bitmask
    /// (1 = top, 2 = bottom, 3 = both). Max-store keeps progress monotonic
    /// even when a field-complete marker races a lower row publish from the
    /// other field.
    fn publish_row_parity(&self, row: i32, parity: u8) {
        if parity & 1 != 0 {
            self.row_progress[0].fetch_max(row, Ordering::Release);
        }
        if parity & 2 != 0 {
            self.row_progress[1].fetch_max(row, Ordering::Release);
        }
        self.progress_cond.notify_all();
    }

    /// True when a frame reader of MB row `row` can proceed.
    ///
    /// Frame row `row` contains top-field row `row/2` and bottom-field row
    /// `(row-1)/2`, so the top counter must have reached the even row
    /// `row & !1` and the bottom counter the odd row `row` (or `row - 1`
    /// when `row` is even).
    fn frame_row_ready(&self, row: i32) -> bool {
        let top_req = row & !1;
        let bottom_req = if row & 1 == 0 { row - 1 } else { row };
        self.row_progress[0].load(Ordering::Acquire) >= top_req
            && self.row_progress[1].load(Ordering::Acquire) >= bottom_req
    }

    fn field_row_ready(&self, row: i32, bottom: bool) -> bool {
        self.row_progress[usize::from(bottom)].load(Ordering::Acquire) >= row
    }

    /// Called by reader threads before accessing reference pixels from frame
    /// MB row `row`. Uses hybrid spin → condvar strategy (OXMPEG_SYNTHESIS §4).
    pub fn wait_for_row(&self, row: i32) {
        self.wait_until(row, 3);
    }

    /// Called by reader threads before accessing reference pixels from field
    /// MB row `row` (a frame MB row) of a PAFF reference.
    pub fn wait_for_field_row(&self, row: i32, bottom: bool) {
        self.wait_until(row, if bottom { 2 } else { 1 });
    }

    fn ready(&self, row: i32, parity: u8) -> bool {
        match parity {
            1 => self.field_row_ready(row, false),
            2 => self.field_row_ready(row, true),
            _ => self.frame_row_ready(row),
        }
    }

    fn wait_until(&self, row: i32, parity: u8) {
        // Fast path: already done
        if self.ready(row, parity) {
            return;
        }

        // Phase 1: brief spin (microsecond waits)
        let mut spin = 0;
        while !self.ready(row, parity) && spin < 100 {
            spin += 1;
            std::hint::spin_loop();
        }
        if self.ready(row, parity) {
            return;
        }

        // Phase 2: condvar wait (millisecond+ waits)
        let mut guard = self.progress_mutex.lock().unwrap();
        while !self.ready(row, parity) {
            guard = self.progress_cond.wait(guard).unwrap();
        }
    }

    /// Mark picture as fully complete (all rows decoded + deblocked).
    pub fn mark_complete(&self) {
        self.publish_row(PROGRESS_COMPLETE);
    }

    pub fn is_complete(&self) -> bool {
        self.row_progress[0].load(Ordering::Relaxed) == PROGRESS_COMPLETE
            && self.row_progress[1].load(Ordering::Relaxed) == PROGRESS_COMPLETE
    }

    pub fn mb_height(&self) -> u32 {
        self.mb_height
    }
}

impl Drop for SharedPicture {
    fn drop(&mut self) {
        if let Some(pool) = self.return_to.take() {
            // SAFETY: `Drop` runs only after the last `Arc` reference is
            // gone, so `&mut self` is exclusive and no `data()` /
            // `data_mut()` borrow can be live. `UnsafeCell::get_mut` is safe
            // with `&mut self`, and `PictureBuffer::empty()` leaves the cell
            // holding a valid value.
            let buf = std::mem::replace(self.data.get_mut(), PictureBuffer::empty());
            if let Ok(mut pool) = pool.lock() {
                pool.reclaim(buf);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// PicHandle — transparent Deref wrapper for current-frame decode
// ---------------------------------------------------------------------------

/// Handle to the current frame's picture during decode.
///
/// Derefs to `PictureBuffer` transparently, so `ctx.pic.y[offset]` works
/// without any changes to mb.rs, mc.rs, intra_pred.rs. Holds an
/// `Arc<SharedPicture>` that can be extracted for DPB storage.
pub struct PicHandle {
    shared: Arc<SharedPicture>,
}

impl PicHandle {
    pub fn new(pic: PictureBuffer) -> Self {
        Self {
            shared: SharedPicture::new(pic),
        }
    }

    /// Create a PicHandle whose buffer returns to `pool` when all references drop.
    pub fn new_pooled(pic: PictureBuffer, pool: &Arc<Mutex<BufferPool>>) -> Self {
        Self {
            shared: SharedPicture::new_pooled(pic, pool),
        }
    }

    /// Extract the inner `Arc<SharedPicture>` (consumes the handle).
    /// Used when storing in the DPB after decode + deblock.
    pub fn into_shared(self) -> Arc<SharedPicture> {
        self.shared
    }

    /// Get the Arc for cloning (e.g., for in-flight ref pic lists).
    pub fn shared(&self) -> &Arc<SharedPicture> {
        &self.shared
    }

    /// Signal a row is decoded (delegates to SharedPicture).
    pub fn publish_row(&self, row: i32) {
        self.shared.publish_row(row);
    }

    /// Signal a PAFF field row is decoded (delegates to SharedPicture).
    pub fn publish_field_row(&self, row: i32, bottom: bool) {
        self.shared.publish_field_row(row, bottom);
    }

    /// Mark one PAFF field as fully decoded.
    pub fn mark_field_complete(&self, bottom: bool) {
        self.shared.mark_field_complete(bottom);
    }

    /// Mark picture as fully complete.
    pub fn mark_complete(&self) {
        self.shared.mark_complete();
    }
}

impl Deref for PicHandle {
    type Target = PictureBuffer;

    fn deref(&self) -> &PictureBuffer {
        // SAFETY: During decode, only one PicHandle exists per frame and the
        // decode thread is the sole writer. The frame is not yet in any DPB
        // reference list, so no other thread can call `data()` on it. The
        // `Arc<SharedPicture>` keeps the storage alive for as long as the
        // returned reference can be used (bounded by `&self`).
        unsafe { self.shared.data() }
    }
}

impl DerefMut for PicHandle {
    fn deref_mut(&mut self) -> &mut PictureBuffer {
        // SAFETY: `&mut self` guarantees this is the only live borrow of this
        // PicHandle, and there is exactly one PicHandle per frame. The frame
        // has not been published to the DPB yet, so no reader thread can be
        // observing it through `data()`. The `Arc` keeps the storage alive.
        unsafe { self.shared.data_mut() }
    }
}

// ---------------------------------------------------------------------------
// RefPic - a reference list entry with field parity
// ---------------------------------------------------------------------------

/// A single entry in a reference picture list.
///
/// FFmpeg's `H264Ref` carries both a pointer to the underlying `H264Picture`
/// and a `reference` bitmask describing which field the entry represents.
/// Complementary field pairs appear twice in a field-mode ref list (once
/// per field), so the parity must travel with the list entry rather than
/// living on the picture itself.
///
/// `parity` follows FFmpeg's `picture_structure` convention:
/// - `1` = top field
/// - `2` = bottom field
/// - `3` = full frame (both fields)
#[derive(Clone)]
pub struct RefPic {
    pub pic: Arc<SharedPicture>,
    pub parity: u8,
    /// Effective POC of this reference (field POC for field entries).
    pub poc: i32,
    /// frame_num of the underlying picture (for debugging / pic_num maths).
    pub frame_num: u32,
}

impl std::ops::Deref for RefPic {
    type Target = SharedPicture;
    fn deref(&self) -> &Self::Target {
        &self.pic
    }
}

impl RefPic {
    /// Full-frame reference (the common case for progressive streams).
    pub fn frame(pic: Arc<SharedPicture>, poc: i32, frame_num: u32) -> Self {
        Self {
            pic,
            parity: 3,
            poc,
            frame_num,
        }
    }

    /// Field reference. `parity` is 1 (top) or 2 (bottom).
    pub fn field(pic: Arc<SharedPicture>, parity: u8, poc: i32, frame_num: u32) -> Self {
        debug_assert!(parity == 1 || parity == 2);
        Self {
            pic,
            parity,
            poc,
            frame_num,
        }
    }

    /// True when this entry is a single field (needs doubled-stride MC).
    #[inline]
    pub fn is_field(&self) -> bool {
        self.parity != 3
    }

    /// Wait until the rows needed to read MB row `mb_row` are published.
    ///
    /// `mb_row` is in the reference's own addressing, exactly as the MC call
    /// sites compute it: a field row for a single-field entry, a frame row
    /// otherwise. Field progress counters are stored in frame rows, so a
    /// field row `k` maps to frame row `2k` (top) or `2k + 1` (bottom).
    pub fn wait_for_mb_row(&self, mb_row: i32) {
        match self.parity {
            1 => self.pic.wait_for_field_row(2 * mb_row, false),
            2 => self.pic.wait_for_field_row(2 * mb_row + 1, true),
            _ => self.pic.wait_for_row(mb_row),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deblock::PictureBuffer;

    fn pic() -> Arc<SharedPicture> {
        SharedPicture::new(PictureBuffer::empty())
    }

    #[test]
    fn frame_row_needs_both_fields() {
        let p = pic();
        p.publish_field_row(4, false); // top field reached frame row 4
        assert!(!p.ready(4, 3), "bottom field row 3 is still missing");
        p.publish_field_row(3, true);
        assert!(p.ready(4, 3));
    }

    #[test]
    fn field_wait_is_parity_specific() {
        let p = pic();
        p.publish_field_row(10, false);
        assert!(p.ready(10, 1), "top field row 10 is published");
        assert!(!p.ready(10, 2), "bottom field row 10 is not");
    }

    #[test]
    fn progress_never_regresses_after_complete() {
        let p = pic();
        p.mark_complete();
        // A late publish from the other field must not lower progress.
        p.publish_field_row(0, true);
        assert!(p.is_complete());
        assert!(p.ready(i32::MAX - 8, 3));
    }

    #[test]
    fn field_ref_wait_uses_frame_row_mapping() {
        let p = pic();
        p.publish_field_row(4, false); // top field rows 0 and 2 (frame rows)
        let top = RefPic::field(Arc::clone(&p), 1, 0, 0);
        top.wait_for_mb_row(2); // field row 2 -> frame row 4
        let bottom = RefPic::field(Arc::clone(&p), 2, 1, 0);
        p.publish_field_row(5, true);
        bottom.wait_for_mb_row(2); // field row 2 -> frame row 5
    }
}
