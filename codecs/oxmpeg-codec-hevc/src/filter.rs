//! Deblocking and sample adaptive offset filtering.
//!
//! FFmpeg reference: `libavcodec/hevc/filter.c`
//! (`deblocking_filter_CTB`, `sao_filter_CTB`, `copy_CTB_to_hv`) and
//! `libavcodec/h26x/h2656_{deblock,sao}_template.c`.
#![allow(unsafe_code)] // CTB-row wavefront sharing, documented at `FilterShared`

use oxmpeg_codec_hevc_dsp as dsp;
use oxmpeg_codec_hevc_dsp::sao::{
    SaoBorders, SaoEdgeFlags, SaoType, sao_band_filter, sao_edge_filter, sao_edge_restore,
};
use oxmpeg_codec_hevc_ps::{Pps, Sps};
use oxmpeg_codec_hevc_refs::{Mv, MvField, PredFlag, RefPicList};
use oxmpeg_core::Result;

use std::cell::UnsafeCell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::picture::Picture;
use crate::threading::{RowProgress, decode_thread_count};

/// Apply deblocking to all CTBs, then SAO to all CTBs. FFmpeg's one-CTB delay
/// guarantees that deblocking of a CTB is complete before SAO of that CTB
/// starts, so processing the whole picture in two passes is equivalent.
pub fn filter_picture(
    pic: &mut Picture,
    sps: &Sps,
    pps: &Pps,
    rpl: &[RefPicList; 2],
) -> Result<()> {
    let ctb_size = 1i32 << sps.log2_ctb_size;

    restore_pcm_boundary_strengths(pic, sps, rpl, pps);
    // A CTB-row wavefront is only worth its thread setup for pictures with
    // several CTB rows; see `threading.rs` for the model.
    let threads = decode_thread_count().min(sps.ctb_height as usize);
    if threads > 1 && sps.ctb_height >= 4 {
        return filter_picture_wavefront(pic, sps, pps, threads);
    }
    for ry in 0..sps.ctb_height as i32 {
        for rx in 0..sps.ctb_width as i32 {
            let ctb = (ry * sps.ctb_width as i32 + rx) as usize;
            // FFmpeg's deblocking_filter_CTB() uses the *left* CTB's
            // offsets for the horizontal edges in the first eight columns
            // of a CTB (filter.c:528-534, 586-587 and 651).
            let (left_beta, left_tc) = if rx > 0 {
                (pic.deblock_beta[ctb - 1], pic.deblock_tc[ctb - 1])
            } else {
                (0, 0)
            };
            deblock_ctb(
                pic,
                sps,
                pps,
                rx * ctb_size,
                ry * ctb_size,
                pic.deblock_beta[ctb],
                pic.deblock_tc[ctb],
                left_beta,
                left_tc,
            )?;
        }
    }

    if sps.sao_enabled {
        // FFmpeg's sao_filter_CTB() calls restore_tqb_pixels() after each
        // CTB when pcm_loop_filter_disabled (or transquant_bypass) is set:
        // SAO must not change I_PCM samples. Save them before the SAO pass
        // and write them back after it.
        let pcm_saved = save_pcm_samples(pic, sps, pps);

        // FFmpeg's `hevcdec.c:150-166` allocates one `sao_pixel_buffer_h/v`
        // pair per component. Each plane has its own width/height, so a
        // single shared buffer indexed with the component's plane size lets
        // one component's saved edge samples overwrite another's.
        let comp_count = if sps.chroma_format_idc != 0 { 3 } else { 1 };
        let mut sao_h = Vec::with_capacity(comp_count);
        let mut sao_v = Vec::with_capacity(comp_count);
        for c in 0..comp_count {
            let (pw, ph) = pic.plane_size[c];
            sao_h.push(vec![0u16; pw * 2 * sps.ctb_height as usize]);
            sao_v.push(vec![0u16; ph * 2 * sps.ctb_width as usize]);
        }
        for ry in 0..sps.ctb_height as i32 {
            for rx in 0..sps.ctb_width as i32 {
                sao_ctb(
                    pic,
                    sps,
                    pps,
                    &mut sao_h,
                    &mut sao_v,
                    rx * ctb_size,
                    ry * ctb_size,
                )?;
            }
        }
        restore_pcm_samples(pic, &pcm_saved);
    }
    Ok(())
}

/// Collect the I_PCM / transquant-bypass samples that SAO must not change
/// (`restore_tqb_pixels()` in FFmpeg's `sao_filter_CTB`).
fn save_pcm_samples(pic: &Picture, sps: &Sps, pps: &Pps) -> Vec<(usize, usize, u16)> {
    let pcmf =
        (sps.pcm_enabled && sps.pcm.pcm_loop_filter_disabled) || pps.transquant_bypass_enable_flag;
    let mut saved: Vec<(usize, usize, u16)> = Vec::new();
    if !pcmf {
        return saved;
    }
    let min_pu = 1usize << sps.log2_min_pu_size;
    let comp_count = if sps.chroma_format_idc != 0 { 3 } else { 1 };
    for py in 0..sps.min_pu_height as usize {
        for px in 0..pic.min_pu_width {
            if pic
                .is_pcm
                .get(py * pic.min_pu_width + px)
                .copied()
                .unwrap_or(0)
                == 0
            {
                continue;
            }
            let x0 = px << sps.log2_min_pu_size;
            let y0 = py << sps.log2_min_pu_size;
            for c in 0..comp_count {
                let (hs, vs) = if c == 0 {
                    (0, 0)
                } else {
                    (sps.hshift[c], sps.vshift[c])
                };
                let (pw, ph) = pic.plane_size[c];
                for j in 0..(min_pu >> vs) {
                    for i in 0..(min_pu >> hs) {
                        let x = (x0 >> hs) + i;
                        let y = (y0 >> vs) + j;
                        if x < pw && y < ph {
                            let idx = pic.index(c, x, y);
                            saved.push((c, idx, pic.planes[c][idx]));
                        }
                    }
                }
            }
        }
    }
    saved
}

/// Write back the samples collected by [`save_pcm_samples`].
fn restore_pcm_samples(pic: &mut Picture, saved: &[(usize, usize, u16)]) {
    for &(c, idx, value) in saved {
        pic.planes[c][idx] = value;
    }
}

/// CTB-row wavefront over the deblock and SAO passes.
///
/// Each pass runs up to `threads` workers, one CTB row at a time. Before
/// touching CTB `(row, col)` a worker waits until row `row - 1` has finished
/// `col + 1` (`RowProgress`), which is FFmpeg's one-CTB delay: the samples,
/// saved SAO borders and SAO parameters this CTB reads from the row above,
/// and the samples its top-edge deblocking writes into that row, all belong
/// to CTBs the row above has already finished. The two passes stay
/// sequential (all deblocking before any SAO), exactly like the serial path,
/// so every CTB sees the same samples in both.
fn filter_picture_wavefront(pic: &mut Picture, sps: &Sps, pps: &Pps, threads: usize) -> Result<()> {
    let ctb_w = sps.ctb_width as usize;
    let ctb_h = sps.ctb_height as usize;
    let ctb_size = 1i32 << sps.log2_ctb_size;

    // Pass 1: deblocking. Writes plane samples only; every table it reads is
    // complete before `filter_picture` runs.
    {
        let shared = FilterShared {
            pic: UnsafeCell::new(pic),
            sao_h: UnsafeCell::new(Vec::new()),
            sao_v: UnsafeCell::new(Vec::new()),
            progress: RowProgress::new(ctb_h, ctb_w),
            ctb_height: ctb_h,
        };
        run_row_wavefront(&shared, threads, |shared, row| {
            for rx in 0..ctb_w {
                shared.progress.wait(row, rx);
                // SAFETY: this worker owns CTB `(row, rx)`; the wavefront
                // wait above guarantees that the row above is finished with
                // every CTB whose samples this one reads or writes, and the
                // picture is filtered in CTB order within a row.
                let pic = unsafe { shared.pic_mut() };
                let ctb = row * ctb_w + rx;
                let (left_beta, left_tc) = if rx > 0 {
                    (pic.deblock_beta[ctb - 1], pic.deblock_tc[ctb - 1])
                } else {
                    (0, 0)
                };
                let res = deblock_ctb(
                    pic,
                    sps,
                    pps,
                    rx as i32 * ctb_size,
                    row as i32 * ctb_size,
                    pic.deblock_beta[ctb],
                    pic.deblock_tc[ctb],
                    left_beta,
                    left_tc,
                );
                shared.progress.publish(row, rx);
                res?;
            }
            Ok(())
        })?;
    }

    // Pass 2: SAO. Writes plane samples of its own CTB and its own `sao`
    // parameters; neighbours only read saved borders published by the
    // wavefront.
    if sps.sao_enabled {
        let pcm_saved = save_pcm_samples(pic, sps, pps);
        // FFmpeg's `hevcdec.c:150-166` allocates one `sao_pixel_buffer_h/v`
        // pair per component; each plane has its own width/height.
        let comp_count = if sps.chroma_format_idc != 0 { 3 } else { 1 };
        let mut sao_h = Vec::with_capacity(comp_count);
        let mut sao_v = Vec::with_capacity(comp_count);
        for c in 0..comp_count {
            let (pw, ph) = pic.plane_size[c];
            sao_h.push(vec![0u16; pw * 2 * ctb_h]);
            sao_v.push(vec![0u16; ph * 2 * ctb_w]);
        }
        {
            let shared = FilterShared {
                pic: UnsafeCell::new(pic),
                sao_h: UnsafeCell::new(sao_h),
                sao_v: UnsafeCell::new(sao_v),
                progress: RowProgress::new(ctb_h, ctb_w),
                ctb_height: ctb_h,
            };
            run_row_wavefront(&shared, threads, |shared, row| {
                for rx in 0..ctb_w {
                    shared.progress.wait(row, rx);
                    // SAFETY: as in the deblock pass. `sao_ctb` writes only
                    // CTB `(row, rx)` samples, `sao[row * ctb_w + rx]` and
                    // the saved-border segments of this CTB; the row above
                    // is finished with all of those for `col <= rx + 1`.
                    let pic = unsafe { shared.pic_mut() };
                    let sao_h = unsafe { shared.sao_h_mut() };
                    let sao_v = unsafe { shared.sao_v_mut() };
                    let res = sao_ctb(
                        pic,
                        sps,
                        pps,
                        sao_h,
                        sao_v,
                        rx as i32 * ctb_size,
                        row as i32 * ctb_size,
                    );
                    shared.progress.publish(row, rx);
                    res?;
                }
                Ok(())
            })?;
        }
        restore_pcm_samples(pic, &pcm_saved);
    }
    Ok(())
}

/// The picture and saved SAO borders, shared by the wavefront workers.
///
/// SAFETY: concurrent access is mediated by [`RowProgress`]: a worker owns
/// CTB `(row, col)` exclusively once `progress.wait(row, col)` returns, and
/// the wavefront dependency makes every cross-row read/write target a CTB the
/// row above has finished. Writes from different workers are therefore to
/// disjoint samples, table entries and border segments. As with the H.264
/// decoder's `SharedPicture` (docs/SAFETY_AUDIT.md), the references handed
/// out cover the whole struct while the actual accesses are disjoint.
struct FilterShared<'a> {
    pic: UnsafeCell<&'a mut Picture>,
    sao_h: UnsafeCell<Vec<Vec<u16>>>,
    sao_v: UnsafeCell<Vec<Vec<u16>>>,
    progress: RowProgress,
    ctb_height: usize,
}

// SAFETY: every field access goes through the wavefront contract above;
// `RowProgress` is atomic and `UnsafeCell` is the only interior mutability,
// handed out exclusively per CTB.
unsafe impl Sync for FilterShared<'_> {}

impl FilterShared<'_> {
    /// # Safety
    ///
    /// The caller must be the worker that passed `progress.wait(row, col)`
    /// for the CTB it is about to touch, and must not keep the reference
    /// across its `progress.publish`.
    #[allow(clippy::mut_from_ref)] // sole-writer capability of the wavefront
    unsafe fn pic_mut(&self) -> &mut Picture {
        // SAFETY: `UnsafeCell::get` is non-null and points at the live
        // picture borrowed for the scope; the wavefront gives this worker
        // exclusive access to the CTB it touches.
        unsafe { &mut **self.pic.get() }
    }

    /// # Safety
    ///
    /// As [`Self::pic_mut`]; additionally the caller owns the saved-border
    /// segments of its CTB.
    #[allow(clippy::mut_from_ref)]
    unsafe fn sao_h_mut(&self) -> &mut [Vec<u16>] {
        // SAFETY: as in `pic_mut`.
        unsafe { &mut *self.sao_h.get() }
    }

    /// # Safety
    ///
    /// As [`Self::sao_h_mut`].
    #[allow(clippy::mut_from_ref)]
    unsafe fn sao_v_mut(&self) -> &mut [Vec<u16>] {
        // SAFETY: as in `pic_mut`.
        unsafe { &mut *self.sao_v.get() }
    }
}

/// Run `f(shared, row)` for every CTB row on `threads` workers.
///
/// Rows are handed out dynamically. A failing row is aborted (its progress is
/// set to the row length) so rows below cannot wait forever; the first error
/// is returned after every worker has stopped.
fn run_row_wavefront<F>(shared: &FilterShared<'_>, threads: usize, f: F) -> Result<()>
where
    F: Fn(&FilterShared<'_>, usize) -> Result<()> + Sync,
{
    let next_row = AtomicUsize::new(0);
    let error: Mutex<Option<oxmpeg_core::Error>> = Mutex::new(None);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let row = next_row.fetch_add(1, Ordering::Relaxed);
                    if row >= shared.ctb_height {
                        break;
                    }
                    if let Err(e) = f(shared, row) {
                        shared.progress.abort(row);
                        let mut slot = error.lock().unwrap_or_else(|p| p.into_inner());
                        if slot.is_none() {
                            *slot = Some(e);
                        }
                        break;
                    }
                }
            });
        }
    });
    match error.into_inner().unwrap_or_else(|p| p.into_inner()) {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Replay FFmpeg's incremental filtering for an incomplete picture.
///
/// FFmpeg deblocks and SAOs each CTB one CTB behind the decoder
/// (`ff_hevc_hls_filters`, filter.c:1059), so a slice abandoned at CTB N
/// leaves only the CTBs up to roughly N - ctb_width - 1 filtered and the
/// rest untouched. Applying the same delayed schedule over the CTB ranges
/// that were actually decoded (in decode order, from `Picture::slice_ranges`)
/// reproduces FFmpeg's output, including its double-filtering quirks at
/// slice and tile ends.
pub fn filter_picture_partial(
    pic: &mut Picture,
    sps: &Sps,
    pps: &Pps,
    rpl: &[RefPicList; 2],
) -> Result<()> {
    restore_pcm_boundary_strengths(pic, sps, rpl, pps);
    let comp_count = if sps.chroma_format_idc != 0 { 3 } else { 1 };
    let mut sao_h = Vec::with_capacity(comp_count);
    let mut sao_v = Vec::with_capacity(comp_count);
    for c in 0..comp_count {
        let (pw, ph) = pic.plane_size[c];
        sao_h.push(vec![0u16; pw * 2 * sps.ctb_height as usize]);
        sao_v.push(vec![0u16; ph * 2 * sps.ctb_width as usize]);
    }
    let ctb_size = 1i32 << sps.log2_ctb_size;
    let ranges = std::mem::take(&mut pic.slice_ranges);
    for (start, stop) in ranges {
        for ts in start..stop {
            let rs = pps
                .tile
                .ctb_addr_ts_to_rs
                .get(ts as usize)
                .copied()
                .unwrap_or(ts as i32)
                .max(0) as usize;
            let x = (rs % sps.ctb_width as usize) as i32 * ctb_size;
            let y = (rs / sps.ctb_width as usize) as i32 * ctb_size;
            replay_filters(pic, sps, pps, &mut sao_h, &mut sao_v, x, y, rs)?;
        }
    }
    Ok(())
}

/// FFmpeg's `ff_hevc_hls_filters()`: run the delayed filters around the CTB
/// that was just decoded.
#[allow(clippy::too_many_arguments)]
fn replay_filters(
    pic: &mut Picture,
    sps: &Sps,
    pps: &Pps,
    sao_h: &mut [Vec<u16>],
    sao_v: &mut [Vec<u16>],
    x: i32,
    y: i32,
    trigger_rs: usize,
) -> Result<()> {
    let ctb_size = 1i32 << sps.log2_ctb_size;
    let x_end = x >= sps.width as i32 - ctb_size;
    let y_end = y >= sps.height as i32 - ctb_size;
    if y > 0 && x > 0 {
        replay_filter(
            pic,
            sps,
            pps,
            sao_h,
            sao_v,
            x - ctb_size,
            y - ctb_size,
            trigger_rs,
        )?;
    }
    if y > 0 && x_end {
        replay_filter(pic, sps, pps, sao_h, sao_v, x, y - ctb_size, trigger_rs)?;
    }
    if x > 0 && y_end {
        replay_filter(pic, sps, pps, sao_h, sao_v, x - ctb_size, y, trigger_rs)?;
    }
    // hls_decode_entry()/hls_decode_entry_wpp() filter the last CTB of the
    // picture once the decoder reaches it.
    if x + ctb_size >= sps.width as i32 && y + ctb_size >= sps.height as i32 {
        replay_filter(pic, sps, pps, sao_h, sao_v, x, y, trigger_rs)?;
    }
    Ok(())
}

/// FFmpeg's `ff_hevc_hls_filter()`: deblock one CTB, then run the delayed SAO.
#[allow(clippy::too_many_arguments)]
fn replay_filter(
    pic: &mut Picture,
    sps: &Sps,
    pps: &Pps,
    sao_h: &mut [Vec<u16>],
    sao_v: &mut [Vec<u16>],
    x: i32,
    y: i32,
    trigger_rs: usize,
) -> Result<()> {
    if x < 0 || y < 0 {
        return Ok(());
    }
    let ctb_size = 1i32 << sps.log2_ctb_size;
    let ctb = (y as usize >> sps.log2_ctb_size) * sps.ctb_width as usize
        + (x as usize >> sps.log2_ctb_size);
    // FFmpeg's deblocking_filter_CTB() uses the offsets of the slice bound to
    // the local context, i.e. the CTB that triggered the delayed call, not
    // the target CTB's own header.
    let beta = pic.deblock_beta.get(trigger_rs).copied().unwrap_or(0);
    let tc = pic.deblock_tc.get(trigger_rs).copied().unwrap_or(0);
    let (left_beta, left_tc) = if ctb > 0 {
        (pic.deblock_beta[ctb - 1], pic.deblock_tc[ctb - 1])
    } else {
        (0, 0)
    };
    deblock_ctb(pic, sps, pps, x, y, beta, tc, left_beta, left_tc)?;
    if !sps.sao_enabled {
        return Ok(());
    }
    // FFmpeg's SAO delay, ff_hevc_hls_filter() (filter.c:1030-1056).
    let x_end = x >= sps.width as i32 - ctb_size;
    let y_end = y >= sps.height as i32 - ctb_size;
    let mut x_delay = ctb_size;
    // Horizontal chroma deblocking leaves the last 8<<hshift luma columns of
    // a 16x16 CTB to the next CTB, so EO classes 0/2 need two CTBs of delay.
    if ctb_size == 16 && sps.hshift[1] != 0 {
        x_delay = 2 * ctb_size;
    }
    let x_sao = x - x_delay;
    if y > 0 && x_sao >= 0 {
        sao_ctb(pic, sps, pps, sao_h, sao_v, x_sao, y - ctb_size)?;
    }
    if x_sao >= 0 && y_end {
        sao_ctb(pic, sps, pps, sao_h, sao_v, x_sao, y)?;
    }
    if y > 0 && x_end {
        let mut x0 = (x_sao + ctb_size).max(0);
        while x0 <= x {
            sao_ctb(pic, sps, pps, sao_h, sao_v, x0, y - ctb_size)?;
            x0 += ctb_size;
        }
    }
    if x_end && y_end {
        let mut x0 = (x_sao + ctb_size).max(0);
        while x0 <= x {
            sao_ctb(pic, sps, pps, sao_h, sao_v, x0, y)?;
            x0 += ctb_size;
        }
    }
    Ok(())
}

/// FFmpeg's `hls_pcm_sample()` (hevcdec.c:1700) derives boundary strengths
/// for I_PCM CUs before reading the PCM samples. Oxmpeg's `decode_pcm()`
/// returns before the transform-tree path that normally calls
/// `boundary_strengths()`, so PCM CUs have zero strengths. Replay that step
/// from the per-PU PCM map and the stored CU depths before deblocking.
fn restore_pcm_boundary_strengths(pic: &mut Picture, sps: &Sps, rpl: &[RefPicList; 2], pps: &Pps) {
    if !sps.pcm_enabled {
        return;
    }
    let mut seen: Vec<(i32, i32, u32)> = Vec::new();
    for y in (0..sps.height as i32).step_by(1 << sps.log2_min_pu_size) {
        for x in (0..sps.width as i32).step_by(1 << sps.log2_min_pu_size) {
            let px = (x as u32 >> sps.log2_min_pu_size) as usize;
            let py = (y as u32 >> sps.log2_min_pu_size) as usize;
            if pic
                .is_pcm
                .get(py * pic.min_pu_width + px)
                .copied()
                .unwrap_or(0)
                == 0
            {
                continue;
            }
            let x_cb = (x as u32 >> sps.log2_min_cb_size) as usize;
            let y_cb = (y as u32 >> sps.log2_min_cb_size) as usize;
            let depth = pic
                .tab_ct_depth
                .get(y_cb * pic.min_cb_width + x_cb)
                .copied()
                .unwrap_or(0) as u32;
            let log2_cb = sps.log2_ctb_size.saturating_sub(depth);
            if log2_cb < sps.log2_min_cb_size {
                continue;
            }
            let size = 1i32 << log2_cb;
            let x0 = x & !(size - 1);
            let y0 = y & !(size - 1);
            if seen.contains(&(x0, y0, log2_cb)) {
                continue;
            }
            // FFmpeg's hls_pcm_sample() derives these strengths only when the
            // CU's slice has deblocking enabled (hevcdec.c:1699).
            let ctb = (y0 as usize >> sps.log2_ctb_size) * sps.ctb_width as usize
                + (x0 as usize >> sps.log2_ctb_size);
            if pic.deblock_disabled.get(ctb).copied().unwrap_or(0) != 0 {
                continue;
            }
            seen.push((x0, y0, log2_cb));
            let ctb = ((y0 as usize >> sps.log2_ctb_size) * sps.ctb_width as usize)
                + (x0 as usize >> sps.log2_ctb_size);
            let rpl_ctb = pic.tab_rpl.get(ctb).copied().unwrap_or(*rpl);
            boundary_strengths(pic, sps, &rpl_ctb, x0, y0, log2_cb, true, Some(pps));
        }
    }
}

/// Deblock one CTB (FFmpeg's `deblocking_filter_CTB`).
#[allow(clippy::too_many_arguments)] // mirrors FFmpeg's deblocking_filter_CTB inputs
fn deblock_ctb(
    pic: &mut Picture,
    sps: &Sps,
    pps: &Pps,
    x0: i32,
    y0: i32,
    beta_offset: i32,
    tc_offset: i32,
    left_beta_offset: i32,
    left_tc_offset: i32,
) -> Result<()> {
    let ctb_size = 1i32 << sps.log2_ctb_size;
    let width = sps.width as i32;
    let height = sps.height as i32;
    let x_end = (x0 + ctb_size).min(width);
    let y_end = (y0 + ctb_size).min(height);
    let mut x_end2;
    let bit_depth = sps.bit_depth as u8;

    // FFmpeg's deblocking_filter_CTB() (filter.c:524-527) sets `pcmf` when
    // PCM samples must not be filtered, and uses get_pcm() to build the
    // no_p/no_q masks passed to the loop filters. Without these masks the
    // deblocking filter changes samples inside and next to I_PCM CUs.
    let pcmf =
        (sps.pcm_enabled && sps.pcm.pcm_loop_filter_disabled) || pps.transquant_bypass_enable_flag;
    let is_pcm = |x: i32, y: i32| -> bool {
        if !pcmf || x < 0 || y < 0 {
            return false;
        }
        let px = (x as u32 >> sps.log2_min_pu_size) as usize;
        let py = (y as u32 >> sps.log2_min_pu_size) as usize;
        pic.is_pcm
            .get(py * pic.min_pu_width + px)
            .copied()
            .unwrap_or(0)
            != 0
    };

    for y in (y0..y_end).step_by(8) {
        // Vertical luma boundaries.
        let mut x = if x0 == 0 { 8 } else { x0 };
        while x < x_end {
            let bs0 = pic.bs_v_at(x as usize, y as usize);
            let bs1 = pic.bs_v_at(x as usize, (y + 4) as usize);
            if bs0 != 0 || bs1 != 0 {
                let qp = (qp_at(pic, sps, x - 1, y) + qp_at(pic, sps, x, y) + 1) >> 1;
                let beta = dsp::deblock::beta_from_qp(qp, beta_offset);
                let tc = [
                    if bs0 != 0 {
                        dsp::deblock::tc_from_qp(qp, bs0 as i32, tc_offset)
                    } else {
                        0
                    },
                    if bs1 != 0 {
                        dsp::deblock::tc_from_qp(qp, bs1 as i32, tc_offset)
                    } else {
                        0
                    },
                ];
                let base = pic.index(0, x as usize, y as usize);
                let no_p = [is_pcm(x - 1, y), is_pcm(x - 1, y + 4)];
                let no_q = [is_pcm(x, y), is_pcm(x, y + 4)];
                dsp::deblock::loop_filter_luma(
                    &mut pic.planes[0],
                    base,
                    1,
                    pic.stride[0] as isize,
                    beta,
                    &tc,
                    &no_p,
                    &no_q,
                    bit_depth,
                )
                .map_err(|e| oxmpeg_core::Error::Other(e.to_string()))?;
            }
            x += 8;
        }
        if y == 0 {
            continue;
        }
        x_end2 = x_end;
        if x_end2 != width {
            x_end2 -= 8;
        }
        // Horizontal luma boundaries.
        let mut x = if x0 == 0 { 0 } else { x0 - 8 };
        while x < x_end2 {
            let bs0 = pic.bs_h_at(x as usize, y as usize);
            let bs1 = pic.bs_h_at((x + 4) as usize, y as usize);
            if bs0 != 0 || bs1 != 0 {
                let qp = (qp_at(pic, sps, x, y - 1) + qp_at(pic, sps, x, y) + 1) >> 1;
                let (beta_offset, tc_offset) = if x >= x0 {
                    (beta_offset, tc_offset)
                } else {
                    (left_beta_offset, left_tc_offset)
                };
                let beta = dsp::deblock::beta_from_qp(qp, beta_offset);
                let tc = [
                    if bs0 != 0 {
                        dsp::deblock::tc_from_qp(qp, bs0 as i32, tc_offset)
                    } else {
                        0
                    },
                    if bs1 != 0 {
                        dsp::deblock::tc_from_qp(qp, bs1 as i32, tc_offset)
                    } else {
                        0
                    },
                ];
                let base = pic.index(0, x as usize, y as usize);
                let no_p = [is_pcm(x, y - 1), is_pcm(x + 4, y - 1)];
                let no_q = [is_pcm(x, y), is_pcm(x + 4, y)];
                dsp::deblock::loop_filter_luma(
                    &mut pic.planes[0],
                    base,
                    pic.stride[0] as isize,
                    1,
                    beta,
                    &tc,
                    &no_p,
                    &no_q,
                    bit_depth,
                )
                .map_err(|e| oxmpeg_core::Error::Other(e.to_string()))?;
            }
            x += 8;
        }
    }

    if sps.chroma_format_idc != 0 {
        for chroma in 1..=2 {
            let h = 1i32 << sps.hshift[chroma];
            let v = 1i32 << sps.vshift[chroma];
            let c = chroma;
            let bd = sps.bit_depth_chroma as u8;
            let mut y = y0;
            while y < y_end {
                let mut x = if x0 == 0 { 8 * h } else { x0 };
                while x < x_end {
                    let bs0 = pic.bs_v_at(x as usize, y as usize);
                    let bs1 = pic.bs_v_at(x as usize, (y + 4 * v) as usize);
                    if bs0 == 2 || bs1 == 2 {
                        let qp0 = (qp_at(pic, sps, x - 1, y) + qp_at(pic, sps, x, y) + 1) >> 1;
                        let qp1 =
                            (qp_at(pic, sps, x - 1, y + 4 * v) + qp_at(pic, sps, x, y + 4 * v) + 1)
                                >> 1;
                        let c_tc = [
                            if bs0 == 2 {
                                dsp::deblock::chroma_tc(
                                    qp0,
                                    c,
                                    pps.cb_qp_offset,
                                    pps.cr_qp_offset,
                                    tc_offset,
                                    sps.chroma_format_idc as u8,
                                )
                            } else {
                                0
                            },
                            if bs1 == 2 {
                                dsp::deblock::chroma_tc(
                                    qp1,
                                    c,
                                    pps.cb_qp_offset,
                                    pps.cr_qp_offset,
                                    tc_offset,
                                    sps.chroma_format_idc as u8,
                                )
                            } else {
                                0
                            },
                        ];
                        let base = pic.index(
                            c,
                            (x >> sps.hshift[c]) as usize,
                            (y >> sps.vshift[c]) as usize,
                        );
                        let no_p = [is_pcm(x - 1, y), is_pcm(x - 1, y + 4 * v)];
                        let no_q = [is_pcm(x, y), is_pcm(x, y + 4 * v)];
                        dsp::deblock::loop_filter_chroma(
                            &mut pic.planes[c],
                            base,
                            1,
                            pic.stride[c] as isize,
                            &c_tc,
                            &no_p,
                            &no_q,
                            bd,
                        )
                        .map_err(|e| oxmpeg_core::Error::Other(e.to_string()))?;
                    }
                    x += 8 * h;
                }
                if y == 0 {
                    y += 8 * v;
                    continue;
                }
                let mut x_end_c = x_end;
                if x_end_c != width {
                    x_end_c -= 8 * h;
                }
                let mut x = if x0 == 0 { 0 } else { x0 - 8 * h };
                while x < x_end_c {
                    let bs0 = pic.bs_h_at(x as usize, y as usize);
                    let bs1 = pic.bs_h_at((x + 4 * h) as usize, y as usize);
                    if bs0 == 2 || bs1 == 2 {
                        let off = if x >= x0 { tc_offset } else { left_tc_offset };
                        let qp0 = if bs0 == 2 {
                            (qp_at(pic, sps, x, y - 1) + qp_at(pic, sps, x, y) + 1) >> 1
                        } else {
                            0
                        };
                        let qp1 = if bs1 == 2 {
                            (qp_at(pic, sps, x + 4 * h, y - 1) + qp_at(pic, sps, x + 4 * h, y) + 1)
                                >> 1
                        } else {
                            0
                        };
                        let c_tc = [
                            if bs0 == 2 {
                                dsp::deblock::chroma_tc(
                                    qp0,
                                    c,
                                    pps.cb_qp_offset,
                                    pps.cr_qp_offset,
                                    off,
                                    sps.chroma_format_idc as u8,
                                )
                            } else {
                                0
                            },
                            if bs1 == 2 {
                                dsp::deblock::chroma_tc(
                                    qp1,
                                    c,
                                    pps.cb_qp_offset,
                                    pps.cr_qp_offset,
                                    off,
                                    sps.chroma_format_idc as u8,
                                )
                            } else {
                                0
                            },
                        ];
                        let base = pic.index(
                            c,
                            (x >> sps.hshift[c]) as usize,
                            (y >> sps.vshift[c]) as usize,
                        );
                        let no_p = [is_pcm(x, y - 1), is_pcm(x + 4 * h, y - 1)];
                        let no_q = [is_pcm(x, y), is_pcm(x + 4 * h, y)];
                        dsp::deblock::loop_filter_chroma(
                            &mut pic.planes[c],
                            base,
                            pic.stride[c] as isize,
                            1,
                            &c_tc,
                            &no_p,
                            &no_q,
                            bd,
                        )
                        .map_err(|e| oxmpeg_core::Error::Other(e.to_string()))?;
                    }
                    x += 8 * h;
                }
                y += 8 * v;
            }
        }
    }
    Ok(())
}

fn qp_at(pic: &Picture, sps: &Sps, x: i32, y: i32) -> i32 {
    let x_cb = (x as u32 >> sps.log2_min_cb_size) as usize;
    let y_cb = (y as u32 >> sps.log2_min_cb_size) as usize;
    pic.qp_y_tab
        .get(y_cb * pic.min_cb_width + x_cb)
        .copied()
        .unwrap_or(26)
}

/// SAO-filter one CTB (FFmpeg's `sao_filter_CTB`).
#[allow(clippy::too_many_arguments)] // mirrors FFmpeg's sao_filter_CTB inputs
fn sao_ctb(
    pic: &mut Picture,
    sps: &Sps,
    pps: &Pps,
    sao_h: &mut [Vec<u16>],
    sao_v: &mut [Vec<u16>],
    x: i32,
    y: i32,
) -> Result<()> {
    let ctb_size = 1i32 << sps.log2_ctb_size;
    let x_ctb = (x >> sps.log2_ctb_size) as usize;
    let y_ctb = (y >> sps.log2_ctb_size) as usize;
    let ctb_addr_rs = y_ctb * sps.ctb_width as usize + x_ctb;
    let mut params = pic.sao[ctb_addr_rs].clone();

    let edges = [
        x_ctb == 0,
        y_ctb == 0,
        x_ctb + 1 == sps.ctb_width as usize,
        y_ctb + 1 == sps.ctb_height as usize,
    ];

    // FFmpeg's sao_filter_CTB() (filter.c:286-329): unfilterable edges at
    // slice/tile boundaries, used by sao_edge_restore to copy the original
    // samples back instead of applying an EO offset across the boundary.
    let lfase = pic.filter_slice_edges[ctb_addr_rs];
    let no_tile_filter = pps.tiles_enabled_flag && !pps.loop_filter_across_tiles_enabled_flag;
    let restore = no_tile_filter || !lfase;
    let slice_addr = pic.tab_slice_address[ctb_addr_rs];
    // FFmpeg indexes tile_id by CTB *tile-scan* address.
    let tile_addr = |ctb: usize| {
        pps.tile
            .ctb_addr_rs_to_ts
            .get(ctb)
            .and_then(|&ts| pps.tile.tile_id.get(usize::try_from(ts).unwrap_or(0)))
            .copied()
            .unwrap_or(0)
    };
    let mut vert_edge = [false; 2];
    let mut horiz_edge = [false; 2];
    let mut diag_edge = [false; 4];
    if restore {
        let mut tile_edge = [false; 4]; // left, right, up, bottom
        if !edges[0] {
            tile_edge[0] = no_tile_filter && tile_addr(ctb_addr_rs - 1) != tile_addr(ctb_addr_rs);
            vert_edge[0] =
                (!lfase && slice_addr != pic.tab_slice_address[ctb_addr_rs - 1]) || tile_edge[0];
        }
        if !edges[2] {
            tile_edge[1] = no_tile_filter && tile_addr(ctb_addr_rs + 1) != tile_addr(ctb_addr_rs);
            vert_edge[1] =
                (!lfase && slice_addr != pic.tab_slice_address[ctb_addr_rs + 1]) || tile_edge[1];
        }
        if !edges[1] {
            let up = ctb_addr_rs - sps.ctb_width as usize;
            tile_edge[2] = no_tile_filter && tile_addr(up) != tile_addr(ctb_addr_rs);
            horiz_edge[0] = (!lfase && slice_addr != pic.tab_slice_address[up]) || tile_edge[2];
        }
        if !edges[3] {
            let down = ctb_addr_rs + sps.ctb_width as usize;
            tile_edge[3] = no_tile_filter && tile_addr(down) != tile_addr(ctb_addr_rs);
            horiz_edge[1] = (!lfase && slice_addr != pic.tab_slice_address[down]) || tile_edge[3];
        }
        if !edges[0] && !edges[1] {
            diag_edge[0] = (!lfase
                && slice_addr != pic.tab_slice_address[ctb_addr_rs - sps.ctb_width as usize - 1])
                || tile_edge[0]
                || tile_edge[2];
        }
        if !edges[1] && !edges[2] {
            diag_edge[1] = (!lfase
                && slice_addr != pic.tab_slice_address[ctb_addr_rs - sps.ctb_width as usize + 1])
                || tile_edge[1]
                || tile_edge[2];
        }
        if !edges[2] && !edges[3] {
            diag_edge[2] = (!lfase
                && slice_addr != pic.tab_slice_address[ctb_addr_rs + sps.ctb_width as usize + 1])
                || tile_edge[1]
                || tile_edge[3];
        }
        if !edges[0] && !edges[3] {
            diag_edge[3] = (!lfase
                && slice_addr != pic.tab_slice_address[ctb_addr_rs + sps.ctb_width as usize - 1])
                || tile_edge[0]
                || tile_edge[3];
        }
    }

    for c_idx in 0..if sps.chroma_format_idc != 0 { 3 } else { 1 } {
        let sao_type = params.type_idx[c_idx];
        if sao_type == SaoType::NotApplied || sao_type == SaoType::Applied {
            continue;
        }
        let hshift = if c_idx == 0 { 0 } else { sps.hshift[1] };
        let vshift = if c_idx == 0 { 0 } else { sps.vshift[1] };
        let x0 = (x >> hshift) as usize;
        let y0 = (y >> vshift) as usize;
        let pw = pic.plane_size[c_idx].0;
        let ph = pic.plane_size[c_idx].1;
        let width = ((ctb_size >> hshift) as usize).min(pw.saturating_sub(x0));
        let height = ((ctb_size >> vshift) as usize).min(ph.saturating_sub(y0));
        if width == 0 || height == 0 {
            continue;
        }
        let bit_depth = if c_idx == 0 {
            sps.bit_depth
        } else {
            sps.bit_depth_chroma
        } as u8;

        match sao_type {
            SaoType::Band => {
                let mut original = vec![0u16; width * height];
                for yy in 0..height {
                    let start = pic.index(c_idx, x0, y0 + yy);
                    original[yy * width..(yy + 1) * width]
                        .copy_from_slice(&pic.planes[c_idx][start..start + width]);
                }
                let mut filtered = vec![0u16; width * height];
                sao_band_filter(
                    &mut filtered,
                    width,
                    &original,
                    width,
                    &params.offset_val[c_idx],
                    params.band_position[c_idx],
                    width,
                    height,
                    bit_depth,
                )
                .map_err(|e| oxmpeg_core::Error::Other(e.to_string()))?;
                // FFmpeg's copy_CTB_to_hv() (filter.c:346) saves the pre-SAO
                // samples for neighbouring CTBs' EO edge padding.
                store_hv(
                    pic,
                    c_idx,
                    &mut sao_h[c_idx],
                    &mut sao_v[c_idx],
                    x_ctb,
                    y_ctb,
                    x0,
                    y0,
                    width,
                    height,
                    pw,
                    ph,
                );
                for yy in 0..height {
                    let start = pic.index(c_idx, x0, y0 + yy);
                    pic.planes[c_idx][start..start + width]
                        .copy_from_slice(&filtered[yy * width..(yy + 1) * width]);
                }
                params.type_idx[c_idx] = SaoType::Applied;
            }
            SaoType::Edge => {
                // Build the padded neighbour block (1 sample on every side).
                let dstride = width + 3;
                let mut padded = vec![0u16; dstride * (height + 3)];
                let applied = |ctbx: usize, ctby: usize| -> bool {
                    ctbx < sps.ctb_width as usize
                        && ctby < sps.ctb_height as usize
                        && pic.sao[ctby * sps.ctb_width as usize + ctbx].type_idx[c_idx]
                            == SaoType::Applied
                };
                // Interior cells are plain picture samples: copy them row-wise
                // and let the loop below fill only the padding perimeter.
                for yy in 1..=height {
                    let start = pic.index(c_idx, x0, y0 + yy - 1);
                    padded[yy * dstride + 1..yy * dstride + 1 + width]
                        .copy_from_slice(&pic.planes[c_idx][start..start + width]);
                }
                for yy in 0..height + 2 {
                    for xx in 0..width + 2 {
                        if (1..=height).contains(&yy) && (1..=width).contains(&xx) {
                            continue;
                        }
                        // FFmpeg's `sao_filter_CTB()` (filter.c:388-459) builds a
                        // block with one sample of padding on each side. The
                        // padding on an outer picture edge is left zero in
                        // `edge_emu_buffer`; on an internal edge it comes from
                        // the neighbouring CTB's saved row/column (or the
                        // picture itself when that CTB has not applied SAO).
                        let sx = x0 as isize + xx as isize - 1;
                        let sy = y0 as isize + yy as isize - 1;
                        let cx = sx.clamp(0, pw as isize - 1) as usize;
                        let cy = sy.clamp(0, ph as isize - 1) as usize;
                        // The padded block has one row/column of padding on
                        // every side: `sao_edge_filter` reads rows 0..height+1
                        // and columns 0..width+1. The extra row/column in the
                        // allocated buffer (height+2 / width+2) is unused.
                        let is_top = yy == 0;
                        let is_bottom = yy == height + 1;
                        let is_left = xx == 0;
                        let is_right = xx == width + 1;
                        let value = if (is_top && edges[1])
                            || (is_bottom && edges[3])
                            || (is_left && edges[0])
                            || (is_right && edges[2])
                        {
                            0
                        } else if is_top || is_bottom {
                            // FFmpeg's sao_filter_CTB() (filter.c:379-426):
                            // padding rows are filled from the neighbour CTB
                            // above/below. At left/right corners that is the
                            // diagonal CTB (A's fix), and each component has
                            // its own edge buffers (B's fix).
                            let nx = if is_left {
                                x_ctb.wrapping_sub(1)
                            } else if is_right {
                                x_ctb + 1
                            } else {
                                x_ctb
                            };
                            let ny = if is_top {
                                y_ctb.wrapping_sub(1)
                            } else {
                                y_ctb + 1
                            };
                            if applied(nx, ny) {
                                let row = if is_top {
                                    2 * y_ctb - 1
                                } else {
                                    2 * (y_ctb + 1)
                                };
                                sao_h[c_idx]
                                    .get(row * pw + cx)
                                    .copied()
                                    .unwrap_or_else(|| pic.sample(c_idx, cx, cy))
                            } else {
                                pic.sample(c_idx, cx, cy)
                            }
                        } else if is_left && applied(x_ctb - 1, y_ctb) {
                            let v = sao_v[c_idx].get((2 * x_ctb - 1) * ph + cy).copied();
                            v.unwrap_or_else(|| pic.sample(c_idx, cx, cy))
                        } else if is_right && applied(x_ctb + 1, y_ctb) {
                            let v = sao_v[c_idx].get((2 * (x_ctb + 1)) * ph + cy).copied();
                            v.unwrap_or_else(|| pic.sample(c_idx, cx, cy))
                        } else {
                            pic.sample(c_idx, cx, cy)
                        };
                        padded[yy * dstride + xx] = value;
                    }
                }

                let mut filtered = vec![0u16; width * height];
                sao_edge_filter(
                    &mut filtered,
                    width,
                    &padded,
                    dstride,
                    &params.offset_val[c_idx],
                    params.eo_class[c_idx],
                    width,
                    height,
                    bit_depth,
                )
                .map_err(|e| oxmpeg_core::Error::Other(e.to_string()))?;
                let restore = SaoEdgeFlags {
                    vert: vert_edge,
                    horiz: horiz_edge,
                    diag: diag_edge,
                };
                // `sao_edge_restore` writes to its first argument (the filtered
                // picture) and reads unfiltered samples from its second.
                let src_offset = dstride + 1;
                sao_edge_restore(
                    &mut filtered,
                    width,
                    &padded[src_offset..],
                    dstride,
                    &params,
                    SaoBorders(edges),
                    width,
                    height,
                    c_idx,
                    restore,
                    bit_depth,
                )
                .map_err(|e| oxmpeg_core::Error::Other(e.to_string()))?;
                // FFmpeg's copy_CTB_to_hv() (filter.c:459) saves the pre-SAO
                // samples for neighbouring CTBs' EO edge padding.
                store_hv(
                    pic,
                    c_idx,
                    &mut sao_h[c_idx],
                    &mut sao_v[c_idx],
                    x_ctb,
                    y_ctb,
                    x0,
                    y0,
                    width,
                    height,
                    pw,
                    ph,
                );
                for yy in 0..height {
                    let start = pic.index(c_idx, x0, y0 + yy);
                    pic.planes[c_idx][start..start + width]
                        .copy_from_slice(&filtered[yy * width..(yy + 1) * width]);
                }
                params.type_idx[c_idx] = SaoType::Applied;
            }
            SaoType::Applied | SaoType::NotApplied => unreachable!(),
        }
    }
    pic.sao[ctb_addr_rs] = params;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn store_hv(
    pic: &Picture,
    c: usize,
    sao_h: &mut [u16],
    sao_v: &mut [u16],
    x_ctb: usize,
    y_ctb: usize,
    x0: usize,
    y0: usize,
    width: usize,
    height: usize,
    pw: usize,
    ph: usize,
) {
    for i in 0..width {
        if let Some(s) = sao_h.get_mut((2 * y_ctb) * pw + x0 + i) {
            *s = pic.sample(c, x0 + i, y0);
        }
        if let Some(s) = sao_h.get_mut((2 * y_ctb + 1) * pw + x0 + i) {
            *s = pic.sample(c, x0 + i, y0 + height - 1);
        }
    }
    for i in 0..height {
        if let Some(s) = sao_v.get_mut((2 * x_ctb) * ph + y0 + i) {
            *s = pic.sample(c, x0, y0 + i);
        }
        if let Some(s) = sao_v.get_mut((2 * x_ctb + 1) * ph + y0 + i) {
            *s = pic.sample(c, x0 + width - 1, y0 + i);
        }
    }
}

/// Boundary strength derivation for one TU (FFmpeg's
/// `ff_hevc_deblocking_boundary_strengths`).
#[allow(clippy::too_many_arguments)] // mirrors FFmpeg's ff_hevc_deblocking_boundary_strengths(lc, l, pps, x0, y0, log2_trafo_size)
pub fn boundary_strengths(
    pic: &mut Picture,
    sps: &Sps,
    rpl: &[RefPicList; 2],
    x0: i32,
    y0: i32,
    log2_trafo_size: u32,
    same_slice: bool,
    pps: Option<&Pps>,
) {
    let size = 1i32 << log2_trafo_size;
    let mut boundary_upper = y0 > 0 && (y0 & 7) == 0;
    let mut boundary_left = x0 > 0 && (x0 & 7) == 0;
    // FFmpeg compares the current slice's RPL with the neighbour slice's own
    // RPL on slice edges (filter.c:790, 831). Same list content is equivalent
    // to its pointer comparison for the outcome.
    let mut rpl_upper = *rpl;
    let mut same_upper = same_slice;
    let mut rpl_left = *rpl;
    let mut same_left = same_slice;
    // FFmpeg's ff_hevc_deblocking_boundary_strengths(): the edge between two
    // CTBs is not filtered when it is a slice boundary and the slice header
    // disables filtering across slices, or a tile boundary and the PPS
    // disables filtering across tiles.
    let ctb_size = 1i32 << sps.log2_ctb_size;
    if let Some(pps) = pps {
        let ctb_width = sps.ctb_width as usize;
        let tile_id = |ctb: usize| -> i32 {
            pps.tile
                .ctb_addr_rs_to_ts
                .get(ctb)
                .and_then(|&ts| pps.tile.tile_id.get(ts.max(0) as usize))
                .copied()
                .unwrap_or(0)
        };
        let cur_ctb = |x: i32, y: i32| -> usize {
            (y as usize >> sps.log2_ctb_size) * ctb_width + (x as usize >> sps.log2_ctb_size)
        };
        if boundary_upper && y0 % ctb_size == 0 {
            let cur = cur_ctb(x0, y0);
            let up = cur - ctb_width;
            let slice_edge = pic.tab_slice_address.get(cur) != pic.tab_slice_address.get(up);
            let lf_slice = pic.filter_slice_edges.get(cur).copied().unwrap_or(true);
            let tile_edge = pps.tiles_enabled_flag && tile_id(cur) != tile_id(up);
            if (!lf_slice && slice_edge)
                || (!pps.loop_filter_across_tiles_enabled_flag && tile_edge)
            {
                boundary_upper = false;
            }
            if slice_edge && let Some(r) = pic.tab_rpl.get(up) {
                rpl_upper = *r;
                same_upper = rpl_upper == *rpl;
            }
        }
        if boundary_left && x0 % ctb_size == 0 {
            let cur = cur_ctb(x0, y0);
            let left = cur - 1;
            let slice_edge = pic.tab_slice_address.get(cur) != pic.tab_slice_address.get(left);
            let lf_slice = pic.filter_slice_edges.get(cur).copied().unwrap_or(true);
            let tile_edge = pps.tiles_enabled_flag && tile_id(cur) != tile_id(left);
            if (!lf_slice && slice_edge)
                || (!pps.loop_filter_across_tiles_enabled_flag && tile_edge)
            {
                boundary_left = false;
            }
            if slice_edge && let Some(r) = pic.tab_rpl.get(left) {
                rpl_left = *r;
                same_left = rpl_left == *rpl;
            }
        }
    }
    if boundary_upper {
        for i in (0..size).step_by(4) {
            let bs = edge_bs(
                pic,
                sps,
                rpl,
                &rpl_upper,
                x0 + i,
                y0 - 1,
                x0 + i,
                y0,
                same_upper,
            );
            if let Some(slot) = pic.bs_h_mut((x0 + i) as usize, y0 as usize) {
                *slot = bs;
            }
        }
    }
    if boundary_left {
        for i in (0..size).step_by(4) {
            let bs = edge_bs(
                pic,
                sps,
                rpl,
                &rpl_left,
                x0 - 1,
                y0 + i,
                x0,
                y0 + i,
                same_left,
            );
            if let Some(slot) = pic.bs_v_mut(x0 as usize, (y0 + i) as usize) {
                *slot = bs;
            }
        }
    }
    if log2_trafo_size > sps.log2_min_pu_size {
        let is_intra = is_intra_at(pic, sps, x0, y0);
        if !is_intra {
            for j in (8..size).step_by(8) {
                for i in (0..size).step_by(4) {
                    let bs = internal_edge_bs(pic, sps, rpl, x0 + i, y0 + j - 1, x0 + i, y0 + j);
                    if let Some(slot) = pic.bs_h_mut((x0 + i) as usize, (y0 + j) as usize) {
                        *slot = bs;
                    }
                }
            }
            for j in (0..size).step_by(4) {
                for i in (8..size).step_by(8) {
                    let bs = internal_edge_bs(pic, sps, rpl, x0 + i - 1, y0 + j, x0 + i, y0 + j);
                    if let Some(slot) = pic.bs_v_mut((x0 + i) as usize, (y0 + j) as usize) {
                        *slot = bs;
                    }
                }
            }
        }
    }
}

fn is_intra_at(pic: &Picture, sps: &Sps, x: i32, y: i32) -> bool {
    let pu = |v: i32| (v as u32 >> sps.log2_min_pu_size) as usize;
    pic.tab_mvf
        .get(pu(x), pu(y))
        .is_some_and(|f| f.pred_flag.is_intra())
}

fn cbf_at(pic: &Picture, sps: &Sps, x: i32, y: i32) -> u8 {
    let tx = (x as u32 >> sps.log2_min_tb_size) as usize;
    let ty = (y as u32 >> sps.log2_min_tb_size) as usize;
    pic.cbf_luma
        .get(ty * pic.min_tb_width + tx)
        .copied()
        .unwrap_or(0)
}

// Mirrors FFmpeg's ff_hevc_deblocking_boundary_strengths() edge inputs.
#[allow(clippy::too_many_arguments)]
fn edge_bs(
    pic: &Picture,
    sps: &Sps,
    rpl: &[RefPicList; 2],
    rpl_neigh: &[RefPicList; 2],
    xp: i32,
    yp: i32,
    xq: i32,
    yq: i32,
    same_slice: bool,
) -> u8 {
    let pu = |v: i32| (v as u32 >> sps.log2_min_pu_size) as usize;
    let (Some(p), Some(q)) = (
        pic.tab_mvf.get(pu(xp), pu(yp)),
        pic.tab_mvf.get(pu(xq), pu(yq)),
    ) else {
        return 2;
    };
    if p.pred_flag.is_intra() || q.pred_flag.is_intra() {
        return 2;
    }
    if cbf_at(pic, sps, xp, yp) != 0 || cbf_at(pic, sps, xq, yq) != 0 {
        return 1;
    }
    if same_slice && mvf_equal(*p, *q) {
        return 0;
    }
    // q is the current block, p the neighbour: FFmpeg passes
    // boundary_strength(curr, neigh, rpl, neigh_rpl) in that order.
    boundary_strength(*q, *p, rpl, rpl_neigh)
}

/// Boundary strength for TU internal boundaries of inter TUs.
///
/// FFmpeg's `ff_hevc_deblocking_boundary_strengths()` (filter.c 858-902) only
/// compares MvFields here; it does not consult `cbf_luma`, which is used only
/// for the TU's own top/left edges. Treating a coded residual as a boundary
/// would filter every 8x8 edge inside an inter TU.
fn internal_edge_bs(
    pic: &Picture,
    sps: &Sps,
    rpl: &[RefPicList; 2],
    xp: i32,
    yp: i32,
    xq: i32,
    yq: i32,
) -> u8 {
    let pu = |v: i32| (v as u32 >> sps.log2_min_pu_size) as usize;
    let (Some(p), Some(q)) = (
        pic.tab_mvf.get(pu(xp), pu(yp)),
        pic.tab_mvf.get(pu(xq), pu(yq)),
    ) else {
        return 2;
    };
    if mvf_equal(*p, *q) {
        0
    } else {
        boundary_strength(*p, *q, rpl, rpl)
    }
}

fn mvf_equal(a: MvField, b: MvField) -> bool {
    a.pred_flag == b.pred_flag
        && a.mv[0] == b.mv[0]
        && a.mv[1] == b.mv[1]
        && a.ref_idx[0] == b.ref_idx[0]
        && a.ref_idx[1] == b.ref_idx[1]
}

/// FFmpeg's `boundary_strength()` (filter.c 698-761).
///
/// FFmpeg compares the reference POCs from the slice RPL, not the raw
/// reference indices. A BI/BI pair whose L0 and L1 references are swapped
/// still gets bs=0 when the cross MV deltas are all below four quarter pels.
fn boundary_strength(
    curr: MvField,
    neigh: MvField,
    rpl: &[RefPicList; 2],
    neigh_rpl: &[RefPicList; 2],
) -> u8 {
    let mv_diff = |a: Mv, b: Mv| {
        (i32::from(a.x) - i32::from(b.x)).abs() >= 4 || (i32::from(a.y) - i32::from(b.y)).abs() >= 4
    };
    let poc_in = |lists: &[RefPicList; 2], list: usize, idx: i8| -> i32 {
        if idx < 0 {
            return i32::MIN;
        }
        lists[list]
            .list
            .get(idx as usize)
            .copied()
            .unwrap_or(i32::MIN)
    };
    let poc = |list: usize, idx: i8| poc_in(rpl, list, idx);
    if curr.pred_flag == PredFlag::BI && neigh.pred_flag == PredFlag::BI {
        let c0 = poc(0, curr.ref_idx[0]);
        let c1 = poc(1, curr.ref_idx[1]);
        let n0 = poc_in(neigh_rpl, 0, neigh.ref_idx[0]);
        let n1 = poc_in(neigh_rpl, 1, neigh.ref_idx[1]);
        if c0 == n0 && c0 == c1 && n0 == n1 {
            // All four references point at the same picture. FFmpeg's
            // boundary_strength() (filter.c:702-709) requires both the direct
            // and the cross MV comparisons to exceed four quarter pels before
            // returning bs=1; checking only the direct pair is too strict.
            let direct = mv_diff(curr.mv[0], neigh.mv[0]) || mv_diff(curr.mv[1], neigh.mv[1]);
            let cross = mv_diff(curr.mv[0], neigh.mv[1]) || mv_diff(curr.mv[1], neigh.mv[0]);
            if direct && cross {
                return 1;
            }
            return 0;
        } else if n0 == c0 && n1 == c1 {
            if mv_diff(curr.mv[0], neigh.mv[0]) || mv_diff(curr.mv[1], neigh.mv[1]) {
                return 1;
            }
            return 0;
        } else if n1 == c0 && n0 == c1 {
            // L0 and L1 are swapped between the two fields.
            if mv_diff(curr.mv[0], neigh.mv[1]) || mv_diff(curr.mv[1], neigh.mv[0]) {
                return 1;
            }
            return 0;
        }
        return 1;
    }
    if curr.pred_flag != PredFlag::BI && neigh.pred_flag != PredFlag::BI {
        let i = usize::from(curr.pred_flag == PredFlag::L1);
        let j = usize::from(neigh.pred_flag == PredFlag::L1);
        if poc(i, curr.ref_idx[i]) == poc_in(neigh_rpl, j, neigh.ref_idx[j]) {
            if mv_diff(curr.mv[i], neigh.mv[j]) {
                return 1;
            }
            return 0;
        }
        return 1;
    }
    1
}
