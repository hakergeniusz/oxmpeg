#![deny(unsafe_op_in_unsafe_fn)]
#![allow(unsafe_code)] // verified FFmpeg-derived SIMD/FFI/tile-threading kernels
// Persistent thread pool for frame-level decode parallelism.
//
// Replaces per-frame `std::thread::spawn` with a fixed pool of N worker
// threads that receive work via `std::sync::mpsc` channels. Workers are
// stateless — each `FrameWork` is self-contained.
//
// Work distribution: `Arc<Mutex<mpsc::Receiver<Option<FrameWork>>>>` shared
// across workers. Each worker locks, calls `recv()`, unlocks. Automatic
// load balancing. `None` = shutdown sentinel.
//
// Result delivery: `mpsc::Sender<FrameResult>` per worker → single
// `mpsc::Receiver<FrameResult>` on main thread. Results may arrive
// out of order; callers use `sequence_id` for FIFO ordering.

use std::sync::mpsc;
use std::sync::{Arc, Mutex};

use crate::deblock;
use crate::decoder::H264Decoder;
use crate::mb::FrameDecodeContext;
use crate::shared_picture::RefPic;
use crate::slice::SliceHeader;

/// Per-slice snapshot of DPB-derived state + RBSP data for worker thread.
/// Mirrors `SliceWorkUnit` in decoder.rs — moved here for cross-module access.
pub(crate) struct SliceWorkUnit {
    pub hdr: SliceHeader,
    pub rbsp: Vec<u8>,
    pub sps: crate::sps::Sps,
    pub pps: crate::pps::Pps,
    pub ref_pics_l0: Vec<RefPic>,
    pub ref_pics_l1: Vec<RefPic>,
    pub slice_idx: u16,
    pub cur_l0_ref_poc: Vec<i32>,
    pub cur_l0_ref_dpb: Vec<usize>,
    pub cur_l1_ref_poc: Vec<i32>,
    pub cur_l1_ref_dpb: Vec<usize>,
    pub col: crate::mb::ColPic,
    pub dct: crate::mb::DirectCtx,
    pub implicit_weight: Vec<Vec<[i32; 2]>>,
    pub cur_poc: i32,
    /// Field POCs of the current picture (FFmpeg H264Picture.field_poc).
    pub cur_field_poc: [i32; 2],
    /// Current slice parity: 0 = top field, 1 = bottom field, 2 = frame.
    pub field_parity: u8,
    /// Field POC of the colocated L1[0] field (FFmpeg ref_list[1][0].poc).
    pub col_field_poc: i32,
    /// Colocated picture reference POCs per field parity and list.
    pub col_ref_field_poc_l0: [Vec<i32>; 2],
    pub col_ref_field_poc_l1: [Vec<i32>; 2],
    /// Row offset to the colocated MB (FFmpeg H264SliceContext.col_fieldoff).
    pub col_fieldoff: i32,
    /// Field POCs of the L0 reference entries (FFmpeg ref_list[0][i].poc).
    pub cur_l0_ref_field_poc: Vec<i32>,
    /// FFmpeg dist_scale_factor per L0 reference.
    pub dist_scale_factor: Vec<i32>,
    /// FFmpeg map_col_to_list0[list][ref].
    pub map_col_to_list0: [Vec<i32>; 2],
    /// MB address where the next slice starts (or total_mbs for the last slice).
    /// Used to terminate the decode loop at slice boundaries for parallel decode.
    pub next_slice_first_mb: u32,
}

/// Self-contained work unit for one frame decode.
pub(crate) struct FrameWork {
    pub fdc: FrameDecodeContext,
    pub slices: Vec<SliceWorkUnit>,
    pub deblock_enabled: bool,
    pub sequence_id: u64,
    // InFlightDecode metadata
    pub poc: i32,
    /// Top/bottom field POCs of the picture (FFmpeg `H264Picture.field_poc`).
    pub field_poc: [i32; 2],
    pub frame_num_h264: u32,
    pub nal_ref_idc: u8,
    pub is_idr: bool,
    pub last_hdr: SliceHeader,
    pub ref_list_l0: Vec<crate::refs::RefListEntry>,
    pub ref_list_l1: Vec<crate::refs::RefListEntry>,
    pub dpb_idx: Option<usize>,
    /// Packet PTS from the demuxer, propagated to the output frame.
    pub pkt_pts: i64,
    /// True when this picture is the second field of a PAFF pair (the pair's
    /// first field is already marked as a reference).
    pub second_field: bool,
    /// Fill undecoded macroblocks at the end of the frame decode
    /// (FFmpeg `error_concealment` non-zero).
    pub error_concealment: bool,
}

/// Result of a completed frame decode.
pub(crate) struct FrameResult {
    pub decode: Box<InFlightDecode>,
    pub sequence_id: u64,
}

/// Metadata for a completed frame decode (same as before, now public(crate)).
pub(crate) struct InFlightDecode {
    pub fdc: FrameDecodeContext,
    pub poc: i32,
    pub field_poc: [i32; 2],
    pub frame_num_h264: u32,
    pub nal_ref_idc: u8,
    pub is_idr: bool,
    pub last_hdr: SliceHeader,
    pub ref_list_l0: Vec<crate::refs::RefListEntry>,
    pub ref_list_l1: Vec<crate::refs::RefListEntry>,
    pub dpb_idx: Option<usize>,
    /// Packet PTS from the demuxer, propagated to the output frame.
    pub pkt_pts: i64,
    /// True when this picture is the second field of a PAFF pair.
    pub second_field: bool,
}

/// Persistent thread pool for frame decode workers.
pub(crate) struct DecodeThreadPool {
    workers: Vec<std::thread::JoinHandle<()>>,
    work_tx: mpsc::Sender<Option<Box<FrameWork>>>,
    result_rx: mpsc::Receiver<FrameResult>,
}

impl DecodeThreadPool {
    /// Create a new pool with `num_workers` threads.
    pub fn new(num_workers: usize) -> Self {
        let (work_tx, work_rx) = mpsc::channel::<Option<Box<FrameWork>>>();
        let (result_tx, result_rx) = mpsc::channel::<FrameResult>();
        let work_rx = Arc::new(Mutex::new(work_rx));

        let mut workers = Vec::with_capacity(num_workers);
        for _ in 0..num_workers {
            let rx = Arc::clone(&work_rx);
            let tx = result_tx.clone();
            let handle = std::thread::spawn(move || {
                worker_loop(rx, tx);
            });
            workers.push(handle);
        }

        Self {
            workers,
            work_tx,
            result_rx,
        }
    }

    /// Submit a frame for decode. Non-blocking.
    /// Takes a Box<FrameWork> to avoid stack overflow from large struct.
    pub fn submit(&self, work: Box<FrameWork>) {
        self.work_tx
            .send(Some(work))
            .expect("pool work channel closed");
    }

    /// Receive the next completed frame result. Blocks until one is available.
    pub fn recv(&self) -> Option<FrameResult> {
        self.result_rx.recv().ok()
    }

    /// Shut down the pool: send N shutdown sentinels and join all workers.
    pub fn shutdown(&mut self) {
        for _ in &self.workers {
            let _ = self.work_tx.send(None);
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

impl Drop for DecodeThreadPool {
    fn drop(&mut self) {
        if !self.workers.is_empty() {
            self.shutdown();
        }
    }
}

/// Worker loop: receive work items, decode frames, send results.
fn worker_loop(
    work_rx: Arc<Mutex<mpsc::Receiver<Option<Box<FrameWork>>>>>,
    result_tx: mpsc::Sender<FrameResult>,
) {
    loop {
        // Lock → recv → unlock. Minimal contention.
        let work = {
            let rx = work_rx.lock().unwrap();
            rx.recv()
        };

        match work {
            Ok(Some(fw)) => {
                let sequence_id = fw.sequence_id;
                let decode = decode_frame(*fw);
                if result_tx
                    .send(FrameResult {
                        decode,
                        sequence_id,
                    })
                    .is_err()
                {
                    // Main thread dropped the receiver — exit.
                    break;
                }
            }
            Ok(None) | Err(_) => {
                // Shutdown sentinel or channel closed.
                break;
            }
        }
    }
}

/// Decode a single frame from a FrameWork.
///
/// Multi-slice parallel decode is disabled: the `decode_frame_multi_slice`
/// path has unsound `unsafe impl Sync` (shared bi_scratch/qp/mc_scratch
/// without synchronization) and does not enforce slice boundaries
/// (`next_slice_first_mb` is computed but never checked in the decode loop).
/// All frames use the sequential path until these issues are resolved.
fn decode_frame(fw: FrameWork) -> Box<InFlightDecode> {
    decode_frame_sequential(fw)
}

/// Fast path: single-slice frame decode. Identical to the original code.
/// Inline deblocking runs with 1-row delay during decode.
fn decode_frame_sequential(fw: FrameWork) -> Box<InFlightDecode> {
    let mut fdc = fw.fdc;

    // Error-concealment reference: the first L0 reference of the picture
    // (FFmpeg's `ref_list[0][0]`), or L1 for a B picture without L0. Its
    // encoded deblock identity travels with it so concealed MBs compare equal
    // to their decoded neighbors in the loop filter.
    let (er_ref, er_ref_identity) = fw
        .slices
        .iter()
        .find_map(|s| {
            s.ref_pics_l0
                .first()
                .cloned()
                .map(|r| (r, s.cur_l0_ref_dpb.first().map(|&v| v as i32)))
        })
        .or_else(|| {
            fw.slices.iter().find_map(|s| {
                s.ref_pics_l1
                    .first()
                    .cloned()
                    .map(|r| (r, s.cur_l1_ref_dpb.first().map(|&v| v as i32)))
            })
        })
        .map_or((None, None), |(r, id)| (Some(r), id));

    // Decode the single slice (or all slices sequentially for safety)
    for slice in fw.slices.into_iter() {
        // Sequential path: move data instead of cloning (original behavior)
        fdc.current_slice = slice.slice_idx;
        fdc.cur_l0_ref_poc = slice.cur_l0_ref_poc;
        fdc.cur_l0_ref_dpb = slice.cur_l0_ref_dpb;
        fdc.cur_l1_ref_poc = slice.cur_l1_ref_poc;
        fdc.cur_l1_ref_dpb = slice.cur_l1_ref_dpb;
        fdc.col = slice.col;
        fdc.dct = slice.dct;
        fdc.implicit_weight = slice.implicit_weight;
        fdc.cur_poc = slice.cur_poc;
        fdc.cur_field_poc = slice.cur_field_poc;
        fdc.field_parity = slice.field_parity;
        fdc.col_field_poc = slice.col_field_poc;
        fdc.col_ref_field_poc_l0 = slice.col_ref_field_poc_l0;
        fdc.col_ref_field_poc_l1 = slice.col_ref_field_poc_l1;
        fdc.col_fieldoff = slice.col_fieldoff;
        fdc.cur_l0_ref_field_poc = slice.cur_l0_ref_field_poc;
        fdc.dist_scale_factor = slice.dist_scale_factor;
        fdc.map_col_to_list0 = slice.map_col_to_list0;

        let _ = H264Decoder::decode_slice_into(
            &slice.rbsp,
            &slice.hdr,
            &slice.sps,
            &slice.pps,
            &mut fdc,
            &slice.ref_pics_l0,
            &slice.ref_pics_l1,
        );
    }

    if fw.error_concealment {
        // Fill MBs no slice covered, matching FFmpeg's ff_er_frame_end() pass
        // in h264dec.c decode_nal_units.
        crate::conceal::conceal_missing_mbs(
            &mut fdc,
            er_ref.as_ref(),
            er_ref_identity,
            &fw.last_hdr,
            fw.error_concealment,
        );
    }

    if fdc.fmo_active {
        // FMO decodes macroblocks out of raster row order, so the row-ordered
        // inline deblock path cannot run. Deblock the whole frame in raster
        // order once every slice is decoded.
        if fw.deblock_enabled {
            let mb_width = fdc.mb_width;
            let mb_height = fdc.mb_height;
            for row in 0..mb_height {
                deblock::deblock_row(
                    &mut fdc.pic,
                    &fdc.mb_info,
                    &fdc.slice_table,
                    &fdc.slice_deblock_params,
                    row,
                    mb_width,
                );
            }
        }
    } else {
        // Last-row deblock (inline deblock defers by 1 row). A PAFF picture
        // ends on its bottom field normally, but a lone top field is legal:
        // its pending row is then mb_height - 2, not the last frame row.
        let paff_last_row = fw.last_hdr.field_pic_flag.then(|| {
            if fw.last_hdr.bottom_field_flag {
                fdc.mb_height.saturating_sub(1)
            } else {
                fdc.mb_height.saturating_sub(2)
            }
        });
        deblock_last_row(&mut fdc, fw.deblock_enabled, paff_last_row);
    }
    fdc.pic.mark_complete();

    Box::new(InFlightDecode {
        fdc,
        poc: fw.poc,
        field_poc: fw.field_poc,
        frame_num_h264: fw.frame_num_h264,
        nal_ref_idc: fw.nal_ref_idc,
        is_idr: fw.is_idr,
        last_hdr: fw.last_hdr,
        ref_list_l0: fw.ref_list_l0,
        ref_list_l1: fw.ref_list_l1,
        dpb_idx: fw.dpb_idx,
        pkt_pts: fw.pkt_pts,
        second_field: fw.second_field,
    })
}

/// Deblock the last row (deferred by inline deblock's 1-row delay).
///
/// `paff_last_row` is the row still pending for a PAFF field picture (only
/// one row is pending there: the other field's last row was flushed when the
/// bottom field started).
fn deblock_last_row(
    fdc: &mut FrameDecodeContext,
    deblock_enabled: bool,
    paff_last_row: Option<u32>,
) {
    if deblock_enabled {
        let mb_height = fdc.mb_height;
        let mb_width = fdc.mb_width;
        if let Some(row) = paff_last_row {
            deblock::deblock_row(
                &mut fdc.pic,
                &fdc.mb_info,
                &fdc.slice_table,
                &fdc.slice_deblock_params,
                row,
                mb_width,
            );
            return;
        }
        if fdc.is_mbaff {
            let pair_rows = mb_height / 2;
            if pair_rows > 0 {
                deblock::deblock_row_mbaff(
                    &mut fdc.pic,
                    &fdc.mb_info,
                    &fdc.slice_table,
                    &fdc.slice_deblock_params,
                    pair_rows - 1,
                    mb_width,
                );
            }
        } else if mb_height > 0 {
            deblock::deblock_row(
                &mut fdc.pic,
                &fdc.mb_info,
                &fdc.slice_table,
                &fdc.slice_deblock_params,
                mb_height - 1,
                mb_width,
            );
        }
    }
}
