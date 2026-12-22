#![deny(unsafe_op_in_unsafe_fn)]
#![allow(unsafe_code)] // verified FFmpeg-derived SIMD/FFI/tile-threading kernels
// H.264/AVC decoder.
//
// Implements NAL unit parsing (SPS, PPS, slice header) and macroblock-level
// decoding for I-frames via CAVLC, intra prediction, dequantization, IDCT,
// and in-loop deblocking.
//
// Reference: FFmpeg libavcodec/h264dec.c, h264_slice.c

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use oxmpeg_codec::bitstream::{BitRead, BitReadBE, get_ue_golomb};
use oxmpeg_codec::decoder::{CodecParameters, Decoder, DecoderDescriptor};
use oxmpeg_codec::descriptor::{CodecCapabilities, CodecDescriptor, CodecProperties};
use oxmpeg_codec::registry::DecoderFactory;
use oxmpeg_core::buffer::Buffer;
use oxmpeg_core::codec_id::CodecId;
use oxmpeg_core::error::{Error, Result};
use oxmpeg_core::frame::{Frame, FrameData, FrameFlags, FramePlane, PictureType};
use oxmpeg_core::media_type::MediaType;
use oxmpeg_core::packet::Packet;
use oxmpeg_core::pixel_format::PixelFormat;
use tracing::{debug, trace, warn};

use crate::deblock::{self, PictureBuffer};
use crate::direct;
use crate::dpb::{Dpb, DpbEntry, PictureMbData, RefStatus};
use crate::mb::{self, FrameDecodeContext};
use crate::nal::{NalUnit, NalUnitType, split_annex_b, split_nalff};
use crate::pps::{Pps, parse_pps};
use crate::refs::{self, RefListEntry};
use crate::shared_picture::{BufferPool, RefPic, SharedPicture};
use crate::slice::{SliceHeader, SliceType, parse_slice_header};
use crate::sps::{Sps, parse_sps};
use crate::thread_pool::{DecodeThreadPool, FrameWork, InFlightDecode, SliceWorkUnit};

/// Picture-boundary detection following JM `is_new_picture`.
///
/// Used for FMO streams, where a picture may start at any
/// first_mb_in_slice instead of 0: slices of one picture share the PPS and
/// frame/picture-order parameters, while a new picture changes at least one
/// of them (H.264 7.4.1.2.4).
#[allow(clippy::too_many_arguments)]
fn is_new_picture_jm(
    hdr: &SliceHeader,
    prev: &SliceHeader,
    is_idr: bool,
    prev_is_idr: bool,
    nal_ref_idc: u8,
    prev_nal_ref_idc: u8,
    poc_type: u8,
    bottom_field_present: bool,
) -> bool {
    let mut new_pic = hdr.pps_id != prev.pps_id
        || hdr.frame_num != prev.frame_num
        || hdr.field_pic_flag != prev.field_pic_flag
        || is_idr != prev_is_idr;
    if hdr.field_pic_flag && prev.field_pic_flag {
        new_pic |= hdr.bottom_field_flag != prev.bottom_field_flag;
    }
    new_pic |= nal_ref_idc != prev_nal_ref_idc && (nal_ref_idc == 0 || prev_nal_ref_idc == 0);
    if is_idr && prev_is_idr {
        new_pic |= hdr.idr_pic_id != prev.idr_pic_id;
    }
    match poc_type {
        0 => {
            new_pic |= hdr.pic_order_cnt_lsb != prev.pic_order_cnt_lsb;
            if bottom_field_present && !hdr.field_pic_flag {
                new_pic |= hdr.delta_pic_order_cnt_bottom != prev.delta_pic_order_cnt_bottom;
            }
        }
        1 => new_pic |= hdr.delta_pic_order_cnt != prev.delta_pic_order_cnt,
        _ => {}
    }
    new_pic
}

/// Map a slice's `first_mb_in_slice` to a frame MB address.
///
/// PAFF field slices address MBs in field rows; the decode context stores
/// pixels in frame rows. FFmpeg h264_slice.c:2040-2050 maps `mb_y` to
/// `(first_mb / mb_width) << 1`, plus one for the bottom field.
fn paff_frame_mb_addr(hdr: &SliceHeader, first_mb: u32, mb_width: u32) -> u32 {
    if !hdr.field_pic_flag {
        return first_mb;
    }
    let field_y = first_mb / mb_width;
    let field_x = first_mb % mb_width;
    field_y * 2 * mb_width + field_x + u32::from(hdr.bottom_field_flag) * mb_width
}

// ---------------------------------------------------------------------------
// Threading configuration
// ---------------------------------------------------------------------------

/// Number of frame-decode worker threads.
/// Reads `OXMPEG_THREADS` env var (1 = single-threaded, 0 or unset = auto).
fn decode_thread_count() -> usize {
    if let Some(n) = std::env::var("OXMPEG_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        return n.clamp(1, 4);
    }
    std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 4))
        .unwrap_or(2)
}

// ---------------------------------------------------------------------------
// Sample format helpers
// ---------------------------------------------------------------------------

/// Select the output pixel format from SPS bit depth and chroma format.
///
/// FFmpeg's `ff_h264_get_pix_fmt` maps 8-bit 4:2:0/4:2:2/4:4:4 to
/// AV_PIX_FMT_YUV420P/YUV422P/YUV444P and 10-bit to the corresponding *P10LE
/// formats. Monochrome is output as 4:2:0 (matching the existing Oxmpeg
/// behavior and FFmpeg's `AV_PIX_FMT_YUV420P` fallback).
pub(crate) fn pixel_format_for(bit_depth: u8, chroma_format_idc: u8) -> PixelFormat {
    match (bit_depth, chroma_format_idc) {
        (8, 2) => PixelFormat::Yuv422p,
        (8, 3) => PixelFormat::Yuv444p,
        (10, 0) | (10, 1) => PixelFormat::Yuv420p10le,
        (10, 2) => PixelFormat::Yuv422p10le,
        (10, 3) => PixelFormat::Yuv444p10le,
        // Bit depths other than 8/10 have no Frame pixel format yet; keep the
        // legacy 8-bit representation rather than losing the frame.
        _ => PixelFormat::Yuv420p,
    }
}

/// Full-precision high-depth reconstruction for an MB that the generic
/// (`u8`) path has just decoded. `mb` is `Some` when the caller still owns the
/// parsed macroblock (CABAC / direct CAVLC), which lets us handle I_PCM.
#[allow(clippy::too_many_arguments)] // matches the decoder's per-MB parameter set
fn post_decode_mb_hires(
    fdc: &mut FrameDecodeContext,
    hdr: &SliceHeader,
    mb_x: u32,
    mb_y: u32,
    ref_pics: &[RefPic],
    ref_pics_l1: &[RefPic],
    mut mb: Option<&mut crate::cavlc::Macroblock>,
) {
    if !fdc.pic.is_high_depth() {
        return;
    }
    if let Some(mb) = mb.as_mut()
        && mb.is_pcm
    {
        crate::hires::decode_pcm_mb_hires(fdc, mb, mb_x, mb_y);
    }
    crate::hires::reconstruct_inter_mb_hires(
        fdc,
        hdr,
        mb_x,
        mb_y,
        ref_pics,
        ref_pics_l1,
        mb.as_deref(),
    );
}

// ---------------------------------------------------------------------------
// Decoder state
// ---------------------------------------------------------------------------

/// H.264/AVC decoder.
///
/// Parses SPS, PPS, and slice headers from NAL units. Decodes I-frames via
/// CAVLC, intra prediction, dequantization, IDCT, and in-loop deblocking.
pub struct H264Decoder {
    /// Stored Sequence Parameter Sets, indexed by sps_id (0..31).
    sps_list: [Option<Sps>; 32],
    /// Stored Picture Parameter Sets, indexed by pps_id (0..255).
    pps_list: Box<[Option<Pps>; 256]>,
    /// Decoded frame width (from active SPS, after cropping).
    width: u32,
    /// Decoded frame height (from active SPS, after cropping).
    height: u32,
    /// Running frame counter for output PTS assignment.
    frame_num: u64,
    /// Queue of decoded frames awaiting output.
    output_queue: VecDeque<Frame>,
    /// True once send_packet(None) has been called (drain mode).
    draining: bool,
    /// A PPS requested an unsupported feature (currently FMO). FFmpeg w62
    /// rejects the whole stream in that case and emits no frames; keep that
    /// behaviour here instead of decoding slices that reference pictures
    /// which were never decoded because their PPS was rejected.
    fmo_rejected: bool,
    /// NALFF length size for MP4/avcC-style streams (0 = Annex B).
    nalff_length_size: u8,
    /// Codec descriptor for the Decoder trait.
    codec_descriptor: CodecDescriptor,
    /// In-progress frame decode context for multi-slice frames.
    current_fdc: Option<FrameDecodeContext>,
    /// Last slice header for the current frame (for deblocking parameters).
    current_last_hdr: Option<SliceHeader>,
    /// Buffered slices for the current frame (decoded on worker thread).
    pending_slices: Vec<SliceWorkUnit>,
    /// Queue of in-flight frame metadata (dispatch order).
    /// Non-ref B-frames accumulate here; ref frames trigger join-all.
    in_flight_queue: VecDeque<InFlightFrame>,
    /// Persistent thread pool for frame decode workers.
    pool: DecodeThreadPool,
    /// Monotonic counter for FIFO result ordering.
    next_dispatch_id: u64,
    /// Buffer for out-of-order results from the pool.
    result_buffer: HashMap<u64, Box<InFlightDecode>>,
    /// Pool of reusable PictureBuffers to avoid per-frame malloc/free.
    buffer_pool: Arc<Mutex<BufferPool>>,
    /// PTS of the current frame being decoded.
    current_pts: i64,
    /// Decoded Picture Buffer for reference picture management.
    dpb: Dpb,
    /// Reference list 0 (DPB indices) for the current slice.
    ref_list_l0: Vec<RefListEntry>,
    /// Reference list 1 (DPB indices) for B-slices.
    ref_list_l1: Vec<RefListEntry>,
    /// Whether the current NAL is an IDR.
    current_is_idr: bool,
    /// frame_num from the current slice header.
    current_frame_num_h264: u32,
    /// POC type 0 state: previous reference picture's PicOrderCntMsb.
    prev_poc_msb: i32,
    /// POC type 0 state: previous reference picture's pic_order_cnt_lsb.
    prev_poc_lsb: u32,
    /// Computed POC for the current picture.
    current_poc: i32,
    /// Top/bottom field POCs of the current picture (i32::MAX = unknown).
    /// Mirrors FFmpeg H264Picture.field_poc; only the field being decoded is
    /// set for field pictures.
    current_field_poc: [i32; 2],
    /// nal_ref_idc of the current picture (non-zero = reference).
    current_nal_ref_idc: u8,
    /// POC type 1/2 state: frame_num_offset for wrap detection.
    frame_num_offset: i32,
    /// POC type 1/2 state: previous frame_num_offset.
    prev_frame_num_offset: i32,
    /// POC type 1/2 state: previous frame_num (H.264 level).
    prev_frame_num_h264: u32,
    /// Reorder buffer depth (matching FFmpeg's `has_b_frames`).
    /// Starts at `num_reorder_frames` from VUI, or 0 if not signalled.
    /// Dynamically increased when B-frames or out-of-order POCs are detected.
    reorder_depth: usize,
    /// True if VUI bitstream_restriction is present (num_reorder_frames >= 0).
    /// When set, reorder_depth is NOT dynamically increased beyond the VUI value
    /// (matching FFmpeg h264_slice.c:1328 `!sps->bitstream_restriction_flag`).
    has_bitstream_restriction: bool,
    /// Sorted ascending history of recent POCs for out-of-order detection
    /// (matching FFmpeg's `last_pocs` array in h264_slice.c).
    last_pocs: [i64; 16],
    /// Crop offsets in pixels from the active SPS.
    crop_left: u32,
    crop_top: u32,
    /// Delayed picture buffer for POC-ordered output (matching FFmpeg's
    /// `delayed_pic`). Frames are inserted here and the minimum-POC frame
    /// is output when `delayed_pics.len() > reorder_depth`.
    /// The bool flag is `mmco_reset` — set when MMCO-5 or out_of_order==16
    /// causes a POC sequence restart. Acts as a barrier in min-POC search.
    delayed_pics: Vec<(i32, Frame, bool)>, // (poc, frame, mmco_reset)
    /// DPB slot index for the current frame's placeholder entry (Phase 3).
    /// Set when store_placeholder is called at frame start, consumed in complete_in_flight.
    current_dpb_idx: Option<usize>,
    /// Structure (1 = top field, 2 = bottom field) of the first field of the
    /// in-progress PAFF picture, or None for frame pictures and after the
    /// complementary second field has joined. A field of the opposite
    /// structure with the same frame_num joins this picture instead of
    /// starting a new one (FFmpeg h264_field_start `first_field`).
    current_paff_first: Option<u8>,
    /// FFmpeg `error_concealment` flags (default 3 = GUESS_MVS | DEBLOCK).
    /// Non-zero enables the concealment pass for undecoded macroblocks.
    error_concealment: i64,
    /// FFmpeg `err_recognition` flags (default 0). `AV_EF_EXPLODE` turns a
    /// NAL decode error into a returned error instead of a logged warning.
    err_recognition: i64,
}

// ---------------------------------------------------------------------------
// Frame-level threading types
// ---------------------------------------------------------------------------

/// Tracks an in-flight frame submitted to the thread pool.
/// No longer holds a JoinHandle — the pool manages threads.
struct InFlightFrame {
    /// Monotonic dispatch ID for FIFO result ordering.
    sequence_id: u64,
    /// Pre-computed output ordering data (from pre-dispatch state update).
    frame_mmco_reset: bool,
    out_of_order: usize,
}

// Compile-time check: types must be Send for cross-thread dispatch.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<SliceWorkUnit>();
    assert_send::<FrameDecodeContext>();
};

/// Inline deblock for a completed progressive MB row.
///
/// Deblocks the PREVIOUS row (Y-1), not the just-completed row (Y).
/// This preserves intra prediction correctness: row Y's decode read
/// pre-deblock pixels from row Y-1. It's now safe to deblock Y-1
/// since no future decode will read its pre-deblock state.
///
/// After deblocking row Y-1, row Y-2 is finalized (row Y-1's top edge
/// filter was the last write to row Y-2). So publish row Y-2.
///
/// When deblock is disabled: publish the completed row immediately.
fn inline_deblock_row(
    fdc: &mut FrameDecodeContext,
    completed_row: u32,
    mb_width: u32,
    deblock_enabled: bool,
) {
    // Multi-slice parallel decode: skip inline deblock entirely.
    // A serial deblock pass runs after all slices complete.
    // FMO decodes MBs out of raster row order, so the row-ordered inline
    // path is skipped; thread_pool deblocks the whole frame afterwards.
    if fdc.postpone_deblock || fdc.fmo_active {
        return;
    }
    if deblock_enabled {
        if completed_row > 0 {
            deblock::deblock_row(
                &mut fdc.pic,
                &fdc.mb_info,
                &fdc.slice_table,
                &fdc.slice_deblock_params,
                completed_row - 1,
                mb_width,
            );
            if completed_row > 1 {
                fdc.pic.publish_row((completed_row - 2) as i32);
            }
        }
    } else {
        fdc.pic.publish_row(completed_row as i32);
    }
}

/// Inline deblock + progress publish for a PAFF field row.
///
/// `decoded_row` is the frame MB row just decoded: even for the top field,
/// odd for the bottom field. A field MB's vertical edges only involve its own
/// field two frame rows away (`above_stride = 2 * mb_width` in deblock), so
/// the decoded row can be filtered immediately and never touches the other
/// field's lines. After filtering, row `decoded_row - 2` of this field is
/// final and is published on this field's parity counter.
///
/// The last row of each field is filtered at the field end instead: the top
/// field's last row when the bottom field starts, the bottom field's last row
/// by `deblock_last_row`. Keeping that split means every field row is
/// filtered exactly once.
fn inline_deblock_paff_row(
    fdc: &mut FrameDecodeContext,
    decoded_row: u32,
    mb_width: u32,
    deblock_enabled: bool,
    bottom: bool,
) {
    if fdc.postpone_deblock {
        return;
    }
    // One field row of delay: filter row decoded_row - 2 now that decoded_row
    // is available. The last two rows of a field are filtered at the field
    // end (bottom-field start flush for the top field, deblock_last_row for
    // the bottom field), so every field row is filtered exactly once.
    if deblock_enabled && decoded_row >= 2 {
        deblock::deblock_row(
            &mut fdc.pic,
            &fdc.mb_info,
            &fdc.slice_table,
            &fdc.slice_deblock_params,
            decoded_row - 2,
            mb_width,
        );
    }
    if decoded_row >= 2 {
        fdc.pic.publish_field_row((decoded_row - 2) as i32, bottom);
    }
}

/// Row-end deblock + publish for one decoded MB row, field aware.
///
/// `mb_addr` is the address just past the completed row. Returns the address
/// where the next MB is decoded: PAFF field slices advance two frame rows per
/// decoded field row (FFmpeg h264_slice.c `++mb_y; if (FIELD_OR_MBAFF_PICTURE)
/// ++mb_y`), frame pictures advance one.
fn finish_row(
    fdc: &mut FrameDecodeContext,
    mb_addr: u32,
    mb_width: u32,
    deblock_enabled: bool,
    is_paff: bool,
    bottom: bool,
) -> u32 {
    let decoded_row = mb_addr / mb_width - 1;
    if is_paff {
        inline_deblock_paff_row(fdc, decoded_row, mb_width, deblock_enabled, bottom);
        mb_addr + mb_width
    } else {
        inline_deblock_row(fdc, decoded_row, mb_width, deblock_enabled);
        mb_addr
    }
}

/// Flush the first field of a PAFF pair when the second field starts.
///
/// The first field's last row is never followed by another row of the same
/// field in decode order, so the inline deblock path cannot filter it; the
/// second field's first slice does it here. The first field's rows are all
/// decoded by then because slices are decoded first-field-first.
fn flush_first_field(
    fdc: &mut FrameDecodeContext,
    hdr: &SliceHeader,
    mb_width: u32,
    deblock_enabled: bool,
) {
    let first = fdc.paff_first_structure;
    if first == 0 || hdr.first_mb_in_slice != 0 {
        return;
    }
    let this = if hdr.bottom_field_flag { 2 } else { 1 };
    if first == this {
        return;
    }
    let first_bottom = first == 2;
    if deblock_enabled && fdc.mb_height >= 2 {
        let row = if first_bottom {
            fdc.mb_height - 1
        } else {
            fdc.mb_height - 2
        };
        deblock::deblock_row(
            &mut fdc.pic,
            &fdc.mb_info,
            &fdc.slice_table,
            &fdc.slice_deblock_params,
            row,
            mb_width,
        );
    }
    fdc.pic.mark_field_complete(first_bottom);
}

/// Inline deblock for a completed MBAFF pair row.
///
/// Same deferred-by-1 principle: deblocks the PREVIOUS pair row, then
/// publishes the pair row before that.
fn inline_deblock_pair_row(
    fdc: &mut FrameDecodeContext,
    pair_row: u32,
    mb_width: u32,
    deblock_enabled: bool,
) {
    if fdc.postpone_deblock {
        return;
    }
    if deblock_enabled {
        if pair_row > 0 {
            deblock::deblock_row_mbaff(
                &mut fdc.pic,
                &fdc.mb_info,
                &fdc.slice_table,
                &fdc.slice_deblock_params,
                pair_row - 1,
                mb_width,
            );
            if pair_row > 1 {
                fdc.pic.publish_row(((pair_row - 1) * 2 - 1) as i32);
            }
        }
    } else {
        fdc.pic.publish_row((pair_row * 2 + 1) as i32);
    }
}

/// Compute intra4x4 right-column modes as i8 for CABAC neighbor storage.
/// Mirrors the mode array computed in `apply_macroblock` for `NeighborContext`.
fn mb_intra4x4_modes_i8(mb: &crate::cavlc::Macroblock, constrained_intra: bool) -> [i8; 16] {
    if mb.is_intra4x4 {
        let mut modes = [-1i8; 16];
        for (i, mode) in modes.iter_mut().enumerate() {
            *mode = mb.intra4x4_pred_mode[i] as i8;
        }
        modes
    } else if mb.is_intra {
        [2i8; 16] // DC_PRED for I_16x16, I_PCM
    } else if constrained_intra {
        [-1i8; 16] // unavailable for inter when constrained_intra_pred
    } else {
        [2i8; 16] // DC_PRED for inter (matches FFmpeg fill_decode_caches)
    }
}

impl H264Decoder {
    /// Create a new H264Decoder from codec parameters.
    pub fn new(params: CodecParameters) -> Result<Self> {
        let mut decoder = Self {
            sps_list: Default::default(),
            pps_list: Box::new(std::array::from_fn(|_| None)),
            width: params.width.max(16),
            height: params.height.max(16),
            frame_num: 0,
            output_queue: VecDeque::new(),
            draining: false,
            fmo_rejected: false,
            nalff_length_size: 0,
            codec_descriptor: CodecDescriptor {
                id: CodecId::H264,
                media_type: MediaType::Video,
                name: "h264",
                long_name: "H.264 / AVC / MPEG-4 AVC / MPEG-4 part 10",
                properties: CodecProperties::LOSSY.union(CodecProperties::REORDER),
                profiles: &[],
            },
            current_fdc: None,
            current_last_hdr: None,
            pending_slices: Vec::new(),
            in_flight_queue: VecDeque::new(),
            pool: DecodeThreadPool::new(decode_thread_count()),
            next_dispatch_id: 0,
            result_buffer: HashMap::new(),
            buffer_pool: Arc::new(Mutex::new(BufferPool::new())),
            current_pts: 0,
            dpb: Dpb::new(16),
            ref_list_l0: Vec::new(),
            ref_list_l1: Vec::new(),
            current_is_idr: false,
            current_frame_num_h264: 0,
            prev_poc_msb: 0,
            prev_poc_lsb: 0,
            current_poc: 0,
            current_field_poc: [i32::MAX, i32::MAX],
            current_nal_ref_idc: 0,
            frame_num_offset: 0,
            prev_frame_num_offset: 0,
            prev_frame_num_h264: 0,
            reorder_depth: 0,
            has_bitstream_restriction: false,
            last_pocs: [i64::MIN; 16],
            crop_left: 0,
            crop_top: 0,
            delayed_pics: Vec::new(),
            current_dpb_idx: None,
            current_paff_first: None,
            error_concealment: params
                .options
                .get_i64("error_concealment")
                .or_else(|| {
                    // Debug override, same pattern as OXMPEG_NO_DEBLOCK: lets
                    // tests A/B the concealment pass without recompiling.
                    std::env::var("OXMPEG_ERROR_CONCEALMENT")
                        .ok()
                        .and_then(|v| v.parse().ok())
                })
                .unwrap_or(crate::conceal::DEFAULT_ERROR_CONCEALMENT),
            err_recognition: params.options.get_i64("err_recognition").unwrap_or(0),
        };

        // Parse avcC extradata if present (MP4/NALFF format).
        // avcC box layout:
        //   byte 0: configurationVersion (1)
        //   byte 1: AVCProfileIndication
        //   byte 2: profile_compatibility
        //   byte 3: AVCLevelIndication
        //   byte 4: 6 reserved bits (111111) + lengthSizeMinusOne (2 bits)
        //   byte 5: 3 reserved bits (111) + numOfSequenceParameterSets (5 bits)
        //   then: { u16 spsLength, spsNALUnit[spsLength] } * numSPS
        //   then: u8 numOfPictureParameterSets
        //   then: { u16 ppsLength, ppsNALUnit[ppsLength] } * numPPS
        if params.extradata.len() >= 7 && params.extradata[0] == 1 {
            decoder.nalff_length_size = (params.extradata[4] & 0x03) + 1;
            decoder.parse_avcc_extradata(&params.extradata)?;
        }

        Ok(decoder)
    }

    /// Parse SPS and PPS NAL units from avcC extradata.
    fn parse_avcc_extradata(&mut self, extradata: &[u8]) -> Result<()> {
        if extradata.len() < 7 {
            return Err(Error::InvalidData);
        }

        let mut pos = 5;

        // Parse SPS entries
        let num_sps = (extradata[pos] & 0x1F) as usize;
        pos += 1;
        for _ in 0..num_sps {
            if pos + 2 > extradata.len() {
                return Err(Error::InvalidData);
            }
            let sps_len = u16::from_be_bytes([extradata[pos], extradata[pos + 1]]) as usize;
            pos += 2;
            if pos + sps_len > extradata.len() {
                return Err(Error::InvalidData);
            }
            // The SPS NAL unit includes the header byte; parse_sps expects RBSP after it.
            if sps_len > 1 {
                let nalus = split_annex_b(
                    // Wrap in a fake start code so split_annex_b can parse it,
                    // or just call parse_nal_unit directly. Since we have raw NAL
                    // bytes (header + RBSP), we can manually handle this.
                    &extradata[pos..pos + sps_len],
                );
                // split_annex_b won't work on raw bytes without start codes.
                // Instead, parse manually: byte 0 is NAL header, rest is raw RBSP.
                if let Ok(sps) = parse_sps_from_nal(&extradata[pos..pos + sps_len]) {
                    let id = sps.sps_id as usize;
                    self.apply_sps(&sps);
                    self.sps_list[id] = Some(sps);
                }
                // Suppress unused variable warning
                let _ = nalus;
            }
            pos += sps_len;
        }

        // Parse PPS entries
        if pos >= extradata.len() {
            return Ok(());
        }
        let num_pps = extradata[pos] as usize;
        pos += 1;
        for _ in 0..num_pps {
            if pos + 2 > extradata.len() {
                return Err(Error::InvalidData);
            }
            let pps_len = u16::from_be_bytes([extradata[pos], extradata[pos + 1]]) as usize;
            pos += 2;
            if pos + pps_len > extradata.len() {
                return Err(Error::InvalidData);
            }
            if pps_len > 1 {
                match parse_pps_from_nal(&extradata[pos..pos + pps_len], &self.sps_list) {
                    Ok(pps) => {
                        let id = pps.pps_id as usize;
                        self.pps_list[id] = Some(pps);
                    }
                    Err(Error::PatchwelcomeNotImplemented) => {
                        warn!("FMO PPS in extradata rejected");
                        self.fmo_rejected = true;
                    }
                    Err(_) => {}
                }
            }
            pos += pps_len;
        }

        Ok(())
    }

    /// Compute Picture Order Count (type 0) per ITU-T H.264 Section 8.2.1.1.
    ///
    /// For IDR: POC = 0, reset prev_poc_msb/lsb.
    /// For non-IDR: compute poc_msb from wrap-around detection of poc_lsb,
    /// then poc = poc_msb + pic_order_cnt_lsb.
    fn compute_poc_type0(
        &mut self,
        sps: &Sps,
        hdr: &SliceHeader,
        is_idr: bool,
        _nal_ref_idc: u8,
    ) -> i32 {
        if is_idr {
            self.prev_poc_msb = 0;
            self.prev_poc_lsb = 0;
            let poc = hdr.pic_order_cnt_lsb as i32;
            let mut field_poc = [poc, poc];
            if !hdr.field_pic_flag {
                field_poc[1] += hdr.delta_pic_order_cnt_bottom;
            }
            self.set_current_field_poc(hdr, field_poc);
            return poc;
        }

        let max_poc_lsb = 1u32 << sps.log2_max_poc_lsb;
        let poc_lsb = hdr.pic_order_cnt_lsb;

        // Detect MSB wrap-around (spec 8-3)
        let poc_msb = if poc_lsb < self.prev_poc_lsb
            && (self.prev_poc_lsb.wrapping_sub(poc_lsb)) >= max_poc_lsb / 2
        {
            self.prev_poc_msb + max_poc_lsb as i32
        } else if poc_lsb > self.prev_poc_lsb
            && (poc_lsb.wrapping_sub(self.prev_poc_lsb)) > max_poc_lsb / 2
        {
            self.prev_poc_msb - max_poc_lsb as i32
        } else {
            self.prev_poc_msb
        };

        let poc = poc_msb + poc_lsb as i32;
        let mut field_poc = [poc, poc];
        if !hdr.field_pic_flag {
            field_poc[1] += hdr.delta_pic_order_cnt_bottom;
        }
        self.set_current_field_poc(hdr, field_poc);
        poc
    }

    /// Record the current picture's field POCs (FFmpeg h264_parse.c
    /// ff_h264_init_poc): for a field picture only the decoded field's entry
    /// is set, the complementary field keeps i32::MAX.
    fn set_current_field_poc(&mut self, hdr: &SliceHeader, field_poc: [i32; 2]) {
        if !hdr.field_pic_flag {
            self.current_field_poc = field_poc;
        } else if hdr.bottom_field_flag {
            self.current_field_poc = [i32::MAX, field_poc[1]];
        } else {
            self.current_field_poc = [field_poc[0], i32::MAX];
        }
    }

    /// Compute frame_num_offset, handling wrap when frame_num < prev_frame_num.
    ///
    /// Reference: FFmpeg h264_parse.c:287-289.
    fn compute_frame_num_offset(&mut self, frame_num: u32, max_frame_num: u32, is_idr: bool) {
        if is_idr {
            self.prev_frame_num_offset = 0;
            self.frame_num_offset = 0;
        } else {
            self.frame_num_offset = self.prev_frame_num_offset;
            if frame_num < self.prev_frame_num_h264 {
                self.frame_num_offset += max_frame_num as i32;
            }
        }
    }

    /// Compute POC for poc_type == 2.
    ///
    /// Reference: FFmpeg h264_parse.c:344-352.
    fn compute_poc_type2(&mut self, frame_num: u32, nal_ref_idc: u8) -> i32 {
        let mut poc = 2 * (self.frame_num_offset + frame_num as i32);
        if nal_ref_idc == 0 {
            poc -= 1;
        }
        self.current_field_poc = [poc, poc];
        poc
    }

    /// Expected POC (before slice deltas) for poc_type == 1.
    ///
    /// Reference: FFmpeg h264_parse.c:308-343 (`ff_h264_init_poc`).
    fn poc_type1_expected(&self, sps: &Sps, hdr: &SliceHeader, nal_ref_idc: u8) -> i64 {
        let abs_frame_num = if sps.num_ref_frames_in_poc_cycle != 0 {
            let mut afn = self.frame_num_offset + hdr.frame_num as i32;
            if nal_ref_idc == 0 && afn > 0 {
                afn -= 1;
            }
            afn
        } else {
            0
        };

        if abs_frame_num > 0 {
            let expected_delta_per_poc_cycle: i64 =
                sps.offset_for_ref_frame.iter().map(|&v| v as i64).sum();
            let poc_cycle_length = sps.num_ref_frames_in_poc_cycle as i32;
            let poc_cycle_cnt = (abs_frame_num - 1) / poc_cycle_length;
            let frame_num_in_poc_cycle = ((abs_frame_num - 1) % poc_cycle_length) as usize;

            let mut ep = poc_cycle_cnt as i64 * expected_delta_per_poc_cycle;
            for i in 0..=frame_num_in_poc_cycle {
                ep += sps.offset_for_ref_frame[i] as i64;
            }
            if nal_ref_idc == 0 {
                ep += sps.offset_for_non_ref_pic as i64;
            }
            ep
        } else {
            0
        }
    }

    /// Record the picture POC for poc_type 1 and return the frame POC.
    fn compute_poc_type1(&mut self, sps: &Sps, hdr: &SliceHeader, nal_ref_idc: u8) -> i32 {
        let expectedpoc = self.poc_type1_expected(sps, hdr, nal_ref_idc);
        // field_poc[0] and field_poc[1]; the frame POC is their minimum.
        let field_poc_0 = expectedpoc + hdr.delta_pic_order_cnt[0] as i64;
        let mut field_poc_1 = field_poc_0 + sps.offset_for_top_to_bottom_field as i64;
        if !hdr.field_pic_flag {
            field_poc_1 += hdr.delta_pic_order_cnt[1] as i64;
        }
        // For frame mode, POC is min of both fields
        self.set_current_field_poc(hdr, [field_poc_0 as i32, field_poc_1 as i32]);
        (field_poc_0.min(field_poc_1)) as i32
    }

    /// Update decoder dimensions from an SPS.
    fn apply_sps(&mut self, sps: &Sps) {
        /// Maximum number of DPB MBs for a given level_idc.
        /// From H.264 Table A-1, matching FFmpeg h264_ps.c level_max_dpb_mbs.
        fn level_max_dpb_mbs(level_idc: u8) -> u32 {
            match level_idc {
                9 => 396, // Level 1b
                10 => 396,
                11 => 900,
                12 | 13 | 20 => 2376,
                21 => 4752,
                22 | 30 => 8100,
                31 => 18000,
                32 => 20480,
                40 | 41 => 32768,
                42 => 34816,
                50..=52 => 184320,
                _ => 184320,
            }
        }

        let w = sps.width();
        let h = sps.height();
        if w > 0 && h > 0 {
            self.width = w;
            self.height = h;
        }
        self.crop_left = sps.crop_left;
        self.crop_top = sps.crop_top;

        // Pre-set reorder_depth from VUI num_reorder_frames (matching FFmpeg
        // h264_slice.c:1304-1306). This ensures the reorder buffer is active
        // before the first B-frame arrives.
        //
        // FFmpeg reads `sps->bitstream_restriction_flag` from the *current*
        // SPS on every selection (h264_slice.c:1334,1357), so the flag is not
        // sticky across SPS changes; reorder_depth itself only grows.
        self.has_bitstream_restriction = sps.num_reorder_frames >= 0;
        if self.has_bitstream_restriction {
            let nr = sps.num_reorder_frames as usize;
            if nr > self.reorder_depth {
                self.reorder_depth = nr;
            }
        } else if sps.profile_idc != 66 {
            // When VUI bitstream_restriction is absent and the profile
            // supports B-frames (non-Baseline), estimate reorder depth
            // from the level's max DPB capacity (matching FFmpeg
            // h264_ps.c:538-550). FFmpeg normally discovers reorder depth
            // via avformat_find_stream_info probing; since oxmpeg doesn't
            // probe, we pre-set it from the level to avoid premature
            // output of P-frames before their B-frame successors arrive.
            let mb_count = sps.mb_width * sps.mb_height;
            let level_dpb_frames = level_max_dpb_mbs(sps.level_idc)
                .checked_div(mb_count)
                .map_or(1, |v| v.min(15) as usize);
            // Cap at max_num_ref_frames (like FFmpeg) to avoid excessive
            // buffering for small frames at high levels.
            let estimated = level_dpb_frames.min(sps.max_num_ref_frames as usize);
            if estimated > self.reorder_depth {
                self.reorder_depth = estimated;
            }
        }
    }

    /// Fill frame_num gap by creating dummy DPB entries.
    ///
    /// When frame_num is not consecutive with prev_frame_num, advance
    /// prev_frame_num through each missing value, creating dummy DPB
    /// entries (cloned from the most recent short-term ref) and running
    /// sliding window marking for each.
    ///
    /// Reference: FFmpeg h264_slice.c:1506-1570.
    fn fill_frame_num_gap(&mut self, frame_num: u32, max_frame_num: u32, sps: &Sps) {
        let expected_next = (self.prev_frame_num_h264 + 1) % max_frame_num;
        if frame_num == self.prev_frame_num_h264 || frame_num == expected_next {
            return;
        }

        debug!(
            frame_num,
            prev_frame_num = self.prev_frame_num_h264,
            max_frame_num,
            max_refs = sps.max_num_ref_frames,
            gaps_allowed = sps.gaps_in_frame_num_allowed,
            "frame_num gap detected"
        );

        if !sps.gaps_in_frame_num_allowed {
            self.last_pocs = [i64::MIN; 16];
        }

        let mb_w = sps.mb_width;
        let mb_h = sps.mb_height;
        let pic_w = mb_w * 16;
        let pic_h = mb_h * 16;
        let y_stride = pic_w as usize;
        let uv_stride = (pic_w / 2) as usize;
        let total_4x4 = (mb_w * mb_h * 16) as usize;

        let max_refs = sps.max_num_ref_frames;

        // Find the most recent short-term ref to clone pixel data from
        // (error concealment, matching FFmpeg h264_slice.c:1546-1558).
        let prev_pic = self
            .dpb
            .entries
            .iter()
            .filter_map(|e| e.as_ref())
            .filter(|e| e.status == RefStatus::ShortTerm)
            .max_by_key(|e| e.frame_num)
            .map(|e| (Arc::clone(&e.pic), e.poc));

        // Safety limit: never fill more than max_frame_num steps
        let mut steps = 0u32;
        while self.prev_frame_num_h264 != frame_num
            && (self.prev_frame_num_h264 + 1) % max_frame_num != frame_num
            && steps < max_frame_num
        {
            self.prev_frame_num_h264 = (self.prev_frame_num_h264 + 1) % max_frame_num;
            steps += 1;

            let gap_frame_num = self.prev_frame_num_h264;

            // Clone previous ref picture data, or use mid-grey fallback.
            // Arc::clone is a cheap refcount bump — gap frames share pixel data.
            let (pic, poc) = if let Some((prev_pic, prev_poc)) = &prev_pic {
                (Arc::clone(prev_pic), *prev_poc + 2 * steps as i32)
            } else {
                let pic = SharedPicture::new(PictureBuffer {
                    y: vec![128u8; y_stride * pic_h as usize],
                    u: vec![128u8; uv_stride * (pic_h / 2) as usize],
                    v: vec![128u8; uv_stride * (pic_h / 2) as usize],
                    y_stride,
                    uv_stride,
                    width: pic_w,
                    height: pic_h,
                    mb_width: mb_w,
                    mb_height: mb_h,
                    bit_depth: sps.bit_depth_luma,
                    chroma_format_idc: sps.chroma_format_idc,
                    ..PictureBuffer::empty()
                });
                // FFmpeg h264_slice.c:1547-1548 reports INT_MAX progress for
                // gap frames. No decode worker will publish rows for this
                // mid-grey placeholder, so mark it complete here to keep
                // `wait_for_row()` on later reference frames from blocking.
                pic.mark_complete();
                (pic, 0)
            };

            let entry = DpbEntry {
                pic,
                poc,
                field_poc: [poc, poc],
                ref_mask: 0,
                frame_num: gap_frame_num,
                status: RefStatus::Unused,
                long_term_frame_idx: 0,
                mv_info: vec![[0i16; 2]; total_4x4],
                ref_info: vec![-1i8; total_4x4],
                mv_info_l1: vec![[0i16; 2]; total_4x4],
                ref_info_l1: vec![-1i8; total_4x4],
                mb_intra: vec![true; (mb_w * mb_h) as usize],
                mbaff: false,
                field_picture: false,
                mb_field: vec![false; (mb_w * mb_h) as usize],
                mb_kind: vec![direct::MBK_INTRA; (mb_w * mb_h) as usize],
                raw_l0: Vec::new(),
                raw_l1: Vec::new(),
                ref_enc_l0: Vec::new(),
                ref_enc_l1: Vec::new(),
                needs_output: false,
                ref_poc_l0: Vec::new(),
                ref_poc_l1: Vec::new(),
                ref_poc_field_l0: [Vec::new(), Vec::new()],
                ref_poc_field_l1: [Vec::new(), Vec::new()],
                ref_enc_field_l0: [Vec::new(), Vec::new()],
                ref_enc_field_l1: [Vec::new(), Vec::new()],
            };

            // Make room if DPB is full
            if self.dpb.is_full() {
                self.dpb.remove_oldest_short_term();
                if self.dpb.is_full() {
                    for i in 0..self.dpb.entries.len() {
                        if let Some(e) = &self.dpb.entries[i]
                            && e.status == RefStatus::Unused
                        {
                            self.dpb.entries[i] = None;
                            break;
                        }
                    }
                }
            }

            if let Some(dpb_idx) = self.dpb.store(entry) {
                refs::sliding_window_mark_gap(
                    &mut self.dpb,
                    max_refs,
                    dpb_idx,
                    gap_frame_num,
                    max_frame_num,
                );
            }
        }
    }

    /// Process a single NAL unit.
    #[tracing::instrument(skip_all, fields(nal_type = ?nalu.nal_type))]
    fn process_nal(&mut self, nalu: &NalUnit, pkt_pts: i64) -> Result<()> {
        match nalu.nal_type {
            NalUnitType::Sps => match parse_sps(&nalu.data) {
                Ok(sps) => {
                    let id = sps.sps_id as usize;
                    debug!(
                        sps_id = id,
                        width = sps.width(),
                        height = sps.height(),
                        frame_mbs_only = sps.frame_mbs_only_flag,
                        mb_aff = sps.mb_aff,
                        "SPS parsed"
                    );
                    self.apply_sps(&sps);
                    self.sps_list[id] = Some(sps);
                }
                Err(e) => {
                    warn!(error = ?e, "SPS parse failed");
                }
            },
            NalUnitType::Pps => match parse_pps(&nalu.data, &self.sps_list) {
                Ok(pps) => {
                    let id = pps.pps_id as usize;
                    debug!(pps_id = id, sps_id = pps.sps_id, "PPS parsed");
                    self.pps_list[id] = Some(pps);
                }
                Err(e) => {
                    if e == Error::PatchwelcomeNotImplemented {
                        // FFmpeg w62 leaves the PPS unset and rejects every
                        // slice that follows. Do the same: slices using the
                        // remaining valid PPS would reference pictures that
                        // were never decoded, producing garbage frames.
                        self.fmo_rejected = true;
                    }
                    warn!(error = ?e, "PPS parse failed");
                }
            },
            NalUnitType::Idr | NalUnitType::Slice => {
                if self.fmo_rejected {
                    return Ok(());
                }
                // Parse slice header
                let hdr = parse_slice_header(
                    &nalu.data,
                    nalu.nal_type,
                    nalu.nal_ref_idc,
                    &self.sps_list,
                    &self.pps_list,
                )?;

                trace!(
                    field_pic = hdr.field_pic_flag,
                    bottom = hdr.bottom_field_flag,
                    poc_lsb = hdr.pic_order_cnt_lsb,
                    first_mb = hdr.first_mb_in_slice,
                    frame_num = hdr.frame_num,
                    slice_type = ?hdr.slice_type,
                    "SLICE header parsed"
                );

                // Look up PPS and SPS for this slice (clone to avoid borrow conflicts)
                let pps = self.pps_list[hdr.pps_id as usize]
                    .clone()
                    .ok_or(Error::InvalidData)?;
                let sps = self.sps_list[pps.sps_id as usize]
                    .clone()
                    .ok_or(Error::InvalidData)?;

                let is_idr = nalu.nal_type == NalUnitType::Idr;
                // FMO is decoded only for progressive frame pictures with CAVLC.
                // CABAC and interlaced FMO stay rejected (no frames emitted),
                // matching the former unconditional PPS rejection.
                if pps.num_slice_groups > 1
                    && (pps.entropy_coding_mode_flag
                        || !sps.frame_mbs_only_flag
                        || hdr.field_pic_flag)
                {
                    self.fmo_rejected = true;
                    return Ok(());
                }
                // FFmpeg picture_structure: 1 = top field, 2 = bottom field,
                // 3 = frame. A second field of opposite structure with the
                // same frame_num joins the first field's FrameDecodeContext
                // (h264_slice.c:1483-1532), in either bitstream order.
                let field_structure = if hdr.field_pic_flag {
                    if hdr.bottom_field_flag { 2 } else { 1 }
                } else {
                    3
                };
                let paff_continuation = field_structure != 3
                    && self
                        .current_paff_first
                        .is_some_and(|f| f != field_structure)
                    && hdr.first_mb_in_slice == 0
                    && self.current_fdc.is_some()
                    && self.current_frame_num_h264 == hdr.frame_num;

                // FMO pictures may start at any first_mb_in_slice, so
                // FMO-involved slices use JM's picture-boundary comparison
                // instead of the first_mb == 0 rule.
                let fmo_involved = pps.num_slice_groups > 1
                    || self.current_last_hdr.as_ref().is_some_and(|prev| {
                        self.pps_list
                            .get(prev.pps_id as usize)
                            .and_then(|p| p.as_ref())
                            .is_some_and(|p| p.num_slice_groups > 1)
                    });
                let starts_new_picture = if fmo_involved {
                    !paff_continuation
                        && match &self.current_last_hdr {
                            Some(prev) => is_new_picture_jm(
                                &hdr,
                                prev,
                                is_idr,
                                self.current_is_idr,
                                nalu.nal_ref_idc,
                                self.current_nal_ref_idc,
                                sps.poc_type,
                                pps.bottom_field_pic_order_in_frame_present,
                            ),
                            None => true,
                        }
                } else {
                    hdr.first_mb_in_slice == 0 && !paff_continuation
                };
                let is_first_slice_of_picture = starts_new_picture;

                if paff_continuation {
                    // The complementary second field never runs the picture-start
                    // POC computation. Derive its field POC with the POC state
                    // left by the first field (FFmpeg recomputes per slice).
                    let second_idx = usize::from(hdr.bottom_field_flag);
                    let first_idx = 1 - second_idx;
                    match sps.poc_type {
                        0 => {
                            // FFmpeg ff_h264_init_poc derives the MSB of the
                            // second field from the first field's POC MSB
                            // (prev_poc_msb/prev_poc_lsb are updated after
                            // every field there; Oxmpeg keeps them per
                            // picture, so recover them from the first POC).
                            let first_lsb = self
                                .current_last_hdr
                                .as_ref()
                                .map_or(0, |h| h.pic_order_cnt_lsb as i32);
                            let first_msb = self.current_field_poc[first_idx] - first_lsb;
                            let max_poc_lsb = 1i32 << sps.log2_max_poc_lsb;
                            let lsb = hdr.pic_order_cnt_lsb as i32;
                            let msb = if lsb < first_lsb && first_lsb - lsb >= max_poc_lsb / 2 {
                                first_msb + max_poc_lsb
                            } else if lsb > first_lsb && first_lsb - lsb < -max_poc_lsb / 2 {
                                first_msb - max_poc_lsb
                            } else {
                                first_msb
                            };
                            self.current_field_poc[second_idx] = msb + lsb;
                        }
                        1 => {
                            // FFmpeg ff_h264_init_poc: field_poc[0] =
                            // expectedpoc + delta_poc[0], field_poc[1] =
                            // field_poc[0] + offset_for_top_to_bottom_field.
                            let expectedpoc = self.poc_type1_expected(&sps, &hdr, nalu.nal_ref_idc);
                            let fp0 = (expectedpoc + hdr.delta_pic_order_cnt[0] as i64) as i32;
                            let fp1 =
                                (fp0 as i64 + sps.offset_for_top_to_bottom_field as i64) as i32;
                            self.current_field_poc[second_idx] =
                                if second_idx == 0 { fp0 } else { fp1 };
                        }
                        _ => {
                            // POC type 2: field POCs of a picture share one
                            // base value; mirror the decoded field.
                            self.current_field_poc[second_idx] = self.current_field_poc[first_idx];
                        }
                    }
                    // FFmpeg ff_h264_init_poc: picture POC = min of field POCs.
                    self.current_poc = self.current_field_poc[0].min(self.current_field_poc[1]);
                }

                // Check if this starts a new frame
                if starts_new_picture {
                    // Flush any in-progress frame and store in DPB
                    self.finish_current_frame();
                    // Remember this field as the first of a possible
                    // complementary pair; the opposite field with the same
                    // frame_num joins it (FFmpeg h264_field_start).
                    self.current_paff_first = (field_structure != 3).then_some(field_structure);

                    debug!(
                        slice_type = ?hdr.slice_type,
                        first_mb = hdr.first_mb_in_slice,
                        frame_num = hdr.frame_num,
                        poc = self.current_poc,
                        pps_id = hdr.pps_id,
                        slice_qp = hdr.slice_qp,
                        num_ref_l0 = hdr.num_ref_idx_l0_active,
                        num_ref_l1 = hdr.num_ref_idx_l1_active,
                        deblock_idc = hdr.disable_deblocking_filter_idc,
                        cabac_init_idc = hdr.cabac_init_idc,
                        direct_spatial = hdr.direct_spatial_mv_pred_flag,
                        weighted_bipred_idc = hdr.weighted_bipred_idc,
                        sp_switch = hdr.sp_for_switch_flag,
                        slice_qs = hdr.slice_qs,
                        mmco_count = hdr.mmco_ops.len(),
                        is_idr,
                        use_weight = hdr.use_weight,
                        use_weight_chroma = hdr.use_weight_chroma,
                        "SLICE"
                    );

                    // Start new frame context
                    self.current_fdc =
                        Some(FrameDecodeContext::new(&sps, &pps, Some(&self.buffer_pool)));
                    if let Some(fdc) = self.current_fdc.as_mut() {
                        // Structure of this picture's first field (0 = frame
                        // picture). The worker decodes that field first and
                        // flushes its last row when the second field starts.
                        fdc.paff_first_structure = if field_structure != 3 {
                            field_structure
                        } else {
                            0
                        };
                    }
                    // Store the packet PTS for this frame, matching FFmpeg's
                    // ff_decode_frame_props which copies pkt->pts to frame->pts.
                    self.current_pts = pkt_pts;
                    self.current_is_idr = is_idr;
                    self.current_frame_num_h264 = hdr.frame_num;
                    self.current_nal_ref_idc = nalu.nal_ref_idc;

                    // Dynamic reorder depth increase (matching FFmpeg
                    // h264_slice.c:1328-1331). B-frames need at least depth 1.
                    if hdr.slice_type.is_b() && self.reorder_depth < 1 {
                        self.reorder_depth = 1;
                    }

                    // Frame num gap fill (H.264 Section 8.2.5.2).
                    // When frame_num is not consecutive, advance prev_frame_num
                    // through each gap value, creating dummy DPB entries and
                    // running sliding window marking for each.
                    // Reference: FFmpeg h264_slice.c:1506-1570.
                    let max_frame_num = 1u32 << sps.log2_max_frame_num;
                    if !is_idr {
                        self.fill_frame_num_gap(hdr.frame_num, max_frame_num, &sps);
                    }

                    // Compute spec-compliant POC
                    self.compute_frame_num_offset(hdr.frame_num, max_frame_num, is_idr);

                    if sps.poc_type == 0 {
                        self.current_poc =
                            self.compute_poc_type0(&sps, &hdr, is_idr, nalu.nal_ref_idc);
                    } else if sps.poc_type == 1 {
                        self.current_poc = self.compute_poc_type1(&sps, &hdr, nalu.nal_ref_idc);
                    } else {
                        // POC type 2
                        self.current_poc = self.compute_poc_type2(hdr.frame_num, nalu.nal_ref_idc);
                    }

                    trace!(
                        poc = self.current_poc,
                        field_poc = ?self.current_field_poc,
                        field_pic = hdr.field_pic_flag,
                        bottom = hdr.bottom_field_flag,
                        poc_lsb = hdr.pic_order_cnt_lsb,
                        "POC computed"
                    );

                    // Early DPB insertion (Phase 3): store a placeholder so
                    // later frames can find this picture in ref lists. MC will
                    // wait_for_row() until the needed rows are decoded.
                    if nalu.nal_ref_idc > 0 || is_idr {
                        // Make room in DPB if needed
                        if self.dpb.is_full() {
                            self.dpb.remove_oldest_short_term();
                            if self.dpb.is_full() {
                                for i in 0..self.dpb.entries.len() {
                                    if let Some(e) = &self.dpb.entries[i]
                                        && e.status == RefStatus::Unused
                                    {
                                        self.dpb.entries[i] = None;
                                        break;
                                    }
                                }
                            }
                        }
                        if let Some(ref fdc) = self.current_fdc {
                            let shared = fdc.pic.shared().clone();
                            self.current_dpb_idx = self.dpb.store_placeholder_fields(
                                shared,
                                self.current_poc,
                                self.current_field_poc,
                                0,
                                hdr.frame_num,
                                hdr.field_pic_flag,
                            );
                        }
                    }
                }

                if paff_continuation {
                    // The first field is already decoded at decode time. Make
                    // its DPB slot a short-term reference with a mask for that
                    // field only: a full-frame mask would let the second field
                    // reference its own unwritten rows (Appendix K). FFmpeg's
                    // second-field ref list (h264_slice.c:1981) has exactly
                    // this one first-field entry.
                    let first_structure = self.current_paff_first.unwrap_or(1);
                    if let Some(idx) = self.current_dpb_idx
                        && let Some(entry) = self.dpb.get_mut(idx)
                    {
                        entry.status = RefStatus::ShortTerm;
                        entry.ref_mask = first_structure;
                        // FFmpeg ff_h264_init_poc fills the picture's field
                        // POCs and sets poc = min(field POCs) for each field.
                        entry.field_poc = self.current_field_poc;
                        entry.poc = self.current_poc;
                    }
                    // FFmpeg marks every field picture at its end, so the first
                    // field's MMCO / sliding-window bookkeeping is already
                    // visible when the second field's reference list is
                    // built. Oxmpeg parses both fields before decoding them,
                    // so run the first field's marking here.
                    if !is_idr
                        && let Some(first_hdr) = self.current_last_hdr.clone()
                        && let Some(idx) = self.current_dpb_idx
                    {
                        let max_frame_num = 1u32 << sps.log2_max_frame_num;
                        refs::mark_first_field(
                            &mut self.dpb,
                            &first_hdr,
                            hdr.frame_num,
                            max_frame_num,
                            sps.max_num_ref_frames,
                            Some(idx),
                            first_structure,
                        );
                    }
                    if let Some(fdc) = self.current_fdc.as_mut() {
                        // The first field is not decoded yet at parse time (the
                        // frame is dispatched later), so progress is published
                        // by the decode thread when it reaches the first
                        // second-field slice (inline_deblock_paff_row callers).
                        fdc.is_mbaff = false; // pure PAFF never uses MBAFF pair deblock
                    }
                    self.current_paff_first = None;
                }

                // Build reference lists per-slice. Different slices within
                // a frame can have different types (e.g., CABAST3 has
                // alternating I/P slices). Each P/B slice needs its own
                // reference list; I-slices clear the lists.
                if hdr.slice_type.is_p() {
                    let max_frame_num = 1u32 << sps.log2_max_frame_num;
                    trace!(
                        dpb = ?self.dpb.entries.iter().enumerate().filter_map(|(i, e)| e.as_ref().map(|e| (i, e.poc, e.frame_num, e.status, e.ref_mask))).collect::<Vec<_>>(),
                        "DPB state at slice"
                    );
                    self.ref_list_l0 = refs::build_ref_list_p(
                        &self.dpb,
                        &hdr,
                        hdr.frame_num,
                        max_frame_num,
                        field_structure,
                    );
                    self.ref_list_l1.clear();
                    debug!(
                        poc = self.current_poc,
                        l0_len = self.ref_list_l0.len(),
                        l0_pocs = ?self.ref_list_l0.iter().map(|e| self.dpb.get(e.dpb_idx).map(|d| d.poc)).collect::<Vec<_>>(),
                        l0_frame_nums = ?self.ref_list_l0.iter().map(|e| self.dpb.get(e.dpb_idx).map(|d| d.frame_num)).collect::<Vec<_>>(),
                        "REFLIST"
                    );
                } else if hdr.slice_type.is_b() {
                    let max_frame_num_b = 1u32 << sps.log2_max_frame_num;
                    let (l0, l1) = refs::build_ref_list_b(
                        &self.dpb,
                        &hdr,
                        self.current_poc,
                        max_frame_num_b,
                        field_structure,
                    );
                    debug!(
                        poc = self.current_poc,
                        l0_len = l0.len(),
                        l1_len = l1.len(),
                        l0_pocs = ?l0.iter().map(|e| self.dpb.get(e.dpb_idx).map(|d| d.poc)).collect::<Vec<_>>(),
                        l1_pocs = ?l1.iter().map(|e| self.dpb.get(e.dpb_idx).map(|d| d.poc)).collect::<Vec<_>>(),
                        "REFLIST"
                    );
                    self.ref_list_l0 = l0;
                    self.ref_list_l1 = l1;
                } else {
                    self.ref_list_l0.clear();
                    self.ref_list_l1.clear();
                }

                // Buffer this slice for worker thread decode.
                // Take the fdc temporarily to avoid borrow conflicts with self.dpb.
                if let Some(mut fdc) = self.current_fdc.take() {
                    // Track slice boundaries for neighbor availability.
                    // The first slice of a picture starts at 0; continuations
                    // increment. FMO pictures can start at first_mb != 0, so
                    // there the picture-start flag decides instead.
                    if fmo_involved {
                        if !is_first_slice_of_picture {
                            fdc.current_slice += 1;
                        }
                    } else if hdr.first_mb_in_slice > 0 {
                        fdc.current_slice += 1;
                    }

                    // Store per-slice deblocking parameters on the FDC.
                    // The worker thread uses these for inline deblock.
                    let slice_idx = fdc.current_slice as usize;
                    let (slice_chroma_qp_offset, slice_bit_depth) = self.pps_list
                        [hdr.pps_id as usize]
                        .as_ref()
                        .map_or(([0, 0], 8), |pps| {
                            (pps.chroma_qp_index_offset, pps.bit_depth_luma)
                        });
                    if slice_idx >= fdc.slice_deblock_params.len() {
                        fdc.slice_deblock_params
                            .resize(slice_idx + 1, deblock::SliceDeblockParams::default());
                    }
                    fdc.slice_deblock_params[slice_idx] = deblock::SliceDeblockParams {
                        alpha_c0_offset: hdr.slice_alpha_c0_offset,
                        beta_offset: hdr.slice_beta_offset,
                        disable_deblocking_filter_idc: hdr.disable_deblocking_filter_idc,
                        chroma_qp_index_offset: slice_chroma_qp_offset,
                        bit_depth_luma: slice_bit_depth,
                        is_sp: matches!(hdr.slice_type, SliceType::SP | SliceType::SI),
                    };

                    // Build list of reference entries for MC.
                    let to_ref_pic = |entry: &RefListEntry| {
                        self.dpb.get(entry.dpb_idx).map(|e| {
                            if entry.parity == 3 {
                                RefPic::frame(Arc::clone(&e.pic), e.poc, e.frame_num)
                            } else {
                                let poc = e.field_poc[(entry.parity - 1) as usize];
                                RefPic::field(Arc::clone(&e.pic), entry.parity, poc, e.frame_num)
                            }
                        })
                    };
                    let ref_pic_list: Vec<RefPic> =
                        self.ref_list_l0.iter().filter_map(to_ref_pic).collect();
                    let ref_pic_list_l1: Vec<RefPic> =
                        self.ref_list_l1.iter().filter_map(to_ref_pic).collect();
                    {
                        // Accumulate per-field ref POC lists for the field pair
                        // (FFmpeg H264Picture.ref_poc[field][list]).
                        let l0: Vec<i32> = ref_pic_list.iter().map(|r| r.poc).collect();
                        let l1: Vec<i32> = ref_pic_list_l1.iter().map(|r| r.poc).collect();
                        // Encoded form matched by fill_colmap: 4 * frame_num +
                        // (reference & 3), indexed like FFmpeg ref_poc[field][list].
                        let enc = |list: &[RefListEntry], dpb: &Dpb| -> Vec<i32> {
                            list.iter()
                                .map(|e| {
                                    dpb.get(e.dpb_idx)
                                        .map(|d| 4 * d.frame_num as i32 + (e.parity & 3) as i32)
                                        .unwrap_or(0)
                                })
                                .collect()
                        };
                        let l0_enc = enc(&self.ref_list_l0, &self.dpb);
                        let l1_enc = enc(&self.ref_list_l1, &self.dpb);
                        if hdr.field_pic_flag {
                            let par = usize::from(hdr.bottom_field_flag);
                            fdc.cur_ref_poc_field_l0[par] = l0;
                            fdc.cur_ref_poc_field_l1[par] = l1;
                            fdc.cur_ref_enc_field_l0[par] = l0_enc;
                            fdc.cur_ref_enc_field_l1[par] = l1_enc;
                        } else {
                            fdc.cur_ref_poc_field_l0 = [l0.clone(), l0];
                            fdc.cur_ref_poc_field_l1 = [l1.clone(), l1];
                            fdc.cur_ref_enc_field_l0 = [l0_enc.clone(), l0_enc];
                            fdc.cur_ref_enc_field_l1 = [l1_enc.clone(), l1_enc];
                        }
                    }

                    // Set per-slice DPB-derived state on the FDC, then snapshot
                    // into SliceWorkUnit. Use std::mem::take to move large vectors
                    // (col_mv etc.) into the SliceWorkUnit without double-cloning.
                    if hdr.slice_type.is_p() || hdr.slice_type.is_b() {
                        fdc.cur_l0_ref_poc = ref_pic_list.iter().map(|r| r.poc).collect();
                        // Encode DPB slot and field parity: the loop filter compares
                        // reference identity, and a field picture's list holds both
                        // fields of a pair as separate entries (FFmpeg ref2frm =
                        // 4 * frame_id + (reference & 3)).
                        fdc.cur_l0_ref_dpb = self
                            .ref_list_l0
                            .iter()
                            .map(|e| e.dpb_idx * 4 + e.parity as usize)
                            .collect();
                    } else {
                        fdc.cur_l0_ref_poc.clear();
                        fdc.cur_l0_ref_dpb.clear();
                    }
                    if hdr.slice_type.is_b() {
                        fdc.cur_l1_ref_poc = ref_pic_list_l1.iter().map(|r| r.poc).collect();
                        fdc.cur_l1_ref_dpb = self
                            .ref_list_l1
                            .iter()
                            .map(|e| e.dpb_idx * 4 + e.parity as usize)
                            .collect();
                    } else {
                        fdc.cur_l1_ref_poc.clear();
                        fdc.cur_l1_ref_dpb.clear();
                    }

                    // Current picture POC is used by direct mode and implicit
                    // weights; keep it set for every slice so traces and MB
                    // classification can rely on it.
                    fdc.cur_poc = self.current_poc;

                    // Populate colocated info from L1[0] for direct mode
                    if hdr.slice_type.is_b() && !self.ref_list_l1.is_empty() {
                        let l1_0 = &self.ref_list_l1[0];
                        let l1_0_dpb_idx = l1_0.dpb_idx;
                        if let Some(entry) = self.dpb.get(l1_0_dpb_idx) {
                            fdc.col_ref_field_poc_l0 = entry.ref_poc_field_l0.clone();
                            fdc.col_ref_field_poc_l1 = entry.ref_poc_field_l1.clone();
                            let col_poc = if l1_0.parity == 3 {
                                entry.poc
                            } else {
                                entry.field_poc[(l1_0.parity - 1) as usize]
                            };
                            fdc.col = crate::mb::ColPic {
                                poc: col_poc,
                                field_poc: entry.field_poc,
                                frame_num: entry.frame_num,
                                mbaff: entry.mbaff,
                                field_picture: entry.field_picture,
                                reference: l1_0.parity,
                                long_ref: entry.status == RefStatus::LongTerm,
                                mv_l0: entry.mv_info.clone(),
                                mv_l1: entry.mv_info_l1.clone(),
                                ref_l0: entry.ref_info.clone(),
                                ref_l1: entry.ref_info_l1.clone(),
                                raw_l0: entry.raw_l0.clone(),
                                raw_l1: entry.raw_l1.clone(),
                                mb_intra: entry.mb_intra.clone(),
                                mb_field: entry.mb_field.clone(),
                                mb_kind: entry.mb_kind.clone(),
                                ref_enc_l0: entry.ref_enc_l0.clone(),
                                ref_enc_l1: entry.ref_enc_l1.clone(),
                                ref_enc_field_l0: entry.ref_enc_field_l0.clone(),
                                ref_enc_field_l1: entry.ref_enc_field_l1.clone(),
                            };
                        }

                        // Direct-mode inputs: encoded current L0 list, field
                        // POCs and long-term flags (h264_direct.c).
                        fdc.dct.picture_structure = field_structure;
                        fdc.dct.cur_field_poc = self.current_field_poc;
                        // FFmpeg H264Ref.poc: pic_as_field() gives a field
                        // reference its own field POC (h264_refs.c:47), and
                        // that only happens for FIELD_PICTURE; MBAFF frames
                        // keep frame POCs even for single-field entries.
                        fdc.dct.l0_poc = self
                            .ref_list_l0
                            .iter()
                            .map(|e| {
                                self.dpb
                                    .get(e.dpb_idx)
                                    .map(|d| {
                                        if hdr.field_pic_flag && e.parity != 3 {
                                            d.field_poc[(e.parity - 1) as usize]
                                        } else {
                                            d.poc
                                        }
                                    })
                                    .unwrap_or(0)
                            })
                            .collect();
                        fdc.dct.l0_field_poc = self
                            .ref_list_l0
                            .iter()
                            .map(|e| {
                                self.dpb
                                    .get(e.dpb_idx)
                                    .map(|d| d.field_poc)
                                    .unwrap_or([0, 0])
                            })
                            .collect();
                        fdc.dct.l0_long = self
                            .ref_list_l0
                            .iter()
                            .map(|e| {
                                self.dpb
                                    .get(e.dpb_idx)
                                    .map(|d| d.status == RefStatus::LongTerm)
                                    .unwrap_or(false)
                            })
                            .collect();
                        fdc.dct.l0_enc = self
                            .ref_list_l0
                            .iter()
                            .map(|e| {
                                self.dpb
                                    .get(e.dpb_idx)
                                    .map(|d| 4 * d.frame_num as i32 + (e.parity & 3) as i32)
                                    .unwrap_or(0)
                            })
                            .collect();
                        let mut enc_field = Vec::with_capacity(2 * fdc.dct.l0_enc.len());
                        for enc in &fdc.dct.l0_enc {
                            for rfield in 0..2 {
                                enc_field.push((enc & !3) + rfield + 1);
                            }
                        }
                        fdc.dct.l0_enc_field = enc_field;
                        // ff_h264_direct_dist_scale_factor uses the current
                        // field's POC for field pictures, the frame POC otherwise.
                        let cur_direct_poc = if hdr.field_pic_flag {
                            self.current_field_poc[usize::from(hdr.bottom_field_flag)]
                        } else {
                            self.current_poc
                        };
                        // FFmpeg implicit_weight_table() uses the decoded field's
                        // POC for field pictures (h264_slice.c:710-727); frame
                        // pictures use the picture POC.
                        fdc.cur_poc = cur_direct_poc;
                        direct::init_direct_ref(
                            &fdc.col,
                            &mut fdc.dct,
                            fdc.is_mbaff,
                            hdr.slice_type.is_b(),
                            hdr.direct_spatial_mv_pred_flag,
                            cur_direct_poc,
                            self.ref_list_l0.len(),
                            self.ref_list_l1.len(),
                        );

                        // Pre-compute implicit weights for weighted_bipred_idc=2
                        if pps.weighted_bipred_idc == 2 {
                            fdc.compute_implicit_weights();
                        }

                        // Field-aware temporal direct inputs (FFmpeg
                        // h264_direct.c ff_h264_direct_ref_list_init +
                        // ff_h264_direct_dist_scale_factor).
                        if hdr.slice_type.is_b() && !ref_pic_list_l1.is_empty() {
                            let col_parity = self.ref_list_l1[0].parity;
                            fdc.col_field_poc = ref_pic_list_l1[0].poc;
                            fdc.col_fieldoff = if hdr.field_pic_flag
                                && (u32::from(col_parity) & u32::from(field_structure)) == 0
                            {
                                2 * col_parity as i32 - 3
                            } else {
                                0
                            };
                            fdc.cur_l0_ref_field_poc = ref_pic_list.iter().map(|r| r.poc).collect();
                            let cur_field_poc = if hdr.field_pic_flag {
                                self.current_field_poc[usize::from(hdr.bottom_field_flag)]
                            } else {
                                self.current_field_poc[0]
                            };
                            fdc.dist_scale_factor = ref_pic_list
                                .iter()
                                .map(|r| {
                                    let poc0 = r.poc;
                                    let td = (fdc.col_field_poc - poc0).clamp(-128, 127);
                                    if td == 0 {
                                        256
                                    } else {
                                        let tb = (cur_field_poc - poc0).clamp(-128, 127);
                                        let tx = (16384 + (td.abs() >> 1)) / td;
                                        ((tb * tx + 32) >> 6).clamp(-1024, 1023)
                                    }
                                })
                                .collect();
                            // map_col_to_list0 (fill_colmap, field pictures).
                            let colfield = usize::from((col_parity & 1) ^ 1);
                            let mut map0 = vec![0i32; 16 + 32];
                            let mut map1 = vec![0i32; 16 + 32];
                            for (mi, col_list) in [
                                &fdc.col_ref_field_poc_l0[colfield],
                                &fdc.col_ref_field_poc_l1[colfield],
                            ]
                            .into_iter()
                            .enumerate()
                            {
                                let map = if mi == 0 { &mut map0 } else { &mut map1 };
                                for (old_ref, &cpoc) in col_list.iter().enumerate() {
                                    if let Some(j) =
                                        fdc.cur_l0_ref_field_poc.iter().position(|&p| p == cpoc)
                                    {
                                        map[old_ref] = j as i32;
                                    }
                                }
                            }
                            fdc.map_col_to_list0 = [map0, map1];
                        }
                    }

                    if hdr.slice_type.is_b() {
                        for (i, entry) in self.ref_list_l1.iter().enumerate() {
                            trace!(
                                i,
                                dpb_idx = entry.dpb_idx,
                                parity = entry.parity,
                                pic_num = entry.pic_num,
                                "ref_pic_list L1 entry"
                            );
                        }
                    }
                    if hdr.slice_type.is_p() || hdr.slice_type.is_b() {
                        for entry in &self.ref_list_l0 {
                            if let Some(e) = self.dpb.get(entry.dpb_idx) {
                                // SAFETY: Ref frames are joined — PROGRESS_COMPLETE.
                                let pic = unsafe { e.pic.data() };
                                let s = pic.y_stride;
                                let row128: Vec<u8> = (155..166usize)
                                    .map(|x| {
                                        if 128 < pic.height as usize && x < pic.width as usize {
                                            pic.y[128 * s + x]
                                        } else {
                                            0
                                        }
                                    })
                                    .collect();
                                trace!(
                                    frame_num = self.frame_num,
                                    dpb_idx = entry.dpb_idx,
                                    parity = entry.parity,
                                    ref_frame_num = e.frame_num,
                                    ref_poc = e.poc,
                                    field_poc = ?e.field_poc,
                                    status = ?e.status,
                                    row128 = ?row128,
                                    "ref_pic_list L0 entry"
                                );
                            }
                        }
                    }

                    fdc.field_parity = if hdr.field_pic_flag {
                        u8::from(hdr.bottom_field_flag)
                    } else {
                        2
                    };

                    // Snapshot per-slice state into SliceWorkUnit.
                    // Use take() for large vectors to avoid double-cloning:
                    // DPB entry → FDC (clone), FDC → SliceWorkUnit (move).
                    let cur_slice_idx = fdc.current_slice;
                    self.pending_slices.push(SliceWorkUnit {
                        hdr: hdr.clone(),
                        rbsp: nalu.data.clone(),
                        sps: sps.clone(),
                        pps: pps.clone(),
                        ref_pics_l0: ref_pic_list,
                        ref_pics_l1: ref_pic_list_l1,
                        slice_idx: cur_slice_idx,
                        cur_l0_ref_poc: std::mem::take(&mut fdc.cur_l0_ref_poc),
                        cur_l0_ref_dpb: std::mem::take(&mut fdc.cur_l0_ref_dpb),
                        cur_l1_ref_poc: std::mem::take(&mut fdc.cur_l1_ref_poc),
                        cur_l1_ref_dpb: std::mem::take(&mut fdc.cur_l1_ref_dpb),
                        col: std::mem::take(&mut fdc.col),
                        dct: std::mem::take(&mut fdc.dct),
                        implicit_weight: std::mem::take(&mut fdc.implicit_weight),
                        cur_poc: fdc.cur_poc,
                        cur_field_poc: self.current_field_poc,
                        field_parity: fdc.field_parity,
                        col_field_poc: fdc.col_field_poc,
                        col_ref_field_poc_l0: std::mem::take(&mut fdc.col_ref_field_poc_l0),
                        col_ref_field_poc_l1: std::mem::take(&mut fdc.col_ref_field_poc_l1),
                        col_fieldoff: fdc.col_fieldoff,
                        cur_l0_ref_field_poc: std::mem::take(&mut fdc.cur_l0_ref_field_poc),
                        dist_scale_factor: std::mem::take(&mut fdc.dist_scale_factor),
                        map_col_to_list0: std::mem::take(&mut fdc.map_col_to_list0),
                        next_slice_first_mb: 0, // computed in finish_current_frame
                    });

                    self.current_last_hdr = Some(hdr.clone());
                    self.current_fdc = Some(fdc);
                }
            }
            // SEI, AUD, Filler, and other NAL types are silently ignored.
            NalUnitType::Sei
            | NalUnitType::Aud
            | NalUnitType::Filler
            | NalUnitType::EndSequence
            | NalUnitType::EndStream
            | NalUnitType::SliceA
            | NalUnitType::SliceB
            | NalUnitType::SliceC => {}
        }
        Ok(())
    }

    /// Flush a completed frame: dispatch all buffered slices to a worker
    /// thread, manage the in-flight queue, apply pre-dispatch state updates.
    ///
    /// Phase 6: the entire slice decode + last-row deblock + mark_complete
    /// runs on a dedicated std::thread. Reference frames join immediately;
    /// non-ref B-frames are deferred in in_flight_queue.
    fn finish_current_frame(&mut self) {
        if let (Some(fdc), Some(last_hdr)) = (self.current_fdc.take(), self.current_last_hdr.take())
        {
            self.current_paff_first = None;
            let mut slices = std::mem::take(&mut self.pending_slices);
            if slices.is_empty() {
                // No slices buffered — put FDC back
                self.current_fdc = Some(fdc);
                self.current_last_hdr = Some(last_hdr);
                return;
            }

            // Compute slice boundaries for parallel decode.
            // Sort by field then frame MB address: a field MB at field row 0
            // maps to frame row 0 (top) or 1 (bottom), and the whole first
            // field must be decoded before the second field starts (FFmpeg
            // decodes PAFF fields in bitstream order; the second field's
            // self-references and the first-field completion publish rely on
            // that order).
            let first_bottom = fdc.paff_first_structure == 2;
            slices.sort_by_key(|s| {
                let is_bottom = s.hdr.field_pic_flag && s.hdr.bottom_field_flag;
                let second = s.hdr.field_pic_flag && is_bottom != first_bottom;
                (
                    u8::from(second),
                    paff_frame_mb_addr(&s.hdr, s.hdr.first_mb_in_slice, fdc.mb_width),
                )
            });
            let total_mbs = fdc.mb_width * fdc.mb_height;
            for i in 0..slices.len() {
                slices[i].next_slice_first_mb = if i + 1 < slices.len() {
                    paff_frame_mb_addr(
                        &slices[i + 1].hdr,
                        slices[i + 1].hdr.first_mb_in_slice,
                        fdc.mb_width,
                    )
                } else {
                    total_mbs
                };
            }

            let deblock_enabled = std::env::var("OXMPEG_NO_DEBLOCK").is_err();
            let poc = self.current_poc;
            let frame_num_h264 = self.current_frame_num_h264;
            let nal_ref_idc = self.current_nal_ref_idc;
            let is_idr = self.current_is_idr;
            let ref_list_l0 = self.ref_list_l0.clone();
            let ref_list_l1 = self.ref_list_l1.clone();
            let dpb_idx = self.current_dpb_idx.take();
            let is_ref = nal_ref_idc > 0 || is_idr;

            // === Pre-dispatch state updates ===
            // These must happen before the next frame's process_nal to ensure
            // correct POC computation, frame_num gap fill, and ref list build.

            // IDR resets last_pocs
            if is_idr {
                self.last_pocs = [i64::MIN; 16];
            }

            let has_mmco5 = last_hdr.adaptive_ref_pic_marking
                && last_hdr
                    .mmco_ops
                    .iter()
                    .any(|op| matches!(op, crate::slice::MmcoOp::Reset));
            if has_mmco5 {
                self.last_pocs = [i64::MIN; 16];
            }

            // last_pocs update + out_of_order computation
            let cur_poc_i64 = if has_mmco5 { 0i64 } else { poc as i64 };
            let mut insert_pos = 0usize;
            for i in 0..=16 {
                if i == 16 || cur_poc_i64 < self.last_pocs[i] {
                    if i > 0 {
                        self.last_pocs[i - 1] = cur_poc_i64;
                    }
                    insert_pos = i;
                    break;
                } else if i > 0 {
                    self.last_pocs[i - 1] = self.last_pocs[i];
                }
            }

            let mut out_of_order = 16 - insert_pos;
            if last_hdr.slice_type.is_b()
                || (self.last_pocs[14] > i64::MIN && (self.last_pocs[15] - self.last_pocs[14]) > 2)
            {
                out_of_order = out_of_order.max(1);
            }

            if out_of_order == 16 {
                self.last_pocs = [i64::MIN; 16];
                self.last_pocs[0] = cur_poc_i64;
            } else if out_of_order > self.reorder_depth && !self.has_bitstream_restriction {
                self.reorder_depth = out_of_order;
            }

            // === Queue management (before state updates for correct mid_stream_idr) ===
            // Ref frames: join all queued non-ref frames first to ensure
            // correct output ordering in delayed_pics. Must happen before
            // mid_stream_idr check so delayed_pics reflects all prior frames.
            if is_ref {
                self.join_all_in_flight();
            }
            // Enforce max in-flight capacity
            let max_in_flight = decode_thread_count();
            while self.in_flight_queue.len() >= max_in_flight {
                self.join_oldest_in_flight();
            }

            let mid_stream_idr = is_idr && !self.delayed_pics.is_empty();
            let frame_mmco_reset = has_mmco5 || out_of_order == 16 || mid_stream_idr;

            // POC state update (ref frames only — non-ref don't affect POC tracking)
            if nal_ref_idc > 0 {
                let max_poc_lsb = self
                    .sps_list
                    .iter()
                    .find_map(|s| s.as_ref().map(|sps| 1u32 << sps.log2_max_poc_lsb))
                    .unwrap_or(16);
                let poc_lsb = last_hdr.pic_order_cnt_lsb;
                if is_idr {
                    self.prev_poc_msb = 0;
                    self.prev_poc_lsb = 0;
                } else {
                    let poc_msb = if poc_lsb < self.prev_poc_lsb
                        && (self.prev_poc_lsb.wrapping_sub(poc_lsb)) >= max_poc_lsb / 2
                    {
                        self.prev_poc_msb + max_poc_lsb as i32
                    } else if poc_lsb > self.prev_poc_lsb
                        && (poc_lsb.wrapping_sub(self.prev_poc_lsb)) > max_poc_lsb / 2
                    {
                        self.prev_poc_msb - max_poc_lsb as i32
                    } else {
                        self.prev_poc_msb
                    };
                    self.prev_poc_msb = poc_msb;
                    self.prev_poc_lsb = poc_lsb;
                }
            }

            // frame_num state (all frames)
            self.prev_frame_num_offset = self.frame_num_offset;
            self.prev_frame_num_h264 = frame_num_h264;
            self.frame_num += 1;

            // Note: MMCO-5 resets prev_frame_num/poc to 0 in complete_in_flight
            // (post-join). Safe because ref frames are joined before next frame.

            // === Dispatch to thread pool ===
            let seq_id = self.next_dispatch_id;
            self.next_dispatch_id += 1;

            let pkt_pts = self.current_pts;
            let second_field = slices
                .iter()
                .any(|s| s.hdr.field_pic_flag && !s.hdr.bottom_field_flag);
            self.pool.submit(Box::new(FrameWork {
                fdc,
                slices,
                deblock_enabled,
                sequence_id: seq_id,
                poc,
                field_poc: self.current_field_poc,
                frame_num_h264,
                nal_ref_idc,
                is_idr,
                last_hdr,
                ref_list_l0,
                ref_list_l1,
                dpb_idx,
                pkt_pts,
                second_field,
                error_concealment: self.error_concealment != 0,
            }));

            self.in_flight_queue.push_back(InFlightFrame {
                sequence_id: seq_id,
                frame_mmco_reset,
                out_of_order,
            });

            // Ref frames: join immediately (DPB/MMCO must complete before
            // next frame's ref list build)
            if is_ref {
                self.join_oldest_in_flight();
            }
        }
    }

    /// Wait for the oldest in-flight frame result and run post-join completion.
    /// Uses FIFO ordering: if the pool delivers results out of order, buffers
    /// them in `result_buffer` until the needed `sequence_id` arrives.
    fn join_oldest_in_flight(&mut self) {
        if let Some(frame) = self.in_flight_queue.pop_front() {
            let needed = frame.sequence_id;

            // Check buffer first
            let boxed = if let Some(b) = self.result_buffer.remove(&needed) {
                b
            } else {
                // Recv until we get the one we need, buffering others
                loop {
                    match self.pool.recv() {
                        Some(result) => {
                            if result.sequence_id == needed {
                                break result.decode;
                            }
                            self.result_buffer.insert(result.sequence_id, result.decode);
                        }
                        None => {
                            warn!("pool result channel closed unexpectedly");
                            return;
                        }
                    }
                }
            };

            self.complete_in_flight(boxed, frame.frame_mmco_reset, frame.out_of_order);
        }
    }

    /// Join all in-flight frames in dispatch order.
    fn join_all_in_flight(&mut self) {
        while !self.in_flight_queue.is_empty() {
            self.join_oldest_in_flight();
        }
    }

    /// Complete an in-flight decode: emit output frame, DPB store.
    ///
    /// Post-join work only. Pre-dispatch state updates (last_pocs, reorder_depth,
    /// POC state, frame_num) were already applied in `finish_current_frame`.
    fn complete_in_flight(
        &mut self,
        mut in_flight: Box<InFlightDecode>,
        frame_mmco_reset: bool,
        out_of_order: usize,
    ) {
        let frame = self.fdc_to_frame(&mut in_flight.fdc, &in_flight.last_hdr, in_flight.pkt_pts);
        debug!(
            poc = in_flight.poc,
            reorder_depth = self.reorder_depth,
            "frame complete"
        );

        // Add to delayed_pics and flush output
        self.delayed_pics
            .push((in_flight.poc, frame, frame_mmco_reset));

        let has_barrier = self.delayed_pics.iter().any(|(_, _, reset)| *reset);
        let allow_output = out_of_order == 0 || has_barrier;
        while allow_output && self.delayed_pics.len() > self.reorder_depth {
            let out_idx = if self.delayed_pics[0].2 {
                0
            } else {
                let barrier = self
                    .delayed_pics
                    .iter()
                    .enumerate()
                    .skip(1)
                    .find(|(_, (_, _, reset))| *reset)
                    .map(|(i, _)| i)
                    .unwrap_or(self.delayed_pics.len());
                self.delayed_pics[..barrier]
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, (poc, _, _))| *poc)
                    .map(|(i, _)| i)
                    .unwrap()
            };
            let (_, f, _) = self.delayed_pics.remove(out_idx);
            // Frame already carries the correct PTS from the packet
            // (set in fdc_to_frame). Matching FFmpeg, which never
            // overwrites frame->pts during delayed_pic output.
            self.output_queue.push_back(f);
        }

        // Non-reference pictures don't need DPB storage.
        if in_flight.nal_ref_idc == 0 {
            return;
        }

        // Store decoded picture in DPB for reference
        let mb_width = in_flight.fdc.mb_width;
        let mb_height = in_flight.fdc.mb_height;
        let total_blocks = (mb_width * mb_height * 16) as usize;

        // Encoded reference POCs (FFmpeg `cur_pic.ref_poc`): 4 * frame_num +
        // (reference & 3), the domain `fill_colmap` matches on.
        let ref_enc = |list: &[RefListEntry], dpb: &crate::dpb::Dpb| -> Vec<i32> {
            list.iter()
                .map(|entry| {
                    dpb.get(entry.dpb_idx)
                        .map(|e| 4 * e.frame_num as i32 + (entry.parity & 3) as i32)
                        .unwrap_or(0)
                })
                .collect()
        };
        let ref_enc_l0 = ref_enc(&in_flight.ref_list_l0, &self.dpb);
        let ref_enc_l1 = ref_enc(&in_flight.ref_list_l1, &self.dpb);

        let data = {
            let fdc = &in_flight.fdc;

            let mv_info = if fdc.mv_ctx.mv.len() == total_blocks {
                fdc.mv_ctx.mv.clone()
            } else {
                vec![[0i16; 2]; total_blocks]
            };
            let ref_info = if fdc.mv_ctx.ref_idx.len() == total_blocks {
                fdc.mv_ctx.ref_idx.clone()
            } else {
                vec![-1i8; total_blocks]
            };
            let mv_info_l1 = if fdc.mv_ctx.mv_l1.len() == total_blocks {
                fdc.mv_ctx.mv_l1.clone()
            } else {
                vec![[0i16; 2]; total_blocks]
            };
            let ref_info_l1 = if fdc.mv_ctx.ref_idx_l1.len() == total_blocks {
                fdc.mv_ctx.ref_idx_l1.clone()
            } else {
                vec![-1i8; total_blocks]
            };

            {
                let px = 10 * 16;
                let py = 2 * 16;
                let s = fdc.pic.y_stride;
                // The probe reads macroblock (10, 2), which does not exist in
                // pictures smaller than 11x3 macroblocks; guard the access so
                // valid small pictures do not panic.
                if px + 2 < s && py * s + px + 2 < fdc.pic.y.len() {
                    let val = fdc.pic.y[py * s + px];
                    let val2 = fdc.pic.y[py * s + px + 2];
                    tracing::trace!(
                        mb10_2_pixel0 = val,
                        mb10_2_pixel2 = val2,
                        y_ptr = ?fdc.pic.y.as_ptr(),
                        "DPB store check"
                    );
                }
            }

            let mb_intra: Vec<bool> = fdc.mb_info.iter().map(|info| info.is_intra).collect();
            // FFmpeg's `ref_index` domain, at the four 8x8 positions
            // `write_back_motion_list` stores: the raw (pre-MAP_F2F) ref of the
            // top-left 4x4 block. Field-coded MBAFF MBs keep their field-domain
            // numbering; every other MB is frame-domain. Taking it from the MV
            // context covers skip MBs too, unlike `fdc.mb_raw_l0`.
            let total_mbs = (mb_width * mb_height) as usize;
            let mut raw_l0 = vec![-1i8; total_mbs * 4];
            let mut raw_l1 = vec![-1i8; total_mbs * 4];
            for m in 0..total_mbs {
                let mx = (m % mb_width as usize) as u32;
                let my = (m / mb_width as usize) as u32;
                for k in 0..4usize {
                    let blk = 8 * (k >> 1) + 2 * (k & 1);
                    raw_l0[m * 4 + k] = fdc.mv_ctx.raw_l0(mx, my, blk);
                    raw_l1[m * 4 + k] = fdc.mv_ctx.raw_l1(mx, my, blk);
                }
            }
            PictureMbData {
                mv_info,
                ref_info,
                mv_info_l1,
                ref_info_l1,
                mb_intra,
                field_poc: in_flight.field_poc,
                mbaff: fdc.is_mbaff,
                field_picture: in_flight.last_hdr.field_pic_flag,
                mb_field: fdc.mb_field_flag.clone(),
                mb_kind: fdc.mb_kind.clone(),
                raw_l0,
                raw_l1,
                ref_enc_l0,
                ref_enc_l1,
            }
        };

        let ref_poc_l0: Vec<i32> = in_flight
            .ref_list_l0
            .iter()
            .filter_map(|entry| self.dpb.get(entry.dpb_idx).map(|e| e.poc))
            .collect();

        let ref_poc_l1: Vec<i32> = in_flight
            .ref_list_l1
            .iter()
            .filter_map(|entry| self.dpb.get(entry.dpb_idx).map(|e| e.poc))
            .collect();

        let dpb_idx = if let Some(idx) = in_flight.dpb_idx {
            self.dpb.finalize_entry(idx, data, ref_poc_l0, ref_poc_l1);
            if let Some(e) = self.dpb.get_mut(idx) {
                let fp = in_flight.fdc.cur_field_poc;
                if fp[0] != i32::MAX {
                    e.field_poc[0] = fp[0];
                }
                if fp[1] != i32::MAX {
                    e.field_poc[1] = fp[1];
                }
                for par in 0..2 {
                    if !in_flight.fdc.cur_ref_poc_field_l0[par].is_empty() {
                        e.ref_poc_field_l0[par] = in_flight.fdc.cur_ref_poc_field_l0[par].clone();
                    }
                    if !in_flight.fdc.cur_ref_poc_field_l1[par].is_empty() {
                        e.ref_poc_field_l1[par] = in_flight.fdc.cur_ref_poc_field_l1[par].clone();
                    }
                    if !in_flight.fdc.cur_ref_enc_field_l0[par].is_empty() {
                        e.ref_enc_field_l0[par] = in_flight.fdc.cur_ref_enc_field_l0[par].clone();
                    }
                    if !in_flight.fdc.cur_ref_enc_field_l1[par].is_empty() {
                        e.ref_enc_field_l1[par] = in_flight.fdc.cur_ref_enc_field_l1[par].clone();
                    }
                }
            }
            Some(idx)
        } else {
            let entry = DpbEntry {
                pic: in_flight.fdc.pic.into_shared(),
                poc: in_flight.poc,
                field_poc: in_flight.fdc.cur_field_poc,
                ref_mask: 0,
                frame_num: in_flight.frame_num_h264,
                status: RefStatus::Unused,
                long_term_frame_idx: 0,
                mv_info: data.mv_info,
                ref_info: data.ref_info,
                mv_info_l1: data.mv_info_l1,
                ref_info_l1: data.ref_info_l1,
                mb_intra: data.mb_intra,
                mbaff: data.mbaff,
                field_picture: data.field_picture,
                mb_field: data.mb_field,
                mb_kind: data.mb_kind,
                raw_l0: data.raw_l0,
                raw_l1: data.raw_l1,
                ref_enc_l0: data.ref_enc_l0,
                ref_enc_l1: data.ref_enc_l1,
                needs_output: false,
                ref_poc_l0,
                ref_poc_l1,
                ref_poc_field_l0: in_flight.fdc.cur_ref_poc_field_l0.clone(),
                ref_poc_field_l1: in_flight.fdc.cur_ref_poc_field_l1.clone(),
                ref_enc_field_l0: in_flight.fdc.cur_ref_enc_field_l0.clone(),
                ref_enc_field_l1: in_flight.fdc.cur_ref_enc_field_l1.clone(),
            };

            if self.dpb.is_full() {
                self.dpb.remove_oldest_short_term();
                if self.dpb.is_full() {
                    for i in 0..self.dpb.entries.len() {
                        if let Some(e) = &self.dpb.entries[i]
                            && e.status == RefStatus::Unused
                        {
                            self.dpb.entries[i] = None;
                            break;
                        }
                    }
                }
            }
            self.dpb.store(entry)
        };

        let mut mmco_did_reset = false;
        if let Some(dpb_idx) = dpb_idx {
            {
                let e = self.dpb.get(dpb_idx).unwrap();
                // SAFETY: Decode + deblock complete — picture is PROGRESS_COMPLETE.
                let pic = unsafe { e.pic.data() };
                tracing::trace!(
                    dpb_idx,
                    h264_frame_num = e.frame_num,
                    y_ptr = ?pic.y.as_ptr(),
                    pixel_160_32 = pic.y[32 * pic.y_stride + 160],
                    "DPB stored entry"
                );
            }
            let (sps_max_refs, max_frame_num) = self
                .sps_list
                .iter()
                .find_map(|s| {
                    s.as_ref()
                        .map(|sps| (sps.max_num_ref_frames, 1u32 << sps.log2_max_frame_num))
                })
                .unwrap_or((4, 16));
            mmco_did_reset = refs::mark_reference(
                &mut self.dpb,
                &in_flight.last_hdr,
                refs::MarkParams {
                    is_idr: in_flight.is_idr,
                    current_frame_num: in_flight.frame_num_h264,
                    max_frame_num,
                    max_num_ref_frames: sps_max_refs,
                    current_dpb_idx: Some(dpb_idx),
                    second_field: in_flight.second_field,
                },
            );
            // FFmpeg h264_refs.c: `cur_pic_ptr->reference |= picture_structure`
            // at each field's field end. A PAFF picture that completes with its
            // bottom field becomes a full frame reference; the top-field mask
            // was set to 1 when the pair was detected.
            if in_flight.last_hdr.field_pic_flag
                && let Some(entry) = self.dpb.get_mut(dpb_idx)
            {
                entry.ref_mask |= if in_flight.last_hdr.bottom_field_flag {
                    2
                } else {
                    1
                };
            }
        }

        // DPB summary log
        {
            let st_fns: Vec<u32> = self
                .dpb
                .entries
                .iter()
                .filter_map(|e| {
                    e.as_ref()
                        .and_then(|e| (e.status == RefStatus::ShortTerm).then_some(e.frame_num))
                })
                .collect();
            let lt_fns: Vec<u32> = self
                .dpb
                .entries
                .iter()
                .filter_map(|e| {
                    e.as_ref().and_then(|e| {
                        (e.status == RefStatus::LongTerm).then_some(e.long_term_frame_idx)
                    })
                })
                .collect();
            let st_pocs: Vec<i32> = self
                .dpb
                .entries
                .iter()
                .filter_map(|e| {
                    e.as_ref()
                        .and_then(|e| (e.status == RefStatus::ShortTerm).then_some(e.poc))
                })
                .collect();
            debug!(
                frame_num = in_flight.frame_num_h264,
                poc = in_flight.poc,
                short_term_count = st_fns.len(),
                short_term_pocs = ?st_pocs,
                short_term_fns = ?st_fns,
                long_term_count = lt_fns.len(),
                long_term_indices = ?lt_fns,
                "DPB"
            );
        }

        // MMCO-5 (Reset) overrides the pre-dispatch state updates.
        // Safe because ref frames (which have MMCO) are joined immediately.
        if mmco_did_reset {
            debug!(
                h264_fn = in_flight.frame_num_h264,
                "MMCO-5 reset: prev_frame_num/poc/offset → 0"
            );
            self.prev_frame_num_h264 = 0;
            self.prev_poc_msb = 0;
            self.prev_poc_lsb = 0;
            self.prev_frame_num_offset = 0;
        }
    }

    /// Decode a slice into a FrameDecodeContext.
    ///
    /// Dispatches to CAVLC or CABAC slice decode based on PPS entropy_coding_mode_flag.
    /// Returns the number of MBs decoded in this slice.
    #[allow(clippy::too_many_arguments)] // H.264 slice decode needs all parameters
    #[tracing::instrument(skip_all, fields(first_mb = hdr.first_mb_in_slice, slice_type = ?hdr.slice_type))]
    pub(crate) fn decode_slice_into(
        rbsp: &[u8],
        hdr: &SliceHeader,
        sps: &Sps,
        pps: &Pps,
        fdc: &mut FrameDecodeContext,
        ref_pics: &[RefPic],
        ref_pics_l1: &[RefPic],
    ) -> Result<u32> {
        fdc.qp = hdr.slice_qp as u8;
        fdc.last_qscale_diff = 0; // H.264 spec: prevMbQpDelta = 0 at slice start
        // Neighbour caches persist across MBs like FFmpeg's per-picture
        // motion_val/ref_index arrays; availability checks guard stale entries.

        if pps.entropy_coding_mode_flag {
            Self::decode_slice_cabac(rbsp, hdr, sps, pps, fdc, ref_pics, ref_pics_l1)
        } else {
            Self::decode_slice_cavlc(rbsp, hdr, sps, pps, fdc, ref_pics, ref_pics_l1)
        }
    }

    /// Decode a CAVLC-coded slice.
    #[allow(clippy::too_many_arguments)]
    fn decode_slice_cavlc(
        rbsp: &[u8],
        hdr: &SliceHeader,
        sps: &Sps,
        pps: &Pps,
        fdc: &mut FrameDecodeContext,
        ref_pics: &[RefPic],
        ref_pics_l1: &[RefPic],
    ) -> Result<u32> {
        let mb_width = sps.mb_width;
        let mb_height = sps.mb_height;
        let total_mbs = mb_width * mb_height;
        let rbsp_bits = rbsp.len() * 8;

        // Create a bitstream reader starting at the macroblock data.
        let mut padded = Vec::with_capacity(rbsp.len() + 8);
        padded.extend_from_slice(rbsp);
        padded.resize(rbsp.len() + 8, 0);
        let mut br = BitReadBE::new(&padded);
        tracing::debug!(header_bits = hdr.header_bits, "slice header size");
        br.skip_bits(hdr.header_bits);

        // Decode macroblocks for this slice. PAFF field slices address MBs in
        // field rows; the decode context stores pixels in frame rows.
        let first_mb = paff_frame_mb_addr(hdr, hdr.first_mb_in_slice, mb_width);
        let mut mbs_decoded = 0u32;
        let is_inter_slice = hdr.slice_type.is_p() || hdr.slice_type.is_b();
        let is_mbaff = !sps.frame_mbs_only_flag && sps.mb_aff && !hdr.field_pic_flag;

        if is_mbaff {
            return Self::decode_slice_cavlc_mbaff(
                &mut br,
                rbsp_bits,
                hdr,
                sps,
                pps,
                fdc,
                ref_pics,
                ref_pics_l1,
                is_inter_slice,
            );
        }

        let deblock_enabled = std::env::var("OXMPEG_NO_DEBLOCK").is_err();
        let is_paff = hdr.field_pic_flag;
        let is_paff_bottom = is_paff && hdr.bottom_field_flag;
        let top_stride = if is_paff { 2 * mb_width } else { mb_width };
        if is_paff {
            // FFmpeg h264_slice.c: every MB in a field picture is field-coded
            // and the picture is never FRAME_MBAFF.
            fdc.is_mbaff = false;
            fdc.mb_field = true;
            fdc.mv_ctx.field_top = true;
            // First slice of the second field: the whole first field has been
            // decoded. Filter its last row and mark that parity complete.
            flush_first_field(fdc, hdr, mb_width, deblock_enabled);
        } else {
            fdc.mv_ctx.field_top = false;
        }
        // FMO: per-picture macroblock-to-slice-group map. MBs are visited in
        // raster order within their slice group (H.264 8.2.2 NextMbAddress).
        let fmo_map = if pps.num_slice_groups > 1 {
            crate::fmo::mb_slice_group_map(
                pps,
                sps,
                hdr.field_pic_flag,
                hdr.slice_group_change_cycle,
            )
        } else {
            None
        };
        if fmo_map.is_some() {
            fdc.fmo_active = true;
        }
        let fmo = fmo_map.as_deref();
        let advance = |addr: u32| match fmo {
            Some(map) => crate::fmo::next_mb_in_slice_group(map, addr),
            None => addr + 1,
        };
        let mut mb_addr = first_mb;

        while mb_addr < total_mbs {
            let mb_x = mb_addr % mb_width;

            // Update neighbor context at the start of each row
            if mb_x == 0 {
                fdc.neighbor_ctx.new_row();
                // Top is available only if it exists AND is in the same slice.
                let top_mb = mb_addr.checked_sub(top_stride);
                fdc.neighbor_ctx.top_available =
                    top_mb.is_some_and(|a| fdc.slice_table[a as usize] == fdc.current_slice);
            } else if mb_addr == first_mb {
                // First MB of a continuation slice that doesn't start at
                // column 0: the left neighbor is from the previous slice.
                fdc.neighbor_ctx.left_available = false;
                let top_mb = mb_addr.checked_sub(top_stride);
                fdc.neighbor_ctx.top_available =
                    top_mb.is_some_and(|a| fdc.slice_table[a as usize] == fdc.current_slice);
            }

            if is_inter_slice {
                // For inter slices, mb_skip_run MUST be parsed before any
                // early-exit check.  The skip run can signal that the very last
                // MB in the frame is a P_SKIP; if we broke out before parsing
                // it (because only the run + RBSP trailing bits remain), that
                // MB would stay at the zero-initialised value.
                //
                // However, if parsing fails because we've consumed almost all
                // RBSP data (only trailing bits remain), that's a normal end
                // of slice, not an error.
                let mb_skip_run = match get_ue_golomb(&mut br) {
                    Ok(v) => v,
                    Err(_) if br.consumed() + 8 >= rbsp_bits => break,
                    Err(e) => return Err(e),
                };
                trace!(mb_addr, mb_skip_run, bits = br.consumed(), "mb_skip_run");

                // Process skipped MBs
                for _ in 0..mb_skip_run {
                    if mb_addr >= total_mbs {
                        break;
                    }
                    let skip_x = mb_addr % mb_width;
                    let skip_y = mb_addr / mb_width;
                    if skip_x == 0 && mb_addr != first_mb {
                        fdc.neighbor_ctx.new_row();
                    }
                    if fmo.is_some() {
                        fdc.neighbor_ctx.left_available = skip_x > 0
                            && fdc.slice_table[(mb_addr - 1) as usize] == fdc.current_slice;
                    }
                    // Per-MB top availability (slice-boundary aware)
                    let skip_top_mb = mb_addr.checked_sub(top_stride);
                    fdc.neighbor_ctx.top_available = skip_top_mb
                        .is_some_and(|a| fdc.slice_table[a as usize] == fdc.current_slice);
                    if hdr.slice_type.is_b() {
                        mb::decode_b_skip_mb(fdc, hdr, skip_x, skip_y, ref_pics, ref_pics_l1);
                    } else {
                        mb::decode_skip_mb(fdc, hdr, skip_x, skip_y, ref_pics, ref_pics_l1);
                    }
                    post_decode_mb_hires(fdc, hdr, skip_x, skip_y, ref_pics, ref_pics_l1, None);
                    mb_addr = advance(mb_addr);
                    mbs_decoded += 1;
                    // Inline deblock + publish with 1-row delay
                    if mb_addr.is_multiple_of(mb_width) {
                        mb_addr = finish_row(
                            fdc,
                            mb_addr,
                            mb_width,
                            deblock_enabled,
                            is_paff,
                            is_paff_bottom,
                        );
                    }
                }

                if mb_addr >= total_mbs {
                    break; // Skip run consumed remaining MBs
                }

                // Check if we've consumed all RBSP data after skip run.
                // Use a tight margin: the stop bit is 1 bit + ≤7 alignment
                // zeros, but after a skip run we may still have a coded MB.
                // A coded MB needs at least a mb_type UE code (1 bit min).
                if br.consumed() + 1 >= rbsp_bits {
                    break;
                }

                // Re-check row boundary after skips
                let mb_x = mb_addr % mb_width;
                if mb_x == 0 && mb_addr != first_mb {
                    fdc.neighbor_ctx.new_row();
                    let top_mb = mb_addr.checked_sub(top_stride);
                    fdc.neighbor_ctx.top_available =
                        top_mb.is_some_and(|a| fdc.slice_table[a as usize] == fdc.current_slice);
                }
            } else {
                // Intra slice: no skip run. A coded MB needs at least a 1-bit
                // mb_type UE code, so only break when no bits remain. An 8-bit
                // margin skipped the final MB of I-slices whose last MB plus
                // RBSP trailing bits occupied fewer than 8 bits.
                if br.consumed() + 1 >= rbsp_bits {
                    break;
                }
            }

            // Update per-MB neighbor availability (slice-boundary aware).
            // top_available must be per-MB because the top row may span
            // multiple slices (when first_mb is mid-row).
            let mb_x = mb_addr % mb_width;
            let mb_y = mb_addr / mb_width;
            let top_mb = mb_addr.checked_sub(top_stride);
            fdc.neighbor_ctx.top_available =
                top_mb.is_some_and(|a| fdc.slice_table[a as usize] == fdc.current_slice);
            if fmo.is_some() {
                fdc.neighbor_ctx.left_available =
                    mb_x > 0 && fdc.slice_table[(mb_addr - 1) as usize] == fdc.current_slice;
            }

            // Decode coded MB
            let mut mb = mb::decode_macroblock(
                fdc,
                &mut br,
                hdr,
                sps,
                pps,
                mb_x,
                mb_y,
                ref_pics,
                ref_pics_l1,
            )?;
            post_decode_mb_hires(fdc, hdr, mb_x, mb_y, ref_pics, ref_pics_l1, Some(&mut mb));
            mb_addr = advance(mb_addr);
            mbs_decoded += 1;
            // Inline deblock + publish with 1-row delay
            if mb_addr.is_multiple_of(mb_width) {
                mb_addr = finish_row(
                    fdc,
                    mb_addr,
                    mb_width,
                    deblock_enabled,
                    is_paff,
                    is_paff_bottom,
                );
            }
        }

        // Validate bitstream position: after decoding all MBs in this slice,
        // the reader should be near the end of the RBSP (within ~16 bits for
        // the trailing RBSP stop bit and alignment padding). Large discrepancies
        // indicate a CAVLC desync.
        let bits_remaining = rbsp_bits.saturating_sub(br.consumed());
        if bits_remaining > 16 {
            warn!(
                first_mb,
                bits_remaining,
                consumed = br.consumed(),
                rbsp_bits,
                mbs_decoded,
                "CAVLC desync: slice ended with excess bits remaining"
            );
        }

        Ok(mbs_decoded)
    }

    /// Decode a CAVLC-coded slice in MBAFF mode (MB pairs).
    ///
    /// Processes MBs in pairs: top (even mb_y) then bottom (odd mb_y).
    /// Reads mb_field_decoding_flag from bitstream at the top MB of each pair.
    /// Skip run persists across pair members.
    ///
    /// Reference: FFmpeg h264_slice.c:2681-2755 (CAVLC MBAFF pair loop),
    ///            h264_cavlc.c:689-701 (MBAFF skip/field flag logic).
    #[allow(clippy::too_many_arguments)]
    fn decode_slice_cavlc_mbaff(
        br: &mut BitReadBE<'_>,
        rbsp_bits: usize,
        hdr: &SliceHeader,
        sps: &Sps,
        pps: &Pps,
        fdc: &mut FrameDecodeContext,
        ref_pics: &[RefPic],
        ref_pics_l1: &[RefPic],
        is_inter_slice: bool,
    ) -> Result<u32> {
        let mb_width = sps.mb_width;
        let mb_height = sps.mb_height;
        let total_mbs = mb_width * mb_height;
        let first_mb = hdr.first_mb_in_slice;
        let deblock_enabled = std::env::var("OXMPEG_NO_DEBLOCK").is_err();

        // For MBAFF, first_mb_in_slice is in pair units.
        let mut mb_x = first_mb % mb_width;
        let mut mb_y = (first_mb / mb_width) * 2;
        let first_mb_flat = mb_x + mb_y * mb_width;

        let mut mbs_decoded = 0u32;
        // mb_skip_run persists across both MBs of a pair and across pairs.
        // -1 means "not yet read for this coded region".
        let mut mb_skip_run: i32 = -1;
        // MBAFF field decoding flag: true when the current pair is field-coded.
        let mut mb_field_decoding_flag = false;

        // Two separate left-side contexts for top and bottom MB rows.
        let mut top_left_nz = [0u8; 16];
        let mut top_left_modes = [-1i8; 4];
        let mut top_left_avail = false;
        let mut bot_left_nz = [0u8; 16];
        let mut bot_left_modes = [-1i8; 4];
        let mut bot_left_avail = false;
        // Previous pair's top-MB right edge. FFmpeg's fill_decode_neighbors
        // uses that MB as LTOP when a bottom MB is field-coded and its left
        // neighbor is frame-coded (left_block_options[3]), and as both
        // LTOP/LBOT for the reverse mismatch (option 1). top_left_* is
        // overwritten with the current pair's top MB right edge before the
        // bottom MB is parsed, so keep a separate copy.
        let mut prev_top_left_nz = [0u8; 16];
        let mut prev_top_left_modes = [-1i8; 4];
        let mut prev_top_left_avail = false;
        // MBAFF: save top-row context for the bottom MB (same as CABAC path).
        // This holds the bottom MB of the previous pair, which is the spatial
        // top neighbor of a field-mode bottom MB (FFmpeg: top_xy = mb_xy -
        // (mb_stride << MB_FIELD)).
        let mut saved_top_modes_cavlc = [-1i8; 4];
        let mut saved_top_nz_luma_cavlc = [0u8; 4];
        let mut saved_top_nz_cb_cavlc = [0u8; 2];
        let mut saved_top_nz_cr_cavlc = [0u8; 2];
        // Snapshot taken right after the top MB of a pair is decoded. A
        // field-mode top MB in the next pair row uses the same-column top MB
        // two rows up (FFmpeg: top_xy = mb_xy - 2*mb_stride). Keep one
        // snapshot per MB column: a single shared snapshot gets overwritten
        // by every pair in a row and then feeds the wrong column next row.
        let mut pair_top_modes = vec![[-1i8; 4]; mb_width as usize];
        let mut pair_top_nz_luma = vec![[0u8; 4]; mb_width as usize];
        let mut pair_top_nz_cb = vec![[0u8; 2]; mb_width as usize];
        let mut pair_top_nz_cr = vec![[0u8; 2]; mb_width as usize];
        let mut pair_top_field = vec![false; mb_width as usize];
        let mut prev_pair_top_modes = [-1i8; 4];
        let mut prev_pair_top_nz_luma = [0u8; 4];
        let mut prev_pair_top_nz_cb = [0u8; 2];
        let mut prev_pair_top_nz_cr = [0u8; 2];
        let mut prev_pair_top_field = false;

        'pair_loop: loop {
            if mb_y >= mb_height {
                break;
            }

            for pair_pos in 0..2u32 {
                let cur_y = mb_y + pair_pos;
                let mb_addr = mb_x + cur_y * mb_width;

                if mb_addr >= total_mbs {
                    break 'pair_loop;
                }

                // MBAFF left-side neighbor: load the correct row's context.
                if pair_pos == 0 {
                    // Keep the top-MB snapshot from the previous pair: a
                    // field-mode top MB in this pair may need it as its top
                    // neighbor (FFmpeg h264_mvpred.h:527-530).
                    prev_pair_top_modes = pair_top_modes[mb_x as usize];
                    prev_pair_top_nz_luma = pair_top_nz_luma[mb_x as usize];
                    prev_pair_top_nz_cb = pair_top_nz_cb[mb_x as usize];
                    prev_pair_top_nz_cr = pair_top_nz_cr[mb_x as usize];
                    prev_pair_top_field = pair_top_field[mb_x as usize];
                    fdc.neighbor_ctx.left_nz = top_left_nz;
                    fdc.neighbor_ctx.left_intra4x4_mode = top_left_modes;
                    fdc.neighbor_ctx.left_available = top_left_avail;
                    if mb_x == 0 {
                        fdc.neighbor_ctx.new_row();
                    }
                    // MBAFF: save top-row context before top MB overwrites it.
                    let base = mb_x as usize * 4;
                    let base_chroma = mb_x as usize * 2;
                    saved_top_modes_cavlc
                        .copy_from_slice(&fdc.neighbor_ctx.top_intra4x4_mode[base..base + 4]);
                    saved_top_nz_luma_cavlc
                        .copy_from_slice(&fdc.neighbor_ctx.top_nz_luma[base..base + 4]);
                    saved_top_nz_cb_cavlc
                        .copy_from_slice(&fdc.neighbor_ctx.top_nz_cb[base_chroma..base_chroma + 2]);
                    saved_top_nz_cr_cavlc
                        .copy_from_slice(&fdc.neighbor_ctx.top_nz_cr[base_chroma..base_chroma + 2]);
                } else {
                    // Snapshot the top MB of this pair right after it was
                    // decoded (skip or coded); the next pair's field-mode
                    // top MB may use it as the top neighbor.
                    let base = mb_x as usize * 4;
                    let base_chroma = mb_x as usize * 2;
                    pair_top_modes[mb_x as usize]
                        .copy_from_slice(&fdc.neighbor_ctx.top_intra4x4_mode[base..base + 4]);
                    pair_top_nz_luma[mb_x as usize]
                        .copy_from_slice(&fdc.neighbor_ctx.top_nz_luma[base..base + 4]);
                    pair_top_nz_cb[mb_x as usize]
                        .copy_from_slice(&fdc.neighbor_ctx.top_nz_cb[base_chroma..base_chroma + 2]);
                    pair_top_nz_cr[mb_x as usize]
                        .copy_from_slice(&fdc.neighbor_ctx.top_nz_cr[base_chroma..base_chroma + 2]);
                    pair_top_field[mb_x as usize] = mb_field_decoding_flag;
                    // Save top's right edge, load bottom's left. Keep the
                    // previous pair's top right edge for LTOP remapping of
                    // the bottom MB (FFmpeg h264_mvpred.h:512-517).
                    prev_top_left_nz = top_left_nz;
                    prev_top_left_modes = top_left_modes;
                    prev_top_left_avail = top_left_avail;
                    top_left_nz = fdc.neighbor_ctx.left_nz;
                    top_left_modes = fdc.neighbor_ctx.left_intra4x4_mode;
                    top_left_avail = fdc.neighbor_ctx.left_available;
                    fdc.neighbor_ctx.left_nz = bot_left_nz;
                    fdc.neighbor_ctx.left_intra4x4_mode = bot_left_modes;
                    fdc.neighbor_ctx.left_available = bot_left_avail;
                    if mb_x == 0 {
                        fdc.neighbor_ctx.new_row();
                    }
                    // MBAFF field-mode: restore pre-top-MB top context (the
                    // bottom MB of the previous pair) for luma, chroma and
                    // intra4x4 modes.
                    if mb_field_decoding_flag {
                        let base = mb_x as usize * 4;
                        let base_chroma = mb_x as usize * 2;
                        fdc.neighbor_ctx.top_intra4x4_mode[base..base + 4]
                            .copy_from_slice(&saved_top_modes_cavlc);
                        fdc.neighbor_ctx.top_nz_luma[base..base + 4]
                            .copy_from_slice(&saved_top_nz_luma_cavlc);
                        fdc.neighbor_ctx.top_nz_cb[base_chroma..base_chroma + 2]
                            .copy_from_slice(&saved_top_nz_cb_cavlc);
                        fdc.neighbor_ctx.top_nz_cr[base_chroma..base_chroma + 2]
                            .copy_from_slice(&saved_top_nz_cr_cavlc);
                    }
                }
                fdc.neighbor_ctx.top_available = cur_y > 0
                    && fdc.slice_table[(mb_addr - mb_width) as usize] == fdc.current_slice;
                // A field-mode MB two rows down addresses its top neighbor
                // with a doubled stride (top_xy = mb_xy - 2*mb_stride). For
                // the bottom MB of the first pair that neighbor is off-picture.
                if mb_field_decoding_flag && cur_y & 1 != 0 {
                    fdc.neighbor_ctx.top_available = cur_y >= 2
                        && fdc.slice_table[(mb_addr - 2 * mb_width) as usize] == fdc.current_slice;
                }
                if mb_addr == first_mb_flat && mb_x == 0 {
                    fdc.neighbor_ctx.left_available = false;
                }

                if is_inter_slice {
                    // Read skip run if we haven't yet
                    if mb_skip_run < 0 {
                        mb_skip_run = match get_ue_golomb(br) {
                            Ok(v) => v as i32,
                            Err(_) if br.consumed() + 8 >= rbsp_bits => break 'pair_loop,
                            Err(e) => return Err(e),
                        };
                        trace!(mb_x, cur_y, mb_skip_run, "MBAFF mb_skip_run");
                    }

                    if mb_skip_run > 0 {
                        mb_skip_run -= 1;

                        // MBAFF: read mb_field_decoding_flag at top MB when this
                        // is the last skip of the run.
                        // Reference: FFmpeg h264_cavlc.c:690-692.
                        if pair_pos == 0 && mb_skip_run == 0 {
                            mb_field_decoding_flag = br.get_bit();
                        }

                        // Set field mode for pixel reconstruction
                        fdc.mb_field = mb_field_decoding_flag;

                        // Decode skip MB
                        if hdr.slice_type.is_b() {
                            mb::decode_b_skip_mb(fdc, hdr, mb_x, cur_y, ref_pics, ref_pics_l1);
                        } else {
                            mb::decode_skip_mb(fdc, hdr, mb_x, cur_y, ref_pics, ref_pics_l1);
                        }
                        post_decode_mb_hires(fdc, hdr, mb_x, cur_y, ref_pics, ref_pics_l1, None);
                        mbs_decoded += 1;
                        continue; // next pair_pos
                    }

                    // mb_skip_run == 0: this MB is coded. Reset for next read.
                    mb_skip_run = -1;

                    if br.consumed() + 1 >= rbsp_bits {
                        break 'pair_loop;
                    }
                } else if br.consumed() + 8 >= rbsp_bits {
                    break 'pair_loop;
                }

                // Coded MB: read mb_field_decoding_flag on top MB
                // Reference: FFmpeg h264_cavlc.c:698-701.
                if pair_pos == 0 {
                    mb_field_decoding_flag = br.get_bit();
                }

                // Set field mode for pixel reconstruction
                fdc.mb_field = mb_field_decoding_flag;

                // FFmpeg's fill_decode_neighbors (h264_mvpred.h:487) picks one
                // of four left_block_options remaps when the current MB and
                // its left neighbor disagree on field/frame mode, and shifts
                // top_xy for field-mode MBs. Oxmpeg's caches store frame-order
                // rows, so parse with a field-view copy and copy only the
                // current MB's frame-order update back afterwards.
                let original_ctx = fdc.neighbor_ctx.clone();
                let mut view = original_ctx.clone();
                let mb_idx = mb_addr as usize;
                let left_is_field = mb_x > 0 && fdc.mb_field_flag[mb_idx - 1];
                let mismatch = mb_x > 0 && left_is_field != mb_field_decoding_flag;
                let option = if !mismatch {
                    0u8
                } else if mb_field_decoding_flag {
                    3u8 // current field, left frame: rows 0,2 / 0,2
                } else if cur_y & 1 != 0 {
                    1u8 // bottom pair, current frame, left field: rows 2,3
                } else {
                    2u8 // top pair, current frame, left field: rows 0,1
                };
                if option != 0 {
                    // FFmpeg h264_mvpred.h:491-496, left_block_options[8..12]
                    // selects the left neighbor's right-column rows. Option 1
                    // uses rows 2,2,3,3; option 2 uses 0,0,1,1; option 3 uses
                    // rows 0,2 from each field parent. The old [2,3,2,3] /
                    // [0,1,0,1] mappings were transposed.
                    let rows: [usize; 4] = match option {
                        1 => [2, 2, 3, 3],
                        2 => [0, 0, 1, 1],
                        _ => [0, 2, 0, 2],
                    };
                    // Which neighbor MB supplies LTOP (and, for options 1/2,
                    // also LBOT) per FFmpeg's left_xy selection at 509-540.
                    let (ltop_nz, ltop_modes, ltop_avail) =
                        if option == 1 || (option == 3 && pair_pos == 1) {
                            // Odd MB row: FFmpeg sets left_xy[LTOP] =
                            // left_xy[LBOT] = mb_xy - mb_stride - 1, the top MB
                            // of the left pair (h264_mvpred.h:514-517).
                            (&prev_top_left_nz, &prev_top_left_modes, prev_top_left_avail)
                        } else {
                            (&top_left_nz, &top_left_modes, top_left_avail)
                        };
                    for (dst, &src) in rows.iter().enumerate() {
                        let (src_nz, src_mode, src_avail) = if option == 3 && dst >= 2 {
                            (&bot_left_nz, &bot_left_modes, bot_left_avail)
                        } else {
                            (ltop_nz, ltop_modes, ltop_avail)
                        };
                        view.left_nz[dst] = if src_avail { src_nz[src] } else { 0 };
                        view.left_intra4x4_mode[dst] = if src_avail { src_mode[src] } else { -1 };
                    }
                    // 4:2:0 chroma: options 1/2 reuse one row of the left MB;
                    // option 3 reads row 0 from each field parent. 4:2:2 is
                    // intentionally left untouched (separate work unit).
                    if sps.chroma_format_idc == 1 {
                        let cb = if option == 1 { ltop_nz[5] } else { ltop_nz[4] };
                        let cr = if option == 1 { ltop_nz[7] } else { ltop_nz[6] };
                        if option == 3 {
                            view.left_nz[4] = if ltop_avail { cb } else { 0 };
                            view.left_nz[5] = if bot_left_avail { bot_left_nz[4] } else { 0 };
                            view.left_nz[6] = if ltop_avail { cr } else { 0 };
                            view.left_nz[7] = if bot_left_avail { bot_left_nz[6] } else { 0 };
                        } else {
                            view.left_nz[4] = if ltop_avail { cb } else { 0 };
                            view.left_nz[5] = view.left_nz[4];
                            view.left_nz[6] = if ltop_avail { cr } else { 0 };
                            view.left_nz[7] = view.left_nz[6];
                        }
                    }
                    view.left_available = if option == 3 {
                        ltop_avail && bot_left_avail
                    } else {
                        ltop_avail
                    };
                }

                // A field-mode top MB whose predecessor pair is field-coded
                // takes its top neighbor from that pair's top MB, not from the
                // bottom MB kept in the persistent cache.
                if mb_field_decoding_flag && cur_y & 1 == 0 && prev_pair_top_field {
                    let base = mb_x as usize * 4;
                    let base_chroma = mb_x as usize * 2;
                    view.top_intra4x4_mode[base..base + 4].copy_from_slice(&prev_pair_top_modes);
                    view.top_nz_luma[base..base + 4].copy_from_slice(&prev_pair_top_nz_luma);
                    view.top_nz_cb[base_chroma..base_chroma + 2]
                        .copy_from_slice(&prev_pair_top_nz_cb);
                    view.top_nz_cr[base_chroma..base_chroma + 2]
                        .copy_from_slice(&prev_pair_top_nz_cr);
                    view.top_available = cur_y >= 2
                        && fdc.slice_table[(mb_addr - 2 * mb_width) as usize] == fdc.current_slice;
                }

                fdc.neighbor_ctx = view;
                let decode_result = mb::decode_macroblock(
                    fdc,
                    br,
                    hdr,
                    sps,
                    pps,
                    mb_x,
                    cur_y,
                    ref_pics,
                    ref_pics_l1,
                );
                let updated = std::mem::replace(&mut fdc.neighbor_ctx, original_ctx);
                // write_back_non_zero_count/write_back_intra_pred_mode store
                // the current MB in frame order regardless of field mode.
                let base = mb_x as usize * 4;
                let base_chroma = mb_x as usize * 2;
                fdc.neighbor_ctx.left_nz = updated.left_nz;
                fdc.neighbor_ctx.left_intra4x4_mode = updated.left_intra4x4_mode;
                fdc.neighbor_ctx.left_available = updated.left_available;
                fdc.neighbor_ctx.top_intra4x4_mode[base..base + 4]
                    .copy_from_slice(&updated.top_intra4x4_mode[base..base + 4]);
                fdc.neighbor_ctx.top_nz_luma[base..base + 4]
                    .copy_from_slice(&updated.top_nz_luma[base..base + 4]);
                fdc.neighbor_ctx.top_nz_cb[base_chroma..base_chroma + 2]
                    .copy_from_slice(&updated.top_nz_cb[base_chroma..base_chroma + 2]);
                fdc.neighbor_ctx.top_nz_cr[base_chroma..base_chroma + 2]
                    .copy_from_slice(&updated.top_nz_cr[base_chroma..base_chroma + 2]);
                decode_result?;
                post_decode_mb_hires(fdc, hdr, mb_x, cur_y, ref_pics, ref_pics_l1, None);
                mbs_decoded += 1;
            }

            // After the pair, save bottom MB's right edge as next pair's bottom-row left.
            bot_left_nz = fdc.neighbor_ctx.left_nz;
            bot_left_modes = fdc.neighbor_ctx.left_intra4x4_mode;
            bot_left_avail = fdc.neighbor_ctx.left_available;

            // Advance to next pair
            mb_x += 1;
            if mb_x >= mb_width {
                // Pair row complete — inline deblock + publish with 1-pair-row delay
                inline_deblock_pair_row(fdc, mb_y / 2, mb_width, deblock_enabled);
                mb_x = 0;
                mb_y += 2;
                // FFmpeg predict_field_decoding_flag (h264_slice.c:2630): the
                // first pair of the next row inherits the field flag from its
                // above MB when that one is in the same slice (the left MB check
                // is the padding column at x=0 and never matches). The flag is
                // only a prediction: a coded pair overwrites it from the stream.
                if mb_y < mb_height {
                    let above_idx = ((mb_y - 1) * mb_width) as usize;
                    mb_field_decoding_flag = fdc.slice_table[above_idx] == fdc.current_slice
                        && fdc.mb_field_flag[above_idx];
                }
            }
        }

        // Validate bitstream position
        let bits_remaining = rbsp_bits.saturating_sub(br.consumed());
        if bits_remaining > 16 {
            warn!(
                first_mb,
                bits_remaining,
                consumed = br.consumed(),
                rbsp_bits,
                mbs_decoded,
                "CAVLC MBAFF desync: slice ended with excess bits remaining"
            );
        }

        Ok(mbs_decoded)
    }

    /// Decode a CABAC-coded slice.
    ///
    /// The CABAC slice loop differs from CAVLC:
    /// - Skip is per-MB (not skip_run)
    /// - Arithmetic coding engine replaces exp-golomb/VLC bitreading
    /// - Terminate symbol signals end of slice
    ///
    /// Reference: FFmpeg h264_cabac.c:1920-2499 (ff_h264_decode_mb_cabac).
    #[allow(clippy::too_many_arguments)]
    fn decode_slice_cabac(
        rbsp: &[u8],
        hdr: &SliceHeader,
        sps: &Sps,
        pps: &Pps,
        fdc: &mut FrameDecodeContext,
        ref_pics: &[RefPic],
        ref_pics_l1: &[RefPic],
    ) -> Result<u32> {
        use crate::cabac::{
            CabacDecodeCache, CabacNeighborCtx, CabacReader, decode_cabac_mb_skip, decode_mb_cabac,
        };
        use crate::cabac_tables::init_cabac_states;

        let mb_width = sps.mb_width;
        let mb_height = sps.mb_height;
        let total_mbs = mb_width * mb_height;

        // Byte-align: CABAC data starts at byte boundary after slice header
        let data_start = hdr.header_bits.div_ceil(8);
        if data_start >= rbsp.len() {
            return Err(Error::InvalidData);
        }

        // Add padding for safe CABAC reads
        let mut padded = Vec::with_capacity(rbsp.len() - data_start + 64);
        padded.extend_from_slice(&rbsp[data_start..]);
        padded.resize(padded.len() + 64, 0);

        let mut reader = CabacReader::new(&padded)?;

        // Initialize context states
        let is_intra = hdr.slice_type.is_intra();
        let mut cabac_state = init_cabac_states(
            hdr.slice_qp,
            sps.bit_depth_luma,
            is_intra,
            hdr.cabac_init_idc,
        );

        // Initialize CABAC neighbor context
        let mut cabac_nb = CabacNeighborCtx::new(mb_width, mb_height);

        // Decode macroblocks. PAFF field MB addresses are in field rows;
        // reconstruction buffers use frame rows with doubled stride.
        let first_mb = paff_frame_mb_addr(hdr, hdr.first_mb_in_slice, mb_width);
        let mut mbs_decoded = 0u32;
        let is_inter_slice = hdr.slice_type.is_p() || hdr.slice_type.is_b();
        let is_mbaff = !sps.frame_mbs_only_flag && sps.mb_aff && !hdr.field_pic_flag;
        let is_paff = hdr.field_pic_flag;
        let is_paff_bottom = is_paff && hdr.bottom_field_flag;
        let deblock_enabled = std::env::var("OXMPEG_NO_DEBLOCK").is_err();
        if is_paff {
            fdc.is_mbaff = false;
            fdc.mb_field = true;
            // PAFF MV prediction addresses the top neighbour two frame MB rows
            // up, in the same field (FFmpeg h264_mvpred.h top_xy =
            // mb_xy - (mb_stride << MB_FIELD)).
            fdc.mv_ctx.field_top = true;
            // First slice of the second field: the whole first field has been
            // decoded. Filter its last row (deferred because no same-field row
            // follows it) and mark that parity complete; the second field
            // publishes its own rows from here on.
            flush_first_field(fdc, hdr, mb_width, deblock_enabled);
        } else {
            fdc.mv_ctx.field_top = false;
        }

        if is_mbaff {
            mbs_decoded = Self::decode_slice_cabac_mbaff(
                &mut reader,
                &mut cabac_state,
                &mut cabac_nb,
                hdr,
                sps,
                pps,
                fdc,
                ref_pics,
                ref_pics_l1,
                is_inter_slice,
            )?;
        } else {
            let mut mb_addr = first_mb;

            while mb_addr < total_mbs {
                let mb_x = mb_addr % mb_width;
                let mb_y = mb_addr / mb_width;
                let mb_idx = mb_addr as usize;

                // Update neighbor context at the start of each row.
                // PAFF fields use a doubled top stride: the neighbor above
                // belongs to the same field two frame rows up.
                let top_stride = if is_paff { 2 * mb_width } else { mb_width };
                let top_mb = mb_addr.checked_sub(top_stride);
                let top_available =
                    top_mb.is_some_and(|a| fdc.slice_table[a as usize] == fdc.current_slice);
                if mb_x == 0 {
                    fdc.neighbor_ctx.new_row();
                    fdc.neighbor_ctx.top_available = top_available;
                } else if mb_addr == first_mb {
                    fdc.neighbor_ctx.left_available = false;
                    fdc.neighbor_ctx.top_available = top_available;
                }

                // For inter slices: decode skip flag
                if is_inter_slice {
                    trace!(
                        "CABAC_SKIP_DECODE mb_x={} mb_y={} is_b={}",
                        mb_x,
                        mb_y,
                        hdr.slice_type.is_b()
                    );
                    // FRAME_MBAFF is 0 for pure PAFF: only the field top
                    // stride applies, not the MBAFF pair logic.
                    let nb = crate::mb::compute_mbaff_neighbors(
                        mb_x,
                        mb_y,
                        mb_width,
                        false,
                        is_paff,
                        &fdc.mb_field_flag,
                        &fdc.slice_table,
                        fdc.current_slice,
                    );
                    let skip = decode_cabac_mb_skip(
                        &mut reader,
                        &mut cabac_state,
                        &cabac_nb,
                        nb.left_idx,
                        nb.top_idx,
                        hdr.slice_type.is_b(),
                    );

                    if skip != 0 {
                        // Handle skip MB
                        if hdr.slice_type.is_b() {
                            mb::decode_b_skip_mb(fdc, hdr, mb_x, mb_y, ref_pics, ref_pics_l1);
                        } else {
                            mb::decode_skip_mb(fdc, hdr, mb_x, mb_y, ref_pics, ref_pics_l1);
                        }
                        post_decode_mb_hires(fdc, hdr, mb_x, mb_y, ref_pics, ref_pics_l1, None);
                        fdc.last_qscale_diff = 0;

                        // Update CABAC neighbor context for skip MB
                        cabac_nb.update_after_mb(
                            mb_idx,
                            true,
                            false,
                            false,
                            // B-slice skipped MBs carry MB_TYPE_DIRECT2 (FFmpeg
                            // decode_mb_skip), so they count as direct neighbors.
                            hdr.slice_type.is_b(),
                            0,
                            0,
                            &[0; 48],
                            false,
                        );
                        let skip_modes = if pps.constrained_intra_pred {
                            [-1i8; 16]
                        } else {
                            [2i8; 16]
                        };
                        cabac_nb.store_intra4x4_modes(mb_idx, &skip_modes);
                        cabac_nb.update_mvd_ref_skip(mb_idx);
                        cabac_nb.store_direct_info(mb_idx, false, [false; 4]);

                        mb_addr += 1;
                        mbs_decoded += 1;
                        // Inline deblock + publish with 1-row delay
                        if mb_addr.is_multiple_of(mb_width) {
                            mb_addr = finish_row(
                                fdc,
                                mb_addr,
                                mb_width,
                                deblock_enabled,
                                is_paff,
                                is_paff_bottom,
                            );
                        }

                        // Check terminate after skip
                        if reader.get_cabac_terminate() {
                            break;
                        }
                        continue;
                    }
                }

                // Update per-MB neighbor availability (slice-boundary aware)
                fdc.neighbor_ctx.top_available = top_available;

                // Decode coded MB via CABAC
                let mut cache = CabacDecodeCache::new();
                let nb = crate::mb::compute_mbaff_neighbors(
                    mb_x,
                    mb_y,
                    mb_width,
                    false,
                    is_paff,
                    &fdc.mb_field_flag,
                    &fdc.slice_table,
                    fdc.current_slice,
                );
                let mut mb = decode_mb_cabac(
                    &mut reader,
                    &mut cabac_state,
                    hdr.slice_type,
                    pps,
                    &cabac_nb,
                    &fdc.neighbor_ctx,
                    &fdc.slice_table,
                    fdc.current_slice,
                    mb_x,
                    mb_y,
                    mb_width,
                    hdr.num_ref_idx_l0_active,
                    hdr.num_ref_idx_l1_active,
                    fdc.last_qscale_diff,
                    &mut cache,
                    fdc.direct_8x8_inference_flag,
                    fdc.entropy_chroma,
                    hdr.field_pic_flag, // pure PAFF: every MB is field-coded
                    false,              // pure PAFF: no MBAFF frame pairs
                    false,              // pure PAFF: FRAME_MBAFF = 0
                    sps.chroma_format_idc,
                    &nb,
                )?;

                // Apply entropy-agnostic processing (dequant, IDCT, pred, MC, neighbor update)
                mb::apply_macroblock(fdc, &mut mb, hdr, pps, mb_x, mb_y, ref_pics, ref_pics_l1)?;
                post_decode_mb_hires(fdc, hdr, mb_x, mb_y, ref_pics, ref_pics_l1, Some(&mut mb));

                // Write back MVD/ref from scan8 cache to flat storage, then update scalar fields
                cache.write_back(&mut cabac_nb, mb_idx);
                cabac_nb.update_after_mb(
                    mb_idx,
                    false,
                    mb.is_intra16x16 || mb.is_pcm,
                    mb.is_intra,
                    mb.is_direct,
                    mb.cbp,
                    mb.chroma_pred_mode,
                    &mb.non_zero_count,
                    mb.transform_size_8x8_flag,
                );
                cabac_nb.store_intra4x4_modes(
                    mb_idx,
                    &mb_intra4x4_modes_i8(&mb, pps.constrained_intra_pred),
                );
                {
                    // FFmpeg direct_table: per-8x8 direct flags for B_8x8 MBs,
                    // read by the B-slice ref_idx context in fill().
                    let is_b = hdr.slice_type.is_b();
                    let is8x8 = is_b && mb.mb_type == 22; // B_8x8 raw index
                    let mut part_direct = [false; 4];
                    if mb.is_direct {
                        part_direct = [true; 4];
                    } else if is8x8 {
                        for i in 0..4 {
                            part_direct[i] = mb.sub_mb_type[i] == 0; // B_Direct_8x8
                        }
                    }
                    cabac_nb.store_direct_info(mb_idx, is8x8, part_direct);
                }

                mb_addr += 1;
                mbs_decoded += 1;
                // Inline deblock + publish with 1-row delay
                if mb_addr.is_multiple_of(mb_width) {
                    mb_addr = finish_row(
                        fdc,
                        mb_addr,
                        mb_width,
                        deblock_enabled,
                        is_paff,
                        is_paff_bottom,
                    );
                }

                // Check terminate
                if reader.get_cabac_terminate() {
                    break;
                }
            }
        }

        debug!(first_mb, mbs_decoded, "CABAC slice decoded");

        Ok(mbs_decoded)
    }

    /// Decode a CABAC-coded slice in MBAFF mode (MB pairs).
    ///
    /// Processes MBs in pairs: top (even mb_y) then bottom (odd mb_y).
    /// Reads mb_field_decoding_flag from CABAC at the top MB of each pair.
    ///
    /// Reference: FFmpeg h264_slice.c:2612-2680 (CABAC MBAFF pair loop),
    ///            h264_cabac.c:1935-1962 (MBAFF skip/field flag logic).
    #[allow(clippy::too_many_arguments)]
    fn decode_slice_cabac_mbaff(
        reader: &mut crate::cabac::CabacReader<'_>,
        cabac_state: &mut [u8; 1024],
        cabac_nb: &mut crate::cabac::CabacNeighborCtx,
        hdr: &SliceHeader,
        sps: &Sps,
        pps: &Pps,
        fdc: &mut FrameDecodeContext,
        ref_pics: &[RefPic],
        ref_pics_l1: &[RefPic],
        is_inter_slice: bool,
    ) -> Result<u32> {
        use crate::cabac::{
            CabacDecodeCache, decode_cabac_field_decoding_flag, decode_cabac_mb_skip,
            decode_mb_cabac,
        };

        let mb_width = sps.mb_width;
        let mb_height = sps.mb_height;
        let first_mb = hdr.first_mb_in_slice;

        // For MBAFF, first_mb_in_slice is in pair units.
        // Convert to (mb_x, pair_row_y):
        let mut mb_x = first_mb % mb_width;
        let mut mb_y = (first_mb / mb_width) * 2; // pair row → even mb_y
        let first_mb_flat = mb_x + mb_y * mb_width;

        let mut mbs_decoded = 0u32;
        let mut mb_field_decoding_flag = false;
        let deblock_enabled = std::env::var("OXMPEG_NO_DEBLOCK").is_err();

        // Two separate left-side contexts for MBAFF: one for top MBs, one for bottom MBs.
        // After each pair, the top row's left context holds the top MB's right edge,
        // and the bottom row's holds the bottom MB's right edge.
        let mut top_left_nz = [0u8; 16];
        let mut top_left_modes = [-1i8; 4];
        let mut top_left_avail = false;
        let mut bot_left_nz = [0u8; 16];
        let mut bot_left_modes = [-1i8; 4];
        let mut bot_left_avail = false;
        // MBAFF: save top-row context (intra4x4 modes + NNZ) for the bottom MB.
        // When the top MB of a pair runs update_after_mb, it overwrites
        // top_intra4x4_mode at the current column. For field-mode bottom MBs,
        // the actual top neighbor is from the previous pair row, so we must
        // save the pre-overwrite values.
        let mut saved_top_modes = [-1i8; 4];
        let mut saved_top_nz_luma = [0u8; 4];

        loop {
            if mb_y >= mb_height {
                break;
            }

            // --- Process MB pair: top (mb_y) and bottom (mb_y + 1) ---

            // MBAFF skip state for pair interaction (FFmpeg: prev_mb_skipped, next_mb_skipped)
            let mut top_was_skipped = false;
            let mut bot_skip_preread = false;
            let mut bot_skip_value = false;

            for pair_pos in 0..2u32 {
                let cur_y = mb_y + pair_pos;
                let mb_addr = mb_x + cur_y * mb_width;
                let mb_idx = mb_addr as usize;

                // MBAFF left-side neighbor context:
                // The top MB's left neighbor is the TOP MB of the previous pair.
                // The bottom MB's left neighbor is the BOTTOM MB of the previous pair.
                // We maintain separate left contexts for top and bottom rows.
                if pair_pos == 0 {
                    // Top MB: load top-row left context.
                    fdc.neighbor_ctx.left_nz = top_left_nz;
                    fdc.neighbor_ctx.left_intra4x4_mode = top_left_modes;
                    fdc.neighbor_ctx.left_available = top_left_avail;
                    if mb_x == 0 {
                        fdc.neighbor_ctx.new_row();
                    }
                    // MBAFF: save top-row context BEFORE the top MB overwrites it.
                    // The bottom MB needs these values when it's field-mode
                    // (its spatial top neighbor is from the previous pair row).
                    let base = mb_x as usize * 4;
                    saved_top_modes
                        .copy_from_slice(&fdc.neighbor_ctx.top_intra4x4_mode[base..base + 4]);
                    saved_top_nz_luma
                        .copy_from_slice(&fdc.neighbor_ctx.top_nz_luma[base..base + 4]);
                } else {
                    // Bottom MB: save top MB's right edge as the next pair's top-row left.
                    top_left_nz = fdc.neighbor_ctx.left_nz;
                    top_left_modes = fdc.neighbor_ctx.left_intra4x4_mode;
                    top_left_avail = fdc.neighbor_ctx.left_available;
                    // Load bottom-row left context.
                    fdc.neighbor_ctx.left_nz = bot_left_nz;
                    fdc.neighbor_ctx.left_intra4x4_mode = bot_left_modes;
                    fdc.neighbor_ctx.left_available = bot_left_avail;
                    if mb_x == 0 {
                        fdc.neighbor_ctx.new_row();
                    }
                    // MBAFF field-mode: restore pre-top-MB top context.
                    // For field-mode bottom MBs, the spatial above neighbor
                    // is from the previous pair row (mb_y - 2*stride), not
                    // the current pair's top MB. Restore the saved values.
                    if mb_field_decoding_flag {
                        let base = mb_x as usize * 4;
                        fdc.neighbor_ctx.top_intra4x4_mode[base..base + 4]
                            .copy_from_slice(&saved_top_modes);
                        fdc.neighbor_ctx.top_nz_luma[base..base + 4]
                            .copy_from_slice(&saved_top_nz_luma);
                    }
                }
                fdc.neighbor_ctx.top_available = cur_y > 0
                    && fdc.slice_table[(mb_addr - mb_width) as usize] == fdc.current_slice;
                // First MB of slice may lack left neighbor
                if mb_addr == first_mb_flat && mb_x == 0 {
                    fdc.neighbor_ctx.left_available = false;
                }

                // For inter slices: decode skip flag
                if is_inter_slice {
                    // Bottom MB of pair: if top was skipped, use pre-decoded skip value
                    let skip = if pair_pos == 1 && top_was_skipped && bot_skip_preread {
                        bot_skip_value
                    } else {
                        {
                            let (skip_left, skip_top) = crate::mb::mbaff_skip_neighbors(
                                mb_x,
                                cur_y,
                                mb_width,
                                true,
                                mb_field_decoding_flag,
                                &fdc.mb_field_flag,
                                &fdc.slice_table,
                                fdc.current_slice,
                            );
                            decode_cabac_mb_skip(
                                reader,
                                cabac_state,
                                cabac_nb,
                                skip_left,
                                skip_top,
                                hdr.slice_type.is_b(),
                            ) != 0
                        }
                    };

                    if skip {
                        if pair_pos == 0 {
                            // Top MB is skip. Also decode bottom MB skip flag.
                            top_was_skipped = true;
                            let bot_skip = {
                                let (skip_left, skip_top) = crate::mb::mbaff_skip_neighbors(
                                    mb_x,
                                    cur_y + 1,
                                    mb_width,
                                    true,
                                    mb_field_decoding_flag,
                                    &fdc.mb_field_flag,
                                    &fdc.slice_table,
                                    fdc.current_slice,
                                );
                                decode_cabac_mb_skip(
                                    reader,
                                    cabac_state,
                                    cabac_nb,
                                    skip_left,
                                    skip_top,
                                    hdr.slice_type.is_b(),
                                ) != 0
                            };
                            bot_skip_preread = true;
                            bot_skip_value = bot_skip;
                            if !bot_skip {
                                // Bottom is coded: read mb_field_decoding_flag
                                let above_pair_field = if mb_y >= 2 {
                                    let above_idx = (mb_x + (mb_y - 2) * mb_width) as usize;
                                    if fdc.slice_table[above_idx] == fdc.current_slice {
                                        cabac_nb.mb_field_flag[above_idx]
                                    } else {
                                        false
                                    }
                                } else {
                                    false
                                };
                                mb_field_decoding_flag = decode_cabac_field_decoding_flag(
                                    reader,
                                    cabac_state,
                                    mb_field_decoding_flag,
                                    mb_x,
                                    above_pair_field,
                                );
                            }
                        }

                        // Set field mode for pixel reconstruction
                        fdc.mb_field = mb_field_decoding_flag;

                        // Decode skip MB
                        if hdr.slice_type.is_b() {
                            mb::decode_b_skip_mb(fdc, hdr, mb_x, cur_y, ref_pics, ref_pics_l1);
                        } else {
                            mb::decode_skip_mb(fdc, hdr, mb_x, cur_y, ref_pics, ref_pics_l1);
                        }
                        fdc.mv_ctx.trace_mb_raw(mb_x, cur_y, fdc.cur_poc);
                        post_decode_mb_hires(fdc, hdr, mb_x, cur_y, ref_pics, ref_pics_l1, None);
                        fdc.last_qscale_diff = 0;

                        cabac_nb.update_after_mb(
                            mb_idx,
                            true,
                            false,
                            false,
                            // B-slice skipped MBs carry MB_TYPE_DIRECT2 (FFmpeg
                            // decode_mb_skip), so they count as direct neighbors.
                            hdr.slice_type.is_b(),
                            0,
                            0,
                            &[0; 48],
                            false,
                        );
                        let skip_modes = if pps.constrained_intra_pred {
                            [-1i8; 16]
                        } else {
                            [2i8; 16]
                        };
                        cabac_nb.store_intra4x4_modes(mb_idx, &skip_modes);
                        cabac_nb.update_mvd_ref_skip(mb_idx);
                        cabac_nb.store_direct_info(mb_idx, false, [false; 4]);
                        cabac_nb.mb_field_flag[mb_idx] = mb_field_decoding_flag;
                        mbs_decoded += 1;
                        continue; // next pair_pos
                    }
                }

                // Coded MB (or intra slice): read mb_field_decoding_flag on top MB
                if pair_pos == 0 {
                    // Look up above pair's mb_field_decoding_flag for CABAC context.
                    // Above pair is at (mb_x, mb_y-2). Check slice boundary.
                    let above_pair_field = if mb_y >= 2 {
                        let above_idx = (mb_x + (mb_y - 2) * mb_width) as usize;
                        if fdc.slice_table[above_idx] == fdc.current_slice {
                            cabac_nb.mb_field_flag[above_idx]
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    mb_field_decoding_flag = decode_cabac_field_decoding_flag(
                        reader,
                        cabac_state,
                        mb_field_decoding_flag,
                        mb_x,
                        above_pair_field,
                    );
                    top_was_skipped = false;
                }

                // Set field mode for pixel reconstruction
                fdc.mb_field = mb_field_decoding_flag;

                // Update per-MB top availability
                fdc.neighbor_ctx.top_available = cur_y > 0
                    && fdc.slice_table[(mb_addr - mb_width) as usize] == fdc.current_slice;

                // Decode coded MB via CABAC
                trace!(
                    "MBAFF_MB_START mb_x={} mb_y={} mb_field={} pos={} low={} range={}",
                    mb_x,
                    cur_y,
                    mb_field_decoding_flag,
                    reader.pos(),
                    reader.low(),
                    reader.range()
                );
                let mut cache = CabacDecodeCache::new();
                let nb = crate::mb::compute_mbaff_neighbors(
                    mb_x,
                    cur_y,
                    mb_width,
                    true,
                    mb_field_decoding_flag,
                    &fdc.mb_field_flag,
                    &fdc.slice_table,
                    fdc.current_slice,
                );
                let mut mb = decode_mb_cabac(
                    reader,
                    cabac_state,
                    hdr.slice_type,
                    pps,
                    cabac_nb,
                    &fdc.neighbor_ctx,
                    &fdc.slice_table,
                    fdc.current_slice,
                    mb_x,
                    cur_y,
                    mb_width,
                    hdr.num_ref_idx_l0_active,
                    hdr.num_ref_idx_l1_active,
                    fdc.last_qscale_diff,
                    &mut cache,
                    fdc.direct_8x8_inference_flag,
                    fdc.entropy_chroma,
                    mb_field_decoding_flag,
                    // FFmpeg MB_MBAFF = mb_aff_frame && mb_field_decoding_flag:
                    // only FIELD MBs double the effective reference count.
                    mb_field_decoding_flag,
                    true, // FRAME_MBAFF = 1 for MBAFF frame pairs
                    sps.chroma_format_idc,
                    &nb,
                )?;

                mb::apply_macroblock(fdc, &mut mb, hdr, pps, mb_x, cur_y, ref_pics, ref_pics_l1)?;
                fdc.mv_ctx.trace_mb_raw(mb_x, cur_y, fdc.cur_poc);
                post_decode_mb_hires(fdc, hdr, mb_x, cur_y, ref_pics, ref_pics_l1, Some(&mut mb));

                cache.write_back(cabac_nb, mb_idx);
                cabac_nb.update_after_mb(
                    mb_idx,
                    false,
                    mb.is_intra16x16 || mb.is_pcm,
                    mb.is_intra,
                    mb.is_direct,
                    mb.cbp,
                    mb.chroma_pred_mode,
                    &mb.non_zero_count,
                    mb.transform_size_8x8_flag,
                );
                cabac_nb.store_intra4x4_modes(
                    mb_idx,
                    &mb_intra4x4_modes_i8(&mb, pps.constrained_intra_pred),
                );
                {
                    // FFmpeg direct_table: per-8x8 direct flags for B_8x8 MBs,
                    // read by the B-slice ref_idx context in fill().
                    let is_b = hdr.slice_type.is_b();
                    let is8x8 = is_b && mb.mb_type == 22; // B_8x8 raw index
                    let mut part_direct = [false; 4];
                    if mb.is_direct {
                        part_direct = [true; 4];
                    } else if is8x8 {
                        for i in 0..4 {
                            part_direct[i] = mb.sub_mb_type[i] == 0; // B_Direct_8x8
                        }
                    }
                    cabac_nb.store_direct_info(mb_idx, is8x8, part_direct);
                }
                cabac_nb.mb_field_flag[mb_idx] = mb_field_decoding_flag;
                mbs_decoded += 1;
            }

            // After the pair, save bottom MB's right edge as next pair's bottom-row left.
            bot_left_nz = fdc.neighbor_ctx.left_nz;
            bot_left_modes = fdc.neighbor_ctx.left_intra4x4_mode;
            bot_left_avail = fdc.neighbor_ctx.left_available;

            // Trace CABAC state after each pair for divergence detection
            trace!(
                "MBAFF_PAIR_DONE mb_x={} mb_y={} pos={} low={} range={}",
                mb_x,
                mb_y,
                reader.pos(),
                reader.low(),
                reader.range()
            );

            // Advance to next pair
            mb_x += 1;
            if mb_x >= mb_width {
                // Pair row complete — inline deblock + publish with 1-pair-row delay
                inline_deblock_pair_row(fdc, mb_y / 2, mb_width, deblock_enabled);
                mb_x = 0;
                mb_y += 2; // Skip to next pair row
                // FFmpeg predict_field_decoding_flag (h264_slice.c:2630): the
                // first pair of the next row inherits the field flag from its
                // above MB when that one is in the same slice (the left MB check
                // is the padding column at x=0 and never matches). The flag is
                // only a prediction: a coded pair overwrites it from the stream.
                if mb_y < mb_height {
                    let above_idx = ((mb_y - 1) * mb_width) as usize;
                    mb_field_decoding_flag = fdc.slice_table[above_idx] == fdc.current_slice
                        && cabac_nb.mb_field_flag[above_idx];
                }
            }

            // A slice that terminates at a pair-row boundary still completes
            // that row (FFmpeg: CABAC termination runs after row completion).
            if reader.get_cabac_terminate() {
                break;
            }
        }

        Ok(mbs_decoded)
    }

    /// Convert a deblocked FrameDecodeContext to a Frame (pixel copy only).
    fn fdc_to_frame(&self, fdc: &mut FrameDecodeContext, hdr: &SliceHeader, pts: i64) -> Frame {
        // Convert PictureBuffer to Frame, applying SPS crop offsets.
        let width = self.width as usize;
        let height = self.height as usize;
        let bit_depth = fdc.pic.bit_depth;
        // Only 10-bit has a matching Frame pixel format so far.
        let high_depth = bit_depth == 10;
        let (shift_w, shift_h) = match fdc.pic.chroma_format_idc {
            1 => (1usize, 1usize), // 4:2:0
            2 => (1, 0),           // 4:2:2
            3 => (0, 0),           // 4:4:4
            _ => (1, 1),           // monochrome is output as 4:2:0 (FFmpeg behavior)
        };
        let chroma_width = width >> shift_w;
        let chroma_height = height >> shift_h;
        let crop_x = self.crop_left as usize;
        let crop_y = self.crop_top as usize;
        let chroma_crop_x = crop_x >> shift_w;
        let chroma_crop_y = crop_y >> shift_h;

        // Output linesize is in bytes; 10-bit samples occupy two bytes each.
        let bytes_per_sample = usize::from(high_depth) + 1;
        let y_linesize = width * bytes_per_sample;
        let uv_linesize = chroma_width * bytes_per_sample;

        let mut y_data = Vec::with_capacity(y_linesize * height);
        let mut u_data = Vec::with_capacity(uv_linesize * chroma_height);
        let mut v_data = Vec::with_capacity(uv_linesize * chroma_height);

        for row in 0..height {
            let src_start = (crop_y + row) * fdc.pic.y_stride + crop_x;
            if high_depth {
                for &sample in &fdc.pic.y16[src_start..src_start + width] {
                    y_data.extend_from_slice(&sample.to_le_bytes());
                }
            } else {
                y_data.extend_from_slice(&fdc.pic.y[src_start..src_start + width]);
            }
        }
        for row in 0..chroma_height {
            let src_start = (chroma_crop_y + row) * fdc.pic.uv_stride + chroma_crop_x;
            if high_depth {
                for &sample in &fdc.pic.u16[src_start..src_start + chroma_width] {
                    u_data.extend_from_slice(&sample.to_le_bytes());
                }
                for &sample in &fdc.pic.v16[src_start..src_start + chroma_width] {
                    v_data.extend_from_slice(&sample.to_le_bytes());
                }
            } else {
                u_data.extend_from_slice(&fdc.pic.u[src_start..src_start + chroma_width]);
                v_data.extend_from_slice(&fdc.pic.v[src_start..src_start + chroma_width]);
            }
        }

        let y_plane = FramePlane {
            buffer: Buffer::from_slice(&y_data),
            offset: 0,
            linesize: y_linesize,
        };
        let u_plane = FramePlane {
            buffer: Buffer::from_slice(&u_data),
            offset: 0,
            linesize: uv_linesize,
        };
        let v_plane = FramePlane {
            buffer: Buffer::from_slice(&v_data),
            offset: 0,
            linesize: uv_linesize,
        };

        let format = pixel_format_for(bit_depth, fdc.pic.chroma_format_idc);
        let mut frame = Frame::new_video(self.width, self.height, format);
        frame.pts = pts;

        let pict_type = match hdr.slice_type {
            SliceType::I | SliceType::SI => PictureType::I,
            SliceType::P | SliceType::SP => PictureType::P,
            SliceType::B => PictureType::B,
        };

        if let FrameData::Video(ref mut video) = frame.data {
            video.planes = vec![y_plane, u_plane, v_plane];
            video.picture_type = pict_type;
        }

        if hdr.slice_type.is_intra() {
            frame.flags |= FrameFlags::KEY;
        }

        frame
    }
}

// ---------------------------------------------------------------------------
// Helper functions for parsing NAL units from raw bytes (avcC extradata)
// ---------------------------------------------------------------------------

/// Parse an SPS from a raw NAL unit (header byte + payload).
fn parse_sps_from_nal(nal_bytes: &[u8]) -> Result<Sps> {
    if nal_bytes.is_empty() {
        return Err(Error::InvalidData);
    }
    // Skip the NAL header byte, then remove emulation prevention bytes.
    // The NalUnit parser already does EPB removal, but here we have raw bytes
    // from avcC, so we need to do it manually.
    let rbsp = remove_epb(&nal_bytes[1..]);
    parse_sps(&rbsp)
}

/// Parse a PPS from a raw NAL unit (header byte + payload).
fn parse_pps_from_nal(nal_bytes: &[u8], sps_list: &[Option<Sps>; 32]) -> Result<Pps> {
    if nal_bytes.is_empty() {
        return Err(Error::InvalidData);
    }
    let rbsp = remove_epb(&nal_bytes[1..]);
    parse_pps(&rbsp, sps_list)
}

/// Remove emulation prevention bytes (0x00 0x00 0x03 -> 0x00 0x00).
fn remove_epb(data: &[u8]) -> Vec<u8> {
    let mut rbsp = Vec::with_capacity(data.len());
    let mut i = 0;
    while i < data.len() {
        if i + 2 < data.len() && data[i] == 0x00 && data[i + 1] == 0x00 && data[i + 2] == 0x03 {
            rbsp.push(0x00);
            rbsp.push(0x00);
            i += 3;
        } else {
            rbsp.push(data[i]);
            i += 1;
        }
    }
    rbsp
}

// ---------------------------------------------------------------------------
// Decoder trait implementation
// ---------------------------------------------------------------------------

impl Decoder for H264Decoder {
    #[tracing::instrument(skip_all, fields(has_packet = packet.is_some()))]
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<()> {
        match packet {
            Some(pkt) => {
                let data = pkt.data.data();
                let pts = pkt.pts;

                // Split into NAL units using the appropriate method
                let nalus = if self.nalff_length_size > 0 {
                    split_nalff(data, self.nalff_length_size)
                } else {
                    split_annex_b(data)
                };

                for nalu in &nalus {
                    if let Err(e) = self.process_nal(nalu, pts) {
                        warn!(
                            error = ?e,
                            nal_type = ?nalu.nal_type,
                            "NAL decode error"
                        );
                        // FFmpeg decode_nal_units: `if (err < 0 &&
                        // (avctx->err_recognition & AV_EF_EXPLODE)) goto end;`
                        if self.err_recognition & crate::conceal::AV_EF_EXPLODE != 0 {
                            return Err(e);
                        }
                    }
                }

                Ok(())
            }
            None => {
                // Drain mode: no more packets will be sent.
                // Flush any in-progress frame and join all in-flight workers.
                self.finish_current_frame();
                self.join_all_in_flight();

                // Flush all remaining delayed_pics using barrier-aware
                // min-POC search, matching FFmpeg's send_next_delayed_frame()
                // (h264dec.c:987-1001). Unlike a simple sort, this respects
                // mmco_reset barriers to avoid interleaving frames from
                // different POC sequences.
                while !self.delayed_pics.is_empty() {
                    let out_idx = if self.delayed_pics[0].2 {
                        0
                    } else {
                        let barrier = self
                            .delayed_pics
                            .iter()
                            .enumerate()
                            .skip(1)
                            .find(|(_, (_, _, reset))| *reset)
                            .map(|(i, _)| i)
                            .unwrap_or(self.delayed_pics.len());
                        self.delayed_pics[..barrier]
                            .iter()
                            .enumerate()
                            .min_by_key(|(_, (poc, _, _))| *poc)
                            .map(|(i, _)| i)
                            .unwrap()
                    };
                    let (_, f, _) = self.delayed_pics.remove(out_idx);
                    // Frame already carries the correct PTS from the packet.
                    self.output_queue.push_back(f);
                }

                self.draining = true;
                Ok(())
            }
        }
    }

    #[tracing::instrument(skip_all)]
    fn receive_frame(&mut self) -> Result<Frame> {
        if let Some(frame) = self.output_queue.pop_front() {
            Ok(frame)
        } else if self.draining {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }

    fn flush(&mut self) {
        self.finish_current_frame();
        self.join_all_in_flight();
        self.pending_slices.clear();
        self.output_queue.clear();
        self.draining = false;
        self.frame_num = 0;
        self.dpb.clear();
        self.ref_list_l0.clear();
        self.ref_list_l1.clear();
        self.current_fdc = None;
        self.current_last_hdr = None;
        self.prev_poc_msb = 0;
        self.prev_poc_lsb = 0;
        self.current_poc = 0;
        self.current_nal_ref_idc = 0;
        self.reorder_depth = 0;
        self.has_bitstream_restriction = false;
        self.last_pocs = [i64::MIN; 16];
        self.delayed_pics.clear();
        // SPS/PPS are retained across flush (matching FFmpeg behavior).
    }

    fn descriptor(&self) -> &CodecDescriptor {
        &self.codec_descriptor
    }
}

// ---------------------------------------------------------------------------
// Factory registration
// ---------------------------------------------------------------------------

struct H264DecoderFactory;

impl DecoderFactory for H264DecoderFactory {
    fn descriptor(&self) -> &DecoderDescriptor {
        static DESC: DecoderDescriptor = DecoderDescriptor {
            codec_id: CodecId::H264,
            name: "h264",
            long_name: "H.264 / AVC / MPEG-4 AVC / MPEG-4 part 10",
            media_type: MediaType::Video,
            capabilities: CodecCapabilities::DR1,
            properties: CodecProperties::LOSSY.union(CodecProperties::REORDER),
            priority: 100,
        };
        &DESC
    }

    fn create(&self, params: CodecParameters) -> Result<Box<dyn Decoder>> {
        Ok(Box::new(H264Decoder::new(params)?))
    }
}

inventory::submit!(&H264DecoderFactory as &dyn DecoderFactory);

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use oxmpeg_core::packet::Packet;

    fn make_params() -> CodecParameters {
        CodecParameters::new(CodecId::H264, MediaType::Video)
    }

    #[test]
    fn create_decoder() {
        let params = make_params();
        let decoder = H264Decoder::new(params);
        assert!(decoder.is_ok());
    }

    #[test]
    fn decoder_drain_returns_eof() {
        let params = make_params();
        let mut decoder = H264Decoder::new(params).unwrap();

        // No packets sent, receive should return Again
        assert_eq!(decoder.receive_frame().unwrap_err(), Error::Again);

        // Send drain signal
        decoder.send_packet(None).unwrap();

        // Should return Eof
        assert_eq!(decoder.receive_frame().unwrap_err(), Error::Eof);
    }

    #[test]
    fn decoder_flush_clears_state() {
        let params = make_params();
        let mut decoder = H264Decoder::new(params).unwrap();

        decoder.send_packet(None).unwrap();
        assert!(decoder.draining);

        decoder.flush();
        assert!(!decoder.draining);
        assert!(decoder.output_queue.is_empty());
    }

    #[test]
    fn apply_sps_tracks_bitstream_restriction_per_sps() {
        // FFmpeg reads bitstream_restriction_flag from the current SPS, so a
        // later SPS without VUI restriction must re-enable dynamic growth.
        let mut decoder = H264Decoder::new(make_params()).unwrap();

        let restricted = Sps {
            num_reorder_frames: 2,
            ..Sps::default()
        };
        decoder.apply_sps(&restricted);
        assert!(decoder.has_bitstream_restriction);
        assert_eq!(decoder.reorder_depth, 2);

        // Unrestricted SPS: the restriction flag clears, depth stays (it
        // only grows, like FFmpeg's has_b_frames).
        let unrestricted = Sps::default();
        decoder.apply_sps(&unrestricted);
        assert!(!decoder.has_bitstream_restriction);
        assert_eq!(decoder.reorder_depth, 2);
    }

    #[test]
    fn decoder_processes_sps_pps() {
        let params = make_params();
        let mut decoder = H264Decoder::new(params).unwrap();

        // Build a minimal Annex B stream: SPS + PPS (no slice data)
        // SPS: Baseline 320x240 (from sps.rs test)
        let sps_rbsp: &[u8] = &[0x42, 0x80, 0x1E, 0xF4, 0x0A, 0x0F, 0xC0];

        // Build PPS RBSP for Baseline (CAVLC, default settings)
        let pps_rbsp = build_test_pps();

        // Assemble Annex B stream (SPS + PPS only, no slice)
        let mut stream = Vec::new();
        // SPS
        stream.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, 0x67]);
        stream.extend_from_slice(sps_rbsp);
        // PPS
        stream.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, 0x68]);
        stream.extend_from_slice(&pps_rbsp);

        let pkt = Packet::from_slice(&stream);
        decoder.send_packet(Some(&pkt)).unwrap();

        // SPS/PPS processing should not produce frames
        assert_eq!(decoder.receive_frame().unwrap_err(), Error::Again);

        // Verify SPS and PPS were stored
        assert!(decoder.sps_list[0].is_some());
        assert!(decoder.pps_list[0].is_some());

        // Verify dimensions updated
        assert_eq!(decoder.width, 320);
        assert_eq!(decoder.height, 240);
    }

    #[test]
    fn decoder_handles_invalid_slice_gracefully() {
        let params = make_params();
        let mut decoder = H264Decoder::new(params).unwrap();

        // Build SPS + PPS + IDR with only header (no MB data).
        // The decoder should log a warning and skip the NAL, not panic.
        let sps_rbsp: &[u8] = &[0x42, 0x80, 0x1E, 0xF4, 0x0A, 0x0F, 0xC0];
        let pps_rbsp = build_test_pps();
        let idr_rbsp = build_test_idr_slice();

        let mut stream = Vec::new();
        stream.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, 0x67]);
        stream.extend_from_slice(sps_rbsp);
        stream.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, 0x68]);
        stream.extend_from_slice(&pps_rbsp);
        stream.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, 0x65]);
        stream.extend_from_slice(&idr_rbsp);

        let pkt = Packet::from_slice(&stream);
        // send_packet should succeed (errors in individual NALs are logged, not fatal)
        decoder.send_packet(Some(&pkt)).unwrap();

        // The IDR slice has no MB data, so decode will fail and be skipped.
        // No frame should be produced.
        assert_eq!(decoder.receive_frame().unwrap_err(), Error::Again);
    }

    #[test]
    fn err_recognition_explode_returns_nal_error() {
        let mut params = make_params();
        params.options.set("err_recognition", "8"); // AV_EF_EXPLODE
        let mut decoder = H264Decoder::new(params).unwrap();

        let sps_rbsp: &[u8] = &[0x42, 0x80, 0x1E, 0xF4, 0x0A, 0x0F, 0xC0];
        let pps_rbsp = build_test_pps();

        let mut stream = Vec::new();
        stream.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, 0x67]);
        stream.extend_from_slice(sps_rbsp);
        stream.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, 0x68]);
        stream.extend_from_slice(&pps_rbsp);
        // A slice header with no valid payload cannot be parsed.
        stream.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, 0x65, 0x00, 0x00, 0x00, 0x00]);

        let pkt = Packet::from_slice(&stream);
        assert!(decoder.send_packet(Some(&pkt)).is_err());
    }

    #[test]
    fn decoder_descriptor() {
        let params = make_params();
        let decoder = H264Decoder::new(params).unwrap();
        let desc = decoder.descriptor();
        assert_eq!(desc.id, CodecId::H264);
        assert_eq!(desc.media_type, MediaType::Video);
        assert_eq!(desc.name, "h264");
    }

    #[test]
    fn factory_descriptor() {
        let factory = H264DecoderFactory;
        let desc = factory.descriptor();
        assert_eq!(desc.codec_id, CodecId::H264);
        assert_eq!(desc.name, "h264");
        assert_eq!(desc.priority, 100);
        assert_eq!(desc.media_type, MediaType::Video);
    }

    // --- Test helpers ---

    /// Build a minimal PPS bitstream for Baseline profile.
    fn build_test_pps() -> Vec<u8> {
        let mut bits = Vec::new();
        encode_ue(&mut bits, 0); // pps_id = 0
        encode_ue(&mut bits, 0); // sps_id = 0
        bits.push(false); // entropy_coding_mode_flag = 0 (CAVLC)
        bits.push(false); // bottom_field_pic_order_in_frame_present = 0
        encode_ue(&mut bits, 0); // num_slice_groups_minus1 = 0
        encode_ue(&mut bits, 0); // num_ref_idx_l0_default_active_minus1 = 0
        encode_ue(&mut bits, 0); // num_ref_idx_l1_default_active_minus1 = 0
        bits.push(false); // weighted_pred_flag = 0
        bits.push(false); // weighted_bipred_idc = 0 (2 bits)
        bits.push(false);
        encode_se(&mut bits, 0); // pic_init_qp_minus26 = 0
        encode_se(&mut bits, 0); // pic_init_qs_minus26 = 0
        encode_se(&mut bits, 0); // chroma_qp_index_offset = 0
        bits.push(true); // deblocking_filter_parameters_present = 1
        bits.push(false); // constrained_intra_pred = 0
        bits.push(false); // redundant_pic_cnt_present = 0
        bits_to_bytes(&bits)
    }

    /// Build a minimal IDR I-slice header for testing.
    fn build_test_idr_slice() -> Vec<u8> {
        let mut bits = Vec::new();
        encode_ue(&mut bits, 0); // first_mb_in_slice = 0
        encode_ue(&mut bits, 7); // slice_type = 7 (I, all same)
        encode_ue(&mut bits, 0); // pps_id = 0
        push_bits(&mut bits, 0, 4); // frame_num = 0 (log2_max_frame_num=4)
        encode_ue(&mut bits, 0); // idr_pic_id = 0
        push_bits(&mut bits, 0, 4); // pic_order_cnt_lsb = 0 (log2_max_poc_lsb=4)
        // dec_ref_pic_marking (IDR, nal_ref_idc=3):
        bits.push(false); // no_output_of_prior_pics = 0
        bits.push(false); // long_term_reference_flag = 0
        encode_se(&mut bits, 0); // slice_qp_delta = 0
        // deblocking:
        encode_ue(&mut bits, 0); // disable_deblocking_filter_idc = 0
        encode_se(&mut bits, 0); // alpha_offset_div2 = 0
        encode_se(&mut bits, 0); // beta_offset_div2 = 0
        bits_to_bytes(&bits)
    }

    fn encode_ue(bits: &mut Vec<bool>, val: u32) {
        let code = val + 1;
        let n = 32 - code.leading_zeros();
        for _ in 0..n - 1 {
            bits.push(false);
        }
        for i in (0..n).rev() {
            bits.push((code >> i) & 1 != 0);
        }
    }

    fn encode_se(bits: &mut Vec<bool>, val: i32) {
        let ue_val = if val <= 0 {
            (-2 * val) as u32
        } else {
            (2 * val - 1) as u32
        };
        encode_ue(bits, ue_val);
    }

    fn push_bits(bits: &mut Vec<bool>, val: u32, n: usize) {
        for i in (0..n).rev() {
            bits.push((val >> i) & 1 != 0);
        }
    }

    fn bits_to_bytes(bits: &[bool]) -> Vec<u8> {
        let num_bytes = bits.len().div_ceil(8);
        let mut bytes = vec![0u8; num_bytes];
        for (i, &bit) in bits.iter().enumerate() {
            if bit {
                bytes[i / 8] |= 1 << (7 - (i % 8));
            }
        }
        bytes
    }
}
