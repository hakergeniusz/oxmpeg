//! HEVC / H.265 IDR intra encoder for oxmpeg.
//!
//! Pictures are single-slice IDR_W_RADL (intra) or TRAIL_R (P/B) pictures of
//! 16x16 coding tree units, producing Annex B output with in-band VPS/SPS/PPS.
//! Each CTB is a coding quadtree down to 8x8 coding units; intra CUs are
//! 2Nx2N with a single luma transform block and half-size chroma blocks, or
//! NxN at 8x8 (four 4x4 luma PUs, one 4x4 chroma block per plane) when that
//! wins the rate-distortion comparison. Luma and chroma prediction modes are
//! chosen per CU, residuals are forward-transformed, quantised and coded with
//! the CABAC residual syntax of H.265 7.3.8.11, and the prediction loop
//! reconstructs with the decoder's own inverse transform and intra prediction
//! kernels so its samples match the decoder bit for bit.
//!
//! I_PCM (H.265 7.3.8.7) is kept as the lossless fallback: it is used for
//! `qp = 0` and when the `intra = pcm` option is set.
//!
//! The encoder plugs into the oxmpeg codec registry through
//! [`oxmpeg_codec::encoder::Encoder`], like every other encoder.
//!
//! # Options
//!
//! Set through `EncoderBuilder::options` (`CodecOptions`):
//!
//! - `qp` (0..=51, default 26): picture quantization parameter. With a
//!   target bitrate (below) this is the base QP rate control adjusts around.
//! - `bitrate` / `target_bitrate` (bits/s; `EncoderBuilder::bit_rate` wins
//!   when set): enable bitrate-based rate control (see `rate_control`): each
//!   picture's QP moves by `clamp(3*log2(ema_bits/target_bits), -6, 6)`
//!   applied integrally after each picture, where the target is
//!   bitrate/framerate and the error uses an exponential moving average
//!   (alpha 1/4) of coded picture sizes.
//! - `framerate` / `fps` (e.g. `30` or `30000/1001`): frame rate for the
//!   bits-per-frame target. Falls back to a `1/N` builder time base, then 25.
//! - `i_qp_offset` (-12..=12, default -2): QP offset applied to IDR pictures
//!   under rate control; they are references for every later picture.
//! - `vbv_maxrate` / `maxrate` and `vbv_bufsize` / `bufsize` (bits/s and
//!   bits): optional soft VBV constraint under rate control. A low buffer
//!   raises QP before the leaky bucket underflows.
//! - `deblock` (default on): run the in-loop deblocking filter.
//! - `sao` (default on): enable sample adaptive offset.
//! - `pcm_fallback` (default on): let a CTB switch to I_PCM when it wins the
//!   rate-distortion comparison.
//! - `intra` (`pcm`): force every CTB to I_PCM (lossless output, all IDR).
//! - `intra_part` (`auto`, `2nx2n` or `nxn`): intra part-mode policy. `auto`
//!   (default) compares 2Nx2N with NxN by rate-distortion cost at the minimum
//!   CB size, where H.265 allows NxN; the other values force one mode for
//!   tests and A/B comparisons.
//! - `amp` (default on): enable asymmetric motion partitions in the SPS and
//!   let the partition search use 2NxnU/2NxnD/nLx2N/nRx2N above the minimum
//!   CB size. Set to 0 for the baseline without AMP.
//! - `refs` (1..=4, default 1): reference pictures kept in the DPB. The SPS
//!   short-term RPS lists the previous `refs` pictures and all of them are
//!   active; motion estimation and the ref_idx rate term run over every
//!   reference.
//! - `bframes` (0..=3, default 0): low-delay B pictures between reference
//!   pictures. Both lists come from already coded references; each PU may
//!   be L0, L1 or bi-predicted.
//! - `tmvp` (default on): enable temporal motion-vector prediction in the
//!   SPS. Inter slices signal `slice_temporal_mvp_enabled_flag` and the
//!   collocated picture's motion field joins the merge and AMVP candidate
//!   lists.
//! - `collocated` (0..=3, default 0): index of the collocated picture in the
//!   collocated reference list (L0), i.e. `collocated_ref_idx`.
//! - `reorder` (default off): code pictures in pyramid order, a future
//!   reference before the B pictures between it and the previous reference.
//!   L1 then points to a genuinely future picture instead of repeating L0, at
//!   the cost of one picture of coding delay.
//! - `hier` (0, 4 or 8, default 0): hierarchical B pyramid period. 4 codes
//!   anchors every four pictures and two B levels recursively between two
//!   anchors (coding order 0, 4, 2, 1, 3, 8, 6, 5, 7, ...); 8 adds a third
//!   level. Every picture carries its own RPS with the references it uses
//!   plus the ones later pictures still need, and L0/L1 are the past/future
//!   pictures around it in display order. Implies reordering.
//! - `hier_qp_offset` (-6..=6, default 0): QP added per B pyramid level
//!   (`level * offset`), so deeper B pictures can be quantized coarser.

#![forbid(unsafe_code)]

mod bitwriter;
mod cabac;
mod coeff;
mod encoder;
mod inter;
mod intra;
mod nal;
mod params;
mod rate_control;
mod sao;
mod transform;

pub use encoder::HevcEncoder;
pub use params::EncoderParams;
pub use rate_control::RateControl;
