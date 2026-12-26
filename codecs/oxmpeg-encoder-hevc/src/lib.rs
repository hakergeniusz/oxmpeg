//! HEVC / H.265 encoder for oxmpeg: IDR intra, P and B pictures.
//!
//! Pictures are CTB pictures (32x32 CTBs by default, 16 or 64 selectable),
//! producing Annex B output with in-band VPS/SPS/PPS. By default each picture
//! is one slice; the `slices` option splits it into independent slice segments
//! along CTB rows (see below). The first picture is an IDR_W_RADL intra
//! picture; later anchors are P pictures and, with the `bframes` option set,
//! the pictures between two anchors are B pictures coded in a pyramid (the
//! second B predicts from the first), with L0/L1 reference lists derived
//! exactly like the decoder's `slice_rpl` and display-order output via the
//! SPS reorder fields. Each CTB is coded by a recursive coding quadtree
//! (H.265 7.3.8.4) that decides by rate-distortion cost at every depth
//! between coding the whole CU and splitting it into four, down to the 8x8
//! minimum coding block (`max_cu_depth` caps the search). A CU is coded as
//! 2Nx2N intra, merge/skip or AMVP inter (L0, L1 or bi-predicted). The
//! residual quadtree splits the CU's luma transform block into smaller TUs
//! when that is rate-distortion cheaper, and with `tu_depth = 2` an 8x8 block
//! can split again into 4x4 TUs; the 4x4 chroma of such a node is carried and
//! coded once at its last 4x4 child, exactly like the decoder's
//! `blk_idx == 3` path (`max_transform_hierarchy_depth_intra`, default
//! `tu_depth = 1`; 0 forces a single TU). Depth 2 is bit-exact but its
//! rate-distortion gain is content dependent, so it is opt-in.
//! Weighted prediction (`weighted_pred`) is optional: the PPS then allows a
//! `pred_weight_table` in P and B slices, each picture estimates luma and
//! chroma weights per reference from its analysis pass, and a real encode
//! with them is kept only when it beats the unweighted one in
//! rate-distortion cost. Weighted motion compensation goes through the
//! decoder's own weighted DSP kernels, so the prediction loop stays
//! bit-exact.
//! Modes are chosen per CTB by rate-distortion cost, residuals are
//! forward-transformed, quantised and coded with the CABAC residual syntax of
//! H.265 7.3.8.11, and the prediction loop reconstructs with the decoder's
//! own inverse transform, intra prediction and motion-compensation kernels so
//! its samples match the decoder bit for bit.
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
//! - `ctu_size` (16, 32 or 64, default 32): coding tree block size in luma
//!   samples. Measured luma BD-rate against 16 on three FATE-derived clips
//!   at QPs 22/26/30/34: 32 is 3.97 % better at ~1.4x encode time, 64 is
//!   3.24 % better at ~1.5x (64 always splits once: the intra/DSP kernels
//!   top out at 32x32). `ctu_size = 16` reproduces the historical encoder
//!   output bit for bit.
//! - `max_cu_depth` (0..=log2(ctu_size)-3, default the full depth): deepest
//!   coding-tree split the rate-distortion search may try below a CTB
//!   (0 = one CU per CTB). At the default 32 CTB the full depth is 2.
//! - `bframes` (0..=3, default 0): B pictures between two anchors. Nonzero
//!   turns on IBBP coding with a B pyramid, two active reference entries per
//!   list, temporal MVP and display reordering; 0 keeps the low-delay P
//!   chain. Measured BD-rate against `bframes=0` (luma PSNR, QP 26/30/34,
//!   every stream dual-decoded): -26 to -28 % on low-motion real content at
//!   `bframes=2`, -35 % (-44 % at 3) on a perfectly translating clip, but
//!   +4 to +6 % on fully moving clips whose per-frame change (MAD1) is
//!   5.9-15.5. Zeroing `b_level_qp` and `anchor_qp` turns those losses into
//!   +10 to +13 %, so they are structural - at `bframes=2` the anchors span
//!   three input pictures - and not a QP offset artefact; moving regions of
//!   a mixed clip gain less than half of what static regions gain. Keep it
//!   opt-in: no content threshold separates the winners from the losers.
//! - `refs` (1..=3, default 2): maximum number of past reference pictures
//!   kept in the DPB and searched per list. Every active reference gets its
//!   own motion search, AMVP derivation and `ref_idx` RD cost; 1 is the
//!   single-reference encoder, 2 the historical default. The VPS DPB size is
//!   derived from it.
//! - `slices` (1..=CTB rows, default 1): number of slice segments per
//!   picture, each covering a contiguous group of CTB rows. The segments are
//!   independent (the PPS keeps `dependent_slice_segments_enabled_flag` 0):
//!   every segment is its own NAL unit with a full slice header, its own
//!   CABAC engine and freshly initialised context models, and prediction
//!   does not cross a segment boundary (neighbour availability follows
//!   `CtbAddrRs - SliceAddrRs`, H.265 6.4.1). No tiles or WPP are used, so
//!   no entry-point offsets are signalled. More than one segment per CTB row
//!   is impossible; the value is clamped to the picture height in CTBs.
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
//! - `b_qp_offset` (-12..=12, default +3): QP offset applied to B pictures
//!   under rate control; nothing predicts from them, so at equal rate they
//!   can be coded coarser and leave bits for the anchors.
//! - `b_level_qp` (comma list, each -6..=6, default `2,4`): per-B-level QP
//!   offsets in fixed-QP mode, indexed by the B index within the mini-GOP.
//!   A single value applies to every level; the last entry repeats when the
//!   list runs out. The first B of a mini-GOP is the reference of the later
//!   ones, so it is coded finer than them; the measured default trades a
//!   small quality loss on B pictures for a large bit saving.
//! - `anchor_qp` (-6..=6, default -1): QP offset applied to the anchor
//!   (P) pictures in fixed-QP mode. Anchors are the future reference of
//!   every B picture, so one QP finer measurably pays off.
//! - `vbv_maxrate` / `maxrate` and `vbv_bufsize` / `bufsize` (bits/s and
//!   bits): optional soft VBV constraint under rate control. A low buffer
//!   raises QP before the leaky bucket underflows.
//! - `deblock` (default on): run the in-loop deblocking filter.
//! - `deblock_search` (default on): after coding each picture, run the real
//!   deblocking filter over its reconstruction with every beta/tc offset
//!   pair in -6..=6 (div2 units, the slice header syntax range) and keep
//!   the SSD-minimal pair; the slice header signals it. `deblock_beta` /
//!   `deblock_tc` (-6..=6 div2) pin explicit PPS offsets and turn the
//!   search off.
//! - `sao` (default on): enable sample adaptive offset.
//! - `transform_skip` (default off): let 4x4 residual blocks code their
//!   residual without the transform (PPS `transform_skip_enabled_flag`); each
//!   block picks the lower-RD of the two. `transform_skip_rotation` (default
//!   off) additionally signals the SPS range extension that rotates intra 4x4
//!   transform-skip residuals by 90 degrees before the transform-skip
//!   dequantisation (H.265 8.6.3); the encoder applies the same rotation to
//!   its reconstruction.
//! - `weighted_pred` (default off): enable weighted prediction. The PPS then
//!   allows a `pred_weight_table` in P and B slices: each picture estimates
//!   luma and chroma weights per reference by least squares over its coded
//!   prediction and only signals them when they beat the identity table.
//! - `me_subpel` (`legacy` or `full`, default `legacy`): sub-pel motion
//!   refinement. `legacy` scores the nine quarter-pel positions of the
//!   positive quadrant around the integer best with SSD; `full` searches the
//!   eight half-pel neighbours and then the eight quarter-pel neighbours of
//!   the half-pel winner with SATD, the complete HEVC sub-pel neighbourhood.
//! - `pcm_fallback` (default on): let a CTB switch to I_PCM when it wins the
//!   rate-distortion comparison.
//! - `intra` (`pcm`): force every CTB to I_PCM (lossless output, all IDR).
//! - `intra_rd` (`full`): full rate-distortion intra mode decision. Every
//!   luma mode is transform-coded and scored by SSE plus lambda^2 times its
//!   estimated bits (residual syntax plus MPM-aware mode signalling), and the
//!   five chroma mode indices are compared the same way. The default
//!   shortlists luma modes by SAD and refines the best few by SSE only.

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
pub use params::{EncoderParams, SubpelSearch};
pub use rate_control::{PictureKind, RateControl};
