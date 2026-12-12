//! HEVC / H.265 IDR intra encoder for oxmpeg.
//!
//! Every picture is coded as a single-slice IDR_W_RADL picture of 16x16
//! coding tree units, producing Annex B output with in-band VPS/SPS/PPS.
//! Each CTB is one unsplit 16x16 coding unit coded as 2Nx2N intra. The
//! residual quadtree splits the 16x16 transform block into 8x8 blocks when
//! that is rate-distortion cheaper (`max_transform_hierarchy_depth_intra =
//! 1`, `tu_depth = 0` forces a single TU); chroma follows the same tree.
//! Luma and chroma prediction
//! modes are chosen per CTB, residuals are forward-transformed, quantised
//! and coded with the CABAC residual syntax of H.265 7.3.8.11, and the
//! prediction loop reconstructs with the decoder's own inverse transform and
//! intra prediction kernels so its samples match the decoder bit for bit.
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
