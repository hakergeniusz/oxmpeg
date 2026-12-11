//! HEVC / H.265 IDR intra encoder for oxmpeg.
//!
//! Every picture is coded as a single-slice IDR_W_RADL picture of 16x16
//! coding tree units, producing Annex B output with in-band VPS/SPS/PPS.
//! Each CTB is one unsplit 16x16 coding unit coded as 2Nx2N intra with a
//! single 16x16 luma transform block and two 8x8 chroma transform blocks
//! (`max_transform_hierarchy_depth_intra = 0`). Luma and chroma prediction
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
#![forbid(unsafe_code)]

mod bitwriter;
mod cabac;
mod coeff;
mod encoder;
mod inter;
mod intra;
mod nal;
mod params;
mod sao;
mod transform;

pub use encoder::HevcEncoder;
pub use params::EncoderParams;
