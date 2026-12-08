//! H.264/AVC encoder for oxmpeg: Baseline CAVLC by default, Main profile
//! CABAC with the `entropy=cabac` option.
//!
//! Pictures are coded as single-slice IDR I pictures or P pictures. The first
//! picture is an IDR; later pictures are P pictures (unless the `gop` option
//! asks for periodic IDRs) that reference the previous reconstruction.
//!
//! Intra macroblocks are coded as I_16x16 (H.264 7.3.4): intra 16x16
//! prediction (V/H/DC/plane) chosen by SAD, a 4x4 integer transform of the
//! prediction residual, quantization, the luma/chroma DC Hadamard transforms
//! and CAVLC residual coding. I_PCM remains available as a per-macroblock
//! fallback (and as a forced mode), which keeps the encoder lossless when
//! selected.
//!
//! P macroblocks are P_Skip, P_L0_16x16 or I_16x16, chosen by a
//! rate-distortion comparison. P_L0_16x16 uses integer-pel full search around
//! the median MV predictor followed by quarter-pel refinement (SAD against
//! the reconstructed reference), median MV prediction with MVD coding, and
//! CAVLC residual coding; P_Skip merges the motion vector from its
//! neighbours.
//!
//! The closed-loop reconstruction reuses the H.264 decoder's IDCT,
//! dequantization, intra prediction and motion compensation kernels, so the
//! encoder's reference samples match what a decoder reconstructs
//! bit-exactly.
//!
//! The encoder plugs into the oxmpeg codec registry through
//! [`oxmpeg_codec::encoder::Encoder`], like every other encoder.
//!
//! # Options
//!
//! Set through `EncoderBuilder::options` (`CodecOptions`):
//!
//! - `qp` (0..=51, default 26): picture quantization parameter.
//! - `intra` (`i16x16` or `pcm`, default `i16x16`): force every macroblock to
//!   I_PCM for lossless output (all pictures are then IDR).
//! - `pcm_fallback` (default on): allow a macroblock to switch to I_PCM when
//!   it wins the rate-distortion comparison against I_16x16.
//! - `gop` (default 0): distance between IDR pictures; 0 keeps a single IDR
//!   at the start and codes everything else as P pictures.
//! - `entropy` (`cavlc` or `cabac`, default `cavlc`): CABAC switches the SPS to
//!   Main profile and the PPS to arithmetic coding. I_PCM is only available
//!   with CAVLC.

#![forbid(unsafe_code)]

mod bitwriter;
mod cabac;
mod cabac_syntax;
mod cavlc;
mod encoder;
mod mb;
mod me;
mod nal;
mod params;
mod picture;
mod transform;

pub use encoder::H264Encoder;
pub use params::EncoderParams;
