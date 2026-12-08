//! H.264/AVC Baseline encoder for oxmpeg.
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
//! P macroblocks are P_Skip, P_L0_16x16, P_8x8 or I_16x16, chosen by a
//! rate-distortion comparison. Inter partitions use integer-pel full search
//! around the median MV predictor followed by quarter-pel refinement (SAD
//! against the reconstructed reference), median MV prediction with MVD
//! coding, and CAVLC residual coding; P_Skip merges the motion vector from
//! its neighbours. P_8x8 codes four 8x8 partitions, each with its own MV
//! predicted from the 8x8 grid (earlier partitions of the same macroblock
//! are neighbours), `sub_mb_type` syntax and a shared residual.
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
//! - `p8x8` (default on): allow P macroblocks to split into four 8x8
//!   partitions (P_8x8) when that wins the rate-distortion comparison.
//! - `deblock` (default on): run the in-loop deblocking filter and signal it
//!   in the slice header. Forced I_PCM mode always disables it to stay
//!   lossless.

#![forbid(unsafe_code)]

mod bitwriter;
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
