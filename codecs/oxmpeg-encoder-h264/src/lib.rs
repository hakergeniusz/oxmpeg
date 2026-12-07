//! H.264/AVC Baseline intra encoder for oxmpeg.
//!
//! Pictures are coded as single-slice IDR pictures. Each macroblock is coded
//! as I_16x16 (H.264 7.3.4): intra 16x16 prediction (V/H/DC/plane) chosen by
//! SAD, a 4x4 integer transform of the prediction residual, quantization, the
//! luma/chroma DC Hadamard transforms and CAVLC residual coding. I_PCM remains
//! available as a per-macroblock fallback (and as a forced mode), which keeps
//! the encoder lossless when selected.
//!
//! The closed-loop reconstruction reuses the H.264 decoder's IDCT,
//! dequantization and intra prediction kernels, so the encoder's reference
//! samples match what a decoder reconstructs bit-exactly.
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
//!   I_PCM for lossless output.
//! - `pcm_fallback` (default on): allow a macroblock to switch to I_PCM when
//!   it wins the rate-distortion comparison against I_16x16.

#![forbid(unsafe_code)]

mod bitwriter;
mod cavlc;
mod encoder;
mod mb;
mod nal;
mod params;
mod picture;
mod transform;

pub use encoder::H264Encoder;
pub use params::EncoderParams;
