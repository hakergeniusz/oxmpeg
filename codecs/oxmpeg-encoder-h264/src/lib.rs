//! H.264/AVC Baseline intra encoder for oxmpeg.
//!
//! v0 codes every picture as a single-slice IDR picture of I_PCM macroblocks
//! (H.264 7.3.4), producing Annex B output with in-band SPS/PPS. That subset is
//! lossless and needs no transform, prediction, quantization or loop filter,
//! which makes it a correct, verifiable starting point for the encoder track.
//!
//! The encoder plugs into the oxmpeg codec registry through
//! [`oxmpeg_codec::encoder::Encoder`], like every other encoder.

#![forbid(unsafe_code)]

mod bitwriter;
mod encoder;
mod nal;
mod params;

pub use encoder::H264Encoder;
pub use params::EncoderParams;
