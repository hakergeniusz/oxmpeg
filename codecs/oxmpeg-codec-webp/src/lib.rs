#![forbid(unsafe_code)]
// WebP still-image codec for oxmpeg.
//
// Pure-Rust translation of FFmpeg's WebP decoder (libavcodec/webp.c):
// the RIFF container, the lossy path reusing the VP8 intra decoder,
// the VP8L lossless decoder, and compressed-alpha handling for lossy
// images with an ALPH chunk. Animated WebP is not supported yet.
// LGPL-2.1-or-later, same as FFmpeg.

pub mod container;
pub mod decoder;
pub mod encoder;
pub mod vp8l;

pub use decoder::WebpDecoder;
pub use encoder::{WebpEncoder, encode_lossless, wrap_webp_lossless};
