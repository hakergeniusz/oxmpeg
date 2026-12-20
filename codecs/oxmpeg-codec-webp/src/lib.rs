#![forbid(unsafe_code)]
// WebP still-image and animated-image codec for oxmpeg.
//
// Pure-Rust translation of FFmpeg's WebP decoder (libavcodec/webp.c):
// the RIFF container, the lossy path reusing the VP8 intra decoder,
// the VP8L lossless decoder, compressed-alpha handling for lossy
// images with an ALPH chunk, and ANIM/ANMF canvas compositing for
// animated WebP.
// LGPL-2.1-or-later, same as FFmpeg.

pub mod anim;
pub mod anim_encoder;
pub mod container;
pub mod decoder;
pub mod encoder;
pub mod vp8l;

pub use anim::WebpAnimDecoder;
pub use anim_encoder::WebpAnimEncoder;
pub use decoder::WebpDecoder;
pub use encoder::{WebpEncoder, encode_lossless, wrap_webp_lossless};
