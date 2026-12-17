//! VP8 encoder for oxmpeg.
//!
//! M1 codes keyframes only: every macroblock is an intra 16x16 block with DC
//! prediction for luma and chroma, and a quantised residual coded with the
//! default token probabilities. The bitstream is written as the exact inverse
//! of `oxmpeg-codec-vp8`'s parser, which is the normative reference here:
//! [`bool_encoder`] mirrors `bool_decoder.rs`, [`header`] mirrors `header.rs`,
//! [`tokens`] mirrors `decode_block_coeffs`/`decode_mb_coeffs`, and the
//! macroblock loop in [`encoder`] mirrors `decode_frame`'s in-loop
//! reconstruction (it reuses the decoder's own prediction and inverse
//! transforms so the encoder's reference equals what the decoder builds).
//! [`transform`] holds the forward DCT / WHT and the quantiser.

#![forbid(unsafe_code)]

mod bool_encoder;
mod encoder;
mod header;
mod quant;
mod tokens;
mod transform;

pub use encoder::Vp8Encoder;
