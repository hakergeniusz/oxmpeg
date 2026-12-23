//! VP8 encoder for oxmpeg.
//!
//! Keyframes are intra 16x16 blocks with DC prediction for luma and chroma.
//! Interframes (P-frames) predict each macroblock from LAST, GOLDEN or ALTREF
//! with a 16x16 MV partition (ZEROMV / NEARMV / NEWMV, full-pel + half-pel
//! search) and code the residual with the default token probabilities.
//! GOLDEN/ALTREF slots are refreshed periodically and the per-MB reference is
//! signalled with the LAST/GOLDEN tree. The bitstream is written as the exact
//! inverse of `oxmpeg-codec-vp8`'s parser, which is the normative reference
//! here: `bool_encoder` mirrors `bool_decoder.rs`, `header` mirrors
//! `header.rs`, `tokens` mirrors `decode_block_coeffs`/`decode_mb_coeffs`, `me`
//! performs motion estimation, and the macroblock loop in `encoder` mirrors
//! `decode_frame`'s in-loop reconstruction (it reuses the decoder's own
//! prediction, motion compensation and inverse transforms so the encoder's
//! reference equals what the decoder builds). `transform` holds the forward
//! DCT / WHT and the quantiser.

#![forbid(unsafe_code)]

mod bool_encoder;
mod encoder;
mod header;
mod me;
mod quant;
mod tokens;
mod transform;

pub use encoder::Vp8Encoder;
