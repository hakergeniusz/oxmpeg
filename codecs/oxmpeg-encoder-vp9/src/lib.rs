//! VP9 encoder for oxmpeg.
//!
//! M1 codes one intra keyframe as a single tile: superblocks use a 4x4
//! transform size, a searched DC/V/H/TM luma intra mode (DC for chroma) and a
//! quantised residual, partitioned exactly as the decoder's edge rules
//! require. The bitstream is written as
//! the exact inverse of `oxmpeg-codec-vp9`'s parser, which is the normative
//! reference here: [`bool_encoder`] mirrors `bool_decoder.rs`,
//! [`header`] mirrors `header.rs`, [`coeff`] mirrors `decode_coeffs_block`
//! and [`tile`] mirrors the keyframe path of `block.rs` (including its
//! above/left neighbour context updates). [`forward`] is the transpose of
//! the decoder's inverse transforms, and [`residual`] reconstructs in a
//! closed loop with the decoder's own prediction and inverse transform so the
//! encoder's reference equals what the decoder builds.

#![forbid(unsafe_code)]

mod bool_encoder;
mod coeff;
mod encoder;
mod forward;
mod header;
mod inter;
mod residual;
mod tile;

pub use encoder::Vp9Encoder;
