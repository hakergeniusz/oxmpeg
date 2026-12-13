//! VP9 encoder for oxmpeg.
//!
//! M0 codes one intra keyframe as a single tile: every 64x64 superblock is
//! PARTITION_NONE, predicted with the DC intra mode and coded without any
//! residual (skip). The bitstream is written as the exact inverse of
//! `oxmpeg-codec-vp9`'s parser, which is the normative reference here:
//! [`bool_encoder`] mirrors `bool_decoder.rs`, [`header`] mirrors
//! `header.rs`, and [`tile`] mirrors the keyframe path of `block.rs`
//! (including its above/left neighbour context updates).

#![forbid(unsafe_code)]

mod bool_encoder;
mod encoder;
mod header;
mod tile;

pub use encoder::Vp9Encoder;
