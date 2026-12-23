//! AV1 encoder for oxmpeg.
//!
//! M1 started with one intra keyframe as a single tile of one 64x64 superblock:
//! `PARTITION_NONE`, `skip = 1`, DC prediction for luma and chroma and lossless
//! quantisation (`base_q_idx = 0`), so a decoder reconstructs a uniform
//! mid-grey frame without reading any residual.
//!
//! M3 writes one intra keyframe as a single tile covering the whole frame:
//! 64x64 superblocks in raster order, each recursively partitioned down to
//! 8x8 leaves (`PARTITION_SPLIT` at 64/32/16, `PARTITION_NONE` at 8x8), and
//! every leaf is `skip = 1` with DC prediction for luma and chroma, under
//! lossless quantisation (`base_q_idx = 0`). A decoder therefore reconstructs
//! a uniform mid-grey frame without reading any residual. CDF adaptation is
//! enabled and the encoder keeps the shared per-tile CDF state in sync with
//! the decoder across every block and superblock. Every header field is
//! written explicitly by [`obu`] in the order the AV1 specification reads it,
//! and the tile symbols in [`tile`] follow the decoder order of dav1d's
//! `decode_sb` / `decode_b`. [`symbol`] is the exact inverse of the
//! specification's symbol decoder (section 8.2), which is also what
//! `oxmpeg-rav1d` decodes with.
//!
//! What M3 does not do yet: source pixels are not coded (no residual or
//! coefficient syntax, every block is DC), and there is no rate control, loop
//! filter, CDEF, restoration, multi-tile or inter-frame support.

#![forbid(unsafe_code)]

mod bit_writer;
mod cdf;
mod encoder;
mod obu;
mod symbol;
mod tile;

pub use encoder::Av1Encoder;
