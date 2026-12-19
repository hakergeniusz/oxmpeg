//! AV1 encoder for oxmpeg.
//!
//! M1 writes one intra keyframe as a single tile of one 64x64 superblock:
//! `PARTITION_NONE`, `skip = 1`, DC prediction for luma and chroma and lossless
//! quantisation (`base_q_idx = 0`), so a decoder reconstructs a uniform
//! mid-grey frame without reading any residual. Every header field is written
//! explicitly by [`obu`] in the order the AV1 specification reads it, and the
//! tile symbols in [`tile`] follow the decoder order of dav1d's `decode_sb` /
//! `decode_b`. [`symbol`] is the exact inverse of the specification's symbol
//! decoder (section 8.2), which is also what `oxmpeg-rav1d` decodes with.
//!
//! What M1 does not do yet: source pixels are not coded (no residual, every
//! block is DC), only frames up to one superblock are supported, and there is
//! no rate control, loop filter, CDEF or multi-tile support.

#![forbid(unsafe_code)]

mod bit_writer;
mod cdf;
mod cdf_coef;
mod coef;
#[cfg(test)]
mod coef_ref;
mod dct;
mod encoder;
mod obu;
mod symbol;
mod tile;

pub use encoder::Av1Encoder;
