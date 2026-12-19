//! AV1 encoder for oxmpeg.
//!
//! M4 writes one intra keyframe as a single tile covering the whole frame:
//! 64x64 superblocks in raster order, a partition tree down to 16x16 leaves
//! (8x8 prediction-only leaves at frame edges), per-leaf intra mode selection
//! among DC/V/H/SMOOTH/PAETH with the specification's above/left mode
//! contexts, and a coded 16x16 luma residual per leaf at `base_q_idx = 20`.
//! Every header field is written explicitly by [`obu`] in the order the AV1
//! specification reads it, and the tile symbols in [`tile`] follow the
//! decoder order of dav1d's `decode_sb` / `decode_b` / `read_coef_blocks`.
//! [`symbol`] is the exact inverse of the specification's symbol decoder
//! (section 8.2), which is also what `oxmpeg-rav1d` decodes with.
//!
//! What M4 does not do yet: chroma residuals are all-skip, there is no rate
//! control, loop filter, CDEF, restoration, multi-tile or inter-frame
//! support, and CDF adaptation is disabled (every symbol uses the default
//! CDFs).

#![forbid(unsafe_code)]

mod bit_writer;
mod cdf;
mod cdf_coef;
mod coef;
mod dct;
mod encoder;
mod ipred;
mod itx;
mod obu;
mod symbol;
mod tile;

pub use encoder::Av1Encoder;
