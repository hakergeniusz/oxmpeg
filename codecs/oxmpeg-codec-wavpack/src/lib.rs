#![forbid(unsafe_code)]
//! Native pure-Rust WavPack decoder.
//!
//! FFmpeg reference: `libavcodec/wavpack.c` (with `wavpack.h`,
//! `wavpackdata.c`, `get_bits.h` and `unary.h`).
//!
//! Integer PCM, hybrid (lossy) and floating-point blocks are decoded:
//! metadata sub-block parsing, decorrelation passes, the median-based
//! entropy decoder and the hybrid bitrate/error-limit model. DSD blocks are
//! reported as unsupported.

mod bitreader;
mod data;
mod decoder;

pub use decoder::WavpackDecoder;
