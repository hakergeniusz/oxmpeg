#![forbid(unsafe_code)]
//! Native pure-Rust WavPack decoder.
//!
//! FFmpeg reference: `libavcodec/wavpack.c` (with `wavpack.h`,
//! `wavpackdata.c`, `get_bits.h` and `unary.h`).
//!
//! Lossless integer PCM is decoded bit-exactly: metadata sub-block parsing,
//! decorrelation passes and the median-based entropy decoder. Hybrid
//! (lossy) blocks, floating-point blocks and DSD blocks are reported as
//! unsupported.

mod bitreader;
mod data;
mod decoder;

pub use decoder::WavpackDecoder;
