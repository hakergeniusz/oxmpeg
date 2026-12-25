#![forbid(unsafe_code)]
//! Native pure-Rust WavPack decoder.
//!
//! FFmpeg reference: `libavcodec/wavpack.c` (with `wavpack.h`,
//! `wavpackdata.c`, `get_bits.h` and `unary.h`).
//!
//! Integer PCM, hybrid (lossy) and floating-point blocks are decoded:
//! metadata sub-block parsing, decorrelation passes, the median-based
//! entropy decoder and the hybrid bitrate/error-limit model. DSD blocks are
//! decoded too (copy, fast and high modes) and exposed as packed U8 bytes:
//! one byte per sample and channel, interleaved, MSB-first, with the frame
//! sample rate equal to the DSD byte rate (1/8 of the bit rate). The
//! workspace has no DSD sample format, so U8 is the closest representation;
//! FFmpeg's deprecated DSD-to-PCM conversion is not implemented.

mod bitreader;
mod data;
mod decoder;

pub use decoder::WavpackDecoder;
