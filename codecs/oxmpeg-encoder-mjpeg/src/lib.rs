//! MJPEG/JPEG encoder for oxmpeg.
//!
//! Baseline DCT JPEG, one complete still per frame: SOI, JFIF APP0, DQT,
//! SOF0, DHT, SOS, entropy-coded MCUs and EOI. Reference:
//! FFmpeg `libavcodec/mjpegenc.c`, `libavcodec/mjpegenc_common.c`,
//! `libavcodec/jpegquanttables.c` and `libavcodec/jpegtabs.h`
//! (all LGPL-2.1-or-later).
//!
//! Scope (M1):
//! - Pixel formats: `yuv420p`, `yuv422p`, `yuv444p` (and their full-range
//!   `yuvj*` counterparts, coded as-is) plus `gray8`. Odd dimensions are
//!   handled by edge replication into the final MCU.
//! - Huffman: per-image optimised tables by default. Encoding is
//!   two-pass: all blocks are quantised, DC/AC symbol frequencies are
//!   counted, and minimum-cost length-limited (16-bit) canonical codes
//!   are built per table (package-merge, with a dropped dummy symbol so
//!   no codeword is all 1 bits) and emitted in the DHT segment. The
//!   standard Annex K tables remain selectable (`huffman=standard`)
//!   for A/B comparison; a table is only replaced by its optimised
//!   version when the exact emitted size (scan bits + DHT bytes) does
//!   not grow. Only entropy coding changes: quantised coefficients and
//!   decoded pixels are identical under both modes.
//! - Quality: see [`resolve_quality`] (`quality` 1..=100 primary, FFmpeg
//!   qscale 1..=31 via `q:v`/`qscale`/`qp`/`crf` as fallback, default 95).
//! - No progressive mode, lossless mode, restart markers or rate control:
//!   bitrate settings are ignored and each frame uses one fixed quality.
//!
//! Registered as the `mjpeg` encoder (FFmpeg's canonical name; the same
//! encoder serves still JPEG output in FFmpeg, there is no separate
//! `jpeg` encoder there either).

#![forbid(unsafe_code)]

mod bitwriter;
mod dct;
mod encoder;
mod huffman;
mod tables;

pub use dct::{fdct, quantize};
pub use encoder::{
    DEFAULT_QUALITY, HuffmanMode, MjpegEncoder, SUPPORTED_PIXEL_FORMATS, encode_still,
    encode_still_with_huffman, resolve_huffman_mode, resolve_quality,
};
pub use huffman::{BuiltTable, MAX_CODE_LENGTH, build_optimal_table};
pub use tables::{
    HuffTable, STD_CHROMINANCE_QUANT, STD_LUMINANCE_QUANT, ZIGZAG, scaled_quant_table,
};
