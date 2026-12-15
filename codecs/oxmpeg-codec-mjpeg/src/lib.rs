#![forbid(unsafe_code)]
//! MJPEG / JPEG baseline sequential DCT Huffman decoder.
//!
//! Pure-Rust translation of FFmpeg's MJPEG decoder
//! (`libavcodec/mjpegdec.c`, `mjpegdec_common.c`, `jpegtabs.h` and
//! `simple_idct_template.c`). No FFI, no bindgen. LGPL-2.1-or-later.
//!
//! Milestone M1 scope: 8-bit SOF0/SOF1 (baseline and extended sequential
//! DCT, Huffman), grayscale and 3-component YUV (4:4:4, 4:2:2, 4:2:0,
//! 4:1:1, 4:4:0, 4:1:0 by generic power-of-two sampling checks),
//! interleaved and non-interleaved scans, and restart markers
//! (DRI/RSTn). Progressive (SOF2), lossless (SOF3), arithmetic coding,
//! 12-bit samples, CMYK/YUVA and RGB component IDs are not supported
//! yet and are rejected with an error.

pub mod decoder;
pub mod huffman;
pub mod idct;
pub mod tables;

pub use decoder::{MjpegDecoder, probe_frame_params};
