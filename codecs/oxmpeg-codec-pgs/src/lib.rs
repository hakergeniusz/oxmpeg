#![forbid(unsafe_code)]
//! HDMV PGS subtitle decoder, pure Rust.
//!
//! Translated from FFmpeg `libavcodec/pgssubdec.c` and the CCIR
//! YUV-to-RGB macros in `libavutil/colorspace.h` (LGPL-2.1-or-later;
//! no FFI, no bindgen). FFmpeg emits per-object pal8 rectangles plus a
//! 256-entry palette; this decoder composites those rectangles
//! source-over onto a transparent RGBA canvas of the PCS size, which
//! is the shape oxmpeg's `Decoder` trait (returning `Frame`s) and the
//! existing `oxideav-sub-image` adapter use. Palette math, RLE quirks,
//! epoch caching, ODS fragmentation and error tolerance follow
//! pgssubdec.c; see `decoder.rs` for the exact contract and the
//! documented divergences (PG-framed `.sup` packets accepted, canvas
//! dimension cap, truncated palette entries rejected).

use inventory as _;
use oxmpeg_codec as _;
use oxmpeg_core as _;

pub mod decoder;
pub mod segments;

pub use decoder::PgsDecoder;
pub use segments::{
    CropRect, MAX_DIMENSION, MAX_EPOCH_OBJECTS, MAX_EPOCH_PALETTES, MAX_OBJECT_REFS, ObjectRef,
    Presentation, SEG_DISPLAY, SEG_OBJECT, SEG_PALETTE, SEG_PRESENTATION, SEG_WINDOW,
    WindowDefinition, decode_rle, parse_palette_segment, parse_presentation, parse_window_segment,
    ycbcr_to_rgba,
};

#[cfg(test)]
mod tests;
