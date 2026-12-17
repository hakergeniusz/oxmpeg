#![forbid(unsafe_code)]
//! DVB subtitle decoder (ETSI EN 300 743), pure Rust.
//!
//! Translated from FFmpeg `libavcodec/dvbsubdec.c` (LGPL-2.1-or-later): no
//! FFI, no bindgen, no C. The decoder turns PES payloads of subtitling
//! segments into RGBA frames carried by the oxmpeg `Decoder` trait.
//!
//! Coverage:
//! - page composition (page state machine, display list, page timeout)
//! - region composition (2/4/8-bit depths, fill, background colour,
//!   object placement, 12-bit positions)
//! - CLUT definition (full-range and 6-bit packed YCbCr+T entries,
//!   per-depth tables, version gating) with FFmpeg's CCIR 601 conversion
//! - object data with 2/4/8-bit pixel strings, run-length coding, the
//!   `0xF0` line marker, map-table overrides and the non-modifying colour
//!   flag
//! - display definition (raster size and display window origin)
//! - FFmpeg's computed default palette for regions without a CLUT
//!
//! Not implemented (same status as FFmpeg): character-coded and
//! progressive objects, which are reported as unsupported errors.
//!
//! See `decoder.rs` for the packet contract and output shape.

use inventory as _;
use oxmpeg_codec as _;
use oxmpeg_core as _;

pub mod decoder;
pub mod segments;

pub use decoder::{BitmapRect, DvbSubDecoder};
pub use segments::{
    Clut, ClutEntry, DisplayDefinition, MAX_DIMENSION, MAX_REGION_PIXELS, ObjectData,
    PageComposition, PixelDataBlock, RegionComposition, RegionObjectRef, RegionPlacement, SEG_CLUT,
    SEG_DISPLAY_DEFINITION, SEG_END_DISPLAY, SEG_OBJECT, SEG_PAGE, SEG_REGION, default_clut,
    parse_clut_segment, parse_display_definition_segment, parse_object_segment, parse_page_segment,
    parse_region_segment, rgba, ycbcr_to_rgba,
};

#[cfg(test)]
mod tests;
