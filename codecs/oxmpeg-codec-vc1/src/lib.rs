#![forbid(unsafe_code)]
//! VC-1 / WMV3 decoder, pure Rust (milestone M1: headers only).
//!
//! FFmpeg references: `libavcodec/vc1.c` (sequence/entry-point/frame
//! headers), `libavcodec/vc1dec.c` (frame dispatch, extradata),
//! `libavcodec/vc1_common.h` (profiles, start codes),
//! `libavcodec/vc1data.c` (quantizer / bfraction / aspect tables),
//! `libavcodec/unary.h` + `get_bits.h` (`get_unary`, `decode012`).
//! LGPL-2.1-or-later; no FFI, no bindgen.
//!
//! M1 scope: sequence header (Simple/Main/Complex + Advanced), entry
//! point, and the common part of the frame header up to the quantizer
//! fields. Pixel decoding (bitplanes, VLC/MB layer, IDCT, motion
//! compensation, loop filter) is not implemented yet - see
//! `VC1_M0.md` for the milestone plan. `WNV1` is a separate codec
//! (`wnv1dec.c`) and is out of scope here.

use inventory as _;
use oxmpeg_codec as _;
use oxmpeg_core as _;

pub mod bitreader;
pub mod decoder;
pub mod headers;
pub mod startcode;
pub mod tables;

pub use bitreader::BitReader;
pub use decoder::Vc1Decoder;
pub use headers::{
    EntryPoint, FrameCodingMode, FrameContext, FrameHeader, Profile, QuantMode, SequenceHeader,
    parse_entry_point, parse_extradata, parse_frame_header_adv, parse_frame_header_simple_main,
    parse_sequence_header, parse_wmv3_extradata, read_bfraction,
};
pub use startcode::{
    CODE_ENDOFSEQ, CODE_ENTRYPOINT, CODE_FIELD, CODE_FRAME, CODE_SEQHDR, CODE_SLICE, Segment,
    find_next_marker, split_markers, unescape_buffer,
};

#[cfg(test)]
mod tests;
