#![forbid(unsafe_code)]
//! VC-1 / WMV3 decoder, pure Rust (headers, intra pictures, P pictures).
//!
//! FFmpeg references: `libavcodec/vc1.c` (sequence/entry-point/frame
//! headers, bitplanes), `libavcodec/vc1dec.c` (frame dispatch,
//! extradata), `libavcodec/vc1_common.h` (profiles, start codes),
//! `libavcodec/vc1data.c` (quantizer / bfraction / aspect tables),
//! `libavcodec/vc1_block.c` (intra/inter MB/block VLC decode),
//! `libavcodec/vc1_pred.c` (DC/MV prediction),
//! `libavcodec/vc1_mc.c` (motion compensation),
//! `libavcodec/vc1_loopfilter.c` (overlap smoothing, loop filter),
//! `libavcodec/vc1dsp.c` (8x8 integer transform, overlap, loop filter),
//! `libavcodec/unary.h` + `get_bits.h` (`get_unary`, `decode012`).
//! LGPL-2.1-or-later; no FFI, no bindgen.
//!
//! Scope: progressive I/BI pictures (Simple/Main with RES_FASTTX,
//! Advanced progressive) and progressive P pictures - bitplanes,
//! MB CBP/DC/AC VLC, DC/AC prediction, 8x8/8x4/4x8/4x4 inverse
//! transforms, overlap smoothing, the in-loop deblocking filter for
//! loop-filtered pictures, motion-vector prediction, 1MV/4MV motion
//! compensation (half-pel and VC-1 bicubic quarter-pel), intensity
//! compensation, and Advanced sliced pictures (FRAME + SLICE segments
//! with mid-picture header re-parses). B pictures, interlaced/field
//! pictures, intrax8 (x8_type) and the Simple/Main non-fasttx simple-IDCT
//! path are clean-unsupported (no frame produced) - see `VC1_M0.md`.
//! `WNV1` is a separate codec (`wnv1dec.c`) and is out of scope here.

use inventory as _;
use oxmpeg_codec as _;
use oxmpeg_core as _;

pub mod bitplane;
pub mod bitreader;
pub mod decoder;
pub mod dsp;
pub mod headers;
pub mod inter;
pub mod intertables;
pub mod intra;
pub mod mc;
pub mod startcode;
pub mod tables;
pub mod vlc;
pub mod vlctables;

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
