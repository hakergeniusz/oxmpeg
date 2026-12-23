#![forbid(unsafe_code)]
// Theora video codec for oxmpeg.
//
// Pure-Rust translation of the Theora/VP3 decoder in FFmpeg's
// libavcodec/vp3.c and libavcodec/vp3dsp.c. No FFI, no bindgen.
// LGPL-2.1-or-later, same as FFmpeg.
//
// Scope of the current milestone: header parsing (identification, comment
// and setup) and the keyframe intra path. Inter frames are detected and
// reported as unsupported instead of being decoded incorrectly.

// Constant names mirror FFmpeg's C macro identifiers to keep a direct
// correspondence with the reference source.
#![allow(non_upper_case_globals)]

pub mod bitreader;
pub mod decoder;
pub mod header;
pub mod huffman;
pub mod idct;
pub mod loopfilter;
pub mod tables;

pub use decoder::TheoraDecoder;
