#![forbid(unsafe_code)]
//! Native pure-Rust Speex decoder.
//!
//! FFmpeg reference: `libavcodec/speexdec.c` (with `speexdata.h`), itself a
//! port of the Xiph Speex reference decoder.
//!
//! Implements the full decoder: LSP dequantization and interpolation, LPC
//! conversion and synthesis, sub-frame pitch/innovation excitation, the
//! vocoder and comfort-noise sub-modes, in-band stereo, and the QMF
//! synthesis used to combine narrowband and wideband layers.

mod bitreader;
mod bitwriter;
mod decoder;
mod encoder;
mod tables;

pub use decoder::SpeexDecoder;
pub use encoder::SpeexEncoder;

use oxmpeg_codec as _;
use oxmpeg_core as _;
