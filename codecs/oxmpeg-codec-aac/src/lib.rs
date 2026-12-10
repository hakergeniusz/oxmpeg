#![forbid(unsafe_code)]
//! Native pure-Rust AAC-LC decoder.
//!
//! FFmpeg reference: `libavcodec/aac/aacdec.c`, `aacdec_dsp_template.c`,
//! `aacdec_proc_template.c`, `libavcodec/aactab.c`, `libavcodec/kbdwin.c` and
//! `libavcodec/adts_header.c`.
//!
//! Scope: MPEG-4 AAC Low Complexity (object type 2), ADTS or raw access
//! units, mono/stereo, with SCE/CPE/LFE/PCE/DSE/FIL parsing, section data,
//! scalefactors, pulse, TNS, mid/side and intensity stereo, long/short
//! windows and the 1024-sample IMDCT filterbank.  SBR/PS (HE-AAC) are
//! parsed only enough to be skipped.
//!
//! See `README.md` for the port plan and the parity status.

pub mod adts;
mod bitreader;
mod decoder;
mod huffman;
mod ics;
mod imdct;
mod spectral;
mod tables;
mod tns;
mod windows;

pub use decoder::AacDecoder;
pub use ics::AacProfile;

use oxmpeg_codec as _;
use oxmpeg_core as _;
