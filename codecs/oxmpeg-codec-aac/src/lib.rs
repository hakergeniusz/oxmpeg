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
//! windows and the 1024-sample IMDCT filterbank.  HE-AAC v1 (SBR) is
//! decoded with the 32-band QMF, envelope/noise decoding and HF adjustment
//! from `libavcodec/aacsbr_template.c`, and HE-AAC v2 (Parametric Stereo) is
//! decoded from `libavcodec/aacps.c` / `aacps_common.c` / `aacpsdsp_template.c`.
//!
//! See `README.md` for the port plan and the parity status.

pub mod adts;
mod bitreader;
mod decoder;
mod huffman;
mod ics;
pub mod imdct;
mod probe;
mod ps;
mod sbr;
mod sbr_tables;
mod spectral;
mod tables;
mod tns;
mod windows;

pub use decoder::AacDecoder;
pub use ics::AacProfile;

use oxmpeg_codec as _;
use oxmpeg_core as _;
