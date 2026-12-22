#![forbid(unsafe_code)]
//! Native WavPack container demuxer and muxer.
//!
//! FFmpeg reference: `libavformat/wvdec.c` and `libavformat/wvenc.c` (with
//! `wv.c`/`wv.h` for the block header and `apetag.c` for the trailing APE
//! tag).

mod demux;
mod mux;

pub use demux::{WvDemuxer, WvHeader, parse_header};
pub use mux::WvMuxer;
