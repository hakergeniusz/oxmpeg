#![forbid(unsafe_code)]
//! Native WavPack container demuxer.
//!
//! FFmpeg reference: `libavformat/wvdec.c` (with `wv.c`/`wv.h` for the
//! block header and `apetag.c` for locating the trailing APE tag).

mod demux;

pub use demux::{WvDemuxer, WvHeader, parse_header};
