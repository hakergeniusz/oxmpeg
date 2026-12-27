#![forbid(unsafe_code)]
//! Ogg container demuxer and muxer for oxmpeg.
//!
//! FFmpeg reference: `libavformat/ogg/demuxer.c`, `libavformat/oggenc.c` and
//! the codec mappings in `libavformat/ogg/mapping/{vorbis,opus,theora,flac,ogm,speex}.c`.
//!
//! Implements page parsing (capture pattern, CRC validation, segment tables),
//! packet assembly across pages, stream identification, codec header parsing
//! (Vorbis, Opus, Theora, FLAC, Ogm, Speex) and granule-to-timestamp
//! conversion.
//!
//! The muxer writes Vorbis, Opus, FLAC, Speex and Theora streams: Xiph (or the
//! RFC 5334 FLAC mapping) headers from extradata, BOS/EOS page flags,
//! per-stream serials and sequence numbers, sample-based (Theora:
//! keyframe-shifted) granule positions and validated page CRCs.

pub mod crc;
mod demuxer;
mod mapping;
mod muxer;
#[cfg(test)]
mod muxer_tests;
mod page;
#[cfg(test)]
mod tests;
mod vorbis_parser;

pub use demuxer::OggDemuxer;
pub(crate) use vorbis_parser::BitReader;

use oxmpeg_format::registry::{DemuxerFactory, MuxerFactory};

inventory::submit!(&crate::demuxer::OggDemuxerFactory as &dyn DemuxerFactory);
inventory::submit!(&crate::muxer::OggMuxerFactory as &dyn MuxerFactory);
inventory::submit!(&crate::muxer::OggSpeexMuxerFactory as &dyn MuxerFactory);
