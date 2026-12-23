#![forbid(unsafe_code)]
//! FFmpeg metadata text format (`ffmetadata`).
//!
//! Translated from FFmpeg's `libavformat/ffmetadec.c` and
//! `libavformat/ffmetaenc.c`. The format is a plain text file holding global
//! metadata, per-stream metadata and chapters:
//!
//! ```text
//! ;FFMETADATA1
//! title=My movie
//! [CHAPTER]
//! TIMEBASE=1/1000
//! START=0
//! END=1000
//! title=Opening
//! ```
//!
//! * The first line is `;FFMETADATA1` (the `;` makes it a comment to the
//!   demuxer, which only checks the `;FFMETADATA` probe string).
//! * `key=value` lines set a tag on the current section: the global metadata
//!   before any section, a stream after `[STREAM]`, a chapter after
//!   `[CHAPTER]`.
//! * Values escape `\`, `#`, `;`, `=` and newlines with a backslash.
//! * Lines starting with `;` or `#` are comments.
//! * A chapter carries `TIMEBASE=num/den` (default `1/1000000000`),
//!   `START=` and `END=` timestamps followed by tag lines such as `title=`.
//!
//! The demuxer emits no packets: everything is read in
//! [`read_header`](oxmpeg_format::demuxer::Demuxer::read_header) and
//! `read_packet()` returns EOF immediately. The muxer writes no packets either;
//! it emits the text in the header and trailer, taking global metadata from
//! [`Muxer::set_metadata`], stream metadata from the streams passed to
//! [`Muxer::write_header`] and chapters from [`Muxer::set_chapters`].

mod demux;
mod mux;

pub use demux::FfMetadataDemuxer;
pub use mux::FfMetadataMuxer;

/// Start of the file header (`ID_STRING` in ffmeta.h). The probe matches this
/// prefix; the muxer appends the version digit.
pub const ID_STRING: &[u8] = b";FFMETADATA";
/// Chapter section marker (`ID_CHAPTER`).
pub const ID_CHAPTER: &[u8] = b"[CHAPTER]";
/// Stream section marker (`ID_STREAM`).
pub const ID_STREAM: &[u8] = b"[STREAM]";
