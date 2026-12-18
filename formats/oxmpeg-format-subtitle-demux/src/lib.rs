#![forbid(unsafe_code)]
//! Raw subtitle demuxers: SubRip (SRT), WebVTT and ASS/SSA.
//!
//! Translated from FFmpeg's `libavformat/srtdec.c`,
//! `libavformat/webvttdec.c` and `libavformat/assdec.c`, with the shared text
//! reader and subtitle queue from `libavformat/subtitles.c`.
//!
//! Text subtitle files are small, so each demuxer parses the whole input in
//! `read_header()`: it fills an in-memory queue with one packet per subtitle
//! event and serves them from `read_packet()`. Stream time bases follow
//! FFmpeg: milliseconds for SubRip and WebVTT (`avpriv_set_pts_info(st, 64,
//! 1, 1000)`) and centiseconds for ASS (`avpriv_set_pts_info(st, 64, 1,
//! 100)`).
//!
//! Every demuxer registers itself through `inventory`; link the crate (or
//! reference it as `_`) to get the `srt`, `webvtt` and `ass` input formats.

mod ass;
mod queue;
mod srt;
mod text;
mod webvtt;

pub use ass::AssDemuxer;
pub use srt::SrtDemuxer;
pub use webvtt::WebVttDemuxer;

use oxmpeg_core::rational::Rational;

/// Time base of the SubRip and WebVTT demuxers: milliseconds.
pub const MS_TIME_BASE: Rational = Rational::new(1, 1000);

/// Time base of the ASS demuxer: centiseconds.
pub const CS_TIME_BASE: Rational = Rational::new(1, 100);
