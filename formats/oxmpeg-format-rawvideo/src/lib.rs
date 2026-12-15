#![forbid(unsafe_code)]
//! Raw video (`rawvideo`) format for oxmpeg.
//!
//! A raw video stream is headerless: it is a sequence of frames in a
//! configured pixel format, each stored tightly packed (planes back to back,
//! no row padding). The demuxer, translated from FFmpeg's
//! libavformat/rawvideodec.c, therefore takes its stream parameters from
//! options:
//!
//! - `pixel_format` (alias `pix_fmt`): FFmpeg pixel format name, default
//!   `yuv420p`
//! - `video_size` (alias `s`): `WxH` frame size, required
//! - `framerate` (alias `r`): frame rate as `N`, `N/D` or `N.N`, default
//!   `25`
//!
//! Each packet holds exactly one frame, with `pts` in frame units. The
//! muxer, translated from FFmpeg's rawenc.c `ff_rawvideo_muxer`, writes
//! packet payloads unchanged.
//!
//! Both the demuxer and the muxer register through `inventory`, so a binary
//! must link this crate to see the `rawvideo` format.

pub mod demuxer;
pub mod layout;
pub mod muxer;

pub use demuxer::{
    DEFAULT_FRAMERATE, DEFAULT_PIXEL_FORMAT, RawVideoDemuxer, RawVideoDemuxerFactory,
    parse_framerate, parse_video_size,
};
pub use layout::{PlaneLayout, frame_planes, frame_size, plane_layouts};
pub use muxer::{RawVideoMuxer, RawVideoMuxerFactory};
