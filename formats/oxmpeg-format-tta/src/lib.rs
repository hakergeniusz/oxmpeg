#![forbid(unsafe_code)]
//! TTA (True Audio) demuxer.
//!
//! FFmpeg reference: `libavformat/tta.c`. The container is a 22-byte `TTA1`
//! header followed by a seek table (one 32-bit frame size per frame plus a
//! CRC) and then the raw TTA frames.

mod demux;
