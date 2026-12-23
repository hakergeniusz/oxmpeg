#![forbid(unsafe_code)]
//! MPEG-2 video encoder for oxmpeg.
//!
//! FFmpeg reference: `libavcodec/mpeg12enc.c` (headers, macroblock and block
//! entropy coding) and the encode loop from `libavcodec/mpegvideo_enc.c`
//! (all LGPL-2.1-or-later).
//!
//! Scope: MPEG-2 elementary streams, `yuv420p`/`yuv422p`, frame pictures,
//! progressive sequence, I and P pictures, fixed quantiser or a simple CBR
//! feedback controller. See [`encoder`] for the full list.

mod bitwriter;
pub mod dct;
pub mod encoder;
pub mod me;
pub mod picture;
pub mod vlc_encode;

pub use encoder::{EncoderConfig, Mpeg12Encoder, SUPPORTED_PIXEL_FORMATS};
