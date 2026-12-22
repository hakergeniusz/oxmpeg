#![forbid(unsafe_code)]
//! DVD/VobSub bitmap subtitle decoder (`dvdsub`), pure Rust.
//!
//! Ported from FFmpeg `libavcodec/dvdsubdec.c` (Fabrice Bellard,
//! LGPL-2.1-or-later), with the shared palette helper from
//! `libavcodec/dvdsub.c` and the VobSub index layout from
//! `libavformat/mpeg.c`. No FFI, no bindgen.
//!
//! # Scope
//!
//! - SPU packet parsing: 16-bit (DVD) and 32-bit (HD) offset headers,
//!   control sequences, palette/alpha/coordinates/pixel-data commands.
//! - 2-bit and 8-bit RLE pixel data, top/bottom field interleave.
//! - Palette from `palette:` extradata, the `palette` codec option or an
//!   `.IFO` file (`ifo_palette` option); otherwise a guessed grayscale ramp.
//! - Bounding-box crop for non-menu subtitles, menu (forced) detection and
//!   the `forced_subs_only` filter.
//! - VobSub `.idx` parsing (palette, canvas size, timestamps, filepos) to
//!   build decoder extradata.
//!
//! # Output
//!
//! The registered [`Decoder`](oxmpeg_codec::decoder::Decoder) emits one
//! RGBA video frame per subtitle rectangle (the rectangle itself, not the
//! full canvas); its position and display times are in frame metadata
//! ([`METADATA_X`], [`METADATA_Y`], [`METADATA_START_DISPLAY_TIME`],
//! [`METADATA_END_DISPLAY_TIME`], [`METADATA_FORCED`]) and
//! `frame.duration` is the display duration in the stream time base.
//! The same object also implements
//! [`SubtitleDecoder`](oxmpeg_codec::subtitle::SubtitleDecoder) for the structured
//! palette-indexed form.
//!
//! # Not wired
//!
//! The VobSub demuxer needs an MPEG-PS demuxer to cut SPU packets out of the
//! `.sub` companion file; the format layer has no MPEG-PS demuxer, so only
//! the index side is provided here ([`VobSubIndex`]).

pub mod bitreader;
mod colorspace;
pub mod decoder;
pub mod ifo;
pub mod spu;
pub mod vobsub;

pub use decoder::{
    DvdSubDecoder, METADATA_END_DISPLAY_TIME, METADATA_FORCED, METADATA_START_DISPLAY_TIME,
    METADATA_X, METADATA_Y,
};
pub use ifo::{parse_ifo_palette, parse_ifo_palette_bytes};
pub use spu::{
    SpuContext, SpuRect, SpuResult, SpuSubtitle, decode_spu, find_smallest_bounding_rectangle,
    parse_palette,
};
pub use vobsub::{VobSubEntry, VobSubIndex};

#[cfg(test)]
mod tests;
