#![forbid(unsafe_code)]
//! # oxmpeg
//!
//! **AI-generated Rust rewrite of FFmpeg** — a pure-Rust multimedia framework
//! for decoding, encoding, demuxing, and muxing audio and video.
//!
//! No bindgen, no c2rust, no FFI. Licensed under LGPL-2.1-or-later (same as
//! FFmpeg). Verification target: bit-for-bit output parity with FFmpeg's FATE
//! test suite.
//!
//! ## Quick start
//!
//! ```no_run
//! use oxmpeg::{InputContext, CodecParameters, DecoderBuilder, Error};
//!
//! fn main() -> oxmpeg::Result<()> {
//!     let mut input = InputContext::open("video.mp4")?;
//!     let stream = &input.streams[0];
//!     let mut decoder = DecoderBuilder::new(stream.codec_params.clone()).open()?;
//!
//!     loop {
//!         match input.read_packet() {
//!             Ok(packet) => {
//!                 decoder.send_packet(Some(&packet))?;
//!                 while let Ok(frame) = decoder.receive_frame() {
//!                     // Process decoded frame...
//!                     let _ = frame;
//!                 }
//!             }
//!             Err(Error::Eof) => break,
//!             Err(e) => return Err(e),
//!         }
//!     }
//!     Ok(())
//! }
//! ```
//!
//! ## Feature flags
//!
//! Implementation crates are gated behind feature flags so you can slim the
//! binary by disabling unused codecs and formats.
//!
//! | Feature | Default | Description |
//! |---------|---------|-------------|
//! | `h264` | yes | H.264/AVC video decoder |
//! | `pcm` | yes | PCM audio codec |
//! | `wav` | yes | WAV format demuxer/muxer |
//! | `aiff` | no | AIFF/AIFF-C format demuxer/muxer |
//! | `caf` | no | Apple CAF format demuxer/muxer |
//! | `h264-format` | yes | H.264 Annex B raw bitstream demuxer |
//! | `mp4` | yes | MP4/MOV demuxer/muxer |
//! | `symphonia` | yes | Symphonia audio backend (AAC, FLAC, MP3, Vorbis, Opus, etc.) |
//!
//! AV1 decoding via rav1d is available by depending on `oxmpeg-rav1d` directly
//! (requires a git dependency — not yet on crates.io).
//!
//! ## Architecture
//!
//! The crate re-exports the public API from the oxmpeg workspace:
//!
//! - **oxmpeg-core** — fundamental types: [`Frame`], [`Packet`], [`Rational`],
//!   [`CodecId`], [`PixelFormat`], [`SampleFormat`], [`Error`]
//! - **oxmpeg-codec** — codec framework: [`Decoder`], [`Encoder`],
//!   [`DecoderBuilder`], registry functions
//! - **oxmpeg-format** — format framework: [`Demuxer`], [`Muxer`],
//!   [`InputContext`], [`OutputContext`]
//! - **oxmpeg-filter** — filter framework: [`Filter`], [`FilterDescriptor`]
//! - **oxmpeg-resample** — audio resampling: [`Resampler`]
//! - **oxmpeg-scale** — pixel format conversion: [`Converter`], [`convert_frame`]
//!
//! For the full API of each sub-crate, add the individual crate as a
//! dependency.
//!
//! Source: <https://github.com/hakergeniusz/oxmpeg> (a fork of
//! <https://github.com/sharifhsn/wedeo>)

// ---------------------------------------------------------------------------
// Ensure implementation crates are linked for inventory registration.
// ---------------------------------------------------------------------------

#[cfg(feature = "aac")]
use oxmpeg_codec_aac as _;
#[cfg(feature = "dvdsub")]
use oxmpeg_codec_dvdsub as _;
#[cfg(feature = "h264")]
use oxmpeg_codec_h264 as _;
#[cfg(feature = "pcm")]
use oxmpeg_codec_pcm as _;
#[cfg(feature = "png")]
use oxmpeg_codec_png as _;
#[cfg(feature = "wavpack")]
use oxmpeg_codec_wavpack as _;
#[cfg(feature = "aiff")]
use oxmpeg_format_aiff as _;
#[cfg(feature = "caf")]
use oxmpeg_format_caf as _;
#[cfg(feature = "h264-format")]
use oxmpeg_format_h264 as _;
#[cfg(feature = "mp4")]
use oxmpeg_format_mp4 as _;
#[cfg(feature = "png")]
use oxmpeg_format_png as _;
#[cfg(feature = "wav")]
use oxmpeg_format_wav as _;
#[cfg(feature = "wavpack")]
use oxmpeg_format_wv as _;
// Note: oxmpeg-rav1d (AV1) is not available through this facade because it
// depends on a git-only crate. Add oxmpeg-rav1d directly to use AV1 decoding.
#[cfg(feature = "full")]
use oxmpeg_codec_gif as _;
#[cfg(feature = "mjpeg")]
use oxmpeg_codec_mjpeg as _;
#[cfg(feature = "full")]
use oxmpeg_format_gif as _;
#[cfg(feature = "mjpeg")]
use oxmpeg_format_mjpeg_demux as _;
#[cfg(feature = "full")]
use oxmpeg_format_rawvideo as _;
#[cfg(feature = "symphonia")]
use oxmpeg_symphonia as _;

// ---------------------------------------------------------------------------
// Core types (oxmpeg-core)
// ---------------------------------------------------------------------------

pub use oxmpeg_core::{
    Buffer, ChannelLayout, ChromaLocation, CodecId, ColorPrimaries, ColorTransferCharacteristic,
    Error, Frame, FrameSideData, FrameSideDataType, MediaType, Metadata, NOPTS_VALUE, Packet,
    PixelFormat, Rational, Result, SampleFormat, TIME_BASE, TIME_BASE_Q,
};

// Submodule types that users commonly need.
pub use oxmpeg_core::frame::{
    AUDIO_MAX_PLANES, AudioFrameData, ColorRange, ColorSpace, FrameData, FrameFlags, FramePlane,
    PictureType, VIDEO_MAX_PLANES, VideoFrameData,
};
pub use oxmpeg_core::packet::{PacketFlags, PacketSideDataType};
pub use oxmpeg_core::rational::Rounding;

// ---------------------------------------------------------------------------
// Codec framework (oxmpeg-codec)
// ---------------------------------------------------------------------------

pub use oxmpeg_codec::CodecOptions;
pub use oxmpeg_codec::decoder::{CodecParameters, Decoder, DecoderBuilder, DecoderDescriptor};
pub use oxmpeg_codec::descriptor::{CodecCapabilities, CodecDescriptor, CodecProperties, Profile};
pub use oxmpeg_codec::encoder::{CodecFlags, Encoder, EncoderBuilder, EncoderDescriptor};
pub use oxmpeg_codec::registry::{
    DecoderFactory, EncoderFactory, decoders, encoders, find_decoder, find_decoder_by_name,
    find_encoder, find_encoder_by_name,
};

// ---------------------------------------------------------------------------
// Format framework (oxmpeg-format)
// ---------------------------------------------------------------------------

pub use oxmpeg_format::context::{InputContext, OutputContext};
pub use oxmpeg_format::demuxer::{
    Demuxer, DemuxerHeader, Discard, InputFormatDescriptor, InputFormatFlags,
    PROBE_SCORE_EXTENSION, PROBE_SCORE_MAX, ProbeData, SeekFlags, Stream,
};
pub use oxmpeg_format::muxer::{Muxer, OutputFormatDescriptor, OutputFormatFlags};
pub use oxmpeg_format::registry::{
    DemuxerFactory, MuxerFactory, demuxers, find_demuxer_by_name, find_muxer_by_name, muxers, probe,
};

// ---------------------------------------------------------------------------
// Filter framework (oxmpeg-filter)
// ---------------------------------------------------------------------------

pub use oxmpeg_filter::{
    Filter, FilterDescriptor, FilterFlags, FilterPadDescriptor, FilterPadDirection,
};

// ---------------------------------------------------------------------------
// Audio resampling (oxmpeg-resample)
// ---------------------------------------------------------------------------

pub use oxmpeg_resample::{Quality, Resampler};

// ---------------------------------------------------------------------------
// Video scaling (oxmpeg-scale)
// ---------------------------------------------------------------------------

pub use oxmpeg_scale::{Converter, convert_frame};
