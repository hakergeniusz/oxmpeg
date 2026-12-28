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
//! Every implementation crate in the workspace is an optional dependency
//! behind its own feature, so you can slim the binary by disabling unused
//! codecs, formats and filters. `default` keeps the common playback set and
//! `full` enables everything the facade can link.
//!
//! | Features | Description |
//! |----------|-------------|
//! | `h264`, `h264-encoder`, `h264-rusty` | H.264 decoder, native encoder, rusty_h264 encoder adapter |
//! | `aac`, `aac-encoder`, `aac-oxideav` | AAC decoder, native encoder, oxideav AAC adapter |
//! | `hevc`, `hevc-encoder`, `h265-oxideav` | HEVC decoder, intra encoder, oxideav HEVC adapter |
//! | `vp8`, `vp8-encoder` | VP8 decoder and encoder |
//! | `vp9`, `vp9-encoder` | VP9 decoder and encoder |
//! | `mjpeg`, `mjpeg-encoder` | MJPEG decoder + demuxer, MJPEG encoder |
//! | `webp`, `png`, `jpegxl` | WebP, PNG and JPEG XL codecs (with their demuxers/muxers) |
//! | `vc1`, `mpegvideo`, `mpeg12`, `flac-native`, `dvdsub`, `movtext` | VC-1, MPEG-1/2 video, MPEG-4 video, native FLAC, DVD subtitles, mov_text |
//! | `ac3-oxideav`, `prores-oxideav`, `mpeg4-oxideav`, `ffv1-oxideav` | oxideav AC-3, ProRes, MPEG-4 Part 2 and FFV1 adapters |
//! | `vorbis-enc`, `opus-enc` | Vorbis and Opus encoder adapters |
//! | `subtitle-oxideav`, `ass-oxideav`, `sub-image-oxideav` | Text, ASS/SSA and bitmap subtitle adapters |
//! | `symphonia`, `rav1e` | Symphonia audio backend, rav1e AV1 encoder |
//! | `pcm`, `mp2-encoder` | PCM audio codec, MP2 encoder |
//! | `wav`, `aiff`, `caf`, `flac`, `h264-format`, `hevc-format`, `mp4`, `mxf` | WAV, AIFF, CAF, FLAC, H.264 Annex B, HEVC, MP4/MOV and MXF containers |
//! | `ivf`, `ivf-mux`, `webm`, `ogg` | IVF demuxer/muxer, WebM and Ogg containers |
//! | `adts`, `adts-mux`, `ac3`, `mp3-mux`, `mp2-mux`, `mp3-demux` | ADTS, raw AC-3, MP3/MP2 muxers and MP3 demuxer |
//! | `subtitle-mux`, `subtitle-demux` | Raw subtitle muxers and demuxers |
//! | `flv-demux`, `flv-mux`, `avi-demux`, `avi-mux`, `mpegts-demux`, `mpegts-mux`, `matroska-mux`, `rawvideo` | FLV, AVI, MPEG-TS, Matroska and raw video containers |
//! | `filter-graph`, `filter-copy`, `filter-format`, `filter-crop`, `filter-hflip`, `filter-vflip`, `filter-pad`, `filter-transpose`, `filter-fps`, `filter-scale` | Filter implementations |
//! | `bsf-aac-adtstoasc`, `bsf-extract-extradata`, `bsf-h264-mp4toannexb`, `bsf-hevc-mp4toannexb`, `bsf-vp9-superframe`, `bsf-vp9-superframe-split` | Bitstream filters |
//! | `nvcodec`, `vkvideo` | NVDEC and Vulkan video adapters (the adapter's hardware backend stays opt-in) |
//! | `full` | Every feature above |
//!
//! `default` = `h264`, `pcm`, `wav`, `h264-format`, `mp4`, `symphonia`, `png`.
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
// Every optional dependency has exactly one facade feature; the matching
// `use ... as _;` keeps the crate in the final link so its inventory
// registrations survive.
// ---------------------------------------------------------------------------

// Codecs and encoders.
#[cfg(feature = "aac-oxideav")]
use oxmpeg_aac_oxideav as _;
#[cfg(feature = "aac")]
use oxmpeg_codec_aac as _;
#[cfg(feature = "bmp")]
use oxmpeg_codec_bmp as _;
#[cfg(feature = "h264")]
use oxmpeg_codec_h264 as _;
#[cfg(feature = "hevc")]
use oxmpeg_codec_hevc as _;
#[cfg(feature = "hevc")]
use oxmpeg_codec_hevc_cabac as _;
#[cfg(feature = "hevc")]
use oxmpeg_codec_hevc_dsp as _;
#[cfg(feature = "hevc")]
use oxmpeg_codec_hevc_ps as _;
#[cfg(feature = "hevc")]
use oxmpeg_codec_hevc_refs as _;
#[cfg(feature = "pcm")]
use oxmpeg_codec_pcm as _;
#[cfg(feature = "speex")]
use oxmpeg_codec_speex as _;
#[cfg(feature = "tiff")]
use oxmpeg_codec_tiff as _;
#[cfg(feature = "vp8")]
use oxmpeg_codec_vp8 as _;
#[cfg(feature = "aac-encoder")]
use oxmpeg_encoder_aac as _;
#[cfg(feature = "h264-encoder")]
use oxmpeg_encoder_h264 as _;
#[cfg(feature = "hevc-encoder")]
use oxmpeg_encoder_hevc as _;
#[cfg(feature = "mp2-encoder")]
use oxmpeg_encoder_mp2 as _;
#[cfg(feature = "concat")]
use oxmpeg_format_concat as _;
#[cfg(feature = "h264-rusty")]
use oxmpeg_h264_rusty as _;
#[cfg(feature = "h265-oxideav")]
use oxmpeg_h265_oxideav as _;
// These encoder crates set a custom `[lib] name`, so the extern crate name
// differs from the package name.
#[cfg(feature = "mjpeg-encoder")]
use mjpeg_native as _;
#[cfg(feature = "ac3-oxideav")]
use oxmpeg_ac3_oxideav as _;
#[cfg(feature = "ass-oxideav")]
use oxmpeg_ass_oxideav as _;
#[cfg(feature = "dvdsub")]
use oxmpeg_codec_dvdsub as _;
#[cfg(feature = "flac-native")]
use oxmpeg_codec_flac_native as _;
#[cfg(feature = "full")]
use oxmpeg_codec_gif as _;
#[cfg(feature = "jpegxl")]
use oxmpeg_codec_jpegxl as _;
#[cfg(feature = "mjpeg")]
use oxmpeg_codec_mjpeg as _;
#[cfg(feature = "movtext")]
use oxmpeg_codec_movtext as _;
#[cfg(feature = "mpeg12")]
use oxmpeg_codec_mpeg12 as _;
#[cfg(feature = "mpegvideo")]
use oxmpeg_codec_mpegvideo as _;
#[cfg(feature = "png")]
use oxmpeg_codec_png as _;
#[cfg(feature = "theora")]
use oxmpeg_codec_theora as _;
#[cfg(feature = "tta")]
use oxmpeg_codec_tta as _;
#[cfg(feature = "vc1")]
use oxmpeg_codec_vc1 as _;
#[cfg(feature = "vp9")]
use oxmpeg_codec_vp9 as _;
#[cfg(feature = "wavpack")]
use oxmpeg_codec_wavpack as _;
#[cfg(feature = "webp")]
use oxmpeg_codec_webp as _;
#[cfg(feature = "ffv1-oxideav")]
use oxmpeg_ffv1_oxideav as _;
#[cfg(feature = "au")]
use oxmpeg_format_au as _;
#[cfg(feature = "full")]
use oxmpeg_format_mpegps as _;
#[cfg(feature = "tiff")]
use oxmpeg_format_tiff as _;
#[cfg(feature = "tta")]
use oxmpeg_format_tta as _;
#[cfg(feature = "voc")]
use oxmpeg_format_voc as _;
#[cfg(feature = "wavpack")]
use oxmpeg_format_wv as _;
#[cfg(feature = "mpeg4-oxideav")]
use oxmpeg_mpeg4_oxideav as _;
#[cfg(feature = "opus-enc")]
use oxmpeg_opus_enc as _;
#[cfg(feature = "prores-oxideav")]
use oxmpeg_prores_oxideav as _;
#[cfg(feature = "sub-image-oxideav")]
use oxmpeg_sub_image_oxideav as _;
#[cfg(feature = "subtitle-oxideav")]
use oxmpeg_subtitle_oxideav as _;
#[cfg(feature = "vorbis-enc")]
use oxmpeg_vorbis_enc as _;
#[cfg(feature = "vp8-encoder")]
use vp8_native as _;
#[cfg(feature = "vp9-encoder")]
use vp9_native as _;

// Framework adapters.
#[cfg(feature = "rav1e")]
use oxmpeg_rav1e as _;
#[cfg(feature = "symphonia")]
use oxmpeg_symphonia as _;
// Note: oxmpeg-rav1d (AV1) is not available through this facade because it
// depends on a git-only crate. Add oxmpeg-rav1d directly to use AV1 decoding.

// Bitstream filters.
#[cfg(feature = "bsf-aac-adtstoasc")]
use oxmpeg_bsf_aac_adtstoasc as _;
#[cfg(feature = "bsf-av1-metadata")]
use oxmpeg_bsf_av1_metadata as _;
#[cfg(feature = "bsf-extract-extradata")]
use oxmpeg_bsf_extract_extradata as _;
#[cfg(feature = "bsf-h264-mp4toannexb")]
use oxmpeg_bsf_h264_mp4toannexb as _;
#[cfg(feature = "bsf-hevc-mp4toannexb")]
use oxmpeg_bsf_hevc_mp4toannexb as _;
#[cfg(feature = "bsf-vp9-superframe")]
use oxmpeg_bsf_vp9_superframe as _;
#[cfg(feature = "bsf-vp9-superframe-split")]
use oxmpeg_bsf_vp9_superframe_split as _;

// Formats (demuxers and muxers).
#[cfg(feature = "ac3")]
use oxmpeg_format_ac3 as _;
#[cfg(feature = "adts")]
use oxmpeg_format_adts as _;
#[cfg(feature = "adts-mux")]
use oxmpeg_format_adts_mux as _;
#[cfg(feature = "aiff")]
use oxmpeg_format_aiff as _;
#[cfg(feature = "asf-demux")]
use oxmpeg_format_asf_demux as _;
#[cfg(feature = "asf-mux")]
use oxmpeg_format_asf_mux as _;
#[cfg(feature = "avi-demux")]
use oxmpeg_format_avi_demux as _;
#[cfg(feature = "avi-mux")]
use oxmpeg_format_avi_mux as _;
#[cfg(feature = "bmp")]
use oxmpeg_format_bmp as _;
#[cfg(feature = "caf")]
use oxmpeg_format_caf as _;
#[cfg(feature = "flac")]
use oxmpeg_format_flac as _;
#[cfg(feature = "flv-demux")]
use oxmpeg_format_flv_demux as _;
#[cfg(feature = "flv-mux")]
use oxmpeg_format_flv_mux as _;
#[cfg(feature = "full")]
use oxmpeg_format_gif as _;
#[cfg(feature = "h264-format")]
use oxmpeg_format_h264 as _;
#[cfg(feature = "hevc-format")]
use oxmpeg_format_hevc as _;
#[cfg(feature = "hls")]
use oxmpeg_format_hls as _;
#[cfg(feature = "ivf")]
use oxmpeg_format_ivf as _;
#[cfg(feature = "ivf-mux")]
use oxmpeg_format_ivf_mux as _;
#[cfg(feature = "matroska-mux")]
use oxmpeg_format_matroska_mux as _;
#[cfg(feature = "mjpeg")]
use oxmpeg_format_mjpeg_demux as _;
#[cfg(feature = "mjpeg")]
use oxmpeg_format_mjpeg_mux as _;
#[cfg(feature = "mp2-mux")]
use oxmpeg_format_mp2_mux as _;
#[cfg(feature = "mp3-demux")]
use oxmpeg_format_mp3_demux as _;
#[cfg(feature = "mp3-mux")]
use oxmpeg_format_mp3_mux as _;
#[cfg(feature = "mp4")]
use oxmpeg_format_mp4 as _;
#[cfg(feature = "mpegts-demux")]
use oxmpeg_format_mpegts_demux as _;
#[cfg(feature = "mpegts-mux")]
use oxmpeg_format_mpegts_mux as _;
#[cfg(feature = "mxf")]
use oxmpeg_format_mxf as _;
#[cfg(feature = "ogg")]
use oxmpeg_format_ogg as _;
#[cfg(feature = "png")]
use oxmpeg_format_png as _;
#[cfg(feature = "rawvideo")]
use oxmpeg_format_rawvideo as _;
#[cfg(feature = "subtitle-demux")]
use oxmpeg_format_subtitle_demux as _;
#[cfg(feature = "subtitle-mux")]
use oxmpeg_format_subtitle_mux as _;
#[cfg(feature = "wav")]
use oxmpeg_format_wav as _;
#[cfg(feature = "webm")]
use oxmpeg_format_webm as _;
#[cfg(feature = "webp")]
use oxmpeg_format_webp as _;

// Filters.
#[cfg(feature = "filter-copy")]
use oxmpeg_filter_copy as _;
#[cfg(feature = "filter-crop")]
use oxmpeg_filter_crop as _;
#[cfg(feature = "filter-format")]
use oxmpeg_filter_format as _;
#[cfg(feature = "filter-fps")]
use oxmpeg_filter_fps as _;
#[cfg(feature = "filter-graph")]
use oxmpeg_filter_graph as _;
#[cfg(feature = "filter-hflip")]
use oxmpeg_filter_hflip as _;
#[cfg(feature = "filter-pad")]
use oxmpeg_filter_pad as _;
#[cfg(feature = "filter-scale")]
use oxmpeg_filter_scale as _;
#[cfg(feature = "filter-transpose")]
use oxmpeg_filter_transpose as _;
#[cfg(feature = "filter-vflip")]
use oxmpeg_filter_vflip as _;

// Hardware adapters.
#[cfg(feature = "nvcodec")]
use oxmpeg_nvcodec as _;
#[cfg(feature = "vkvideo")]
use oxmpeg_vkvideo as _;

// ---------------------------------------------------------------------------
// Core types (oxmpeg-core)
// ---------------------------------------------------------------------------

pub use oxmpeg_core::{
    Buffer, ChannelLayout, ChromaLocation, CodecId, ColorPrimaries, ColorTransferCharacteristic,
    Disposition, Error, FilmGrainAomParams, FilmGrainParams, Frame, FrameSideData,
    FrameSideDataType, MediaType, Metadata, NOPTS_VALUE, Packet, PixelFormat, Rational, Result,
    SampleFormat, TIME_BASE, TIME_BASE_Q,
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
