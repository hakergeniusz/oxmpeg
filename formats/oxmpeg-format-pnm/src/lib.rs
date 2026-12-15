#![forbid(unsafe_code)]
//! PNM format (`pnm`) for oxmpeg: PBM (P1/P4), PGM (P2/P5), PPM (P3/P6) and
//! PAM (P7), demuxed and muxed as still images.
//!
//! Format-layer semantics mirror FFmpeg's libavcodec/pnmdec.c +
//! libavcodec/pnm.c header parsing and libavcodec/pnmenc.c PAM/PPM writing,
//! adapted to this framework's packet model the same way the rawvideo format
//! carries pixels: one packet is one tightly packed frame in the stream's
//! declared pixel format, with no row padding. There is no separate PNM
//! codec in this crate, so stream-copy pipelines carry pixels and the muxer
//! re-encodes them into the concrete file flavour selected by the stream
//! pixel format.
//!
//! Demuxed packet layouts:
//!
//! - P1/P4: `monowhite`, bit packed, MSB first, rows byte aligned
//! - P2/P5 maxval < 256: `gray8`; maxval >= 256: `gray16le` (samples are
//!   stored little-endian, like an FFmpeg `gray16` frame)
//! - P3/P6 maxval < 256: `rgb24`; maxval >= 256: `rgb48le`
//! - P7 depth 1, maxval 1: `monoblack`, bit packed (the file raster holds
//!   one 0/1 byte per pixel, as in FFmpeg's decoder and pamenc.c)
//! - P7 depth 1 otherwise: `gray8` / `gray16le`
//! - P7 depth 2: `ya8` / `ya16le`
//! - P7 depth 3: `rgb24` / `rgb48le`
//! - P7 depth 4: `rgba` / `rgba64le`
//!
//! Maxval scaling mirrors pnmdec.c exactly, including its two different
//! formulas: the ASCII path scales with exact division
//! `((2^bits - 1) * v + maxval/2) / maxval`, while the binary upgrade path
//! uses the fixed-point approximations from `pnm_decode_frame`. Binary
//! streams only scale for the gray8/rgb24 (maxval < 255) and 16-bit cases;
//! `ya8` and `rgba` binary samples are copied unscaled, again like
//! pnmdec.c. An out-of-range maxval on P2/P3/P5/P6 falls back to 255 instead
//! of failing, as `ff_pnm_decode_header` does; PAM validates maxval
//! strictly. PAM TUPLTYPE is required to be present (FFmpeg checks nothing
//! more) and is ignored for format selection - depth and maxval decide, as
//! in pnm.c. The decoded tuple type is kept on the demuxer
//! (`PnmDemuxer::tuple_type`).
//!
//! The muxer writes binary flavours like pnmenc.c/pamenc.c: `P4` for
//! monowhite, `P5` for gray, `P6` for rgb, and P7 PAM for alpha formats and
//! monoblack (FFmpeg's PAM encoder accepts monoblack, gray, gray+alpha,
//! rgb and rgb+alpha, in the big-endian 16-bit variants; this muxer also
//! accepts the little-endian variants and byte-swaps to the big-endian file
//! representation, and swaps BGR channel order for `bgr24`/`bgra` inputs
//! that FFmpeg would convert with swscale before encoding).
//!
//! Concatenated images in one stream yield consecutive packets (the
//! image2pipe model); each packet carries its own geometry scaled from its
//! own header, while stream parameters describe the first image.
//! PGMYUV (`pgmyuv`, codec id 65 in FFmpeg) is not distinguished: such a
//! file demuxes as a plain P5 graymap whose header height is 3/2 of the
//! picture height, which is how the file bytes are laid out.
//!
//! Both the demuxer and the muxer register through `inventory`, so a binary
//! must link this crate to see the `pnm` format.

pub mod demuxer;
pub mod muxer;

pub use demuxer::{DEFAULT_FRAMERATE, ImageInfo, PnmDemuxer, PnmDemuxerFactory, parse_framerate};
pub use muxer::{PnmMuxer, PnmMuxerFactory, packed_frame_size};
