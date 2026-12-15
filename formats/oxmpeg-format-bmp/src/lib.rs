#![forbid(unsafe_code)]
//! BMP format (`bmp`) for oxmpeg: uncompressed Windows/OS2 bitmaps,
//! demuxed and muxed as still images.
//!
//! Format-layer semantics mirror FFmpeg's libavcodec/bmp.c (decoder) and
//! libavcodec/bmpenc.c (encoder), adapted to this framework's packet model
//! the same way the rawvideo format carries pixels: one packet is one
//! tightly packed, top-down frame in the stream's declared pixel format
//! (no row padding). There is no separate BMP codec in this crate, so
//! stream-copy pipelines carry pixels and the muxer re-encodes them.
//!
//! Supported files: `BI_RGB` (uncompressed) and `BI_BITFIELDS` images
//! with a 40-byte BITMAPINFOHEADER or the larger V3/V4/V5 headers, plus the
//! 12-byte OS/2 v1 header. Depths: 32 (`bgra` and the bitfield orders
//! `rgba`/`argb`/`abgr`), 24 (`bgr24`), 16 (`rgb555le` for BI_RGB;
//! bitfield masks select `rgb565le`/`rgb555le`/`rgb444le`), 8
//! (`pal8` with palette, `gray8` without), and 1/4 (`pal8`, expanded to
//! one index byte per pixel like bmp.c). Both bottom-up (positive height)
//! and top-down (negative height) row order are handled. RLE-compressed
//! BMPs are rejected. Rows must be padded to a multiple of four bytes as
//! the format requires; bmp.c's lenient fallback for a file whose raster is
//! short because the last rows are unpadded is not implemented, so such
//! files are rejected.
//!
//! For `pal8` the 256-entry palette travels in the stream extradata as
//! 256 little-endian `u32` values `0xAARRGGBB` (FFmpeg's `data[1]`
//! palette layout); the packet payload holds only the index plane. A 32bpp
//! BI_RGB image is reported as `bgra` even when every alpha byte is zero
//! (FFmpeg relabels that case `bgr0`; the pixel bytes are identical).
//!
//! The muxer writes the bmpenc.c layout: 14-byte BITMAPFILEHEADER, 40-byte
//! BITMAPINFOHEADER with positive (bottom-up) height, palette or bitfield
//! masks when the pixel format needs them, then rows bottom-up padded to
//! a multiple of four bytes with zeroes. It accepts the bmpenc.c pixel
//! formats (`bgra`, `bgr24`, `rgb565le`, `rgb555le`, `rgb444le`,
//! `gray8`, `pal8`, `monoblack`) and, as a convenience superset, the
//! channel-swapped `rgb24`/`rgba`/`argb`/`abgr` layouts FFmpeg
//! converts through swscale before encoding. `pal8` without palette
//! extradata falls back to the systematic grayscale palette bmpenc.c uses
//! for `gray8`.
//!
//! Concatenated BMPs in one stream yield consecutive packets (the
//! bmp_pipe model); stream parameters describe the first image.
//!
//! Both the demuxer and the muxer register through `inventory`, so a
//! binary must link this crate to see the `bmp` format.

pub mod demuxer;
pub mod muxer;

pub use demuxer::{BmpDemuxer, BmpDemuxerFactory, ImageInfo, parse_framerate};
pub use muxer::{BmpMuxer, BmpMuxerFactory, packed_frame_size, systematic_palette};
