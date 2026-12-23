# oxmpeg-codec-pgs

Pure-Rust HDMV PGS subtitle decoder translated from FFmpeg pgssubdec.c.

## Overview

HDMV PGS subtitle decoder, pure Rust.
Translated from FFmpeg `libavcodec/pgssubdec.c` and the CCIR YUV-to-RGB macros in
`libavutil/colorspace.h` (LGPL-2.1-or-later; no FFI, no bindgen). FFmpeg emits per-
object pal8 rectangles plus a 256-entry palette; this decoder composites those
rectangles source-over onto a transparent RGBA canvas of the PCS size, which is the
shape oxmpeg's `Decoder` trait (returning `Frame`s) and the existing `oxideav-sub-image`
adapter use. Palette math, RLE quirks, epoch caching, ODS fragmentation and error
tolerance follow pgssubdec.c; see `decoder.rs` for the exact contract and the documented
divergences (PG-framed `.sup` packets accepted, canvas dimension cap, truncated
palette entries rejected).

## API

- `decoder` module
- `segments` module

## Status

- Registers `PgsDecoderFactory` as a `DecoderFactory`.
