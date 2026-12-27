# oxmpeg-codec-gif

Native pure-Rust GIF decoder (FFmpeg libavcodec/gifdec.c).

## Overview

Native pure-Rust GIF decoder.
Port of FFmpeg `libavcodec/gifdec.c`, including its whole-file packet handling: a packet
starting with the `GIF87a`/`GIF89a` signature is a keyframe packet (header + global
color table are (re)parsed and the canvas is refilled); following packets carry
extensions and image descriptors only and composite onto the existing canvas, honouring
Graphic Control Extension disposal methods (none / leave in place / restore to
background / restore to previous) exactly as FFmpeg does.
Output format: FFmpeg's GIF decoder declares `AV_PIX_FMT_RGB32`, which is
`PixelFormat::Bgra` on little-endian targets. This decoder therefore emits
[`PixelFormat::Bgra`] frames at logical-screen size (alpha `0xff` for opaque
palette entries, `0x00` for the transparent placeholder color). It does not
emit `Pal8`: disposal compositing has to happen in RGB space whenever frames
carry different local color tables, which a paletted canvas cannot represent,
and FFmpeg's own decoder expands to RGB32 for the same reason.

## API

- `encode` module
- `lzw` module
- `GifDecoder` struct

## Status

- Registers `GifDecoderFactory` as a `DecoderFactory`.
- Registers `GifEncoderFactory` as a `EncoderFactory`.
