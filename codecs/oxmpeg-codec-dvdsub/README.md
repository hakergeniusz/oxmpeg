# oxmpeg-codec-dvdsub

Pure-Rust DVD/VobSub bitmap subtitle decoder (SPU packets, ported from FFmpeg dvdsubdec.c).

## Overview

DVD/VobSub bitmap subtitle decoder (`dvdsub`), pure Rust.
Ported from FFmpeg `libavcodec/dvdsubdec.c` (Fabrice Bellard, LGPL-2.1-or-later), with
the shared palette helper from `libavcodec/dvdsub.c` and the VobSub index layout from
`libavformat/mpeg.c`. No FFI, no bindgen.
- SPU packet parsing: 16-bit (DVD) and 32-bit (HD) offset headers, control sequences,
palette/alpha/coordinates/pixel-data commands.
- 2-bit and 8-bit RLE pixel data, top/bottom field interleave.
- Palette from `palette:` extradata, the `palette` codec option or an `.IFO` file

## API

- `bitreader` module
- `decoder` module
- `ifo` module
- `spu` module
- `vobsub` module

## Status

- Registers `DVDSUB_DECODER_FACTORY` as a `DecoderFactory`.
