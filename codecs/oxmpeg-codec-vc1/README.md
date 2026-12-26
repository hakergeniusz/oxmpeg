# oxmpeg-codec-vc1

Pure-Rust VC-1 / WMV3 decoder: sequence/entry/frame headers (M1), progressive intra (M2), P pictures (M3) and Advanced sliced pictures.

## Overview

VC-1 / WMV3 decoder, pure Rust (headers, intra pictures, P pictures, sliced pictures).
FFmpeg references: `libavcodec/vc1.c` (sequence/entry-point/frame headers, bitplanes),
`libavcodec/vc1dec.c` (frame dispatch, extradata), `libavcodec/vc1_common.h` (profiles,
start codes), `libavcodec/vc1data.c` (quantizer / bfraction / aspect tables),
`libavcodec/vc1_block.c` (intra/inter MB/block VLC decode), `libavcodec/vc1_pred.c`
(DC/MV prediction), `libavcodec/vc1_mc.c` (motion compensation),
`libavcodec/vc1_loopfilter.c` (overlap smoothing, loop filter), `libavcodec/vc1dsp.c`
(8x8 integer transform, overlap, loop filter), `libavcodec/unary.h` + `get_bits.h`

## API

- `bitplane` module
- `bitreader` module
- `decoder` module
- `dsp` module
- `headers` module
- `inter` module
- `intertables` module
- `intra` module
- .. (full list in `src/lib.rs`)

## Status

- Scope: progressive I/BI pictures (Simple/Main with RES_FASTTX, Advanced progressive), progressive P pictures, and Advanced sliced pictures - bitplanes, MB CBP/DC/AC VLC, DC/AC prediction, 8x8/8x4/4x8/4x4 ...
