# oxmpeg-filter-scale

swscale-compatible bicubic scaling filter for oxmpeg.

## Overview

Pure-Rust port of libswscale's planar 8-bit YUV bicubic scaler.
Reference: FFmpeg `libswscale/utils.c` (`initFilter`), `swscale.c` (`hScale8To15_c`) and
`output.c` (`yuv2planeX_8_c`). The reference FFmpeg build uses `--disable-asm`, so
filter positions/coefficients and the final rounding are exactly those of the C paths
ported here. `SWS_ACCURATE_RND` and `SWS_BITEXACT` are deliberately *not* emulated: the
CLI's default `SWS_BICUBIC` path does not set them.
LGPL-2.1-or-later - same licence as FFmpeg.

## API

- `Scaler` struct
- `fn scale_frame(frame: &Frame, dst_w: u32, dst_h: u32) -> Result<Frame>`

## Status

- See the overview for the documented scope.
