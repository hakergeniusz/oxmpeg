# oxmpeg-encoder-mjpeg

MJPEG/JPEG encoder for oxmpeg.

## Overview

MJPEG/JPEG encoder for oxmpeg.
Baseline DCT JPEG, one complete still per frame: SOI, JFIF APP0, DQT, SOF0, DHT, SOS,
entropy-coded MCUs and EOI. Reference: FFmpeg `libavcodec/mjpegenc.c`,
`libavcodec/mjpegenc_common.c`, `libavcodec/jpegquanttables.c` and
`libavcodec/jpegtabs.h` (all LGPL-2.1-or-later).
Scope (M1):
- Pixel formats: `yuv420p`, `yuv422p`, `yuv444p` (and their full-range `yuvj*`
counterparts, coded as-is) plus `gray8`. Odd dimensions are handled by edge replication
into the final MCU.

## Status

- Registers `MjpegEncoderFactory` as a `EncoderFactory`.
