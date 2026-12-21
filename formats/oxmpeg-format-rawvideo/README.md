# oxmpeg-format-rawvideo

Raw video (rawvideo) demuxer and muxer for oxmpeg.

## Overview

Raw video (`rawvideo`) format for oxmpeg.
A raw video stream is headerless: it is a sequence of frames in a configured pixel
format, each stored tightly packed (planes back to back, no row padding). The demuxer,
translated from FFmpeg's libavformat/rawvideodec.c, therefore takes its stream
parameters from options:
- `pixel_format` (alias `pix_fmt`): FFmpeg pixel format name, default `yuv420p`
- `video_size` (alias `s`): `WxH` frame size, required
- `framerate` (alias `r`): frame rate as `N`, `N/D` or `N.N`, default `25`

## API

- `demuxer` module
- `layout` module
- `muxer` module

## Status

- Registers `RawVideoDemuxerFactory` as a `DemuxerFactory`.
- Registers `RawVideoMuxerFactory` as a `MuxerFactory`.
