# oxmpeg-format-mjpeg-demux

Raw MJPEG/JPEG demuxer for oxmpeg.

## Overview

Raw MJPEG / JPEG demuxer.
One packet per JPEG image, delimited by SOI..EOI markers. This mirrors FFmpeg's raw
MJPEG demuxer (`libavformat/rawdec.c`, `FF_DEF_RAWVIDEO_DEMUXER2(mjpeg, ...)` with
`mjpeg_probe`) combined with the image2 single-image behaviour for `.jpg` files:
FFmpeg's `mjpeg_parser.c` splits the raw stream at frame boundaries.
Reference: FFmpeg `libavformat/rawdec.c:mjpeg_probe` and `libavcodec/mjpeg_parser.c`.

## API

- `MjpegDemuxer` struct

## Status

- Registers `MjpegDemuxerFactory` as a `DemuxerFactory`.
