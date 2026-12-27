# oxmpeg-format-gif

Native pure-Rust GIF demuxer and muxer (FFmpeg libavformat/gifdec.c, gif.c).

## Overview

Native pure-Rust GIF demuxer (and, in `mux`, muxer).
Demuxer ported from FFmpeg `libavformat/gifdec.c`: it rescans the file for the
`GIF87a`/`GIF89a` signature, reads the logical screen descriptor and global color table,
scans the whole file (when seekable) counting frames and summing Graphic Control
Extension delays for the stream `nb_frames`/`duration`, then seeks back. Packets are
split per image descriptor: the first packet carries the file header (signature, logical
screen descriptor, global color table) followed by any extensions and the first image,
mirroring the packets FFmpeg's GIF parser hands to `gifdec`. Packet timestamps are in
the stream time base 1/100 (centiseconds); a GCE delay of 0 becomes the FFmpeg
default delay of 10, and frames without a preceding GCE also use 10.

## API

- `mux` module
- `GifDemuxer` struct

## Status

- Registers `GifDemuxerFactory` as a `DemuxerFactory`.
- Registers `GifMuxerFactory` as a `MuxerFactory`.
