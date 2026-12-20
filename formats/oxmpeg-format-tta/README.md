# oxmpeg-format-tta

TTA (True Audio) demuxer for oxmpeg.

## Overview

TTA (True Audio) demuxer.
FFmpeg reference: `libavformat/tta.c`. The container is a 22-byte `TTA1` header followed
by a seek table (one 32-bit frame size per frame plus a CRC) and then the raw TTA
frames.

## Status

- Registers `TtaDemuxerFactory` as a `DemuxerFactory`.

## Layout

- `src/demux.rs`
- `src/lib.rs`
