# oxmpeg-format-sup-demux

Raw HDMV PGS (.sup) demuxer for oxmpeg.

## Overview

Raw HDMV Presentation Graphic Stream (`.sup`) demuxer.
Translated from FFmpeg `libavformat/supdec.c`: each `.sup` record starts with a 10-byte
`PG` header (magic, PTS, DTS) followed by one PGS segment (`type, length, body`). The
demuxer emits one packet per record with the raw segment bytes (3-byte segment header
included), which is exactly the packet shape MKV `S_HDMV/PGS` tracks carry and the
native `pgssub` decoder consumes.

## API

- `SupDemuxer` struct

## Status

- Registers `SupDemuxerFactory` as a `DemuxerFactory`.
