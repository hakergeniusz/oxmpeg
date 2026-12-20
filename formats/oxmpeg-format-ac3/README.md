# oxmpeg-format-ac3

Raw AC-3/E-AC-3 demuxer and muxer (FFmpeg libavformat/ac3dec.c, rawenc.c).

## Overview

Raw AC-3 / E-AC-3 demuxer and muxer.
- [`demux`]: splits a raw `.ac3`/`.eac3` byte stream into complete syncframes using the
frame size coded in each header, and probes the stream like FFmpeg's `ac3_eac3_probe()`.
- [`mux`]: passthrough writer, FFmpeg's `ff_raw_write_packet()`.
- [`header`]: the AC-3 / E-AC-3 syncframe header parser and tables shared by both,
ported from libavcodec/ac3_parser.c and ac3tab.c.
Reference: FFmpeg `libavformat/ac3dec.c`, `libavformat/rawenc.c`,
`libavcodec/ac3_parser.c`.

## API

- `demux` module
- `header` module
- `mux` module

## Status

- Registers `Ac3DemuxerFactory` as a `DemuxerFactory`.
- Registers `Eac3DemuxerFactory` as a `DemuxerFactory`.
- Registers `Ac3MuxerFactory` as a `MuxerFactory`.
- Registers `Eac3MuxerFactory` as a `MuxerFactory`.
