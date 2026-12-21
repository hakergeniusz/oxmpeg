# oxmpeg-format-adts

ADTS (AAC) raw bitstream demuxer (FFmpeg libavformat/aacdec.c).

## Overview

ADTS (AAC) raw bitstream demuxer.
Reads a stream of ADTS-framed AAC access units and returns each complete ADTS frame as a
packet (header included), exactly like FFmpeg's `libavformat/aacdec.c`
(`adts_aac_read_header`, `adts_aac_read_packet`). The AAC decoder itself parses the in-
band ADTS header.
Reference: FFmpeg `libavformat/aacdec.c`, `libavcodec/adts_header.c`.

## API

- `AdtsDemuxer` struct

## Status

- Registers `AdtsDemuxerFactory` as a `DemuxerFactory`.
