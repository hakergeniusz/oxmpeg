# oxmpeg-format-png

PNG still-image format (demuxer/muxer) for oxmpeg.

## Overview

PNG still-image format for oxmpeg: `png` demuxer and muxer.
Mirrors FFmpeg's `png_pipe` demuxer / `png` muxer pairing: one packet is one complete
PNG file. The muxer therefore writes packet bytes verbatim (the png encoder emits whole
files) and accepts exactly one packet; a second packet is an error rather than a corrupt
concatenated file.

## Status

- Registers `PngDemuxerFactory` as a `DemuxerFactory`.
- Registers `PngMuxerFactory` as a `MuxerFactory`.
