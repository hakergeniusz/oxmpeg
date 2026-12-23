# oxmpeg-format-flac

Native FLAC container demuxer and muxer for oxmpeg.

## Overview

Native FLAC container demuxer and muxer.
FFmpeg reference: `libavformat/flacdec.c` (demuxer), `libavformat/flacenc.c` +
`libavformat/flacenc_header.c` (muxer), `libavformat/vorbis/comment/{reader,writer}.c`
(Vorbis comments) and `libavcodec/flac_parser.c` (frame boundary detection).
The demuxer parses the `fLaC` marker and metadata blocks (STREAMINFO, VORBIS_COMMENT,
SEEKTABLE, PADDING, ...), then splits the frame stream into one packet per FLAC frame,
validated by the header CRC-8 and the frame footer CRC-16. The muxer writes the `fLaC`
marker, STREAMINFO, VORBIS_COMMENT and optional PADDING, then the frames verbatim,
rewriting STREAMINFO in the trailer with the measured frame sizes and sample count.

## Status

- Registers `FlacDemuxerFactory` as a `DemuxerFactory`.
- Registers `FlacMuxerFactory` as a `MuxerFactory`.
