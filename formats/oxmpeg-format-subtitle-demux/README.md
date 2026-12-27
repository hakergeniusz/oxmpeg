# oxmpeg-format-subtitle-demux

Raw subtitle demuxers: SubRip, WebVTT, ASS/SSA and TTML (FFmpeg srtdec.c, webvttdec.c, assdec.c, W3C TTML).

## Overview

Raw subtitle demuxers: SubRip (SRT), WebVTT, ASS/SSA and TTML.
Translated from FFmpeg's `libavformat/srtdec.c`, `libavformat/webvttdec.c` and
`libavformat/assdec.c`, with the shared text reader and subtitle queue from
`libavformat/subtitles.c`.
The TTML demuxer parses the XML document (`<tt><body><div><p>`) per the W3C TTML
specification, since FFmpeg ships only a TTML muxer. Each paragraph becomes one plain-
text packet with its resolved timing.
Text subtitle files are small, so each demuxer parses the whole input in
`read_header()`: it fills an in-memory queue with one packet per subtitle
event and serves them from `read_packet()`. Stream time bases follow
FFmpeg: milliseconds for SubRip and WebVTT (`avpriv_set_pts_info(st, 64,
1, 1000)`) and centiseconds for ASS (`avpriv_set_pts_info(st, 64, 1,
100)`).

## API

- `MS_TIME_BASE` const
- `CS_TIME_BASE` const
- `test_support` module

## Status

- Registers `AssDemuxerFactory` as a `DemuxerFactory`.
- Registers `SrtDemuxerFactory` as a `DemuxerFactory`.
- Registers `TtmlDemuxerFactory` as a `DemuxerFactory`.
- Registers `WebVttDemuxerFactory` as a `DemuxerFactory`.
