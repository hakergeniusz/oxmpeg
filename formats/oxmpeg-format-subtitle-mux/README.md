# oxmpeg-format-subtitle-mux

Raw subtitle muxers: SubRip, WebVTT and ASS/SSA (FFmpeg srtenc.c, webvttenc.c, assenc.c).

## Overview

Raw subtitle muxers: SubRip (SRT), WebVTT and ASS/SSA.
Translated from FFmpeg's `libavformat/srtenc.c`, `libavformat/webvttenc.c` and
`libavformat/assenc.c`. Each muxer takes text subtitle packets (a text payload plus
pts/duration) and writes the plain text format.
Packet timestamps arrive in the stream time base. FFmpeg's muxing core rescales them
after `write_header()` calls `avpriv_set_pts_info()`, so the muxers here do the same
rescale themselves: milliseconds for SubRip and WebVTT, centiseconds for ASS.
Every muxer registers itself through `inventory`. The oxmpeg CLI has no subtitle output

## API

- `MS_TIME_BASE` const
- `CS_TIME_BASE` const
- `fn rescale_ts(ts: i64, src: Rational, dst: Rational) -> i64`
- `fn rescale_duration(duration: i64, src: Rational, dst: Rational) -> i64`
- `test_support` module

## Status

- Registers `AssMuxerFactory` as a `MuxerFactory`.
- Registers `SrtMuxerFactory` as a `MuxerFactory`.
- Registers `WebVttMuxerFactory` as a `MuxerFactory`.
