# oxmpeg-format-subtitle-mux

Raw subtitle muxers: SubRip, WebVTT, ASS/SSA and MicroDVD (FFmpeg srtenc.c, webvttenc.c, assenc.c; MicroDVD is the inverse of microdvddec.c).

## Overview

Raw subtitle muxers: SubRip (SRT), WebVTT, ASS/SSA and MicroDVD.
Translated from FFmpeg's `libavformat/srtenc.c`, `libavformat/webvttenc.c` and
`libavformat/assenc.c`; the MicroDVD writer is the inverse of the decode-only
`libavcodec/microdvddec.c`. Each muxer takes text subtitle packets (a text payload plus
pts/duration) and writes the plain text format.
Packet timestamps arrive in the stream time base. FFmpeg's muxing core rescales them
after `write_header()` calls `avpriv_set_pts_info()`, so the muxers here do the same
rescale themselves: milliseconds for SubRip and WebVTT, centiseconds for ASS, and
frame numbers (from the stream frame rate, the `subfps` option or 23.976) for MicroDVD.
Every muxer registers itself through `inventory`, so the oxmpeg CLI can write
`srt`, `webvtt`, `ass` and `microdvd` output.

## API

- `MS_TIME_BASE` const
- `CS_TIME_BASE` const
- `DEFAULT_FRAME_RATE` const
- `fn rescale_ts(ts: i64, src: Rational, dst: Rational) -> i64`
- `fn rescale_duration(duration: i64, src: Rational, dst: Rational) -> i64`
- `test_support` module

## Status

- Registers `AssMuxerFactory` as a `MuxerFactory`.
- Registers `MicroDvdMuxerFactory` as a `MuxerFactory`.
- Registers `SrtMuxerFactory` as a `MuxerFactory`.
- Registers `WebVttMuxerFactory` as a `MuxerFactory`.
