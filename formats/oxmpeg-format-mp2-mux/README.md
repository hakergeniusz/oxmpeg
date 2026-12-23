# oxmpeg-format-mp2-mux

Raw MP2 (MPEG audio layer II) muxer (FFmpeg libavformat/rawenc.c).

## Overview

Raw MP2 (MPEG audio layer II) muxer, following FFmpeg's `libavformat/rawenc.c`
(`ff_mp2_muxer`).
The MPEG audio frames are written verbatim: unlike the MP3-family muxer in `oxmpeg-
format-mp3-mux`, no ID3v2 tag and no Xing/Info header are added, which is exactly what
FFmpeg's raw muxer does (it has no metadata or seeking support at all).

## API

- `Mp2Muxer` struct

## Status

- Registers `Mp2MuxerFactory` as a `MuxerFactory`.
