# oxmpeg-format-mp3-demux

MP2/MP3 (MPEG audio) demuxer (FFmpeg libavformat/mp3dec.c).

## Overview

MP2/MP3 (MPEG audio) demuxer, following FFmpeg's `libavformat/mp3dec.c`.
FFmpeg's demuxer hands 1024-byte chunks to the MPEG audio parser
(`AVSTREAM_PARSE_FULL_RAW`), which splits them into frames. This demuxer emits one
packet per MPEG audio frame directly, with the PTS counted from the frame count at the
stream time base `1/14112000` (the lcm of every MPEG audio sample rate,
`avpriv_set_pts_info(st, 64, 1, 14112000)`).
ID3v2 tags at the start are read through [`oxmpeg_format::id3v2`] (text metadata and
`CHAP` chapters) and skipped; an ID3v1 tag at the end is skipped. Xing/Info and VBRI
headers describe the stream (frame count, byte size, encoder delay/padding)
and are metadata, not audio: the frame that carries them is not emitted as
a packet.

## API

- `TIME_BASE` const
- `Mp3Demuxer` struct

## Status

- Registers `Mp3DemuxerFactory` as a `DemuxerFactory`.
