# oxmpeg-format-mp3-mux

MP3 muxer with ID3v2 metadata and chapters (FFmpeg libavformat/mp3enc.c).

## Overview

MP3 muxer, following FFmpeg's `libavformat/mp3enc.c`.
The output is an ID3v2 tag carrying the container metadata and the `CTOC`/`CHAP` chapter
frames, followed by a Xing/Info VBR header frame and the MPEG audio packets verbatim.
Like FFmpeg's muxer defaults, the tag is ID3v2.4, ID3v1 is not written, and the Xing
header is enabled (`write_xing` defaults to 1).
The Xing frame carries the frame count, the stream byte size, a seek TOC, the VBR
quality field and the LAME extension (encoder string, encoder delay/padding, music
length and CRCs), so players can probe the duration and seek without scanning the whole
stream. FFmpeg reserves the frame at header time and rewrites it in the trailer
by seeking back; this muxer does the same when the output is seekable, and
buffers the audio until the trailer when it is not, because the Xing frame has
to precede the audio.

## API

- `DEFAULT_ID3V2_VERSION` const
- `DEFAULT_ID3V2_PADDING` const
- `Mp3Muxer` struct

## Status

- Registers `Mp3MuxerFactory` as a `MuxerFactory`.
