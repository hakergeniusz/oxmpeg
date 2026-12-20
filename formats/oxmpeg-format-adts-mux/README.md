# oxmpeg-format-adts-mux

ADTS (AAC) muxer (FFmpeg libavformat/adtsenc.c).

## Overview

ADTS (AAC) muxer, translated from FFmpeg's `libavformat/adtsenc.c`.
Every packet gets a 7-byte ADTS header (no CRC) followed by the raw AAC access unit.
The header carries the MPEG-4 audio object type (profile), the sampling frequency index,
the channel configuration and the total frame length, which is what raw AAC decoders
(and the ADTS demuxer) need to resynchronise.

## API

- `ADTS_HEADER_SIZE` const
- `ADTS_MAX_FRAME_BYTES` const
- `MPEG4_SAMPLE_RATES` const
- `fn sample_rate_index(rate: u32) -> Option<u8>`
- `fn channel_config(layout: &oxmpeg_core::channel_layout::ChannelLayout) -> u8`
- `fn write_adts_header(..)`
- `AdtsMuxer` struct

## Status

- Registers `AdtsMuxerFactory` as a `MuxerFactory`.
