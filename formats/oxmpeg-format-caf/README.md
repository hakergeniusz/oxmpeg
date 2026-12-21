# oxmpeg-format-caf

Apple CAF (Core Audio Format) demuxer and muxer for oxmpeg.

## Overview

Apple CAF (Core Audio Format) demuxer and muxer.
The demuxer is a native port of FFmpeg's `cafdec.c`; the muxer writes the inverse layout
of `cafenc.c` for constant-size PCM packets:
```text
caff <version:16be> <flags:16be>
  desc 32  <sample rate:f64be> 'lpcm' <flags:32be> <bytes/packet:32be>
           <frames/packet:32be> <channels:32be> <bits/channel:32be>
  [chan 12 <layout tag:32be> <bitmap:32be> <descriptions:32be>]
```

## Status

- Registers `CafMuxerFactory` as a `MuxerFactory`.
- Registers `CafDemuxerFactory` as a `DemuxerFactory`.
