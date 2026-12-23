# oxmpeg-format-aiff

AIFF / AIFF-C format demuxer and muxer for oxmpeg.

## Overview

AIFF / AIFF-C demuxer and muxer.
The demuxer is a native port of FFmpeg's `aiffdec.c`; the muxer writes the inverse
layout of `aiffenc.c`:
```text
FORM <size> AIFF|AIFC
  [FVER 4 0xA2805140]                 (AIFC only)
  [NAME/AUTH/(c) /ANNO metadata]
  COMM <18|24> channels frames bits <80-bit extended rate> [tag pstring-len]
```

## Status

- Registers `AiffMuxerFactory` as a `MuxerFactory`.
- Registers `AiffDemuxerFactory` as a `DemuxerFactory`.
