# oxmpeg-bsf-vp9-superframe

VP9 invisible (alt-ref) frame to superframe merge bitstream filter.

## Overview

VP9 invisible (alt-ref) frame to superframe merge bitstream filter.
FFmpeg reference: `libavcodec/bsf/vp9_superframe.c`.
VP9 packets may carry several coded frames wrapped in a *superframe*: the frames are
concatenated and followed by an index of little-endian frame sizes, delimited by the
same marker byte at both ends. This filter caches invisible (alt-ref) frames and merges
each run of them with the next visible frame, which is the layout muxers storing VP9 in
WebM/MP4 expect. Packets that already carry a superframe index pass through unchanged.

## API

- `Vp9Superframe` struct
- `Vp9SuperframeFactory` struct

## Status

- Registers `Vp9SuperframeFactory` as a `BitstreamFilterFactory`.
