# oxmpeg-bsf-vp9-superframe-split

VP9 superframe split bitstream filter.

## Overview

VP9 superframe split bitstream filter.
FFmpeg reference: `libavcodec/bsf/vp9_superframe_split.c`.
This bitstream filter splits VP9 superframes into packets containing just one frame. A
superframe packet is a concatenation of coded frames followed by an index of little-
endian frame sizes, delimited by the same marker byte at both ends. Packets without a
valid index pass through unchanged.

## API

- `Vp9SuperframeSplit` struct
- `Vp9SuperframeSplitFactory` struct

## Status

- Registers `Vp9SuperframeSplitFactory` as a `BitstreamFilterFactory`.
