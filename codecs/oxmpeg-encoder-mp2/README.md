# oxmpeg-encoder-mp2

Native pure-Rust MP2 (MPEG audio layer II) encoder (FFmpeg libavcodec/mpegaudioenc.c).

## Overview

Native pure-Rust MP2 (MPEG audio layer II) encoder.
FFmpeg reference: `libavcodec/mpegaudioenc.c`, with the shared tables from
`libavcodec/mpegaudiodata.c`, `mpegaudiodsp_data.c`, `mpegaudiotab.h` and
`mpegaudiotabs.h` (all LGPL-2.1-or-later).
Scope: mono and stereo, all six MPEG audio sample rates (44.1/48/32 kHz MPEG-1,
22.05/24/16 kHz MPEG-2 LSF), every Layer II bitrate of the specification (or the
reference default when none is given), 1152-sample frames.  The arithmetic follows the
reference's fixed-point `mp2fixed` variant, so the bitstream is deterministic across
platforms and matches FFmpeg's `mp2fixed` encoder bit for bit.

## API

- `filterbank` module
- `INITIAL_PADDING` const
- `Mp2Encoder` struct

## Status

- Registers `Mp2EncoderFactory` as a `EncoderFactory`.
