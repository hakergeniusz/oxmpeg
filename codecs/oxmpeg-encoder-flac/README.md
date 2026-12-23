# oxmpeg-encoder-flac

Native pure-Rust FLAC encoder (FFmpeg libavcodec/flacenc.c).

## Overview

Native pure-Rust FLAC encoder.
FFmpeg reference: `libavcodec/flacenc.c` (frame format, fixed and LPC subframes, Rice
coding, wasted bits, stereo decorrelation, STREAMINFO/MD5 handling),
`libavcodec/flacencdsp.c`, `libavcodec/lpc.c` (Welch-windowed autocorrelation, Levinson
LPC, coefficient quantization) and `libavcodec/golomb.h`.
Scope (M1):
- Frame format with fixed blocking strategy, CRC-8 header and CRC-16 footer; STREAMINFO
extradata, finalized in a `NEW_EXTRADATA` side-data packet on flush like FFmpeg.

## API

- `FlacEncoder` struct

## Status

- Not yet: no Cholesky LPC, no multi-dimensional coefficient quantization, and no SEEKTABLE/PADDING/PICTURE metadata (that is the muxer's job; `VORBIS_COMMENT` passthrough belongs...
- Registers `FlacEncoderFactory` as a `EncoderFactory`.
