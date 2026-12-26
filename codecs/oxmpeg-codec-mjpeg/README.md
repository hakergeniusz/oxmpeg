# oxmpeg-codec-mjpeg

MJPEG/JPEG baseline sequential DCT Huffman decoder for oxmpeg.

## Overview

MJPEG / JPEG sequential and progressive DCT Huffman decoder.
Pure-Rust translation of FFmpeg's MJPEG decoder (`libavcodec/mjpegdec.c`,
`mjpegdec_common.c`, `jpegtabs.h` and `simple_idct_template.c`). No FFI, no bindgen.
LGPL-2.1-or-later.
Scope: 8-bit SOF0/SOF1 sequential DCT Huffman and SOF2 progressive DCT Huffman (multiple
scans: spectral selection and successive approximation for DC and AC, following FFmpeg's
mjpeg_decode_scan, decode_dc_progressive, decode_block_progressive and
decode_block_refinement, with the final IDCT deferred to EOI), grayscale and 3-component
YUV (4:4:4, 4:2:2, 4:2:0, 4:1:1, 4:4:0, 4:1:0 by generic power-of-two sampling
checks), interleaved and non-interleaved scans, and restart markers (DRI/RSTn).
Lossless (SOF3), arithmetic coding, 12-bit samples, CMYK/YUVA and RGB component
IDs are not supported yet and are rejected with an error.

## API

- `decoder` module
- `huffman` module
- `idct` module
- `tables` module

## Status

- Registers `MjpegDecoderFactory` as a `DecoderFactory`.
- Registers `MjpegStreamInfoProbe` as a `StreamInfoProbe`.
