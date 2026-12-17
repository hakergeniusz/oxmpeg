# oxmpeg-encoder-vp8

Native pure-Rust VP8 encoder. LGPL-2.1-or-later, same as FFmpeg.

This is the first VP8 encoding milestone (issue #37): the simplest
*conformant* keyframe path, written as the exact inverse of
`oxmpeg-codec-vp8`'s decoder (which is itself a translation of FFmpeg's
`libavcodec/vp8.c`). The decoder is the normative reference; the encoder's
closed-loop reconstruction reuses the decoder's own prediction and inverse
transform functions, so its reference equals what a decoder builds.

## Supported subset (M1)

- **Keyframes only.** Every frame is an intra keyframe; no inter frames.
- **Intra 16x16 DC prediction** for luma and chroma (`DC_PRED8x8`), including
  the decoder's edge-mode substitution at frame boundaries.
- **Quantised residual**: forward 4x4 DCT per luma/chroma block, luma DC
  through the Walsh-Hadamard transform (the separate Y2 block), quantised with
  the decoder's own `qmat` multipliers (`qp` option, `yac_qi` 0..=127, all
  deltas zero).
- **Token coding** with the default VP8 token probabilities and no
  probability updates; one coefficient partition; `mb_skip_coeff` enabled
  with an explicit probability.
- **No segmentation, no loop filter** (`filter_level = 0`), no loop-filter
  deltas.
- Input: `Yuv420p` (`PixelFormat::Yuv420p`), any size up to 16383x16383
  (macroblock padding replicates the last row/column).
- Output: a raw VP8 keyframe (e.g. for the IVF muxer), consumed by the WebP
  encoder to build lossy `VP8 ` chunks.

## Not supported yet

- Inter frames, golden/altref references, `SPLITMV`, any non-DC intra mode,
  4x4 intra modes.
- Loop filter, segmentation, probability adaptation / custom token tables,
  multiple coefficient partitions, multi-frame headers.
- Alpha in lossy WebP (`ALPH` chunk): the WebP encoder rejects non-opaque input
  in lossy mode.

## Verification

- `encoder::tests` encodes keyframes (even and odd sizes, qp 0/32/127) and
  requires the oxmpeg VP8 decoder's output to equal the encoder's closed-loop
  reconstruction pixel for pixel.
- `tests/keyframe_ivf.rs` muxes the keyframe as IVF and decodes it back.
- Cross-checked against system FFmpeg: `ffmpeg -f ivf -i out.ivf` decodes the
  stream to the same 320x240 frame as oxmpeg's decoder, byte for byte
  (framecrc adler32 `0x663fec37` for both).
