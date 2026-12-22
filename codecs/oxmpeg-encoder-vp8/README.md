# oxmpeg-encoder-vp8

Native pure-Rust VP8 encoder. LGPL-2.1-or-later, same as FFmpeg.

Written as the exact inverse of `oxmpeg-codec-vp8`'s decoder (which is itself
a translation of FFmpeg's `libavcodec/vp8.c`). The decoder is the normative
reference: the encoder's closed-loop reconstruction reuses the decoder's own
prediction, motion compensation and inverse transform functions, so its
reference equals what a decoder builds.

## Supported subset

- **Keyframes** as intra 16x16 DC prediction (`DC_PRED8x8`) for luma and
  chroma, including the decoder's edge-mode substitution at frame boundaries.
- **P-frames** with 16x16 inter partitions. Each macroblock selects LAST,
  GOLDEN or ALTREF and is signalled as ZEROMV, NEARMV or NEWMV; the MV comes
  from a full-pel + half-pel SAD search on every distinct reference.
- **GOLDEN/ALTREF management**: GOLDEN and ALTREF are refreshed on a fixed
  cadence with different phases (plus GOLDEN on a scene change), using the
  `refresh_golden_frame` / `refresh_alternate_frame` header flags. The
  per-MB reference tree and the two MV sign-bias bits are written exactly as
  the decoder reads them. All references are past frames, so both sign
  biases stay 0.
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
- Output: raw VP8 frames (e.g. for the IVF muxer), consumed by the WebP
  encoder to build lossy `VP8 ` chunks.

## Options

- `qp`: base quantiser index, 0..=127 (default 32).
- `multi_ref`: `0` disables GOLDEN/ALTREF search and refresh, leaving
  LAST-only P-frames (the A/B baseline); any other value enables it
  (default on).

## Not supported yet

- `SPLITMV`, any non-DC intra mode, 4x4 intra modes, intra macroblocks in
  P-frames (every P MB is inter), forced keyframes at scene changes.
- Loop filter, segmentation, probability adaptation / custom token tables,
  multiple coefficient partitions, multi-frame headers.
- Alpha in lossy WebP (`ALPH` chunk): the WebP encoder rejects non-opaque
  input in lossy mode.

## Verification

- `encoder::tests` encodes keyframes and P-frame chains (even and odd sizes,
  qp 0/32/127) and requires the oxmpeg VP8 decoder's output to equal the
  encoder's closed-loop reconstruction pixel for pixel, including sequences
  where GOLDEN and ALTREF macroblocks are actually selected.
- `tests/keyframe_ivf.rs` and `tests/inter_frames.rs` mux the output as IVF
  and decode it back; `tests/multiref.rs` additionally requires the FFmpeg
  CLI to decode the multi-reference stream to identical framecrc checksums
  (skipped when FFmpeg is absent).
- `examples/ref_gain.rs` measures luma PSNR at matched bytes with
  `multi_ref` on and off.
- Cross-checked against system FFmpeg: `ffmpeg -f ivf -i out.ivf` decodes the
  stream to the same frames as oxmpeg's decoder.
