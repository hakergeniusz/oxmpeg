# oxmpeg-encoder-h264

H.264/AVC encoder for oxmpeg.

## Overview

H.264/AVC encoder for oxmpeg: Baseline CAVLC by default, Main profile CABAC with the
`entropy=cabac` option.
Pictures are coded as single-slice IDR I pictures, P pictures, or (with the `bframes`
option) B pictures. The first picture is an IDR; later pictures are P pictures (unless
the `gop` option asks for periodic IDRs) that predict from the decoded picture buffer,
with B pictures between them when enabled. The `refs` option keeps several references
and lets P partitions select among them by rate-distortion.
Intra macroblocks are coded as I_16x16, I_4x4, I_8x8 or I_PCM (H.264
7.3.4), chosen per macroblock by rate-distortion: intra 16x16 prediction
(V/H/DC/plane) with the luma DC Hadamard, or I_NxN with a per-block mode
decision over the nine Intra_4x4 / Intra_8x8 modes (most-probable-mode
syntax) and the 4x4 or 8x8 luma transform, plus the 8x8 intra chroma
prediction.

## Status

- Registers `H264EncoderFactory` as a `EncoderFactory`.
