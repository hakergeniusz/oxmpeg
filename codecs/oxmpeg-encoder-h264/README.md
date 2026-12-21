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
Intra macroblocks are coded as I_16x16, I_4x4, I_8x8 or I_PCM (H.264 7.3.4), chosen per

## Status

- Registers `H264EncoderFactory` as a `EncoderFactory`.
