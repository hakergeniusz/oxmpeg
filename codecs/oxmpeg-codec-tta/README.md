# oxmpeg-codec-tta

Native pure-Rust TTA (True Audio) decoder (FFmpeg libavcodec/tta.c).

## Overview

Native pure-Rust TTA (True Audio) decoder.
FFmpeg reference: `libavcodec/tta.c` (with `ttadata.c` and `ttadsp.c`). TTA is a
lossless audio codec: a per-channel hybrid adaptive filter followed by a Rice-like
adaptive coding of the residual, with fixed-order prediction and an inter-channel
decorrelation step.

## Status

- Registers `TtaDecoderFactory` as a `DecoderFactory`.
