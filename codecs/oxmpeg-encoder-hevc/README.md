# oxmpeg-encoder-hevc

HEVC/H.265 intra encoder for oxmpeg.

## Overview

HEVC / H.265 encoder for oxmpeg: IDR intra, P and B pictures.
Pictures are single-slice 16x16-CTU pictures, producing Annex B output with in-band
VPS/SPS/PPS. The first picture is an IDR_W_RADL intra picture; later anchors are P
pictures and, with the `bframes` option set, the pictures between two anchors are B
pictures coded in a pyramid (the second B predicts from the first), with L0/L1 reference
lists derived exactly like the decoder's `slice_rpl` and display-order output via the
SPS reorder fields. Each CTB is one unsplit 16x16 coding unit coded as 2Nx2N intra,
merge/skip or AMVP inter (L0, L1 or bi-predicted). The residual quadtree splits the

## Status

- Registers `HevcEncoderFactory` as a `EncoderFactory`.
