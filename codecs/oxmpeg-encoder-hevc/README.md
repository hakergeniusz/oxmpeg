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
16x16 luma transform block into 8x8 blocks when that is rate-distortion cheaper,
and with `tu_depth = 2` an 8x8 block can split again into 4x4 TUs; the 4x4 chroma
of such a node is carried and coded once at its last 4x4 child, exactly like the
decoder's `blk_idx == 3` path (`max_transform_hierarchy_depth_intra`, default
`tu_depth = 1`; 0 forces a single TU).

## Status

- Registers `HevcEncoderFactory` as a `EncoderFactory`.
