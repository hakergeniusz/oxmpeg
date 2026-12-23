# oxmpeg-encoder-vp9

Native pure-Rust VP9 encoder.

## Overview

VP9 encoder for oxmpeg.
M1 codes one intra keyframe as a single tile: superblocks use a 4x4 transform size, a
searched DC/V/H/TM luma intra mode (DC for chroma) and a quantised residual, partitioned
exactly as the decoder's edge rules require. The bitstream is written as the exact
inverse of `oxmpeg-codec-vp9`'s parser, which is the normative reference here:
[`bool_encoder`] mirrors `bool_decoder.rs`, [`header`] mirrors `header.rs`, [`coeff`]
mirrors `decode_coeffs_block` and [`tile`] mirrors the keyframe path of `block.rs`
(including its above/left neighbour context updates). [`forward`] is the transpose of
the decoder's inverse transforms, and `residual` reconstructs in a closed loop with
the decoder's own prediction and inverse transform so the encoder's reference equals
what the decoder builds.

## Status

- Registers `Vp9EncoderFactory` as a `EncoderFactory`.
