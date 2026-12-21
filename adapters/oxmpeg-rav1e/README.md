# oxmpeg-rav1e

rav1e AV1 encoder adapter for oxmpeg.

## Overview

rav1e AV1 encoder adapter for oxmpeg.
Wraps the `rav1e` crate (pure Rust AV1 encoder) behind oxmpeg's `Encoder` trait,
following the same adapter pattern as `oxmpeg-rav1d` for decoding.
8-bit YUV420p only. 10-bit (`Context<u16>`) can be added later.

## API

- `fn create_av1_encoder(builder: EncoderBuilder) -> Result<(Box<dyn Encoder>, Vec<...`

## Status

- Registers `Rav1eAv1EncoderFactory` as a `EncoderFactory`.
