# oxmpeg-h264-rusty

H.264 encoder adapter for oxmpeg backed by the pure-Rust rusty_h264 encoder (BSD-2-Clause).

## Overview

H.264 encoder adapter backed by the pure-Rust `rusty_h264-encoder` crate.
The encoder itself is BSD-2-Clause and is used as an external dependency; no source from
it is copied here. This adapter (the oxmpeg `Encoder` glue, Annex-B to AVCC
packetization and avcC construction) is LGPL-2.1-or-later, like the rest of oxmpeg. The
upstream crate is built with `default-features = false` so it does not install a
process-wide allocator; the `asm` feature enables the upstream SIMD fast path
(BSD-2-Clause, credited in `CREDITS.md`).
FFmpeg has no native H.264 encoder, so there is no C source to port here.

## API

- `RustyH264Encoder` struct
- `fn create_h264_encoder(builder: &EncoderBuilder) -> Result<(Box<dyn Encoder>, Ve...`

## Status

- Registers `RustyH264EncoderFactory` as a `EncoderFactory`.
