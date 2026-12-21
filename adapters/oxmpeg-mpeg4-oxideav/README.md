# oxmpeg-mpeg4-oxideav

MPEG-4 Part 2 decoder and encoder adapters for oxmpeg backed by pure-Rust oxideav-mpeg4video (MIT).

## Overview

MPEG-4 Part 2 adapters backed by the pure-Rust `oxideav-mpeg4video` crate (MIT). No
upstream source is copied here; this crate converts between oxmpeg's and oxideav's
frame/packet/parameter types.

## Status

- Registers `OxideavMpeg4DecoderFactory` as a `DecoderFactory`.
- Registers `OxideavMpeg4EncoderFactory` as a `EncoderFactory`.

## Layout

- `src/lib.rs`
