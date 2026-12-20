# oxmpeg-aac-oxideav

AAC decoder and encoder adapters for oxmpeg backed by pure-Rust oxideav-aac (MIT).

## Overview

AAC decoder and encoder adapters backed by the pure-Rust `oxideav-aac` crate (MIT). No
source from it is copied here: the adapter only converts between oxmpeg's and oxideav's
frame/packet/parameter types.
The decoder deliberately sits below Symphonia's AAC decoder so existing bitexact audio
tests keep using the same implementation. The encoder is the first AAC encoder in
oxmpeg.

## API

- `OxideavAacDecoder` struct
- `OxideavAacEncoder` struct

## Status

- Registers `OxideavAacDecoderFactory` as a `DecoderFactory`.
- Registers `OxideavAacEncoderFactory` as a `EncoderFactory`.
