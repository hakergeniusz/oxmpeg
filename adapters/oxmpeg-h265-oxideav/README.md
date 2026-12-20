# oxmpeg-h265-oxideav

HEVC decoder and encoder adapters for oxmpeg backed by pure-Rust oxideav-h265 (MIT).

## Overview

HEVC decoder and encoder adapters backed by the pure-Rust `oxideav-h265` crate (MIT). No
source from it is copied here: the adapter only converts between oxmpeg's and oxideav's
frame/packet/parameter types.
The decoder is registered above oxmpeg's partial native HEVC port so real streams use
the conformance-tested implementation. The encoder is the only HEVC encoder in oxmpeg.

## API

- `OxideavHevcDecoder` struct
- `OxideavHevcEncoder` struct

## Status

- Registers `OxideavHevcDecoderFactory` as a `DecoderFactory`.
- Registers `OxideavHevcEncoderFactory` as a `EncoderFactory`.
