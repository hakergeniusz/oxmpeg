# oxmpeg-ffv1-oxideav

FFV1 decoder and encoder adapters for oxmpeg backed by pure-Rust oxideav-ffv1 (MIT).

## Overview

FFV1 adapters backed by the pure-Rust `oxideav-ffv1` crate (MIT). No upstream source is
copied here; this crate converts between oxmpeg's and oxideav's frame/packet/parameter
types.
FFV1 is lossless. Version 3 streams carry an RFC 9043 configuration record in container
extradata, which both directions pass through verbatim; version 1 streams carry their
parameters inline.

## Status

- Registers `OxideavFfv1DecoderFactory` as a `DecoderFactory`.
- Registers `OxideavFfv1EncoderFactory` as a `EncoderFactory`.
