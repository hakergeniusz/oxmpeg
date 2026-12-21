# oxmpeg-prores-oxideav

ProRes decoder and encoder adapters for oxmpeg backed by pure-Rust oxideav-prores (MIT).

## Overview

ProRes adapters backed by the pure-Rust `oxideav-prores` crate (MIT). No upstream source
is copied here; this crate converts between oxmpeg's and oxideav's
frame/packet/parameter types.
ProRes is self-describing (profile travels in the container's sample-entry FourCC), so
neither codec needs extradata.

## Status

- Registers `OxideavProresDecoderFactory` as a `DecoderFactory`.
- Registers `OxideavProresEncoderFactory` as a `EncoderFactory`.
