# oxmpeg-subtitle-oxideav

Text subtitle (SRT/WebVTT) decoder and encoder adapters for oxmpeg backed by pure-Rust oxideav-subtitle (MIT).

## Overview

Text subtitle (SubRip / WebVTT) decoder and encoder adapters backed by the pure-Rust
`oxideav-subtitle` crate (MIT). No upstream source is copied here: the adapter only
converts between oxmpeg's and oxideav's packet/frame/cue types.
`oxideav-subtitle` 0.1.5 (MIT, https://github.com/OxideAV/oxideav-subtitle, author Mark
Karpeles) is used as a Cargo dependency only. This adapter crate is LGPL-2.1-or-later,
like the rest of oxmpeg. The dependency is built with `default-features = false`: the
`text` feature (TrueType shaping via `oxideav-scribe` and rasterisation via `oxideav-
raster`) is not needed for cue parsing / emission.

## API

- `OxideavTextSubtitleDecoder` struct
- `OxideavTextSubtitleEncoder` struct

## Status

- Registers `SRT_DECODER_FACTORY` as a `DecoderFactory`.
- Registers `WEBVTT_DECODER_FACTORY` as a `DecoderFactory`.
- Registers `SRT_ENCODER_FACTORY` as a `EncoderFactory`.
- Registers `WEBVTT_ENCODER_FACTORY` as a `EncoderFactory`.
