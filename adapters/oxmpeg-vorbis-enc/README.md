# oxmpeg-vorbis-enc

Vorbis encoder adapter for oxmpeg backed by pure-Rust vorbis-enc (BSD-3-Clause).

## Overview

Vorbis encoder adapter backed by the pure-Rust `vorbis-enc` crate (BSD-3-Clause, aoTuV
b6.03). No upstream source is copied here.
`vorbis-enc` writes a complete Ogg stream through `std::io::Write` and has no packet-
level API. This adapter captures those bytes, parses Ogg pages back into packets, and
exposes them through oxmpeg's `Encoder` trait. The three Vorbis header packets are
returned as Xiph-laced `extradata`, which is what the Matroska muxer needs for an
`A_VORBIS` track.

## Status

- Registers `OxideavVorbisEncoderFactory` as a `EncoderFactory`.
