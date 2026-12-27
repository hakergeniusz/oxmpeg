# oxmpeg-ass-oxideav

ASS/SSA subtitle decoder and encoder adapters for oxmpeg backed by pure-Rust oxideav-ass (MIT).

## Overview

ASS/SSA subtitle decoder and encoder adapters backed by the pure-Rust `oxideav-ass`
crate (MIT). No upstream source is copied here: the adapter converts between oxmpeg's
packet/frame/subtitle types and oxideav's packet/frame/cue types.
`oxideav-ass` 0.0.11 (MIT, https://github.com/OxideAV/oxideav-ass, author Mark Karpeles)
is used as a Cargo dependency only. It also depends on `oxideav-subtitle` (MIT) for the
shared `SubtitleCue` IR and the `segments_to_ass_text` writer used here. Both are built
with default features off; this adapter crate is LGPL-2.1-or-later.
`oxmpeg_core::Frame` has no subtitle variant. The inventory-registered
`Decoder`/`Encoder` facade carries one cue per zero-sized video frame:
plane 0 holds the ASS dialogue text (override tags re-emitted verbatim),
`pts`/`duration` are microseconds, and metadata keeps the style name and,
for ASS input, the canonical container payload
(`<readorder>,<layer>,<Style>,...`) so a decode/encode cycle is lossless.

## API

- `OxideavAssDecoder` struct
- `OxideavAssEncoder` struct

## Status

- Registers `AssDecoderFactory` as a `DecoderFactory`.
- Registers `AssEncoderFactory` as a `EncoderFactory`.
