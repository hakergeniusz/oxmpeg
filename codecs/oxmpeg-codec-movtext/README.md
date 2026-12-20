# oxmpeg-codec-movtext

3GPP timed text (mov_text/tx3g) subtitle codec for oxmpeg.

## Overview

3GPP TS 26.245 timed-text (`mov_text` / `tx3g`) subtitle codec.
The decoder is translated from FFmpeg's `libavcodec/movtextdec.c` and the encoder from
`libavcodec/movtextenc.c`. A tx3g sample is `uint16 text_length`, the UTF-8 text, then a
sequence of boxes (`styl`, `hlit`, `hclr`, `twrp`); the MP4 sample entry carries a
configuration blob with the default style and the `ftab` font table (`ISO/IEC 14496-12`
timed-text sample entry, `ISO/IEC 14496-30`).
`oxmpeg_core::Frame` has no subtitle variant, so the inventory-registered
`Decoder`/`Encoder` facade carries one cue per zero-sized video frame, following the

## API

- `MovTextDecoder` struct
- `MovTextEncoder` struct

## Status

- Registers `MovTextDecoderFactory` as a `DecoderFactory`.
- Registers `MovTextEncoderFactory` as a `EncoderFactory`.
