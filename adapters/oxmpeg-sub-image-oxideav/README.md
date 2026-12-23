# oxmpeg-sub-image-oxideav

Bitmap subtitle (PGS/DVB/VobSub) decoder and encoder adapters for oxmpeg backed by pure-Rust oxideav-sub-image (MIT).

## Overview

Bitmap subtitle (PGS, DVB subtitles, VobSub) adapters backed by the pure-Rust `oxideav-
sub-image` crate (MIT). No upstream source is copied here: the adapter converts between
oxmpeg's packet/video-frame types and oxideav's packet/frame types.
`oxideav-sub-image` 0.0.9 (MIT, https://github.com/OxideAV/oxideav-sub-image, author
Mark Karpeles) is used as a Cargo dependency only. This adapter crate is LGPL-2.1-or-
later. The upstream crate decodes PGS (`.sup`), DVB subtitles and VobSub to RGBA video
frames; it encodes PGS and DVB subtitles. VobSub encoding does not exist upstream.
PGS uses `CodecId::SubPgs` (name `pgs_oxideav`, priority 50), VobSub uses
`CodecId::SubDvdSubtitle` (name `vobsub_oxideav`, priority 40) and DVB
subtitles use `CodecId::SubDvbSubtitle`.

## API

- `OxideavBitmapSubtitleDecoder` struct
- `OxideavBitmapSubtitleEncoder` struct

## Status

- Registers `PGS_DECODER_FACTORY` as a `DecoderFactory`.
- Registers `DVB_DECODER_FACTORY` as a `DecoderFactory`.
- Registers `VOBSUB_DECODER_FACTORY` as a `DecoderFactory`.
- Registers `PGS_ENCODER_FACTORY` as a `EncoderFactory`.
- Registers `DVB_ENCODER_FACTORY` as a `EncoderFactory`.
