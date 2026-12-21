# oxmpeg-codec-png

PNG still-image codec for oxmpeg (native, pure Rust).

## Overview

PNG still-image codec for oxmpeg (native, pure Rust).
A packet is one complete PNG file (signature through IEND), mirroring FFmpeg's `png`
codec feeding the `image2`/`png` muxer: the encoder turns a video frame into a whole PNG
file, the decoder turns a whole PNG file back into one frame.
Format coverage (decoder):
- color types 0 (gray), 2 (RGB), 3 (palette), 4 (gray+alpha), 6 (RGBA)
- bit depths per the PNG spec (gray 1/2/4/8/16, palette 1/2/4/8, RGB/RGBA/gray+alpha
8/16)

## API

- `fn decode_png(data: &[u8]) -> Result<Frame>`
- `FilterChoice` enum
- `fn encode_png(frame: &Frame, compression_level: u32, filter: FilterChoice) -> Re...`

## Status

- Known gaps (M1): APNG frames beyond the first image are not decoded (a leading `acTL`/`fcTL` sequence still decodes its default image via IDAT); iCCP/cICP color metadata other t...
- Registers `PngDecoderFactory` as a `DecoderFactory`.
- Registers `PngEncoderFactory` as a `EncoderFactory`.
