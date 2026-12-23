# oxmpeg-codec-h264

H.264/AVC video codec for oxmpeg.

## API

- `asm_dispatch` module
- `asm_ffi` module
- `cabac` module
- `cabac_tables` module
- `cavlc` module
- `cavlc_tables` module
- `deblock` module
- `decoder` module
- .. (full list in `src/lib.rs`)

## Status

- Registers `H264DecoderFactory` as a `DecoderFactory`.
- Registers `H264StreamInfoProbe` as a `StreamInfoProbe`.
