# oxmpeg-nvcodec

NVIDIA NVDEC hardware decoder adapter for oxmpeg.

## Overview

NVIDIA NVDEC hardware decoder adapter for oxmpeg.
The adapter is an optional, explicit-only hardware path: its decoder factory registers
at priority 40, below the pure-Rust/native decoders (priority 100), so it is never
selected unless a caller asks for it by name. Per the project hardware policy it is
feature-gated and never replaces the software decoders.
* With default features the crate only provides the hand-written FFI layout definitions
in [`ffi`] (checked against the C headers by unit tests) and registers nothing.
* The `nvdec` feature enables the runtime loader, [`probe`], the H.264
decode session (parser, decoder, frame download) and the decoder factory.

## API

- `ffi` module
- `NvCodec` enum
- `CodecCaps` struct
- `NvDecCapabilities` struct
- `fn probe() -> Option<NvDecCapabilities>`

## Status

- M1 decodes 8-bit 4:2:0 H.264 to `yuv420p` frames. Other formats are rejected with a "not yet implemented" error rather than silently decoded by the software path.
- Registers `NvDecDecoderFactory` as a `DecoderFactory`.
