# oxmpeg-rav1d

rav1d AV1 decoder adapter for oxmpeg.

## Overview

rav1d AV1 decoder adapter for oxmpeg.
Wraps the `rav1d` crate (pure Rust AV1 decoder, port of dav1d) behind oxmpeg's `Decoder`
trait, following the same pattern as `oxmpeg-symphonia`.
Every 8/10/12-bit AV1 layout maps onto an existing oxmpeg `PixelFormat`:
4:2:0/4:2:2/4:4:4 at 8, 10 and 12 bits, plus 8/10/12-bit monochrome.
Both AV1 post-decode steps are performed inside rav1d before a picture reaches this
adapter, in the spec's order (decode -> superres -> grain):
- Super-resolution is applied by rav1d's decode pipeline, so `Dav1dPicture::p.w` is
  already the upscaled width.
- Film grain is applied by default; set the `apply_grain` codec option to `false` to
  export the parsed parameters as `FilmGrainParams` frame side data instead.

## API

- `Rav1dAv1DecoderFactory` struct

## Status

- Registers `Rav1dAv1DecoderFactory` as a `DecoderFactory`.
