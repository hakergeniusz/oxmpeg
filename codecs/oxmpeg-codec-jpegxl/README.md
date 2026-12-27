# oxmpeg-codec-jpegxl

JPEG XL header/entropy parser and modular still decoder for oxmpeg (M2b; VarDCT unsupported).

## Overview

JPEG XL header parser for oxmpeg - milestone M1 slice.
Pure-Rust, no FFI. This crate currently parses only what precedes any entropy-coded
data:
- bare codestreams (FF 0A signature) and ISOBMFF containers (signature box, ftyp, jxlc,
indexed jxlp, largesize and size-0 boxes),
- the image header: size (xsize/ysize), orientation, intrinsic and preview sizes,
animation header, bit depth, extra channels incl. alpha, colour encoding bundle (colour
space / white point / primaries / transfer characteristics, with the ICC-profile flag
recorded),
- the first frame header prefix: type, encoding (VarDCT vs modular), flags, upsampling,
group size shift, pass count, crop rectangle, blend modes, duration, last-frame flag
and frame name.

## API

- `bitstream` module
- `container` module
- `entropy` module
- `error` module
- `frame` module
- `header` module
- `modular` module
- `vardct` module
- .. (full list in `src/lib.rs`)

## Status

- M2b adds modular still decoding (`modular::decode_input`): DC-global, DC and AC modular groups with MA-tree predictors (including the weighted predictor), RCT, palette and squee...
- M3 (first slice) adds VarDCT section decoding (`vardct::decode_vardct_sections`): DC-global scalar fields (DC quant, quantizer, block-context map, CfL DC factors), DC-group quan...
