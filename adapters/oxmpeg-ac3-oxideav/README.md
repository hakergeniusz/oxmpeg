# oxmpeg-ac3-oxideav

AC-3 and E-AC-3 decoder/encoder adapters backed by pure-Rust oxideav-ac3 (MIT).

## Overview

AC-3 and E-AC-3 adapters backed by the pure-Rust `oxideav-ac3` crate (MIT). No upstream
source is copied here: this crate only converts between oxmpeg's and oxideav's
frame/packet/parameter types.
Both codecs are self-describing syncframes, so no extradata is needed.

## Status

- See the overview for the documented scope.

## Layout

- `src/lib.rs`
