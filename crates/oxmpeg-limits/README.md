# oxmpeg-limits

Checked allocation and dimension guards for untrusted media headers.

## Overview

Shared decode-safety limits (allocation and dimension ceilings).
Image and video decoders size their output buffers from values taken directly out of
attacker-controlled headers. A handful of malformed header bytes can therefore declare
enormous dimensions or element counts, turning a tiny input into either a multi-gigabyte
allocation (OOM / DoS) or, when the product overflows a 32-bit intermediate, an under-
allocated buffer that is then written out of bounds. These helpers centralise the
ceiling and checked-arithmetic guards so every decoder rejects such inputs uniformly.

## API

- `MAX_DIMENSION` const
- `MAX_ALLOC_BYTES` const
- `fn checked_dims(..)`
- `fn check_dimensions(width: usize, height: usize) -> Result<()>`
- `fn checked_count(count: usize, min_elem_bytes: usize, remaining: usize) -> Resul...`

## Status

- See the overview for the documented scope.

## Usage

```rust
use oxmpeg_limits::{check_dimensions, checked_dims};

// 1920x1080 luma plane, one byte per sample.
let elements = checked_dims(1920, 1080, 1, 1).unwrap();
assert_eq!(elements, 1920 * 1080);

// Malformed headers are rejected instead of allocating.
assert!(check_dimensions(0, 1080).is_err());
assert!(check_dimensions(1_000_000, 1080).is_err());
```
