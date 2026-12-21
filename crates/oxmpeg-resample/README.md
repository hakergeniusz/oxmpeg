# oxmpeg-resample

Audio resampling for oxmpeg (libswresample equivalent).

## API

- `Quality` enum
- `Resampler` struct

## Status

- Library crate with no `inventory` registration.

## Usage

```rust
use oxmpeg_resample::{Quality, Resampler};

let mut rs = Resampler::new(48_000, 44_100, 1, Quality::Normal).unwrap();
assert_eq!(rs.from_rate(), 48_000);
assert_eq!(rs.to_rate(), 44_100);
let out = rs.process(&[0.0f32; 1024]).unwrap();
let rest = rs.flush().unwrap();
let _ = (out, rest);
```
