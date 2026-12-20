# oxmpeg-core

Core types for oxmpeg (libavutil equivalent).

## API

- `buffer` module
- `channel_layout` module
- `chroma_location` module
- `codec_id` module
- `color_primaries` module
- `color_trc` module
- `error` module
- `frame` module
- .. (full list in `src/lib.rs`)

## Status

- Library crate with no `inventory` registration.

## Usage

```rust
use oxmpeg_core::{Frame, Packet, PixelFormat, Rational, SampleFormat};

let pkt = Packet::from_slice(&[0u8; 16]);
assert_eq!(pkt.data.size(), 16);

let frame = Frame::new_video(320, 240, PixelFormat::Yuv420p);
assert!(frame.is_video());
assert_eq!(frame.video().unwrap().width, 320);

let tb = Rational::new(1, 1000);
assert_eq!((tb.num, tb.den), (1, 1000));
let _ = SampleFormat::S16;
```
