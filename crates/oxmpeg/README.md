# oxmpeg

AI-generated Rust rewrite of FFmpeg — a pure-Rust multimedia framework for
decoding, encoding, demuxing, and muxing audio and video.

No bindgen, no c2rust, no FFI. Licensed under LGPL-2.1-or-later (same as
FFmpeg). Verification target: bit-for-bit output parity with FFmpeg's FATE
test suite.

## Quick start

```rust,no_run
use oxmpeg::{InputContext, CodecParameters, DecoderBuilder, Error};

fn main() -> oxmpeg::Result<()> {
    let mut input = InputContext::open("video.mp4")?;
    let stream = &input.streams[0];
    let mut decoder = DecoderBuilder::new(stream.codec_params.clone()).open()?;

    loop {
        match input.read_packet() {
            Ok(packet) => {
                decoder.send_packet(Some(&packet))?;
                while let Ok(frame) = decoder.receive_frame() {
                    // Process decoded frame...
                    let _ = frame;
                }
            }
            Err(Error::Eof) => break,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}
```

## Status

- **H.264 progressive**: 77/77 decodable FATE vectors, bit-exact (two FMO CAVLC vectors produce no frames in either decoder)
- **H.264 FRext**: 44/69 JVT vectors passing
- **HEVC**: 83/227 conformance vectors bit-exact (native port)
- **VP9**: 226/226 vectors bit-exact
- **Audio**: PCM native + Symphonia adapter (AAC, FLAC, MP3, Vorbis, Opus)
- **Formats**: MP4/MOV, WAV, H.264 Annex B raw bitstream

See the [repository](https://github.com/sharifhsn/wedeo) for full status
and architecture details.

## Feature flags

`oxmpeg` re-exports the workspace behind per-crate feature flags. The default
set covers common playback (`h264`, `pcm`, `wav`, `h264-format`, `mp4`,
`symphonia`, `png`); `full` enables every implementation the facade can link.
The complete list is documented in the crate docs (`src/lib.rs`).

AV1 decoding via rav1d is not part of the facade because it depends on a
git-only crate; depend on `oxmpeg-rav1d` directly to use it.

## License

LGPL-2.1-or-later
