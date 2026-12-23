# oxmpeg-format-wav

WAV format demuxer and muxer for oxmpeg.

## Status

- Registers `WavMuxerFactory` as a `MuxerFactory`.
- Registers `WavDemuxerFactory` as a `DemuxerFactory`.
- Registers `W64MuxerFactory` as a `MuxerFactory`.

## Layout

- `src/demux.rs`
- `src/lib.rs`
- `src/mux_tests.rs`
- `src/w64.rs`
