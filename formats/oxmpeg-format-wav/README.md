# oxmpeg-format-wav

WAV format demuxer and muxer for oxmpeg.

Containers: RIFF/WAVE, RIFX (big-endian RIFF), RF64/BW64 and Sony Wave64
(`w64`). The demuxer accepts all of them; the muxer writes RIFF by default,
RF64 via the `rf64` option, RIFX for big-endian PCM codecs and Wave64 through
the separate `w64` muxer.

## Status

- Registers `WavMuxerFactory` as a `MuxerFactory`.
- Registers `WavDemuxerFactory` as a `DemuxerFactory`.
- Registers `W64MuxerFactory` as a `MuxerFactory`.

## Layout

- `src/demux.rs`
- `src/lib.rs`
- `src/mux_tests.rs`
- `src/w64.rs`
