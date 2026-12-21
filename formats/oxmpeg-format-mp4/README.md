# oxmpeg-format-mp4

MP4/MOV format demuxer and muxer for oxmpeg.

## API

- `demuxer` module
- `muxer` module

## Status

- Registers `Mp4MuxerFactory` as a `MuxerFactory`.
- Registers `Mp4DemuxerFactory` as a `DemuxerFactory`.

## Layout

- `src/atoms.rs`
- `src/boxes.rs`
- `src/demuxer.rs`
- `src/hvcc.rs`
- `src/lib.rs`
- `src/muxer.rs`
