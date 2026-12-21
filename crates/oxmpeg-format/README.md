# oxmpeg-format

Format framework for oxmpeg (libavformat equivalent).

## API

- `context` module
- `demuxer` module
- `http` module
- `id3v2` module
- `io` module
- `muxer` module
- `pipe` module
- `protocol` module
- .. (full list in `src/lib.rs`)

## Status

- Registers `HttpProtocol` as a `Protocol`.
- Registers `HttpsProtocol` as a `Protocol`.
- Registers `PipeProtocol` as a `Protocol`.
- Registers `TcpProtocol` as a `Protocol`.
