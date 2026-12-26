# `oxmpeg-format-mpegps`

- Kind: format (demuxer)
- FFmpeg reference: `libavformat/mpeg.c` (with `mpeg.h`)
- Owner: one subagent, this crate directory only

Pure-Rust MPEG-1/2 Program Stream demuxer:

- Start-code scanning over pack headers (MPEG-1 and MPEG-2 pack layouts),
  system headers and padding streams
- PES header parsing with PTS/DTS extraction, MPEG-1 and MPEG-2 layouts,
  PES extensions (including the VC-1 `0xfd55` id extension) and stuffing
- Program stream map parsing: `es_id` to stream type, used for codec mapping
- Private stream 1 substreams: AC-3, DTS, LPCM/MLP/TrueHD classification,
  DVD subpictures (`0x20-0x3f`), raw AC-3 (`0x0b 0x77`)
- Private stream 2: DVD navigation (PCI/DSI) detection, Sofdec signatures
- Stream discovery by pre-scanning PES headers in `read_header` (oxmpeg fixes
  the stream list at open time; FFmpeg adds streams on demand with
  `AVFMTCTX_NOHEADER`)
- Video codec sniffing for `0x1e0-0x1ef` streams (MPEG-1/2 sequence headers,
  H.264/HEVC NAL units), standing in for FFmpeg's `request_probe`
- `Demuxer` trait (`read_header`/`read_packet`/`seek`), `DemuxerFactory` and
  `inventory::submit!` registration under the name `mpeg`
- Byte seeks (`SeekFlags::BYTE`); timestamp seeks scan PES headers

Parity tests live in `tests/ffmpeg_parity.rs` (ffmpeg/ffprobe required, the
tests skip otherwise).
