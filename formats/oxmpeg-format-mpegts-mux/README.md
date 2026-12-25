# `oxmpeg-format-mpegts-mux`

- Kind: format (muxer)
- FFmpeg reference: `FFmpeg/libavformat/mpegtsenc.c`
- Owner: one subagent, this crate directory only

Pure-Rust MPEG-2 Transport Stream muxer translated from FFmpeg's
`mpegtsenc.c`. Writes 188-byte packets, PAT/PMT/SDT sections with
CRC-32/MPEG-2, PES packets with PTS/DTS, stream IDs for H.264/AAC/MP3,
continuity counters and PCR on the first video PID.

By default one DVB service is written (program 1, PMT on 0x1000, PCR on the
first video PID). `Muxer::set_programs()` accepts `Program` metadata and
writes one service per program: the PAT program number comes from the
program, the PMT PID and PCR PID are honoured when set (otherwise PMT
0x1000+index and the program's first video stream), and each PMT lists only
the program's streams. Service names come from the `service_name`/`title`
and `service_provider` program metadata tags; for the default single service
the same tags are read from `Muxer::set_metadata()` (FFmpeg's
`AVFormatContext` metadata).

Data streams with `CodecId::TimedId3` are muxed like FFmpeg's
`AV_CODEC_ID_TIMED_ID3`: stream type `0x15` (metadata), PES stream id
`0xbd` (private stream 1), the data alignment indicator in the PES header,
and the ID3 metadata descriptor (`0x26`) in the PMT.

A PCR PID that is not one of the output streams (a dedicated PCR PID in
`0x0020..=0x1FFA`) is carried in adaptation-only packets on its own PID every
20 ms of PCR time, like FFmpeg's `mpegts_insert_pcr_only_pid()`. The PCR
value there comes from the packet DTS rather than FFmpeg's VBR mux-rate
estimate, which is the only deliberate divergence.

The PSI options `mpegts_transport_stream_id`, `mpegts_original_network_id`,
`mpegts_service_id`, `mpegts_service_type`, `mpegts_pmt_start_pid` and
`tables_version` are applied through `Muxer::set_option()` (a dedicated PCR
PID stays available through `Program::pcr_pid`). Other MPEG-TS options
(`latm`, `system_b`, `m2ts`, `nit`, `resend_headers`, `mpegts_start_pid`,
`mpegts_pcr_pid`) are still not exposed by the frozen `Muxer` trait.

Tests live in `src/lib.rs` (unit) and
`tests/fate/tests/fate_format_mpegts_mux.rs` (FATE).
