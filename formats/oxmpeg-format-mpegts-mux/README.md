# `oxmpeg-format-mpegts-mux`

- Kind: format (muxer)
- FFmpeg reference: `~/Projects/FFmpeg/libavformat/mpegtsenc.c`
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
and `service_provider` program metadata tags.

MPEG-TS options (`latm`, `system_b`, `m2ts`, `nit`, `resend_headers`, a
dedicated PCR-only PID) are still not exposed by the frozen `Muxer` trait.

Tests live in `src/lib.rs` (unit) and
`tests/fate/tests/fate_format_mpegts_mux.rs` (FATE).
