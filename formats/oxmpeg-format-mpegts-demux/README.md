# `oxmpeg-format-mpegts-demux`

- Kind: format (demuxer)
- FFmpeg reference: `FFmpeg/libavformat/mpegts.c` (with `mpegts.h`)
- Owner: one subagent, this crate directory only

Pure-Rust MPEG-2 Transport Stream demuxer:

- 188/192/204-byte packet synchronisation and `analyze()`-based packet-size detection
- PSI section reassembly with CRC-32/MPEG-2 validation, PAT and PMT parsing
- SDT parsing: service descriptors fill `Program` metadata (`service_name`,
  `service_provider`, `service_type`), decoded from DVB strings (UTF-8 marker
  exact, single-byte encodings mapped byte-for-byte)
- EIT parsing (PID 0x12, table ids 0x4E..0x6F: present/following and schedule):
  events with event id, start time (MJD + BCD -> Unix epoch), duration,
  running status and the short event, extended event and content descriptors,
  exposed as `ProgramEvent`s through `Demuxer::program_events()` and
  `InputContext::program_events()`, deduplicated per service/event id
- PID-to-stream mapping with stream-type to `CodecId` conversion (H264, HEVC,
  MPEG-2 video, MP3, AAC, AC-3/E-AC-3, AV1/Opus via registration descriptors)
- AC-3/E-AC-3 descriptor mapping (DVB 0x6a/0x7a, ATSC 0x81) for private-data
  streams whose codec is not named by the stream type
- ATSC A/65 caption service descriptors (0x86) on PMT elementary streams: each
  announced CEA-608/708 service is stored as `caption_service_<n>` stream
  metadata (`language`, `digital_cc`, `cc_number`, `easy_reader`,
  `wide_aspect_ratio`), and a private-data (0x06) caption stream is mapped to
  the CEA-608/CEA-708 codec. Stream type 0x86 (SCTE-35) is not a caption
  stream.
- PES assembly with PTS/DTS extraction, PES length handling and padding skip
- `Demuxer` trait (`read_header`/`read_packet`/`seek`), `DemuxerFactory` and
  `inventory::submit!` registration under the name `mpegts`

Conformance tests live in `tests/fate/tests/fate_format_mpegts_demux.rs`;
`tests/ac3_demux.rs` covers AC-3/E-AC-3 TS demuxing against ffprobe.
