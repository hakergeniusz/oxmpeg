# `oxmpeg-format-flv-demux`

- Kind: format
- FFmpeg reference: `~/Projects/FFmpeg/libavformat/flvdec.c`
- Owner: one subagent, this crate directory only
- Status: implemented (tag parsing, AVC/AAC/HEVC/AV1/VP9/Opus/FLAC/AC-3,
  AMF metadata and keyframe index, timestamp/byte seek)

Do not put this work unit in another crate. Conformance tests belong in
`tests/fate/tests/fate_format_flv_demux.rs`; seeking and mux -> demux
roundtrip tests also live in this crate's own test suite.
