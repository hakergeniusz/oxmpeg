# `oxmpeg-bsf-extract-extradata`

- Kind: bsf
- FFmpeg reference: `libavcodec/bsf/extract_extradata.c`
- Status: implemented for H.264 Annex B (`extract_extradata_h2645`):
  SPS/PPS are copied into `AV_PKT_DATA_NEW_EXTRADATA` side data, optionally
  removed from the packet (`remove=1`).

Only the H.264 branch of the FFmpeg filter is ported. Unit and parity tests
live in `src/lib.rs`; the CLI end-to-end test is
`bins/oxmpeg-cli/tests/cli_compat.rs::extract_extradata_bsf_removes_parameter_sets_end_to_end`.
