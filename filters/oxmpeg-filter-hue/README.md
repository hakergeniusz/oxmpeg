# `oxmpeg-filter-hue`

- Kind: filter
- FFmpeg reference: `~/Projects/FFmpeg/libavfilter/vf_hue.c`, `libavfilter/vf_eq.c`
- Owner: one subagent, this crate directory only
- Status: implemented (hue + eq, inventory registration, unit/FATE tests)

Do not put this work unit in another crate. Conformance tests belong in
`tests/fate/tests/fate_filter_hue.rs` and `tests/fate/tests/fate_filter_eq.rs`.

Supported formats are the 8-bit planar subset named in the module docs:
`yuv420p`, `yuv422p`, `yuv444p` for `hue`, plus `gray8` for `eq`.
