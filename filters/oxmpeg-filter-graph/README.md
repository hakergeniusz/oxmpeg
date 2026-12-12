# `oxmpeg-filter-graph`

- Kind: filter
- FFmpeg reference: `~/Projects/FFmpeg/libavfilter/avfilter.c`
- Owner: one subagent, this crate directory only
- Status: implemented (graph, format negotiation with auto-inserted `scale`/`aresample` converters)

Do not put this work unit in another crate. Conformance tests belong in
`tests/fate/tests/fate_filter_graph.rs`.
