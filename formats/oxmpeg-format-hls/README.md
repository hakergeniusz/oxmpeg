# `oxmpeg-format-hls`

- Kind: format (muxer)
- FFmpeg reference: `~/Projects/FFmpeg/libavformat/hlsenc.c`, `hlsplaylist.c`
- Owner: one subagent, this crate directory only

HTTP Live Streaming muxer. The output URL is the media playlist
(`index.m3u8`); the media segments are MPEG-TS files written next to it
(`segment_%03d.ts` by default), each produced by the MPEG-TS muxer from
`oxmpeg-format-mpegts-mux` so every segment starts with its own PAT/PMT.

Segments are cut on keyframes of the reference stream (the first video
stream, otherwise the first stream) once `hls_time` seconds have elapsed,
matching `hls_write_packet()` in `hlsenc.c`. The playlist is an event
playlist (`#EXT-X-PLAYLIST-TYPE:EVENT`) with `#EXT-X-VERSION:3` (float
`EXTINF` durations), `#EXT-X-MEDIA-SEQUENCE:0`, a `#EXT-X-TARGETDURATION`
recomputed from the longest segment, and `#EXT-X-ENDLIST` on trailer. It is
rewritten after every segment (FFmpeg's `hls_window()`), or appended to when
the output is not seekable (a pipe).

Options: `hls_time` (seconds, default 2) and `hls_segment_filename`
(a `%d`-style pattern). FMP4 segments, encryption, variant/master playlists
and sliding windows are not implemented.

Tests live in `src/lib.rs` (unit) and `tests/hls_mux.rs` (end-to-end with
ffprobe/ffmpeg cross-checks).
