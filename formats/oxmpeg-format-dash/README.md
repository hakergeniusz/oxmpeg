# oxmpeg-format-dash

MPEG-DASH muxer, translated from FFmpeg's `libavformat/dashenc.c`.

The output URL is the MPD manifest (`manifest.mpd`). Media segments are
MPEG-TS files written next to it (`chunk-$Number%05d$.ts` by default), one
fresh MPEG-TS muxer per segment so every segment starts with its own PAT/PMT.
The segments are multiplexed: every `Representation` in the MPD points at the
same segment files, which carry all output streams. Segments are cut on
keyframes of the reference stream (the first video stream, otherwise the first
stream) once `seg_duration` seconds have elapsed.

The manifest is a static MPD (`type="static"`) with one `Period`, one
`AdaptationSet` per stream and a `SegmentTemplate` carrying a
`SegmentTimeline`. It is rewritten after every segment and finalized on
trailer, when `mediaPresentationDuration` is exact.

Supported options: `seg_duration` (seconds, default 5) and `media_seg_name`
(a DASH template with `$Number$` or `$Number%0Nd$`).
