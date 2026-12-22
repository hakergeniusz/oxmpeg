# oxmpeg-play

Simple video player for oxmpeg (decode + display).

## Status

- No documented status markers.

## Usage

```sh
oxmpeg-play <input-file> [--scale N] [--sid N | --no-sub] [--chapter N]

# Headless modes (no window, no audio device):
oxmpeg-play <input-file> --chapter-test [--chapter N]
oxmpeg-play <input-file> --seek-test [--seek-chapter INDEX] [--seek-at SECONDS]...
oxmpeg-play <input-file> --sub-test [--sid N]
```

`--chapter N` (0-based) starts playback at the N-th chapter's start time.

## Chapter navigation

- Chapters are read from the input container (Matroska/MP4 metadata).
- The current chapter title is shown in the window title and printed when the
  chapter changes.
- `PageUp` / `n`: next chapter.
- `PageDown` / `p`: previous chapter.
- With at most one chapter, both keys seek 10 minutes in that direction
  (ffplay behavior).
- `--chapter-test` lists every chapter (`[index] start=... title=...`) and
  resolves `--chapter N` to the seek target, without opening a window.

## Layout

- `src/main.rs`
- `src/seek.rs`
- `src/subtitle.rs`
- `tests/chapters.rs`
- `tests/subtitle_smoke.rs`
