# oxmpeg

<img src="logo.webp" alt="oxmpeg crab mascot" width="420">

oxmpeg is a pure-Rust rewrite of FFmpeg. It decodes and muxes real media, verifies its output bit-for-bit against FFmpeg's FATE suite, and runs in a video player built with wgpu. This fork is a development experiment in AI-assisted code translation and parallel agent orchestration.

This codebase is derived from two upstream projects:

- [FFmpeg](https://github.com/FFmpeg/FFmpeg): its C source is read first and translated module by module into safe Rust. No bindgen, no c2rust, no FFI.
- [the original wedeo project](https://github.com/sharifhsn/wedeo): the workspace layout, core traits, registry pattern, and verification harness came from there. This fork lives at [hakergeniusz/oxmpeg](https://github.com/hakergeniusz/oxmpeg).

Essentially all code in this fork was written by **OpenCode (Hy4 flash Free)**, directed by a human.

See [STATUS.md](STATUS.md) for a one-page snapshot of the current measured state and links to the detailed gap docs.

## Highlights

- **Bit-exact verification:** 281/283 vectors are bit-exact across four H.264 suites, using FFmpeg framecrc for FATE and ITU reference MD5 for JVT (50/52 FATE CAVLC, 27/27 FATE CABAC, 135/135 JVT-AVC_V1, 69/69 JVT-FR-EXT). The two remaining CAVLC FMO vectors are a reference limitation: FFmpeg cannot decode FMO, while Oxmpeg matches the ITU/JM MD5s; see `H264.md` for details.
- **Native video decoders:** H.264 (281/283 four-suite vectors bit-exact), VP9 (226/226 vectors bit-exact), VP8, MPEG-1/2, FLAC, and HEVC (222/227 vectors bit-exact against FFmpeg; the 5 remaining are reference limitations).
- **Containers:** demuxers for WAV, IVF, MP4/MOV, Matroska/WebM, MPEG-TS, Ogg, FLV, AVI, and raw H.264/HEVC. Muxers for WAV, IVF, MP4/MOV, Matroska/WebM, MPEG-TS, and FLV.
- **Bitstream filters:** H.264 and HEVC MP4-to-Annex B, and AAC ADTS-to-ASC, with registry-driven initialization.
- **Filters:** a DAG-based filter graph with FFmpeg 8 style format negotiation, options, and EOF flush, plus crop, copy, format, fps, flip, pad, and transpose filters.
- **Adapters:** AV1 decoding through pure-Rust `rav1d`; audio through `symphonia`; AV1 encoding through `rav1e`.
- **Player:** `oxmpeg-play` renders video with wgpu and uses ffplay-style A/V sync.

## Performance

"Blazingly fast" is aspirational here. On the historical Phase 7 benchmark
(Big Buck Bunny 1080p, 10 s, 10 runs, measured 2026-04-05), Oxmpeg is about
**12x slower single-threaded** and **16x slower with threading** than FFmpeg:

| Config | Wall | User | System |
|---|---|---|---|
| oxmpeg single-threaded | 18.1s +/-1.2s | 16.7s | 0.59s |
| oxmpeg Phase 7 (auto) | 12.8s +/-1.4s | 20.0s | 0.56s |
| FFmpeg -threads 1 | 1.50s +/-0.09s | 1.74s | 0.04s |
| FFmpeg -threads 0 | 0.80s +/-0.11s | 3.75s | 0.20s |

Threading speedup: oxmpeg **1.42x**, FFmpeg **1.87x**. For playback, that is
still enough for 24fps 1080p with zero drops and A/V sync within +/-40 ms.
Profiling puts motion compensation at ~26.6% and deblocking at ~18.2% of active
CPU; the SSE2 lowpass and deblock-hoist experiments produced no reproducible
wall-clock win. These numbers are a historical snapshot, not a current
benchmark. See [PERF_PROFILE.md](PERF_PROFILE.md).

## Quick start

Requires Rust 1.95+ (the repo pins stable with rustfmt and clippy). `nasm` is needed for the `rav1d` assembly. System `ffmpeg` is needed only for conformance checks.

```bash
git clone https://github.com/hakergeniusz/oxmpeg.git
cd oxmpeg
cargo build --workspace
cargo run --bin oxmpeg-cli -- -codecs
cargo run --bin oxmpeg-framecrc -p oxmpeg-fate -- tests/fate/data/vp9_keyframe_64x64.ivf
```

`-codecs` prints the FFmpeg-style codec registry. The framecrc command prints FFmpeg-compatible per-frame checksums; for the bundled 64x64 VP9 keyframe the first data line is:

```text
0,          0,          0,        1,     6144, 0xd025647b
```

Other useful commands:

```bash
cargo run --bin oxmpeg-cli -- -i input.mp4          # probe, like ffprobe
cargo run --bin oxmpeg-cli -- -i input.mp4 out.wav  # transcode audio
cargo run --bin oxmpeg-play -- video.mp4            # play a file
```

## Verification

Every change is expected to pass these checks:

```bash
cargo fmt --all --check
cargo clippy --all-targets -- -D warnings
cargo test --workspace
python3 scripts/suite_runner.py --suite all --format yuv420p \
  --check-snapshot --snapshot-dir test_suites/baselines
```

For FATE tests that read external vectors, set the read-only asset paths first:

```bash
export FATE_SUITE=/var/cache/zstd5/wedeo-ref/fate-suite
export JVT_VECTORS=/var/cache/zstd5/wedeo-ref/jvt-vectors
```

More focused helpers live in `scripts/`: `conformance_full.py`, `framecrc_compare.py`, `regression_check.py`, `fate_cross_validate.py`, and `fetch_jvt.py`.

## Architecture

```
crates/          framework: core, codec, format, filter, resample, scale, limits
codecs/          native codecs and bitstream filters (h264, vp9, vp8, flac, hevc, mpeg12, ...)
formats/         demuxers and muxers (mp4, wav, ivf, matroska, mpegts, ogg, flv, avi, hevc, ...)
adapters/        pure-Rust external crates (rav1d, rav1e, symphonia)
filters/         filter graph and individual filters
bins/            oxmpeg-cli and oxmpeg-play
tests/fate/      framecrc and FATE/JVT cross-validation harness
scripts/         conformance runners, agent orchestration, crate factory
```

Codecs, formats, filters, and bitstream filters register themselves with `inventory::submit!`, so there is no central codec enum to edit. Each work unit owns one crate. `scripts/new_crate.sh` creates a new work-unit crate, and `scripts/AGENT_PROTOCOL.md` documents the parallel-agent workflow used to build this fork.

## Limitations

This is a development fork, not a drop-in FFmpeg replacement.

- Pixel parity is incomplete only for reference-limited HEVC/H.264 vectors (see [STATUS.md](STATUS.md)) and parts of VP8.
- Native H.264 and HEVC encoders exist alongside adapters such as `rav1e`.
- Network protocols, hardware decoding, subtitles, and seeking in the player are not implemented.
- Performance is well behind C FFmpeg, especially without SIMD on non-aarch64 targets.

The unsafe-code inventory and remaining risks are documented in `docs/SAFETY_AUDIT.md`.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Run the verification commands above before opening a pull request. Commit messages follow Conventional Commits and carry an `Assisted-by:` trailer for AI-authored work.

## License

The project is licensed under `LGPL-2.1-or-later`; see [COPYING.LGPLv2.1](COPYING.LGPLv2.1). Code derived from OxiMedia in `crates/oxmpeg-limits` is Apache-2.0, with attribution in [CREDITS.md](CREDITS.md) and the license text at `crates/oxmpeg-limits/LICENSE-APACHE`. Distributions including that code exercise the "or later" option, so the combined work is LGPL-3.0-or-later while the third-party file keeps its Apache notice.

## Credits

- FFmpeg contributors: the original C implementations and FATE reference behavior.
- Original oxmpeg contributors: the workspace design and initial Rust translation.
- OxiMedia / COOLJAPAN OU (Team Kitasan): allocation guard helpers in `crates/oxmpeg-limits`.
- All development in this fork: OpenCode (Hy4 flash Free).
