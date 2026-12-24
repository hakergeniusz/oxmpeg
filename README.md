# oxmpeg

[![CI](https://github.com/hakergeniusz/oxmpeg/actions/workflows/ci.yml/badge.svg)](https://github.com/hakergeniusz/oxmpeg/actions/workflows/ci.yml)

<img src="logo.webp" alt="oxmpeg crab mascot" width="420">

**A pure-Rust rewrite of FFmpeg, verified bit-for-bit against FFmpeg's own conformance suite.**

oxmpeg decodes and muxes real media, checks its output against FFmpeg's FATE suite and the ITU reference vectors, and ships a wgpu-based video player. It is an in-progress, conformance-tested rewrite - not a drop-in FFmpeg replacement. No bindgen, no c2rust, no FFI: the C source is read first and translated module by module into safe Rust. This fork is a development experiment in AI-assisted code translation and parallel agent orchestration.

This codebase is derived from two upstream projects:

- [FFmpeg](https://github.com/FFmpeg/FFmpeg): its C source is read first and translated module by module into safe Rust.
- [the original wedeo project](https://github.com/sharifhsn/wedeo): the workspace layout, core traits, registry pattern, and verification harness came from there. This fork lives at [hakergeniusz/oxmpeg](https://github.com/hakergeniusz/oxmpeg).

Nearly all code in this fork was written by **OpenCode**, without hand-written human code (dependencies excluded).

Latest release: **v0.5.0**. See [STATUS.md](STATUS.md) for the measured state and [CODECS.md](CODECS.md) for the full codec/container index.

## Measured status

All numbers below are measured, not aspirational (STATUS.md, verified 2026-12-12; JVT rows are ITU-reference MD5 matches, the rest are FFmpeg framecrc matches):

| Area | Measured result |
|---|---|
| H.264, four suites combined | **281/283** (FATE CAVLC 50/52, FATE CABAC 27/27, JVT-AVC_V1 135/135, JVT-FR-EXT 69/69). The two misses are FMO vectors FFmpeg cannot decode; Oxmpeg matches the ITU/JM golden MD5s |
| HEVC, native port | **222/227** (97.8%); the 5 remaining are 3 vectors the reference itself cannot decode plus 2 damaged streams with thread-dependent reference output |
| VP9 | **226/226** vectors bit-exact (0 FAIL, 0 zero-frame, 0 error) |
| AV1 | 4/4 FATE vectors |
| Opus | SILK RFC vectors bit-exact vs libopus; CELT/hybrid f32 at 136-161 dB SNR |
| PNG / TIFF | PNG 17/17 decode and CLI roundtrip bit-exact; TIFF 40/40 combinations bit-exact |

Encoder work: native H.264 (I/P/B, sub-partitions, CAVLC+CABAC, rate control incl. two-pass and CRF/VBV, PAFF field pictures), native HEVC (intra/P/B, deblock, SAO, hierarchical-B QP), native VP9 (through M6 probability adaptation and GOLDEN refs), native AAC-LC, native MP2/MP3, native lossless WebP; AV1 via rav1e and Opus via rusty-opus adapters.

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

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo nextest run
```

FATE tests read external vectors; fetch them with `scripts/fetch-fate-suite.sh` and `scripts/fetch_jvt.py`, then point the harness at them:

```bash
export FATE_SUITE=<fate-suite>
export JVT_VECTORS=<jvt-vectors>
FATE_SUITE=$FATE_SUITE JVT_VECTORS=$JVT_VECTORS python3 scripts/suite_runner.py --suite all
```

CI runs `Lint`, `Test`, `Deny`, `FATE Regression`, `JVT Regression` and `Discover work-unit crates` on every PR (see `.github/workflows/ci.yml`).

## Repository layout

```
crates/          framework: core, codec, format, filter, resample, scale, limits
codecs/          native codecs and bitstream filters (h264, vp9, hevc, flac, ...)
formats/         demuxers and muxers (mp4, matroska, mpegts, ogg, flac, ...)
adapters/        pure-Rust external crates (rav1d, rav1e, symphonia, oxideav, ...)
filters/         filter graph and individual filters
bins/            oxmpeg-cli and oxmpeg-play
tests/fate/      framecrc and FATE/JVT cross-validation harness
scripts/         conformance runners, crate scaffolding, work-unit tooling
```

Codecs, formats, filters and bitstream filters register themselves via `inventory::submit!`, so there is no central codec enum to edit. The full support matrix (containers, codecs, mux/demux, generated from the CLI registry) lives in [CODECS.md](CODECS.md); regenerate it with `python3 scripts/gen_support_matrix.py`.

## Performance

Single-threaded decode is well behind C FFmpeg (see the measured profile in [PERF_PROFILE.md](PERF_PROFILE.md)). The previously published 2026-12-15 comparison table was load-contaminated and is marked SUSPECT; do not quote it. Decode is comfortably fast enough for 24 fps 1080p playback with A/V sync within +/-40 ms.

## Limitations

This is a development fork, not a drop-in FFmpeg replacement.

- Pixel parity gaps are limited to reference-limited H.264 vectors, the 5 HEVC vectors listed above, and parts of VP8.
- Performance is well behind C FFmpeg, especially without SIMD on non-aarch64 targets.
- Hardware decoding is limited to the feature-gated NVDEC adapter (explicit-only). Text subtitle demuxing from the source pipeline is branch-only.
- The unsafe-code inventory and remaining risks are documented in [docs/SAFETY_AUDIT.md](docs/SAFETY_AUDIT.md).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Run the verification commands above before opening a pull request. Commit messages follow Conventional Commits and carry an `Assisted-by:` trailer for AI-authored work. Bugs and feature requests are tracked in [GitHub Issues](https://github.com/hakergeniusz/oxmpeg/issues) (labels `type:*`, `area:*`, `status:*`, `priority:*`).

## License

The project is licensed under `LGPL-2.1-or-later`; see [COPYING.LGPLv2.1](COPYING.LGPLv2.1). Code derived from OxiMedia in `crates/oxmpeg-limits` is Apache-2.0, with attribution in [CREDITS.md](CREDITS.md) and the license text at `crates/oxmpeg-limits/LICENSE-APACHE`. Distributions including that code exercise the "or later" option, so the combined work is LGPL-3.0-or-later while the third-party file keeps its Apache notice.

## Credits

- **FFmpeg contributors**: the reference implementation. Most codec, format and filter code here is a Rust translation of FFmpeg's C sources, and the FATE vectors define bit-exact parity.
- **[sharifhsn/wedeo](https://github.com/sharifhsn/wedeo)**: the upstream project this fork started from (originally published as "Wedeo").
- **OxiMedia / COOLJAPAN OU (Team Kitasan)**: allocation guard helpers in `crates/oxmpeg-limits` (Apache-2.0).
- **Third-party Rust crates**: Symphonia (MPL-2.0), rav1d and rav1e (BSD-2-Clause), rusty_h264 (BSD-2-Clause), rusty-opus and vorbis-enc (BSD-3-Clause), the oxideav codecs (MIT), rubato (MIT), dcv-color-primitives (MIT-0), bitflags and inventory (MIT OR Apache-2.0), tracing (MIT). [CREDITS.md](CREDITS.md) lists every dependency with its license and integration point.

Development in this fork is AI-assisted, primarily with OpenCode.
