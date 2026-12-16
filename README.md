# oxmpeg

<img src="logo.webp" alt="oxmpeg crab mascot" width="420">

oxmpeg is a pure-Rust rewrite of FFmpeg. It decodes and muxes real media, verifies its output bit-for-bit against FFmpeg's FATE suite, and runs in a video player built with wgpu. This fork is a development experiment in AI-assisted code translation and parallel agent orchestration.

This codebase is derived from two upstream projects:

- [FFmpeg](https://github.com/FFmpeg/FFmpeg): its C source is read first and translated module by module into safe Rust. No bindgen, no c2rust, no FFI.
- [the original wedeo project](https://github.com/sharifhsn/wedeo): the workspace layout, core traits, registry pattern, and verification harness came from there. This fork lives at [hakergeniusz/oxmpeg](https://github.com/hakergeniusz/oxmpeg).

Essentially all code in this fork was written by **OpenCode**, without any human code written (except dependencies, which probably have some human code).

See [STATUS.md](STATUS.md) for a one-page snapshot of the current measured state and links to the detailed gap docs. The current release is v0.3.0 (tag `v0.3.0` -> `099b389` peeled; workspace version 0.3.0).

## Highlights

- **Bit-exact verification:** 281/283 vectors are bit-exact across four H.264 suites, using FFmpeg framecrc for FATE and ITU reference MD5 for JVT (50/52 FATE CAVLC, 27/27 FATE CABAC, 135/135 JVT-AVC_V1, 69/69 JVT-FR-EXT). The two remaining CAVLC FMO vectors are a reference limitation: FFmpeg cannot decode FMO, while Oxmpeg matches the ITU/JM MD5s; see `H264.md` for details.
- **Native decoders:** H.264 (281/283 four-suite vectors bit-exact), VP9 (226/226 vectors bit-exact), and HEVC (222/227 vectors bit-exact against FFmpeg; of the 5 remaining, 3 are vectors the reference itself cannot decode and 2 are damaged streams with thread-dependent reference output), plus VP8 (partial; see Limitations), MPEG-1/2 video, baseline MJPEG/JPEG, still-image WebP (VP8 + VP8L), and FLAC audio.
- **Encoders:** native H.264, HEVC, VP9, AAC-LC, and lossless WebP still-image encoders, plus AV1 encoding via the rav1e adapter and Opus encoding via the rusty-opus adapter.
- **Containers:** demuxers for WAV, IVF, MP4/MOV, Matroska/WebM (including H.264/HEVC tracks and subtitle tracks), MPEG-TS, Ogg, FLV, AVI, FLAC, MP3, AIFF, AC3, MXF (OP1a/OP-Atom), raw H.264/HEVC/MJPEG, and registered rawvideo. Muxers for WAV, IVF, MP4/MOV, Matroska/WebM (including subtitle tracks), MPEG-TS, FLV, AVI, ADTS, MP3, FLAC, AIFF, AC3, WebP, and rawvideo.
- **Bitstream filters:** H.264 and HEVC MP4-to-Annex B, VP9 superframe merge/split, and AAC ADTS-to-ASC, with registry-driven initialization.
- **Filters:** a DAG-based filter graph with FFmpeg 8 style format negotiation, options, and EOF flush, plus crop, copy, format, fps, flip, pad, and transpose filters.
- **Adapters:** AV1 decoding through pure-Rust `rav1d` (the 30-clip decode corpus pass is on the unmerged `agent/av1-dec-corpus` branch, not in main or v0.3.0); audio through `symphonia`; AV1 encoding through `rav1e`; Opus encoding through `rusty-opus`; hardware decoding through the feature-gated NVDEC adapter (explicit-only, priority 40).
- **Player:** `oxmpeg-play` renders video with wgpu and uses ffplay-style A/V sync.

## Performance

Current measured profile (single-threaded, pinned release binaries, 2026-12):

| Vector | Content | Wall |
|---|---|---|
| CABA1_SVA_B | 176x144 CABAC, 17 frames | 12.6 ms |
| CABREF3_Sand_D | 352x288, 50 frames | 125 ms |
| HPCAMAPALQ_BRCM_B | 352x288 PAFF, 300 frames | 773 ms |
| hi422 1080p 10-bit | 1920x1088 Hi422, 25 frames | 1.17 s |
| src19td.IBP | 720x480 H.264, 257 frames | 3.07 s |
| food.hevc | 3840x2160 HEVC 10-bit 4:2:2, 1 frame | 306 ms |

Recent measured wins, each with bit-identical output: HEVC decode of the 4K
sample went 673 ms -> 306 ms (-36.4% instructions) from size-specialized IDCT
kernels; `src19td` went 5.13 s -> 3.07 s; H.264 10-bit motion compensation
dropped 27.7-30.9% of instructions. See [PERF_PROFILE.md](PERF_PROFILE.md) for
hotspot tables. The HEVC intra prediction perf measured at -17.4%
instructions on the `agent/hevc-intra-perf` branch (`d6ffec5`) has since
landed in main as `8d8e610` (patch-equivalent per `git cherry`); that figure
was measured on the branch and is not re-measured here, and the table above
predates it. HEVC inter motion-compensation perf (`agent/hevc-inter-perf`
tip `ca839f2`) remains branch-only.

Historical snapshot (2026-04-05, Phase 7, Big Buck Bunny 1080p, 10 s, 10 runs) -
kept for context, not a current benchmark. At that time Oxmpeg was about
**12x slower single-threaded** and **16x slower with threading** than FFmpeg:

| Config | Wall | User | System |
|---|---|---|---|
| oxmpeg single-threaded | 18.1s +/-1.2s | 16.7s | 0.59s |
| oxmpeg Phase 7 (auto) | 12.8s +/-1.4s | 20.0s | 0.56s |
| FFmpeg -threads 1 | 1.50s +/-0.09s | 1.74s | 0.04s |
| FFmpeg -threads 0 | 0.80s +/-0.11s | 3.75s | 0.20s |

For playback, the decoder is comfortably fast enough for 24fps 1080p with zero
drops and A/V sync within +/-40 ms.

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

- Pixel parity is incomplete only for reference-limited H.264 vectors, the HEVC vectors listed under Highlights (3 reference failures + 2 thread-dependent damaged streams; see [STATUS.md](STATUS.md)), and parts of VP8.
- Native H.264, HEVC, VP9, AAC-LC, and lossless WebP still-image encoders exist alongside adapters such as `rav1e` (AV1) and `rusty-opus` (Opus).
- HTTP, TCP, and pipe input protocols are implemented (`44e5d26`, `707744d`, `d27241c`). Hardware decoding is limited to the feature-gated NVDEC adapter (explicit-only, priority 40; `c9fa293`). Subtitle muxing/mapping in Matroska/WebM, the raw SRT/WebVTT/ASS muxer library (not yet linked into the CLI), and seeking in the player are implemented; text subtitle demuxing/CLI pipeline is branch-only (see [STATUS.md](STATUS.md)).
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
- All development in this fork: OpenCode.
