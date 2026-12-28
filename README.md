# 🦀 oxmpeg

[![Rust](https://img.shields.io/badge/Rust-2024-orange?logo=rust)](https://www.rust-lang.org/)
[![License: LGPL-2.1-or-later](https://img.shields.io/badge/license-LGPL--2.1--or--later-blue)](COPYING.LGPLv2.1)
[![Version](https://img.shields.io/badge/version-0.5.0-brightgreen)](https://github.com/hakergeniusz/oxmpeg/releases)
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20Windows%20%7C%20ARM64-lightgrey)](https://github.com/hakergeniusz/oxmpeg/releases)
[![Parity](https://img.shields.io/badge/bit--exact%20VP9-226%2F226-purple)](STATUS.md)

> A **pure-Rust FFmpeg rewrite**: real media in, bit-for-bit FATE-verified output, and a wgpu player.

<p align="center"><img src="logo.webp" alt="oxmpeg crab mascot" width="420"></p>

---

## ⚡ Install

**One-liner** (Linux and macOS, x86_64 / aarch64; no sudo needed):

```sh
curl -fsSL https://raw.githubusercontent.com/hakergeniusz/oxmpeg/main/install.sh | sh
```

It downloads the latest release, verifies its `.sha256` companion and installs
the binaries into `~/.local/bin`. Pin a tag with `OXMPEG_VERSION=v0.5.0`, choose
another destination with `OXMPEG_INSTALL_DIR`, or preview with `--dry-run`.

Release assets for Linux, macOS and Windows are on the
[latest release](https://github.com/hakergeniusz/oxmpeg/releases/latest).

**Linux** - `tar.gz` for x86_64 (glibc), x86_64 (musl) and aarch64:

```sh
tar xzf oxmpeg-0.5.0-linux-x86_64.tar.gz && install -m755 bin/oxmpeg-* ~/.local/bin/
```

**Windows** - `oxmpeg-0.5.0-windows-x86_64.zip`, or run the
`oxmpeg-0.5.0-windows-x86_64-setup.exe` installer.

**From source** (Rust 1.95+):

```sh
git clone https://github.com/hakergeniusz/oxmpeg.git
cd oxmpeg
cargo build --release   # oxmpeg-cli and oxmpeg-play (headless default)
```

The default workspace build excludes `oxmpeg-gui`. To build the GUI, install the
system libraries it needs on Debian/Ubuntu
(`libfontconfig1-dev`, `libxkbcommon-dev`, `libxkbcommon-x11-dev`, `libxcb1-dev`)
and run `cargo build -p oxmpeg-gui --release` (or `cargo build --workspace --release`).

## 📦 Install

Package formats:
- **.deb** – built with `cargo deb` (see `debian/`); installs `oxmpeg-cli` and `oxmpeg-play` on PATH,
  ships `COPYING.LGPLv2.1`.
- **AppImage** – self-contained executable; see `build-appimage.sh`.
- **Flatpak** and **Snap** – manifests exist in `flatpak/` and `snaps/`, optional.
- From source (Rust 1.95+):
  ```sh
  git clone https://github.com/hakergeniusz/oxmpeg.git
  cd oxmpeg
  cargo build --release   # oxmpeg-cli and oxmpeg-play (headless default)
  ```
- Release tarballs are available on the [latest release](https://github.com/hakergeniusz/oxmpeg/releases/latest)
  for Linux (x86_64 glibc, x86_64 musl, aarch64), macOS and Windows.

## 🎬 Quick start

```bash
oxmpeg-cli -i input.mp4                                      # probe
oxmpeg-cli -i input.mp4 -c:v h264 -b:v 2M out.mp4            # transcode video
oxmpeg-cli -i input.mp4 -c copy out.mkv                      # remux, no re-encode
oxmpeg-cli -i input.mp4 -vn out.wav                          # extract audio
oxmpeg-cli -i input.mp4 -show_format -show_streams -of json  # ffprobe-style JSON
cat in.wav | oxmpeg-cli -i - -f wav -                        # pipe stdin to stdout
```

**Pre-1.0 status:** any Oxmpeg release below 1.0 is **not** a drop-in replacement
for FFmpeg. Here, "drop-in replacement" means byte-for-byte identical to FFmpeg;
performance is also well behind C FFmpeg per [STATUS.md](STATUS.md) and
[PERF_PROFILE.md](PERF_PROFILE.md).

`oxmpeg-play input.mkv` opens the player: wgpu rendering, ffplay-style A/V sync,
subtitles, chapters and seeking.

## ✨ Highlights

- **Bit-exact decoders**: H.264 281/283, HEVC 221/227 (native,
  `OXMPEG_DECODER=hevc`; default adapter 190/227,
  [HEVC_GAPS.md](HEVC_GAPS.md)) and VP9 226/226 over their full vector suites;
  AV1 FATE 4/4 through the rav1d adapter.
- **Encoders**: native H.264, HEVC, VP9, AAC-LC, MP2 and lossless WebP, plus
  rav1e (AV1), rusty-opus (Opus) and vorbis-enc adapters.
- **Containers**: 54 formats, from MP4/MOV, Matroska/WebM, MPEG-TS and WAV to
  Ogg, FLV, AVI, MXF, HLS and raw video. Full list:
  [support matrix](SUPPORT_MATRIX.md).
- **Bitstream filters**: H.264/HEVC MP4 to Annex B, VP9 superframe merge/split,
  AAC ADTS to ASC.
- **Filters**: a DAG graph with FFmpeg 8 style format negotiation, plus crop,
  copy, format, fps, flip (hflip/vflip), pad, scale, setpts/asetpts, transpose,
  hue, fade and colorspace.
- **Protocols**: file, HTTP, TCP and pipe/stdin/stdout input.
- **Player**: `oxmpeg-play` renders with wgpu and follows ffplay-style A/V sync.

## 📊 Measured parity

| Area | Result | Notes |
|---|---:|---|
| H.264 (four suites) | **281/283** | 2 left are FMO vectors FFmpeg cannot decode; Oxmpeg matches the ITU/JM MD5s |
| HEVC | **221/227** (native, `OXMPEG_DECODER=hevc`) | 6 remaining: 3 vectors the reference itself cannot decode, 1 truncated damaged stream with thread-dependent reference output, and 2 12-bit 4:4:4 vectors where FFmpeg's output changed after the pinned reference; default adapter measures 190/227 ([HEVC_GAPS.md](HEVC_GAPS.md)) |
| VP9 | **226/226** | All bit-exact: 0 FAIL, 0 zero-frame, 0 error |
| AV1 (FATE) | **4/4** | rav1d adapter; the 30-clip corpus pass is branch-only |

Full detail and caveats: [STATUS.md](STATUS.md).

## 🧩 Support matrix

The generated registry listing (containers, codecs, demux/mux/decode/encode)
lives in [SUPPORT_MATRIX.md](SUPPORT_MATRIX.md). [CODECS.md](CODECS.md)
is the hand-written index with measured notes per codec.

## 🗂️ Docs

| Doc | What is inside |
|---|---|
| [STATUS.md](STATUS.md) | One-page measured state, caveats and links to gap docs |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Crate layout and how codecs, formats and filters register |
| [CODECS.md](CODECS.md) | Codec/container index with measured notes |
| [SUPPORT_MATRIX.md](SUPPORT_MATRIX.md) | Generated CLI registry listing |
| [H264.md](H264.md) | H.264 decoder architecture and conformance status |
| [HEVC_GAPS.md](HEVC_GAPS.md) | HEVC failure map |
| [VP9_GAPS.md](VP9_GAPS.md) | VP9 pipeline and remaining gaps |
| [DIVERGENCES.md](DIVERGENCES.md) | Known behavioural differences from FFmpeg |
| [PERF_PROFILE.md](PERF_PROFILE.md) | Measured hotspots and rejected speed experiments |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Adding codecs and formats, PR rules |

## 🛠️ Build & test

```bash
cargo build --release
cargo nextest run
FATE_SUITE=./fate-suite cargo nextest run --profile fate -p oxmpeg-fate

cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
```

Fetch test vectors with `scripts/fetch-fate-suite.sh` and `scripts/fetch_jvt.py`.

## 📜 License

LGPL-2.1-or-later - see [COPYING.LGPLv2.1](COPYING.LGPLv2.1). The FFmpeg C
sources are the reference for most codec, format and filter code here, and the
FATE vectors define bit-exact parity. Code in `crates/oxmpeg-limits` derived
from OxiMedia is Apache-2.0; [CREDITS.md](CREDITS.md) has the attribution.

Provenance: this tree started as a fork of
[sharifhsn/wedeo](https://github.com/sharifhsn/wedeo), which supplied the
workspace layout, core traits, registry pattern and verification harness, and
is developed at [hakergeniusz/oxmpeg](https://github.com/hakergeniusz/oxmpeg).
Essentially all code in this fork was written by **OpenCode**; the only
human-written code is in third-party dependencies.
