# Oxmpeg - FFmpeg Rust Rewrite

## Project Overview

Rust rewrite of FFmpeg, translated directly from FFmpeg's C source. **No bindgen,
no c2rust, no FFI.** Pure Rust. Licensed under **LGPL-2.1-or-later** (same as FFmpeg).
Verification target: **bit-for-bit output parity** with FFmpeg's FATE test suite.
See `H264.md` for decoder architecture, module map, and conformance status.

This repo is `hakergeniusz/oxmpeg` (`origin`), a fork of `sharifhsn/wedeo`
(`upstream`, read-only). It stays on the 0.2.0 line; the upstream v3 merge was
rejected because of 52 conflicts. Integration happens only via pull requests
to `main` - see Version control below.

Measured state at HEAD `bfa97e3` (2026-11-28), from `STATUS.md`:

| Area | Result |
|---|---|
| H.264, four suites combined | 201/283 (CAVLC 50/52, CABAC 27/27, JVT-AVC_V1 80/135, JVT-FR-EXT 44/69) |
| HEVC, native port | 83/227 |
| VP9 | 226/226 (all vectors bit-exact; 0 FAIL, 0 zero-frame, 0 error) |
| Opus SILK, `silk-lbrr-mono.mka` | 9.79 dB SNR |

Workspace gates pass: `cargo fmt --all -- --check`,
`cargo clippy --workspace --all-targets -- -D warnings`, 1236 workspace tests.

## Philosophy

- **"Make it work, make it right, make it fast."** Correctness first.
- Reproduce C bugs if needed for behavioral parity.
- Copy FFmpeg comments verbatim. Don't invent docs where FFmpeg has none.

## Build & Verify

- `cargo clippy` + `cargo fmt` before considering code complete.
- `cargo nextest run` for tests (process isolation, leak detection).
- FATE: `FATE_SUITE=./fate-suite cargo nextest run --profile fate -p oxmpeg-fate`.
- Video cross-validate: `cargo run --bin oxmpeg-framecrc -- <file>` vs
  `ffmpeg -bitexact -i <file> -f framecrc -`.
- Conformance: `python3 scripts/conformance_full.py` (full report),
  `scripts/regression_check.py` (quick check).

**Always set both temp and target dirs for any suite or framecrc run:**

```sh
export TMPDIR=/mnt/remote-cache/rust-build-cache/wedeo/tmp
export CARGO_TARGET_DIR=/mnt/remote-cache/rust-build-cache/wedeo/agents-targets/<worktree>
```

Without `TMPDIR`, the run hits `Disk quota exceeded` and reports a false 197/283.
Without `CARGO_TARGET_DIR`, `oxmpeg-framecrc` is missing and the runner fails with
`FileNotFoundError`. `scripts/agent_env.sh` exports both: the target dir is one
remote-cache subdir per worktree (`agents-targets/<sanitized worktree basename>`;
the primary checkout keeps `target-live`), and `TMPDIR` defaults to the shared
remote temp cache. Cargo fingerprints by mtime, so a shared dir lets a rebuild
reuse another worktree's stale rlibs. Set `OXMPEG_TARGET_DIR` (or a pre-set
`CARGO_TARGET_DIR`) to override the target dir, and a pre-set `TMPDIR` (or
`OXMPEG_TMP_DIR`) to override the temp dir.

Temp files may live on the CIFS mount again by owner decision (2026-12-20), to
spare local SSD writes. The mount can stall with "Host is down" and hang builds
for minutes: fall back with `TMPDIR=/var/cache/zstd5/tmp` (or `OXMPEG_TMP_DIR`)
when that happens. The sshfs mount
`/mnt/bad-computer/rust-build-cache/wedeo` stays a build/cache location only.

Cargo builds into a per-worktree target dir under
`/mnt/remote-cache/rust-build-cache/wedeo/agents-targets/<worktree>` (CIFS;
exported by `scripts/agent_env.sh`, which keeps `target-live` for the primary
checkout; override with `OXMPEG_TARGET_DIR`). The compressed archive of
`target-live` lives on the sshfs mount at `/mnt/bad-computer/rust-build-cache/wedeo/`
using zstd level 5, files >= 1 MiB compressed individually and smaller files
grouped into ~1 MiB tar chunks.
Run `scripts/cache-pack.sh` after a build session (never while cargo is active),
`scripts/cache-restore.sh` to hydrate the live target, and `scripts/cache-gc.sh`
after a conformance milestone. All three use nice/ionice internally and default
to `target-live` (`scripts/cache.py`); set `OXMPEG_TARGET_DIR` to pack or restore
a per-worktree dir instead.

Full H.264 suite (the gate for any H.264 change):

```sh
env TMPDIR=/mnt/remote-cache/rust-build-cache/wedeo/tmp CARGO_TARGET_DIR=/mnt/remote-cache/rust-build-cache/wedeo/agents-targets/<worktree> \
  JVT_VECTORS=/var/cache/zstd5/wedeo-ref/jvt-vectors \
  FATE_SUITE=/var/cache/zstd5/wedeo-ref/fate-suite \
  python3 scripts/suite_runner.py --suite all
```

Reference assets: FATE vectors in `/var/cache/zstd5/wedeo-ref/fate-suite`, JVT
vectors in `/var/cache/zstd5/wedeo-ref/jvt-vectors`, debug FFmpeg at
`/var/cache/zstd5/ffmpeg-src-w62/ffmpeg_g`.

## Scratch files and tmpfs

- Never write YUV dumps, trace logs or other large artifacts under `/tmp`.
  `/tmp` is a 7.8 GB tmpfs; past agents filled it with multi-gigabyte dumps.
  Put all such files under `/var/cache/zstd5/<task>/` instead.
- `TMPDIR` defaults to `/mnt/remote-cache/rust-build-cache/wedeo/tmp` (CIFS).
  The mount can stall with "Host is down" and hang a build for minutes: fall
  back with `TMPDIR=/var/cache/zstd5/tmp` (local btrfs) or set `OXMPEG_TMP_DIR`.
- Build target dirs go to the remote cache, one per worktree
  (`/mnt/remote-cache/rust-build-cache/wedeo/agents-targets/<worktree>`, or
  `target-live` for the primary checkout; exported by `scripts/agent_env.sh`,
  `OXMPEG_TARGET_DIR` overrides). Temp caches may live on the network too
  (owner decision); parallel FATE runs still need distinct `TMPDIR`s because
  tests use fixed filenames.
- `scripts/agent_env.sh` sets `TMPDIR` (remote temp cache by default) and
  per-agent snapshot dirs under
  `/var/cache/zstd5/snapshots/oxmpeg/`; source it before spawning work. Subagent
  prompts must repeat this requirement because each subagent starts with a
  fresh context.
- Run `scripts/check_tmp.sh` after any agent run. It fails if any file under
  `/tmp/ai-agent` exceeds 50 MB or if `/tmp` is over 50% full. Do not commit or
  declare a wave done while it fails.

## Verification gates before any push

1. Rebuild a fresh binary with the current tree. Never trust a stale binary or a
   stale subagent report.
2. `cargo fmt --all -- --check` and `cargo clippy --workspace --all-targets -- -D warnings`.
3. Full workspace tests plus the relevant full suite (not just a triage subset).
4. Confirm git state directly: `git log`, `git status`, `git ls-remote origin refs/heads/main`.
5. Push only your own task branch (never `main`) when local gates are green;
   CI must be green on the PR before the parent/owner merges it. Revert patches
   with no measurable gate improvement.

## Debugging H.264 Differences

**Conformance workflow (do this in order):**

1. `scripts/conformance_full.py` - full report. `--save-snapshot` to baseline.
2. `scripts/regression_check.py` - quick check against snapshot. Run after every change.
3. `scripts/framecrc_compare.py --pixel-detail <file>` - triage specific files with per-plane pixel diffs.

**Key rules:**

- **Read the FFmpeg C code FIRST.** Key files: `h264_cavlc.c`, `h264_cabac.c`, `h264idct_template.c`, `h264_mb.c`, `h264_mb_template.c`, `h264_ps.c`, `h264_mvpred.h`.
- **HARD RULE:** After 2 failed hypotheses, **STOP theorizing**. Extract values from BOTH decoders. Find WHERE values diverge before explaining WHY. **5-minute backstop** without ground-truth extraction - use lldb.
- **When formulas look identical, the bug is in the INPUTS.** One lldb extraction > any algebraic analysis.
- **Never infer intermediate values from outputs.** Measure via lldb: `breakpoint set -f file.c -l N` - `expression`.
- **Never manually count entries in C arrays.** Write a parser or use lldb to extract table contents.
- **Build debug FFmpeg:** `cd FFmpeg && ./configure --disable-optimizations --enable-debug=3 --disable-stripping --disable-asm && make -j$(sysctl -n hw.ncpu) ffmpeg`. `--disable-asm` is critical on ARM64.
- **Tracing is always available.** `RUST_LOG=oxmpeg_codec_h264::mb=trace`. Never use `eprintln!` - always `tracing` macros.
- **YUV comparisons must use FFmpeg `-fps_mode passthrough`.** Otherwise CFR
  duplicates frames and fabricates first-difference signatures.
- **When existing logs don't reveal the divergence, get better logs.** (1) add `trace!()`, (2) FFmpeg `-loglevel debug`, (3) lldb.
- **CABAC cat=5 (8x8 luma) has NO coded_block_flag.** The CBP check is the only gate.
- **CABAC context offsets are 2D for MBAFF** - `significant_coeff_flag_offset[MB_FIELD][cat]` uses field vs frame tables.
- **MBAFF field-mode above-neighbor stride** - `top_xy = mb_xy - (mb_stride << MB_FIELD)`.
- **MBAFF `left_block_options`** - FFmpeg's `fill_decode_neighbors` (h264_mvpred.h:491-538) selects 1 of 4 remapping variants for NNZ/CBP/intra4x4 mode context when there's a field/frame mismatch with the left neighbor. For CABAC state comparison, breakpoint at h264_cabac.c:1966 (after field flag decode).
- **CABAC neighbor cache:** FFmpeg's `fill_decode_caches` (h264_mvpred.h:576) is the canonical reference for how neighbor values populate the CABAC context. For inter/skip MBs, `intra4x4_pred_mode` = 2 (DC) without `constrained_intra_pred`, -1 with it. Oxmpeg has two parallel storage systems (`NeighborContext` + `CabacNeighborCtx`) - both must store consistent values.
- **Pipeline-stage tracing tags:** SLICE -> PPS_SCALING -> DEQUANT_TABLES -> COEFF -> DEQUANT -> MB_RECON -> MB_DEBLOCK.

## Code Quality

- Fix all clippy warnings. No `#[allow(clippy::*)]` without a comment.
- Prefer safe Rust. `unsafe` requires `// SAFETY:` comment.
- `Result<T, E>` + `?` for errors, not panics.
- `wrapping_add`/`wrapping_neg`/`wrapping_mul` for C overflow parity.

## Architecture

- Bottom-up: oxmpeg-core -> oxmpeg-codec/oxmpeg-format -> implementations -> CLI.
- Each FFmpeg library -> one Rust crate. Codecs/formats registered via `inventory`.
- Traits: `Decoder`, `Demuxer`, `Muxer`, `Filter`. Builder pattern for contexts.
- `Vec<(String, String)>` for metadata (NOT `HashMap` - deterministic ordering for FATE parity).

## Critical Technical Requirements

- SIMD padding: `vec.resize(len + 64, 0)` (matches `AV_INPUT_BUFFER_PADDING_SIZE`).
- Endianness: `u32::from_be_bytes()` / `u32::from_le_bytes()`.
- Custom `Rational` with FFmpeg-compatible rounding (not `num-rational`).
- Adler-32 in framecrc: FFmpeg's non-standard init (`s1=0, s2=0`).
- Packet sizes: `bitrate / 8 / 10 / block_align`, rounded down to power of 2.

## Working with subagents

- Subagents reply in Simplified Chinese. Code, files, filenames, and commit
  messages stay in English.
- Every patch needs measured ground truth from both decoders. No hypothesis-only
  patches, no declaring success from an unrelated unit test.
- Serialize heavy builds with `flock /var/cache/zstd5/.build-slot.lock`; at most
  two concurrent heavy builds machine-wide. Run them under `nice -n 19 ionice -c 3`.
- Report commits and pushes as measured facts, not as intentions. An agent message
  is not evidence; git and the suite logs are.

## Version control

- `git` on PATH is a symlink to `grit`, an opinionated Git client. Use
  `grit <command> --json` when reading results; progress goes to stderr.
- `grit commit` auto-stages the whole worktree by default. Use
  `grit commit --staged` after intentional `grit add -- <paths>` staging.
- For raw Git commands grit does not implement, such as `ls-remote` or
  `--no-pager`, call `/usr/bin/git` explicitly.
- All changes land by pull request to `main` on `origin`
  (`hakergeniusz/oxmpeg`). Always pass `--repo hakergeniusz/oxmpeg` to `gh` -
  default remote resolution has aimed at `upstream` (`sharifhsn/wedeo`) by
  mistake before. The old finisher model (a designated agent cherry-picking
  keeper commits directly onto `main`) is retired; remaining keeper branches
  come in as PRs.
- Agents push ONLY their own task branch (never `main`, never another agent's
  branch) and open a PR against `main` (`gh pr create --repo
  hakergeniusz/oxmpeg --base main --head <branch>`, body from
  `.github/PULL_REQUEST_TEMPLATE.md`). Agents never merge their own PRs.
- Direct pushes to `main` are denied by branch protection: a PR is required
  (0 approvals - no review team exists, owner self-merge allowed), status
  checks `Lint`, `Test`, `Deny`, `FATE Regression`, `JVT Regression`,
  `Discover work-unit crates` must pass, and the branch must be up to date
  with `main` (strict). `enforce_admins` is false, so the owner can bypass
  protection in emergencies only.
- Merging is owner/parent-only, after CI is green, with merge commits -
  `gh pr merge --merge --delete-branch` (no squash, no rebase: merge commits
  preserve branch commit SHAs and `Assisted-by:` trailers, and the
  Conventional Commits history). Head branches are deleted on merge
  (auto-delete on merge is off in repo settings, hence `--delete-branch`).
- GitHub Issues are the tracking layer: agents file/update issues for
  blockers and discoveries (labels `type:bug|feature|docs|ci|perf`,
  `status:in-flight|blocked|needs-verification`,
  `area:decoder|encoder|format|player|cli`, `priority:high|medium|low`) and
  link `Closes #N` in the PR body where applicable. The parent triages.

## Reference

- FFmpeg source: `./FFmpeg/` - read C code before writing Rust equivalents.
- FATE samples: `./fate-suite/`.
- `STATUS.md` - compact measured-state table (authoritative current numbers).
- `PROGRESS.md` - progress history and next steps.
- `H264.md` - decoder status; `PAFF_RESEARCH.md` - interlaced findings.
- `HEVC_GAPS.md` - HEVC failure map; `VP9_GAPS.md` - VP9 pipeline and gaps.
- `PERF_PROFILE.md` - measured hotspots and rejected speed experiments.
- `TODO.md` - tasks; `DIVERGENCES.md` - known behavioral differences.
- `CONTRIBUTING.md` - adding codecs/formats.
