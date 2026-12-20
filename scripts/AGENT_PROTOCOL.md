# Subagent protocol (crate factory)

Every parallel subagent works on **one crate**. The crate is already
pre-registered in the workspace, the facade, the CLI/player link lists, and the
FATE harness. You do not edit any of those files.

## Ownership

- **Yours, exclusively:** your crate directory (see `scripts/work_units.toml`) and
  `tests/fate/tests/fate_<your_crate>.rs`.
- **Never touch:** root `Cargo.toml`, `Cargo.lock`, `crates/oxmpeg*/**`,
  `bins/**`, `crates/oxmpeg-core/**`, `crates/oxmpeg-codec/**`,
  `crates/oxmpeg-format/**`, `.github/**`, `test_suites/baselines/**`,
  `TODO.md`, `PROGRESS.md`, `DIVERGENCES.md`, `README.md`, another agent's
  crate, another agent's FATE test.
- Need a shared interface change? Write it in your final report. The integrator
  handles it between waves.

## Setup

```bash
git worktree add -b agent/<id> /var/tmp/oxmpeg-agent-<id> main
cd /var/tmp/oxmpeg-agent-<id>
source scripts/agent_env.sh <id>
```

`agent_env.sh` sets a shared `CARGO_TARGET_DIR` (disk is limited), `TMPDIR` on
the remote temp cache (override per agent: FATE tests use fixed temp
filenames), and a private snapshot dir. Conformance assets in
`/var/cache/zstd5/wedeo-ref/` are read-only.

Large temp artifacts (raw YUV decodes, hundreds of MB per vector) do not follow
`TMPDIR`: `scripts/oxmpeg_utils.py` (`large_temp_dir()`) resolves
`$OXMPEG_TMP_DIR` first, then the shared scratch
`/mnt/remote-cache/rust-build-cache/wedeo/tmp`, then `TMPDIR`, then the system
temp dir. Owner decision: temp caches live on the CIFS mount again to spare
local SSD writes, so a stalled mount ("Host is down") can hang a run for
minutes; fall back with `TMPDIR=/var/cache/zstd5/tmp` or `OXMPEG_TMP_DIR` if
that happens. Temp files are removed after each vector.

## Implementation contract

1. Read the FFmpeg C reference listed in `scripts/work_units.toml` from
   `~/Projects/FFmpeg/` **before writing Rust**. Copy FFmpeg comments verbatim.
2. Implement the whole work unit. No partial codecs: decoder/format plus
   conformance tests must land together, or nothing lands.
3. Register via `inventory::submit!` using the exact pattern from an existing
   crate (`codecs/oxmpeg-codec-pcm/src/lib.rs`, `formats/oxmpeg-format-ivf/src/lib.rs`).
4. Use `Result<T, E>` + `?`, `wrapping_*` for C overflow parity, safe Rust
   (`// SAFETY:` for the rare `unsafe`), `Vec<(String, String)>` for metadata.
5. No `#[allow(clippy::*)]` without an explanatory comment. No `eprintln!`
   in decoders; use `tracing` macros.

## Verification (all required)

```bash
cargo fmt --all --check
cargo clippy --all-targets -- -D warnings
cargo test -p oxmpeg-<your-crate> -p oxmpeg-fate
python3 scripts/framecrc_compare.py <conformance-vector> --pixel-detail
python3 scripts/suite_runner.py --suite <your-shard> --check-snapshot \
  --snapshot-dir test_suites/baselines
```

Never pass `--save-snapshot` with `test_suites/baselines` from an agent tree.
If you need to record new passes, write to `$OXMPEG_SNAPSHOT_DIR`.

## Deliverable

Commit on `agent/<id>` (Conventional Commit + `Assisted-by:` trailer). Report:

- crate name and C reference
- conformance numbers (bitexact / total, or SNR)
- files changed (must be only your crate + your FATE test)
- any new divergence, reported but not written to docs

The integrator merges sequentially, runs the full gate, updates baselines via
the manual workflow, and removes the worktree.
