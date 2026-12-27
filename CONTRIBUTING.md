# Contributing to oxmpeg

Contributions are welcome from both humans and AI agents.

## Before you start

1. Read [AGENTS.md](AGENTS.md) for architecture, conventions, and technical requirements
2. Read [DIVERGENCES.md](DIVERGENCES.md) for known behavioral differences vs FFmpeg
3. Initialize the FFmpeg submodule and fetch the test vectors (the FFmpeg
   source is the reference for every port; `fate-suite` and `jvt-vectors` are
   fetched by scripts, not git submodules):
   ```bash
   git submodule update --init --recursive
   ./scripts/fetch-fate-suite.sh
   python3 scripts/fetch_jvt.py
   ```
4. Confirm the toolchain and system prerequisites:
   - Rust 1.95+ (edition 2024; see `rust-version` in `Cargo.toml`)
   - Linux packages for the full workspace build: `nasm` and `libasound2-dev`
     (ALSA headers for `oxmpeg-cli`/`oxmpeg-play`)
5. Build and run tests to confirm your environment works:
   ```bash
   cargo build && cargo nextest run && cargo clippy --workspace --all-targets -- -D warnings
   ```
   If nextest is not installed, `cargo test --workspace` also works. Format and
   lint checks used by CI: `cargo fmt --all -- --check` and
   `cargo clippy --workspace --all-targets -- -D warnings`.
6. (Optional) Install pre-commit hooks for automatic fmt + clippy checks:
   ```bash
   uv tool install pre-commit && pre-commit install
   ```

## What we accept

- New codec/format implementations following the patterns in AGENTS.md
- Bug fixes with test cases
- FATE coverage improvements
- Performance improvements with benchmarks

## What we do not accept

These rules exist to prevent low-value churn. If a PR triggers any of these,
it will be closed without review.

1. **No cosmetic-only PRs.** No reformatting, rewording comments, reorganizing
   imports, or adding documentation to undocumented FFmpeg code. If you touch a
   file, you must be fixing a bug or adding functionality.

2. **No speculative abstractions.** No traits, generics, or builders for
   hypothetical future needs. Add abstraction when there are two concrete users,
   not before.

3. **No unnecessary documentation.** Where FFmpeg has no comment, add none.
   Copy FFmpeg comments verbatim where they exist. `// Increment the counter`
   above `counter += 1` will get your PR rejected.

4. **No dependency churn.** Don't replace working code with new crates unless
   they have >100K downloads and you can demonstrate a measurable improvement.

5. **No "improvements" without measurement.** Performance claims need benchmarks.
   Correctness claims need a test that fails before and passes after.

6. **No incomplete codec implementations.** Must include decoder/encoder + FATE
   tests + bitexact or SNR comparison vs FFmpeg. No skeletons, no stubs.

7. **No generated boilerplate.** AI-generated trait impls, error types, or module
   scaffolding that doesn't serve a concrete need.

8. **No drive-by annotations.** Don't add type annotations, docstrings, or
   comments to code you didn't change.

9. **No AGENTS.md changes without maintainer approval.** `AGENTS.md` is the
   project's source of truth for architecture, conventions, and AI agent
   instructions. Changes require explicit sign-off from a maintainer.

## Verification requirements

Every PR must pass:

- `cargo clippy --workspace --all-targets -- -D warnings` - zero warnings
- `cargo fmt --all --check` - pass
- `cargo nextest run` (or `cargo test --workspace`) - all existing tests pass;
  `--profile ci` matches the CI timeouts and retry settings
- FATE tests pass for any codec/format changes
- Bitexact framecrc or SNR measurement vs FFmpeg for codec work
- New divergences documented in [DIVERGENCES.md](DIVERGENCES.md)

For the FATE and JVT suites, check out the vectors locally
(`scripts/fetch-fate-suite.sh`, `scripts/fetch_jvt.py`), point the harness at
them, and keep scratch space on a disk with room for large artifacts:

```bash
export TMPDIR=<scratch on local disk>
export FATE_SUITE=<fate-suite>
export JVT_VECTORS=<jvt-vectors>
cargo nextest run --profile fate -p oxmpeg-fate
```

The full H.264 conformance gate (the gate for any H.264 change) runs all four
suites via `suite_runner.py` with explicit temp and target dirs:

```bash
env TMPDIR=<local-scratch> CARGO_TARGET_DIR=<persistent-target> \
  JVT_VECTORS=<jvt-vectors> \
  FATE_SUITE=<fate-suite> \
  python3 scripts/suite_runner.py --suite all
```

`scripts/conformance_full.py`, `scripts/regression_check.py` and
`scripts/framecrc_compare.py` run the same suites outside nextest; see
`scripts/AGENT_PROTOCOL.md` for the agent workflow.

## Commit message format

We use [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>(<scope>): <description>

<body: why, not what>
```

**Types:** `feat`, `fix`, `refactor`, `perf`, `test`, `docs`, `ci`, `build`, `chore`

**Scopes** (optional): `core`, `codec/pcm`, `codec/h264`, `format/wav`,
`format/h264`, `play`, `cli`, `fate`, `symphonia`

## PR body

Every PR must include these sections:

<<<<<<< HEAD
1. **What**: one sentence
2. **Why**: problem solved or capability added
3. **Verification**: test output, FATE comparison, or benchmark
4. **FFmpeg reference** (codec/format work): which C source files were read
=======
1. **What** - one sentence
2. **Why** - problem solved or capability added
3. **Verification** - test output, FATE comparison, or benchmark
4. **FFmpeg reference** (codec/format work) - which C source files were read

## Pull request workflow

- All changes land by pull request to `main`. Direct pushes to `main` are not
  allowed.
- Use Conventional Commits for commit messages (see above).
- AI-assisted commits must end with these trailers as the very last block:

  ```text
  Assisted-by: <harness (model)>

  Co-authored-by: hakergeniusz-agent <332055881+hakergeniusz-agent@users.noreply.github.com>
  ```

- Keep PRs scoped to one concrete change, with the verification above.
>>>>>>> origin/main

## For AI agents

- Read existing code BEFORE writing anything
<<<<<<< HEAD
- Match existing code style exactly; look at neighboring files
=======
- Match existing code style exactly - look at neighboring files
>>>>>>> origin/main
- No `#[allow(clippy::...)]` without a comment explaining why
- No `unsafe` without a `// SAFETY:` comment explaining the invariants
- Use `wrapping_add`/`wrapping_mul`/`wrapping_neg` for arithmetic that must
  match C overflow behavior
- 64-byte SIMD padding on all buffer allocations (`INPUT_BUFFER_PADDING_SIZE`)
- If AGENTS.md says to do it one way, do it that way
- Run the full test suite before submitting

## Adding a new codec

1. Create the crate skeleton with `scripts/new_crate.sh codec <name> <ffmpeg-ref>`
   (or by hand: `codecs/oxmpeg-codec-<name>/` with `Cargo.toml` depending on
   `oxmpeg-core` + `oxmpeg-codec` + `inventory`)
2. Implement the `Decoder` trait (`send_packet`/`receive_frame`/`flush`)
3. Create a `DecoderFactory` impl and register with `inventory::submit!`
4. Add the crate to `workspace.members` and `[workspace.dependencies]` in the
   root `Cargo.toml` (`scripts/list_crates.py` reads the members list to shard CI)
5. Expose it in the `oxmpeg` facade: an optional dependency and a feature in
   `crates/oxmpeg/Cargo.toml` (add it to the `full` feature if it should ship
   there)
6. Add `use oxmpeg_codec_<name> as _;` in `oxmpeg-cli` and `oxmpeg-fate` to
   ensure linking
7. Add FATE tests in `tests/fate/tests/` comparing framecrc output against FFmpeg
8. Add a row for the codec to `STATUS.md` with its measured result

## Adding a new format

1. Create `formats/oxmpeg-format-<name>/` with `Cargo.toml` depending on
   `oxmpeg-core` + `oxmpeg-format` + `inventory`
2. Implement the `Demuxer` trait (`read_header`/`read_packet`/`seek`) and
   `DemuxerFactory` with `probe()`, plus the `Muxer` trait if the format can be
   written
3. Register with `inventory::submit!`
4. Add the crate to `workspace.members` and `[workspace.dependencies]` in the
   root `Cargo.toml`, and expose it in the `oxmpeg` facade
5. Add FATE tests

## CI checks and known infrastructure flakes

Branch protection on `main` requires these checks: `Lint`, `Test`, `Deny`,
`FATE Regression`, `JVT Regression` and `Discover work-unit crates`, plus the
per-crate `Check ...` shards. All of them must be present and green (or
explicitly skipped by the in-job path scope) before a PR can merge.

A few failures are known infrastructure causes and are handled by the merge
agent as a documented allowlist, not by weakening the checks:

- `JVT Regression` failing in `Download JVT vectors` after the 30-minute
  timeout is a slow ITU mirror that resets connections, not a decoder
  regression; the step already retries three times with backoff.
- The `mp3-mux`, `mxf` and `avi-demux` shard flakes were stabilized by #92,
  #93 and #95 (their tests now own their scratch directories instead of
  sharing fixed temp names), and the `fate_format_avi_mux` ffprobe entry was
  retired when the Test job started installing FFmpeg 9.1. Treat failures
  there as code failures, not as rerun-until-green.

Any other red check is real: reproduce it locally with the pinned binaries
before asking for a merge.

PRs also need a code review with no major findings: CodeRabbit, or the
fallback review subagent described in [AGENTS.md](AGENTS.md) when CodeRabbit
does not review. Both count the same.

## License

By contributing, you agree that your contributions will be licensed under
LGPL-2.1-or-later, consistent with the project license.
