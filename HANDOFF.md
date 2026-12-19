# HANDOFF - Oxmpeg fleet cutoff (2026-12-16)

Fresh agents: start here, then verify every fact below with a command before acting.
This file was written when the Free tier limit hit and ~40 subagents died mid-flight.
All claims below are measured snapshots with timestamps, not instructions to trust blindly.

## Goal

- Raise H.264 conformance to the practical ceiling (281/283; the last two are FMO streams FFmpeg refuses to decode) and HEVC to 222/227 (5 reference/damaged-stream limits), keep VP9 at 226/226.
- Add encoder/audio capability (H.264/HEVC/VP9/AAC/Opus encoders, AAC/HE-AAC decoder) with bit-exact or high-SNR parity gates.
- Ship v0.3.0 (tag + push main + GitHub release with binaries and notes) **only** after fresh gates.
- PR-only merging into protected `main`: agents push topic branches and open PRs; one designated merge agent merges. Agents never push `main` directly.
- Keep large temp artifacts off local nvme; at most 2 heavy builds machine-wide under `flock /var/cache/zstd5/.build-slot.lock` with `nice -n 19 ionice -c 3`.

## Current progress (snapshot 2026-12-16 ~08:10 UTC)

### Git state - READ THIS FIRST
- `origin/main` = `dde4aba11b4a2ab09f6089355863a8cf40ad95d4` (confirmed by `git ls-remote origin refs/heads/main`).
- Local `main` = `23af9fb`, **25 commits behind** `origin/main`. The main worktree at `/home/hakergeniusz/Projects/wedeo` has uncommitted user edits (12 files incl. `AGENTS.md`, `README.md`, scripts, `tests/fate/tests/fate_format_matroska_mux.rs`, plus untracked `test_dec.yuv`). **Do not reset, pull, stash, or commit in that worktree.** Do all merge work in a fresh worktree at `/var/cache/zstd5/main-next/wt` (or similar).
- The 25 remote-only commits are merge commits from PRs #5-#26 (webp enc/decoder, rawvideo, mp3mux fix, hevc-b8, PAFF enc, h264 CRF groundwork, CI nextest timeout fix, etc.). Names: `git log --oneline main..origin/main`.
- 278 local `agent/*` branches are unmerged and have no open PR (`/tmp/ai-agent/handoff/unmerged-no-pr.txt`). **Most are superseded/no-keeper variants** (h264a-h264z, enc2-enc14, w72-w85 repeats). Do not sweep-merge them. Only resurrect branches a report names as keepers, with a fresh gate.

### Open PRs (24 total, all OPEN; base SHA vs head SHA)
Read `/tmp/ai-agent/handoff/pr-checks.tsv`, `pr-failures.tsv`, `pr-bases.tsv` for raw data.

| PR | Branch | Base | Mergeable | Known red checks |
|---|---|---|---|---|
| 5 | agent/pr-workflow | dde4aba | yes | Test |
| 6 | agent/coderabbit-config | dde4aba | yes | Test |
| 7 | agent/fix-test-ffprobe | 23af9fb | yes | Test, JVT, mp3-mux shard (stale run) |
| 9 | agent/mp4frag-rebase | eef70d5 | yes | Test, JVT, mp3-mux shard |
| 11 | agent/mp4-subs | eef70d5 | yes | Test |
| 13 | agent/aac-multi2 | 6c49772 | yes | Test, JVT |
| 14 | agent/aac-pns2 | dde4aba | yes | Test, JVT |
| 17 | agent/hevc-inter-perf2 | dde4aba | yes | JVT only |
| 19 | agent/mjpeg-huff | 6c49772 | yes | Test, JVT |
| 20 | agent/mp3-enc | f5ae5dc | yes | Test, mp3-mux + mxf shards |
| 21 | agent/mkv-seek | dde4aba | yes | Test, avi-demux shard |
| 22 | agent/flac-enc | 6c49772 | yes | Test |
| 23 | agent/vc1-loop | 6c49772 | yes | Test |
| 24 | agent/mjpeg-prog | dde4aba | yes | Test |
| 25 | agent/gif-m1 | 48d193e | yes | Test |
| 26 | agent/h264-crf | dde4aba | yes | Test |
| 27 | agent/png-m1 | 6c49772 | **CONFLICTING** | Test |
| 28 | agent/claude-refs | dde4aba | yes | Test |
| 47 | agent/docs-audit | dde4aba | yes | Test, JVT |
| 48 | agent/av1-dec-corpus | dde4aba | yes | Test, JVT |
| 49 | agent/hwvk-verify | dde4aba | yes | Test |
| 50 | agent/webp-anim | dde4aba | yes | Test |
| 51 | agent/readme-perf | dde4aba | yes | none (all green; CI run 49749114604 was queued at cutoff) |
| 52 | agent/hevc-enc-wp2 | dde4aba | yes | Test, JVT (queued jobs; refetch) |

- **Systemic Test failure**: `fate_format_avi_mux::av_mux_is_read_by_our_demuxer_and_ffmpeg` panics with `failed to run ffprobe: Os { code: 2, NotFound }` (verified in run 49656159923, job 152942187822: 2236/2237 tests pass, exactly this one fails). PR #7 adds ffmpeg to the Test job and is the key to unblocking ~20 PRs. Its own check run is stale (base 23af9fb); rebase + rerun before trusting it.
- JVT Regression red is the known rsync/download flake; mp3-mux/mxf/avi-demux shard checks are known environment flaky checks. These three are the only allowed-red whitelist. Any other red = real, fix or drop the PR.
- CodeRabbit is `skipping` (auto-review disabled for repos under 10 stars; manual checkbox exists). Decide explicitly: manually trigger on each PR, or relax the "CodeRabbit no major findings" gate and record that decision. Do not let it silently block everything.
- Branch protection on `main` is ON: Lint, Test, Deny, FATE Regression, JVT Regression, Discover work-unit crates required, strict, no force-push/delete, `enforce_admins=false`.
- Model tier note from owner: Gemini 3.5 Flash Lite is considered better than Nemotron 3.5 Super in practice (despite the chart indices 12 vs 14). Both are still "dumb tier": give them only read-only or one-command tasks, never merges, decoder patches, or `git worktree` operations.

### Measured codec state (from STATUS.md, verified earlier at pinned binaries; rerun after decoder merges)
- H.264 281/283 (CAVLC 50/52, CABAC 27/27, JVT-AVC_V1 135/135, JVT-FR-EXT 69/69). Ceiling: `FM2_SVA_B/C` are FMO streams FFmpeg decodes as 0 frames; Oxmpeg matches JM 19.0/ITU MD5s. Do not game the runner.
- HEVC 222/227: 3 reference-decoder failures (`hdr10plus-padded-1f.mp4`, `EXT_A_ericsson_3.bit`, `TSUNEQBD_A_MAIN10_Technicolor_2.bit`) + 2 thread-dependent damaged streams (`tile_row_order_damaged.hevc`, `two_first_slice.mp4`).
- VP9 226/226, AV1 FATE 4/4, Opus SILK bit-exact / others 136-161 dB SNR.
- Workspace ~2237 tests; CI Test job takes ~18 min.

### Machine state
- Orphaned gates from dead agents still hold the build lock: PID 83052 `vc1-loop-cr2/gates.sh` (holder), plus waiters `mp4-subs-pr/gate.sh` (82429/92536), `webvtt-mkv` test (82738), `vp9-m6-pr/gate.sh` (83314), JXL test (89892), mp4 clippy (92610). They are not user work. Let them finish; if hung >60 min, inspect logs and terminate only these orphan shells (never the user's ffmpeg course transcodes at PID 202314/203998).
- Disk: `/var/cache/zstd5` 91% (44G free), `/mnt/remote-cache` 86% (65G free), `/tmp` 3%. Run `scripts/cache-gc.sh` before more big builds.
- Memory: 15 GB total, ~6 GB available. Max 2 heavy builds, always `nice -n 19 ionice -c 3`.
- `/mnt/remote-cache` is sshfs to bad-computer; never unmount it. A 5-minute automation monitor enforces this.

## What worked

- One merge agent at a time, merging with `gh pr merge --merge --delete-branch` (merge commits preserve SHAs); agents push only their own topic branches.
- Pinning `oxmpeg-framecrc` + `ffmpeg_g` per run with md5 recorded; shared-target races previously produced phantom gains.
- Keeping each agent in its own worktree under `/var/cache/zstd5/<track>/wt` with a private `CARGO_TARGET_DIR`, shared `TMPDIR=/mnt/remote-cache/rust-build-cache/wedeo/tmp`, `RUSTC_WRAPPER=/var/cache/zstd5/rustc-exec-fix`, builds under the flock.
- Footer format that survives grit/amends: `Assisted-by: <harness (model)>`, blank line, `Co-authored-by: hakergeniusz-agent <332055881+hakergeniusz-agent@users.noreply.github.com>` as the very last block, no `--allow-empty`. `opencode-agent` is an org, used as bare text only.
- Known-good decoder fixes on main (do not re-port): field marking `d4ed4c4`, long-term refs `c44a7f4`, temporal direct `1ad408c`, field POCs `ef372fe`, CAVLC field_scan8x8 `46ee1bf`, MBAFF chroma NNZ `03bb296`, CAVLC field-neighbor `63c7725`, VP9 4:2:2 `ee860ab`.
- Keeper branches named in reports but **not yet landed** (verify each with `git branch --contains` first, then gate, then PR): `aac-enc-quality` 6e07c38, `aac-tools-default` fdd9641, `mp4-editlist` 0a6b9bc, `subtitle-cli` 8f779c0, `pgs-plumbing` 2af255d, `guard-fix` 4947ca7, `hires-d1` 9efed30, `container-fixes` ec68b73, `avi-mux` 96ce4bd, `flac-mux` 470f760, `wav-w64` 0eb5687, `ac3-format` 82a8023, `eac3-merge` 7910d7d, `mp3-demux` c170c3e, `vp9-bsf` c8f87a7, `error-context` 2249ea4, `read-close` d37e03b, `tcp-protocol` 401bc37, `pipe-protocol` 77d0750, `mkv-subs` da5a3af, `ts-programs2` c777b4c, `fate-gates` 209fd5e, `av1-gate` 66b043a, `enc-rc2` 0c74418, `enc-weight3b` 27d950f, `field-cabac` 93c0275, `enc-field-m3` d5ced69. Several of these landed via the PR wave; recheck before acting.
- Encoder follow-ups in branches/PRs not yet reconciled: `hevc-enc-b5` a147b2b, `b6` d2543cb, `b7` 72da063, `sao2` 43233cc, `exact` 9ebf17e, `p-subcu` fe636a1, `nxn` ca126b5, `vp9-enc-m6` a4d7905, `opus-enc-m2` d89ad03. Treat the b5-b7 chain as one unit, verify tips, do not cherry-pick stale variants.

## What didn't work (do not repeat)

- Hypothesis-only H.264/HEVC patches. Rule: after 2 failed hypotheses, stop theorizing; extract values from both decoders (lldb/tracing) and find WHERE they diverge first.
- sccache as default wrapper: 0% hit rate on private per-agent targets, +6-14% overhead, sshfs TMPDIR conflict. Only useful for fixed-path small-package rebuilds.
- HEVC B-efficiency guard `b_slices_improve_psnr_and_bits_over_p_only`: unfair per-QP Pareto test; replaced by a BD-rate gate (`guard-fix` 4947ca7).
- AAC pulse coding: implemented, RD selects nothing (9-bit cost vs <=9-bit saving). Closed, no keeper.
- Reproducing the 2 FMO vectors or the 5 HEVC reference/damaged vectors. Ceilings, not bugs.
- Trusting an unrelated unit test as proof of a decoder change; trusting stale binaries after shared-target races; writing large YUV/log dumps to `/tmp` (use `TMPDIR`).
- Manual counting of FFmpeg C array entries; use a parser or lldb.
- `hakergeniusz-agent` / `opencode-agent` as `Co-authored-by` targets (organizations, no profile). Bare text attribution only.

## Next steps - LAUNCH ORDER

The order below is dependency-aware. Concurrency assumptions in parentheses.

### Slot 1 - Reconcile (launch first, ALWAYS; concurrency 1)
Single agent, ~10-15 min, touches no code and pushes nothing.
1. `git fetch --all --prune`; confirm `origin/main=dde4aba`, local main 25 behind, list the 12 uncommitted files and `test_dec.yuv`; **leave them untouched**.
2. Create a clean primary worktree at `origin/main`: `git worktree add /var/cache/zstd5/main-next/wt dde4aba -b reconcile-main` (or detached); all later merge work happens there.
3. Inventory orphan build-lock holders above; let them finish, or kill only dead-agent shells if hung, recording PIDs and logs first. Run `scripts/check_tmp.sh` and `scripts/cache-gc.sh` if needed.
4. Produce a one-page report: exact main SHAs, PR base/head SHAs, failing checks with the allowed-red whitelist, open question on CodeRabbit gating.
No other agent starts until this report exists.

### Slot 2 - CI unblock (concurrency 2; parallel with Slot 3)
Agent `ci-unblock`: own worktree, branch `agent/fix-test-ffprobe-v2`.
- Update PR #7 onto `dde4aba`, verify the Test job actually installs ffmpeg and that `fate_format_avi_mux` passes on a fresh CI run.
- If green, hand it to the merge agent for first merge. If still red, fix the workflow (or the test's ffprobe lookup) and re-run until green.
- This is the highest-leverage merge: ~20 PRs' Test checks are red only from this one failure.

### Slot 3 - Single merge agent (concurrency 3; serial inside this slot)
Agent `merge-finisher`: uses `/var/cache/zstd5/main-next/wt` only; nobody else pushes branches to `main`.
- Merge order: #7 (once green), then PRs already based on `dde4aba`: #5, #6, #14, #17, #21, #24, #26, #28, #47, #48, #49, #50, #51, #52 (refetch checks for the queued ones first).
- Then update-branch and merge the stale-base PRs: #9, #11, #13, #19, #20, #22, #23, #25. Resolve #27 (`png-m1`) conflicts last; if conflict resolution is nontrivial, split into a rebase agent rather than hand-merging.
- Per PR: fresh `gh pr checks`, allowed-red whitelist only (ffprobe, rsync/JVT, mp3-mux/mxf/avi-demux shards), CodeRabbit decision from Slot 1, `gh pr merge --merge --delete-branch`, verify remote ref with `git ls-remote`, record SHA in a merge log.
- After decoder-touching merges (17, 23, 26, 48, 52), hand off to a verifier (Slot 6) before declaring those keepers.
- **Do not push local `/home/hakergeniusz/Projects/wedeo` main** (it is behind and has user edits).

### Slot 4 - NEW: CI path-filter agent (requested by user; concurrency 4, merge near end of wave)
Agent `ci-path-filters`: own worktree at `/var/cache/zstd5/ci-path-filters/wt`, branch `agent/ci-path-filters`, PR into `oxmpeg`, title `perf(ci): skip heavy jobs for unrelated path changes`.
- Goal: a PR touching only PNG support must not run the H.264 encoder shard or the FATE/JVT regression sweeps; a docs-only PR should run lint and fast checks only.
- **Hard constraint**: branch protection requires named checks. Do **not** put `paths:` at workflow level and do not let required job names disappear (missing checks block merge). Keep every job name, add a `changed-paths` discovery job, and make each heavy job exit 0 with a clear "skipped: unrelated paths" step summary when its group is untouched. Required checks then stay green/SKIPPED and merge stays unblocked. Also keep all jobs unconditional on `push` to `main`.
- Path groups (conservative - unknown paths run everything):
  - `h264`: `codecs/oxmpeg-codec-h264/**`, `codecs/oxmpeg-encoder-h264/**`, `codecs/oxmpeg-bsf-h264-*/**`, related `tests/fate/tests/fate_h264*`, `test_suites/**`
  - `hevc`: analogous hevc paths
  - `vp9`, `av1`, `aac`, `opus`, `png`, `webp`, `jpeg`, `gif` similarly
  - `formats`: `formats/**`, `tests/fate/tests/fate_format_*`
  - `always`: `Cargo.toml`, `Cargo.lock`, `crates/**`, `scripts/**`, `.github/**`, `tests/**` shared harness, `AGENTS.md`/`CONTRIBUTING.md` if they change gates -> run all
  - `docs-only`: `*.md`, `docs/**`, `LICENSE`, `CREDITS.md`, `*.svg` -> all heavy jobs skip
- FATE/JVT regression jobs skip only when no decoder/core/scripts/shared-test paths changed; false negatives cost more than CI minutes, so default to RUN when unsure. Add an override label/commit marker (e.g. `ci:full`) and document it.
- Implementation options: small Python classifier in `scripts/` with unit tests using synthetic changed-file lists (preferred, testable), or `dorny/paths-filter` outputs. Add `CI_PATHS_DEBUG=1` printing each decision to the step summary so reviewers can audit.
- Validate on two real PRs: a docs-only PR (all required checks present and green/skipped) and an h264-touching PR (h264 shard + FATE actually run). Confirm `gh pr checks` shows no missing required check. Coordinate with Slot 3: open the PR early, **merge it last** so CI state is stable during the merge wave.

### Slot 5 - Keeper salvage (concurrency 5-6; one agent per domain, no overlap)
Only after Slot 1 report lands. Each agent: own worktree, verify `git branch --contains <sha> origin/main`, run the domain gate (fmt/clippy/tests + decoder suite if decoder-touching), push topic branch, open PR, report in English with evidence + exact SHA.
- 5a `salvage-h264-field`: `field-cabac` 93c0275, `enc-field-m3` d5ced69, `enc-field-m4` 197e8f6, `enc-field-m5` 1a0fcd5. Decoder-touching ones need pinned full H.264 suite, strict rise or flat with zero regressions.
- 5b `salvage-hevc-enc`: b5-b7 chain (a147b2b/d2543cb/72da063), `sao2` 43233cc, `exact` 9ebf17e, `p-subcu` fe636a1, `nxn` ca126b5. Must land `guard-fix` BD-rate gate first; verify tips, no stale cherry-picks.
- 5c `salvage-vp9-opus`: `vp9-enc-m6` a4d7905 (v3 quirks), `opus-enc-m2` d89ad03.
- 5d `salvage-audio`: `aac-enc-quality` 6e07c38, `aac-tools-default` fdd9641.
- 5e `salvage-formats`: `mp4-editlist` 0a6b9bc, `subtitle-cli` 8f779c0, `pgs-plumbing` 2af255d, `container-fixes` ec68b73, `avi-mux` 96ce4bd, `flac-mux` 470f760, `wav-w64` 0eb5687, `ac3-format` 82a8023, `eac3-merge` 7910d7d, `mp3-demux` c170c3e, `vp9-bsf` c8f87a7, `mkv-subs` da5a3af, `ts-programs2` c777b4c.
- 5f `salvage-infra`: `error-context` 2249ea4, `read-close` d37e03b, `tcp-protocol` 401bc37, `pipe-protocol` 77d0750, `fate-gates` 209fd5e, `av1-gate` 66b043a, `enc-rc2` 0c74418, `hires-d1` 9efed30, `guard-fix` 4947ca7.

### Slot 6 - Verification (concurrency 6-7; after any decoder merge)
Agent `verify-pinned`: rebuild fresh binaries from the merge worktree, md5-pin `oxmpeg-framecrc` and `ffmpeg_g`, run full H.264 suite and HEVC sweep with `TMPDIR=/mnt/remote-cache/rust-build-cache/wedeo/tmp` and the JVT/FATE env from AGENTS.md, report exact counts and regressions. Also `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo nextest run`. Keep only strict rises or flat-with-zero-regressions for perf-only patches; revert no-gain patches and document them in `DIVERGENCES.md`/`PROGRESS.md`.

### Slot 7 - PR fixers (concurrency 8+; only when extra slots exist)
One per red PR, in this order: #27 png conflict, #9 mp4frag, #11 mp4-subs, #13/#14 AAC, #23 VC-1, #25 GIF, #26 H.264 CRF, #47 docs, #48 AV1 corpus, #52 HEVC WP2. Each fixes its own branch only, never main, and re-runs its gate.

### Later, not now
- v0.3.0 release: only after the merge wave + fresh gates + `git ls-remote origin refs/heads/main` confirmation, then tag + push + GitHub release with binaries and notes. This is an owner decision; prepare the checklist, do not push.
- Hardware adapters (`hw-m0` 4ac3a8b, `hw-vk-m0`, PR #49) stay isolated and feature-gated; software parity is never traded for them.
- VC-1 M0 still blocked on FATE/WNV3 samples; no local encoder, `ffmpeg_g` cannot encode.
- AV1 encode must use CPU SVT-AV1/libaom (RTX 3050 OEM GA106 has AV1 decode only, no AV1 NVENC).

## Live fleet assignments (2026-12-16 ~10:30 UTC)

**Update ~12:40 UTC:** old Zellij session `unique-apple` EXITED (owner action); all 5 pane agents in it are gone. New session `loyal-tambourine` has a single pane `terminal_0`, in which Freebuff was restarted with `--cwd /home/hakergeniusz/Projects/wedeo` (PID 41329, child 41347) and given a bounded read-only merge-readiness task from `/tmp/ai-agent/freebuff-watch/TASK.md`. Sentinel watcher `/tmp/ai-agent/freebuff-watch/watch.sh` (PID 40801, harness shell `sh_27f4ee606001VXTshSfD115ssN`) killed the Freebuff PID tree at `2026-12-16T14:46:47Z` the moment the agent wrote `/tmp/ai-agent/freebuff-watch/DONE`. Freebuff hours stopped cleanly, no idle burn. Report: `/var/cache/zstd5/main-next/merge-readiness.md` (26 open PRs now; merge #7 first, then rerun checks so the ffprobe red clears; #9 has no checks attached, #17 matroska-mux apt 403 flake, #23/#25 stale base, #27 conflict). Do not start new Freebuff work in a subagent; Freebuff is Zellij-only.

**Second Freebuff run (~14:50 UTC):** owner asked for another bounded task, same sentinel mechanism. Both `loyal-tambourine` and `unique-apple` exited, so I created detached session `oxmpeg-freebuff` via `zellij attach -c -b oxmpeg-freebuff`; Freebuff runs in `terminal_0` with model `DeepSeek V4.1 Flash Efficient` (PID 55231, child 55242). Task from `/tmp/ai-agent/freebuff-watch/TASK.md`: consolidate all salvage logs into `/var/cache/zstd5/main-next/salvage-consolidated.md`, read-only. New watcher shell `sh_27f55ecc6001CVGtC0SKTaDQui` (PID 54388) uses the same DONE sentinel and PID file. Output expected: DONE file -> watcher kills PID tree -> notification.

PR #27 PNG conflict RESOLVED by Hy4 Flash: verified head `86c4635dea9d90286364d95deed856fd761552b4`, base `dde4aba1`, GitHub MERGEABLE (BLOCKED only by repo-wide Test red). Root cause was main advancing with PNG-adjacent format changes; both sides kept in Cargo.lock, CLI Cargo.toml/main.rs and crates/oxmpeg Cargo.toml. Gates reported clean: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, PNG crate tests. Log `/var/cache/zstd5/main-next/png-conflict-log.md`. PR #7 CI on new head `562bad7d` was all-pending at last check.

Second Freebuff run completed and was killed by the sentinel at `2026-12-16T14:54:47Z` (no idle hours). Consolidated report: `/var/cache/zstd5/main-next/salvage-consolidated.md` (26 open PRs; several old PRs marked UNRESOLVED because no salvage log exists, which is expected for original PRs; logs for formats/h264-field/hevc-chain/png-conflict/pr9 were not yet written when it ran).

New subagents spawned after the finished tracks:
- `workbuddy-ai/hy4flash-free` -> update stale bases on PR #23, #25, #26 (session `ses_d80a64334ffeeL7yhScQOy1KRz`, log `/var/cache/zstd5/main-next/stale-base-log.md`). No merge.
- `nvidia/thinkingmachines/inkling-2-small` -> read-only triage of PR #17 matroska-mux apt 403 flake (session `ses_d80a62a4affem3zjOQTk4MgT1W`, log `/var/cache/zstd5/main-next/pr17-flake-triage.md`).
- `workbuddy-ai/deepseek-v4.1-flash` -> read-only evidence hunt for VP9 M6 DONE: found commit `fb7b3317` (`feat(vp9-enc): M6 probability adaptation and golden reference`, parent dde4aba1) on local branches `agent/vp9-m6-final` and `agent/vp9-golden0` only; NOT pushed, NOT in main, git cherry `+`. Earlier "never committed" claim was wrong (it checked the wrong branches). Report `/var/cache/zstd5/main-next/vp9-m6-evidence.md`, session `ses_d80a60f18ffebqY5wKI9Abf1Db`. Open issue: no committed `golden_interval=0` test/fix despite code comment.
- `workbuddy-ai/hy4flash-free` -> salvage that VP9 M6 commit into a PR with gates (session `ses_d80a515d6ffeKJq60B770lxXaT`, log `/var/cache/zstd5/main-next/vp9-m6-salvage-log.md`). No merge.

Historical `unique-apple` assignments (all pane agents now gone):
- terminal_0 Freebuff DeepSeek V4.1 Flash Efficient: PR #7 CI unblock (slot 2). Found the real issue: adding ffmpeg enables ~8 previously-skipped interop tests (mpegts mux, vorbis decode, etc.) that were tuned against Arch ffmpeg n9.1 but fail on CI apt ffmpeg 8.0.1. Still fixing.
- terminal_4 MiniMax-M3.1-Flash NVIDIA NIM: was doing CI path filters (slot 4) but was killed by owner at ~11:40 UTC, interrupted after 1h39m. Its partial work survives in /var/cache/zstd5/ci-path-filters/wt (ci.yml +143 lines, scripts/ci_path_groups.py, scripts/test_ci_path_groups.py with 14 passing unit tests). No branch/PR was pushed.
- terminal_3 Inkling 2 Small NVIDIA NIM: PR footer audit (done: `/var/cache/zstd5/main-next/pr-audit.tsv`); now finishing slot 4 from that partial worktree (verify, commit, push `agent/ci-path-filters`, open PR; no cargo builds).
- terminal_5 GLM-5.3-Flash NVIDIA NIM: infra keeper salvage (slot 5f) into `/var/cache/zstd5/main-next/infra-salvage-log.md`.
- terminal_6 Inkling 2 Mini NVIDIA NIM: footer fixes (done: `/var/cache/zstd5/main-next/footer-fix-log.md`, 14 PRs), then audio keeper salvage (slot 5d) into `audio-salvage-log.md`.

Subagents spawned with explicit NIM models (do NOT use Freebuff for subagents; Freebuff stays in Zellij only):
- `nvidia/minimaxai/minimax-m3.1-flash` -> slot 5a H.264 field salvage, log `/var/cache/zstd5/main-next/h264-field-log.md`, session `ses_d81932ab0ffeSTYqSqzGlgIi7l`.
- `nvidia/z-ai/glm-5.3-flash` -> slot 5b HEVC encoder chain, log `/var/cache/zstd5/main-next/hevc-enc-salvage-log.md`, session `ses_d8193044effeBjRFs2vaewZf9S`.
- `nvidia/thinkingmachines/inkling-2-small` -> slot 5c VP9/Opus DONE: `vp9-enc-m6` a4d7905 is patch-equivalent to main already (all 6 commits cherry-equivalent, no golden_interval content exists); no PR. `opus-enc-m2` d89ad03 salvaged as PR #54 (head 81d9ccdb, branch agent/opus-enc-m2-salvage), gates clean (fmt, clippy, tests, FATE opus 3/3, ogg 3/3); not merged. Log `/var/cache/zstd5/main-next/vp9-opus-salvage-log.md`, session `ses_d8192f0d5ffe2RdUslz7UMIv4m`. Note package is `oxmpeg-opus-enc`, not `oxmpeg-encoder-opus`.
- `nvidia/thinkingmachines/inkling-2-mini` -> slot 5e formats, log `/var/cache/zstd5/main-next/formats-salvage-log.md`, session `ses_d8192dd38ffeKRio6Scd4i2GJ5`.
- `workbuddy-ai/hy4flash-free` -> read-only triage of PR #7's lone JVT Regression red check (KNOWN rsync/download timeout, report at `/var/cache/zstd5/main-next/jvt-pr7-triage.md`, session `ses_d80b80c44ffe2Vrbu6yOX2JCN1`); targeted rerun job 153506061314 was pending at last check. No edits, no merges.
- `opencode/mimo-v2.6-flash-free` -> attempted slot 7 PR #27 PNG conflict resolution but hit "Free usage limit reached" immediately; per owner rule do not reuse rate-limited models. Session `ses_d80b39656ffeThd7v9lOLPRKdI` (error).
- `workbuddy-ai/hy4flash-free` -> reassigned PR #27 PNG conflict resolution after MiMo rate limit; log `/var/cache/zstd5/main-next/png-conflict-log.md`, session `ses_d80b36347ffeCjtYru1LQVcsFK`. No merge.
- `opencode/deepseek-v4.1-flash-free` -> attempted PR #9 refresh but hit "Free usage limit reached" immediately; session `ses_d80b2d4d2ffeT4bIo6p8g9phXf` (error). Do not reuse `opencode/*` free models: the shared free tier is exhausted (MiMo and DeepSeek both failed).
- `workbuddy-ai/deepseek-v4.1-flash` -> reassigned PR #9 refresh (update-branch onto dde4aba, footer check, fresh CI conclusions, log `/var/cache/zstd5/main-next/pr9-refresh-log.md`), session `ses_d80b290c3ffeXVVvSMEUoH6zrw`. No merge.
- Model-quality notes from owner: Hy4 Flash, MiMo V2.6 Flash and DeepSeek V4.1 Flash 1214 are good models, safe for real tasks. NIM Inkling Mini/Small, MiniMax M3.1 Flash and GLM 5.3 Flash are also approved. Gemini 3.5 Flash Lite and Nemotron 3.5 Super are dumb-tier (read-only/simple tasks only). Freebuff stays in Zellij only.
- Rate-limit rule: use all four models at once; if a model is rate limited, do not keep retrying it, reassign its work to an available model or leave the slot idle.

PR #55 opened by Hy4 Flash for VP9 M6 salvage: branch `agent/vp9-m6-salvage`, head `04e22726`, from source `fb7b3317` applied cleanly onto dde4aba; gates pass (fmt, clippy, 20 VP9 encoder tests, VP9 FATE 1/1), measured gains -4.80% BD-rate adaptation and -1.17% GOLDEN g4, streams byte-identical across oxmpeg/FFmpeg n9.1/vpxdec. PR is MERGEABLE but BEHIND main; run `gh pr update-branch 55` before merging. `golden_interval=0` still needs a follow-up fix/test. Log `/var/cache/zstd5/main-next/vp9-m6-salvage-log.md`.

Agent-account PR (owner request 2026-12-16): PR #56 `docs(ci): document required checks and known flakes` was opened by GitHub account `hakergeniusz-agent` from branch `agent/agent-account-pr` (head `fd19df41`, base f529f672). Used `gh auth switch --user hakergeniusz-agent` with a trap restoring `hakergeniusz` immediately; verified active account is back to `hakergeniusz`. This is the pattern to reuse if the owner asks for more PRs from the agent account.

PR #26 MERGED under the standing known-cause exception: its CodeRabbit MAJOR was OBSOLETE (already fixed in the current head by `paff_rejects_crf_and_vbv`), and the only remaining red was the verified ffprobe Test failure. `gh pr merge 26 --merge --admin --delete-branch` succeeded; main advanced to `0a159384`. Report `/var/cache/zstd5/main-next/pr26-cr-review.md`. After this merge GitHub reported mergeability UNKNOWN for remaining PRs while recomputing; re-check and update branches before merging.

Stale-base refresh DONE: PR #23 `agent/vc1-loop` head `380e1ad6` (base dde4aba1, BEHIND), PR #25 `agent/gif-m1` head `aa03345b` (base f529f672), PR #26 `agent/h264-crf` head `6d22ba9a` (base dde4aba1, BEHIND). All footers verified, only whitelisted CI reds; log `/var/cache/zstd5/main-next/stale-base-log.md`. #25 needed a `subtitle_codec` compile fix and rustfmt ordering fix found by fresh CI. These three PRs still have CodeRabbit majors (23:3, 25:6, 26:1), so read-only/fix agents are reviewing before any merge: Inkling 2 Small -> `pr23-cr-review.md` (`ses_d80263ce7ffevFB3bKbtOZFl7l`), GLM 5.3 Flash -> `pr25-cr-review.md` (`ses_d8025d985ffeobHj2GNIRqv0Az`), WorkBuddy DeepSeek -> `pr26-cr-review.md` (`ses_d8025c4d8ffeq92RYsGuWvG6Cw`). No merges until dispositions are in.

MERGE WAVE 2026-12-16 ~19:00-19:35 local (parent): verified every red with `/tmp/ai-agent/wedeo/verify_candidates.py` (Test -> `failed to run ffprobe: Os { code: 2, kind: NotFound` at `tests/fate/tests/fate_format_avi_mux.rs:240`; JVT Regression -> `Download JVT vectors` 10-minute timeout; named flaky shards mp3-mux/mxf/avi-demux/matroska-mux) before each admin merge. Merged: #7 (all required checks GREEN, CI ffmpeg 9.1 fix), #59 (dependabot config), #56 (docs, CodeRabbit success, 0 majors), #14 (AAC PNS, CodeRabbit COMMENTED, 0 majors). Main moved `0a159384` -> `366dc4a6` -> `8e4fe764` -> `c09e190c` -> `9a262c0a`. Dependabot closed its unmerged #60/#61 when #59 merged and opened #63 (actions group, 2 updates). PR #62 (cargo rust-deps group, 22 updates) has REAL failures (Lint, FATE, JVT, Test and several shards) - held, not a known cause, needs investigation of the dependency bump.

CodeRabbit rate limit: the Freebuff burst of 17 `@coderabbitai review` triggers exhausted the free OSS review quota ("Next included review available in 22 minutes", run `0e05e22f-16e9-42a3-b1a7-fe99b74117aa`). PRs #17/#54/#55/#57/#58/#62/#63 therefore have NO review yet - do not merge them silently; re-trigger in small batches after the quota resets and wait for the review to land. Already reviewed and clean: #14, #56.

Issue #35 ping loop: our GitHub comments are posted under the `hakergeniusz` account, so a comment mentioning `@hakergeniusz-agent` re-triggers the ping automation. Replies from the agent must avoid re-mentioning the handle. Triage update posted on #35 (comment `7781179085`) plus a closing note (`7781407909`); issue stays OPEN (payload composition still uncovered).

SUBQ FLEET RESULTS so far: #44 -> PR #68 (merged), #65 -> PR #69, #40 -> PR #70 (`Refs #40`: the 8 latent failures were FFmpeg 8.0.1 vs 9.1 behavior, not Oxmpeg bugs; adds `require_interop_ffmpeg()` version guard). PR #9 CR work FINISHED by the DeepSeek resume agent: rebased to `40ee3ace` on main `fd48c253`, 10 MAJORs dispositioned (9 REAL fixed: tfhd/trun box budgets, signed trun offset, offset-less run continuation, tfdt fallbacks, sample-index DoS, AAC trim rejection, late layout-option rejection, pending byte rescan, audio-only frag guard; 1 FALSE-POSITIVE: tfdt start delay matches FFmpeg movenc.c), fmt/clippy/41 MP4 tests pass, PR mergeable, CI pending. Env note from agents: `gh` hangs in this session because gnome-keyring's SecretService does not answer - prefix `DBUS_SESSION_BUS_ADDRESS=unix:path=/nonexistent` (parent confirmed: merge #68 then went through instantly). Logs `/var/cache/zstd5/main-next/issue44-player.log`, `issue65-symphonia.log`, `issue40-interop.log`. The other 8 tracks are still running.

SUBQ SAVANT FLEET (owner asked for 10 more subagents on `opencode/subq-savant-1.4-free`, 2026-12-17): issue tracks #44 player HEVC (`ses_d7b552053ffeT3bZvmH5LJmKZ6`), #45 PAFF VUI (`ses_d7b552051ffeewnczLDUCgYM3T`), #40 interop (`ses_d7b55204fffexIlaTFek5Ek2L1`), #41 faststart (`ses_d7b552043ffemDa4DuDlLErbie`), #42 Xing (`ses_d7b552041ffeh6uEy0SXpOk7ju`), #65 symphonia (`ses_d7b542e76ffebTRCrxpGOXuh2A`), #38 B-pic measurement (`ses_d7b542e69ffeCTxmJwPLGq2zoA`), #39 NVDEC (`ses_d7b542e67fferrHWulwpVrkkdr`), #36 MP3 Layer III (`ses_d7b542d7bffem9jm1tgx83XQdd`), #37 VP8 encoder (`ses_d7b542d58ffewoeyhAXnLouuvo`). All builds serialize via `/var/cache/zstd5/.build-slot.lock`; each writes its own log under `/var/cache/zstd5/main-next/issue*.log|md`. Four CR-fix agents also running: #9 (`ses_d7b773be2ffek9NtheDsa5zg2e`), #23 (`ses_d7b773bddffeyE0ixwR68c4WSq`), #22 (`ses_d7b76e9f1ffe5sPgOpKcLsopBa`), #25 (`ses_d7b76e9eeffeOvlexutFdFJaYc`).

/mnt/models ALSO moved to Samba the same way (2026-12-17): the models (78G of files, 457G share) actually live on the remote at ~/models; the old local mount had died in the restarts, leaving an empty local dir. Remote share `[models] path=/home/hakergeniusz/models`; local mount `//10.0.0.1/models cifs vers=3.0` with the same credentials file (default negotiation failed with BAD_NETWORK_NAME/EHOSTDOWN on this share, vers=3.0 mounts cleanly). fstab: `nofail,noauto,x-systemd.automount,vers=3.0,credentials=...,uid=1000,gid=1000,iocharset=utf8`. Measured direct I/O: 49 MB/s write, 101 MB/s read.

SAMBA MIGRATION DONE (2026-12-17, parent): the owner supplied the remote sudo password, so real Samba replaced sshfs for /mnt/remote-cache.
- 1Gbps direct cable: local enp3s0 `10.0.0.2/24` (persisted in NetworkManager connection UUID `6858344b-9f24-49cb-98f8-a9be1bd71254`) <-> remote enp1s0 `10.0.0.1/24`, both 1000 Mb/s, 0.3 ms RTT. Local pubkey added to remote `~/.ssh/authorized_keys` (Tailscale SSH had masked plain sshd before).
- Remote (100.82.41.18 / 10.0.0.1, Arch): `pacman -S samba`; share `[remote-cache] path=/home/hakergeniusz/remote-cache valid users=hakergeniusz force user=hakergeniusz`; fresh SMB password set via smbpasswd (credentials file `~/.config/oxmpeg/smbcred`, chmod 600 - never commit); `smb.service` enabled+active; port 445.
- Local: `/mnt/remote-cache` = `//10.0.0.1/remote-cache cifs`; fstab entry `nofail,noauto,x-systemd.automount,credentials=...,uid=1000,gid=1000,iocharset=utf8`; measured with direct I/O: 53 MB/s write, 103 MB/s read (sshfs over the same cable: 91/112 MB/s buffered - SMB is comparable and much lighter CPU-wise).
- Rejected alternative: userspace impacket SMB server on the remote (no root path) measured 17/23 MB/s - 5x slower, cleaned up.
- Automations `remote-cache-sshfs-monitor` (aut_26988f204001XA6217Vg2Zk7hh) and `sshfs-watch-hibernate` (aut_276929a2c001478au72oYHW7Qz) are PAUSED; a cifs-aware replacement (`remote-cache-cifs-monitor`) could not be created yet because `tools.shell` is missing from the current Code Mode catalog - retry when shell is in the catalog. The systemd automount already recovers the mount on access.
- Two 0-byte leftover bench files `bench_tmp_*` remain in /mnt/remote-cache (created by the dd benchmarks).
- Packaging note: the SMB server must be reachable at 10.0.0.1 on port 445 through the direct cable; keep both link addresses persisted.

AFTER SERVER RESTARTS (2026-12-16 late / 2026-12-17): sshfs reset by hand (`sshfs -o reconnect,ServerAliveInterval=15,ServerAliveCountMax=3 hakergeniusz@100.82.41.18:/home/hakergeniusz/remote-cache/ /mnt/remote-cache`) - the systemd mount unit was lost during the restart and /mnt/remote-cache briefly showed a LOCAL btrfs fallback dir with a stale `rust-build-cache/wedeo` skeleton; the real data is back visible under the mount. A Samba/CIFS replacement was requested by the owner but cannot be done: no NAS/Samba server, share or credentials are known (`mount.cifs` exists). Keep sshfs until the owner supplies the share details. Merge wave resumed: #17, #54, #55, #57, #58, #27, #64 merged (main -> `ec63578a`); #66 and #67 CLOSED for real compile breaks (symphonia 0.6 split / grouped dep bump), #65 tracks the symphonia port. Four CR agents restarted on their existing worktrees (do not redo their partial work): #9 `ses_d7b773be2ffek9NtheDsa5zg2e` (Inkling 2 Mini, wt /var/cache/zstd5/pr9-cr/wt has commit 4d3fdb98 + uncommitted mp4 changes), #23 `ses_d7b773bddffeyE0ixwR68c4WSq` (Inkling 2 Small, wt pr23-cr2 has commits d7a54274+708aeabb + uncommitted decoder.rs), #22 `ses_d7b76e9f1ffe5sPgOpKcLsopBa` (MiniMax M3.1 Flash, wt pr22-cr has uncommitted FLAC fixes), #25 `ses_d7b76e9eeffeOvlexutFdFJaYc` (GLM 5.3 Flash, CONFLICTING, rebase needed). Issue-fix agents for #44/#45 are held until these report (rate-limit headroom); their worktrees: /var/cache/zstd5/issue44-player/wt (uncommitted play changes), /var/cache/zstd5/issue45-paff/wt (clean).

MERGE WAVE 2 (parent, after PR #7 landed the CI ffmpeg 9.1 fix): merged #59 (dependabot config), #56 (docs), #14 (AAC PNS), #63 (dependabot actions group, all checks GREEN). Main moved `9a262c0a` -> `e3a79860`. PR #62 (grouped cargo bump) turned out to be a REAL break, not a flake: symphonia 0.6 restructured its crates and `adapters/oxmpeg-symphonia` fails with unresolved imports (`symphonia::core::codecs::CodecType`, `symphonia::core::probe`, `CODEC_TYPE_*` constants), cascading into mp2/filter-graph/mp3/FATE/JVT/Lint/Test jobs. #62 was closed with that evidence, PR #64 (`ci(deps): keep symphonia out of the grouped cargo updates`, head `dc6c8ee0`) excludes `symphonia` from the `rust-deps` group, and issue #65 tracks the 0.6 port.

PR #27 (PNG) and PR #51 (README perf) were fixed by agents: #27 head `eadcaa35` (3 CodeRabbit majors all REAL and fixed: DoS allocation bound, sub-byte gray tRNS alpha now 0/0xff like FFmpeg, missing `png` feature in the `full` facade; 14 PNG tests pass), #51 head `77e9befa` (README conflict resolved; the load-contaminated benchmark table is now labelled "SUSPECT - load-contaminated" with a pointer to issue #43).

Agent fleet currently running (all on nvidia/workbuddy free models): PR #9 conflict + 10 CR majors -> inkling-2-mini `ses_d7f93587cffeFyN6iit1uWPJxy`; PR #23 CR majors -> inkling-2-small `ses_d7f93587effejTDoETcmfUqTht`; PR #25 CR majors -> glm-5.3-flash `ses_d7f935880ffeNm7ByaJ1LSs5FZ`; PR #22 FLAC CR majors (escape width 32, partition-order fallback panic) -> minimax-m3.1-flash `ses_d7f935887ffeafQr9D1Oa1FeFu`; PR #58 AC3 lookahead MAJOR -> workbuddy deepseek `ses_d7f7261a7ffeoV3cJhIyjtAaoO`. Note: `nvidia/deepseek-ai/deepseek-v4.1-flash` is EOL and `workbuddy-ai/hy4flash-free` returned 429 - use `workbuddy-ai/deepseek-v4.1-flash` or the nvidia ones.

Freebuff status: the daily free pool is exhausted (0:14/5:00 hours remaining, every model in the picker is 1x and needs a full 1-hour reservation), so task 4 (issue comments for batch B, #62 diagnosis, stale-premise updates on #31/#32) could NOT run. The task file `/tmp/ai-agent/freebuff-watch/TASK.md` is ready for the next reset; the watcher was stopped cleanly (KILLED at 20:12:14Z).

Issue triage (owner asked about 21 open issues): two READ-ONLY agents are classifying them against merged PRs/current main: `workbuddy-ai/hy4flash-free` batch A (#1,#2,#3,#29-#35) -> `/var/cache/zstd5/main-next/issues-triage-A.md`, session `ses_d8037ccbfffeLLhl22mT80NufB`; `nvidia/minimaxai/minimax-m3.1-flash` batch B (#36-#46) -> `/var/cache/zstd5/main-next/issues-triage-B.md`, session `ses_d8037b1a0ffeZpHxpolnQfIjF0`. Parent reviewed batch A and closed issue #1 with evidence (PR #21 / merge 2d5d7f8f). Batch A verdicts: #1 RESOLVED, #2/#33/#35 PARTIAL, #3/#29/#30/#31/#32/#34 OPEN; stale premises noted on #31 (JXL M1 only in main) and #32 (VC-1 M1 only). Awaiting batch B before further issue state changes.

Dependabot (owner asked 2026-12-16): `.github/dependabot.yml` already existed with weekly cargo + github-actions version updates. Repo setting `security_and_analysis.dependabot_security_updates` was `disabled` and is now `enabled` (verified via GitHub API). PR #59 (`ci(deps): tune Dependabot grouping and PR limits`, branch `agent/dependabot-config`, head `e9bc6140`) adds grouped github-actions updates and `open-pull-requests-limit: 5` to both ecosystems so strict CI gates are not re-run per crate. Not merged. Security-alert history API needs `admin:repo_hook` scope our token lacks; do not refresh token just for that.

Discord GitHub webhook (owner provided 2026-12-16): repo webhook ID `725902253` on `hakergeniusz/oxmpeg`, active, events `push`, `pull_request`, `issue_comment`, `pull_request_review`, `pull_request_review_comment`; payload URL is a Discord `/github` webhook. Creation `ping` delivery succeeded (delivery id 3859962595821748000, status OK). A real `push`-event notification also reached Discord (owner screenshot of `agent/gif-m1` force-push to `6895e61`), so the webhook is confirmed working end to end. The webhook secret token was intentionally NOT written to any file or report; if it needs changing, ask the owner to resend it. Do not print it in logs.

GitHub ping system (owner request 2026-12-16): automation `aut_27f61d833001236N8YG71AzMvm` ("GitHub owner @hakergeniusz-agent ping") checks public issue/PR comments on `hakergeniusz/oxmpeg` every 5 minutes via unauthenticated GitHub API. First run only sets a baseline (`lastId`); later runs detect new comments by login `hakergeniusz` containing `@hakergeniusz-agent` and send a prompt into this session. Other users' mentions are ignored. When ping arrives, reply on GitHub with `gh pr comment` / `gh issue comment` at the exact URL from the ping. Rate limit: 12 unauthenticated calls/hour, under GitHub's 60/hour. Do not post test comments just to verify.

Parent keeps the single merge-agent role. No merges without evidence.

BATCH MERGE DECISION (owner's standing known-cause exception): older PRs were open >10h with CI reruns on every push. Verified with `/tmp/ai-agent/batch-merge/verify.py` that each candidate had only the whitelisted reds (`Test` ffprobe NotFound, `JVT Regression` rsync/download flake, named shard flakes). Parent began merging with `gh pr merge --merge --admin --delete-branch` (allowed because failures are solely known causes; no other reds). First batch #5, #6, #11, #13 merged successfully; main advanced to `6de18489`. PR #14 hit a merge conflict after those merges, now CONFLICTING (needs rebase, not a new PR). Second batch #19, #20, #21, #22, #24, #28, #47, #48, #49, #50, #51, #52, #53 was backgrounded (shell `sh_27f5ff13f001DRlN0bgXTu1Ek1`); collect its result before any further merge. PR #7's fresh CI on head `562bad7d` was still queued in GitHub's runner backlog (5 queued, 2 running) at last check; merge it after the batch, and re-verify main via `ls-remote` after each wave. PR #26 had checks still in progress; do not merge until concluded. PR #17 apt-403 triage DONE: `Check oxmpeg-format-matroska-mux` died in "Install system packages" on `packages.microsoft.com` 403 before any cargo/test; PR touches only HEVC DSP/filter files, no matroska overlap. One targeted rerun made the shard PASS (47s). Run-level red remains only from the whitelisted ffprobe `Test` failure. Report `/var/cache/zstd5/main-next/pr17-flake-triage.md`. No whitelist extension needed. Focus now on REVIEWING/RESOLVING existing PRs, not opening new ones.

CodeRabbit status corrected: it IS active on several PRs. Counts observed: #9=16 comments/1 review, #23=10/1, #27=9/1, #26=7/2, #25=6/2, #14=1/1; #7/#17/#54=0. Its findings are substantive (e.g. PR #9 majors on signed `trun` offsets, AAC priming in fragmented MP4, O(n²) fragment scan, CWE-400 DoS). All PRs with CodeRabbit findings are still OPEN; no merged PR had unresolved majors. PR #14's review state is `COMMENTED` with one MINOR finding (check decoded length before `tiny_psnr_stddev`), which does not block.

PR #9 fresh CI on head `ba9cf3cc` (base dde4aba) had only the whitelisted ffprobe Test failure; all other required checks and 63 shards passed. But main advanced to `f529f672`, and PR #9 became CONFLICTING with PR #11's MP4 subtitle changes. CodeRabbit posted 16 comments / 1 review with substantive majors. Reassigned to `nvidia/z-ai/glm-5.3-flash` (session `ses_d8094441affeeelkBP43LiP5hr`) to rebase onto latest main, preserve both sides, address/disposition CodeRabbit majors, run MP4 gates, and push only `agent/mp4frag-rebase`; log `/var/cache/zstd5/main-next/pr9-resolve-log.md`. No merge.

PR #14 conflict RESOLVED by WorkBuddy DeepSeek: branch `agent/aac-pns2` force-pushed to head `b89de50c`, rebased on main `f529f672`; gate kept (fmt, clippy, 46 unit + integration tests), PR MERGEABLE, fresh CI run `49829204157` pending at last check. Still-valuable verdict: PNS coherence gate is not subsumed by merged #13/#53. Log `/var/cache/zstd5/main-next/pr14-resolve-log.md`.

PR #7 JVT triage finished: two identical 10-minute `Download JVT vectors` timeouts (jobs 153315069163 and 153506061314); build succeeded both times and the conformance step was skipped. Confirmed known flake, not a regression. Report `/var/cache/zstd5/main-next/jvt-pr7-triage.md`.
Parent fix pushed to PR #7 branch `agent/fix-test-ffprobe`: JVT vector timeout 10 -> 30 min (`28e62ec`) and FATE sample fetch timeout 10 -> 30 min (`562bad7d`), both in `.github/workflows/ci.yml`. New head `562bad7d`, fresh CI queued at last check. Note: grit put the first commit's trailers in the wrong order; the tip commit was made with raw git and has the correct order (Assisted-by, blank line, Co-authored-by last), which is what the footer audit checks. Do not force-push just to fix the older commit.
If the 30-minute timeout still flakes, the downloader/cache needs a real infra fix in a separate PR; do not bypass branch protection without explicit owner delegation.

## Environment / commands (copy verbatim)

```sh
export TMPDIR=/mnt/remote-cache/rust-build-cache/wedeo/tmp
export OXMPEG_TMP_DIR="$TMPDIR"
export RUSTC_WRAPPER=/var/cache/zstd5/rustc-exec-fix
export CARGO_TARGET_DIR=/var/cache/zstd5/<track>/target
flock -w 1700 /var/cache/zstd5/.build-slot.lock nice -n 19 ionice -c 3 cargo ...
```

Full H.264 gate (pinned binaries, exit 1 is normal while FMO vectors fail):
```sh
env TMPDIR=/mnt/remote-cache/rust-build-cache/wedeo/tmp \
  CARGO_TARGET_DIR=/var/cache/zstd5/<track>/target \
  JVT_VECTORS=/var/cache/zstd5/wedeo-ref/jvt-vectors \
  FATE_SUITE=/var/cache/zstd5/wedeo-ref/fate-suite \
  OXMPEG_FRAMECRC_BIN=<md5-pinned> OXMPEG_FFMPEG_BIN=/var/cache/zstd5/ffmpeg-src-w61/ffmpeg_g \
  python3 scripts/suite_runner.py --suite all
```

HEVC sweep reference flags: `-bitexact -v error -reinit_filter 0 -noautorotate -i FILE -an -f framecrc -`.

Tooling rules recap: `git`/`gh` per `git-and-gh-usage-rules-and-tips` skill; grit is a symlink, use `/usr/bin/git` for `ls-remote`/`--no-pager`; `uv`/`bun`, not pip/npm; no `find`/`grep`/`rm` (use `fd`/`rg`/`trash`), except `/var/cache/zstd5` is rm-allowed and must never contain `.Trash*`; all CPU work under `nice -n 19 ionice -c 3`; never unmount `/mnt/remote-cache`, never play audio to speakers; subagents report in English.
