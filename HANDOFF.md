# HANDOFF - Oxmpeg current state (2026-12-19)

Fresh agents: read this, then verify every fact with a command before acting.
It is a measured snapshot, not an instruction to trust blindly. Older detail
lives in this file's git history and in PROGRESS.md / STATUS.md / H264.md /
HEVC_GAPS.md / VP9_GAPS.md.

## Current state

- `origin/main` = `7585cb73` (verified with `git ls-remote`). Work from a fresh
  checkout or worktree of `origin/main`.
- Release v0.3.0 is tagged (`v0.3.0` -> `099b389` peeled), workspace version
  0.3.0. `STATUS.md` is the authoritative measured codec table.
- Measured codecs (STATUS.md): H.264 281/283 (the 2 FMO vectors FFmpeg cannot
  decode are the reference ceiling), HEVC 222/227 (3 vectors the reference
  cannot decode + 2 thread-dependent damaged streams), VP9 226/226, AV1 FATE
  4/4, Opus SILK bit-exact.
- Merged this cycle (`git log --oneline -30 origin/main`): PRs #147 (shared
  target dir default), #143 (H.264 deblock offsets), #142 (HEVC intra decode),
  #141 (FLV seek), #140 (HTTP resume), #138 (CHANGELOG v0.3.0), #137
  (CONTRIBUTING), #135 (AV1 color metadata), #133 (bitmap subtitle overlay),
  #131 (MP4 chapters), #124, #122 (ogg chained), #109, #108, #107, #105 (Opus
  mode), #104, #103, #87 (Vorbis native decode), #22 (FLAC encoder).
- Open PRs: 39 at this snapshot (`gh pr list --repo hakergeniusz/oxmpeg
  --state open`). Mergeability moves; re-check before acting.
  - Ready (CLEAN): #149 HEVC transform skip.
  - Mergeable, BLOCKED on checks: #153 FFV1 high bit depth, #152 ASF
    demuxer, #123 VP9 lambda, #111 subtitle demuxers.
  - Mergeable, BEHIND: #151 TTML, #150 MP4 edit lists, #129 VP8
    segmentation, #110 APNG, #96 DVB subtitles, #80 MP3 encoder, and #23,
    #25, #79, #94, #98, #106, #113, #114, #115, #116, #117, #119, #125,
    #126, #127, #136, #139.
  - CONFLICTING: #148 MJPEG muxer, #144 GIF LZW, #102 bitmap subs as PNG,
    and #112, #118, #120, #128, #132, #134, #145, #146.
- Red-PR triage (2026-12-19): REAL: #110 (rustfmt), #123 (VP9 golden
  bitstream), #129 (VP8 compile error). KNOWN-CAUSE: #94, #126, #136, #139.
  FLAKE-OTHER, rerun only: #23, #79, #98, #106, #113, #114, #115, #119.
  #117 and #127 were green then.

## Environment

- Build with a persistent `CARGO_TARGET_DIR` and a `TMPDIR` on local disk with
  room for large artifacts; see `AGENTS.md`.
- Full H.264 suite:

```sh
env TMPDIR=<local-scratch> CARGO_TARGET_DIR=<persistent-target> \
  JVT_VECTORS=<jvt-vectors> \
  FATE_SUITE=<fate-suite> \
  python3 scripts/suite_runner.py --suite all
```

- HEVC sweep reference flags: `-bitexact -v error -reinit_filter 0
  -noautorotate -i FILE -an -f framecrc -`.
- `gh` may need `--repo hakergeniusz/oxmpeg` when remote resolution is
  ambiguous.
- Known flakes / allowed-red whitelist: Test job missing ffprobe/ffmpeg
  (`failed to run ffprobe: Os { code: 2, NotFound }`); JVT Regression
  `Download JVT vectors` timeout or mass md5 (`204 failed`); named shard
  flakes mp3-mux, mxf, avi-demux, matroska-mux (infra). Other infra reds
  (checkout 443, rav1d SSL) are rerun, not whitelisted. Any other red is real.

## Decisions (standing owner rules)

- PR-only merges into protected `main`; agents push topic branches only,
  never `main`. Merge commits (`gh pr merge --merge`), no squash. Required
  checks: Lint, Test, Deny, FATE Regression, JVT Regression, Discover work-unit
  crates (strict).
- Known-cause exception: merge only when every red is proven known and
  unrelated, quoting the exact failing lines. Any failure in the PR's own
  area blocks it.
- CodeRabbit gate: merge only with no major/blocking findings; minor nits do
  not block; if no review exists, report it, never merge silently.
- Commit footer: `Assisted-by: <harness (model)>`, blank line,
  `Co-authored-by: hakergeniusz-agent <332055881+hakergeniusz-agent@users.noreply.github.com>`
  as the very last block. Org accounts are bare text, never co-author targets.
- No em dashes anywhere; reports in English; subagents do not push.
- Serialize heavy builds behind a shared `flock` file (`OXMPEG_BUILD_LOCK`)
  under `nice`/`ionice`, so the machine stays responsive.
- Pin `oxmpeg-framecrc` and `ffmpeg_g` per run with md5; shared-target races
  produced phantom gains. After 2 failed hypotheses, stop theorizing and
  extract values from both decoders.
- Do not touch uncommitted user files in a checkout; keep large dumps out of
  `/tmp`, use `TMPDIR`.

## History

- 2026-11-28: H.264 201/283, HEVC 83/227, VP9 226/226. H.264 then reached
  281/283 (PAFF field pairing, MBAFF neighbor fixes, FMO, SP/SI
  reconstruction) and HEVC 222/227.
- Encoder wave: native H.264/HEVC/VP9/AAC/Opus encoders with parity gates;
  VP9 M6 adaptation + golden reference (-4.80% / -1.17% BD-rate); HEVC
  transform skip (#149).
- v0.3.0 released (tag `099b389`).
