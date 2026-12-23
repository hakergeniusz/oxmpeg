# Test Coverage Report

Measured 2026-12-20 on `origin/main` at commit `674db566` ("Merge pull request
#198 from hakergeniusz/agent/mp4frag-edges"), from a disposable worktree on
branch `agent/coverage`.

Scope: the unit and integration tests of `oxmpeg-core`, `oxmpeg-format` and
`oxmpeg-codec-h264` only. The FATE suite (`tests/fate`, `oxmpeg-fate`), the CLI
tests, the fuzz targets and the remaining codec/format crates were not part of
this bounded run.

## Tooling status

`cargo llvm-cov` is **not installed** in this environment:

```
$ cargo llvm-cov --version
error: no such command: `llvm-cov`
```

Nothing was installed. The system LLVM tools (`/usr/bin/llvm-cov`,
`/usr/bin/llvm-profdata`, LLVM 23.1.5) match rustc 1.100.1's LLVM 23.1.5, so the
raw LLVM coverage pipeline was used directly.

To install `cargo-llvm-cov` later:

```sh
cargo binstall cargo-llvm-cov        # or: cargo install cargo-llvm-cov --locked
rustup component add llvm-tools-preview   # rustup toolchains; Arch ships `llvm` instead
cargo llvm-cov -p oxmpeg-core -p oxmpeg-format -p oxmpeg-codec-h264 --summary-only
```

Until then, the manual pipeline is:

```sh
export TMPDIR=/var/cache/zstd5/tmp
export RUSTC_WRAPPER=/var/cache/zstd5/rustc-exec-fix
export CARGO_TARGET_DIR=/var/cache/zstd5/coverage/target
export RUSTFLAGS="-C instrument-coverage"
export LLVM_PROFILE_FILE=/var/cache/zstd5/coverage/prof/%p-%m.profraw

flock /var/cache/zstd5/.build-slot.lock nice -n 19 ionice -c 3 \
  cargo test -p oxmpeg-core -p oxmpeg-format -p oxmpeg-codec-h264 --no-fail-fast

llvm-profdata merge -sparse prof/*.profraw -o merged.profdata
# one --object=<test executable> per test binary reported by
# `cargo test --no-run --message-format=json`
llvm-cov report --object=... --instr-profile=merged.profdata \
  --ignore-filename-regex='/(\.cargo|rustup|vendor)/|/rustc/[0-9a-f]+/'
```

Note: the shared remote target cache was at 100% capacity (4 GB free), so the
instrumented target lived at `/var/cache/zstd5/coverage/target` on local disk
instead of the remote mount. The build itself ran under the machine-wide
`/var/cache/zstd5/.build-slot.lock`.

## Test inventory (the run that produced the profile data)

| Package | Tests | Result |
|---|---:|---|
| `oxmpeg-core` | 49 | 49 passed |
| `oxmpeg-format` | 80 | 80 passed |
| `oxmpeg-codec-h264` | 355 | 351 passed, 4 ignored, 0 failed |

The 4 ignored tests are all in `codecs/oxmpeg-codec-h264/src/refs.rs`
(`test_build_ref_list_p_sorted_by_frame_num_desc`,
`test_build_ref_list_p_long_term_appended`,
`test_build_ref_list_p_empty_dpb`,
`test_build_ref_list_p_frame_num_wraparound`), each marked
`#[ignore = "pre-existing failure from dirty tree (refs.rs refactor)"]`.

## Measured results

### Per crate

| Crate | Lines covered | Line % | Functions covered | Function % |
|---|---:|---:|---:|---:|
| `crates/oxmpeg-core` | 1284 / 1998 | **64.26%** | 114 / 166 | **68.67%** |
| `crates/oxmpeg-format` | 3313 / 4240 | **78.14%** | 382 / 516 | **74.03%** |
| `codecs/oxmpeg-codec-h264` | 9884 / 23956 | **41.26%** | 785 / 1277 | **61.47%** |
| **Three packages combined** | 14481 / 30194 | **47.96%** | 1281 / 1959 | **65.39%** |

The whole report (it also contains code of crates linked into the test
binaries, mainly `oxmpeg-codec` and `oxmpeg-format-wav`): 14810 / 31240 lines
(47.41%), 1307 / 2058 functions (63.51%). Four functions were reported with
mismatched profile data (build-script code linked into the objects).

### Top-10 least-covered files (at least 50 instrumented lines)

| # | File | Lines | Missed | Line % | Functions missed |
|---:|---|---:|---:|---:|---:|
| 1 | `codecs/oxmpeg-codec-h264/src/direct.rs` | 684 | 684 | **0.00%** | 20 / 20 |
| 2 | `codecs/oxmpeg-codec-h264/src/sp.rs` | 205 | 205 | **0.00%** | 10 / 10 |
| 3 | `formats/oxmpeg-format-wav/src/lib.rs` | 173 | 173 | **0.00%** | 12 / 12 |
| 4 | `crates/oxmpeg-core/src/sample_format.rs` | 162 | 162 | **0.00%** | 15 / 15 |
| 5 | `crates/oxmpeg-core/src/pixel_format.rs` | 124 | 124 | **0.00%** | 2 / 2 |
| 6 | `formats/oxmpeg-format-wav/src/w64.rs` | 112 | 112 | **0.00%** | 8 / 8 |
| 7 | `crates/oxmpeg-core/src/frame.rs` | 92 | 92 | **0.00%** | 13 / 13 |
| 8 | `codecs/oxmpeg-codec-h264/src/sei.rs` | 46 | 46 | **0.00%** | 2 / 2 |
| 9 | `codecs/oxmpeg-codec-h264/src/mb.rs` | 3707 | 3598 | **2.94%** | 71 / 73 |
| 10 | `codecs/oxmpeg-codec-h264/src/cabac.rs` | 1905 | 1774 | **6.88%** | 59 / 75 |

Next in line: `crates/oxmpeg-core/src/channel_layout.rs` (7.07%, 198 lines),
`codecs/oxmpeg-codec-h264/src/hires.rs` (15.49%, 949 lines),
`codecs/oxmpeg-codec-h264/src/decoder.rs` (16.54%, 2788 lines),
`codecs/oxmpeg-codec-h264/src/thread_pool.rs` (22.35%, 170 lines).

By absolute missed lines the leaders are `mb.rs` (3598, 21.9% of all missed
lines), `decoder.rs` (2327), `cabac.rs` (1774), `mc.rs` (825), `hires.rs` (802),
`deblock.rs` (699), `direct.rs` (684).

### Caveats

- These numbers are unit/integration-test coverage, not end-to-end coverage.
  Most of the H.264 decode path (`mb.rs`, `cabac.rs`, `direct.rs`, `mc.rs`) is
  driven by FATE vectors, which this subset does not run, so those percentages
  understate how much the full test suite exercises them.
- `formats/oxmpeg-format-wav` is covered incidentally: it is linked into
  `oxmpeg-format`'s TCP integration tests, not tested on its own here.
- `cargo nextest` (used by CI, `cargo nextest run --profile ci`) runs each test
  in a separate process; this run used plain `cargo test`, so profraw files are
  per test binary, not per test.

## Prioritized tests to add

1. **`formats/oxmpeg-format-mp4/src/demuxer.rs` `seek` with an empty sample
   table.** `seek` does `track.samples[keyframe_idx]` after a binary search
   that returns `Err(0)` for an empty table, so it indexes `[0]` and panics.
   Add `test_demux_seek_empty_track_does_not_panic` (expect a clamped position
   or `Error::Eof`, not a panic), plus `test_demux_seek_past_end_clamps` and
   `test_demux_seek_unknown_stream_is_stream_not_found` (only `test_demux_seek`
   exists today).
2. **`codecs/oxmpeg-codec-h264/src/refs.rs` `build_ref_list_p` (48.47% line
   coverage).** Re-enable and fix the 4 ignored tests above (`sorted by
   frame_num desc`, `long_term_appended`, `empty_dpb`, `frame_num_wraparound`).
   They are known pre-existing failures, so this is both a coverage gap and a
   latent correctness gap in reference-list construction.
3. **`codecs/oxmpeg-codec-h264/src/direct.rs` `pred_direct` (0%, 684 lines).**
   It is never called by a unit test; only FATE B-slice vectors reach it. Add
   tests for (a) spatial direct when the colocated picture is unavailable,
   (b) temporal direct with a colocated reference and non-unit POC distance
   (exercises `get_scale_factor`, `scale_at`, `map_ref`), (c) 16x8/8x16
   partitions through `derive_partition`.
4. **`codecs/oxmpeg-codec-h264/src/cabac.rs` corrupt input (6.88%, 1905
   lines).** Feed a buffer truncated mid-MB to `decode_cabac_residual` and
   `decode_cabac_mb_type` and assert a clean `Err` instead of a panic or an
   unbounded read. Also cover `cabac_init` for every slice type.
5. **`codecs/oxmpeg-codec-h264/src/sp.rs` `reconstruct_sp_luma` /
   `reconstruct_sp_chroma` (0%, 205 lines).** SP slices are absent from the
   unit tests and rare in FATE. Add one test with a nonzero QP delta and
   nonzero luma/chroma coefficients, checking against the FFmpeg C reference
   values (`sp.c`).
6. **`codecs/oxmpeg-codec-h264/src/sei.rs` `parse_sei` (0%, 46 lines).** The
   function is not called anywhere in the decoder, so only a unit test can
   cover it. Cases: valid `recovery_point` payload (type 0x06), truncated
   payload (declared size beyond the buffer), non-recovery payload returns
   `None`, empty input.
7. **`codecs/oxmpeg-codec-h264/src/decoder.rs` resolution change between
   access units (16.54%, 2788 lines).** The existing tests cover
   create/drain/flush/SPS-PPS/invalid slice. Add
   `test_decoder_handles_resolution_change_between_idrs` (decode an IDR, send a
   new SPS/PPS with different dimensions, decode another IDR) using the
   existing `build_test_pps` / `build_test_idr_slice` helpers.
8. **`crates/oxmpeg-core/src/frame.rs` frame and side-data lifecycle (0%, 92
   lines).** Add tests for `Frame::new_audio`, `video()` / `audio()` returning
   `None` on the wrong kind, and `add_side_data` -> `get_side_data` ->
   `remove_side_data` (including the duplicate-type case).
9. **`crates/oxmpeg-core/src/sample_format.rs` (0%, 162 lines).** `name()` /
   `from_name()` roundtrip for every variant, unknown name returns `None`,
   planar vs packed distinction, bytes per sample and float/planar predicates.
10. **`crates/oxmpeg-core/src/channel_layout.rs` `from_wav_channel_mask` /
    `vorbis_channel_layout` (7.07%, 198 lines).** WAV masks for mono (0x4),
    stereo (0x3), 5.1 (0x3F), 7.1, a mask with unknown high bits and zero;
    Vorbis layouts for 1..=8 channels and `> 8` returning `None`;
    `standard_name()` falling back for `unspec`.

Near misses, lower priority: `crates/oxmpeg-core/src/pixel_format.rs` (0%,
`name`/`from_name` roundtrip), `crates/oxmpeg-format/src/io.rs`
`BufferedIo::size()` and `skip` past EOF (70.69%), `thread_pool.rs` (22.35%)
worker error propagation, `hires.rs` (15.49%) high-bit-depth paths.

Already covered, contrary to what the raw percentages suggest: the webm seek
edge cases. `formats/oxmpeg-format-webm/src/lib.rs` has
`seek_to_start_and_past_end`, `seek_rejects_byte_flag_and_unknown_stream`,
`seek_without_seekable_io_fails` and `seek_scan_handles_unknown_size_clusters`,
so "seek past EOF" there is not a gap (the crate is not part of this subset).
