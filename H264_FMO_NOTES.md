# H.264 FMO support

Status: implemented for progressive frame pictures with CAVLC entropy
coding. Measured 2026-12-07 in worktree `/tmp/ai-agent/h264c/wt`
(branch `agent/h264c`, parent `f88f3b8`); re-verified 2026-12-18 at
origin/main `3492364c` with a fresh build.

## What works

The PPS parser accepts all seven `slice_group_map_type` values (0-6)
instead of rejecting `num_slice_groups_minus1 > 0`:

- type 0: `run_length_minus1` interleaved runs
- type 1: dispersed
- type 2: foreground rectangles (`top_left`/`bottom_right`)
- type 3: box-out spiral
- type 4: raster split
- type 5: wipe
- type 6: explicit `slice_group_id` map

`slice_group_change_cycle` is parsed in the slice header for map types
3-5 (H.264 7.3.3). `fmo.rs` builds the per-picture MbToSliceGroupMap
following JM `fmo.c` (including the MBAFF and field-picture expansions),
and the CAVLC decode loop follows `NextMbAddress` (H.264 8.2.2) instead
of incrementing the MB address linearly. FMO pictures deblock the whole
frame in raster order after all slices are decoded, because MBs are no
longer decoded in row order.

FMO streams may start a picture at `first_mb_in_slice != 0` (the first
slice in the bitstream is not necessarily the one containing MB 0), so
picture boundaries for FMO-involved slices use JM's `is_new_picture`
comparison (PPS id, frame_num, field flags, IDR id, POC) instead of the
`first_mb_in_slice == 0` rule.

## Measured results

Raw-YUV MD5 of the decoder output vs the ITU golden hashes (the same hashes
the JVT suite compares against; JM 19.0 was verified to reproduce them):

| Vector | Groups / map | Oxmpeg MD5 | Reference |
|---|---|---|---|
| FM1_BT_B.h264 | 8 PPS (7 FMO): map types 0-6, 2-8 groups | f21ad956409cfa237099f7ac28390614 | ITU golden f21ad956... MATCH |
| FM2_SVA_B.264 | 3, type 1 (dispersed) | bd0ed007d1cba3746073cb82974a1191 | JM 19.0 bd0ed007... (no ITU hash in manifest) |
| FM2_SVA_C.264 | 3, type 0 | 2ca2331ff02689d0cc036935a7f0d4bf | ITU golden 2ca2331f... MATCH |

`SVA_FM1_E.264` is not an FMO stream (`num_slice_groups_minus1 == 0`).
`FM1_FT_E.264` is FMO - its PPS is re-sent with map types 1, 2 and 3 and
2-4 groups - and matches its golden MD5 too.

Re-measured 2026-12-18 at origin/main `3492364c` with a fresh
`oxmpeg-framecrc`: all four FMO vectors reproduce the table MD5s
(FM2_SVA_B against a local JM 19.0 `ldecod` build, the other three
against their ITU goldens), and FATE CAVLC is still 50/52 with only
FM2_SVA_B/C failing (`framecrc: 0/17 match`).

## Reference ceiling evidence (2026-12-18)

FFmpeg cannot be the oracle for FMO:

- `libavcodec/h264dec.h:53` has `#define FMO 0`.
- `libavcodec/h264_ps.c:757-763`: any PPS with `slice_group_count > 1`
  returns `AVERROR_PATCHWELCOME` after `avpriv_report_missing_feature(avctx,
  "FMO")`.
- Running the debug reference (`ffmpeg_g`, N-129241-g05c674c913) on
  `FM2_SVA_B.264` and `FM2_SVA_C.264` prints an empty framecrc (0 frames).
  Oxmpeg prints 17 frames for each, and the raw YUV MD5s are
  `bd0ed007d1cba3746073cb82974a1191` and `2ca2331ff02689d0cc036935a7f0d4bf`,
  identical to JM 19.0 `ldecod` output. The FATE comparison can therefore
  never match; the ceiling is real and is a reference limitation.

Suites at the 2026-12-07 measurement:

| Suite | Before | After |
|---|---|---|
| JVT-AVC_V1 (135 vectors) | 80/135 (documented) | 83/135 |
| FATE CAVLC | 50/52 | 50/52 |
| FATE CABAC | 27/27 | 27/27 |
| JVT-FR-EXT | 44/69 | 44/69 |

Current totals are 281/283: FATE CAVLC 50/52 (re-measured 2026-12-18 at
`3492364c`), FATE CABAC 27/27, JVT-AVC_V1 135/135 and JVT-FR-EXT 69/69
(the last three are the 2026-12-12 numbers at `794441b`).

The two remaining FATE CAVLC entries are FM2_SVA_B/FM2_SVA_C, a reference
limitation: FFmpeg cannot decode FMO (it emits zero frames), so the framecrc
comparison can never match. They now decode (FAIL 0/17 instead of ERROR) and
are verified against the ITU/JM hashes above instead. Do not change
`suite_runner.py` to special-case them.

## Not supported

- CABAC FMO: no available conformance vector uses it. Such streams are
  rejected at slice level (the decoder emits no frames, like the former
  unconditional PPS rejection).
- Interlaced FMO (field pictures / MBAFF): the map derivation handles the
  layouts, but the MBAFF decode loop is not wired to FMO. Rejected the
  same way.

A scan of every JVT/FATE conformance vector (2026-12-18) finds FMO in only
six files - four unique streams, all Baseline progressive CAVLC:
`FM1_BT_B` (map types 0-6), `FM1_FT_E` (types 1-3), `FM2_SVA_B` (type 1)
and `FM2_SVA_C` (type 0), with the first two duplicated between the JVT
and FATE directories. Neither unsupported combination has a test vector.

## History

FFmpeg w61/w62 rejects FMO in `h264_ps.c` and never implemented it
(`#define FMO 0` in `h264dec.h`), so it cannot be the oracle. The earlier
decision to reject FMO was about matching FFmpeg's zero-frame output, not
about correctness. The rejection-path hang on JVT FM1_BT_B was fixed at
`d86b9d2` before this work.
