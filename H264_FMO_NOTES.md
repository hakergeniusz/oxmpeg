# H.264 FMO support

Status: implemented for progressive frame pictures with CAVLC entropy
coding. Measured 2026-12-07 in worktree `/tmp/ai-agent/h264c/wt`
(branch `agent/h264c`, parent `f88f3b8`).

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
| FM1_BT_B.h264 | 8 PPS, type 0 | f21ad956409cfa237099f7ac28390614 | ITU golden f21ad956... MATCH |
| FM2_SVA_B.264 | 3, type 0 | bd0ed007d1cba3746073cb82974a1191 | JM 19.0 bd0ed007... (no ITU hash in manifest) |
| FM2_SVA_C.264 | 3, type 0 | 2ca2331ff02689d0cc036935a7f0d4bf | ITU golden 2ca2331f... MATCH |

`FM1_FT_E.264` and `SVA_FM1_E.264` are not FMO streams
(`num_slice_groups_minus1 == 0`); they already match their golden MD5s.

Suites at that measurement:

| Suite | Before | After |
|---|---|---|
| JVT-AVC_V1 (135 vectors) | 80/135 (documented) | 83/135 |
| FATE CAVLC | 50/52 | 50/52 |
| FATE CABAC | 27/27 | 27/27 |
| JVT-FR-EXT | 44/69 | 44/69 |

Current totals at main `812594b` are 281/283: FATE CAVLC 50/52, FATE CABAC
27/27, JVT-AVC_V1 135/135 and JVT-FR-EXT 69/69.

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

## History

FFmpeg w61/w62 rejects FMO in `h264_ps.c` and never implemented it
(`#define FMO 0` in `h264dec.h`), so it cannot be the oracle. The earlier
decision to reject FMO was about matching FFmpeg's zero-frame output, not
about correctness. The rejection-path hang on JVT FM1_BT_B was fixed at
`d86b9d2` before this work.
