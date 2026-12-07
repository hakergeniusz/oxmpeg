# H.264 FMO notes

## Update 2026-12-07: FMO is implemented for progressive CAVLC

The 2026-11-27 analysis below concluded FMO should stay unimplemented
because FFmpeg rejects it. That parity argument holds for the FATE
framecrc suites, but JVT-AVC_V1 compares raw-YUV MD5 against the ITU
reference decoder, which does decode FMO. FMO is now implemented:

- `pps.rs` parses all slice-group parameters (map types 0..6, run
  lengths, rectangles, change direction/rate, explicit ids, and the
  JM-compatible `num_slice_groups_minus1` rectangle count for type 2).
- `slice.rs` reads `slice_group_change_cycle` for map types 3..5.
- `fmo.rs` derives the MbToSliceGroupMap per picture (H.264 8.2.2),
  ported from JM `ldecod/src/fmo.c`.
- `decoder.rs` visits macroblocks in slice-group order in the CAVLC
  path and defers deblocking to a full-picture pass.
- Interlaced and CABAC FMO are still rejected.

Measured: `FM2_SVA_C` now matches the ITU MD5 (JVT-AVC_V1 80/135 ->
81/135). `FM1_BT_B` and `FM1_FT_E` decode every frame now but still
differ from the ITU reference (the FM1 streams tour every map type and
have further reconstruction differences). In FATE, FM2_SVA_B/C now
produce frames while FFmpeg still produces none, so those rows change
from ERROR to FAIL without changing the 50/52 CAVLC match count.

## Historical analysis (2026-11-27): why Oxmpeg should not implement it

Measured 2026-11-27 at HEAD `5e47eb4`.

## FFmpeg w62 rejects FMO

`libavcodec/h264_ps.c:755-763` parses `slice_group_count` and rejects anything
above 1:

```c
pps->slice_group_count = get_ue_golomb(gb) + 1;
if (pps->slice_group_count > 1) {
    pps->mb_slice_group_map_type = get_ue_golomb(gb);
    avpriv_report_missing_feature(avctx, "FMO");
    ret = AVERROR_PATCHWELCOME;
    goto fail;
}
```

`h264_slice.c` has no `slice_group` map construction code to mirror.

gdb breakpoint on `h264_ps.c:759` extracted these PPS values:

| Vector | Parsed PPS values |
|---|---|
| FM2_SVA_B | PPS0: `slice_group_count=3`, map type 0 |
| FM1_BT_B | PPS1..7 have counts 8,8,3,2,2,2,7 (map type 0); PPS0 has no FMO |
| FM1_FT_E, SVA_FM1_E | all counts are 1; their names are misleading |

The debug FFmpeg binary exits quickly with zero frames and `non-existing PPS
referenced` / `no frame!` messages for FM1_BT_B, FM2_SVA_B and FM2_SVA_C.

## Oxmpeg already matches that behaviour

`codecs/oxmpeg-codec-h264/src/pps.rs:337-342` rejects `slice_group_count > 1`
with `Error::PatchwelcomeNotImplemented`. Implementing FMO would make Oxmpeg
emit frames exactly where the reference decoder emits none, reducing parity.
The suite ERROR entries for FM2_SVA_B and FM2_SVA_C are therefore correct.

## Historical failure-path hang (fixed at `d86b9d2`)

JVT FM1_BT_B previously timed out in Oxmpeg (120 s) while FFmpeg exited quickly.
It was a hang on the rejection path, not missing FMO decoding. Two candidate
unbounded waits were identified by code inspection but NOT reproduced as the
cause:

- `shared_picture.rs:278`: `wait_for_row()` waits on a Condvar with no timeout.
- `thread_pool.rs:151`: workers have no `catch_unwind`; if a worker panics,
  `join_oldest_in_flight()` blocks forever on `recv()`.

Do not patch either on hypothesis alone. The next pass must reproduce the hang
with a trace, confirm which wait never returns, then add a bounded wait or
panic-safe result delivery and verify zero frames plus a fast exit, with no new
timeouts in the four-suite baseline (199/283 at HEAD).

## Resolution

Reproduced at HEAD `ce02fc5` with a 30 s timeout and `tracing` probes in
`wait_for_row()`, `worker_loop()` and `join_oldest_in_flight()`. Neither
candidate above was the cause. The trace showed:

- main thread blocked in `join_oldest_in_flight()`, waiting for `sequence_id=0`;
- worker blocked in `wait_for_row(row=1)` on a reference picture with
  `row_progress=-1`;
- no worker panic and no closed result channel.

That picture came from `fill_frame_num_gap()`. FFmpeg's
`h264_slice.c:1547-1548` reports `INT_MAX` progress for gap frames, because no
decode worker will ever publish their rows. Oxmpeg's mid-grey fallback did not,
so later slices using the non-FMO PPS0 waited forever on a placeholder created
for the FMO-rejected frames.

Two verified changes:

1. `decoder.rs`: mark the mid-grey gap picture complete, matching FFmpeg's
   `ff_thread_report_progress(..., INT_MAX, ...)`.
2. `decoder.rs`: once a PPS is rejected with `PatchwelcomeNotImplemented`, skip
   subsequent slice NALs. FFmpeg w62 leaves the rejected PPS unset and emits no
   frames for FM1_BT_B; Oxmpeg must not decode the remaining PPS0 slices against
   pictures that were never decoded.

Measured after the fix: FM1_BT_B exits in ~0.08 s with zero framecrc frames
(FFmpeg: zero frames), and the four-suite baseline was 197/283 at that commit
with no new timeouts (199/283 at HEAD after the later high-depth fixes).

Full source excerpts, the seven map types and the raster-remap rules are in
`/tmp/ai-agent/H264_FMO_GT.md` (ephemeral; regenerate if needed).
