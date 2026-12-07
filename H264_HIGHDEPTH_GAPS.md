# H.264 high-depth gaps

The first section below is the historical ground truth recorded before the fix;
the RESOLVED section at the end records the current state (FRext 44/69).

## FREH10: localized high-depth intra 4x4 reconstruction

Measured 2026-11-27 at HEAD `5e47eb4`. No source change was committed.

The FREH10 vectors named in `test_suites/h264/JVT-FR-EXT.json` are not in the
FATE `FRext/` directory. They live in
`/var/cache/zstd5/wedeo-ref/jvt-vectors/JVT-FR-EXT/`:

- FREH10-1: `WB_10bit_QP21_I-Only_1920x1088.264` (High 10, yuv420p10le,
  1920x1088, 360 frames, one slice per frame, `transform_8x8_mode=false`,
  `slice_qp=33`)
- FREH10-2: `WB_10bit_QP21_1920x1088.264` (High 10, 358 frames)

`freh10.264` in FATE is a different 8-bit High-profile vector, not the FREH10
high-depth case.

### Measured divergence

Frame 0 first differing sample: luma (x=607, y=964), FFmpeg 468, Oxmpeg 0.
2137 differing bytes, all luma, confined to one four-row band y=964..967,
x=607..939 (MB row 60, columns 37..58). U and V are byte-identical, and rows
outside the band are identical. FREH10-1 has 20 differing frames in the first
194 (0, 60, 75, 97, 98, ...), so this is a localized per-frame defect, not a
global dequant or output-scale error.

### Ruled out by measurement

- Deblocking: disabling it on both decoders leaves the exact same first byte,
  byte count and delta.
- Motion compensation: frame 0 is an IDR I-slice, all affected MBs are
  `intra4x4`; no I_PCM MBs occur in frame 0.
- Output packing/cropping: U/V match byte for byte and only one luma MB-row
  band differs.
- Bitstream parsing: Oxmpeg trace and FFmpeg gdb agree at MB(37,60) on QP 33,
  MB type I_4x4 and CBP 35; FFmpeg also reports NNZ 14 and intra prediction
  mode 4 for that block.

### What remains

The distinction between high-depth `intra_pred::predict_4x4` and
`dequant_4x4`/`idct4x4_add` on the `u16` plane is not yet measured. Oxmpeg's
`INTRA_FINAL_ROWS` trace prints the `u8` plane, which the high-depth path does
not write, so those all-zero values are not evidence.

Next measured steps: gdb FFmpeg frame 0 MB(37,60) block 7 with
`sl->poc == 0` and a u16 row stride of 1920 (`sl->linesize` is in pixels),
dumping the prediction before IDCT and the 16 dequantized coefficients before
`ff_h264_idct_add_10_c`; add a temporary `trace!()` in
`codecs/oxmpeg-codec-h264/src/hires.rs::decode_intra4x4_hires` for the same
block to print u16 prediction, coefficients and post-IDCT rows. Patch only the
kernel that actually diverges, then verify all 20 frames and keep FRext at
43/69 or better.

---

## RESOLVED: high-depth 4x4 IDCT overflow (commit 4a0c0ea, 2026-11-27)

Measured at MB(37,60) block 7 of FREH10-1: u16 4x4 prediction and dequantized
coefficients match FFmpeg exactly, so both were exonerated. The divergence is
after the IDCT: FFmpeg produces 468/994/1011/540 in column 3 while Oxmpeg's
column was all zero. FFmpeg compiles `h264idct_template.c` with
`dctcoef = int32_t` for BIT_DEPTH > 8; Oxmpeg reused the i16 butterfly and
truncated a first-pass value of 44800, zeroing the whole column.

`idct.rs` now uses i32 intermediates for u16 4x4 IDCT and DC-only add; the 8-bit
path is unchanged. Verified FREH10-1 is 360/360 frames bit-exact, FREH10-2
differences fell from 160 to 13 frames (a separate issue), and FRext rose from
42/69 to 43/69 with zero errors and no new timeouts.

---

## RESOLVED: high-depth coefficient storage overflow (FREH10-2)

Measured on `WB_10bit_QP21_1920x1088.264`, frame 0 MB(24,60) block at spatial
(4,4): FFmpeg's gdb reports dequantized DC 34496 at QP 33, while Oxmpeg's
`Macroblock::luma_coeffs` (i16) held -31040, i.e. 34496 - 65536. The other 15
coefficients matched FFmpeg's int32 values. FFmpeg's `sl->mb` stores `dctcoef`
as int32 when BIT_DEPTH > 8 (h264dec.h), so the i16 storage is the cause.

The remaining 12 frames (280..285, 328..333) were resolved by applying the same
full-precision path to inter 4x4 luma residual: the generic u8 pass dequantized
into i16 before the u16 pass consumed those values. `dequant_4x4_wide` now
produces the int32 coefficients and both intra4x4 and inter u16 paths feed them
to `idct4x4_add_wide`.

Verified FREH10-2 is 358/358 frames bit-exact, FREH10-1 stays 360/360, JVT-FR-EXT
stays 43/69 with no new timeouts, and `cargo clippy -p oxmpeg-codec-h264
--all-targets -- -D warnings` plus `cargo fmt --check` pass.

---

## RESOLVED: FREH10-2 i32 coefficient precision (commit b46b0fc, 2026-11-27)

FREH10-2's remaining 13 divergent frames came from i16 truncation of
dequantized coefficients reaching 34496. `cavlc.rs`, `dequant.rs`, `hires.rs`,
`idct.rs` and `mb.rs` now keep high-depth coefficients at i32 precision end to
end. Verified FREH10-2 358/358 frames bit-exact, FREH10-1 stays 360/360, and
FRext rose from 43/69 to 44/69 with zero errors and no new timeouts.

---

## 4:2:2 regression verification (2026-11-27, no change needed)

At HEAD `8e13c1e`, all 14 vectors claimed bit-exact were re-verified with
`ffmpeg_g -v error -threads 1 -bitexact -f framecrc -`, 5/5 frames each:
8-bit 4:2:2 Hi422FR1-4 and FR10-12, 10-bit 4:2:2 Hi422FR6-9 and FR13-15.
The three 8-bit TANDBERG 4:2:2 vectors (FREXT1/2/3_TANDBERG_A) also matched.
Hi422FREXT16-19 remain DIFF as expected (interlaced, known open issue).
FRext suite 44/69 with zero errors and zero timeouts. The i32 precision fixes
(4a0c0ea, b46b0fc) caused no regression in 4:2:2.

---

## Hi422FREXT16-19 measured P_SKIP divergence (2026-11-28, no patch)

All four remaining 4:2:2 FRext failures are interlaced: `Hi422FREXT16/18` are
PAFF and `Hi422FREXT17/19` are MBAFF. Paired gdb on ffmpeg_g and Oxmpeg
`trace!()` found the first substantive divergence in `Hi422FREXT16_SONY_A` at
bottom-field MB5: P_SKIP MV `[6,0]` in Oxmpeg versus `[0,0]` in FFmpeg. A
neighbor/MV candidate based on this clue was tried at HEAD `75b67bd` and
reverted: the fresh release binary produced the same four-suite TOTAL
`200/283` as baseline, with no new ERROR/FAIL and no per-suite change
(50/52, 27/27, 79/135, 44/69). The MV provenance is still the leading clue.

Debug-only note: both baseline and candidate `oxmpeg-framecrc` debug binaries
abort at `core/src/ptr/mod.rs:554` in `mc::mc_luma` on this vector. The abort is
pre-existing and unrelated to the candidate; debug builds are not usable as a
parity gate for these vectors.

## P_SKIP MV chain resolved, field-row mapping blocker (2026-11-28, no patch)

At the new baseline `6c97e57` (201/283), paired release tracing and gdb resolved
the `[6,0]` chain. Coded P_16x16 MB(4,1) has `mvp=[0,0]`, `mvd=[6,0]`, producing
`mv=[6,0] ref=0`. P_SKIP MB(5,1) has A=`[6,0] ref=0`, B=`[0,0] ref=-1`,
C=`[0,0] ref=-1`, so Oxmpeg's `predict_mv_skip_full()` picks A and propagates it
along the skip chain. FFmpeg at `h264_mvpred.h:429` has the same A, but computes
`top_mb_xy = mb_xy - (mb_stride << MB_FIELD) = -116`, out of range, so
`top_type=0` and it jumps to `zeromv`, yielding `[0,0]`. The divergence is field
top-neighbor availability, not MV cache contents or reference list order.

A candidate using `mb_idx - 2*mb_width` for field-mode top neighbors and
simulating FFmpeg's `zeromv` changed MB(5,1) to `[0,0]` and the vector MD5 from
`df9bb164...` to `36a73ece...` (expected `7c05357a...`), but the full four-suite
TOTAL stayed at 201/283 with no new ERROR/FAIL, so it was reverted.

The deeper blocker is frame-row mapping: with deblock disabled, no-deblock YUV
matches through frame row 31, then Oxmpeg writes row 32 as `[505,505,505,...]`
versus FFmpeg `[82,92,111,...]`, row 40 as `[493,481,457,...]` versus
`[82,92,111,...]`, and row 66 as all zero. `luma_block_offset()` applies the
MBAFF `mb_y & !1` pair stride to every field-coded MB, which is wrong for PAFF
after the second field row. Fixing P_SKIP alone cannot change the suite while
this mapping is broken.

## Measured 4:2:2 interlaced triage at 1460d63 (2026-11-29, no patch)

All four remaining `Hi422FREXT16-19` vectors are CABAC, not CAVLC: 16/18 are
PAFF (`picture_structure=1`) and 17/19 are MBAFF (`picture_structure=3`,
`mb_aff_frame=1`), so the w28 CAVLC patch cannot be copied wholesale.
Measurements with deblock disabled (`OXMPEG_NO_DEBLOCK=1` vs FFmpeg
`-skip_loop_filter all -fps_mode passthrough`):

| Vector | frame 0 | frame 1 |
|---|---|---|
| HF16 (PAFF, 1920x1088) | first Y(82,1) 60/58, row 32 at x=0 `505` vs `82`, Y diff 2,039,544 | first Y(1600,0) 62/65, Y diff 2,030,823 |
| HF18 (PAFF, 720x480) | first Y(416,1) 395/398, row 32 at x=0 `495` vs `398`, Y diff 326,283 | first Y(336,0) 451/435, Y diff 328,390 |
| HF17 (MBAFF, 1920x1088) | all three planes byte-exact | first Y(1304,0) 68/65, Y diff 2,015,192 |
| HF19 (MBAFF, 720x480) | all three planes byte-exact | first Y(81,0) 342/341, Y diff 342,885 |

HF16/HF18 frame 0 is a field-row mapping plus field-reference MVP problem:
even/ top-field row 0..31 is correct, row 32 is wrong and row 33/64 go to
zero; the bottom-field error starts at the known P_SKIP MB with left-inherited
MV instead of FFmpeg's `zeromv`. HF17/HF19 frame 0 is only a 4:2:0-style
deblock/parity delta (<=3) when deblock is on, so it is not the blocker.

HF17/HF19 frame 1 is the MBAFF CABAC chain from Appendix AN/AP: FFmpeg
`MB_MBAFF(sl) = mb_aff_frame && mb_field_decoding_flag` does not double
`ref_count` for frame-mode MBs, while Oxmpeg passes literal `true`; the
aligned-only CABAC init and `ref_idx >> 1` then shift the stream. Measured
FFmpeg ground truth: HF17 MB(81,0) `mb_type=0x23008, cbp=16, mv=[0,0]`;
HF19 MB(5,0) `0x3040, cbp=0, mv=[0,-11]`.

Repair order: (A) per-MB `mb_mbaff`, NAL raw-parity unaligned init, and
field-domain `ref_idx` preservation for HF17/HF19; (B) PAFF neighbour/row
stepping for HF16/HF18, reusing only the shared hunks of
`/var/cache/zstd5/w28-cvfi-paff.patch` and keeping the `!chroma422` chroma
parity guard; (C) u16 4:2:2 prediction/IDCT trace at top-field row 32 if the
residual `505/495` values remain. Do not apply the W20 P_SKIP-only fix,
W13 row stepping alone, or any CAVLC-specific hunks. Evidence:
`/var/cache/zstd5/hi422-measure/` (persistent).

## Measured staged attempt at 1921981 (2026-11-29, no patch)

Wave 32 applied the A/B stages in order and measured each with a fresh release
binary:

- Stage A (per-MB `mb_mbaff` + NAL raw-parity unaligned CABAC init): HF17 frame 1
  Y(1304,0) went 68 -> 65 (matching FFmpeg) and the first difference moved to
  (1808,0); HF19 Y(81,0) went 342 -> 341 (matching). Both frame 0 vectors
  stayed byte-exact. TOTAL stayed 201/283.
- Adding field-domain `ref_idx` preservation produced similar pixel values but
  introduced a real 120 s timeout on `HCHP3_HHI_A`, so that sub-variant was
  rejected.
- Stage B (PAFF shared hunks from `w28-cvfi-paff.patch`: `field_top` two-row
  neighbours, field row stepping, top-right widening, L1 `self_field_ref`
  guard; no CAVLC hunks and no `cmvy` chroma parity): HF16 frame 0 became
  **byte-exact**; HF18 frame 0 Y diff dropped 326283 -> 235 with row 32/33/64
  x=0 now 398/398, 398/398 and 366/366. Their frame 1 errors also dropped.
- A+B together preserved both improvements: HF17/HF19 first-difference
  probes matched FFmpeg and HF16/HF18 frame 0 stayed exact; `HCHP3_HHI_A`
  remained FAIL without timing out.

The four-suite TOTAL was 201/283 at every stage (50/52, 27/27, 80/135,
44/69) with no new ERROR/timeout in the final variants. Stage C was not needed
because the `505/495` row-32 residual disappeared after Stage B. All
candidates were reverted; no commit. Logs: `/tmp/ai-agent/w32-*.log`
(ephemeral), YUV/scripts in `/var/cache/zstd5/hi422-measure/`.

## Wave 33 frame-1 ground truth and reproducibility caveat (2026-11-29, no patch)

Rebuilding Stage A+B from persisted artifacts reproduced the HF17/HF19 frame 1
probe pixels exactly: HF17 Y(1304,0) 65/65 and HF19 Y(81,0) 341/341. The next
divergences were measured:

- HF17 frame 1 first diff Y(1808,0) 87/FFmpeg 65. FFmpeg MB(113,0) is
  field-mode `mbt=0x1088, cbp=16, mv=[0,0], ref_cache=17`, no luma residual;
  Oxmpeg parsed `mt=0, cbp=11` with non-zero coefficients and produced 87.
- HF19 frame 1 first diff Y(0,1) 401/FFmpeg 412. FFmpeg MBAFF pair(0,0) has
  both top and bottom MBs as skip (`mbt=0x23008, mv=[0,0]`); Oxmpeg decoded
  the bottom MB as coded field-mode and wrote reference row 16 into frame row 1.

The rebuilt candidate stayed at 201/283 with no new ERROR/timeout. Importantly,
wave 32's Stage B pixel gains for HF16/HF18 (frame 0 exact / Y diff 235) could
not be reproduced from the persisted patch plus documentation; the earlier
exact variant likely lived only in ephemeral `/tmp` scripts. Future attempts
should persist each successful hunk set, not just the final patch. Both
hypotheses failed or were previously rejected, so no patch was committed.


## Hi422FREXT16-19 4:2:2 high-depth verification (2026-12-07, patch 157e19a)

Baseline HEAD 32d685c, fresh release binary in an isolated target dir:
JVT-AVC_V1 83/135, JVT-FR-EXT 44/69, four-suite total 204/283.

- **Sample scaling is correct where field structure is correct.**
  HF17/HF19 (MBAFF) frame 0 is byte-exact against `ffmpeg_g` on all three
  planes with deblocking disabled, so 10-bit 4:2:2 dequant, IDCT, prediction
  and output packing are right.
- **HF16/HF18 are entirely PAFF field pictures** (gdb `picture_structure`
  is 1/2 for every picture, even though the first IDR parses as a frame
  picture). The top field matches FFmpeg byte-for-byte for the first 16 MB
  rows, i.e. frame even rows 0..30 including chroma; the first bad frame row
  is 32 in Y, U and V. That is the known field row-mapping bug owned by the
  PAFF/MBAFF agents, not a bit-depth issue.
- **Deblocking-enabled HF17/HF19 frame 0 diverged** from FFmpeg in 176690 /
  52132 samples (max delta 29 / 15) although the reconstruction was exact.
  Root cause in `deblock.rs`: the MBAFF mixed-interlace special edges
  (`deblock_mbaff_first_vert_edge`, `deblock_mbaff_horiz_edge0`) always
  filtered `pic.y/u/v`, which are unused for bit depth > 8, and they lacked
  FFmpeg's `alpha/beta/tc << (BIT_DEPTH - 8)` scaling and the 4:2:2 chroma
  `inner_iters=2` / 8-row second-strip offset. Fixed in 157e19a: frame 0 is
  now byte-exact on both vectors with deblocking on (0 differing samples).
- Frames 1+ still diverge on HF17/HF19 (MBAFF field/CABAC chain, see the waves
  above), so the four vectors still FAIL and the suite stays 204/283
  (50/52, 27/27, 83/135, 44/69). No regression, no vector flipped.

## Hi422FREXT16-19 deblock table and patch boundary audit (2026-12-07)

Measured with the isolated target-dir binary (`CARGO_TARGET_DIR=/var/cache/zstd5/h264f-target`),
reference `/var/cache/zstd5/ffmpeg-src-w61/ffmpeg_g -threads 1` (deblock off via
`-skip_loop_filter all`, Oxmpeg deblock off via `OXMPEG_NO_DEBLOCK=1`), output
`yuv422p10le`. Counts are differing samples in **frame 0**, all planes:

| vector | deblock | base Y / U / V | patched Y / U / V | first diff (base) | first diff (patched) |
|---|---|---|---|---|---|
| HF16 (PAFF) | on  | 2048154 / 1016371 / 997374 | same | Y(62,1) | Y(62,1) |
| HF16 (PAFF) | off | 2039544 / 1011888 / 994071 | same | Y(82,1) | Y(82,1) |
| HF17 (MBAFF) | on  | 117407 / 39030 / 20253 | **0 / 0 / 0** | Y(270,0) | EXACT |
| HF17 (MBAFF) | off | EXACT | EXACT | - | - |
| HF18 (PAFF) | on  | 327999 / 163735 / 163188 | same | Y(399,1) | Y(399,1) |
| HF18 (PAFF) | off | 326283 / 162614 / 162291 | same | Y(416,1) | Y(416,1) |
| HF19 (MBAFF) | on  | 34500 / 9998 / 7634 | **0 / 0 / 0** | Y(125,0) | EXACT |
| HF19 (MBAFF) | off | EXACT | EXACT | - | - |

Field-structure attribution for the PAFF vectors: gdb shows every HF16/HF18
picture has `picture_structure` 1 or 2 (top/bottom field). Frame 0 is the first
divergence. Odd frame rows (bottom field) differ from frame row 1 on; even rows
(top field) are byte-exact through frame row 30 on Y, U and V, and the first
wrong even row is 32 on all three planes. That is the known field row-mapping
bug, owned by the PAFF/MBAFF work, not a bit-depth/scaling problem. HF17/HF19
frames 1+ still diverge in the MBAFF field/CABAC chain.

Patch boundary: the 4:2:2 chroma strip offset and `inner_iters=2` are applied
only when `P::BITS > 8`, so the 8-bit MBAFF path stays byte-identical; the u16
plane dispatch and the `<< (BIT_DEPTH - 8)` threshold scaling only change
high-depth pictures. Build `cargo build --release -p oxmpeg-fate --bin
oxmpeg-framecrc` exit code 0. Full suite after the patch: 204/283
(50/52, 27/27, 83/135, 44/69), the JVT-AVC_V1 FAIL list unchanged.
