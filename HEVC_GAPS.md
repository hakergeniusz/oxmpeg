# HEVC remaining gaps

## I_PCM sample decoding

Fixed 2026-11-27 at commit `86c1ccc` (cherry-picked from agent worktree).

`decode_pcm()` previously read only the luma samples and then called a plain
`Cabac::reinit()`. FFmpeg's `hls_pcm_sample()` (`hevcdec.c:1682`) reads luma,
then Cb and Cr, from a byte-aligned bit reader, and then calls
`skip_bytes(&lc->sub.cc, (length + 7) >> 3)` to restart CABAC past all PCM
bytes. Oxmpeg now follows that order and `Cabac::reinit_skipping(n)` models
`skip_bytes`.

Measured on `hevc-conformance/ipcm_B_NEC_2.bit` (1 frame, 416x240, yuv420p):
before the fix, 38133 luma bytes differed and the PCM area was shifted garbage;
after that fix, the luma plane matched FFmpeg byte for byte, including the
16x16 PCM block at x=128, y=128. At that commit the chroma planes still
differed, first at Cb x=160, y=0; commit `9f0d242` later made the vector fully
bit-exact (see "Next measured targets" below).

Side effect: vectors that previously emitted wrong frames from broken PCM
input, such as `DBLK_D_VIXS_1.bit`, now return `InvalidData` early. This is
intentional: it is better to reject a stream than to emit silently wrong
pixels.

## Overall parity

Current: **221/227** bit-exact vectors (97.4%, 2026-12-23) with the reference
flags `-reinit_filter 0 -noautorotate -an`. Earlier current values were
192/227 at `fda94c8`, 133/227 after `2d7af9c`, and 90/227, 87/227 and 83/227 at
`5af2515`. The progression below is recorded at the commits named in each step.
The 6 remaining failures (reference limitations or reference drift, not Oxmpeg
bugs) are:
- `two_first_slice.mp4` (FAIL): truncated damaged stream; Oxmpeg matches the
  single-threaded reference on the 30 FATE-window frames, but the damaged tail
  is thread-dependent.
- `hdr10plus-padded-1f.mp4` (REFFAIL): reference cannot decode the padded
  HDR10+ SEI.
- `EXT_A_ericsson_3.bit` (REFFAIL): reference cannot decode (SPS
  multilayer-extension overread).
- `TSUNEQBD_A_MAIN10_Technicolor_2.bit` (REFFAIL): reference cannot decode
  (luma/chroma bit-depth mismatch).
- `12bit-444-qp74.hevc` (FAIL): FFmpeg output changed after the pinned 8.0.git
  reference; Oxmpeg matches the pinned-reference CRC `0xe49d741e`, n9.1 emits
  `0x676fd247`.
- `12bit-444-qp75.hevc` (FAIL): FFmpeg output changed after the pinned 8.0.git
  reference; Oxmpeg matches the pinned-reference CRC `0xd93c96fd`, n9.1 emits
  `0x7305dde0`.

`tile_row_order_damaged.hevc` now passes (matches the single-threaded reference
on all 6 frames; see "Thread dependence of the two damaged streams, measured
(2026-12-17)" below). `DSLICE_B_HHI_5.bit` has timed out occasionally under
load but decodes normally when run directly on both decoders, so it is an
environmental flake, not a remaining failure.

Baseline at `f6d844c` was 3/227 bit-exact vectors: one real match,
`cbf_cr_cb_TUDepth_4_circle.h265`, and two trivial 384-byte constant
frame-packing vectors. The PCM fix does not change that count because its
target vector still has chroma differences. A full 227-vector framecrc sweep
after the PCM fix completed: 3/227 MATCH, 222 FAIL, 2 ERROR (no regression).
Commit `9f0d242` then fixed the chroma TU width passed to neighbour
availability, lifting parity to 8/227 (five IPCM vectors newly matching, the
original three retained).

`oxmpeg-framecrc` links both HEVC decoders: the native port registers as
`hevc` at priority 100 and the `oxideav` adapter as `hevc_oxideav` at
priority 110, so the adapter wins by default. The 221/227 numbers in this
file are native (`OXMPEG_DECODER=hevc`): the recorded sweep logs pass
`MVHEVCS_E/F` at 48 frames, which only the native decoder reproduces (the
adapter emits 96). At `3492364c` a default sweep measures 190/227.

## Thread dependence of the two damaged streams, measured (2026-12-17)

Vectors `hevc/tile_row_order_damaged.hevc` (6 frames, 256x192) and
`hevc/two_first_slice.mp4` (1920x1080, truncated, 34 reference frames).
Reference: `<ffmpeg-src>/ffmpeg_g`, `ffmpeg version
N-129241-g05c674c913`, md5 `8516db0d2b432b06355e973504db64d9`. Command, the
same one the sweep uses:

    $REF -bitexact -v error -reinit_filter 0 -noautorotate [-threads N] \
        -i <vector> -an -f framecrc -

The table is the md5 of the per-frame CRC field sequence (what the sweep
compares):

| threads | tile_row_order_damaged | two_first_slice |
|---------|------------------------|-----------------|
| 1       | 2078161230a6c05a7e9091607b36fbbb | 0a3c8596ddb5c1f5040efa0982e8644d |
| 2       | 8629af84afba50fddedf7dc458a5f14f | c16f8e8bce0971f753fb1147626f9cdb |
| 3       | ebadd9218c8021128ca22a2e3b3a9fe1 | 39042d5b63db98448711453d273bac52 |
| 4       | 430f98102b7559727a8eb0a9ac675c7f | 0645caf23d94497e93fa70f9d5ed1290 |
| 8       | b18f504574abbb20429db15f15700681 | efdcd7c879ccfb353480d1aee701c266 |
| 12      | b18f504574abbb20429db15f15700681 | be3387b7b0cd36369f9b89767587c1cd |
| default | b18f504574abbb20429db15f15700681 | efdcd7c879ccfb353480d1aee701c266 |

Five distinct reference outputs for the tile vector over 1/2/3/4/8 threads
and six for `two_first_slice.mp4`. The reference is not even run-to-run
stable: `two_first_slice.mp4` at `-threads 2` (the FATE setting) gave two
different sequences in 10 runs (7x `c16f8e...`, 3x `39042d...`), and at the
default thread count one run of 10 differed
(`190b600b38e3381e4c804e58c0447ab0`). A default-thread run of the tile vector
earlier in the same session gave `2a04b1d70bb7997afed572d58934cc2f`, which no
explicit `-threads` value reproduced later.

Mechanism: frame threading, not the tile/WPP entropy path. With
`-thread_type slice` (WPP threads) every count reproduces the `-threads 1`
output exactly for both vectors; only `-thread_type frame` changes it. The
decoded pictures are also reassigned to different output positions: at
`-threads 4` the tile vector outputs `0xa2ec2f8a` at frame 3 and
`0xce9f703b` at frame 4, positions those pictures occupy at frames 4 and 2
with 1-3 threads. This matches the code: with frame threads a dependent
picture consumes reference rows through `ff_progress_frame_await`
(`hevc/hevcdec.c:2066`, `hevc/refs.c:492`) before the reference picture is
finished, so a damaged picture's incomplete content is read differently
depending on how many frames are in flight.

Oxmpeg side: the HEVC decoder has no threading at all (no thread primitives
in `codecs/oxmpeg-codec-hevc`; `OXMPEG_THREADS` is read only by the H.264
decoder, `codecs/oxmpeg-codec-h264/src/decoder.rs:99`), so `OXMPEG_THREADS=1`
is a no-op for HEVC. Ten runs with the default environment and ten with
`OXMPEG_THREADS=1` each produced one value. Measured with the native decoder
(`OXMPEG_DECODER=hevc`, needed because the `oxideav` adapter registers at
priority 110 at this HEAD):

- `tile_row_order_damaged.hevc`: `2078161230a6c05a7e9091607b36fbbb`, equal to
  the reference `-threads 1` output on all 6 frames.
- `two_first_slice.mp4`: `4d1dd9d94f8d1d1ccddd867705a35931`, 35 frames.
  Frames 0-29 are identical to the reference `-threads 1` output; frames
  30-33 (the truncated tail) differ from every reference thread setting and
  one extra frame is output.

FATE's own reference for `two_first_slice.mp4` (`tests/fate/hevc.mak:301`)
is generated with `threads=2` and `-t 00:02.00`, i.e. only the first 30
frames, which are thread-independent.

Verdict: reference limitation (ceiling), not an Oxmpeg race. There is no
deterministic reference oracle for the damaged frames. Oxmpeg matches the
single-threaded reference wherever that reference is deterministic (tile:
6/6 frames; `two_first_slice.mp4`: 30/30 frames in the FATE window). A
`-threads 1` reference run would restore a deterministic oracle for the
sweep.

## The three reference-undecodable vectors, characterized (2026-12-18)

The three REFFAIL entries of the 221/227 sweep are vectors the reference
FFmpeg (N-129241-g05c674c913, `<ffmpeg-src>/ffmpeg_g`)
rejects before emitting any frame. The system FFmpeg (n9.1) rejects all three
identically. Measured with a fresh build of this tree at `3492364c` and
`OXMPEG_DECODER=hevc`; the native sweep reproduces 221/227 exactly.

| vector | reference failure | Oxmpeg native | verdict |
|---|---|---|---|
| `hevc/hdr10plus-padded-1f.mp4` | prefix SEI: the HDR10+ `user_data_registered_itu_t_t35` payload is padded to 1024 bytes and `av_dynamic_hdr_plus_from_t35()` rejects any size above `AV_HDR_PLUS_MAX_PAYLOAD_SIZE` (907) | 1 frame, framecrc `0x4a0bddb6` | reference limitation; Oxmpeg output verified (see below) |
| `hevc-conformance/EXT_A_ericsson_3.bit` | SPS parse: "Overread SPS by 8 bits" (`ps.c:1713`); the SPS sets `range_extension=1` and `multilayer_extension=1` and the multilayer extension syntax is longer than the 1 bit FFmpeg skips | SPS parse fails -> 0 frames, stream dimensions 0x0 | parameter-set extension ceiling in both implementations, not a regression |
| `hevc-conformance/TSUNEQBD_A_MAIN10_Technicolor_2.bit` | SPS parse: "Luma bit depth (10) is different from chroma bit depth (9), this is unsupported." (`ps.c:1381`) | same SPS check (`sps.rs`, `bit_depth_chroma != bit_depth`) -> 0 frames | unsupported-feature ceiling; no reference output exists to compare against |

Details:

- `hdr10plus-padded-1f.mp4`: the prefix SEI is payload type 4, declared size
  1024, of which only 41 bytes are non-zero; the rest is zero padding with
  emulation-prevention bytes. `AV_HDR_PLUS_MAX_PAYLOAD_SIZE` is 907
  (`libavutil/hdr_dynamic_metadata.h:360`) and `hdr_dynamic_metadata.c:69-70`
  returns `AVERROR(EINVAL)` for a larger payload, which surfaces as "Error
  parsing NAL unit #0" and aborts the decode before the IDR slice is touched.
  With only the SEI NAL removed (picture NALs untouched) the reference decodes
  the single 1920x1080 frame to framecrc `0x4a0bddb6`, identical to Oxmpeg on
  the unmodified file.
- `EXT_A_ericsson_3.bit`: gdb at the `sps->extension_present` read
  (`ps.c:1544`) gives `gb->index=230`, `gb->size_in_bits=232`,
  `vui_present=1`, `range_extension=1`, `multilayer_extension=1`,
  `sps_3d_extension=0`, `scc_extension=0`, `chroma_format_idc=1`,
  `bit_depth=8`, 416x240. At `ps.c:1713` `get_bits_left(gb)` is -8, so FFmpeg
  returns `AVERROR_INVALIDDATA` and never stores SPS 0. Oxmpeg's SPS parser
  follows the same syntax order and also rejects the RBSP (the demuxer probe
  reports 0x0 dimensions).
- `TSUNEQBD_A_MAIN10_Technicolor_2.bit`: luma 10 bit, chroma 9 bit. Both
  FFmpeg and the native Oxmpeg decoder reject the SPS by design. The
  `hevc_oxideav` adapter emits 8 frames, but no decoder on this machine
  produces an oracle for unequal luma/chroma bit depth, so that output is
  unverified and this vector stays a ceiling.

## Next measured targets

- `ipcm_B_NEC_2.bit` is now fully bit-exact: framecrc `0xc80d43f8`, with Y,
  Cb and Cr byte-identical. The chroma bug was not in PCM sample reading:
  `hls_transform_unit()` passed the luma TU width `size << hshift` to
  `predict_chroma_tu()` / `set_neighbour_available()`. FFmpeg `hevcdec.c:1428`
  uses the chroma width `1 << (log2_trafo_size_c + hshift)`. Four call sites
  now pass `size_c << hshift`.
- `cbf_cr_cb_TUDepth_4_circle.h265` is already fully bit-exact at HEAD: Y 0,
  Cb 0 and Cr 0 differing bytes, framecrc `0x0127a0d9` on both decoders. Older
  notes claiming a residual +2 Cr offset were stale; `1973a7d` (cross-component
  prediction gate plus no Cb-to-Cr SAO copy) already fixed it. Do not spend
  another pass on that vector.
- `hevc-conformance/MERGE_E_TI_3.bit`: the Cb/Cr(67,0) divergence was fixed by
  commit `9f0d242`; the first luma difference moved to Y(384,6). Historical
  ground truth and the update are in `HEVC_MERGE_TRIAGE.md`.
- Do not reapply the odd-pointer CABAC init experiment; it made parity worse.

---

## RESOLVED: inter TU internal deblock edges (commit f32250c, 2026-11-27)

Vector `hevc-conformance/CIP_C_Panasonic_2.bit`: frame 0 exact, frame 1 had
1713 differing luma bytes, first at x=271,y=0 (Oxmpeg 152, FFmpeg 150); chroma
matched. gdb on both decoders showed identical MC output (162) and residual
coefficient c[15]=-12, exonerating motion compensation and residual coding.

FFmpeg `filter.c:551` measured `bs0=bs1=0` at x=264/272, y=0..24; its
`ff_hevc_deblocking_boundary_strengths()` compares only MvField for internal
edges, while `cbf_luma` is used only for a TU's own top/left edges. Oxmpeg's
`edge_bs()` used cbf on internal edges (`pcbf=qcbf=1` gave bs=1) and filtered
150,159 into 152,157 at x=272. A new `internal_edge_bs()` skips cbf in the two
internal loops of `boundary_strengths()`.

Verified: both frames byte-exact on all planes; full 227-vector sweep 8/227 ->
32/227 with no regressions (`DSLICE_B_HHI_5.bit` only load-timeout, already
failing before).

## CIP_A_Panasonic_3.bit first divergence (2026-11-27, no patch)

Vector: `hevc-conformance/CIP_A_Panasonic_3.bit` (11957 bytes, 2 frames,
416x240 yuv420p, Main). Frame 0 bit-exact (`0x6e1f16d0`), frame 1 differs:
Oxmpeg `0x3e35865a`, FFmpeg `0x5be5bde9`. Frame 1 diffs: Y 2353/99840,
Cb 300/24960, Cr 634/24960. First luma difference at (80,61): Oxmpeg 124,
FFmpeg 123; large full-8x8-block differences start at CTU (1,1)/(1,2), e.g.
(64,64) 122 vs 116 and (66,64) 120 vs 95.

FFmpeg gdb values at `deblocking_filter_CTB()` entry for CTB (64,64), POC 1:
Y(80,61)=123, Y(64,64)=111, Y(66,64)=101, Y(70,70)=98, Y(80,64)=121,
Y(96,80)=124, Y(64,128)=64, Y(80,128)=80. Most internal edges are bs=2
(intra blocks), with zeros at x=120 and x=72 for y=80/88. SAO was not
triggered at that CTB but was not directly confirmed to be disabled.

No Oxmpeg-side intermediate values were captured: the isolated build was
blocked by 13 concurrent cargo processes / rav1d nasm scripts and exceeded the
time budget. Deblocking, SAO and reconstruction remain unexonerated. Next step:
pair the Oxmpeg pre-deblock samples at the coordinates above with the FFmpeg
values. Evidence: `/tmp/ai-agent/HEVC_C_GT.md` (ephemeral).

## IPRED_B_Nokia_3.bit first divergence (2026-11-27, no patch)

Vector: `hevc-conformance/IPRED_B_Nokia_3.bit` (29168 bytes, 1 frame,
1920x1080 yuv420p). FFmpeg framecrc `0x11ef5ddd`, Oxmpeg `0xe0e6497a`.
First luma difference (320,1): Oxmpeg 30, FFmpeg 29. First chroma differences
(160,0): Cb 152 vs 153, Cr 124 vs 123. All differences are +/-1 at CTB
boundaries (multiples of 64), pointing at deblock or SAO edge handling.

FFmpeg gdb measurements for CTB(5,0): all three components use SAO_EDGE with
EO_HORIZ, offsets Y `{0,1,0,0,-1}`, Cb `{0,1,1,0,0}`, Cr `{0,0,1,0,-1}`.
Vertical deblock: luma bs=2, qp=22, tc=1; Cb bs=2, c_tc=1. Y(320,1) goes
28 -> 29 from deblock with SAO unchanged; Cb(160,0) goes 151 -> 152 from
deblock then +1 to 153 from SAO. FFmpeg pads the row above the first line
with zeros, not a copy of row 0.

No Oxmpeg-side staged values were captured: the isolated trace build was
blocked by cargo registry locks and concurrent rav1d/rav1e NASM scripts,
exceeding the 20-minute budget. Probes were reverted; tree clean at d86b9d2.
Next step: add Oxmpeg deblock/SAO traces at the CTB(5,0) boundaries and pair
with the FFmpeg values above. Evidence: `/tmp/ai-agent/HEVC_D_GT.md`.

## RESOLVED: CIP neighbour availability per PU (commit 39c6b34, 2026-11-27)

On `CIP_A_Panasonic_3.bit` frame 1, both decoders reconstructed 128 and
vertical deblock produced 123, but Oxmpeg's horizontal deblock at (80,64) made
it 124 because the q-side samples differed. Tracing back to TU(64,64) 32x32
intra planar: FFmpeg predicted 122/121/120/119 while Oxmpeg predicted 128
because it treated all reference samples as unavailable.

gdb values: FFmpeg `cip=1` with cand_up/left/up_right/bottom_left all 1;
Oxmpeg's per-pixel AND check made all four false. FFmpeg
`pred_template.c:167-207` samples every 2 pixels per PU and ORs the intra
flags, including an `on_pu_edge` condition. Oxmpeg now follows that rule.

Verified: target vector luma diffs 2353 -> 1867, total differing bytes
3287 -> 2809, first diff moved from (80,61) to (72,62). Full 227-vector sweep
unchanged at 32/227 with no new errors.

Resolved later by `e7a65a6`: FFmpeg's CIP sample replacement macros
(`EXTEND_LEFT_CIP`, `EXTEND_DOWN_CIP`, `EXTEND_UP_CIP`, `EXTEND_RIGHT_CIP`) are
now applied after neighbour collection. `CIP_A_Panasonic_3.bit` became
byte-exact (2809 -> 0 differing bytes) and HEVC parity rose to 32/227.

## Intra prediction exonerated on IPRED/CIP vectors (2026-11-27)

`IPRED_C_Mitsubishi_3.bit`: first frame diff Y(384,31) Oxmpeg 139 vs FFmpeg 140,
Cb(176,0) 133 vs 136. gdb at `pred_template.c:383` captured four luma TUs
covering the point; FFmpeg predictions 154, 83, 158, 60 for the respective
(x0,y0,log2,mode) tuples. Oxmpeg tracing produced the identical four values
with matching neighbor-availability flags on the same TUs and modes.

`cip_B_NEC_2.bit`: frame 0 exact, frame 1 first diff Y(360,32) 97 vs 95.
gdb on an 8x8 planar TU (x0=360,y0=32,mode=0) gave FFmpeg prediction samples
82 77 75 77 81 84 83 81 ...; all 64 Oxmpeg samples matched byte-for-byte.

`IPRED_C_Mitsubishi_2.bit` and `IPRED_A_docomo_2.bit` show only small +/-1 to
+/-3 edge differences, consistent with deblock/SAO rather than prediction.

Conclusion: intra prediction is not the cause for these vectors. Do not repeat
this investigation; focus on post-prediction deblock/SAO stages. No patch.

## RESOLVED: SAO edge padding at CTB boundaries (commit d8531ba, 2026-11-27)

`filter.rs` used `x0 + xx.saturating_sub(1)` for SAO edge fill; with `usize`
and `xx=0` that picked the current column instead of `x-1`. Image-edge
padding also clamped to a copy of the first row/column, while FFmpeg's
`sao_filter_CTB()` leaves zeros in `edge_emu_buffer`.

Paired trace on IPRED_B_Nokia_3 CTB(5,0): deblock produced the same values as
FFmpeg (Y(320,1) 28->29, Cb(160,0) 151->152). Oxmpeg's SAO left neighbour was
152 (duplicated first column) while FFmpeg's was 156. With Cb offsets
`{0,1,1,0,0}`, `cmp(152,156)=-1` omitted the `+1`, giving 152 instead of 153.

After the fix: Cb(160,0)=153, Cr(160,0)=123, both first chroma diffs gone.
IPRED differing bytes 5901 -> 5577 (Y 170->54). Full 227-vector sweep stays
32/227 with no new errors; the DSLICE_B_HHI_5 timeout disappeared (errors
3 -> 2). CIP_A_Panasonic_3 was unchanged (2809 diffs) at that point; the later
CIP sample-replacement fix `e7a65a6` made it byte-exact (0 diffs).

## MERGE_E_TI_3 current first divergence (2026-11-27, no patch)

At current HEAD, `Y(384,6)` is no longer a divergence: both decoders output 141
after deblock and SAO. The new first difference is frame 0 `Y(192,63)`:
Wedo 95 vs FFmpeg 97; Cb(336,0) 109 vs 108, Cr(240,15) 138 vs 140; 757
differing bytes in frame 0.

Paired values at CTB(3,0): FFmpeg gdb shows pre-deblock Y(192,63)=97,
post-deblock=97, SAO type 2/2/2, luma EO class 3, offsets `0,2,0,-1,-2`,
`lfase=1`, `restore=0`, post-SAO=97. Oxmpeg tracing shows pre-filter 94,
post-deblock 97 (matching FFmpeg), then SAO changes it to 95. The bottom-left
padding sample read 0 from the left CTB's `sao_v` while the picture/diagonal
sample was 116.

An experimental SAO corner-padding reorder with a diagonal-CTB applied check
changed the padding value to 174 but left all 757 differences unchanged, so
that hypothesis is incomplete and was reverted. Next step: reproduce FFmpeg's
one-CTB-delayed interleaved deblock/SAO ordering, then pair corner padding
again. Evidence: `/tmp/ai-agent/merge_next_*` (ephemeral).

---

## SAO edge fixes combined result (2026-11-27)

Two complementary SAO fixes were merged at HEAD: `b07857b` selects the
diagonal neighbour CTB for padding corners with correct `height+1`/`width+1`
bounds, and `1c1693d` allocates separate edge buffers per component (FFmpeg
`hevcdec.c:150-166`). Their conflict in `filter.rs` was resolved by keeping
both the diagonal-CTB selection and the per-component indexing.

Full 227-vector sweep: 10/227 -> **32/227 MATCH** with zero regressions. Newly
matching vectors: `EXT_A_ericsson_4.bit`, `POC_A_Bossen_3.bit`,
`IPRED_A_docomo_2.bit`, `IPRED_B_Nokia_3.bit`, `IPRED_C_Mitsubishi_2.bit`,
`IPRED_C_Mitsubishi_3.bit`, `MAXBINS_A_TI_4.bit`, `OPFLAG_B_Qualcomm_1.bit`.
Both ERROR entries remain vectors where neither decoder emits frames.

## Sony/RAP cluster triage (2026-11-27, no patch)

- `RAP_A_docomo_4.bit`: Oxmpeg emits 0 frames vs FFmpeg 86;
  `RAP_B_Bossen_1.bit`: 64 vs 80 frames. Both are frame-count issues, not
  pixel-level divergence targets.
- No file actually starts with `Sony_`; the Sony family uses `*_Sony_*` /
  `*_SONY_*` and all currently fail.
- `INITQP_A_Sony_1.bit`: the apparent frame 0 difference came from an older
  binary; with a current HEAD build frame 0 is exact. gdb and Oxmpeg tracing
  at CTB(5,1) matched through deblock and SAO, so that location is cleared.
- `SLIST_A_Sony_4.bit`: frame 0 exact; frame 1 differs massively
  (Y 381005/399360 bytes). Paired trace shows the divergence already at
  `filter_picture()` entry for decode-order frame 4: Oxmpeg Y(1,0)=156,
  Y(80,0)=152 vs FFmpeg 151/135. The cause is reconstruction/reference-frame
  selection or slice reordering, not deblock/SAO.

No measured single cause in budget; probes reverted, no patch. Evidence:
`/tmp/ai-agent/HEVC_CLUSTER_B_EVIDENCE.md` (ephemeral).

## RESOLVED: CU part_mode timing (commit 8073af8, 2026-11-28)

Oxmpeg assigned `self.part_mode = part_mode` after decoding PUs, so merge
candidate derivation used the previous CU's partition. FFmpeg stores
`lc->cu.part_mode` before PU decode. On `VPSID_A_VIDYO_1.bit` frame 1 PU(104,0),
the stale `Part2Nx2N` made `is_available_a1` accept a left candidate that should
have been rejected, yielding MV(10,1) instead of FFmpeg's MV(0,0). This was the
shared `f1 Y(102,0)` signature seen across seven differently named vectors.

Fix: set `self.part_mode` immediately after computing `intra_split`, before PU
decode. Verified `VPSID_A_VIDYO_1` frames 0-2 byte-exact, first diff moved from
frame 1 to frame 3, divergent bytes 233619 -> 45422. Full sweep 18/227 ->
32/227 with `cip_B_NEC_2.bit` and `cip_B_NEC_3.bit` newly matching, all prior
matches preserved, no new errors.

## Largest remaining inter signature: 11-vector temporal merge (2026-11-28)

After commit 8073af8, the largest exact shared signature among the 77 inter
vectors is 11 vectors with `f1 Y(0,0) Oxmpeg 139 / FFmpeg 138`:
`MERGE_A/B/C/D_TI_3`, `PMERGE_A/B/C/D/E_TI_3`, `RPS_A_docomo_4`,
`RPS_F_docomo_1`. Next largest groups have only 5 and 3 members.

Paired measurements at POC1 PU(0,0), 32x32:
- FFmpeg skip merge candidate `BI`, ref=(0,0), mv=(-3,0)/(3,0), with all
  `lc->na` neighbour flags zero, so the candidate must be temporal
  (collocated). FFmpeg collocated: `colPic=2`, temporal `pf=L0`,
  `colmv=(-6,-1)`, POC-scaled to `(-3,0)`.
- Oxmpeg's merge call (gdb hit 257, x0=0,y0=0,32x32) returned `pf=BI`,
  mv=(0,0)/(0,0), i.e. a zero temporal candidate. `temporal_luma_motion_vector`
  was called twice (L0 and L1) in that call.

The shared root cause is the temporal merge candidate for the first PU of the
second decoded picture. The exact failing sub-step (collocated picture choice,
tab_mvf sample, long-term/POC check, or scaling) was NOT pinned: the instrumented
build needed a temporary `tracing` dependency in `oxmpeg-codec-hevc-refs` and did
not finish behind the shared build lock within budget. No patch, gates not run.
Evidence: `/tmp/ai-agent/partnext_evidence.md`, `/tmp/ai-agent/partnext_fastsig.log`.
Next: pair inputs of `make_temporal` / `derive_temporal_colocated_mvs` at that
call using source-level tracing.

## 12-bit 4:4:4 output format (commit 7fb422c, 2026-11-28)

Six vectors failed in `receive_frame` with `Not yet implemented` because
`map_pixel_format()` lacked `(12, 3) => Yuv444p12le` and `decoder.rs` returned
`PatchwelcomeNotImplemented`. FFmpeg decodes all six to `yuv444p12le` with
1/1/1/2/2/8 frames. Added the format mapping in `sps.rs`, the decoder fallback,
and explicit framecrc plane geometry. Three vectors are now byte-exact
(`12bit-444-qp74/75`, `IPCM_B_RExt_NEC`) with CRCs `0xe49d741e`, `0xd93c96fd`,
`0x1f808406`. Three more have correct frame count/format but still differ in
PRA/SAO RExt stages. Full sweep 20/227 -> 32/227 with all prior matches kept.

Also: 11 vectors with `Not yet implemented` in `decode_packet` share a
multi-layer/multi-view VPS extension parse limitation (no single simple gate);
18 `Invalid data found` vectors are a mix of WPP/RPS/PCM/422-10bit causes.

## RESOLVED: decoded-picture MV table for temporal candidates (commit ab1fa7e, 2026-11-28)

FFmpeg keeps one `tab_mvf` per frame at `min_pu` granularity and writes MVs into
it while decoding. Oxmpeg wrote MVs into `Picture::tab_mvf` but temporal merge/
AMVP candidates read a different table from the collocated DPB frame, allocated
at `min_cb` granularity and never populated, so temporal candidates were always
zero. Representative `VPSID_A_VIDYO_1.bit` first diverged at f3 Y(64,0) 143/144
with 37655 differing bytes; gdb showed FFmpeg reading collocated MV (19,2) and
scaling to (9,1) while Oxmpeg read the initial INTRA value.

Fix: use the decoded picture's MV table for temporal candidates and add the
missing `slice_temporal_mvp_enabled_flag` check for AMVP. Verified twice with a
freshly built binary: full sweep 23/227 -> **32/227** with nine new matches and
no regressions. Both ERROR entries remain vectors where neither decoder emits
frames.

## Temporal candidates aligned after commit ab1fa7e (2026-11-28, no patch)

At HEAD b632d28, paired ffmpeg_g gdb and Oxmpeg source-level traces on frame 1
(POC 1):

- MERGE_A_TI_3.bit first PU(0,0): both decoders have temp_col L0/ref0
  (-6,-1), colpoc=2, collist=L1, current RPL L0=[0,2,4]/L1=[2,4,0],
  collocated RPL L0=[0,4]/L1=[4,0], scaled BI(-3,0)/(3,0). The old
  f1 Y(0,0) 139/138 signature is gone. Current first diff is Y(204,14),
  PU(196,0), with both decoders using L0 ref1 (18,6) from collocated (36,12).
- PMERGE_A_TI_3.bit first diffs near Y(271,0): PUs (256,0), (256,4), (240,0)
  have identical temporal candidates and final MVs.
- MERGE_B_TI_3.bit and RPS_A_docomo_4.bit first-diff PUs also show no missing,
  zero or POC-scaling-divergent temporal candidates.

Conclusion: collocated picture selection, tab_mvf sampling, long-term/POC
checks and scaling are all correct after the MV-table fix. Residual pixel
differences are downstream of MV derivation (MC/deblock/SAO). No patch, gates
not run, tree clean. Evidence: /tmp/ai-agent/w10hetmp_evidence.md (ephemeral).

## L1-only prediction units fixed (commit 754f2dc, 2026-11-28)

A fresh 227-vector classification at `c56f0e0` confirmed the old repeated
signature `f1 Y(102,0) Oxmpeg 132 / FFmpeg 133` (7 vectors) is gone after the MV
table fix; the largest remaining exact signature is 5 frame-packing vectors
sharing `f1 Y(3,29) 33/34`. Representative `MERGE_A_TI_3.bit` frame 1 first
differs at Y(204,14) Oxmpeg 73 / FFmpeg 71. Paired gdb/traces showed the deblock
inputs were identical (`bs=1/1, qp=36, beta=34, tc=[4,4]`) and that the true
error was pre-deblock: PU(200,16) is L1-only with `pred=2(L1), ref1=1,
mv1=(55,17)`, but Oxmpeg left samples at (204,16..19) at the picture's initial
value 128 while FFmpeg had 69/72/74/71. `mc_block()` required an L0 reference
before doing any MC, so L1-only PUs were skipped entirely.

`mc_block()` now returns early only when L0 is actually needed, and binds `r0`
from `ref1` for L1-only PUs. Verified on main with a fresh release binary:
full sweep 32/227 -> **34/227**, with `DBLK_A_MAIN10_VIXS_2.bit` and
`DBLK_A_MAIN10_VIXS_3.bit` newly matching, no regressions and no new decoder
errors. `DSLICE_B_HHI_5.bit` timed out once in the loaded sweep but decoded
normally on both decoders when run directly (46 vs 50 CRC lines), so it is an
environmental flake.

## QP prediction latched at CU-QP-delta block boundaries (commit d2dcd9b, 2026-11-28)

The five frame-packing vectors share a current first output difference at frame
4, `Y(6,30) Oxmpeg 31 / FFmpeg 32` (plus small Cb/Cr deltas). Paired gdb and
`trace!()` found the true divergence earlier in decode order at POC7 residual
quantization: FFmpeg `qp=32, scale=1632, coeffs=[-816,-408,...]` versus Oxmpeg
`qp=33, scale=1824, coeffs=[-912,-456,...]`. The split was `qPy_pred=29,
pred=30, delta=2, qp_y=32` on FFmpeg's side versus `qp_pred=30, pred=31,
delta=2, qp_y=33` on Oxmpeg's.

Two FFmpeg behaviors were missing: `qPy_pred` is latched only when a CU ends on
a QP block boundary, and `set_qPy()` also runs for skip CUs. Oxmpeg updated
`qPy_pred` inside `set_qp()` unconditionally and returned early for skip CUs,
leaving `qp_y_tab` row 4 at 29 instead of 30 and shifting deblock QP by 1.

Verified with a fresh release binary: all five frame-packing vectors plus
`multiview.mov` are 12/12 CRC exact, and the full sweep rose 34/227 ->
**40/227** with all prior matches kept. An occasional `DSLICE_B_HHI_5.bit`
timeout under load was again confirmed environmental by a direct 120 s
single-vector run on both decoders.

## RPL-based deblock boundary strength fixed (commit 56eccce, 2026-11-29)

At 40/227 the five frame-packing signature `f4 Y(6,30) 31/32` had disappeared
after the QP fix. The largest remaining exact signature was four vectors
(`frame-packing-not-output.hevc`, `NoOutPrior_A/B_Qualcomm_1.bit`,
`OPFLAG_C_Qualcomm_1.bit`) sharing `f1 Y(606,206) 79/80`. Paired gdb/trace on
`frame-packing-not-output.hevc` showed identical MVs and reference samples;
the split was in deblock boundary strength at PU(576,192), edge (600,208):
FFmpeg `bs=0`, Oxmpeg `bs=1`. Both sides had identical tab_mvf and RPL
`L0=[0,8,0] / L1=[8,0,0]`, but Oxmpeg compared raw `ref_idx` values (0 vs 1)
while FFmpeg `boundary_strength()` compares reference POCs from the RPL,
including the swapped L0/L1 BI branch and a 4 quarter-pel MV threshold.

Threading the decoded frame's RPL into `boundary_strengths()` / `edge_bs()` /
`internal_edge_bs()` and porting FFmpeg's three POC-comparison branches raised
the full sweep from 40/227 to **54/227** with 14 new matches, no regressions
and no new decoder ERROR/timeout. Newly matching vectors include
`frame-packing-changed.hevc`, `AMVP_B_MTK_4.bit`, `INITQP_A/B_Sony_1.bit`,
`MERGE_A/B/D_TI_3.bit`, `MERGE_F_MTK_4.bit`, `SAO_E_Canon_4.bit`,
`SAO_F_Canon_3.bit`, `SLICES_A_Rovi_3.bit`, `TMVP_A_MS_2.bit` and
`TSKIP_A_MS_2/3.bit`. The 3-vector `f1 Y(382,32) 128/127` group still fails at
that point.

## BI/BI deblock strength for shared reference (commit 55a5a5a, 2026-11-29)

At 54/227 the 3-vector group `MERGE_C/E_TI_3.bit`, `PMERGE_A_TI_3.bit` shared
`f1 Y(382,32) 128/127`. Gdb/trace pushed the divergence earlier to POC4
vertical edge `x=384,y=32`: FFmpeg `filter.c:551` gave `bs=0` while Oxmpeg gave
`bs=1`. Both decoders had `pred_flag=3/3` (BI/BI), `ref_idx=(0,0)/(0,0)`,
`curr MV=(-11,4)(-6,9)`, `left MV=(-6,6)(-9,7)` and `cbf=0/0`. Direct MV
difference `dx=5` reached the threshold, but cross differences `(-2,-3)` and
`(0,3)` did not; FFmpeg requires **both** direct and cross comparisons to
exceed four quarter-pels when all four references are the same picture, while
Oxmpeg checked only the direct pair.

Changing `boundary_strength()`'s `c0==n0 && c0==c1 && n0==n1` branch to require
`direct && cross` raised the full sweep from 54/227 to **72/227** with 18 new
matches, zero lost vectors and the same three pre-existing ERROR entries. New
matches include `frame-packing-not-output.hevc`, `NoOutPrior_B_Qualcomm_1.bit`,
`MERGE_G_HHI_4.bit`, `RQT_A..G_HHI_4.bit`, `CAINIT_A/B/D_SHARP_4.bit`,
`ENTP_A_LG_2.bit` and `SAO_G_Canon_3.bit`. fmt, clippy and workspace tests
passed. Remaining large groups are zero-frame `LEN` mismatches and the
4-vector `f1 Y(173,284) 83/82` signature.

## PPS multilayer extension fixed for base-layer streams (commit d4e05cd, 2026-11-29)

At 72/227 the six-vector `f0 LEN:(0,24576)` group produced no frames because
the base-layer PPS carried `pps_multilayer_extension_flag=1` and Oxmpeg
returned `PatchwelcomeNotImplemented`. FFmpeg consumes those bits instead.
Two vectors also had `nuh_layer_id=6 && max_sub_layers_minus1=7` parameter
sets, which FFmpeg ignores as non-base-layer while Oxmpeg rejected.

Implementing `pps_multilayer_extension()` bit consumption (keeping the
unsupported `colour_mapping_table` error) and ignoring parameter sets from
non-base layers raised the full sweep from 72/227 to **78/227** with six new
matches: `frame-packing-boundary-base/enhancement/multiview/nested.hevc`,
`mv_nuh_layer_id.bit` and `MVHEVCS_B.bit`. No vectors were lost and the same
three pre-existing ERROR entries remained. fmt, clippy and workspace tests
passed. Remaining zero-frame groups (`DBLK_D/E/G_VIXS_*`, `PS_A_VIDYO_3`) have
other roots, including `decode_ctb` InvalidData and PPS range/3d/SCC
extensions.

### DBLK zero-frame root: false PCM from CABAC desync (2026-11-29, no patch)

Wave 30 traced the `DBLK_D/E/G_VIXS_*` zero-frame group to
`hls_coding_quadtree -> hls_coding_unit -> decode_pcm -> BitReader::read_bits()`
in `decode_ctb`, at `ts=408, rs=458, x=576, y=352, log2_cb_size=4,
cabac_pos=384, slice_len=660`. A 16x16 PCM block would need 576 bytes from
offset 384, past the slice end, so `InvalidData` is raised. FFmpeg has zero
`hls_pcm_sample()` hits for the same vector, so the PCM flag is a false
positive from CABAC desynchronization. Associated missing slice-state pieces:
dependent-slice `slice_addr` inheritance, CABAC context reuse across NALs,
and tile-boundary stop. A candidate implementing those three removed the
first-frame error but all six vectors still emitted no frames, and the second
frame failed again at `ts=485, rs=465, x=800, y=352` with the same false PCM.
The 227-vector sweep stayed at 78/227 with no new ERROR/timeout, so the
patch was reverted; no commit.

## I_PCM samples preserved across deblock and SAO (commit bfb0b7c, 2026-11-29)

The PCM cluster `ipcm_C_NEC_2/3.bit` shared `f0 Y(148,125) 79/81`. FFmpeg sets
`pcm_enabled=1, pcm_loop_filter_disabled=1, sao_enabled=1` and calls
`set_deblocking_bypass()` from `hls_pcm_sample()`; Oxmpeg marked PCM CUs only
for `transquant_bypass_enable_flag`, so I_PCM samples were modified by both
deblock and SAO. Differences were confined to filter footprints around PCM CU
boundaries (luma x=124..160/y=125..144, chroma x=62..79/y=62..71).

Marking PCM CUs when `pcm_loop_filter_disabled` is set, passing FFmpeg-style
`no_p/no_q` masks into luma/chroma deblock, and restoring saved PCM samples
after SAO raised the full sweep from 78/227 to **80/227** with two new matches
(`ipcm_C_NEC_2.bit`, `ipcm_C_NEC_3.bit`), no lost vectors and the same three
pre-existing ERROR entries. `ipcm_D_NEC_2/3` differences dropped from Y 160 /
Cb 63 / Cr 62 to Y 32 / Cb 20 / Cr 23 but still fail. fmt, clippy and
workspace tests passed.

## PCM deblock per CU and PPS 3D extensions (commits 9eba107, 5af2515, 2026-11-29)

Wave 36/37 added two more HEVC matches:

- `9eba107`: FFmpeg `hls_pcm_sample()` derives deblock boundary strengths for
  every PCM CU, while Oxmpeg only replayed them from the `is_pcm` map, which
  omits PCM CUs when `pcm_loop_filter_disabled` is clear and CU-level
  transquant bypass is absent. Deriving strengths at decode time for each PCM
  CU raised 80/227 -> 82/227 (`ipcm_D_NEC_2/3.bit` now exact).
- `5af2515`: consuming PPS multilayer and 3D extensions instead of returning
  `PatchwelcomeNotImplemented` fixed `PS_A_VIDYO_3.bit`, raising 82/227 ->
  83/227 with no lost vectors. The remaining `LEN:(0,149760)` vectors still
  fail (RASL skipping, extradata NAL order, RPL modification).

Both fixes were verified on main together: all gates green, 83/227 with the
same three pre-existing ERROR entries.

## CCLM gate divergence, measured on QMATRIX (2026-12-05, landed 2026-12-06)

Restored the wiped reference assets and rebuilt the reference FFmpeg from the
same commit (`05c674c913`) with the w62 flags plus HEVC support; with that
reference the tree measures **83/227** (the documented baseline). The
system n9.1 ffmpeg gives 81/227 because its RExt 12-bit 4:4:4 decoding differs
(`12bit-444-qp74/75` CRCs `0x676fd247`/`0x7305dde0` vs the w62-era
`0xe49d741e`/`0xd93c96fd`). Always pin
`REF_FFMPEG=<ffmpeg-src>/ffmpeg_g` for parity sweeps.

An initial CCLM attempt did measure no parity change, but it was measured
before the accompanying fixes landed (see the next section); the combined
change set is now committed and lifts the sweep to **87/227** (see "2026-12-06:
QP prediction latch + CCLM residual path" below). The CCLM residual handling
itself mirrors FFmpeg's `ff_hevc_hls_residual_coding`: `(res_scale *
coeffs_y[i]) >> 3` is added after the inverse transform (and in the zero-CBF
chroma path via `add_scaled_luma_residual`), `res_scale` is decoded for Cb
before the Cb loop and for Cr after it, and `luma_residual` is exported from
the luma transform to feed both.

Ground truth from temporary hit counters on
`QMATRIX_A_RExt_Sony_1.bit` explains the remaining gap (frames 6+ of that
vector still diverge; frames 0-5 are now bit-exact):

| gate counter | FFmpeg | Oxmpeg |
|---|---|---|
| `hls_transform_unit` calls | 74466 | 63454 |
| chroma TU branch | 25377 | 29241 |
| `cross_component_prediction_enabled_flag` | 25377 | 29241 |
| `cbf_luma` | 21492 | 18211 |
| `chroma_mode_c == 4` (LM) | 18122 | 9703 |
| inter PU | 4050 | 4064 |
| `cross_pf` | 16224 | 7304 |

The dominant divergence is `chroma_mode_c == 4`: FFmpeg's raw chroma mode 4
(LM_CHROMA, `ff_hevc_intra_chroma_pred_mode_decode` returning 4 when the
terminate bin is 0) is seen in ~18k TU contexts vs ~9.7k in Oxmpeg. Both CABAC
decoders implement the same bin logic (`cabac.c:739` vs
`oxmpeg-codec-hevc-cabac/src/lib.rs:711`), so the gap is upstream of the bin:
FFmpeg latches `tu.chroma_mode_c` from `pu.chroma_mode_c[blk_idx]` for 4:4:4
intra split at depth 1 and from `[0]` otherwise (hevcdec.c:1579-1588), and it
reuses that latched value across the whole transform tree; Oxmpeg's
`cross_pf` reads `self.intra.chroma_modes[sel]` where `sel = blk_idx & 3` for
every format. Measure the per-TU latched value on both sides before any fix.

Evidence: `<local-scratch>/qmatrix-ff-gates.txt`,
`<local-scratch>/qmatrix-ox-gates.txt`, `<local-scratch>/hevc-sweep-clean.log`.
Reference assets: `$FATE_SUITE/{hevc,hevc-conformance}`.

## QMATRIX transform-split divergence (2026-12-05, no patch)

Per-TU traces on `QMATRIX_A_RExt_Sony_1.bit` (4:4:4, IdrWRadl) pinned where the
CABAC states diverge, upstream of CCLM entirely:

- At `x=24 y=0 lts=3 depth=0 blk=0`, FFmpeg decodes
  `split_transform_flag=0` (8x8 TU, no split) while Oxmpeg decodes `1`
  (four 4x4 TUs at `depth=1`). Evidence:
  `<local-scratch>/qmatrix-ff-split.txt`,
  `<local-scratch>/qmatrix-ox-split.txt`.
- Both decoders report `part=Part2Nx2N` / `intra_split_flag=0` there, so the
  split flag itself is the first structural divergence.
- FFmpeg's chroma-mode latch at transform-tree entry
  (`hevcdec.c:1579-1588`) showed `latched == fresh_pu == 1` at that CU, i.e.
  no stale latch; Oxmpeg's `chroma_modes[0]` was 0 after its split. The CABAC
  state had already diverged before this CU.

This means a CCLM-only fix cannot move this vector: the transform trees differ.
Next step is a per-bin CABAC comparison at the first CU where the states split
(use `-loglevel debug`/`TU_TRACE` style instrumentation on both decoders, then
remove it). All temporary traces/counters were reverted after measurement.

## First CABAC bin divergence on QMATRIX (2026-12-05, no patch)

A bin-level trace of both CABAC engines on `QMATRIX_A_RExt_Sony_1.bit` pinned
the first entropy divergence:

- Bins 0-84 decode to the same values in both decoders.
- Bin **85** is the first value difference: FFmpeg `0`, Oxmpeg `1`.
- Immediately after, the bin *kinds* also diverge (FFmpeg regular bins 86-92,
  Oxmpeg bypass bins 86-90), i.e. full entropy desync.
- A syntax-element trace on the Oxmpeg side shows bin 39 is
  `decode_cu_qp_delta_abs` of the first CU and the next syntax element is
  `decode_part_mode` at bin 835. So bins 40-834 are the **residual coefficient
  stream** of that CU, and bin 85 lies inside it.

Evidence: `<local-scratch>/qmatrix-ff-bins.txt`,
`<local-scratch>/qmatrix-ox-bins.txt`, `<local-scratch>/qmatrix-ox-syntax.txt`.
This is upstream of both the transform-split divergence and CCLM: the two
decoders disagree inside residual coefficient decoding of the first CU. Next
step is to identify the exact coefficient-decode bin at index 85 on both sides
(e.g. trace `decode_residual_coefficients` context/value at bin 85), then fix
the smallest measured cause. All temporary instrumentation was reverted.

## 2026-12-06: QP prediction latch + CCLM residual path (87/227)

Two changes landed together against `5af2515`:

1. **`qPy_pred` is now latched in the split branch of `hls_coding_quadtree`.**
   FFmpeg latches `lc->sub.qPy_pred` at the end of both the leaf path
   (inside `hls_coding_unit`) and the split path (`hevcdec.c` split epilogue).
   Oxmpeg only latched at leaves, so the QP predictor went stale whenever a
   split node ended on a CU-QP boundary whose trailing children were clipped
   by the picture edge (e.g. the last CTB row of a 720p picture whose last
   CTB row contains only 8x8/16x16 CUs). Fix: latch in the split epilogue
   under the same `(x0 + size) & qp_block_mask == 0 && (y0 + size) & qp_block_mask == 0`
   condition. Measured on `QMATRIX_A_RExt_Sony_1.bit` (4:4:4 RExt): frame 0
   and frames 1-5 decode bit-exactly (previously only frames 1-2 did); the
   first remaining mismatch is at frame 6 (localised to CTB row 0, Y x in
   [272,1119], chroma x in [320,326], max delta 13).
2. **The CCLM residual path was wired up** (`residual.rs`, `decoder.rs`):
   `decode_residual` takes an optional `luma_out` sink (post-inverse-transform
   luma residual) and an optional `cross` pair `(res_scale, &luma)`; chroma
   TUs add `(res_scale * luma[i]) >> 3` after the inverse transform, and the
   `cbf == 0` chroma case goes through `add_scaled_luma_residual`. `res_scale`
   is decoded for Cb before the Cb loop and for Cr after it, mirroring FFmpeg.
   Also folded in: the implicit-RDPCM/sign-hiding mode now uses the per-plane
   intra mode (`intra_pred_mode_c` for chroma), transform-skip intra 4x4
   rotation (`dsp_template.c`), and the coefficient decode paths use the
   `cabac_bypass_bits` bulk helper (`decode_coeff_abs_level_remaining`,
   `decode_coeff_sign_flag`) instead of per-bin bypass reads — the bulk path
   leaves a different `low` behind and is not optional (see cabac.c).

Sweep with the pinned reference (`<ffmpeg-src>/ffmpeg_g`,
227 vectors incl. the `.mov/.mp4/.bin/.h265` container files):

- HEAD `5af2515`: **83/227** bit-exact.
- With these changes: **87/227** (+4: `PERSIST_RPARAM_A_RExt_Sony_1.bit`,
  `PERSIST_RPARAM_A_RExt_Sony_3.bit`, `SAO_A_RExt_MediaTek_1.bit`,
  `WPP_HIGH_TP_444_8BIT_RExt_Apple_2.bit`; no previously-passing vector was
  lost).
- `QMATRIX_A_RExt_Sony_1.bit` remains failing overall (frame 6 onwards
  diverges; bins inside residual coding still desync — see the 2026-12-05
  bin-level note above; the CCLM work fixed frames 0-5 of it).
- A previously tried odd-pointer CABAC init branch is **not** included: it
  made parity worse (`frame-packing-persistence.hevc`,
  `frame-packing-upsampled.hevc` regressed to decode errors). Do not reapply.
- 5 vectors still error out in the reference FFmpeg itself (`dv84.mov`,
  `hdr10plus-padded-1f.mp4`, `two_first_slice.mp4`,
  `EXT_A_ericsson_3.bit`, `TSUNEQBD_A_MAIN10_Technicolor_2.bit`); they count
  as not passing.

Harness note: the comparison harness must compare only the CRC field of each
framecrc line (like `scripts/oxmpeg_utils.py::run_framecrc`), not whole lines;
`oxmpeg-framecrc` prints raw container PTS values while FFmpeg renumbers
them, so whole-line comparison undercounts parity.

## 2026-12-07: DPB size, slice address length, RPS ref count (88/227)

Three reference-management bugs found by reading FFmpeg w61 next to Oxmpeg:

1. **DPB array size.** FFmpeg's `HEVCLayerContext.DPB` is `HEVCFrame DPB[32]`
   (hevcdec.h:470). `HEVC_MAX_DPB_SIZE` (16) bounds only the *reference*
   pictures in an RPS; output-pending pictures occupy slots on top of those.
   Oxmpeg allocated 16 slots, so a valid stream with many reordered pictures
   hit `OutOfMemory` in `set_new_ref` once all 16 were flagged. Measured on
   `RPS_B_qualcomm_5.bit`: FFmpeg and Oxmpeg had *identical* DPB contents at
   poc=19 (16 frames), but FFmpeg then allocated slot 16 of 32. Oxmpeg now
   uses `DPB_SIZE = 2 * MAX_DPB_SIZE`. `RPS_C_ericsson_4.bit` became
   bit-exact; `RPS_B_qualcomm_5` (15 -> 300 frames), `RPS_E_qualcomm_5`
   (1 -> 300), `LTRPSPS_A_Qualcomm_1` (12 -> 500), `RPLM_A/B_qualcomm_4`
   (0 -> 300) now decode their full length.
2. **Slice address length.** `slice_segment_addr` is `av_ceil_log2(ctb_width
   * ctb_height)` bits, not log2(ctb_size): 8 bits vs 6 for a 1280x720 picture
   with 20x12 CTBs. The wrong length shifted every following field of a
   non-first slice segment. `RPS_E_qualcomm_5` went from 1 frame to full
   length with this fix alone.
3. **`ff_hevc_frame_nb_refs()`.** The local copy counted active reference
   counts minus long-term entries; FFmpeg counts ST *used* entries plus LT
   *used* entries (+ inter-layer + curr-pic-ref). The old formula can hit
   zero for a valid P/B slice whose RPS is dominated by long-term refs, then
   the slice is rejected as "Zero refs".

Sweep after the three fixes: **88/227** (from 87), no regressions. Clippy
(`-D warnings`), fmt and the HEVC crate tests pass. Remaining RPS-family diffs
are pixel mismatches (e.g. `RPS_B_qualcomm_5` 193/300 frames match) and
`frame_rps` failing on a missing long-term reference at poc=250 in
`RPS_D_ericsson_5` (the error is currently swallowed; the DPB shows
UNAVAILABLE frames generated for poc210/poc245).

## WPP row continuation without entry points (2026-12-07, no patch)

Measured on `WPP_A_ericsson_MAIN10_2.bit` (416x240, 64x64 CTBs, 7 CTB wide):
frame 4 decodes bit-exactly for the whole first CTB row (y < 64) and is
garbage from the second row down (every pixel, deltas up to ~950 on 10-bit).
Row 0 is exact, so the desync is the WPP row continuation.

FFmpeg's *serial* decode path never uses the entry-point offsets: at each
CTB-row boundary `ff_hevc_cabac_init()` reads the terminate bin and calls
`substream_continue()`, i.e. `skip_bytes(cc, 0)` (rewind the bytestream by the
CABAC lookahead, re-open there) and then `load_states()` from the models
saved after the previous row's second CTB. Ground truth at the first row
boundary showed `sh.offset[]` is uninitialized garbage (32767) for these
slices, i.e. `num_entry_point_offsets == 0` - the row start is implicit in the
bytestream position.

Oxmpeg only re-initialises at row boundaries when `sub_offsets` is non-empty,
so with zero entry points row 1 runs on row 0's final CABAC state. A patch
mirroring the serial path (`get_cabac_terminate()` + `Cabac::reinit()` +
`load_states`) was tried: row 1 still desynced and by row 2 the terminate bin
decoded as 0 and the CABAC position ran past the substream end
(`pos=544 > len=543`), turning the 43-frame mismatch into a decode error.
Reverted. The remaining delta is either the init-branch parity
(`ff_init_cabac_decoder` picks the odd branch when its pointer is odd; the
RBSP offset in Oxmpeg is not the EBSP offset FFmpeg sees, so parity cannot be
derived directly) or the saved context models; do not retry without
measuring FFmpeg's `sub.cc.low`/bytestream parity at the row boundary.

## WPP row-boundary parity, measured (2026-12-07, no patch)

Follow-up to the previous WPP entry. Ground truth at row boundaries of
`WPP_A_ericsson_MAIN10_2.bit` from gdb on the reference:

- The rewound bytestream pointer parity is **1 for some pictures, 0 for
  others** (EBSP offsets 1763, 288, 897, 756, ...), and FFmpeg takes the odd
  `ff_init_cabac_decoder` branch exactly when it is odd (`pos` after init =
  rewound+3 vs +2).
- The saved context models at row starts are e.g. `[10 27 7 23 51 1 1 1]` for
  picture 0 row 1.

A patch that mapped the RBSP position to EBSP coordinates through the removed
emulation-prevention bytes (new `ebsp_to_rbsp_with_skips`,
`Cabac::new_at(data, odd)`, `reinit_skipping_at(0, odd)`) reproduced FFmpeg
exactly at every measured row boundary: picture 0 row 1 `low=30075146` and
states `[10 27 7 23 51 1 1 1]`, row 2 `low=48935424` and states
`[16 35 5 19 49 1 1 1]`, picture 1 row 1 `low=5894656` and states
`[16 124 24 5 23 1 124 21]` - all identical to the reference. The 10-bit 4:4:4
stream's row arithmetic is therefore fully understood.

It is still not shippable: the WPP family regressed to 0/12 passing (10 of 12
vectors now produce zero frames). The missing piece is slice-segment
continuation: at a dependent slice segment FFmpeg re-opens the arithmetic
decoder at the segment start but keeps the context models from the previous
segment (`cabac_init_state` only for independent segments or a tile change),
and at a row boundary it loads the persisted `common_cabac_state`. Oxmpeg
re-initialises the context models for every slice segment and does not persist
WPP states across segments, so honouring the parity alone desynchronises the
following segment. Fixing this needs persistent CABAC state across slice
segments (an architectural change), not another one-line init tweak.

## Dependent slice-segment CABAC continuation, measured (2026-12-07, no patch)

Implemented the architectural piece the previous entry asked for: persistent
`last_cabac_states` and `wpp_states` on `HevcDecoder` (FFmpeg's running
`sub.cabac_state` and `common_cabac_state`), no context re-init for dependent
segments, `load_states` at dependent row boundaries, and the parity-aware
substream init from the previous entry. Measured on the WPP family: still
**0/12** bit-exact (WPP_D 18/48 frames, WPP_E_MAIN 4/48, the rest 0). The
desync therefore is not (only) the segment-state continuation; a bin-level
comparison at the first divergent CTB is needed, as was done for QMATRIX.
Reverted; the tree stays at 90/227.

## WPP bin-level CABAC comparison (2026-12-07, no patch)

Bin-level trace of the first picture of WPP_A_ericsson_MAIN10_2.bit with the
reference's built-in `BIN_TRACE` (regular bins: `BIN n R ctx state low range
value new_low`, bypass bins: `BIN n B value low range new_low`, one shared
counter) and the same trace added temporarily to Oxmpeg's CABAC.

Result: the **regular-bin sequences are identical for all 3301 traced bins**
(context, state, low, range, value and resulting low all match). The only
difference is how many single bypass bins were traced inside the window - a
consequence of the bypass fast/slow path split, not of divergent decoding.

So for this vector the entropy decode of picture 0 is bit-exact and the
frame-4 pixel mismatch is **downstream of CABAC** (reference picture selection
/ prediction / filtering), not a residual or CABAC bug. The earlier
"row 1 onward is garbage" observation still needs a reference-picture
explanation, and the WPP family should be debugged through the DPB, not the
entropy decoder. The reference's trace cap is compiled in at 4000 bins, so
comparisons beyond the first picture need a rebuilt reference.

## WPP DPB comparison (2026-12-07, no patch)

Per-picture DPB dump at the same point in both decoders (ff_hevc_frame_rps
entry; slots printed as poc:flags) for WPP_A_ericsson_MAIN10_2.bit:
**all 48 pictures are identical** between Oxmpeg and the reference - same
frames, same POC, same OUTPUT/SHORT_REF/LONG_REF/UNAVAILABLE flags. Reference
picture management is therefore also ruled out for this vector, like CABAC.
The remaining mismatch (frames 0-3 exact, frame 4 onward wrong from CTB row 1
down, every pixel, deltas up to ~950) must come from prediction or filtering
inside the row, or from the WPP substream state at a row boundary. Next
useful measurement: per-CTB reconstruction comparison (e.g. first differing
CTB and its prediction mode), or raise the reference's compiled-in 4000-bin
trace cap by rebuilding it.

## Slice-start CABAC parity, bin-level (2026-12-07, no patch)

Per-picture bin window (reference counter reset via gdb at ff_hevc_frame_rps,
Oxmpeg's via an env-gated reset) on POC 4 of WPP_A_ericsson_MAIN10_2.bit, the
first picture whose output differs:

- With the current fixed even init branch, the FIRST regular bin already
  diverges: Oxmpeg low=60755456 vs reference low=60755118. The difference
  (338) is exactly the init-branch delta (odd branch adds
  byte2<<2 + 2 = 174 instead of 1<<9 = 512), i.e. the reference took the ODD
  branch for this slice start.
- Applying slice-start parity with EBSP-coordinate mapping (emulation-prevention
  bytes compensated) makes all 3414 traced regular bins of POC 4 identical to
  the reference - the parity model is correct for this picture.
- But the full 227-vector sweep then drops 90 -> 87 (WPP family still 0/12),
  so the patch is not shippable. Either the RBSP->EBSP mapping convention
  (p <= x vs p < x) is off for some NALs, or parity must not be applied at
  every slice start. Do not reapply globally without resolving that.

The reference's trace cap is compiled in at 4000 bins, so comparisons beyond
the first window need a rebuilt reference.

## Correction: CABAC init branch parity is decode-equivalent (2026-12-07)

A dedicated harness built from the reference's own cabac.c/cabac_functions.h
(ARCH_X86=0, same code as the reference binary) placed identical bitstream
data at even and odd addresses, forced ff_init_cabac_decoder through both
branches and decoded 1,000,000 bins from the same context state, comparing
bin values, context state and range:

    WPP_A_MAIN10 offset 200/len 4000    -> mismatches=0
    WPP_A_MAIN10 offset 50000/len 30000 -> mismatches=0
    WPP_B_MAIN10 offset 300/len 6000    -> mismatches=0
    WPP_A_MAIN   offset 1000/len 20000  -> mismatches=0

(The first harness version lacked zero padding and produced 11 false
mismatches; with AV_INPUT_BUFFER_PADDING_SIZE-style padding all runs are 0.)

So the odd/even branch is only FFmpeg's 2-byte-alignment representation: the
decoded bin sequence is identical, and the internal low/pos differ but
skip_bytes() recovers the true pointer from low. The earlier entry
"Slice-start CABAC parity, bin-level" compared full tuples including low, so
its "first divergent bin" was a low difference with identical bin values.
Conclusion: do NOT pursue EBSP-parity-aware init; the 90 -> 87 regression from
that patch must have come from the row-continuation/base_offset changes
bundled with it.

Related WPP structure measurements (gdb on the reference): WPP slices in
WPP_A are mostly single-CTB independent segments with
num_entry_point_offsets=0, and at a CTB-row boundary FFmpeg reads the
terminate bin twice (end_of_slice_segment_flag returns 0, then
end_of_subset_one_bit in ff_hevc_cabac_init). A concrete next lead:
FFmpeg's slice_substreams_init() converts entry_point_offset to RBSP
coordinates using skipped_bytes_pos, while Oxmpeg's wpp_offsets() indexes the
already de-escaped RBSP with the raw offsets - every entry point shifts by the
number of removed emulation-prevention bytes in 10-bit/4:4:4 streams.

## 2026-12-07: signed MC origins (133/227, goal reached)

`mc_block()` clamped the motion-compensation origin to zero before the
interpolation DSP. FFmpeg's `emulated_edge_mc()` instead clamps every filter
tap to the picture and keeps the block's true (possibly negative) origin.
Clamping the origin shifted the interpolation phase: on RPS_A_docomo_4 POC 40
a 12x16 PU at (144,16) with mv=(-159,-237) read reference rows 1..5 in its
last two rows instead of the replicated top row, producing 1-2 level diffs
that propagated. Committed as `2d7af9c` (cherry-picked from `agent/rps`
`f51d94e`, file modes fixed).

Measured on main with an isolated target dir (the shared target dir had stale
artifacts from other worktrees):

    133/227 bit-exact (58.6%)
    errors: 5 (all pre-existing: dv84.mov, hdr10plus-padded-1f.mp4,
             two_first_slice.mp4, EXT_A_ericsson_3.bit,
             TSUNEQBD_A_MAIN10_Technicolor_2.bit)

+43 vectors vs 90/227, zero regressions, PASS set identical to the branch
measurement. Newly exact include RPS_A/B/E/F, LTRPSPS_A, AMP_A/B/D/E/F,
MVHEVCS_A/E/F, SAO_A/C/D, PICSIZE_B/D, HRD_A_Fujitsu_2/3, RPLM_A, TMVP_A,
TSCL_A/B. `cargo fmt --check` clean; hevc-dsp and hevc tests pass.

## 2026-12-07: slice-segment CABAC continuation (152/227)

Patch d3dcad6 (from agent/wpp2 aeff5d3) makes the WPP family 12/12. Root
causes, in order of impact:

1. Dependent slice segments did not inherit the previous segment's slice
   header (FFmpeg keeps s->sh persistent; unparsed fields - SAO flag,
   slice_type, slice_qp_delta, weighted pred, ref counts, deblock, POC -
   carry over). A missing SAO flag desynchronises entropy decoding.
2. CABAC context models were re-initialised at every segment; FFmpeg only
   re-inits for independent segments (or a tile change) and otherwise keeps
   sub.cabac_state. sub_cabac/common_cabac are now persisted on the decoder.
3. WPP row boundaries now always follow the serial path: terminate bin,
   reinit at the rewound pointer, load common states - the entry-point offset
   path was removed (it was also the source of EBSP/RBSP confusion).
4. cu_qp_delta QP prediction (qp_y/qPy_pred) must persist across segments.
5. IntraState (tab_ipm) belongs to the whole picture, not one segment.

Full sweep on main with this patch: 152/227 bit-exact (67.0%), no vector of
the 90/227 baseline lost. fmt, clippy (-D warnings) and the HEVC crate tests
pass.

## 2026-12-07: weighted prediction for chroma, L1 and bi (156/227)

Patch 44c0a8a: mc_block() only weighted L0 luma. FFmpeg weights every PU of a
weighted slice: chroma uni in both lists, L1 luma, and the bi-predicted second
MC with combined offsets. The existing dsp uni_w/bi_w helpers are now wired
in using pred_weight_table entries by ref_idx.

Full sweep on main: 152/227 -> 156/227 (all four WP_* vectors exact), no
regressions. fmt and clippy (-D warnings) clean.

## 2026-12-07: tile-boundary CABAC reinit (176/227, 75% milestone)

Patch e11c6ea: within a slice, the first CTB of a new tile must re-open the
arithmetic decoder (substream_continue) and re-initialise the context models
(cabac_init_state), and hls_decode_neighbour must clear ctb_left/up flags at
tile boundaries, fix up-right/up-left by tile id and latch end_of_tiles_x to
the tile's right edge. CTB traces (rs + range) now match the reference for
all 12240 CTBs of ENTP_A_Qualcomm_1 and all 25500 of DSLICE_C_HHI_5 (which
previously errored with zero frames).

Full sweep on main: 162/227 -> 176/227 (77.5%), 14 new vectors, no regressions:
ENTP_A/B/C, DSLICE_C_HHI_5, PICSIZE_A/C, CAINIT_E/F, SAO_B_MediaTek_5,
hdr10_plus_h265_sample, pico-mv-hevc, tile_row_order_multislice,
tiles_nodeblock.

## 2026-12-07: 422/444 pixel-format mapping + BLA POC (179/227)

Patch 24d1005: map_pixel_format() lacked (10,2)/(10,3)/(12,1)/(12,2), so
yuv422p10/yuv444p10 streams were labelled yuv420p10 (pixels were right,
frame size was wrong); and compute_poc() returned 0 for BLA pictures instead
of keeping pic_order_cnt_lsb on top of a zeroed POC msb, which made the next
frame's RPS point at a POC that was never stored.

Full sweep on main: 176/227 -> 179/227 (78.9%), no vector lost.

## 2026-12-07: container/format fixes (188/227)

Patches 8180dc0 + 32d685c: RASL pictures skipped as a whole (no_rasl_output_flag
with eos=1 initial), 4:2:2 chroma QP offset flag gating (cbf_cb[1]/cbf_cr[1]),
per-plane conformance-window cropping, gray8 in the framecrc harness, output
format taken from the picture itself with a lazy fallback, and flushing
pending output before set_new_ref on IDR.

Full sweep on main: 179/227 -> 188/227 (82.8%), no vector lost.

## 2026-12-07: CU origin for 8x8 merge blocks (192/227)

Patch fda94c8: with log2_parallel_merge_level > 2 an 8x8 CU is one merge block
anchored at the CU origin with part_idx forced to 0, and neighbour
availability is computed from the overridden geometry. Oxmpeg passed the PU
origin and pre-computed na from the 4x8 PU, so the second PU of an 8x8 CU got
a wrong candidate list.

Full sweep on main: 188/227 -> 192/227 (84.6%), no vector lost.

## 2026-12-08: dv84.mov reference unlock, no decoder difference

`hevc/dv84.mov` (HEVC Main 10, 1920x1080, AAC track, Display Matrix -90) was
one of the 5 vectors that "error out in the reference FFmpeg itself". The
reference is only blocked by the invocation:

    <ffmpeg-src>/ffmpeg_g -bitexact -v error -noautorotate \
        -i fate-suite/hevc/dv84.mov -an -f framecrc -

decodes 100/100 frames (rc 0). Without `-an` the minimal reference build fails
to select a pcm_s16le encoder for the AAC track; without `-noautorotate` the
Display Matrix makes it emit 1080x1920.

Measured against a fresh build of this tree (`oxmpeg-framecrc`): all 100
framecrc Adler-32 values match the reference, and the raw yuv420p10le dumps are
byte-identical for all 100 frames
(sha256 `4a934fce63d1cfc136c4c645e0fe61f6c214602c731a3b54aa749a6ad28b171d`).
There is no plane, frame or byte-order difference.

The earlier "all 100 CRCs differ, low 16 bits match" observation was measured
against the rotated reference (1080x1920): a 90 degree rotation permutes the
same samples, so the Adler-32 sum (low 16 bits) is unchanged while the
position-weighted part differs. Measured: full CRC match 0/100, low-16 match
100/100.

Full 227-vector sweep with the shared script unchanged: 221/227, same 5
reference errors and the same `tile_row_order_damaged.hevc` failure as before,
so no regression. Adding `-noautorotate -an` for dv84.mov to the sweep
reference command makes dv84 a pass: 222/227 at the time of this run
(historical; current state is 221/227, see Overall parity above).

## 2026-12-17: inter MC and SAO CTB perf (PR #17)

Merged as `af5d78c` (commits `ca839f2`, `b2182af`). `put_luma`/`put_chroma`
hoist picture bounds out of the per-sample path and use interior fast paths
that index rows through slices, keeping the clamped slow path only for
blocks whose filter footprint crosses the picture edge. `sao_ctb` stops
materialising a full-picture filtered buffer for SAO edge CTBs (36-63 GB of
calloc traffic per 1080p sample) and copies rows through slices instead of
per-sample helpers. Measured with `perf stat` instructions, single-threaded
pinned binary, 8 inter-heavy samples (4 x265 1080p sequences + 4 FATE inter
vectors): motion compensation 389.7G -> 207.1G (-46.9%), SAO 209.71G ->
175.02G (-16.5%), combined 389.7G -> 175.02G. Framecrc stayed byte-identical
on all samples; the full HEVC sweep stayed at 222/227 with the same 5
reference-limited vectors (historical; current state is 221/227, see Overall
parity above).

## 2026-12-17: SAO-aware weighted prediction (PR #52)

Merged as `6255714` (commit `5d41e48`). Weighted candidates are compared at
the encode that would be emitted: each candidate derives its own SAO plan
from its deblocked reconstruction, and the RD trial uses post-SAO SSE plus
`lambda^2 * (slice bits + table bits)`, in the same units as the CTB
decisions. The first weighted encode re-collects weight statistics under
weighted coding decisions and the refitted table competes as a second
candidate; weighted trials also re-run quarter-pel MV refinement under the
weight table. Measured BD-rate vs `a483755` (QP 26/30/34, `bframes=2`):
fadein -9.83%, fadeout -25.40%, motion -0.98%; all streams bit-identical
under FFmpeg and `oxmpeg-framecrc`. `weighted_pred` stays opt-in (default
off).

## B-pyramid opt-in state (issue #2, open)

The B pyramid is opt-in: `bframes` (0..=2, default 0) turns on IBBP with a
pyramid, two active reference entries per list, temporal MVP and display
reordering; 0 keeps the low-delay P chain. Hierarchical B QP allocation
landed in PR #10 (`b_level_qp` default `2,4`, `anchor_qp` default -1) and is
likewise only active with B pictures. Issue #2 keeps the default off:
measured BD-rate pyramid vs flat is -3.92% (seq176), -4.49% (cut) and
+19.52% on moving96 (96-frame moving clip), and no gated decision rule is
validated yet (the MAD1 5-20 gap region is unmeasured). Commit `1e129d6`
added a BD-rate gate (B GOP at most +1% over P-only) on a moving clip in
the HEVC encoder roundtrip tests.

## 2026-12-24: residuals audit (independent verification)

Verified in a fresh worktree off origin/main `5b5d3a95` by building
`oxmpeg-framecrc` (debug) and running each vector with the commands below.
No decoder or runner code changed.

Reference binary: system `ffmpeg` (`ffmpeg version n9.1 Copyright (c) 2000-2026 the FFmpeg developers`, `ffmpeg -version | head -1`).
Reference command (per vector):
`ffmpeg -bitexact -v error -threads 1 -reinit_filter 0 -noautorotate -an -i <vector> -f framecrc -`
Oxmpeg command (HEVC): `OXMPEG_DECODER=hevc oxmpeg-framecrc <vector>`
Oxmpeg command (H.264): `oxmpeg-framecrc <vector>`

The "framecrc md5" column is `md5sum` of the full framecrc output (including header lines). Frame CRC comparisons below refer to the per-frame CRC fields.

| vector | ref exit | ref frames | ref framecrc md5 | ref stderr (first line) | ox exit | ox frames | ox framecrc md5 | ox notes | verdict |
|---|---:|---:|---|---|---:|---:|---|---|---|
| hevc/tile_row_order_damaged.hevc | 0 | 6 | a2b0f67fab8f93482f7a0c2ed3db512f | (none) | 0 | 6 | c6e072caa360d715a0bfc0776cb9af11 | per-frame CRCs identical to ref on all 6 frames (0xf335c004,0x141bd1a8,0x843cb446,0x24721509,0xa2ec2f8a,0xeae4590d); md5 differs only because framecrc header differs (lavf/tb/sar) | C: confirmed. Damaged stream; output matches deterministic threads=1 reference on every frame. |
| hevc/two_first_slice.mp4 | 0 | 34 | 0438a80c62544711e221124dfa941633 | `[hevc @ ...] The cu_qp_delta -27 is outside the valid range [-26, 25].` | 0 | 35 | 5576c7d02fabb4a13734b60004006fc0 | frames 0-29 identical to ref (last matching pos 29 CRC 0x50cbc2c3); frames 30-33 differ from ref; ox outputs 1 extra frame (35 total). Matches the documented truncated-tail pattern. | C: confirmed. Truncated/damaged tail (frames 30-33) has no deterministic oracle; frames 0-29 match threads=1 reference exactly. |
| hevc/hdr10plus-padded-1f.mp4 | 69 | 0 | ae9306b0787edadc5096fd4846386774 | `[vist#0:0/hevc @ ...] [dec:hevc @ ...] Error submitting packet to decoder: Invalid argument` | 0 | 1 | 6000c0699ba7a6cdd924bd54d9415c5d | frame 0 CRC 0x4a0bddb6, 1920x1080 | C: confirmed. Ref rejects oversized HDR10+ prefix SEI (type 39, 1024-byte padded payload). With SEI type 39 removed (`-bsf:v filter_units=remove_types=39`, remux to mp4) ref decodes 1 frame with CRC 0x4a0bddb6, identical to Oxmpeg on the original file. |
| hevc-conformance/EXT_A_ericsson_3.bit | 183 | 0 | d41d8cd98f00b204e9800998ecf8427e | `[hevc @ ...] Overread SPS by 8 bits` | 0 | 0 | 2ee76ec3bc899c6700048a7eecef5594 | dimensions 0x0, no frames | C: confirmed. Ref and Oxmpeg both reject SPS (multilayer extension overread / unsupported extension syntax). No decodable output from either. |
| hevc-conformance/TSUNEQBD_A_MAIN10_Technicolor_2.bit | 183 | 0 | d41d8cd98f00b204e9800998ecf8427e | `[hevc @ ...] Luma bit depth (10) is different from chroma bit depth (9), this is unsupported.` | 0 | 0 | 2ee76ec3bc899c6700048a7eecef5594 | dimensions 0x0, no frames | C: confirmed. Ref and Oxmpeg both reject SPS (luma/chroma bit depth mismatch). No reference output exists. |
| h264-conformance/FM2_SVA_B.264 | 69 | 0 | d41d8cd98f00b204e9800998ecf8427e | `[h264 @ ...] non-existing PPS 0 referenced` | 0 | 17 | ebe9a78cec69f18f98592fd85401360d | raw YUV MD5 bd0ed007d1cba3746073cb82974a1191 (`oxmpeg-framecrc --raw-yuv`) | C: confirmed. FFmpeg cannot decode FMO (0 frames). Oxmpeg decodes 17 frames; raw YUV MD5 matches JM 19.0 / documented golden bd0ed007d1cba3746073cb82974a1191. |
| h264-conformance/FM2_SVA_C.264 | 69 | 0 | d41d8cd98f00b204e9800998ecf8427e | `[h264 @ ...] non-existing PPS 0 referenced` | 0 | 17 | 895a8db35babf367bf6e0b46ff274b30 | raw YUV MD5 2ca2331ff02689d0cc036935a7f0d4bf (`oxmpeg-framecrc --raw-yuv`) | C: confirmed. FFmpeg cannot decode FMO (0 frames). Oxmpeg decodes 17 frames; raw YUV MD5 matches ITU golden 2ca2331ff02689d0cc036935a7f0d4bf. |

Notes:
- This audit used system ffmpeg n9.1 (the only reference available per task instructions). The earlier 2026-12-17 HEVC_GAPS measurements used FFmpeg N-129241-g05c674c913; for the two damaged HEVC streams that build produced different framecrc md5s than n9.1, but the per-frame CRC evidence here shows Oxmpeg matches n9.1 threads=1 on every deterministic frame (tile: 6/6, two_first_slice: 30/30 in the non-tail window).
- No classification change, no runner change, no decoder patch. All 7 are confirmed C (documented limitation / reference limitation).
