# VC-1 / WMV3 decoder - M0 scoping and M1 plan

Status: M2 intra slice implemented in `codecs/oxmpeg-codec-vc1`
(branch `agent/vc1-m2`, on M1 base `07630ce`).
Licence: LGPL-2.1-or-later (FFmpeg). Pure Rust.

## 1. Inventory (2026-12-14, base ebf6447)

Tree search (`rg -i 'vc-1|vc1|wmv3|wnv3'`):

- No VC-1 decoder, format, or `CodecId` existed. Only incidental hits:
  H.264 NEON asm guarded by `CONFIG_VC1DSP` (`codecs/oxmpeg-codec-h264/asm/aarch64/h264cmc_neon.S`, `build.rs` defines it 0), and fourcc tables in mp4/avi/flv/mpegts format crates.
- `./FFmpeg` in the worktree is an uninitialised submodule (empty dir).
  The C reference used here is `~/Projects/FFmpeg` (full checkout):
  `libavcodec/vc1*.c/h` (13,176 lines), `vc1dec.c`, `vc1_parser.c`,
  `libavformat/vc1dec.c` (raw `.vc1`), `libavformat/vc1test.c` (`.rcv`).
- `/var/cache/zstd5/wedeo-ref/fate-suite` contains only `h264`,
  `h264-conformance`, `hevc`, `hevc-conformance`, `opus` - no VC-1 assets.
  `jvt-vectors` is H.264 only.
- System `/usr/bin/ffmpeg` (n9.1): decoders `vc1`, `wmv3`, `vc1image`,
  `wmv3image`, `wnv1`; encoders only `wmv1`/`wmv2` (no VC-1 encoder).
  The pinned debug `ffmpeg_g` referenced in AGENTS.md
  (`/var/cache/zstd5/ffmpeg-src-w62/ffmpeg_g`) no longer exists on disk.

## 2. Sample acquisition

`scripts/fetch-fate-suite.sh` rsyncs the whole suite from
`rsync://fate-suite.ffmpeg.org/fate-suite/`. A list-only query showed
the VC-1-relevant entries are small, so only those directories were
fetched to `/var/cache/zstd5/vc1-m0/samples/` (5.6 MB total, official
FFmpeg FATE server, same mechanism as the repo script):

| Sample | Codec (ffmpeg probe) | Size/res |
|---|---|---|
| `vc1/SA00040.vc1` | vc1 Advanced L0 | 176x144 |
| `vc1/SA00050.vc1` | vc1 Advanced L0 | 320x240 |
| `vc1/SA10091.vc1` | vc1 Advanced L1 | 720x480 |
| `vc1/SA10143.vc1` | vc1 Advanced L1, interlaced | 720x480 |
| `vc1/SA20021.vc1` | vc1 Advanced L2 | 704x480 |
| `vc1/ilaced_twomv.vc1` | vc1 Advanced, interlaced fields | 1920x1080 |
| `vc1/SMM0005.rcv` | wmv3 Main (vc1test container) | 720x480 |
| `vc1/SMM0015.rcv` | wmv3 Main (vc1test container) | 720x576 |
| `wnv1/wnv1-codec.avi` | wnv1 (separate codec, see below) | 160x120 |
| `wmv8/wmv8_x8intra.wmv`, `wmv_drm.wmv` | wmv2 / wmv3-DRM (ASF) | 320x240 |

FATE names (FFmpeg `tests/fate/microsoft.mak`): `fate-vc1_sa00040`,
`fate-vc1_sa00050`, `fate-vc1_sa10091`, `fate-vc1_sa10143`,
`fate-vc1_sa20021`, `fate-vc1_ilaced_twomv`, `fate-vc1test_smm0005`,
`fate-vc1test_smm0015`, `fate-vc1-ism` (isom/vc1-wmapro.ism, not fetched),
`fate-wmv8-x8intra` (wmv2, not VC-1), `fate-wmv3-drm-dec/nodec`
(ASF+WMV3 with cryptokey; sample fetched, DRM decryption out of scope).

Notes:

- "WNV3" in the task brief is read as WMV3 (`AV_CODEC_ID_WMV3`, the
  Simple/Main/Complex-profile VC-1 bitstream carried in ASF/WVC1).
  `WNV1` (`AV_CODEC_ID_WNV1`, `libavcodec/wnv1dec.c`) is an unrelated
  still-image-ish codec; sample fetched for completeness, decoder is
  out of scope for the VC-1 milestones below.
- All samples decode headlessly with system ffmpeg (`-f framecrc`
  refs in `~/Projects/FFmpeg/tests/ref/fate/vc1_*`).

## 3. Bitstream entry points (FFmpeg C map)

Profiles (`vc1_common.h`): 0 Simple, 1 Main, 2 Complex (WMV9-specific,
"not fully supported" in FFmpeg), 3 Advanced. Only 4:2:0 chroma is
supported by FFmpeg (`chromaformat != 1` is an error in Advanced).

Container/bitstream shapes:

- Advanced (`AV_CODEC_ID_VC1`): Annex-B-like start codes
  `00 00 01 xx`: ENDOFSEQ 0x0A, SLICE 0x0B, FIELD 0x0C, FRAME 0x0D,
  ENTRYPOINT 0x0E, SEQHDR 0x0F. Payloads are emulation-prevention
  escaped (`00 00 03 xx`). Extradata (WVC1) carries SEQHDR+ENTRYPOINT;
  `.vc1` raw files repeat them per frame (two entry points precede the
  first frame in the SA samples - one is the parser probe pass).
- Simple/Main (`AV_CODEC_ID_WMV3`): no start codes. Extradata is the
  raw sequence-header bits (4 bytes in the `.rcv` vc1test container:
  Annex L header `u24 frames, 0xC5, u32le size, <extradata>, height,
  width, 0x0C, ...`; `libavformat/vc1test.c`). Frames are raw
  (`u24 size, keyflag, u32le pts` in rcv packets).

Decoder dispatch (`vc1dec.c:vc1_decode_frame`): scan markers, unescape
each segment, dispatch SEQHDR/ENTRYPOINT to header parsers, FRAME data
to `ff_vc1_parse_frame_header{,_adv}`, FIELD/slice segments to the
field/slice paths. `ff_vc1_decode_extradata` does the same scan over
extradata at init.

## 4. Skeleton modules needed (FFmpeg -> Rust)

| FFmpeg file | Lines | Rust module (M1 = done) |
|---|---|---|
| `vc1.c` seq/entry/frame headers | ~900 used | `headers.rs` (M1) |
| `vc1_common.h`, `unary.h`, `get_bits.h` | - | `startcode.rs`, `bitreader.rs` (M1) |
| `vc1data.c/h` tables | 291 | `tables.rs` (M1: pquant, bfraction, aspect, fps) |
| `vc1.c` bitplane decoding | ~150 | `bitplane.rs` (M2) |
| `vc1_block.c` MB/block VLC decode | 2979 | `mb.rs`, `block.rs` (M2/M3) |
| `vc1_vlc_data.h`, `vc1acdata.h` | ~1430 | `vlc.rs` tables (M2) |
| `h264chroma`/`intrax8` reuse in C | - | intra prediction in `pred.rs` (M2) |
| `vc1_pred.c` | 945 | `pred.rs` (M2 intra, M3 inter) |
| `vc1_mc.c` | 1230 | `mc.rs` (M3) |
| `simple_idct` + `vc1dsp.c` | 1045 | `idct.rs`, `dsp.rs` (M2) |
| `vc1_loopfilter.c` | 1242 | `loopfilter.rs` (M4) |
| `vc1dec.c` frame/field/slice orchestration | 1474 | `decoder.rs` (M1 stub, grows) |
| `vc1_parser.c` | 319 | parser for frame splitting (M2) |

`VC1Context` carried state (`vc1.h:156ff`): sequence fields, entry-point
overrides (Advanced loop_filter/fastuvmc/extended_mv/dquant/vstransform/
overlap/quantizer_mode), per-frame pq/mvrange/bfraction/bitplanes.
The existing Oxmpeg `MpegEncContext` equivalent (`oxmpeg-codec-mpegvideo`
crate) should be reused where FFmpeg shares `MpegEncContext` (MB arrays,
predictors); check overlaps before duplicating.

## 5. Milestone plan

- M0 (this doc): inventory, samples, C map. Done.
- M1 (this branch): sequence header (all profiles), entry point,
  frame-header common part (picture type, bfraction, pq/halfpq/
  pquantizer, Advanced fcm/postproc, Simple/Main mvrange/respic/x8),
  start-code split + unescape, WMV3/WVC1 extradata parsing, inventory
  registration for `vc1`/`wmv3` (`CodecId` 70/71 added to oxmpeg-core).
  `receive_frame` returns `Again` - header-only, no pixels. Verified
  against system ffmpeg debug output for all 8 VC-1 samples.
- M2: bitplane decoding (`vc1.c:bitplane_decoding`), VLC tables
  (`vc1_vlc_data.h`), I-frame MB layer (`vc1_block.c` intra paths),
  intra prediction (`vc1_pred.c` intra), IDCT/dequant, overlap
  smoothing. Done: progressive I/BI only (Advanced progressive;
  Simple/Main with RES_FASTTX), queued frames via `receive_frame`.
  Measured first-frame framecrc (env-gated harness
  `tests/m2_validate.rs`, `VC1_SAMPLES_DIR`): SMM0005 Main 720x480
  `0xfc2e6c0f` exact, SMM0015 Main 720x576 `0x68c84e70` exact,
  SA00050 Advanced 320x240 (loop_filter=0, CONDOVER_SELECT)
  `0xb8830eef` exact. SA00040/SA10091/SA20021 have entry
  loop_filter=1 and are clean-unsupported (blocked on the M4 loop
  filter); SA10143 (IlaceField) and ilaced_twomv (IlaceFrame) are
  gated likewise. Truncated/mutated first frames error cleanly,
  never panic (unit test).
- Loop filter (on `agent/vc1-loop`, stacked on M2 `9bb741c`):
  progressive in-loop deblocking ported from
  `ff_vc1_i_loop_filter` + `vc1_filter_line` (`vc1_loopfilter.c` /
  `vc1dsp.c`) into `dsp.rs`, applied to MB-padded put planes in
  `intra.rs` (all V edges before all H edges, frame `pq` strength,
  picture top/left edges skipped, chroma top/left edges at 8px).
  The `loop_filter` gate is lifted for progressive pictures
  (interlaced/field stays gated). Measured first frames
  (`tests/m2_validate.rs` hard gates): SA00040 Advanced 176x144
  `0xa6f15db5` exact; regressions SMM0005 `0xfc2e6c0f`, SMM0015
  `0x68c84e70`, SA00050 `0xb8830eef` stay exact. SA10091/SA20021
  (`0xae20b4fa`/`0x884bc093` in FFmpeg) remain undecoded: they are
  sliced pictures (FRAME + SLICE segments, first slice
  `mby_start=8` with `pic_header_flag=1`, so FFmpeg re-parses the
  picture header mid-frame, `vc1dec.c` slice scan) - sliced-picture
  decoding is the remaining blocker, not the loop filter. Sliced
  AUs are clean-unsupported (no partial frame).
- M3 remainder: B-frames (bfraction scaling, direct mode), field
  pictures (`ilaced_twomv`). Gate: SA/SMM framecrc suites.
- M3 (this branch): P-frames for progressive pictures - P frame-header
  syntax (MV mode tables, MIXED_MV/SKIP bitplanes, `mv_table_index`,
  `cbptab`, VOP DQuant, transform-type flags, AC/DC syntax), the
  1MV/4MV MB layer (`vc1_decode_p_mb`, `vc1_decode_p_block`,
  `vc1_decode_intra_block`, `ff_vc1_pred_mv`), motion compensation
  (`ff_vc1_mc_1mv`, `ff_vc1_mc_4mv_luma`, `ff_vc1_mc_4mv_chroma`,
  edge emulation, half-pel + VC-1 bicubic quarter-pel, bilinear chroma),
  intensity-compensation LUT chain, range reduction, P overlap filtering
  and 8x8/8x4/4x8/4x4 residual transforms. Measured
  (`tests/p_validate.rs`, `VC1_SAMPLES_DIR`):
  SA00050 Advanced 320x240 all 30 frames (I + 29 P) framecrc-exact
  (Adler-32 match per frame); SMM0005 Main 720x480 I + 12 P
  framecrc-exact (B pictures still skipped). B pictures, field/interlaced
  P and slices remain for a later milestone.
- M4: interlaced frame/field modes (`ILACE_FRAME`), transform-type
  selection (TT_8x8/8x4/4x8/4x4, `tt_index`). (Progressive loop
  filter landed on `agent/vc1-loop`; interlaced loop-filter variants
  remain.) Gate: SA10143 + ilaced_twomv.
- M5: containers/parsing polish - ASF WMV3 (incl. DRM sample without
  cryptokey handling), ISOM `vc1-wmapro.ism` (`fate-vc1-ism`), vc1test
  demuxer in format layer, sprite/image codecs (`vc1image`/`wmv3image`)
  only if demanded. Complex profile remains best-effort like FFmpeg.

Verification per milestone: `ffmpeg -bitexact -i <sample> -f framecrc -`
vs Oxmpeg framecrc (repo `scripts/framecrc_compare.py`), plus
`cargo fmt --check` and `cargo clippy -D warnings` scoped gates.

## 6. M1 divergences from FFmpeg (intentional, documented)

- Advanced DISPLAY_INFO with aspect index 0: FFmpeg derives SAR from
  display vs demuxer coded size (`av_reduce`); M1 exposes display dims
  and leaves `sample_aspect_ratio = None` until coded size is known.
  Table/custom-index aspects are stored.
- Pan-scan windows in entry point: FFmpeg only stores the flag here
  (windows handled elsewhere/reports missing feature); M1 mirrors that.
- Over-reads return `Error::InvalidData` instead of FFmpeg's padded
  zero bits past buffer end.

## 7. Scope limits (clean-unsupported, no frame produced)

- B pictures, interlaced frame/field modes, intrax8 (`x8_type`),
  Simple/Main without RES_FASTTX (simple-IDCT path), range mapping
  and sliced Advanced pictures (FRAME followed by SLICE segments):
  `receive_frame()` returns `Error::Again` and
  `unsupported_pictures()` counts them. No pixels are fabricated.
  Progressive loop-filtered pictures ARE decoded (see above).
  (FFmpeg's entry-point debug line mislabels the loop_filter value
  as "Postproc"; the sequence-header line prints the pre-entry
  default 0 for Advanced - the entry-point value is authoritative.)
- M3 remainder: B pictures (bfraction scaling, direct mode), field
  pictures (`ilaced_twomv`) and sliced Advanced pictures (per-slice
  MB-row ranges, slice `pic_header_flag` re-parse, per-slice
  first-row/avail/overlap and loop-filter flush semantics).
  M4 remainder: interlaced/field paths, transform-type
  selection (TT_8x8/8x4/4x8/4x4).

## 8. P-picture implementation notes (M3)

- New modules: `inter.rs` (P MB layer, intra blocks in P, P overlap,
  frame assembly, reference management), `mc.rs` (edge emulation +
  1MV/4MV luma/chroma motion compensation), `intertables.rs`
  (generated VLC/scan tables: MVDATA, CBPCY, TTMB, TTBLK, SUBBLKPAT,
  MV-mode tables, 4x4/8x4/4x8 scans).
- Reference pictures are kept padded to MB size; the output frame stays
  tight. For I references the padding is edge-replicated from the tight
  output (exact for the MB-aligned FATE samples).
- Validation harnesses: `tests/m2_validate.rs` (I first frames),
  `tests/p_validate.rs` (SA00050 all frames, SMM0005 P frames),
  `tests/dsp_vectors.rs` (216 DSP vectors cross-checked against
  FFmpeg's C VC1DSP/HpelDSP/H264Chroma/IDCT output).
