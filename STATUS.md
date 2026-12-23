# Oxmpeg measured status

Verified 2026-12-23 with FFmpeg n9.1 (`ffmpeg-src-latest/ffmpeg_g`) as the
reference. Counts are bit-exact framecrc matches against FFmpeg,
except the JVT rows, which are MD5 matches against the ITU reference YUV, and
rows stating an SNR. The HEVC sweep uses the reference flags
`-reinit_filter 0 -noautorotate -an`. VP9 was not re-run (the
`vp9-test-vectors` corpus is not on this machine), so its row is the previous
measurement. Research appendices keep their original dates and commits; the
numbers below are the current ones.

Release: **v0.3.0** (tag `v0.3.0` -> `099b389` peeled); workspace version
0.3.0. Docs audit 2026-12-15 at `23af9fb` cross-checked release ancestry,
crate inventory, branch ancestry (`git merge-base --is-ancestor` /
`git cherry`) and `wc -l` counts; the suite counts below are the
2026-12-12 measurements and were not re-run for this audit. Rechecked
2026-12-17 at `5965e755` (PR #75): the suite counts are still the
2026-12-12 measurements, while the landed/branch-only split and the
capability rows were updated for PRs merged since the previous refresh.
Only measurements quoted in a PR body were copied in; landings without one
are marked "re-measure pending".

| Area | Measured result | Details / gaps |
|---|---|---|
| H.264, four suites combined | **281/283** | [H264.md](H264.md) |
| FATE CAVLC | 50/52 | FM2_SVA_B/C are FMO; FFmpeg cannot decode them (0 frames) while Oxmpeg matches the JM 19.0/ITU golden MD5s - a reference limitation; [H264_FMO_NOTES.md](H264_FMO_NOTES.md) |
| FATE CABAC | 27/27 | [H264.md](H264.md) |
| JVT-AVC_V1 | 135/135 | [H264.md](H264.md) |
| JVT-FR-EXT (FRext) | 69/69 | [H264_HIGHDEPTH_GAPS.md](H264_HIGHDEPTH_GAPS.md), [PAFF_RESEARCH.md](PAFF_RESEARCH.md) |
| H.264 encoder (native) | I/P/B, sub-partitions, CAVLC+CABAC, in-loop deblock, rate control incl. two-pass, SATD ME, RD, PAFF I field pairs and P field references (`15b92b9`, `88c732c`), CRF/VBV rate control (`6d22ba9`, PR #26), Main-profile and field-aware VUI signalling for PAFF (`84f277a`, PR #71) | `codecs/oxmpeg-encoder-h264` |
| HEVC, native port | **221/227** (97.4%) | Sweep 2026-12-23 against FFmpeg n9.1 with reference flags `-reinit_filter 0 -noautorotate -an`; the 6 remaining are 3 vectors the reference itself cannot decode, 1 truncated damaged stream with thread-dependent reference output, and 2 12-bit 4:4:4 vectors where FFmpeg's output changed after the pinned 8.0.git reference (Oxmpeg still matches the pinned values - see [HEVC_GAPS.md](HEVC_GAPS.md)). Inter MC and SAO CTB filtering perf landed (PR #17): -46.9% MC and -16.5% SAO instructions on 8 samples, 389.7G -> 175.02G cumulative (~-55%); [HEVC_GAPS.md](HEVC_GAPS.md), [HEVC_MERGE_TRIAGE.md](HEVC_MERGE_TRIAGE.md) |
| HEVC encoder (native) | Intra/P/B, deblock, SAO, rate control, weighted prediction, non-CTB sizes via conf_win cropping, hierarchical B QP allocation and anchor prioritisation (`1cd3812`; landed after the 2026-12-15 audit base) | `codecs/oxmpeg-encoder-hevc` |
| VP9 encoder (native) | Through M6 probability adaptation and golden reference (PR #55); measured BD-rate -4.80% (adaptation) and -1.17% (GOLDEN g4) on ba1_176 | `codecs/oxmpeg-encoder-vp9` |
| AAC encoder (native) | AAC-LC encoder; stereo PNS gated on inter-channel coherence (PR #14, audiogen CMP stddev 3507.24 ungated -> 2986.81 gated, 2993.46 PNS off) | `codecs/oxmpeg-encoder-aac` |
| Opus encoder (adapter) | Pure-Rust rusty-opus encoder; mapping-family-1 multistream (3-8 ch) and CBR/VBR/CVBR, FEC, DTX options (PR #54) | `adapters/oxmpeg-opus-enc` |
| AV1 encoder (adapter) | rav1e | `adapters/oxmpeg-rav1e` |
| VP9 | **226/226** | All vectors bit-exact; 0 FAIL, 0 zero-frame, 0 error; [VP9_GAPS.md](VP9_GAPS.md), [VP9_NNZ_GAPS.md](VP9_NNZ_GAPS.md) |
| MJPEG codec (native) | Baseline and progressive (SOF2) MJPEG/JPEG decoder, raw demuxer, and MJPEG encoder with optimal Huffman tables | `d09a6cc`, `d7221ca`, `82284ce` in main; `codecs/oxmpeg-codec-mjpeg`, `codecs/oxmpeg-encoder-mjpeg` |
| WebP decoder (native) | Still-image and animated WebP decoder (VP8 + VP8L) | `bd7a96f`, `9bb4ec8` in main (animated WebP in PR #50); `codecs/oxmpeg-codec-webp` |
| WebP encoder (native) | Lossless still-image encoder with VP8L transforms and colour cache, plus WebP muxer | `bfb84bd`, `59c5a13`, `60f6dc0` in main (PR #16, `dde4aba`); `codecs/oxmpeg-codec-webp`, `formats/oxmpeg-format-webp` |
| Raw video format (native) | Registered `rawvideo` demuxer and muxer | `a0bed26` in main (PR #18); `formats/oxmpeg-format-rawvideo` |
| PNG codec/format (native) | Decoder for every colour type, spec bit depth and Adam7; encoder with per-row filter heuristic | 17/17 decode and 17/17 CLI roundtrip bit-exact vs ffmpeg framemd5 (PR #27, `eadcaa3`); `codecs/oxmpeg-codec-png`, `formats/oxmpeg-format-png` |
| TIFF codec/format (native) | Baseline TIFF decoder (both byte orders, strip images, none/LZW/Deflate/PackBits, white-is-zero / black-is-zero / RGB / palette photometrics, 8/16-bit samples, sub-byte palette depths, Predictor 2, both fill orders) and TIFF demuxer | 40/40 ffmpeg-encoded combinations (10 pixel layouts x 4 compressions) bit-exact vs ffmpeg rawvideo, palette plane included; CLI TIFF -> PNG roundtrip md5-identical to ffmpeg; `codecs/oxmpeg-codec-tiff`, `formats/oxmpeg-format-tiff` |
| MP4 mov_text subtitles | `mov_text`/`tx3g` subtitle mux and demux | Library-level (PR #11, `e3cf461`): SRT roundtrip byte-identical, FFmpeg mov_text demux exact text/timestamps; ASS positioning and karaoke styling are not represented |
| AV1 FATE | **4/4** | `tests/fate/tests/fate_av1.rs` (main/v0.3.0); the 30-clip decode corpus pass is branch-only, see below |
| Opus | SILK RFC vectors bit-exact with libopus; CELT/hybrid f32 136-161 dB SNR (the documented i16 figures, e.g. Bad Apple 105.8 dB, are the WAV quantization floor) | Resampler notes in [DIVERGENCES.md](DIVERGENCES.md) |
| Symphonia audio adapter | 28 decoders, 10 demuxers (counts predate the 0.6 port; re-measure pending) | Ported to the symphonia 0.6 crate split (PR #69, `6dc8767`); `adapters/oxmpeg-symphonia` |

## Landed in main since `ebf6447` (not in v0.3.0)

Verified at `23af9fb` by crate inventory and main-history subjects; the
original branch tips below are not ancestors of main (rebased equivalents
landed under the main SHAs).

- MJPEG baseline decoder and raw demuxer (`d09a6cc`), WebP still-image
  decoder (`bd7a96f`) and MXF demuxer for OP1a/OP-Atom (`aaa1a76`).
- Matroska H.264/HEVC track demux mapping (`0b12bd5`; patch-equivalent to
  `agent/mkv-h264-fix` `3e9d321` per `git cherry`).
- HEVC intra prediction perf (`8d8e610`; patch-equivalent to
  `agent/hevc-intra-perf` `d6ffec5` per `git cherry`). The -17.4%
  instruction figure was measured on that branch and is not re-measured
  here. HEVC non-CTB picture sizes via conf_win cropping (`3d5e4fb`).
- Raw SRT/WebVTT/ASS subtitle muxer library (`f62b9c6`) and the subtitle
  Matroska roundtrip gate (`ca8221c`); see the caveat below on CLI linking.
- FLAC demuxer/muxer (`8497e3c`, encoder excluded), MP3 demuxer
  (`2229d97`), AC3 raw demuxer/muxer (`1f4e659`) and AIFF/AIFF-C
  demuxer/muxer (`431d803`).
- HTTP (`44e5d26`), TCP (`707744d`) and pipe/stdin/stdout (`d27241c`)
  input protocols, and the feature-gated NVDEC probe/decoder adapter
  (`c9fa293`, explicit-only).

## Landed in main since `23af9fb` (rechecked 2026-12-17 at `5965e755`)

Verified at `5965e755` by `git merge-base --is-ancestor` against main and by
crate inventory; none of this is in v0.3.0. Rows marked "re-measure
pending" have no measured number quoted in their PR body.

- H.264 encoder PAFF field-picture encoding: I field pairs (`15b92b9`) and
  P field references (`88c732c`), merged in PR #12 (`f5ae5dc`).
- HEVC encoder hierarchical B QP allocation and anchor prioritisation
  (`1cd3812`), merged in PR #10 (`f224810`).
- MP3 mux test reading non-seekable mux output without seeking
  (`106df81`, test-code only), merged in PR #15 (`6c49772`).
- WebP lossless still-image encoder (`bfb84bd`) with VP8L transforms and
  colour cache (`59c5a13`) and the WebP muxer subtitle-codec descriptor
  fix (`60f6dc0`), merged in PR #16 (`dde4aba`). The WebP encoder is
  therefore no longer branch-only.
- Registered rawvideo demuxer and muxer (`a0bed26`), merged in PR #18
  (`48d193e`).
- PNG decoder/encoder and format (`eadcaa3`), merged in PR #27; measured
  17/17 decode and 17/17 CLI roundtrip bit-exact vs ffmpeg framemd5.
- MP4 `mov_text`/`tx3g` subtitle mux and demux (`e3cf461`), merged in PR #11;
  SRT roundtrip byte-identical and FFmpeg mov_text demux exact in text and
  timestamps.
- Opus encoder multistream (mapping family 1, 3-8 ch) and CBR/VBR/CVBR/FEC/DTX
  options (`81d9ccd`), merged in PR #54; capability work, no QP/bitrate parity
  claimed (re-measure pending).
- VP9 encoder M6 probability adaptation and GOLDEN reference (`04e2272`),
  merged in PR #55; measured BD-rate -4.80% (adaptation) and -1.17%
  (GOLDEN g4) on ba1_176, decoder identity across Oxmpeg/FFmpeg n9.1/vpxdec.
- Subtitle CLI stream mapping and transcoding (`d3071f6`), merged in PR #57:
  `-map 0:s[:N]`, SRT/WebVTT/ASS decode and re-encode or `-c:s copy`, muxed
  into Matroska/WebM.
- E-AC-3 dependent-substream merge in the AC-3 parser (`a095734`), merged in
  PR #58; the AC-3 muxer side (`82a8023`) was already in main.
- HEVC inter motion-compensation and SAO CTB filtering perf (`ca839f2`,
  `b2182af`), merged in PR #17; instructions on 8 samples: MC -46.9%, SAO
  -16.5%, cumulative 389.7G -> 175.02G (~-55%), HEVC sweep unchanged at 222/227.
- AAC stereo PNS coherence gate (`b89de50`), merged in PR #14; audiogen
  CMP stddev 3507.24 ungated -> 2986.81 gated (2993.46 with PNS off).
- Symphonia 0.6 crate-split port (`6dc8767`), merged in PR #69; landed,
  re-measure pending for the adapter decoder/demuxer counts.
- Animated WebP decoder and demuxer (`9bb4ec8`, PR #50; re-measure pending).
- H.264 encoder CRF/VBV rate control (`6d22ba9`, PR #26) and PAFF
  profile/field-aware VUI signalling (`84f277a`, PR #71); re-measure pending.

## Branch-only work (not in main; cited tips rechecked 2026-12-17 at `5965e755`)

Verified by `git merge-base --is-ancestor <tip> main` (all cited tips below
still fail at the 2026-12-17 recheck) and, where
noted, `git cherry main <branch>` (`+` = no patch-equivalent in main).

- AV1 decode 30-clip corpus pass: `agent/av1-dec-corpus` (tip `d63e9bd`,
  commits `d24b95f` + `d63e9bd`) - unmerged; the main/v0.3.0 claim is the
  4/4 FATE row above.
- GIF (`agent/gif-m1` `3c461c3`), PNM/BMP (`agent/pnm-bmp` `c2e48d4`) and
  TGA/PCX (`agent/tga-pcx` `09b0433`): committed on those branches only.
- VP8 encoder M1, keyframe-only (`agent/issue37-vp8enc` `9010c40`).
- FLAC encoder M1 (`agent/flac-enc` `d2c5014`); FLAC demux/mux is in main
  (above), encoding is not.
- Fragmented MP4 output (`agent/mp4frag-rebase` `40ee3ac`) and the SVT-AV1
  encoder adapter (`agent/svt-m1` `d5ff229`, behind an `svtav1` feature).
- Dedicated PGS bitmap-subtitle work (`agent/issue34-pgs` `510a03d`); PGS
  decode through the oxideav sub-image adapter is in main/v0.3.0, and the
  Matroska PGS mapping is `3f1a1c1`.
- Text subtitle demuxers/source pipeline (`agent/sub-demux` `ec472d9`); the
  CLI mapping/transcoding half landed in PR #57 (above).

## Current caveats

- Subtitle muxing/mapping in Matroska/WebM and player seeking are implemented
  in main/v0.3.0 (mux `cf76afb`, PGS map `3f1a1c1`, CLI classify `7dbc675`,
  player seek `bd39f62`/`4aabdf5`, all ancestors of `099b389`/`ebf6447`).
  Older docs saying subtitles or seeking are not implemented are stale.
  The raw SRT/WebVTT/ASS muxers landed in main after v0.3.0 as a library
  (`f62b9c6`), and the CLI now maps and transcodes subtitle streams
  (`-map 0:s`, SRT/WebVTT/ASS, Matroska/WebM; `d3071f6`, PR #57). Text
  subtitle demuxing from the source pipeline is still branch-only (above).
- JVT MD5 harness audited at `f5e17a2`: ITU golden YUV is byte-identical to
  FFmpeg `rawvideo` output for the sampled vectors, and Wedeo's `--raw-yuv`
  packing matches frame count, geometry, plane order and framecrc CRCs. The
  failures were genuine decoded-pixel differences (e.g. CAMA1_TOSHIBA_B 91.26%
  of bytes differ, CAMACI3_Sony_C 70.43%, HCAFF1_HHI_B 96.03%). Do not change
  `suite_runner.py`, `framecrc.rs` packing or the JSON `result` hashes.
  All JVT vectors now pass (135/135 JVT-AVC_V1, 69/69 JVT-FR-EXT).
  Evidence: `<local-scratch>/jvt-yuv-audit/`.
- H.264 output-geometry audit at `01d6e14`: across all 283 vectors, width,
  height, frame size and pixel format always match; pts/timebase differences
  do not affect the suite's CRC/YUV-MD5 comparison. `cama1_vtc_c` is the only
  real frame-count bug (bottom-first PAFF split into two frames), but even a
  perfect simulated pairing cannot reproduce the ITU MD5, so a patch cannot
  flip it. `FM1_FT_E` and the SP1/sp2 vectors are ITU-reference divergences,
  not Wedeo output bugs. Evidence: `<local-scratch>/w37_*`.
- PAFF top/bottom field pairing and field-view motion compensation are
  implemented as a bounded step (commit `e61b4af`), with documented trade-offs:
  the top-field first row was double-deblocked (fixed at 056ffec),
  high-depth bottom fields now run `post_decode_mb_hires` with field semantics
  (9636f08), and `mark_complete()` is a temporary guard for self-reference
  waits. The JVT interlaced suites now fully pass (main `794441b`). See
  `PAFF_RESEARCH.md` Appendices Q and S.
- FMO is decoded for progressive CAVLC pictures (`H264_FMO_NOTES.md`).
  FFmpeg w62 rejects it and emits zero frames, so FM2_SVA_B/C are a reference
  limitation (Oxmpeg's MD5s match JM 19.0/ITU golden). The FM1_BT_B
  rejection-path hang was fixed at `d86b9d2`.
- Two measured H.264 neighbor fixes are now integrated: the MBAFF 4:2:0
  chroma AC NNZ bottom-left fix (`03bb296`) made `CAMACI3_Sony_C` frame 0
  byte-exact and lifted 199/283 -> 200/283; the MBAFF CAVLC field-neighbor
  fix (`63c7725`) removed all 100864 zero luma samples in `FREXT02_JVC_C`
  frame 0 and lifted 200/283 -> 201/283, JVT-AVC_V1 79/135 -> 80/135. Both
  were re-verified on main with fresh release binaries, fmt, clippy and
  workspace tests; the four known ERROR vectors are unchanged.
- The VP9 4:2:2 sub-8x8 chroma MV averaging fix (`ee860ab`) reproduces two
  libvpx bottom-block MV index quirks and corrects the compound temp buffer
  height for 4:2:2, lifting 222/226 -> 225/226. All three 4:2:2 vectors are
  now byte-exact. The resize fix (`73059c2`) adds VP9 scaled MC and an
  FFmpeg-compatible `SWS_BICUBIC` output scaler in framecrc and the CLI,
  lifting 225/226 -> **226/226** with 0 FAIL, 0 ZERO-FRAME and 0 ERROR.
- The HEVC L1-only MC fix (`754f2dc`) stops `mc_block()` from skipping PUs that
  have no L0 reference, lifting 32/227 -> 34/227. The QP-prediction latch fix
  (`d2dcd9b`) then lifted 34/227 -> 40/227: FFmpeg updates `qPy_pred` only when
  a CU ends on a QP block boundary and also calls `set_qPy()` for skip CUs.
  The RPL-based deblock boundary-strength fix (`56eccce`) then lifted
  40/227 -> 54/227 with 14 new matches and no new decoder errors. The BI/BI
  deblock strength fix (`55a5a5a`) then lifted 54/227 -> 72/227 with 18 more
  matches. PPS multilayer-extension parsing and base-layer parameter-set
  filtering (`d4e05cd`) lifted 72/227 -> 78/227. I_PCM deblock/SAO preservation (`bfb0b7c`) lifted 78/227 -> 80/227, per-CU PCM deblock (`9eba107`) to 82/227, and PPS 3D extension parsing (`5af2515`) to 83/227.
  The 2026-12-06 change (split-node `qPy_pred` latch, CCLM residual path,
  coefficient bypass-bits parity) lifted it to 87/227 (`PERSIST_RPARAM_A_RExt_Sony_1/3.bit`,
  `SAO_A_RExt_MediaTek_1.bit`, `WPP_HIGH_TP_444_8BIT_RExt_Apple_2.bit`),
  no regressions. Later fixes recorded in HEVC_GAPS.md (DPB size, signed MC
  origins, slice-segment CABAC continuation, weighted chroma/L1/bi prediction,
  tile-boundary CABAC reinit, pixel-format mapping, container fixes and 8x8
  merge-block CU origin) took it through 192/227 to the 2026-12-08 sweep:
  **222/227 (97.8%)** with the reference flags
  `-reinit_filter 0 -noautorotate -an` (221/227 with the shared script
  unchanged, plus `dv84.mov`, whose reference command needs both flags).
  The 5 remaining are `tile_row_order_damaged.hevc` (no deterministic
  reference oracle), `two_first_slice.mp4` (truncated; Oxmpeg 34 frames vs
  reference 34 frames, with 4 frames differing because the reference output is
  thread-dependent on the damaged stream) and three vectors the reference
  itself cannot decode (`hdr10plus-padded-1f.mp4`, `EXT_A_ericsson_3.bit`,
  `TSUNEQBD_A_MAIN10_Technicolor_2.bit`).
  `DSLICE_B_HHI_5.bit` has timed out occasionally under load but decodes
  normally when run directly on both decoders, so it is an environmental flake.
  Re-run 2026-12-23 against FFmpeg n9.1: **221/227**. `tile_row_order_damaged.hevc`
  now matches; the difference from 222/227 is `12bit-444-qp74/75`, where Oxmpeg
  still emits the pinned-reference CRCs (`0xe49d741e`/`0xd93c96fd`) while n9.1
  emits `0x676fd247`/`0x7305dde0` (HEVC_GAPS.md records the same version drift).
- Older docs recording 3/227, 8/227, 211/226, 220/226, 222/226, 42/69, 44/69,
  87/135, 197/283, 199/283, 200/283, 208/283 or "PAFF not implemented" describe
  earlier measurements or states; use the linked gap docs for the measured
  progression.

## JVT-AVC_V1 failure classification (2026-11-27)

Of the 53 JVT-AVC_V1 FAIL entries, only `FM1_BT_B`, `FM1_FT_E` (FMO, which
FFmpeg w62 also rejects) and `SP1_BT_A` are nominally progressive. `SP1_BT_A`
was measured: Oxmpeg and the debug FFmpeg produce byte-identical raw YUV for all
400 frames (MD5 `8f1fe866b567fe41a8327c68805c1352` on both). The suite's
expected hash `ca0b3580f448cc1e07f81a4756273b59` is not stale: it is exactly
the MD5 of `sp1_bt_a.yuv` in the official ITU archive
`SP1_BT_A.zip` (archive MD5 `23c47c4535e838cb2ac4e98eb05c9238`, matching
`source_checksum`; extracted `sp1_bt_a.h264` MD5 `5d48ba43dc52819ab3ebfd3df6e07e36`
matches the local vector). The ITU reference YUV is byte-identical to FFmpeg's
output for frames 0-9, then diverges from frame 10 (first difference at frame
10, Y(0,0): ITU 27 vs FFmpeg 33; 390/400 frames differ, no frame shift).
Therefore this FAIL is a real divergence from the ITU reference output, not a
reference-hash error; the manifest hash must not be rewritten to FFmpeg's MD5.
FFmpeg w61, w62 and system n9.1 all produce `8f1fe866...`, so no pinned-version
difference explains the mismatch. `sp2_bt_b` has no vector file in the reference
directory.

`CABREF3_Sand_D` was inspected and is PAFF (`frame_mbs_only_flag=0,
mb_adaptive_frame_field_flag=0`), so it belongs to the interlaced workstream.

Evidence: `/tmp/ai-agent/H264_JVT_TRIAGE_GT.md` (ephemeral).

## FRext remaining 25 failures (2026-11-27)

All 25 failing JVT-FR-EXT vectors report `field_order=tt` under ffprobe, which
means `frame_mbs_only_flag=0` (PAFF/MBAFF interlaced). Pixel comparison shows
they diverge from frame 0 near the top-left Y plane with roughly 150k to 600k
differing bytes in a single frame, i.e. a global field reconstruction/deblock
effect rather than a localized single-cause bug. They belong to the interlaced
workstream, not a progressive fixable target. Previously timing-out FREH10-1/2
now pass.

Evidence: `/tmp/ai-agent/frext_no_fix_evidence.md` (ephemeral).

## FRext interlaced failure clusters (2026-11-27, all 25 measured)

Every remaining FRext failure diverges on frame 0 in the Y plane. Deblocking is
not the root cause for 23/25 (disabling it changes frame-0 differences by under
1.3%). Entropy is mixed: 17 CABAC and 8 CAVLC vectors, so a CABAC-only fix
cannot solve the group. A key observation: Oxmpeg's frame 0 has huge zero-filled
areas, e.g. `FREXT02_JVC_C` has 100864/101376 zero luma samples (only the first
MB column was written), suggesting missing macroblock coverage rather than
arithmetic error.

Three clusters:
1. Even-row / frame-mode intra reconstruction (13 vectors). Representative
   `FREXT02_JVC_C`. First step: trace why only the first MB column is written.
2. Odd-row / bottom-field inter reconstruction (8 vectors). Representative
   `HCAFF1_HHI_B`, with a measured bottom MB(1,1) mvd divergence [1,0] vs
   [1,-2] (PAFF_RESEARCH.md Appendix U).
3. High-depth 4:2:2 residual (4 vectors, yuv422p10le), representative
   `Hi422FREXT16_SONY_A`, deltas -1023 to +622.

Report: `/tmp/ai-agent/H264_FREXT_CLASSIFICATION.md` (ephemeral; 25/25 vectors
measured, caveat: used a prebuilt binary containing all current H.264 fixes).

## HEVC failure map at 32/227 (classified 2026-11-27, rechecked 2026-11-28)

At 18/227 this covered 209 failing vectors; at 32/227, 195 remained; at
83/227, 144 remained (193 CRC diffs + 2 neither-decoder frame vectors). At the
current 222/227, 5 remain (see the HEVC caveat above). Measured: frame CRCs,
YUV first-diff coordinates/values, and
FFmpeg no-loop-filter comparisons. Stage attribution is inferred from
signatures/names/published gdb values, not Oxmpeg internal stage dumps.

1. **Inter prediction / MV / reference propagation (77 vectors).** 74 have an
   exact frame 0 and first differences in frames 1-4. Strongest signal: seven
   differently named vectors (`AMVP_A_MTK_4`, `SLPPLP_A/B`, `VPSID_A/B`, ...)
   share the identical signature `f1 Y(102,0) Oxmpeg 132 / FFmpeg 133`, plus
   groups of 5 and 4 repeated signatures - likely one shared root cause.
   Representative: `AMVP_A_MTK_4.bit`. Caveat: an exact frame 0 could also be
   a filter that rewrote reference frames after output; needs paired gdb.
2. **Bitstream / DPB / output format (74 vectors).** 35 Oxmpeg-only errors
   (18 `Invalid data found`, 17 `Not yet implemented`), 2 neither-decoder
   frame vectors, 36 frame-count/geometry mismatches. Representative:
   `12bit-444-qp74.hevc` hits the 10-bit+ output gate at `decoder.rs:2205`.
3. **Filter stage, deblock + SAO (24 vectors).** Boundary signatures with
   +/-1 to +/-4 pixel deltas. Representative `ipcm_D_NEC_2.bit`.

Important: `-skip_loop_filter all` cannot separate deblock from SAO. Report:
`/tmp/ai-agent/HEVC_CLASSIFICATION.md` (ephemeral).

## FREXT02_JVC_C first-column fixed (2026-11-28, commit 63c7725)

The huge zero-filled areas in Oxmpeg's frame 0 (100864/101376 zero luma samples)
were NOT a slice start address, missing slice, context reset or row-progress
gate. FFmpeg gdb shows a single slice with `first_mb=0` and normal MBAFF MB
order; Oxmpeg aborted on `zeros_left < 0` at the second MB pair.

Paired gdb and Oxmpeg traces isolated four structural differences: option 3's
LTOP had to use the previous pair's top-MB right edge; options 1 and 2 had
transposed NNZ row maps (`[2,2,3,3]` and `[0,0,1,1]`); option 1's LTOP/LBOT had
to come from the previous pair's top MB; and the field-mode top-neighbor
snapshot had to be stored per MB column instead of as one shared value
overwritten by each pair. An earlier partial remap failed the gates (100864 ->
100359/100608, FRext 44/69 -> 42/69 with new errors, divergence moved to
`chroma_pred_mode`). The combined fix (`63c7725`) takes frame 0 from 100864 to
0 zero luma samples and lifts the four-suite total 200/283 -> 201/283 and
JVT-AVC_V1 79/135 -> 80/135 with no new ERROR/FAIL. Residual frame-0 luma
differences (56216 samples in columns 16..351) remain in the interlaced
workstream.

## SP/SI reconstruction landed (2026-12-07)

`SP1_BT_A` and `sp2_bt_b` now match the ITU reference MD5
(`ca0b3580...`, `77fef826...`): JVT-AVC_V1 83/135 -> 85/135, four-suite total
204/283 -> 206/283, no other vector changed (50/52, 27/27, 85/135, 44/69).

Previously SP was decoded as P (FFmpeg does the same, which is why Oxmpeg and
FFmpeg were byte-identical while both diverged from ITU). The decoder now
implements the SP/SI reconstruction of H.264 8.5.2 (JM `itrans_sp` /
`itrans_sp_cr`): forward transform of the prediction, combination with the
transmitted levels in the transform domain, requantization at QP_S
(`slice_qs_delta`), dequantization and inverse transform. SP/SI slices also
use the fixed deblocking boundary strengths of H.264 8.7 (JM
`loop_filter_normal.c`): 4 on the macroblock edge, 3 on internal edges.
Verified pre-deblock bit-exact against JM 19.0 for all 400 frames of both
vectors.

## SP1_BT_A closed (2026-11-28, no Oxmpeg action)

Historical: superseded by "SP/SI reconstruction landed (2026-12-07)" above,
which makes `SP1_BT_A` match the ITU reference MD5. The analysis below is kept
for the record.

The ITU official golden YUV MD5 ca0b3580... is correct and must not be changed. FFmpeg w62 debug (`ffmpeg_g -threads 1 -bitexact`) produces MD5 8f1fe866... byte-identical to Oxmpeg for all 400 frames. ITU diverges from frame 10 onward (first diff Y(0,0): ITU 27 vs FFmpeg/Wedo 33; 390/400 frames differ). Every 10th frame is an SP slice (slice_type=3) with sp_for_switch_flag=0.

Root cause is in the reference decoder: H.264 8.6.1 requires SP slices with sp_for_switch_flag=0 to re-quantize in the transform domain, but FFmpeg `h264_slice.c:1915-1919` parses and discards sp_for_switch_flag/slice_qs_delta, and `slice_type_nos = slice_type & 3` demotes SP (6) to P (2). gdb confirmed `slice_type=6 slice_type_nos=2`; the CAVLC path still has `//FIXME SP correct ?`. Oxmpeg likewise decodes SP as P, so it correctly matches FFmpeg. Implementing full 8.6.1 would deliberately diverge from the verification target and is not a single-cause fix. Evidence: /tmp/ai-agent/SP1_BT_A_no_fix_evidence.md (ephemeral).
