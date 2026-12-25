# Oxmpeg Progress

## Current Status (2026-12-17)

Suite counts are the 2026-12-12 measurements; the capability list was
rechecked 2026-12-17 at `5965e755` (PR #75). See [STATUS.md](STATUS.md)
for the authoritative compact table and the evidence links.

- H.264, four suites: **281/283** vectors BITEXACT
- H.264 FATE CAVLC: **50/52** (FM2_SVA_B/C are FMO; the reference cannot decode
  them, Oxmpeg matches the JM/ITU MD5s - reference limitation)
- H.264 FATE CABAC: **27/27** progressive conformance files BITEXACT
- H.264 JVT-AVC_V1: **135/135**; JVT-FR-EXT: **69/69**
- H.264 encoder (native): I/P/B, sub-partitions, CAVLC+CABAC, in-loop deblock,
  rate control, SATD ME, RD
- HEVC encoder (native): intra/P/B, deblock, SAO, rate control
- H.264 interlaced: PAFF field pairing and field-view MC landed as a bounded step
  with documented trade-offs. The MBAFF 4:2:0 chroma AC NNZ fix at `03bb296`
  made `CAMACI3_Sony_C` frame 0 byte-exact and lifted JVT-AVC_V1 to 79/135,
  with other frames still diverging independently. The MBAFF CAVLC field-neighbor
  fix at `63c7725` cleared all 100864 zero luma samples in `FREXT02_JVC_C` frame 0
  and lifted JVT-AVC_V1 to 80/135 (four-suite 201/283). The JVT suites now
  fully pass (JVT-AVC_V1 135/135, JVT-FR-EXT 69/69 at main `794441b`); see
  `PAFF_RESEARCH.md` Appendices Q, AB and S.
- HEVC, native port: **222/227** (97.8%) conformance vectors BITEXACT with the
  reference flags `-reinit_filter 0 -noautorotate -an`. Fixes at
  `754f2dc`, `d2dcd9b`, `56eccce`, `55a5a5a`, `d4e05cd`, `bfb0b7c`, `9eba107`
  and `5af2515` lifted 32 -> 34 -> 40 -> 54 -> 72 -> 78 -> 80 -> 82 -> 83;
  later fixes recorded in `HEVC_GAPS.md` took it through 192/227 to the
  2026-12-08 sweep.
- VP9: **226/226** vectors BITEXACT (0 FAIL, 0 zero-frame, 0 errors). Wave 10's
  cat6 fix lifted 220/226 to 222/226, wave 14's 4:2:2 sub-8x8 chroma MV fix to
  225/226, and wave 15's scaled MC plus bicubic output scaler to 226/226.
- VP9 encoder M6: probability adaptation and GOLDEN reference landed (PR #55);
  measured BD-rate -4.80% (adaptation) and -1.17% (GOLDEN g4) on ba1_176.
- PNG codec/format: decoder/encoder landed (PR #27); 17/17 decode and 17/17 CLI
  roundtrip bit-exact vs ffmpeg framemd5.
- Opus encoder: mapping-family-1 multistream (3-8 ch) and CBR/VBR/CVBR, FEC,
  DTX options (PR #54); capability work, no quality parity claimed
  (re-measure pending).
- Subtitle CLI: `-map 0:s` stream mapping and SRT/WebVTT/ASS transcode or copy
  into Matroska/WebM (PR #57).
- E-AC-3 dependent substreams are merged into the AC-3 packet (PR #58).
- HEVC inter MC and SAO CTB filtering perf (PR #17): -46.9% MC, -16.5% SAO
  instructions on 8 samples, ~-55% cumulative; the 222/227 sweep is unchanged.
- AAC stereo PNS gated on inter-channel coherence (PR #14): audiogen CMP
  stddev 3507.24 ungated -> 2986.81 gated (2993.46 with PNS off).
- Symphonia adapter ported to the 0.6 crate split (PR #69): landed, the
  decoder/demuxer counts below are re-measure pending.
- AV1 FATE: **4/4** tests pass (`tests/fate/tests/fate_av1.rs`)
- Opus: SILK RFC vectors bit-exact vs libopus; CELT/hybrid f32 136-161 dB SNR
  (the documented i16 figures, e.g. Bad Apple 105.8 dB, are the WAV
  quantization floor)
- WAV/PCM pipeline: byte-identical to FFmpeg 8.0.1 across all FATE suite samples
- Audio via symphonia: 28 decoders, 10 demuxers (counts predate the 0.6
  port; re-measure pending), SNR-verified lossy codecs
- **Video player:** GPU-accelerated via wgpu+winit, 24fps 0-drop 1080p playback,
  ffplay-style A/V sync (measured on v0.1.1; the workspace is now v0.3.0)

Workspace gates pass: `cargo fmt --all -- --check`,
`cargo clippy --workspace --all-targets -- -D warnings`; workspace test count not re-measured at HEAD; `rg '#\[test\]' --glob '*.rs' --glob '!target/**' --glob '!FFmpeg/**' --glob '!vendor/**' --glob '!agent/**'` reports 3,879 occurrences (upper bound, not a nextest pass count). CI is green on PR #75. Running suites needs a `TMPDIR` on local disk
with room for large artifacts and a persistent `CARGO_TARGET_DIR`; see `AGENTS.md`.

## VP9 Decoder (historical snapshot, 2026-04-05)

The implementation notes below are from the dated session; current parity is in
`STATUS.md` and `VP9_GAPS.md`. The crate now has ~21K Rust lines across 19 modules.

- Native Rust, 12 modules, ~6K lines at that snapshot
- IVF + WebM demuxers
- Bool arithmetic decoder, frame header parsing, block-level partition/mode/coefficient decoding
- Full intra prediction (10 modes + 5 fallbacks), IDCT (4/8/16/32 + IADST), loop filter
- Inter prediction: MV parsing/prediction (spatial+temporal), 8-tap subpel MC, compound prediction, reference frame management
- 24 bugs fixed across 4 debugging sessions (2026-04-03 through 2026-04-05)
- Bool decoder symbol counts verified identical to FFmpeg across all 927 inter-frame blocks
- Deferred at that snapshot: probability adaptation, scaled prediction, odd-size
  frames, 10/12-bit, superframe parsing, multi-tile parallelism, SIMD. Most of
  these are now implemented; see `STATUS.md` and `TODO.md`.

### VP9 Bugs Fixed (2026-04-05 session)

1. **Inter-frame mode context indexing** - y_mode arrays used keyframe 2-per-8x8 indexing for inter frames; FFmpeg uses 1-per-8x8. Fixed reads in decode_inter_mode (sub-8x8, >=8x8, filter ctx) and writes in update_ctx.
2. **end_x_y/end_y_y edge clamping** - coefficient decode edge clamp doubled remaining count; `cols_4x4 - col` is already in NNZ units, no `* 2` needed.
3. **MV clamping bounds** (prior session) - `BWH_TAB[1]` -> `BWH_TAB[0]` for bw4/bh4.
4. **MC emu_edge offset** (prior session) - removed erroneous +3 column/row offset from emu buffer src pointer.

## Threading Benchmark (historical, Phase 7 - BBB 1080p 10s, 10 runs)

These numbers are from the 2026-04-05 measurement, not a current benchmark.

| Config | Wall | User | System |
|--------|------|------|--------|
| oxmpeg single-threaded | 18.1s +/-1.2s | 16.7s | 0.59s |
| oxmpeg Phase 7 (auto) | 12.8s +/-1.4s | 20.0s | 0.56s |
| FFmpeg -threads 1 | 1.50s +/-0.09s | 1.74s | 0.04s |
| FFmpeg -threads 0 | 0.80s +/-0.11s | 3.75s | 0.20s |

Threading speedup: oxmpeg **1.42x**, FFmpeg **1.87x**.
Single-threaded gap: oxmpeg is **12x slower** than FFmpeg (scalar Rust vs C+NEON).

### Profile Breakdown (active CPU, BBB 1080p)

| Subsystem | % CPU | Notes |
|-----------|-------|-------|
| Motion Compensation | ~26.6% (2026-11-27 profile) | `extract_ref_block` 1.0%, lowpass ~8.2%, chroma MC 6.72%. An SSE2 lowpass patch was bit-exact but only 1.006x median and was reverted. See `PERF_PROFILE.md`. |
| Memory alloc/free | 0% (2026-11-27 profile) | No allocator symbols in the top 76 self-time entries. Do not revisit allocations. |
| Deblocking | 18.2% (2026-11-27 profile) | `filter_mb_edge_luma::<u8>` alone is 13.59%; a bounded hoist candidate is documented in `PERF_PROFILE.md` and produced no reproducible wall-clock win. |
| MB decode + recon | 11.7% | apply_mc_bi_partition 6.8% |
| Deblocking | 10.8% (older profile) | filter_mb_edge_luma 3.3% |
| memcpy/memmove | 5.8% | System-optimized |
| CABAC | 1.8% | Inherently serial |

## Next Steps (open gaps)

- **H.264 decoder: 281/283** (CAVLC 50/52, CABAC 27/27, JVT-AVC_V1 135/135,
  JVT-FR-EXT 69/69; measured at `10a2f8c`). The only 2 non-matching vectors are
  FMO (`FM2_SVA_B/C`), where FFmpeg itself cannot decode them and Oxmpeg matches
  the JM/ITU golden MD5s. See `STATUS.md`, `H264.md` and `PAFF_RESEARCH.md`.
- **HEVC (5 of 227 vectors still non-matching).** `tile_row_order_damaged.hevc`
  (no deterministic reference oracle), `two_first_slice.mp4` (truncated;
  Oxmpeg 34 frames vs reference 34 frames, with 4 frames differing because the
  reference output is thread-dependent on the damaged stream), and three
  vectors the reference itself cannot decode (`hdr10plus-padded-1f.mp4`,
  `EXT_A_ericsson_3.bit`,
  `TSUNEQBD_A_MAIN10_Technicolor_2.bit`). Older classified clusters (77 inter
  prediction / MV / reference propagation, 74 bitstream / DPB / output format,
  24 deblock + SAO) are kept in `HEVC_GAPS.md` as history.
- **VP9 parity complete.** All 226 vectors are bit-exact. The resize vector
  needed both scaled MC and an FFmpeg-compatible `SWS_BICUBIC` output scaler in
  framecrc and the CLI, implemented at `73059c2`. See `VP9_GAPS.md`.
- **VP9 probability adaptation** - done: `adapt_probs` runs between frames (`decoder.rs:519`); VP9 is 226/226 bit-exact.
- **Player seek** - implemented: Matroska/WebM seeking landed in PR #21
  (`2d5d7f8`), and the player seek paths are `bd39f62`/`4aabdf5` (v0.3.0).
- **Speed** - MC and deblock dominate; the SSE2 lowpass and deblock hoist experiments
  showed no reproducible wall-clock win. See `PERF_PROFILE.md`.
- **Infrastructure** - interruptible I/O, error context, chapter/program metadata,
  `find_stream_info` equivalent; see `TODO.md`.
