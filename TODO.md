# Oxmpeg TODO

## Audio gaps (short-term)

- [x] **Test ALAC decode** — tested via FFmpeg-generated M4A. Symphonia decodes to S32; verified against FFmpeg.
- [x] **Test ADPCM decode** — ADPCM IMA WAV and ADPCM MS tests added. Symphonia requires "frames per block" metadata; tests gracefully skip when unavailable.
- [x] **Opus SILK quality** - verified 2026-12-07: SILK output is bit-exact with libopus on the SILK RFC vectors (`silk-lbrr-mono`, `testvector02/03/04`). The 9.80 dB measured against FFmpeg's native decoder comes from FFmpeg's libswresample upsampling (different low-pass/phase), not from SILK. The WebM demuxer now parses BlockGroup/DiscardPadding, so the last packet is decoded and the tail trimmed (43278 samples, same as FFmpeg; was 42888). The decoder was switched from `opus-decoder` 0.1.1 to `rusty-opus` 1.2.1: CELT went from 78-87 dB to 99-106 dB and hybrid from 43-58 dB to 101-108 dB against libopus. Those are 16-bit WAV figures at the quantization floor, not decoder error; the f32 output comparison is 136-161 dB. See `DIVERGENCES.md`.
- [x] **MP3 gapless trimming** — enabled symphonia's `enable_gapless` mode. Trim fields (`trim_start`/`trim_end`) added to Packet and applied in decoder wrapper. Sample count diff vs FFmpeg bounded by ~3 MP3 frames.
- [x] **AAC priming trim** — implemented iTunSMPB metadata parsing for M4A containers. Trim applied via packet `trim_start`/`trim_end` fields. Sample count diff bounded by ~5 AAC frames.
- [x] **Audio resampling** — integrated `rubato` 1.x behind `oxmpeg-resample`. Supports Fast/Normal/High quality modes. Deinterleave/reinterleave, chunked processing, flush with zero-padding.

## Video (medium-term, the big effort)

### Prerequisites
- [x] **Expand Frame for video** — added ColorPrimaries, ColorTransferCharacteristic, ChromaLocation enums (matching FFmpeg pixfmt.h). VideoFrameData has color_primaries, color_trc, chroma_location, crop_top/bottom/left/right. Frame has pkt_dts, best_effort_timestamp, repeat_pict.
- [x] **Bitstream reader** — exp-golomb parsing utilities (get_ue_golomb, get_se_golomb, get_te_golomb, get_te0_golomb) in oxmpeg-codec::bitstream, built on av-bitstream 0.2.1. Ports of FFmpeg's golomb.h functions.
- [x] **Pixel format conversion** — oxmpeg-scale now wraps dcv-color-primitives for I420/NV12↔RGB24/BGR24/RGBA/BGRA conversions. Converter struct with metadata preservation. 11 unit tests.

### Video codecs (native Rust, no existing crate covers these)
- [x] **H.264 decoder** - 77/77 decodable progressive BITEXACT (50 CAVLC + 27 CABAC; the two remaining CAVLC vectors are FMO streams the reference cannot decode), 69/69 JVT FRext; four-suite total **281/283** (50/52 CAVLC, 27/27 CABAC, 135/135 JVT-AVC_V1, 69/69 FRext) at main (see `STATUS.md`). See `H264.md` for detailed status.
  - [ ] FMO (Flexible Macroblock Ordering) - implemented for progressive CAVLC pictures: FFmpeg w62 rejects it and emits zero frames, while Oxmpeg decodes it and matches the JM 19.0/ITU golden MD5s on the two FMO FATE vectors (FM2_SVA_B/C) - a reference limitation. Measured evidence in `H264_FMO_NOTES.md`. The FM1_BT_B failure-path hang was diagnosed and fixed at `d86b9d2`; it was not an unbounded `wait_for_row()` Condvar or panic-unsafe thread-pool join.
  - [ ] Interlaced (MBAFF/PAFF) - field-aware DPB metadata (`ref_mask`, `field_poc`) and field-aware ref-list construction are in place (parity-carrying `RefListEntry` / `RefPic`). PAFF top/bottom field pairing and field-view MC are now enabled as a bounded step (commit `e61b4af`); the top-field first-row double-deblock was fixed at `056ffec`, and high-depth bottom fields now run `post_decode_mb_hires` with field semantics (`9636f08`). `mark_complete()` remains a temporary guard that a per-field row-progress model should replace. The 4:2:0 chroma AC NNZ bottom-left neighbor fix at `03bb296` made `CAMACI3_Sony_C` frame 0 byte-exact and lifted JVT-AVC_V1 to 79/135 (four-suite 200/283), but later frames still diverge independently. The MBAFF CAVLC field-neighbor fix at `63c7725` cleared all zero luma samples in `FREXT02_JVC_C` frame 0, lifting JVT-AVC_V1 to 80/135 and the four-suite total to 201/283; residual luma differences in columns 16..351 remain. The JVT interlaced suites now fully pass (JVT-AVC_V1 135/135, JVT-FR-EXT 69/69; four-suite 281/283 at main `812594b`). See `PAFF_RESEARCH.md` Appendices Q, AB and S. The older CABAC-bin divergence in Appendix L was fixed at `e2ccefa` and is historical.
  - [ ] 10-bit / 4:2:2 - progressive 4:2:2 8/10-bit and Hi422FR1-4,6-9,10-15 are BITEXACT; 10-bit 4:2:0 FREH10-1 is 360/360 frames bit-exact after widening the u16 4x4 IDCT to i32 intermediates (commit 4a0c0ea). FREH10-2 is now 358/358 frames bit-exact after the i32 coefficient precision fix (commit b46b0fc); see `H264_HIGHDEPTH_GAPS.md`. Interlaced vectors now pass as well (JVT-FR-EXT 69/69 at main `812594b`).
- [x] **AV1 decoder via rav1d** — `adapters/oxmpeg-rav1d/` wraps rav1d behind oxmpeg `Decoder` trait.
- [x] **Video player with audio** — `bins/oxmpeg-play/` has full A/V playback: wgpu+winit GPU rendering, cpal audio output, ffplay-style A/V sync (pts_drift audio clock), resampling via oxmpeg-resample, 5.1→stereo downmix, volume control, pause. Supports H.264/AV1 video + symphonia audio codecs.
  - [ ] Seek — removed (was buggy), needs proper reimplementation with ffplay serial mechanism
- [x] **VP9 decoder** — native Rust, IVF/WebM demuxer, bool decoder, intra/inter prediction, IDCT, loop filter. ~21K lines across 19 modules.
  - [x] VP9 inter prediction — MV parsing/prediction (spatial+temporal), 8-tap subpel MC, compound prediction, reference frame management. 21 bugs fixed 2026-04-03.
  - [x] VP9 keyframe pixel conformance — 64/64 standard-size keyframes match FFmpeg bit-for-bit
  - [x] VP9 inter-frame bool decoder parity — symbol counts verified identical to FFmpeg (927 blocks). 4 bugs fixed: mode ctx indexing (1-per-8×8 vs 2-per-8×8), end_x_y edge clamping, MV clamping bounds, MC emu_edge offset (2026-04-05).
  - [x] VP9 inter frame pixel conformance — **226/226 vectors BITEXACT**, 0 zero-frame vectors and 0 errors. `d7ac5ba` fixed clipped NNZ edge-context merging, `ee860ab` fixed 4:2:2 sub-8x8 chroma MV averaging, and `73059c2` added scaled MC plus the FFmpeg-compatible bicubic output scaler for the resize vector. No vectors panic today.
  - [x] VP9 odd-size OOB panics — the 74 historical `intra_pred.rs` panics no longer reproduce; odd-size vectors decode with correct geometry.
  - [x] VP9 probability adaptation — `adapt_probs` is wired after each frame decode (`decoder.rs:519`)
  - [x] VP9 scaled prediction — implemented by `73059c2` (mvscale/mvstep setup, scaled 8tap and bilinear filters, edge emulation); the resize vector is now bit-exact
  - [x] VP9 10/12-bit support - the full u16 path (formats, storage, intra, IDCT, MC, loop filter, reconstruction) is in place; `bfa97e3` made 10/12-bit 4:4:0 byte-exact and `ee860ab` made 10/12-bit 4:2:2 byte-exact. All 226 VP9 vectors are now bit-exact; design and evidence in `VP9_GAPS.md`.
  - [x] VP9 superframe parsing — `parse_superframe` (`decoder.rs:864`)
- [x] **HEVC decoder and encoder** - `adapters/oxmpeg-h265-oxideav` wraps pure-Rust `oxideav-h265` (MIT): full decode and I/P/B encode registered as `hevc_oxideav`. MP4 (hvcC + length-prefixed samples) and MPEG-TS (Annex B) output verified against FFmpeg. The native HEVC port remains partial.
  - [x] VP9 8-bit odd-size - `vp90-2-03-size-210x202.webm`: frame 0 exact, frame 1 first inter divergence at x=157, y=203 (154 vs 155). Measured with gdb: the row filter inputs q0/q1 already differ by 1 before filtering, so the loop filter is faithful and the root cause is upstream. Measured further to the initial NNZ coefficient context of a 32x32 block; see `VP9_NNZ_GAPS.md`. Corrected: this historical divergence no longer reproduces; all 226 VP9 vectors are bit-exact (see `VP9_GAPS.md`).
  - [ ] HEVC pixel parity - measured 2026-12-08: **222/227** (97.8%) vectors bit-exact against FFmpeg with the reference flags `-reinit_filter 0 -noautorotate -an`; the 2026-11-29 measurement was 83/227 (including `ipcm_B_NEC_2.bit` and four other IPCM vectors; two are trivial 384-byte constant frame-packing vectors). `oxmpeg-framecrc` links only the native decoder (priority 100), not the adapter. A DPB slot-freeing fix (`fb4f2cd`) restored matching frame counts on 165/224 failing vectors but pixel hashes still differ. Commit `86c1ccc` made the luma of `ipcm_B_NEC_2.bit` byte-exact by reading I_PCM chroma and skipping PCM bytes in CABAC; commit `9f0d242` then made chroma byte-exact by fixing the TU width passed to neighbour availability, lifting parity to 8/227; the later inter-TU internal-edge deblock fix (`f32250c`) raised it to 18/227, and the CU part_mode timing fix (`8073af8`) raised it to 32/227, and the L1-only PU MC fix (`754f2dc`) raised it to 34/227 with `DBLK_A_MAIN10_VIXS_2/3.bit` newly matching, and the QP-prediction latch (`d2dcd9b`) raised it to 40/227 with five frame-packing vectors plus `multiview.mov` newly matching, and the RPL deblock boundary fix (`56eccce`) raised it to 54/227 with 14 new matches, and the BI/BI deblock strength fix (`55a5a5a`) raised it to 72/227 with 18 more, and PPS multilayer-extension parsing (`d4e05cd`) raised it to 78/227 with six zero-frame vectors fixed, and I_PCM deblock/SAO preservation (`bfb0b7c`) raised it to 80/227, per-CU PCM deblock (`9eba107`) to 82/227, and PPS 3D extension parsing (`5af2515`) to 83/227. Details and next targets in `HEVC_GAPS.md`.
  - [ ] HEVC CABAC ground truth (`/tmp/ai-agent/HEVC_444_GROUND_TRUTH.md`, `HEVC_CABAC_GROUND_TRUTH.md`, `HEVC_BINTRACE_GROUND_TRUTH.md`): first divergence is a missing cross-component prediction decode. FFmpeg decodes `log2_res_scale_abs` (ctx 167) between luma and Cb residual; Oxmpeg had no cross-pred path. Adding it made Y and Cb of `cbf_cr_cb_TUDepth_4_circle.h265` bit-exact (Cr still off by 2) but regressed `QMATRIX_A_RExt_Sony_1.bit` (20 -> 5 frames), so it was reverted. FFmpeg decodes 32448 cross-pred calls for that vector vs ~10320 in Oxmpeg: the gate needs more measured refinement (per-PU chroma mode / cbf_luma provenance). An odd-pointer init-branch experiment also made parity worse and was reverted.

### Video muxers
- [x] **MP4/MOV muxer** — `formats/oxmpeg-format-mp4/src/muxer.rs` (H.264/HEVC/AAC, hvcC + length-prefixed samples, verified against FFmpeg).
- [x] **MKV/WebM muxer** — `formats/oxmpeg-format-matroska-mux/`; full MKV transcode works in oxmpeg alone.
- [x] **Ogg muxer** — `formats/oxmpeg-format-ogg/src/muxer.rs` (Vorbis/Opus, FFmpeg-style granules and page duration). Remaining: Theora/FLAC/Ogm mappings.

## Player performance

**Target: smooth 1080p24 playback with A/V sync ≤ ±40ms. ACHIEVED.**

Measured on player v0.1.1 (wgpu+winit, ffplay pts_drift clock; the workspace is now v0.2.0):
- 24.0fps steady, 0 frame drops on 1080p H.264 @ 23.976fps
- A/V sync drift: <40ms (within ffplay's correction threshold)
- GPU YUV→RGB via WGSL shader (BT.601/709, MPEG/JPEG range)
- 3-thread architecture matching ffplay (read, video decode, audio decode)

Remaining optimizations:
- [ ] SIMD for MC lowpass filters (NEON on Apple Silicon) - 3x slower at qpel(2,2) vs (0,0)
- [x] Per-MB chroma DC trace heap allocation removed (`189ec4a`). Measured median wall-clock change was 1.9-2.5%, within run-to-run noise, so no speedup is claimed.
- [ ] The MC path now uses preallocated `McScratch` and `bi_scratch_y/u/v`; remaining allocation cost needs a fresh profile before changing more code.

## Infrastructure (ongoing)

- [x] **Filter graph data flow** — `filters/oxmpeg-filter-graph` has pad/link validation, format negotiation (`query_formats` intersection) with automatic insertion of `scale`/`aresample` conversion filters when two linked pads have no common format, and per-link frame queues with a `run` path.
- [ ] **Interruptible I/O** — needed for network streams and cancellation.
- [x] **Buffer pool** — `BufferPool` for `PictureBuffer` reuse via `SharedPicture::Drop` reclaim.
- [ ] **Error context** — add "where/why" info to errors. Currently errors are flat enums with no call-site context.
- [ ] **Demuxer read_close** — the Demuxer trait has no cleanup method. Not critical (Rust's Drop handles most cases) but FFmpeg has it.
<<<<<<< HEAD
- [ ] **Chapters/programs** - `DemuxerHeader` now carries `chapters` and `programs`; Matroska chapters are demuxed (SeekHead lookup included) and muxed back, MPEG-TS programs are exposed from PAT/PMT, MP4 chapters (`chpl` box and QuickTime chapter track) are read, ID3v2 `CHAP`/`CTOC` chapters are demuxed from MP3/ADTS and written by the MP3 muxer, and Ogg `CHAPTERxxx` Vorbis comments are read and written into the Vorbis/Opus comment header. Remaining: chapter tags beyond `title`, and other carriers.
=======
- [ ] **Chapters/programs** — `DemuxerHeader` now carries `chapters` and `programs`; Matroska chapters are demuxed (SeekHead lookup included) and muxed back, and MPEG-TS programs are exposed from PAT/PMT. Remaining: MP4 chapter support (`chpl` box or `udta` chapter track), and other chapter carriers (e.g. MP3 ID3, Ogg).
>>>>>>> 4c94877 (feat(format): chapters metadata support)
- [ ] **find_stream_info equivalent** — for formats that need to read some packets before stream params are fully known.

## Crates to evaluate later

| Crate | Version | What for | Notes |
|-------|---------|----------|-------|
| `rubato` | 1.0.1 | Audio resampling (oxmpeg-resample) | Pure Rust, SIMD, 1.0 stable. Not FATE-exact vs libswresample. |
| `dcv-color-primitives` | 1.0.0 | Pixel format conversion (oxmpeg-scale) | **Integrated.** Amazon. I420/NV12/RGB. No 10-bit, no BT.2020. |
| `rav1e` | 0.8.1 | AV1 encoding | Production-ready, 20M downloads. Encoding only, not decoding. |
| `matroska` | 0.30.0 | MKV demuxing (alternative to symphonia) | By tuffy, not rust-av. 143K downloads. Demux only. |
| `av-data` | 0.4.4 | Multimedia data types | 1.2M downloads. Overlaps with oxmpeg-core's Frame/Packet. Not adopting — would require core rewrite. |
| `av-codec` | 0.3.1 | Codec trait abstractions | 18K downloads. Similar to oxmpeg-codec's traits. Confirms our design but not worth adopting. |

## Testing gaps

- [x] **ALAC decode test** — tested via FFmpeg-generated M4A
- [x] **ADPCM decode test** — tests added (gracefully skip on symphonia metadata limitation)
- [x] **Opus multistream (surround)** — landed as `10a2f8c`: mapping families 0/1/255 in `adapters/oxmpeg-symphonia/src/opus.rs` (`rusty_opus::multistream::OpusMSDecoder`)
- [ ] **Big-endian PCM through symphonia** — untested (we have no BE test files running through symphonia path)
- [ ] **MKV with multiple audio tracks** — test stream_index handling in symphonia demuxer
- [x] **Seek correctness** — seek tests added for WAV, FLAC, and MP3 via symphonia demuxer

## Performance experiments with no measured win

- SSE2/AVX2 H.264 MC lowpass (`h_lowpass_direct`, `v_lowpass_direct`,
  `hv_lowpass_direct`, `avg_pixels`) was implemented with runtime dispatch and
  verified bit-exact on 9 vectors (329 release tests). Alternating A/B on a
  720x480 inter-heavy vector gave a 1.006x median speedup with individual runs
  from 0.886x to 1.101x, i.e. within noise. The scalar loops are already
  auto-vectorized by LLVM. Do not retry this without a new profile showing a
  real bottleneck. Evidence: /tmp/ai-agent/ (ephemeral).

## Future

- [x] **Rename the project to `oxmpeg`** - done in commit `refactor(rename)`.
  All crates, binaries, docs and CI now use `oxmpeg-*`; the upstream
  `sharifhsn/wedeo` references and the `~/Projects/wedeo` working directory are
  intentionally unchanged.
