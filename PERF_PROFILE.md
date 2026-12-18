# H.264 decoder CPU profile (2026-12-12)

Measured on main at commit `60799ed`, release `oxmpeg-framecrc`
(md5 `e902a5eb21e66a861a59e6750aedee21`), `OXMPEG_THREADS=1`, `perf 7.3.7-1`,
12th Gen Intel i5-12400F. Sampling used `perf record -e cpu-clock -F 999`
(flat, no call graph). `perf record -g` is refused on this machine:
`perf_event_paranoid=2` and the session has no `CAP_PERFMON`, so callchain
sampling fails; `valgrind` is not installed. `perf stat` counting does work, so
instructions/cycles are real hardware counts from the `cpu_core` PMU.

Note: this profile is dated at `60799ed`; main has moved since. A refreshed
profile exists on `agent/perf` (`8a4d119`) and is not merged.

## Vectors and baseline timings

Wall time is the hyperfine median; RSS is the peak from the same runs.

| Vector | Content | Frames | Wall | Peak RSS | Instructions | Cycles |
|---|---|---:|---:|---:|---:|---:|
| `CABA1_SVA_B.264` | 176x144 Main CABAC | 17 | 12.6 ms | 9.7 MiB | 0.13 G | 0.05 G |
| `CABREF3_Sand_D.264` | 352x288 Main | 50 | 125 ms | 18.5 MiB | 1.56 G | 0.49 G |
| `HPCAMAPALQ_BRCM_B.264` | 352x288 High PAFF | 300 | 773 ms | 58.7 MiB | 9.07 G | 3.12 G |
| `hi422_10bit_1080p.264` | 1920x1088 High 4:2:2 10-bit | 25 | 1.172 s | 166.8 MiB | 18.04 G | 4.49 G |
| `src19td.IBP.264` | 720x480 High, 257 frames | 257 | 3.068 s | 160.0 MiB | 39.18 G | 12.32 G |

The 1080p Hi422 vector is synthetic (system ffmpeg, `testsrc2`, 25 frames),
generated because no 1920x1088 10-bit 4:2:2 conformance sample exists locally.
It lives at `/var/cache/zstd5/perf/vectors/hi422_10bit_1080p.264`.
`src19td.IBP.264` is the same vector as the 2026-11-27 profile.

## Top self-time symbols

Flat profile, so these are self times with no caller attribution.

`src19td.IBP.264` (720x480), top 10:

| Self time | Symbol |
|---:|---|
| 16.84% | `cabac::CabacReader::get_cabac` |
| 12.40% | `deblock::filter_mb_edge_luma::<u8>` |
| 6.57% | `mc::chroma_mc_scalar` |
| 4.55% | `cabac::decode_cabac_residual` |
| 4.46% | `deblock::filter_mb_edge_chroma::<u8>` |
| 4.34% | `deblock::deblock_mb_if_enabled` |
| 4.32% | `mc::h_lowpass_direct` |
| 3.13% | `cabac::decode_mb_cabac` |
| 2.79% | `mb::decode_inter_mb` |
| 2.68% | `mc::v_lowpass_direct` |

`HPCAMAPALQ_BRCM_B.264` (PAFF), top 10:

| Self time | Symbol |
|---:|---|
| 15.34% | `cabac::CabacReader::get_cabac` |
| 14.46% | `deblock::filter_mb_edge_luma::<u8>` |
| 7.35% | `cabac::decode_cabac_residual` |
| 5.72% | `deblock::deblock_mb_if_enabled` |
| 5.53% | `deblock::filter_mb_edge_chroma::<u8>` |
| 4.27% | `cabac::decode_mb_cabac` |
| 2.95% | `mc::chroma_mc_scalar` |
| 2.39% | `mb::apply_macroblock` |
| 2.14% | `mb::decode_intra8x8_plane` |
| 1.95% | CAVLC residual `map`/`flatten`/`sum` fold |

`hi422_10bit_1080p.264` (1920x1088 10-bit 4:2:2), top 10:

| Self time | Symbol |
|---:|---|
| 15.43% | `hires::reconstruct_inter_mb_hires` |
| 14.73% | `mc::mc_chroma_u16` |
| 11.16% | `mc::mc_luma_u16` |
| 9.33% | `cabac::decode_cabac_residual` |
| 5.71% | `decoder::H264Decoder::complete_in_flight` |
| 5.58% | `cabac::CabacReader::get_cabac` |
| 4.32% | `deblock::deblock_mb_if_enabled` |
| 4.32% | libc `memmove` (`__memmove_avx_unaligned_erms`, `rep movsb`) |
| 2.57% | `mb::apply_mc_bi_partition` |
| 2.22% | `mc::chroma_mc_scalar` |

(1.83% more sits in libc `memset`, `rep stos`, so about 6.1% of the 10-bit run
is libc memory routines. `complete_in_flight` includes the `fdc_to_frame`
output copy.)

## 2-wide hi-depth chroma kernel (2026-12-18, at `bfea668a`)

The high-depth inter path always predicts 2-sample-wide chroma blocks, so the
generic interior kernel paid per-sample address arithmetic and spilled the four
bilinear weights. `mc_chroma_u16_w2` unrolls that width: it keeps the weights in
registers, reuses the overlapping source samples between the two outputs, and
specializes the `d != 0`, 2-tap and pure-copy weight cases.

| Metric (hi422_10bit_1080p, 1 thread) | Before | After | Delta |
|---|---:|---:|---:|
| Instructions (median of 3) | 13,236,588,497 | 12,905,792,635 | -330,795,862 (-2.50%) |
| `mc::mc_chroma_u16` self time | 9.70% | 7.94% | about -20% in-function |

Output is bit-identical (`framecrc` md5 `c627d09ba15a076ec2c76272884550d5`
before and after, also identical on `Hi422FR10_SONY_B` and
`Hi422FR13_SONY_B`), and the h264 crate's 351 tests pass.

## Comparison with the 2026-11-27 profile

Same vector (`src19td.IBP.264`) and same single-thread setting, but a shared
machine, so treat the wall-time delta as directional: 5.13 s then, 3.07 s now
(about 40% faster). Most of the ranking is unchanged:

| Symbol | 2026-11-27 | 2026-12-12 |
|---|---:|---:|
| `cabac::CabacReader::get_cabac` | 11.32% | 16.84% |
| `deblock::filter_mb_edge_luma::<u8>` | 13.59% | 12.40% |
| `mc::chroma_mc_scalar` | 6.72% | 6.57% |
| `cabac::decode_cabac_residual` | 4.18% | 4.55% |
| `deblock::filter_mb_edge_chroma::<u8>` | 3.80% | 4.46% |
| `deblock::deblock_mb_if_enabled` | 4.85% | 4.34% |
| `mc::h_lowpass_direct` | 4.54% | 4.32% |
| `mc::avg_pixels` | 3.83% | 2.29% |
| `mc::v_lowpass_direct` | 3.32% | 2.68% |
| `idct::idct4x4_add_impl::<u8>` | 2.64% | 1.90% |
| `mvpred::MvContext::get_neighbors_impl` | 2.51% | 1.63% (+2.54% in `::{closure#6}`) |
| `cabac::decode_cabac_mb_mvd_component` | 2.36% | 2.32% |

`get_cabac` is now clearly first. Deblocking is still the second large block.
Allocator symbols are still absent, so do not spend another pass on per-call
allocations. The 10-bit path was not profiled before: it is dominated by the
scalar `u16` motion-compensation kernels, which lack the 8-bit path's interior
fast paths and fixed-width kernels.

## Full H.264 suite at this commit

`scripts/suite_runner.py --suite all` with the pinned binary
(md5 `e902a5eb21e66a861a59e6750aedee21`): 281/283 MATCH.

| Suite | Result |
|---|---:|
| FATE CAVLC | 50/52 (`FM2_SVA_B`, `FM2_SVA_C` fail) |
| FATE CABAC | 27/27 |
| JVT-AVC_V1 | 135/135 |
| JVT-FR-EXT | 69/69 |

## HEVC spot check (cheap)

`food.hevc` (3840x2160 10-bit 4:2:2, 1 frame): 386 ms, 149.9 MiB peak RSS,
flat samples at 999 Hz. Top self time: `hevc_dsp::transform::idct` 25.70%,
`hevc::residual::decode_residual` 11.12%, `hevc::intra::intra_predict_tu`
8.35%, `hevc_cabac::decode_bin` 7.04%, `hevc::picture::Picture::cropped_planes`
5.25%, `hevc::coefficients::decode_coefficients` 4.78%, libc `memmove` 3.99%,
`hevc_dsp::intra::pred_planar` 2.95%, `adler32::Adler32::write_slice` 2.53%.
The transform is the clear HEVC hotspot.

## Tried and rejected (2026-12-12)

Guarding the trace-only coefficient summary in `cavlc.rs` with
`tracing::enabled!(tracing::Level::TRACE)` did not change the instruction
count (39,180,533,781 -> 39,180,540,851, a 0.00002% delta), so it was
reverted. The flat-profile entry for the CAVLC `map`/`flatten`/`sum` fold does
not translate into removable executed work this way. Do not retry without
call-graph evidence.

## How to reproduce

```sh
export OXMPEG_THREADS=1
perf stat -e instructions,cycles,cache-misses,branch-misses \
  ./oxmpeg-framecrc <vector> > /dev/null
perf record -e cpu-clock -F 999 -o prof.data -- ./oxmpeg-framecrc <vector> > /dev/null
perf report --stdio -i prof.data --no-children -F overhead,symbol
hyperfine --warmup 1 --runs 5 'sh -c "./oxmpeg-framecrc <vector> > /dev/null"'
```

## Deblock hoist candidate rejected (2026-11-27)

The documented `get_tc0`/shift hoist was implemented and verified bit-exact on
11 vectors (baseline SHA-256 `c5bccd8f...4ab`, 257 frames). It was REVERTED
because no >5% wall-clock improvement was reproducible:

| Setup | Pairs | Median change |
|---|---:|---:|
| nice 19, A/B alternating | 4 | -5.15% |
| reversed order | 4 | +3.94% |
| taskset core 10 | 6 | -6.01% |

`perf stat` showed instruction count falling about 4.1% (35.98B -> 34.49B)
but cycles did not fall correspondingly and branch mispredictions rose about
13%. The saved instructions were eaten by branch prediction penalties. A
variant without `Option` and with the original branch structure behaved the
same. Do not retry this hoist, and do not count the 4% instruction reduction
as a win.
