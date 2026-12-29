# Clean 1080p Benchmark Harness v1

This document describes the **load‑gated, reproducible 1080p H.264 decode benchmark** that should be used for any future benchmark numbers published in the README or released assets.

## Why a new harness?

The previous harness only gated at start‑up (`loadavg < 3` at launch). On a shared machine the load can rise **mid‑run**, producing inflated or biased timings. Issue #43 documents a case where a run started at load 2.95 and ended at load 11.47, rendering the numbers unusable.

## Load gate design

- **Per‑run sampling**: before each timed decode, the harness samples `/proc/loadavg` and the CPU steal percentage from `/proc/stat`.  
- **Rejection criteria**: a run is rejected if *any* sample in its window has `load1 >= --load-max`, or if the cumulative steal % exceeds `--steal-max`.  
- **Post‑run check**: after the run, the max load inside the window is compared against the gate; if it fails, the run is marked rejected and no median is reported.  
- **Verdict**: if any decoder has fewer than `--runs` accepted runs, the script exits with code 2 (`REFUSED`) instead of printing potentially misleading numbers.

## Reproducibility checklist

1. **Pin one CPU** with `taskset -c <cpu>` and run at `nice 19` / `ionice idle`.  
2. **Set `OXMPEG_THREADS=1`** (or equivalent) so only a single thread competes for CPU.  
3. **Use the same clip** (e.g. `bbb_like_1080p.mp4` or an MP4 derived from a known source). Record its MD5/SHA‑256.  
4. **Record the binary hashes** of `oxmpeg-framecrc` and the FFmpeg builds used.  
5. **Run the benchmark** with the provided `bench_decode_1080p.py` script, passing `--load-max 1.0 --steal-max 1.0` (or stricter if the machine is busy).  
6. **Inspect `summary.txt`** and `bench_result.json`; the verdict must be `PUBLISHABLE` for the numbers to be quoted.  
7. **Preserve output artefacts**: `loads.tsv`, `bench_result.json`, `summary.txt`. These are the canonical records for the run.  

## Running a quick validation

```sh
# From the oxmpeg root:
python3 scripts/bench_decode_1080p.py \
    --oxmpeg ./target/release/oxmpeg-framecrc \
    --clip tests/data/bbb_like_1080p.mp4 \
    --runs 3 \
    --warmup 1 \
    --load-max 1.0 \
    --steal-max 1.0 \
    --out-dir /tmp/ai-agent/oxmpeg-bench-run
```

If the load gate passes, you will see a `PUBLISHABLE` verdict and median times printed in `summary.txt`. If the gate refuses, the script exits with code 2 and prints a refusal reason – do **not** quote any timings from that run.

## References

- Issue #43 – “1080p benchmark graph is load‑contaminated; needs a clean re‑run before README use”.
- `scripts/bench_decode_1080p.py` – the full harness implementation.
- `PERF_PROFILE.md` – profiling notes and hot‑spot analysis.
