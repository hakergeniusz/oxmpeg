#!/usr/bin/env python3
"""Pinned single-CPU H.264 1080p decode benchmark with an honest load gate.

Measures Oxmpeg (framecrc) against the system FFmpeg and an unoptimized
FFmpeg debug build on a 1080p25 H.264 clip, one pinned CPU at a time, and
records 1-min loadavg plus CPU steal before, during and after every timed run.

Why per-run gating: the old harness only gated at the start and then trusted
the window. On a shared machine load can rise mid-run, and because the
measured command is pinned with taskset to one CPU and runs at nice 19, any
other runnable task can preempt it. A start-only gate at loadavg < 3 is
therefore not enough (the 2026-12-15 README run started at 2.95 and ended at
11.47; see issue #43). This script samples /proc/loadavg and the steal field
of /proc/stat once per second, and rejects a run if ANY sample in its window
is at or above --load-max, if steal exceeds --steal-max, or if the command
fails. If any scheduled run is rejected, or a decoder has fewer than --runs
accepted runs, no median is reported and the script exits 2 (REFUSED) rather
than printing numbers that could be mistaken for a result.

Commands (all pinned to one CPU, nice 19, ionice idle):
  oxmpeg    : env OXMPEG_THREADS=1 <oxmpeg-framecrc> <clip>          > /dev/null
  ffmpeg    : <ffmpeg> -bitexact -threads 1 -i <clip> -threads 1
              -filter_threads 1 -f framecrc /dev/null -y              > /dev/null
  ffmpeg_g  : same with the debug build

Outputs in --out-dir:
  loads.tsv         epoch, iso, phase, load1, steal % since previous sample
  bench_result.json full machine-readable result incl. every rejected run
  summary.txt       short human-readable verdict

Exit codes: 0 = clean numbers produced, 2 = refused by the load gate,
1 = setup/usage error.
"""

import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_CLIP = os.environ.get("BENCH_CLIP", "/var/cache/zstd5/bench/bbb_like_1080p.mp4")
DEFAULT_FFMPEG_G = os.environ.get("FFMPEG_G", "/var/cache/zstd5/ffmpeg-src-w61/ffmpeg_g")
DEFAULT_FFMPEG_SYS = os.environ.get("FFMPEG_SYS", "/usr/bin/ffmpeg")
DEFAULT_LOAD_MAX = 1.0
DEFAULT_STEAL_MAX = 1.0


def iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).astimezone().isoformat(timespec="seconds")


def read_load1() -> float:
    with open("/proc/loadavg") as f:
        return float(f.read().split()[0])


def read_cpu_ticks() -> tuple[int, int]:
    """Return (steal_ticks, total_ticks) for the aggregate cpu line."""
    with open("/proc/stat") as f:
        for line in f:
            if line.startswith("cpu "):
                fields = [int(x) for x in line.split()[1:]]
                # user nice system idle iowait irq softirq steal guest guest_nice
                total = sum(fields[:8])
                return fields[7], total
    raise RuntimeError("/proc/stat has no aggregate cpu line")


def file_digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class LoadSampler(threading.Thread):
    """Samples loadavg and steal once per interval; phase tags each sample."""

    def __init__(self, interval: float):
        super().__init__(daemon=True)
        self.interval = interval
        self.phase = "init"
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._lock = threading.Lock()

    def sample(self) -> dict:
        steal, total = read_cpu_ticks()
        entry = {
            "epoch": time.time(),
            "load1": read_load1(),
            "steal_ticks": steal,
            "total_ticks": total,
            "phase": self.phase,
        }
        with self._lock:
            self.samples.append(entry)
        return entry

    def run(self) -> None:
        while not self._stop.is_set():
            self.sample()
            self._stop.wait(self.interval)

    def stop(self) -> None:
        self._stop.set()
        self.join(timeout=5)
        self.sample()

    def snapshot(self) -> list[dict]:
        with self._lock:
            return list(self.samples)


def window_stats(samples: list[dict], start: float, end: float) -> dict:
    """Load and steal statistics for one run window [start, end]."""
    before = [s for s in samples if s["epoch"] <= start]
    after = [s for s in samples if s["epoch"] >= end]
    pre = before[-1] if before else (samples[0] if samples else None)
    post = after[0] if after else (samples[-1] if samples else None)
    during = [s for s in samples if start <= s["epoch"] <= end]

    load_values = [s["load1"] for s in during]
    if pre:
        load_values.append(pre["load1"])
    if post:
        load_values.append(post["load1"])

    steal_pct = None
    if pre and post and post["total_ticks"] > pre["total_ticks"]:
        steal_pct = 100.0 * (post["steal_ticks"] - pre["steal_ticks"]) / (
            post["total_ticks"] - pre["total_ticks"]
        )

    return {
        "load_pre": pre["load1"] if pre else None,
        "load_post": post["load1"] if post else None,
        "load_max_in_window": max(load_values) if load_values else None,
        "load_mean_in_window": (sum(load_values) / len(load_values)) if load_values else None,
        "steal_pct_window": steal_pct,
        "samples_in_window": len(during),
    }


def timed_run(cmd: list[str], timeout: float) -> dict:
    t0_mono = time.monotonic()
    t0 = time.time()
    timed_out = False
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
        )
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        rc = None
        timed_out = True
    t1 = time.time()
    return {
        "wall_s": time.monotonic() - t0_mono,
        "exit_code": rc,
        "timed_out": timed_out,
        "start_epoch": t0,
        "end_epoch": t1,
    }


def make_commands(args) -> list[tuple[str, list[str]]]:
    pin = ["/usr/bin/nice", "-n", "19", "/usr/bin/ionice", "-c", "3", "taskset", "-c", args.cpu]

    def ffmpeg_cmd(binary: str) -> list[str]:
        return pin + [
            binary, "-bitexact", "-threads", "1", "-i", args.clip,
            "-threads", "1", "-filter_threads", "1",
            "-f", "framecrc", "/dev/null", "-y",
        ]

    return [
        ("oxmpeg", pin + ["env", "OXMPEG_THREADS=1", args.oxmpeg, args.clip]),
        ("ffmpeg_system", ffmpeg_cmd(args.ffmpeg_sys)),
        ("ffmpeg_g_debug", ffmpeg_cmd(args.ffmpeg_g)),
    ]


def summarize(values: list[float]) -> dict:
    return {
        "n": len(values),
        "median_s": statistics.median(values),
        "mean_s": statistics.fmean(values),
        "stddev_s": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min_s": min(values),
        "max_s": max(values),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clip", default=DEFAULT_CLIP, help="1080p H.264 clip (default: %(default)s)")
    p.add_argument("--oxmpeg", default=os.environ.get("OXMPEG_BIN"),
                   help="oxmpeg-framecrc binary (default: $OXMPEG_BIN)")
    p.add_argument("--ffmpeg-sys", default=DEFAULT_FFMPEG_SYS, help="optimized FFmpeg (default: %(default)s)")
    p.add_argument("--ffmpeg-g", default=DEFAULT_FFMPEG_G, help="debug FFmpeg (default: %(default)s)")
    p.add_argument("--runs", type=int, default=10, help="timed runs per decoder (default: 10)")
    p.add_argument("--warmup", type=int, default=1, help="discarded warmup runs per decoder (default: 1)")
    p.add_argument("--load-max", type=float, default=DEFAULT_LOAD_MAX,
                   help="reject a run if any 1-min loadavg sample is >= this (default: %(default)s)")
    p.add_argument("--steal-max", type=float, default=DEFAULT_STEAL_MAX,
                   help="reject a run if CPU steal over its window exceeds this %% (default: %(default)s)")
    p.add_argument("--wait", type=int, default=600, help="max seconds to wait for the load gate (default: 600)")
    p.add_argument("--poll", type=float, default=15.0, help="seconds between gate polls (default: 15)")
    p.add_argument("--sample-interval", type=float, default=1.0,
                   help="load/steal sampling interval in seconds (default: 1)")
    p.add_argument("--timeout", type=float, default=180.0, help="per-run timeout in seconds (default: 180)")
    p.add_argument("--cpu", default="0", help="CPU to pin every run to (default: 0)")
    p.add_argument("--out-dir", default="bench-results-1080p", help="output directory (default: %(default)s)")
    args = p.parse_args()

    if not args.oxmpeg:
        print("error: --oxmpeg is required (or set OXMPEG_BIN)", file=sys.stderr)
        return 1

    for name, path in (("clip", args.clip), ("oxmpeg", args.oxmpeg),
                       ("ffmpeg-sys", args.ffmpeg_sys), ("ffmpeg-g", args.ffmpeg_g)):
        if not Path(path).is_file():
            print(f"error: {name} not found: {path}", file=sys.stderr)
            return 1
    for tool in ("taskset", "nice", "ionice"):
        if not shutil.which(tool):
            print(f"error: required tool not found: {tool}", file=sys.stderr)
            return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sampler = LoadSampler(args.sample_interval)
    sampler.start()

    result = {
        "schema": 1,
        "generated_at": iso(time.time()),
        "host": {
            "uname": " ".join(os.uname()),
            "nproc": os.cpu_count(),
            "cpu_model": next(
                (line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name")),
                "unknown",
            ),
            "loadavg_at_start": open("/proc/loadavg").read().strip(),
        },
        "clip": {
            "path": str(Path(args.clip).resolve()),
            "md5": file_digest(Path(args.clip), "md5"),
            "sha256": file_digest(Path(args.clip), "sha256"),
        },
        "binaries": {
            "oxmpeg": {"path": str(Path(args.oxmpeg).resolve()), "md5": file_digest(Path(args.oxmpeg), "md5")},
            "ffmpeg_system": {"path": args.ffmpeg_sys},
            "ffmpeg_g_debug": {"path": args.ffmpeg_g},
        },
        "gate": {
            "load_max": args.load_max,
            "steal_max_pct": args.steal_max,
            "runs": args.runs,
            "warmup": args.warmup,
            "sample_interval_s": args.sample_interval,
            "pinned_cpu": args.cpu,
        },
        "commands": {},
        "runs": {},
        "medians": None,
        "verdict": None,
        "refusal_reason": None,
    }

    commands = make_commands(args)
    result["commands"] = {name: " ".join(cmd) for name, cmd in commands}

    # Phase 1: wait for the load gate before any measured work.
    sampler.phase = "wait"
    waited_start = time.time()
    print(f"== load gate: waiting for 1-min loadavg < {args.load_max} (up to {args.wait}s) ==")
    while True:
        load = read_load1()
        print(f"[{iso(time.time())}] 1-min loadavg = {load:.2f}")
        if load < args.load_max:
            break
        if time.time() - waited_start >= args.wait:
            reason = (
                f"1-min loadavg stayed >= gate ({args.load_max}) for {int(time.time() - waited_start)}s "
                f"(last sample {load:.2f}); no timed runs performed"
            )
            result["verdict"] = "REFUSED_LOAD"
            result["refusal_reason"] = reason
            result["pre_gate"] = {"waited_s": time.time() - waited_start, "load1_at_decision": load}
            break
        time.sleep(min(args.poll, max(0.0, args.wait - (time.time() - waited_start))))

    if result["verdict"] != "REFUSED_LOAD":
        result["pre_gate"] = {"waited_s": time.time() - waited_start, "load1_at_decision": read_load1()}

        # Phase 2: discarded warmups.
        sampler.phase = "warmup"
        for name, cmd in commands:
            warm = timed_run(cmd, args.timeout)
            print(f"warmup {name}: {warm['wall_s']:.3f}s exit={warm['exit_code']}")
            if warm["exit_code"] != 0 or warm["timed_out"]:
                result["verdict"] = "ERROR"
                result["refusal_reason"] = f"warmup failed for {name} (exit={warm['exit_code']}, timeout={warm['timed_out']})"
                break

    if result["verdict"] is None:
        # Phase 3: interleaved timed runs, rotating the order each round.
        sampler.phase = "timed"
        runs: dict[str, list[dict]] = {name: [] for name, _ in commands}
        for i in range(args.runs):
            order = commands[i % len(commands):] + commands[: i % len(commands)]
            for name, cmd in order:
                pre_load = read_load1()
                if pre_load >= args.load_max:
                    runs[name].append({
                        "round": i,
                        "rejected": True,
                        "reject_reason": "pre-run loadavg >= gate",
                        "load_pre": pre_load,
                    })
                    continue
                timing = timed_run(cmd, args.timeout)
                stats = window_stats(sampler.snapshot(), timing["start_epoch"], timing["end_epoch"])
                reasons = []
                if timing["timed_out"]:
                    reasons.append("timeout")
                if timing["exit_code"] != 0:
                    reasons.append(f"exit_code={timing['exit_code']}")
                if stats["load_max_in_window"] is not None and stats["load_max_in_window"] >= args.load_max:
                    reasons.append(f"loadavg {stats['load_max_in_window']:.2f} >= gate {args.load_max}")
                if stats["steal_pct_window"] is not None and stats["steal_pct_window"] > args.steal_max:
                    reasons.append(f"steal {stats['steal_pct_window']:.2f}% > {args.steal_max}%")
                runs[name].append({
                    "round": i,
                    "rejected": bool(reasons),
                    "reject_reason": "; ".join(reasons) if reasons else None,
                    "wall_s": timing["wall_s"],
                    "exit_code": timing["exit_code"],
                    "timed_out": timing["timed_out"],
                    "start": iso(timing["start_epoch"]),
                    "end": iso(timing["end_epoch"]),
                    **stats,
                })
                flag = "REJECT " + "; ".join(reasons) if reasons else "ok"
                print(f"round {i:02d} {name:<14} {timing['wall_s']:.3f}s "
                      f"load(pre/max/post)={stats['load_pre']:.2f}/{stats['load_max_in_window']:.2f}/"
                      f"{stats['load_post']:.2f} steal={stats['steal_pct_window']:.2f}% [{flag}]")
        result["runs"] = runs

        # Phase 4: verdict.
        problems = []
        medians = {}
        for name, entries in runs.items():
            accepted = [e for e in entries if not e["rejected"] and e.get("wall_s") is not None]
            rejected = [e for e in entries if e["rejected"]]
            if rejected:
                problems.append(f"{name}: {len(rejected)} rejected run(s) (first: {rejected[0]['reject_reason']})")
            if len(accepted) < args.runs:
                problems.append(f"{name}: only {len(accepted)}/{args.runs} accepted runs")
            if accepted:
                medians[name] = summarize([e["wall_s"] for e in accepted])
        if problems:
            result["verdict"] = "REFUSED_LOAD"
            result["refusal_reason"] = "; ".join(problems)
        else:
            result["verdict"] = "PUBLISHABLE"
            result["medians"] = medians

    sampler.stop()
    result["samples"] = sampler.snapshot()
    result["loadavg_at_finish"] = open("/proc/loadavg").read().strip()

    # loads.tsv
    with open(out_dir / "loads.tsv", "w") as f:
        f.write("epoch\tiso\tphase\tload1\tsteal_pct_since_prev\n")
        prev = None
        for s in result["samples"]:
            steal_pct = ""
            if prev and s["total_ticks"] > prev["total_ticks"]:
                steal_pct = f"{100.0 * (s['steal_ticks'] - prev['steal_ticks']) / (s['total_ticks'] - prev['total_ticks']):.3f}"
            f.write(f"{s['epoch']:.3f}\t{iso(s['epoch'])}\t{s['phase']}\t{s['load1']:.2f}\t{steal_pct}\n")
            prev = s

    with open(out_dir / "bench_result.json", "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")

    lines = []
    lines.append(f"verdict: {result['verdict']}")
    lines.append(f"gate: 1-min loadavg < {args.load_max}, steal <= {args.steal_max}%, "
                 f"{args.runs} runs/decoder pinned to CPU {args.cpu}")
    if result["refusal_reason"]:
        lines.append(f"refusal: {result['refusal_reason']}")
    if result["medians"]:
        lines.append("median wall time per decode (single CPU, lower is better):")
        for name, s in result["medians"].items():
            lines.append(f"  {name:<14} {s['median_s']:.3f}s  (mean {s['mean_s']:.3f} +/- {s['stddev_s']:.3f}, "
                         f"min {s['min_s']:.3f}, max {s['max_s']:.3f}, n={s['n']})")
        if "oxmpeg" in result["medians"] and "ffmpeg_system" in result["medians"]:
            ratio = result["medians"]["oxmpeg"]["median_s"] / result["medians"]["ffmpeg_system"]["median_s"]
            lines.append(f"  oxmpeg / system ffmpeg = {ratio:.3f}x (>1 = oxmpeg slower)")
    else:
        lines.append("no publishable numbers were produced; do not quote any timing from this run")
    lines.append(f"loadavg at finish: {result['loadavg_at_finish']}")
    lines.append(f"details: {out_dir}/bench_result.json, {out_dir}/loads.tsv")
    summary = "\n".join(lines) + "\n"
    (out_dir / "summary.txt").write_text(summary)
    print()
    print(summary, end="")

    if result["verdict"] == "PUBLISHABLE":
        return 0
    if result["verdict"] == "REFUSED_LOAD":
        return 2
    return 1


if __name__ == "__main__":
    sys.exit(main())
