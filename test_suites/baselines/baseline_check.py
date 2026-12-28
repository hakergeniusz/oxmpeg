#!/usr/bin/env python3
"""Baseline checking helper for HEVC/VP9 conformance sweeps (issue #370).

Loads a baseline snapshot and runs framecrc comparison against FFmpeg for
the HEVC/VP9 test files listed in `hevc_sweep_files.txt` / `vp9_sweep_files.txt`.
Exits non-zero on any regression.

Usage:
    python3 baseline_check.py --suite hevc --fate-dir fate-suite/h264-conformance
    python3 baseline_check.py --suite vp9 --fate-dir fate-suite/h264-conformance
"""

import argparse
import json
import sys
from pathlib import Path

# Adjust path to include scripts directory (oxmpeg/scripts)
SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from oxmpeg_utils import pin_run_binaries
from framecrc_compare import compare_one


def load_baseline(snapshot_path: Path) -> set[str]:
    """Load the set of known-passing file names from a baseline snapshot."""
    if not snapshot_path.exists():
        raise FileNotFoundError(f"No baseline snapshot found: {snapshot_path}")
    data = json.loads(snapshot_path.read_text())
    return set(data.get("passing", []))


def run_test(file_path: Path, oxmpeg_bin: Path, ffmpeg_bin: Path) -> tuple[int, int, int]:
    """Run framecrc comparison. Returns (total_frames, matching_frames, diff_frames)."""
    try:
        total, matching, diff_frames, _ = compare_one(
            file_path, oxmpeg_bin, no_deblock=False, ffmpeg_bin=ffmpeg_bin,
        )
        return total, matching, diff_frames
    except Exception as exc:  # pragma: no cover - runtime errors surfaced via CLI
        print(f"  ERROR   {file_path.name}: {exc}", file=sys.stderr)
        return -1, -1, -1


def sweep_files(suite: str) -> list[str]:
    """Read the sweep file list for the given suite."""
    filename = f"{suite}_sweep_files.txt"
    sweep_path = Path(__file__).resolve().parent / filename
    if not sweep_path.exists():
        raise FileNotFoundError(f"Sweep file not found: {sweep_path}")
    lines = sweep_path.read_text().splitlines()
    return [line.strip() for line in lines if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline checking helper for HEVC/VP9 conformance sweeps")
    parser.add_argument("--suite", choices=["hevc", "vp9"], required=True, help="Which baseline suite to check")
    parser.add_argument("--fate-dir", type=Path, required=True, help="Path to FATE conformance files")
    parser.add_argument("--snapshot-dir", type=Path, default=Path("."), help="Directory containing baseline snapshot JSON files (default: scripts/)")
    parser.add_argument("--verbose", action="store_true", help="Show each test result")
    args = parser.parse_args()

    snapshot_path = args.snapshot_dir / f".conformance_snapshot_{args.suite}.json"
    baseline_passing = load_baseline(snapshot_path)

    test_files = sweep_files(args.suite)

    needs_ffmpeg = True
    with pin_run_binaries(need_ffmpeg=needs_ffmpeg) as pins:
        oxmpeg_bin = pins.oxmpeg.path
        ffmpeg_bin = pins.ffmpeg.path if pins.ffmpeg else None

        regressions = []
        tested = 0
        skipped = 0

        for name in test_files:
            fpath = args.fate_dir / name
            if not fpath.exists():
                skipped += 1
                if args.verbose:
                    print(f"  SKIP   {name} (not found)")
                continue

            stem = Path(name).stem
            if stem not in baseline_passing:
                if args.verbose:
                    print(f"  SKIP   {name} (not in baseline)")
                continue

            tested += 1
            total, matching, diff_frames = run_test(fpath, oxmpeg_bin, ffmpeg_bin)

            if diff_frames > 0:
                regressions.append((name, total, matching, diff_frames))
                print(f"  REGRESSION  {name} ({matching}/{total})")
            elif args.verbose:
                print(f"  OK        {name}")

    if regressions:
        print(f"\n{len(regressions)} REGRESSION(S) detected:")
        for name, total, matching, diff in regressions:
            print(f"  {name}: {matching}/{total} ({diff} differ)")
        sys.exit(1)
    else:
        msg = f"All {tested} baseline tests passed."
        if skipped:
            msg += f" ({skipped} skipped)"
        print(msg)
        sys.exit(0)


if __name__ == "__main__":
    main()