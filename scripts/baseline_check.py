#!/usr/bin/env python3
"""Baseline conformance checker for HEVC/VP9.

Usage:
  python3 scripts/baseline_check.py --snapshot <path> --fate-dir <path> [--check-self]

If --check-self is given, the script will look for a snapshot at
scripts/.baseline_snapshot.json (or fallback to .conformance_snapshot.json).

The script loads the list of passing file names from the snapshot and
runs framecrc comparison against oxmpeg and ffmpeg.  Any regression
causes a non-zero exit code and prints the failing files.
"""

import argparse
import json
import sys
from pathlib import Path
import shutil
import subprocess
from oxmpeg_utils import pin_run_binaries
from framecrc_compare import compare_one

def load_snapshot(snapshot_path: Path) -> set[str]:
    if not snapshot_path.exists():
        raise FileNotFoundError(f"Snapshot file not found: {snapshot_path}")
    data = json.loads(snapshot_path.read_text())
    return set(data.get("passing", []))

def main():
    parser = argparse.ArgumentParser(description="Baseline conformance checker")
    parser.add_argument("--snapshot", type=Path, required=False,
                        help="Path to JSON snapshot containing passing file names")
    parser.add_argument("--fate-dir", type=Path, required=True,
                        help="Directory containing conformance files")
    parser.add_argument("--check-self", action="store_true",
                        help="Use default snapshot at scripts/.baseline_snapshot.json")
    args = parser.parse_args()

    # Resolve snapshot path
    if args.check_self:
        # Default locations
        possible = [
            Path(__file__).resolve().parent / ".baseline_snapshot.json",
            Path(__file__).resolve().parent.parent / "scripts" / ".conformance_snapshot.json",
        ]
        for p in possible:
            if p.exists():
                snapshot_path = p
                break
        else:
            print("No snapshot found for --check-self", file=sys.stderr)
            sys.exit(2)
    else:
        if not args.snapshot:
            print("Either --snapshot or --check-self must be provided", file=sys.stderr)
            sys.exit(2)
        snapshot_path = args.snapshot

    known_passing = load_snapshot(snapshot_path)
    if not known_passing:
        print(f"No passing files in snapshot {snapshot_path}", file=sys.stderr)
        sys.exit(2)

    # Pin binaries
    needs_ffmpeg = True
    with pin_run_binaries(need_ffmpeg=needs_ffmpeg) as pins:
        oxmpeg_bin = pins.oxmpeg.path
        ffmpeg_bin = pins.ffmpeg.path if pins.ffmpeg else None

        failures = []
        for fname in sorted(known_passing):
            fpath = args.fate_dir / fname
            if not fpath.exists():
                failures.append((fname, "file not found"))
                continue

            try:
                total, matching, diff_frames, _ = compare_one(
                    fpath, oxmpeg_bin, ffmpeg_bin=ffmpeg_bin
                )
            except Exception as e:
                failures.append((fname, f"error: {e}"))
                continue

            if diff_frames != 0:
                failures.append((fname, f"diff_frames={diff_frames}"))

        if failures:
            print(f"REGRESSION DETECTED in {snapshot_path.name}:")
            for fname, detail in failures:
                print(f"  - {fname}: {detail}")
            sys.exit(1)
        else:
            print("All baseline files pass.")
            sys.exit(0)

if __name__ == "__main__":
    main()