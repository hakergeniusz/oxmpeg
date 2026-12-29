#!/usr/bin/env python3
"""Small baseline-check helper for HEVC/VP9 conformance baselines.

Uses the same snapshot JSON format as scripts/conformance_full.py
(.conformance_snapshot.json or .conformance_cabac_snapshot.json).

Checks that all files listed as "passing" in a snapshot actually exist
under the given base directory, and reports any missing files.

Usage:
    python3 scripts/baseline_check.py --snapshot test_suites/baselines/.suite_fate-cavlc_snapshot.json
    python3 scripts/baseline_check.py --snapshot test_suites/baselines/.suite_fate-cavlc_snapshot.json \
        --fate-dir /path/to/fate-suite/h264-conformance
    python3 scripts/baseline_check.py --snapshot test_suites/baselines/.suite_fate-cavlc_snapshot.json \
        --check-self
"""

import argparse
import json
import os
import sys
from pathlib import Path


def load_snapshot(path: Path) -> dict:
    """Load snapshot JSON and return its data dict."""
    data = json.loads(path.read_text())
    return data


def check_files(snapshot: dict, base_dir: Path) -> tuple[int, int]:
    """Check that all files listed as "passing" in the snapshot exist under base_dir.

    Returns (passed_count, missing_count).
    """
    passing = snapshot.get("passing", [])
    total = len(passing)
    missing = 0

    for fname in passing:
        fpath = base_dir / fname
        if not fpath.exists():
            missing += 1
            print(f"  MISSING: {fname}", file=sys.stderr)

    passed = total - missing
    return passed, missing


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Baseline check helper for HEVC/VP9 conformance baselines"
    )
    parser.add_argument(
        "--snapshot",
        required=True,
        help="Path to snapshot JSON file (e.g. .conformance_snapshot.json)",
    )
    parser.add_argument(
        "--fate-dir",
        default=None,
        help="Base directory containing conformance input files "
             "(default: FATE_SUITE env var, then 'fate-suite/h264-conformance')",
    )
    parser.add_argument(
        "--check-self",
        action="store_true",
        help="Run a self-check test: verify the script can load its own snapshot "
             "and report results without crashing",
    )
    args = parser.parse_args()

    snapshot_path = Path(args.snapshot)
    if not snapshot_path.exists():
        print(f"Snapshot not found: {snapshot_path}", file=sys.stderr)
        return 2

    snapshot = load_snapshot(snapshot_path)

    # --- Self-check (run early if requested) ---
    if args.check_self:
        passing = snapshot.get("passing")
        if passing is not None and isinstance(passing, list):
            print("  Self-check PASSED: snapshot parsed correctly with passing list.")
        else:
            print("  Self-check FAILED: snapshot missing or malformed 'passing' key.", file=sys.stderr)

    # Determine base directory for conformance input files
    if args.fate_dir:
        base_dir = Path(args.fate_dir)
    else:
        base_dir = Path(os.environ.get("FATE_SUITE", "fate-suite/h264-conformance"))

    # Run the file existence check
    passed, missing = check_files(snapshot, base_dir)

    total_in_snapshot = snapshot.get("total", len(snapshot.get("passing", [])))
    print(f"Checked {total_in_snapshot} vectors from snapshot")
    print(f"Passed: {passed}, Missing: {missing}")

    if missing > 0:
        print(f"Missing {missing} file(s).", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())