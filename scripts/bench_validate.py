#!/usr/bin/env python3
"""Very small validation guard for the 1080p benchmark harness.

This script does *not* run a full benchmark; it only verifies that the
benchmark driver is importable, its argument parser works, and the help
message is emitted.  It is intended as a cheap CI gate so that a broken
or missing script is caught before any heavy runs are triggered.

Usage
-----
    python3 scripts/bench_validate.py

Exit codes
----------
0 - validation passed (script importable and --help works)
1 - validation failed (import error, argparse error, or --help non‑zero exit)
"""
import sys
from pathlib import Path

SCRIPT = Path(__file__).with_name("bench_decode_1080p.py")

def main() -> int:
    if not SCRIPT.is_file():
        print(f"error: benchmark script not found: {SCRIPT}", file=sys.stderr)
        return 1

    # Verify the file parses as Python (syntax check)
    try:
        compile(SCRIPT.read_text(), SCRIPT, "exec")
    except SyntaxError as e:
        print(f"syntax error in {SCRIPT}: {e}", file=sys.stderr)
        return 1

    # Run --help through the script's main path
    import subprocess  # import here to keep top‑level imports minimal
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        print(f"--help failed (exit {result.returncode})", file=sys.stderr)
        print(result.stderr, file=sys.stderr)
        return 1

    print("validation passed: bench_decode_1080p.py is importable and --help works")
    return 0


if __name__ == "__main__":
    sys.exit(main())
