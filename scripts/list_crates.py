#!/usr/bin/env python3
"""List workspace work-unit crates for CI sharding and agent dispatch.

Usage:
    python3 scripts/list_crates.py                 # path per line
    python3 scripts/list_crates.py --format json   # JSON array of objects
    python3 scripts/list_crates.py --kind filter   # only one kind
    python3 scripts/list_crates.py --filter-oxmpeg  # exclude legacy framework crates
    python3 scripts/list_crates.py --kind work-unit --format json \
        --changed-from origin/main                 # PR: crates touched since base
    python3 scripts/list_crates.py --kind work-unit --format json \
        --changed-from origin/main \
        --always-on codecs/oxmpeg-codec-h264       # PR: plus always-on core crates
"""

import argparse
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KINDS = ("codec", "format", "filter", "bsf", "adapter", "crate", "bin")
DIR_KIND = {
    "codecs": "codec",
    "formats": "format",
    "filters": "filter",
    "adapters": "adapter",
    "crates": "crate",
    "bins": "bin",
}
# Work-unit crates always checked on pull requests, even when no file inside
# them changed. Keeps the shard matrix non-empty and smoke-tests foundational
# crates on docs-only or dependency-only PRs. Pushes to main and manual runs
# check every work-unit crate regardless.
ALWAYS_ON_CRATES = (
    "codecs/oxmpeg-codec-h264",
    "codecs/oxmpeg-codec-aac",
    "formats/oxmpeg-format-mp4",
    "filters/oxmpeg-filter-scale",
    "codecs/oxmpeg-bsf-h264-mp4toannexb",
)


def workspace_members() -> list[str]:
    text = (ROOT / "Cargo.toml").read_text()
    match = re.search(r"members\s*=\s*\[(.*?)\n\]", text, re.S)
    if not match:
        raise RuntimeError("no [workspace] members array in root Cargo.toml")
    return re.findall(r'"([^"]+)"', match.group(1))


def crate_name(path: Path) -> str:
    match = re.search(r'^name\s*=\s*"([^"]+)"', (path / "Cargo.toml").read_text(), re.M)
    if not match:
        raise RuntimeError(f"no package name in {path}/Cargo.toml")
    return match.group(1)


def list_crates() -> list[dict]:
    crates = []
    for member in workspace_members():
        path = ROOT / member
        parts = member.split("/")
        kind = DIR_KIND.get(parts[0], parts[0] if parts[0] in KINDS else "other")
        crates.append({"name": crate_name(path), "path": member, "kind": kind})
    return crates


def changed_files(base: str) -> list[str]:
    """Paths changed on HEAD since diverging from BASE (pull-request diff).

    Uses the triple-dot range so only changes introduced by the PR branch are
    reported, not changes that landed on base after the branch was cut.
    """
    result = subprocess.run(
        ["git", "diff", "--name-only", f"{base}...HEAD"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    return [line for line in result.stdout.splitlines() if line]


def crate_touched(crate: dict, changed: list[str]) -> bool:
    """True when a changed file lives inside the crate's directory."""
    prefix = crate["path"] + "/"
    return any(
        file_path == crate["path"] or file_path.startswith(prefix)
        for file_path in changed
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=["lines", "json"], default="lines")
    parser.add_argument("--kind", choices=KINDS + ("work-unit",))
    parser.add_argument("--filter-oxmpeg", action="store_true",
                        help="only work-unit crates (codec/format/filter/bsf)")
    parser.add_argument("--changed-from", metavar="BASE",
                        help="only list crates touched since diverging from BASE "
                             "(pull-request path filtering)")
    parser.add_argument("--always-on", metavar="LIST",
                        help="comma-separated crate paths always included when "
                             "--changed-from is set (default: built-in core set)")
    args = parser.parse_args()

    crates = list_crates()
    if args.kind == "work-unit":
        crates = [c for c in crates if c["kind"] in ("codec", "format", "filter", "bsf")]
    elif args.kind:
        crates = [c for c in crates if c["kind"] == args.kind]
    if args.filter_oxmpeg:
        crates = [c for c in crates if c["kind"] in ("codec", "format", "filter", "bsf")]

    if args.changed_from:
        changed = changed_files(args.changed_from)
        always_on = [p.strip() for p in
                     (args.always_on or ",".join(ALWAYS_ON_CRATES)).split(",") if p.strip()]
        always_on_set = set(always_on)
        filtered = [
            c for c in crates
            if c["path"] in always_on_set or crate_touched(c, changed)
        ]
        if not filtered:
            # Never emit an empty matrix: fall back to the always-on core set
            # that survives the kind filter so `discover` stays green.
            filtered = [c for c in crates if c["path"] in always_on_set]
        crates = filtered

    if args.format == "json":
        print(json.dumps(crates, indent=2))
    else:
        for c in crates:
            print(c["name"])


if __name__ == "__main__":
    main()
