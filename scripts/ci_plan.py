#!/usr/bin/env python3
"""Plan which CI jobs a change set needs.

Reads the changed files of a pull request (or --all for push/manual runs),
maps them onto workspace crates, expands through the reverse dependency graph
and prints either a human summary or GitHub Actions outputs:

    code=true|false            any non-documentation change
    suites=true|false          FATE/JVT H.264 suites are relevant
    shard_count=<n>            number of crate-check shards to run
    affected=<crates>          space-separated affected crate names (all members on --all)
    affected_count=<n>         number of affected crates
    matrix={"include": [...]}  shard matrix (name + space separated crates)

The plan is conservative: anything that is not clearly documentation counts
as code, and every crate that (transitively) depends on a changed crate is
scheduled, so a shared framework edit still rebuilds its consumers.

Usage:
    python3 scripts/ci_plan.py --files-from changed.txt
    python3 scripts/ci_plan.py --all --github-output
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

from list_crates import ROOT, list_crates

WORK_UNIT_KINDS = ("codec", "format", "filter", "bsf")

# Files that only touch prose or images; they cannot change compiled output.
DOC_PREFIXES = ("docs/", ".github/", ".github/ISSUE_TEMPLATE/")
DOC_SUFFIXES = (".md", ".rst", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg")
DOC_FILES = {"LICENSE", "COPYING", "AUTHORS", "SECURITY.md"}

# Changes that can move the H.264 FATE/JVT baselines. Erring wide is cheap:
# the suites only run on a PR when one of these paths changes, and the
# nightly workflow runs them unconditionally. Workflow edits are included so
# a CI change is exercised by the suites once before it lands.
SUITE_PREFIXES = (
    "codecs/oxmpeg-codec-h264/",
    "formats/oxmpeg-format-h264/",
    "adapters/oxmpeg-h264-rusty/",
    "crates/oxmpeg-core/",
    "crates/oxmpeg-codec/",
    "crates/oxmpeg-format/",
    "tests/fate/",
    "test_suites/",
    ".github/workflows/",
    ".github/actions/",
)
SUITE_FILES = {
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain.toml",
    ".config/nextest.toml",
    "scripts/suite_runner.py",
    "scripts/fetch_jvt.py",
    "scripts/ci_plan.py",
}

# Root build inputs: a change here can affect every crate.
BUILD_INPUT_FILES = {"Cargo.toml", "Cargo.lock", "rust-toolchain.toml"}
BUILD_INPUT_PREFIXES = (".cargo/",)

DEPENDENCY_TABLES = ("dependencies", "dev-dependencies", "build-dependencies")


def member_path(crate: dict) -> Path:
    return ROOT / crate["path"]


def workspace_dependencies() -> dict:
    root = tomllib.loads((ROOT / "Cargo.toml").read_text())
    return root.get("workspace", {}).get("dependencies", {})


def dependency_specs(manifest: dict):
    """Yield (name, spec) for every dependency table, including target ones."""
    for table in DEPENDENCY_TABLES:
        yield from manifest.get(table, {}).items()
    for target in manifest.get("target", {}).values():
        for table in DEPENDENCY_TABLES:
            yield from target.get(table, {}).items()


def resolved_dependency_path(member_dir: Path, name: str, spec, ws_deps: dict) -> Path | None:
    """Workspace path of a dependency, or None for external crates."""
    if not isinstance(spec, dict):
        return None
    if "path" in spec:
        return (member_dir / spec["path"]).resolve()
    if spec.get("workspace"):
        # `package = "..."` can rename the dependency key.
        ws_spec = ws_deps.get(spec.get("package", name))
        if isinstance(ws_spec, dict) and "path" in ws_spec:
            return (ROOT / ws_spec["path"]).resolve()
    return None


def reverse_dependencies() -> dict[str, set[str]]:
    """Map crate name -> workspace crates that depend on it (directly)."""
    crates = list_crates()
    by_path = {member_path(crate).resolve(): crate["name"] for crate in crates}
    ws_deps = workspace_dependencies()
    dependents: dict[str, set[str]] = {crate["name"]: set() for crate in crates}
    for crate in crates:
        directory = member_path(crate)
        manifest = tomllib.loads((directory / "Cargo.toml").read_text())
        for name, spec in dependency_specs(manifest):
            path = resolved_dependency_path(directory, name, spec, ws_deps)
            target = by_path.get(path) if path is not None else None
            if target is not None and target != crate["name"]:
                dependents[target].add(crate["name"])
    return dependents


def package_for(path: str, members: list[tuple[str, str]]) -> str | None:
    """Crate owning a repo-relative file path (longest member prefix wins)."""
    best: tuple[str, str] | None = None
    for name, prefix in members:
        if path == prefix or path.startswith(prefix + "/"):
            if best is None or len(prefix) > len(best[1]):
                best = (name, prefix)
    return best[0] if best else None


def affected_packages(files: list[str]) -> set[str]:
    """Crates to rebuild for a change set, including reverse dependencies."""
    crates = list_crates()
    members = [(crate["name"], crate["path"].rstrip("/")) for crate in crates]
    changed: set[str] = set()
    global_change = False
    for path in files:
        if path in BUILD_INPUT_FILES or path.startswith(BUILD_INPUT_PREFIXES):
            global_change = True
            continue
        name = package_for(path, members)
        if name is not None:
            changed.add(name)

    affected = {crate["name"] for crate in crates} if global_change else set(changed)
    dependents = reverse_dependencies()
    stack = list(affected)
    while stack:
        for dependent in dependents.get(stack.pop(), ()):
            if dependent not in affected:
                affected.add(dependent)
                stack.append(dependent)
    return affected


def is_documentation(path: str) -> bool:
    return path in DOC_FILES or path.startswith(DOC_PREFIXES) or path.endswith(DOC_SUFFIXES)


def suites_relevant(files: list[str]) -> bool:
    return any(path in SUITE_FILES or path.startswith(SUITE_PREFIXES) for path in files)


def shard_groups(count: int) -> list[list[dict]]:
    """Split work-unit crates into at most `count` balanced, path-ordered groups.

    Path ordering keeps related crates (a codec and its format) in the same
    shard, so one change usually wakes one shard instead of several.
    """
    crates = sorted(
        (crate for crate in list_crates() if crate["kind"] in WORK_UNIT_KINDS),
        key=lambda crate: crate["path"],
    )
    count = max(1, min(count, len(crates)))
    size, extra = divmod(len(crates), count)
    groups: list[list[dict]] = []
    start = 0
    for index in range(count):
        length = size + (1 if index < extra else 0)
        groups.append(crates[start : start + length])
        start += length
    return groups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--files-from", type=Path, help="File with one changed path per line ('-' for stdin).")
    parser.add_argument("--all", action="store_true", help="Treat everything as changed (push/manual runs).")
    parser.add_argument("--groups", type=int, default=6, help="Maximum number of crate-check shards (default 6).")
    parser.add_argument("--github-output", action="store_true", help="Print GITHUB_OUTPUT key=value lines.")
    args = parser.parse_args()

    if args.all:
        files: list[str] | None = None
    elif args.files_from is not None:
        text = sys.stdin.read() if str(args.files_from) == "-" else args.files_from.read_text()
        files = [line.strip() for line in text.splitlines() if line.strip()]
    else:
        parser.error("pass --all or --files-from")

    if files is None:
        code = True
        suites = True
        affected = {crate["name"] for crate in list_crates()}
    else:
        code = any(not is_documentation(path) for path in files)
        suites = suites_relevant(files)
        affected = affected_packages(files) if code else set()

    affected_list = sorted(affected)
    affected_str = " ".join(affected_list)

    include = []
    for index, group in enumerate(shard_groups(args.groups), start=1):
        selected = [crate["name"] for crate in group if crate["name"] in affected]
        if selected:
            include.append({"name": f"shard-{index}", "crates": " ".join(selected)})

    matrix = json.dumps({"include": include}, separators=(",", ":"))
    if args.github_output:
        print(f"code={'true' if code else 'false'}")
        print(f"suites={'true' if suites else 'false'}")
        print(f"shard_count={len(include)}")
        print(f"affected={affected_str}")
        print(f"affected_count={len(affected_list)}")
        print(f"matrix={matrix}")
    else:
        print(f"code: {code}")
        print(f"suites: {suites}")
        print(f"shards: {len(include)} of {args.groups} groups")
        print(f"affected crates ({len(affected_list)}): {affected_str}")
        for entry in include:
            print(f"  {entry['name']}: {entry['crates']}")
        print(f"matrix: {matrix}")


if __name__ == "__main__":
    main()
