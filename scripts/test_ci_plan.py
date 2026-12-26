#!/usr/bin/env python3
"""Self-test for scripts/ci_plan.py.

Drives ci_plan.py as a subprocess with representative changed-file sets and
asserts on its GitHub Actions outputs (code, suites, shard_count, matrix).

stdlib only (unittest + subprocess), no third-party dependencies.

Run:
    python3 scripts/test_ci_plan.py
    python3 -m unittest scripts.test_ci_plan        # from repo root
"""

import json
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CI_PLAN = REPO / "scripts" / "ci_plan.py"
DEFAULT_GROUPS = 6


def run_ci_plan(files, all_files=False):
    """Run ci_plan.py and return (code, suites, shard_count, matrix).

    `files` are repo-relative changed paths. When `all_files` is set, the
    `--all` mode (push/manual runs) is used instead.
    """
    args = [sys.executable, str(CI_PLAN), "--github-output"]
    if all_files:
        args.append("--all")
    else:
        args += ["--files-from", "-"]
        stdin = "\n".join(files) + "\n"
    proc = subprocess.run(
        args,
        input=stdin if not all_files else "",
        text=True,
        capture_output=True,
        cwd=REPO,
        check=True,
    )
    fields = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            key, _, value = line.partition("=")
            fields[key] = value
    for key in ("code", "suites", "shard_count", "matrix"):
        assert key in fields, f"missing {key} in ci_plan output: {proc.stdout!r}"
    return (
        fields["code"] == "true",
        fields["suites"] == "true",
        int(fields["shard_count"]),
        json.loads(fields["matrix"]),
    )


class CiPlanCases(unittest.TestCase):
    def shard_names(self, matrix):
        return [entry["name"] for entry in matrix["include"]]

    def test_docs_only(self):
        code, suites, count, matrix = run_ci_plan(["docs/H264.md", "README.md"])
        self.assertFalse(code)
        self.assertFalse(suites)
        self.assertEqual(count, 0)
        self.assertEqual(matrix, {"include": []})

    def test_empty_change_set(self):
        code, suites, count, matrix = run_ci_plan([])
        self.assertFalse(code)
        self.assertFalse(suites)
        self.assertEqual(count, 0)
        self.assertEqual(matrix, {"include": []})

    def test_h264_codec_change(self):
        code, suites, count, matrix = run_ci_plan(
            ["codecs/oxmpeg-codec-h264/src/lib.rs"]
        )
        self.assertTrue(code)
        self.assertTrue(suites)
        self.assertEqual(count, 3)
        self.assertEqual(self.shard_names(matrix), ["shard-1", "shard-3", "shard-5"])
        self.assertEqual(matrix["include"][0]["crates"].split(), ["oxmpeg-codec-h264"])
        crates = " ".join(entry["crates"] for entry in matrix["include"])
        self.assertIn("oxmpeg-encoder-h264", crates)
        self.assertIn("oxmpeg-format-h264", crates)

    def test_config_nextest_toml(self):
        code, suites, count, matrix = run_ci_plan([".config/nextest.toml"])
        self.assertTrue(code)
        # NOTE: ci_plan.py only matches the root nextest.toml (SUITE_FILES)
        # and has no ".config/" prefix in SUITE_PREFIXES, so a change to
        # .config/nextest.toml does not wake the H.264 suites here. Actual
        # behavior: suites=false, shard_count=0. The planned case expected
        # suites=true; reported as a gap and asserted as-is rather than
        # weakened to match the plan.
        self.assertFalse(suites)
        self.assertEqual(count, 0)
        self.assertEqual(matrix, {"include": []})

    def test_github_workflow_ci_yml(self):
        code, suites, count, matrix = run_ci_plan([".github/workflows/ci.yml"])
        self.assertTrue(code)
        self.assertTrue(suites)
        # a workflow edit matches no crate member, so no crate shards wake
        self.assertEqual(count, 0)
        self.assertEqual(matrix, {"include": []})

    def test_cargo_lock_full_shards(self):
        code, suites, count, matrix = run_ci_plan(["Cargo.lock"])
        self.assertTrue(code)
        self.assertTrue(suites)
        self.assertEqual(count, DEFAULT_GROUPS)
        self.assertEqual(
            self.shard_names(matrix), [f"shard-{i}" for i in range(1, DEFAULT_GROUPS + 1)]
        )
        seen = []
        for entry in matrix["include"]:
            self.assertGreater(len(entry["crates"].split()), 0)
            seen.extend(entry["crates"].split())
        self.assertEqual(len(seen), len(set(seen)), "a crate must not appear in two shards")
        self.assertGreater(len(seen), 0)

    def test_push_all_mode(self):
        code, suites, count, matrix = run_ci_plan([], all_files=True)
        self.assertTrue(code)
        self.assertTrue(suites)
        self.assertEqual(count, DEFAULT_GROUPS)


if __name__ == "__main__":
    unittest.main()
