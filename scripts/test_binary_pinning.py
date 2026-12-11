#!/usr/bin/env python3
"""Self-test for per-run binary pinning and the locked auto-rebuild.

Run: python3 scripts/test_binary_pinning.py -v

Proves:
  - the log header records the pinned path and MD5 of every binary,
  - a pinned binary swapped or removed mid-run is detected at the end,
  - swapping the shared source binary does not affect the pinned copy,
  - explicit $OXMPEG_FRAMECRC_BIN/$OXMPEG_FFMPEG_BIN overrides still win,
  - a stale-binary rebuild runs while holding the shared build lock, with
    nice/ionice, and does not run twice when the binary is already fresh.
"""

import contextlib
import hashlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oxmpeg_utils
from oxmpeg_utils import (
    PinningError,
    find_ffmpeg_binary,
    find_oxmpeg_binary,
    pin_run_binaries,
    shared_build_lock,
)


def _write_fake(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    path.chmod(0o755)


class BinaryPinningTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="pin-selftest-")
        self.tmp = Path(self._tmp.name)
        self.ox_src = self.tmp / "shared" / "oxmpeg-framecrc"
        self.ff_src = self.tmp / "shared" / "ffmpeg_g"
        _write_fake(self.ox_src, b"oxmpeg-binary-v1")
        _write_fake(self.ff_src, b"ffmpeg-reference-v1")
        self.pin_root = self.tmp / "pins"
        self.lock_path = self.tmp / "build.lock"
        self._env = mock.patch.dict(os.environ, {
            "OXMPEG_FRAMECRC_BIN": str(self.ox_src),
            "OXMPEG_FFMPEG_BIN": str(self.ff_src),
            "OXMPEG_BUILD_LOCK": str(self.lock_path),
        })
        self._env.start()

    def tearDown(self):
        self._env.stop()
        self._tmp.cleanup()

    def _pin(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            pins = pin_run_binaries(need_ffmpeg=True, pin_root=self.pin_root)
        return pins, buf.getvalue()

    def test_log_header_contains_pinned_path_and_md5(self):
        pins, log = self._pin()
        for label, src in (("oxmpeg-framecrc", self.ox_src), ("ffmpeg", self.ff_src)):
            md5 = hashlib.md5(src.read_bytes()).hexdigest()
            self.assertIn(f"[pin] {label}:", log)
            self.assertIn(md5, log)
        self.assertNotEqual(pins.oxmpeg.path, self.ox_src)
        self.assertEqual(hashlib.md5(pins.oxmpeg.path.read_bytes()).hexdigest(),
                         pins.oxmpeg.md5)

    def test_swapped_pinned_binary_is_detected(self):
        pins, _ = self._pin()
        pins.oxmpeg.path.write_bytes(b"a different decoder")
        with self.assertRaises(PinningError) as ctx:
            pins.finish()
        self.assertIn("changed mid-run", str(ctx.exception))

    def test_disappeared_pinned_binary_is_detected(self):
        pins, _ = self._pin()
        pins.ffmpeg.path.unlink()
        with self.assertRaises(PinningError):
            pins.finish()

    def test_source_swap_does_not_affect_pinned_copy(self):
        pins, _ = self._pin()
        before = pins.oxmpeg.path.read_bytes()
        self.ox_src.write_bytes(b"rebuilt by a concurrent agent")
        self.assertEqual(pins.oxmpeg.path.read_bytes(), before)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            pins.finish()  # must not raise: the pinned copy is intact
        self.assertIn("replaced during the run", buf.getvalue())

    def test_explicit_binary_env_overrides(self):
        self.assertEqual(find_oxmpeg_binary(), self.ox_src.resolve())
        self.assertEqual(find_ffmpeg_binary(), self.ff_src.resolve())

    def test_missing_override_errors(self):
        os.environ["OXMPEG_FRAMECRC_BIN"] = str(self.tmp / "nope")
        with self.assertRaises(SystemExit):
            find_oxmpeg_binary()

    def test_shared_lock_is_reentrant_within_process(self):
        with shared_build_lock():
            with shared_build_lock():  # must not deadlock against ourselves
                self.assertIsNotNone(
                    oxmpeg_utils._lock_fd_held_here(self.lock_path)
                )

    def test_stale_rebuild_runs_under_lock_at_low_priority(self):
        del os.environ["OXMPEG_FRAMECRC_BIN"]
        target = self.tmp / "target"
        candidate = target / "release" / "oxmpeg-framecrc"
        _write_fake(candidate, b"stale-binary")
        os.environ["CARGO_TARGET_DIR"] = str(target)

        calls = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            # The rebuild must happen while the shared build lock is held.
            self.assertIsNotNone(
                oxmpeg_utils._lock_fd_held_here(self.lock_path),
                "cargo ran without the shared build lock",
            )
            if oxmpeg_utils.shutil.which("nice"):
                self.assertIn("nice", cmd[:2])
            _write_fake(candidate, b"fresh-binary")
            return mock.Mock(returncode=0, stderr="")

        with mock.patch.object(oxmpeg_utils, "newest_source_mtime",
                               return_value=float("inf")), \
                mock.patch.object(oxmpeg_utils.subprocess, "run", side_effect=fake_run):
            found = find_oxmpeg_binary()

        self.assertEqual(found, candidate.resolve())
        self.assertEqual(len(calls), 1)
        self.assertIn("--release", calls[0])

    def test_fresh_binary_is_not_rebuilt(self):
        del os.environ["OXMPEG_FRAMECRC_BIN"]
        target = self.tmp / "target"
        candidate = target / "release" / "oxmpeg-framecrc"
        _write_fake(candidate, b"fresh-binary")
        os.environ["CARGO_TARGET_DIR"] = str(target)

        with mock.patch.object(oxmpeg_utils, "newest_source_mtime", return_value=0.0), \
                mock.patch.object(oxmpeg_utils.subprocess, "run") as run:
            found = find_oxmpeg_binary()

        self.assertEqual(found, candidate.resolve())
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
