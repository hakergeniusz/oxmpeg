#!/usr/bin/env python3
"""Shared utilities for oxmpeg comparison and conformance scripts.

Provides binary discovery, YUV decode, framecrc execution, and video info
extraction. Lean subset of the full debug library — only what tracked
scripts need.

Not intended to be run directly — import from other scripts:
    from oxmpeg_utils import find_oxmpeg_binary, decode_yuv, run_framecrc
"""

import atexit
import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path


# ── Shared build lock ────────────────────────────────────────────────────────
#
# All agents on this machine serialize heavy cargo builds through one flock
# file (scripts/agent_env.sh, AGENTS.md). Anything that can rebuild a shared
# binary must take the same lock, or it competes with another agent's build for
# CPU/RAM and silently replaces the binary that build is measuring.

try:
    import fcntl
except ImportError:  # non-POSIX platform: no flock, nothing to serialize against
    fcntl = None


class PinningError(RuntimeError):
    """A pinned binary disappeared or changed while a run was using it."""


def _shared_build_lock_path() -> Path:
    override = os.environ.get("OXMPEG_BUILD_LOCK")
    if override:
        return Path(override)
    shared = Path("/var/cache/zstd5/.build-slot.lock")
    if shared.parent.is_dir():
        return shared
    return Path(tempfile.gettempdir()) / "oxmpeg-build.lock"


def _lock_fd_held_here(lock_path: Path) -> int | None:
    """Return an inherited/open fd for lock_path, if this process has one.

    Running the runner under `flock <lock> ...` leaves the lock fd inherited;
    opening the same file again and calling flock() would deadlock against
    ourselves (flock locks belong to the open file description).
    """
    fd_dir = Path("/proc/self/fd")
    if not fd_dir.is_dir():
        return None
    for entry in fd_dir.iterdir():
        try:
            if os.path.samefile(entry, lock_path):
                return int(entry.name)
        except (OSError, ValueError):
            continue
    return None


@contextlib.contextmanager
def shared_build_lock(timeout: float | None = None):
    """Hold the machine-wide build slot lock (skipped if already held here)."""
    if timeout is None:
        timeout = float(os.environ.get("OXMPEG_LOCK_TIMEOUT", "1800"))
    lock_path = _shared_build_lock_path()
    if fcntl is None or _lock_fd_held_here(lock_path) is not None:
        yield lock_path
        return

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        deadline = time.monotonic() + timeout
        announced = False
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if not announced:
                    print(f"[pin] waiting for shared build lock {lock_path} ...",
                          file=sys.stderr, flush=True)
                    announced = True
                if time.monotonic() >= deadline:
                    raise PinningError(
                        f"timed out after {timeout:.0f}s waiting for {lock_path}; "
                        "another agent is building. Retry when it finishes."
                    ) from None
                time.sleep(0.5)
        try:
            yield lock_path
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


# ── Binary Discovery ─────────────────────────────────────────────────────────

def _source_dirs() -> list[Path]:
    """All Rust source dirs in the workspace, discovered at call time.

    The old hardcoded list only covered H.264, so agents editing VP9, filters,
    formats or adapters silently tested a stale oxmpeg-framecrc binary.
    """
    dirs = [Path("tests/fate/src")]
    for parent in ("crates", "codecs", "formats", "adapters", "bins", "filters"):
        dirs.extend(sorted(Path(parent).glob("*/src")))
    return dirs


def target_root() -> Path:
    """Cargo target dir, honouring the shared CARGO_TARGET_DIR from agent_env.sh."""
    return Path(os.environ.get("CARGO_TARGET_DIR", "target"))


def atomic_write_text(path: Path, content: str) -> None:
    """Write a snapshot without a torn file if two processes save at once."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(content)
    os.replace(tmp, path)


def newest_source_mtime(extra_dirs: list[Path] | None = None) -> float:
    """Get the newest mtime across all relevant Rust source directories."""
    dirs = _source_dirs()
    if extra_dirs:
        dirs.extend(extra_dirs)
    mtimes = []
    for d in dirs:
        if d.exists():
            mtimes.extend(f.stat().st_mtime for f in d.rglob("*.rs"))
    return max(mtimes, default=0)


def find_ffmpeg_binary() -> Path:
    """Find an FFmpeg binary: explicit override, local build, then system PATH.

    Search order:
      0. $OXMPEG_FFMPEG_BIN or $REF_FFMPEG (explicit path wins)
      1. FFmpeg/ffmpeg_g  (local debug build — best for reproducibility)
      2. FFmpeg/ffmpeg     (local release build)
      3. System PATH       (CI / contributor machines)

    Exits with an actionable error message if not found.
    """
    for var in ("OXMPEG_FFMPEG_BIN", "REF_FFMPEG"):
        override = os.environ.get(var)
        if override:
            p = Path(override).expanduser()
            if not p.is_file():
                print(f"Error: {var} points to a missing file: {p}", file=sys.stderr)
                sys.exit(1)
            return p.resolve()
    candidates = [
        Path("FFmpeg/ffmpeg_g"),
        Path("FFmpeg/ffmpeg"),
    ]
    for c in candidates:
        if c.exists():
            return c.resolve()
    # Fall back to system ffmpeg (e.g. CI runners, contributor machines)
    system = shutil.which("ffmpeg")
    if system:
        return Path(system)
    print(
        "Error: FFmpeg not found (checked FFmpeg/ffmpeg_g, FFmpeg/ffmpeg, PATH)\n"
        "Install system ffmpeg or build locally:\n"
        "  cd FFmpeg && ./configure --disable-optimizations "
        "--enable-debug=3 --disable-stripping --disable-asm && make ffmpeg",
        file=sys.stderr,
    )
    sys.exit(1)


def _low_priority_prefix() -> list[str]:
    """nice/ionice prefix so a rebuild never starves the interactive session."""
    prefix: list[str] = []
    if shutil.which("ionice"):
        prefix = ["ionice", "-c", "3"]
    if shutil.which("nice"):
        prefix = ["nice", "-n", "19"] + prefix
    return prefix


def _build_oxmpeg_framecrc(profile: str, features: list[str] | None, lock_path: Path) -> None:
    """Build oxmpeg-framecrc at low priority; caller holds the build lock."""
    cmd = ["cargo", "build"]
    if profile == "release":
        cmd.append("--release")
    cmd += ["--bin", "oxmpeg-framecrc", "-p", "oxmpeg-fate"]
    if features:
        cmd += ["--features", ",".join(features)]
    print(
        f"[pin] building {profile} oxmpeg-framecrc under {lock_path} "
        f"(nice 19, idle io)...",
        file=sys.stderr,
    )
    result = subprocess.run(_low_priority_prefix() + cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Build failed:\n{result.stderr[-500:]}", file=sys.stderr)
        sys.exit(1)


def find_oxmpeg_binary(
    prefer_debug: bool = False,
    auto_rebuild: bool = True,
    features: list[str] | None = None,
) -> Path:
    """Find the oxmpeg-framecrc binary, optionally rebuilding if stale.

    An explicit $OXMPEG_FRAMECRC_BIN wins over discovery and never rebuilds.
    A stale binary is rebuilt only while holding the shared build lock, at
    nice 19 / idle io: other agents may be measuring the same target dir, and
    an unsynchronized rebuild both competes with their builds and swaps the
    binary out from under their runs.

    Args:
        prefer_debug: If True, check debug before release (for tracing builds).
        auto_rebuild: If True, rebuild when source is newer than binary.
        features: Extra cargo features (e.g., ["tracing"]).

    Returns:
        Resolved Path to the binary.

    Exits with an error message if the binary is not found and cannot be built.
    """
    override = os.environ.get("OXMPEG_FRAMECRC_BIN")
    if override:
        p = Path(override).expanduser()
        if not p.is_file():
            print(f"Error: OXMPEG_FRAMECRC_BIN points to a missing file: {p}",
                  file=sys.stderr)
            sys.exit(1)
        return p.resolve()

    profiles = ["debug", "release"] if prefer_debug else ["release", "debug"]

    for profile in profiles:
        candidate = target_root() / profile / "oxmpeg-framecrc"
        if candidate.exists():
            if auto_rebuild and newest_source_mtime() > candidate.stat().st_mtime:
                print(f"Rebuilding {profile} (source newer)...", file=sys.stderr)
                with shared_build_lock() as lock_path:
                    # Another agent may have rebuilt while we waited.
                    stale = (
                        not candidate.exists()
                        or newest_source_mtime() > candidate.stat().st_mtime
                    )
                    if stale:
                        _build_oxmpeg_framecrc(profile, features, lock_path)
            if candidate.exists():
                return candidate.resolve()

    # No binary exists — try building
    profile = "debug" if prefer_debug else "release"
    print(f"Building {profile} oxmpeg-framecrc...", file=sys.stderr)
    candidate = target_root() / profile / "oxmpeg-framecrc"
    with shared_build_lock() as lock_path:
        if not candidate.exists():  # another agent may have built it while we waited
            _build_oxmpeg_framecrc(profile, features, lock_path)
    if not candidate.exists():
        print(
            f"Error: oxmpeg-framecrc not found and build failed.\n"
            f"Run: cargo build --bin oxmpeg-framecrc -p oxmpeg-fate",
            file=sys.stderr,
        )
        sys.exit(1)
    return candidate.resolve()


# ── Binary Pinning ──────────────────────────────────────────────────────────
#
# Several agents share one Cargo target dir, so the oxmpeg-framecrc a suite
# starts with can be rebuilt and replaced underneath it by a concurrent build;
# a run then reports numbers for a binary it never used. Each run therefore
# pins what it measures with: under the shared build lock the binary is copied
# to a per-run path, its MD5 is recorded in the log header, every vector runs
# against that copy, and the copy is re-hashed at the end of the run.


@dataclass(frozen=True)
class PinnedBinary:
    label: str
    source: Path
    path: Path
    md5: str


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _default_pin_root() -> Path:
    override = os.environ.get("OXMPEG_PIN_DIR")
    if override:
        return Path(override)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return Path(tempfile.mkdtemp(prefix=f"oxmpeg-pin-{os.getpid()}-{stamp}-"))


def pin_binary(source: Path, label: str, pin_root: Path) -> PinnedBinary:
    """Copy source into pin_root under a content-addressed name and hash both."""
    source = Path(source)
    if not source.is_file():
        raise PinningError(f"cannot pin {label}: binary not found at {source}")
    md5 = md5_file(source)
    pin_root.mkdir(parents=True, exist_ok=True)
    dest = pin_root / f"{label}-{md5[:12]}"
    if not (dest.is_file() and md5_file(dest) == md5):
        tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
        shutil.copyfile(source, tmp)
        os.chmod(tmp, 0o755)
        os.replace(tmp, dest)
    if md5_file(dest) != md5:
        raise PinningError(f"pinned copy of {label} does not match {source}")
    return PinnedBinary(label=label, source=source, path=dest, md5=md5)


class PinnedSet:
    """Binaries pinned for one run, with start/end integrity checks."""

    def __init__(self, oxmpeg: PinnedBinary | None = None,
                 ffmpeg: PinnedBinary | None = None, pin_root: Path | None = None):
        self.oxmpeg = oxmpeg
        self.ffmpeg = ffmpeg
        self.pin_root = pin_root

    def __enter__(self) -> "PinnedSet":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        try:
            self.finish()
        except PinningError as e:
            if exc_type is None:
                print(f"[pin] ABORT: measurement invalid - {e}", file=sys.stderr)
                raise SystemExit(3) from None
            print(f"[pin] ERROR: pinned binary integrity check failed: {e}",
                  file=sys.stderr)
        return False

    def binaries(self) -> list[PinnedBinary]:
        return [b for b in (self.oxmpeg, self.ffmpeg) if b is not None]

    def header_lines(self) -> list[str]:
        return [
            f"[pin] {b.label}: {b.path} md5={b.md5} (source: {b.source})"
            for b in self.binaries()
        ]

    def problems(self) -> list[str]:
        out = []
        for b in self.binaries():
            if not b.path.is_file():
                out.append(f"pinned {b.label} disappeared: {b.path}")
                continue
            now = md5_file(b.path)
            if now != b.md5:
                out.append(f"pinned {b.label} changed mid-run: {b.path} "
                           f"md5 {b.md5} -> {now}")
        return out

    def source_notes(self) -> list[str]:
        notes = []
        for b in self.binaries():
            if not b.source.is_file():
                notes.append(f"source {b.label} disappeared during the run "
                             f"({b.source}); the pinned copy was used")
            elif (now := md5_file(b.source)) != b.md5:
                notes.append(f"source {b.label} was replaced during the run "
                             f"({b.source} md5 {b.md5} -> {now}); the pinned copy was used")
        return notes

    def finish(self) -> None:
        """Print the pinned path + md5 summary and verify the copies."""
        for line in self.header_lines():
            print(line)
        for note in self.source_notes():
            print(f"[pin] note: {note}")
        problems = self.problems()
        if problems:
            for problem in problems:
                print(f"[pin] ERROR: {problem}", file=sys.stderr)
            raise PinningError("; ".join(problems))


def _write_pin_manifest(pins: PinnedSet) -> None:
    if pins.pin_root is None:
        return
    manifest = {
        b.label: {"source": str(b.source), "pinned": str(b.path), "md5": b.md5}
        for b in pins.binaries()
    }
    try:
        pins.pin_root.mkdir(parents=True, exist_ok=True)
        (pins.pin_root / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )
    except OSError as e:
        print(f"[pin] WARNING: could not write pin manifest: {e}", file=sys.stderr)


def pin_run_binaries(
    need_oxmpeg: bool = True,
    need_ffmpeg: bool = False,
    pin_root: Path | None = None,
    oxmpeg_bin: Path | None = None,
    ffmpeg_bin: Path | None = None,
    prefer_debug: bool = False,
    auto_rebuild: bool = True,
    features: list[str] | None = None,
) -> PinnedSet:
    """Pin the binaries for one run and return the set to measure with.

    Locating (and, if stale, rebuilding) the oxmpeg binary happens under the
    shared build lock, so the copy is never taken from a binary that another
    agent is halfway through replacing. Explicit *_bin arguments (or their
    environment overrides) win over discovery.
    """
    root = pin_root if pin_root is not None else _default_pin_root()
    oxmpeg = ffmpeg = None
    with shared_build_lock():
        if need_oxmpeg:
            src = oxmpeg_bin if oxmpeg_bin is not None else find_oxmpeg_binary(
                prefer_debug=prefer_debug,
                auto_rebuild=auto_rebuild,
                features=features,
            )
            oxmpeg = pin_binary(src, "oxmpeg-framecrc", root)
        if need_ffmpeg:
            src = ffmpeg_bin if ffmpeg_bin is not None else find_ffmpeg_binary()
            ffmpeg = pin_binary(src, "ffmpeg", root)

    pins = PinnedSet(oxmpeg=oxmpeg, ffmpeg=ffmpeg, pin_root=root)
    for line in pins.header_lines():
        print(line)
    _write_pin_manifest(pins)

    # Auto-created pin dirs are scratch; explicit OXMPEG_PIN_DIR is kept as evidence.
    if pin_root is None and not os.environ.get("OXMPEG_PIN_DIR"):
        atexit.register(shutil.rmtree, root, ignore_errors=True)
    return pins


# ── Large Temp Artifacts ─────────────────────────────────────────────────────
#
# Raw YUV decodes are hundreds of MB per vector. Large temp artifacts therefore
# resolve their own directory: an explicit OXMPEG_TMP_DIR wins, then the shared
# scratch on the remote build cache, then TMPDIR, then the system temp. The CIFS
# build cache can stall with "Host is down" and hang a decode for minutes, but
# the owner decided (2026-12-20) to keep temp caches there to spare local SSD
# writes; fall back with TMPDIR=/var/cache/zstd5/tmp (or OXMPEG_TMP_DIR) if the
# mount stalls.

SHARED_TMP_DIR = Path("/mnt/remote-cache/rust-build-cache/wedeo/tmp")


def large_temp_dir() -> Path:
    """Directory for large temporary artifacts (raw YUV dumps and friends).

    Resolution order:
      1. $OXMPEG_TMP_DIR - explicit override
      2. SHARED_TMP_DIR  - shared scratch on the remote build cache, if present
      3. $TMPDIR
      4. the system temp dir
    """
    override = os.environ.get("OXMPEG_TMP_DIR")
    if override:
        return Path(override)
    if SHARED_TMP_DIR.is_dir() and os.access(SHARED_TMP_DIR, os.W_OK):
        return SHARED_TMP_DIR
    tmpdir = os.environ.get("TMPDIR")
    if tmpdir:
        return Path(tmpdir)
    return Path(tempfile.gettempdir())


def new_temp_path(suffix: str = "") -> Path:
    """Create a unique empty temp file under large_temp_dir() and return its path."""
    directory = large_temp_dir()
    directory.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(suffix=suffix, dir=directory)
    os.close(fd)
    return Path(name)


# ── YUV Decode & Dimensions ──────────────────────────────────────────────────


@dataclass
class FrameInfo:
    """Video frame metadata extracted from oxmpeg-framecrc header."""

    width: int
    height: int
    frame_count: int
    mb_w: int = 0
    mb_h: int = 0

    def __post_init__(self):
        if self.mb_w == 0:
            self.mb_w = (self.width + 15) // 16
        if self.mb_h == 0:
            self.mb_h = (self.height + 15) // 16


def get_video_info(
    input_path: str | Path,
    oxmpeg_bin: str | Path | None = None,
    no_deblock: bool = True,
) -> FrameInfo:
    """Extract video dimensions and frame count from oxmpeg-framecrc output.

    Args:
        input_path: Path to the H.264 file.
        oxmpeg_bin: Path to oxmpeg-framecrc binary (auto-found if None).
        no_deblock: If True, disable deblocking.
    """
    if oxmpeg_bin is None:
        oxmpeg_bin = find_oxmpeg_binary()
    env = {**os.environ}
    if no_deblock:
        env["OXMPEG_NO_DEBLOCK"] = "1"

    result = subprocess.run(
        [str(oxmpeg_bin), str(input_path)],
        capture_output=True,
        env=env,
    )
    lines = result.stdout.decode().splitlines()

    width = height = 0
    frame_count = 0
    for line in lines:
        if line.startswith("#dimensions"):
            parts = line.split(":")[-1].strip().split("x")
            width, height = int(parts[0]), int(parts[1])
        elif not line.startswith("#") and line.strip():
            frame_count += 1

    if width == 0 or height == 0:
        raise ValueError("No #dimensions line found in framecrc output")

    return FrameInfo(width=width, height=height, frame_count=frame_count)


def decode_yuv(
    input_path: str | Path,
    tool: str,
    no_deblock: bool = True,
    oxmpeg_bin: str | Path | None = None,
    extra_ffmpeg_args: list[str] | None = None,
    ffmpeg_bin: str | Path | None = None,
) -> bytes:
    """Decode to raw YUV420p using the specified tool.

    Args:
        input_path: Path to the H.264 file.
        tool: "oxmpeg" or "ffmpeg".
        no_deblock: If True, disable deblocking.
        oxmpeg_bin: Path to oxmpeg binary (auto-found if None, ignored for ffmpeg).
        extra_ffmpeg_args: Extra args inserted before -i for ffmpeg.

    Returns:
        Raw YUV420p bytes.
    """
    yuv_path = new_temp_path(suffix=".yuv")
    try:
        if tool == "oxmpeg":
            if oxmpeg_bin is None:
                oxmpeg_bin = find_oxmpeg_binary()
            env = {**os.environ}
            if no_deblock:
                env["OXMPEG_NO_DEBLOCK"] = "1"
            subprocess.run(
                [str(oxmpeg_bin), str(input_path), "--raw-yuv", yuv_path],
                capture_output=True,
                env=env,
                check=True,
            )
        elif tool == "ffmpeg":
            cmd = [str(ffmpeg_bin) if ffmpeg_bin else "ffmpeg", "-y", "-bitexact"]
            if extra_ffmpeg_args:
                cmd += extra_ffmpeg_args
            if no_deblock:
                cmd += ["-skip_loop_filter", "all"]
            cmd += [
                "-i", str(input_path),
                "-pix_fmt", "yuv420p",
                "-f", "rawvideo",
                yuv_path,
            ]
            subprocess.run(cmd, capture_output=True, check=True)
        else:
            raise ValueError(f"Unknown tool: {tool!r} (expected 'oxmpeg' or 'ffmpeg')")
        return Path(yuv_path).read_bytes()
    finally:
        Path(yuv_path).unlink(missing_ok=True)


# ── Framecrc Execution ───────────────────────────────────────────────────────


def run_framecrc(
    cmd: list[str],
    env: dict[str, str] | None = None,
    timeout: int = 60,
) -> list[str]:
    """Run a framecrc command and return list of CRC strings.

    Handles timeout, non-zero exit, and non-UTF8 output.
    Skips comment lines (starting with #) and empty lines.

    Args:
        cmd: Command to run (e.g., [oxmpeg_bin, input_path] or ffmpeg args).
        env: Extra environment variables (merged with os.environ).
        timeout: Timeout in seconds.

    Returns:
        List of CRC strings (the 6th comma-separated field from each data line).
    """
    full_env = {**os.environ, **(env or {})}
    try:
        result = subprocess.run(
            cmd, capture_output=True, env=full_env, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        print(
            f"WARN: {' '.join(str(c) for c in cmd[:3])}... timed out after {timeout}s",
            file=sys.stderr,
        )
        return []
    if result.returncode != 0:
        print(
            f"WARN: {' '.join(str(c) for c in cmd[:3])}... exited with {result.returncode}",
            file=sys.stderr,
        )
    crcs = []
    for line in result.stdout.decode(errors="replace").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split(",")
        if len(parts) >= 6:
            crcs.append(parts[5].strip())
    return crcs
