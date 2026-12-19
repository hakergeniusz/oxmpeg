#!/usr/bin/env bash
# Isolated environment for one parallel subagent.
#
# Usage:  source scripts/agent_env.sh <agent-id>
#         source scripts/agent_env.sh 7   # OXMPEG_AGENT_ID=7, branch agent/7
#
# Cargo target dirs live on the remote build cache (local disk is limited:
# /home is ~96% full), one subdir per worktree. Cargo fingerprints by mtime, so
# sharing a single target dir between worktrees lets a rebuild silently reuse
# another worktree's stale rlibs; isolating by worktree removes that race.
# TMPDIR and snapshot dirs are per-agent so fixed filenames in FATE tests and
# non-atomic snapshot writers cannot collide across processes.
#
# A suite run must never measure whatever binary happens to be there "now":
# suite_runner/conformance_full/regression_check pin their binaries under
# TMPDIR first (scripts/oxmpeg_utils.py), recording the path and MD5 in the log.
# Rebuilds take /var/cache/zstd5/.build-slot.lock at nice 19 / idle io, so
# concurrent agents stay serialized.

if [ -z "${1:-}" ] && [ -z "${OXMPEG_AGENT_ID:-}" ]; then
    echo "usage: source scripts/agent_env.sh <agent-id>" >&2
    return 1 2>/dev/null || exit 1
fi

export OXMPEG_AGENT_ID="${1:-$OXMPEG_AGENT_ID}"
export OXMPEG_AGENT_BRANCH="agent/$OXMPEG_AGENT_ID"

# One Cargo target dir per worktree under the remote build cache, so a rebuild
# cannot pick up another worktree's stale artifacts (cargo fingerprints by
# mtime). The primary checkout keeps the long-lived shared "target-live"; every
# other directory gets agents-targets/<sanitized basename of $PWD>.
# Precedence: OXMPEG_TARGET_DIR > pre-set CARGO_TARGET_DIR > derived default.
_oxmpeg_default_target_dir() {
    local base
    if [ -d "$PWD/.git" ]; then
        printf '%s' "/mnt/remote-cache/rust-build-cache/wedeo/target-live"
        return
    fi
    base="$(basename "$PWD")"
    base="$(printf '%s' "$base" | LC_ALL=C tr -c 'A-Za-z0-9._-' '-')"
    if [ -z "$base" ]; then
        base="root"
    fi
    printf '%s' "/mnt/remote-cache/rust-build-cache/wedeo/agents-targets/$base"
}

export CARGO_TARGET_DIR="${OXMPEG_TARGET_DIR:-${CARGO_TARGET_DIR:-$(_oxmpeg_default_target_dir)}}"
mkdir -p "$CARGO_TARGET_DIR"
# Builds are serialized by the build slot; keep each build small so the box stays usable.
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"

# Disk guard: stop new agent work before the filesystem gets critically full.
# A past swarm hit 2 GB free and needed an emergency `cargo clean`.
FREE_KB="$(df -P / | awk 'NR==2 {print $4}')"
if [ "${FREE_KB:-0}" -lt 3145728 ]; then
    echo "ERROR: less than 3 GB free ($FREE_KB KB). Stop builds and clean the target dir." >&2
    return 1 2>/dev/null || exit 1
fi

# Per-agent scratch. std::env::temp_dir() honours TMPDIR, so Rust FATE tests
# with fixed filenames (asynth-44100-2.wav etc.) stay isolated.
# Scratch must live on the persistent disk, never on tmpfs: YUV dumps and trace
# logs from conformance runs routinely exceed 100 MB and have filled /tmp.
export TMPDIR="/var/cache/zstd5/agent-scratch/oxmpeg-agent-$OXMPEG_AGENT_ID/tmp"
export OXMPEG_SNAPSHOT_DIR="/var/cache/zstd5/snapshots/oxmpeg/agent-$OXMPEG_AGENT_ID"
mkdir -p "$TMPDIR" "$OXMPEG_SNAPSHOT_DIR"

# Shared, read-only conformance assets. Fetched once by the assets agent.
export FATE_SUITE="${FATE_SUITE:-/var/cache/zstd5/wedeo-ref/fate-suite}"
export JVT_VECTORS="${JVT_VECTORS:-/var/cache/zstd5/wedeo-ref/jvt-vectors}"

if [ "${OXMPEG_AGENT_QUIET:-0}" != "1" ]; then
    echo "agent=$OXMPEG_AGENT_ID branch=$OXMPEG_AGENT_BRANCH"
    echo "CARGO_TARGET_DIR=$CARGO_TARGET_DIR"
    echo "TMPDIR=$TMPDIR"
    echo "snapshots=$OXMPEG_SNAPSHOT_DIR"
    echo "FATE_SUITE=$FATE_SUITE"
fi
