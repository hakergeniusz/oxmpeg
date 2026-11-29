#!/bin/bash
# Fail if agent scratch has leaked onto tmpfs. Run after any subagent work.
set -uo pipefail
BIG="$(fd -t f -S +50M -E '.mount_*' /tmp/ai-agent 2>/dev/null | head -20)"
if [ -n "$BIG" ]; then
    echo "ERROR: large files under /tmp/ai-agent (move to /var/cache/zstd5):" >&2
    echo "$BIG" >&2
    exit 1
fi
USED="$(df -P /tmp | awk 'NR==2 {print $5}' | tr -d '%')"
if [ "${USED:-0}" -gt 50 ]; then
    echo "ERROR: /tmp is ${USED}% full; clean agent scratch" >&2
    exit 1
fi
echo "tmp OK: /tmp ${USED}% used, no files >50 MB under /tmp/ai-agent"
