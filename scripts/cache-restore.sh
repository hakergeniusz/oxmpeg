#!/bin/bash
# Restore oxmpeg build artifacts from the zstd5 cache into the local live target.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
exec nice -n 19 ionice -c 3 python3 "$ROOT/scripts/cache.py" restore "$@"
