#!/bin/bash
# Pack changed oxmpeg build artifacts into the zstd5 cache on the sshfs mount.
# Never run while cargo is active.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
exec nice -n 19 ionice -c 3 python3 "$ROOT/scripts/cache.py" pack
