#!/bin/bash
# Drop cache entries for deleted paths and delete unreferenced zstd5 blobs.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
exec nice -n 19 ionice -c 3 python3 "$ROOT/scripts/cache.py" gc "$@"
