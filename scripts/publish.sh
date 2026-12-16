#!/usr/bin/env bash
# Publish all oxmpeg workspace crates to crates.io in topological order.
#
# Usage:
#   ./scripts/publish.sh          # dry-run (default)
#   ./scripts/publish.sh --execute # actually publish
#
# Each crate must wait for the crates.io index to propagate before the next
# dependent crate can be published. The script sleeps between publishes.
#
# Excluded from publishing:
#   - oxmpeg-rav1d: depends on rav1d via git (unreleased aarch64 NEON fixes)
#   - oxmpeg-cli, oxmpeg-play: binary crates
#   - oxmpeg-fate: test harness
set -euo pipefail

DRY_RUN=true
if [[ "${1:-}" == "--execute" ]]; then
    DRY_RUN=false
fi

# Topological publish order — each crate's deps must already be on crates.io.
CRATES=(
    oxmpeg-core
    oxmpeg-codec
    oxmpeg-format
    oxmpeg-filter
    oxmpeg-resample
    oxmpeg-scale
    oxmpeg-codec-pcm
    oxmpeg-codec-h264
    oxmpeg-format-wav
    oxmpeg-format-h264
    oxmpeg-format-mp4
    oxmpeg-symphonia
    oxmpeg-codec-png
    oxmpeg-format-png
    oxmpeg
)

DELAY=30  # seconds between publishes for index propagation

for crate in "${CRATES[@]}"; do
    echo "=== $crate ==="
    if $DRY_RUN; then
        echo "  [dry-run] would publish $crate"
    else
        cargo publish -p "$crate"
        if [[ "$crate" != "oxmpeg" ]]; then
            echo "  waiting ${DELAY}s for crates.io index..."
            sleep "$DELAY"
        fi
    fi
    echo
done

if $DRY_RUN; then
    echo "Dry run complete. Pass --execute to publish for real."
else
    echo "All crates published!"
fi
