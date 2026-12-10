#!/bin/bash
# Regenerate the AAC-LC parity fixtures.
#
# The ADTS streams are produced by the system FFmpeg's native AAC encoder; the
# reference PCM is decoded by a locally built FFmpeg 8.0 (`ffsrc/ffmpeg_g`) from
# the pinned source tree and dumped as raw interleaved f32le.  Tests compare
# with a 1e-6 tolerance, so only the reference build's float rounding differs.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p tests/fixtures
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python3 - "$work/src.wav" <<'PY'
import math, struct, sys
sr, dur = 44100, 0.12
n = int(sr * dur)
data = bytearray()
for i in range(n):
    t = i / sr
    l = 0.5 * math.sin(2 * math.pi * 440 * t) + 0.1 * math.sin(2 * math.pi * 1234 * t)
    r = 0.45 * math.sin(2 * math.pi * 660 * t) + 0.08 * math.sin(2 * math.pi * 300 * t)
    data += struct.pack('<hh', int(l * 32767), int(r * 32767))
hdr = b'RIFF' + struct.pack('<I', 36 + len(data)) + b'WAVEfmt ' + struct.pack('<IHHIIHH', 16, 1, 2, sr, sr * 4, 4, 16) + b'data' + struct.pack('<I', len(data))
open(sys.argv[1], 'wb').write(hdr + data)
PY
for ch in 1 2; do
    name=$([ "$ch" = 1 ] && echo mono || echo stereo)
    /usr/bin/ffmpeg -hide_banner -loglevel error -y -i "$work/src.wav" -ac $ch -c:a aac -b:a $((ch * 96))k -f adts "$work/$name.aac"
    ffmpeg_g=${FFMPEG_G:-/var/cache/zstd5/aac1/ffsrc/ffmpeg_g}
    "$ffmpeg_g" -hide_banner -loglevel error -y -i "$work/$name.aac" -c:a pcm_f32le -f wav "$work/$name.wav"
    python3 - "$work/$name.wav" "tests/fixtures/aac_lc_${name}.f32" <<'PY'
import struct, sys
d = open(sys.argv[1], 'rb').read()
i = d.find(b'data')
n = struct.unpack('<I', d[i+4:i+8])[0]
open(sys.argv[2], 'wb').write(d[i+8:i+8+n])
PY
    cp "$work/$name.aac" "tests/fixtures/aac_lc_${name}.aac"
done
ls -l tests/fixtures