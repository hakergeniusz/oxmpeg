#!/usr/bin/env python3
"""M1 validation for the native FLAC encoder (oxmpeg-encoder-flac).

For each generated case (sine/noise/silence/impulse, mono/stereo,
44.1/48 kHz, 16/24-bit) this script:

1. encodes raw PCM with the flac_encode example binary,
2. decodes the result with system ffmpeg and checks the PCM is
   bit-identical to the source (ffmpeg stderr must also be empty),
3. runs reference flac -t (validates frame CRCs and the STREAMINFO
   MD5) and compares the STREAMINFO MD5 against the source PCM,
4. encodes the same PCM with reference flac -5 and reports the
   size ratio (ours / reference).

Decoding with the oxmpeg FLAC decoder is covered by the crate's
cargo test roundtrip suite (same encoder packets).

Usage: validate_flac_enc.py <path-to-flac_encode-binary> [workdir]
"""
import hashlib
import math
import os
import struct
import subprocess
import sys
import tempfile


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def lcg_noise(n, seed):
    state = seed
    out = []
    for _ in range(n):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        out.append((state >> 16) - 32768)
    return out


def sine(n, freq, sr, amp):
    return [int(amp * math.sin(2 * math.pi * freq * i / sr)) for i in range(n)]


def gen(kind, n, channels, sr, bps):
    full = (1 << (bps - 1)) - 1
    if kind == "silence":
        per = [[0] * n for _ in range(channels)]
    elif kind == "sine":
        per = [sine(n, 440.0 * (ch + 1), sr, full * 0.8) for ch in range(channels)]
    elif kind == "noise":
        per = [lcg_noise(n, 0xC0FFEE + ch * 7919) for ch in range(channels)]
        if bps == 24:
            per = [[v << 8 for v in ch] for ch in per]
    elif kind == "impulse":
        per = [[0] * n for _ in range(channels)]
        for ch in range(channels):
            for i in range(0, n, 997):
                per[ch][i] = full if (i // 997 + ch) % 2 == 0 else -full - 1
            if n > 10:
                per[ch][5] = -full - 1
    else:
        raise ValueError(kind)
    out = []
    for i in range(n):
        for ch in range(channels):
            out.append(per[ch][i])
    return out


def pack(samples, bps):
    if bps == 16:
        return struct.pack(f"<{len(samples)}h", *samples)
    out = bytearray()
    for v in samples:
        out += (v & 0xFFFFFF).to_bytes(3, "little")
    return bytes(out)


def streaminfo_md5(flac_bytes):
    assert flac_bytes[:4] == b"fLaC", "missing fLaC marker"
    assert flac_bytes[4] & 0x7F == 0, "first block is not STREAMINFO"
    size = int.from_bytes(flac_bytes[5:8], "big")
    assert size == 34, size
    return flac_bytes[8 + 18:8 + 34]


CASES = [
    ("sine", 44100, 1, 44100, 16),
    ("sine", 48000, 2, 48000, 16),
    ("noise", 44101, 1, 44100, 16),
    ("noise", 96000, 2, 48000, 16),
    ("silence", 44100, 2, 44100, 16),
    ("impulse", 48000, 2, 48000, 16),
    ("sine", 44100, 2, 44100, 24),
    ("noise", 48000, 1, 48000, 24),
    ("impulse", 44100, 1, 44100, 24),
    ("silence", 1000, 1, 44100, 24),
]


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    binary = os.path.abspath(sys.argv[1])
    work = sys.argv[2] if len(sys.argv) > 2 else os.path.join(tempfile.gettempdir(), "oxmpeg-flac-validate")
    os.makedirs(work, exist_ok=True)
    failures = []
    print(f"{'case':38s} {'ours':>8s} {'ref5':>8s} {'ratio':>7s}  result")
    for kind, n, ch, sr, bps in CASES:
        name = f"{kind}_ch{ch}_{sr}_{bps}b"
        raw = pack(gen(kind, n, ch, sr, bps), bps)
        raw_path = os.path.join(work, f"{name}.raw")
        with open(raw_path, "wb") as f:
            f.write(raw)
        flac_path = os.path.join(work, f"{name}.flac")
        rc, _o, err = run([binary, "--input", raw_path, "--output", flac_path,
                           "--sr", str(sr), "--channels", str(ch), "--bps", str(bps)])
        if rc != 0:
            failures.append((name, f"encoder failed: {err.strip()}"))
            print(f"{name:38s} ENCODE FAIL {err.strip()}")
            continue
        data = open(flac_path, "rb").read()
        fmt = "s16le" if bps == 16 else "s24le"
        dec_path = os.path.join(work, f"{name}.dec.raw")
        rc, _o, err = run(["ffmpeg", "-v", "error", "-y", "-i", flac_path,
                           "-f", fmt, dec_path])
        dec = open(dec_path, "rb").read() if rc == 0 else b""
        problems = []
        if rc != 0 or err.strip():
            problems.append(f"ffmpeg rc={rc} stderr={err.strip()[:200]}")
        if dec != raw:
            problems.append(f"PCM mismatch: decoded {len(dec)} bytes vs source {len(raw)}")
        rc, _o, err = run(["flac", "-t", "-s", flac_path])
        if rc != 0:
            problems.append(f"flac -t rc={rc}: {err.strip()[:200]}")
        si_md5 = streaminfo_md5(data)
        if si_md5 != hashlib.md5(raw).digest():
            problems.append("STREAMINFO MD5 does not match decoded PCM MD5")
        ref_path = os.path.join(work, f"{name}.ref.flac")
        rc, _o, err = run(["flac", "-5", "--no-padding", "-f", "--endian", "little", "--sign", "signed",
                           "--bps", str(bps), "--channels", str(ch), "--sample-rate", str(sr),
                           "-o", ref_path, raw_path])
        if rc != 0:
            problems.append(f"flac -5 rc={rc}: {err.strip()[:200]}")
        ref_size = os.path.getsize(ref_path) if rc == 0 else -1
        ratio = len(data) / ref_size if ref_size > 0 else float("nan")
        status = "OK" if not problems else "FAIL: " + "; ".join(problems)
        if problems:
            failures.append((name, status))
        print(f"{name:38s} {len(data):8d} {ref_size:8d} {ratio:7.3f}  {status}")
    print()
    if failures:
        print(f"FAILURES ({len(failures)}):")
        for name, why in failures:
            print(f"  {name}: {why}")
        return 1
    print(f"ALL {len(CASES)} CASES PASS (ffmpeg bit-exact, flac -t ok, MD5 ok)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
