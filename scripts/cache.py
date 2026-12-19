#!/usr/bin/env python3
"""Content-hash zstd-5 build cache for wedeo (stdlib only; no per-file sshfs I/O)."""
import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import uuid

TARGET_DIR = os.environ.get("OXMPEG_TARGET_DIR", "/mnt/remote-cache/rust-build-cache/wedeo/target-live")
LIVE = pathlib.Path(os.environ.get("WEDEO_LIVE_DIR", TARGET_DIR))
CACHE = pathlib.Path(os.environ.get("WEDEO_CACHE_DIR", "/mnt/bad-computer/rust-build-cache/wedeo"))
STAGING = pathlib.Path(os.environ.get("WEDEO_STAGING_DIR", "/var/cache/zstd5/wedeo-cache-staging"))
MINI = 1024 * 1024


def run(cmd, **kw):
    return subprocess.run(["nice", "-n", "19", "ionice", "-c", "3"] + cmd, check=True, **kw)


def load_manifest():
    p = CACHE / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save_manifest(man):
    STAGING.mkdir(parents=True, exist_ok=True)
    tmp = STAGING / "manifest.json.tmp"
    tmp.write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    tmp.replace(STAGING / "manifest.json")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def meta(path):
    st = path.stat()
    return {"sha256": sha(path), "size": st.st_size, "mode": oct(st.st_mode & 0o7777)}


def pack():
    (STAGING / "singles").mkdir(parents=True, exist_ok=True)
    (STAGING / "chunks").mkdir(parents=True, exist_ok=True)
    man = load_manifest()
    known = {e["sha256"] for e in man.values()}
    batch = []
    batch_size = 0

    def flush():
        nonlocal batch, batch_size
        if not batch:
            return
        cid = str(uuid.uuid4())
        listing = STAGING / (cid + ".list")
        listing.write_bytes(b"\0".join(os.fsencode(str(p.relative_to(LIVE))) for p in batch) + b"\0")
        out = STAGING / "chunks" / (cid + ".tar.zst")
        with open(out, "wb") as fh:
            tar = subprocess.Popen(["nice", "-n", "19", "ionice", "-c", "3", "tar", "--null",
                                    "-C", str(LIVE), "-T", str(listing), "-cf", "-"], stdout=subprocess.PIPE)
            run(["zstd", "-5", "-T0", "-q"], stdin=tar.stdout, stdout=fh)
            tar.wait()
        listing.unlink()
        for p in batch:
            e = meta(p)
            e.update(kind="chunk", blob="chunks/" + cid + ".tar.zst")
            man[str(p.relative_to(LIVE))] = e
            known.add(e["sha256"])
        batch, batch_size = [], 0

    if not LIVE.exists():
        print("live target does not exist: %s" % LIVE, file=sys.stderr)
        return 1
    for p in sorted(LIVE.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        h = sha(p)
        if h in known:
            continue
        e = meta(p)
        rel = str(p.relative_to(LIVE))
        if e["size"] >= MINI:
            blob = STAGING / "singles" / (h + ".zst")
            run(["zstd", "-5", "-T0", "-q", "-f", str(p), "-o", str(blob)])
            e.update(kind="single", blob="singles/" + h + ".zst")
            man[rel] = e
            known.add(h)
        else:
            batch.append(p)
            batch_size += e["size"]
            if batch_size >= MINI:
                flush()
    flush()
    save_manifest(man)
    run(["rsync", "-a", str(STAGING) + "/", str(CACHE) + "/"])
    print("packed %d manifest entries into %s" % (len(man), CACHE))
    return 0


def restore():
    man = load_manifest()
    LIVE.mkdir(parents=True, exist_ok=True)
    for rel, e in man.items():
        if e.get("kind") != "single":
            continue
        out = LIVE / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "wb") as fh:
            run(["zstd", "-d", "-c", str(CACHE / e["blob"])], stdout=fh)
        os.chmod(out, int(e["mode"], 8))
    seen = set()
    for rel, e in man.items():
        if e.get("kind") != "chunk" or e["blob"] in seen:
            continue
        seen.add(e["blob"])
        run(["tar", "-I", "zstd -d", "-xf", str(CACHE / e["blob"]), "-C", str(LIVE)])
    print("restored %d singles and %d chunks" % (
        sum(e.get("kind") == "single" for e in man.values()), len(seen)))
    return 0


def gc(dry_run=False):
    man = load_manifest()
    keep = {rel: e for rel, e in man.items() if (LIVE / rel).exists()}
    blobs = {e["blob"] for e in keep.values()}
    stale = [b for b in (CACHE / "singles").glob("*.zst")
             if "singles/" + b.name not in blobs]
    stale += [b for b in (CACHE / "chunks").glob("*.tar.zst")
              if "chunks/" + b.name not in blobs]
    print("gc would keep %d entries and remove %d blobs%s" %
          (len(keep), len(stale), " (dry run)" if dry_run else ""))
    if dry_run:
        return 0
    for b in stale:
        b.unlink()
    save_manifest(keep)
    run(["rsync", "-a", str(STAGING) + "/", str(CACHE) + "/"])
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["pack", "restore", "gc"])
    ap.add_argument("--dry-run", action="store_true",
                    help="gc: list stale blobs without deleting anything")
    args = ap.parse_args()
    actions = {"pack": pack, "restore": restore, "gc": lambda: gc(args.dry_run)}
    sys.exit(actions[args.action]())
