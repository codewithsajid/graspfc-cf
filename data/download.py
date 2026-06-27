"""Fetch the released annotations and model checkpoints.

All links live in data/sources.json, so you paste them once and never edit this
file. Each source accepts a Google Drive share link, a raw Drive file id, or any
direct https url. The underlying GraspNet-1B scenes are not hosted here; download
them from graspnet.net into data/graspnet_scenes/ and pass --scenes-dir to the
audit.

    python data/download.py                 # the CF annotations -> data/cf/
    python data/download.py --models all    # every checkpoint  -> checkpoints/
    python data/download.py --models graspfc_ptx_cf

Google Drive is handled by gdown when available (it deals with the confirm-token
and quota dance); otherwise a stdlib fallback is attempted. `pip install gdown`
if a Drive link is set.
"""

import argparse
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SOURCES = os.path.join(HERE, "sources.json")


def drive_id(s):
    """Pull the file id out of any Google Drive link form, or pass an id through."""
    for pat in (r"/file/d/([\w-]+)", r"[?&]id=([\w-]+)", r"/folders/([\w-]+)"):
        m = re.search(pat, s)
        if m:
            return m.group(1)
    return s if re.fullmatch(r"[\w-]+", s) else None


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(entry, dest_dir):
    """Download one source (gdrive or url) into dest_dir, extracting archives."""
    os.makedirs(dest_dir, exist_ok=True)
    url, gd = entry.get("url", ""), entry.get("gdrive", "")
    if gd:
        path = _gdrive(drive_id(gd), dest_dir, folder="/folders/" in gd)
    elif url:
        path = _http(url, dest_dir)
    else:
        return None
    if path and entry.get("md5"):
        got = md5_of(path)
        if got != entry["md5"]:
            raise SystemExit(f"md5 mismatch for {path}: expected {entry['md5']}, got {got}")
    if path:
        _extract(path, dest_dir)
    return path


def _gdrive(fid, dest_dir, folder=False):
    try:
        import gdown
    except ImportError:
        print("  Drive link set but gdown is not installed. Run: pip install gdown")
        return _gdrive_fallback(fid, dest_dir)
    if folder:
        gdown.download_folder(id=fid, output=dest_dir, quiet=False)
        return None
    out = os.path.join(dest_dir, f"{fid}.bin")
    gdown.download(id=fid, output=out, quiet=False)
    return out


def _gdrive_fallback(fid, dest_dir):
    import urllib.request
    out = os.path.join(dest_dir, f"{fid}.bin")
    url = f"https://drive.google.com/uc?export=download&confirm=t&id={fid}"
    print(f"  trying stdlib fallback for Drive id {fid} (large or quota'd files may fail)")
    urllib.request.urlretrieve(url, out)
    return out


def _http(url, dest_dir):
    import urllib.request
    out = os.path.join(dest_dir, os.path.basename(url.split("?")[0]) or "download.bin")
    print(f"  downloading {url} -> {out}")
    urllib.request.urlretrieve(url, out)
    return out


def _extract(path, dest_dir):
    if path.endswith((".tar", ".tar.gz", ".tgz")):
        import tarfile
        with tarfile.open(path) as t:
            t.extractall(dest_dir)
        print(f"  extracted {os.path.basename(path)} -> {dest_dir}/")
    elif path.endswith(".zip"):
        import zipfile
        with zipfile.ZipFile(path) as z:
            z.extractall(dest_dir)
        print(f"  extracted {os.path.basename(path)} -> {dest_dir}/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="?", const="all", default=None,
                    help="download checkpoints instead of annotations: 'all' or a name")
    args = ap.parse_args()
    src = json.load(open(SOURCES))

    if args.models is None:
        ann = src["annotations"]
        if not (ann.get("url") or ann.get("gdrive")):
            print("The CF annotations are not hosted yet (data/sources.json is empty).")
            print("Run the harness now on the bundled smoke sample:")
            print("    python audit/run_audit.py --bench data/sample")
            return
        dest = os.path.join(HERE, ann.get("dest", "cf"))
        fetch(ann, dest)
        print(f"done. audit with: python audit/run_audit.py --bench {dest} "
              f"--scenes-dir data/graspnet_scenes")
        return

    models = src.get("models", {})
    want = list(models) if args.models == "all" else [args.models]
    ckpt_dir = os.path.join(ROOT, "checkpoints")
    for name in want:
        if name not in models:
            print(f"  unknown model '{name}'. known: {', '.join(models)}"); continue
        m = models[name]
        if not (m.get("url") or m.get("gdrive")):
            print(f"  {name}: not hosted yet, skipping"); continue
        print(f"fetching {name}")
        fetch(m, os.path.join(ckpt_dir, name))


if __name__ == "__main__":
    main()
