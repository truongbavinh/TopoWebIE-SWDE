#!/usr/bin/env python3
import argparse, hashlib, zipfile
from pathlib import Path

def sha1_of(p: Path) -> str:
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser(description="Zip a folder and print its SHA1 (for GitHub Releases)")
    ap.add_argument("--src", required=True, help="folder to zip (e.g., results/)")
    ap.add_argument("--out", required=True, help="zip filename (e.g., results_pack.zip)")
    args = ap.parse_args()

    src = Path(args.src)
    out = Path(args.out)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in src.rglob("*"):
            z.write(p, p.relative_to(src))
    print(f"[OK] wrote {out}  size={out.stat().st_size/1e6:.2f} MB  sha1={sha1_of(out)}")

if __name__ == "__main__":
    main()
