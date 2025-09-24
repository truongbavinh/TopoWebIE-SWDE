#!/usr/bin/env python3
import argparse, hashlib
from pathlib import Path

def sha1_of(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser(description="Compute/verify SHA-1 for large artifacts")
    ap.add_argument("path", help="file path")
    ap.add_argument("--expect", help="expected sha1 (hex)")
    args = ap.parse_args()

    p = Path(args.path)
    sha = sha1_of(p)
    print(f"{p}\nSHA1={sha}")
    if args.expect:
        print("MATCH" if sha.lower()==args.expect.lower() else f"MISMATCH (expected {args.expect})")

if __name__ == "__main__":
    main()
