#!/usr/bin/env python3
import argparse, shutil
from pathlib import Path

def main():
    ap = argparse.ArgumentParser(description="Place a zipped HTML pack into datasets/<corpus>/raw_html_zips/<domain>.zip")
    ap.add_argument("--src", required=True, help="source zip file path")
    ap.add_argument("--corpus", required=True, choices=["swde","klarna","web_ie"], help="corpus name")
    ap.add_argument("--domain", required=True, help="domain name, e.g. auto")
    ap.add_argument("--datasets-root", default="datasets", help="datasets root folder (default: datasets)")
    args = ap.parse_args()

    src = Path(args.src)
    assert src.exists(), f"Not found: {src}"
    dst = Path(args.datasets_root) / args.corpus / "raw_html_zips" / f"{args.domain}.zip"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"[OK] Copied {src} -> {dst}")

if __name__ == "__main__":
    main()
