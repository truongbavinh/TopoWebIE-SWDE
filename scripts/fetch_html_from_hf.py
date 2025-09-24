#!/usr/bin/env python3
import argparse, os, sys
from pathlib import Path
from huggingface_hub import hf_hub_download

def main():
    ap = argparse.ArgumentParser(description="Download a zipped HTML pack from Hugging Face Datasets")
    ap.add_argument("--repo-id", required=True, help="e.g. vinhvinhit/web-ie-raw-html")
    ap.add_argument("--path-in-repo", required=True, help="e.g. swde/auto.zip")
    ap.add_argument("--out", required=True, help="local output path, e.g. datasets/swde/raw_html_zips/auto.zip")
    ap.add_argument("--token", default=None, help="HF token (optional; else read env HUGGINGFACEHUB_API_TOKEN)")
    args = ap.parse_args()

    token = args.token or os.environ.get("HUGGINGFACEHUB_API_TOKEN")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    print(f"[HF] repo={args.repo_id} file={args.path_in_repo}")
    local = hf_hub_download(repo_id=args.repo_id, repo_type="dataset", filename=args.path_in_repo, token=token)
    dst = Path(args.out)
    if str(local) != str(dst):
        dst.write_bytes(Path(local).read_bytes())
    print(f"[OK] saved to {dst.resolve()} ({dst.stat().st_size/1e6:.2f} MB)")

if __name__ == "__main__":
    main()
