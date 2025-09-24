
from pathlib import Path
import argparse
from src.domains.registry import get_domain
from src.utils.paths import bio_dir, bert_out_dir
from src.config import ensure_dirs
import subprocess, sys

def run(domain: str):
    cfg = get_domain(domain)
    ensure_dirs()
    # Call training_bert.py with directories inferred from registry
    cmd = [
        sys.executable, "src/models/training_bert.py",
        "--bio-dir", str(bio_dir(domain)),
        "--model-name", "bert-base-uncased",
        "--out-dir", str(bert_out_dir(domain)),
    ]
    print(">> running:", " ".join(cmd))
    subprocess.check_call(cmd)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True)
    args = ap.parse_args()
    run(args.domain)
