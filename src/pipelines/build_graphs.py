
from pathlib import Path
import argparse, subprocess, sys
from src.domains.registry import get_domain
from src.utils.paths import zip_path, bert_out_dir, graphs_dir
from src.config import ensure_dirs

def run(domain: str):
    cfg = get_domain(domain)
    ensure_dirs()
    cmd = [
        sys.executable, "src/data/creatept.py",
        "--zip-path", str(zip_path(domain, cfg.corpus)),
        "--bert-emb-dir", str(bert_out_dir(domain)),
        "--out-dir", str(graphs_dir(domain)),
    ]
    print(">> running:", " ".join(cmd))
    subprocess.check_call(cmd)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True)
    args = ap.parse_args()
    run(args.domain)
