
from pathlib import Path
import argparse, subprocess, sys
from src.domains.registry import get_domain
from src.utils.paths import graphs_dir, class_weights_path
from src.config import ensure_dirs

def run(domain: str):
    cfg = get_domain(domain)
    ensure_dirs()

    # 1) Build class weights (optional)
    cmd1 = [
        sys.executable, "src/data/build_class_weights.py",
        "--graph-dir", str(graphs_dir(domain)),
        "--out", str(class_weights_path(domain)),
    ]
    print(">> running:", " ".join(cmd1))
    subprocess.check_call(cmd1)

    # 2) Train TGNN
    cmd2 = [
        sys.executable, "src/models/training_tgnn.py",
        "--graph-dir", str(graphs_dir(domain)),
        "--class-weights", str(class_weights_path(domain)),
    ]
    print(">> running:", " ".join(cmd2))
    subprocess.check_call(cmd2)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True)
    args = ap.parse_args()
    run(args.domain)
