#!/usr/bin/env python3
import argparse, subprocess, sys

def sh(args):
    print(">>", " ".join(args))
    subprocess.check_call(args)

def main():
    ap = argparse.ArgumentParser(description="Run the full pipeline for one SWDE domain")
    ap.add_argument("--domain", required=True, choices=[
        "auto","book","camera","job","movie","nbaplayer","restaurant","university"
    ])
    args = ap.parse_args()

    # Create BIO
    sh([sys.executable, "-m", "src.pipelines.create_bio", "--domain", args.domain])
    # Train BERT
    sh([sys.executable, "-m", "src.pipelines.bert_pipeline", "--domain", args.domain])
    # Build Graphs
    sh([sys.executable, "-m", "src.pipelines.build_graphs", "--domain", args.domain])
    # Train TGNN
    sh([sys.executable, "-m", "src.pipelines.tgnn_pipeline", "--domain", args.domain])

if __name__ == "__main__":
    main()
