#!/usr/bin/env python3
import argparse, csv
from pathlib import Path

def read_summary(path):
    m = {}
    with open(path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            m[row["domain"]] = (row["f1_mean"], row["f1_sd"])
    return m

def main():
    ap = argparse.ArgumentParser(description="Join per-method summaries into one CSV table")
    ap.add_argument("--tgnn", default="results/summary/swde_tgnn_summary.csv")
    ap.add_argument("--gcn",  default="results/summary/swde_gcnbert_summary.csv")
    ap.add_argument("--llama", default="results/summary/swde_llama_summary.csv")
    ap.add_argument("--mistral", default="results/summary/swde_mistral_summary.csv")
    ap.add_argument("--out", default="results/summary/swde_all_methods.csv")
    args = ap.parse_args()

    t = read_summary(args.tgnn) if Path(args.tgnn).exists() else {}
    g = read_summary(args.gcn) if Path(args.gcn).exists() else {}
    l = read_summary(args.llama) if Path(args.llama).exists() else {}
    m = read_summary(args.mistral) if Path(args.mistral).exists() else {}

    domains = sorted(set(t)|set(g)|set(l)|set(m))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["domain","tgnn_mean","tgnn_sd","gcnbert_mean","gcnbert_sd","llama_mean","llama_sd","mistral_mean","mistral_sd"])
        for d in domains:
            row = [d]
            for mp in (t,g,l,m):
                mean, sd = mp.get(d, ("",""))
                row += [mean, sd]
            w.writerow(row)
    print(f"[OK] wrote {args.out}")

if __name__ == "__main__":
    main()
