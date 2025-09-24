#!/usr/bin/env python3
import argparse, csv, statistics, glob, os
from pathlib import Path

METHOD_MAP = {
    "tgnn": "results/tgnn/{domain}/run*_metrics.csv",
    "gcn_bert": "results/baselines/gcn_bert/{domain}/run*_metrics.csv",
    "llama": "results/baselines/llm/llama/{domain}/run*_metrics.csv",
    "mistral": "results/baselines/llm/mistral/{domain}/run*_metrics.csv",
}

DOMAINS_SWDE = ["auto","book","camera","job","movie","nbaplayer","restaurant","university"]

def load_f1(path):
    with open(path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        row = next(r)
        return float(row["f1"])

def main():
    ap = argparse.ArgumentParser(description="Aggregate run*_metrics.csv into method summary CSV/JSON")
    ap.add_argument("--method", required=True, choices=METHOD_MAP.keys())
    ap.add_argument("--domains", nargs="*", default=DOMAINS_SWDE)
    ap.add_argument("--out-stem", default=None, help="override output stem (default swde_<method>_summary)")
    args = ap.parse_args()

    pattern_tmpl = METHOD_MAP[args.method]
    domains = args.domains
    out_stem = args.out_stem or f"swde_{args.method}_summary"
    out_dir = Path("results/summary"); out_dir.mkdir(parents=True, exist_ok=True)
    csv_out = out_dir / f"{out_stem}.csv"
    json_out = out_dir / f"{out_stem}.json"

    rows = []
    stats = {}
    for d in domains:
        paths = sorted(glob.glob(pattern_tmpl.format(domain=d)))
        f1s = [load_f1(p) for p in paths]
        if not f1s:
            continue
        mean = round(sum(f1s)/len(f1s), 2)
        sd = round(statistics.pstdev(f1s), 2) if len(f1s)>1 else 0.0
        rows.append((d, *f1s, mean, sd))
        stats[d] = {"f1": f1s, "mean": mean, "sd": sd}

    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["domain","f1_run1","f1_run2","f1_run3","f1_mean","f1_sd"])
        for r in rows: w.writerow(r)

    import json
    json_out.write_text(json.dumps({"method": args.method, "runs": 3, "domains": stats}, indent=2), encoding="utf-8")
    print(f"[OK] wrote {csv_out} and {json_out}")

if __name__ == "__main__":
    main()
