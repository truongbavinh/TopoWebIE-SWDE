#!/usr/bin/env python3
import argparse, csv, pathlib
ap = argparse.ArgumentParser()
ap.add_argument('--results-root', default='results')
ap.add_argument('--out', default='results/summary/swde_auto_summary.csv')
args = ap.parse_args()

root = pathlib.Path(args.results_root)
rows = []
for meth in ['tgnn','baselines/gcn_bert','baselines/llm']:
    for run_csv in root.glob(f'{meth}/auto/*.csv'):
        with run_csv.open() as f:
            r = list(csv.DictReader(f))
        if not r: continue
        last = r[-1]
        rows.append([meth, run_csv.name, last.get('f1','')])

pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
with open(args.out, 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['method','file','f1']); w.writerows(rows)
print('Wrote', args.out)
