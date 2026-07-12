# SWDE Web-IE Benchmark — TGNN + Baselines
> Authors: Ba-Vinh Truong, Phu Pham, Loan T.T. Nguyen.<br><br>
This repository provides a **reproducible benchmark** for **Web Information Extraction (IE)** on the **SWDE** dataset (8 domains, 80 sites), featuring our **Topology-Aware GNN (TGNN) + BERT** and three baselines (**GCN+BERT**, **Llama-3.1-8B-Instruct**, **Mistral-7B-Instruct-v0.2**).

> **Raw HTML** is hosted externally due to size. See **Datasets** below.

## ✨ What’s inside
- `benchmarks/swde/` — domain lists (`domains.csv`), schemas, notes per domain
- `datasets/` — README + local layout (HTML zips fetched from HF), ground-truth JSON (per site)
- `src/` — unified pipelines (`data/`, `models/`, `pipelines/`, `utils/`) and domain registry
- `baselines/` — GCN+BERT, Llama, Mistral scripts
- `results/` — per-run metrics and method summaries (TGNN + baselines)
- `scripts/` — utilities to fetch HTML, verify checksums, run pipelines, and build summaries

## 📦 Datasets (external)
- **Hugging Face Datasets**: https://huggingface.co/datasets/vinhvinhit/web-ie-raw-html  
- Local layout (zipped HTML): `datasets/swde/raw_html_zips/<domain>.zip`  
  (Use `scripts/fetch_html_from_hf.py` — see `datasets/README.md`.)

## 🛠 Environment
- Python 3.9+ recommended
- Install dependencies:
  ```bash
  pip install -r requirements.txt
  ```
- Check versions:
  ```bash
  python scripts/check_env.py
  ```

## 🚀 Quickstart (example: `auto` domain)
```bash
# 0) Fetch HTML zip from HF
python scripts/fetch_html_from_hf.py   --repo-id vinhvinhit/web-ie-raw-html   --path-in-repo swde/auto.zip   --out datasets/swde/raw_html_zips/auto.zip

# 1) End-to-end pipeline (BIO → BERT → Graph → TGNN)
python scripts/run_swde_domain.py --domain auto

# 2) Summaries
python scripts/build_results_summary.py --method tgnn
python scripts/build_results_summary.py --method gcn_bert
python scripts/build_results_summary.py --method llama
python scripts/build_results_summary.py --method mistral
python scripts/compare_methods.py
```

## 📊 Results (mean F1 across 3 runs)
See `results/README.md` and `results/summary/*.csv`.  
TGNN generally outperforms or is competitive across domains. Full per-run CSVs are provided for verification.

## 📤 Releases
- GitHub Release (artifact ZIP + checksums) — e.g., `results_pack.zip`.
- Use `scripts/make_release_assets.py --src results --out results_pack.zip` and include the SHA1 in release notes and/or `artifacts.yaml`.

## 🔗 Citation
If you use this repository, please cite the accompanying paper (see `CITATION.cff`).

## 📄 License
This project is licensed under the **MIT License** (see `LICENSE`).

---

### Repository layout
```
benchmarks/swde/           # domain metadata & schemas
datasets/                  # README + ground-truth; HTML zips fetched externally
src/                       # data/, models/, pipelines/, utils/
baselines/                 # gcn_bert, llm (llama, mistral)
results/                   # per-run CSVs + summaries
scripts/                   # helper scripts
```

### Notes
- Do not commit large artifacts (graph `.pt`, checkpoints). Host externally and record SHA1 in `artifacts.yaml`.
- Ensure schema normalization per-domain (`benchmarks/swde/<domain>/schema.md`).
- Pipelines are optimized to work **directly with zipped HTML** to reduce file count and I/O.
