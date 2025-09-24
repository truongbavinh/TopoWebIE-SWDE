# Reproducibility

This document explains how to reproduce the results reported in this repository for the **SWDE** benchmark, and how to verify that your outputs match the released numbers (within expected stochastic variation).

> Raw HTML is hosted on Hugging Face Datasets: https://huggingface.co/datasets/vinhvinhit/web-ie-raw-html

---

## 1) Environment

- OS: Linux (CUDA recommended), or macOS (CPU-only is slower)
- Python: 3.9+
- Install deps:
  ```bash
  pip install -r requirements.txt
  python scripts/check_env.py
  ```
- Optional (GPU): CUDA 11.8+/12.x with PyTorch >= 2.1.

> We strive for **determinism** where practical. However, model training and certain GPU kernels are inherently nondeterministic. We report **mean ± sd over 3 runs** per domain.

### Random seeds

We recommend fixing seeds via environment variables and the repo's seed utilities (when available):
```bash
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8   # for deterministic cublas (if supported)
```

---

## 2) Data acquisition

Download zipped HTML for the desired domain (example: `auto`) from Hugging Face:

```bash
python scripts/fetch_html_from_hf.py   --repo-id vinhvinhit/web-ie-raw-html   --path-in-repo swde/auto.zip   --out datasets/swde/raw_html_zips/auto.zip
```

Ground-truth JSONs are stored locally in:
```
datasets/swde/ground_truth/<domain>/*.json
```

> For space and I/O reasons we **do not** unzip the HTML; our pipeline reads directly from the zip files.

---

## 3) End-to-end pipeline (TGNN)

Run the entire pipeline for a domain (BIO → BERT → Graph → TGNN):

```bash
python scripts/run_swde_domain.py --domain auto
```

This orchestrates:
1. `src/pipelines/create_bio.py` → sequence labeling data (BIO) from HTML+GT.
2. `src/pipelines/bert_pipeline.py` → trains BERT & writes features.
3. `src/pipelines/build_graphs.py` → builds `.pt` graphs for each page.
4. `src/pipelines/tgnn_pipeline.py` → trains TGNN, writes metrics.

Outputs appear under:
```
work/<domain>/**                # intermediates (BIO, features, graphs, weights)
results/tgnn/<domain>/run*_metrics.csv
```

> Repeat the run **3 times** to compute mean and sd. You may set a fixed seed for a "seeded" run and vary for two "randomized" runs.

---

## 4) Baselines

### 4.1 GCN+BERT
1) Train:
```bash
python baselines/gcn_bert/training_gcn_bert.py   --graph-dir work/auto/graph_pt_output   --class-weights work/auto/class_weights.pt   --out baselines/gcn_bert/gcn_bert_model.pt
```
2) Predict:
```bash
python baselines/gcn_bert/gcn_prediction.py   --graph-dir work/auto/graph_pt_output   --model-path baselines/gcn_bert/gcn_bert_model.pt   --out results/baselines/gcn_bert/auto/run1_metrics.csv
```

### 4.2 LLM (Llama / Mistral)
- Prepare an index CSV listing HTML filenames (see the baseline script docstrings).
- Run per-domain scripts:
  ```bash
  python baselines/llm/llama/llm_llama_auto.py
  python baselines/llm/mistral/llm_mistral_auto.py
  ```
- Save metrics to:
  ```
  results/baselines/llm/<model>/<domain>/run*_metrics.csv
  ```

---

## 5) Summaries & comparisons

After you have three runs per domain for a method:
```bash
python scripts/build_results_summary.py --method tgnn
python scripts/build_results_summary.py --method gcn_bert
python scripts/build_results_summary.py --method llama
python scripts/build_results_summary.py --method mistral
python scripts/compare_methods.py
```

This produces (examples):
```
results/summary/swde_tgnn_summary.{csv,json}
results/summary/swde_gcnbert_summary.{csv,json}
results/summary/swde_llama_summary.{csv,json}
results/summary/swde_mistral_summary.{csv,json}
results/summary/swde_all_methods.csv
```

Each summary includes `f1_run1`, `f1_run2`, `f1_run3`, `f1_mean`, `f1_sd`.

---

## 6) Verifying against released numbers

We ship our official tables in `results/README.md` and `results/summary/*.csv`.
To verify your reproduction matches ours:
1. Compare your `swde_*_summary.csv` vs the repository's.
2. Accept a small tolerance (±0.2 F1) due to nondeterminism and tokenizer/BLAS versions.
3. Large deviations (>1.0 F1) usually indicate: version mismatch, missed preprocessing step, or different HTML packs.

Optionally verify large artifacts with checksums listed in `artifacts.yaml`:
```bash
python scripts/verify_checksums.py <file> --expect <sha1>
```

---

## 7) Release artifacts

To build a single ZIP for your results (e.g., before opening a PR or attaching to GitHub Release):
```bash
python scripts/make_release_assets.py --src results --out results_pack.zip
```
Then record the SHA1 in the release notes and in `artifacts.yaml`.

---

## 8) Troubleshooting

- **OOM during BERT/TGNN**: reduce batch size; ensure `--gradient-accumulation` (if supported).  
- **Long I/O on HTML**: keep HTML zipped; avoid extracting millions of small files.  
- **Different F1**: check:
  - versions (`python scripts/check_env.py`)
  - ground-truth files present for **all** sites of the domain
  - same domain schema (`benchmarks/swde/<domain>/schema.md`)
  - class weights built from the **same** graph set
- **LLM rate limits**: retry with backoff; cache model outputs locally.

If issues persist, open a GitHub issue with command logs and environment info.
