# Results

This directory contains **evaluation artifacts** for the SWDE benchmark across four systems:

- **Ours — TGNN + BERT**
- **Baseline — GCN + BERT**
- **Baseline — Llama-3.1-8B-Instruct**
- **Baseline — Mistral-7B-Instruct-v0.2**

All results are reported as **page-level extraction F1** (micro/macro aligned at the page level in our setup). Each method was run **3 times**; we provide the **per-run CSVs** and **mean ± sd** summaries per domain.

> **Raw HTML** is not stored in this repo. It is hosted on Hugging Face Datasets:  
> **https://huggingface.co/datasets/vinhvinhit/web-ie-raw-html**  
> (see `datasets/README.md` for how to fetch the zipped HTML packs).

---

## Folder Layout

```
results/
  ├─ tgnn/
  │  └─ <domain>/
  │       ├─ run1_metrics.csv
  │       ├─ run2_metrics.csv
  │       └─ run3_metrics.csv
  ├─ baselines/
  │  ├─ gcn_bert/
  │  │  └─ <domain>/run{1,2,3}_metrics.csv
  │  └─ llm/
  │     ├─ llama/<domain>/run{1,2,3}_metrics.csv
  │     └─ mistral/<domain>/run{1,2,3}_metrics.csv
  └─ summary/
      ├─ swde_tgnn_summary.{csv,json}
      ├─ swde_gcnbert_summary.{csv,json}
      ├─ swde_llama_summary.{csv,json}
      ├─ swde_mistral_summary.{csv,json}
      ├─ swde_tgnn_vs_gcnbert.csv
      ├─ swde_tgnn_vs_llama.csv
      ├─ swde_tgnn_vs_mistral.csv
      └─ swde_all_methods.csv
```

Each `run*_metrics.csv` has the schema:
```
domain,pages,extracted,tp,fp,fn,precision,recall,f1
```

---

## SWDE — Mean F1 by Domain (3 runs)

| Domain       | TGNN | GCN+BERT | Llama | Mistral |
|--------------|-----:|---------:|------:|--------:|
| Auto         | 98.45 | 64.45 | 91.36 | 62.18 |
| Book         | 94.24 | 91.72 | 94.64 | 93.48 |
| Camera       | 98.83 | 96.65 | 98.08 | 79.02 |
| Job          | 98.65 | 98.44 | 88.86 | 88.33 |
| Movie        | 97.71 | 95.69 | 99.18 | 90.73 |
| Nbaplayer    | 97.47 | 80.97 | 94.99 | 92.31 |
| Restaurant   | 98.93 | 98.77 | 65.84 | 85.06 |
| University   | 96.69 | 98.92 | 57.26 | 59.79 |

> The full per-run numbers and **standard deviations** are available in the summary CSV/JSON files under `results/summary/`.

---

## How These Results Were Produced

1. **BIO labeling** (`src/data/createbio.py`) over zipped HTML + ground truth.
2. **BERT training** (`src/models/training_bert.py`) to obtain token/entity features.
3. **Graph construction** (`src/data/creatept.py`) to build `.pt` graphs per page.
4. **Class weights** (`src/data/build_class_weights.py`) to handle label imbalance.
5. **TGNN training** (`src/models/training_tgnn.py`).

Baselines:
- **GCN+BERT**: `baselines/gcn_bert/{training_gcn_bert.py,gcn_prediction.py}`
- **LLM Llama-3.1-8B**: `baselines/llm/llama/llm_llama_<domain>.py`
- **LLM Mistral-7B**: `baselines/llm/mistral/llm_mistral_<domain>.py`

All pipelines assume the zipped HTML is available locally under `datasets/<corpus>/raw_html_zips/<domain>.zip` (see `datasets/README.md`).

---

## Reproducing / Adding New Runs

1. Run/modify the training or inference scripts per method/domain.
2. Save each run to `results/<method>/<domain>/runX_metrics.csv` with the schema above.
3. Rebuild summaries (optional): you can reuse the simple summarizers in this repo or a quick snippet like:

```python
import csv, statistics, glob
domains = ["auto","book","camera","job","movie","nbaplayer","restaurant","university"]
def load_f1(path): 
    with open(path) as f: 
        next(f); return float(next(f).strip().split(",")[-1])
for d in domains:
    f1s = [load_f1(p) for p in sorted(glob.glob(f"results/tgnn/{d}/run*_metrics.csv"))]
    print(d, round(sum(f1s)/len(f1s),2), round(statistics.pstdev(f1s),2))
```

The consolidated CSVs/JSON files under `results/summary/` will help reviewers quickly verify the averages and deviations.

---

## Notes

- For **very large artifacts** (e.g., `graph_pt_output`, checkpoints), we **do not** commit them. Host externally (HF Datasets/Spaces, Zenodo, S3, GDrive) and record URLs + checksums in `artifacts.yaml` if needed.
- All scripts are designed to work with **zipped HTML** to avoid millions of small files and reduce I/O overhead.
- Please ensure consistent **schema normalization** per-domain (`benchmarks/swde/<domain>/schema.md`).

If you spot any mismatch or want to add additional domains/datasets (e.g., Klarna, custom corpora), copy this structure and append new summaries accordingly.
