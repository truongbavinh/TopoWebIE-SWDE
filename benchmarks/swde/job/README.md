# SWDE — Job Domain

This folder documents the **Job** domain for the SWDE benchmark.

## Attributes
- **title**
- **company**
- **location**
- **date**

## Data locations
- **Raw HTML (zipped):** `datasets/swde/raw_html_zips/job.zip`  
  (Available from Hugging Face: `vinhvinhit/web-ie-raw-html` → `swde/job.zip`)
- **Ground truth (per-site JSON):** `datasets/swde/ground_truth/job/`

## Quick run
Follow the root README for environment setup. Then:

```bash
# 1) (Optional) Fetch zip from HF
python scripts/fetch_html_from_hf.py \
  --repo-id vinhvinhit/web-ie-raw-html \
  --path-in-repo swde/job.zip \
  --out datasets/swde/raw_html_zips/job.zip

# 2) BIO labeling
python src/data/createbio.py \
  --zip-path datasets/swde/raw_html_zips/job.zip \
  --ground-truth-dir datasets/swde/ground_truth/job \
  --out-dir work/job/bio_output

# 3) Train BERT
python src/models/training_bert.py \
  --bio-dir work/job/bio_output \
  --model-name bert-base-uncased \
  --out-dir work/job/bert_ner_final

# 4) Build graphs (.pt)
python src/data/creatept.py \
  --zip-path datasets/swde/raw_html_zips/job.zip \
  --bert-emb-dir work/job/bert_ner_final \
  --out-dir work/job/graph_pt_output

# 5) (Optional) Class weights
python src/data/build_class_weights.py \
  --graph-dir work/job/graph_pt_output \
  --out work/job/class_weights.pt

# 6) Train TGNN
python src/models/training_tgnn.py \
  --graph-dir work/job/graph_pt_output \
  --class-weights work/job/class_weights.pt \
  --out work/job/tgnn_model.pt
```

## Notes
- Keep the HTML zipped to reduce file count unless your pipeline requires temporary unzip.
- Ensure schema normalization is consistent with `schema.md`.
