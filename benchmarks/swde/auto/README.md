# SWDE — Auto Domain

This folder documents the **Auto** domain for the SWDE benchmark.

## Attributes
- **model**
- **price**
- **engine**
- **fuel**

## Data locations
- **Raw HTML (zipped):** `datasets/swde/raw_html_zips/auto.zip`  
  (Available from Hugging Face: `vinhvinhit/web-ie-raw-html` → `swde/auto.zip`)
- **Ground truth (per-site JSON):** `datasets/swde/ground_truth/auto/`

## Quick run
Follow the root README for environment setup. Then:

```bash
# 1) (Optional) Fetch zip from HF
python scripts/fetch_html_from_hf.py \
  --repo-id vinhvinhit/web-ie-raw-html \
  --path-in-repo swde/auto.zip \
  --out datasets/swde/raw_html_zips/auto.zip

# 2) BIO labeling
python src/data/createbio.py \
  --zip-path datasets/swde/raw_html_zips/auto.zip \
  --ground-truth-dir datasets/swde/ground_truth/auto \
  --out-dir work/auto/bio_output

# 3) Train BERT
python src/models/training_bert.py \
  --bio-dir work/auto/bio_output \
  --model-name bert-base-uncased \
  --out-dir work/auto/bert_ner_final

# 4) Build graphs (.pt)
python src/data/creatept.py \
  --zip-path datasets/swde/raw_html_zips/auto.zip \
  --bert-emb-dir work/auto/bert_ner_final \
  --out-dir work/auto/graph_pt_output

# 5) (Optional) Class weights
python src/data/build_class_weights.py \
  --graph-dir work/auto/graph_pt_output \
  --out work/auto/class_weights.pt

# 6) Train TGNN
python src/models/training_tgnn.py \
  --graph-dir work/auto/graph_pt_output \
  --class-weights work/auto/class_weights.pt \
  --out work/auto/tgnn_model.pt
```

## Notes
- Keep the HTML zipped to reduce file count unless your pipeline requires temporary unzip.
- Ensure schema normalization is consistent with `schema.md`.
