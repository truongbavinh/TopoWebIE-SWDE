# SWDE — Book Domain

This folder documents the **Book** domain for the SWDE benchmark.

## Attributes
- **title**
- **author**
- **isbn13**
- **pub**
- **date**

## Data locations
- **Raw HTML (zipped):** `datasets/swde/raw_html_zips/book.zip`  
  (Available from Hugging Face: `vinhvinhit/web-ie-raw-html` → `swde/book.zip`)
- **Ground truth (per-site JSON):** `datasets/swde/ground_truth/book/`

## Quick run
Follow the root README for environment setup. Then:

```bash
# 1) (Optional) Fetch zip from HF
python scripts/fetch_html_from_hf.py \
  --repo-id vinhvinhit/web-ie-raw-html \
  --path-in-repo swde/book.zip \
  --out datasets/swde/raw_html_zips/book.zip

# 2) BIO labeling
python src/data/createbio.py \
  --zip-path datasets/swde/raw_html_zips/book.zip \
  --ground-truth-dir datasets/swde/ground_truth/book \
  --out-dir work/book/bio_output

# 3) Train BERT
python src/models/training_bert.py \
  --bio-dir work/book/bio_output \
  --model-name bert-base-uncased \
  --out-dir work/book/bert_ner_final

# 4) Build graphs (.pt)
python src/data/creatept.py \
  --zip-path datasets/swde/raw_html_zips/book.zip \
  --bert-emb-dir work/book/bert_ner_final \
  --out-dir work/book/graph_pt_output

# 5) (Optional) Class weights
python src/data/build_class_weights.py \
  --graph-dir work/book/graph_pt_output \
  --out work/book/class_weights.pt

# 6) Train TGNN
python src/models/training_tgnn.py \
  --graph-dir work/book/graph_pt_output \
  --class-weights work/book/class_weights.pt \
  --out work/book/tgnn_model.pt
```

## Notes
- Keep the HTML zipped to reduce file count unless your pipeline requires temporary unzip.
- Ensure schema normalization is consistent with `schema.md`.
