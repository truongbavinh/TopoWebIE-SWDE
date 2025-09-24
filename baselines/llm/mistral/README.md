# Baseline: Mistral-7B-Instruct-v0.2

This folder contains a script to extract fields using the Mistral model.

## File
- `llm_mistral_auto.py`: runs HTML → clean text → prompt Mistral → JSON parse → CSV.

## Expected inputs
- `auto_html/`      — folder of HTML files
- `file_list.csv`   — a CSV with a column `filename` listing HTML files

## Quick command (example)
```bash
python baselines/llm/mistral/llm_mistral_auto.py
```
The script writes `llm_output_auto.csv` by default (customize inside if needed).
