# Baseline: Llama-3.1-8B-Instruct

This folder contains a script to extract fields using the Llama model.

## File
- `llm_llama_auto.py`: runs HTML → clean text → prompt Llama → JSON parse → CSV.

## Expected inputs
- `auto_html/`        — folder of HTML files
- `file_list3.csv`    — a CSV with a column `filename` listing HTML files

## Quick command (example)
```bash
python baselines/llm/llama/llm_llama_auto.py
```
The script writes `llm_llama_auto3.csv` by default (customize inside if needed).
