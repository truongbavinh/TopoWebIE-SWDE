
from pathlib import Path

# Root-relative data locations (override via env or CLI if needed)
DATASETS_ROOT = Path("datasets")         # e.g., datasets/swde/...
WORK_ROOT     = Path("work")             # per-domain intermediate outputs
RESULTS_ROOT  = Path("results")          # summaries, metrics

def ensure_dirs():
    for p in (DATASETS_ROOT, WORK_ROOT, RESULTS_ROOT):
        Path(p).mkdir(parents=True, exist_ok=True)
