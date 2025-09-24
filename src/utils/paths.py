
from pathlib import Path
from src.config import DATASETS_ROOT, WORK_ROOT, RESULTS_ROOT

def zip_path(domain: str, corpus: str = "swde") -> Path:
    return DATASETS_ROOT / corpus / "raw_html_zips" / f"{domain}.zip"

def work_dir(domain: str) -> Path:
    return WORK_ROOT / domain

def bio_dir(domain: str) -> Path:
    return work_dir(domain) / "bio_output"

def bert_out_dir(domain: str) -> Path:
    return work_dir(domain) / "bert_ner_final"

def graphs_dir(domain: str) -> Path:
    return work_dir(domain) / "graph_pt_output"

def class_weights_path(domain: str) -> Path:
    return work_dir(domain) / "class_weights.pt"

def results_dir(method: str, domain: str) -> Path:
    return RESULTS_ROOT / method / domain
