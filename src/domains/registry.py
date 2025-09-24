
from dataclasses import dataclass, field
from typing import List, Dict
from pathlib import Path
from src.config import DATASETS_ROOT

@dataclass
class DomainConfig:
    name: str
    corpus: str                    # 'swde' (or 'klarna', 'web_ie', etc. if you extend)
    fields: List[str]
    hf_dataset_repo: str           # huggingface dataset repo id
    hf_zip_path: str               # path-in-repo (e.g., 'swde/auto.zip')
    gt_dir: Path                   # local path for ground-truth JSONs
    notes: str = ""
    extra: Dict = field(default_factory=dict)

# ---- SWDE 8 domains ----
SWDE_REPO = "vinhvinhit/web-ie-raw-html"
_SWDE = {
    "auto":        DomainConfig("auto","swde",
                      fields=["model","price","engine","fuel"],
                      hf_dataset_repo=SWDE_REPO, hf_zip_path="swde/auto.zip",
                      gt_dir=DATASETS_ROOT / "swde" / "ground_truth" / "auto",
                      notes="10 sites; car spec & price pages"),
    "book":        DomainConfig("book","swde",
                      fields=["title","author","isbn13","pub","date"],
                      hf_dataset_repo=SWDE_REPO, hf_zip_path="swde/book.zip",
                      gt_dir=DATASETS_ROOT / "swde" / "ground_truth" / "book"),
    "camera":      DomainConfig("camera","swde",
                      fields=["model","price","manufacturer"],
                      hf_dataset_repo=SWDE_REPO, hf_zip_path="swde/camera.zip",
                      gt_dir=DATASETS_ROOT / "swde" / "ground_truth" / "camera"),
    "job":         DomainConfig("job","swde",
                      fields=["title","company","location","date"],
                      hf_dataset_repo=SWDE_REPO, hf_zip_path="swde/job.zip",
                      gt_dir=DATASETS_ROOT / "swde" / "ground_truth" / "job"),
    "movie":       DomainConfig("movie","swde",
                      fields=["title","director","genre","mpaa"],
                      hf_dataset_repo=SWDE_REPO, hf_zip_path="swde/movie.zip",
                      gt_dir=DATASETS_ROOT / "swde" / "ground_truth" / "movie"),
    "nbaplayer":   DomainConfig("nbaplayer","swde",
                      fields=["name","team","height","weight"],
                      hf_dataset_repo=SWDE_REPO, hf_zip_path="swde/nbaplayer.zip",
                      gt_dir=DATASETS_ROOT / "swde" / "ground_truth" / "nbaplayer"),
    "restaurant":  DomainConfig("restaurant","swde",
                      fields=["name","address","phone","cuisine"],
                      hf_dataset_repo=SWDE_REPO, hf_zip_path="swde/restaurant.zip",
                      gt_dir=DATASETS_ROOT / "swde" / "ground_truth" / "restaurant"),
    "university":  DomainConfig("university","swde",
                      fields=["name","phone","website","type"],
                      hf_dataset_repo=SWDE_REPO, hf_zip_path="swde/university.zip",
                      gt_dir=DATASETS_ROOT / "swde" / "ground_truth" / "university"),
}

REGISTRY: Dict[str, DomainConfig] = dict(_SWDE)

def get_domain(name: str) -> DomainConfig:
    if name not in REGISTRY:
        raise KeyError(f"Unknown domain: {name}. Available: {list(REGISTRY)}")
    return REGISTRY[name]
