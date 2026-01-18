#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
DOM+BERT for Book IE (TITLE, AUTHORS, ISBN_13, PUBLISHER, PUBLICATION_DATE)

- DOM-first extraction + regex backoff cho trang sách (schema.org, th/td, dl/dt/dd…)
- ISBN-13: validate checksum, chấp nhận 978/979, bỏ gạch/khoảng trắng
- Publication date: chuẩn hoá về YYYY-MM-DD / YYYY-MM / YYYY
- Mở rộng trích ngày (Amazon bullets, meta, microdata, trong ngoặc của Publisher, v.v.)
- Presence metrics (TITLE/AUTHORS/ISBN_13/PUBLISHER/PUBLICATION_DATE + ALL5)
- Early stopping theo presence
- Đọc merged gold “chịu lỗi”: chấp nhận JSON có comment, dấu phẩy thừa, JSONL

Outputs:
   - dombert_out/book_seed{seed}_pred_wide.csv
   - dombert_out/book_seed{seed}_metrics_presence.csv
   - dombert_out/book_presence_summary.csv
   - dombert_out/book_presence_aggregate.csv
"""

import os, re, csv, json, glob, math, hashlib, html, pathlib, random, statistics
from typing import List, Tuple, Dict, Any, Optional
from dataclasses import dataclass
from collections import defaultdict
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoConfig, AutoModel, get_linear_schedule_with_warmup

from bs4 import BeautifulSoup
from bs4.element import Tag, NavigableString
from tqdm import tqdm

# =========================
# CONFIG
# =========================
DOMAIN         = "Book"
HTML_DIR       = "book_html"
MERGED_GOLD    = "book_gt_merged.json"   # merged JSON optional (có thể hỏng)
OUT_DIR        = "dombert_out"
BASE_MODEL     = "bert-base-uncased"

SEEDS          = [42, 43, 44]
TRAIN_RATIO    = 0.7
VAL_RATIO      = 0.1
MAX_EPOCHS     = 12
BATCH_SIZE     = 16
LR             = 5e-5
WARMUP_RATIO   = 0.1
MAX_TOKENS     = 512

SAVE_CKPT_DIR  = "dombert_ckpts"
USE_REGEX_BACKOFF = True

# Early Stopping
ES_MONITOR     = "presence"   # 'presence' or 'loss'
ES_PATIENCE    = 3
ES_MIN_DELTA   = 0.002        # presence:+0.2%; loss:-0.002

# Label space (BIO)
LABELS = [
    "O",
    "B-TITLE", "I-TITLE",
    "B-AUTHORS", "I-AUTHORS",
    "B-ISBN_13", "I-ISBN_13",
    "B-PUBLISHER", "I-PUBLISHER",
    "B-PUBLICATION_DATE", "I-PUBLICATION_DATE",
]
LABEL2ID = {lab:i for i,lab in enumerate(LABELS)}
ID2LABEL = {i:lab for lab,i in LABEL2ID.items()}

PRESENCE_LABELS = ["TITLE","AUTHORS","ISBN_13","PUBLISHER","PUBLICATION_DATE"]

# =========================
# Utils
# =========================
INVIS = dict.fromkeys(map(ord, "\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u00a0\ufeff"), " ")

def strip_invisible(s: str) -> str:
    return (s or "").translate(INVIS)

def list_html_files(root: str) -> List[str]:
    pats = [os.path.join(root, "**", "*.html"), os.path.join(root, "**", "*.htm")]
    files = []
    for p in pats:
        files.extend(glob.glob(p, recursive=True))
    files = [f for f in files if os.path.isfile(f)]
    files.sort()
    return files

def deterministic_split(paths: List[str], seed: int, train_ratio: float=0.7):
    scored = []
    for fp in paths:
        h = hashlib.md5((str(seed) + "|" + fp).encode("utf-8")).hexdigest()
        k = int(h[:8], 16)
        scored.append((k, fp))
    scored.sort(key=lambda x: x[0])
    n_train = int(math.floor(len(scored) * train_ratio))
    train = [fp for _, fp in scored[:n_train]]
    test  = [fp for _, fp in scored[n_train:]]
    return train, test

def deterministic_subsplit(paths: List[str], seed: int, val_ratio: float):
    scored = []
    for fp in paths:
        h = hashlib.md5((f"VAL|{seed}|{fp}").encode("utf-8")).hexdigest()
        k = int(h[:8], 16)
        scored.append((k, fp))
    scored.sort(key=lambda x: x[0])
    n_val = int(math.floor(len(scored) * val_ratio))
    val = [fp for _, fp in scored[:n_val]]
    train_sub = [fp for _, fp in scored[n_val:]]
    return train_sub, val

def read_file(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def strip_html_to_text(raw_html: str) -> str:
    raw_html = strip_invisible(raw_html)
    txt = re.sub(r"<!--.*?-->", " ", raw_html, flags=re.DOTALL)
    txt = re.sub(r"<script.*?>.*?</script>", " ", txt, flags=re.DOTALL|re.IGNORECASE)
    txt = re.sub(r"<style.*?>.*?</style>",  " ", txt, flags=re.DOTALL|re.IGNORECASE)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = html.unescape(txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt

def normalize_space(s: str) -> str:
    return re.sub(r"\s+", " ", strip_invisible(s or "").strip())

def normalize_text(s: str) -> str:
    return normalize_space(s).lower()

def ensure_dir(p: str):
    pathlib.Path(p).mkdir(parents=True, exist_ok=True)

# =========================
# Gold loading / alias map (ROBUST)
# =========================
MERGED_LABEL_MAP = {
    "title":"TITLE", "book_title":"TITLE", "name":"TITLE",
    "author":"AUTHORS","authors":"AUTHORS","writer":"AUTHORS","by":"AUTHORS",
    "isbn":"ISBN_13","isbn13":"ISBN_13","isbn-13":"ISBN_13","isbn_13":"ISBN_13",
    "publisher":"PUBLISHER","imprint":"PUBLISHER",
    "publication_date":"PUBLICATION_DATE","pubdate":"PUBLICATION_DATE",
    "published":"PUBLICATION_DATE","release_date":"PUBLICATION_DATE",
    "date_published":"PUBLICATION_DATE","datepublished":"PUBLICATION_DATE",
}

GOLD_ALIASES = {
    "TITLE": {"title","book_title","name"},
    "AUTHORS": {"author","authors","writer","by"},
    "ISBN_13": {"isbn","isbn13","isbn-13","isbn_13"},
    "PUBLISHER": {"publisher","imprint"},
    "PUBLICATION_DATE": {"publication_date","pubdate","published","release_date","date_published","datepublished"},
}

def gold_has_field(gold: Dict[str, List[str]], lab: str) -> bool:
    if lab in gold and gold[lab]:
        return True
    aliases = GOLD_ALIASES.get(lab, set())
    for a in aliases:
        if a in gold and gold[a]:
            return True
    return False

# ------- Forgiving JSON loader helpers -------
_C_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_CPP_COMMENT_RE = re.compile(r"(?m)//[^\n]*$")
_TRAILING_COMMA_OBJ = re.compile(r",\s*([}\]])")
_BOM_RE = re.compile(r"^\ufeff")

def _minify_json_like(s: str) -> str:
    s = _BOM_RE.sub("", s)
    s = _C_COMMENT_RE.sub("", s)
    s = _CPP_COMMENT_RE.sub("", s)
    # loại dấu phẩy thừa trước } hoặc ]
    s = _TRAILING_COMMA_OBJ.sub(r"\1", s)
    return s

def _try_parse_json_dict(s: str) -> Optional[dict]:
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None

def _try_parse_jsonl_merge(s: str) -> Optional[dict]:
    out = {}
    ok = False
    for line in s.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            ok = True
            # kỳ vọng mỗi dòng có dạng { "html_name": {...} } hoặc {"file": "...", "items": {...}}
            if isinstance(obj, dict):
                # case 1: { "html": {...} } – trộn trực tiếp
                for k,v in obj.items():
                    if isinstance(v, dict):
                        out[k] = v
            else:
                continue
        except Exception:
            continue
    return out if ok else None

def load_merged_gold(path: str) -> Dict[str, Dict[str, List[str]]]:
    if not path or not os.path.isfile(path):
        print(f"[WARN] Merged gold not found: {path}. Continue without it.")
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read()
    except Exception as e:
        print(f"[WARN] Cannot read merged gold ({path}): {e}. Continue without it.")
        return {}

    # 1) cố parse chuẩn
    obj = None
    try:
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            obj = None
    except Exception:
        obj = None

    # 2) nếu fail: minify + parse lại
    if obj is None:
        raw_min = _minify_json_like(raw)
        obj = _try_parse_json_dict(raw_min)

    # 3) nếu vẫn fail: thử JSONL
    if obj is None:
        obj = _try_parse_jsonl_merge(raw) or _try_parse_jsonl_merge(_minify_json_like(raw))

    if obj is None:
        print(f"[WARN] Failed to parse merged gold ({path}). Using empty merged gold.")
        return {}

    # map qua schema nội bộ
    out: Dict[str, Dict[str, List[str]]] = {}
    for html_name, items in (obj or {}).items():
        base = os.path.basename(html_name)
        bucket = defaultdict(list)
        if isinstance(items, dict):
            iterator = items.items()
        else:
            # nếu 'items' không phải dict, bỏ qua entry này
            continue
        for _id, rec in iterator:
            try:
                lab_raw = str(rec.get("label",""))
                txt_raw = (rec.get("text") or "").strip()
            except Exception:
                continue
            if not lab_raw or not txt_raw:
                continue
            lab = MERGED_LABEL_MAP.get(lab_raw.lower())
            if not lab:
                continue
            val = normalize_space(txt_raw)
            bucket[lab].append(val)
        if bucket:
            out[base] = dict(bucket)
    return out

# =========================
# ISBN / DATE helpers
# =========================
ISBN13_FREE = re.compile(r"(?<!\d)(97[89])(?:[\-\s]?\d){9}[\-\s]?(\d)(?!\d)")
ISBN_LABELED = re.compile(r"\bISBN(?:\s*-?\s*13)?\s*[:#]?\s*([0-9][0-9\-\s]{10,})", re.I)

def isbn13_digits_only(s: str) -> Optional[str]:
    if not s: return None
    digits = re.sub(r"[^\d]", "", s)
    if len(digits) != 13: return None
    if not digits.startswith(("978","979")): return None
    return digits

def isbn13_checksum_ok(d13: str) -> bool:
    if not d13 or len(d13)!=13 or not d13.isdigit(): return False
    s = 0
    for i,ch in enumerate(d13[:12]):
        n = ord(ch) - 48
        s += n if (i%2==0) else (3*n)
    check = (10 - (s % 10)) % 10
    return check == int(d13[-1])

# ---- DATE parsing ----
DATE_LABEL_STRONG = re.compile(
    r"^\s*(publication\s*date|publish\s*date|pub\s*date|released?\s*date|date\s*published|first\s*published|date\s*of\s*publication)\s*$",
    re.I
)
DATE_LABEL_ANY = re.compile(
    r"(publication\s*date|publish\s*date|pub\s*date|released?\s*date|date\s*published|first\s*published|date\s*of\s*publication)",
    re.I
)

ORDINAL = re.compile(r"\b(\d{1,2})(st|nd|rd|th)\b", re.I)

DATE_PATTERNS = [
    "%B %d, %Y", "%b %d, %Y",
    "%d %B %Y", "%d %b %Y",
    "%B %Y", "%b %Y",
    "%Y-%m-%d", "%Y/%m/%d",
    "%m/%d/%Y", "%d/%m/%Y",
    "%Y-%m", "%Y/%m",
    "%Y",
]

def parse_date_to_iso(s: str) -> Optional[str]:
    t = normalize_space(s)
    t = ORDINAL.sub(r"\1", t)
    t = re.sub(r"(?i)\b(on|in|at|the|released|published)\b", " ", t)
    t = re.sub(r"\s+", " ", t).strip(",;: ")
    t = re.sub(r"\s*\([^)]+\)\s*$", "", t).strip()
    m = re.search(r"\b(19|20)\d{2}[-/](0[1-9]|1[0-2])[-/](0[1-9]|[12]\d|3[01])\b", t)
    if m: return m.group(0).replace("/", "-")
    m = re.search(r"\b(19|20)\d{2}[-/](0[1-9]|1[0-2])\b", t)
    if m: return m.group(0).replace("/", "-")
    for fmt in DATE_PATTERNS:
        try:
            dt = datetime.strptime(t, fmt)
            if "%d" in fmt and "%m" in fmt:
                return dt.strftime("%Y-%m-%d")
            if "%m" in fmt:
                return dt.strftime("%Y-%m")
            return dt.strftime("%Y")
        except Exception:
            continue
    m = re.search(r"\b(19|20)\d{2}\b", t)
    if m: return m.group(0)
    return None

def split_authors(raw: str) -> List[str]:
    if not raw: return []
    s = normalize_space(raw)
    s = re.sub(r"^\s*by\s+", "", s, flags=re.I)
    parts = re.split(r"\s*,\s*|\s*&\s*|\s+and\s+|;\s*", s)
    out = []
    for p in parts:
        p = re.sub(r"\s*\(.*?\)\s*$", "", p).strip(" ,;:·")
        if not p: continue
        out.append(p.title() if p.isupper() else p)
    res, seen = [], set()
    for a in out:
        low = a.lower()
        if low not in seen:
            seen.add(low); res.append(a)
    return res[:5]

# =========================
# Heuristics / Regex backoff
# =========================
def bs4_title(soup: BeautifulSoup) -> Optional[str]:
    for sel in ["h1[itemprop='name']", "h1[itemprop='headline']", "h1", "meta[property='og:title']"]:
        el = soup.select_one(sel)
        if el:
            t = (el.get("content") if isinstance(el, Tag) and el.name=="meta" else el.get_text(" ", strip=True)) or ""
            t = normalize_space(t)
            t = re.split(r"\s[\|\-–—]\s", t)[0]
            t = re.sub(r"\s*\(.*?edition.*?\)\s*$", "", t, flags=re.I)
            if t and len(t) <= 200:
                return t
    if soup.title and soup.title.string:
        t = normalize_space(soup.title.string)
        t = re.split(r"\s[\|\-–—]\s", t)[0]
        return t or None
    return None

def extract_isbn13_candidates(raw_html: str, plain: str) -> List[str]:
    cands = []
    soup = BeautifulSoup(raw_html, "lxml")
    for n in soup.select("[itemprop='isbn']"):
        t = normalize_space(n.get("content") or n.get_text(" ", strip=True))
        d = isbn13_digits_only(t)
        if d and isbn13_checksum_ok(d): cands.append(d)
    for m in soup.find_all("meta", attrs={"name": re.compile(r"^isbn$", re.I)}):
        t = normalize_space(m.get("content") or "")
        d = isbn13_digits_only(t)
        if d and isbn13_checksum_ok(d): cands.append(d)
    for row in soup.find_all(["tr","li","p","div","dd"]):
        lab = normalize_space(row.get_text(" ", strip=True))
        m = ISBN_LABELED.search(lab)
        if m:
            d = isbn13_digits_only(m.group(1))
            if d and isbn13_checksum_ok(d): cands.append(d)
    for m in ISBN13_FREE.finditer(plain):
        d = isbn13_digits_only(m.group(0))
        if d and isbn13_checksum_ok(d): cands.append(d)
    out, seen = [], set()
    for d in cands:
        if d not in seen:
            seen.add(d); out.append(d)
    return out[:1]

PUBLISHER_LABEL = re.compile(r"^\s*(publisher|imprint)\s*:?\s*$", re.I)
AUTHOR_LABEL = re.compile(r"^\s*(author|authors|by)\s*:?\s*$", re.I)

def iter_labeled_pairs(soup: BeautifulSoup):
    # tables
    for row in soup.find_all("tr"):
        th = row.find(["th","td"])
        if not th: continue
        label = normalize_space(th.get_text(" ", strip=True))
        tds = row.find_all("td")
        if tds:
            value = normalize_space(" ".join(td.get_text(" ", strip=True) for td in tds[1:]) or tds[-1].get_text(" ", strip=True))
        else:
            value = normalize_space(row.get_text(" ", strip=True))
            value = normalize_space(re.sub(r"^\s*"+re.escape(label)+r"\s*:?\s*", "", value, flags=re.I))
        if label and value:
            yield (label, value)

    # dl/dt/dd
    for dt in soup.find_all("dt"):
        label = normalize_space(dt.get_text(" ", strip=True))
        dd = dt.find_next_sibling("dd")
        if dd:
            value = normalize_space(dd.get_text(" ", strip=True))
            if label and value:
                yield (label, value)

    # li có bold/span label
    for li in soup.find_all("li"):
        bold = li.find(["strong","b"]) or li.find("span", class_=re.compile(r"a-text-bold"))
        if bold:
            label = normalize_space(bold.get_text(" ", strip=True)).strip(" :")
            rest = normalize_space(li.get_text(" ", strip=True))
            value = normalize_space(re.sub(r"^\s*"+re.escape(label)+r"\s*:?\s*", "", rest, flags=re.I))
            if label and value:
                yield (label, value)
        txt = normalize_space(li.get_text(" ", strip=True))
        m = re.match(r"^\s*([^:]{2,40})\s*:\s*(.+)$", txt)
        if m:
            label = normalize_space(m.group(1))
            value = normalize_space(m.group(2))
            yield (label, value)

def regex_backoff_candidates(raw_html: str) -> Dict[str, List[str]]:
    soup = BeautifulSoup(raw_html, "lxml")
    plain = strip_html_to_text(raw_html)
    res: Dict[str, List[str]] = {}

    # TITLE
    t = bs4_title(soup)
    if t: res["TITLE"] = [t]

    # AUTHORS
    author_cands: List[str] = []
    for a in soup.select("[itemprop='author'], [rel='author'], a.author, .contributor a, .vcard .fn, .hcard .fn"):
        txt = normalize_space(a.get_text(" ", strip=True))
        if txt: author_cands.extend(split_authors(txt))
    for label, value in iter_labeled_pairs(soup):
        if AUTHOR_LABEL.match(label) or re.search(r"\bby\b", label, re.I):
            author_cands.extend(split_authors(value))
        elif re.search(r"\bby\b", value, re.I) and not author_cands:
            vv = re.sub(r"(?i)^\s*by\s+", "", value).strip()
            author_cands.extend(split_authors(vv))
    if author_cands:
        uniq, seen = [], set()
        for x in author_cands:
            k = x.lower()
            if k not in seen:
                seen.add(k); uniq.append(x)
        res["AUTHORS"] = uniq[:5]

    # ISBN-13
    isb = extract_isbn13_candidates(raw_html, plain)
    if isb: res["ISBN_13"] = isb

    # PUBLISHER + rút date trong ngoặc nếu có
    pubs = []
    date_from_publisher = []
    for label, value in iter_labeled_pairs(soup):
        if PUBLISHER_LABEL.match(label):
            v = value
            pubs.append(v)
            for part in re.split(r"[;|•]\s*", v):
                for seg in re.findall(r"\(([^)]+)\)", part):
                    iso = parse_date_to_iso(seg)
                    if iso: date_from_publisher.append(iso)
    if not pubs:
        for n in soup.select("[itemprop='publisher'], span.publisher, .imprint"):
            txt = normalize_space(n.get_text(" ", strip=True))
            if txt: pubs.append(txt)
    if pubs:
        best = sorted(set(pubs), key=len)[0]
        res["PUBLISHER"] = [best]

    # PUBLICATION_DATE
    dates = []
    for n in soup.select("[itemprop='datePublished'], time[datetime], time[itemprop='datePublished']"):
        tval = n.get("content") or n.get("datetime") or n.get_text(" ", strip=True)
        tval = normalize_space(tval)
        iso = parse_date_to_iso(tval)
        if iso: dates.append(iso)
    for m in soup.find_all("meta", attrs={"name": re.compile(r"^(pubdate|datePublished)$", re.I)}):
        iso = parse_date_to_iso(m.get("content") or "")
        if iso: dates.append(iso)
    for m in soup.find_all("meta", attrs={"property": re.compile(r"^(books?:release_date|book:release_date|og:release_date)$", re.I)}):
        iso = parse_date_to_iso(m.get("content") or "")
        if iso: dates.append(iso)

    for label, value in iter_labeled_pairs(soup):
        if DATE_LABEL_STRONG.match(label) or DATE_LABEL_ANY.search(label):
            iso = parse_date_to_iso(value)
            if iso: dates.append(iso)

    m = re.search(r"(Published|Publication Date|Publish Date|Pub Date|Release Date|Date Published|First Published)\s*[:\-]\s*([A-Za-z0-9 ,/\\\-]+)", plain, re.I)
    if m:
        iso = parse_date_to_iso(m.group(2))
        if iso: dates.append(iso)

    for bold in soup.select("#detailBullets_feature_div li span.a-text-bold"):
        label = normalize_space(bold.get_text(" ", strip=True)).strip(" :")
        if DATE_LABEL_ANY.search(label):
            li = bold.find_parent("li") or bold.parent
            if li:
                raw = normalize_space(li.get_text(" ", strip=True))
                val = normalize_space(re.sub(r"^\s*"+re.escape(label)+r"\s*:?\s*", "", raw, flags=re.I))
                iso = parse_date_to_iso(val)
                if iso: dates.append(iso)

    dates.extend(date_from_publisher)

    if dates:
        def spec_rank(x: str) -> int:
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", x): return 3
            if re.fullmatch(r"\d{4}-\d{2}", x): return 2
            if re.fullmatch(r"\d{4}", x): return 1
            return 0
        uniq = []
        seen = set()
        for d in dates:
            if d not in seen:
                seen.add(d); uniq.append(d)
        uniq.sort(key=lambda x: (-spec_rank(x), len(x)))
        res["PUBLICATION_DATE"] = [uniq[0]]

    return res

# =========================
# Dataset & Model
# =========================
@dataclass
class Example:
    text: str
    tokens: List[str]
    input_ids: List[int]
    attention_mask: List[int]
    offset_mapping: List[Tuple[int,int]]
    labels: Optional[List[int]] = None
    file: str = ""

class DomBertDataset(Dataset):
    def __init__(self, files: List[str], tokenizer, split: str, gold_merged: Dict[str, Dict[str, List[str]]] ):
        self.items: List[Example] = []
        for fp in tqdm(files, desc=f"Build {split}"):
            raw = read_file(fp)
            flat = strip_html_to_text(raw)
            if not flat: continue
            enc = tokenizer(flat, return_offsets_mapping=True, truncation=True, padding="max_length", max_length=MAX_TOKENS)
            input_ids = enc["input_ids"]; attn = enc["attention_mask"]; offs = enc["offset_mapping"]
            labels = [LABEL2ID["O"]]*len(input_ids)
            base = os.path.basename(fp)
            gold = gold_merged.get(base, {})

            def mark_spans(lst: List[str], ent: str):
                for gtxt in lst:
                    gnorm = normalize_text(gtxt)
                    for m in re.finditer(re.escape(gnorm), normalize_text(flat)):
                        gs, ge = m.span(); started = False
                        for i,(s,e) in enumerate(offs):
                            if s==0 and e==0: continue
                            if e<=gs or s>=ge: continue
                            lab = f"I-{ent}"
                            if not started: lab = f"B-{ent}"; started=True
                            labels[i] = LABEL2ID.get(lab, LABEL2ID["O"])

            for lab in PRESENCE_LABELS:
                vals = gold.get(lab, [])
                mark_spans(vals, lab)

            self.items.append(Example(flat, tokenizer.convert_ids_to_tokens(input_ids), input_ids, attn, [(int(s),int(e)) for (s,e) in offs], labels, fp))
    def __len__(self): return len(self.items)
    def __getitem__(self, idx): return self.items[idx]

class DomBert(nn.Module):
    def __init__(self, base_model: str, num_labels: int):
        super().__init__()
        self.config = AutoConfig.from_pretrained(base_model)
        self.bert   = AutoModel.from_pretrained(base_model, config=self.config)
        H = self.config.hidden_size
        self.dropout  = nn.Dropout(0.1)
        self.cls      = nn.Linear(H, num_labels)
    def forward(self, input_ids, attention_mask, labels=None):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        logits  = self.cls(self.dropout(out))
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
        return logits, loss

def collate(batch: List[Example]):
    input_ids = torch.tensor([ex.input_ids for ex in batch], dtype=torch.long)
    attn      = torch.tensor([ex.attention_mask for ex in batch], dtype=torch.long)
    labels = torch.tensor([ex.labels for ex in batch], dtype=torch.long) if batch[0].labels is not None else None
    meta = [{"file": ex.file, "offsets": ex.offset_mapping, "text": ex.text} for ex in batch]
    return input_ids, attn, labels, meta

# =========================
# Decode & Metrics
# =========================
def decode_bio_to_sets(meta, logits) -> Dict[str, List[str]]:
    text = meta["text"]; offsets = meta["offsets"]
    pred_ids = logits.argmax(-1).tolist()
    spans = []
    cur_lab=None; cur_s=None; cur_e=None
    for pid,(s,e) in zip(pred_ids, offsets):
        if s==0 and e==0:
            if cur_lab is not None: spans.append((cur_lab, cur_s, cur_e)); cur_lab=None
            continue
        lab = ID2LABEL.get(pid,"O")
        if lab=="O":
            if cur_lab is not None: spans.append((cur_lab, cur_s, cur_e)); cur_lab=None
            continue
        if lab.startswith("B-"):
            if cur_lab is not None: spans.append((cur_lab, cur_s, cur_e))
            cur_lab = lab[2:]; cur_s=s; cur_e=e
        elif lab.startswith("I-"):
            l2=lab[2:]
            if cur_lab==l2: cur_e=e
            else: cur_lab=l2; cur_s=s; cur_e=e
    if cur_lab is not None: spans.append((cur_lab, cur_s, cur_e))

    out = defaultdict(list)
    for lab,s,e in spans:
        val = normalize_space(text[s:e])
        if lab=="ISBN_13":
            d = isbn13_digits_only(val)
            if d and isbn13_checksum_ok(d): val = d
            else:
                m = ISBN13_FREE.search(val)
                if m:
                    d2 = isbn13_digits_only(m.group(0))
                    if d2 and isbn13_checksum_ok(d2): val = d2
        if lab=="PUBLICATION_DATE":
            iso = parse_date_to_iso(val)
            if iso: val = iso
        if lab=="AUTHORS":
            vals = split_authors(val)
            for v in vals:
                if v: out[lab].append(v)
            continue
        if val: out[lab].append(val)
    return {k: sorted(set(v)) for k,v in out.items()}

def eval_presence_for_items(items: List[Example], perfile_preds: Dict[str, Dict[str, List[str]]], gold_merged: Dict[str, Dict[str, List[str]]]) -> Tuple[float,float,float,float,float,float]:
    den = {lab: 0 for lab in PRESENCE_LABELS}
    sums = {lab: 0 for lab in PRESENCE_LABELS}
    den_all5 = 0
    all5_sum = 0
    for ex in items:
        base = os.path.basename(ex.file)
        gold = gold_merged.get(base)
        if gold is None:
            continue
        preds = perfile_preds.get(ex.file, {})
        flags = []
        eligible_all5 = True
        for lab in PRESENCE_LABELS:
            g_has = gold_has_field(gold, lab)
            if g_has:
                den[lab] += 1
                p_has = bool(preds.get(lab))
                pres = 100 if p_has else 0
                sums[lab] += pres
                flags.append(pres)
            else:
                eligible_all5 = False
        if eligible_all5:
            den_all5 += 1
            all5 = 100 if all(p == 100 for p in flags) and len(flags) == len(PRESENCE_LABELS) else 0
            all5_sum += all5
    def avg(total, d):
        return (total/d) if d>0 else 0.0
    return (
        avg(sums['TITLE'], den['TITLE']),
        avg(sums['AUTHORS'], den['AUTHORS']),
        avg(sums['ISBN_13'], den['ISBN_13']),
        avg(sums['PUBLISHER'], den['PUBLISHER']),
        avg(sums['PUBLICATION_DATE'], den['PUBLICATION_DATE']),
        avg(all5_sum, den_all5)
    )

# =========================
# Train / Infer
# =========================
def _join_authors(vals: List[str]) -> str:
    if not vals: return ""
    return "; ".join(vals[:5])

def run_inference_collect_preds(model, loader, device) -> Dict[str, Dict[str, List[str]]]:
    perfile = {}
    model.eval()
    with torch.no_grad():
        for input_ids, attn, labels, meta in loader:
            input_ids = input_ids.to(device); attn = attn.to(device)
            logits,_ = model(input_ids=input_ids, attention_mask=attn, labels=None)
            dec = decode_bio_to_sets(meta[0], logits[0].cpu())

            if USE_REGEX_BACKOFF:
                raw = read_file(meta[0]["file"]) if os.path.isfile(meta[0]["file"]) else ""
                rb = regex_backoff_candidates(raw)
                for lab in PRESENCE_LABELS:
                    if not dec.get(lab) and rb.get(lab):
                        dec[lab] = rb[lab]

            if dec.get("ISBN_13"):
                d = isbn13_digits_only(dec["ISBN_13"][0])
                if d and isbn13_checksum_ok(d):
                    dec["ISBN_13"] = [d]
            if dec.get("PUBLICATION_DATE"):
                iso = parse_date_to_iso(dec["PUBLICATION_DATE"][0])
                if iso: dec["PUBLICATION_DATE"] = [iso]

            perfile[meta[0]["file"]] = dec
    return perfile

def train_one_seed(seed: int):
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    files = list_html_files(HTML_DIR)
    if not files: raise RuntimeError(f"No HTML in {HTML_DIR}")
    train_files, test_files = deterministic_split(files, seed, TRAIN_RATIO)
    train_sub, val_files = deterministic_subsplit(train_files, seed, VAL_RATIO)

    gold_merged = load_merged_gold(MERGED_GOLD)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)

    ds_train = DomBertDataset(train_sub, tokenizer, "train", gold_merged)
    ds_val   = DomBertDataset(val_files,  tokenizer, "val",   gold_merged)
    ds_test  = DomBertDataset(test_files, tokenizer, "test",  gold_merged)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DomBert(BASE_MODEL, num_labels=len(LABELS)).to(device)

    train_loader = DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)
    val_loader   = DataLoader(ds_val,   batch_size=1, shuffle=False, collate_fn=collate)
    test_loader  = DataLoader(ds_test,  batch_size=1, shuffle=False, collate_fn=collate)

    t_steps = max(1, len(train_loader)*MAX_EPOCHS)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    sch = get_linear_schedule_with_warmup(opt, int(WARMUP_RATIO*t_steps), t_steps)

    best_metric = None; best_state = None; patience = 0

    for ep in range(1, MAX_EPOCHS+1):
        model.train()
        pbar = tqdm(train_loader, desc=f"Seed {seed} Train ep{ep}")
        for input_ids, attn, labels, meta in pbar:
            input_ids = input_ids.to(device); attn = attn.to(device); labels = labels.to(device)
            opt.zero_grad()
            _, loss = model(input_ids=input_ids, attention_mask=attn, labels=labels)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); pbar.set_postfix(loss=float(loss))

        # Validate via presence
        val_preds = run_inference_collect_preds(model, val_loader, device)
        vt, va, visbn, vpub, vdate, vall5 = eval_presence_for_items(ds_val.items, val_preds, gold_merged)

        current = vall5 if ES_MONITOR=="presence" else 0.0
        if best_metric is None or current > best_metric + ES_MIN_DELTA*100.0:
            best_metric = current; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}; patience = 0
        else:
            patience += 1
            if patience >= ES_PATIENCE:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    ckpt_dir = os.path.join(SAVE_CKPT_DIR, f"{DOMAIN.lower()}_seed{seed}")
    pathlib.Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(ckpt_dir, "pytorch_model.bin"))

    # TEST inference + presence + CSV rộng
    infer_and_eval_presence(seed, ds_test, tokenizer, model, test_loader, gold_merged)

def infer_and_eval_presence(seed: int, ds_test: 'DomBertDataset', tokenizer, model, loader, gold_merged):
    ensure_dir(OUT_DIR)
    device = next(model.parameters()).device

    pred_wide_csv = os.path.join(OUT_DIR, f"{DOMAIN.lower()}_seed{seed}_pred_wide.csv")
    met_csv       = os.path.join(OUT_DIR, f"{DOMAIN.lower()}_seed{seed}_metrics_presence.csv")

    perfile = {}
    with open(pred_wide_csv, "w", newline="", encoding="utf-8") as fw:
        w = csv.writer(fw); w.writerow(["file","title","authors","isbn_13","publisher","publication_date"])
        model.eval();
        with torch.no_grad():
            for input_ids, attn, labels, meta in tqdm(loader, desc=f"Seed {seed} Infer"):
                input_ids = input_ids.to(device); attn = attn.to(device)
                logits,_ = model(input_ids=input_ids, attention_mask=attn, labels=None)
                dec = decode_bio_to_sets(meta[0], logits[0].cpu())
                if USE_REGEX_BACKOFF:
                    raw = read_file(meta[0]["file"]) if os.path.isfile(meta[0]["file"]) else ""
                    rb = regex_backoff_candidates(raw)
                    for lab in PRESENCE_LABELS:
                        if not dec.get(lab) and rb.get(lab):
                            dec[lab] = rb[lab]
                if dec.get("ISBN_13"):
                    d = isbn13_digits_only(dec["ISBN_13"][0])
                    if d and isbn13_checksum_ok(d):
                        dec["ISBN_13"] = [d]
                if dec.get("PUBLICATION_DATE"):
                    iso = parse_date_to_iso(dec["PUBLICATION_DATE"][0])
                    if iso: dec["PUBLICATION_DATE"] = [iso]
                perfile[meta[0]["file"]] = dec

                def _get1(lab):
                    return dec.get(lab, [""])[0] if dec.get(lab) else ""
                w.writerow([meta[0]["file"],
                            _get1("TITLE"),
                            "; ".join(dec.get("AUTHORS", [])[:5]),
                            _get1("ISBN_13"),
                            _get1("PUBLISHER"),
                            _get1("PUBLICATION_DATE")])

    print(f"[{DOMAIN}] Seed {seed} wide predictions → {pred_wide_csv}")

    with open(met_csv, "w", newline="", encoding="utf-8") as fw:
        w = csv.writer(fw)
        w.writerow(["seed","file","title_presence","authors_presence","isbn_presence","publisher_presence","pubdate_presence","all5_presence"])

        den = {lab: 0 for lab in PRESENCE_LABELS}
        sums = {lab: 0 for lab in PRESENCE_LABELS}
        den_all5 = 0
        all5_sum = 0

        for ex in ds_test.items:
            base = os.path.basename(ex.file)
            gold = gold_merged.get(base)
            if gold is None:
                continue
            preds = perfile.get(ex.file, {})

            row_vals = {}
            flags = []
            eligible_all5 = True

            for lab in PRESENCE_LABELS:
                g_has = gold_has_field(gold, lab)
                if g_has:
                    den[lab] += 1
                    p_has = bool(preds.get(lab))
                    pres = 100 if p_has else 0
                    sums[lab] += pres
                    row_vals[lab] = pres
                    flags.append(pres)
                else:
                    row_vals[lab] = ''
                    eligible_all5 = False

            if eligible_all5:
                den_all5 += 1
                all5 = 100 if all(p == 100 for p in flags) and len(flags) == 5 else 0
                all5_sum += all5
                all5_cell = all5
            else:
                all5_cell = ''

            w.writerow([seed, ex.file,
                        row_vals.get("TITLE",""),
                        row_vals.get("AUTHORS",""),
                        row_vals.get("ISBN_13",""),
                        row_vals.get("PUBLISHER",""),
                        row_vals.get("PUBLICATION_DATE",""),
                        all5_cell])

        def avg(total, d):
            return f"{(total/d):.2f}" if d>0 else "0.00"
        w.writerow([seed, "__SUMMARY__",
                    avg(sums['TITLE'], den['TITLE']),
                    avg(sums['AUTHORS'], den['AUTHORS']),
                    avg(sums['ISBN_13'], den['ISBN_13']),
                    avg(sums['PUBLISHER'], den['PUBLISHER']),
                    avg(sums['PUBLICATION_DATE'], den['PUBLICATION_DATE']),
                    avg(all5_sum, den_all5)])

    print(f"[{DOMAIN}] Seed {seed} presence metrics → {met_csv}")

# =========================
# Aggregate across seeds
# =========================
def aggregate_presence_across_seeds(out_dir: str, seeds: List[int]):
    def _pick(row: dict, options) -> Optional[str]:
        for k in options:
            if k in row and row[k] not in (None, ""):
                return row[k]
        return None

    def _tofloat(x) -> float:
        try:
            return float(str(x).strip())
        except Exception:
            return 0.0

    # Chấp nhận nhiều biến thể tên cột (tùy script trước đó ghi ra)
    COLS = {
        "title":     ["title_presence", "mean_title_presence", "TITLE", "title"],
        "authors":   ["authors_presence", "mean_authors_presence", "AUTHORS", "authors"],
        "isbn":      ["isbn_presence", "isbn13_presence", "isbn_13_presence", "mean_isbn_presence", "ISBN", "ISBN_13", "isbn"],
        "publisher": ["publisher_presence", "mean_publisher_presence", "PUBLISHER", "publisher"],
        "pubdate":   ["pubdate_presence", "publication_date_presence", "mean_pubdate_presence", "PUBLICATION_DATE", "pubdate"],
        "all5":      ["all5_presence", "mean_all5_presence", "ALL5", "all5"],
    }

    summaries = []
    for sd in seeds:
        p = os.path.join(out_dir, f"{DOMAIN.lower()}_seed{sd}_metrics_presence.csv")
        if not os.path.isfile(p):
            continue
        with open(p, "r", encoding="utf-8") as fr:
            reader = csv.DictReader(fr)
            for row in reader:
                fval = (row.get("file") or "").strip().lower()
                if fval in ("__summary__", "__summary__", "__summary__".lower()):
                    summaries.append({
                        "seed": sd,
                        "title":     _tofloat(_pick(row, COLS["title"])),
                        "authors":   _tofloat(_pick(row, COLS["authors"])),
                        "isbn":      _tofloat(_pick(row, COLS["isbn"])),
                        "publisher": _tofloat(_pick(row, COLS["publisher"])),
                        "pubdate":   _tofloat(_pick(row, COLS["pubdate"])),
                        "all5":      _tofloat(_pick(row, COLS["all5"])),
                    })

    if not summaries:
        print("No presence summaries to aggregate.")
        return

    # ---- Per-seed summary CSV ----
    sum_csv = os.path.join(out_dir, f"{DOMAIN.lower()}_presence_summary.csv")
    with open(sum_csv, "w", newline="", encoding="utf-8") as fw:
        w = csv.writer(fw)
        w.writerow(["seed","mean_title_presence","mean_authors_presence","mean_isbn_presence",
                    "mean_publisher_presence","mean_pubdate_presence","mean_all5_presence"])
        for r in sorted(summaries, key=lambda x: x["seed"]):
            w.writerow([r["seed"],
                        f"{r['title']:.2f}",
                        f"{r['authors']:.2f}",
                        f"{r['isbn']:.2f}",
                        f"{r['publisher']:.2f}",
                        f"{r['pubdate']:.2f}",
                        f"{r['all5']:.2f}"])

    titles = [r["title"] for r in summaries]
    authors= [r["authors"] for r in summaries]
    isbns  = [r["isbn"] for r in summaries]
    pubs   = [r["publisher"] for r in summaries]
    dates  = [r["pubdate"] for r in summaries]
    alls   = [r["all5"] for r in summaries]

    # ---- Aggregate CSV ----
    agg_csv = os.path.join(out_dir, f"{DOMAIN.lower()}_presence_aggregate.csv")
    with open(agg_csv, "w", newline="", encoding="utf-8") as fw:
        w = csv.writer(fw)
        w.writerow(["domain","seeds",
                    "mean_title","mean_authors","mean_isbn","mean_publisher","mean_pubdate","mean_all5",
                    "std_title","std_authors","std_isbn","std_publisher","std_pubdate","std_all5",
                    "note"])
        seeds_str = ",".join(str(r["seed"]) for r in sorted(summaries, key=lambda x: x["seed"]))
        w.writerow([
            DOMAIN,
            seeds_str,
            f"{statistics.mean(titles):.2f}",
            f"{statistics.mean(authors):.2f}",
            f"{statistics.mean(isbns):.2f}",
            f"{statistics.mean(pubs):.2f}",
            f"{statistics.mean(dates):.2f}",
            f"{statistics.mean(alls):.2f}",
            f"{(statistics.pstdev(titles) if len(titles)>1 else 0.0):.2f}",
            f"{(statistics.pstdev(authors) if len(authors)>1 else 0.0):.2f}",
            f"{(statistics.pstdev(isbns) if len(isbns)>1 else 0.0):.2f}",
            f"{(statistics.pstdev(pubs)   if len(pubs)>1   else 0.0):.2f}",
            f"{(statistics.pstdev(dates)  if len(dates)>1  else 0.0):.2f}",
            f"{(statistics.pstdev(alls)   if len(alls)>1   else 0.0):.2f}",
            "Presence on test files with gold; TITLE/AUTHORS/ISBN_13/PUBLISHER/PUBLICATION_DATE + ALL5"
        ])

    print(f"✓ Wrote per-seed presence summary: {sum_csv}")
    print(f"✓ Wrote presence aggregate:       {agg_csv}")


# =========================
# Main
# =========================
def main():
    pathlib.Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    files = list_html_files(HTML_DIR)
    if not files:
        raise RuntimeError(f"No HTML in {HTML_DIR}")
    for sd in SEEDS:
        train_one_seed(sd)
    aggregate_presence_across_seeds(OUT_DIR, SEEDS)

if __name__ == "__main__":
    main()
