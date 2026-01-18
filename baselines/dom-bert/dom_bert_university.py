#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
DOM+BERT for University IE (NAME, WEBSITE, PHONE, TYPE)
- DOM-first extraction with robust backoff for university pages (microdata, dt/dd, links)
- WEBSITE canonicalization to the root domain
- PHONE normalization (US/CA)
- TYPE normalization (Public/Private/For-profit/Nonprofit/Community College/Research University/…)
- Presence metrics (NAME/WEBSITE/PHONE/TYPE + ALL4)
- Per-seed training with early stopping by presence
- Outputs:
   - dombert_out/university_seed{seed}_pred_wide.csv
   - dombert_out/university_seed{seed}_metrics_presence.csv
   - dombert_out/university_presence_summary.csv
   - dombert_out/university_presence_aggregate.csv
"""

import os, re, csv, json, glob, math, hashlib, html, pathlib, random, statistics
from typing import List, Tuple, Dict, Any, Optional
from dataclasses import dataclass
from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoConfig, AutoModel, get_linear_schedule_with_warmup

from bs4 import BeautifulSoup
from bs4.element import Tag, NavigableString
from tqdm import tqdm
from urllib.parse import urlparse, urljoin

# =========================
# CONFIG
# =========================
DOMAIN         = "University"
HTML_DIR       = "university_html"
MERGED_GOLD    = "university_gt_merged.json"   # merged JSON optional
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
    "B-NAME", "I-NAME",
    "B-WEBSITE", "I-WEBSITE",
    "B-PHONE", "I-PHONE",
    "B-TYPE", "I-TYPE",
]
LABEL2ID = {lab:i for i,lab in enumerate(LABELS)}
ID2LABEL = {i:lab for lab,i in LABEL2ID.items()}

PRESENCE_LABELS = ["NAME","WEBSITE","PHONE","TYPE"]

# =========================
# Utils
# =========================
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
    txt = re.sub(r"<!--.*?-->", " ", raw_html, flags=re.DOTALL)
    txt = re.sub(r"<script.*?>.*?</script>", " ", txt, flags=re.DOTALL|re.IGNORECASE)
    txt = re.sub(r"<style.*?>.*?</style>",  " ", txt, flags=re.DOTALL|re.IGNORECASE)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = html.unescape(txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt

def normalize_space(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())

def normalize_text(s: str) -> str:
    return normalize_space(s).lower()

def ensure_dir(p: str):
    pathlib.Path(p).mkdir(parents=True, exist_ok=True)

# =========================
# Gold loading / alias map
# =========================
MERGED_LABEL_MAP = {
    "name":"NAME","title":"NAME","organization":"NAME","university":"NAME","college":"NAME",
    "website":"WEBSITE","url":"WEBSITE","homepage":"WEBSITE","official_site":"WEBSITE",
    "phone":"PHONE","telephone":"PHONE","tel":"PHONE",
    "type":"TYPE","control":"TYPE","institution_type":"TYPE","school_type":"TYPE",
}

def load_merged_gold(path: str) -> Dict[str, Dict[str, List[str]]]:
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    out: Dict[str, Dict[str, List[str]]] = {}
    for html_name, items in (obj or {}).items():
        base = os.path.basename(html_name)
        bucket = defaultdict(list)
        for _id, rec in (items or {}).items():
            lab_raw = str(rec.get("label",""))
            txt_raw = (rec.get("text") or "").strip()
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

GOLD_ALIASES = {
    "NAME": {"name","title","organization","university","college"},
    "WEBSITE": {"website","url","homepage","official_site"},
    "PHONE": {"phone","telephone","tel"},
    "TYPE": {"type","control","institution_type","school_type"}
}

def gold_has_field(gold: Dict[str, List[str]], lab: str) -> bool:
    if lab in gold and gold[lab]:
        return True
    aliases = GOLD_ALIASES.get(lab, set())
    for a in aliases:
        if a in gold and gold[a]:
            return True
    return False

# =========================
# Heuristics / Regex backoff
# =========================

# ---- WEBSITE helpers ----
URL_RE = re.compile(r"(https?://[^\s\"'>)]+)", re.I)

def canonical_homepage(url: str) -> Optional[str]:
    if not url: return None
    try:
        pu = urlparse(url)
        if not pu.scheme or not pu.netloc:
            return None
        # strip to root homepage
        root = f"{pu.scheme}://{pu.netloc}/"
        # common tracking/query removed
        return root
    except Exception:
        return None

def prefer_university_domain(urls: List[str]) -> Optional[str]:
    """Pick a plausible university homepage (avoid social, maps, directory)."""
    bad_hosts = ("facebook.com","twitter.com","instagram.com","linkedin.com","youtube.com",
                 "google.com","goo.gl","maps.google.","mapquest.","yelp.","tripadvisor.")
    best = None
    for u in urls:
        try:
            pu = urlparse(u)
            host = pu.netloc.lower()
            if any(b in host for b in bad_hosts):
                continue
            # prefer .edu/.ac.xx or contains 'univ'/'college'
            score = 0
            if host.endswith(".edu") or ".ac." in host: score += 3
            if any(k in host for k in ["univ","college","poly","institute"]): score += 2
            if not best or score > best[0]:
                best = (score, u)
        except Exception:
            continue
    if best: return best[1]
    return urls[0] if urls else None

# ---- PHONE helpers ----
PHONE_RE = re.compile(
    r"(?:\+1[\s\-\.]?)?(?:\(?\d{3}\)?[\s\-\.]?\d{3}[\s\-\.]?\d{4})"
)

def clean_phone(raw: str) -> Optional[str]:
    if not raw: return None
    m = PHONE_RE.search(raw)
    if not m: return None
    s = m.group(0)
    digits = re.sub(r"[^\d]", "", s)
    if len(digits)==11 and digits.startswith("1"):
        digits = digits[1:]
    if len(digits)==10:
        return f"({digits[0:3]}) {digits[3:6]}-{digits[6:10]}"
    return re.sub(r"\s+", " ", s).strip()

# ---- TYPE helpers ----
TYPE_CANON = {
    "public":"Public",
    "private":"Private",
    "for-profit":"For-profit",
    "for profit":"For-profit",
    "nonprofit":"Nonprofit",
    "not-for-profit":"Nonprofit",
    "community college":"Community College",
    "junior college":"Community College",
    "liberal arts college":"Liberal Arts College",
    "research university":"Research University",
    "technical institute":"Technical Institute",
    "polytechnic":"Polytechnic",
    "institute of technology":"Technical Institute",
}

TYPE_LABEL = re.compile(r"^\s*(type|control|institution type|school type|institutional control)\s*:?\s*$", re.I)

def canon_type(s: str) -> Optional[str]:
    if not s: return None
    sl = s.lower()
    # look for key phrases
    if "public" in sl: return "Public"
    if "private" in sl and "non" not in sl: return "Private"
    if "for-profit" in sl or "for profit" in sl: return "For-profit"
    if "not-for-profit" in sl or "nonprofit" in sl: return "Nonprofit"
    if "community college" in sl or "junior college" in sl: return "Community College"
    if "liberal arts college" in sl: return "Liberal Arts College"
    if "research university" in sl: return "Research University"
    if "polytechnic" in sl: return "Polytechnic"
    if "institute of technology" in sl or "technical institute" in sl: return "Technical Institute"
    # heuristic: contains 'university' or 'college'
    if "university" in sl and "research" in sl: return "Research University"
    if "college" in sl and "liberal" in sl: return "Liberal Arts College"
    if "college" in sl and "community" in sl: return "Community College"
    # fallback: capitalize words
    m = re.match(r"[A-Za-z][A-Za-z \-]+", s.strip())
    return m.group(0).title() if m else None

# ---- BS4 extractors ----
def bs4_name(soup: BeautifulSoup) -> Optional[str]:
    # Common top title/name spots
    for sel in ["h1[itemprop='name']", "h1.org", "h1.university-name", "h1.page-title", "h1", ".inst-name", ".institution-name"]:
        el = soup.select_one(sel)
        if el:
            t = normalize_space(el.get_text(" ", strip=True))
            if t: return t
    m = soup.find("meta", attrs={"property":"og:title"})
    if m and m.get("content"):
        t = normalize_space(m["content"]).split("|")[0].split(" - ")[0]
        return t
    if soup.title and soup.title.string:
        t = normalize_space(soup.title.string).split("|")[0].split(" - ")[0]
        return t
    return None

def bs4_phone(soup: BeautifulSoup) -> Optional[str]:
    # direct microdata/classes
    for sel in [".tel", ".phone", "[itemprop='telephone']", "a[href^='tel:']"]:
        for el in soup.select(sel):
            txt = normalize_space(el.get_text(" ", strip=True) or el.get("href",""))
            ph = clean_phone(txt)
            if ph: return ph
    # labeled dt/dd
    for dt in soup.find_all("dt"):
        if re.match(r"^\s*phone\s*:?\s*$", normalize_space(dt.get_text(" ", strip=True)), re.I):
            dd = dt.find_next_sibling("dd")
            if dd:
                ph = clean_phone(dd.get_text(" ", strip=True))
                if ph: return ph
    # any text sweep
    txt = normalize_space(soup.get_text(" ", strip=True))
    return clean_phone(txt)

def bs4_website(soup: BeautifulSoup, base_url_guess: Optional[str]) -> Optional[str]:
    urls = []

    # microdata / typical link containers
    for sel in [
        "a[itemprop='url']",
        "a.website", "a.official-site", "a.homepage",
        "link[rel='home']", "link[rel='homepage']",
    ]:
        for el in soup.select(sel):
            href = el.get("href")
            if href:
                urls.append(href)

    # anchor by text
    anchor_texts = re.compile(r"^\s*(official\s+site|official\s+website|visit\s+website|website|homepage)\s*$", re.I)
    for a in soup.find_all("a"):
        txt = normalize_space(a.get_text(" ", strip=True))
        if anchor_texts.match(txt):
            href = a.get("href")
            if href: urls.append(href)

    # canonical link as fallback
    link_canon = soup.find("link", attrs={"rel":"canonical"})
    if link_canon and link_canon.get("href"):
        urls.append(link_canon["href"])

    # text sweep: raw url
    txt = normalize_space(soup.get_text(" ", strip=True))
    for m in URL_RE.finditer(txt):
        urls.append(m.group(1))

    # make absolute if needed
    abs_urls = []
    for u in urls:
        if not u: continue
        if base_url_guess and not urlparse(u).netloc:
            abs_urls.append(urljoin(base_url_guess, u))
        else:
            abs_urls.append(u)

    if not abs_urls: return None
    picked = prefer_university_domain(abs_urls)
    if not picked: picked = abs_urls[0]
    root = canonical_homepage(picked)
    return root or picked

def bs4_type(soup: BeautifulSoup) -> Optional[str]:
    # dt/dd labeled fields
    for dt in soup.find_all("dt"):
        label = normalize_space(dt.get_text(" ", strip=True))
        if TYPE_LABEL.match(label):
            dd = dt.find_next_sibling("dd")
            if dd:
                val = normalize_space(dd.get_text(" ", strip=True))
                can = canon_type(val)
                if can: return can

    # tables
    for row in soup.find_all("tr"):
        th = row.find(["th","td"])
        if not th: continue
        label = normalize_space(th.get_text(" ", strip=True))
        if TYPE_LABEL.match(label):
            tds = row.find_all("td")
            val = normalize_space(" ".join(td.get_text(" ", strip=True) for td in tds[1:]) or (tds[-1].get_text(" ", strip=True) if tds else ""))
            can = canon_type(val)
            if can: return can

    # text sweep (look for "Type:"/ "Control:")
    txt = normalize_space(soup.get_text(" ", strip=True))
    for m in re.finditer(r"(Type|Control|Institution(?:al)? Type|School Type)\s*[:\-]\s*([^\|;\n]+)", txt, flags=re.I):
        cand = canon_type(m.group(2))
        if cand: return cand

    # generic inference
    # e.g., "Public university in ..." or "Private liberal arts college"
    m = re.search(r"\b(public|private)\b.*?\b(university|college)\b", txt, re.I)
    if m:
        cand = canon_type(m.group(0))
        if cand: return cand
    m = re.search(r"\b(community college|liberal arts college|research university|polytechnic|institute of technology|technical institute)\b", txt, re.I)
    if m:
        cand = canon_type(m.group(0))
        if cand: return cand

    return None

def guess_base_url_from_html_path(html_path: str) -> Optional[str]:
    # crude heuristic: if the html filename contains a domain we can use it
    base = os.path.basename(html_path)
    m = re.search(r"(https?__)?([A-Za-z0-9\-\.]+\.[A-Za-z]{2,})(?:_|-)", base)
    if m:
        dom = m.group(2)
        return f"https://{dom}/"
    return None

def regex_backoff_candidates(raw_html: str, html_path: str) -> Dict[str, List[str]]:
    soup = BeautifulSoup(raw_html, "lxml")
    res = {}

    nm = bs4_name(soup)
    if nm: res["NAME"] = [nm]

    ph = bs4_phone(soup)
    if ph: res["PHONE"] = [ph]

    base_guess = guess_base_url_from_html_path(html_path)
    web = bs4_website(soup, base_guess)
    if web: res["WEBSITE"] = [web]

    tp = bs4_type(soup)
    if tp: res["TYPE"] = [tp]

    return res

# =========================
# Dataset & Model (simple sequence labeller; presence relies on backoff)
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
# Decode & Metrics (presence with gold-based denominators)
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
        if lab=="WEBSITE":
            # try to normalize website span as URL if it looks like one
            m = URL_RE.search(val)
            if m:
                val = canonical_homepage(m.group(1)) or m.group(1)
        if lab=="TYPE":
            can = canon_type(val)
            if can: val = can
        if lab=="PHONE":
            ph = clean_phone(val)
            if ph: val = ph
        if val: out[lab].append(val)
    return {k: sorted(set(v)) for k,v in out.items()}

def eval_presence_for_items(items: List[Example], perfile_preds: Dict[str, Dict[str, List[str]]], gold_merged: Dict[str, Dict[str, List[str]]]) -> Tuple[float,float,float,float,float]:
    den = {lab: 0 for lab in PRESENCE_LABELS}
    sums = {lab: 0 for lab in PRESENCE_LABELS}
    den_all4 = 0
    all4_sum = 0
    for ex in items:
        base = os.path.basename(ex.file)
        gold = gold_merged.get(base)
        if gold is None:
            continue
        preds = perfile_preds.get(ex.file, {})
        flags = []
        eligible_all4 = True
        for lab in PRESENCE_LABELS:
            g_has = gold_has_field(gold, lab)
            if g_has:
                den[lab] += 1
                p_has = bool(preds.get(lab))
                pres = 100 if p_has else 0
                sums[lab] += pres
                flags.append(pres)
            else:
                eligible_all4 = False
        if eligible_all4:
            den_all4 += 1
            all4 = 100 if all(p == 100 for p in flags) and len(flags) == len(PRESENCE_LABELS) else 0
            all4_sum += all4
    def avg(total, d):
        return (total/d) if d>0 else 0.0
    return (
        avg(sums['NAME'], den['NAME']),
        avg(sums['WEBSITE'], den['WEBSITE']),
        avg(sums['PHONE'], den['PHONE']),
        avg(sums['TYPE'], den['TYPE']),
        avg(all4_sum, den_all4)
    )

# =========================
# Train / Infer
# =========================
def _format_website(vals: List[str]) -> str:
    if not vals: return ""
    root = canonical_homepage(vals[0]) or vals[0]
    return root

def _format_phone(vals: List[str]) -> str:
    if not vals: return ""
    return clean_phone(vals[0]) or vals[0]

def _format_type(vals: List[str]) -> str:
    if not vals: return ""
    can = canon_type(vals[0]) or vals[0]
    return can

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
                rb = regex_backoff_candidates(raw, meta[0]["file"])
                for lab in PRESENCE_LABELS:
                    if not dec.get(lab) and rb.get(lab):
                        dec[lab] = rb[lab]

            # light canonicalization
            if dec.get("WEBSITE"):
                dec["WEBSITE"] = [canonical_homepage(dec["WEBSITE"][0]) or dec["WEBSITE"][0]]
            if dec.get("PHONE"):
                ph = clean_phone("; ".join(dec["PHONE"]))
                if ph: dec["PHONE"] = [ph]
            if dec.get("TYPE"):
                dec["TYPE"] = [canon_type(dec["TYPE"][0]) or dec["TYPE"][0]]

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

        # quick validation via presence on val set
        val_preds = run_inference_collect_preds(model, val_loader, device)
        vn, vw, vp, vt, vall4 = eval_presence_for_items(ds_val.items, val_preds, gold_merged)

        current = vall4 if ES_MONITOR=="presence" else 0.0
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

    # 1) Save wide preds
    perfile = {}
    with open(pred_wide_csv, "w", newline="", encoding="utf-8") as fw:
        w = csv.writer(fw); w.writerow(["file","name","website","phone","type"])
        model.eval();
        with torch.no_grad():
            for input_ids, attn, labels, meta in tqdm(loader, desc=f"Seed {seed} Infer"):
                input_ids = input_ids.to(device); attn = attn.to(device)
                logits,_ = model(input_ids=input_ids, attention_mask=attn, labels=None)
                dec = decode_bio_to_sets(meta[0], logits[0].cpu())
                if USE_REGEX_BACKOFF:
                    raw = read_file(meta[0]["file"]) if os.path.isfile(meta[0]["file"]) else ""
                    rb = regex_backoff_candidates(raw, meta[0]["file"])
                    for lab in PRESENCE_LABELS:
                        if not dec.get(lab) and rb.get(lab):
                            dec[lab] = rb[lab]
                # canonicalize
                if dec.get("WEBSITE"):
                    dec["WEBSITE"] = [canonical_homepage(dec["WEBSITE"][0]) or dec["WEBSITE"][0]]
                if dec.get("PHONE"):
                    ph = clean_phone("; ".join(dec["PHONE"]))
                    if ph: dec["PHONE"] = [ph]
                if dec.get("TYPE"):
                    dec["TYPE"] = [canon_type(dec["TYPE"][0]) or dec["TYPE"][0]]
                perfile[meta[0]["file"]] = dec

                def _join(lab):
                    vals = dec.get(lab, [])
                    if lab=="WEBSITE": return _format_website(vals)
                    if lab=="PHONE":   return _format_phone(vals)
                    if lab=="TYPE":    return _format_type(vals)
                    return "; ".join(sorted(set(vals[:2])))
                w.writerow([meta[0]["file"], _join("NAME"), _join("WEBSITE"), _join("PHONE"), _join("TYPE")])

    print(f"[{DOMAIN}] Seed {seed} wide predictions → {pred_wide_csv}")

    # 2) Metrics — presence with gold-based denominators
    with open(met_csv, "w", newline="", encoding="utf-8") as fw:
        w = csv.writer(fw)
        w.writerow(["seed","file","name_presence","website_presence","phone_presence","type_presence","all4_presence"])

        den = {lab: 0 for lab in PRESENCE_LABELS}
        sums = {lab: 0 for lab in PRESENCE_LABELS}
        den_all4 = 0
        all4_sum = 0

        for ex in ds_test.items:
            base = os.path.basename(ex.file)
            gold = gold_merged.get(base)
            if gold is None:
                continue
            preds = perfile.get(ex.file, {})

            row_vals = {}
            flags = []
            eligible_all4 = True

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
                    eligible_all4 = False

            if eligible_all4:
                den_all4 += 1
                all4 = 100 if all(p == 100 for p in flags) and len(flags) == 4 else 0
                all4_sum += all4
                all4_cell = all4
            else:
                all4_cell = ''

            w.writerow([seed, ex.file,
                        row_vals.get("NAME",""),
                        row_vals.get("WEBSITE",""),
                        row_vals.get("PHONE",""),
                        row_vals.get("TYPE",""),
                        all4_cell])

        def avg(total, d):
            return f"{(total/d):.2f}" if d>0 else "0.00"
        w.writerow([seed, "__SUMMARY__",
                    avg(sums['NAME'], den['NAME']),
                    avg(sums['WEBSITE'], den['WEBSITE']),
                    avg(sums['PHONE'], den['PHONE']),
                    avg(sums['TYPE'], den['TYPE']),
                    avg(all4_sum, den_all4)])

    print(f"[{DOMAIN}] Seed {seed} presence metrics → {met_csv}")

# =========================
# Aggregate across seeds (summary + aggregate files)
# =========================
def aggregate_presence_across_seeds(out_dir: str, seeds: List[int]):
    summaries = []
    for sd in seeds:
        p = os.path.join(out_dir, f"{DOMAIN.lower()}_seed{sd}_metrics_presence.csv")
        if not os.path.isfile(p): continue
        with open(p, "r", encoding="utf-8") as fr:
            reader = csv.DictReader(fr)
            for row in reader:
                if row["file"] == "__SUMMARY__":
                    summaries.append({
                        "seed": sd,
                        "name": float(row["name_presence"]),
                        "website": float(row["website_presence"]),
                        "phone": float(row["phone_presence"]),
                        "type": float(row["type_presence"]),
                        "all4": float(row["all4_presence"]),
                    })
    if not summaries:
        print("No presence summaries to aggregate."); return

    # Per-seed summary table
    sum_csv = os.path.join(out_dir, f"{DOMAIN.lower()}_presence_summary.csv")
    with open(sum_csv, "w", newline="", encoding="utf-8") as fw:
        w = csv.writer(fw)
        w.writerow(["seed","mean_name_presence","mean_website_presence","mean_phone_presence","mean_type_presence","mean_all4_presence"])
        for r in sorted(summaries, key=lambda x: x["seed"]):
            w.writerow([r["seed"], f"{r['name']:.2f}", f"{r['website']:.2f}", f"{r['phone']:.2f}", f"{r['type']:.2f}", f"{r['all4']:.2f}"])

    # Aggregate (mean & std across seeds)
    names = [r["name"] for r in summaries]
    webs  = [r["website"] for r in summaries]
    phs   = [r["phone"] for r in summaries]
    tps   = [r["type"] for r in summaries]
    alls  = [r["all4"] for r in summaries]

    agg_csv = os.path.join(out_dir, f"{DOMAIN.lower()}_presence_aggregate.csv")
    with open(agg_csv, "w", newline="", encoding="utf-8") as fw:
        w = csv.writer(fw)
        w.writerow(["domain","seeds",
                    "mean_name","mean_website","mean_phone","mean_type","mean_all4",
                    "std_name","std_website","std_phone","std_type","std_all4",
                    "note"])
        w.writerow([
            DOMAIN,
            ",".join(str(r["seed"]) for r in sorted(summaries, key=lambda x: x["seed"])),
            f"{statistics.mean(names):.2f}",
            f"{statistics.mean(webs):.2f}",
            f"{statistics.mean(phs):.2f}",
            f"{statistics.mean(tps):.2f}",
            f"{statistics.mean(alls):.2f}",
            f"{(statistics.pstdev(names) if len(names)>1 else 0.0):.2f}",
            f"{(statistics.pstdev(webs)  if len(webs)>1 else 0.0):.2f}",
            f"{(statistics.pstdev(phs)   if len(phs)>1 else 0.0):.2f}",
            f"{(statistics.pstdev(tps)   if len(tps)>1 else 0.0):.2f}",
            "Presence on test files with gold; NAME/WEBSITE/PHONE/TYPE + ALL4"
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
