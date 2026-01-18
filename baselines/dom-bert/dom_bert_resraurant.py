#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
DOM+BERT for Restaurant IE (NAME, ADDRESS, PHONE, CUISINE)
- DOM-first extraction with robust backoff tuned for Urbanspoon/Zagat/Fodor's/Frommer's/Restaurantica
- Presence metrics (NAME/ADDRESS/PHONE/CUISINE + ALL4)
- Per-seed training with early stopping by presence
- Writes:
   - dombert_out/restaurant_seed{seed}_pred_wide.csv
   - dombert_out/restaurant_seed{seed}_metrics_presence.csv
   - dombert_out/restaurant_presence_summary.csv
   - dombert_out/restaurant_presence_aggregate.csv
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

# =========================
# CONFIG
# =========================
DOMAIN         = "Restaurant"
HTML_DIR       = "restaurant_html"
MERGED_GOLD    = "restaurant_gt_merged.json"   # merged JSON if you have; can be empty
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
    "B-ADDRESS", "I-ADDRESS",
    "B-PHONE", "I-PHONE",
    "B-CUISINE", "I-CUISINE",
]
LABEL2ID = {lab:i for i,lab in enumerate(LABELS)}
ID2LABEL = {i:lab for lab,i in LABEL2ID.items()}

PRESENCE_LABELS = ["NAME","ADDRESS","PHONE","CUISINE"]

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

# =========================
# Gold loading / alias map
# =========================
MERGED_LABEL_MAP = {
    "name":"NAME","title":"NAME","restaurant":"NAME","restaurant_name":"NAME",
    "address":"ADDRESS","location":"ADDRESS",
    "phone":"PHONE","telephone":"PHONE","tel":"PHONE",
    "cuisine":"CUISINE","servescuisine":"CUISINE","food_type":"CUISINE","category":"CUISINE"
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
    "NAME": {"name","restaurant","title","restaurant_name"},
    "ADDRESS": {"address","location"},
    "PHONE": {"phone","telephone","tel"},
    "CUISINE": {"cuisine","servescuisine","food_type","category"}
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

# Phone normalization + regex (US/CA style)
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

def is_address_like(s: str) -> bool:
    if not s: return False
    s2 = s.lower()
    return any(k in s2 for k in [" st", " ave", " avenue", " street", " road", " rd", " blvd", "boulevard", " dr", " drive", "ste", "suite", "zip", "ca ", "ny ", " tx ", " fl ", " wa "]) or bool(re.search(r"\b\d{5}(?:-\d{4})?\b", s2))

def squeeze_addr(parts: List[str]) -> str:
    parts = [normalize_space(p) for p in parts if p and normalize_space(p)]
    # dedupe while preserving order
    seen = set(); out=[]
    for p in parts:
        k = p.lower()
        if k not in seen:
            seen.add(k); out.append(p)
    return ", ".join(out)

def bs4_name(soup: BeautifulSoup) -> Optional[str]:
    # Common patterns
    for sel in ["h1.fn.org", "h1.page-title", "h1[itemprop='name']", "h1", ".restaurant-name", ".biz-page-title", "h2[itemprop='name']"]:
        el = soup.select_one(sel)
        if el:
            t = normalize_space(el.get_text(" ", strip=True))
            if t: return t
    m = soup.find("meta", attrs={"property":"og:title"})
    if m and m.get("content"):
        t = normalize_space(m["content"])
        # strip pipes or city suffix
        t = t.split("|")[0].split(" - ")[0]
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
    # labeled dt/dd (e.g., Zagat)
    for dt in soup.find_all("dt"):
        if re.match(r"^\s*phone\s*:?\s*$", normalize_space(dt.get_text(" ", strip=True)), re.I):
            dd = dt.find_next_sibling("dd")
            if dd:
                ph = clean_phone(dd.get_text(" ", strip=True))
                if ph: return ph
    # any text sweep
    txt = normalize_space(soup.get_text(" ", strip=True))
    return clean_phone(txt)

def bs4_address(soup: BeautifulSoup) -> Optional[str]:
    # schema.org adr
    adr = soup.select_one(".adr, [itemprop='address']")
    if adr:
        parts = []
        for sel in [".street-address","[itemprop='streetAddress']",
                    ".locality","[itemprop='addressLocality']",
                    ".region","[itemprop='addressRegion']",
                    ".postal-code","[itemprop='postalCode']",
                    ".country-name","[itemprop='addressCountry']"]:
            for el in adr.select(sel):
                parts.append(el.get_text(" ", strip=True))
        if parts:
            addr = squeeze_addr(parts)
            if addr: return addr
        # raw text as fallback
        raw = normalize_space(adr.get_text(" ", strip=True))
        if is_address_like(raw): return raw

    # Zagat propAddress block
    pa = soup.select_one(".propAddress")
    if pa:
        raw = normalize_space(pa.get_text(" ", strip=True))
        # try to extract line-wise
        parts = []
        # street
        st = pa.select_one(".street")
        if st: parts.append(st.get_text(" ", strip=True))
        else:
            m = re.search(r"^(.+?)(?=\s+\w+\s*\d{5}|\s+[\-,])", raw)
            if m: parts.append(m.group(1))
        # city/state/zip on same line often
        m = re.search(r"\b([A-Za-z .'-]+),?\s*([A-Z]{2})\s+(\d{5}(?:-\d{4})?)", raw)
        if m:
            parts.append(m.group(1))
            parts.append(m.group(2))
            parts.append(m.group(3))
        addr = squeeze_addr(parts) if parts else raw
        if addr and is_address_like(addr): return addr

    # Other generic address blocks
    for sel in [".address",".listing-address",".contact-address","#address"]:
        el = soup.select_one(sel)
        if el:
            raw = normalize_space(el.get_text(" ", strip=True))
            if is_address_like(raw): return raw

    # text sweep (look for a street-like line ending in ZIP)
    txt = normalize_space(soup.get_text(" ", strip=True))
    m = re.search(r"\b\d{1,6}\s+[A-Za-z0-9 .'\-]+,\s*[A-Za-z .'\-]+,\s*[A-Z]{2}\s+\d{5}(?:-\d{4})?", txt)
    if m:
        return normalize_space(m.group(0))
    # two-line like "1806 Capitol Ave Sacramento, CA 95814"
    m = re.search(r"\b\d{1,6}\s+[A-Za-z0-9 .'\-]+(?:\s+(?:Ave|Avenue|St|Street|Blvd|Road|Rd|Dr|Drive|Lane|Ln|Way|Court|Ct|Pl|Place))?,?\s+[A-Za-z .'\-]+,\s*[A-Z]{2}\s+\d{5}(?:-\d{4})?", txt)
    if m:
        return normalize_space(m.group(0))
    return None

def bs4_cuisine(soup: BeautifulSoup) -> List[str]:
    out = []

    # microdata itemprop
    for el in soup.select("[itemprop='servesCuisine']"):
        t = normalize_space(el.get_text(" ", strip=True))
        if t: out.append(t)

    # Zagat dt/dd "Cuisine"
    for dt in soup.find_all("dt"):
        if re.match(r"^\s*cuisines?\s*:?\s*$", normalize_space(dt.get_text(" ", strip=True)), re.I):
            dd = dt.find_next_sibling("dd")
            if dd:
                t = normalize_space(dd.get_text(" ", strip=True))
                if t: out.extend([x.strip() for x in re.split(r",|/|·|\|", t) if x.strip()])

    # Urbanspoon / directory link clusters (bold links near menu/pricerange)
    # Grab some anchor groups where cuisine words show up
    for a in soup.find_all("a"):
        href = (a.get("href") or "")
        txt = normalize_space(a.get_text(" ", strip=True))
        if not txt: continue
        if any(k in href for k in ["/Italian-","/Pizza-","/Mexican-","/Chinese-","/Japanese-","/Thai-","/Indian-","/Seafood-","/French-","/California-","/Barbeque-","/BBQ-","/Mediterranean-","/Korean-","/Greek-","/Vietnamese-","/Vegetarian-","/Vegan-","/Steakhouse-","/Burger-","/Deli-","/Cafe-","/Breakfast-","/Brunch-"]):
            out.append(txt)

    # keywords meta as last resort
    m = soup.find("meta", attrs={"name":"keywords"})
    if m and m.get("content"):
        kws = normalize_space(m["content"])
        # keep short tokens that look like cuisines
        for tok in [t.strip() for t in kws.split(",")]:
            if tok and len(tok)<=25 and re.match(r"^[A-Za-z][A-Za-z &\-]+$", tok):
                out.append(tok)

    # tidy
    res, seen = [], set()
    for v in out:
        # normalize typical forms
        vv = v.title()
        vv = vv.replace("Bbq","BBQ").replace("Sea Food", "Seafood")
        key = vv.lower()
        if key and key not in seen:
            seen.add(key); res.append(vv)
    return res[:3]

def regex_backoff_candidates(raw_html: str) -> Dict[str, List[str]]:
    soup = BeautifulSoup(raw_html, "lxml")
    res = {}

    nm = bs4_name(soup)
    if nm: res["NAME"] = [nm]

    ph = bs4_phone(soup)
    if ph: res["PHONE"] = [ph]

    addr = bs4_address(soup)
    if addr: res["ADDRESS"] = [addr]

    cuis = bs4_cuisine(soup)
    if cuis: res["CUISINE"] = cuis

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
                if lab != "": flags.append(pres)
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
        avg(sums['ADDRESS'], den['ADDRESS']),
        avg(sums['PHONE'], den['PHONE']),
        avg(sums['CUISINE'], den['CUISINE']),
        avg(all4_sum, den_all4)
    )

# =========================
# Train / Infer
# =========================
def ensure_dir(p: str):
    pathlib.Path(p).mkdir(parents=True, exist_ok=True)

def _format_address(vals: List[str]) -> str:
    if not vals: return ""
    # already normalized to one line during extraction
    return vals[0]

def _format_phone(vals: List[str]) -> str:
    if not vals: return ""
    return clean_phone(vals[0]) or vals[0]

def _format_cuisine(vals: List[str]) -> str:
    if not vals: return ""
    # de-dupe and title-case already; keep up to 3
    seen = set(); out=[]
    for v in vals:
        k = v.lower()
        if k not in seen:
            seen.add(k); out.append(v)
    return "; ".join(out[:3])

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
                # fill when empty for each field
                for lab in PRESENCE_LABELS:
                    if not dec.get(lab) and rb.get(lab):
                        dec[lab] = rb[lab]

            # light canonicalization
            if dec.get("PHONE"):
                ph = clean_phone("; ".join(dec["PHONE"]))
                if ph: dec["PHONE"] = [ph]
            if dec.get("ADDRESS"):
                dec["ADDRESS"] = [normalize_space(dec["ADDRESS"][0])]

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
        vn, va, vp, vc, vall4 = eval_presence_for_items(ds_val.items, val_preds, gold_merged)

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
        w = csv.writer(fw); w.writerow(["file","name","address","phone","cuisine"])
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
                # canonicalize
                if dec.get("PHONE"):
                    ph = clean_phone("; ".join(dec["PHONE"]))
                    if ph: dec["PHONE"] = [ph]
                if dec.get("ADDRESS"):
                    dec["ADDRESS"] = [normalize_space(dec["ADDRESS"][0])]
                perfile[meta[0]["file"]] = dec

                def _join(lab):
                    vals = dec.get(lab, [])
                    if lab=="ADDRESS":
                        return _format_address(vals)
                    if lab=="PHONE":
                        return _format_phone(vals)
                    if lab=="CUISINE":
                        return _format_cuisine(vals)
                    return "; ".join(sorted(set(vals[:2])))
                w.writerow([meta[0]["file"], _join("NAME"), _join("ADDRESS"), _join("PHONE"), _join("CUISINE")])

    print(f"[{DOMAIN}] Seed {seed} wide predictions → {pred_wide_csv}")

    # 2) Metrics — presence with gold-based denominators
    with open(met_csv, "w", newline="", encoding="utf-8") as fw:
        w = csv.writer(fw)
        w.writerow(["seed","file","name_presence","address_presence","phone_presence","cuisine_presence","all4_presence"])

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
                        row_vals.get("ADDRESS",""),
                        row_vals.get("PHONE",""),
                        row_vals.get("CUISINE",""),
                        all4_cell])

        def avg(total, d):
            return f"{(total/d):.2f}" if d>0 else "0.00"
        w.writerow([seed, "__SUMMARY__",
                    avg(sums['NAME'], den['NAME']),
                    avg(sums['ADDRESS'], den['ADDRESS']),
                    avg(sums['PHONE'], den['PHONE']),
                    avg(sums['CUISINE'], den['CUISINE']),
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
                if row["file"] == "__SUMMARY__":  # summary per seed
                    summaries.append({
                        "seed": sd,
                        "name": float(row["name_presence"]),
                        "address": float(row["address_presence"]),
                        "phone": float(row["phone_presence"]),
                        "cuisine": float(row["cuisine_presence"]),
                        "all4": float(row["all4_presence"]),
                    })
    if not summaries:
        print("No presence summaries to aggregate."); return

    # Per-seed summary table
    sum_csv = os.path.join(out_dir, f"{DOMAIN.lower()}_presence_summary.csv")
    with open(sum_csv, "w", newline="", encoding="utf-8") as fw:
        w = csv.writer(fw)
        w.writerow(["seed","mean_name_presence","mean_address_presence","mean_phone_presence","mean_cuisine_presence","mean_all4_presence"])
        for r in sorted(summaries, key=lambda x: x["seed"]):
            w.writerow([r["seed"], f"{r['name']:.2f}", f"{r['address']:.2f}", f"{r['phone']:.2f}", f"{r['cuisine']:.2f}", f"{r['all4']:.2f}"])

    # Aggregate (mean & std across seeds)
    names = [r["name"] for r in summaries]
    addrs = [r["address"] for r in summaries]
    phones= [r["phone"] for r in summaries]
    cuis  = [r["cuisine"] for r in summaries]
    alls  = [r["all4"] for r in summaries]

    agg_csv = os.path.join(out_dir, f"{DOMAIN.lower()}_presence_aggregate.csv")
    with open(agg_csv, "w", newline="", encoding="utf-8") as fw:
        w = csv.writer(fw)
        w.writerow(["domain","seeds",
                    "mean_name","mean_address","mean_phone","mean_cuisine","mean_all4",
                    "std_name","std_address","std_phone","std_cuisine","std_all4",
                    "note"])
        w.writerow([
            DOMAIN,
            ",".join(str(r["seed"]) for r in sorted(summaries, key=lambda x: x["seed"])),
            f"{statistics.mean(names):.2f}",
            f"{statistics.mean(addrs):.2f}",
            f"{statistics.mean(phones):.2f}",
            f"{statistics.mean(cuis):.2f}",
            f"{statistics.mean(alls):.2f}",
            f"{(statistics.pstdev(names) if len(names)>1 else 0.0):.2f}",
            f"{(statistics.pstdev(addrs) if len(addrs)>1 else 0.0):.2f}",
            f"{(statistics.pstdev(phones) if len(phones)>1 else 0.0):.2f}",
            f"{(statistics.pstdev(cuis) if len(cuis)>1 else 0.0):.2f}",
            "Presence on test files with gold; NAME/ADDRESS/PHONE/CUISINE + ALL4"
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
