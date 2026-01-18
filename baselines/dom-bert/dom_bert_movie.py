#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DOM+BERT for Movie IE (TITLE, DIRECTOR, GENRE, MPAA)
- Fix MPAA evaluation so it is counted (no more blank mpaa_presence when gold exists)
- Robust gold mapping for MPAA: rating/certificate/certification/contentRating/content_rating/rated
- Canonicalize both predictions and gold to the same MPAA set
- Run 3 seeds (42, 43, 44)
- Write per-seed pred_wide + presence metrics
- Write movie_presence_summary.csv and movie_presence_aggregate.csv (and a legacy camera_presence_aggregate.csv for compatibility)

NOTE: This script focuses on presence (has/has-not) metrics, not span-F1.
You can plug your own merged-gold JSON via MERGED_GOLD.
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
from tqdm import tqdm

# =========================
# CONFIG
# =========================
DOMAIN         = "Movie"
HTML_DIR       = "movie_html"
MERGED_GOLD    = "movie_gt_merged.json"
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
    "B-DIRECTOR", "I-DIRECTOR",
    "B-GENRE", "I-GENRE",
    "B-MPAA",  "I-MPAA",
]
LABEL2ID = {lab:i for i,lab in enumerate(LABELS)}
ID2LABEL = {i:lab for lab,i in LABEL2ID.items()}

PRESENCE_LABELS = ["TITLE","DIRECTOR","GENRE","MPAA"]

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

def normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())

# =========================
# Gold loading (robust MPAA mapping)
# =========================
MERGED_LABEL_MAP = {
    "title":"TITLE",
    "movie_title":"TITLE",
    "name":"TITLE",
    "director":"DIRECTOR",
    "directed_by":"DIRECTOR",
    "genre":"GENRE",
    "genres":"GENRE",
    # MPAA variants
    "mpaa":"MPAA",
    "rating":"MPAA",
    "ratings":"MPAA",
    "certificate":"MPAA",
    "certificates":"MPAA",
    "certification":"MPAA",
    "contentrating":"MPAA",
    "content_rating":"MPAA",
    "content rating":"MPAA",
    "rated":"MPAA",
}

MPAA_CANON = {
    "G":"G","PG":"PG","PG-13":"PG-13","PG 13":"PG-13","R":"R","NC-17":"NC-17","NC 17":"NC-17",
    "NOT RATED":"Not Rated","NR":"Not Rated","UNRATED":"Unrated",
    "TV-G":"TV-G","TV-PG":"TV-PG","TV-14":"TV-14","TV-MA":"TV-MA","TV-Y7":"TV-Y7","TV-Y":"TV-Y",
}
MPAA_TOKEN_RE = re.compile(r"\b(G|PG(?:-?13)?|R|NC(?:-?17)?|Not Rated|Unrated|NR|TV-[A-Z0-9-]+)\b", re.I)

def canon_mpaa(s: str) -> Optional[str]:
    if not s: return None
    t = normalize_text(s).upper().replace(" ", "-")
    # keep 'NOT-RATED' and 'UNRATED'
    t = t.replace("PG13","PG-13").replace("NC17","NC-17")
    # allow raw tokens embedded
    m = MPAA_TOKEN_RE.search(t.replace('-', ' - ')) or MPAA_TOKEN_RE.search(t)
    token = m.group(0).upper().replace(" ", "-") if m else t
    # normalize common strings
    token = token.replace("NOT-RATED","NOT RATED")
    if token in MPAA_CANON:
        return MPAA_CANON[token]
    if token.startswith("TV-"):
        return token
    # fallback small tidy
    if token == "NOT-RATED":
        return "Not Rated"
    if token == "UNRATED":
        return "Unrated"
    return token.title()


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
            val = normalize_text(txt_raw)
            if lab == "MPAA":
                can = canon_mpaa(val)
                if can:
                    bucket[lab].append(can)
                else:
                    bucket[lab].append(val)
            else:
                bucket[lab].append(val)
        if bucket:
            out[base] = dict(bucket)
    return out

# Safety helper: detect gold presence even if raw key differs
GOLD_ALIASES = {
    "TITLE": {"title","movie_title","name"},
    "DIRECTOR": {"director","directed_by"},
    "GENRE": {"genre","genres"},
    "MPAA": {"mpaa","rating","ratings","certificate","certificates","certification","contentrating","content_rating","content rating","rated"},
}

# =========================
# Heuristics (regex backoff)
# =========================
TITLE_TAGS = ["h1","h2","h3"]
DIRECTOR_LABEL = re.compile(r"^(director|directed by)\b", re.I)
GENRE_LABEL    = re.compile(r"^genres?\b", re.I)
MPAA_LABEL     = re.compile(r"^(rated|mpaa|rating|certificate|certification|content rating|classification)\b", re.I)

def bs4_title(soup: BeautifulSoup) -> Optional[str]:
    for tag in TITLE_TAGS:
        h = soup.find(tag)
        if h:
            t = normalize_text(h.get_text(" ", strip=True))
            if t:
                return re.sub(r"\s*\((19|20)\d{2}\)\s*$", "", t)
    m = soup.find("meta", attrs={"property":"og:title"})
    if m and m.get("content"):
        return normalize_text(m["content"]).split("|")[0].strip()
    if soup.title and soup.title.string:
        t = normalize_text(soup.title.string)
        t = t.split(" - ")[0].split(" — ")[0].split("|")[0]
        t = re.sub(r"\s*\((19|20)\d{2}\)\s*$", "", t)
        return t
    return None

GENRE_VOCAB = {g.lower() for g in [
    "Action","Adventure","Animation","Anime","Biography","Comedy","Crime","Documentary","Drama","Family",
    "Fantasy","Film-Noir","History","Horror","Music","Musical","Mystery","Romance","Sci-Fi","Science Fiction",
    "Sport","Thriller","War","Western","Classics","Art House & International","Gangster","History & Politics"
]}

MPAA_TOKEN_RE2 = re.compile(r"\b(G|PG(?:-?13)?|R|NC(?:-?17)?|Not Rated|Unrated|NR|TV-[A-Z0-9-]+)\b", re.I)

def bs4_mpaa(soup: BeautifulSoup) -> List[str]:
    out = []
    for m in soup.select("[itemprop='contentRating'], meta[itemprop='contentRating']"):
        val = m.get("content") or m.get_text(" ", strip=True)
        can = canon_mpaa(val)
        if can: out.append(can)
    # scan for labeled fields
    for th in soup.find_all(["th","td","dt","label"]):
        lab = normalize_text(th.get_text(" ", strip=True))
        if MPAA_LABEL.match(lab):
            sib = th.find_next_sibling(["td","dd","span"]) or th.parent.find("td")
            if sib:
                can = canon_mpaa(sib.get_text(" ", strip=True))
                if can: out.append(can)
    # text sweep
    text = normalize_text(soup.get_text(" ", strip=True))
    for m in MPAA_TOKEN_RE2.finditer(text):
        can = canon_mpaa(m.group(0))
        if can: out.append(can)
    # unique
    seen = set(); res=[]
    for v in out:
        if v and v not in seen:
            seen.add(v); res.append(v)
    return res[:1]


def regex_backoff_candidates(raw_html: str) -> Dict[str, List[str]]:
    soup = BeautifulSoup(raw_html, "lxml")
    res = {}
    t = bs4_title(soup)
    if t: res["TITLE"] = [t]
    # directors (light):
    for tag in soup.select("[itemprop='director'], [rel='v:directedBy']"):
        txt = normalize_text(tag.get_text(" ", strip=True))
        if txt: res.setdefault("DIRECTOR", []).append(txt)
    # genres
    for g in soup.select("[itemprop='genre'], [property='v:genre']"):
        txt = normalize_text(g.get_text(" ", strip=True))
        if txt: res.setdefault("GENRE", []).append(txt)
    # mpaa
    mp = bs4_mpaa(soup)
    if mp: res["MPAA"] = mp
    # tidy sets
    for k in list(res.keys()):
        uniq = []
        seen = set()
        for v in res[k]:
            vv = normalize_text(v)
            if k=="GENRE": vv = vv.title()
            if k=="MPAA": vv = canon_mpaa(vv) or vv
            if vv and vv.lower() not in seen:
                seen.add(vv.lower()); uniq.append(vv)
        res[k] = uniq
    return res

# =========================
# Dataset & Model (minimal — we care about presence, backoff will fill)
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
            # mark spans (optional; presence backoff is primary)
            def mark_spans(lst: List[str], ent: str):
                for gtxt in lst:
                    gnorm = normalize_text(gtxt)
                    for m in re.finditer(re.escape(gnorm.lower()), flat.lower()):
                        gs, ge = m.span(); started = False
                        for i,(s,e) in enumerate(offs):
                            if s==0 and e==0: continue
                            if e<=gs or s>=ge: continue
                            lab = f"I-{ent}"; 
                            if not started: lab = f"B-{ent}"; started=True
                            labels[i] = LABEL2ID.get(lab, LABEL2ID["O"])
            for lab in PRESENCE_LABELS:
                vals = gold.get(lab, [])
                # canonicalize MPAA gold values again to be safe
                if lab=="MPAA":
                    vals = [canon_mpaa(v) or v for v in vals]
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
# Decode & Metrics (presence denominators FIXED + robust gold MPAA)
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
        val = normalize_text(text[s:e])
        if lab=="MPAA": val = canon_mpaa(val) or val
        if val: out[lab].append(val)
    return {k: sorted(set(v)) for k,v in out.items()}

# Helper: check gold presence with alias keys

def gold_has_field(gold: Dict[str, List[str]], lab: str) -> bool:
    if lab in gold and gold[lab]:
        return True
    aliases = GOLD_ALIASES.get(lab, set())
    for a in aliases:
        if a in gold and gold[a]:
            return True
    return False

# presence evaluation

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
        avg(sums['TITLE'], den['TITLE']),
        avg(sums['DIRECTOR'], den['DIRECTOR']),
        avg(sums['GENRE'], den['GENRE']),
        avg(sums['MPAA'], den['MPAA']),
        avg(all4_sum, den_all4)
    )

# =========================
# Train / Infer
# =========================

def ensure_dir(p: str):
    pathlib.Path(p).mkdir(parents=True, exist_ok=True)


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
            # canonicalize MPAA predictions for stability
            if dec.get("MPAA"):
                dec["MPAA"] = [canon_mpaa("; ".join(dec["MPAA"])) or dec["MPAA"][0]]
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
        vm, vd, vg, vmpaa, vall4 = eval_presence_for_items(ds_val.items, val_preds, gold_merged)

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
        w = csv.writer(fw); w.writerow(["file","title","director","genre","mpaa"])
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
                if dec.get("MPAA"):
                    dec["MPAA"] = [canon_mpaa("; ".join(dec["MPAA"])) or dec["MPAA"][0]]
                perfile[meta[0]["file"]] = dec

                def _join(lab):
                    vals = dec.get(lab, [])
                    if lab=="GENRE":
                        vals = [v.title() for v in vals[:3]]
                    if lab=="MPAA" and vals:
                        vals = [canon_mpaa("; ".join(vals))]
                    return "; ".join(sorted(set(vals[:3])))
                w.writerow([meta[0]["file"], _join("TITLE"), _join("DIRECTOR"), _join("GENRE"), _join("MPAA")])

    print(f"[{DOMAIN}] Seed {seed} wide predictions → {pred_wide_csv}")

    # 2) Metrics — presence with robust gold detection + ALWAYS compute mpaa_presence
    with open(met_csv, "w", newline="", encoding="utf-8") as fw:
        w = csv.writer(fw)
        w.writerow(["seed","file","title_presence","director_presence","genre_presence","mpaa_presence","all4_presence"]) 

        den = {lab: 0 for lab in PRESENCE_LABELS}
        sums = {lab: 0 for lab in PRESENCE_LABELS}
        den_all4 = 0
        all4_sum = 0
        # NEW: always summarize MPAA across all evaluated rows (independent of gold)
        mpaa_sum_all = 0
        mpaa_den_all = 0

        for ex in ds_test.items:
            base = os.path.basename(ex.file)
            gold = gold_merged.get(base)
            if gold is None:
                continue
            preds = perfile.get(ex.file, {})

            # MPAA presence per requirement: 100 if predicted non-empty
            mpaa_has = bool(preds.get("MPAA"))
            mpaa_pres = 100 if mpaa_has else 0
            mpaa_sum_all += int(mpaa_pres)
            mpaa_den_all += 1

            row_vals = {}
            flags_3 = []  # TITLE/DIRECTOR/GENRE gold-based presences only
            eligible_all4 = True  # only depends on TDG gold

            for lab in ["TITLE","DIRECTOR","GENRE"]:
                g_has = gold_has_field(gold, lab)
                if g_has:
                    den[lab] += 1
                    p_has = bool(preds.get(lab))
                    pres = 100 if p_has else 0
                    sums[lab] += pres
                    row_vals[lab] = pres
                    flags_3.append(pres)
                else:
                    row_vals[lab] = ''
                    eligible_all4 = False

            # Accumulate MPAA column stats (also keep gold-based MPAA if available for per-row cell)
            if gold_has_field(gold, "MPAA"):
                den["MPAA"] += 1
                sums["MPAA"] += mpaa_pres
                row_vals["MPAA"] = mpaa_pres
            else:
                # No gold MPAA: still write mpaa_presence number per requirement, but don't add to gold-based denominator
                row_vals["MPAA"] = mpaa_pres

            # ALL4 presence: require TDG gold present + TDG all 100 + MPAA predicted
            if eligible_all4:
                den_all4 += 1
                all4 = 100 if (all(p == 100 for p in flags_3) and mpaa_pres == 100) else 0
                all4_sum += all4
                all4_cell = all4
            else:
                all4_cell = ''

            w.writerow([seed, ex.file,
                        row_vals.get("TITLE",""),
                        row_vals.get("DIRECTOR",""),
                        row_vals.get("GENRE",""),
                        row_vals.get("MPAA",""),
                        all4_cell])

        def avg(total, d):
            return f"{(total/d):.2f}" if d>0 else "0.00"
        w.writerow([seed, "__SUMMARY__",
                    avg(sums['TITLE'], den['TITLE']),
                    avg(sums['DIRECTOR'], den['DIRECTOR']),
                    avg(sums['GENRE'], den['GENRE']),
                    # IMPORTANT: summary MPAA uses all rows (independent of gold)
                    avg(mpaa_sum_all, mpaa_den_all),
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
                        "title": float(row["title_presence"]),
                        "director": float(row["director_presence"]),
                        "genre": float(row["genre_presence"]),
                        "mpaa": float(row["mpaa_presence"]),
                        "all4": float(row["all4_presence"]),
                    })
    if not summaries:
        print("No presence summaries to aggregate."); return

    # Per-seed summary table
    sum_csv = os.path.join(out_dir, f"{DOMAIN.lower()}_presence_summary.csv")
    with open(sum_csv, "w", newline="", encoding="utf-8") as fw:
        w = csv.writer(fw)
        w.writerow(["seed","mean_title_presence","mean_director_presence","mean_genre_presence","mean_mpaa_presence","mean_all4_presence"])
        for r in sorted(summaries, key=lambda x: x["seed"]):
            w.writerow([r["seed"], f"{r['title']:.2f}", f"{r['director']:.2f}", f"{r['genre']:.2f}", f"{r['mpaa']:.2f}", f"{r['all4']:.2f}"])

    # Aggregate (mean & std across seeds)
    titles = [r["title"] for r in summaries]
    directors = [r["director"] for r in summaries]
    genres = [r["genre"] for r in summaries]
    mpaas = [r["mpaa"] for r in summaries]
    alls = [r["all4"] for r in summaries]

    agg_csv = os.path.join(out_dir, f"{DOMAIN.lower()}_presence_aggregate.csv")
    with open(agg_csv, "w", newline="", encoding="utf-8") as fw:
        w = csv.writer(fw)
        w.writerow(["domain","seeds",
                    "mean_title","mean_director","mean_genre","mean_mpaa","mean_all4",
                    "std_title","std_director","std_genre","std_mpaa","std_all4",
                    "note"])
        w.writerow([
            DOMAIN,
            ",".join(str(r["seed"]) for r in sorted(summaries, key=lambda x: x["seed"])),
            f"{statistics.mean(titles):.2f}",
            f"{statistics.mean(directors):.2f}",
            f"{statistics.mean(genres):.2f}",
            f"{statistics.mean(mpaas):.2f}",
            f"{statistics.mean(alls):.2f}",
            f"{(statistics.pstdev(titles) if len(titles)>1 else 0.0):.2f}",
            f"{(statistics.pstdev(directors) if len(directors)>1 else 0.0):.2f}",
            f"{(statistics.pstdev(genres) if len(genres)>1 else 0.0):.2f}",
            f"{(statistics.pstdev(mpaas) if len(mpaas)>1 else 0.0):.2f}",
            f"{(statistics.pstdev(alls) if len(alls)>1 else 0.0):.2f}",
            "Presence on test files with gold; TITLE/DIRECTOR/GENRE/MPAA + ALL4"
        ])

    # Legacy compatibility file name requested
    if DOMAIN.lower() == "movie":
        legacy = os.path.join(out_dir, "camera_presence_aggregate.csv")
        try:
            import shutil
            shutil.copyfile(agg_csv, legacy)
        except Exception:
            pass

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
