#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
DOM+BERT for Camera IE (MODEL, PRICE, MANUFACTURER) — DOM-first brand/price/model heuristics
- Early Stopping (presence or loss) on 10% validation.
- Backoff thứ bậc (ưu tiên DOM):
    1) MANUFACTURER DOM-first: th/td, dt/dd, li với label Manufacturer/Brand/Vendor; logo alt; link "Shop by this Brand".
    2) PRICE DOM-first: cột giá với "Price", "Our Price", "Regular Price", strike-through combo; fallback $/grouped số kèm key 'price'.
    3) MODEL DOM-first: h1/title (lọc generic & enforce token chữ+số); labels Model/Model#/Mfg Part#/MPN; JSON-LD (model/mpn/sku).
- CSV rộng: file, model, price, manufacturer.
- PRESENCE: MODEL/PRICE/MANUFACTURER + all3.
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
from bs4.element import NavigableString, Tag
from tqdm import tqdm

# =========================
# CONFIG
# =========================
DOMAIN         = "Camera"
HTML_DIR       = "camera_html"
MERGED_GOLD    = "camera_gt_merged.json"
OUT_DIR        = "dombert_out"
BASE_MODEL     = "bert-base-uncased"

SEEDS          = [42, 43, 44]
TRAIN_RATIO    = 0.7
VAL_RATIO      = 0.1
MAX_EPOCHS     = 30
BATCH_SIZE     = 32
LR             = 5e-5
WARMUP_RATIO   = 0.1
MAX_TOKENS     = 512

SAVE_CKPT_DIR  = "dombert_ckpts"
USE_REGEX_BACKOFF = True

# Early Stopping
ES_MONITOR     = "presence"   # 'presence' or 'loss'
ES_PATIENCE    = 4
ES_MIN_DELTA   = 0.002        # presence:+0.2%; loss:-0.002

# Label space (BIO)
LABELS = ["O",
          "B-MODEL", "I-MODEL",
          "B-PRICE", "I-PRICE",
          "B-MANUFACTURER","I-MANUFACTURER"]
LABEL2ID = {lab:i for i,lab in enumerate(LABELS)}
ID2LABEL = {i:lab for lab,i in LABEL2ID.items()}

PRESENCE_LABELS = ["MODEL","PRICE","MANUFACTURER"]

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
    return re.sub(r"\s+", " ", (s or "").strip().lower())

def _clean_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())

# =========================
# Gold loading
# =========================
def load_gold_per_file(json_path: str) -> Optional[Dict[str, List[str]]]:
    if not os.path.isfile(json_path):
        return None
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        gold = defaultdict(list)
        for k, v in (obj or {}).items():
            lab = str(k).upper()
            if lab not in ["MODEL","PRICE","MANUFACTURER"]:
                continue
            if isinstance(v, list):
                vals = [normalize_text(x) for x in v if isinstance(x, str) and x.strip()]
            elif isinstance(v, str):
                vals = [normalize_text(v)]
            else:
                vals = []
            if vals:
                gold[lab].extend(vals)
        return dict(gold)
    except Exception:
        return None

MERGED_LABEL_MAP = {
    "model":"MODEL",
    "price":"PRICE",
    "manufacturer":"MANUFACTURER",
    "brand":"MANUFACTURER",
    "vendor":"MANUFACTURER"
}
def load_merged_gold(path: str) -> Dict[str, Dict[str, List[str]]]:
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    out = {}
    for html_name, items in (obj or {}).items():
        base = os.path.basename(html_name)
        bucket = defaultdict(list)
        for _id, rec in (items or {}).items():
            lab_raw = str(rec.get("label","")).strip().lower()
            txt_raw = (rec.get("text") or "").strip()
            if not lab_raw or not txt_raw:
                continue
            lab = MERGED_LABEL_MAP.get(lab_raw)
            if lab:
                bucket[lab].append(normalize_text(txt_raw))
        if bucket:
            out[base] = dict(bucket)
    return out

# =========================
# PRICE heuristics
# =========================
PRICE_KEY = re.compile(r"\b(msrp|price|our\s+price|sale|regular\s+price|was|now|you\s+save)\b", re.I)
MONEY_STRICT = re.compile(r"(?<!\d)\$\s*\d{1,3}(?:[,\s]\d{3})+(?:\.\d{2})?(?!\d)", re.I)
MONEY_GROUPED = re.compile(r"(?<!\d)\d{1,3}(?:[,\s]\d{3})+(?:\.\d{2})?(?!\d)", re.I)
MONEY_PLAIN_2_6 = re.compile(r"(?<!\d)\d{2,6}(?:\.\d{2})?(?!\d)", re.I)

def _norm_price_str(s: str) -> str:
    s = s.replace("usd", "").replace("USD", "")
    s = re.sub(r"\s+", "", s)
    if not s.startswith("$"):
        s = "$" + s
    m = re.match(r"\$(\d+(?:,\d{3})*)(?:\.(\d{2}))?$", s)
    if m:
        return "$" + m.group(1) + (("." + m.group(2)) if m.group(2) else "")
    m = re.match(r"\$(\d+)(?:\.(\d{2))?$", s)
    if m:
        num = m.group(1); cents = m.group(2)
        num = "{:,}".format(int(num))
        return "$" + num + (("." + cents) if cents else "")
    return s

def find_price_candidates(plain_text: str) -> List[str]:
    res = []
    for m in MONEY_STRICT.finditer(plain_text):
        res.append(_norm_price_str(m.group(0)))
    if res:
        return sorted(set(res))
    for m in MONEY_GROUPED.finditer(plain_text):
        s, e = m.span()
        ctx = plain_text[max(0, s-24):min(len(plain_text), e+24)]
        if PRICE_KEY.search(ctx):
            res.append(_norm_price_str(m.group(0)))
    if res:
        return sorted(set(res))
    for m in MONEY_PLAIN_2_6.finditer(plain_text):
        s, e = m.span()
        win = plain_text[max(0, s-18):min(len(plain_text), e+18)]
        if PRICE_KEY.search(win):
            res.append(_norm_price_str(m.group(0)))
    return sorted(set(res))

# =========================
# MANUFACTURER heuristics
# =========================
MANU_LABEL = re.compile(r"^\s*(manufacturer|brand|brand name|vendor|maker|mfg(?:\.|\s+)?(brand|name)?)\s*:?\s*$", re.I)
VENDOR_HINT = re.compile(r"(shop by this brand|vendor|brand)", re.I)
LOGO_HINT = re.compile(r"(logo|brand)", re.I)

def _brand_clean(v: str) -> Optional[str]:
    if not v: return None
    v = _clean_text(v)
    v = re.sub(r"\bcompany\b", "", v, flags=re.I).strip(" -:|")
    if 2 <= len(v) <= 50:
        return v
    return None

def bs4_find_manufacturer_candidates(raw_html: str) -> List[str]:
    soup = BeautifulSoup(raw_html, "lxml")
    cands: List[str] = []

    for row in soup.find_all("tr"):
        th = row.find(["th","td"])
        tds = row.find_all("td")
        if not th or not tds: continue
        label = _clean_text(th.get_text(" ", strip=True))
        if MANU_LABEL.match(label):
            val = _clean_text(" ".join([td.get_text(" ", strip=True) for td in tds[1:]]) or tds[-1].get_text(" ", strip=True))
            b = _brand_clean(val)
            if b: cands.append(b)

    for dl in soup.find_all("dl"):
        for dt in dl.find_all("dt"):
            dt_text = _clean_text(dt.get_text(" ", strip=True))
            if MANU_LABEL.match(dt_text):
                dd = dt.find_next_sibling("dd")
                if dd:
                    val = _clean_text(dd.get_text(" ", strip=True))
                    b = _brand_clean(val); 
                    if b: cands.append(b)

    for a in soup.find_all("a"):
        t = a.get("title") or ""
        if t and len(t) <= 60:
            if VENDOR_HINT.search(a.get_text(" ", strip=True)) or "Shop by this Brand" in (a.get_text() or ""):
                b = _brand_clean(t)
                if b: cands.append(b)
        txt = _clean_text(a.get_text(" ", strip=True))
        if txt and len(txt) <= 40 and VENDOR_HINT.search(txt):
            img = a.find("img")
            if img:
                alt = img.get("alt") or ""
                b = _brand_clean(alt)
                if b: cands.append(b)

    for img in soup.find_all("img"):
        alt = img.get("alt") or ""
        if alt and len(alt) <= 50:
            if LOGO_HINT.search(img.get("src","")) or "logo" in (img.get("src","").lower()):
                b = _brand_clean(alt)
                if b: cands.append(b)

    for div in soup.find_all(True, attrs={"class": re.compile(r"(iCHeader|infoContainer|spec|attribute|details?)", re.I)}):
        txt = _clean_text(div.get_text(" ", strip=True))
        m = re.search(r"(?:Manufacturer|Brand(?: Name)?)\s*:\s*([A-Z][A-Za-z0-9&\-\s]{1,50})", txt, flags=re.I)
        if m:
            b = _brand_clean(m.group(1))
            if b: cands.append(b)

    out, seen = [], set()
    for v in cands:
        key = v.lower()
        if key and key not in seen:
            seen.add(key)
            out.append(v)
    return out[:2]

# =========================
# MODEL heuristics (robust title/h1 + spec + JSON-LD)
# =========================
MODEL_FIELD_LABEL = re.compile(r"^\s*(product\s*model|model|model\s*#|mfg\s*part\s*#|manufacturer\s*part\s*number|mpn|sku)\s*:?\s*$", re.I)

BRAND_PATTERN = re.compile(r"\b(canon|fujifilm|pentax|ge|general electric|vivitar|nikon|sony|panasonic|olympus|leica|ricoh|gopro|dji)\b", re.I)
GENERIC_BAD = set(x.lower() for x in [
    "digital","camera","camcorder","videocamcorder","point","shoot","compact",
    "megapixel","mp","cmos","hd","video","waterproof","lcd","black","pink","silver"
])
ROMAN = r"(?:II|III|IV|V|VI|VII|VIII|IX|X)"
MARK_SUFFIX = rf"(?:Mark\s+{ROMAN})"
SUFFIX = rf"(?:IS|VR|WR|HS|{MARK_SUFFIX})"

def _has_alnum_token(cand: str) -> bool:
    for tok in cand.split():
        if re.search(r"[A-Za-z]", tok) and re.search(r"\d", tok):
            return True
        if re.fullmatch(r"[A-Za-z]\d+", tok):
            return True
    return False

def _pick_model_from_title_like(text: str) -> Optional[str]:
    if not text: return None
    t = re.sub(r"\s+", " ", text.strip())
    parts = [p.strip() for p in re.split(r"\s-\s", t)]
    if len(parts) > 1 and re.search(r"\.(com|net|org|co)$", parts[0], flags=re.I):
        t = " - ".join(parts[1:])
    t = re.sub(r"#\(\s*\d+\s*\)", " ", t)

    # remove brands anywhere
    t = BRAND_PATTERN.sub(" ", t)

    # remove generics & megapixel
    t = re.sub(r"(?i)\b(digital|camera|camcorder|videocamcorder|point(?:\s*&\s*|\s*and\s*|\s*)shoot|compact|megapixel|mp|cmos|hd|video|waterproof|lcd|black|pink|silver)\b", " ", t)
    t = re.sub(r"\b\d+(\.\d+)?\s*mp\b", " ", t, flags=re.I)
    t = re.sub(r"\s+", " ", t).strip()

    patterns = [
        rf"\b([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*\s+[A-Za-z0-9\-]*\d+[A-Za-z0-9\-]*(?:\s+{SUFFIX})?)\b",
        rf"\b([A-Z][A-Za-z0-9\-]*\d+[A-Za-z0-9\-]*(?:\s+{SUFFIX})?)\b",
        rf"\b([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){1,2})\b",
    ]

    cands = []
    for p in patterns:
        for m in re.finditer(p, t):
            cand = m.group(1).strip()
            if not (3 <= len(cand) <= 40): 
                continue
            if not _has_alnum_token(cand):
                continue
            if any(w.lower() in GENERIC_BAD for w in cand.split()):
                continue
            score = 3 if len(cand.split())<=4 else 2
            cands.append((score, cand))

    if not cands: 
        return None
    cands.sort(reverse=True)
    return cands[0][1]

def bs4_find_model_candidates(raw_html: str) -> List[str]:
    soup = BeautifulSoup(raw_html, "lxml")
    cands: List[str] = []

    # 1) <h1> / <title>
    h1 = soup.find("h1")
    if h1:
        v = _pick_model_from_title_like(h1.get_text(" ", strip=True))
        if v: cands.append(normalize_text(v))
    if soup.title:
        v = _pick_model_from_title_like(soup.title.get_text(" ", strip=True))
        if v: cands.append(normalize_text(v))

    # 2) Spec tables/definition lists: Model / Mfg Part# / MPN / SKU
    for row in soup.find_all("tr"):
        th = row.find(["th","td"])
        tds = row.find_all("td")
        if not th or not tds: continue
        label = _clean_text(th.get_text(" ", strip=True))
        if MODEL_FIELD_LABEL.match(label):
            val = _clean_text(" ".join([td.get_text(" ", strip=True) for td in tds[1:]]) or tds[-1].get_text(" ", strip=True))
            vv = normalize_text(val)
            if vv: cands.append(vv)

    for dl in soup.find_all("dl"):
        for dt in dl.find_all("dt"):
            dt_text = _clean_text(dt.get_text(" ", strip=True))
            if MODEL_FIELD_LABEL.match(dt_text):
                dd = dt.find_next_sibling("dd")
                if dd:
                    val = _clean_text(dd.get_text(" ", strip=True))
                    vv = normalize_text(val)
                    if vv: cands.append(vv)

    # 3) JSON-LD fallback: model/mpn/sku
    import json as _json
    for sc in soup.find_all("script", attrs={"type":"application/ld+json"}):
        try:
            data = _json.loads(sc.string or "")
            stack = data if isinstance(data, list) else [data]
            for obj in stack:
                if not isinstance(obj, dict): continue
                for key in ["model", "mpn", "sku"]:
                    if obj.get(key):
                        vv = normalize_text(str(obj.get(key)))
                        if vv: cands.append(vv)
        except Exception:
            continue

    # unique
    out, seen = [], set()
    for v in cands:
        if v and v not in seen:
            seen.add(v); out.append(v)
    return out[:2]

# =========================
# Regex/DOM backoff
# =========================
def regex_backoff_candidates(text: str, raw_html: Optional[str] = None) -> Dict[str, List[str]]:
    res = {}

    # PRICE
    prices = find_price_candidates(text)
    if prices:
        res["PRICE"] = prices[:2]

    # MANUFACTURER DOM-first
    manu_vals = []
    if raw_html:
        manu_vals = bs4_find_manufacturer_candidates(raw_html)
    if manu_vals:
        res["MANUFACTURER"] = [normalize_text(v) for v in manu_vals]

    # MODEL DOM-first + title/h1 + JSON-LD
    model_vals = []
    if raw_html:
        model_vals = bs4_find_model_candidates(raw_html)
    if not model_vals:
        # Weak text fallback near "camera|camcorder" with model-like token
        mm = re.search(r"\b([A-Z][A-Za-z0-9\-]*\d+[A-Za-z0-9\-]*(?:\s+(?:IS|VR|WR|HS|Mark\s+(?:II|III|IV|V)))?)\b.*?(?:camera|camcorder)\b", text, flags=re.I)
        if mm:
            mtxt = mm.group(1)
            if _has_alnum_token(mtxt):
                model_vals = [normalize_text(mtxt)]
    if model_vals:
        res["MODEL"] = model_vals[:2]

    return res

# =========================
# DOM feature encoding
# =========================
TAG_VOCAB = {}

def detect_main_block(soup: BeautifulSoup):
    cands = []
    for tag in soup.find_all(True):
        name = tag.name or ""
        attrs = " ".join([f"{k}={v}" for k,v in (tag.attrs or {}).items()])
        hint = (name in ["article","main"]) or ("content" in attrs) or ("article" in attrs)
        txt = tag.get_text(separator=" ", strip=True)
        cands.append((hint, len(txt), tag))
    if not cands: return None
    cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return cands[0][2]

def xpath_for_bs4(el) -> str:
    path = []
    cur = el
    while cur and getattr(cur, "name", None):
        sib_idx = 1
        prev = cur
        while prev.previous_sibling:
            prev = prev.previous_sibling
            if getattr(prev, "name", None) == cur.name:
                sib_idx += 1
        path.append(f"/{cur.name}[{sib_idx}]")
        cur = cur.parent
    return "".join(path[::-1]) if path else "/"

def collect_nodes_and_offsets(html_raw: str):
    soup = BeautifulSoup(html_raw, "lxml")
    main_block = detect_main_block(soup)
    text_segments = []
    cursor = 0
    def add_seg(txt: str, node):
        nonlocal cursor
        if not txt.strip(): return
        start = cursor; cursor += len(txt); end = cursor
        depth = 0; nd = node
        while nd and getattr(nd, "name", None):
            depth += 1; nd = nd.parent
        sib_idx = 1
        if node is not None:
            prev = node
            while prev and prev.previous_sibling:
                prev = prev.previous_sibling
                if getattr(prev, "name", None) == node.name:
                    sib_idx += 1
        blk = (node is not None and (node==main_block or (main_block and main_block in node.parents)))
        tag = (node.name if node and getattr(node, "name", None) else "text")
        TAG_VOCAB.setdefault(tag, len(TAG_VOCAB))
        xph = xpath_for_bs4(node) if node else "/"
        return (txt, start, end, {"tag":tag, "depth":depth, "sib":sib_idx, "block":1 if blk else 0, "xpath":xph})

    flat_text = []
    for node in soup.find_all(string=True):
        parent = node.parent
        if not isinstance(node, NavigableString): continue
        txt = str(node); txt = re.sub(r"\s+", " ", txt)
        if not txt.strip(): continue
        seg = add_seg(txt, parent)
        if seg:
            text_segments.append(seg); flat_text.append(txt)

    flat = "".join(flat_text); flat = re.sub(r"\s+", " ", flat).strip()
    return flat, text_segments

def build_anchor_positions(flat_text: str) -> List[int]:
    anchors = []
    for m in re.finditer(r"\b(model|mfg\s*part|manufacturer|brand|vendor|price|our\s+price|regular\s+price)\b", flat_text, re.I):
        anchors.append(m.start())
    return anchors

def nearest_anchor_bucket(token_center: int, anchors: List[int]) -> int:
    if not anchors: return 4
    dist = min(abs(token_center - a) for a in anchors)
    if dist == 0: return 0
    if dist <= 20: return 1
    if dist <= 60: return 2
    if dist <= 120: return 3
    return 4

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
    dom_feats: Dict[str, List[int]]
    labels: Optional[List[int]] = None
    file: str = ""

class DomBertDataset(Dataset):
    def __init__(self, files: List[str], tokenizer, split: str, gold_merged: Dict[str, Dict[str, List[str]]]):
        self.items: List[Example] = []
        self.tokenizer = tokenizer
        for fp in tqdm(files, desc=f"Build {split}"):
            raw = read_file(fp)
            flat, segs = collect_nodes_and_offsets(raw)
            if not flat: continue
            enc = tokenizer(flat, return_offsets_mapping=True, truncation=True, padding="max_length", max_length=MAX_TOKENS)
            input_ids = enc["input_ids"]; attn = enc["attention_mask"]; offs = enc["offset_mapping"]

            dom_tag_ids, dom_depth, dom_sib, dom_block, dom_xpath_b, dom_anchor_b = [], [], [], [], [], []
            anchors = build_anchor_positions(flat)
            for (s,e) in offs:
                if s==0 and e==0:
                    dom_tag_ids.append(0); dom_depth.append(0); dom_sib.append(0)
                    dom_block.append(0); dom_xpath_b.append(0); dom_anchor_b.append(4); continue
                center = (s+e)//2
                seg_meta = None
                for _, a, b, meta in segs:
                    if a <= center < b:
                        seg_meta = meta; break
                if seg_meta is None and segs: seg_meta = segs[-1][3]
                tag = seg_meta["tag"] if seg_meta else "text"
                depth = int(seg_meta["depth"]) if seg_meta else 0
                sib   = int(seg_meta["sib"]) if seg_meta else 0
                block = int(seg_meta["block"]) if seg_meta else 0
                xpath = seg_meta["xpath"] if seg_meta else "/"
                TAG_VOCAB.setdefault(tag, len(TAG_VOCAB))
                tag_id = TAG_VOCAB[tag]
                dom_tag_ids.append(tag_id)
                dom_depth.append(min(depth, 31)); dom_sib.append(min(sib, 31))
                dom_block.append(block)
                xp_depth = xpath.count("/")
                b = 0
                if xp_depth<=1: b=0
                elif xp_depth<=3: b=1
                elif xp_depth<=5: b=2
                elif xp_depth<=10: b=3
                else: b=4
                dom_xpath_b.append(b)
                dom_anchor_b.append(nearest_anchor_bucket(center, anchors))

            labels = [LABEL2ID["O"]]*len(input_ids)
            base = os.path.basename(fp)
            gold_file = load_gold_per_file(os.path.splitext(fp)[0] + ".json")
            gold = gold_file or gold_merged.get(base, {})

            def mark_spans(lst: List[str], ent: str):
                for gtxt in lst:
                    for m in re.finditer(re.escape(gtxt), normalize_text(flat)):
                        gs, ge = m.span(); started = False
                        for i,(s,e) in enumerate(offs):
                            if s==0 and e==0: continue
                            if e<=gs or s>=ge: continue
                            lab = f"I-{ent}"; 
                            if not started: lab = f"B-{ent}"; started=True
                            labels[i] = LABEL2ID.get(lab, LABEL2ID["O"])

            for lab in ["MODEL","PRICE","MANUFACTURER"]:
                vals = gold.get(lab, [])
                mark_spans(vals, lab)

            ex = Example(
                text=flat,
                tokens=self.tokenizer.convert_ids_to_tokens(input_ids),
                input_ids=input_ids,
                attention_mask=attn,
                offset_mapping=[(int(s),int(e)) for (s,e) in offs],
                dom_feats={"tag_id":dom_tag_ids,"depth":dom_depth,"sib":dom_sib,"block":dom_block,"xpath_b":dom_xpath_b,"anchor_b":dom_anchor_b},
                labels=labels,
                file=fp
            )
            self.items.append(ex)

    def __len__(self): return len(self.items)
    def __getitem__(self, idx): return self.items[idx]

class DomBert(nn.Module):
    def __init__(self, base_model: str, num_labels: int, dom_dims: Dict[str,int], proj_dim: int=128):
        super().__init__()
        self.config = AutoConfig.from_pretrained(base_model)
        self.bert   = AutoModel.from_pretrained(base_model, config=self.config)
        H = self.config.hidden_size
        self.tag_emb   = nn.Embedding(max(2, dom_dims["tag_vocab"]), 16)
        self.depth_emb = nn.Embedding(32, 8)
        self.sib_emb   = nn.Embedding(32, 8)
        self.block_emb = nn.Embedding(2, 4)
        self.xpath_emb = nn.Embedding(5, 8)
        self.adist_emb = nn.Embedding(5, 8)
        dom_total = 16+8+8+4+8+8
        self.dom_proj = nn.Linear(dom_total, proj_dim)
        self.fuse     = nn.Linear(H+proj_dim, H)
        self.dropout  = nn.Dropout(0.1)
        self.cls      = nn.Linear(H, num_labels)

    def forward(self, input_ids, attention_mask, dom_feats, labels=None, class_weights=None):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        dom_emb = torch.cat([
            self.tag_emb(dom_feats["tag_id"]),
            self.depth_emb(dom_feats["depth"]),
            self.sib_emb(dom_feats["sib"]),
            self.block_emb(dom_feats["block"]),
            self.xpath_emb(dom_feats["xpath_b"]),
            self.adist_emb(dom_feats["anchor_b"]),
        ], dim=-1)
        dom_emb = torch.tanh(self.dom_proj(dom_emb))
        fused   = torch.relu(self.fuse(torch.cat([out, dom_emb], dim=-1)))
        logits  = self.cls(self.dropout(fused))
        loss = None
        if labels is not None:
            if class_weights is not None:
                loss_fct = nn.CrossEntropyLoss(ignore_index=-100, weight=class_weights)
            else:
                loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
        return logits, loss

def collate(batch: List[Example]):
    input_ids = torch.tensor([ex.input_ids for ex in batch], dtype=torch.long)
    attn      = torch.tensor([ex.attention_mask for ex in batch], dtype=torch.long)
    dom_feats = {
        "tag_id":  torch.tensor([ex.dom_feats["tag_id"] for ex in batch], dtype=torch.long),
        "depth":   torch.tensor([ex.dom_feats["depth"]  for ex in batch], dtype=torch.long),
        "sib":     torch.tensor([ex.dom_feats["sib"]    for ex in batch], dtype=torch.long),
        "block":   torch.tensor([ex.dom_feats["block"]  for ex in batch], dtype=torch.long),
        "xpath_b": torch.tensor([ex.dom_feats["xpath_b"]for ex in batch], dtype=torch.long),
        "anchor_b":torch.tensor([ex.dom_feats["anchor_b"]for ex in batch], dtype=torch.long),
    }
    labels = torch.tensor([ex.labels for ex in batch], dtype=torch.long) if batch[0].labels is not None else None
    meta = [{"file": ex.file, "offsets": ex.offset_mapping, "text": ex.text} for ex in batch]
    return input_ids, attn, dom_feats, labels, meta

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
        val = normalize_text(text[s:e])
        if val: out[lab].append(val)
    return {k: sorted(set(v)) for k,v in out.items()}

def eval_presence_for_items(items: List[Example], perfile_preds: Dict[str, Dict[str, List[str]]]) -> Tuple[float,float,float,float]:
    gold_merged = load_merged_gold(MERGED_GOLD)
    n = 0; m_sum = 0; p_sum = 0; manu_sum = 0; a_sum = 0
    for ex in items:
        base = os.path.basename(ex.file)
        gold_file = load_gold_per_file(os.path.splitext(ex.file)[0] + ".json")
        gold = gold_file or gold_merged.get(base)
        if gold is None: continue
        preds = perfile_preds.get(ex.file, {})
        g_has_model = bool(gold.get("MODEL"));        p_has_model = bool(preds.get("MODEL"))
        g_has_price = bool(gold.get("PRICE"));        p_has_price = bool(preds.get("PRICE"))
        g_has_manu  = bool(gold.get("MANUFACTURER")); p_has_manu  = bool(preds.get("MANUFACTURER"))

        mp = 100 if (g_has_model == p_has_model) else 0
        pp = 100 if (g_has_price == p_has_price) else 0
        bp = 100 if (g_has_manu  == p_has_manu)  else 0
        ap = 100 if (mp==100 and pp==100 and bp==100) else 0

        n += 1; m_sum += mp; p_sum += pp; manu_sum += bp; a_sum += ap
    if n == 0: return 0.0, 0.0, 0.0, 0.0
    return m_sum/n, p_sum/n, manu_sum/n, a_sum/n

# =========================
# Train / Infer
# =========================
def ensure_dir(p: str):
    pathlib.Path(p).mkdir(parents=True, exist_ok=True)

def _format_price_list(vals: List[str]) -> str:
    out = []
    for v in vals[:2]:
        vv = v
        if not vv.startswith("$"):
            digits = re.sub(r"[^\d\.]", "", vv)
            if digits: vv = "$" + digits
        vv = _norm_price_str(vv); out.append(vv)
    return "; ".join(sorted(set(out)))

def _format_manu_list(vals: List[str]) -> str:
    cleaned = [v for v in vals if v]
    if not cleaned: return ""
    return "; ".join(sorted(set(cleaned[:2])))

def run_inference_collect_preds(model, loader, device) -> Dict[str, Dict[str, List[str]]]:
    perfile = {}
    model.eval()
    with torch.no_grad():
        for input_ids, attn, dom_feats, labels, meta in loader:
            input_ids = input_ids.to(device); attn = attn.to(device)
            dom_feats = {k:v.to(device) for k,v in dom_feats.items()}
            logits,_ = model(input_ids=input_ids, attention_mask=attn, dom_feats=dom_feats, labels=None)
            dec = decode_bio_to_sets(meta[0], logits[0].cpu())

            if USE_REGEX_BACKOFF:
                raw = read_file(meta[0]["file"])
                plain = strip_html_to_text(raw)
                rb = regex_backoff_candidates(plain, raw_html=raw)
                for lab in ["MODEL","PRICE","MANUFACTURER"]:
                    if not dec.get(lab) and rb.get(lab):
                        dec[lab] = rb[lab]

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

    dom_dims = {"tag_vocab": len(TAG_VOCAB)}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DomBert(BASE_MODEL, num_labels=len(LABELS), dom_dims=dom_dims).to(device)

    # Ưu tiên PRICE & MANUFACTURER nhẹ
    weights = torch.ones(len(LABELS), dtype=torch.float32, device=device)
    weights[LABEL2ID["B-PRICE"]]        = 1.2
    weights[LABEL2ID["I-PRICE"]]        = 1.2
    weights[LABEL2ID["B-MANUFACTURER"]] = 1.2
    weights[LABEL2ID["I-MANUFACTURER"]] = 1.2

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
        for input_ids, attn, dom_feats, labels, meta in pbar:
            input_ids = input_ids.to(device); attn = attn.to(device)
            dom_feats = {k:v.to(device) for k,v in dom_feats.items()}
            labels    = labels.to(device)

            opt.zero_grad()
            _, loss = model(input_ids=input_ids, attention_mask=attn, dom_feats=dom_feats, labels=labels, class_weights=weights)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step()
            pbar.set_postfix(loss=float(loss))

        # Validate
        val_loss_acc = 0.0; val_loss_count = 0
        model.eval()
        with torch.no_grad():
            for input_ids, attn, dom_feats, labels, meta in val_loader:
                input_ids = input_ids.to(device); attn = attn.to(device)
                dom_feats = {k:v.to(device) for k,v in dom_feats.items()}
                labels    = labels.to(device)
                _, vloss = model(input_ids=input_ids, attention_mask=attn, dom_feats=dom_feats, labels=labels, class_weights=weights)
                if vloss is not None:
                    val_loss_acc += float(vloss); val_loss_count += 1
        val_loss = (val_loss_acc/val_loss_count) if val_loss_count>0 else float("inf")

        val_preds = run_inference_collect_preds(model, val_loader, device)
        vm, vp, vmanu, vall3 = eval_presence_for_items(ds_val.items, val_preds)
        val_presence = vall3

        if ES_MONITOR == "presence":
            current = val_presence
            better = (best_metric is None) or (current > best_metric + ES_MIN_DELTA*100.0)
        else:
            current = val_loss
            better = (best_metric is None) or (current < best_metric - ES_MIN_DELTA)

        print(f"[VAL] ep{ep}  loss={val_loss:.4f}  presence(model/price/manufacturer/all3)={vm:.2f}/{vp:.2f}/{vmanu:.2f}/{val_presence:.2f}")

        if better:
            best_metric = current
            best_state  = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
            print(f"  ↳ New best ({ES_MONITOR}): {best_metric:.4f}.")
        else:
            patience += 1
            print(f"  ↳ No improvement. patience={patience}/{ES_PATIENCE}")
            if patience >= ES_PATIENCE:
                print("  ↳ Early stopping triggered.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    ckpt_dir = os.path.join(SAVE_CKPT_DIR, f"seed{seed}")
    ensure_dir(ckpt_dir)
    torch.save(model.state_dict(), os.path.join(ckpt_dir, "pytorch_model.bin"))
    tokenizer.save_pretrained(ckpt_dir)
    print(f"Saved checkpoint to {ckpt_dir}  (restored best = {best_state is not None})")

    # TEST inference + presence + CSV rộng
    infer_and_eval_presence(seed, ds_test, tokenizer, model, test_loader)

def infer_and_eval_presence(seed: int, ds_test: 'DomBertDataset', tokenizer, model, loader):
    ensure_dir(OUT_DIR)
    device = next(model.parameters()).device

    pred_wide_csv = os.path.join(OUT_DIR, f"{DOMAIN.lower()}_seed{seed}_pred_wide.csv")
    met_csv       = os.path.join(OUT_DIR, f"{DOMAIN.lower()}_seed{seed}_metrics_presence.csv")
    gold_merged   = load_merged_gold(MERGED_GOLD)

    with open(pred_wide_csv, "w", newline="", encoding="utf-8") as fw:
        w = csv.writer(fw); w.writerow(["file","model","price","manufacturer"])
        model.eval(); perfile = {}
        with torch.no_grad():
            for input_ids, attn, dom_feats, labels, meta in tqdm(loader, desc=f"Seed {seed} Infer"):
                input_ids = input_ids.to(device); attn = attn.to(device)
                dom_feats = {k:v.to(device) for k,v in dom_feats.items()}
                logits,_ = model(input_ids=input_ids, attention_mask=attn, dom_feats=dom_feats, labels=None)
                dec = decode_bio_to_sets(meta[0], logits[0].cpu())
                if USE_REGEX_BACKOFF:
                    raw = read_file(meta[0]["file"])
                    plain = strip_html_to_text(raw)
                    rb = regex_backoff_candidates(plain, raw_html=raw)
                    for lab in ["MODEL","PRICE","MANUFACTURER"]:
                        if not dec.get(lab) and rb.get(lab):
                            dec[lab] = rb[lab]
                perfile[meta[0]["file"]] = dec

                def _join(lab):
                    vals = dec.get(lab, [])
                    if lab == "PRICE":        return _format_price_list(vals)
                    if lab == "MANUFACTURER": return _format_manu_list(vals)
                    return "; ".join(sorted(set(vals[:2])))

                w.writerow([meta[0]["file"], _join("MODEL"), _join("PRICE"), _join("MANUFACTURER")])

    print(f"[{DOMAIN}] Seed {seed} wide predictions → {pred_wide_csv}")

    totals = {"files":0, "model_sum":0, "price_sum":0, "manu_sum":0, "all3_sum":0}
    with open(met_csv, "w", newline="", encoding="utf-8") as fw:
        w = csv.writer(fw)
        w.writerow(["seed","file","model_presence","price_presence","manufacturer_presence","all3_presence"])
        for ex in ds_test.items:
            base = os.path.basename(ex.file)
            gold_file = load_gold_per_file(os.path.splitext(ex.file)[0] + ".json")
            gold = gold_file or gold_merged.get(base)
            if gold is None: continue
            preds = perfile.get(ex.file, {})

            g_has_model = bool(gold.get("MODEL"));        p_has_model = bool(preds.get("MODEL"))
            g_has_price = bool(gold.get("PRICE"));        p_has_price = bool(preds.get("PRICE"))
            g_has_manu  = bool(gold.get("MANUFACTURER")); p_has_manu  = bool(preds.get("MANUFACTURER"))

            model_pres = 100 if (g_has_model == p_has_model) else 0
            price_pres = 100 if (g_has_price == p_has_price) else 0
            manu_pres  = 100 if (g_has_manu  == p_has_manu)  else 0
            all3       = 100 if (model_pres==100 and price_pres==100 and manu_pres==100) else 0

            totals["files"] += 1
            totals["model_sum"]  += model_pres
            totals["price_sum"]  += price_pres
            totals["manu_sum"]   += manu_pres
            totals["all3_sum"]   += all3

            w.writerow([seed, ex.file, model_pres, price_pres, manu_pres, all3])

        if totals["files"]>0:
            w.writerow([seed, "__SUMMARY__",
                        f"{totals['model_sum']/totals['files']:.2f}",
                        f"{totals['price_sum']/totals['files']:.2f}",
                        f"{totals['manu_sum']/totals['files']:.2f}",
                        f"{totals['all3_sum']/totals['files']:.2f}"])
    print(f"[{DOMAIN}] Seed {seed} presence metrics → {met_csv}")

# =========================
# Aggregate across seeds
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
                        "model": float(row["model_presence"]),
                        "price": float(row["price_presence"]),
                        "manu": float(row["manufacturer_presence"]),
                        "all3": float(row["all3_presence"]),
                    })
    if not summaries:
        print("No presence summaries to aggregate."); return

    sum_csv = os.path.join(out_dir, f"{DOMAIN.lower()}_presence_summary.csv")
    with open(sum_csv, "w", newline="", encoding="utf-8") as fw:
        w = csv.writer(fw)
        w.writerow(["seed","mean_model_presence","mean_price_presence","mean_manufacturer_presence","mean_all3_presence"])
        for r in sorted(summaries, key=lambda x: x["seed"]):
            w.writerow([r["seed"], f"{r['model']:.2f}", f"{r['price']:.2f}", f"{r['manu']:.2f}", f"{r['all3']:.2f}"])

    models = [r["model"] for r in summaries]
    prices = [r["price"] for r in summaries]
    manus  = [r["manu"] for r in summaries]
    alls   = [r["all3"]  for r in summaries]
    agg_csv = os.path.join(out_dir, f"{DOMAIN.lower()}_presence_aggregate.csv")
    with open(agg_csv, "w", newline="", encoding="utf-8") as fw:
        w = csv.writer(fw)
        w.writerow(["domain","seeds",
                    "mean_model","mean_price","mean_manufacturer","mean_all3",
                    "std_model","std_price","std_manufacturer","std_all3",
                    "n_files_note"])
        w.writerow([
            DOMAIN,
            ",".join(str(r["seed"]) for r in summaries),
            f"{statistics.mean(models):.2f}",
            f"{statistics.mean(prices):.2f}",
            f"{statistics.mean(manus):.2f}",
            f"{statistics.mean(alls):.2f}",
            f"{(statistics.pstdev(models) if len(models)>1 else 0.0):.2f}",
            f"{(statistics.pstdev(prices) if len(prices)>1 else 0.0):.2f}",
            f"{(statistics.pstdev(manus)  if len(manus)>1  else 0.0):.2f}",
            f"{(statistics.pstdev(alls)   if len(alls)>1   else 0.0):.2f}",
            "Presence on test files with gold; MODEL/PRICE/MANUFACTURER + all3"
        ])
    print(f"✓ Wrote per-seed presence summary: {sum_csv}")
    print(f"✓ Wrote presence aggregate:       {agg_csv}")

# =========================
# Main
# =========================
def main():
    pathlib.Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    for sd in SEEDS:
        train_one_seed(sd)
    aggregate_presence_across_seeds(OUT_DIR, SEEDS)

if __name__ == "__main__":
    main()
