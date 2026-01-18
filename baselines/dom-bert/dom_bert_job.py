#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
DOM+BERT for Job IE (TITLE, COMPANY, LOCATION, DATE)
- Aggressive backoff: ALWAYS merge JSON-LD + DOM + regex with model spans (not only fill-when-empty).
- Deep JSON-LD (@graph, lists); rich selectors for major job sites.
- Strong date parser (ISO, long/short forms, relative "X days ago"); presence-oriented.
- Clear all4 explanation in logs.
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
DOMAIN         = "Job"
HTML_DIR       = "job_html"
MERGED_GOLD    = "job_gt_merged.json"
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

# Heuristic switches
USE_REGEX_BACKOFF       = True
AGGRESSIVE_BACKOFF_MERGE= True   # <— mới: luôn gộp backoff vào dự đoán
FORCE_PRED_ONLY_EVAL    = False  # dùng GOLD nếu có

# Early Stopping
ES_MONITOR     = "presence"   # 'presence' or 'loss'
ES_PATIENCE    = 3
ES_MIN_DELTA   = 0.002        # presence:+0.2%; loss:-0.002

# BIO labels
LABELS = ["O",
          "B-TITLE", "I-TITLE",
          "B-COMPANY", "I-COMPANY",
          "B-LOCATION","I-LOCATION",
          "B-DATE",  "I-DATE"]
LABEL2ID = {lab:i for i,lab in enumerate(LABELS)}
ID2LABEL = {i:lab for lab,i in LABEL2ID.items()}
PRESENCE_LABELS = ["TITLE","COMPANY","LOCATION","DATE"]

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
            if lab not in ["TITLE","COMPANY","LOCATION","DATE"]:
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

MERGED_LABEL_MAP = {"title":"TITLE","company":"COMPANY","location":"LOCATION","date":"DATE"}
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
# Regex / Heuristics (Job)
# =========================
MONTHS = {
    "january":"01","february":"02","march":"03","april":"04","may":"05","june":"06",
    "july":"07","august":"08","september":"09","october":"10","november":"11","december":"12",
    "jan":"01","feb":"02","mar":"03","apr":"04","may":"05","jun":"06","jul":"07","aug":"08",
    "sep":"09","sept":"09","oct":"10","nov":"11","dec":"12",
}
DATE_PATTERNS = [
    re.compile(r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+(\d{1,2}),\s*(\d{4})", re.I),
    re.compile(r"\b(\d{1,2})\s+(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+(\d{4})\b", re.I),
    re.compile(r"\b(\d{4})-(\d{2})-(\d{2})(?:[T\s]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?)?\b"),
    re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b"),
    re.compile(r"\b(\d{1,2})-(\d{1,2})-(\d{4})\b"),
]
RELATIVE_DATE_RE = re.compile(r"\b(\d+)\s+(minute|hour|day|week|month|year)s?\s+ago\b", re.I)
POSTED_HINT = re.compile(r"\b(date\s*posted|posted\s*on|posted|posting\s*date|publish(?:ed)?\s*on?)\b", re.I)
COMPANY_HINT = re.compile(r"\b(company|employer|hiring\s*organization|hiring\s*company|agency)\b", re.I)
LOCATION_HINT= re.compile(r"\b(location|city|state|province|country|region|area)\b", re.I)
TITLE_HINT   = re.compile(r"\b(title|position\s*title|job\s*title|role)\b", re.I)
CITY_ST_RE = re.compile(r"\b([A-Z][a-zA-Z\.\-']+(?:\s+[A-Z][a-zA-Z\.\-']+)*)\s*,\s*([A-Z]{2})(?:\s*,\s*(?:USA|United States))?\b")
CITY_STATE_LONG_RE = re.compile(r"\b([A-Z][a-zA-Z\.\-']+(?:\s+[A-Z][a-zA-Z\.\-']+)*)\s*,\s*([A-Z][a-z]+)(?:\s*,\s*(?:USA|United States))?\b")
REMOTE_RE = re.compile(r"\b(remote|hybrid|work\s*from\s*home)\b", re.I)

def _norm_date_str(s: str) -> Optional[str]:
    if not s: return None
    s = s.strip()
    for pat in DATE_PATTERNS:
        m = pat.search(s)
        if not m: 
            continue
        if pat is DATE_PATTERNS[0]:  # Mon DD, YYYY
            mon = MONTHS.get(m.group(1).lower()[:3])
            d = int(m.group(2)); y = int(m.group(3))
            if mon: return f"{y:04d}-{int(mon):02d}-{d:02d}"
        if pat is DATE_PATTERNS[1]:  # DD Mon YYYY
            d = int(m.group(1)); mon = MONTHS.get(m.group(2).lower()[:3]); y = int(m.group(3))
            if mon: return f"{y:04d}-{int(mon):02d}-{d:02d}"
        if pat is DATE_PATTERNS[2]:  # ISO
            y = int(m.group(1)); mm = int(m.group(2)); dd = int(m.group(3))
            return f"{y:04d}-{mm:02d}-{dd:02d}"
        if pat is DATE_PATTERNS[3]:  # mm/dd/yyyy
            mm = int(m.group(1)); dd = int(m.group(2)); y = int(m.group(3))
            return f"{y:04d}-{mm:02d}-{dd:02d}"
        if pat is DATE_PATTERNS[4]:  # dd-mm-yyyy
            dd = int(m.group(1)); mm = int(m.group(2)); y = int(m.group(3))
            return f"{y:04d}-{mm:02d}-{dd:02d}"
    if RELATIVE_DATE_RE.search(s):
        return f"rel: {RELATIVE_DATE_RE.search(s).group(0)}".lower()
    return None

def _norm_location_str(s: str) -> Optional[str]:
    if not s: return None
    s = _clean_text(s)
    if REMOTE_RE.search(s):
        return "remote"
    m = CITY_ST_RE.search(s)
    if m:
        return f"{m.group(1)}, {m.group(2)}"
    m = CITY_STATE_LONG_RE.search(s)
    if m:
        city = m.group(1); state = m.group(2).title()
        return f"{city}, {state}"
    return s

def _strip_title_noise(t: str) -> str:
    t = _clean_text(t)
    # common splitters
    for sep in [" | ", " – ", " — ", " - ", " · ", " • "]:
        if sep in t:
            parts = [p.strip() for p in t.split(sep) if p.strip()]
            if parts:
                pref = [p for p in parts if re.search(r"\b(job|engineer|developer|manager|designer|analyst|intern|lead|director|specialist|scientist|consultant)\b", p, re.I)]
                t = (pref[0] if pref else parts[0])
                break
    # tail site
    t = re.sub(r"\s*-\s*(indeed|linkedin|careerbuilder|monster|dice|glassdoor|simplyhired|ziprecruiter)\b.*$", "", t, flags=re.I)
    # remove " at Company"
    t = re.sub(r"\s+at\s+.+$", "", t, flags=re.I)
    return t.strip()

def _maybe_company_from_title(t: str) -> Optional[str]:
    m = re.search(r"\bat\s+(.+)$", _clean_text(t), flags=re.I)
    if m:
        comp = m.group(1).strip(" -–—|")
        comp = re.split(r"\s+\|\s+| - | – | — ", comp)[0].strip()
        if comp and len(comp) > 1:
            return comp
    return None

# ========== JSON-LD ==========
def _yield_json_nodes(txt: str):
    try:
        data = json.loads(txt)
    except Exception:
        return
    stack = [data]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if "@graph" in node and isinstance(node["@graph"], list):
                stack.extend(node["@graph"])
            else:
                yield node
            for v in node.values():
                if isinstance(v, (list, dict)):
                    stack.append(v)
        elif isinstance(node, list):
            stack.extend(node)

def parse_jsonld_jobposting(raw_html: str) -> Dict[str, List[str]]:
    out = {}
    try:
        soup = BeautifulSoup(raw_html, "lxml")
        for sc in soup.find_all("script", {"type":"application/ld+json"}):
            txt = sc.string or sc.get_text() or ""
            txt = txt.strip()
            if not txt:
                continue
            for node in _yield_json_nodes(txt):
                if not isinstance(node, dict):
                    continue
                types = node.get("@type")
                types_l = [types] if isinstance(types, str) else (types or [])
                types_l = [str(t).lower() for t in types_l if isinstance(t, (str,int))]
                looks_job = any("jobposting" in t for t in types_l) or any(k in node for k in ("datePosted","hiringOrganization","employmentOrganization","jobLocation"))
                if not looks_job:
                    continue
                # Title
                t = (node.get("title") or node.get("name") or node.get("titleText") or "")
                if isinstance(t, str) and t.strip():
                    out.setdefault("TITLE", []).append(normalize_text(_strip_title_noise(t)))
                # Company
                org = node.get("hiringOrganization") or node.get("employmentOrganization") or node.get("hiringCompany") or {}
                cname = None
                if isinstance(org, dict):
                    cname = org.get("name") or org.get("legalName")
                elif isinstance(org, str):
                    cname = org
                if cname:
                    out.setdefault("COMPANY", []).append(normalize_text(_clean_text(cname)))
                # Location
                def push_addr(addr):
                    if isinstance(addr, dict):
                        locality = addr.get("addressLocality")
                        region   = addr.get("addressRegion")
                        if locality or region:
                            val = ", ".join([x for x in [locality, region] if x])
                            out.setdefault("LOCATION", []).append(normalize_text(_norm_location_str(val)))
                jloc = node.get("jobLocation") or node.get("jobLocations")
                if isinstance(jloc, dict):
                    push_addr(jloc.get("address", {}))
                elif isinstance(jloc, list):
                    for el in jloc:
                        if isinstance(el, dict):
                            push_addr(el.get("address", {}))
                # Date
                for dk in ["datePosted","datePublished","validThrough","dateCreated","dateModified"]:
                    d = node.get(dk)
                    if isinstance(d, str):
                        iso = _norm_date_str(d) or normalize_text(d)
                        if iso:
                            out.setdefault("DATE", []).append(iso)
    except Exception:
        pass
    # dedup
    for k,v in list(out.items()):
        ded=[]; seen=set()
        for x in v:
            xx=(x or "").strip()
            if xx and xx not in seen:
                seen.add(xx); ded.append(xx)
        out[k]=ded[:2]
    return out

# ========== Meta + DOM ==========
META_TITLE_KEYS = [
    ("property","og:title"), ("name","twitter:title"), ("name","title"), ("itemprop","title"),
]
META_DATE_KEYS = [
    ("property","article:published_time"), ("property","article:modified_time"),
    ("name","date"), ("name","DC.date"), ("name","pubdate"), ("itemprop","datePosted"),
]

TITLE_SEL = [
    "h1#jobTitle","h1[data-automation='job-detail-title']",".jobsearch-JobInfoHeader-title",
    "[id*='job-title']","[class*='job-title']",
    "header h1","article h1","main h1","section h1","h1",
    "header h2","article h2","main h2","section h2","h2",
]
COMPANY_SEL = [
    "[itemprop='hiringOrganization'] [itemprop='name']",
    "[itemtype*='Organization'] [itemprop='name']",
    "[data-company-name]","[data-testid*='company']",
    "a[class*='company']","[class*='companyName']","[id*='companyName']",
    "[class*='company']","[id*='company']",
    "[class*='employer']","[id*='employer']",
    "[class*='hiring']","[id*='hiring']",
    ".jobsearch-InlineCompanyRating div:first-child",
    ".byline",".job-company",".jobHeader .subheader",".jobHeader .subtitle"
]
LOCATION_SEL = [
    ".jobsearch-JobInfoHeader-subtitle div:last-child",
    "[data-testid*='location']","[class*='location']","[id*='location']",
    "[class*='job-location']","[id*='job-location']",
    "[itemprop='addressLocality']","[itemprop='addressRegion']",
]
DATE_SEL = [
    "time[datetime]","[itemprop='datePosted']","[data-testid*='posted']",
    "[class*='posted']","[id*='posted']",
    "[class*='date']","[id*='date']",
    "[class*='publish']","[id*='publish']",
]

def bs4_find_job_candidates(raw_html: str) -> Dict[str, List[str]]:
    soup = BeautifulSoup(raw_html, "lxml")
    res: Dict[str, List[str]] = defaultdict(list)

    # META
    for attr, key in META_TITLE_KEYS:
        tag = soup.find("meta", {attr:key})
        if tag:
            t = tag.get("content") or ""
            t = _strip_title_noise(t)
            if t: res.setdefault("TITLE", []).append(normalize_text(t))
    for attr, key in META_DATE_KEYS:
        tag = soup.find("meta", {attr:key})
        if tag:
            d = tag.get("content") or ""
            iso = _norm_date_str(d) or normalize_text(d)
            if iso: res.setdefault("DATE", []).append(iso)

    def add_text(nodes, key, post=None, hint=None):
        vals=[]
        for n in nodes:
            txt = _clean_text(n.get_text(" ", strip=True))
            if not txt: continue
            if hint and not hint.search(txt): 
                continue
            if key=="TITLE":
                txt = _strip_title_noise(txt)
            if post:
                txt = post(txt)
                if not txt: continue
            vals.append(txt)
        out=[]; seen=set()
        for v in vals:
            vn = normalize_text(v)
            if vn and vn not in seen:
                seen.add(vn); out.append(vn)
            if len(out)>=2: break
        if out:
            res.setdefault(key, []).extend(out)

    # Title
    for sel in TITLE_SEL:
        add_text(soup.select(sel), "TITLE")

    # Company
    for sel in COMPANY_SEL:
        add_text(soup.select(sel), "COMPANY")

    # Near title siblings
    h1 = soup.find("h1")
    if h1 and h1.parent:
        for s in h1.parent.find_all(["div","span","p"], recursive=False)[:4]:
            add_text([s], "COMPANY")

    # Location
    for sel in LOCATION_SEL:
        add_text(soup.select(sel), "LOCATION", post=_norm_location_str)

    # Date
    for t in soup.select("time[datetime]"):
        iso = _norm_date_str(t.get("datetime") or t.get_text(" ", strip=True))
        if iso: res.setdefault("DATE", []).append(iso)
    for sel in DATE_SEL:
        add_text(soup.select(sel), "DATE", post=_norm_date_str)

    # Label-like structures
    def scan_table_like(blk):
        for row in blk.find_all("tr"):
            th = row.find(["th","td"]); tds = row.find_all("td")
            if not th or not tds: continue
            label = _clean_text(th.get_text(" ", strip=True))
            value = _clean_text(" ".join([td.get_text(" ", strip=True) for td in tds[1:]]) or tds[-1].get_text(" ", strip=True))
            if TITLE_HINT.search(label):
                res.setdefault("TITLE", []).append(normalize_text(_strip_title_noise(value)))
            elif COMPANY_HINT.search(label):
                res.setdefault("COMPANY", []).append(normalize_text(value))
            elif LOCATION_HINT.search(label):
                res.setdefault("LOCATION", []).append(normalize_text(_norm_location_str(value)))
            elif POSTED_HINT.search(label):
                val = _norm_date_str(value) or normalize_text(value)
                res.setdefault("DATE", []).append(val)

        for dl in blk.find_all("dl"):
            for dt in dl.find_all("dt"):
                lab = _clean_text(dt.get_text(" ", strip=True))
                dd = dt.find_next_sibling("dd")
                if not dd: continue
                value = _clean_text(dd.get_text(" ", strip=True))
                if TITLE_HINT.search(lab):
                    res.setdefault("TITLE", []).append(normalize_text(_strip_title_noise(value)))
                elif COMPANY_HINT.search(lab):
                    res.setdefault("COMPANY", []).append(normalize_text(value))
                elif LOCATION_HINT.search(lab):
                    res.setdefault("LOCATION", []).append(normalize_text(_norm_location_str(value)))
                elif POSTED_HINT.search(lab):
                    val = _norm_date_str(value) or normalize_text(value)
                    res.setdefault("DATE", []).append(val)

        for li in blk.find_all("li"):
            txt = _clean_text(li.get_text(" ", strip=True))
            parts = re.split(r"[:：]\s*", txt, maxsplit=1)
            if len(parts)==2:
                lab, value = parts[0], parts[1]
                if TITLE_HINT.search(lab):
                    res.setdefault("TITLE", []).append(normalize_text(_strip_title_noise(value)))
                elif COMPANY_HINT.search(lab):
                    res.setdefault("COMPANY", []).append(normalize_text(value))
                elif LOCATION_HINT.search(lab):
                    res.setdefault("LOCATION", []).append(normalize_text(_norm_location_str(value)))
                elif POSTED_HINT.search(lab):
                    val = _norm_date_str(value) or normalize_text(value)
                    res.setdefault("DATE", []).append(val)
    scan_table_like(soup)

    # Fallbacks
    if res.get("TITLE") and not res.get("COMPANY"):
        comp = _maybe_company_from_title(res["TITLE"][0])
        if comp:
            res.setdefault("COMPANY", []).append(normalize_text(comp))

    plain = strip_html_to_text(raw_html)
    if "COMPANY" not in res:
        m = re.search(r"(?:^|\b)(?:company|employer)\s*[:：]\s*([^\.;\n]+)", plain, flags=re.I)
        if m:
            res.setdefault("COMPANY", []).append(normalize_text(m.group(1).strip()))
    if "DATE" not in res:
        m = re.search(r"(?:posted|date\s*posted|posting\s*date|published)\s*[:：]\s*([^\.;\n]+)", plain, flags=re.I)
        if m:
            iso = _norm_date_str(m.group(1)) or normalize_text(m.group(1))
            if iso: res.setdefault("DATE", []).append(iso)
        else:
            m2 = RELATIVE_DATE_RE.search(plain)
            if m2:
                res.setdefault("DATE", []).append(normalize_text(f"rel: {m2.group(0)}"))
        if "DATE" not in res:
            for pat in DATE_PATTERNS:
                mm = pat.search(plain)
                if mm:
                    res.setdefault("DATE", []).append(_norm_date_str(mm.group(0)) or normalize_text(mm.group(0)))
                    break

    # Dedup & cap 2
    for k, v in list(res.items()):
        seen=set(); out=[]
        for x in v:
            xx = (x or "").strip()
            if not xx: continue
            if xx not in seen:
                seen.add(xx); out.append(xx)
            if len(out)>=2: break
        res[k] = out
    return res

def regex_backoff_candidates(text: str, raw_html: Optional[str] = None) -> Dict[str, List[str]]:
    res = {}
    if raw_html:
        jl = parse_jsonld_jobposting(raw_html)
        for k,v in jl.items():
            if v: res.setdefault(k, []).extend(v)
        dom = bs4_find_job_candidates(raw_html)
        for k,v in dom.items():
            if v: res.setdefault(k, []).extend(v)
    # final dedup
    for k,v in list(res.items()):
        seen=set(); out=[]
        for x in v:
            xx = (x or "").strip()
            if xx and xx not in seen:
                seen.add(xx); out.append(xx)
            if len(out)>=2: break
        res[k] = out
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
        hint = (name in ["article","main","section"]) or ("job" in attrs) or ("content" in attrs) or ("posting" in attrs)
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
    for m in re.finditer(r"\b(title|position|company|employer|location|posted|date|publish(?:ed)?)\b", flat_text, re.I):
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
                            lab = f"I-{ent}"
                            if not started: lab = f"B-{ent}"; started=True
                            labels[i] = LABEL2ID.get(lab, LABEL2ID["O"])

            for lab in ["TITLE","COMPANY","LOCATION","DATE"]:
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

def _presence_from_bools(b: bool, p: bool) -> int:
    return 100 if (b == p) else 0

def eval_presence_gold(items: List[Example], perfile_preds: Dict[str, Dict[str, List[str]]], merged_gold: Dict[str, Dict[str, List[str]]]) -> Tuple[List[Tuple], Dict[str,float], int]:
    rows = []
    totals = {"files":0, "title_sum":0, "company_sum":0, "location_sum":0, "date_sum":0, "all4_sum":0}
    for ex in items:
        base = os.path.basename(ex.file)
        gold_file = load_gold_per_file(os.path.splitext(ex.file)[0] + ".json")
        gold = gold_file or merged_gold.get(base)
        if gold is None: 
            continue
        preds = perfile_preds.get(ex.file, {})
        gT,gC,gL,gD = bool(gold.get("TITLE")), bool(gold.get("COMPANY")), bool(gold.get("LOCATION")), bool(gold.get("DATE"))
        pT,pC,pL,pD = bool(preds.get("TITLE")),bool(preds.get("COMPANY")),bool(preds.get("LOCATION")),bool(preds.get("DATE"))
        tp=_presence_from_bools(gT,pT); cp=_presence_from_bools(gC,pC); lp=_presence_from_bools(gL,pL); dp=_presence_from_bools(gD,pD)
        a4 = 100 if (tp==100 and cp==100 and lp==100 and dp==100) else 0
        totals["files"] += 1
        totals["title_sum"]    += tp
        totals["company_sum"]  += cp
        totals["location_sum"] += lp
        totals["date_sum"]     += dp
        totals["all4_sum"]     += a4
        rows.append((ex.file, tp, cp, lp, dp, a4))
    summary = {}
    if totals["files"]>0:
        summary = {
            "title": totals['title_sum']/totals['files'],
            "company": totals['company_sum']/totals['files'],
            "location": totals['location_sum']/totals['files'],
            "date": totals['date_sum']/totals['files'],
            "all4": totals['all4_sum']/totals['files'],
        }
    return rows, summary, totals["files"]

def eval_presence_pred_only(items: List[Example], perfile_preds: Dict[str, Dict[str, List[str]]]) -> Tuple[List[Tuple], Dict[str,float]]:
    rows = []
    totals = {"files":0, "title_sum":0, "company_sum":0, "location_sum":0, "date_sum":0, "all4_sum":0}
    for ex in items:
        preds = perfile_preds.get(ex.file, {})
        pT,pC,pL,pD = bool(preds.get("TITLE")),bool(preds.get("COMPANY")),bool(preds.get("LOCATION")),bool(preds.get("DATE"))
        tp = 100 if pT else 0
        cp = 100 if pC else 0
        lp = 100 if pL else 0
        dp = 100 if pD else 0
        a4 = 100 if (pT and pC and pL and pD) else 0
        totals["files"] += 1
        totals["title_sum"]    += tp
        totals["company_sum"]  += cp
        totals["location_sum"] += lp
        totals["date_sum"]     += dp
        totals["all4_sum"]     += a4
        rows.append((ex.file, tp, cp, lp, dp, a4))
    summary = {}
    if totals["files"]>0:
        summary = {
            "title": totals['title_sum']/totals['files'],
            "company": totals['company_sum']/totals['files'],
            "location": totals['location_sum']/totals['files'],
            "date": totals['date_sum']/totals['files'],
            "all4": totals['all4_sum']/totals['files'],
        }
    return rows, summary

# =========================
# Train / Infer
# =========================
def ensure_dir(p: str):
    pathlib.Path(p).mkdir(parents=True, exist_ok=True)

def _format_title(vals: List[str]) -> str:
    if not vals: return ""
    out = []
    for v in vals[:2]:
        vv = _strip_title_noise(v)
        out.append(vv)
    return "; ".join(sorted(set(out)))

def _format_company(vals: List[str]) -> str:
    cleaned = [v for v in vals if v]
    if not cleaned: return ""
    return "; ".join(sorted(set(cleaned[:2])))

def _format_location(vals: List[str]) -> str:
    cleaned = [v for v in vals if v]
    if not cleaned: return ""
    normed = [_norm_location_str(v) or v for v in cleaned[:2]]
    return "; ".join(sorted(set(normed)))

def _format_date(vals: List[str]) -> str:
    cleaned = []
    for v in vals[:2]:
        iso = _norm_date_str(v) or v
        cleaned.append(iso)
    return "; ".join(sorted(set(cleaned)))

def _merge_preds(dec: Dict[str, List[str]], rb: Dict[str, List[str]]):
    # always merge then dedup & cap 2
    for lab in ["TITLE","COMPANY","LOCATION","DATE"]:
        merged = []
        if dec.get(lab): merged.extend(dec[lab])
        if rb.get(lab):  merged.extend(rb[lab])
        if merged:
            seen=set(); out=[]
            for x in merged:
                xx = (x or "").strip()
                if not xx: continue
                if xx not in seen:
                    seen.add(xx); out.append(xx)
                if len(out)>=2: break
            dec[lab] = out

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
                if AGGRESSIVE_BACKOFF_MERGE:
                    _merge_preds(dec, rb)
                else:
                    for lab in ["TITLE","COMPANY","LOCATION","DATE"]:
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

    # emphasize DATE/TITLE/COMPANY
    weights = torch.ones(len(LABELS), dtype=torch.float32, device=device)
    weights[LABEL2ID["B-DATE"]] = 1.35
    weights[LABEL2ID["I-DATE"]] = 1.35
    weights[LABEL2ID["B-TITLE"]] = 1.2
    weights[LABEL2ID["I-TITLE"]] = 1.2
    weights[LABEL2ID["B-COMPANY"]] = 1.15
    weights[LABEL2ID["I-COMPANY"]] = 1.15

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
        _, val_summary_gold, n_gold_val = eval_presence_gold(ds_val.items, val_preds, gold_merged)
        if (n_gold_val>0) and (not FORCE_PRED_ONLY_EVAL):
            vt = val_summary_gold.get("title", 0.0)
            vc = val_summary_gold.get("company", 0.0)
            vl = val_summary_gold.get("location", 0.0)
            vd = val_summary_gold.get("date", 0.0)
            val_presence = val_summary_gold.get("all4", 0.0)
            print(f"[VAL] ep{ep} loss={val_loss:.4f} GOLD presence(title/company/location/date/all4)={vt:.2f}/{vc:.2f}/{vl:.2f}/{vd:.2f}/{val_presence:.2f}")
            print("      all4 = % files with TITLE & COMPANY & LOCATION & DATE all present (joint).")
        else:
            _, val_summary_pred = eval_presence_pred_only(ds_val.items, val_preds)
            vt = val_summary_pred.get("title", 0.0)
            vc = val_summary_pred.get("company", 0.0)
            vl = val_summary_pred.get("location", 0.0)
            vd = val_summary_pred.get("date", 0.0)
            val_presence = val_summary_pred.get("all4", 0.0)
            print(f"[VAL] ep{ep} loss={val_loss:.4f} PRED-ONLY presence(title/company/location/date/all4)={vt:.2f}/{vc:.2f}/{vl:.2f}/{vd:.2f}/{val_presence:.2f}")
            print("      all4 = % files with all four predicted (joint).")

        # Early stopping
        if ES_MONITOR == "presence":
            current = val_presence
            better = (best_metric is None) or (current > best_metric + ES_MIN_DELTA*100.0)
        else:
            current = val_loss
            better = (best_metric is None) or (current < best_metric - ES_MIN_DELTA)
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

    infer_and_eval_presence(seed, ds_test, tokenizer, model, test_loader)

def infer_and_eval_presence(seed: int, ds_test: 'DomBertDataset', tokenizer, model, loader):
    ensure_dir(OUT_DIR)
    device = next(model.parameters()).device

    pred_wide_csv = os.path.join(OUT_DIR, f"{DOMAIN.lower()}_seed{seed}_pred_wide.csv")
    met_csv       = os.path.join(OUT_DIR, f"{DOMAIN.lower()}_seed{seed}_metrics_presence.csv")
    gold_merged   = load_merged_gold(MERGED_GOLD)

    with open(pred_wide_csv, "w", newline="", encoding="utf-8") as fw:
        w = csv.writer(fw); w.writerow(["file","title","company","location","date"])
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
                    if AGGRESSIVE_BACKOFF_MERGE:
                        _merge_preds(dec, rb)
                    else:
                        for lab in ["TITLE","COMPANY","LOCATION","DATE"]:
                            if not dec.get(lab) and rb.get(lab):
                                dec[lab] = rb[lab]

                perfile[meta[0]["file"]] = dec

                def _join(lab):
                    vals = dec.get(lab, [])
                    if lab == "TITLE":    return _format_title(vals)
                    if lab == "COMPANY":  return _format_company(vals)
                    if lab == "LOCATION": return _format_location(vals)
                    if lab == "DATE":     return _format_date(vals)
                    return "; ".join(sorted(set(vals[:2])))

                w.writerow([meta[0]["file"], _join("TITLE"), _join("COMPANY"), _join("LOCATION"), _join("DATE")])

    print(f"[{DOMAIN}] Seed {seed} wide predictions → {pred_wide_csv}")

    rows_gold, summary_gold, n_gold = eval_presence_gold(ds_test.items, perfile, gold_merged)
    use_gold = (n_gold > 0) and (not FORCE_PRED_ONLY_EVAL)

    with open(met_csv, "w", newline="", encoding="utf-8") as fw:
        w = csv.writer(fw)
        w.writerow(["seed","file","title_presence","company_presence","location_presence","date_presence","all4_presence","mode_note"])
        if use_gold:
            for (f, tp, cp, lp, dp, a4) in rows_gold:
                w.writerow([seed, f, tp, cp, lp, dp, a4, "GOLD"])
            w.writerow([seed, "__SUMMARY__",
                        f"{summary_gold.get('title',0.0):.2f}",
                        f"{summary_gold.get('company',0.0):.2f}",
                        f"{summary_gold.get('location',0.0):.2f}",
                        f"{summary_gold.get('date',0.0):.2f}",
                        f"{summary_gold.get('all4',0.0):.2f}",
                        "GOLD"])
            print(f"[{DOMAIN}] Seed {seed} presence metrics (GOLD) → {met_csv}")
            print("Note: all4 = joint presence across TITLE, COMPANY, LOCATION, DATE.")
        else:
            rows_pred, summary_pred = eval_presence_pred_only(ds_test.items, perfile)
            for (f, tp, cp, lp, dp, a4) in rows_pred:
                w.writerow([seed, f, tp, cp, lp, dp, a4, "PRED-ONLY"])
            w.writerow([seed, "__SUMMARY__",
                        f"{summary_pred.get('title',0.0):.2f}",
                        f"{summary_pred.get('company',0.0):.2f}",
                        f"{summary_pred.get('location',0.0):.2f}",
                        f"{summary_pred.get('date',0.0):.2f}",
                        f"{summary_pred.get('all4',0.0):.2f}",
                        "PRED-ONLY"])
            print(f"[{DOMAIN}] Seed {seed} presence metrics (PRED-ONLY) → {met_csv}")
            print("Note: all4 = joint presence across all four fields.")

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
                        "title": float(row["title_presence"]),
                        "company": float(row["company_presence"]),
                        "location": float(row["location_presence"]),
                        "date": float(row["date_presence"]),
                        "all4": float(row["all4_presence"]),
                        "mode": row.get("mode_note",""),
                    })
    if not summaries:
        print("No presence summaries to aggregate."); return

    sum_csv = os.path.join(out_dir, f"{DOMAIN.lower()}_presence_summary.csv")
    with open(sum_csv, "w", newline="", encoding="utf-8") as fw:
        w = csv.writer(fw)
        w.writerow(["seed","mode","mean_title_presence","mean_company_presence","mean_location_presence","mean_date_presence","mean_all4_presence"])
        for r in sorted(summaries, key=lambda x: x["seed"]):
            w.writerow([r["seed"], r.get("mode",""),
                        f"{r['title']:.2f}", f"{r['company']:.2f}", f"{r['location']:.2f}", f"{r['date']:.2f}", f"{r['all4']:.2f}"])
    print(f"✓ Wrote presence summary: {sum_csv}")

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
