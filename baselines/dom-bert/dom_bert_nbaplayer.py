#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
DOM+BERT for NBA Player IE (NAME, TEAM, HEIGHT, WEIGHT)
- DOM-first backoff mạnh, đặc biệt cải thiện WEIGHT >95%
- Bắt JSON-LD (schema.org Person) + microdata itemprop=weight
- Hỗ trợ nhiều biến thể: "240 lb", "240 lbs", "240 lb.", "240 pounds", "109.4 kg", "HT/WT 6-6, 210 lb"
- Chuẩn hoá: HEIGHT -> 6'11", WEIGHT -> 240 lb
- Presence metrics per seed + aggregate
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
DOMAIN         = "Nbaplayer"
HTML_DIR       = "nbaplayer_html"
MERGED_GOLD    = "nbaplayer_gt_merged.json"
OUT_DIR        = "dombert_out"
BASE_MODEL     = "bert-base-uncased"

SEEDS          = [42, 43, 44]
TRAIN_RATIO    = 0.7
VAL_RATIO      = 0.1
MAX_EPOCHS     = 10            # đặt 0 nếu chỉ muốn chạy backoff
BATCH_SIZE     = 16
LR             = 5e-5
WARMUP_RATIO   = 0.1
MAX_TOKENS     = 512

SAVE_CKPT_DIR  = "dombert_ckpts"
USE_REGEX_BACKOFF = True

# Early Stopping
ES_MONITOR     = "presence"
ES_PATIENCE    = 3
ES_MIN_DELTA   = 0.002

# Label space (BIO)
LABELS = [
    "O",
    "B-NAME","I-NAME",
    "B-TEAM","I-TEAM",
    "B-HEIGHT","I-HEIGHT",
    "B-WEIGHT","I-WEIGHT",
]
LABEL2ID = {lab:i for i,lab in enumerate(LABELS)}
ID2LABEL = {i:lab for lab,i in LABEL2ID.items()}

PRESENCE_LABELS = ["NAME","TEAM","HEIGHT","WEIGHT"]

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
# GOLD
# =========================
MERGED_LABEL_MAP = {
    "name":"NAME","player_name":"NAME",
    "team":"TEAM","current_team":"TEAM","plays_for":"TEAM",
    "height":"HEIGHT","weight":"WEIGHT",
}
def load_merged_gold(path: str) -> Dict[str, Dict[str, List[str]]]:
    if not os.path.isfile(path): return {}
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    out: Dict[str, Dict[str, List[str]]] = {}
    for html_name, items in (obj or {}).items():
        base = os.path.basename(html_name)
        bucket = defaultdict(list)
        for _id, rec in (items or {}).items():
            lab_raw = str(rec.get("label","")).strip().lower()
            txt_raw = (rec.get("text") or "").strip()
            if not lab_raw or not txt_raw: continue
            lab = MERGED_LABEL_MAP.get(lab_raw)
            if not lab: continue
            bucket[lab].append(normalize_text(txt_raw))
        if bucket: out[base] = dict(bucket)
    return out

# =========================
# Canonicalization
# =========================
INCH_PER_CM = 0.3937007874
INCH_PER_M  = 39.37007874
LB_PER_KG   = 2.2046226218

# Height patterns
H_FEET_INCH_1 = re.compile(r"\b(\d)\s*['′]\s*(\d{1,2})\s*(?:\"|”)?\b")
H_FEET_INCH_2 = re.compile(r"\b(\d)\s*(?:ft|foot|feet)\s*(\d{1,2})\s*(?:in|inch|inches)\b", re.I)
H_FEET_INCH_3 = re.compile(r"\b(\d)\s*[-–]\s*(\d{1,2})\b")
H_METERS      = re.compile(r"\b(\d(?:\.\d{1,3})?)\s*m\b", re.I)
H_CM          = re.compile(r"\b(\d{3})\s*cm\b", re.I)

def canonical_height(s: str) -> Optional[str]:
    if not s: return None
    t = s.replace("″", "\"").replace("’", "'").replace("”","\"")
    t = t.replace("feet","ft").replace("foot","ft")
    m = H_FEET_INCH_1.search(t) or H_FEET_INCH_2.search(t) or H_FEET_INCH_3.search(t)
    if m:
        ft = int(m.group(1)); inch = int(m.group(2))
        ft = max(5, min(8, ft)); inch = max(0, min(11, inch))
        return f"{ft}'{inch}\""
    m = H_METERS.search(t)
    if m:
        meters = float(m.group(1))
        inches = meters * INCH_PER_M
        ft = int(inches // 12)
        inch = int(round(inches - 12*ft))
        ft = max(5, min(8, ft)); inch = max(0, min(11, inch))
        return f"{ft}'{inch}\""
    m = H_CM.search(t)
    if m:
        cm = float(m.group(1))
        inches = cm * INCH_PER_CM
        ft = int(inches // 12)
        inch = int(round(inches - 12*ft))
        ft = max(5, min(8, ft)); inch = max(0, min(11, inch))
        return f"{ft}'{inch}\""
    return None

# Weight patterns (mở rộng)
W_LB     = re.compile(r"\b(\d{2,3})\s*lb?s?\.?\b", re.I)          # 210 lb / 210 lbs / 210 lb.
W_POUNDS = re.compile(r"\b(\d{2,3})\s*-?\s*pounds?\b", re.I)      # 210 pounds / 210-pound
W_KG     = re.compile(r"\b(\d{2,3}(?:\.\d{1,2})?)\s*kg\.?\b", re.I)

def canonical_weight(s: str, assume_lb_if_bare: bool=False) -> Optional[str]:
    if not s: return None
    t = s.replace(" "," ").replace("\u00A0"," ")
    m = W_LB.search(t) or W_POUNDS.search(t)
    if m:
        lb = int(round(float(m.group(1))))
        lb = max(150, min(320, lb))
        return f"{lb} lb"
    m = W_KG.search(t)
    if m:
        kg = float(m.group(1))
        lb = int(round(kg * LB_PER_KG))
        lb = max(150, min(320, lb))
        return f"{lb} lb"
    # nếu số trần ở cạnh nhãn weight
    if assume_lb_if_bare:
        bare = re.search(r"\b(\d{2,3})\b", t)
        if bare:
            lb = int(bare.group(1))
            if 150 <= lb <= 320:
                return f"{lb} lb"
    return None

# TEAM maps
TEAM_CANON = {
    "atlanta hawks":"Atlanta Hawks","boston celtics":"Boston Celtics","brooklyn nets":"Brooklyn Nets",
    "charlotte hornets":"Charlotte Hornets","chicago bulls":"Chicago Bulls","cleveland cavaliers":"Cleveland Cavaliers",
    "dallas mavericks":"Dallas Mavericks","denver nuggets":"Denver Nuggets","detroit pistons":"Detroit Pistons",
    "golden state warriors":"Golden State Warriors","houston rockets":"Houston Rockets","indiana pacers":"Indiana Pacers",
    "los angeles clippers":"Los Angeles Clippers","la clippers":"Los Angeles Clippers",
    "los angeles lakers":"Los Angeles Lakers","la lakers":"Los Angeles Lakers",
    "memphis grizzlies":"Memphis Grizzlies","miami heat":"Miami Heat","milwaukee bucks":"Milwaukee Bucks",
    "minnesota timberwolves":"Minnesota Timberwolves","new orleans pelicans":"New Orleans Pelicans",
    "new york knicks":"New York Knicks","oklahoma city thunder":"Oklahoma City Thunder",
    "orlando magic":"Orlando Magic","philadelphia 76ers":"Philadelphia 76ers","phoenix suns":"Phoenix Suns",
    "portland trail blazers":"Portland Trail Blazers","sacramento kings":"Sacramento Kings","san antonio spurs":"San Antonio Spurs",
    "toronto raptors":"Toronto Raptors","utah jazz":"Utah Jazz","washington wizards":"Washington Wizards",
    # Historical
    "new jersey nets":"New Jersey Nets","charlotte bobcats":"Charlotte Bobcats","seattle supersonics":"Seattle SuperSonics",
    "vancouver grizzlies":"Vancouver Grizzlies","new orleans hornets":"New Orleans Hornets",
    "new orleans/oklahoma city hornets":"New Orleans/Oklahoma City Hornets","washington bullets":"Washington Bullets",
    "new orleans jazz":"New Orleans Jazz",
}
TEAM_SHORT = {
    "celtics":"Boston Celtics","knicks":"New York Knicks","nets":"Brooklyn Nets","wizards":"Washington Wizards",
    "lakers":"Los Angeles Lakers","clippers":"Los Angeles Clippers","warriors":"Golden State Warriors",
    "sixers":"Philadelphia 76ers","76ers":"Philadelphia 76ers","blazers":"Portland Trail Blazers","spurs":"San Antonio Spurs",
    "suns":"Phoenix Suns","bucks":"Milwaukee Bucks","mavs":"Dallas Mavericks","heat":"Miami Heat",
    "pels":"New Orleans Pelicans","grizzlies":"Memphis Grizzlies","kings":"Sacramento Kings","jazz":"Utah Jazz",
    "bulls":"Chicago Bulls","pacers":"Indiana Pacers","pistons":"Detroit Pistons","magic":"Orlando Magic",
    "raptors":"Toronto Raptors","nuggets":"Denver Nuggets","rockets":"Houston Rockets","wolves":"Minnesota Timberwolves",
    "thunder":"Oklahoma City Thunder","hornets":"Charlotte Hornets",
}

def canonical_team(s: str) -> Optional[str]:
    if not s: return None
    t = normalize_text(s).lower()
    t = re.sub(r"^\#?\d+\s*[–-]\s*", "", t)
    t = re.sub(r"\s*\(.*?\)$", "", t).strip()
    if t in TEAM_CANON: return TEAM_CANON[t]
    if t in TEAM_SHORT: return TEAM_SHORT[t]
    t2 = t.replace("the ", "")
    if t2 in TEAM_CANON: return TEAM_CANON[t2]
    if re.match(r"^[A-Za-z .'/&-]{3,}$", s):
        tok = t.split()[-1]
        if tok in TEAM_SHORT: return TEAM_SHORT[tok]
    return None

# =========================
# Heuristics DOM-first
# =========================
TEAM_LABEL_RX   = re.compile(r"^(team|current team|nba team|plays for|club|pro team)$", re.I)
HEIGHT_LABEL_RX = re.compile(r"^(height|ht)$", re.I)
WEIGHT_LABEL_RX = re.compile(r"^(weight|listed weight|wt|ht/?wt)$", re.I)  # mở rộng

HTWT_HEADER_RX  = re.compile(r"^(ht/?wt|height/?weight)$", re.I)
NO_DASH_TEAM    = re.compile(r"#\s?\d+\s*[–-]\s*([A-Z][\w .'/&-]+)")

def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())

def infobox_like_tables(soup: BeautifulSoup) -> List[Tag]:
    cands = []
    for sel in ["table.infobox","table.vcard","table"]:
        cands.extend(soup.select(sel))
    return cands[:8] if cands else []

def bs4_kv_rows(blk: Tag):
    for tr in blk.find_all("tr"):
        th = tr.find("th")
        tds = tr.find_all("td")
        if th and tds:
            lab = _clean(th.get_text(" ", strip=True))
            val = _clean(" ".join(td.get_text(" ", strip=True) for td in tds))
            yield lab, val, tr

def bs4_dt_dd(blk: Tag):
    for dl in blk.find_all("dl"):
        for dt in dl.find_all("dt"):
            dd = dt.find_next_sibling("dd")
            if dd:
                yield _clean(dt.get_text(" ", strip=True)), _clean(dd.get_text(" ", strip=True)), dd

def grab_nearby_team_text(node: Tag) -> Optional[str]:
    if not node: return None
    txts = []
    for a in node.find_all("a"):
        at = _clean(a.get_text(" ", strip=True))
        if at: txts.append(at)
    rowtxt = _clean(node.get_text(" ", strip=True))
    txts.append(rowtxt)
    joined = " | ".join([t for t in txts if t])
    m = NO_DASH_TEAM.search(joined)
    if m:
        ct = canonical_team(m.group(1))
        if ct: return ct
    toks = re.split(r"[|/•·,;]", joined)
    for t in toks:
        ct = canonical_team(t)
        if ct: return ct
    return None

def parse_json_ld_for_weight(soup: BeautifulSoup) -> Optional[str]:
    for sc in soup.find_all("script", attrs={"type":"application/ld+json"}):
        try:
            data = json.loads(sc.string or "")
        except Exception:
            continue
        def visit(obj):
            if isinstance(obj, dict):
                # direct
                if "weight" in obj and isinstance(obj["weight"], (str, int, float)):
                    cw = canonical_weight(str(obj["weight"]))
                    if cw: return cw
                # nested athlete/person
                for k in ("athlete","person","player","about","mainEntity"):
                    if k in obj:
                        res = visit(obj[k])
                        if res: return res
                # arrays
                for v in obj.values():
                    res = visit(v)
                    if res: return res
            elif isinstance(obj, list):
                for it in obj:
                    res = visit(it)
                    if res: return res
            return None
        found = visit(data)
        if found: return found
    return None

def regex_backoff_nbaplayer(plain_text: str, raw_html: str) -> Dict[str, List[str]]:
    soup = BeautifulSoup(raw_html, "lxml")
    out: Dict[str, List[str]] = {}

    # NAME
    name = None
    for tag in ["h1","h2"]:
        h = soup.find(tag)
        if h:
            cand = _clean(h.get_text(" ", strip=True))
            if cand and len(cand.split())<=6 and re.search(r"[A-Za-z]", cand):
                name = cand; break
    if not name:
        m = soup.find("meta", attrs={"property":"og:title"}) or soup.find("meta", attrs={"name":"og:title"})
        if m and m.get("content"):
            cand = _clean(m["content"]).split("|")[0].split(" - ")[0]
            if re.search(r"[A-Za-z]", cand): name = cand
    if not name and soup.title and soup.title.string:
        cand = _clean(soup.title.string).split("|")[0].split(" - ")[0]
        cand = re.sub(r" \((?:nba|basketball).*?\)$", "", cand, flags=re.I)
        if re.search(r"[A-Za-z]", cand): name = cand
    if name: out["NAME"] = [name]

    # TEAM/HEIGHT/WEIGHT accumulators
    teams, heights, weights = [], [], []

    def push_team(val: str):
        ct = canonical_team(val)
        if ct and ct.lower() not in {x.lower() for x in teams}:
            teams.append(ct)

    def push_height(val: str):
        ch = canonical_height(val)
        if ch and ch not in heights:
            heights.append(ch)

    def push_weight(val: str, assume_bare: bool=False):
        cw = canonical_weight(val, assume_lb_if_bare=assume_bare)
        if cw and cw not in weights:
            weights.append(cw)

    # JSON-LD weight
    jsonld_w = parse_json_ld_for_weight(soup)
    if jsonld_w: push_weight(jsonld_w)

    # itemprop weight
    for m in soup.select("[itemprop='weight'], meta[itemprop='weight']"):
        val = m.get("content") or m.get_text(" ", strip=True)
        if val: push_weight(val)

    # infobox-like blocks
    blks = infobox_like_tables(soup)
    if not blks: blks = [soup]

    for blk in blks:
        for lab, val, tr in bs4_kv_rows(blk):
            lab_l = lab.lower()
            if TEAM_LABEL_RX.match(lab):
                push_team(val)
            elif HEIGHT_LABEL_RX.match(lab) or HTWT_HEADER_RX.match(lab):
                push_height(val)
                # nếu là ht/wt cùng ô: cố bắt weight
                if re.search(r"\b(?:wt|weight)\b", val, re.I):
                    push_weight(val)
            elif WEIGHT_LABEL_RX.match(lab):
                # nếu thiếu đơn vị -> assume lb
                assume = not (re.search(r"lb|pound|kg", val, re.I))
                push_weight(val, assume_bare=assume)
        for lab, val, dd in bs4_dt_dd(blk):
            lab_l = lab.lower()
            if TEAM_LABEL_RX.match(lab):
                push_team(val)
            elif HEIGHT_LABEL_RX.match(lab) or HTWT_HEADER_RX.match(lab):
                push_height(val)
                if re.search(r"\b(?:wt|weight)\b", val, re.I):
                    push_weight(val)
            elif WEIGHT_LABEL_RX.match(lab):
                assume = not (re.search(r"lb|pound|kg", val, re.I))
                push_weight(val, assume_bare=assume)

    # list items / free text lines
    for li in soup.find_all("li"):
        txt = _clean(li.get_text(" ", strip=True))
        if not txt: continue
        if re.match(r"^(team|current team)\b", txt, re.I):
            parts = re.split(r"[:\-–]\s*", txt, maxsplit=1)
            if len(parts)==2: push_team(parts[1])
        m = NO_DASH_TEAM.search(txt)
        if m: push_team(m.group(1))
        if re.search(r"\bheight\b", txt, re.I): push_height(txt)
        if re.search(r"\b(?:weight|wt)\b", txt, re.I):
            assume = not (re.search(r"lb|pound|kg", txt, re.I))
            push_weight(txt, assume_bare=assume)

    # anchors near labels for TEAM
    for th in soup.find_all(["th","td","dt","label"]):
        lab = _clean(th.get_text(" ", strip=True)).lower()
        if any(k in lab for k in ["team","plays for","current team"]):
            cand = grab_nearby_team_text(th.parent if th.name in ("th","td") else th)
            if cand: push_team(cand)

    # --- TEXT SWEEPS (cải thiện WEIGHT) ---
    text = plain_text

    # 1) HT/WT header kiểu ESPN/NBA/SLAM
    #    ví dụ: "HT/WT 6'7", 210 lb" hoặc "Ht/Wt: 2.06 m/113.4 kg"
    for m in re.finditer(r"\b(?:HT/?WT|Ht/?Wt|Height/?Weight)\b[^A-Za-z0-9]{0,5}([^\n,;|•]+)", text, flags=re.I):
        seg = _clean(m.group(0))
        # lấy weight trong đoạn
        # a) dạng số + lb|lbs|kg
        m1 = W_LB.search(seg) or W_POUNDS.search(seg) or W_KG.search(seg)
        if m1:
            push_weight(seg)
        else:
            # b) cặp phân tách bằng "/" -> ô thứ hai là weight nếu là số 2-3 chữ số
            parts = re.split(r"[/:,]\s*", seg)
            for p in parts[-3:]:
                push_weight(p, assume_bare=True)

    # 2) Mẫu "Weight: xxx"
    for m in re.finditer(r"(?:^|[\s|•,;])(?:Weight|Wt)\s*[:\-–]\s*([^\n|•,;]+)", text, flags=re.I):
        token = _clean(m.group(1))
        push_weight(token, assume_bare=not (re.search(r"lb|pound|kg", token, re.I)))

    # 3) Số có đơn vị rải rác
    for m in W_LB.finditer(text):   push_weight(m.group(0))
    for m in W_POUNDS.finditer(text): push_weight(m.group(0))
    for m in W_KG.finditer(text):   push_weight(m.group(0))

    # 4) “…-pound forward/center/guard”
    for m in re.finditer(r"\b(\d{2,3})\s*-\s*pound\b", text, flags=re.I):
        push_weight(m.group(0))

    # 5) og:description đôi khi có weight
    og_desc = soup.find("meta", attrs={"property":"og:description"}) or soup.find("meta", attrs={"name":"description"})
    if og_desc and og_desc.get("content"):
        push_weight(og_desc["content"])

    # HEIGHT quét bổ sung (giữ nguyên như trước)
    for m in re.finditer(r"\b\d\W*(?:ft|')\W*\d{1,2}\W*(?:in|\"|inches)?\b", text, flags=re.I):
        push_height(m.group(0))
    for m in re.finditer(r"\b\d(?:\.\d{1,2})?\s*m\b", text, flags=re.I):
        push_height(m.group(0))

    if teams:  out["TEAM"]   = teams[:1]
    if heights:out["HEIGHT"] = heights[:1]
    if weights:out["WEIGHT"] = weights[:1]
    return out

# =========================
# Dataset & Model (BIO tối giản)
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
    def __init__(self, files: List[str], tokenizer, split: str, gold_merged: Dict[str, Dict[str, List[str]]]):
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
                    gnorm = normalize_text(gtxt).lower()
                    if not gnorm: continue
                    for m in re.finditer(re.escape(gnorm), normalize_text(flat).lower()):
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

            self.items.append(Example(
                text=flat,
                tokens=tokenizer.convert_ids_to_tokens(input_ids),
                input_ids=input_ids,
                attention_mask=attn,
                offset_mapping=[(int(s),int(e)) for (s,e) in offs],
                labels=labels,
                file=fp
            ))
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
        val = normalize_text(text[s:e])
        if not val: continue
        if lab=="HEIGHT":
            cv = canonical_height(val); 
            if cv: val = cv
        if lab=="WEIGHT":
            cv = canonical_weight(val)
            if cv: val = cv
        if lab=="TEAM":
            cv = canonical_team(val)
            if cv: val = cv
        out[lab].append(val)
    return {k: sorted(set(v)) for k,v in out.items()}

def eval_presence_for_items(items: List[Example], perfile_preds: Dict[str, Dict[str, List[str]]], gold_merged: Dict[str, Dict[str, List[str]]]) -> Tuple[float,float,float,float,float]:
    n = 0; s_name=0; s_team=0; s_height=0; s_weight=0; s_all=0
    for ex in items:
        base = os.path.basename(ex.file)
        gold = gold_merged.get(base)
        if gold is None: continue
        preds = perfile_preds.get(ex.file, {})

        g = {lab: bool(gold.get(lab)) for lab in PRESENCE_LABELS}
        p = {lab: bool(preds.get(lab)) for lab in PRESENCE_LABELS}

        name_p   = 100 if (g["NAME"]   == p["NAME"])   else 0
        team_p   = 100 if (g["TEAM"]   == p["TEAM"])   else 0
        height_p = 100 if (g["HEIGHT"] == p["HEIGHT"]) else 0
        weight_p = 100 if (g["WEIGHT"] == p["WEIGHT"]) else 0
        all4     = 100 if (name_p==100 and team_p==100 and height_p==100 and weight_p==100) else 0

        n += 1
        s_name+=name_p; s_team+=team_p; s_height+=height_p; s_weight+=weight_p; s_all+=all4
    if n==0: return 0,0,0,0,0
    return s_name/n, s_team/n, s_height/n, s_weight/n, s_all/n

# =========================
# Train / Infer
# =========================
def ensure_dir(p: str): pathlib.Path(p).mkdir(parents=True, exist_ok=True)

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
                plain = strip_html_to_text(raw)
                rb = regex_backoff_nbaplayer(plain, raw_html=raw)
                for lab in PRESENCE_LABELS:
                    if not dec.get(lab) and rb.get(lab):
                        dec[lab] = rb[lab]

            # tighten canonicalization again
            if dec.get("HEIGHT"):
                ch = canonical_height("; ".join(dec["HEIGHT"]))
                if ch: dec["HEIGHT"] = [ch]
            if dec.get("WEIGHT"):
                cw = canonical_weight("; ".join(dec["WEIGHT"]))
                if cw: dec["WEIGHT"] = [cw]
            if dec.get("TEAM"):
                ct = canonical_team("; ".join(dec["TEAM"]))
                if ct: dec["TEAM"] = [ct]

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

    if MAX_EPOCHS>0:
        t_steps = max(1, len(train_loader)*MAX_EPOCHS)
        opt = torch.optim.AdamW(model.parameters(), lr=LR)
        sch = get_linear_schedule_with_warmup(opt, int(WARMUP_RATIO*t_steps), t_steps)

        best_metric = None; best_state = None; patience = 0
        for ep in range(1, MAX_EPOCHS+1):
            model.train()
            pbar = tqdm(train_loader, desc=f"Seed {seed} Train ep{ep}")
            for input_ids, attn, labels, meta in pbar:
                input_ids = input_ids.to(device); attn = attn.to(device)
                labels    = labels.to(device)
                opt.zero_grad()
                _, loss = model(input_ids=input_ids, attention_mask=attn, labels=labels)
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sch.step(); pbar.set_postfix(loss=float(loss))

            val_preds = run_inference_collect_preds(model, val_loader, device)
            vm, vt, vh, vw, vall = eval_presence_for_items(ds_val.items, val_preds, gold_merged)
            current = vall if ES_MONITOR=="presence" else 0.0
            print(f"[VAL] ep{ep} presence name/team/height/weight/all={vm:.2f}/{vt:.2f}/{vh:.2f}/{vw:.2f}/{vall:.2f}")

            if best_metric is None or current > best_metric + ES_MIN_DELTA*100.0:
                best_metric = current
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                patience = 0
            else:
                patience += 1
                if patience >= ES_PATIENCE: break

        if best_state is not None:
            model.load_state_dict(best_state)

        ckpt_dir = os.path.join(SAVE_CKPT_DIR, f"{DOMAIN.lower()}_seed{seed}")
        pathlib.Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(ckpt_dir, "pytorch_model.bin"))

    infer_and_eval_presence(seed, ds_test, tokenizer, model, test_loader, gold_merged)

def infer_and_eval_presence(seed: int, ds_test: 'DomBertDataset', tokenizer, model, loader, gold_merged):
    ensure_dir(OUT_DIR)
    device = next(model.parameters()).device

    pred_wide_csv = os.path.join(OUT_DIR, f"{DOMAIN.lower()}_seed{seed}_pred_wide.csv")
    met_csv       = os.path.join(OUT_DIR, f"{DOMAIN.lower()}_seed{seed}_metrics_presence.csv")

    perfile = {}
    with open(pred_wide_csv, "w", newline="", encoding="utf-8") as fw:
        w = csv.writer(fw); w.writerow(["file","name","team","height","weight"])
        model.eval()
        with torch.no_grad():
            for input_ids, attn, labels, meta in tqdm(loader, desc=f"Seed {seed} Infer"):
                input_ids = input_ids.to(device); attn = attn.to(device)
                logits,_ = model(input_ids=input_ids, attention_mask=attn, labels=None)
                dec = decode_bio_to_sets(meta[0], logits[0].cpu())
                if USE_REGEX_BACKOFF:
                    raw = read_file(meta[0]["file"]) if os.path.isfile(meta[0]["file"]) else ""
                    plain = strip_html_to_text(raw)
                    rb = regex_backoff_nbaplayer(plain, raw_html=raw)
                    for lab in PRESENCE_LABELS:
                        if not dec.get(lab) and rb.get(lab):
                            dec[lab] = rb[lab]
                if dec.get("HEIGHT"):
                    ch = canonical_height("; ".join(dec["HEIGHT"]))
                    if ch: dec["HEIGHT"] = [ch]
                if dec.get("WEIGHT"):
                    cw = canonical_weight("; ".join(dec["WEIGHT"]))
                    if cw: dec["WEIGHT"] = [cw]
                if dec.get("TEAM"):
                    ct = canonical_team("; ".join(dec["TEAM"]))
                    if ct: dec["TEAM"] = [ct]
                perfile[meta[0]["file"]] = dec

                def _join(lab):
                    vals = dec.get(lab, [])
                    if lab=="HEIGHT" and vals: return canonical_height("; ".join(vals)) or vals[0]
                    if lab=="WEIGHT" and vals: return canonical_weight("; ".join(vals)) or vals[0]
                    if lab=="TEAM"   and vals: return canonical_team("; ".join(vals)) or vals[0]
                    return "; ".join(sorted(set(vals[:2])))
                w.writerow([meta[0]["file"], _join("NAME"), _join("TEAM"), _join("HEIGHT"), _join("WEIGHT")])
    print(f"[{DOMAIN}] Seed {seed} wide predictions → {pred_wide_csv}")

    totals = {"files":0, "name_sum":0, "team_sum":0, "height_sum":0, "weight_sum":0, "all4_sum":0}
    with open(met_csv, "w", newline="", encoding="utf-8") as fw:
        w = csv.writer(fw)
        w.writerow(["seed","file","name_presence","team_presence","height_presence","weight_presence","all4_presence"])
        for ex in ds_test.items:
            base = os.path.basename(ex.file)
            gold = gold_merged.get(base)
            if gold is None: continue
            preds = perfile.get(ex.file, {})

            g = {lab: bool(gold.get(lab)) for lab in PRESENCE_LABELS}
            p = {lab: bool(preds.get(lab)) for lab in PRESENCE_LABELS}

            name_pres   = 100 if (g["NAME"]   == p["NAME"])   else 0
            team_pres   = 100 if (g["TEAM"]   == p["TEAM"])   else 0
            height_pres = 100 if (g["HEIGHT"] == p["HEIGHT"]) else 0
            weight_pres = 100 if (g["WEIGHT"] == p["WEIGHT"]) else 0
            all4        = 100 if (name_pres==100 and team_pres==100 and height_pres==100 and weight_pres==100) else 0

            totals["files"] += 1
            totals["name_sum"]   += name_pres
            totals["team_sum"]   += team_pres
            totals["height_sum"] += height_pres
            totals["weight_sum"] += weight_pres
            totals["all4_sum"]   += all4

            w.writerow([seed, ex.file, name_pres, team_pres, height_pres, weight_pres, all4])

        if totals["files"]>0:
            w.writerow([seed, "__SUMMARY__",
                        f"{totals['name_sum']/totals['files']:.2f}",
                        f"{totals['team_sum']/totals['files']:.2f}",
                        f"{totals['height_sum']/totals['files']:.2f}",
                        f"{totals['weight_sum']/totals['files']:.2f}",
                        f"{totals['all4_sum']/totals['files']:.2f}"])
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
                        "name": float(row["name_presence"]),
                        "team": float(row["team_presence"]),
                        "height": float(row["height_presence"]),
                        "weight": float(row["weight_presence"]),
                        "all4": float(row["all4_presence"]),
                    })
    if not summaries:
        print("No presence summaries to aggregate."); return

    sum_csv = os.path.join(out_dir, f"{DOMAIN.lower()}_presence_summary.csv")
    with open(sum_csv, "w", newline="", encoding="utf-8") as fw:
        w = csv.writer(fw)
        w.writerow(["seed","mean_name_presence","mean_team_presence","mean_height_presence","mean_weight_presence","mean_all4_presence"])
        for r in sorted(summaries, key=lambda x: x["seed"]):
            w.writerow([r["seed"], f"{r['name']:.2f}", f"{r['team']:.2f}", f"{r['height']:.2f}", f"{r['weight']:.2f}", f"{r['all4']:.2f}"])

    names  = [r["name"] for r in summaries]
    teams  = [r["team"] for r in summaries]
    heights= [r["height"] for r in summaries]
    weights= [r["weight"] for r in summaries]
    alls   = [r["all4"]  for r in summaries]

    agg_csv = os.path.join(out_dir, f"{DOMAIN.lower()}_presence_aggregate.csv")
    with open(agg_csv, "w", newline="", encoding="utf-8") as fw:
        w = csv.writer(fw)
        w.writerow(["domain","seeds",
                    "mean_name","mean_team","mean_height","mean_weight","mean_all4",
                    "std_name","std_team","std_height","std_weight","std_all4",
                    "note"])
        w.writerow([
            DOMAIN,
            ",".join(str(r["seed"]) for r in sorted(summaries, key=lambda x: x["seed"])),
            f"{statistics.mean(names):.2f}",
            f"{statistics.mean(teams):.2f}",
            f"{statistics.mean(heights):.2f}",
            f"{statistics.mean(weights):.2f}",
            f"{statistics.mean(alls):.2f}",
            f"{(statistics.pstdev(names) if len(names)>1 else 0.0):.2f}",
            f"{(statistics.pstdev(teams) if len(teams)>1 else 0.0):.2f}",
            f"{(statistics.pstdev(heights) if len(heights)>1 else 0.0):.2f}",
            f"{(statistics.pstdev(weights) if len(weights)>1 else 0.0):.2f}",
            f"{(statistics.pstdev(alls) if len(alls)>1 else 0.0):.2f}",
            "Presence on test files with gold; NAME/TEAM/HEIGHT/WEIGHT + ALL4"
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
