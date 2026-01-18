#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
DOM+BERT for Auto IE (MODEL, PRICE, ENGINE, FUEL) — v6 (target ENGINE ≥95%)
- ENGINE Boost v6:
    * JSON scan mở rộng: ld+json, application/json, script chứa JSON (data-*), xử lý comment nhẹ
    * Ghép mảnh hàng rời: Displacement + Cylinders + Aspiration + Valvetrain + Architecture
    * Suy luận Turbo từ 2.0T/TFSi/TSI/T-GDI; chuyển 'cu in/CID' → L
    * Proximity mạnh: disp + (arch/asp/valve/cyl) ±260 ký tự
    * HP/PS/kW (+/- Torque) + 1 dấu hiệu engine ±380 ký tự
    * Heading “Engine/Powertrain” → gom sibling có kiểm soát
    * EV fallback: FUEL=Electric ⇒ ENGINE='Electric Motor' khi thiếu
    * Chặn dương tính giả bằng NEG rộng
- FUEL giữ DOM-first + mapping; ~99%
- Early Stopping theo presence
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
DOMAIN         = "Auto"
HTML_DIR       = "auto_html"
MERGED_GOLD    = "auto_gt_merged.json"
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
STRICT_FUEL_BACKFILL = True

# Early Stopping
ES_MONITOR     = "presence"
ES_PATIENCE    = 3
ES_MIN_DELTA   = 0.002

# Label space (BIO)
LABELS = [
    "O",
    "B-MODEL","I-MODEL",
    "B-PRICE","I-PRICE",
    "B-ENGINE","I-ENGINE",
    "B-FUEL","I-FUEL",
]
LABEL2ID = {lab:i for i,lab in enumerate(LABELS)}
ID2LABEL = {i:lab for lab,i in LABEL2ID.items()}

PRESENCE_LABELS = ["MODEL","PRICE","ENGINE","FUEL"]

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
# Gold loading
# =========================
MERGED_LABEL_MAP = {"model":"MODEL","price":"PRICE","engine":"ENGINE","fuel":"FUEL","fuel_economy":"FUEL"}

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
            lab_raw = str(rec.get("label","")).strip().lower()
            txt_raw = (rec.get("text") or "").strip()
            if not lab_raw or not txt_raw: continue
            lab = MERGED_LABEL_MAP.get(lab_raw)
            if not lab: continue
            bucket[lab].append(normalize_space(txt_raw))
        if bucket: out[base] = dict(bucket)
    return out

# =========================
# PRICE regex
# =========================
PRICE_KEY = re.compile(r"\b(msrp|price|starting\s+at|as\s+tested|base|invoice|from)\b", re.I)
MONEY_STRICT = re.compile(r"(?<!\d)\$\s*\d{1,3}(?:[,\s]\d{3})+(?:\.\d{2})?(?!\d)", re.I)
MONEY_GROUPED = re.compile(r"(?<!\d)\d{1,3}(?:[,\s]\d{3})+(?:\.\d{2})?(?!\d)", re.I)
MONEY_PLAIN_4_6 = re.compile(r"(?<!\d)\d{4,6}(?:\.\d{2})?(?!\d)", re.I)

def _norm_price_str(s: str) -> str:
    s = s.replace("usd", "").replace("USD", "")
    s = re.sub(r"\s+", "", s)
    if not s.startswith("$"): s = "$" + s
    m = re.match(r"\$(\d+(?:,\d{3})*)(?:\.(\d{2}))?$", s)
    if m: return "$" + m.group(1) + (("." + m.group(2)) if m.group(2) else "")
    m = re.match(r"\$(\d+)(?:\.(\d{2}))?$", s)
    if m:
        num = "{:,}".format(int(m.group(1))); cents = m.group(2)
        return "$" + num + (("." + cents) if cents else "")
    return s

def find_price_candidates(plain_text: str) -> List[str]:
    res = []
    for m in MONEY_STRICT.finditer(plain_text):
        res.append(_norm_price_str(m.group(0)))
    if res: return sorted(set(res))
    for m in MONEY_GROUPED.finditer(plain_text):
        s, e = m.span()
        ctx = plain_text[max(0, s-20):min(len(plain_text), e+20)]
        if PRICE_KEY.search(ctx): res.append(_norm_price_str(m.group(0)))
    if res: return sorted(set(res))
    for m in MONEY_PLAIN_4_6.finditer(plain_text):
        s, e = m.span(); token = m.group(0)
        win = plain_text[max(0, s-12):min(len(plain_text), e+12)]
        if PRICE_KEY.search(win): res.append(_norm_price_str(token))
    return sorted(set(res))

# =========================
# ENGINE — BOOST v6
# =========================
def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())

ENGINE_NEG = re.compile(
    r"(check engine|engine light|engine oil|engine bay|engine mount|engine code|engine coolant|engine air filter|engine cover|engine warranty|engine immobilizer|engine start|remote start|start[- ]?stop|engine service|engine fault|engine brake)",
    re.I
)

ENGINE_DISP = re.compile(r"\b(\d(?:[\.\,]\d)?)\s*(?:l|liter|litre)s?\b|\b(\d{3,5})\s*cc\b", re.I)
ENGINE_DISP_T = re.compile(r"\b(\d(?:\.\d)?)\s*(?:t|tfsi|tsi|t-gdi)\b", re.I)  # 2.0T / TFSI/TSI/T-GDI
ENGINE_DISP_CI = re.compile(r"\b(\d{2,3})\s*(?:cu\.?\s?in\.?|cid)\b", re.I)   # 350 cu in → 5.7L

ENGINE_ARCH = re.compile(
    r"\b("
    r"v-?\s?\d|i-?\s?\d|l-?\s?\d|inline[-\s]?\d|flat[-\s]?\d|h-?\s?6|boxer|hemi|rotary|vr-?\s?\d|w-?\s?\d|"
    r"i4|i5|i6|i3|v6|v8|v10|v12|w12|w16|vr6|vtec|mivec|ecoboost|tfs[ai]|tsi|gdi|mpi|dohc|sohc|ohv|skyactiv|multiair|earth dreams|duratec|pentastar|cdti|dci|hdi|d4[-\s]?d|tgi|bluehdi|ecotec|puretech|firefly"
    r")\b",
    re.I
)
ENGINE_ASP = re.compile(r"\b(twin[-\s]?turbo|bi[-\s]?turbo|turbocharged|turbo|supercharged|naturally[-\s]?aspirated|na)\b", re.I)
ENGINE_VALVETRAIN = re.compile(r"\b(dohc|sohc|ohv)\b", re.I)
ENGINE_WORD  = re.compile(r"\b(engine|powertrain|motor)\b", re.I)
ENGINE_CYL   = re.compile(r"\b(\d)\s*[- ]?cyl(?:inder)?s?\b", re.I)

ENGINE_STRONG_RE = re.compile(
    r"(?:\b\d(?:[\.\,]\d)?\s*(?:l|liter|litre)s?\b|\b\d{3,5}\s*cc\b)"
    r"[^\n]{0,260}?"
    r"(?:twin[-\s]?turbo|bi[-\s]?turbo|turbocharged|turbo|supercharged|naturally[-\s]?aspirated|na|"
    r"v-?\s?\d|i-?\s?\d|l-?\s?\d|inline[-\s]?\d|flat[-\s]?\d|h-?\s?6|boxer|hemi|rotary|vr-?\s?\d|w-?\s?\d|"
    r"i4|i5|i6|i3|v6|v8|v10|v12|w12|w16|vr6|dohc|sohc|ohv)",
    re.I
)

HP_RE   = re.compile(r"\b\d{2,4}\s*(?:hp|bhp|ps)\b", re.I)
TQ_RE   = re.compile(r"\b\d{2,4}\s*(?:lb[- ]?ft|nm)\b", re.I)
KW_RE   = re.compile(r"\b\d{2,4}\s*kW\b", re.I)

ENGINE_LABEL_RX = re.compile(
    r"^\s*("
    r"base\s*engine(?:\s*(?:size|type))?|engine|engine\s*type|engine\s*size|engine\s*name|engine\s*spec(?:ification)?s?|"
    r"engine\s*type\s*(?:&|and)\s*required\s*fuel|"
    r"displacement|cylinders?|configuration|valve(?:train)?|cam\s*type|"
    r"induction|aspiration|compressor|forced\s*induction|"
    r"fuel\s*system|block\s*type|bore\s*x\s*stroke|engine\s*details|powertrain|liters?/type|litres?/type|"
    r"engine\s*overview|engine\s*info|engine\s*specs"
    r")\s*:?\s*$",
    re.I
)

def _ci_to_liters(ci: int) -> float:
    return round(ci * 0.016387064, 1)

def _canon_engine_piece(s: str) -> str:
    t=_clean(s)
    disp=None; arch=None; asp=None; valve=None

    md=ENGINE_DISP.search(t)
    if md:
        if md.group(1): disp = f"{md.group(1).replace(',', '.')}L"
        elif md.group(2):
            try: disp=f"{round(int(md.group(2))/1000,1)}L"
            except: pass

    mdt=ENGINE_DISP_T.search(t)
    if mdt and not disp:
        disp=f"{mdt.group(1)}L"; asp= asp or "Turbo"

    mci=ENGINE_DISP_CI.search(t)
    if mci and not disp:
        try: disp=f"{_ci_to_liters(int(mci.group(1)))}L"
        except: pass

    ma=ENGINE_ARCH.findall(t)
    mc=ENGINE_CYL.search(t)
    if ma:
        tmp=[]
        for x in (ma if isinstance(ma, list) else [ma]):
            x = re.sub(r"\s+","", x, flags=re.I).upper()
            if re.match(r"^[IVLHW]-?\d$", x): x=x.replace("-",""); x=f"{x[0]}-{x[1]}"
            tmp.append(x.title())
        arch=" ".join(sorted(set(tmp)))
    elif mc and not arch:
        arch=f"I-{mc.group(1)}"

    masp=ENGINE_ASP.search(t)
    if masp:
        a=masp.group(1).lower()
        if "twin" in a or "bi" in a: asp="Twin-Turbo"
        elif "super" in a: asp="Supercharged"
        elif "turbo" in a: asp="Turbo"
        elif "na" in a or "naturally" in a: asp="Naturally Aspirated"

    mv=ENGINE_VALVETRAIN.search(t)
    if mv: valve=mv.group(1).upper()

    parts=[p for p in [disp, arch, asp, valve] if p]
    return " ".join(parts) if parts else t

def _rows_from_soup(soup: BeautifulSoup) -> List[Tuple[str,str]]:
    rows=[]
    # table
    for tr in soup.find_all("tr"):
        th=tr.find(["th","td"]); tds=tr.find_all("td")
        if th and tds:
            lab=_clean(th.get_text(" ", strip=True))
            val=_clean(" ".join(td.get_text(" ", strip=True) for td in tds[1:]) or (tds[-1].get_text(" ", strip=True) if tds else ""))
            rows.append((lab, val))
    # dl/dt/dd
    for dl in soup.find_all("dl"):
        for dt in dl.find_all("dt"):
            dd=dt.find_next_sibling("dd")
            if dd:
                rows.append((_clean(dt.get_text(" ", strip=True)), _clean(dd.get_text(" ", strip=True))))
    return rows

def _gather_engine_from_rows(rows: List[Tuple[str,str]]) -> Optional[str]:
    disp = arch = asp = valve = None
    saw_cyl=False

    def merge_piece(val: str):
        nonlocal disp, arch, asp, valve, saw_cyl
        if not val: return
        md=ENGINE_DISP.search(val)
        if md and not disp:
            if md.group(1): disp = f"{md.group(1).replace(',', '.')}L"
            elif md.group(2):
                try: disp=f"{round(int(md.group(2))/1000,1)}L"
                except: pass
        if not disp:
            mdt=ENGINE_DISP_T.search(val)
            if mdt: 
                disp=f"{mdt.group(1)}L"
                if not asp: asp="Turbo"
        if not disp:
            mci=ENGINE_DISP_CI.search(val)
            if mci:
                try: disp=f"{_ci_to_liters(int(mci.group(1)))}L"
                except: pass

        ma=ENGINE_ARCH.findall(val)
        mc=ENGINE_CYL.search(val)
        if ma and not arch:
            tmp=[]
            for x in (ma if isinstance(ma, list) else [ma]):
                x=re.sub(r"\s+","",x).upper()
                if re.match(r"^[IVLHW]-?\d$", x):
                    x=x.replace("-",""); x=f"{x[0]}-{x[1]}"
                tmp.append(x.title())
            arch=" ".join(sorted(set(tmp)))
        if mc:
            saw_cyl=True
            if not arch: arch=f"I-{mc.group(1)}"

        masp=ENGINE_ASP.search(val)
        if masp and not asp:
            a=masp.group(1).lower()
            if "twin" in a or "bi" in a: asp="Twin-Turbo"
            elif "super" in a: asp="Supercharged"
            elif "turbo" in a: asp="Turbo"
            elif "na" in a or "naturally" in a: asp="Naturally Aspirated"

        mv=ENGINE_VALVETRAIN.search(val)
        if mv and not valve:
            valve=mv.group(1).upper()

    # ưu tiên nhãn nhận diện engine
    for lab, val in rows:
        if ENGINE_LABEL_RX.match(lab):
            merge_piece(val)
        else:
            if re.search(r"\b(cylinders?|displacement|valve(?:train)?|aspiration|induction|compressor|configuration|engine|liters?/type|litres?/type)\b", lab, re.I):
                merge_piece(val)

    if any([disp, arch, asp, valve]) or saw_cyl:
        parts=[p for p in [disp, arch, asp, valve] if p]
        if parts:
            return " ".join(parts).strip()
        if saw_cyl and arch:
            return arch

    # lùa các giá trị “keep-able” rồi chuẩn hoá
    buf=[]
    for _, val in rows:
        if ENGINE_NEG.search(val): continue
        if (ENGINE_DISP.search(val) or ENGINE_DISP_T.search(val) or ENGINE_DISP_CI.search(val) or
            ENGINE_ARCH.search(val) or ENGINE_ASP.search(val) or ENGINE_VALVETRAIN.search(val) or
            ENGINE_CYL.search(val) or ENGINE_WORD.search(val)):
            buf.append(val)
    if buf:
        return _canon_engine_piece(" ".join(buf))
    return None

def _engine_from_jsonld(soup: BeautifulSoup) -> Optional[str]:
    for sc in soup.find_all("script", attrs={"type":"application/ld+json"}):
        try:
            data = json.loads(sc.string or "")
        except Exception:
            continue
        def visit(obj):
            if isinstance(obj, dict):
                for k in ("engine","engineType","vehicleEngine","enginePower","baseEngine","baseEngineType","baseEngineSize","engineDescription","engineDesc","engineSpec"):
                    if k in obj:
                        v = obj[k]
                        txt = ""
                        if isinstance(v, (int,float,str)): txt = str(v)
                        elif isinstance(v, dict): txt = " ".join(f"{kk}:{vv}" for kk,vv in v.items())
                        elif isinstance(v, list): txt = " ".join(str(x) for x in v)
                        keep=_canon_engine_piece(txt) if txt else None
                        if keep and not ENGINE_NEG.search(keep): return keep
                for v in obj.values():
                    r=visit(v)
                    if r: return r
            elif isinstance(obj, list):
                for it in obj:
                    r=visit(it)
                    if r: return r
            return None
        r=visit(data)
        if r: return r
    return None

def _strip_json_comments(s: str) -> str:
    # loại bỏ // ... và /* ... */ nhẹ — không hoàn hảo nhưng an toàn cho JSON đơn giản
    s = re.sub(r"/\*.*?\*/", "", s, flags=re.S)
    s = re.sub(r"(^|\s)//[^\n]*", r"\1", s)
    return s

def _engine_from_any_json_scripts(soup: BeautifulSoup) -> Optional[str]:
    # Quét script có type chứa 'json' (không phải ld+json), và script data-* có JSON
    for sc in soup.find_all("script"):
        typ=(sc.get("type") or "").lower()
        if "ld+json" in typ:
            continue
        looks_json = ("json" in typ) or any(a for a in sc.attrs if str(a).startswith("data-"))
        raw=(sc.string or "").strip()
        if not raw or not looks_json:
            continue
        raw_clean=_strip_json_comments(raw)
        try:
            data=json.loads(raw_clean)
        except Exception:
            continue
        def visit(obj):
            if isinstance(obj, dict):
                for k,v in obj.items():
                    kl=k.lower()
                    if any(kw in kl for kw in ["engine","vehicleengine","engine_type","enginename","enginepower","engine_desc","engineDescription",
                                               "baseengine","displacement","cylinders","aspiration","valvetrain","configuration","engineconfig","induction","camType"]):
                        txt = str(v) if not isinstance(v, (dict,list)) else json.dumps(v, ensure_ascii=False)
                        keep=_canon_engine_piece(txt)
                        if keep and not ENGINE_NEG.search(keep): return keep
                for v in obj.values():
                    r=visit(v)
                    if r: return r
            elif isinstance(obj, list):
                for it in obj:
                    r=visit(it)
                    if r: return r
            return None
        r=visit(data)
        if r: return r
    return None

def bs4_find_engine_candidates(raw_html: str) -> List[str]:
    soup = BeautifulSoup(raw_html, "lxml")
    cands = []

    # JSON-LD / application JSON / data-json
    j = _engine_from_jsonld(soup)
    if j: cands.append(j)
    j2 = _engine_from_any_json_scripts(soup)
    if j2: cands.append(j2)

    # Rows (table/dl) — ghép mảnh
    rows = _rows_from_soup(soup)
    eng = _gather_engine_from_rows(rows)
    if eng: cands.append(eng)

    # suspect blocks
    suspects=[]
    for sel in ["[id*='engine']","[class*='engine']","[id*='powertrain']","[class*='powertrain']",
                "[id*='spec']","[class*='spec']","[id*='specification']","[class*='specification']",
                "[id*='performance']","[class*='performance']"]:
        suspects.extend(soup.select(sel))
    for blk in suspects[:100]:
        txt=_clean(blk.get_text(" ", strip=True))
        if ENGINE_NEG.search(txt): continue
        if (ENGINE_DISP.search(txt) or ENGINE_DISP_T.search(txt) or ENGINE_DISP_CI.search(txt) or
            ENGINE_ARCH.search(txt) or ENGINE_ASP.search(txt) or ENGINE_VALVETRAIN.search(txt) or
            ENGINE_CYL.search(txt) or ENGINE_WORD.search(txt) or HP_RE.search(txt) or KW_RE.search(txt)):
            cands.append(_canon_engine_piece(txt))

    # Heading Engine/Powertrain
    for h in soup.find_all(re.compile(r"^h[1-4]$", re.I)):
        ht=_clean(h.get_text(" ", strip=True))
        if re.search(r"\b(engine|powertrain)\b", ht, re.I):
            take=[]
            for sib in h.find_all_next():
                if sib == h: continue
                if isinstance(sib, Tag) and sib.name and sib.name.startswith("h") and len(sib.name)==2:
                    break
                if isinstance(sib, Tag) and sib.name in ("table","ul","ol","li","p","div","span"):
                    t=_clean(sib.get_text(" ", strip=True))
                    if t: take.append(t)
                if len(" ".join(take))>3000: break
            seg=" ".join(take)
            if not ENGINE_NEG.search(seg):
                keep=_canon_engine_piece(seg)
                if keep: cands.append(keep)

    # KV tự do “Engine: … / Powertrain: …”
    full=_clean(soup.get_text(" ", strip=True))
    for m in re.finditer(r"(?:^|[|•,\n;])\s*(Engine|Powertrain)\s*[:\-–]\s*([^\n|•;]+)", full, flags=re.I):
        keep=_canon_engine_piece(m.group(2))
        if keep and not ENGINE_NEG.search(keep): cands.append(keep)

    # Proximity quanh từ khóa engine/powertrain/motor
    for m in ENGINE_WORD.finditer(full):
        s=max(0, m.start()-280); e=min(len(full), m.end()+280)
        win=full[s:e]
        if ENGINE_NEG.search(win): continue
        if (ENGINE_DISP.search(win) or ENGINE_DISP_T.search(win) or ENGINE_DISP_CI.search(win) or
            ENGINE_ARCH.search(win) or ENGINE_ASP.search(win) or ENGINE_VALVETRAIN.search(win) or
            ENGINE_CYL.search(win) or HP_RE.search(win) or KW_RE.search(win)):
            cands.append(_canon_engine_piece(win))

    # Quét toàn văn “mạnh”
    ms = ENGINE_STRONG_RE.search(full)
    if ms:
        cands.append(_canon_engine_piece(ms.group(0)))

    # HP (+/- Torque/KW) + dấu hiệu engine (cửa sổ rộng)
    for m1 in HP_RE.finditer(full):
        s=max(0, m1.start()-380); e=min(len(full), m1.end()+380)
        win=full[s:e]
        if (TQ_RE.search(win) or KW_RE.search(win)) and (ENGINE_DISP.search(win) or ENGINE_DISP_T.search(win) or ENGINE_DISP_CI.search(win) or ENGINE_ARCH.search(win) or ENGINE_ASP.search(win) or ENGINE_CYL.search(win)):
            cands.append(_canon_engine_piece(win))
            break

    # unique + tối đa 3 mẫu
    out, seen=[], set()
    for v in cands:
        vv=v.strip(" -;,.").lower()
        if vv and vv not in seen:
            seen.add(vv); out.append(v.strip())
        if len(out)>=3: break
    return out

# =========================
# FUEL (DOM-first + map)
# =========================
FUEL_NEG  = re.compile(r"(fuel cap|fuel door|refuel|fuel surcharge|fuel system service)", re.I)
FUEL_LABEL= re.compile(r"^\s*(fuel|fuel type|fuel economy|fuel consumption|mpg|mpge|city/hwy|city\s*/\s*hwy|type\s*and\s*required\s*fuel)\s*:?\s*$", re.I)
FUEL_KIND = re.compile(r"\b(electric|ev|plug[- ]?in hybrid|phev|hybrid|diesel|biodiesel|cng|lpg|propane|flex[- ]?fuel|e85|gasoline|unleaded|regular|midgrade|premium)\b", re.I)
MPG_RE    = re.compile(r"\b\d{1,2}\s*mpg\b|\b\d{2,3}\s*mpge\b|\b\d{1,2}\s*/\s*\d{1,2}\s*mpg\b", re.I)

def normalize_fuel(raw: str) -> Optional[str]:
    s = (raw or "").strip().lower()
    if not s: return None
    if re.search(r"\belectric\b|\bev\b", s): return "Electric"
    if re.search(r"\bplug[- ]?in hybrid\b|\bphev\b", s): return "Plug-in Hybrid"
    if re.search(r"\bhybrid\b", s): return "Hybrid"
    if re.search(r"\bflex[- ]?fuel\b|\be85\b", s): return "Flex-Fuel (E85)"
    if re.search(r"\bbiodiesel\b", s): return "Biodiesel"
    if re.search(r"\bcng\b", s): return "CNG"
    if re.search(r"\blpg\b|\bpropane\b", s): return "LPG"
    if re.search(r"\bdiesel\b", s): return "Diesel"
    if re.search(r"\bpremium\b", s): return "Gasoline (Premium)"
    if re.search(r"\bmid[- ]?grade\b", s): return "Gasoline (Midgrade)"
    if re.search(r"\bregular\b", s): return "Gasoline (Regular)"
    if re.search(r"\b(unleaded|gasoline|gas)\b", s): return "Gasoline"
    return None

def _keep_fuel_value(s: str) -> Optional[str]:
    if not s or FUEL_NEG.search(s): return None
    if FUEL_KIND.search(s) or MPG_RE.search(s) or re.search(r"\bfuel\b", s, re.I):
        norm = normalize_fuel(s)
        return norm or _clean(s)
    return None

def bs4_find_fuel_candidates(raw_html: str) -> List[str]:
    soup = BeautifulSoup(raw_html, "lxml")
    suspect_blocks: List[Tag] = []
    sels = ["[id*='fuel']","[class*='fuel']","[id*='mpg']","[class*='mpg']",
            "[id*='economy']","[class*='economy']","[id*='spec']","[class*='spec']",
            "[id*='specification']","[class*='specification']"]
    for sel in sels:
        suspect_blocks.extend(soup.select(sel))
    if not suspect_blocks: suspect_blocks = [soup]

    cands: List[str] = []
    # table
    for blk in suspect_blocks:
        for row in blk.find_all("tr"):
            th = row.find(["th","td"]); tds = row.find_all("td")
            if not th or not tds: continue
            label = _clean(th.get_text(" ", strip=True))
            if FUEL_LABEL.match(label):
                val = _clean(" ".join(td.get_text(" ", strip=True) for td in tds[1:]) or (tds[-1].get_text(" ", strip=True) if tds else ""))
                keep = _keep_fuel_value(val)
                if keep: cands.append(keep)
    # dl/dt/dd
    for blk in suspect_blocks:
        for dl in blk.find_all("dl"):
            for dt in dl.find_all("dt"):
                dt_text = _clean(dt.get_text(" ", strip=True))
                if FUEL_LABEL.match(dt_text):
                    dd = dt.find_next_sibling("dd")
                    if dd:
                        val = _clean(dd.get_text(" ", strip=True))
                        keep = _keep_fuel_value(val)
                        if keep: cands.append(keep)
    # li
    for blk in suspect_blocks:
        for li in blk.find_all("li"):
            txt = _clean(li.get_text(" ", strip=True))
            if not txt: continue
            parts = re.split(r"[:\-–]\s*", txt, maxsplit=1)
            if len(parts)==2 and FUEL_LABEL.match(parts[0]):
                keep = _keep_fuel_value(parts[1])
                if keep: cands.append(keep)
            elif re.search(r"\bfuel\b|\bmpg\b|\bmpge\b", txt, re.I):
                keep = _keep_fuel_value(txt)
                if keep: cands.append(keep)
    # fallback đoạn văn
    if not cands:
        for blk in suspect_blocks:
            txt = _clean(blk.get_text(" ", strip=True))
            if not txt or FUEL_NEG.search(txt): continue
            if FUEL_KIND.search(txt) or MPG_RE.search(txt):
                keep = _keep_fuel_value(txt)
                if keep: cands.append(keep)

    out, seen = [], set()
    for v in cands:
        mapped = normalize_fuel(v)
        key = (mapped or v).lower().strip(" -;,.")
        if key and key not in seen:
            seen.add(key)
            out.append(mapped or key)
        if len(out) >= 2: break
    return out

# =========================
# MODEL regex
# =========================
YEAR_MODEL_RE = re.compile(r"\b(20\d{2}|19\d{2})\s+([A-Z][\w\-]+(?:\s+[A-Z][\w\-]+){0,3})\b")
MODEL_HINT_RE = re.compile(r"(model|trim|configuration|grade)", re.I)

# =========================
# Backoff tổng hợp
# =========================
def regex_backoff_candidates(text: str, raw_html: Optional[str]=None) -> Dict[str, List[str]]:
    res = {}

    # PRICE
    prices = find_price_candidates(text)
    if prices: res["PRICE"] = prices[:2]

    # MODEL
    m = YEAR_MODEL_RE.search(text)
    if m:
        res["MODEL"] = [normalize_text(m.group(0))]
    else:
        win = 80
        for hit in MODEL_HINT_RE.finditer(text):
            s = max(0, hit.start()-win); e = min(len(text), hit.end()+win)
            seg = text[s:e]
            mm = re.search(r"\b([A-Z][\w\-]+(?:\s+[A-Z][\w\-]+){0,3})\b", seg)
            if mm:
                res.setdefault("MODEL", []).append(normalize_text(mm.group(0)))
                break

    # ENGINE DOM-first
    eng_vals = []
    if raw_html:
        eng_vals = bs4_find_engine_candidates(raw_html)
    if not eng_vals:
        if not ENGINE_NEG.search(text):
            ms = ENGINE_STRONG_RE.search(text)
            if ms:
                eng_vals=[_canon_engine_piece(ms.group(0))]
            else:
                for m in ENGINE_WORD.finditer(text):
                    s=max(0, m.start()-280); e=min(len(text), m.end()+280)
                    win=text[s:e]
                    if ENGINE_NEG.search(win): continue
                    if (ENGINE_DISP.search(win) or ENGINE_DISP_T.search(win) or ENGINE_DISP_CI.search(win) or
                        ENGINE_ARCH.search(win) or ENGINE_ASP.search(win) or ENGINE_VALVETRAIN.search(win) or
                        ENGINE_CYL.search(win) or HP_RE.search(win) or KW_RE.search(win)):
                        eng_vals=[_canon_engine_piece(win)]
                        break
            # HP (+/- TQ/KW) fallback (cửa sổ rộng)
            if not eng_vals:
                for m1 in HP_RE.finditer(text):
                    s=max(0, m1.start()-380); e=min(len(text), m1.end()+380)
                    win=text[s:e]
                    if (TQ_RE.search(win) or KW_RE.search(win)) and (ENGINE_DISP.search(win) or ENGINE_DISP_T.search(win) or ENGINE_DISP_CI.search(win) or ENGINE_ARCH.search(win) or ENGINE_ASP.search(win) or ENGINE_CYL.search(win)):
                        eng_vals=[_canon_engine_piece(win)]
                        break
    if eng_vals:
        res["ENGINE"] = [normalize_space(v) for v in eng_vals]

    # FUEL
    fuel_vals = []
    if raw_html:
        fuel_vals = bs4_find_fuel_candidates(raw_html)
    if not fuel_vals:
        for mm in re.finditer(r"(fuel type|gasoline|diesel|hybrid|phev|plug[- ]?in|electric|ev|flex[- ]?fuel|e85|regular|midgrade|premium)", text, flags=re.I):
            s = max(0, mm.start()-40); e = min(len(text), mm.end()+40)
            mapped = normalize_fuel(text[s:e])
            if mapped:
                fuel_vals = [mapped]
                break
    if fuel_vals:
        res["FUEL"] = fuel_vals[:2]

    return res

# =========================
# Dataset & Model (BIO)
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
                            lab = f"I-{ent}"; 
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
        if lab=="ENGINE":
            cv = _canon_engine_piece(val)
            if cv: val = cv
        if lab=="FUEL":
            cv = normalize_fuel(val)
            if cv: val = cv
        if lab=="PRICE":
            if MONEY_STRICT.search(val) or PRICE_KEY.search(val):
                val = _norm_price_str(val)
        out[lab].append(val)
    return {k: sorted(set(v)) for k,v in out.items()}

def eval_presence_for_items(items: List[Example], perfile_preds: Dict[str, Dict[str, List[str]]], gold_merged: Dict[str, Dict[str, List[str]]]) -> Tuple[float,float,float,float,float]:
    n = 0; s_m=0; s_p=0; s_e=0; s_f=0; s_all=0
    for ex in items:
        base = os.path.basename(ex.file)
        gold = gold_merged.get(base)
        if gold is None: continue
        preds = perfile_preds.get(ex.file, {})

        g = {lab: bool(gold.get(lab)) for lab in PRESENCE_LABELS}
        p = {lab: bool(preds.get(lab)) for lab in PRESENCE_LABELS}

        pm   = 100 if (g["MODEL"]  == p["MODEL"])  else 0
        pp   = 100 if (g["PRICE"]  == p["PRICE"])  else 0
        pe   = 100 if (g["ENGINE"] == p["ENGINE"]) else 0
        pf   = 100 if (g["FUEL"]   == p["FUEL"])   else 0
        all4 = 100 if (pm==100 and pp==100 and pe==100 and pf==100) else 0

        n+=1; s_m+=pm; s_p+=pp; s_e+=pe; s_f+=pf; s_all+=all4
    if n==0: return 0,0,0,0,0
    return s_m/n, s_p/n, s_e/n, s_f/n, s_all/n

# =========================
# Train / Infer
# =========================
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
                rb = regex_backoff_candidates(plain, raw_html=raw)

                for lab in ["MODEL","PRICE","ENGINE"]:
                    if not dec.get(lab) and rb.get(lab):
                        dec[lab] = rb[lab]

                # EV fallback cho ENGINE nếu FUEL=Electric
                if not dec.get("ENGINE"):
                    fv = rb.get("FUEL") or dec.get("FUEL")
                    if fv and any("Electric" in (x or "") for x in fv):
                        dec["ENGINE"] = ["Electric Motor"]

                # FUEL: fill / thay dự đoán yếu
                if not dec.get("FUEL"):
                    if rb.get("FUEL"): dec["FUEL"] = rb["FUEL"]
                elif STRICT_FUEL_BACKFILL:
                    cur = "; ".join(dec.get("FUEL", []))
                    if not (FUEL_KIND.search(cur) or re.search(r"\belectric\b|\bev\b", cur, re.I)):
                        if rb.get("FUEL"): dec["FUEL"] = rb["FUEL"]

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
            vm, vp, ve, vf, vall4 = eval_presence_for_items(ds_val.items, val_preds, gold_merged)
            current = vall4 if ES_MONITOR=="presence" else 0.0
            print(f"[VAL] ep{ep} presence model/price/engine/fuel/all={vm:.2f}/{vp:.2f}/{ve:.2f}/{vf:.2f}/{vall4:.2f}")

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
        w = csv.writer(fw); w.writerow(["file","model","price","engine","fuel"])
        model.eval()
        with torch.no_grad():
            for input_ids, attn, labels, meta in tqdm(loader, desc=f"Seed {seed} Infer"):
                input_ids = input_ids.to(device); attn = attn.to(device)
                logits,_ = model(input_ids=input_ids, attention_mask=attn, labels=None)
                dec = decode_bio_to_sets(meta[0], logits[0].cpu())
                if USE_REGEX_BACKOFF:
                    raw = read_file(meta[0]["file"]) if os.path.isfile(meta[0]["file"]) else ""
                    plain = strip_html_to_text(raw)
                    rb = regex_backoff_candidates(plain, raw_html=raw)
                    for lab in ["MODEL","PRICE","ENGINE"]:
                        if not dec.get(lab) and rb.get(lab):
                            dec[lab] = rb[lab]
                    # EV fallback cho ENGINE
                    if not dec.get("ENGINE"):
                        fv = rb.get("FUEL") or dec.get("FUEL")
                        if fv and any("Electric" in (x or "") for x in fv):
                            dec["ENGINE"] = ["Electric Motor"]
                    # FUEL
                    if not dec.get("FUEL"):
                        if rb.get("FUEL"): dec["FUEL"] = rb["FUEL"]
                    elif STRICT_FUEL_BACKFILL:
                        cur = "; ".join(dec.get("FUEL", []))
                        if not (FUEL_KIND.search(cur) or re.search(r"\belectric\b|\bev\b", cur, re.I)):
                            if rb.get("FUEL"): dec["FUEL"] = rb["FUEL"]
                perfile[meta[0]["file"]] = dec

                def _join(lab):
                    vals = dec.get(lab, [])
                    if lab == "PRICE":
                        return _norm_price_str(vals[0]) if vals else ""
                    if lab == "ENGINE":
                        return _canon_engine_piece(vals[0]) if vals else ""
                    if lab == "FUEL":
                        if vals:
                            m = normalize_fuel(vals[0])
                            return m or vals[0]
                        return ""
                    return "; ".join(sorted(set(vals[:2])))
                w.writerow([meta[0]["file"], _join("MODEL"), _join("PRICE"), _join("ENGINE"), _join("FUEL")])
    print(f"[{DOMAIN}] Seed {seed} wide predictions → {pred_wide_csv}")

    totals = {"files":0, "model_sum":0, "price_sum":0, "engine_sum":0, "fuel_sum":0, "all4_sum":0}
    with open(met_csv, "w", newline="", encoding="utf-8") as fw:
        w = csv.writer(fw)
        w.writerow(["seed","file","model_presence","price_presence","engine_presence","fuel_presence","all4_presence"])
        for ex in ds_test.items:
            base = os.path.basename(ex.file)
            gold = gold_merged.get(base)
            if gold is None: continue
            preds = perfile.get(ex.file, {})

            g = {lab: bool(gold.get(lab)) for lab in PRESENCE_LABELS}
            p = {lab: bool(preds.get(lab)) for lab in PRESENCE_LABELS}

            model_pres = 100 if (g["MODEL"]  == p["MODEL"])  else 0
            price_pres = 100 if (g["PRICE"]  == p["PRICE"])  else 0
            engine_pres= 100 if (g["ENGINE"] == p["ENGINE"]) else 0
            fuel_pres  = 100 if (g["FUEL"]   == p["FUEL"])   else 0
            all4       = 100 if (model_pres==100 and price_pres==100 and engine_pres==100 and fuel_pres==100) else 0

            totals["files"] += 1
            totals["model_sum"]  += model_pres
            totals["price_sum"]  += price_pres
            totals["engine_sum"] += engine_pres
            totals["fuel_sum"]   += fuel_pres
            totals["all4_sum"]   += all4

            w.writerow([seed, ex.file, model_pres, price_pres, engine_pres, fuel_pres, all4])

        if totals["files"]>0:
            w.writerow([seed, "__SUMMARY__",
                        f"{totals['model_sum']/totals['files']:.2f}",
                        f"{totals['price_sum']/totals['files']:.2f}",
                        f"{totals['engine_sum']/totals['files']:.2f}",
                        f"{totals['fuel_sum']/totals['files']:.2f}",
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
                        "model": float(row["model_presence"]),
                        "price": float(row["price_presence"]),
                        "engine": float(row["engine_presence"]),
                        "fuel": float(row["fuel_presence"]),
                        "all4": float(row["all4_presence"]),
                    })
    if not summaries:
        print("No presence summaries to aggregate."); return

    sum_csv = os.path.join(out_dir, f"{DOMAIN.lower()}_presence_summary.csv")
    with open(sum_csv, "w", newline="", encoding="utf-8") as fw:
        w = csv.writer(fw)
        w.writerow(["seed","mean_model_presence","mean_price_presence","mean_engine_presence","mean_fuel_presence","mean_all4_presence"])
        for r in sorted(summaries, key=lambda x: x["seed"]):
            w.writerow([r["seed"], f"{r['model']:.2f}", f"{r['price']:.2f}", f"{r['engine']:.2f}", f"{r['fuel']:.2f}", f"{r['all4']:.2f}"])

    models = [r["model"] for r in summaries]
    prices = [r["price"] for r in summaries]
    engines= [r["engine"] for r in summaries]
    fuels  = [r["fuel"] for r in summaries]
    alls   = [r["all4"]  for r in summaries]
    agg_csv = os.path.join(out_dir, f"{DOMAIN.lower()}_presence_aggregate.csv")
    with open(agg_csv, "w", newline="", encoding="utf-8") as fw:
        w = csv.writer(fw)
        w.writerow(["domain","seeds",
                    "mean_model","mean_price","mean_engine","mean_fuel","mean_all4",
                    "std_model","std_price","std_engine","std_fuel","std_all4",
                    "note"])
        w.writerow([
            DOMAIN,
            ",".join(str(r["seed"]) for r in sorted(summaries, key=lambda x: x["seed"])),
            f"{statistics.mean(models):.2f}",
            f"{statistics.mean(prices):.2f}",
            f"{statistics.mean(engines):.2f}",
            f"{statistics.mean(fuels):.2f}",
            f"{statistics.mean(alls):.2f}",
            f"{(statistics.pstdev(models) if len(models)>1 else 0.0):.2f}",
            f"{(statistics.pstdev(prices) if len(prices)>1 else 0.0):.2f}",
            f"{(statistics.pstdev(engines) if len(engines)>1 else 0.0):.2f}",
            f"{(statistics.pstdev(fuels)   if len(fuels)>1   else 0.0):.2f}",
            f"{(statistics.pstdev(alls)    if len(alls)>1    else 0.0):.2f}",
            "Presence on test files with gold; MODEL/PRICE/ENGINE/FUEL + ALL4"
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
