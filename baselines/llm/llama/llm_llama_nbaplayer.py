import os
import csv
import json
import re
from math import floor
from tqdm import tqdm
from bs4 import BeautifulSoup
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch

# ==== CẤU HÌNH ====
HTML_DIR = "nbaplayer_html"          # Thư mục chứa các file HTML cầu thủ
CSV_FILE_LIST = "file_list3.csv"      # CSV có cột "filename"
OUTPUT_CSV = "llm_llama_nbaplayer3.csv"

# Dùng Llama 3.1 Instruct 8B (đảm bảo tài khoản HF có quyền)
MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"

# ==== TẢI MÔ HÌNH ====
print(f"Đang tải mô hình LLM: {MODEL_NAME}...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

    model_kwargs = dict(torch_dtype=torch.bfloat16, device_map="auto")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, attn_implementation="flash_attention_2", **model_kwargs
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, **model_kwargs)

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=512,
        do_sample=False,
        temperature=0.1,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
    )
    print("Mô hình LLM đã tải xong.")
except Exception as e:
    print(f"Lỗi khi tải mô hình: {e}")
    print("Đảm bảo đã cài 'transformers'/'torch', có GPU (hoặc đủ RAM) và quyền truy cập model trên HF.")
    raise

# ==== LÀM SẠCH HTML (ưu tiên trang hồ sơ cầu thủ) ====
def get_clean_text_from_html(html_content):
    soup = BeautifulSoup(html_content, "html.parser")

    # Loại bỏ thẻ nhiễu
    for tag in soup(["script","style","header","footer","nav","aside","form","ins","button","iframe","noscript"]):
        tag.decompose()
    for m in soup.select("meta[name='description'], meta[name='keywords']"):
        m.decompose()

    # Ưu tiên các block thường gặp của player profile
    css_selectors = [
        "[itemtype*='schema.org/Person']",
        "[itemtype*='schema.org/Athlete']",
        "div#main",
        "div.plyrPrfl.clrFx",
        "div.pageBdy",
        "div#shsNBAPlayerStats",
        "div[itemtype='https://schema.org/Person']", # Sử dụng Schema.org cho cá nhân
        "div#content",
        "div.contentPad",
        "div#sdi-rail-content",
        "td.bodyCopyBold",
        "table.infobox.vcard",
        "div.player-info"
    ]

    main_content = None
    for sel in css_selectors:
        main_content = soup.select_one(sel)
        if main_content:
            break

    if main_content:
        text = main_content.get_text(separator="\n", strip=True)
    else:
        body = soup.find("body")
        text = (body or soup).get_text(separator="\n", strip=True)

    text = "\n".join(filter(lambda x: x.strip(), text.split("\n")))
    return text

# ==== CHUẨN HOÁ CHIỀU CAO / CÂN NẶNG ====
def _cm_to_ftin(cm: float):
    total_in = cm / 2.54
    ft = int(total_in // 12)
    inch = int(round(total_in - ft*12))
    # fix 12 inches -> +1 ft
    if inch == 12:
        ft += 1
        inch = 0
    return ft, inch

def _ftin_to_cm(ft: int, inch: int) -> int:
    return int(round(ft*30.48 + inch*2.54))

def normalize_height(raw: str) -> str:
    """
    Trả về 'XXX cm (Y'Z")' nếu parse được; nếu không thì trả nguyên đã rút gọn khoảng trắng.
    Hỗ trợ: 6'7", 6 ft 7 in, 6-7, 200 cm, 2.01 m, 2m01.
    """
    if not raw: return ""
    t = re.sub(r"\s+", " ", raw.strip())

    # 1) cm
    m = re.search(r"(\d{2,3}(?:\.\d)?)\s*cm\b", t, re.I)
    if m:
        cm = float(m.group(1))
        ft, inch = _cm_to_ftin(cm)
        return f"{int(round(cm))} cm ({ft}'{inch}\")"

    # 2) m (2.01 m, 2m01)
    m = re.search(r"(\d(?:\.\d{1,2})?)\s*m\b", t, re.I)
    if m:
        cm = float(m.group(1)) * 100.0
        ft, inch = _cm_to_ftin(cm)
        return f"{int(round(cm))} cm ({ft}'{inch}\")"
    m = re.search(r"\b(\d)\s*m\s*(\d{1,2})\b", t, re.I)  # 2 m 01
    if m:
        cm = int(m.group(1)) * 100 + int(m.group(2))
        ft, inch = _cm_to_ftin(cm)
        return f"{cm} cm ({ft}'{inch}\")"

    # 3) ft/in (6'7", 6 ft 7 in, 6ft 7in)
    m = re.search(r"\b(\d)'\s*(\d{1,2})\"?", t)
    if m:
        ft, inch = int(m.group(1)), int(m.group(2))
        cm = _ftin_to_cm(ft, inch)
        return f"{cm} cm ({ft}'{inch}\")"
    m = re.search(r"\b(\d)\s*ft\.?\s*(\d{1,2})\s*(?:in|inch|inches)?\b", t, re.I)
    if m:
        ft, inch = int(m.group(1)), int(m.group(2))
        cm = _ftin_to_cm(ft, inch)
        return f"{cm} cm ({ft}'{inch}\")"

    # 4) 6-7 (cẩn trọng: chỉ dùng khi có ngữ cảnh height)
    m = re.search(r"\b(\d)\s*[-–]\s*(\d{1,2})\b", t)
    if m:
        ft, inch = int(m.group(1)), int(m.group(2))
        cm = _ftin_to_cm(ft, inch)
        return f"{cm} cm ({ft}'{inch}\")"

    return t

def normalize_weight(raw: str) -> str:
    """
    Trả về 'XX kg (YY lb)' nếu parse được; nếu không thì trả nguyên.
    Hỗ trợ: 220 lb/lbs/pounds, 99 kg/kgs/kilograms.
    """
    if not raw: return ""
    t = re.sub(r"\s+", " ", raw.strip())

    m = re.search(r"(\d{2,3}(?:\.\d)?)\s*(?:kg|kgs|kilograms?)\b", t, re.I)
    if m:
        kg = float(m.group(1))
        lbs = int(round(kg * 2.2046226218))
        return f"{int(round(kg))} kg ({lbs} lb)"

    m = re.search(r"(\d{2,3}(?:\.\d)?)\s*(?:lb|lbs|pounds?)\b", t, re.I)
    if m:
        lbs = float(m.group(1))
        kg = round(lbs * 0.45359237)
        return f"{int(round(kg))} kg ({int(round(lbs))} lb)"

    return t

# ==== NBA TEAM HINTS (để fallback nhận diện nhanh) ====
NBA_TEAMS = [
    "Atlanta Hawks","Boston Celtics","Brooklyn Nets","Charlotte Hornets","Chicago Bulls","Cleveland Cavaliers",
    "Dallas Mavericks","Denver Nuggets","Detroit Pistons","Golden State Warriors","Houston Rockets","Indiana Pacers",
    "LA Clippers","Los Angeles Lakers","Memphis Grizzlies","Miami Heat","Milwaukee Bucks","Minnesota Timberwolves",
    "New Orleans Pelicans","New York Knicks","Oklahoma City Thunder","Orlando Magic","Philadelphia 76ers",
    "Phoenix Suns","Portland Trail Blazers","Sacramento Kings","San Antonio Spurs","Toronto Raptors","Utah Jazz",
    "Washington Wizards"
]

# ==== FALLBACK (nếu LLM bỏ sót) ====
def fallback_extract_name(html):
    soup = BeautifulSoup(html, "html.parser")
    node = soup.select_one("h1[itemprop='name'], h1.player-name, h1.player__name, h1")
    if node and node.get_text(strip=True): 
        return node.get_text(strip=True)
    ogt = soup.select_one("meta[property='og:title']")
    if ogt and ogt.get("content"): 
        return ogt["content"].strip()
    return ""

def fallback_extract_team(html):
    soup = BeautifulSoup(html, "html.parser")
    # schema.org memberOf / worksFor / team
    node = soup.select_one("[itemprop='memberOf'] [itemprop='name'], [itemprop='memberOf'], [itemprop='worksFor']")
    if node:
        val = node.get("content") or node.get_text()
        if val: return val.strip()

    # class/id quen thuộc
    cand = soup.select_one(".team, #team, .player-team, .roster__team")
    if cand and cand.get_text(strip=True):
        return cand.get_text(" ", strip=True)

    # Label Team:
    text = soup.get_text("\n", strip=True)
    m = re.search(r"(Team|Đội|Câu lạc bộ)[:\s]+([^\n]{2,80})", text, re.I)
    if m: 
        return m.group(2).strip()

    # Heuristic: chứa tên team trong title/body
    title = (soup.title.get_text(strip=True) if soup.title else "")
    body  = soup.get_text(" ", strip=True)
    for team in NBA_TEAMS:
        if team.lower() in (title + " " + body).lower():
            return team
    return ""

def fallback_extract_height(html):
    soup = BeautifulSoup(html, "html.parser")
    # schema.org height
    node = soup.select_one("[itemprop='height'], meta[itemprop='height']")
    if node:
        val = node.get("content") or node.get_text()
        if val: 
            return normalize_height(val)

    # Label Height:
    text = soup.get_text("\n", strip=True)
    m = re.search(r"(Height|Chiều cao)[:\s]+([^\n]{1,40})", text, re.I)
    if m:
        return normalize_height(m.group(2))

    # Các ô bảng/đoạn measurements
    for li in soup.select("li, .measurement, .bio__item"):
        t = li.get_text(" ", strip=True)
        if re.search(r"Height|Chiều cao", t, re.I):
            t = re.sub(r"(?i)Height[:\s-]*|Chiều cao[:\s-]*", "", t).strip()
            if t:
                return normalize_height(t)
    return ""

def fallback_extract_weight(html):
    soup = BeautifulSoup(html, "html.parser")
    # schema.org weight
    node = soup.select_one("[itemprop='weight'], meta[itemprop='weight']")
    if node:
        val = node.get("content") or node.get_text()
        if val: 
            return normalize_weight(val)

    text = soup.get_text("\n", strip=True)
    m = re.search(r"(Weight|Cân nặng)[:\s]+([^\n]{1,40})", text, re.I)
    if m:
        return normalize_weight(m.group(2))

    for li in soup.select("li, .measurement, .bio__item"):
        t = li.get_text(" ", strip=True)
        if re.search(r"Weight|Cân nặng", t, re.I):
            t = re.sub(r"(?i)Weight[:\s-]*|Cân nặng[:\s-]*", "", t).strip()
            if t:
                return normalize_weight(t)
    return ""

# ==== TẠO PROMPT CHO LLAMA (domain NBAPLAYER) ====
def create_llm_prompt_for_llama(clean_html_text, tokenizer):
    short_text = clean_html_text[:4000]  # giới hạn để an toàn context

    system_msg = (
        "You are a structured information extractor. "
        "Extract the requested fields and output ONLY a valid JSON object. "
        "All specified keys must be present; if missing, use empty strings. "
        "Wrap the JSON in triple backticks with a 'json' language tag."
    )
    user_msg = (
        "From the following NBA player profile page text, extract these fields and return them in JSON format:\n"
        "- `name`: player's full name.\n"
        "- `team`: current NBA team name.\n"
        "- `height`: player's height; prefer a compact string like '201 cm (6'7\")' if possible.\n"
        "- `weight`: player's weight; prefer a compact string like '102 kg (225 lb)'.\n\n"
        "Here is the text:\n"
        f"```\n{short_text}\n```\n\n"
        "Return ONLY a JSON object with keys: name, team, height, weight (all strings), "
        "and wrap it like:\n```json\n{...}\n```\n"
    )

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]
    prompt_str = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return prompt_str

# ==== PARSE JSON TỪ ĐẦU RA ====
def parse_llm_response_to_json(llm_response):
    extracted = {"name":"", "team":"", "height":"", "weight":""}
    try:
        json_match = re.search(r"```json\s*(\{.*?\})\s*```", llm_response, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            s, e = llm_response.find("{"), llm_response.rfind("}")
            if s != -1 and e != -1 and e > s:
                json_str = llm_response[s:e+1]
            else:
                raise ValueError("No valid JSON structure found in LLM response.")
        data = json.loads(json_str)

        def safe_str(v):
            if isinstance(v, list): return ", ".join(map(str, v)).strip()
            if v is None: return ""
            return str(v).strip()

        for k in list(extracted.keys()):
            extracted[k] = safe_str(data.get(k))

        # Chuẩn hoá height/weight nếu LLM đã trả dạng tự do
        if extracted["height"]:
            extracted["height"] = normalize_height(extracted["height"])
        if extracted["weight"]:
            extracted["weight"] = normalize_weight(extracted["weight"])

    except Exception as e:
        print(f"⚠️ Lỗi phân tích JSON: {e}")
        print(f"LLM Response (full): {llm_response}")
    return extracted

# ==== ĐỌC DANH SÁCH FILE ====
try:
    with open(CSV_FILE_LIST, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        filenames = [row["filename"] for row in reader]
except FileNotFoundError:
    print(f"Lỗi: Không thấy tệp '{CSV_FILE_LIST}'.")
    raise

# ==== XỬ LÝ & GHI KẾT QUẢ ====
with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as out_f:
    writer = csv.DictWriter(out_f, fieldnames=["filename","name","team","height","weight"])
    writer.writeheader()

    for filename in tqdm(filenames, desc="🏀 Đang xử lý các HTML NBA player"):
        html_path = os.path.join(HTML_DIR, filename)
        if not os.path.exists(html_path):
            print(f"❌ File không tồn tại: {filename}")
            writer.writerow({"filename": filename, "name":"","team":"","height":"","weight":""})
            continue

        try:
            with open(html_path, "r", encoding="utf-8") as f:
                html = f.read()

            clean_text = get_clean_text_from_html(html)
            prompt = create_llm_prompt_for_llama(clean_text, tokenizer)

            # Chỉ lấy phần sinh ra (không kèm prompt) để dễ parse
            llm_raw_response = pipe(prompt, return_full_text=False)[0]["generated_text"]
            extracted = parse_llm_response_to_json(llm_raw_response)

            # Fallback nếu LLM bỏ sót
            if not extracted.get("name"):
                extracted["name"] = fallback_extract_name(html)
            if not extracted.get("team"):
                extracted["team"] = fallback_extract_team(html)
            if not extracted.get("height"):
                extracted["height"] = fallback_extract_height(html)
            if not extracted.get("weight"):
                extracted["weight"] = fallback_extract_weight(html)

            extracted["filename"] = filename
            writer.writerow(extracted)

        except Exception as e:
            print(f"⚠️ Lỗi xử lý file {filename}: {e}")
            writer.writerow({"filename": filename, "name":"","team":"","height":"","weight":""})

print(f"\n✅ Hoàn tất. Kết quả lưu tại '{OUTPUT_CSV}'")
