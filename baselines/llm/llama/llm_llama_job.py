import os
import csv
import json
import re
from datetime import datetime
from tqdm import tqdm
from bs4 import BeautifulSoup
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch

# ==== CẤU HÌNH ====
HTML_DIR = "job_html"                # Thư mục chứa các file HTML tin tuyển dụng
CSV_FILE_LIST = "file_list2.csv"      # CSV có cột "filename"
OUTPUT_CSV = "llm_llama_job2.csv"

# Dùng Llama 3.1 Instruct 8B
MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"

# ==== TẢI MÔ HÌNH ====
print(f"Đang tải mô hình LLM: {MODEL_NAME}...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

    # Cố dùng flash-attn nếu có; nếu không thì fallback tự động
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
    print("Đảm bảo đã cài 'transformers'/'torch', có GPU (hoặc đủ RAM) và đã có quyền truy cập Llama trên HF.")
    raise

# ==== LÀM SẠCH HTML (ưu tiên trang JobPosting) ====
def get_clean_text_from_html(html_content):
    soup = BeautifulSoup(html_content, "html.parser")

    # Loại bỏ thẻ nhiễu
    for tag in soup(["script","style","header","footer","nav","aside","form","ins","button","iframe","noscript"]):
        tag.decompose()
    for m in soup.select("meta[name='description'], meta[name='keywords']"):
        m.decompose()

    # Ưu tiên các block của JobPosting
    css_selectors = [
        "[itemtype*='schema.org/JobPosting']",
        "div#JobDetails_pnlSkinnedJDP",
        "div#overview_col",
        "div#hotjobsBodyContainer",
        "div.viewContainer",
        "table",
        "div#content",
        "div[itemtype='https://schema.org/JobPosting']", # Sử dụng Schema.org cho bài đăng việc làm
        "div#jobwrapper",
        "div.left.jobdet_lcol",
        "div#jobdetailsbox"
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

# ==== CHUẨN HOÁ NGÀY ====
MONTHS = {m.lower(): i for i, m in enumerate(
    ["January","February","March","April","May","June","July","August","September","October","November","December"], 1
)}
MONTHS_ABBR = {m[:3].lower(): i for i, m in enumerate(
    ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"], 1
)}

def normalize_date(s: str) -> str:
    """Chuẩn hoá ngày về 'YYYY-MM-DD' nếu bắt được; nếu không thì trả nguyên."""
    if not s: return ""
    t = re.sub(r"\s+", " ", s.strip())

    # ISO hoặc biến thể YYYY-MM-DD / YYYY/MM/DD
    m = re.search(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b", t)
    if m:
        y, mn, d = map(int, m.groups())
        try:
            return datetime(y, mn, d).strftime("%Y-%m-%d")
        except: pass

    # DD/MM/YYYY hoặc DD-MM-YYYY
    m = re.search(r"\b(\d{1,2})[-/](\d{1,2})[-/](\d{4})\b", t)
    if m:
        d, mn, y = map(int, m.groups())
        try:
            return datetime(y, mn, d).strftime("%Y-%m-%d")
        except: pass

    # Month DD, YYYY  (English)
    m = re.search(r"\b([A-Za-z]{3,9})\s+(\d{1,2}),\s*(\d{4})\b", t)
    if m:
        mon = MONTHS.get(m.group(1).lower()) or MONTHS_ABBR.get(m.group(1)[:3].lower())
        if mon:
            try:
                return datetime(int(m.group(3)), mon, int(m.group(2))).strftime("%Y-%m-%d")
            except: pass

    # DD Month YYYY
    m = re.search(r"\b(\d{1,2})\s+([A-Za-z]{3,9})\s+(\d{4})\b", t)
    if m:
        mon = MONTHS.get(m.group(2).lower()) or MONTHS_ABBR.get(m.group(2)[:3].lower())
        if mon:
            try:
                return datetime(int(m.group(3)), mon, int(m.group(1))).strftime("%Y-%m-%d")
            except: pass

    # Chỉ có YYYY-MM hoặc YYYY
    m = re.search(r"\b(\d{4})-(\d{1,2})\b", t)
    if m:
        y, mn = int(m.group(1)), int(m.group(2))
        try:
            return datetime(y, mn, 1).strftime("%Y-%m")
        except: pass
    m = re.search(r"\b(20\d{2})\b", t)
    if m:
        return m.group(1)

    return t

# ==== FALLBACK (nếu LLM bỏ sót) ====
def fallback_extract_title(html):
    soup = BeautifulSoup(html, "html.parser")
    node = soup.select_one("h1[itemprop='title'], h1.job-title")
    if node: return node.get_text(strip=True)
    ogt = soup.select_one("meta[property='og:title']")
    if ogt and ogt.get("content"): return ogt["content"].strip()
    h1 = soup.find("h1")
    return h1.get_text(strip=True) if h1 else ""

def fallback_extract_company(html):
    soup = BeautifulSoup(html, "html.parser")
    # schema.org hiringOrganization -> name
    node = soup.select_one("[itemprop='hiringOrganization'] [itemprop='name'], [itemprop='hiringOrganization']")
    if node:
        val = node.get("content") or node.get_text()
        if val: return val.strip()

    # class/id phổ biến
    cand = soup.select_one(".company, #company, .company-name")
    if cand and cand.get_text(strip=True):
        return cand.get_text(" ", strip=True)

    # Label Company / Nhà tuyển dụng
    text = soup.get_text("\n", strip=True)
    m = re.search(r"(Company|Nhà tuyển dụng|Employer)[:\s]+([^\n]{2,120})", text, re.I)
    if m: return m.group(2).strip()
    return ""

def fallback_extract_location(html):
    soup = BeautifulSoup(html, "html.parser")
    # schema.org jobLocation -> PostalAddress
    loc = soup.select_one("[itemprop='jobLocation']")
    if loc:
        parts = []
        for sel in ["[itemprop='streetAddress']","[itemprop='addressLocality']",
                    "[itemprop='addressRegion']","[itemprop='postalCode']","[itemprop='addressCountry']"]:
            n = loc.select_one(sel)
            if n:
                v = n.get("content") or n.get_text()
                if v: parts.append(v.strip())
        if parts:
            return ", ".join([p for p in parts if p])
        txt = loc.get_text(" ", strip=True)
        if txt: return txt

    # class/id phổ biến
    cand = soup.select_one(".location, #location, [data-testid='location']")
    if cand and cand.get_text(strip=True):
        return cand.get_text(" ", strip=True)

    # Label Location / Địa điểm
    text = soup.get_text("\n", strip=True)
    m = re.search(r"(Location|Địa điểm|Nơi làm việc)[:\s]+([^\n]{3,160})", text, re.I)
    if m: return m.group(2).strip()
    return ""

def fallback_extract_date(html):
    soup = BeautifulSoup(html, "html.parser")
    # schema.org datePosted
    node = soup.select_one("[itemprop='datePosted'], meta[itemprop='datePosted']")
    if node:
        val = node.get("content") or node.get_text()
        if val: 
            nd = normalize_date(val)
            if nd: return nd

    # thẻ time[datetime]
    t = soup.select_one("time[datetime]")
    if t and t.get("datetime"):
        nd = normalize_date(t["datetime"])
        if nd: return nd

    # OpenGraph / meta
    meta = soup.select_one("meta[property='article:published_time'], meta[name='pubdate'], meta[name='date']")
    if meta and meta.get("content"):
        nd = normalize_date(meta["content"])
        if nd: return nd

    # Label "Posted on/Ngày đăng"
    text = soup.get_text("\n", strip=True)
    m = re.search(r"(Posted\s*on|Ngày\s*đăng|Cập\s*nhật)\s*[:\-]?\s*([^\n]{4,60})", text, re.I)
    if m:
        return normalize_date(m.group(2).strip())

    # "Posted 3 days ago" -> để nguyên (không suy ngày tuyệt đối)
    m = re.search(r"Posted\s+\d+\s+(day|days|hour|hours|minute|minutes)\s+ago", text, re.I)
    if m:
        return re.search(r"Posted[^\n]+", text, re.I).group(0)

    return ""

# ==== TẠO PROMPT CHO LLAMA (domain JOB) ====
def create_llm_prompt_for_llama(clean_html_text, tokenizer):
    short_text = clean_html_text[:4000]  # an toàn context

    system_msg = (
        "You are a structured information extractor. "
        "Extract the requested fields and output ONLY a valid JSON object. "
        "All specified keys must be present; if missing, use empty strings. "
        "Wrap the JSON in triple backticks with a 'json' language tag."
    )
    user_msg = (
        "From the following job posting page text, extract these fields and return them in JSON format:\n"
        "- `title`: job title.\n"
        "- `company`: hiring company/organization name.\n"
        "- `location`: job location (city/region/country or full address).\n"
        "- `date`: posting date (prefer 'YYYY-MM-DD' if available).\n\n"
        "Here is the text:\n"
        f"```\n{short_text}\n```\n\n"
        "Return ONLY a JSON object with keys: title, company, location, date (all strings), "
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
    extracted = {"title":"", "company":"", "location":"", "date":""}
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
    writer = csv.DictWriter(out_f, fieldnames=["filename","title","company","location","date"])
    writer.writeheader()

    for filename in tqdm(filenames, desc="💼 Đang xử lý các HTML tuyển dụng"):
        html_path = os.path.join(HTML_DIR, filename)
        if not os.path.exists(html_path):
            print(f"❌ File không tồn tại: {filename}")
            writer.writerow({"filename": filename, "title":"","company":"","location":"","date":""})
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
            if not extracted.get("title"):
                extracted["title"] = fallback_extract_title(html)
            if not extracted.get("company"):
                extracted["company"] = fallback_extract_company(html)
            if not extracted.get("location"):
                extracted["location"] = fallback_extract_location(html)
            if not extracted.get("date"):
                extracted["date"] = fallback_extract_date(html)
            else:
                extracted["date"] = normalize_date(extracted["date"])

            extracted["filename"] = filename
            writer.writerow(extracted)

        except Exception as e:
            print(f"⚠️ Lỗi xử lý file {filename}: {e}")
            writer.writerow({"filename": filename, "title":"","company":"","location":"","date":""})

print(f"\n✅ Hoàn tất. Kết quả lưu tại '{OUTPUT_CSV}'")
