import os
import csv
import json
import re
from tqdm import tqdm
from bs4 import BeautifulSoup
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch

# ==== CẤU HÌNH ====
HTML_DIR = "auto_html"                # Thư mục chứa các file HTML ô tô
CSV_FILE_LIST = "file_list3.csv"       # CSV có cột "filename"
OUTPUT_CSV = "llm_llama_auto3.csv"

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
    print("Đảm bảo đã cài 'transformers'/'torch', có GPU (hoặc đủ RAM) và đã được cấp quyền truy cập Llama trên HF.")
    raise

# ==== LÀM SẠCH HTML (ưu tiên trang ô tô: specs/engine/mpg) ====
def get_clean_text_from_html(html_content):
    soup = BeautifulSoup(html_content, "html.parser")

    # Loại bỏ thẻ nhiễu
    for tag in soup(["script","style","header","footer","nav","aside","form","ins","button","iframe","noscript"]):
        tag.decompose()
    for m in soup.select("meta[name='description'], meta[name='keywords']"):
        m.decompose()

    # Ưu tiên các block thường gặp: schema.org Vehicle/Automobile/Car/Product,
    # khu vực specs/technical/engine/performance/fuel economy/price...
    css_selectors = [
        "[itemtype*='schema.org/Vehicle']",
        "[itemtype*='schema.org/Car']",
        "[itemtype*='schema.org/Product']",
        "div.left_side", # Phổ biến cho trang chi tiết xe
        "div.contentframe",
        "table.bg_main",
        "section.specifications",
        "div.main-content",
        "div.content_wrapper",
        "div.wprimary",
        "td.contentColumn", # Nơi chứa giá
        "div.flt_l.pad_l.pad_t", # Nơi chứa thông tin động cơ
        "div.flt_l", # Nơi chứa thông tin tiêu thụ nhiên liệu
        "ul.spec-list", # Danh sách các thông số kỹ thuật
        "td.sitecontent",
        "div.yat-bd", # Schema.org
        "div.yat-core", # Schema.org cho giá
        "div[itemprop='engine']", # Schema.org cho động cơ
        "div.car-listing-card", # Thẻ danh sách xe
        "h1.vehicle-title", # Tiêu đề/tên xe
        "span.price", # Giá
        "div.engine-details", # Chi tiết động cơ
        "table" # Tiết kiệm nhiên liệu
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

# ==== CÁC HÀM FALLBACK (nếu LLM bỏ sót) ====
def fallback_extract_model(html_content):
    soup = BeautifulSoup(html_content, "html.parser")
    # schema.org name/model
    n = soup.select_one("[itemprop='model'], [itemprop='name'], meta[itemprop='name']")
    if n:
        val = n.get("content") or n.get_text()
        if val: return val.strip()
    # og:title / h1
    ogt = soup.select_one("meta[property='og:title']")
    if ogt and ogt.get("content"):
        return ogt["content"].strip()
    h1 = soup.find("h1")
    return h1.get_text(strip=True) if h1 else ""

def fallback_extract_price(html_content):
    soup = BeautifulSoup(html_content, "html.parser")
    # schema.org price
    p = soup.select_one("[itemprop='price'], meta[itemprop='price']")
    if p:
        val = p.get("content") or p.get_text()
        if val: return val.strip()
    # low/high price
    lp = soup.select_one("[itemprop='lowPrice']")
    hp = soup.select_one("[itemprop='highPrice']")
    if lp or hp:
        lpv = (lp.get("content") if lp and lp.get("content") else (lp.get_text().strip() if lp else ""))
        hpv = (hp.get("content") if hp and hp.get("content") else (hp.get_text().strip() if hp else ""))
        if lpv and hpv: return f"{lpv} - {hpv}"
        if lpv: return lpv
        if hpv: return hpv
    # Tìm pattern tiền tệ phổ biến (USD/VND/€…)
    text = soup.get_text(" ", strip=True)
    m = re.search(r"((USD|US\$|\$|₫|VND|€|£)\s?\d[\d., ]+)", text, re.I)
    if m: return m.group(1).strip()
    # MSRP label
    m = re.search(r"(MSRP|Giá bán|Giá niêm yết)\s*[:\-]?\s*([^\s][\w\W]{0,40}?)\b", text, re.I)
    if m: return f"{m.group(1)}: {m.group(2).strip()}"
    return ""

def fallback_extract_engine(html_content):
    soup = BeautifulSoup(html_content, "html.parser")
    text = soup.get_text("\n", strip=True)

    # Dòng chứa "Engine" / "Động cơ" / "Powertrain"
    for label in [r"Engine", r"Động\s*cơ", r"Powertrain"]:
        m = re.search(label + r"[:\s\-]*([^\n]{3,120})", text, re.I)
        if m:
            return m.group(1).strip()

    # Pattern công suất/dung tích thường thấy
    m = re.search(r"(\b\d\.\dL\b|\b\d{3,4}\s?cc\b).{0,40}\b(I[3-6]|V[6-8]|inline[-\s]?\d|Turbo|Twin[-\s]?Turbo|Hybrid|Diesel|Electric)\b", text, re.I)
    if m:
        return m.group(0).strip()

    # schema.org engine? (ít gặp)
    node = soup.find(attrs={"itemprop": re.compile(r"engine", re.I)})
    if node:
        val = node.get("content") or node.get_text()
        if val: return val.strip()
    return ""

def fallback_extract_fuel_economy(html_content):
    soup = BeautifulSoup(html_content, "html.parser")
    text = soup.get_text(" ", strip=True).lower()

    # Ưu tiên 'combined'
    m = re.search(r"(combined|average|avg)\s*[:\-]?\s*(\d+(?:\.\d+)?)\s*mpg", text, re.I)
    if m:
        return f"{m.group(2)} mpg (combined)"

    # City / Highway
    m_city = re.search(r"(city)\s*[:\-]?\s*(\d+(?:\.\d+)?)\s*mpg", text, re.I)
    m_hwy  = re.search(r"(highway|hwy)\s*[:\-]?\s*(\d+(?:\.\d+)?)\s*mpg", text, re.I)
    if m_city and m_hwy:
        return f"{m_city.group(2)} city / {m_hwy.group(2)} highway mpg"

    # L/100km
    m = re.search(r"(\d+(?:\.\d+)?)\s*l/100\s?km", text, re.I)
    if m:
        return f"{m.group(1)} L/100km"

    # km/l
    m = re.search(r"(\d+(?:\.\d+)?)\s*km/l", text, re.I)
    if m:
        return f"{m.group(1)} km/l"

    # kWh/100mi (xe điện)
    m = re.search(r"(\d+(?:\.\d+)?)\s*kwh/100\s?(mi|mile|miles)", text, re.I)
    if m:
        return f"{m.group(1)} kWh/100mi"

    # MPGe
    m = re.search(r"(\d+(?:\.\d+)?)\s*mpge", text, re.I)
    if m:
        return f"{m.group(1)} MPGe"

    # Bắt chung mpg
    m = re.search(r"(\d+(?:\.\d+)?)\s*mpg", text, re.I)
    if m:
        return f"{m.group(1)} mpg"

    return ""

# ==== TẠO PROMPT CHO LLAMA (domain AUTO) ====
def create_llm_prompt_for_llama(clean_html_text, tokenizer):
    short_text = clean_html_text[:4000]  # giới hạn để an toàn context

    system_msg = (
        "You are a structured information extractor. "
        "Extract the requested fields and output ONLY a valid JSON object. "
        "All specified keys must be present; if missing, use empty strings. "
        "Wrap the JSON in triple backticks with a 'json' language tag."
    )
    user_msg = (
        "From the following automobile page text, extract these fields and return them in JSON format:\n"
        "- `model`: model name and year if present (e.g., 2024 Toyota Corolla Altis).\n"
        "- `price`: MSRP or listed price (include currency if provided).\n"
        "- `engine`: key engine info (e.g., 2.0L I4 Turbo, Hybrid, Electric).\n"
        "- `fuel_economy`: fuel consumption or efficiency (e.g., 32 mpg combined, 6.5 L/100km, 120 MPGe).\n\n"
        "Here is the text:\n"
        f"```\n{short_text}\n```\n\n"
        "Return ONLY a JSON object with keys: model, price, engine, fuel_economy (all strings), "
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
    extracted = {"model":"", "price":"", "engine":"", "fuel_economy":""}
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
    writer = csv.DictWriter(out_f, fieldnames=["filename","model","price","engine","fuel_economy"])
    writer.writeheader()

    for filename in tqdm(filenames, desc="🚗 Đang xử lý các HTML ô tô"):
        html_path = os.path.join(HTML_DIR, filename)
        if not os.path.exists(html_path):
            print(f"❌ File không tồn tại: {filename}")
            writer.writerow({"filename": filename, "model":"","price":"","engine":"","fuel_economy":""})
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
            if not extracted.get("model"):
                extracted["model"] = fallback_extract_model(html)
            if not extracted.get("price"):
                extracted["price"] = fallback_extract_price(html)
            if not extracted.get("engine"):
                extracted["engine"] = fallback_extract_engine(html)
            if not extracted.get("fuel_economy"):
                extracted["fuel_economy"] = fallback_extract_fuel_economy(html)

            extracted["filename"] = filename
            writer.writerow(extracted)

        except Exception as e:
            print(f"⚠️ Lỗi xử lý file {filename}: {e}")
            writer.writerow({"filename": filename, "model":"","price":"","engine":"","fuel_economy":""})

print(f"\n✅ Hoàn tất. Kết quả lưu tại '{OUTPUT_CSV}'")
