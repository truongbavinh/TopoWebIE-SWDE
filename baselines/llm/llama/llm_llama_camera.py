import os
import csv
import json
import re
from tqdm import tqdm
from bs4 import BeautifulSoup
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch

# ==== CẤU HÌNH ====
HTML_DIR = "camera_html"              # Thư mục chứa các file HTML máy ảnh
CSV_FILE_LIST = "file_list3.csv"       # CSV có cột "filename"
OUTPUT_CSV = "llm_llama_camera3.csv"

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

# ==== LÀM SẠCH HTML (ưu tiên trang máy ảnh: product/specs/price/brand) ====
def get_clean_text_from_html(html_content):
    soup = BeautifulSoup(html_content, "html.parser")

    # Loại bỏ thẻ nhiễu
    for tag in soup(["script","style","header","footer","nav","aside","form","ins","button","iframe","noscript"]):
        tag.decompose()
    for m in soup.select("meta[name='description'], meta[name='keywords']"):
        m.decompose()

    # Các block thường gặp: schema.org Product/Offer/Brand, khu vực specs/price/overview
    css_selectors = [
        "[itemtype*='schema.org/Product']",
        "div#product-title_feature_div", 
        "div#priceBlock",
        "div#main-itemtemplate",
        "table#Table2",
        "div#product-details-container2",
        "td#tdMain",
        "div.calloutContent",
        "div.sideSpacingB", # Thông số kỹ thuật
        "div#bcaProductContainer",
        "table.pdpMiscControl03 wt11 wcGray2",
        "table.productInfoBox",
        "div.frame",
        "div#bodysection"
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

# ==== FALLBACK (nếu LLM bỏ sót) ====
def fallback_extract_model(html_content):
    soup = BeautifulSoup(html_content, "html.parser")
    # schema.org model/name
    node = soup.select_one("[itemprop='model'], [itemprop='name'], meta[itemprop='name']")
    if node:
        val = node.get("content") or node.get_text()
        if val: return val.strip()
    # og:title / h1
    ogt = soup.select_one("meta[property='og:title']")
    if ogt and ogt.get("content"):
        return ogt["content"].strip()
    h1 = soup.find("h1")
    return h1.get_text(strip=True) if h1 else ""

def fallback_extract_price(html_content):
    soup = BeautifulSoup(html_content, "html.parser")
    # schema.org price / lowPrice / highPrice (+ currency)
    price = soup.select_one("[itemprop='price'], meta[itemprop='price']")
    if price:
        val = price.get("content") or price.get_text()
        cur = ""
        cur_node = soup.select_one("[itemprop='priceCurrency'], meta[itemprop='priceCurrency']")
        if cur_node:
            cur = (cur_node.get("content") or cur_node.get_text() or "").strip()
        if val:
            return f"{cur} {val}".strip()
    lp = soup.select_one("[itemprop='lowPrice']")
    hp = soup.select_one("[itemprop='highPrice']")
    if lp or hp:
        lpv = (lp.get("content") if lp and lp.get("content") else (lp.get_text().strip() if lp else ""))
        hpv = (hp.get("content") if hp and hp.get("content") else (hp.get_text().strip() if hp else ""))
        if lpv and hpv: return f"{lpv} - {hpv}"
        if lpv: return lpv
        if hpv: return hpv

    # Regex tiền tệ (USD/VND/¥/€/£/NT$/SGD/HKD…)
    text = soup.get_text(" ", strip=True)
    m = re.search(r"((?:USD|US\$|\$|€|£|¥|₩|₫|VND|AUD|CAD|JPY|NT\$|SGD|HKD)\s?\d[\d., ]+)", text, re.I)
    if m: return m.group(1).strip()
    m = re.search(r"(Price|Giá|MSRP)\s*[:\-]?\s*([^|,\n]{1,50})", text, re.I)
    if m: return f"{m.group(1)}: {m.group(2).strip()}"
    return ""

def fallback_extract_manufacturer(html_content):
    soup = BeautifulSoup(html_content, "html.parser")
    # schema.org brand/manufacturer
    node = soup.select_one("[itemprop='brand'] [itemprop='name'], [itemprop='brand'], [itemprop='manufacturer'], meta[name='manufacturer']")
    if node:
        val = node.get("content") or node.get_text()
        if val: return val.strip()

    # Text "Manufacturer/Brand: ..."
    text = soup.get_text("\n", strip=True)
    m = re.search(r"(Manufacturer|Brand|Hãng)[:\s]+([^\n]{2,80})", text, re.I)
    if m: return m.group(2).strip()

    # Heuristics: nhãn hàng nổi tiếng xuất hiện trong tiêu đề
    title = (soup.title.get_text(strip=True) if soup.title else "") + " " + \
            (soup.select_one("meta[property='og:title']") or {}).get("content","")
    for brand in ["Canon","Nikon","Sony","Fujifilm","Panasonic","Olympus","Leica","Pentax","Ricoh","Sigma","Hasselblad","DJI","GoPro"]:
        if brand.lower() in title.lower():
            return brand
    return ""

# ==== TẠO PROMPT CHO LLAMA (domain CAMERA) ====
def create_llm_prompt_for_llama(clean_html_text, tokenizer):
    short_text = clean_html_text[:4000]  # giới hạn để an toàn context

    system_msg = (
        "You are a structured information extractor. "
        "Extract the requested fields and output ONLY a valid JSON object. "
        "All specified keys must be present; if missing, use empty strings. "
        "Wrap the JSON in triple backticks with a 'json' language tag."
    )
    user_msg = (
        "From the following camera product page text, extract these fields and return them in JSON format:\n"
        "- `model`: full camera model name (include series and variant if present).\n"
        "- `price`: listed price or MSRP (include currency if available).\n"
        "- `manufacturer`: brand/manufacturer name (e.g., Canon, Sony).\n\n"
        "Here is the text:\n"
        f"```\n{short_text}\n```\n\n"
        "Return ONLY a JSON object with keys: model, price, manufacturer (all strings), "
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
    extracted = {"model":"", "price":"", "manufacturer":""}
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
    writer = csv.DictWriter(out_f, fieldnames=["filename","model","price","manufacturer"])
    writer.writeheader()

    for filename in tqdm(filenames, desc="📷 Đang xử lý các HTML máy ảnh"):
        html_path = os.path.join(HTML_DIR, filename)
        if not os.path.exists(html_path):
            print(f"❌ File không tồn tại: {filename}")
            writer.writerow({"filename": filename, "model":"","price":"","manufacturer":""})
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
            if not extracted.get("manufacturer"):
                extracted["manufacturer"] = fallback_extract_manufacturer(html)

            extracted["filename"] = filename
            writer.writerow(extracted)

        except Exception as e:
            print(f"⚠️ Lỗi xử lý file {filename}: {e}")
            writer.writerow({"filename": filename, "model":"","price":"","manufacturer":""})

print(f"\n✅ Hoàn tất. Kết quả lưu tại '{OUTPUT_CSV}'")
