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
HTML_DIR = "book_html"               # Thư mục chứa các file HTML sách
CSV_FILE_LIST = "file_list3.csv"      # CSV có cột "filename"
OUTPUT_CSV = "llm_llama_book3.csv"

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

# ==== LÀM SẠCH HTML (ưu tiên trang sách: schema.org/Book, mô tả, chi tiết) ====
def get_clean_text_from_html(html_content):
    soup = BeautifulSoup(html_content, "html.parser")

    # Loại bỏ thẻ nhiễu
    for tag in soup(["script","style","header","footer","nav","aside","form","ins","button","iframe","noscript"]):
        tag.decompose()
    for m in soup.select("meta[name='description'], meta[name='keywords']"):
        m.decompose()

    # Ưu tiên các block thường gặp của trang sách
    css_selectors = [
        "[itemtype*='schema.org/Book']",
         "div#bookdetail", 
        "div.buying",
        "div.content",
        "div#product-info",
        "div.product-list-info",
        "div.moduleContent",
        "div#content",
        "div.book_summary",
        "div.tdp_divider",
        "div#titleSectionContainer",
        "div#AuthorArtistTitle_divBookAuthors",
        "div#productSummarySection",
        "div#divReleaseDate",
        "div#product-details",
        "div#page-body",
        "div#product",
        "div#pnlProductFound"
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

# ==== CHUẨN HOÁ & FALLBACK ====
def normalize_isbn13(s: str) -> str:
    """Trả về ISBN-13 13 chữ số (nếu có thể suy ra), ngược lại trả ''."""
    if not s: return ""
    digits = re.sub(r"[^0-9Xx]", "", s)  # giữ X cho ISBN-10
    # Nếu đã có 13 chữ số → kiểm checksum; nếu sai vẫn trả ra dạng 13 số
    m13 = re.findall(r"\d", digits)
    if len(m13) == 13:
        return "".join(m13)

    # Nếu là ISBN-10 → chuyển sang ISBN-13 (prefix 978 + 9 số đầu), tính checksum
    m10 = re.findall(r"[0-9Xx]", digits)
    if len(m10) == 10:
        core9 = "".join([d for d in m10[:9] if d.isdigit()])
        if len(core9) == 9:
            base = "978" + core9
            total = 0
            for i, ch in enumerate(base):
                total += int(ch) * (1 if i % 2 == 0 else 3)
            check = (10 - (total % 10)) % 10
            return base + str(check)
    return ""

def normalize_date(s: str) -> str:
    """Chuẩn hoá ngày phát hành về dạng YYYY-MM-DD nếu bắt được (mềm dẻo)."""
    if not s: return ""
    t = s.strip()

    # 1) YYYY-MM-DD hoặc YYYY/MM/DD
    m = re.search(r"(\d{4})[/-](\d{1,2})[/-](\d{1,2})", t)
    if m:
        y, mn, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            return datetime(y, mn, d).strftime("%Y-%m-%d")
        except: pass

    # 2) DD/MM/YYYY hoặc DD-MM-YYYY
    m = re.search(r"(\d{1,2})[/-](\d{1,2})[/-](\d{4})", t)
    if m:
        d, mn, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            return datetime(y, mn, d).strftime("%Y-%m-%d")
        except: pass

    # 3) Month DD, YYYY (English)
    MONTHS = {m.lower():i for i,m in enumerate(
        ["January","February","March","April","May","June","July","August","September","October","November","December"],1)}
    m = re.search(r"([A-Za-z]+)\s+(\d{1,2}),\s*(\d{4})", t)
    if m:
        mn = MONTHS.get(m.group(1).lower(), 0)
        d = int(m.group(2)); y = int(m.group(3))
        if mn:
            try:
                return datetime(y, mn, d).strftime("%Y-%m-%d")
            except: pass

    # 4) YYYY-MM hoặc YYYY
    m = re.search(r"(\d{4})[/-](\d{1,2})", t)
    if m:
        y, mn = int(m.group(1)), int(m.group(2))
        try:
            return datetime(y, mn, 1).strftime("%Y-%m")
        except: pass
    m = re.search(r"\b(\d{4})\b", t)
    if m:
        return m.group(1)

    return t  # trả nguyên nếu không đoán được

def fallback_extract_title(html):
    soup = BeautifulSoup(html, "html.parser")
    node = soup.select_one("h1[itemprop='name'], h1.book-title")
    if node: return node.get_text(strip=True)
    ogt = soup.select_one("meta[property='og:title']")
    if ogt and ogt.get("content"): return ogt["content"].strip()
    h1 = soup.find("h1")
    return h1.get_text(strip=True) if h1 else ""

def fallback_extract_authors(html):
    soup = BeautifulSoup(html, "html.parser")
    # schema.org author (có thể lồng Person -> span[itemprop=name])
    authors = []
    for a in soup.select("[itemprop='author'] [itemprop='name'], [itemprop='author'], meta[name='author'], meta[property='book:author']"):
        val = a.get("content") or a.get_text()
        if val: authors.append(val.strip())
    if authors:
        return ", ".join(dict.fromkeys([a for a in authors if a]))

    # Tìm text kiểu "By John Doe" / "Tác giả: ..."
    text = soup.get_text("\n", strip=True)
    m = re.search(r"(?:By|Tác giả)[:\s]+([^\n]{3,120})", text, re.I)
    if m: return m.group(1).strip()
    return ""

def fallback_extract_isbn13(html):
    soup = BeautifulSoup(html, "html.parser")
    # schema.org isbn
    node = soup.select_one("[itemprop='isbn'], meta[itemprop='isbn']")
    if node:
        val = node.get("content") or node.get_text()
        isbn = normalize_isbn13(val)
        if isbn: return isbn
    # Tìm trong toàn văn
    text = soup.get_text(" ", strip=True)
    # Ưu tiên ISBN-13
    m = re.search(r"(97[89][\-\s]?\d[\-\s]?\d{2,5}[\-\s]?\d{2,7}[\-\s]?\d[\-\s]?\d)", text)
    if m:
        isbn = normalize_isbn13(m.group(1))
        if isbn: return isbn
    # ISBN-10 (chuyển đổi)
    m = re.search(r"\b(\d{9}[0-9Xx])\b", text)
    if m:
        isbn = normalize_isbn13(m.group(1))
        if isbn: return isbn
    return ""

def fallback_extract_publisher(html):
    soup = BeautifulSoup(html, "html.parser")
    # schema.org publisher (có thể là Organization -> name)
    node = soup.select_one("[itemprop='publisher'] [itemprop='name'], [itemprop='publisher'], meta[name='publisher'], meta[property='book:publisher'], meta[name='dc.publisher']")
    if node:
        val = node.get("content") or node.get_text()
        if val: return val.strip()
    # Text "Publisher: ..."
    text = soup.get_text("\n", strip=True)
    m = re.search(r"(Publisher|Nhà xuất bản|NXB)[:\s]+([^\n]{2,120})", text, re.I)
    if m: return m.group(2).strip()
    return ""

def fallback_extract_pub_date(html):
    soup = BeautifulSoup(html, "html.parser")
    # schema.org datePublished / meta date
    node = soup.select_one("[itemprop='datePublished'], meta[itemprop='datePublished'], meta[name='pubdate'], meta[property='book:release_date'], meta[name='date'], meta[name='dc.date']")
    if node:
        val = node.get("content") or node.get_text()
        if val: return normalize_date(val)
    # Text "Publication date: ..."
    text = soup.get_text("\n", strip=True)
    m = re.search(r"(Publication\s*date|Ngày phát hành|Ngày xuất bản)[:\s]+([^\n]{4,60})", text, re.I)
    if m: return normalize_date(m.group(2).strip())
    return ""

# ==== TẠO PROMPT CHO LLAMA (domain BOOK) ====
def create_llm_prompt_for_llama(clean_html_text, tokenizer):
    short_text = clean_html_text[:4000]  # giới hạn để an toàn context

    system_msg = (
        "You are a structured information extractor. "
        "Extract the requested fields and output ONLY a valid JSON object. "
        "All specified keys must be present; if missing, use empty strings. "
        "Wrap the JSON in triple backticks with a 'json' language tag."
    )
    user_msg = (
        "From the following book page text, extract these fields and return them in JSON format:\n"
        "- `title`: book title.\n"
        "- `authors`: author names; if multiple, join by comma.\n"
        "- `isbn_13`: 13-digit ISBN; if only ISBN-10 is present, convert to ISBN-13.\n"
        "- `publisher`: publisher name.\n"
        "- `publication_date`: publication date (prefer YYYY-MM-DD if available).\n\n"
        "Here is the text:\n"
        f"```\n{short_text}\n```\n\n"
        "Return ONLY a JSON object with keys: title, authors, isbn_13, publisher, publication_date (all strings), "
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
    extracted = {"title":"", "authors":"", "isbn_13":"", "publisher":"", "publication_date":""}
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
    writer = csv.DictWriter(out_f, fieldnames=["filename","title","authors","isbn_13","publisher","publication_date"])
    writer.writeheader()

    for filename in tqdm(filenames, desc="📚 Đang xử lý các HTML sách"):
        html_path = os.path.join(HTML_DIR, filename)
        if not os.path.exists(html_path):
            print(f"❌ File không tồn tại: {filename}")
            writer.writerow({"filename": filename, "title":"","authors":"","isbn_13":"","publisher":"","publication_date":""})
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
            if not extracted.get("authors"):
                extracted["authors"] = fallback_extract_authors(html)
            if not extracted.get("isbn_13"):
                extracted["isbn_13"] = fallback_extract_isbn13(html)
            else:
                extracted["isbn_13"] = normalize_isbn13(extracted["isbn_13"])
            if not extracted.get("publisher"):
                extracted["publisher"] = fallback_extract_publisher(html)
            if not extracted.get("publication_date"):
                extracted["publication_date"] = fallback_extract_pub_date(html)
            else:
                extracted["publication_date"] = normalize_date(extracted["publication_date"])

            extracted["filename"] = filename
            writer.writerow(extracted)

        except Exception as e:
            print(f"⚠️ Lỗi xử lý file {filename}: {e}")
            writer.writerow({"filename": filename, "title":"","authors":"","isbn_13":"","publisher":"","publication_date":""})

print(f"\n✅ Hoàn tất. Kết quả lưu tại '{OUTPUT_CSV}'")
