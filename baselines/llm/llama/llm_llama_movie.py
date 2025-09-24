import os
import csv
import json
import re
from tqdm import tqdm
from bs4 import BeautifulSoup
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch

# ==== CẤU HÌNH ====
HTML_DIR = "movie_html"               # Thư mục chứa các file HTML phim
CSV_FILE_LIST = "file_list3.csv"       # CSV có cột "filename"
OUTPUT_CSV = "llm_llama_movie3.csv"

# Dùng Llama 3.1 Instruct 8B (đảm bảo tài khoản HF có quyền truy cập)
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

# ==== LÀM SẠCH HTML (ưu tiên trang phim) ====
def get_clean_text_from_html(html_content):
    soup = BeautifulSoup(html_content, "html.parser")

    # Loại bỏ thẻ nhiễu
    for tag in soup(["script","style","header","footer","nav","aside","form","ins","button","iframe","noscript"]):
        tag.decompose()
    for m in soup.select("meta[name='description'], meta[name='keywords']"):
        m.decompose()

    # Ưu tiên các block thường gặp của Movie
    css_selectors = [
        "[itemtype*='schema.org/Movie']",
        "td.content-cell",
        "div.hold",
        "div#body",
        "div#midright",
        "div#content",
        "div[itemtype='https://schema.org/Movie']", # Sử dụng Schema.org cho phim
        "div#main",
        "div#test",
        "div.movie_content_area",
        "table.movie-info"
        "table"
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

# ==== TIỆN ÍCH ====
def dedupe_join(items):
    seen = set()
    out = []
    for x in items:
        x = re.sub(r"\s+", " ", x or "").strip(" •,;|-")
        if not x: 
            continue
        key = x.lower()
        if key in seen: 
            continue
        seen.add(key)
        out.append(x)
    return ", ".join(out)

def normalize_mpaa(s: str) -> str:
    """
    Chuẩn hoá MPAA/MPA rating về {G, PG, PG-13, R, NC-17, Not Rated} nếu khớp.
    Nếu là TV rating (TV-14, TV-MA, ...), hoặc phân hạng quốc gia khác → giữ nguyên.
    """
    if not s: return ""
    t = s.strip().upper()
    # Bỏ tiền tố 'RATED', 'MPAA RATING', 'MPA RATING'
    t = re.sub(r"\b(MPAA|MPA)\s*RATING[:\s-]*", "", t)
    t = re.sub(r"\bRATED[:\s-]*", "", t)
    t = t.replace("PG13", "PG-13").replace("PG 13", "PG-13")
    t = t.replace("NC17", "NC-17").replace("NC 17", "NC-17")

    known = {"G","PG","PG-13","R","NC-17","NOT RATED","UNRATED"}
    # Bắt trực tiếp
    for k in ["PG-13","NC-17","G","PG","R","NOT RATED","UNRATED"]:
        if re.search(rf"\b{k}\b", t):
            return "Not Rated" if k in {"NOT RATED","UNRATED"} else k
    # "Rated R", "Rating: PG"
    m = re.search(r"\b(G|PG|PG-13|R|NC-17)\b", t)
    if m:
        return m.group(1)
    # Không khớp → trả nguyên (ví dụ: TV-MA, C18, 15+)
    return re.sub(r"\s+", " ", s).strip()

# ==== FALLBACK (nếu LLM bỏ sót) ====
def fallback_extract_title(html):
    soup = BeautifulSoup(html, "html.parser")
    node = soup.select_one("h1[itemprop='name'], h1.movie-title, h1.title")
    if node: return node.get_text(strip=True)
    ogt = soup.select_one("meta[property='og:title']")
    if ogt and ogt.get("content"): return ogt["content"].strip()
    h1 = soup.find("h1")
    return h1.get_text(strip=True) if h1 else ""

def fallback_extract_director(html):
    soup = BeautifulSoup(html, "html.parser")
    vals = []
    for n in soup.select("[itemprop='director'] [itemprop='name'], [itemprop='director'], .director, .directed-by"):
        v = n.get("content") or n.get_text()
        if v: vals.append(v)
    # Label "Director: ..."
    text = soup.get_text("\n", strip=True)
    m = re.search(r"(Director|Đạo diễn)[:\s]+([^\n]{2,120})", text, re.I)
    if m: vals.append(m.group(2))
    # Tên trong credit list
    for li in soup.select("ul li, .credit, .crew li"):
        t = li.get_text(" ", strip=True)
        if re.search(r"(director|đạo\s*diễn)", t, re.I):
            t = re.sub(r"(?i)director[:\s-]*|đạo\s*diễn[:\s-]*", "", t).strip()
            if t: vals.append(t)
    return dedupe_join(vals)

def fallback_extract_genre(html):
    soup = BeautifulSoup(html, "html.parser")
    vals = []
    for n in soup.select("[itemprop='genre'], meta[itemprop='genre'], .genre, .genres"):
        v = n.get("content") or n.get_text()
        if v: vals.append(v)
    # Label "Genre: ..."
    text = soup.get_text("\n", strip=True)
    m = re.search(r"(Genre|Thể loại)[:\s]+([^\n]{2,160})", text, re.I)
    if m: vals.append(m.group(2))
    # Tách theo dấu phẩy / gạch / chấm phẩy
    split_vals = []
    for v in vals:
        split_vals += [p.strip() for p in re.split(r"[,/|;•]+", v) if p.strip()]
    return dedupe_join(split_vals or vals)

def fallback_extract_mpaa(html):
    soup = BeautifulSoup(html, "html.parser")
    # schema.org contentRating
    node = soup.select_one("[itemprop='contentRating'], meta[itemprop='contentRating']")
    if node:
        val = node.get("content") or node.get_text()
        if val: return normalize_mpaa(val)
    # Text patterns: "MPA/MPAA rating", "Rated R", "Rating: PG-13"
    text = soup.get_text(" ", strip=True)
    m = re.search(r"(MPAA|MPA)\s*Rating\s*[:\-]?\s*([A-Za-z0-9\-+ ]{1,10})", text, re.I)
    if m:
        return normalize_mpaa(m.group(2))
    m = re.search(r"\bRated\s+([A-Za-z0-9\-+]{1,6})\b", text, re.I)
    if m:
        return normalize_mpaa(m.group(1))
    m = re.search(r"\b(R|PG-13|PG|G|NC-17)\b", text, re.I)
    if m:
        return normalize_mpaa(m.group(1))
    return ""

# ==== TẠO PROMPT CHO LLAMA (domain MOVIE) ====
def create_llm_prompt_for_llama(clean_html_text, tokenizer):
    short_text = clean_html_text[:4000]  # giới hạn để an toàn context

    system_msg = (
        "You are a structured information extractor. "
        "Extract the requested fields and output ONLY a valid JSON object. "
        "All specified keys must be present; if missing, use empty strings. "
        "Wrap the JSON in triple backticks with a 'json' language tag."
    )
    user_msg = (
        "From the following movie page text, extract these fields and return them in JSON format:\n"
        "- `title`: movie title.\n"
        "- `director`: director(s); if multiple, join by comma.\n"
        "- `genre`: genre(s); if multiple, join by comma.\n"
        "- `mpaa_rating`: MPA/MPAA rating (e.g., G, PG, PG-13, R, NC-17). If only a different classification is present (e.g., TV-MA), return it as is.\n\n"
        "Here is the text:\n"
        f"```\n{short_text}\n```\n\n"
        "Return ONLY a JSON object with keys: title, director, genre, mpaa_rating (all strings), "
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
    extracted = {"title":"", "director":"", "genre":"", "mpaa_rating":""}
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
    writer = csv.DictWriter(out_f, fieldnames=["filename","title","director","genre","mpaa_rating"])
    writer.writeheader()

    for filename in tqdm(filenames, desc="🎬 Đang xử lý các HTML phim"):
        html_path = os.path.join(HTML_DIR, filename)
        if not os.path.exists(html_path):
            print(f"❌ File không tồn tại: {filename}")
            writer.writerow({"filename": filename, "title":"","director":"","genre":"","mpaa_rating":""})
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
            if not extracted.get("director"):
                extracted["director"] = fallback_extract_director(html)
            if not extracted.get("genre"):
                extracted["genre"] = fallback_extract_genre(html)
            if not extracted.get("mpaa_rating"):
                extracted["mpaa_rating"] = fallback_extract_mpaa(html)
            else:
                extracted["mpaa_rating"] = normalize_mpaa(extracted["mpaa_rating"])

            extracted["filename"] = filename
            writer.writerow(extracted)

        except Exception as e:
            print(f"⚠️ Lỗi xử lý file {filename}: {e}")
            writer.writerow({"filename": filename, "title":"","director":"","genre":"","mpaa_rating":""})

print(f"\n✅ Hoàn tất. Kết quả lưu tại '{OUTPUT_CSV}'")
