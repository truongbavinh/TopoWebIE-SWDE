import os
import csv
import json
import re
from tqdm import tqdm
from bs4 import BeautifulSoup
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch

# ==== CẤU HÌNH ====
# Đảm bảo thư mục này chứa các file HTML về sách của bạn
HTML_DIR = "book_html" 
# Đảm bảo file này chứa cột "filename" với tên các file HTML
CSV_FILE_LIST = "file_list3.csv" 
# Tên file output
OUTPUT_CSV = "llm_output_book3.csv" 

MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.2"
DEVICE = "auto" # device_map="auto" sẽ tự động quản lý

# ==== TẢI MÔ HÌNH ====
print(f"Đang tải mô hình LLM: {MODEL_NAME}...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.bfloat16, device_map="auto")
    pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=512, do_sample=False, temperature=0.1)
    print("Mô hình LLM đã tải xong.")
except Exception as e:
    print(f"Lỗi khi tải mô hình: {e}")
    print("Đảm bảo bạn đã cài đặt thư viện 'transformers' và 'torch' với CUDA (nếu dùng GPU) hoặc có đủ RAM.")
    exit() # Thoát nếu không tải được mô hình

# ==== HÀM LÀM SẠCH HTML VÀ CHUYỂN ĐỔI SANG VĂN BẢN THÔ (ĐÃ CẬP NHẬT) ====
def get_clean_text_from_html(html_content):
    """
    Làm sạch HTML và trích xuất văn bản thô, loại bỏ các phần tử không liên quan.
    Cố gắng tìm tất cả các khối nội dung chính và kết hợp chúng.
    """
    soup = BeautifulSoup(html_content, "html.parser")

    # Loại bỏ các thẻ không chứa nội dung chính hoặc gây nhiễu
    for script_or_style in soup(["script", "style", "header", "footer", "nav", "aside", "form", "ins", "button", "iframe", "noscript"]):
        script_or_style.decompose()

    # Danh sách các bộ chọn tiềm năng cho các trang web sách
    # Bạn có thể cần kiểm tra HTML của các trang web cụ thể để tinh chỉnh thêm.
    selectors = [
        "div#bookdetail", 
        "div.buying",
        "div.content",
        "div#product-info",
        "div.product-list-info",
        "div[itemtype='https://schema.org/Book']", # Sử dụng Schema.org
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
    
    # Sử dụng soup.select() để tìm TẤT CẢ các thẻ khớp với bất kỳ bộ chọn nào
    main_contents = []
    for selector in selectors:
        # select() sẽ trả về một list các thẻ, nên chúng ta extend list main_contents
        main_contents.extend(soup.select(selector))

    text_parts = []
    if main_contents:
        # Lặp qua tất cả các thẻ đã tìm thấy và lấy văn bản của chúng
        for content in main_contents:
            text_parts.append(content.get_text(separator="\n", strip=True))
        text = "\n\n".join(text_parts)
    else:
        # Fallback: lấy toàn bộ văn bản từ body nếu không tìm thấy nội dung chính cụ thể
        body = soup.find("body")
        if body:
            text = body.get_text(separator="\n", strip=True)
        else:
            text = soup.get_text(separator="\n", strip=True)

    # Loại bỏ khoảng trắng thừa và dòng trống lặp lại
    text = "\n".join(filter(lambda x: x.strip(), text.split("\n")))
    return text

# ==== HÀM TẠO PROMPT CHO LLM ====
def create_llm_prompt(clean_html_text):
    """
    Tạo prompt cho LLM, nhúng văn bản thô đã làm sạch cho chủ đề sách.
    """
    short_text_for_llm = clean_html_text[:4000] # Giữ 4000 ký tự để an toàn

    prompt = (
        f"[INST] Extract the following fields from the provided book page text and return them in JSON format. Ensure all values are plain strings.\n"
        f"- `title`: The title of the book.\n"
        f"- `authors`: The name(s) of the author(s). If there are multiple authors, list them as a comma-separated string (e.g., 'Author A, Author B').\n"
        f"- `isbn_13`: The 13-digit ISBN number (e.g., '978-0123456789').\n"
        f"- `publisher`: The name of the publisher.\n"
        f"- `publication_date`: The publication date of the book (e.g., 'October 26, 2021', '2022').\n\n"
        f"For any field not found, return an empty string.\n\n"
        f"Here is the book page text:\n"
        f"```\n{short_text_for_llm}\n```\n\n"
        f"Return the result as a JSON object, ensuring all specified keys are present, even if their values are empty strings. Ensure the JSON is valid and can be parsed. Do not include any additional text or explanations outside the JSON object.\n"
        f"[/INST]"
    )
    return prompt

# ==== HÀM XỬ LÝ ĐẦU RA JSON TỪ LLM ====
def parse_llm_response_to_json(llm_response):
    """
    Phân tích cú pháp phản hồi của LLM để trích xuất JSON.
    Xử lý các trường bị thiếu và đảm bảo định dạng đúng.
    """
    extracted_data = {
        "title": "",
        "authors": "",
        "isbn_13": "",
        "publisher": "",
        "publication_date":""
    }

    try:
        json_match = re.search(r"```json\s*(\{.*?\})\s*```", llm_response, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            json_start = llm_response.find("{")
            json_end = llm_response.rfind("}")
            if json_start != -1 and json_end != -1 and json_end > json_start:
                json_str = llm_response[json_start : json_end + 1]
            else:
                raise ValueError("No valid JSON structure found in LLM response.")

        data = json.loads(json_str)

        def safe_str_strip(value):
            if isinstance(value, list):
                return ", ".join(map(str, value)).strip()
            elif value is None:
                return ""
            else:
                return str(value).strip()

        expected_keys = ["title", "authors", "isbn_13", "publisher", "publication_date"]

        for key in expected_keys:
            extracted_data[key] = safe_str_strip(data.get(key))

    except (json.JSONDecodeError, ValueError) as e:
        print(f"⚠️ Lỗi phân tích JSON: {e}")
        print(f"LLM Response (full): {llm_response}")
    return extracted_data

# ==== ĐỌC DANH SÁCH FILE HTML ====
try:
    with open(CSV_FILE_LIST, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        filenames = [row["filename"] for row in reader]
except FileNotFoundError:
    print(f"Lỗi: Tệp '{CSV_FILE_LIST}' không tìm thấy. Vui lòng đảm bảo tệp nằm cùng thư mục với script.")
    exit()

# ==== GHI KẾT QUẢ RA CSV ====
with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as out_f:
    writer = csv.DictWriter(out_f, fieldnames=["filename", "title", "authors", "isbn_13", "publisher", "publication_date"])
    writer.writeheader()

    for filename in tqdm(filenames, desc="🔍 Đang xử lý các HTML"):
        html_path = os.path.join(HTML_DIR, filename)
        if not os.path.exists(html_path):
            print(f"❌ File không tồn tại: {filename}")
            writer.writerow({"filename": filename, "title": "", "authors": "", "isbn_13": "", "publisher": "", "publication_date":""})
            continue

        try:
            with open(html_path, "r", encoding="utf-8") as f:
                html_content = f.read()

            clean_text = get_clean_text_from_html(html_content)
            prompt = create_llm_prompt(clean_text)
            llm_raw_response = pipe(prompt)[0]["generated_text"]
            extracted_data = parse_llm_response_to_json(llm_raw_response)

            extracted_data["filename"] = filename
            writer.writerow(extracted_data)

        except Exception as e:
            print(f"⚠️ Lỗi xử lý file {filename}: {e}")
            writer.writerow({"filename": filename, "title": "", "authors": "", "isbn_13": "", "publisher": "", "publication_date":""})

print(f"\n✅ Hoàn tất xử lý. Kết quả được lưu tại '{OUTPUT_CSV}'")