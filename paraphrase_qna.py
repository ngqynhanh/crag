import csv, os, json, time, re
from openai import OpenAI
from dotenv import load_dotenv
import re, json
load_dotenv(".env")

client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)

# --- Template mẫu cho từng loại ---
def safe_json_parse(text):
    # Bỏ code block markdown nếu có
    text = re.sub(r"^```(?:json)?", "", text.strip(), flags=re.IGNORECASE).strip()
    text = re.sub(r"```$", "", text).strip()
    # Xóa dòng thừa, ký tự không hợp lệ
    text = text.strip().lstrip("\n").rstrip()
    try:
        return json.loads(text)
    except Exception:
        # Nếu vẫn lỗi, thử tìm JSON trong text
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        else:
            raise ValueError("Không tìm thấy JSON hợp lệ")

TEMPLATES = {
    "symptom": [
        "{main} có những ảnh hưởng nào",
        "Dấu hiệu {main}",
        "{main} có những biểu hiện nào",
        "Biểu hiện {main} có thể là gì",
    ],
    "cause": [
        "{main} có thể dẫn đến những gì",
        "Vì sao bị {main}",
        "Điều gì dẫn đến {main}",
        "{main} đễ xảy ra bởi vì sao"
    ],
    "definition": [
        "{main} được giải thích như thế nào",
        "Định nghĩa {main}",
        "Khái niệm về {main}",
        "{main} được hiểu như nào"
    ],
    "detail": [
        "{main} cụ thể là gì",
        "{main} được mô tả như thế nào",
        "Những điều cần biết về {main}",
        "Thông tin thêm về {main}"
    ],
    "treatment": [
        "Có những phương thức nào để điều trị {main}",
        "{main} có thể được chữa trị như thế nào",
        "Cần phải chữa trị như nào khi {main}",
        "{main} điều trị bằng thuốc gì"
    ],
    "prevention": [
        "{main} phòng ngừa như thế nào",
        "{main} ngăn ngừa ra sao",
        "Làm sao để tránh bị {main}",
        "{main}, làm sao để phòng tránh"
    ],
    "application": [
        "{main} có thể được dùng để làm gì",
        "Các ứng dụng của {main}",
        "Công dụng của {main}",
        "{main} có thể được dùng để làm gì"
    ],
    "subtopic": [
        "{main} có những loại nào",
        "Những loại {main}",
        "Phân loại {main}",
        "Các dạng của {main}"
    ],
    "population": [
        "{main} ảnh hưởng đến ai",
        "Đối tượng thường mắc {main}",
        "{main} có thể gặp ở ai",
        "Nhóm người có nguy cơ {main}"
    ],
    "complication": [
        "{main} có thể gây ra hậu quả gì",
        "Hậu quả của {main}",
        "{main} có thể ảnh hưởng xấu như thế nào",
        "Ảnh hưởng xấu của {main}"
    ],
    "riskfactor": [
        "{main} có những yếu tố nguy cơ nào",
        "Nguyên nhân làm tăng nguy cơ {main}",
        "Những yếu tố dẫn đến {main}",
        "Điều gì làm tăng khả năng bị {main}"
    ],
    "advice": [
        "{main} cầu chú ý điều gì",
        "Những điều cần lưu ý về {main}",
        "Lời khuyên khi gặp {main}",
        "{main} nên làm gì"
    ]
}


def detect_category(question):
    """Xác định loại câu hỏi dựa theo keyword"""
    q = question.lower()
    if "chi tiết về" in q: return "detail"
    if "gồm những loại nào" in q: return "subtopic"
    if "ảnh hưởng" in q or "triệu chứng" in q: return "symptom"
    if "nguyên nhân gây ra" in q or "nguyên nhân dẫn đến" in q or "nguyên nhân sinh ra" in q: return "cause"
    if "cách điều trị" in q or "giải pháp cho" in q: return "treatment"
    if "những ai thường bị" in q: return "population"
    if "biến chứng" in q: return "complication"
    if "phòng ngừa" in q: return "prevention"
    if "yếu tố nguy cơ" in q: return "riskfactor"
    if "hiệu quả" in q or "công dụng" in q or "hỗ trợ" in q or "ứng dụng" in q: return "application"
    if "lưu ý" in q: return "advice"
    return "definition"  # fallback


def paraphrase_from_template(question, answer, n=4):
    cat = detect_category(question)
    examples = "\n".join([f"- {t}" for t in TEMPLATES.get(cat, [])])
    prompt = f"""
Bạn là chuyên viên biên tập nội dung giáo dục bằng tiếng Việt.
Hãy trả lời *duy nhất* bằng JSON hợp lệ, không có ``` hoặc văn bản ngoài JSON.

Cấu trúc JSON:
{{
  "questions": ["...1", "...2", "...3", "...4"],
  "answer": "{answer}"
}}

Tạo {n} câu hỏi tương đương cho câu sau, dựa theo các mẫu:
{examples}

Câu hỏi gốc: {question}
"""

    try:
        res = client.chat.completions.create(
            model="qwen/qwen-2.5-72b-instruct",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.6,
        )
        text = res.choices[0].message.content
        data = safe_json_parse(text)
        return data["questions"]
    except Exception as e:
        print("⚠️ Parse error:", e)
        print("Raw:", res.choices[0].message.content)
        return []



# === main ===
input_path = "datasets/run1.csv"
output_path = "output/subtopic_qa_dataset_augmented.csv"

with open(input_path, encoding="utf-8") as fin, open(output_path, "a", newline="", encoding="utf-8") as fout:
    reader = csv.DictReader(fin)
    writer = csv.writer(fout)

    if fout.tell() == 0:
        writer.writerow(["question", "answer"])

    for row in reader:
        q, a = row["question"].strip(), row["answer"].strip()
        writer.writerow([q, a])
        fout.flush(); os.fsync(fout.fileno())

        paras = paraphrase_from_template(q, a)
        for pq in paras:
            writer.writerow([pq, a])
            fout.flush(); os.fsync(fout.fileno())
        print(f"✅ Done: {q}")
        time.sleep(1)

print(f"💾 Done! File lưu ở: {output_path}")
