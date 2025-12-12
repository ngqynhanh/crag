import csv, os, json, re, time
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv(".env")

input_file = "datasets/run.csv"
os.makedirs("output", exist_ok=True)
output_path = "output/context_non_final.csv"
# ======================================================
# 0️⃣ Setup client
# ======================================================
client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)

# ======================================================
# Clean text
# ======================================================
def clean_text(text):
    text = re.sub(r"^```(?:json)?", "", text.strip(), flags=re.IGNORECASE).strip()
    text = re.sub(r"```$", "", text).strip()
    return text.strip('"').strip("'").strip()

def beautify_answer(text, use_bullet=True):
    text = text.strip()
    parts = [p.strip().capitalize() for p in re.split(r';\s*', text)]
    if use_bullet:
        return "\n".join([f"• {p}" for p in parts])
    else:
        return "\n".join(parts)

# ======================================================
# 1️⃣ Đọc file CSV gốc
# ======================================================

with open(input_file, encoding="utf-8") as f:
    reader = csv.DictReader(f)
    rows = list(reader)

print(f"📂 Đã đọc {len(rows)} dòng từ {input_file}")

# ======================================================
# 2️⃣ Gom các dòng có cùng answer liên tiếp
# ======================================================
groups = []
current_group = [rows[0]]

for i in range(1, len(rows)):
    if rows[i]["answer"].strip() == rows[i - 1]["answer"].strip():
        current_group.append(rows[i])
    else:
        groups.append(current_group)
        current_group = [rows[i]]
groups.append(current_group)

print(f"🔹 Tìm thấy {len(groups)} nhóm liên tiếp có cùng answer.")

# ======================================================
# 3️⃣ Ghi ra file ngay khi paraphrase xong
# ======================================================


with open(output_path, "a", newline="", encoding="utf-8") as fout:
    writer = csv.writer(fout)
    if fout.tell() == 0:
        writer.writerow(["question", "answer"])

    for i, group in enumerate(groups, start=1):
        ans = group[0]["answer"].strip()
        question = group[0]["question"].strip()

        prompt = f"""Bạn là một bác sĩ khoa phụ sản đã làm việc trong ngành 10 năm và có kĩ năng chuyên môn cao. Bạn được bệnh nhân hỏi câu hỏi như sau: {question} Dựa vào câu trả lời sau, hãy viết lại bằng tiếng Việt, tự nhiên và rõ ràng hơn, giữ nguyên nghĩa:
        ---
        {ans}
        ---
        Chỉ trả về duy nhất một câu viết lại, không cần JSON, không cần giải thích. Nên dựa vào câu hỏi để viết lại câu trả lời cho phù hợp ngữ cảnh hơn. Ở các câu có dấu ";" hãy chỉnh sửa để câu trả lời trôi chảy, tự nhiên hơn.
        """

        try:
            res = client.chat.completions.create(
                model="qwen/qwen-2.5-72b-instruct",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.6,
            )

            new_ans = clean_text(res.choices[0].message.content.strip())

        except Exception as e:
            print(f"⚠️ Lỗi paraphrase ở nhóm #{i}: {e}")
            new_ans = beautify_answer(new_ans, use_bullet=True)

        print(f"✅ Nhóm #{i}: {ans[:50]}... → {new_ans[:50]}")

        for row in group:
            q = row["question"].strip()
            writer.writerow([q, new_ans])
            fout.flush()
            os.fsync(fout.fileno())
            print(f"   ↳ Ghi xong: {q}")

        time.sleep(1)  # nghỉ 1s để tránh rate limit

print(f"💾 Done! File lưu ở: {output_path}")
