import csv
from openai import OpenAI
from collections import defaultdict
import os, time
from dotenv import load_dotenv

# === CONFIG ===
load_dotenv(".env")
input_path = "datasets/run8.csv"
os.makedirs("output", exist_ok=True)
output_path = "output/new_questions.csv"

client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)


def generate_questions_for_group(questions, answer, n=3):
    joined_questions = "\n".join(f"- {q}" for q in questions)
    prompt = f"""
Các câu hỏi sau đều có cùng câu trả lời:
{joined_questions}

Câu trả lời là:
"{answer}"

Hãy viết thêm {n} câu hỏi mới (không trùng ý hoặc cấu trúc với các câu trên),
nhưng có cùng nghĩa và cùng câu trả lời đó.
Chỉ trả về câu hỏi, mỗi câu 1 dòng, không đánh số, không giải thích.
"""

    res = client.chat.completions.create(
        model="qwen/qwen-2.5-72b-instruct",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.38,
    )

    text = res.choices[0].message.content.strip()
    new_qs = [q.strip("-• \n") for q in text.split("\n") if q.strip()]
    return new_qs[:n]


# === MAIN ===
groups = defaultdict(list)

# 1️⃣ Gom nhóm theo answer
with open(input_path, encoding="utf-8") as fin:
    reader = csv.DictReader(fin)
    for row in reader:
        q = (row.get("question") or "").strip()
        a = (row.get("answer") or "").strip()
        if q and a:
            groups[a].append(q)

# 2️⃣ Chỉ generate mới, không ghi lại toàn bộ file
with open(output_path, "a", newline="", encoding="utf-8") as fout:
    writer = csv.writer(fout)
    if fout.tell() == 0:
        writer.writerow(["question", "answer"])

    for answer, questions in groups.items():
        try:
            new_qs = generate_questions_for_group(questions, answer, n=2)
            for nq in new_qs:
                writer.writerow([nq, answer])
            print(f"✅ {answer[:50]}... → +{len(new_qs)} câu hỏi mới")
        except Exception as e:
            print(f"⚠️ Lỗi nhóm '{answer[:50]}...': {e}")
        fout.flush()
        time.sleep(1)

print(f"💾 Hoàn tất! Các câu hỏi mới lưu tại: {output_path}")
