import csv
from collections import defaultdict

input_path = "output/context_finish.csv"

groups = defaultdict(list)

with open(input_path, encoding="utf-8-sig") as f:  # dùng utf-8-sig để tránh BOM
    reader = csv.DictReader(f)
    for i, row in enumerate(reader, start=1):
        q = (row.get("question") or "").strip()
        a = (row.get("answer") or "").strip()

        # Bỏ qua dòng thiếu dữ liệu
        if not q or not a:
            print(f"⚠️ Bỏ qua dòng {i}: thiếu dữ liệu.")
            continue

        groups[a].append(q)

count = 0
for answer, questions in groups.items():
    if len(questions) < 8:
        count += 1
        print(f"{count}. {questions[:]}  ({len(questions)} câu hỏi)")

print(f"\n✅ Tổng số nhóm có < 8 câu hỏi: {count}")
