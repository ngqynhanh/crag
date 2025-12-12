import csv

input_path = "output\\context_config.csv"
output_path = "output\\context_config_final.csv"

seen = set()
rows = []

with open(input_path, "r", encoding="utf-8-sig") as fin:  # dùng utf-8-sig để tránh BOM
    reader = csv.DictReader(fin)
    for i, row in enumerate(reader, start=1):
        q = (row.get("question") or "").strip()
        a = (row.get("answer") or "").strip()

        # bỏ qua dòng trống
        if not q or not a:
            print(f"⚠️ Bỏ qua dòng {i}: thiếu dữ liệu (question/answer trống).")
            continue

        key = (q, a)
        if key not in seen:
            seen.add(key)
            rows.append({"question": q, "answer": a})

# Ghi file mới
with open(output_path, "w", newline="", encoding="utf-8") as fout:
    writer = csv.DictWriter(fout, fieldnames=["question", "answer"])
    writer.writeheader()
    writer.writerows(rows)

print(f"✅ Đã loại bỏ trùng lặp và dòng lỗi, còn lại {len(rows)} dòng duy nhất.")
print(f"💾 File đã lưu: {output_path}")
