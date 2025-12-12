import pandas as pd

# --- Cấu hình ---
articles_file = "unmatched_articles.csv"
entities_file = "topics.txt"  # mỗi dòng 1 entity name
output_file = "unmatched.csv"

# --- Đọc file ---
articles = pd.read_csv(articles_file, header=0)

# Nếu file chỉ có 1 cột không có header, thêm header "root_name"
if "root_name" not in articles.columns:
    articles.columns = ["root_name"]

with open(entities_file, "r", encoding="utf-8") as f:
    entities = [line.strip() for line in f if line.strip()]

# --- Chuẩn hóa chữ để so sánh không phân biệt hoa/thường ---
def normalize(text):
    return text.lower().strip()

entities_norm = set(normalize(e) for e in entities)

# --- Lọc ra những dòng không trùng ---
unmatched = articles[~articles["root_name"].apply(lambda x: normalize(str(x)) in entities_norm)]

# --- Xuất kết quả ---
if not unmatched.empty:
    unmatched.to_csv(output_file, index=False, encoding="utf-8-sig")
    print(f"✅ Đã xuất {len(unmatched)} dòng không khớp entity vào: {output_file}")
else:
    print("✅ Tất cả root_name đều có trong danh sách entity.")
