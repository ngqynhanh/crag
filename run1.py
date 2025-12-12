import os
import random
import pandas as pd
from collections import defaultdict
from datetime import datetime
from crag2 import app

def run_crag_single(question, app):
    """Chạy CRAG cho 1 câu hỏi và trả về câu trả lời sinh ra."""
    inputs = {"question": question}
    output_text = ""

    try:
        for output in app.stream(inputs):
            for key, value in output.items():
                if isinstance(value, dict) and "generation" in value:
                    output_text = value["generation"]
    except Exception as e:
        print(f"⚠️ Lỗi khi chạy CRAG cho câu hỏi: {e}")
    return output_text.strip()


def process_part(part_index, app, input_dir="splits/data2", output_dir="output/crag"):
    """Xử lý 1 phần dataset (ví dụ: part1_1.csv)."""
    input_path = os.path.join(input_dir, f"dataset_part1_{part_index}.csv")
    output_path = os.path.join(output_dir, f"part2_{part_index}_predicted.csv")

    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(input_path):
        print(f"⚠️ Bỏ qua vì không thấy file: {input_path}")
        return

    df = pd.read_csv(input_path)
    groups = defaultdict(list)
    for _, row in df.iterrows():
        groups[row["answer"]].append(row["question"])

    # nếu file output đã tồn tại → xóa để tránh ghi chồng
    if os.path.exists(output_path):
        os.remove(output_path)

    print(f"🚀 Bắt đầu chạy CRAG cho {input_path} — tổng {len(groups)} nhóm câu hỏi")

    for answer, qs in groups.items():
        chosen_qs = random.sample(qs, min(len(qs), 2))
        for q in chosen_qs:
            output = run_crag_single(q, app)
            row = pd.DataFrame([{
                "question": q,
                "answer": answer,
                "predicted_answer": output
            }])
            row.to_csv(output_path, mode="a", header=not os.path.exists(output_path), index=False)
            print(f"✅ {q[:50]}... → xong")


def main():
    start_time = datetime.now()
    print("🏁 Bắt đầu pipeline CRAG...\n")

    for part in range(1, 11):
        print(f"\n=== 🔹 Đang xử lý phần {part} ===")
        process_part(part, app)

    print(f"\n✅ Hoàn tất toàn bộ sau {datetime.now() - start_time}")


if __name__ == "__main__":
    main()
