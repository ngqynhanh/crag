import pandas as pd
import math
import os

# === Config ===
input_file = "splits/dataset_part2.csv"
output_dir = "splits/data2"
num_parts = 10  # chia thành 10 phần

# === Load & prepare ===
df = pd.read_csv(input_file)
os.makedirs(output_dir, exist_ok=True)

chunk_size = math.ceil(len(df) / num_parts)

for i in range(num_parts):
    start = i * chunk_size
    end = start + chunk_size
    df_part = df.iloc[start:end]
    output_path = os.path.join(output_dir, f"dataset_part1_{i+1}.csv")
    df_part.to_csv(output_path, index=False)
    print(f"✅ Saved {output_path} ({len(df_part)} rows)")

print(f"🎯 Done. Split into {num_parts} files in '{output_dir}/'")
