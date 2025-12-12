import pandas as pd

# Đọc 2 file
df1 = pd.read_csv("output/context_config.csv")
df2 = pd.read_csv("output/context_non_final_final.csv")

# Gán cột has_context: 0 cho df1, 1 cho df2
df1["has_context"] = 0
df2["has_context"] = 1

# Gộp lại và loại bỏ trùng
df_merged = pd.concat([df1, df2]).drop_duplicates().reset_index(drop=True)

# Xuất ra file
df_merged.to_csv("output/total_questions_answers.csv", index=False)

print("✅ Done! File đã lưu tại output/total_questions.csv")
