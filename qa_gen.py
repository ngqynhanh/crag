import os
import json
import pandas as pd
from tqdm import tqdm
from langchain_openai import ChatOpenAI

# --- Load topics ---
df = pd.read_csv("chunk_data.csv")

# --- Model ---
llm = ChatOpenAI(
    model_name="qwen/qwen-2.5-72b-instruct",
    openai_api_key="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",
    openai_api_base="https://openrouter.ai/api/v1",
    temperature=0.2
)

# --- Prompts ---
QUESTION_PROMPT = """
Bạn là chuyên gia y khoa. Dựa trên chủ đề sau, hãy tạo {n} câu hỏi y học ngắn gọn, tự nhiên,
phù hợp với người đọc phổ thông. Mỗi câu hỏi nên có câu trả lời có thể tìm được trong đoạn văn dưới đây.

Chủ đề: {root_name}
Đoạn văn: {chunk_text}

Hãy trả về danh sách JSON dạng:
[
  {{
    "question": "string",
    "has_context": true
  }}
]
"""

NO_CONTEXT_PROMPT = """
Bạn là chuyên gia y khoa. Dựa trên chủ đề sau, hãy tạo {n} câu hỏi tổng quát, ngắn gọn, tự nhiên,
mà KHÔNG cần dùng thông tin trong đoạn văn. Câu hỏi nên mang tính khái quát, phù hợp tìm kiếm trên web.

Chủ đề: {root_name}

Trả về JSON dạng:
[
  {{
    "question": "string",
    "has_context": false
  }}
]
"""

# --- Helper ---
def safe_parse_json(text):
    """Parse JSON an toàn (nếu model trả dư text)."""
    try:
        return json.loads(text)
    except:
        start = text.find('[')
        end = text.rfind(']')
        if start != -1 and end != -1:
            try:
                return json.loads(text[start:end+1])
            except:
                return None
        return None


# --- Tạo file CSV rỗng ---
OUTPUT_FILE_1 = "qa_dataset_context.csv"
OUTPUT_FILE_2 = "qa_dataset_no_context.csv"
if not os.path.exists(OUTPUT_FILE_1):
    pd.DataFrame(columns=["question", "has_context"]).to_csv(OUTPUT_FILE_1, index=False)
if not os.path.exists(OUTPUT_FILE_2):
    pd.DataFrame(columns=["question", "has_context"]).to_csv(OUTPUT_FILE_2, index=False)


# --- Stream gen + save ---
for _, r in tqdm(df.iterrows(), total=len(df)):
    # --- Có context ---
    prompt = QUESTION_PROMPT.format(root_name=r.root_name, chunk_text=r.chunk_text, n=3)
    try:
        output = llm.invoke(prompt).content
        data = safe_parse_json(output)
        if data:
            df_out = pd.DataFrame([
                {
                    "question": item.get("question", ""),
                    "has_context": True
                } for item in data
            ])
            df_out.to_csv(OUTPUT_FILE_1, mode="a", index=False, header=False)
    except Exception as e:
        print(f"❌ Error context {r.root_name}: {e}")

    # --- Không context ---
    prompt2 = NO_CONTEXT_PROMPT.format(root_name=r.root_name, n=2)
    try:
        output2 = llm.invoke(prompt2).content
        data2 = safe_parse_json(output2)
        if data2:
            df_out2 = pd.DataFrame([
                {
                    "question": item.get("question", ""),
                    "has_context": False
                } for item in data2
            ])
            df_out2.to_csv(OUTPUT_FILE_2, mode="a", index=False, header=False)
    except Exception as e:
        print(f"❌ Error no-context {r.root_name}: {e}")

print(f"✅ Done! Kết quả đã được ghi liên tục vào {OUTPUT_FILE_1} và {OUTPUT_FILE_2}")
