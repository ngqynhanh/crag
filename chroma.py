import os
import numpy as np
import pandas as pd
from langchain_community.vectorstores import Chroma
from langchain.schema import Document
from huggingface_hub import InferenceClient
from dotenv import load_dotenv

load_dotenv()

# --- 1️⃣ Tạo client ---
client = InferenceClient(
    provider="hf-inference",
    api_key=os.environ["HF_TOKEN"],
)

# --- 2️⃣ Custom class dùng API để lấy embedding ---
class HFAPIEmbeddings:
    def __init__(self, model_name="google/embeddinggemma-300m"):
        self.model = model_name
        self.client = client

    def embed_documents(self, texts):
        """Trả về list[np.ndarray] cho mỗi văn bản"""
        vectors = []
        for text in texts:
            response = self.client.feature_extraction(
                text, model=self.model
            )
            # response là list float
            vectors.append(np.array(response, dtype=float))
        return vectors

    def embed_query(self, text):
        """Trả về vector cho truy vấn"""
        response = self.client.feature_extraction(text, model=self.model)
        return np.array(response, dtype=float)

# --- 3️⃣ Đọc dữ liệu ---
df = pd.read_csv("datasets/chunk_data.csv")

docs = [
    Document(
        page_content=str(row["chunk_text"]),
        metadata={
            "article_id": str(row["article_id"]),
            "chunk_id": str(row["chunk_id"]),
            "root_name": str(row["root_name"]),
            "root_type": str(row["root_type"]),
        },
    )
    for _, row in df.iterrows()
]

# --- 4️⃣ Dùng custom embedding với Chroma ---
embedding = HFAPIEmbeddings("google/embeddinggemma-300m")

vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embedding,
    persist_directory="chroma_hf_api",
    collection_name="crag_hf_api",
)

vectorstore.persist()
print("✅ CRAG + HuggingFace API embedding đã được lưu thành công!")
