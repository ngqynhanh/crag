#!/usr/bin/env python
# coding: utf-8

# In[109]:


import os
import pandas as pd
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain.schema import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from openai import OpenAI
from dotenv import load_dotenv
import torch


# In[110]:


load_dotenv(".env")


# In[113]:


OPENROUTER_API_KEY = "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"
TAVILY_API_KEY = os.environ["TAVILY_API_KEY"]
MODEL    = "qwen/qwen-2.5-72b-instruct"


# In[114]:


print("openrouter_api_key:", OPENROUTER_API_KEY)


# In[ ]:


# import os
# import pandas as pd
# from langchain_community.vectorstores import Chroma
# from langchain_openai import OpenAIEmbeddings
# from langchain.schema import Document

# # 1️⃣ Đọc file CSV
# df = pd.read_csv("datasets/chunk_data.csv")

# # 2️⃣ Chuyển từng dòng thành Document
# docs = [
#     Document(
#         page_content=str(row["chunk_text"]),
#         metadata={
#             #article_id,chunk_id,root_name,root_type,
#             "article_id": str(row["article_id"]),
#             "chunk_id": str(row["chunk_id"]),
#             "root_name": str(row["root_name"]),
#             "root_type": str(row["root_type"]),
#         },
#     )
#     for _, row in df.iterrows()
# ]

# embedding = HuggingFaceEmbeddings(
#     model_name="intfloat/multilingual-e5-large",
#     model_kwargs={'device': 'cuda'}
# )

# vectorstore = Chroma.from_documents(
#     documents=docs,
#     collection_name="rag-chroma-e5",
#     embedding=embedding,
#     persist_directory="./chroma_db_e5"
# )
# # 5️⃣ Tạo retriever để query
# retriever = vectorstore.as_retriever()


# In[74]:


from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

embedding = HuggingFaceEmbeddings(
    model_name=r"D:/Documents/HuggingFace/models--intfloat--multilingual-e5-large/snapshots/0dc5580a448e4284468b8909bae50fa925907bc5",
    model_kwargs={'device': 'cuda'}
)

vectorstore = Chroma(
    persist_directory="./chroma_db_e5",
    collection_name="rag-chroma-e5",
    embedding_function=embedding
)
retriever = vectorstore.as_retriever()


# In[115]:


import os
from langchain import hub
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser


# --- Prompt ---
rag_prompt = hub.pull("rlm/rag-prompt")

# --- LLM qua OpenRouter ---
MODEL = "qwen/qwen-2.5-72b-instruct"  # hoặc "mistralai/mistral-medium", "anthropic/claude-3.5-sonnet", v.v.
rag_llm = ChatOpenAI(
    model_name=MODEL,
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
    temperature=0.2
)

# --- Chain ---
rag_chain = rag_prompt | rag_llm | StrOutputParser()

# --- Hàm nối nội dung từ retriever ---
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


# In[116]:


### Trình đánh giá tài liệu (Retrieval Evaluator)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.pydantic_v1 import BaseModel, Field
from langchain_openai import ChatOpenAI

# Mô hình dữ liệu
class RetrievalEvaluator(BaseModel):
    """Phân loại các tài liệu được truy xuất dựa trên mức độ liên quan của chúng với câu hỏi của người dùng."""
    binary_score: str = Field(
        description="Tài liệu có liên quan đến câu hỏi hay không, 'có' hoặc 'không'"
    )

# LLM với khả năng trả về cấu trúc
retrieval_evaluator_llm = ChatOpenAI(
    model_name=MODEL,
    openai_api_key=OPENROUTER_API_KEY,
    openai_api_base="https://openrouter.ai/api/v1",
    temperature=0.2
)
structured_llm_evaluator = retrieval_evaluator_llm.with_structured_output(RetrievalEvaluator)

# Prompt
system = """Bạn là một trình đánh giá tài liệu, chịu trách nhiệm kiểm tra mức độ liên quan của một tài liệu được truy xuất đối với câu hỏi của người dùng. \\n 
    Nếu tài liệu chứa từ khóa hoặc ý nghĩa ngữ nghĩa liên quan đến câu hỏi, đánh giá nó là 'có liên quan'. \\n
    Xuất kết quả nhị phân 'có' hoặc 'không' để chỉ ra tài liệu có liên quan hay không."""
    
retrieval_evaluator_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "Tài liệu được truy xuất: \\n\\n {document} \\n\\n Câu hỏi của người dùng: {question}"),
    ]
)

retrieval_grader = retrieval_evaluator_prompt | structured_llm_evaluator


# In[132]:


### Chuyển đổi câu hỏi (Question Re-writer)

# LLM
question_rewriter_llm = ChatOpenAI(
    model_name="qwen/qwen-2.5-72b-instruct",
    openai_api_key=OPENROUTER_API_KEY,
    openai_api_base="https://openrouter.ai/api/v1",
    temperature=0.2
)

# Prompt
system = """Bạn là một trình chuyển đổi câu hỏi, có nhiệm vụ biến đổi câu hỏi đầu vào thành phiên bản tốt hơn, tối ưu hóa \\n
    cho việc tìm kiếm trên web. Xem xét câu hỏi đầu vào và cố gắng suy luận về ý nghĩa / mục đích ngữ nghĩa bên trong."""

re_write_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        (
            "human",
            "Câu hỏi ban đầu: \\n\\n {question} \\n Hãy xây dựng một phiên bản câu hỏi cải thiện hơn.",
        ),
    ]
)

question_rewriter = re_write_prompt | question_rewriter_llm | StrOutputParser()


# In[133]:


from typing import List
from typing_extensions import TypedDict
class GraphState(TypedDict):
    """
    Represents the state of our graph.
    Attributes:
        question: question
        generation: LLM generation
        web_search: whether to add search
        documents: list of documents
    """
    question: str
    generation: str
    documents: List[str]


# In[134]:


from langchain.schema import Document
def retrieve(state):
    """
    Retrieve documents
    Args:
        state (dict): The current graph state
    Returns:
        state (dict): New key added to state, documents, that contains retrieved documents
    """
    print("---RETRIEVE---")
    question = state["question"]
    # Retrieval
    documents = retriever.get_relevant_documents(question)
    return {"documents": documents, "question": question}


# In[135]:


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


# In[136]:


def generate(state):
    
    """
    Generate answer
    Args:
        state (dict): The current graph state
    Returns:
        state (dict): New key added to state, generation, that contains LLM generation
    """
    print("---GENERATE---")
    question = state["question"]
    documents = state["documents"]
    # RAG generation

    generation = rag_chain.invoke({"context": format_docs(documents), "question": question})
    return {"documents": documents, "question": question, "generation": generation}


# In[137]:


def evaluate_documents(state):
    """
    Determines whether the retrieved documents are relevant to the question.
    Args:
        state (dict): The current graph state
    Returns:
        state (dict): Updates documents key with only filtered relevant documents
    """
    print("---CHECK DOCUMENT RELEVANCE TO QUESTION---")
    question = state["question"]
    documents = state["documents"]
    # Score each doc
    filtered_docs = []
    for d in documents:
        score = retrieval_grader.invoke(
            {"question": question, "document": d.page_content}
        )
        grade = score.binary_score
        if grade == "yes":
            print("---GRADE: DOCUMENT RELEVANT---")
            filtered_docs.append(d)
        else:
            print("---GRADE: DOCUMENT NOT RELEVANT---")
            continue
    if len(filtered_docs) / len(documents) <= 0.7:
        print("---THERE IS NO RELEVANT DOCUMENTS---")


# In[138]:


def transform_query(state):
    """
    Transform the query to produce a better question.
    Args:
        state (dict): The current graph state
    Returns:
        state (dict): Updates question key with a re-phrased question
    """
    print("---TRANSFORM QUERY---")
    question = state["question"]
    documents = state["documents"]
    # Re-write question
    better_question = question_rewriter.invoke({"question": question})
    return {"documents": documents, "question": better_question}


# In[139]:


def decide_to_generate(state):
    """
    Determines whether to generate an answer, or re-generate a question.
    Args:
        state (dict): The current graph state
    Returns:
        str: Binary decision for next node to call
    """
    print("---ASSESS GRADED DOCUMENTS---")
    state["question"]
    state["documents"]
    print("---DECISION: GENERATE---")
    return "generate"


# In[140]:


from langgraph.graph import END, StateGraph, START
workflow = StateGraph(GraphState)
# Define the nodes
workflow.add_node("retrieve", retrieve)  # retrieve
workflow.add_node("grade_documents", evaluate_documents)  # evaluate documents
workflow.add_node("generate", generate)  # generate
workflow.add_node("transform_query", transform_query)  # transform_query
# Build graph
workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "grade_documents")
workflow.add_conditional_edges(
    "grade_documents",
    decide_to_generate,
    {
        "transform_query": "transform_query",
        "generate": "generate",
    },
)
workflow.add_edge("transform_query", "generate")
workflow.add_edge("generate", END)
# Compile
app = workflow.compile()


# In[141]:


INPUT_FILE = "output/total_questions.csv"
OUTPUT_FILE = "output/crag_dataset.csv"


# In[128]:


import os
import pandas as pd
from tqdm import tqdm

def run_crag_on_file(input_path, output_path, app):
    # 🔧 Tạo thư mục output nếu chưa tồn tại
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    df = pd.read_csv(input_path)
    if "predicted_answer" not in df.columns:
        df["predicted_answer"] = ""

    for i, row in tqdm(df.iterrows(), total=len(df)):
        question = row["question"]
        inputs = {"question": question}
        output_text = ""

        for output in app.stream(inputs):
            for key, value in output.items():
                if isinstance(value, dict) and "generation" in value:
                    output_text = value["generation"]

        df.at[i, "predicted_answer"] = output_text

        # 📝 Ghi từng dòng ngay sau khi chạy xong
        df.iloc[[i]].to_csv(output_path, mode="a", header=not bool(i), index=False)

    print(f"✅ Done: {input_path} → {output_path}")


# In[142]:


from collections import defaultdict
import random


# In[150]:


from collections import defaultdict
import pandas as pd
import os
import time

def run_crag_single_safe(question, app, timeout=60):
    """
    Chạy CRAG cho 1 câu hỏi với cơ chế safe:
    - Log từng chunk
    - Giới hạn timeout
    - Skip nếu lỗi / treo
    """
    inputs = {"question": question}
    output_text = ""
    start_time = time.time()

    try:
        for output in app.stream(inputs):
            # Check timeout
            if time.time() - start_time > timeout:
                print(f"⏱ Timeout ({timeout}s) cho câu hỏi: {question[:50]}...")
                break

            # Log chunk để debug
            print("Chunk:", output)

            # Lấy generation cuối cùng
            for key, value in output.items():
                if isinstance(value, dict) and "generation" in value:
                    output_text = value["generation"]

    except Exception as e:
        print(f"⚠️ Lỗi khi chạy CRAG cho câu hỏi: {question[:50]}...: {e}")

    return output_text.strip()


def process_part(part_index, app, input_dir="splits", output_dir="output/crag", max_per_group=None):
    """
    Xử lý 1 phần dataset:
    - Gom nhóm theo golden_answer
    - Chạy generate safe cho từng câu hỏi
    - Lưu CSV từng câu hỏi, skip nếu treo hoặc lỗi
    - max_per_group: chỉ lấy 1-2 câu hỏi mỗi nhóm nếu muốn test nhanh
    """
    input_path = os.path.join(input_dir, f"dataset_part{part_index}.csv")
    output_path = os.path.join(output_dir, f"part_{part_index}_predicted.csv")

    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(input_path):
        print(f"⚠️ Bỏ qua vì không thấy file: {input_path}")
        return

    df = pd.read_csv(input_path)
    groups = defaultdict(list)

    # Gom nhóm theo golden_answer
    for _, row in df.iterrows():
        groups[row["golden_answer"]].append((row["question"], row.get("has_context", "")))

    # Xóa file output nếu đã tồn tại
    if os.path.exists(output_path):
        os.remove(output_path)

    print(f"🚀 Bắt đầu chạy CRAG cho {input_path} — tổng {len(groups)} nhóm câu hỏi")

    for answer, items in groups.items():
        if max_per_group:
            items = items[:max_per_group]  # test nhanh, hạn chế số câu
        for q, has_context in items:
            # Chạy generate safe
            output = run_crag_single_safe(q, app, timeout=60)

            # Lưu kết quả từng câu hỏi
            row = pd.DataFrame([{
                "question": q,
                "golden_answer": answer,
                "predicted_answer": output,
                "has_context": has_context
            }])
            row.to_csv(output_path, mode="a", header=not os.path.exists(output_path), index=False)
            print(f"✅ {q[:50]}... → xong")


# In[151]:


from datetime import datetime
start_time = datetime.now()
print("🏁 Bắt đầu pipeline CRAG...\n")

for part in range(1, 11):
    print(f"\n=== 🔹 Đang xử lý phần {part} ===")
    process_part(part, app)

print(f"\n✅ Hoàn tất toàn bộ sau {datetime.now() - start_time}")


# In[ ]:


import pandas as pd
import glob
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score

# Gộp tất cả output
files = sorted(glob.glob("outputs/part*_predicted.csv"))
df_all = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df_all.to_csv("crag_dataset_final.csv", index=False)
print(f"✅ Gộp xong: {len(df_all)} hàng")

# Tính metrics
y_true = df_all["golden_answer"].fillna("").astype(str)
y_pred = df_all["predicted_answer"].fillna("").astype(str)

# Nếu so sánh câu trả lời ngắn (string) => dùng strict match (hoặc fuzzy)
acc = (y_true == y_pred).mean()

print(f"🔹 Accuracy: {acc:.4f}")
# (hoặc dùng thêm các metric khác nếu bạn normalize text trước)

