import os, csv, time
from neo4j import GraphDatabase
from dotenv import load_dotenv

# ======================================================
# Load ENV
# ======================================================
load_dotenv(".env")
NEO4J_URI      = os.getenv("NEO4J_URI")
NEO4J_USER     = os.getenv("NEO4J_USER")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

# ======================================================
# Helper functions
# ======================================================
def fetch_topic(tx):
    q = "MATCH (d:Topic) RETURN d.name AS topic"
    return [r["topic"] for r in tx.run(q)]

def fetch_names(tx, topic, rel, label):
    # LIMIT 50 để Aura không bị tràn bộ nhớ
    q = f"""
    MATCH (d:Topic {{name:$topic}})-[:{rel}]->(n:{label})
    RETURN n.name AS name
    LIMIT 50
    """
    return [r["name"] for r in tx.run(q, topic=topic)]

# ======================================================
# Generate QA
# ======================================================
def generate_qa(batch_size=2, pause=0.2):
    questions = []
    with driver.session() as session:
        topic = session.execute_read(fetch_topic)
        total = len(topic)
        print(f"🧬 Tổng số bệnh tìm thấy: {total}")

        for i in range(0, total, batch_size):
            batch = topic[i:i + batch_size]
            print(f"🔹 Xử lý batch {i//batch_size + 1} ({len(batch)} topic...)")

            for d in batch:
                try:
                    # --- lấy dữ liệu từng layer ---
                    subtopic  = session.execute_read(fetch_names, d, "HAS_SUBTOPIC", "SubTopic")
                    symptoms     = session.execute_read(fetch_names, d, "HAS_SYMPTOM", "Symptom")
                    causes       = session.execute_read(fetch_names, d, "HAS_CAUSE", "Cause")
                    treatments   = session.execute_read(fetch_names, d, "HAS_TREATMENT", "Treatment")
                    populations  = session.execute_read(fetch_names, d, "AFFECTS", "Population")
                    definitions  = session.execute_read(fetch_names, d, "HAS_DEFINITION", "Definition")  # ✅ sửa đúng
                    details      = session.execute_read(fetch_names, d, "HAS_DETAIL", "Detail")
                    complications= session.execute_read(fetch_names, d, "HAS_COMPLICATION", "Complication")
                    preventions  = session.execute_read(fetch_names, d, "HAS_PREVENTION", "Prevention")
                    riskfactors  = session.execute_read(fetch_names, d, "HAS_RISKFACTOR", "RiskFactor")
                    applications  = session.execute_read(fetch_names, d, "HAS_APPLICATION", "Application")

                    if not any([subtopic, symptoms, causes, treatments, populations,
                                definitions, details, complications, preventions, riskfactors, applications]):
                        continue  # bỏ qua bệnh không có dữ liệu

                    # --- sinh câu hỏi ---
                    if definitions:
                        questions.append((f"{d} là gì?", '; '.join(definitions)))
                    if details:
                        questions.append((f"Chi tiết về {d} là gì?", '; '.join(details)))
                    if subtopic:
                        questions.append((f"{d} bao gồm những thể nào?", '; '.join(subtopic)))
                    if symptoms:
                        questions.append((f"Triệu chứng của {d} là gì?", '; '.join(symptoms)))
                    if causes:
                        questions.append((f"Nguyên nhân gây ra {d} là gì?", '; '.join(causes)))
                    if treatments:
                        questions.append((f"Cách điều trị {d} như thế nào?", '; '.join(treatments)))
                    if populations:
                        questions.append((f"Những ai thường bị {d}?", '; '.join(populations)))
                    if complications:
                        questions.append((f"Biến chứng của {d} là gì?", '; '.join(complications)))
                    if preventions:
                        questions.append((f"Làm thế nào để phòng ngừa {d}?", '; '.join(preventions)))
                    if riskfactors:
                        questions.append((f"Những yếu tố nguy cơ nào dẫn đến {d}?", '; '.join(riskfactors)))
                    if applications:
                        questions.append((f"Các ứng dụng của {d} là gì?", '; '.join(applications)))

                except Exception as e:
                    if "MemoryPoolOutOfMemoryError" in str(e):
                        print(f"⚠️ Bỏ qua {d} (Aura giới hạn 250 MB).")
                    else:
                        print(f"⚠️ Lỗi {d}: {e}")
                time.sleep(pause)
    print(f"✅ Đã sinh {len(questions)} câu hỏi.")
    return questions

# ======================================================
# Run & Save
# ======================================================
qa_pairs = generate_qa(batch_size=2)
os.makedirs("output", exist_ok=True)
output_path = "output/qa_dataset.csv"

with open(output_path, "a", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["question", "answer"])
    writer.writerows(qa_pairs)

print(f"💾 Lưu thành công: {output_path}")