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
def fetch_subtopics(tx):
    q = "MATCH (d:SubTopic) RETURN d.name AS subtopic"
    return [r["subtopic"] for r in tx.run(q)]

def fetch_names(tx, name, rel, label):
    q = f"""
    MATCH (d:SubTopic {{name:$name}})-[:{rel}]->(n:{label})
    RETURN n.name AS name
    LIMIT 50
    """
    return [r["name"] for r in tx.run(q, name=name)]

def fetch_context(tx, name):
    q = """
    MATCH (t:SubTopic {name:$name})-[:APPLIED_IN]->(c:Topic)
    RETURN c.name AS context
    """
    return [r["context"] for r in tx.run(q, name=name)]

# ======================================================
# Generate QA
# ======================================================
def generate_qa(batch_size=2, pause=0.2):
    normal_qa = []
    context_qa = []

    with driver.session() as session:
        subtopics = session.execute_read(fetch_subtopics)
        total = len(subtopics)
        print(f"🧬 Tổng số subtopic tìm thấy: {total}")

        for i in range(0, total, batch_size):
            batch = subtopics[i:i + batch_size]
            print(f"🔹 Xử lý batch {i//batch_size + 1} ({len(batch)} subtopic...)")

            for sb in batch:
                try:
                    # --- lấy context ---
                    contexts = session.execute_read(fetch_context, sb)

                    # --- lấy dữ liệu liên quan ---
                    data = {
                        "definitions": session.execute_read(fetch_names, sb, "HAS_DEFINITION", "Definition"),
                        "details": session.execute_read(fetch_names, sb, "HAS_DETAIL", "Detail"),
                        "subtopics": session.execute_read(fetch_names, sb, "HAS_SUBTOPIC", "SubTopic"),
                        "symptoms": session.execute_read(fetch_names, sb, "HAS_SYMPTOM", "Symptom"),
                        "causes": session.execute_read(fetch_names, sb, "HAS_CAUSE", "Cause"),
                        "treatments": session.execute_read(fetch_names, sb, "HAS_TREATMENT", "Treatment"),
                        "populations": session.execute_read(fetch_names, sb, "AFFECTS", "Population"),
                        "complications": session.execute_read(fetch_names, sb, "HAS_COMPLICATION", "Complication"),
                        "preventions": session.execute_read(fetch_names, sb, "HAS_PREVENTION", "Prevention"),
                        "riskfactors": session.execute_read(fetch_names, sb, "HAS_RISKFACTOR", "RiskFactor"),
                        "applications": session.execute_read(fetch_names, sb, "HAS_APPLICATION", "Application"),
                        "advice": session.execute_read(fetch_names, sb, "HAS_ADVICE", "Advice"),
                    }

                    if not any(data.values()):
                        continue

                    # --- sinh câu hỏi ---
                    def add_q(target_list, q, a):
                        target_list.append((q, a))

                    def gen_questions(target_list, ctx=None):
                        prefix = f" trong {ctx}" if ctx else ""

                        if data["definitions"]:
                            add_q(target_list, f"{sb}{prefix} là gì?", '; '.join(data["definitions"]))
                        if data["details"]:
                            add_q(target_list, f"Chi tiết về {sb}{prefix} là gì?", '; '.join(data["details"]))
                        if data["subtopics"]:
                            add_q(target_list, f"{sb}{prefix} bao gồm những dạng nào?", '; '.join(data["subtopics"]))
                        if data["symptoms"]:
                            add_q(target_list, f"Triệu chứng của {sb}{prefix} là gì?", '; '.join(data["symptoms"]))
                        if data["causes"]:
                            add_q(target_list, f"Nguyên nhân gây ra {sb}{prefix} là gì?", '; '.join(data["causes"]))
                        if data["treatments"]:
                            add_q(target_list, f"Giải pháp cho {sb}{prefix} là gì?", '; '.join(data["treatments"]))
                        if data["populations"]:
                            add_q(target_list, f"Những ai thường gặp {sb}{prefix}?", '; '.join(data["populations"]))
                        if data["complications"]:
                            add_q(target_list, f"Hậu quả của {sb}{prefix} là gì?", '; '.join(data["complications"]))
                        if data["preventions"]:
                            add_q(target_list, f"Làm thế nào để phòng ngừa {sb}{prefix}?", '; '.join(data["preventions"]))
                        if data["riskfactors"]:
                            add_q(target_list, f"Những yếu tố nguy cơ nào dẫn đến {sb}{prefix}?", '; '.join(data["riskfactors"]))
                        if data["applications"]:
                            add_q(target_list, f"Các công dụng của {sb}{prefix} là gì?", '; '.join(data["applications"]))
                        if data["advice"]:
                            add_q(target_list, f"Lưu ý về {sb}{prefix} là gì?", '; '.join(data["advice"]))

                    # --- sinh context và non-context ---
                    if contexts:
                        for ctx in contexts:
                            gen_questions(context_qa, ctx)
                    else:
                        gen_questions(normal_qa)

                except Exception as e:
                    if "MemoryPoolOutOfMemoryError" in str(e):
                        print(f"⚠️ Bỏ qua {sb} (Aura giới hạn 250 MB).")
                    else:
                        print(f"⚠️ Lỗi {sb}: {e}")
                time.sleep(pause)

    print(f"✅ Sinh {len(normal_qa)} câu hỏi thường và {len(context_qa)} câu hỏi có context.")
    return normal_qa, context_qa

# ======================================================
# Run & Save
# ======================================================
normal_qa, context_qa = generate_qa(batch_size=2)
os.makedirs("output", exist_ok=True)

def save_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["question", "answer"])
        writer.writerows(rows)
    print(f"💾 Saved {path} ({len(rows)} rows)")

save_csv("output/qa_dataset_subtopic.csv", normal_qa)
save_csv("output/qa_dataset_context_subtopic.csv", context_qa)
