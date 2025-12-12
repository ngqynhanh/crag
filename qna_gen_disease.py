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
def fetch_diseases(tx):
    q = "MATCH (s:Disease) RETURN s.name AS disease"
    return [r["disease"] for r in tx.run(q)]

def fetch_names(tx, name, rel, label, layer="Disease"):
    q = f"""
    MATCH (n:{layer} {{name:$name}})-[:{rel}]->(m:{label})
    RETURN m.name AS name
    LIMIT 50
    """
    return [r["name"] for r in tx.run(q, name=name)]

def fetch_context(tx, disease):
    q = """
    MATCH (s:Disease {name:$disease})-[:APPLIED_IN]->(c:Topic)
    RETURN c.name AS context
    """
    return [r["context"] for r in tx.run(q, disease=disease)]

# ======================================================
# Core generator function
# ======================================================
def gen_questions(topic, data_dict, ctx=None):
    qa_pairs = []
    prefix = f" trong {ctx}" if ctx else ""

    def add(q, a):
        qa_pairs.append((q, a))

    definitions = data_dict.get("definitions", [])
    details = data_dict.get("details", [])
    subdisease = data_dict.get("subdisease", [])
    symptoms = data_dict.get("symptoms", [])
    causes = data_dict.get("causes", [])
    treatments = data_dict.get("treatments", [])
    populations = data_dict.get("populations", [])
    complications = data_dict.get("complications", [])
    preventions = data_dict.get("preventions", [])
    riskfactors = data_dict.get("riskfactors", [])
    applications = data_dict.get("applications", [])
    advice = data_dict.get("advice", [])

    if definitions:
        add(f"{topic}{prefix} là gì?", "; ".join(definitions))
    if details:
        add(f"Chi tiết về {topic}{prefix} là gì?", "; ".join(details))
    if subdisease:
        add(f"{topic}{prefix} bao gồm những loại nào?", "; ".join(subdisease))
    if symptoms:
        add(f"Triệu chứng của {topic}{prefix} là gì?", "; ".join(symptoms))
    if causes:
        add(f"Nguyên nhân gây ra {topic}{prefix} là gì?", "; ".join(causes))
    if treatments:
        add(f"Cách điều trị {topic}{prefix} như thế nào?", "; ".join(treatments))
    if populations:
        add(f"Những ai thường bị {topic}{prefix}?", "; ".join(populations))
    if complications:
        add(f"Biến chứng của {topic}{prefix} là gì?", "; ".join(complications))
    if preventions:
        add(f"Làm thế nào để phòng ngừa {topic}{prefix}?", "; ".join(preventions))
    if riskfactors:
        add(f"Những yếu tố nguy cơ nào dẫn đến {topic}{prefix}?", "; ".join(riskfactors))
    if applications:
        add(f"Các ứng dụng của {topic}{prefix} là gì?", "; ".join(applications))
    if advice:
        add(f"Lưu ý về {topic}{prefix} là gì?", "; ".join(advice))

    return qa_pairs

# ======================================================
# Generate QA for Disease + Context only
# ======================================================
def generate_all(batch_size=5, pause=0.2):
    context_qa, disease_qa = [], []

    with driver.session() as session:
        diseases = session.execute_read(fetch_diseases)
        print(f"🧬 Tổng số Disease: {len(diseases)}")

        for i in range(0, len(diseases), batch_size):
            batch = diseases[i:i + batch_size]
            print(f"🔹 Batch {i//batch_size + 1} ({len(batch)} items)")

            for s in batch:
                try:
                    # fetch context
                    contexts = session.execute_read(fetch_context, s)

                    # fetch related data
                    data = {
                        "applications": session.execute_read(fetch_names, s, "HAS_APPLICATION", "Application"),
                        "advice": session.execute_read(fetch_names, s, "HAS_ADVICE", "Advice"),
                        "subdisease": session.execute_read(fetch_names, s, "HAS_SUBDISEASE", "SubDisease"),
                    }

                    # generate QA (Disease level)
                    if any(data.values()):
                        disease_qa.extend(gen_questions(s, data))

                    # generate QA (Context level)
                    if contexts:
                        for ctx in contexts:
                            context_qa.extend(gen_questions(s, data, ctx))

                except Exception as e:
                    print(f"⚠️ Lỗi Disease {s}: {e}")
                time.sleep(pause)

    print(f"✅ Hoàn tất: {len(context_qa)} context | {len(disease_qa)} disease")
    return context_qa, disease_qa

# ======================================================
# Run & Save
# ======================================================
context_qa, disease_qa = generate_all(batch_size=2)
os.makedirs("output", exist_ok=True)

def save_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["question", "answer"])
        writer.writerows(rows)
    print(f"💾 Saved {path} ({len(rows)} rows)")

save_csv("output/qa_disease_context.csv", context_qa)
save_csv("output/qa_disease.csv", disease_qa)
