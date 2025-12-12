import re
import pandas as pd
from collections import defaultdict

# -----------------------------
# 1. Load article_id data
# -----------------------------
articles_df = pd.read_csv("chunk_data.csv")  # columns: article_id, chunk_id, root_name, root_type, chunk_text

# -----------------------------
# 2. Load Neo4j query data
# -----------------------------
neo4j_file = "neo4j_final.txt"
with open(neo4j_file, "r", encoding="utf-8") as f:
    neo4j_lines = f.readlines()

# -----------------------------
# 3. Parse Neo4j relationships
# -----------------------------
pattern = re.compile(
    r"\(:([A-Za-z]+) \{name: ([^,]+), layer: [^\}]+\}\)-\[:HAS_([A-Z]+)\]->\(:([A-Za-z]+) \{name: ([^,]+), layer: [^\}]+\}\)"
)

# mapping root_name -> {layer -> list(target_name)}
mapping = defaultdict(lambda: defaultdict(list))
entity_types = dict()  # entity_name -> type (topic, subtopic, disease, subdisease)
all_entity_names = set()

for line in neo4j_lines:
    match = pattern.search(line)
    if match:
        root_type, root_name, relation, target_type, target_name = match.groups()
        mapping[root_name][relation.lower()].append(target_name)
        entity_types[root_name.strip()] = root_type.lower()
        all_entity_names.add(root_name.strip())

# -----------------------------
# 4. Map article_id cho entity_name theo substring match
# -----------------------------
final_map = []

for entity_name in all_entity_names:
    layers_dict = defaultdict(list)
    article_ids = set()
    entity_type = None

    for root_name, layer_targets in mapping.items():
        if entity_name in root_name:
            for layer, targets in layer_targets.items():
                layers_dict[layer].extend(targets)

            ids = articles_df.loc[
                articles_df['root_name'].str.contains(re.escape(root_name), case=False, na=False),
                'article_id'
            ].tolist()
            article_ids.update(ids)

            if not entity_type:
                entity_type = entity_types.get(root_name)

    layer_data = {layer: "; ".join(targets) for layer, targets in layers_dict.items()}

    final_map.append({
        "entity_name": entity_name,
        "entity_type": entity_type,
        "layers_targets": layer_data,
        "article_ids": list(article_ids)
    })

# -----------------------------
# 5. Convert to DataFrame và mở rộng layer columns
# -----------------------------
final_df = pd.DataFrame(final_map)

all_layers = set()
for ld in final_df['layers_targets']:
    all_layers.update(ld.keys())

for layer in all_layers:
    final_df[layer] = final_df['layers_targets'].apply(lambda x: x.get(layer, ""))

final_df = final_df.drop(columns=['layers_targets'])

# -----------------------------
# 6. Lọc chỉ disease / subdisease
# -----------------------------
filtered_df = final_df[final_df['entity_type'].isin(['disease', 'subdisease'])].copy()

# -----------------------------
# 7. Thêm context từ chunk_text (dựa theo tên entity)
# -----------------------------
def get_chunk_text(name):
    matches = articles_df.loc[
        articles_df['root_name'].str.contains(re.escape(name), case=False, na=False),
        'chunk_text'
    ]
    return " ".join(matches.tolist())[:2000] if not matches.empty else ""

filtered_df['chunk_text'] = filtered_df['entity_name'].apply(get_chunk_text)

# -----------------------------
# 8. Xuất CSV
# -----------------------------
filtered_df.to_csv("entity_disease_mapping.csv", index=False)
print("✅ Done! Output saved to entity_disease_mapping.csv")
print(f"Total disease/subdisease entities: {len(filtered_df)}")
