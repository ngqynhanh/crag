import re

def beautify_answer(text, use_bullet=True):
    text = text.strip()
    parts = [p.strip().capitalize() for p in re.split(r';\s*', text)]
    if use_bullet:
        return "\n".join([f"• {p}" for p in parts])
    else:
        return "\n".join(parts)
    
input_file = "datasets/text.csv"
output_path = "output/text_beautified.csv"

with open(input_file, "r", encoding="utf-8") as fin, open(output_path, "w", encoding="utf-8") as fout:
    for line in fin:
        question, answer = line.strip().split(",", 1)
        new_answer = beautify_answer(answer)
        fout.write(f"{question},{new_answer}\n")
        print("Completed:", question)
    
print(f"💾 Saved beautified answers to {output_path}")