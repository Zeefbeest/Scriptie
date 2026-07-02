import json, ast

with open("data/gold_standard.json", encoding="utf-8") as f:
    gold = json.load(f)

def can_parse(code):
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False

failed = [s for s in gold if not can_parse(s["code"])]
print(f"Failed: {len(failed)}")
for s in failed:
    print(f"\nYear {s['year']}, Day {s['day']}, Score {s['score']}, Elegant: {s['elegance']}")
    print(s["code"][:150])
    print("---")