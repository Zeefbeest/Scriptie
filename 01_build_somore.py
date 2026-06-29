import json

with open("data/solutions_positive.json", encoding="utf-8") as f:
    positives = json.load(f)

with open("data/solutions_negative.json", encoding="utf-8") as f:
    negatives = json.load(f)

with open("data/gold_standard.json", encoding="utf-8") as f:
    gold = json.load(f)

# ── Build gold permalink set for deduplication ─────────────────────────────────
gold_permalinks = {g["permalink"] for g in gold}

# ── Combine and label, excluding gold solutions ────────────────────────────────
def get_code(s):
    parts = [s.get("part1", ""), s.get("part2", "")]
    return "\n".join(p for p in parts if p.strip())

labeled = []

for s in positives:
    if s["permalink"] in gold_permalinks:
        continue
    labeled.append({**s, "code": get_code(s), "ds_label": 1})

for s in negatives:
    if s["permalink"] in gold_permalinks:
        continue
    labeled.append({**s, "code": get_code(s), "ds_label": 0})

n_pos = sum(1 for s in labeled if s["ds_label"] == 1)
n_neg = sum(1 for s in labeled if s["ds_label"] == 0)
n_excluded = (len(positives) + len(negatives)) - len(labeled)

print(f"Training set: {len(labeled)} solutions")
print(f"  Positive: {n_pos}")
print(f"  Negative: {n_neg}")
print(f"  Excluded (gold overlap): {n_excluded}")

# ── Save ───────────────────────────────────────────────────────────────────────
with open("data/labeled_data.json", "w", encoding="utf-8") as f:
    json.dump(labeled, f, ensure_ascii=False, indent=2)

print("\nSaved to data/labeled_data.json")