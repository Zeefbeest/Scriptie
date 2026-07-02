import json
import math
from datetime import datetime

with open("data/solutions.json", encoding="utf-8") as f:
    raw = json.load(f)

filtered = [
    e for e in raw
    if e.get("year") in [2020, 2021]
    and e.get("day", 0) <= 15
    and e.get("language") == "Python"
]

with open("data/solutions_filtered.json", "w", encoding="utf-8") as f:
    json.dump(filtered, f, indent=4)

print(f"Filtered: {len(filtered)} solutions")

groups = {}
for e in filtered:
    key = (e["year"], e["day"])
    groups.setdefault(key, []).append(e)

solutions_positive = []
solutions_negative = []

for (year, day), entries in groups.items():
    sorted_entries = sorted(entries, key=lambda x: x.get("score", 0), reverse=True)
    cutoff = math.ceil(len(sorted_entries) * 0.25)
    solutions_positive.extend(
        e for e in sorted_entries[:cutoff] if e.get("score", 0) >= 3
    )
    for e in entries:
        if e.get("score", 0) > 2:
            continue
        try:
            date = datetime.fromisoformat(e["created_utc"].replace("Z", "+00:00")).date()
            if date.month == 12 and date.day == day:
                solutions_negative.append(e)
        except (ValueError, KeyError):
            continue

with open("data/solutions_positive.json", "w", encoding="utf-8") as f:
    json.dump(solutions_positive, f, indent=4)

with open("data/solutions_negative.json", "w", encoding="utf-8") as f:
    json.dump(solutions_negative, f, indent=4)

print(f"Positive: {len(solutions_positive)}, Negative: {len(solutions_negative)}")

with open("data/gold_standard.json", encoding="utf-8") as f:
    gold = json.load(f)

gold_permalinks = {g["permalink"] for g in gold}

def get_code(s):
    parts = [s.get("part1", ""), s.get("part2", "")]
    return "\n".join(p for p in parts if p.strip())

labeled = []
for s in solutions_positive:
    if s["permalink"] not in gold_permalinks:
        labeled.append({**s, "code": get_code(s), "ds_label": 1})
for s in solutions_negative:
    if s["permalink"] not in gold_permalinks:
        labeled.append({**s, "code": get_code(s), "ds_label": 0})

n_pos = sum(1 for s in labeled if s["ds_label"] == 1)
n_neg = sum(1 for s in labeled if s["ds_label"] == 0)
n_excluded = (len(solutions_positive) + len(solutions_negative)) - len(labeled)

print(f"Training set: {len(labeled)} ({n_pos} positive, {n_neg} negative)")
print(f"Excluded (gold overlap): {n_excluded}")

with open("data/labeled_data.json", "w", encoding="utf-8") as f:
    json.dump(labeled, f, ensure_ascii=False, indent=2)

print("Saved to data/labeled_data.json")
