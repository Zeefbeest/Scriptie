import json
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
from sklearn.metrics import classification_report, f1_score

with open("data/gold_standard.json", encoding="utf-8") as f:
    gold = json.load(f)

with open("data/solutions_filtered.json", encoding="utf-8") as f:
    all_filtered = json.load(f)

groups = defaultdict(list)
for s in all_filtered:
    groups[(s["year"], s["day"])].append(s["score"])

thresholds = {k: np.percentile(v, 75) for k, v in groups.items()}

def parse_utc(ts):
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))

def puzzle_release(year, day):
    return datetime(year, 12, day, 5, 0, 0, tzinfo=timezone.utc)

def heuristic_label(s):
    score = s["score"]
    key   = (s["year"], s["day"])
    if key not in thresholds:
        return None
    threshold = thresholds[key]
    try:
        within_24h = (parse_utc(s["created_utc"]) - puzzle_release(s["year"], s["day"])).total_seconds() <= 86400
    except Exception:
        within_24h = False
    positive = score >= threshold and score >= 3
    negative = score <= 2 and within_24h
    if positive and not negative:
        return 1
    elif negative and not positive:
        return 0
    return None

heuristic_labels, human_labels, ambiguous_count = [], [], 0
for g in gold:
    h = heuristic_label(g)
    if h is None:
        ambiguous_count += 1
    else:
        heuristic_labels.append(h)
        human_labels.append(g["elegance"])

print(f"Gold standard solutions: {len(gold)}")
print(f"Heuristic label assignable: {len(heuristic_labels)}")
print(f"Ambiguous (heuristic abstains): {ambiguous_count}")
print(f"Macro F1: {f1_score(human_labels, heuristic_labels, average='macro'):.3f}")
print(classification_report(human_labels, heuristic_labels, target_names=["Non-elegant", "Elegant"]))