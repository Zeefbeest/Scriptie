import pandas as pd
import numpy as np
from statsmodels.stats.inter_rater import fleiss_kappa, aggregate_raters
from itertools import combinations

# ── Load ───────────────────────────────────────────────────────────────────────
a = pd.read_csv("data/annotations_JW.csv", sep=",")
b = pd.read_csv("data/annotations_SB.csv", sep=",")
c = pd.read_csv("data/annotations_TB.csv", sep=",")

# ── Merge on fragment_id ───────────────────────────────────────────────────────
merged = a.rename(columns={"label": "JW"}) \
           .merge(b.rename(columns={"label": "SB"}), on="fragment_id") \
           .merge(c.rename(columns={"label": "TB"}), on="fragment_id")

# ── Binarise ───────────────────────────────────────────────────────────────────
for col in ["JW", "SB", "TB"]:
    merged[col] = (merged[col].str.strip() == "elegant").astype(int)

print("Annotation matrix:")
print(merged.to_string(index=False))
print(f"\nTotal fragments: {len(merged)}")
print(f"Elegant counts — JW: {merged['JW'].sum()}, SB: {merged['SB'].sum()}, TB: {merged['TB'].sum()}")

# ── Fleiss' kappa ──────────────────────────────────────────────────────────────
matrix = merged[["JW", "SB", "TB"]].values  # shape (26, 3)
table, _ = aggregate_raters(matrix, n_cat=2)
kappa = fleiss_kappa(table, method="fleiss")
print(f"\nFleiss' kappa: {kappa:.3f}")

# ── Pairwise percentage agreement ─────────────────────────────────────────────
annotators = ["JW", "SB", "TB"]
for x, y in combinations(annotators, 2):
    agree = (merged[x] == merged[y]).mean()
    print(f"% agreement {x} vs {y}: {agree:.1%}")

overall = np.mean([
    (merged[x] == merged[y]).mean()
    for x, y in combinations(annotators, 2)
])
print(f"Mean pairwise % agreement: {overall:.1%}")