import numpy as np
import pandas as pd
from itertools import combinations
from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa

a = pd.read_csv("data/annotations_JW.csv", sep=",")
b = pd.read_csv("data/annotations_SB.csv", sep=",")
c = pd.read_csv("data/annotations_TB.csv", sep=",")

merged = (
    a.rename(columns={"label": "JW"})
    .merge(b.rename(columns={"label": "SB"}), on="fragment_id")
    .merge(c.rename(columns={"label": "TB"}), on="fragment_id")
)

for col in ["JW", "SB", "TB"]:
    merged[col] = (merged[col].str.strip() == "elegant").astype(int)

matrix = merged[["JW", "SB", "TB"]].values
table, _ = aggregate_raters(matrix, n_cat=2)
kappa = fleiss_kappa(table, method="fleiss")
print(f"Fleiss' kappa: {kappa:.3f}")

annotators = ["JW", "SB", "TB"]
for x, y in combinations(annotators, 2):
    print(f"% agreement {x} vs {y}: {(merged[x] == merged[y]).mean():.1%}")

overall = np.mean([(merged[x] == merged[y]).mean() for x, y in combinations(annotators, 2)])
print(f"Mean pairwise % agreement: {overall:.1%}")