import ast
import json
from collections import Counter

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, pointbiserialr

with open("data/gold_standard.json", encoding="utf-8") as f:
    eval_data = json.load(f)

with open("data/feature_names.json") as f:
    feature_names = json.load(f)

X_eval   = np.load("data/X_eval.npy")
y_eval   = np.load("data/y_eval.npy")
svm_pred = np.load("data/svm_pred.npy")
svm_prob = np.load("data/svm_prob.npy")

with open("data/codebert_results.json") as f:
    cb = json.load(f)

def can_parse(code):
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False

parseable_idx       = [i for i, s in enumerate(eval_data) if can_parse(s["code"])]
parseable_solutions = [eval_data[i] for i in parseable_idx]
cb_pred             = np.array(cb["codebert_pred"])[parseable_idx]

X_df = pd.DataFrame(X_eval, columns=feature_names)
X_df["elegance"] = y_eval
X_df["svm_prob"] = svm_prob
X_df["svm_pred"] = svm_pred
X_df["cb_pred"]  = cb_pred

correct = (svm_pred == y_eval)
colors  = ["#2ca02c" if c else "#d62728" for c in correct]

fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(X_df["loc"], svm_prob, c=colors, alpha=0.5, edgecolors="none", s=30)
ax.set_ylim(0, 1)
ax.set_xlabel("Lines of code")
ax.set_ylabel("Predicted elegance probability (SVM)")
ax.set_title("Brevity vs predicted elegance — errors highlighted")
ax.legend(handles=[
    mpatches.Patch(color="#2ca02c", label="Correctly classified"),
    mpatches.Patch(color="#d62728", label="Misclassified"),
])
plt.tight_layout()
plt.savefig("outputs/figures/brevity_elegance.pdf", bbox_inches="tight")
plt.savefig("outputs/figures/brevity_elegance.png", dpi=150, bbox_inches="tight")
plt.show()

r, p = pointbiserialr(y_eval, X_df["loc"])
print(f"Point-biserial correlation (LOC vs elegance): r = {r:.3f}, p = {p:.4f}")
print(f"Mean LOC — Elegant: {X_df[X_df['elegance']==1]['loc'].mean():.1f}, "
      f"Non-elegant: {X_df[X_df['elegance']==0]['loc'].mean():.1f}")

idiom_cols = ["n_comprehensions", "n_builtins", "n_lambdas", "n_ternary", "itertools_use"]

print("\nMean feature values by class:")
print(X_df.groupby("elegance")[idiom_cols].mean().T.rename(
    columns={0: "Non-elegant", 1: "Elegant"}
).to_string())

print("\nMann-Whitney U tests:")
for col in idiom_cols:
    stat, p = mannwhitneyu(
        X_df[X_df["elegance"] == 1][col],
        X_df[X_df["elegance"] == 0][col],
        alternative="two-sided"
    )
    print(f"  {col:<22} U={stat:.0f}, p={p:.4f}{'  *' if p < 0.05 else ''}")

fp_idx      = [i for i in range(len(y_eval)) if svm_pred[i] == 1 and y_eval[i] == 0]
fn_idx      = [i for i in range(len(y_eval)) if svm_pred[i] == 0 and y_eval[i] == 1]
correct_idx = [i for i in range(len(y_eval)) if svm_pred[i] == y_eval[i]]

print(f"\nFalse positives: {len(fp_idx)}, False negatives: {len(fn_idx)}")
print(f"Mean LOC — FP: {X_df.iloc[fp_idx]['loc'].mean():.1f}, "
      f"FN: {X_df.iloc[fn_idx]['loc'].mean():.1f}, "
      f"Correct: {X_df.iloc[correct_idx]['loc'].mean():.1f}")

print("\nFalse positives by puzzle day:")
for (year, day), count in Counter(
    (parseable_solutions[i]["year"], parseable_solutions[i]["day"]) for i in fp_idx
).most_common(10):
    print(f"  {year} Day {day:>2}: {count}")

print("\nFalse negatives by puzzle day:")
for (year, day), count in Counter(
    (parseable_solutions[i]["year"], parseable_solutions[i]["day"]) for i in fn_idx
).most_common(10):
    print(f"  {year} Day {day:>2}: {count}")

disagree_idx = [i for i in range(len(y_eval)) if svm_pred[i] != cb_pred[i]]
svm_correct  = sum(1 for i in disagree_idx if svm_pred[i] == y_eval[i])
cb_correct   = sum(1 for i in disagree_idx if cb_pred[i]  == y_eval[i])
print(f"\nSVM vs CodeBERT disagreements: {len(disagree_idx)}")
print(f"  SVM correct: {svm_correct}/{len(disagree_idx)}, CodeBERT correct: {cb_correct}/{len(disagree_idx)}")

errors = [
    {
        "year":         parseable_solutions[i]["year"],
        "day":          parseable_solutions[i]["day"],
        "true":         int(y_eval[i]),
        "svm_pred":     int(svm_pred[i]),
        "cb_pred":      int(cb_pred[i]),
        "loc":          int(X_df.iloc[i]["loc"]),
        "code_snippet": parseable_solutions[i]["code"][:200],
    }
    for i in range(len(y_eval)) if svm_pred[i] != y_eval[i]
]

pd.DataFrame(errors).to_csv("outputs/results/error_analysis.csv", index=False)
print(f"Saved {len(errors)} SVM errors to outputs/results/error_analysis.csv")