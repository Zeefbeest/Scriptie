import ast
import csv
import json
from itertools import combinations

import numpy as np
from sklearn.metrics import classification_report, f1_score

with open("data/gold_standard.json", encoding="utf-8") as f:
    eval_data = json.load(f)

y_eval_full = np.array([s["elegance"] for s in eval_data])

def can_parse(code):
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False

parseable_idx = [i for i, s in enumerate(eval_data) if can_parse(s["code"])]
y_eval_197 = y_eval_full[parseable_idx]

svm_pred   = np.load("data/svm_pred.npy")
svm_prob   = np.load("data/svm_prob.npy")
lr_hc_pred = np.load("data/lr_handcrafted_pred.npy")
lr_hc_prob = np.load("data/lr_handcrafted_prob.npy")

lr_bow_pred = np.load("data/lr_pred.npy")[parseable_idx]
lr_bow_prob = np.load("data/lr_prob.npy")[parseable_idx]

with open("data/codebert_results.json") as f:
    cb = json.load(f)
cb_pred = np.array(cb["codebert_pred"])[parseable_idx]
cb_prob = np.array(cb["codebert_prob"])[parseable_idx]

assert len(svm_pred) == len(lr_hc_pred) == len(lr_bow_pred) == len(cb_pred) == len(y_eval_197)

majority_pred = np.ones(len(y_eval_197), dtype=int) * int(np.bincount(y_eval_197).argmax())
majority_prob = np.full(len(y_eval_197), 0.5)

models = {
    "Majority baseline":          (majority_pred, majority_prob),
    "LR — handcrafted features":  (lr_hc_pred,   lr_hc_prob),
    "SVM — handcrafted features": (svm_pred,      svm_prob),
    "LR — BoW (TF-IDF)":          (lr_bow_pred,   lr_bow_prob),
    "CodeBERT":                   (cb_pred,        cb_prob),
}

print(f"\n{'Model':<32} {'Macro F1':>10}")
print("─" * 44)
for name, (preds, _) in models.items():
    print(f"{name:<32} {f1_score(y_eval_197, preds, average='macro'):>10.3f}")

print()
for name, (preds, _) in models.items():
    print(f"\n{name}:")
    print(classification_report(y_eval_197, preds, target_names=["Non-elegant", "Elegant"], zero_division=0))

def approx_rand_test(y_true, preds_a, preds_b, n_iters=10000, seed=42):
    rng = np.random.default_rng(seed)
    observed = abs(f1_score(y_true, preds_a, average="macro") - f1_score(y_true, preds_b, average="macro"))
    count = sum(
        abs(
            f1_score(y_true, np.where(swap := rng.integers(0, 2, size=len(y_true)).astype(bool), preds_b, preds_a), average="macro") -
            f1_score(y_true, np.where(swap, preds_a, preds_b), average="macro")
        ) >= observed
        for _ in range(n_iters)
    )
    return count / n_iters

print("\nVs. majority baseline:")
for name, (preds, _) in list(models.items())[1:]:
    p = approx_rand_test(y_eval_197, preds, majority_pred)
    print(f"  {name:<32} p = {p:.4f}{'  *' if p < 0.05 else ''}")

model_items = [(k, v) for k, v in models.items() if k != "Majority baseline"]
print("\nBetween models:")
for (name_a, (preds_a, _)), (name_b, (preds_b, _)) in combinations(model_items, 2):
    p = approx_rand_test(y_eval_197, preds_a, preds_b)
    print(f"  {name_a:<32} vs {name_b:<32} p = {p:.4f}{'  *' if p < 0.05 else ''}")

with open("outputs/results/results_summary.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Model", "Macro F1"])
    for name, (preds, _) in models.items():
        writer.writerow([name, f"{f1_score(y_eval_197, preds, average='macro'):.3f}"])

print("\nSaved results_summary.csv")