import json
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report
from sklearn.inspection import permutation_importance
from sklearn.svm import SVC
import matplotlib.pyplot as plt

# ── Load data ──────────────────────────────────────────────────────────────────
X_train = np.load("data/X_train.npy")
y_train = np.load("data/y_train.npy")
X_eval  = np.load("data/X_eval.npy")
y_eval  = np.load("data/y_eval.npy")

with open("data/feature_names.json") as f:
    feature_names = json.load(f)

print(f"Training: {X_train.shape}, Eval: {X_eval.shape}")
print(f"Training class balance: {y_train.sum()}/{len(y_train)} positive")

# ── Pipeline ───────────────────────────────────────────────────────────────────
svm_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", SVC(
        kernel="linear",
        class_weight="balanced",
        probability=True,
        max_iter=5000
    ))
])


# ── Grid search ────────────────────────────────────────────────────────────────
param_grid = {"clf__C": [0.001, 0.01, 0.1, 1, 10, 100]}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid = GridSearchCV(
    svm_pipeline, param_grid,
    cv=cv, scoring="f1_macro", n_jobs=-1, verbose=1
)
grid.fit(X_train, y_train)

print(f"\nBest C: {grid.best_params_['clf__C']}")
print(f"Best CV macro F1: {grid.best_score_:.3f}")
best_svm = grid.best_estimator_

# ── Evaluate ───────────────────────────────────────────────────────────────────
y_pred = best_svm.predict(X_eval)
y_prob = best_svm.predict_proba(X_eval)[:, 1]

acc = accuracy_score(y_eval, y_pred)
f1  = f1_score(y_eval, y_pred, average="macro")
auc = roc_auc_score(y_eval, y_prob)

print(f"\n── SVM Results ───────────────────────────────")
print(f"Accuracy: {acc:.3f}")
print(f"Macro F1: {f1:.3f}")
print(f"AUC:      {auc:.3f}")
print(f"\nClassification report:")
print(classification_report(y_eval, y_pred, target_names=["Non-elegant", "Elegant"]))

# ── Permutation importance ─────────────────────────────────────────────────────
print("Computing permutation importance (this takes ~30 seconds)...")
result = permutation_importance(
    best_svm, X_eval, y_eval,
    n_repeats=30, random_state=42, scoring="f1_macro"
)

importances = result.importances_mean
sorted_idx  = np.argsort(importances)[::-1]

print("\nFeature importance (permutation):")
for i in sorted_idx:
    print(f"  {feature_names[i]:<25} {importances[i]:.4f} ± {result.importances_std[i]:.4f}")

# ── Plot ───────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(
    [feature_names[i] for i in sorted_idx[::-1]],
    [importances[i]   for i in sorted_idx[::-1]],
    xerr=[result.importances_std[i] for i in sorted_idx[::-1]],
    align="center", color="steelblue", ecolor="gray", capsize=3
)
ax.set_xlabel("Mean decrease in macro F1")
ax.set_title("Feature importance — LinearSVM (permutation, n=30)")
plt.tight_layout()
plt.savefig("outputs/figures/feature_importance.pdf", bbox_inches="tight")
plt.savefig("outputs/figures/feature_importance.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved feature_importance.pdf/.png")

# ── Save predictions for 07_evaluate.py ───────────────────────────────────────
np.save("data/svm_pred.npy", y_pred)
np.save("data/svm_prob.npy", y_prob)
print("Saved svm_pred.npy and svm_prob.npy")