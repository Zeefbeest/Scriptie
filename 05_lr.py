import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report
from scipy.sparse import hstack

# ── Load data ──────────────────────────────────────────────────────────────────
with open("data/labeled_data.json", encoding="utf-8") as f:
    train_data = json.load(f)

with open("data/gold_standard.json", encoding="utf-8") as f:
    eval_data = json.load(f)

train_codes  = [s["code"] for s in train_data]
train_labels = [s["ds_label"] for s in train_data]
eval_codes   = [s["code"] for s in eval_data]
eval_labels  = [s["elegance"] for s in eval_data]

print(f"Training: {len(train_codes)}, Eval: {len(eval_codes)}")

# ── TF-IDF features ────────────────────────────────────────────────────────────
# Character n-grams (2-5): capture spacing, indentation, operator style
char_vec = TfidfVectorizer(
    analyzer="char_wb", ngram_range=(2, 5),
    max_features=50000, sublinear_tf=True
)
# Token n-grams (1-2): capture keywords and identifier usage
token_vec = TfidfVectorizer(
    analyzer="word", ngram_range=(1, 2),
    max_features=50000, sublinear_tf=True
)

X_train_char  = char_vec.fit_transform(train_codes)
X_train_token = token_vec.fit_transform(train_codes)
X_train_lr    = hstack([X_train_char, X_train_token])

X_eval_char   = char_vec.transform(eval_codes)
X_eval_token  = token_vec.transform(eval_codes)
X_eval_lr     = hstack([X_eval_char, X_eval_token])

print(f"Feature matrix: {X_train_lr.shape}")

# ── Grid search ────────────────────────────────────────────────────────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

lr_grid = GridSearchCV(
    LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        solver="lbfgs"
    ),
    {"C": [0.001, 0.01, 0.1, 1, 10]},
    cv=cv, scoring="f1_macro", n_jobs=-1, verbose=1
)
lr_grid.fit(X_train_lr, train_labels)

print(f"\nBest C: {lr_grid.best_params_['C']}")
print(f"Best CV macro F1: {lr_grid.best_score_:.3f}")
best_lr = lr_grid.best_estimator_

# ── Evaluate ───────────────────────────────────────────────────────────────────
y_pred = best_lr.predict(X_eval_lr)
y_prob = best_lr.predict_proba(X_eval_lr)[:, 1]

print(f"\n── LR Results ────────────────────────────────")
print(f"Accuracy: {accuracy_score(eval_labels, y_pred):.3f}")
print(f"Macro F1: {f1_score(eval_labels, y_pred, average='macro'):.3f}")
print(f"AUC:      {roc_auc_score(eval_labels, y_prob):.3f}")
print(f"\nClassification report:")
print(classification_report(y_pred=y_pred, y_true=eval_labels,
                             target_names=["Non-elegant", "Elegant"]))

# ── Top tokens per class ───────────────────────────────────────────────────────
feature_names = (
    char_vec.get_feature_names_out().tolist() +
    token_vec.get_feature_names_out().tolist()
)
coefs = best_lr.coef_[0]

top_elegant_idx    = np.argsort(coefs)[::-1][:15]
top_inelegant_idx  = np.argsort(coefs)[:15]

print("\nTop tokens → Elegant:")
for i in top_elegant_idx:
    print(f"  {feature_names[i]!r:<30} {coefs[i]:.3f}")

print("\nTop tokens → Non-elegant:")
for i in top_inelegant_idx:
    print(f"  {feature_names[i]!r:<30} {coefs[i]:.3f}")

# ── Save predictions for 07_evaluate.py ───────────────────────────────────────
np.save("data/lr_pred.npy", y_pred)
np.save("data/lr_prob.npy", y_prob)
print("\nSaved lr_pred.npy and lr_prob.npy")