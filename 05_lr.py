import json

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold

with open("data/labeled_data.json", encoding="utf-8") as f:
    train_data = json.load(f)

with open("data/gold_standard.json", encoding="utf-8") as f:
    eval_data = json.load(f)

train_codes  = [s["code"] for s in train_data]
train_labels = [s["ds_label"] for s in train_data]
eval_codes   = [s["code"] for s in eval_data]
eval_labels  = [s["elegance"] for s in eval_data]

char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=50000, sublinear_tf=True)
token_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=50000, sublinear_tf=True)

X_train_lr = hstack([char_vec.fit_transform(train_codes), token_vec.fit_transform(train_codes)])
X_eval_lr  = hstack([char_vec.transform(eval_codes), token_vec.transform(eval_codes)])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
lr_grid = GridSearchCV(
    LogisticRegression(class_weight="balanced", max_iter=2000, solver="lbfgs"),
    {"C": [0.001, 0.01, 0.1, 1, 10]},
    cv=cv, scoring="f1_macro", n_jobs=-1
)
lr_grid.fit(X_train_lr, train_labels)

best_lr = lr_grid.best_estimator_
y_pred = best_lr.predict(X_eval_lr)
y_prob = best_lr.predict_proba(X_eval_lr)[:, 1]

print(f"Best C: {lr_grid.best_params_['C']}")
print(f"Macro F1: {f1_score(eval_labels, y_pred, average='macro'):.3f}")
print(classification_report(y_true=eval_labels, y_pred=y_pred, target_names=["Non-elegant", "Elegant"]))

np.save("data/lr_pred.npy", y_pred)
np.save("data/lr_prob.npy", y_prob)
print("Saved lr_pred.npy and lr_prob.npy")