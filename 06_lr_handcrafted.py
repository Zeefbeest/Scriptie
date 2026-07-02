import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

X_train = np.load("data/X_train.npy")
y_train = np.load("data/y_train.npy")
X_eval  = np.load("data/X_eval.npy")
y_eval  = np.load("data/y_eval.npy")

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(class_weight="balanced", max_iter=2000))
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid = GridSearchCV(
    pipeline, {"clf__C": [0.001, 0.01, 0.1, 1, 10, 100]},
    cv=cv, scoring="f1_macro", n_jobs=-1
)
grid.fit(X_train, y_train)

best = grid.best_estimator_
y_pred = best.predict(X_eval)
y_prob = best.predict_proba(X_eval)[:, 1]

print(f"Best C: {grid.best_params_['clf__C']}")
print(f"Macro F1: {f1_score(y_eval, y_pred, average='macro'):.3f}")
print(classification_report(y_eval, y_pred, target_names=["Non-elegant", "Elegant"]))

np.save("data/lr_handcrafted_pred.npy", y_pred)
np.save("data/lr_handcrafted_prob.npy", y_prob)
