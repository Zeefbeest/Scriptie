import json
import ast
import numpy as np
import pandas as pd
import radon.complexity as radon_cc
import radon.metrics as radon_m

# ── Load data ──────────────────────────────────────────────────────────────────
with open("data/labeled_data.json", encoding="utf-8") as f:
    train_data = json.load(f)

with open("data/gold_standard.json", encoding="utf-8") as f:
    eval_data = json.load(f)

print(f"Training solutions: {len(train_data)}")
print(f"Eval solutions: {len(eval_data)}")

# ── Feature extraction ─────────────────────────────────────────────────────────
BUILTINS = {
    "zip", "map", "filter", "enumerate", "sorted", "sum",
    "min", "max", "any", "all", "len", "range", "reversed",
    "list", "set", "dict", "tuple"
}

def extract_features(code: str) -> dict | None:
    if not code.strip():
        return None
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None

    features = {}

    # Lines of code (non-blank, non-comment)
    lines = [
        l for l in code.splitlines()
        if l.strip() and not l.strip().startswith("#")
    ]
    features["loc"] = len(lines)

    # Cyclomatic complexity
    try:
        blocks = radon_cc.cc_visit(code)
        features["cyclomatic_complexity"] = sum(b.complexity for b in blocks) if blocks else 1
    except Exception:
        features["cyclomatic_complexity"] = 1

    # Halstead effort
    try:
        h = radon_m.h_visit(code)
        features["halstead_effort"] = h.total.effort if h else 0.0
    except Exception:
        features["halstead_effort"] = 0.0

    # AST-based counts
    n_comprehensions = 0
    n_builtins = 0
    n_imports = 0
    n_functions = 0
    n_lambdas = 0
    n_ternary = 0
    itertools_use = 0
    id_lengths = []

    for node in ast.walk(tree):
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            n_comprehensions += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BUILTINS:
                n_builtins += 1
        elif isinstance(node, ast.Import):
            n_imports += 1
            for alias in node.names:
                if "itertools" in alias.name:
                    itertools_use = 1
        elif isinstance(node, ast.ImportFrom):
            n_imports += 1
            if node.module and "itertools" in node.module:
                itertools_use = 1
        elif isinstance(node, ast.FunctionDef):
            n_functions += 1
        elif isinstance(node, ast.Lambda):
            n_lambdas += 1
        elif isinstance(node, ast.IfExp):
            n_ternary += 1
        elif isinstance(node, ast.Name):
            id_lengths.append(len(node.id))

    features["n_comprehensions"] = n_comprehensions
    features["n_builtins"]       = n_builtins
    features["n_imports"]        = n_imports
    features["n_functions"]      = n_functions
    features["n_lambdas"]        = n_lambdas
    features["n_ternary"]        = n_ternary
    features["itertools_use"]    = itertools_use
    features["avg_id_length"]    = np.mean(id_lengths) if id_lengths else 0.0

    return features

# ── Build matrices ─────────────────────────────────────────────────────────────
def build_matrix(dataset, label_key):
    rows, labels, failed = [], [], 0
    for s in dataset:
        feats = extract_features(s["code"])
        if feats is not None:
            rows.append(feats)
            labels.append(s[label_key])
        else:
            failed += 1
    print(f"  Failed to parse: {failed}/{len(dataset)}")
    return pd.DataFrame(rows), np.array(labels)

print("\nExtracting training features...")
X_train, y_train = build_matrix(train_data, label_key="ds_label")

print("Extracting eval features...")
X_eval, y_eval = build_matrix(eval_data, label_key="elegance")

print(f"\nX_train: {X_train.shape}, y_train: {y_train.shape}")
print(f"X_eval:  {X_eval.shape},  y_eval:  {y_eval.shape}")
print(f"\nFeatures: {X_train.columns.tolist()}")

# ── Descriptive stats by class (useful for Analysis section) ───────────────────
print("\nMean feature values by class (eval set):")
X_eval_df = X_eval.copy()
X_eval_df["elegance"] = y_eval
print(X_eval_df.groupby("elegance").mean().T.rename(
    columns={0: "Non-elegant", 1: "Elegant"}
).to_string())

# ── Save ───────────────────────────────────────────────────────────────────────
np.save("data/X_train.npy", X_train.values)
np.save("data/y_train.npy", y_train)
np.save("data/X_eval.npy",  X_eval.values)
np.save("data/y_eval.npy",  y_eval)

# Save feature names separately so later scripts can reference them
with open("data/feature_names.json", "w") as f:
    json.dump(X_train.columns.tolist(), f)

print("\nSaved X_train, y_train, X_eval, y_eval to data/")