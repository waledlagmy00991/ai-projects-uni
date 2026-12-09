"""
Project 13 - A decision tree you can read
=========================================
المطلوب:
اكتب شجرة قرار CART من الصفر (gini + أفضل تقسيم + توقف عند أقصى عمق) تتوقع
مين نجا من تيتانيك من data/titanic.csv. اطبع الشجرة كنص مفهوم، والدقة، وأهم
الخصائص.

Requirement:
Build a decision tree with numpy/pandas only on data/titanic.csv:
 - features: Pclass, Sex (0/1), Age (missing filled with the median), SibSp,
   Parch, Fare, Embarked (3 one-hot columns),
 - criterion: gini impurity, split on the best (feature, threshold) pair,
 - stop at max_depth=4 or when a node is pure / has fewer than 5 samples,
 - print the tree as indented text with the rule at every node,
 - report train and test accuracy (80/20, fixed seed),
 - report which feature reduces impurity the most across the whole tree.

Grading: the printed tree must be readable and its rules must match the data
(e.g. women in first class survive far more often).

Run:
    python projects/13_decision_tree.py
Expected output: see RESULTS.md
"""
import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "titanic.csv"


def gini(y):
    if len(y) == 0:
        return 0.0
    p = np.bincount(y, minlength=2) / len(y)
    return float(1 - (p ** 2).sum())


def best_split(X, y, features):
    best = None
    parent = gini(y)
    for j, name in enumerate(features):
        values = np.unique(X[:, j])
        if len(values) < 2:
            continue
        for t in (values[:-1] + values[1:]) / 2:
            left = X[:, j] <= t
            if left.sum() < 5 or (~left).sum() < 5:
                continue
            w = left.mean()
            gain = parent - (w * gini(y[left]) + (1 - w) * gini(y[~left]))
            if best is None or gain > best[0]:
                best = (gain, j, t)
    return best


def build(X, y, features, depth, max_depth, importances, node_id=0):
    node = {"n": len(y), "survived": int(y.sum()), "depth": depth}
    if depth >= max_depth or len(y) < 10 or gini(y) == 0:
        node.update(leaf=True, pred=int(y.mean() >= 0.5))
        return node
    split = best_split(X, y, features)
    if split is None or split[0] <= 1e-6:
        node.update(leaf=True, pred=int(y.mean() >= 0.5))
        return node
    gain, j, t = split
    importances[features[j]] += gain * len(y)
    left = X[:, j] <= t
    node.update(leaf=False, feature=features[j], threshold=float(t), gain=gain)
    node["left"] = build(X[left], y[left], features, depth + 1, max_depth, importances)
    node["right"] = build(X[~left], y[~left], features, depth + 1, max_depth, importances)
    return node


def predict_one(node, x):
    while not node["leaf"]:
        x_j = x[FEATURES.index(node["feature"])]
        node = node["left"] if x_j <= node["threshold"] else node["right"]
    return node["pred"]


def show(node, indent=0):
    pad = "    " * indent
    if node["leaf"]:
        print(f"{pad}-> predict {'survived' if node['pred'] else 'died'} "
              f"({node['survived']}/{node['n']} survived)")
        return
    print(f"{pad}{node['feature']} <= {node['threshold']:.2f} ?  "
          f"(gini gain {node['gain']:.3f}, n={node['n']})")
    print(f"{pad}  yes:")
    show(node["left"], indent + 2)
    print(f"{pad}  no:")
    show(node["right"], indent + 2)


FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare",
            "Embarked_C", "Embarked_Q", "Embarked_S"]


def main():
    df = pd.read_csv(DATA)
    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())
    emb = pd.get_dummies(df["Embarked"].fillna("S"), prefix="Embarked")
    df = pd.concat([df, emb], axis=1)
    df["Sex"] = (df["Sex"] == "male").astype(int)
    X = df[FEATURES].to_numpy(float)
    y = df["Survived"].to_numpy(int)

    rng = np.random.default_rng(0)
    idx = rng.permutation(len(X))
    cut = int(0.8 * len(X))
    tr, te = idx[:cut], idx[cut:]

    importances = {f: 0.0 for f in FEATURES}
    tree = build(X[tr], y[tr], FEATURES, 0, 4, importances)
    show(tree)

    tr_pred = np.array([predict_one(tree, x) for x in X[tr]])
    te_pred = np.array([predict_one(tree, x) for x in X[te]])
    print(f"\ntrain accuracy = {np.mean(tr_pred == y[tr]):.3f} on {len(tr)} rows")
    print(f"test accuracy  = {np.mean(te_pred == y[te]):.3f} on {len(te)} rows")
    print("baseline (everyone dies) = "
          f"{np.mean(np.zeros(len(te)) == y[te]):.3f}")
    total = sum(importances.values())
    print("\nfeature importance (share of impurity reduction):")
    for f, v in sorted(importances.items(), key=lambda kv: -kv[1]):
        if v:
            print(f"  {f:<12}{v / total:>7.1%}")


if __name__ == "__main__":
    main()
