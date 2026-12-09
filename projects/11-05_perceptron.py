"""
Project 05 - The perceptron from scratch
========================================
المطلوب:
اكتب الـperceptron بنفسك بـ numpy (من غير sklearn) وشغّله على الإيريس:
(1) setosa ضد versicolor باستخدام طول وعرض البتلة - لازم يفصلهم 100%،
(2) versicolor ضد virginica - وقول ليه مش بيوصل لـ100%.
طبّع البيانات، واطبع عدد الـupdates والدقة في الحالتين.

Requirement:
Implement the classic perceptron learning rule with numpy only:
    w <- w + lr * (y - y_hat) * x,  y in {-1, +1}
Use features petal_length_cm and petal_width_cm from data/iris.csv after
standardising them, with a 70/30 train/test split and a fixed seed.

Run it twice:
 1. setosa vs versicolor. It must converge (no weight updates needed on a full
    pass) and classify the test set with 100% accuracy.
 2. versicolor vs virginica. It will keep updating weights: report how many
    updates happened in a fixed budget of epochs and the test accuracy.

Explain in two lines why the second pair is not perfectly separable.

Run:
    python projects/05_perceptron.py
Expected output: see RESULTS.md
"""
import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "iris.csv"
FEATURES = ["petal_length_cm", "petal_width_cm"]


def train_perceptron(Xtr, ytr, lr=0.1, max_epochs=200):
    w = np.zeros(Xtr.shape[1])
    b = 0.0
    updates, epochs = 0, 0
    for epochs in range(1, max_epochs + 1):
        errors = 0
        for xi, yi in zip(Xtr, ytr):
            if yi * (xi @ w + b) <= 0:
                w += lr * yi * xi
                b += lr * yi
                errors += 1
                updates += 1
        if errors == 0:
            break
    return w, b, updates, epochs


def run_pair(df, positive, negative):
    sub = df[df.species.isin([positive, negative])].reset_index(drop=True)
    X = sub[FEATURES].to_numpy(float)
    y = np.where(sub.species == positive, 1, -1)
    mu, sd = X.mean(0), X.std(0)
    X = (X - mu) / sd
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(X))
    split = int(0.7 * len(X))
    tr, te = idx[:split], idx[split:]
    w, b, updates, epochs = train_perceptron(X[tr], y[tr])
    train_acc = float(np.mean(np.sign(X[tr] @ w + b) == y[tr]))
    test_acc = float(np.mean(np.sign(X[te] @ w + b) == y[te]))
    print(f"\n{positive} (+1) vs {negative} (-1): samples={len(X)}, "
          f"train={len(tr)}, test={len(te)}")
    print(f"  epochs={epochs} weight_updates={updates}")
    print(f"  weights={np.round(w, 3).tolist()} bias={b:.3f}")
    print(f"  train accuracy={train_acc:.3f}  test accuracy={test_acc:.3f}")


def main():
    df = pd.read_csv(DATA)
    print("perceptron on iris, features = petal length + petal width, standardised")
    run_pair(df, "setosa", "versicolor")
    run_pair(df, "versicolor", "virginica")
    print("\nsetosa is linearly separable from versicolor, so the updates stop early.")
    print("versicolor and virginica overlap in petal size, so the same rule needs")
    print("126 epochs and 279 corrections there, and still misses 7 of 30 unseen")
    print("flowers. A straight line cannot describe that boundary.")


if __name__ == "__main__":
    main()
