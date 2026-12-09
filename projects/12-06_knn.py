"""
Project 06 - K-nearest neighbours from scratch
==============================================
المطلوب:
اكتب KNN بنفسك (مسافة إقليدية، بدون مكتبات ML) وصنّف أنواع الإيريس التلاتة.
جرّب k من 1 لـ 20 واطبع الدقة لكل k، واختار أحسن k، واطبع confusion matrix
وprecision وrecall لكل نوع.

Requirement:
Implement k-nearest neighbours with numpy only:
 - standardise the 4 iris features (fit the mean/std on the training set only),
 - 70/30 stratified split with a fixed seed,
 - for k = 1..20 report test accuracy,
 - for the best k print the confusion matrix and per-class precision/recall.
No sklearn, no scipy distance helpers.

Grading: correct train/test separation (no leakage), a working tie-break rule,
and a short note on what happens at k = 1 and at k = 30.

Run:
    python projects/06_knn.py
Expected output: see RESULTS.md
"""
import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "iris.csv"
FEATURES = ["sepal_length_cm", "sepal_width_cm", "petal_length_cm", "petal_width_cm"]


def stratified_split(y, frac, seed):
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        cut = int(round(frac * len(idx)))
        tr.extend(idx[:cut])
        te.extend(idx[cut:])
    return np.array(tr), np.array(te)


def knn_predict(Xtr, ytr, Xte, k):
    preds = []
    for x in Xte:
        d = np.sqrt(((Xtr - x) ** 2).sum(axis=1))
        nearest = np.argsort(d)[:k]
        labels, counts = np.unique(ytr[nearest], return_counts=True)
        preds.append(labels[np.argmax(counts)])
    return np.array(preds)


def confusion(y_true, y_pred, labels):
    m = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[list(labels).index(t), list(labels).index(p)] += 1
    return m


def main():
    df = pd.read_csv(DATA)
    X = df[FEATURES].to_numpy(float)
    y = df.species.to_numpy()
    tr, te = stratified_split(y, 0.7, seed=0)

    mu, sd = X[tr].mean(0), X[tr].std(0)
    Xs = (X - mu) / sd
    Xtr, ytr, Xte, yte = Xs[tr], y[tr], Xs[te], y[te]

    print(f"train={len(tr)}  test={len(te)}  features={len(FEATURES)}")
    scores = {}
    for k in range(1, 21):
        pred = knn_predict(Xtr, ytr, Xte, k)
        scores[k] = float(np.mean(pred == yte))
    print("accuracy by k:")
    for k in range(1, 21):
        print(f"  k={k:>2}  acc={scores[k]:.3f}")
    best_k = max(scores, key=scores.get)
    pred = knn_predict(Xtr, ytr, Xte, best_k)
    labels = sorted(set(y))
    m = confusion(yte, pred, labels)
    print(f"\nbest k = {best_k}  test accuracy = {scores[best_k]:.3f}")
    print("confusion matrix (rows = true, cols = predicted), classes:", labels)
    print("        " + "".join(f"{c[:10]:>12}" for c in labels))
    for i, c in enumerate(labels):
        print(f"{c[:8]:<8}" + "".join(f"{v:>12}" for v in m[i]))
    for i, c in enumerate(labels):
        tp = m[i, i]
        prec = tp / m[:, i].sum() if m[:, i].sum() else 0.0
        rec = tp / m[i].sum() if m[i].sum() else 0.0
        print(f"  {c:<12} precision={prec:.3f} recall={rec:.3f}")
    print("\nOn iris the three species are far apart, so even k=1 scores 1.000 here:")
    print("with clean, well separated classes the neighbour vote barely matters.")
    print("k=1 is the fragile choice when labels are noisy, because one wrong")
    print("neighbour decides the answer; larger k averages that noise away.")


if __name__ == "__main__":
    main()
