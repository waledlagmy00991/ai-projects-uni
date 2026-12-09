"""
Project 08 - Logistic regression for breast cancer diagnosis
============================================================
المطلوب:
اكتب logistic regression من الصفر (sigmoid + cross-entropy + gradient descent)
وصنّف الأورام (خبيث/حميد) من data/breast_cancer.csv. طبّع الخصائص، اطبع الـloss
كل 200 خطوة، وبعدين accuracy وprecision وrecall وF1 وROC-AUC.

Requirement:
Classify tumours in data/breast_cancer.csv (diagnosis: malignant / benign, 30
numeric features). Use numpy only:
 - standardise features with train statistics, 80/20 split, fixed seed,
 - sigmoid + binary cross-entropy, batch gradient descent, lr = 0.1,
 - print the loss every 200 epochs,
 - evaluate: accuracy, precision, recall, F1 and ROC-AUC (compute AUC yourself
   from the sorted scores, no sklearn),
 - report the 3 features with the largest absolute weight and explain what a
   false negative costs in this problem.

Run:
    python projects/08_logistic_regression.py
Expected output: see RESULTS.md
"""
import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "breast_cancer.csv"


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def roc_auc(y, score):
    order = np.argsort(score)
    y = y[order]
    pos, neg = y.sum(), len(y) - y.sum()
    ranks = np.arange(1, len(y) + 1)
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def main():
    df = pd.read_csv(DATA)
    feats = [c for c in df.columns if c != "diagnosis"]
    X = df[feats].to_numpy(float)
    y = (df.diagnosis == "malignant").to_numpy(int)

    rng = np.random.default_rng(0)
    idx = rng.permutation(len(X))
    cut = int(0.8 * len(X))
    tr, te = idx[:cut], idx[cut:]
    mu, sd = X[tr].mean(0), X[tr].std(0)
    Xs = (X - mu) / sd
    Xtr, ytr, Xte, yte = Xs[tr], y[tr], Xs[te], y[te]

    w = np.zeros(Xtr.shape[1])
    b = 0.0
    lr, epochs = 0.1, 1000
    for ep in range(1, epochs + 1):
        p = sigmoid(Xtr @ w + b)
        err = p - ytr
        loss = float(-np.mean(ytr * np.log(p + 1e-12) + (1 - ytr) * np.log(1 - p + 1e-12)))
        w -= lr * (Xtr.T @ err / len(Xtr))
        b -= lr * err.mean()
        if ep % 200 == 0:
            print(f"  epoch {ep:>4}  loss={loss:.4f}")

    score = sigmoid(Xte @ w + b)
    pred = (score >= 0.5).astype(int)
    tp = int(((pred == 1) & (yte == 1)).sum())
    fp = int(((pred == 1) & (yte == 0)).sum())
    fn = int(((pred == 0) & (yte == 1)).sum())
    tn = int(((pred == 0) & (yte == 0)).sum())
    acc = (tp + tn) / len(yte)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0

    print(f"\nsamples: train={len(tr)} test={len(te)}  features={len(feats)}")
    print(f"positive class = malignant ({int(y.sum())} of {len(y)} in the whole set)")
    print(f"confusion matrix: TP={tp} FP={fp} FN={fn} TN={tn}")
    print(f"accuracy={acc:.3f} precision={prec:.3f} recall={rec:.3f} f1={f1:.3f}")
    print(f"ROC-AUC={roc_auc(yte, score):.3f}")

    order = np.argsort(-np.abs(w))[:3]
    print("\ntop 3 features by |weight|:")
    for i in order:
        print(f"  {feats[i]:<24}{w[i]:>8.3f}")
    print("\nA false negative means a malignant tumour reported as benign, which can")
    print("delay treatment, so in this task recall matters more than precision.")


if __name__ == "__main__":
    main()
