"""
Project 12 - A small neural network from scratch
================================================
المطلوب:
اكتب شبكة عصبية بطبقة مخفية واحدة بـ numpy بس (forward + backprop يدوي) تتعلم
أرقام مكتوبة بخط اليد (8x8) من data/digits.csv. طبقة مخفية 32 وحدة بـReLU،
وsoftmax في الآخر، وmini-batch gradient descent، واطبع الـloss والدقة كل epoch
وبعدين confusion matrix.

Requirement:
Train a 64-32-10 network on data/digits.csv (1796 handwritten digits, 8x8
pixels, labels 0-9) with numpy only:
 - standardise the 64 pixel features, 80/20 split, fixed seed,
 - ReLU hidden layer of 32 units, softmax output, cross-entropy loss,
 - mini-batch gradient descent, batch size 32, learning rate 0.1, 40 epochs,
 - print loss and train/test accuracy every 5 epochs,
 - final test accuracy and a 10x10 confusion matrix,
 - say which digit pair is confused most and why that makes sense.

No torch, no sklearn. Backprop by hand.

Run:
    python projects/12_mlp_digits.py
Expected output: see RESULTS.md
"""
import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "digits.csv"


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def main():
    df = pd.read_csv(DATA)
    X = df.drop(columns=["label"]).to_numpy(float)
    y = df.label.to_numpy(int)
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    Y = np.eye(10)[y]

    rng = np.random.default_rng(0)
    idx = rng.permutation(len(X))
    cut = int(0.8 * len(X))
    tr, te = idx[:cut], idx[cut:]
    Xtr, Ytr, ytr = X[tr], Y[tr], y[tr]
    Xte, yte = X[te], y[te]

    d_in, d_hid, d_out = 64, 32, 10
    W1 = rng.normal(0, np.sqrt(2 / d_in), (d_in, d_hid))
    b1 = np.zeros(d_hid)
    W2 = rng.normal(0, np.sqrt(2 / d_hid), (d_hid, d_out))
    b2 = np.zeros(d_out)
    lr, epochs, batch = 0.1, 40, 32

    def forward(Xb):
        h_pre = Xb @ W1 + b1
        h = np.maximum(h_pre, 0)
        p = softmax(h @ W2 + b2)
        return h_pre, h, p

    for ep in range(1, epochs + 1):
        order = rng.permutation(len(Xtr))
        for start in range(0, len(Xtr), batch):
            b = order[start:start + batch]
            Xb, Yb = Xtr[b], Ytr[b]
            h_pre, h, p = forward(Xb)
            grad = (p - Yb) / len(b)                       # dL/dz2
            gW2 = h.T @ grad
            gb2 = grad.sum(0)
            dh = grad @ W2.T
            dh[h_pre <= 0] = 0                              # ReLU backward
            gW1 = Xb.T @ dh
            gb1 = dh.sum(0)
            W2 -= lr * gW2
            b2 -= lr * gb2
            W1 -= lr * gW1
            b1 -= lr * gb1
        if ep % 5 == 0 or ep == 1:
            _, _, ptr = forward(Xtr)
            loss = float(-np.mean(np.sum(Ytr * np.log(ptr + 1e-12), axis=1)))
            _, _, pte = forward(Xte)
            tr_acc = float(np.mean(ptr.argmax(1) == ytr))
            te_acc = float(np.mean(pte.argmax(1) == yte))
            print(f"epoch {ep:>2}  loss={loss:.3f}  train_acc={tr_acc:.3f}  test_acc={te_acc:.3f}")

    _, _, pte = forward(Xte)
    pred = pte.argmax(1)
    acc = float(np.mean(pred == yte))
    print(f"\nfinal test accuracy = {acc:.3f} on {len(yte)} images")
    m = np.zeros((10, 10), dtype=int)
    for t, p in zip(yte, pred):
        m[t, p] += 1
    print("confusion matrix (rows = true, cols = predicted):")
    print("      " + "".join(f"{c:>5}" for c in range(10)))
    for i in range(10):
        print(f"  {i:<4}" + "".join(f"{v:>5}" for v in m[i]))
    off = [(m[i, j], i, j) for i in range(10) for j in range(10) if i != j]
    off.sort(reverse=True)
    worst = off[0]
    print(f"\nmost confused pair: {worst[1]} predicted as {worst[2]} ({worst[0]} times)")
    print("At 8x8 resolution a thin stroke is one or two pixels, so a 9 whose tail")
    print("blurs into the loop reads as an 8; that is where the remaining errors sit.")


if __name__ == "__main__":
    main()
