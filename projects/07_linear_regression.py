"""
Project 07 - Linear regression two ways
=======================================
المطلوب:
توقع استهلاك البنزين (mpg) لعربيات من داتا حقيقية (data/auto_mpg.csv) باستخدام
وزن العربية وقوة الموتور والسعة. اعملها مرتين: gradient descent و normal
equation، وقارن RMSE و R² على نفس بيانات الاختبار، وقارن بالـbaseline اللي
بيتوقع المتوسط.

Requirement:
Predict mpg from weight, horsepower and displacement in data/auto_mpg.csv.
 1. Split 80/20 with a fixed seed, standardise the features using train stats.
 2. Fit with batch gradient descent (report the loss every 100 epochs).
 3. Fit the same model in closed form: theta = (X^T X)^-1 X^T y.
 4. Report RMSE and R^2 for both fits on the test set, plus the RMSE of a
    baseline that always predicts the training mean.
 5. Print the coefficients and say which feature matters most.

No sklearn. numpy and pandas only.

Run:
    python projects/07_linear_regression.py
Expected output: see RESULTS.md
"""
import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "auto_mpg.csv"
FEATURES = ["weight", "horsepower", "displacement"]


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def main():
    df = pd.read_csv(DATA)
    X = df[FEATURES].to_numpy(float)
    y = df["mpg"].to_numpy(float)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(X))
    cut = int(0.8 * len(X))
    tr, te = idx[:cut], idx[cut:]

    mu, sd = X[tr].mean(0), X[tr].std(0)
    Xs = (X - mu) / sd
    Xtr, ytr, Xte, yte = Xs[tr], y[tr], Xs[te], y[te]

    w = np.zeros(Xtr.shape[1])
    b = 0.0
    lr, epochs = 0.05, 600
    losses = []
    for ep in range(1, epochs + 1):
        pred = Xtr @ w + b
        err = pred - ytr
        loss = float(np.mean(err ** 2))
        losses.append(loss)
        gw = 2 * Xtr.T @ err / len(Xtr)
        gb = 2 * err.mean()
        w -= lr * gw
        b -= lr * gb
        if ep % 100 == 0:
            print(f"  epoch {ep:>3}  mse={loss:8.3f}")
    pred_gd = Xte @ w + b

    A = np.column_stack([np.ones(len(Xtr)), Xtr])
    theta = np.linalg.pinv(A.T @ A) @ A.T @ ytr
    pred_ne = np.column_stack([np.ones(len(Xte)), Xte]) @ theta

    base = np.full_like(yte, ytr.mean())
    print(f"\nsamples: train={len(tr)} test={len(te)} features={FEATURES}")
    print(f"{'model':<18}{'RMSE':>8}{'R2':>8}")
    print(f"{'baseline (mean)':<18}{rmse(yte, base):>8.3f}{r2(yte, base):>8.3f}")
    print(f"{'gradient descent':<18}{rmse(yte, pred_gd):>8.3f}{r2(yte, pred_gd):>8.3f}")
    print(f"{'normal equation':<18}{rmse(yte, pred_ne):>8.3f}{r2(yte, pred_ne):>8.3f}")
    print("\ncoefficients (standardised features):")
    for name, c in zip(FEATURES, theta[1:]):
        print(f"  {name:<14}{c:>8.3f}")
    print(f"  intercept     {theta[0]:>8.3f}")
    print(f"\nloss after 1 epoch = {losses[0]:.1f}, after {epochs} = {losses[-1]:.1f}")
    biggest = FEATURES[int(np.argmax(np.abs(theta[1:])))]
    print(f"strongest feature: {biggest}")


if __name__ == "__main__":
    main()
