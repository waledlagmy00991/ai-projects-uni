"""
Project 10 - K-means clustering on iris
=======================================
المطلوب:
اكتب k-means من الصفر (تهيئة k-means++، مسافة إقليدية، تكرار لحد الاستقرار)
وشغّله على الإيريس من غير ما تستخدم الأنواع. جرّب k من 2 لـ 6، اطبع الـinertia
لكل k (elbow)، وبعدين احسب الـsilhouette لـ k=3 وقارن الـclusters بالأنواع
الحقيقية.

Requirement:
Implement k-means with numpy only:
 - k-means++ initialisation,
 - iterate until the assignments stop changing (print the number of iterations),
 - for k = 2..6 report the inertia (sum of squared distances to the centroid),
 - for k = 3 also report the silhouette score (computed by hand) and a table of
   cluster vs real species (purity),
 - explain in two lines why the elbow is not a proof of the right k.

Run:
    python projects/10_kmeans.py
Expected output: see RESULTS.md
"""
import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "iris.csv"
FEATURES = ["sepal_length_cm", "sepal_width_cm", "petal_length_cm", "petal_width_cm"]


def kmeans_pp(X, k, rng):
    centroids = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        d2 = np.min(((X[:, None, :] - np.array(centroids)[None, :, :]) ** 2).sum(-1), axis=1)
        probs = d2 / d2.sum()
        centroids.append(X[rng.choice(len(X), p=probs)])
    return np.array(centroids)


def kmeans(X, k, seed=0, max_iter=100):
    rng = np.random.default_rng(seed)
    C = kmeans_pp(X, k, rng)
    labels = np.full(len(X), -1)
    it = 0
    for it in range(1, max_iter + 1):
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)
        new = d.argmin(1)
        if np.array_equal(new, labels):
            break
        labels = new
        for j in range(k):
            if (labels == j).any():
                C[j] = X[labels == j].mean(0)
    inertia = float(((X - C[labels]) ** 2).sum())
    return labels, C, inertia, it


def silhouette(X, labels):
    k = len(set(labels))
    if k < 2:
        return 0.0
    d = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    scores = []
    for i in range(len(X)):
        same = labels == labels[i]
        same[i] = False
        a = d[i, same].mean() if same.any() else 0.0
        b = min(d[i, labels == j].mean() for j in range(k) if j != labels[i] and (labels == j).any())
        scores.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)
    return float(np.mean(scores))


def main():
    df = pd.read_csv(DATA)
    X = df[FEATURES].to_numpy(float)  # all four features are in cm, same unit
    print(f"samples={len(X)} features={len(FEATURES)}")
    print(f"{'k':<4}{'inertia':>12}{'iterations':>12}")
    for k in range(2, 7):
        runs = [kmeans(X, k, seed=s) for s in range(5)]          # 5 restarts
        labels, C, inertia, it = min(runs, key=lambda r: r[2])   # keep the best
        print(f"{k:<4}{inertia:>12.2f}{it:>12}")

    labels, C, inertia, it = min((kmeans(X, 3, seed=s) for s in range(5)),
                                 key=lambda r: r[2])
    print(f"\nk=3  inertia={inertia:.2f}  iterations={it}  silhouette={silhouette(X, labels):.3f}")
    species = df.species.to_numpy()
    print("\ncluster vs species:")
    print("  " + f"{'cluster':<8}" + "".join(f"{s[:10]:>12}" for s in sorted(set(species))))
    for j in range(3):
        row = [int(((labels == j) & (species == s)).sum()) for s in sorted(set(species))]
        print(f"  {j:<8}" + "".join(f"{v:>12}" for v in row))
    purity = sum(max(int(((labels == j) & (species == s)).sum()) for s in set(species)) for j in range(3))
    print(f"purity = {purity}/{len(X)} = {purity / len(X):.3f}")
    print("\nThe elbow shows where extra clusters stop buying much, but it is a visual")
    print("rule of thumb; silhouette and how the clusters are used decide the rest.")


if __name__ == "__main__":
    main()
