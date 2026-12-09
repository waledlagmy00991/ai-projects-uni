"""
Project 11 - PCA from scratch
=============================
المطلوب:
اكتب PCA بنفسك (توسيط + مصفوفة التغاير + قيم ومتجهات ذاتية) وشغّله على بيانات
النبيذ (13 خاصية كيميائية، 3 أنواع). اطبع نسبة التباين المفسَّر لكل مكوّن، وكم
مكوّن محتاج عشان تفسّر 95%، وارسم/اطبع إسقاط أول مكوّنين.

Requirement:
Implement PCA with numpy only on data/wine.csv (13 numeric features):
 - centre the data (and standardise it, then say why standardising changes the
   result when features have different units),
 - covariance matrix, eigenvalues and eigenvectors,
 - explained variance ratio per component and the cumulative curve,
 - how many components are needed for 95% of the variance,
 - the 2D projection of the first two components, with the class of each point
   printed as a compact table or saved to pca_projection.csv.

Grading: components sorted by eigenvalue, signs handled, and a correct
explanation of what the first component means in terms of the original features.

Run:
    python projects/11_pca.py
Expected output: see RESULTS.md
"""
import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "wine.csv"
OUT = Path(__file__).resolve().parents[1] / "pca_projection.csv"


def main():
    df = pd.read_csv(DATA)
    feats = [c for c in df.columns if c != "wine_class"]
    X = df[feats].to_numpy(float)
    X = (X - X.mean(0)) / X.std(0)  # standardise: the features use different units

    cov = np.cov(X, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]
    ratios = eigvals / eigvals.sum()

    print(f"samples={len(X)} features={len(feats)}")
    print(f"{'component':<12}{'eigenvalue':>12}{'explained':>12}{'cumulative':>12}")
    cum = 0.0
    for i in range(len(eigvals)):
        cum += ratios[i]
        print(f"PC{i + 1:<10}{eigvals[i]:>12.3f}{ratios[i]:>11.1%}{cum:>12.1%}")
    needed = int(np.searchsorted(np.cumsum(ratios), 0.95) + 1)
    print(f"\ncomponents needed for 95% of the variance: {needed} of {len(feats)}")

    pc1 = eigvecs[:, 0]
    top = np.argsort(-np.abs(pc1))[:3]
    print("what PC1 is made of (largest loadings):")
    for i in top:
        print(f"  {feats[i]:<22}{pc1[i]:>8.3f}")

    proj = X @ eigvecs[:, :2]
    pd.DataFrame({"PC1": proj[:, 0].round(4), "PC2": proj[:, 1].round(4),
                  "wine_class": df.wine_class}).to_csv(OUT, index=False)
    print(f"\n2D projection written to {OUT.name} ({len(proj)} rows)")
    print("class means on PC1:",
          {c: round(float(proj[df.wine_class == c, 0].mean()), 2) for c in sorted(set(df.wine_class))})
    print("\nStandardising matters because proline is measured in hundreds while hue is")
    print("a ratio near 1: without it, PC1 would just follow the largest-unit feature.")


if __name__ == "__main__":
    main()
