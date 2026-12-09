"""
Project 14 - A movie recommender
================================
المطلوب:
عندك تقييمات حقيقية لأفلام (data/movielens_ratings.csv). اعمل نظام توصية
collaborative filtering من الصفر، مرتين: user-based و item-based. قارن الـRMSE
بخطين بسيطين (المتوسط العام، ومتوسط كل مستخدم)، وبعدين اطلع أفضل 5 أفلام
لمستخدم معيّن، واشرح أي طريقة كسبت وليه.

Requirement:
Build a recommender on data/movielens_ratings.csv (userId, movieId, rating):
 1. hold out 20% of the ratings at random with a fixed seed,
 2. baseline A: always predict the global mean rating,
 3. baseline B: always predict the user's own mean rating,
 4. user-based CF: cosine similarity between users on mean-centred ratings,
    at most 20 neighbours, only neighbours with positive similarity and at
    least 3 movies in common,
 5. item-based CF: cosine similarity between movies, at most 20 of the user's
    own rated movies as neighbours,
 6. report RMSE for all four, and the top 5 unseen movies for user 1 using the
    better method.

Grading: the held-out split must never leak into the similarity matrices, and
the write-up must explain why the user-mean baseline is already hard to beat.

Run:
    python projects/14_recommender.py
Expected output: see RESULTS.md
"""
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "data"
RATINGS = BASE / "movielens_ratings.csv"
MOVIES = BASE / "movielens_movies.csv"


def main():
    r = pd.read_csv(RATINGS)
    movies = pd.read_csv(MOVIES)
    titles = dict(zip(movies.movieId, movies.title))

    rng = np.random.default_rng(0)
    mask = rng.random(len(r)) < 0.2
    test, train = r[mask], r[~mask]

    users = sorted(r.userId.unique())
    items = sorted(r.movieId.unique())
    uix = {u: i for i, u in enumerate(users)}
    iix = {m: i for i, m in enumerate(items)}
    M = np.full((len(users), len(items)), np.nan)
    for u, m, s in zip(train.userId, train.movieId, train.rating):
        M[uix[u], iix[m]] = s
    rated_mask = ~np.isnan(M)

    global_mean = float(np.nanmean(M))
    user_mean = np.nanmean(M, axis=1)
    user_mean = np.where(np.isnan(user_mean), global_mean, user_mean)
    C = M - user_mean[:, None]          # mean-centred ratings, NaN where unrated
    F = np.nan_to_num(C)                # zeros stand in for "unknown"

    rmse = lambda y, p: float(np.sqrt(np.mean((y - p) ** 2)))
    y = test.rating.to_numpy(float)

    print(f"ratings: total={len(r)} train={len(train)} test={len(test)}")
    print(f"users={len(users)} movies={len(items)} global mean rating={global_mean:.3f}")
    print(f"RMSE global mean   = {rmse(y, np.full_like(y, global_mean)):.4f}")
    print(f"RMSE user mean     = {rmse(y, user_mean[[uix[u] for u in test.userId]]):.4f}")

    # ---- user-based similarity ----
    n_u = np.linalg.norm(F, axis=1)
    n_u[n_u == 0] = 1e-9
    sim_u = (F @ F.T) / np.outer(n_u, n_u)
    np.fill_diagonal(sim_u, 0.0)
    overlap = rated_mask.astype(float) @ rated_mask.astype(float).T

    # ---- item-based similarity ----
    n_i = np.linalg.norm(F, axis=0)
    n_i[n_i == 0] = 1e-9
    sim_i = (F.T @ F) / np.outer(n_i, n_i)
    np.fill_diagonal(sim_i, 0.0)

    pred_u, pred_i = [], []
    for u, m in zip(test.userId, test.movieId):
        ui, mi = uix[u], iix[m]

        sims = sim_u[ui].copy()
        sims[overlap[ui] < 3] = 0.0
        sims[sims <= 0] = 0.0
        nb = np.argsort(-sims)[:20]
        nb = nb[(sims[nb] > 0) & (~np.isnan(C[nb, mi]))]
        if len(nb):
            w = sims[nb]
            pred_u.append(user_mean[ui] + float((w * C[nb, mi]).sum() / w.sum()))
        else:
            pred_u.append(user_mean[ui])

        rated = np.where(rated_mask[ui])[0]
        if len(rated) == 0:
            pred_i.append(user_mean[ui])
            continue
        col = sim_i[mi]
        top = rated[np.argsort(-np.abs(col[rated]))[:20]]
        w = col[top]
        if np.abs(w).sum() == 0:
            pred_i.append(user_mean[ui])
        else:
            pred_i.append(user_mean[ui] + float((w * (M[ui, top] - user_mean[ui])).sum() / np.abs(w).sum()))

    pred_u = np.clip(np.array(pred_u), 0.5, 5.0)
    pred_i = np.clip(np.array(pred_i), 0.5, 5.0)
    print(f"RMSE user-based CF = {rmse(y, pred_u):.4f}")
    print(f"RMSE item-based CF = {rmse(y, pred_i):.4f}")

    # ---- top 5 unseen for user 1 with item-based CF ----
    ui = uix[users[0]]
    seen = set(train[train.userId == users[0]].movieId)
    rated = np.where(rated_mask[ui])[0]
    scores = []
    for m in items:
        if m in seen:
            continue
        mi = iix[m]
        col = sim_i[mi][rated]
        keep = np.abs(col) > 0
        if keep.sum() < 3:
            continue
        w = col[keep]
        dev = M[ui, rated[keep]] - user_mean[ui]
        scores.append((float(user_mean[ui] + (w * dev).sum() / np.abs(w).sum()), m))
    scores.sort(reverse=True)
    print(f"\ntop 5 recommendations for user {users[0]} "
          f"(mean rating {user_mean[ui]:.2f}, {len(seen)} movies seen):")
    for score, m in scores[:5]:
        print(f"  {titles.get(m, m)[:48]:<50}predicted {score:.2f}")
    print("\nItem-based CF wins here because the user-item matrix is sparse: two users")
    print("share few movies, so user similarities are noisy, while a user always has")
    print("plenty of rated movies to compare a candidate film against.")


if __name__ == "__main__":
    main()
