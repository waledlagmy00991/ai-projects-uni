"""
Project 09 - Naive Bayes spam filter
====================================
المطلوب:
اكتب فلتر سبام بـ Multinomial Naive Bayes من الصفر على data/sms_spam.tsv
(5574 رسالة حقيقية). قسّم البيانات 80/20، احسب الاحتمالات مع Laplace smoothing،
واطبع accuracy وprecision وrecall وF1، وأهم 10 كلمات بتدل على السبام.

Requirement:
Build a spam filter from scratch on data/sms_spam.tsv (label = ham/spam):
 - lowercase, split on non-letters, keep tokens of length >= 2,
 - count word frequencies per class, use Laplace smoothing (alpha = 1),
 - classify with log probabilities (explain why you must not multiply raw
   probabilities),
 - report accuracy, precision, recall, F1 and the confusion matrix on a 80/20
   split with a fixed seed,
 - print the 10 tokens with the highest spam/ham log-ratio and the 5 most
   frequent words overall.

Run:
    python projects/09_naive_bayes_spam.py
Expected output: see RESULTS.md
"""
import math
import re
from collections import Counter
from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "sms_spam.tsv"
TOKEN = re.compile(r"[a-z]{2,}")


def tokens(text):
    return TOKEN.findall(text.lower())


def main():
    df = pd.read_csv(DATA, sep="\t")
    rng = df.sample(frac=1.0, random_state=0).reset_index(drop=True)
    cut = int(0.8 * len(rng))
    train, test = rng.iloc[:cut], rng.iloc[cut:]

    counts = {"ham": Counter(), "spam": Counter()}
    docs = Counter()
    for label, text in zip(train.label, train.text):
        counts[label].update(tokens(text))
        docs[label] += 1

    vocab = set(counts["ham"]) | set(counts["spam"])
    V = len(vocab)
    totals = {c: sum(counts[c].values()) for c in counts}
    log_prior = {c: math.log(docs[c] / len(train)) for c in docs}

    def log_prob(label, text):
        s = log_prior[label]
        for t in tokens(text):
            if t in vocab:
                s += math.log((counts[label][t] + 1) / (totals[label] + V))
        return s

    preds, trues = [], []
    for label, text in zip(test.label, test.text):
        scores = {c: log_prob(c, text) for c in counts}
        preds.append(max(scores, key=scores.get))
        trues.append(label)

    tp = sum(1 for t, p in zip(trues, preds) if t == "spam" and p == "spam")
    fp = sum(1 for t, p in zip(trues, preds) if t == "ham" and p == "spam")
    fn = sum(1 for t, p in zip(trues, preds) if t == "spam" and p == "ham")
    tn = sum(1 for t, p in zip(trues, preds) if t == "ham" and p == "ham")
    acc = (tp + tn) / len(trues)
    prec = tp / (tp + fp)
    rec = tp / (tp + fn)
    f1 = 2 * prec * rec / (prec + rec)

    print(f"messages: total={len(df)} train={len(train)} test={len(test)}")
    print(f"vocabulary={V}  spam in train={docs['spam']}  ham in train={docs['ham']}")
    print(f"confusion matrix: TP={tp} FP={fp} FN={fn} TN={tn}")
    print(f"accuracy={acc:.4f} precision={prec:.4f} recall={rec:.4f} f1={f1:.4f}")

    ratios = []
    for t in vocab:
        if counts["ham"][t] + counts["spam"][t] < 20:
            continue
        p_spam = (counts["spam"][t] + 1) / (totals["spam"] + V)
        p_ham = (counts["ham"][t] + 1) / (totals["ham"] + V)
        ratios.append((math.log(p_spam / p_ham), t))
    ratios.sort(reverse=True)
    print("\ntop 10 spam-indicating tokens (log ratio):")
    for score, t in ratios[:10]:
        print(f"  {t:<14}{score:>6.2f}")
    print("\n5 most frequent tokens overall:",
          ", ".join(f"{t}({n})" for t, n in
                    (counts["ham"] + counts["spam"]).most_common(5)))
    print("\nMultiply raw probabilities underflows to zero for long messages, so the")
    print("classifier adds log probabilities instead and compares the two totals.")


if __name__ == "__main__":
    main()
