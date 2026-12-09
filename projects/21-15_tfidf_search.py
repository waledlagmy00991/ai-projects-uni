"""
Project 15 - A mini search engine with TF-IDF
=============================================
المطلوب:
عندك 32 مقال قصير عن الـAI في data/docs.txt. اعمل محرك بحث صغير: احسب TF-IDF
لكل كلمة، وcosine similarity بين السؤال والمقالات، وارجع أفضل 3 نتائج. وبعدين
قيّم البحث على 5 أسئلة عندها إجابة معروفة (precision@3).

Requirement:
Build a search engine over data/docs.txt (documents separated by blank lines,
first line of each is "### Title"):
 - tokenise to lowercase words, drop stop words and single characters,
 - compute TF-IDF per document (tf = raw count, idf = log(N / df)),
 - rank documents for a query by cosine similarity,
 - print the top 3 documents for each query in QUERIES,
 - for the 5 queries in QRELS compute precision@3 and report the mean,
 - explain in two lines why TF alone or IDF alone would rank worse.

Run:
    python projects/15_tfidf_search.py
Expected output: see RESULTS.md
"""
import math
import re
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "docs.txt"
STOP = set("""a an and are as at be by for from has have how in is it its of on or that the
their them then there these this to was were what when where which who why will with
does do can could should would not no into than more most such also very use used using""".split())
TOKEN = re.compile(r"[a-z][a-z0-9\-]+")

QUERIES = [
    "how does gradient descent work",
    "what is overfitting and how to reduce it",
    "difference between precision and recall",
    "how does a transformer use attention",
    "what is tf-idf used for in search",
]
# expected document titles for the five queries above
QRELS = [
    {"Gradient descent"},
    {"Overfitting", "Regularisation"},
    {"Precision and recall"},
    {"Transformer", "Attention"},
    {"TF-IDF"},
]


def load_docs(path):
    docs = []
    for block in path.read_text(encoding="utf-8").split("\n\n"):
        lines = [l for l in block.strip().splitlines() if l.strip()]
        if not lines:
            continue
        title = lines[0].lstrip("# ").strip()
        docs.append((title, " ".join(lines[1:])))
    return docs


def tokenize(text):
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP and len(t) > 1]


def main():
    docs = load_docs(DATA)
    tokens = [tokenize(title + " " + body) for title, body in docs]
    N = len(docs)
    df_counts = Counter()
    for toks in tokens:
        df_counts.update(set(toks))
    idf = {t: math.log(N / c) for t, c in df_counts.items()}

    vectors = []
    for toks in tokens:
        tf = Counter(toks)
        vec = {t: (n / len(toks)) * idf[t] for t, n in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        vectors.append({t: v / norm for t, v in vec.items()})

    print(f"documents={N}  vocabulary={len(idf)}")
    hits_total = 0
    rr_total = 0.0
    for q, rel in zip(QUERIES, QRELS):
        qv = Counter(tokenize(q))
        qvec = {t: (n / sum(qv.values())) * idf.get(t, 0.0) for t, n in qv.items()}
        qnorm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        qvec = {t: v / qnorm for t, v in qvec.items()}
        scores = []
        for i, vec in enumerate(vectors):
            s = sum(qvec.get(t, 0.0) * w for t, w in vec.items())
            scores.append((s, docs[i][0]))
        scores.sort(reverse=True)
        top3 = scores[:3]
        hits = sum(1 for _, title in top3 if title in rel)
        hits_total += hits
        rank = next((i + 1 for i, (_, t) in enumerate(scores) if t in rel), None)
        rr_total += 1 / rank if rank else 0.0
        print(f"\nquery: {q}")
        for s, title in top3:
            mark = "*" if title in rel else " "
            print(f"  {mark} {s:.3f}  {title}")
        print(f"  relevant doc found at rank {rank}; precision@3 = {hits}/3")
    print(f"\nprecision@3 over {len(QUERIES)} queries = {hits_total / (3 * len(QUERIES)):.3f}"
          f"  (only {len(QRELS[0])}-{max(len(q) for q in QRELS)} docs are relevant per query,")
    print(f" so precision@3 is capped: {hits_total}/{3 * len(QUERIES)} is the best possible here)")
    print(f"MRR = {rr_total / len(QUERIES):.3f}")
    print("\nTF alone ranks long documents high because they repeat common words; IDF")
    print("alone ignores how often a word appears in the document. TF-IDF needs both.")


if __name__ == "__main__":
    main()
