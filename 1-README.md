# AI projects for university / مشاريع ذكاء اصطناعي للجامعة

Fifteen small AI projects you can read, run and discuss. Every project is one Python file: the assignment text is at the top of the file, the solution is under it, and the data it needs is in `data/`. No scikit-learn, no PyTorch, no internet: the algorithms are written out by hand with numpy and pandas, so you can see what is actually happening.

خمسة عشر مشروع صغير في الذكاء الاصطناعي، كل مشروع في ملف بايثون واحد: المطلوب مكتوب فوق، والحل تحته، والداتا اللي محتاجها في فولدر `data`. مفيش scikit-learn ولا PyTorch ولا نت، كل الخوارزميات مكتوبة بإيدك بـnumpy وpandas عشان تشوف اللي بيحصل فعلاً.

## How to run / طريقة التشغيل

```bash
python3 -m pip install -r requirements.txt
python3 projects/01_search_algorithms.py
```

Python 3.9 or newer. Each project prints its results; nothing needs a GPU and nothing downloads anything. `RESULTS.md` has the exact output of every project on this data, so you can check your run against it.

## The projects / المشاريع

| # | Project | Topic | What you practise | File |
|---|---------|-------|-------------------|------|
| 01 | Search algorithms on a maze | Search | خوارزميات البحث: BFS و DFS و UCS و Greedy و A* على متاهة بتكاليف | [`01_search_algorithms.py`](projects/01_search_algorithms.py) |
| 02 | The 8-puzzle with A* | Search | حل الـ8-puzzle بـA* ومسافة مانهاتن ومقارنة بـBFS | [`02_eight_puzzle.py`](projects/02_eight_puzzle.py) |
| 03 | Tic-tac-toe with minimax | Search | تيك تاك تو بـminimax ثم alpha-beta ومقارنة عدد الحالات | [`03_tic_tac_toe_minimax.py`](projects/03_tic_tac_toe_minimax.py) |
| 04 | Genetic algorithm for the travelling salesman | Search | خوارزمية جينية لأقصر طريق بين 18 مدينة مصرية | [`04_genetic_algorithm_tsp.py`](projects/04_genetic_algorithm_tsp.py) |
| 05 | The perceptron from scratch | Supervised | الـperceptron من الصفر على الإيريس، وليه مش بيحل كل حاجة | [`05_perceptron.py`](projects/05_perceptron.py) |
| 06 | K-nearest neighbours from scratch | Supervised | KNN من الصفر مع تجربة k وconfusion matrix | [`06_knn.py`](projects/06_knn.py) |
| 07 | Linear regression two ways | Supervised | الانحدار الخطي مرتين: gradient descent و normal equation | [`07_linear_regression.py`](projects/07_linear_regression.py) |
| 08 | Logistic regression for breast cancer diagnosis | Supervised | لوجستيك ريجريشن لتشخيص سرطان الثدي مع ROC-AUC | [`08_logistic_regression.py`](projects/08_logistic_regression.py) |
| 09 | Naive Bayes spam filter | NLP | فلتر سبام بـNaive Bayes على 5574 رسالة حقيقية | [`09_naive_bayes_spam.py`](projects/09_naive_bayes_spam.py) |
| 10 | K-means clustering on iris | Unsupervised | k-means مع elbow وsilhouette ومقارنة بالأنواع الحقيقية | [`10_kmeans.py`](projects/10_kmeans.py) |
| 11 | PCA from scratch | Unsupervised | PCA من الصفر على 13 خاصية كيميائية للنبيذ | [`11_pca.py`](projects/11_pca.py) |
| 12 | A small neural network from scratch | Neural nets | شبكة عصبية 64-32-10 بـbackprop يدوي على الأرقام المكتوبة | [`12_mlp_digits.py`](projects/12_mlp_digits.py) |
| 13 | A decision tree you can read | Supervised | شجرة قرار CART تتقرا كنص على بيانات تيتانيك | [`13_decision_tree.py`](projects/13_decision_tree.py) |
| 14 | A movie recommender | Recommender | نظام توصية أفلام: user-based و item-based CF | [`14_recommender.py`](projects/14_recommender.py) |
| 15 | A mini search engine with TF-IDF | NLP | محرك بحث صغير بـTF-IDF وcosine similarity | [`15_tfidf_search.py`](projects/15_tfidf_search.py) |

### Reading order / ترتيب مقترح

Start with `05`, `06`, `07` if you are new to machine learning: they build one idea each on small data. `01`-`04` are the classic AI search chapter and need no statistics at all. `12` is the first neural network; do it after `08`. `09` and `15` are the text projects, `10` and `11` are clustering and compression, `14` is the recommender.

لو جديد على الماشين ليرنينج ابدأ بـ05 و06 و07، كل واحد فيهم فكرة واحدة على داتا صغيرة. 01 لحد 04 هما باب البحث الكلاسيكي ومش محتاجين إحصاء. 12 أول شبكة عصبية وخدها بعد 08. 09 و15 للنصوص، 10 و11 للتجميع والضغط، و14 نظام التوصية.

## What is inside each project

Every file has the same shape:

1. the requirement in Arabic and English, the deliverables and the grading points,
2. the code, commented, no hidden helpers,
3. a printed report: the numbers the assignment asks for.

`RESULTS.md` shows what each one prints, so a wrong run is easy to spot.

## Data / الداتا

All data is real and bundled in the repo; nothing is downloaded at run time.

| File | Size | Source |
|------|------|--------|
| `data/iris.csv` | 150 rows, 4 features, 3 species | UCI Iris, shipped with scikit-learn |
| `data/wine.csv` | 178 rows, 13 chemical features, 3 classes | UCI Wine, shipped with scikit-learn |
| `data/breast_cancer.csv` | 569 rows, 30 features, malignant/benign | UCI Breast Cancer Wisconsin (Diagnostic), via scikit-learn |
| `data/digits.csv` | 1796 rows, 8x8 handwritten digits, labels 0-9 | UCI Optical Recognition of Handwritten Digits, via scikit-learn |
| `data/auto_mpg.csv` | 396 rows, car specs and mpg | UCI Auto MPG (missing horsepower rows dropped) |
| `data/titanic.csv` | 891 rows, passengers and survival | Kaggle Titanic training set |
| `data/sms_spam.tsv` | 5574 labelled SMS messages | UCI SMS Spam Collection |
| `data/movielens_ratings.csv` | 5762 ratings, 119 users, 243 movies | MovieLens latest-small (GroupLens), subset: first 120 users, movies with 15+ ratings |
| `data/movielens_movies.csv` | 243 movie titles and genres | MovieLens latest-small (GroupLens) |
| `data/egypt_cities.csv` | 18 Egyptian cities with lat/lon | City-centre coordinates, rounded to 4 decimals |
| `data/maze.txt` | 3 weighted mazes, 15x25 | Generated with a seeded recursive backtracker (a puzzle, not data) |
| `data/eight_puzzle_starts.txt` | 4 start states, 0 = blank | Chosen by seeded random walks from the goal state |
| `data/docs.txt` | 32 short texts about AI | Written for this exercise |

The maze, the 8-puzzle start states and `docs.txt` are puzzle inputs written for these exercises, not measurements.

## Licence of the data

Iris, Wine, Breast Cancer Wisconsin, Digits, Auto MPG and the SMS Spam Collection come from the UCI Machine Learning Repository (CC BY 4.0). MovieLens latest-small is released by GroupLens for research and education. The Titanic data is the public Kaggle training set. Check each source before republishing.

## Code licence

MIT. Use it, change it, hand it in, teach with it.
