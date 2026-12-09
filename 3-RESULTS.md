# Actual output / الناتج الفعلي

Everything below came from running each project once on the bundled data.
كل الأرقام دي طلعت من تشغيل كل مشروع مرة واحدة على نفس الداتا اللي في الريبو.
Python 3.10, numpy 2.2, pandas 2.3, no GPU, no internet.

## 01 - Search algorithms on a maze

`python projects/01_search_algorithms.py`

```
Maze 1  (15x25)
algorithm found     steps   cost  expanded
bfs       True         78    189       125
dfs       True         78    193        84
ucs       True         82    185       126
greedy    True         78    193        89
astar     True         82    185       122

Maze 2  (15x25)
algorithm found     steps   cost  expanded
bfs       True         74    123        96
dfs       True         86    148        87
ucs       True         74    123        96
greedy    True         74    123        88
astar     True         74    123        91

Maze 3  (15x25)
algorithm found     steps   cost  expanded
bfs       True         34     70        74
dfs       True         54    126        57
ucs       True         34     70        69
greedy    True         34     70        35
astar     True         34     70        42

Reading: BFS counts steps, so it is optimal only when every cell costs 1.
UCS and A* both minimise total cost; A* expands fewer nodes because the
Manhattan distance never overestimates the remaining cost (admissible).
```

## 02 - The 8-puzzle with A*

`python projects/02_eight_puzzle.py`

```
Start 1: (1, 2, 3, 4, 5, 6, 0, 7, 8)
  A*   : solved=True moves=2 nodes_expanded=3
         moves sequence: RR
  BFS  : solved=True moves=2 nodes_expanded=7

Start 2: (1, 2, 3, 0, 4, 6, 7, 5, 8)
  A*   : solved=True moves=3 nodes_expanded=4
         moves sequence: RDR
  BFS  : solved=True moves=3 nodes_expanded=17

Start 3: (1, 2, 3, 7, 8, 0, 4, 5, 6)
  A*   : solved=True moves=19 nodes_expanded=873
         moves sequence: ULLDDRULURRDDLLURDR
  BFS  : solved=True moves=19 nodes_expanded=30265

Start 4: (7, 1, 4, 5, 2, 3, 6, 8, 0)
  A*   : solved=True moves=20 nodes_expanded=353
         moves sequence: LLUURDDLUURRDLULDRDR
  BFS  : solved=True moves=20 nodes_expanded=52487

A* finds the same shortest solution as BFS while expanding far fewer nodes,
because the Manhattan distance guides the search towards the goal.
```

## 03 - Tic-tac-toe with minimax

`python projects/03_tic_tac_toe_minimax.py`

```
First move from an empty board
  with alpha-beta : move=0 score=0 nodes=20866
  plain minimax   : move=0 score=0 nodes=549946
  pruning removed 529080 of 549946 nodes (96.2%)

100 games, perfect X vs random O: X wins 99, O wins 0, draws 1

Perfect play against itself:
   X X O
   O O X
   X O X
  result: draw
```

## 04 - Genetic algorithm for the travelling salesman

`python projects/04_genetic_algorithm_tsp.py`

```
cities: 18
best tour length: 2201.1 km
best found at generation: 40
random tour for comparison: 6005.6 km
improvement: 63.3%
route: Hurghada -> Sharm El Sheikh -> Suez -> Zagazig -> Tanta -> Alexandria -> Mansoura -> Damietta -> Port Said -> Ismailia -> Cairo -> Giza -> Beni Suef -> Minya -> Asyut -> Sohag -> Luxor -> Aswan -> Hurghada

first 10 generations (best length): 3621, 3621, 3621, 3569, 3412, 3412, 3375, 3317, 3317, 3317
last 5 generations (best length): 2201, 2201, 2201, 2201, 2201
```

## 05 - The perceptron from scratch

`python projects/05_perceptron.py`

```
perceptron on iris, features = petal length + petal width, standardised

setosa (+1) vs versicolor (-1): samples=100, train=70, test=30
  epochs=2 weight_updates=2
  weights=[-0.153, -0.124] bias=0.000
  train accuracy=1.000  test accuracy=1.000

versicolor (+1) vs virginica (-1): samples=100, train=70, test=30
  epochs=126 weight_updates=279
  weights=[-0.707, -0.16] bias=0.100
  train accuracy=1.000  test accuracy=0.767

setosa is linearly separable from versicolor, so the updates stop early.
versicolor and virginica overlap in petal size, so the same rule needs
126 epochs and 279 corrections there, and still misses 7 of 30 unseen
flowers. A straight line cannot describe that boundary.
```

## 06 - K-nearest neighbours from scratch

`python projects/06_knn.py`

```
train=105  test=45  features=4
accuracy by k:
  k= 1  acc=1.000
  k= 2  acc=1.000
  k= 3  acc=0.978
  k= 4  acc=0.956
  k= 5  acc=0.956
  k= 6  acc=0.956
  k= 7  acc=0.978
  k= 8  acc=0.978
  k= 9  acc=0.978
  k=10  acc=0.978
  k=11  acc=0.978
  k=12  acc=0.978
  k=13  acc=1.000
  k=14  acc=0.978
  k=15  acc=1.000
  k=16  acc=0.978
  k=17  acc=1.000
  k=18  acc=1.000
  k=19  acc=1.000
  k=20  acc=0.978

best k = 1  test accuracy = 1.000
confusion matrix (rows = true, cols = predicted), classes: ['setosa', 'versicolor', 'virginica']
              setosa  versicolor   virginica
setosa            15           0           0
versicol           0          15           0
virginic           0           0          15
  setosa       precision=1.000 recall=1.000
  versicolor   precision=1.000 recall=1.000
  virginica    precision=1.000 recall=1.000

On iris the three species are far apart, so even k=1 scores 1.000 here:
with clean, well separated classes the neighbour vote barely matters.
k=1 is the fragile choice when labels are noisy, because one wrong
neighbour decides the answer; larger k averages that noise away.
```

## 07 - Linear regression two ways

`python projects/07_linear_regression.py`

```
epoch 100  mse=  17.193
  epoch 200  mse=  17.103
  epoch 300  mse=  17.081
  epoch 400  mse=  17.076
  epoch 500  mse=  17.074
  epoch 600  mse=  17.074

samples: train=316 test=80 features=['weight', 'horsepower', 'displacement']
model                 RMSE      R2
baseline (mean)      8.081  -0.032
gradient descent     4.626   0.662
normal equation      4.625   0.662

coefficients (standardised features):
  weight          -4.403
  horsepower      -1.754
  displacement    -0.631
  intercept       23.228

loss after 1 epoch = 599.9, after 600 = 17.1
strongest feature: weight
```

## 08 - Logistic regression for breast cancer diagnosis

`python projects/08_logistic_regression.py`

```
epoch  200  loss=0.0789
  epoch  400  loss=0.0646
  epoch  600  loss=0.0582
  epoch  800  loss=0.0543
  epoch 1000  loss=0.0517

samples: train=455 test=114  features=30
positive class = malignant (212 of 569 in the whole set)
confusion matrix: TP=43 FP=0 FN=4 TN=67
accuracy=0.965 precision=1.000 recall=0.915 f1=0.956
ROC-AUC=0.996

top 3 features by |weight|:
  radius_error               0.984
  worst_texture              0.913
  worst_radius               0.845

A false negative means a malignant tumour reported as benign, which can
delay treatment, so in this task recall matters more than precision.
```

## 09 - Naive Bayes spam filter

`python projects/09_naive_bayes_spam.py`

```
messages: total=5574 train=4459 test=1115
vocabulary=6901  spam in train=611  ham in train=3848
confusion matrix: TP=126 FP=7 FN=10 TN=972
accuracy=0.9848 precision=0.9474 recall=0.9265 f1=0.9368

top 10 spam-indicating tokens (log ratio):
  claim           5.55
  prize           5.33
  tone            4.96
  ppm             4.81
  guaranteed      4.81
  cs              4.74
  pobox           4.63
  awarded         4.58
  uk              4.42
  ringtone        4.38

5 most frequent tokens overall: to(1802), you(1741), the(1046), and(759), in(722)

Multiply raw probabilities underflows to zero for long messages, so the
classifier adds log probabilities instead and compares the two totals.
```

## 10 - K-means clustering on iris

`python projects/10_kmeans.py`

```
samples=150 features=4
k        inertia  iterations
2         152.35           4
3          78.85           6
4          57.26           5
5          49.85           8
6          39.04          12

k=3  inertia=78.85  iterations=6  silhouette=0.553

cluster vs species:
  cluster       setosa  versicolor   virginica
  0                  0          48          14
  1                  0           2          36
  2                 50           0           0
purity = 134/150 = 0.893

The elbow shows where extra clusters stop buying much, but it is a visual
rule of thumb; silhouette and how the clusters are used decide the rest.
```

## 11 - PCA from scratch

`python projects/11_pca.py`

```
samples=178 features=13
component     eigenvalue   explained  cumulative
PC1                4.732      36.2%       36.2%
PC2                2.511      19.2%       55.4%
PC3                1.454      11.1%       66.5%
PC4                0.924       7.1%       73.6%
PC5                0.858       6.6%       80.2%
PC6                0.645       4.9%       85.1%
PC7                0.554       4.2%       89.3%
PC8                0.350       2.7%       92.0%
PC9                0.291       2.2%       94.2%
PC10               0.252       1.9%       96.2%
PC11               0.227       1.7%       97.9%
PC12               0.170       1.3%       99.2%
PC13               0.104       0.8%      100.0%

components needed for 95% of the variance: 10 of 13
what PC1 is made of (largest loadings):
  flavanoids              -0.423
  total_phenols           -0.395
  od280_od315             -0.376

2D projection written to pca_projection.csv (178 rows)
class means on PC1: {'class_0': -2.28, 'class_1': 0.04, 'class_2': 2.75}

Standardising matters because proline is measured in hundreds while hue is
a ratio near 1: without it, PC1 would just follow the largest-unit feature.
```

## 12 - A small neural network from scratch

`python projects/12_mlp_digits.py`

```
epoch  1  loss=0.468  train_acc=0.895  test_acc=0.861
epoch  5  loss=0.123  train_acc=0.970  test_acc=0.950
epoch 10  loss=0.063  train_acc=0.990  test_acc=0.967
epoch 15  loss=0.040  train_acc=0.997  test_acc=0.981
epoch 20  loss=0.028  train_acc=0.999  test_acc=0.983
epoch 25  loss=0.021  train_acc=0.999  test_acc=0.983
epoch 30  loss=0.016  train_acc=0.999  test_acc=0.981
epoch 35  loss=0.013  train_acc=1.000  test_acc=0.981
epoch 40  loss=0.011  train_acc=1.000  test_acc=0.981

final test accuracy = 0.981 on 360 images
confusion matrix (rows = true, cols = predicted):
          0    1    2    3    4    5    6    7    8    9
  0      37    0    0    0    0    0    0    0    0    0
  1       0   36    0    0    0    0    0    0    0    0
  2       0    1   41    0    0    0    0    0    0    0
  3       0    0    0   35    0    0    0    0    0    0
  4       0    0    0    0   28    0    0    0    0    0
  5       0    0    0    0    0   43    0    0    0    1
  6       0    0    0    0    0    0   29    0    0    0
  7       0    0    0    0    1    0    0   35    0    0
  8       0    0    0    1    0    0    0    0   34    0
  9       0    1    0    0    0    1    0    0    1   35

most confused pair: 9 predicted as 8 (1 times)
At 8x8 resolution a thin stroke is one or two pixels, so a 9 whose tail
blurs into the loop reads as an 8; that is where the remaining errors sit.
```

## 13 - A decision tree you can read

`python projects/13_decision_tree.py`

```
Sex <= 0.50 ?  (gini gain 0.132, n=712)
  yes:
        Pclass <= 2.50 ?  (gini gain 0.098, n=252)
          yes:
                Fare <= 28.86 ?  (gini gain 0.004, n=133)
                  yes:
                        Age <= 37.00 ?  (gini gain 0.007, n=54)
                          yes:
                                -> predict survived (37/40 survived)
                          no:
                                -> predict survived (11/14 survived)
                  no:
                        Parch <= 1.50 ?  (gini gain 0.006, n=79)
                          yes:
                                -> predict survived (65/65 survived)
                          no:
                                -> predict survived (12/14 survived)
          no:
                Fare <= 23.35 ?  (gini gain 0.074, n=119)
                  yes:
                        Fare <= 7.89 ?  (gini gain 0.031, n=97)
                          yes:
                                -> predict survived (27/36 survived)
                          no:
                                -> predict died (30/61 survived)
                  no:
                        SibSp <= 1.50 ?  (gini gain 0.020, n=22)
                          yes:
                                -> predict died (2/10 survived)
                          no:
                                -> predict died (0/12 survived)
  no:
        Age <= 3.50 ?  (gini gain 0.022, n=460)
          yes:
                SibSp <= 1.50 ?  (gini gain 0.165, n=14)
                  yes:
                        -> predict survived (9/9 survived)
                  no:
                        -> predict died (2/5 survived)
          no:
                Pclass <= 1.50 ?  (gini gain 0.023, n=446)
                  yes:
                        Age <= 53.00 ?  (gini gain 0.023, n=103)
                          yes:
                                -> predict died (35/83 survived)
                          no:
                                -> predict died (3/20 survived)
                  no:
                        Age <= 32.25 ?  (gini gain 0.005, n=343)
                          yes:
                                -> predict died (38/263 survived)
                          no:
                                -> predict died (2/80 survived)

train accuracy = 0.819 on 712 rows
test accuracy  = 0.821 on 179 rows
baseline (everyone dies) = 0.615

feature importance (share of impurity reduction):
  Sex           59.0%
  Pclass        21.9%
  Age            9.2%
  Fare           7.8%
  SibSp          1.7%
  Parch          0.3%
```

## 14 - A movie recommender

`python projects/14_recommender.py`

```
ratings: total=5762 train=4568 test=1194
users=119 movies=243 global mean rating=3.781
RMSE global mean   = 0.9987
RMSE user mean     = 0.9284
RMSE user-based CF = 0.9444
RMSE item-based CF = 0.8997

top 5 recommendations for user 1 (mean rating 4.34, 61 movies seen):
  One Flew Over the Cuckoo's Nest (1975)            predicted 4.81
  Interstellar (2014)                               predicted 4.80
  Terminator 2: Judgment Day (1991)                 predicted 4.73
  South Park: Bigger, Longer and Uncut (1999)       predicted 4.72
  Rear Window (1954)                                predicted 4.71

Item-based CF wins here because the user-item matrix is sparse: two users
share few movies, so user similarities are noisy, while a user always has
plenty of rated movies to compare a candidate film against.
```

## 15 - A mini search engine with TF-IDF

`python projects/15_tfidf_search.py`

```
documents=31  vocabulary=467

query: how does gradient descent work
  * 0.437  Gradient descent
    0.287  Backpropagation
    0.119  Natural language processing
  relevant doc found at rank 1; precision@3 = 1/3

query: what is overfitting and how to reduce it
  * 0.496  Overfitting
    0.105  Decision tree
    0.000  Word embeddings
  relevant doc found at rank 1; precision@3 = 1/3

query: difference between precision and recall
  * 0.495  Precision and recall
    0.093  Attention
    0.081  Support vector machine
  relevant doc found at rank 1; precision@3 = 1/3

query: how does a transformer use attention
  * 0.376  Transformer
  * 0.267  Attention
    0.118  Large language model
  relevant doc found at rank 1; precision@3 = 2/3

query: what is tf-idf used for in search
  * 0.393  TF-IDF
    0.097  Retrieval augmented generation
    0.000  Word embeddings
  relevant doc found at rank 1; precision@3 = 1/3

precision@3 over 5 queries = 0.400  (only 1-2 docs are relevant per query,
 so precision@3 is capped: 6/15 is the best possible here)
MRR = 1.000

TF alone ranks long documents high because they repeat common words; IDF
alone ignores how often a word appears in the document. TF-IDF needs both.
```

