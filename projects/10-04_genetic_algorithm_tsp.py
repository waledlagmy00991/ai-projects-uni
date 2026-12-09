"""
Project 04 - Genetic algorithm for the travelling salesman
==========================================================
المطلوب:
عندك 18 مدينة مصرية بإحداثياتها الحقيقية في data/egypt_cities.csv. اكتب
خوارزمية جينية تلاقي أقصر طريق يعدي على كل المدن مرة واحدة ويرجع لنقطة البداية.
المطلوب: population و selection و crossover و mutation و elitism، ورسم أو طباعة
أحسن مسافة في كل جيل، ومقارنة الناتج بجولة عشوائية.

Requirement:
Solve the travelling salesman problem on the Egyptian cities in
data/egypt_cities.csv with a genetic algorithm:
 - a population of tours (permutations), population size 100,
 - tournament selection (k=3),
 - ordered crossover (OX) and swap mutation,
 - elitism (best tour carried over unchanged),
 - 300 generations, fixed random seed so the result is reproducible.
Report the best tour length in km, the route, the improvement over a random
tour, and the generation where the best tour first appeared.

Notes: distances in km on the earth's surface (haversine). Fitness = 1 / length.

Run:
    python projects/04_genetic_algorithm_tsp.py
Expected output: see RESULTS.md
"""
import csv
import math
import random
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "egypt_cities.csv"


def load_cities(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [(r["city"], float(r["lat"]), float(r["lon"])) for r in rows]


def haversine(a, b):
    lat1, lon1, lat2, lon2 = map(math.radians, (a[1], a[2], b[1], b[2]))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def tour_length(tour, cities, dist):
    return sum(dist[tour[i]][tour[(i + 1) % len(tour)]] for i in range(len(tour)))


def tournament(pop, fitness, k=3, rng=random):
    best = rng.choice(pop)
    for _ in range(k - 1):
        cand = rng.choice(pop)
        if fitness(cand) > fitness(best):
            best = cand
    return best


def ordered_crossover(p1, p2, rng):
    n = len(p1)
    a, b = sorted(rng.sample(range(n), 2))
    child = [None] * n
    child[a:b] = p1[a:b]
    fill = [g for g in p2 if g not in child]
    idx = 0
    for i in range(n):
        if child[i] is None:
            child[i] = fill[idx]
            idx += 1
    return child


def mutate(tour, rate, rng):
    t = tour[:]
    if rng.random() < rate:
        i, j = rng.sample(range(len(t)), 2)
        t[i], t[j] = t[j], t[i]
    return t


def main():
    cities = load_cities(DATA)
    n = len(cities)
    dist = [[haversine(cities[i], cities[j]) for j in range(n)] for i in range(n)]
    rng = random.Random(42)

    pop_size, generations, elite = 100, 300, 2
    pop = [rng.sample(range(n), n) for _ in range(pop_size)]

    def length(t):
        return tour_length(t, cities, dist)

    history = []
    best_ever, best_gen = None, 0
    for gen in range(generations):
        pop.sort(key=length)
        if best_ever is None or length(pop[0]) < length(best_ever):
            best_ever, best_gen = pop[0][:], gen
        history.append(length(pop[0]))
        new_pop = pop[:elite]
        while len(new_pop) < pop_size:
            p1 = tournament(pop, lambda t: 1 / length(t), 3, rng)
            p2 = tournament(pop, lambda t: 1 / length(t), 3, rng)
            child = ordered_crossover(p1, p2, rng)
            child = mutate(child, 0.3, rng)
            new_pop.append(child)
        pop = new_pop

    pop.sort(key=length)
    best = pop[0]
    route = " -> ".join(cities[i][0] for i in best) + " -> " + cities[best[0]][0]
    random_tour = rng.sample(range(n), n)
    print(f"cities: {n}")
    print(f"best tour length: {length(best):.1f} km")
    print(f"best found at generation: {best_gen}")
    print(f"random tour for comparison: {length(random_tour):.1f} km")
    print(f"improvement: {100 * (1 - length(best) / length(random_tour)):.1f}%")
    print(f"route: {route}")
    print("\nfirst 10 generations (best length):",
          ", ".join(f"{x:.0f}" for x in history[:10]))
    print("last 5 generations (best length):",
          ", ".join(f"{x:.0f}" for x in history[-5:]))


if __name__ == "__main__":
    main()
