"""
Project 01 - Search algorithms on a maze
========================================
المطلوب:
اكتب برنامج يلاقي طريق من نقطة البداية S لنقطة النهاية G في متاهة، ويقارن بين
خمس خوارزميات بحث: BFS و DFS و Uniform Cost و Greedy Best-First و A*.
كل خانة ليها تكلفة (الرقم المكتوب فيها، والنقطة العادية تكلفتها 1)، والمطلوب
تقارن عدد الخطوات وتكلفة الطريق وعدد العقد اللي كل خوارزمية فتحتها.

Requirement:
Implement five search algorithms on the weighted grid mazes in data/maze.txt:
BFS, DFS, uniform-cost search (Dijkstra), greedy best-first search, and A*.
Cells hold a cost: '.' and 'S'/'G' cost 1, a digit costs that number, '#' is a wall.
Moves are 4-directional. For each algorithm report whether a path was found,
the number of steps, the total path cost, and how many nodes were expanded.
Use the Manhattan distance as the heuristic for greedy and A*.

What to hand in: one Python file that runs and prints the comparison table.
Grading: BFS must be optimal in steps, UCS and A* optimal in cost, greedy fast
but not always optimal, DFS not optimal. Explain in one paragraph why A* and
UCS agree on cost here.

Run:
    python projects/01_search_algorithms.py
Expected output: see RESULTS.md
"""
import heapq
from collections import deque
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "maze.txt"
WALL = "#"


def load_mazes(path):
    mazes, cur = [], []
    for line in path.read_text().splitlines():
        if not line.strip():
            if cur:
                mazes.append(cur)
                cur = []
        else:
            cur.append(line)
    if cur:
        mazes.append(cur)
    return mazes


def cell_cost(ch):
    return 1 if ch in ".SG" else int(ch)


def find(grid, ch):
    for r, row in enumerate(grid):
        c = row.find(ch)
        if c != -1:
            return (r, c)
    raise ValueError(ch)


def neighbours(grid, node):
    r, c = node
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        rr, cc = r + dr, c + dc
        if 0 <= rr < len(grid) and 0 <= cc < len(grid[0]) and grid[rr][cc] != WALL:
            yield (rr, cc)


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def reconstruct(parent, start, goal):
    path = [goal]
    while path[-1] != start:
        path.append(parent[path[-1]])
    return path[::-1]


def search(grid, start, goal, kind):
    """kind: bfs | dfs | ucs | greedy | astar"""
    expanded = 0
    parent = {start: None}
    if kind in ("bfs", "dfs"):
        frontier = deque([start])
        seen = {start}
        while frontier:
            node = frontier.popleft() if kind == "bfs" else frontier.pop()
            expanded += 1
            if node == goal:
                path = reconstruct(parent, start, goal)
                cost = sum(cell_cost(grid[r][c]) for r, c in path[1:])
                return True, len(path) - 1, cost, expanded
            for nb in neighbours(grid, node):
                if nb not in seen:
                    seen.add(nb)
                    parent[nb] = node
                    frontier.append(nb)
        return False, None, None, expanded

    g = {start: 0}
    priority = {"ucs": lambda n: g[n],
                "greedy": lambda n: manhattan(n, goal),
                "astar": lambda n: g[n] + manhattan(n, goal)}[kind]
    counter = 0
    heap = [(priority(start), counter, start)]
    closed = set()
    while heap:
        _, _, node = heapq.heappop(heap)
        if node in closed:
            continue
        closed.add(node)
        expanded += 1
        if node == goal:
            path = reconstruct(parent, start, goal)
            return True, len(path) - 1, g[node], expanded
        for nb in neighbours(grid, node):
            step = cell_cost(grid[nb[0]][nb[1]])
            ng = g[node] + step
            if nb not in g or ng < g[nb]:
                g[nb] = ng
                parent[nb] = node
                counter += 1
                heapq.heappush(heap, (priority(nb), counter, nb))
    return False, None, None, expanded


def main():
    mazes = load_mazes(DATA)
    algorithms = ["bfs", "dfs", "ucs", "greedy", "astar"]
    for i, grid in enumerate(mazes, 1):
        start, goal = find(grid, "S"), find(grid, "G")
        print(f"\nMaze {i}  ({len(grid)}x{len(grid[0])})")
        print(f"{'algorithm':<10}{'found':<8}{'steps':>7}{'cost':>7}{'expanded':>10}")
        for alg in algorithms:
            ok, steps, cost, expanded = search(grid, start, goal, alg)
            steps_s = str(steps) if ok else "-"
            cost_s = str(cost) if ok else "-"
            print(f"{alg:<10}{str(ok):<8}{steps_s:>7}{cost_s:>7}{expanded:>10}")
    print("\nReading: BFS counts steps, so it is optimal only when every cell costs 1.")
    print("UCS and A* both minimise total cost; A* expands fewer nodes because the")
    print("Manhattan distance never overestimates the remaining cost (admissible).")


if __name__ == "__main__":
    main()
