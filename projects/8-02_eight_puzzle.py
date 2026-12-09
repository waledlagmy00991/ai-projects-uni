"""
Project 02 - The 8-puzzle with A*
=================================
المطلوب:
لعبة الـ8-puzzle (3x3 فيها 8 قطع وخانة فاضية). اكتب بحث A* يوصل من الحالة
الابتدائية للحالة النهائية بأقل عدد حركات، باستخدام مسافة مانهاتن كـ heuristic،
وقارن عدد العقد اللي فتحها A* بعددها لو استخدمت BFS.

Requirement:
Solve the 8-puzzle with A*. The state is a tuple of 9 numbers (0 = blank).
Start states are in data/eight_puzzle_starts.txt, the goal is (1,2,3,4,5,6,7,8,0).
Use g(n) = moves so far and h(n) = sum of Manhattan distances of every tile to
its goal cell. Report the solution length, number of moves, and nodes expanded,
then run BFS on the same start to show the difference.

Checks to include in your answer:
 - a solvability test (inversion parity) before you search,
 - a closed set so you never expand a state twice,
 - a printout of the move sequence (U/D/L/R) for the shortest start.

Run:
    python projects/02_eight_puzzle.py
Expected output: see RESULTS.md
"""
import heapq
from collections import deque
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "eight_puzzle_starts.txt"
GOAL = (1, 2, 3, 4, 5, 6, 7, 8, 0)
GOAL_POS = {tile: (i // 3, i % 3) for i, tile in enumerate(GOAL)}


def load_starts(path):
    starts = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            starts.append(tuple(int(x) for x in line.split()))
    return starts


def solvable(state):
    tiles = [t for t in state if t != 0]
    inversions = sum(1 for i in range(len(tiles)) for j in range(i + 1, len(tiles)) if tiles[i] > tiles[j])
    return inversions % 2 == 0


def neighbours(state):
    i = state.index(0)
    r, c = divmod(i, 3)
    out = []
    for dr, dc, mv in ((-1, 0, "U"), (1, 0, "D"), (0, -1, "L"), (0, 1, "R")):
        rr, cc = r + dr, c + dc
        if 0 <= rr < 3 and 0 <= cc < 3:
            j = rr * 3 + cc
            new = list(state)
            new[i], new[j] = new[j], new[i]
            out.append((tuple(new), mv))
    return out


def manhattan(state):
    total = 0
    for i, tile in enumerate(state):
        if tile == 0:
            continue
        gr, gc = GOAL_POS[tile]
        r, c = divmod(i, 3)
        total += abs(r - gr) + abs(c - gc)
    return total


def astar(start):
    counter = 0
    heap = [(manhattan(start), 0, counter, start)]
    parent = {start: (None, "")}
    g = {start: 0}
    expanded = 0
    closed = set()
    while heap:
        _, cost, _, state = heapq.heappop(heap)
        if state in closed:
            continue
        closed.add(state)
        expanded += 1
        if state == GOAL:
            moves, cur = [], state
            while parent[cur][0] is not None:
                cur, mv = parent[cur]
                moves.append(mv)
            return True, cost, expanded, "".join(reversed(moves))
        for nb, mv in neighbours(state):
            ng = cost + 1
            if nb not in g or ng < g[nb]:
                g[nb] = ng
                parent[nb] = (state, mv)
                counter += 1
                heapq.heappush(heap, (ng + manhattan(nb), ng, counter, nb))
    return False, None, expanded, ""


def bfs(start, limit=200000):
    queue = deque([start])
    seen = {start}
    depth = {start: 0}
    expanded = 0
    while queue:
        state = queue.popleft()
        expanded += 1
        if state == GOAL:
            return True, depth[state], expanded
        if expanded > limit:
            return None, None, expanded
        for nb, _ in neighbours(state):
            if nb not in seen:
                seen.add(nb)
                depth[nb] = depth[state] + 1
                queue.append(nb)
    return False, None, expanded


def main():
    for i, start in enumerate(load_starts(DATA), 1):
        print(f"\nStart {i}: {start}")
        if not solvable(start):
            print("  not solvable (odd number of inversions) - skipped")
            continue
        ok, moves, expanded, seq = astar(start)
        print(f"  A*   : solved={ok} moves={moves} nodes_expanded={expanded}")
        print(f"         moves sequence: {seq}")
        ok_b, depth_b, exp_b = bfs(start)
        print(f"  BFS  : solved={ok_b} moves={depth_b} nodes_expanded={exp_b}")
    print("\nA* finds the same shortest solution as BFS while expanding far fewer nodes,")
    print("because the Manhattan distance guides the search towards the goal.")


if __name__ == "__main__":
    main()
