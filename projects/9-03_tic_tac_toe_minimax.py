"""
Project 03 - Tic-tac-toe with minimax
=====================================
المطلوب:
اكتب لاعب تيك تاك تو ذكي بخوارزمية minimax، وبعدها ضيف alpha-beta pruning
وقارن عدد الحالات اللي اتفحصت قبل وبعد. اللاعب المثالي لازم ميتغلبش أبداً.

Requirement:
Implement a tic-tac-toe agent that plays with minimax, then add alpha-beta
pruning. The board is a list of 9 cells, "X", "O" or ".". Report:
 1. the number of nodes searched for the first move with and without pruning,
 2. 100 games of perfect X against a random O (X must never lose),
 3. one game of perfect play against itself (must be a draw).

Grading: correctness of the score function, pruning that does not change the
chosen move, and a written paragraph on why alpha-beta returns the same move.

Run:
    python projects/03_tic_tac_toe_minimax.py
Expected output: see RESULTS.md
"""
import random

EMPTY = "."
LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


def winner(board):
    for a, b, c in LINES:
        if board[a] != EMPTY and board[a] == board[b] == board[c]:
            return board[a]
    return None


def full(board):
    return EMPTY not in board


def other(p):
    return "O" if p == "X" else "X"


def search(board, player, to_move, alpha, beta, prune, depth, stats):
    stats["nodes"] += 1
    w = winner(board)
    if w is not None:
        return ((10 - depth) if w == player else (depth - 10)), None
    if full(board):
        return 0, None
    best = -100 if to_move == player else 100
    best_move = None
    for i in range(9):
        if board[i] == EMPTY:
            board[i] = to_move
            score, _ = search(board, player, other(to_move), alpha, beta, prune, depth + 1, stats)
            board[i] = EMPTY
            if to_move == player:
                if score > best:
                    best, best_move = score, i
                if prune:
                    alpha = max(alpha, best)
                    if beta <= alpha:
                        break
            else:
                if score < best:
                    best, best_move = score, i
                if prune:
                    beta = min(beta, best)
                    if beta <= alpha:
                        break
    return best, best_move


def best_move(board, player, prune=True):
    stats = {"nodes": 0}
    score, move = search(board, player, player, -100, 100, prune, 0, stats)
    return move, score, stats["nodes"]


def random_move(board):
    return random.choice([i for i in range(9) if board[i] == EMPTY])


def play(x_is_perfect=True, o_is_perfect=True, seed=0):
    random.seed(seed)
    board = [EMPTY] * 9
    turn = "X"
    while winner(board) is None and not full(board):
        if turn == "X":
            mv = best_move(board, "X")[0] if x_is_perfect else random_move(board)
        else:
            mv = best_move(board, "O")[0] if o_is_perfect else random_move(board)
        board[mv] = turn
        turn = other(turn)
    return winner(board)


def show(board):
    for r in range(3):
        print("   " + " ".join(board[r * 3:r * 3 + 3]))


def main():
    empty = [EMPTY] * 9
    mv_p, score_p, nodes_p = best_move(empty, "X", prune=True)
    mv_n, score_n, nodes_n = best_move(empty, "X", prune=False)
    print("First move from an empty board")
    print(f"  with alpha-beta : move={mv_p} score={score_p} nodes={nodes_p}")
    print(f"  plain minimax   : move={mv_n} score={score_n} nodes={nodes_n}")
    print(f"  pruning removed {nodes_n - nodes_p} of {nodes_n} nodes "
          f"({100 * (nodes_n - nodes_p) / nodes_n:.1f}%)")

    results = {"X": 0, "O": 0, None: 0}
    for g in range(100):
        results[play(x_is_perfect=True, o_is_perfect=False, seed=g)] += 1
    print(f"\n100 games, perfect X vs random O: X wins {results['X']}, "
          f"O wins {results['O']}, draws {results[None]}")

    print("\nPerfect play against itself:")
    board = [EMPTY] * 9
    turn = "X"
    while winner(board) is None and not full(board):
        board[best_move(board, turn)[0]] = turn
        turn = other(turn)
    show(board)
    print(f"  result: {winner(board) or 'draw'}")


if __name__ == "__main__":
    main()
