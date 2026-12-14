"""Five in a row on a 7x7 board: the rules, and how the arm picks its move.

Our own small engine. The board is a dict ``{(row, col): player}`` with rows and columns from 0 to 6, and the
players ``YOU`` and ``ARM``; a missing point is empty. Five in a row (or more) in a line, across, down or
diagonally, wins; a full board with no five is a draw. Either player may go first.

How the arm picks (the order of the rule follows the open-source g1d-gomoku skill's engine; see the README's
Credits; the code, the scores and the 7x7 board are ours):

1. a move that makes five now;
2. else a move that stops your five next turn (when you have two such points, it blocks one and says so);
3. else a move that leaves it two ways to make five next turn (a fork);
4. else a move that takes the point where you would make such a fork;
5. else the move with the best score: for every line of five points through it, its own pieces in lines you
   have not blocked, and yours in lines it has not blocked, weighted 1, 6, 40 and 300 by how full the line is.
Ties go to the point nearest the centre, then the lowest row and column, so the same board gives the same move.

This is a quick rule, not a search: it looks one move ahead for wins and forks only. On a 7x7 board the first
player has a big edge.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

SIZE = 7
WIN = 5
YOU, ARM = "you", "arm"
Point = tuple[int, int]
Board = Mapping[Point, str]

WEIGHTS = (1, 6, 40, 300)       # by how many of one player's pieces a still-open line of five holds (0 to 3)
DEFENCE = 0.8                   # a point's worth for blocking you, against its worth for the arm's own lines


def other(player: str) -> str:
    return ARM if player == YOU else YOU


def _lines() -> tuple[tuple[Point, ...], ...]:
    out = []
    for r in range(SIZE):
        for c in range(SIZE):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                cells = tuple((r + dr * k, c + dc * k) for k in range(WIN))
                if all(0 <= rr < SIZE and 0 <= cc < SIZE for rr, cc in cells):
                    out.append(cells)
    return tuple(out)


LINES = _lines()                # every line of five points: 60 on a 7x7 board
LINES_THROUGH: dict[Point, tuple[tuple[Point, ...], ...]] = {
    (r, c): tuple(line for line in LINES if (r, c) in line) for r in range(SIZE) for c in range(SIZE)
}


@dataclass(frozen=True)
class Move:
    point: Point
    why: str
    threats: int = 0            # how many points you had to make five next turn


def check_board(board: Board) -> None:
    """Refuses (``ValueError``) a point off the board or a player that is neither ``YOU`` nor ``ARM``."""
    for (r, c), who in board.items():
        if not (0 <= r < SIZE and 0 <= c < SIZE):
            raise ValueError(f"({r}, {c}) is not on the 7x7 board")
        if who not in (YOU, ARM):
            raise ValueError(f"{who!r} is not a player")


def empty_points(board: Board) -> list[Point]:
    return [(r, c) for r in range(SIZE) for c in range(SIZE) if (r, c) not in board]


def winner(board: Board) -> tuple[str, tuple[Point, ...]] | None:
    """``(player, the five points)`` for a five in a row, or None."""
    for line in LINES:
        first = board.get(line[0])
        if first is not None and all(board.get(p) == first for p in line[1:]):
            return first, line
    return None


def is_full(board: Board) -> bool:
    return len(board) >= SIZE * SIZE


def makes_five(board: Board, point: Point, player: str) -> bool:
    """Whether ``player`` playing the empty ``point`` makes five in a row."""
    return any(all(p == point or board.get(p) == player for p in line) for line in LINES_THROUGH[point])


def winning_points(board: Board, player: str, among: Iterable[Point] | None = None) -> set[Point]:
    return {p for p in (empty_points(board) if among is None else among) if makes_five(board, p, player)}


def forks_at(board: Board, point: Point, player: str) -> int:
    """How many points ``player`` could make five on next turn after playing ``point``."""
    after = dict(board)
    after[point] = player
    return len(winning_points(after, player))


def score(board: Board, point: Point, player: str) -> float:
    """The point's worth to ``player``: its open lines for ``player`` and for the other player."""
    mine = theirs = 0.0
    them = other(player)
    for line in LINES_THROUGH[point]:
        held = [board.get(p) for p in line]
        if them not in held:
            mine += WEIGHTS[min(held.count(player), 3)]
        if player not in held:
            theirs += WEIGHTS[min(held.count(them), 3)]
    return mine + DEFENCE * theirs


def _tie_break(point: Point) -> tuple[float, int, int]:
    centre = (SIZE - 1) / 2.0
    return abs(point[0] - centre) + abs(point[1] - centre), point[0], point[1]


def choose(board: Board, player: str = ARM) -> Move:
    """The move for ``player``. Refuses (``ValueError``) a board with a winner already or no empty point."""
    check_board(board)
    if winner(board) is not None:
        raise ValueError("the game is already won")
    points = empty_points(board)
    if not points:
        raise ValueError("the board is full")
    them = other(player)

    def best(candidates: Iterable[Point]) -> Point:
        return min(candidates, key=lambda p: (-score(board, p, player), *_tie_break(p)))

    wins = winning_points(board, player, points)
    if wins:
        return Move(best(wins), "makes five in a row")
    threats = winning_points(board, them, points)
    if threats:
        why = "blocks your five" if len(threats) == 1 else "blocks one of your two ways to make five"
        return Move(best(threats), why, len(threats))
    forks = [p for p in points if forks_at(board, p, player) >= 2]
    if forks:
        return Move(best(forks), "leaves it two ways to make five")
    their_forks = [p for p in points if forks_at(board, p, them) >= 2]
    if their_forks:
        return Move(best(their_forks), "takes the point where you could make two ways to five")
    if not board:
        return Move(best(points), "opens in the centre")
    return Move(best(points), "the best score for its lines and for blocking yours")


def picture(board: Board) -> str:
    """The board as text, row 1 (your side) at the bottom as you see it: ``x`` yours, ``o`` the arm's."""
    from modules.mat import COLUMNS

    rows = []
    for r in reversed(range(SIZE)):
        marks = " ".join({YOU: "x", ARM: "o"}.get(board.get((r, c), ""), ".") for c in range(SIZE))
        rows.append(f"{r + 1} {marks}")
    rows.append("  " + " ".join(COLUMNS[:SIZE]))
    return "\n".join(rows)
