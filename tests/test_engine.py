"""The 7x7 engine: the rules (five in a row in every direction, a full board), and the arm's move rule (win, block,
fork, block a fork, score, centre), which always picks a legal point and the same one for the same board."""

from __future__ import annotations

import itertools
import random

import pytest

from modules import engine
from modules.engine import ARM, YOU


def board(**marks: str) -> dict[tuple[int, int], str]:
    """``board(you="a1 b1", arm="d4")``: points named as on the mat (column letter, row number)."""
    from modules.mat import parse_point

    out = {}
    for who, names in marks.items():
        for name in names.split():
            point = parse_point(name)
            assert point is not None, name
            out[point] = YOU if who == "you" else ARM
    return out


def name(point: tuple[int, int]) -> str:
    from modules.mat import point_name

    return point_name(*point)


def test_there_are_60_lines_of_five_on_a_7x7_board() -> None:
    assert len(engine.LINES) == 60
    assert all(len(line) == 5 for line in engine.LINES)
    assert sum(len(v) for v in engine.LINES_THROUGH.values()) == 60 * 5
    assert len(engine.LINES_THROUGH[(3, 3)]) == 12 and len(engine.LINES_THROUGH[(0, 0)]) == 3


@pytest.mark.parametrize("names", ["a1 b1 c1 d1 e1", "c3 c4 c5 c6 c7", "a1 b2 c3 d4 e5", "g1 f2 e3 d4 c5",
                                   "c7 d6 e5 f4 g3"])
def test_five_in_a_row_wins_in_every_direction(names: str) -> None:
    b = board(you=names, arm="g7" if "g7" not in names else "a7")
    won = engine.winner(b)
    assert won is not None and won[0] == YOU
    assert sorted(name(p).lower() for p in won[1]) == sorted(names.split())


def test_four_in_a_row_and_a_broken_five_do_not_win() -> None:
    assert engine.winner(board(you="a1 b1 c1 d1")) is None
    assert engine.winner(board(you="a1 b1 c1 d1 f1")) is None
    assert engine.winner(board(you="a1 b1 c1 d1", arm="e1")) is None


def test_a_full_board_with_no_five_is_full_and_has_no_winner() -> None:
    # pairs of the same player along each row, shifted by two every row: no five anywhere
    b = {(r, c): (YOU if (c + 2 * r) % 4 < 2 else ARM) for r in range(7) for c in range(7)}
    assert engine.is_full(b) and engine.winner(b) is None
    with pytest.raises(ValueError, match="full"):
        engine.choose(b)


def test_choose_refuses_a_won_board_and_bad_input() -> None:
    with pytest.raises(ValueError, match="already won"):
        engine.choose(board(you="a1 b1 c1 d1 e1", arm="a2 b2 c2 d2"))
    with pytest.raises(ValueError, match="not on the 7x7 board"):
        engine.choose({(7, 0): YOU})
    with pytest.raises(ValueError, match="not a player"):
        engine.choose({(0, 0): "black"})


def test_the_arm_opens_in_the_centre_and_answers_next_to_your_first_piece() -> None:
    first = engine.choose({})
    assert first.point == (3, 3) and first.why == "opens in the centre"
    second = engine.choose(board(you="d4"))
    assert max(abs(a - b) for a, b in zip(second.point, (3, 3), strict=True)) == 1


def test_a_win_comes_before_a_block() -> None:
    move = engine.choose(board(arm="a7 b7 c7 d7", you="a1 b1 c1 d1 g4"))
    assert name(move.point) == "E7" and move.why == "makes five in a row"


def test_it_blocks_your_four() -> None:
    move = engine.choose(board(you="b2 c3 d4 e5", arm="a1 g7 a6"))
    assert name(move.point) == "F6" and move.why == "blocks your five" and move.threats == 1
    move = engine.choose(board(you="c1 c2 c3 c4", arm="a7 b7 g1"))
    assert name(move.point) == "C5"


def test_with_two_of_your_fives_open_it_blocks_one_and_says_so() -> None:
    move = engine.choose(board(you="b2 c3 d4 e5", arm="a7 g7 a6"))
    assert name(move.point) in ("A1", "F6") and move.threats == 2
    move = engine.choose(board(you="b3 c3 d3 e3 b5 c5 d5 e5", arm="a3 a5 g7 g6 g1 a1 a7 g2"))
    assert move.why == "blocks one of your two ways to make five" and move.threats == 2


def test_it_makes_a_fork_when_it_can() -> None:
    # the arm's three across and three down meet at D4's corner: one point leaves two ways to five
    b = board(arm="a4 b4 c4 e1 e2 e3", you="g7 g6 f7 a7 b7 a6")
    move = engine.choose(b)
    after = dict(b)
    after[move.point] = ARM
    assert len(engine.winning_points(after, ARM)) >= 2, (name(move.point), move.why)


def test_it_takes_your_fork_point() -> None:
    b = board(you="a4 b4 c4 e1 e2 e3", arm="g7 g6 f7 a7 b7 a6")
    move = engine.choose(b)
    assert move.why in ("takes the point where you could make two ways to five", "blocks your five")
    after = dict(b)
    after[move.point] = ARM
    after_you = {p: YOU for p in engine.empty_points(after)}
    assert all(engine.forks_at(after, p, YOU) < 2 for p in after_you), name(move.point)


def test_the_same_board_gives_the_same_move() -> None:
    rng = random.Random(7)
    for _ in range(30):
        points = rng.sample([(r, c) for r in range(7) for c in range(7)], 10)
        b = {p: (YOU if i % 2 else ARM) for i, p in enumerate(points)}
        if engine.winner(b) is not None:
            continue
        assert engine.choose(b) == engine.choose(dict(reversed(list(b.items()))))


def test_whole_games_against_a_random_player_always_end_and_every_move_is_legal() -> None:
    rng = random.Random(3)
    results = {"you": 0, "arm": 0, "draw": 0}
    for _game, arm_first in itertools.product(range(20), (False, True)):
        b: dict[tuple[int, int], str] = {}
        turn = ARM if arm_first else YOU
        while True:
            if turn == ARM:
                point = engine.choose(b, ARM).point
            else:
                point = rng.choice(engine.empty_points(b))
            assert point not in b
            b[point] = turn
            won = engine.winner(b)
            if won is not None:
                results[won[0]] += 1
                break
            if engine.is_full(b):
                results["draw"] += 1
                break
            turn = engine.other(turn)
    assert results["arm"] >= 35, results          # a quick rule, but it beats random moves


def test_the_board_picture_has_your_side_at_the_bottom() -> None:
    text = engine.picture(board(you="a1", arm="g7"))
    lines = text.splitlines()
    assert lines[0] == "7 . . . . . . o"
    assert lines[6] == "1 x . . . . . ."
    assert lines[7] == "  A B C D E F G"
