"""Reading what you type, the nudges, the tiebreak's answer (the schema's field, else a word in its text), the
settings, and the arm calibration from two corners (with its refusals)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import ModuleType

import pytest
from conftest import pan_axis_mm, write_settings

from modules import mat


@pytest.mark.parametrize(("text", "expected"), [
    ("stop", ("stop", "")), ("Stop!", ("stop", "")), ("wait", ("stop", "")), ("halt", ("stop", "")),
    ("new game", ("new", "")), ("New", ("new", "")), ("play", ("new", "")),
    ("your turn", ("turn", "")), ("Your turn.", ("turn", "")), ("go", ("turn", "")), ("done", ("turn", "")),
    ("d4", ("point", "d4")), ("D4", ("point", "d4")), ("I played c5", ("point", "c5")), ("on g7", ("point", "g7")),
    ("a 1", ("point", "a1")),
    ("ok", ("ok", "")), ("OK", ("ok", "")), ("yes", ("ok", "")), ("release", ("ok", "")),
    ("no", ("no", "")), ("cancel", ("no", "")), ("put it back", ("no", "")),
    ("left 2", ("nudge", "left 2")), ("closer 1.5 mm", ("nudge", "closer 1.5 mm")), ("away", ("nudge", "away")),
    ("calibrate", ("calibrate", "")), ("refilled", ("refilled", "")), ("board", ("board", "")),
    ("h9", ("help", "")), ("what is gomoku?", ("help", "")), ("", ("", "")), ("   ", ("", "")),
])
def test_messages(main: ModuleType, text: str, expected: tuple[str, str]) -> None:
    assert main.parse_message(text) == expected


@pytest.mark.parametrize(("text", "expected"), [
    ("left 2", (0.0, -2.0)), ("right 3", (0.0, 3.0)), ("closer 1", (1.0, 0.0)), ("toward me 4", (4.0, 0.0)),
    ("away 2.5", (-2.5, 0.0)), ("farther 10", (-10.0, 0.0)), ("left", (0.0, -1.0)), ("Right 2 mm", (0.0, 2.0)),
    ("left 11", None), ("left 0", None), ("up 2", None), ("2 left", None), ("left -2", None),
])
def test_nudges_are_millimetres_as_you_see_them(main: ModuleType, text: str,
                                                 expected: tuple[float, float] | None) -> None:
    assert main.parse_nudge(text) == expected


def test_the_tiebreak_answer(main: ModuleType) -> None:
    assert main.read_tiebreak({"piece": "yes"}) == "yes"
    assert main.read_tiebreak({"piece": "no"}, "yes") == "no"
    assert main.read_tiebreak({"piece": "maybe"}, "I think yes, a peg.") == "yes"
    assert main.read_tiebreak(None, "No piece there.") == "no"
    assert main.read_tiebreak(None, "") == "unsure"
    assert main.read_tiebreak("yes", "hard to say") == "unsure"


def test_settings(main: ModuleType, data_dir: Path) -> None:
    settings, notes = main.load_settings(data_dir / "settings.json")
    assert settings == main.Settings() and notes == []
    assert settings.confirm_release is True and settings.arm_first is False and settings.rehearse is False
    assert settings.game_budget_usd == 0.05 and settings.run_budget_usd == 0.50
    write_settings(data_dir, arm_first=True, confirm_release=False, game_budget_usd=0.2, run_budget_usd=9,
                   rehearse="yes", colour="red")
    settings, notes = main.load_settings(data_dir / "settings.json")
    assert settings.arm_first is True and settings.confirm_release is False and settings.game_budget_usd == 0.2
    assert settings.run_budget_usd == 0.50 and settings.rehearse is False
    assert len(notes) == 3 and any("'colour' is not a setting" in n for n in notes)
    (data_dir / "settings.json").write_text("[1, 2]")
    assert main.load_settings(data_dir / "settings.json")[1] == ["settings.json is not a JSON object; using the "
                                                                 "defaults."]
    (data_dir / "settings.json").write_text("{nope")
    assert "can't be read" in main.load_settings(data_dir / "settings.json")[1][0]


def corners_at(origin: tuple[float, float], turn_deg: float, scale: float = 1.0) -> list[tuple[float, float]]:
    a = math.radians(turn_deg)
    out = []
    for r, c in mat.CORNERS:
        x, y = (v * scale for v in mat.point_mm(r, c))
        out.append((origin[0] + math.cos(a) * x - math.sin(a) * y, origin[1] + math.sin(a) * x + math.cos(a) * y))
    return out


def test_the_calibration_from_two_corners(main: ModuleType) -> None:
    axis = pan_axis_mm()
    cal = main.ArmCalibration.from_corners(axis, corners_at(axis, 0.0))
    assert cal.origin_mm == pytest.approx(axis, abs=0.01) and cal.turn_deg == pytest.approx(0.0, abs=1e-3)
    moved = (axis[0] + 6.0, axis[1] - 4.0)
    cal = main.ArmCalibration.from_corners(axis, corners_at(moved, 3.0))
    assert cal.origin_mm == pytest.approx(moved, abs=0.01) and cal.turn_deg == pytest.approx(3.0, abs=1e-3)
    for p in mat.all_points():
        a = math.radians(3.0)
        x, y = mat.point_mm(*p)
        expected = (moved[0] + math.cos(a) * x - math.sin(a) * y, moved[1] + math.sin(a) * x + math.cos(a) * y)
        assert cal.to_table((x, y)) == pytest.approx(expected, abs=0.02)        # stored to 0.01 mm


@pytest.mark.parametrize(("origin", "turn", "scale", "words"), [
    ((0.0, 0.0), 0.0, 0.94, "printed at 100%"),
    ((0.0, 0.0), 0.0, 1.06, "printed at 100%"),
    ((0.0, 0.0), 12.0, 1.0, "turned 12 degrees"),
    ((20.0, 0.0), 0.0, 1.0, "stand the arm's base on its outline"),
])
def test_the_calibration_refuses_a_mat_that_is_off(main: ModuleType, origin: tuple[float, float], turn: float,
                                                   scale: float, words: str) -> None:
    axis = pan_axis_mm()
    with pytest.raises(ValueError, match=words):
        main.ArmCalibration.from_corners(axis, corners_at((axis[0] + origin[0], axis[1] + origin[1]), turn, scale))


def test_the_calibration_file(main: ModuleType, data_dir: Path) -> None:
    path = data_dir / "arm-calibration.json"
    cal = main.ArmCalibration((40.0, 2.0), -1.5)
    path.write_text(json.dumps(cal.to_json()))
    assert main.ArmCalibration.load(path) == cal
    for bad in ({**cal.to_json(), "robot_type": "lynxmotion_al5d"}, {**cal.to_json(), "mat": "a 9x9 mat"},
                {**cal.to_json(), "turn_deg": "NaN"}, {"origin_mm": [1]}, [1, 2]):
        path.write_text(json.dumps(bad))
        assert main.ArmCalibration.load(path) is None, bad
    path.write_text("{")
    assert main.ArmCalibration.load(path) is None
    assert main.ArmCalibration.load(data_dir / "none.json") is None
