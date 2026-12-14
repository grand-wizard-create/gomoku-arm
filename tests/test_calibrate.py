"""The arm calibration on the fake arm: with no calibration saved the app waits for a typed "calibrate" (and
refuses a game until then); the arm points at A1 and G7,
each typed nudge moves the tip that far in the direction you see across the board, ok saves it, and the arm then
places its pieces on a mat that lies off its outline. Cancel, a nudge too far, and a mat too far off are refused,
a saved calibration the planner refuses is dropped at start, a board with pieces on it is cleared first, and a new
calibration is saved only after every motion on the mat (every carry) passes the planner."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import ModuleType

import pytest
from conftest import Rig, Table, assert_motion_ok, pan_axis_mm

pytest.importorskip("cv2")

from modules import mat  # noqa: E402


def tip_over(r: Rig) -> tuple[float, float, float]:
    """Where the tip is, in the real mat's millimetres."""
    return r.arm.tip_mat(r.arm.joints_deg)


def nudge_to(r: Rig, target_mm: tuple[float, float]) -> None:
    """Types nudges (whole millimetres, at most 10 each) until the tip is over ``target_mm`` on the real mat."""
    for _ in range(12):
        r.run(lambda rig: rig.waiting_for_you())
        x, y, _ = tip_over(r)
        dx, dy = target_mm[0] - x, target_mm[1] - y
        if abs(dx) < 1.0 and abs(dy) < 1.0:
            r.inbox.say("ok")
            return
        if abs(dy) >= 1.0:
            r.inbox.say(f"{'right' if dy > 0 else 'left'} {min(10, round(abs(dy)))}")
        else:
            r.inbox.say(f"{'closer' if dx > 0 else 'away'} {min(10, round(abs(dx)))}")
        r.run(lambda rig: not rig.waiting_for_you())
    raise AssertionError("the nudges didn't get there")


def test_a_first_start_calibrates_and_a_shifted_mat_gets_its_pieces(main: ModuleType, data_dir: Path) -> None:
    table = Table()
    r = Rig(main, data_dir, table=table, calibrated=False)
    ax, ay = pan_axis_mm()
    r.arm.mat_origin = (ax + 4.0, ay - 3.0)                 # the mat lies 4 mm further out and 3 mm to the right
    r.arm.mat_turn = 1.0
    try:
        r.setup()
        assert not r.app.queue                              # nothing moves down by itself at a first start
        assert r.ask("new game") == "not calibrated"
        assert tip_over(r)[2] > 60.0                         # still up at the park
        r.inbox.say("calibrate")
        for corner in mat.CORNERS:
            r.run(lambda rig: rig.waiting_for_you())
            x, y, z = tip_over(r)
            assert z == pytest.approx(20.0, abs=5.0)
            nudge_to(r, mat.point_mm(*corner))
        r.run(lambda rig: rig.idle())
        assert r.app.outcomes == ["not calibrated", "calibrated"]
        saved = json.loads((data_dir / "arm-calibration.json").read_text())
        assert saved["origin_mm"] == pytest.approx([ax + 4.0, ay - 3.0], abs=1.5)
        assert saved["turn_deg"] == pytest.approx(1.0, abs=0.5)
        assert r.app.cal is not None
        r.app.settings.confirm_release = False
        r.ask("new game")
        table.board[(3, 3)] = "you"
        r.inbox.say("your turn")
        r.run(lambda rig: len(rig.app.outcomes) >= 4 and rig.idle())
        assert r.app.outcomes[-1] == "played"
        assert table.board == {(3, 3): "you", (2, 3): "arm"}         # it landed on D3 of the shifted mat
        x, y = r.arm.placed[-1]
        assert math.dist((x, y), mat.point_mm(2, 3)) < 3.0
    finally:
        r.close()
    assert_motion_ok(r.arm, 30.0)


def test_a_nudge_moves_the_tip_that_far_the_way_you_see_it(main: ModuleType, data_dir: Path) -> None:
    r = Rig(main, data_dir, calibrated=False)
    try:
        r.setup()
        r.inbox.say("calibrate")
        r.run(lambda rig: rig.waiting_for_you())
        start = tip_over(r)
        for words, (dx, dy) in (("left 3", (0.0, -3.0)), ("closer 2", (2.0, 0.0)), ("right 5", (0.0, 5.0)),
                                ("away 4", (-4.0, 0.0))):
            before = tip_over(r)
            r.inbox.say(words)
            r.run(lambda rig: not rig.waiting_for_you())
            r.run(lambda rig: rig.waiting_for_you())
            after = tip_over(r)
            assert after[0] - before[0] == pytest.approx(dx, abs=1.0), words
            assert after[1] - before[1] == pytest.approx(dy, abs=1.0), words
        assert math.dist(start[:2], tip_over(r)[:2]) < 3.5
    finally:
        r.close()


def test_cancel_and_a_nudge_too_far(main: ModuleType, data_dir: Path, caplog: pytest.LogCaptureFixture) -> None:
    r = Rig(main, data_dir, calibrated=False)
    try:
        r.setup()
        r.inbox.say("calibrate")
        r.run(lambda rig: rig.waiting_for_you())
        for words in ("left 8", "left 6"):
            r.inbox.say(words)
            r.run(lambda rig: not rig.waiting_for_you())
            r.run(lambda rig: rig.waiting_for_you())
        sent = len(r.arm.targets)
        r.inbox.say("left 10")                                    # 24 mm from the outline: refused, nothing moves
        r.run(lambda rig: rig.waiting_for_you() and "more than 15 mm" in caplog.text)
        assert len(r.arm.targets) == sent
        r.inbox.say("left 20")                                    # one nudge is at most 10 mm
        r.run(lambda rig: rig.waiting_for_you() and "A nudge is 1 to 10 mm" in caplog.text)
        r.inbox.say("cancel")
        r.run(lambda rig: rig.idle())
    finally:
        r.close()
    assert r.app.outcomes == ["calibration cancelled"]
    assert not (data_dir / "arm-calibration.json").exists()
    assert r.arm.joints_deg == pytest.approx(list(r.app.arm.park_deg))
    assert_motion_ok(r.arm, 30.0)


def test_a_mat_turned_too_far_is_refused(main: ModuleType, data_dir: Path, caplog: pytest.LogCaptureFixture) -> None:
    r = Rig(main, data_dir, calibrated=False)
    try:
        r.setup()
        r.inbox.say("calibrate")
        for words in ("left 10", "ok", "right 10", "ok"):
            r.run(lambda rig: rig.waiting_for_you())
            r.inbox.say(words)
            r.run(lambda rig: not rig.waiting_for_you())
        r.run(lambda rig: rig.idle())
    finally:
        r.close()
    assert r.app.outcomes == ["calibration refused"]
    assert "The calibration is refused" in caplog.text
    assert not (data_dir / "arm-calibration.json").exists()


def test_a_saved_calibration_the_planner_refuses_is_dropped(main: ModuleType, data_dir: Path,
                                                            caplog: pytest.LogCaptureFixture) -> None:
    ax, ay = pan_axis_mm()
    (data_dir / "arm-calibration.json").write_text(json.dumps(
        {"robot_type": "hf_so101_follower", "mat": "gomoku-mat-A3", "origin_mm": [ax + 40.0, ay], "turn_deg": 0.0}))
    r = Rig(main, data_dir, calibrated=False)
    try:
        r.setup()
        assert r.app.cal is None
        assert not r.app.queue
    finally:
        r.close()
    assert "Using the mat's outline instead" in caplog.text


def test_the_limits_are_where_the_planner_passes(main: ModuleType) -> None:
    """Along the arm about 5 mm, sideways 15 mm, turned 4 degrees: outside these the mat must move."""
    ax, ay = pan_axis_mm()
    m1, m2 = (mat.point_mm(*c) for c in mat.CORNERS)

    def corners(dx: float, dy: float, turn: float) -> list[tuple[float, float]]:
        a = math.radians(turn)
        return [(ax + dx + math.cos(a) * x - math.sin(a) * y, ay + dy + math.sin(a) * x + math.cos(a) * y)
                for x, y in (m1, m2)]

    for ok in ((4.5, 0.0, 0.0), (-4.5, 0.0, 0.0), (0.0, 14.5, 0.0), (0.0, -14.5, 0.0), (0.0, 0.0, 3.5)):
        cal = main.ArmCalibration.from_corners((ax, ay), corners(*ok))
        assert cal.origin_mm == pytest.approx((ax + ok[0], ay + ok[1]), abs=0.1)
    for bad, words in (((7.0, 0.0, 0.0), "away from the arm"), ((-7.0, 0.0, 0.0), "toward the arm"),
                       ((0.0, 17.0, 0.0), "to one side"), ((0.0, 0.0, 5.0), "turned 5 degrees")):
        with pytest.raises(ValueError, match=words):
            main.ArmCalibration.from_corners((ax, ay), corners(*bad))


def test_a_new_calibration_is_checked_with_every_carry(main: ModuleType, data_dir: Path,
                                                       monkeypatch: pytest.MonkeyPatch,
                                                       caplog: pytest.LogCaptureFixture) -> None:
    """The check after the nudges covers all 735 carries, a few motions a tick (the loop keeps ticking), and one
    refusal anywhere means nothing is saved."""
    seen: list[bool] = []
    real = mat.plans_for_every_point

    def spy(arm, to_table, *, every_carry=False):
        seen.append(every_carry)
        for what, plan in real(arm, to_table, every_carry=every_carry):
            if every_carry and what == "carry from slot 8 to G1":
                def refuse() -> None:
                    raise ValueError("refused for the test")
                yield what, refuse
            else:
                yield what, plan

    monkeypatch.setattr(mat, "plans_for_every_point", spy)
    r = Rig(main, data_dir, calibrated=False)
    try:
        r.setup()
        r.inbox.say("calibrate")
        for _ in mat.CORNERS:
            r.say_when_asked("ok")
            r.run(lambda rig: not rig.waiting_for_you())
        ticks = r.run(lambda rig: rig.idle())
    finally:
        r.close()
    assert True in seen
    assert ticks > 30                                           # the check ran over many ticks, not in one
    assert r.app.outcomes == ["calibration refused"]
    assert "carry from slot 8 to G1: refused for the test" in caplog.text
    assert not (data_dir / "arm-calibration.json").exists() and r.app.cal is None


@pytest.mark.parametrize("robot_type", ["sim_so101_follower", "hf_so101_follower"])
def test_pieces_on_the_board_are_cleared_before_the_pointer_goes_down(main: ModuleType, data_dir: Path,
                                                                      robot_type: str,
                                                                      caplog: pytest.LogCaptureFixture) -> None:
    from conftest import write_settings

    write_settings(data_dir, confirm_release=False, rehearse=True)
    r = Rig(main, data_dir, robot_type=robot_type, camera=None, calibrated=False)
    lowest: list[float] = []
    try:
        r.ask("new game")
        r.play("a1")
        assert r.app.game.board.get((0, 0)) == "you"
        sent = len(r.arm.targets)
        assert r.ask("calibrate") == "refused: pieces on the board"
        assert len(r.arm.targets) == sent                       # the arm didn't move
        assert "Take every piece off the board" in caplog.text and "A1" in caplog.text
        r.inbox.say("calibrate")                                # the board is clear now: it goes ahead
        r.run(lambda rig: rig.waiting_for_you())
        lowest.append(tip_over(r)[2])
        assert r.app.game is None
        r.inbox.say("cancel")
        r.run(lambda rig: rig.idle())
    finally:
        r.close()
    assert "ends here for the calibration" in caplog.text
    assert "A1 and G7 must be clear" in caplog.text
    assert lowest[0] == pytest.approx(20.0, abs=5.0)
    assert r.app.outcomes[-1] == "calibration cancelled"
