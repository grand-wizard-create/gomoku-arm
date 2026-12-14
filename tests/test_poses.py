"""Every pose and path the app can send passes the SDK's SO-101 planner and this app's own rules: picks from every
slot, the carry, lowering, release and put-back at every point, letting go after an empty grasp, the park, and the
calibration pointer with its nudges. Speeds are only the SDK's named ones, goals stay inside the envelope, the
wrist is never turned, the gripper only takes the app's fixed openings, legs in the air keep the tip clear of the
pieces, and the motion keeps to one small step a tick at 30 Hz."""

from __future__ import annotations

from typing import Any

import pytest
from conftest import REST_DEG, pan_axis_mm, shared_arm
from monorobot.sdk import motion

from modules import arms, mat

RATE_HZ = 30.0


@pytest.fixture(scope="module")
def arm() -> arms.PieceArm:
    return shared_arm()


def table(p: tuple[float, float]) -> tuple[float, float]:
    ax, ay = pan_axis_mm()
    return ax + p[0], ay + p[1]


def assert_plan_ok(arm: arms.PieceArm, start: list[float] | tuple[float, ...], segments: list[Any]) -> None:
    named = {motion.speed(motion.AIR_DEG_S, RATE_HZ), motion.speed(motion.CARRY_DEG_S, RATE_HZ),
             motion.speed(motion.NEAR_DEG_S, RATE_HZ)}
    for seg in segments:
        assert seg.deg_per_s in named, seg
        assert motion.inside_envelope(seg.goal_deg, arm.envelope), seg
        assert seg.goal_deg[4] == 0.0, seg                      # the wrist is never turned
        assert seg.gripper in (arms.GRIP_OPEN, arms.GRIP_SHUT, arms.GRIP_POINT), seg
    arm.planner.check_motion(segments[0].goal_deg, segments[1:], "again")
    arm.check_clear(start, segments, "again")
    runner = motion.MotionRunner(start, 0.1, segments, RATE_HZ)
    prev = list(start)
    while (tick := runner.step()) is not None:
        assert max(abs(a - b) for a, b in zip(prev, tick.joints_deg, strict=True)) <= 1.5 + 1e-9
        prev = tick.joints_deg


def test_the_park_from_rest(arm: arms.PieceArm) -> None:
    plan = arm.plan_park(list(REST_DEG))
    assert_plan_ok(arm, list(REST_DEG), plan)
    assert plan[-1].goal_deg == arms.PARK_DEG


@pytest.mark.parametrize("slot", range(15))
def test_every_slot_pick_lower_release_and_put_back(arm: arms.PieceArm, slot: int) -> None:
    """From every slot, a piece to the board's corners and middle, let go there, and put back from there."""
    pick = arm.plan_pick(table(mat.RACK[slot]), arms.PARK_DEG)
    assert_plan_ok(arm, arms.PARK_DEG, pick)
    labels = [s.label for s in pick]
    assert labels[0] == "to the rack" and "closing" in labels and labels[-1] == "lifting"
    grasp = next(s for s in pick if s.label == "closing")
    tip = arm.tip_mm(grasp.goal_deg)
    assert tip[2] == pytest.approx(arms.GRASP_MM, abs=5.0)
    assert arm.planner.tilt_deg(grasp.goal_deg) <= 10.0 + 1e-6
    for point in ((0, 0), (0, 6), (3, 3), (6, 0), (6, 6)):
        xy = table(mat.point_mm(*point))
        lower = arm.plan_lower(xy, pick[-1].goal_deg)
        assert_plan_ok(arm, pick[-1].goal_deg, lower)
        low = lower[-1].goal_deg
        assert arm.tip_mm(low)[2] == pytest.approx(arms.RELEASE_MM, abs=5.0)
        assert arm.planner.tilt_deg(low) <= 10.0 + 1e-6
        release = arm.plan_release(xy, low)
        assert_plan_ok(arm, low, release)
        assert release[0].label == "letting go" and release[-1].goal_deg == arms.PARK_DEG
        back = arm.plan_put_back(xy, table(mat.RACK[slot]), low)
        assert_plan_ok(arm, low, back)
        assert back[-1].goal_deg == arms.PARK_DEG


@pytest.mark.parametrize("point", mat.all_points())
def test_every_point_from_the_first_slot(arm: arms.PieceArm, point: tuple[int, int]) -> None:
    pick = arm.plan_pick(table(mat.RACK[0]), arms.PARK_DEG)
    xy = table(mat.point_mm(*point))
    lower = arm.plan_lower(xy, pick[-1].goal_deg)
    assert_plan_ok(arm, pick[-1].goal_deg, lower)
    x, y, _ = arm.tip_mm(lower[-1].goal_deg)
    assert abs(x - xy[0]) <= 5.0 and abs(y - xy[1]) <= 5.0          # the planner's 5 mm, as it checks
    assert_plan_ok(arm, lower[-1].goal_deg, arm.plan_release(xy, lower[-1].goal_deg))


def test_letting_go_after_an_empty_grasp(arm: arms.PieceArm) -> None:
    pick = arm.plan_pick(table(mat.RACK[7]), arms.PARK_DEG)
    plan = arm.plan_let_go(pick[-1].goal_deg)
    assert_plan_ok(arm, pick[-1].goal_deg, plan)
    assert plan[0].gripper == arms.GRIP_OPEN and plan[-1].goal_deg == arms.PARK_DEG


@pytest.mark.parametrize("corner", mat.CORNERS)
def test_the_calibration_pointer_and_its_nudges(arm: arms.PieceArm, corner: tuple[int, int]) -> None:
    xy = table(mat.point_mm(*corner))
    down = arm.plan_pointer(xy, arms.PARK_DEG)
    assert_plan_ok(arm, arms.PARK_DEG, down)
    assert all(s.gripper == arms.GRIP_POINT for s in down)
    here = down[-1].goal_deg
    assert arm.tip_mm(here)[2] == pytest.approx(arms.POINTER_MM, abs=5.0)
    for dx, dy in ((10.0, 0.0), (-10.0, 0.0), (0.0, 10.0), (0.0, -10.0), (7.0, 7.0)):
        nudge = arm.plan_nudge((xy[0] + dx, xy[1] + dy), here)
        assert_plan_ok(arm, here, nudge)
        assert len(nudge) == 1 and nudge[0].deg_per_s == motion.speed(motion.NEAR_DEG_S, RATE_HZ)
    up = arm.plan_pointer_up(xy, here)
    assert_plan_ok(arm, here, up)
    assert up[-1].goal_deg == arms.PARK_DEG


def test_the_clearance_check_refuses_a_leg_that_sweeps_low(arm: arms.PieceArm) -> None:
    """A carry that ends low over a point, or dips on its way between two high poses, would drag the piece across
    the board: the app's own check refuses it, though the planner (which sees no pieces) passes it."""
    high_a = arm.solve(table(mat.point_mm(0, 0)), arms.CARRY_MM, "hover")
    low_b = arm.solve(table(mat.point_mm(0, 6)), arms.RELEASE_MM, "grasp")
    seg = arm.seg(low_b, arms.GRIP_SHUT, arm.carry, "carrying")
    arm.planner.check_motion(high_a, [seg], "low carry")             # the planner alone lets it through
    with pytest.raises(arms.Refused, match="clears the pieces"):
        arm.check_clear(high_a, [seg], "low carry")
    high_b = arm.solve(table(mat.point_mm(0, 6)), arms.CARRY_MM, "hover")
    arm.check_clear(high_a, [arm.seg(high_b, arms.GRIP_SHUT, arm.carry, "carrying")], "carry")


def test_from_a_low_pose_the_way_back_rises_first(arm: arms.PieceArm) -> None:
    low = arm.solve(table(mat.point_mm(0, 0)), arms.RELEASE_MM, "grasp")
    for plan in (arm.plan_park(low), arm.plan_let_go(low)):
        assert_plan_ok(arm, low, plan)
        rising = next(s for s in plan if s.label == "rising")
        assert arm.tip_mm(rising.goal_deg)[2] == pytest.approx(arms.CARRY_MM, abs=5.0)
        assert plan[-1].goal_deg == arms.PARK_DEG
    assert [s.label for s in arm.plan_park(arms.PARK_DEG)] == ["to park"]


def test_rising_from_around_a_piece_keeps_the_jaws_open(arm: arms.PieceArm) -> None:
    """After a stop low over a slot (jaws open around a piece), the jaws stay open on the way up and close only
    on the way to the park, high above the pieces."""
    low = arm.solve(table(mat.RACK[0]), 26.0, "descent")
    plan = arm.plan_park(low, arms.GRIP_OPEN)
    assert [(s.label, s.gripper) for s in plan] == [("rising", arms.GRIP_OPEN), ("to park", arms.GRIP_POINT)]


def test_a_point_out_of_reach_is_refused_and_nothing_is_planned(arm: arms.PieceArm) -> None:
    with pytest.raises(arms.Refused):
        arm.plan_lower(table((330.0, 0.0)), arms.PARK_DEG)
    with pytest.raises(arms.Refused):
        arm.plan_pick(table((60.0, 0.0)), arms.PARK_DEG)              # on the arm's own base
