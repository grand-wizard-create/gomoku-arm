"""The arm's motions for Gomoku Player, planned and checked before anything moves.

Every motion is a list of the SDK's motion ``Segment``, built only from this file's constants and a point
on the mat (already turned into a table point by the arm calibration). Nothing typed and nothing a model
says is a speed, an angle or a height. Each plan is checked before it is handed back:

- every pose is solved and checked by the SDK's ``SO101Planner``: the tip within 5 mm of its target by two
  kinematics, the gripper's lean (10 degrees at the piece, 15 on the way down, 20 above), the joint envelope,
  and four points of the arm 15 mm above the table at each pose and along every path, sampled every degree;
- this file adds one check of its own (``check_clear``): every leg in the air ends with the gripper's tip at
  least ``CLEAR_MM`` above the table and never goes lower on the way (nor, leaving a low pose, lower than where
  it starts), so a piece it carries (hanging about 20 mm under the tip) passes over the pieces standing on the
  board (30 mm tall). The planner does not see pieces. From a low pose, the way back first rises straight up.

Heights are of the gripper's tip above the table, in mm. A piece is picked with the tip at ``GRASP_MM`` and
let go with the tip at ``RELEASE_MM``, so it lands from about 2 mm. Speeds are only the SDK's named ones,
capped for the loop rate with ``speed()``. The layout of this file follows Tell It's ``arms.py`` (our own
app); the heights, openings and the clearance check are this app's.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

SO101 = "hf_so101_follower"

CARRY_MM = 75.0             # above a point or a slot, and every carry between them
STEPS_MM = (60.0, 45.0, 30.0)   # the way down and up, one pose each
GRASP_MM = 20.0             # the tip closes on a piece this high (pieces are about 30 mm tall)
RELEASE_MM = 22.0           # and lets it go this high over the board
POINTER_MM = 20.0           # the calibration pointer's height over a corner
CLEAR_MM = 65.0             # the tip never goes lower than this on a leg in the air

GRIP_OPEN = 0.35            # open around a 12 mm piece (not measured on a real gripper)
GRIP_SHUT = 0.0
GRIP_POINT = 0.1            # nearly closed: the calibration pointer, and parked
GRIP_SETTLE_S = 0.3
HELD_MIN_OPENING = 0.05     # after closing, an opening at least this wide means a piece is held

# Parked: the arm up over its base, out of the camera's view of the board (Tell It's look pose).
PARK_DEG: tuple[float, ...] = (0.0, -60.0, -35.0, 85.0, 0.0)

# Leg labels whose paths ``check_clear`` checks (between two poses both high, or from and to the park).
AIR_LABELS = frozenset({"to the rack", "carrying", "to park", "to the corner", "back to the rack"})


class Refused(ValueError):
    """A motion the arm won't make; one line a person can read."""


class PieceArm:
    """Plans for the SO-101 follower: park, pick from a slot, lower over a point, let go, put back, point."""

    robot_type = SO101

    def __init__(self, planner: Any, rate_hz: float) -> None:
        from monorobot.sdk import motion

        self.motion = motion
        self.planner = planner
        self.rate_hz = float(rate_hz)
        self.air = motion.speed(motion.AIR_DEG_S, rate_hz)
        self.carry = motion.speed(motion.CARRY_DEG_S, rate_hz)
        self.near = motion.speed(motion.NEAR_DEG_S, rate_hz)
        self.envelope = motion.envelope_for(SO101)
        ax, ay = (v * 1000.0 for v in planner.kin.pan_axis_xy)
        self.pan_axis_mm = (float(ax), float(ay))
        self.park_deg = PARK_DEG
        self._solved: dict[tuple[float, float, float, str], tuple[float, ...]] = {}

    # ---- poses

    def seg(self, goal: Sequence[float], grip: float, speed: float, label: str, *, hold_s: float = 0.0) -> Any:
        return self.motion.Segment(tuple(float(v) for v in goal), grip, speed, label, hold_s=hold_s)

    def _pan_hint(self, xy: Sequence[float]) -> float:
        ax, ay = self.pan_axis_mm
        lo, hi = self.envelope["shoulder_pan"]
        return min(max(-math.degrees(math.atan2(xy[1] - ay, xy[0] - ax)), lo), hi)

    def solve(self, xy: Sequence[float], z_mm: float, kind: str) -> tuple[float, ...]:
        """The planner's checked pose for the tip at ``(x, y, z_mm)``; the same target is solved once."""
        key = (round(float(xy[0]), 3), round(float(xy[1]), 3), float(z_mm), kind)
        if key not in self._solved:
            try:
                self._solved[key] = tuple(self.planner.solve((key[0], key[1], key[2]), kind=kind,
                                                             pan_hint_deg=self._pan_hint(key[:2])))
            except ValueError as exc:       # the SDK's PlanError is a ValueError
                raise Refused(str(exc)) from None
        return self._solved[key]

    def tip_mm(self, joints_deg: Sequence[float]) -> tuple[float, float, float]:
        p = self.planner.kin.tip(joints_deg)[:3, 3] * 1000.0
        return float(p[0]), float(p[1]), float(p[2])

    # ---- checks

    def lowest_tip_mm(self, a: Sequence[float], b: Sequence[float]) -> float:
        """The tip's lowest height on the straight joint-space line from ``a`` to ``b``, sampled every degree."""
        a_, b_ = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        n = max(2, int(math.ceil(float(np.max(np.abs(b_ - a_))))) + 1)
        return min(self.tip_mm(a_ + (b_ - a_) * t)[2] for t in np.linspace(0.0, 1.0, n))

    def check_clear(self, start: Sequence[float], segments: Sequence[Any], label: str) -> None:
        """Every leg in the air (``AIR_LABELS``) ends with the tip ``CLEAR_MM`` above the table and stays that high
        on the way; a leg that starts lower may not go lower than where it starts."""
        here = tuple(start)
        for seg in segments:
            if seg.label in AIR_LABELS:
                end = self.tip_mm(seg.goal_deg)[2]
                if end < CLEAR_MM - 1e-6:
                    raise Refused(f"{label}, {seg.label}: it would end {end:.0f} mm above the table, under the "
                                  f"{CLEAR_MM:.0f} mm that clears the pieces")
                floor = min(CLEAR_MM, self.tip_mm(here)[2] - 1.0)
                low = self.lowest_tip_mm(here, seg.goal_deg)
                if low < floor - 1e-6:
                    raise Refused(f"{label}, {seg.label}: the gripper would pass {low:.0f} mm above the table, "
                                  f"under the {floor:.0f} mm that clears the pieces")
            here = seg.goal_deg

    def check(self, start: Sequence[float], segments: Sequence[Any], label: str) -> None:
        try:
            self.planner.check_start(tuple(start), segments[0].goal_deg)
            self.planner.check_pose(segments[0].goal_deg, kind=segments[0].label)
            self.planner.check_motion(segments[0].goal_deg, segments[1:], label)
        except ValueError as exc:
            raise Refused(str(exc)) from None
        self.check_clear(start, segments, label)

    def _done(self, start: Sequence[float], segments: list[Any], label: str) -> list[Any]:
        self.check(start, segments, label)
        return segments

    # ---- plans

    def _park(self) -> Any:
        return self.seg(self.park_deg, GRIP_POINT, self.air, "to park")

    def _rise(self, start: Sequence[float], grip: float) -> list[Any]:
        """From a pose with the tip under ``CLEAR_MM``: straight up to ``CARRY_MM`` over where the tip is."""
        x, y, z = self.tip_mm(start)
        if z >= CLEAR_MM - 1e-6:
            return []
        return [self.seg(self.solve((x, y), CARRY_MM, "hover"), grip, self.near, "rising")]

    def plan_park(self, start: Sequence[float], grip: float = GRIP_POINT) -> list[Any]:
        """From anywhere: straight up first if the tip is low, then park. ``grip`` is held while rising (pass the
        current opening, so jaws open around a piece don't close on it on the way up); it closes to
        ``GRIP_POINT`` only on the way to the park."""
        return self._done(start, [*self._rise(start, grip), self._park()], "park")

    def _down(self, xy: Sequence[float], bottom_mm: float, bottom_kind: str, grip: float, label: str) -> list[Any]:
        segs = [self.seg(self.solve(xy, z, "descent"), grip, self.near, label) for z in STEPS_MM]
        segs.append(self.seg(self.solve(xy, bottom_mm, bottom_kind), grip, self.near, label))
        return segs

    def _up(self, xy: Sequence[float], grip: float, label: str) -> list[Any]:
        segs = [self.seg(self.solve(xy, z, "descent"), grip, self.near, label) for z in reversed(STEPS_MM)]
        segs.append(self.seg(self.solve(xy, CARRY_MM, "hover"), grip, self.near, label))
        return segs

    def plan_pick(self, slot_xy: Sequence[float], start: Sequence[float]) -> list[Any]:
        """From anywhere high (parked, say): over the slot, down, close on the piece, back up over the slot."""
        above = self.solve(slot_xy, CARRY_MM, "hover")
        segs = [self.seg(above, GRIP_OPEN, self.air, "to the rack")]
        segs += self._down(slot_xy, GRASP_MM, "grasp", GRIP_OPEN, "down to the piece")
        segs.append(self.seg(segs[-1].goal_deg, GRIP_SHUT, self.near, "closing", hold_s=GRIP_SETTLE_S))
        segs += self._up(slot_xy, GRIP_SHUT, "lifting")
        return self._done(start, segs, "pick")

    def plan_lower(self, point_xy: Sequence[float], start: Sequence[float]) -> list[Any]:
        """Holding a piece over its slot: carry it over the point and lower it until it nearly touches."""
        segs = [self.seg(self.solve(point_xy, CARRY_MM, "hover"), GRIP_SHUT, self.carry, "carrying")]
        segs += self._down(point_xy, RELEASE_MM, "grasp", GRIP_SHUT, "lowering")
        return self._done(start, segs, "lower")

    def plan_release(self, point_xy: Sequence[float], start: Sequence[float]) -> list[Any]:
        """Lowered over the point: open, rise straight up, park."""
        segs = [self.seg(start, GRIP_OPEN, self.near, "letting go", hold_s=GRIP_SETTLE_S)]
        segs += self._up(point_xy, GRIP_OPEN, "up from the board")
        segs.append(self._park())
        return self._done(start, segs, "release")

    def plan_put_back(self, point_xy: Sequence[float], slot_xy: Sequence[float], start: Sequence[float]) -> list[Any]:
        """Lowered over a point and told no: lift the piece, carry it back over its slot, set it down, park."""
        segs = self._up(point_xy, GRIP_SHUT, "lifting")
        segs.append(self.seg(self.solve(slot_xy, CARRY_MM, "hover"), GRIP_SHUT, self.carry, "back to the rack"))
        segs += self._down(slot_xy, RELEASE_MM, "grasp", GRIP_SHUT, "lowering")
        segs.append(self.seg(segs[-1].goal_deg, GRIP_OPEN, self.near, "letting go", hold_s=GRIP_SETTLE_S))
        segs += self._up(slot_xy, GRIP_OPEN, "up from the board")
        segs.append(self._park())
        return self._done(start, segs, "put back")

    def plan_let_go(self, start: Sequence[float]) -> list[Any]:
        """Open where the arm is (after a grasp that held nothing, or a stop), rise if low, park."""
        segs = [self.seg(start, GRIP_OPEN, self.near, "letting go"), *self._rise(start, GRIP_OPEN), self._park()]
        return self._done(start, segs, "letting go")

    def plan_pointer(self, xy: Sequence[float], start: Sequence[float]) -> list[Any]:
        """The calibration pointer, from parked: over the corner, then down until the tip is just above it."""
        segs = [self.seg(self.solve(xy, CARRY_MM, "hover"), GRIP_POINT, self.air, "to the corner")]
        segs += self._down(xy, POINTER_MM, "grasp", GRIP_POINT, "pointing")
        return self._done(start, segs, "calibration")

    def plan_nudge(self, xy: Sequence[float], start: Sequence[float]) -> list[Any]:
        """The pointer, from where it points now, to a point a few mm away at the same height."""
        segs = [self.seg(self.solve(xy, POINTER_MM, "grasp"), GRIP_POINT, self.near, "pointing")]
        return self._done(start, segs, "calibration")

    def plan_pointer_up(self, xy: Sequence[float], start: Sequence[float]) -> list[Any]:
        """The pointer, from just above a corner: straight up, then park."""
        segs = self._up(xy, GRIP_POINT, "up from the board")
        segs.append(self._park())
        return self._done(start, segs, "calibration")
