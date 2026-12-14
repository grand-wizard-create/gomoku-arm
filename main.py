"""Gomoku Player: play five in a row against the SO-101 on a printed 7x7 board.

You and the arm take turns putting pieces on the points of a printed mat. Each turn:

1. You put your piece on a point and type ``your turn``.
2. The arm is parked, out of the front camera's view. The app takes one picture once the arm has been still
   for half a second, finds the mat's four corner markers, maps the board into the picture (a homography),
   and samples the colour at every point against that point's colour on the empty board. It expects exactly
   one new piece and every piece it knows still there. A point it can't decide by colour is the only thing a
   model is asked about (a tiebreak: one small picture, "is a piece standing here?"). If the read doesn't add
   up, it reads once more from a new picture, then asks you to type the point you played.
3. Our own engine (``modules/engine.py``) picks the arm's move.
4. The arm picks a piece from the next slot of the supply rack, carries it over the point and lowers it
   until it nearly touches. It waits for you to type ``ok`` (on by default; ``no`` puts the piece back), then
   lets go, rises and parks.

Every motion is planned from this app's constants and a mat point, and checked by the SDK's SO-101 planner
before anything moves (``modules/arms.py``); at the start, the pick from every slot and one carry, lowering,
release and put-back at every point are checked too, and a new calibration is saved only once every motion on
the mat (all 735 carries) passes. A model never chooses a point, a position or a move: it only answers yes or
no about one point.

The arm calibration: the arm points at two corners of the board (A1 and G7) and you nudge it by typing
(``left 2``, ``closer 1``, ``ok``); the two corners place the mat. Saved in the app's data folder. It runs only
when you type ``calibrate``, and with pieces on the board it asks you to clear it first.

On the simulated SO-101 follower (no camera) the app rehearses: you type your moves as points (``d4``) and
the arm plays its moves with the same motion, with no picture and no model call. The ``rehearse`` setting does
the same on the real arm. Motion only: nothing is read from a board.

The loop never blocks: a model call runs on the model client's worker and the loop polls it, so a Stop lands
on the next tick, even during a call.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from collections import deque
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from monorobot.sdk.app import App

from modules import arms, engine, mat, reader
from modules.effects import Move, Wait
from modules.frames import FrameKeeper

log = logging.getLogger("gomoku-arm")

APP_NAME = "gomoku-arm"
SO101 = arms.SO101
CAMERA = "front"
FRAME_EVERY_TICKS = 3               # the camera's newest frame is read 10 times a second at 30 Hz
SETTLE_S = 0.5                      # a picture counts once the arm has been still this long
PICTURE_WAIT_S = 2.0                # then wait at most this long for one
HANDS_OFF_S = 1.0                   # a read uses a picture first seen at least this long after you typed
READS = 2                           # a read that doesn't add up is tried once more, then you are asked
CONFIRM_TIMEOUT_S = 60.0            # holding a piece over its point this long with no answer puts it back
                                    # (the gripper servo pushes on the piece all that time)
CAL_FILE = "arm-calibration.json"
CHECKS_PER_TICK = 8                 # motions checked per tick while a new calibration is checked

# ---- the arm calibration (two corners, typed nudges)

NUDGE_MAX_MM = 10.0                 # one nudge moves at most this far
CORNER_MAX_MM = 15.0                # a corner nudged further than this from where the outline puts it: move the mat
# Where the planner passes every motion on the mat (measured with modules/mat.py's check): the mat's origin
# about 5 mm toward or away from the arm, 15 mm sideways, turned 4 degrees. Some mixes inside these still fail,
# so a calibration is saved only once every motion on the mat (all 735 carries) passes the planner.
ALONG_MAX_MM = 5.0                  # the mat further toward or away from the arm than this: move it
ACROSS_MAX_MM = 15.0                # the mat further to one side than this: move it
MAX_TURN_DEG = 4.0                  # the mat turned more than this: straighten it
MAX_SCALE_ERROR = 0.04              # the corners' distance off by more than 4%: the print is not at 100%

# ---- the tiebreak

TIEBREAK_ROLE = "seer"              # the SDK's role: Claude Haiku, then Claude Sonnet if it fails
MAX_TIEBREAKS = 3                   # unsure points asked about in one read; more than this and you are asked
TIEBREAK_MAX_TOKENS = 100
TIEBREAK_TIMEOUT_S = 20.0
GAME_BUDGET_USD = 0.05
RUN_BUDGET_USD = 0.50
TIEBREAK_PROMPT = (
    "This picture is cut from a camera's view of a printed game board on a table. In the middle of the picture "
    "is one printed ring where a game piece may stand: a small upright peg about 12 mm across and 30 mm tall. "
    "Look only at that middle ring. Is a piece standing on it? Answer yes, no or unsure."
)
TIEBREAK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"piece": {"type": "string", "enum": ["yes", "no", "unsure"]}},
    "required": ["piece"],
    "additionalProperties": False,
}
_YES_NO = re.compile(r"\b(yes|no|unsure)\b", re.I)

# ---- what you type

STOP_WORDS = frozenset({"stop", "halt", "wait"})
NEW_WORDS = frozenset({"new game", "new", "start", "play", "start a game", "new game please"})
TURN_WORDS = frozenset({"your turn", "your move", "go", "done", "played", "i played", "my move is done"})
OK_WORDS = frozenset({"ok", "okay", "yes", "y", "release", "let go", "drop it", "good"})
NO_WORDS = frozenset({"no", "n", "cancel", "put it back", "back"})
REFILL_WORDS = frozenset({"refilled", "refill", "rack full", "rack is full"})
NUDGE_DIRECTIONS: dict[str, tuple[float, float]] = {    # as you see it, across the board from the arm (mat x, y)
    "left": (0.0, -1.0), "right": (0.0, 1.0),
    "closer": (1.0, 0.0), "toward me": (1.0, 0.0), "towards me": (1.0, 0.0), "near": (1.0, 0.0),
    "away": (-1.0, 0.0), "farther": (-1.0, 0.0), "further": (-1.0, 0.0),
}
_NUDGE = re.compile(r"^(left|right|closer|toward me|towards me|near|away|farther|further)"
                    r"(?:\s+(\d+(?:\.\d+)?))?\s*(?:mm)?$")


# --------------------------------------------------------------------------- small helpers


def first_line(exc: BaseException) -> str:
    text = str(exc).strip()
    return text.splitlines()[0] if text else type(exc).__name__


def money(usd: float) -> str:
    return f"${usd:.2f}" if usd >= 0.01 or usd == 0 else f"${usd:.4f}"


def app_data_dir() -> Path:
    """The app's data folder: ``MONOROBOT_APP_DATA`` under Robot App Store, else ``data/`` (a terminal run)."""
    path = Path(os.environ.get("MONOROBOT_APP_DATA") or "data").expanduser()
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    return path


def real_type(robot_type: str) -> str | None:
    """``hf_so101_follower`` for the SO-101 follower or a simulated one; None for anything else."""
    if robot_type == SO101:
        return SO101
    from monorobot.detect.types import stands_in_for

    return SO101 if stands_in_for(robot_type) == SO101 else None


def one_line(text: Any, limit: int) -> str:
    words = " ".join("".join(c if c.isprintable() else " " for c in str(text or "")).split())
    return words[:limit].rstrip()


def parse_message(text: str) -> tuple[str, str]:
    """``(what, detail)``: ``stop``, ``new``, ``turn``, ``point`` (detail ``"d4"``), ``ok``, ``no``, ``nudge``
    (detail ``"left 2"``), ``calibrate``, ``refilled``, ``board``, ``help`` for anything else, ``""`` for nothing."""
    low = one_line(text, 200).lower().strip(" .!?")
    low = re.sub(r"^(i played|i play|my move is|i put (?:it|my piece) on|on)\s+", "", low) if low else low
    if not low:
        return "", ""
    if low in STOP_WORDS:
        return "stop", ""
    if mat.parse_point(low) is not None:
        r, c = mat.parse_point(low)  # type: ignore[misc]
        return "point", mat.point_name(r, c).lower()
    if low in NEW_WORDS:
        return "new", ""
    if low in TURN_WORDS:
        return "turn", ""
    if low in OK_WORDS:
        return "ok", ""
    if low == "calibrate":
        return "calibrate", ""
    if low in REFILL_WORDS:
        return "refilled", ""
    if low in ("board", "show the board", "show board"):
        return "board", ""
    if _NUDGE.match(low):
        return "nudge", low
    if low in NO_WORDS:
        return "no", ""
    return "help", ""


def parse_nudge(text: str) -> tuple[float, float] | None:
    """A nudge as mat millimetres ``(dx, dy)``: ``"left 2"`` is 2 mm to your left; no number is 1 mm. None when
    it is not a nudge, or it asks for more than ``NUDGE_MAX_MM``."""
    m = _NUDGE.match(one_line(text, 40).lower().strip(" .!"))
    if m is None:
        return None
    mm = float(m.group(2)) if m.group(2) else 1.0
    if not 0.0 < mm <= NUDGE_MAX_MM:
        return None
    ux, uy = NUDGE_DIRECTIONS[m.group(1)]
    return ux * mm, uy * mm


def read_tiebreak(data: Any, text: str = "") -> str:
    """``yes``, ``no`` or ``unsure`` from the tiebreak's answer: the schema's field, else a word in its text."""
    if isinstance(data, dict) and data.get("piece") in ("yes", "no", "unsure"):
        return str(data["piece"])
    m = _YES_NO.search(text or "")
    return m.group(1).lower() if m else "unsure"


# --------------------------------------------------------------------------- settings


@dataclass
class Settings:
    rehearse: bool = False
    arm_first: bool = False
    confirm_release: bool = True
    game_budget_usd: float = GAME_BUDGET_USD
    run_budget_usd: float = RUN_BUDGET_USD
    save_pictures: bool = True


def _flag(value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError("true or false")
    return value


def _usd(low: float, high: float) -> Callable[[Any], float]:
    def check(value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, int | float) or not low <= float(value) <= high:
            raise ValueError(f"a number of dollars from {low:g} to {high:g}")
        return float(value)

    return check


SETTING_CHECKS: dict[str, Callable[[Any], Any]] = {
    "rehearse": _flag,
    "arm_first": _flag,
    "confirm_release": _flag,
    "game_budget_usd": _usd(0.01, 0.50),
    "run_budget_usd": _usd(0.05, 5.0),
    "save_pictures": _flag,
}


def load_settings(path: Path) -> tuple[Settings, list[str]]:
    """``settings.json``: every key optional; a wrong value keeps its default, with a note saying so."""
    settings, notes = Settings(), []
    if not path.exists():
        return settings, notes
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return settings, [f"settings.json can't be read ({first_line(exc)}); using the defaults."]
    if not isinstance(data, dict):
        return settings, ["settings.json is not a JSON object; using the defaults."]
    for key, value in data.items():
        check = SETTING_CHECKS.get(key)
        if check is None:
            notes.append(f"settings.json: {key!r} is not a setting; it is ignored.")
            continue
        try:
            setattr(settings, key, check(value))
        except ValueError as exc:
            notes.append(f"settings.json: {key} must be {exc}; keeping {getattr(settings, key)!r}.")
    return settings, notes


# --------------------------------------------------------------------------- the arm calibration


@dataclass(frozen=True)
class ArmCalibration:
    """Where the mat lies on the table: its origin's table point (mm) and its turn (degrees)."""

    origin_mm: tuple[float, float]
    turn_deg: float

    def to_table(self, p: Sequence[float]) -> tuple[float, float]:
        a = math.radians(self.turn_deg)
        x, y = float(p[0]), float(p[1])
        return (self.origin_mm[0] + math.cos(a) * x - math.sin(a) * y,
                self.origin_mm[1] + math.sin(a) * x + math.cos(a) * y)

    @classmethod
    def from_corners(cls, pan_axis_mm: Sequence[float], found: Sequence[Sequence[float]]) -> ArmCalibration:
        """From the table points the pointer was nudged to over A1 and G7. Refuses (``ValueError``) corners too
        far apart or too close for a mat printed at 100%, a mat turned more than ``MAX_TURN_DEG``, or one more
        than ``ALONG_MAX_MM`` toward or away from the arm or ``ACROSS_MAX_MM`` sideways from where its outline
        puts it."""
        m1, m2 = (mat.point_mm(*p) for p in mat.CORNERS)
        q1, q2 = (np.asarray(p, dtype=float) for p in found)
        dm, dq = np.subtract(m2, m1), q2 - q1
        scale = float(np.linalg.norm(dq) / np.linalg.norm(dm))
        if abs(scale - 1.0) > MAX_SCALE_ERROR:
            raise ValueError(f"the two corners are {np.linalg.norm(dq):.0f} mm apart, not "
                             f"{np.linalg.norm(dm):.0f}: check the mat was printed at 100% (the bar is 100 mm)")
        turn = math.degrees(math.atan2(dq[1], dq[0]) - math.atan2(dm[1], dm[0]))
        turn = (turn + 180.0) % 360.0 - 180.0
        if abs(turn) > MAX_TURN_DEG:
            raise ValueError(f"the mat is turned {abs(turn):.0f} degrees; straighten it on the arm's base outline")
        a = math.radians(turn)
        rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        origin = (q1 + q2) / 2.0 - rot @ ((np.asarray(m1) + np.asarray(m2)) / 2.0)
        along, across = (float(v) for v in origin - np.asarray(pan_axis_mm, dtype=float))
        if abs(along) > ALONG_MAX_MM:
            raise ValueError(f"the mat sits {abs(along):.0f} mm {'away from' if along > 0 else 'toward'} the arm "
                             f"from where its outline puts it (at most {ALONG_MAX_MM:g}); stand the arm's base on "
                             "its outline")
        if abs(across) > ACROSS_MAX_MM:
            raise ValueError(f"the mat sits {abs(across):.0f} mm to one side of where its outline puts it (at most "
                             f"{ACROSS_MAX_MM:g}); stand the arm's base on its outline")
        return cls((round(float(origin[0]), 2), round(float(origin[1]), 2)), round(turn, 3))

    def to_json(self) -> dict[str, Any]:
        return {"robot_type": SO101, "mat": mat.MAT_NAME, "origin_mm": list(self.origin_mm),
                "turn_deg": self.turn_deg}

    @classmethod
    def load(cls, path: Path) -> ArmCalibration | None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("robot_type") != SO101 or data.get("mat") != mat.MAT_NAME:
                return None
            origin = tuple(float(v) for v in data["origin_mm"])
            turn = float(data["turn_deg"])
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return None
        if len(origin) != 2 or not all(math.isfinite(v) for v in (*origin, turn)):
            return None
        return cls((origin[0], origin[1]), turn)


# --------------------------------------------------------------------------- one game


class TypedWait:
    """A job waits for you to type: ``kind`` is ``confirm`` (ok or no) or ``nudge`` (a nudge, ok or cancel)."""

    def __init__(self, kind: str, until: float | None = None) -> None:
        self.kind = kind
        self.until = until
        self.answer: str | None = None


class ReadFailed(RuntimeError):
    """One read that didn't add up; its words say why."""


@dataclass
class Game:
    folder: Path | None
    number: int
    board: dict[tuple[int, int], str] = field(default_factory=dict)
    moves: list[dict[str, Any]] = field(default_factory=list)
    to_move: str = engine.YOU
    over: str = ""                      # "", "you won", "the arm won", "draw"
    empty: dict[tuple[int, int], np.ndarray] | None = None
    reads: int = 0
    spent_usd: float = 0.0

    def record(self) -> dict[str, Any]:
        return {"game": self.number, "over": self.over, "to_move": self.to_move, "moves": self.moves,
                "board": {mat.point_name(*p): who for p, who in sorted(self.board.items())},
                "reads": self.reads, "spent_usd": round(self.spent_usd, 6)}


# --------------------------------------------------------------------------- the app


class GomokuPlayer(App):
    models_url: str | None = None       # a test points the model client at a stand-in; None is OpenRouter

    # ---- what setup makes; a test replaces these

    def make_arm(self, rate_hz: float) -> arms.PieceArm:
        from monorobot.sdk.kinematics.so101 import SO101Planner

        return arms.PieceArm(SO101Planner(), rate_hz)

    def make_models(self) -> Any | None:
        """The model client for tiebreaks, or None without a key (then an unsure point is asked of you)."""
        from monorobot.sdk.api_keys import MissingApiKey
        from monorobot.sdk.models import Budget, ModelClient

        try:
            client = ModelClient(slot="model", app=APP_NAME, base_url=self.models_url,
                                 budget=Budget(min(self.settings.game_budget_usd, self.settings.run_budget_usd)))
        except MissingApiKey:
            log.info("No OpenRouter key: a point the colours can't decide is asked of you, not of a model.")
            return None
        try:
            client.check_key()
        except Exception as exc:  # the client's ModelError
            if getattr(exc, "kind", None) in ("key_rejected", "no_credit"):
                log.warning("%s No tiebreaks this run: a point the colours can't decide is asked of you.",
                            first_line(exc))
                client.close()
                return None
            log.warning("Couldn't check the OpenRouter key (%s); going on.", first_line(exc))
        return client

    def make_inbox(self) -> Any:
        return self.inbox

    # ---- start

    def setup(self) -> None:
        if real_type(self.config.robot.type) is None:
            raise RuntimeError("Gomoku Player runs on the SO-101 follower arm (or the simulated one).")
        self.simulated = self.config.robot.type != SO101
        self.data_dir = app_data_dir()
        self.settings, notes = load_settings(self.data_dir / "settings.json")
        for note in notes:
            log.warning("%s", note)
        self.rehearsal = self.simulated or self.settings.rehearse
        self._halted = False
        self._motion: Any = None
        self._wait: Wait | None = None
        self._typed: TypedWait | None = None
        self.job: Generator[Any, Any, str] | None = None
        self.job_name = ""
        self.queue: deque[tuple[str, str]] = deque()
        self.outcomes: list[str] = []
        self.games: list[Game] = []
        self.game: Game | None = None
        self._cal_board_cleared = False     # told to clear the board for a calibration; the next one goes ahead
        self.next_slot = 0
        self.holding = False
        self._label = ""
        self._slot_in_hand: int | None = None
        self.models: Any = None
        self.frames: FrameKeeper | None = None
        self.still_since = -1e18

        self.arm = self.make_arm(self.rate_hz)
        self._at = [math.degrees(float(v)) for v in self.robot.get_joint_positions()][:len(arms.PARK_DEG)]
        self._grip = min(1.0, max(0.0, float(self.robot.gripper_get_width())))
        try:
            first = self.arm.plan_park(self._at, self._grip)
        except arms.Refused as exc:
            raise RuntimeError(f"Gomoku Player won't move from where the arm is ({exc}). Fold the arm to its rest "
                               "pose and start again.") from None

        self.cal_path = self.data_dir / CAL_FILE
        self.cal = ArmCalibration.load(self.cal_path)
        log.info("Checking the mat's motions with the SDK's planner: the pick from every slot, a carry, lowering, "
                 "release and put-back at every point, and the calibration corners...")
        refused = mat.check_every_point(self.arm, self.to_table)
        if refused and self.cal is not None:
            log.warning("With the saved arm calibration, the planner refuses %d motions (%s). Using the mat's "
                        "outline instead; type calibrate to calibrate again.", len(refused), refused[0])
            self.cal = None
            refused = mat.check_every_point(self.arm, self.to_table)
        if refused:
            raise RuntimeError(f"The planner refuses a motion on the mat ({refused[0]}).")
        log.info("They pass the planner (%d points, %d rack slots); every other motion is checked by the planner "
                 "just before it runs.", len(mat.all_points()), len(mat.RACK))
        self._write_mat()

        if self.rehearsal:
            why = "the simulated arm has no camera" if self.simulated else "the rehearse setting is on"
            log.info("Rehearsal (%s): you type your moves as points (such as d4) and the arm plays its moves with "
                     "the same motion, with no picture and no model call. Motion only: nothing is read from a "
                     "board.", why)
        else:
            camera = (getattr(self.robot, "devices", None) or {}).get(CAMERA)
            if camera is None:
                raise RuntimeError(f"Gomoku Player needs its front camera ({CAMERA}) to read the board: pick one for "
                                   "the arm in My robots, or turn on the rehearse setting to type your moves instead.")
            try:
                import cv2  # noqa: F401  (the mat's markers)
            except ImportError:
                raise RuntimeError("Gomoku Player needs OpenCV to find the mat's markers. Install monorobot with "
                                   "its camera extra (pip install 'monorobot[camera]'), or turn on the rehearse "
                                   "setting to type your moves instead.") from None
            self.frames = FrameKeeper(camera, self.now)
            self.models = self.make_models()
            if self.cal is None:
                log.info('No arm calibration yet. Once the mat is printed, taped flat with the arm\'s base on its '
                         'outline, and A1 and G7 are clear, type "calibrate": the arm points down at those two '
                         'corners and you nudge it. A game can start only after that.')
        self.messages = self.make_inbox()
        self._start_motion(first)
        first_words = "calibrate" if self.cal is None and not self.rehearsal else "new game"
        log.info('Ready. Type "%s" to %s; "stop" stops. You sit across the board from the arm.', first_words,
                 "begin" if first_words == "calibrate" else "play")

    def to_table(self, p: Sequence[float]) -> tuple[float, float]:
        """A mat point (mm) as a table point for the planner: by the calibration, else by the mat's outline."""
        if self.cal is not None:
            return self.cal.to_table(p)
        ax, ay = self.arm.pan_axis_mm
        return ax + float(p[0]), ay + float(p[1])

    def _write_mat(self) -> None:
        folder = self.data_dir
        if all((folder / name).exists() for name in (f"{mat.MAT_NAME}.pdf", f"{mat.MAT_NAME}.svg",
                                                    f"{mat.PIECE_NAME}.stl")):
            return
        try:
            mat.write(folder)
            log.info("The mat to print is in the app's data folder: %s.pdf (and .svg; print it on A3 at 100%%), "
                     "with %s.stl to 3D print the pieces.", mat.MAT_NAME, mat.PIECE_NAME)
        except OSError as exc:
            log.warning("Couldn't write the mat (%s).", first_line(exc))

    def now(self) -> float:
        """The app's clock: ticks over the loop rate, so a test runs without sleeping."""
        return self.tick / self.rate_hz

    # ---- the loop

    def loop(self) -> None:
        if self._halted:
            return
        if self.stopping:
            self._halt()
            return
        if self.frames is not None and self.tick % FRAME_EVERY_TICKS == 0:
            self.frames.update()
        for message in self.messages.poll():
            self._take(str(getattr(message, "text", "") or ""))
        if self._motion is not None:
            self._step_motion()
            return
        if self._wait is not None:
            if not self._wait.pending.done():
                return
            wait, self._wait = self._wait, None
            try:
                value = wait.pending.result(0)
            except Exception as exc:
                self._advance(throw=exc)
                return
            self._advance(value)
            return
        if self._typed is not None:
            typed = self._typed
            if typed.answer is None and typed.until is not None and self.now() >= typed.until:
                typed.answer = "timeout"
            if typed.answer is None:
                return
            self._typed = None
            self._advance(typed.answer)
            return
        if self.job is not None:
            self._advance(None)
            return
        self._start_next()

    def _take(self, text: str) -> None:
        what, detail = parse_message(text)
        if what == "stop":
            self._typed_stop()
            return
        if not what:
            return
        typed = self._typed
        if typed is not None and typed.answer is None:
            if typed.kind == "confirm" and what in ("ok", "no"):
                typed.answer = what
            elif typed.kind == "nudge" and what in ("ok", "nudge", "no"):
                typed.answer = "cancel" if what == "no" else ("ok" if what == "ok" else detail)
            elif typed.kind == "confirm":
                log.info('Type "ok" to let the piece go, or "no" to put it back; "stop" stops.')
            else:
                log.info('Type a nudge such as "left 2", "right 1", "closer 3" or "away 2" (mm, as you see it '
                         'across the board), "ok" when the tip is right over the ring, or "cancel".')
            return
        if what in ("ok", "no", "nudge"):
            log.info("Nothing is waiting for that right now.")
        elif what == "board":
            self._show_board()
        elif what == "refilled":
            self.next_slot = 0
            log.info("Rack full: I'll pick from slot 1 again.")
        elif what == "help":
            self._help()
        else:
            if what == "new":
                self.queue = deque(item for item in self.queue if item[0] not in ("new", "turn", "point"))
            self.queue.append((what, detail))
            if self.job is not None:
                log.info("Got it; once this is done.")

    def _help(self) -> None:
        if self.game is None or self.game.over:
            log.info('Type "new game" to play (clear the board and fill the rack first); "calibrate" to calibrate '
                     'the arm; "stop" stops.')
        elif self.rehearsal:
            log.info('Type your move as a point, such as d4 (columns A to G from your left, rows 1 to 7 from your '
                     'side); "board" shows the board; "stop" stops.')
        else:
            log.info('Put your piece on a point and type "your turn" (or type the point, such as d4); "board" shows '
                     'the board; "new game" starts again; "stop" stops.')

    def _show_board(self) -> None:
        if self.game is None:
            log.info("No game yet.")
            return
        log.info("The board (x yours, o mine; your side at the bottom):\n%s", engine.picture(self.game.board))

    def _start_next(self) -> None:
        if not self.queue:
            return
        what, detail = self.queue.popleft()
        if what == "calibrate":
            self.job, self.job_name = self._calibrate(), "calibration"
        elif what == "new":
            self.job, self.job_name = self._new_game(), f"game {len(self.games) + 1}"
        elif what == "turn":
            self.job, self.job_name = self._turn(None), "turn"
        elif what == "point":
            point = mat.parse_point(detail)
            self.job, self.job_name = self._turn(point), "turn"
        else:
            return
        self._advance(None)

    def _advance(self, value: Any = None, *, throw: BaseException | None = None) -> None:
        assert self.job is not None
        try:
            effect = self.job.throw(throw) if throw is not None else self.job.send(value)
        except StopIteration as done:
            self._job_done(str(done.value))
            return
        except arms.Refused as exc:
            log.warning("%s: refused: %s", self.job_name.capitalize(), exc)
            self._job_done("refused")
            self._park_after_refusal()
            return
        if isinstance(effect, Move):
            self._start_motion(effect.segments)
        elif isinstance(effect, Wait):
            self._wait = effect
        elif isinstance(effect, TypedWait):
            self._typed = effect

    def _job_done(self, outcome: str) -> None:
        log.info("%s: %s.", self.job_name.capitalize(), outcome)
        self.outcomes.append(outcome)
        self.job, self._wait, self._typed = None, None, None
        self._save_game()

    def _park_after_refusal(self) -> None:
        if any(abs(a - b) > 0.5 for a, b in zip(self._at, self.arm.park_deg, strict=True)):
            self._back_out("a refused move")

    # ---- motion

    def _start_motion(self, segments: Any) -> None:
        from monorobot.sdk.motion import MotionRunner

        self._motion = MotionRunner(self._at, self._grip, segments, self.rate_hz)

    def _step_motion(self) -> None:
        from monorobot.sdk.motion import send_tick

        tick = self._motion.step()
        if tick is None:
            self._motion = None
            self.still_since = self.now()
            self._grip_label("")
            return
        self._grip_label(tick.label)
        if not tick.send:
            return
        # Not caught: a command refused because Stop latched the arm ends the app, as the SDK intends.
        ok = send_tick(self.robot, self.config.robot.type, tick, rate_hz=self.rate_hz)
        self._at, self._grip = list(tick.joints_deg), float(tick.gripper)
        if not ok:
            log.warning("The arm refused a move, so everything stops here and the arm stays where it is.")
            self._motion = None
            self._end_job("stopped: arm refused")

    def _grip_label(self, label: str) -> None:
        """``holding``: from the moment the gripper starts closing on a piece until it has let go."""
        if label != self._label and self._label == "letting go":
            self.holding = False
        if label == "closing":
            self.holding = True
        self._label = label

    def _back_to_park(self) -> Generator[Any, Any, None]:
        if any(abs(a - b) > 0.5 for a, b in zip(self._at, self.arm.park_deg, strict=True)):
            yield Move(self.arm.plan_park(self._at, self._grip), "to park")

    # ---- pictures and model calls, inside a job

    def _picture(self, *, after_s: float | None = None) -> Generator[Any, Any, np.ndarray]:
        """A picture first seen once the arm has been still for ``SETTLE_S`` (and, given ``after_s``, at least that
        long from now: a new picture, with your hands off the board)."""
        assert self.frames is not None
        not_before = self.still_since + SETTLE_S
        if after_s is not None:
            not_before = max(not_before, self.now() + after_s)
        deadline = max(self.now(), not_before) + PICTURE_WAIT_S
        while True:
            frame = self.frames.newest(not_before=not_before)
            if frame is not None:
                return np.asarray(frame)
            if self.now() >= deadline:
                raise ReadFailed("the front camera sent no new picture"
                                 + (f" ({self.frames.failed})" if self.frames.failed else ""))
            yield None

    def _tiebreak(self, frame: np.ndarray, reading: reader.Reading, point: tuple[int, int]) -> Generator[
            Any, Any, str]:
        """``yes``, ``no`` or ``unsure``: one model call about one point. Raises ``ReadFailed`` when the call can't
        be made or fails."""
        name = mat.point_name(*point)
        if self.models is None:
            raise ReadFailed(f"I'm not sure about {name}, and with no OpenRouter key I don't ask a model")
        spent = float(self.models.spent_usd)
        if spent >= self.settings.run_budget_usd - 1e-9:
            raise ReadFailed(f"I'm not sure about {name}, and this run has spent its "
                             f"{money(self.settings.run_budget_usd)} for tiebreaks")
        crop = reader.crop_around(frame, reading, point)
        try:
            pending = self.models.background("chat", TIEBREAK_PROMPT, role=TIEBREAK_ROLE, images=[crop],
                                             schema=TIEBREAK_SCHEMA, max_tokens=TIEBREAK_MAX_TOKENS,
                                             timeout_s=TIEBREAK_TIMEOUT_S)
        except Exception as exc:
            raise ReadFailed(f"the tiebreak about {name} couldn't start: {first_line(exc)}") from None
        try:
            answer = yield Wait(pending, f"is a piece on {name}")
        except Exception as exc:  # the client's ModelError
            if getattr(exc, "kind", "") == "budget":
                raise ReadFailed(f"the tiebreak about {name} could pass this game's budget of "
                                 f"{money(self.settings.game_budget_usd)}, so it was not sent") from None
            raise ReadFailed(f"the tiebreak about {name} failed: {first_line(exc)}") from None
        verdict = read_tiebreak(getattr(answer, "data", None), str(getattr(answer, "text", "") or ""))
        log.info("Tiebreak: a model says %s about a piece on %s.", verdict, name)
        return verdict

    def _read_once(self, game: Game, expected_new: int) -> Generator[Any, Any, reader.Change]:
        frame = yield from self._picture(after_s=HANDS_OFF_S)
        game.reads += 1
        self._save_picture(game, f"read-{game.reads}", frame)
        try:
            reading = reader.read_colours(frame)
        except reader.ReadError as exc:
            raise ReadFailed(str(exc)) from None
        assert game.empty is not None
        known_empty = [p for p in mat.all_points() if p not in game.board]
        reader.classify(reading, game.empty, known_empty)
        change = reader.compare(reading, game.board)
        unsure = change.unsure_new + change.unsure_known
        if unsure and len(unsure) <= MAX_TIEBREAKS:
            for point in unsure:
                verdict = yield from self._tiebreak(frame, reading, point)
                if verdict != "unsure":
                    reading.kind[point] = reader.PIECE if verdict == "yes" else reader.EMPTY
            change = reader.compare(reading, game.board)
        problem = change.problem(expected_new)
        if problem is not None:
            raise ReadFailed(problem)
        return change

    def _read(self, game: Game, expected_new: int) -> Generator[Any, Any, reader.Change | None]:
        """The board read against what is known: ``expected_new`` new pieces and every known one still there.
        Tried ``READS`` times, each from a new picture; None when no read adds up (you are told what to do)."""
        why = ""
        for attempt in range(READS):
            try:
                return (yield from self._read_once(game, expected_new))
            except ReadFailed as exc:
                why = str(exc)
                log.info("Read %d: %s.%s", attempt + 1, why, " Reading once more." if attempt + 1 < READS else "")
        if expected_new:
            log.warning("I couldn't read your move: %s. Type the point you played (such as d4), or fix the board "
                        "and type \"your turn\" again.", why)
        else:
            log.warning("The board isn't as I left it: %s. Fix the board (or type \"board\" to see what I know) "
                        "and type \"your turn\" again.", why)
        return None

    # ---- a game

    def _new_folder(self) -> Path | None:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        base = self.data_dir / "games" / stamp
        folder, n = base, 1
        while folder.exists():
            n += 1
            folder = base.with_name(f"{stamp}-{n}")
        try:
            folder.mkdir(parents=True, mode=0o700)
        except OSError as exc:
            log.warning("Couldn't make the game's folder (%s); nothing is saved.", first_line(exc))
            return None
        return folder

    def _new_game(self) -> Generator[Any, Any, str]:
        if self.cal is None and not self.rehearsal:
            log.warning('The arm isn\'t calibrated yet. With the mat in place and A1 and G7 clear, type "calibrate" '
                        'first, then "new game".')
            return "not calibrated"
        yield from self._back_to_park()
        empty, frame = None, None
        if not self.rehearsal:
            from monorobot.sdk.models import Budget

            if self.models is not None:             # a game's tiebreaks never take the run past its budget
                left = max(0.0, self.settings.run_budget_usd - float(self.models.spent_usd))
                self.models.budget = Budget(min(self.settings.game_budget_usd, left))
            try:
                frame = yield from self._picture(after_s=HANDS_OFF_S)
                reading = reader.read_colours(frame)
            except (ReadFailed, reader.ReadError) as exc:
                log.warning("I can't read the empty board: %s.", exc)
                return "board not read"
            empty, odd = reader.empty_board(reading)
            if odd:
                log.warning("The board isn't empty: something is at %s. Clear it and type \"new game\".",
                            ", ".join(mat.point_name(*p) for p in odd))
                return "board not empty"
        game = Game(self._new_folder(), len(self.games) + 1, empty=empty,
                    to_move=engine.ARM if self.settings.arm_first else engine.YOU)
        self.games.append(game)
        self.game = game
        self.next_slot = 0
        if frame is not None:
            self._save_picture(game, "empty-board", frame)
        log.info("Game %d. Your pieces are yours to place; mine come from the rack (slots 1 to %d, full now). "
                 "Columns A to G run from your left, rows 1 to 7 from your side. Five in a row wins.",
                 game.number, len(mat.RACK))
        if game.to_move == engine.ARM:
            log.info("I go first.")
            return (yield from self._arm_move(game))
        self._your_move_words()
        return "started"

    def _your_move_words(self) -> None:
        if self.rehearsal:
            log.info("Your move: type a point, such as d4.")
        else:
            log.info('Your move: put a piece on a point, then type "your turn" (or type the point, such as d4).')

    def _turn(self, point: tuple[int, int] | None) -> Generator[Any, Any, str]:
        game = self.game
        if game is None or game.over:
            log.info('No game is on: type "new game".')
            return "no game"
        if game.to_move == engine.YOU:
            if point is None:
                if self.rehearsal:
                    log.info("In the rehearsal you type your move as a point, such as d4.")
                    return "needs a point"
                change = yield from self._read(game, 1)
                if change is None:
                    return "asked you"
                point = change.new[0]
                how = "read"
            else:
                if point in game.board:
                    log.info("%s is taken; pick an empty point.", mat.point_name(*point))
                    return "point taken"
                how = "typed"
            self._play(game, engine.YOU, point, how)
            if game.over:
                return game.over
        elif point is not None:
            log.info('It is my move; type "your turn" to let me play.')
            return "my move"
        elif not self.rehearsal:
            change = yield from self._read(game, 0)
            if change is None:
                return "asked you"
        return (yield from self._arm_move(game))

    def _play(self, game: Game, who: str, point: tuple[int, int], how: str) -> None:
        game.board[point] = who
        game.moves.append({"who": who, "point": mat.point_name(*point), "how": how})
        game.to_move = engine.other(who)
        log.info("%s %s.", "You played" if who == engine.YOU else "I played", mat.point_name(*point))
        won = engine.winner(game.board)
        if won is not None:
            names = [mat.point_name(*p) for p in won[1]]
            game.over = "you won" if won[0] == engine.YOU else "the arm won"
            log.info("%s Five in a row: %s to %s.", "You win!" if won[0] == engine.YOU else "I win.", names[0],
                     names[-1])
        elif engine.is_full(game.board):
            game.over = "draw"
            log.info("The board is full with no five in a row: a draw.")
        if game.over:
            log.info('Game over. Type "new game" to play again (clear the board and put my pieces back in the rack '
                     'first).')
        self._save_game()

    def _arm_move(self, game: Game) -> Generator[Any, Any, str]:
        move = engine.choose(game.board, engine.ARM)
        name = mat.point_name(*move.point)
        log.info("My move: %s (%s).", name, move.why)
        target = self.to_table(mat.point_mm(*move.point))
        slot = yield from self._pick()
        if slot is None:
            return "pick failed"
        yield Move(self.arm.plan_lower(target, self._at), f"lower over {name}")
        if self.settings.confirm_release:
            log.info('My piece is over %s. Type "ok" to let it go, or "no" to put it back.', name)
            answer = yield TypedWait("confirm", self.now() + CONFIRM_TIMEOUT_S)
            if answer != "ok":
                if answer == "timeout":
                    log.info("No answer for %d seconds: I'm putting the piece back.", CONFIRM_TIMEOUT_S)
                yield Move(self.arm.plan_put_back(target, self.to_table(mat.RACK[slot]), self._at), "put back")
                self.next_slot = slot
                self._slot_in_hand = None
                log.info('Back in slot %d. Type "your turn" when I should move again.', slot + 1)
                return "put back"
        self._slot_in_hand = None
        self._play(game, engine.ARM, move.point, "placed")
        yield Move(self.arm.plan_release(target, self._at), f"let go over {name}")
        if not game.over:
            self._your_move_words()
        return game.over or "played"

    def _pick(self) -> Generator[Any, Any, int | None]:
        """A piece from the rack: the next slot, and the one after it if the first holds nothing. The slot, or
        None (you are told what to do)."""
        for attempt in range(2):
            if self.next_slot >= len(mat.RACK):
                log.warning('The rack is empty. Put my pieces in slots 1 to %d and type "refilled", then '
                            '"your turn".', len(mat.RACK))
                return None
            slot = self.next_slot
            self.next_slot += 1
            self._slot_in_hand = slot
            yield Move(self.arm.plan_pick(self.to_table(mat.RACK[slot]), self._at), f"pick from slot {slot + 1}")
            if self.rehearsal or float(self.robot.gripper_get_width()) >= arms.HELD_MIN_OPENING:
                return slot
            self._slot_in_hand = None
            log.info("The gripper closed on nothing at slot %d.%s", slot + 1,
                     " Trying the next slot." if attempt == 0 else "")
            yield Move(self.arm.plan_let_go(self._at), "letting go")
        log.warning('I couldn\'t pick a piece from two slots in a row. Check the rack (pieces upright in their '
                    'rings), type "refilled" if you filled it, then "your turn".')
        return None

    # ---- the arm calibration

    def _pieces_on_board(self) -> list[str]:
        """The points where the game in memory has a piece (they may still stand on the mat)."""
        if self.game is None:
            return []
        return sorted(mat.point_name(*p) for p, who in self.game.board.items() if who)

    def _calibrate(self) -> Generator[Any, Any, str]:
        pieces = self._pieces_on_board()
        if pieces and not self._cal_board_cleared:
            self._cal_board_cleared = True
            log.warning('The board has pieces (%s), and the calibration pointer goes down to %g mm over A1 and G7, '
                        'lower than a piece is tall. Take every piece off the board, then type "calibrate" again '
                        '(that ends this game).', ", ".join(pieces), arms.POINTER_MM)
            return "refused: pieces on the board"
        self._cal_board_cleared = False
        if pieces:
            log.info("Game %d ends here for the calibration.", len(self.games))
            self._save_game()
            self.game = None
        yield from self._back_to_park()
        log.info("Arm calibration: the arm points at two corners of the board, A1 then G7, with the gripper's tip "
                 "%g mm above the mat, so A1 and G7 must be clear. Keep hands clear while it moves.",
                 arms.POINTER_MM)
        found = []
        for r, c in mat.CORNERS:
            name = mat.point_name(r, c)
            nominal = self.arm.pan_axis_mm[0] + mat.point_mm(r, c)[0], self.arm.pan_axis_mm[1] + mat.point_mm(r, c)[1]
            offset = (0.0, 0.0)
            yield Move(self.arm.plan_pointer(nominal, self._at), f"point at {name}")
            log.info('The gripper\'s tip should be just above the middle of the ring at %s. Type a nudge such as '
                     '"left 2" (mm; left, right, closer, away, as you see it across the board), or "ok" when it '
                     'is right over the middle.', name)
            while True:
                answer = yield TypedWait("nudge")
                if answer == "cancel":
                    log.info("Calibration cancelled; nothing saved.")
                    here = (nominal[0] + offset[0], nominal[1] + offset[1])
                    yield Move(self.arm.plan_pointer_up(here, self._at), "up")
                    return "calibration cancelled"
                if answer == "ok":
                    break
                step = parse_nudge(str(answer))
                if step is None:
                    log.info("A nudge is 1 to %g mm, such as \"left 2\".", NUDGE_MAX_MM)
                    continue
                new = (offset[0] + step[0], offset[1] + step[1])
                if math.hypot(*new) > CORNER_MAX_MM:
                    log.info("That is more than %g mm from where the mat's outline puts %s. Stand the arm's base on "
                             "its outline (type \"cancel\", move the mat, then \"calibrate\").", CORNER_MAX_MM, name)
                    continue
                try:
                    plan = self.arm.plan_nudge((nominal[0] + new[0], nominal[1] + new[1]), self._at)
                except arms.Refused as exc:
                    log.info("The planner refuses that nudge (%s).", exc)
                    continue
                offset = new
                yield Move(plan, "nudge")
            found.append((nominal[0] + offset[0], nominal[1] + offset[1]))
            log.info("%s: %+.0f mm across, %+.0f mm along from the outline.", name, offset[1], offset[0])
            yield Move(self.arm.plan_pointer_up(found[-1], self._at), "up")
        try:
            cal = ArmCalibration.from_corners(self.arm.pan_axis_mm, found)
        except ValueError as exc:
            log.warning("The calibration is refused: %s. Nothing saved.", exc)
            return "calibration refused"
        log.info("Checking every motion on the mat with this calibration (all %d carries); a few seconds...",
                 len(mat.all_points()) * len(mat.RACK))
        plans = mat.plans_for_every_point(self.arm, cal.to_table, every_carry=True)
        for n, (what, plan) in enumerate(plans):
            try:
                plan()
            except ValueError as exc:                       # the arm's Refused
                log.warning("With this calibration the planner refuses a motion (%s: %s). Nothing saved; move the "
                            "mat closer to its outline and calibrate again.", what, exc)
                return "calibration refused"
            if n % CHECKS_PER_TICK == CHECKS_PER_TICK - 1:
                yield None                                  # the loop keeps ticking: Stop stays instant
        try:
            self.cal_path.write_text(json.dumps(cal.to_json(), indent=2) + "\n", encoding="utf-8")
        except OSError as exc:
            log.warning("Couldn't save the calibration (%s); it holds for this run only.", first_line(exc))
        self.cal = cal
        log.info("Calibrated: the mat is %.1f mm from its outline, turned %.1f degrees. Every motion passes the "
                 "planner.", math.dist(cal.origin_mm, self.arm.pan_axis_mm), cal.turn_deg)
        return "calibrated"

    # ---- saving

    def _save_picture(self, game: Game, name: str, frame: np.ndarray) -> None:
        if game.folder is None or not self.settings.save_pictures:
            return
        try:
            from monorobot.sdk.models import encode_image

            data, _media = encode_image(np.ascontiguousarray(frame))
            (game.folder / f"{name}.jpg").write_bytes(data)
        except (ValueError, OSError) as exc:
            log.warning("Couldn't save the %s picture (%s).", name, first_line(exc))

    def _save_game(self) -> None:
        game = self.game
        if game is None or game.folder is None:
            return
        if self.models is not None:
            game.spent_usd = float(getattr(self.models.budget, "spent_usd", 0.0) or 0.0)
        try:
            (game.folder / "game.json").write_text(json.dumps(game.record(), indent=2) + "\n", encoding="utf-8")
        except OSError as exc:
            log.warning("Couldn't save the game (%s).", first_line(exc))

    # ---- stopping

    def _end_job(self, outcome: str) -> None:
        if self._wait is not None:
            self._wait.pending.cancel()
            self._wait = None
        self._typed = None
        if self.job is not None:
            self.job.close()
            self._job_done(outcome)
        self._motion = None

    def _back_out(self, why: str) -> None:
        """After a stop or a refusal: let go of a piece held (where the arm is), then park."""
        holding = self.holding
        self.holding, self._label = False, ""
        try:
            plan = self.arm.plan_let_go(self._at) if holding else self.arm.plan_park(self._at, self._grip)
        except arms.Refused as exc:
            log.warning("Stopped where it is: the way back is refused (%s).", exc)
            return
        if self._slot_in_hand is not None:
            if holding:
                log.info("I let go of my piece where the arm was (after %s). Take it off the board and put it back "
                         'in slot %d, then type "your turn" for my move.', why, self._slot_in_hand + 1)
            self.next_slot = self._slot_in_hand        # its piece is back in its slot, or will be
        self._slot_in_hand = None
        self._start_motion(plan)

    def _typed_stop(self) -> None:
        """A typed stop: the job ends now (a model call in flight is dropped); a piece held is let go where the
        arm is, and the arm parks."""
        self.queue.clear()
        if self.job is None and self._motion is None:
            log.info("Typed stop: nothing to stop.")
            return
        log.info("Typed stop.")
        self._end_job("stopped")
        self._back_out("a typed stop")

    def _halt(self) -> None:
        """Stop in the window, Ctrl+C or the run ending: nothing more is sent, and a model call is dropped."""
        self._halted = True
        self.queue.clear()
        self._end_job("stopped")
        if self.models is not None:
            self.models.close()

    def on_shutdown(self) -> None:
        if hasattr(self, "_halted") and not self._halted:
            self._halt()
        models = getattr(self, "models", None)
        spent = float(getattr(models, "spent_usd", 0.0) or 0.0) if models is not None else 0.0
        count = len(getattr(self, "games", []))
        log.info("Done: %d game%s, about %s spent on tiebreaks.", count, "" if count == 1 else "s", money(spent))
