"""Test set-up and doubles for Gomoku Player.

``main.py`` is loaded by path, listed in ``sys.modules`` as ``monorobot start`` lists it, with the app folder on
``sys.path`` so ``from modules ...`` works. Every test runs with HOME, MONOROBOT_HOME and the app's data folder
in its own temp folder, the sim-only interlock on and no real key in the environment. No real camera,
microphone, robot or model is ever used: the board is the app's own mat drawing, seen through a pinhole camera
of known pose with pieces drawn on it (``Table``); the arm is ``FakeArm`` (it records every target and moves
pieces the way a gripper would) or the SDK's simulated SO-101 follower; the model is the SDK's stand-in
OpenRouter on 127.0.0.1 (``monorobot.sdk.testing.openrouter.StandIn``) with a made-up key.

The pinhole camera, the fake arm, the motion rules and the SDK run follow Color Sort's tests (our own app).

Run from the app folder with a Python that has the engine and OpenCV (the engine's ``camera`` extra), as the
app itself needs to find the mat's markers: ``"$PY" -m pytest tests -q``. The engine's own locked venv has no
OpenCV. On 2026-12-14 they ran in a separate venv with the engine checkout on its path and
opencv-python-headless 4.13 added (not pinned by the engine's lock).
"""

from __future__ import annotations

import importlib.util
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

APP_CLASS = "GomokuPlayer"
SO101 = "hf_so101_follower"
SIM = "sim_so101_follower"
REST_DEG: tuple[float, ...] = (0.0, -98.0, 94.0, -94.0, 0.0)     # the follower's folded rest pose
MAX_STEP_DEG = 3.0
EPS = 1e-6
SIM_SPEEDUP = 4.0
SINGLE_GOAL = "single goal"
CUT_GOAL = "was cut to"
CHAT = "/api/v1/chat/completions"
TOKEN_VARS = ("MONOROBOT_GITHUB_TOKEN", "MONOROBOT_SIGNING_KEY", "GH_TOKEN", "GITHUB_TOKEN", "HF_TOKEN",
              "OPENROUTER_API_KEY", "MONOROBOT_API_KEYS", "MONOROBOT_RUN_INPUT", "MONOROBOT_MODELS_URL",
              "MONOROBOT_TEST_SEAMS", "MONOROBOT_SERVE_REPORT")
SIM_ONLY_SWITCHES = {"MONOROBOT_SIM_ONLY": "1", "MONOROBOT_USB_WATCH": "0", "MONOROBOT_FAKE_CAMERAS": "0"}
# A made-up key shaped like an OpenRouter key: tests check it never shows up in a log line.
FAKE_KEY = "sk-or-v1-" + "c0de" * 16


def load_main() -> ModuleType:
    name = f"{APP_DIR.name.replace('-', '_')}_main"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, APP_DIR / "main.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "slow: runs the app under the SDK's own run(), checks every carry, or builds "
                            "the package")


@pytest.fixture(scope="session")
def main() -> ModuleType:
    pytest.importorskip("monorobot.sdk.motion")
    pytest.importorskip("monorobot.sdk.kinematics.so101")
    return load_main()


@pytest.fixture(autouse=True)
def _sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """HOME, MONOROBOT_HOME and MONOROBOT_APP_DATA inside the test's temp folder, checked before the test runs."""
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    data = tmp_path / "app-data"
    data.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("MONOROBOT_HOME", str(tmp_path / "monorobot-home"))
    monkeypatch.setenv("MONOROBOT_APP_DATA", str(data))
    for name in ("HOME", "MONOROBOT_HOME", "MONOROBOT_APP_DATA"):
        assert Path(os.environ[name]).resolve().is_relative_to(tmp_path.resolve()), f"{name} is outside the temp folder"
    assert Path.home().resolve().is_relative_to(tmp_path.resolve())
    for name in TOKEN_VARS:
        monkeypatch.delenv(name, raising=False)
    for name, value in SIM_ONLY_SWITCHES.items():
        monkeypatch.setenv(name, value)
    return data


@pytest.fixture(autouse=True)
def _info_logs(caplog: pytest.LogCaptureFixture) -> None:
    """The app says what it does at INFO: every test sees those lines."""
    caplog.set_level(logging.INFO)


@pytest.fixture
def data_dir(_sandbox: Path) -> Path:
    return _sandbox


@pytest.fixture
def fake_key(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> str:
    """The made-up key the way serve hands one over: the slot named in MONOROBOT_API_KEYS, the value in its variable."""
    monkeypatch.setenv("MONOROBOT_API_KEYS", json.dumps({"model": {"provider": "openrouter",
                                                                   "env": "OPENROUTER_API_KEY"}}))
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    caplog.set_level(logging.INFO)
    return FAKE_KEY


def write_settings(data_dir: Path, **values: Any) -> None:
    (data_dir / "settings.json").write_text(json.dumps(values))


_ARM: Any = None


def shared_arm() -> Any:
    """One arm (and its planner, with its solved poses) for every test: solving is the slow part."""
    global _ARM
    if _ARM is None:
        from monorobot.sdk.kinematics.so101 import SO101Planner

        from modules.arms import PieceArm

        _ARM = PieceArm(SO101Planner(), 30.0)
    return _ARM


def pan_axis_mm() -> tuple[float, float]:
    from monorobot.sdk.kinematics.so101 import SO101Kinematics

    ax, ay = SO101Kinematics().pan_axis_xy
    return ax * 1000.0, ay * 1000.0


# --------------------------------------------------------------------------- the camera (after Color Sort's tests)


def look_at(position: Sequence[float], target: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """``(R, t)`` of a camera at ``position`` looking at ``target`` (mat millimetres, z up): x = R p + t."""
    c, t = np.asarray(position, dtype=float), np.asarray(target, dtype=float)
    forward = (t - c) / np.linalg.norm(t - c)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    r = np.vstack([right, down, forward])
    return r, -r @ c


@dataclass
class Camera:
    """A pinhole camera in mat millimetres (z up from the table)."""

    position: tuple[float, float, float] = (440.0, 0.0, 640.0)      # across the board from the arm, high
    target: tuple[float, float, float] = (190.0, 0.0, 0.0)          # the board's middle
    width: int = 1280
    height: int = 720
    f: float = 1000.0

    def k(self) -> np.ndarray:
        return np.array([[self.f, 0.0, self.width / 2.0], [0.0, self.f, self.height / 2.0], [0.0, 0.0, 1.0]])

    def project(self, points: np.ndarray) -> np.ndarray:
        r, t = look_at(self.position, self.target)
        cam = np.asarray(points, dtype=float) @ r.T + t
        uv = cam @ self.k().T
        return uv[:, :2] / uv[:, 2:3]

    def plane_homography(self) -> np.ndarray:
        """Mat millimetres on the table (z = 0) to pixels."""
        r, t = look_at(self.position, self.target)
        return self.k() @ np.column_stack([r[:, 0], r[:, 1], t])


# --------------------------------------------------------------------------- the table: the mat, the pieces


PAPER = 245
COLORS: dict[str, tuple[int, int, int]] = {"you": (35, 55, 150), "arm": (190, 70, 35), "pale": (214, 214, 226)}
PX_PER_MM = 4.0


def mat_raster() -> np.ndarray:
    """The app's mat drawing, rasterised at ``PX_PER_MM`` (lines, rectangles, circles; not the words)."""
    import cv2

    from modules import mat

    w, h = (int(v * PX_PER_MM) for v in mat.PAGE_MM)
    img = np.full((h, w, 3), PAPER, dtype=np.uint8)

    def px(p: Sequence[float]) -> tuple[int, int]:
        x, y = float(p[0]) - mat.PAGE_X0, float(p[1]) - mat.PAGE_Y0
        return int(round(x * PX_PER_MM)), int(round((mat.PAGE_MM[1] - y) * PX_PER_MM))

    def gray(g: float) -> tuple[int, int, int]:
        v = int(round(min(PAPER, 255 * g)))
        return v, v, v

    for item in mat.drawing():
        if isinstance(item, mat.Line):
            cv2.line(img, px(item.a), px(item.b), gray(item.gray), max(1, int(item.width * PX_PER_MM)))
        elif isinstance(item, mat.Rect):
            a = px(item.low)
            b = px((item.low[0] + item.size[0], item.low[1] + item.size[1]))
            if item.fill is not None:
                cv2.rectangle(img, (a[0], b[1]), (b[0] - 1, a[1] - 1), gray(item.fill), -1)
            else:
                cv2.rectangle(img, (a[0], b[1]), (b[0], a[1]), gray(item.gray), max(1, int(item.width * PX_PER_MM)))
        elif isinstance(item, mat.Circle):
            centre, r = px(item.centre), int(round(item.r * PX_PER_MM))
            if item.fill is not None:
                cv2.circle(img, centre, r, gray(item.fill), -1)
            cv2.circle(img, centre, r, gray(item.gray), max(1, int(item.width * PX_PER_MM)))
    return img


_RASTER: np.ndarray | None = None


def raster() -> np.ndarray:
    global _RASTER
    if _RASTER is None:
        _RASTER = mat_raster()
    return _RASTER


def raster_to_mat() -> np.ndarray:
    """Raster pixels to mat millimetres (a 3x3 matrix)."""
    from modules import mat

    s = 1.0 / PX_PER_MM
    return np.array([[s, 0.0, mat.PAGE_X0], [0.0, -s, mat.PAGE_MM[1] + mat.PAGE_Y0], [0.0, 0.0, 1.0]])


@dataclass
class Table:
    """The mat with pieces on it, seen by ``camera``. ``board`` holds the pieces on points (``{(row, col): who}``,
    who is ``you``, ``arm`` or ``pale``), ``rack`` which slots hold a piece, ``stray`` pieces lying anywhere else
    (mat millimetres). ``light`` scales every colour (a room getting darker). ``covered`` hides markers."""

    camera: Camera = field(default_factory=Camera)
    board: dict[tuple[int, int], str] = field(default_factory=dict)
    rack: list[bool] = field(default_factory=lambda: [True] * 15)
    stray: list[tuple[float, float]] = field(default_factory=list)
    light: float = 1.0
    covered: set[int] = field(default_factory=set)

    def render(self) -> np.ndarray:
        import cv2

        from modules import mat

        h = self.camera.plane_homography() @ raster_to_mat()
        frame = cv2.warpPerspective(raster(), h, (self.camera.width, self.camera.height), flags=cv2.INTER_LINEAR,
                                    borderValue=(90, 80, 70))
        for marker_id in self.covered:                                  # a hand over a marker
            x, y = mat.MARKERS[marker_id]
            quad = self.camera.project(np.array([[x + dx, y + dy, 0.0] for dx, dy in
                                                 ((-20, -20), (20, -20), (20, 20), (-20, 20))]))
            cv2.fillConvexPoly(frame, quad.astype(np.int32), (200, 160, 140))
        pieces = [(mat.point_mm(*p), who) for p, who in self.board.items()]
        pieces += [(mat.RACK[n], "arm") for n, full in enumerate(self.rack) if full]
        pieces += [(xy, "arm") for xy in self.stray]
        cam = np.asarray(self.camera.position)
        for (x, y), who in sorted(pieces, key=lambda p: -math.hypot(p[0][0] - cam[0], p[0][1] - cam[1])):
            self._piece(frame, (x, y), COLORS[who])
        out = np.clip(frame.astype(float) * self.light, 0, 255)
        return out.astype(np.uint8)

    def _piece(self, frame: np.ndarray, xy: Sequence[float], color: Sequence[int]) -> None:
        import cv2

        r, tall = 6.0, 30.0
        ring = [(xy[0] + r * math.cos(a), xy[1] + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 24,
                                                                                         endpoint=False)]
        side = self.camera.project(np.array([[x, y, z] for x, y in ring for z in (0.0, tall)]))
        hull = cv2.convexHull(side.astype(np.float32)).astype(np.int32)
        cv2.fillConvexPoly(frame, hull, tuple(int(v) for v in color))
        top = self.camera.project(np.array([[x, y, tall] for x, y in ring]))
        lighter = tuple(int(min(255, v * 1.15 + 10)) for v in color)
        cv2.fillConvexPoly(frame, cv2.convexHull(top.astype(np.float32)).astype(np.int32), lighter)


# --------------------------------------------------------------------------- doubles


class FakeArm:
    """An SO-101 follower double: keeps a joint state, records every target, and moves pieces on the table.

    ``targets`` holds ``(method, joints_deg, gripper, label)``. The gripper closing (below 0.3) with its tip under
    30 mm and within 8 mm of a full slot picks that piece (unless ``empty_slots`` says the slot only looks full);
    opening (0.3 and over) lets a held piece go: onto a point or a slot within 8 mm, else it lies where it fell.
    ``mat_origin`` and ``mat_turn`` say where the real mat lies on the table. ``latch()`` makes every later
    command raise ``StoppedByUser``, as a Stop does."""

    def __init__(self, table: Table, start_deg: Sequence[float] = REST_DEG, *,
                 devices: dict[str, Any] | None = None) -> None:
        from monorobot.sdk.kinematics.so101 import SO101Kinematics

        self.kin = SO101Kinematics()
        self.table = table
        self.start_deg = [float(v) for v in start_deg]
        self.joints_deg = list(self.start_deg)
        self.start_gripper = 0.0
        self.gripper = 0.0
        self.devices: dict[str, Any] = dict(devices or {})
        self.targets: list[tuple[str, list[float], float | None, str]] = []
        self.label: Callable[[], str] = lambda: ""
        self.latched = False
        self.held = False
        self.empty_slots: set[int] = set()
        self.mat_origin = pan_axis_mm()
        self.mat_turn = 0.0
        self.placed: list[tuple[float, float]] = []

    def latch(self) -> None:
        self.latched = True

    def tip_mat(self, joints_deg: Sequence[float]) -> tuple[float, float, float]:
        p = self.kin.tip(joints_deg)[:3, 3] * 1000.0
        dx, dy = p[0] - self.mat_origin[0], p[1] - self.mat_origin[1]
        a = math.radians(-self.mat_turn)
        return math.cos(a) * dx - math.sin(a) * dy, math.sin(a) * dx + math.cos(a) * dy, float(p[2])

    def get_joint_positions(self) -> list[float]:
        return [math.radians(v) for v in self.joints_deg]

    def gripper_get_width(self) -> float:
        return max(self.gripper, 0.2) if self.held else self.gripper

    def send_teleop_action(self, arm_joints_rad: list[float], gripper_width: float) -> bool:
        if self.latched:
            from monorobot.hal.rpc_protocol import StoppedByUser

            raise StoppedByUser("[SO101FollowerAdapter.send_teleop_action] not run: stopped by the user",
                                call="SO101FollowerAdapter.send_teleop_action")
        assert len(arm_joints_rad) == 5, arm_joints_rad
        assert all(math.isfinite(v) for v in arm_joints_rad)
        assert 0.0 <= gripper_width <= 1.0, gripper_width
        joints = [math.degrees(v) for v in arm_joints_rad]
        self.targets.append(("send_teleop_action", joints, float(gripper_width), self.label()))
        before = self.gripper
        self.joints_deg, self.gripper = joints, float(gripper_width)
        self._moved(before)
        return True

    def _moved(self, before: float) -> None:
        from modules import mat

        x, y, z = self.tip_mat(self.joints_deg)
        if not self.held and self.gripper < 0.3 <= before and z < 30.0:
            for n, (sx, sy) in enumerate(mat.RACK):
                if self.table.rack[n] and math.hypot(sx - x, sy - y) < 8.0:
                    if n not in self.empty_slots:
                        self.table.rack[n] = False
                        self.held = True
                    return
        if self.held and self.gripper >= 0.3 > before:
            self.held = False
            self.placed.append((x, y))
            for p in mat.all_points():
                px, py = mat.point_mm(*p)
                if math.hypot(px - x, py - y) < 8.0 and z < 40.0:
                    self.table.board[p] = "arm"
                    return
            for n, (sx, sy) in enumerate(mat.RACK):
                if not self.table.rack[n] and math.hypot(sx - x, sy - y) < 8.0 and z < 40.0:
                    self.table.rack[n] = True
                    return
            self.table.stray.append((x, y))

    def move_joints(self, joints: list[float], speed: float = 0.5, **kwargs: Any) -> bool:
        raise AssertionError("the app must never call move_joints on an SO-101")

    def move_to_pose(self, *args: Any, **kwargs: Any) -> bool:
        raise AssertionError("the app must never call move_to_pose")

    def labels(self) -> list[str]:
        return [label for *_, label in self.targets]


class FakeCamera:
    """A camera in its own process: ``latest_frame()`` gives ``(frame, seq)``, the table drawn anew each read."""

    def __init__(self, table: Table, *, blank: bool = False) -> None:
        self.table = table
        self.reads = 0
        self.blank = blank

    def is_connected(self) -> bool:
        return True

    def latest_frame(self) -> tuple[np.ndarray | None, int]:
        if self.blank:
            return None, 0
        self.reads += 1
        return self.table.render(), self.reads


class FakeInbox:
    def __init__(self) -> None:
        self.waiting: list[Any] = []

    def say(self, text: str) -> None:
        self.waiting.append(SimpleNamespace(text=text, kind="text"))

    def poll(self) -> list[Any]:
        out, self.waiting = self.waiting, []
        return out


def tiebreak_policy(table: Table, *, cost: float = 0.0003) -> Callable[[Any], Any]:
    """A stand-in model for the tiebreak: answers ``{"piece": "yes"}`` (or "no" once ``policy.yes`` is False) to
    every chat call, at ``cost`` each; the key check and anything else get the stand-in's defaults."""
    from monorobot.sdk.testing.openrouter import Reply

    def answer(call: Any) -> Any:
        if call.path != CHAT:
            return None
        piece = "yes" if answer.yes else "no"
        return Reply.content(json.dumps({"piece": piece}), model=call.model, cost=cost)

    answer.yes = True  # type: ignore[attr-defined]
    return answer


# --------------------------------------------------------------------------- the app on a fake arm


class Rig:
    """The app on a ``FakeArm`` with a drawn table, a camera, an inbox and (optionally) the stand-in model, stepped
    tick by tick. A tick waits in real time for a model call in flight (unless ``hold``)."""

    def __init__(self, main: ModuleType, data_dir: Path, *, robot_type: str = SO101, camera: str | None = "front",
                 standin: Any = None, table: Table | None = None, calibrated: bool = True,
                 start: Sequence[float] = REST_DEG) -> None:
        from monorobot.sdk.app_config import AppConfig

        self.table = table if table is not None else Table()
        self.arm = FakeArm(self.table, start)
        self.camera: FakeCamera | None = None
        if camera is not None:
            self.camera = FakeCamera(self.table, blank=camera == "blank")
            self.arm.devices["front"] = self.camera
        if calibrated:
            ax, ay = pan_axis_mm()
            (data_dir / "arm-calibration.json").write_text(json.dumps(
                {"robot_type": SO101, "mat": "gomoku-mat-A3", "origin_mm": [ax, ay], "turn_deg": 0.0}))
        config = AppConfig.load(APP_DIR / "robot.yaml")
        config.robot.type = robot_type
        self.app = getattr(main, APP_CLASS)(config)
        self.app.robot = self.arm
        self.app.make_arm = lambda rate_hz: shared_arm()
        self.inbox = FakeInbox()
        self.app.make_inbox = lambda: self.inbox
        if standin is not None:
            self.app.models_url = standin.url
        self.arm.label = lambda: self.app._motion.label if getattr(self.app, "_motion", None) is not None else ""
        self.hold = False
        self.set_up = False

    def setup(self) -> None:
        self.app.setup()
        self.set_up = True

    def tick(self) -> None:
        if not self.set_up:
            self.setup()
        wait = getattr(self.app, "_wait", None)
        deadline = time.monotonic() + 15.0
        while wait is not None and not self.hold and not wait.pending.done() and time.monotonic() < deadline:
            time.sleep(0.002)
        self.app.loop()
        self.app.tick += 1

    def run(self, until: Callable[[Rig], bool], *, limit: int = 60000) -> int:
        for n in range(limit):
            if self.set_up and until(self):
                return n
            self.tick()
        raise AssertionError(f"not done after {limit} ticks; outcomes {getattr(self.app, 'outcomes', None)}")

    def idle(self) -> bool:
        app = self.app
        return app.job is None and app._motion is None and not app.queue

    def waiting_for_you(self) -> bool:
        typed = self.app._typed
        return typed is not None and typed.answer is None and self.app._motion is None

    def ask(self, text: str) -> str:
        """Types ``text`` once the app is idle, and runs until that job is over; its outcome."""
        self.run(lambda r: r.idle())
        before = len(self.app.outcomes)
        self.inbox.say(text)
        self.run(lambda r: len(r.app.outcomes) > before and r.idle())
        return self.app.outcomes[-1]

    def say_when_asked(self, text: str) -> None:
        """Runs until the app waits for a typed answer, then types ``text``."""
        self.run(lambda r: r.waiting_for_you())
        self.inbox.say(text)

    def play(self, text: str, *, confirm: str | None = "ok") -> str:
        """Types ``text`` (a move or "your turn"); answers the release question with ``confirm``; the outcome."""
        self.run(lambda r: r.idle())
        before = len(self.app.outcomes)
        self.inbox.say(text)
        while True:
            self.run(lambda r: (len(r.app.outcomes) > before and r.idle()) or r.waiting_for_you())
            if len(self.app.outcomes) > before and self.idle():
                return self.app.outcomes[-1]
            assert confirm is not None, "the app asked for a confirmation"
            self.inbox.say(confirm)
            self.run(lambda r: not r.waiting_for_you())

    def close(self) -> None:
        if self.set_up:
            self.app.on_shutdown()


# --------------------------------------------------------------------------- the motion rules


def urdf_limits_deg() -> list[tuple[float, float]]:
    from monorobot.sdk.kinematics.so101 import JOINTS, urdf_path

    limits: dict[str, tuple[float, float]] = {}
    for joint in ET.parse(urdf_path()).getroot().iter("joint"):
        limit = joint.find("limit")
        if joint.get("name") in JOINTS and limit is not None:
            limits[joint.get("name", "")] = (math.degrees(float(limit.get("lower", "0"))),
                                             math.degrees(float(limit.get("upper", "0"))))
    return [limits[name] for name in JOINTS]


def _outside_by(joints: Sequence[float], limits: Sequence[tuple[float, float]]) -> list[float]:
    return [max(lo - v, v - hi, 0.0) for v, (lo, hi) in zip(joints, limits, strict=True)]


def assert_motion_ok(arm: FakeArm, rate_hz: float) -> None:
    """Every target the app sent follows the rules: at most ``min(45, 3 x rate) / rate`` degrees from the last one
    (the first from where the arm started); inside the SDK's SO-101 envelope (or, in a glide that starts outside
    it, never further out), the URDF limits and the SDK's own safety check; only ``send_teleop_action``; the
    gripper between 0 and 1 and never faster than 0 to 1 in a second."""
    from monorobot.hal.adapters.hf_so101.follower import SO101FollowerAdapter
    from monorobot.hal.safety import SafetyMonitor
    from monorobot.sdk.motion import AIR_DEG_S, envelope_for

    assert arm.targets, "the app commanded nothing"
    assert {m for m, *_ in arm.targets} == {"send_teleop_action"}
    envelope = list(envelope_for(SO101).values())
    urdf = urdf_limits_deg()
    monitor = SafetyMonitor.for_adapter(SO101FollowerAdapter)
    step = min(MAX_STEP_DEG, AIR_DEG_S / rate_hz)
    prev, prev_gripper = arm.start_deg, arm.start_gripper
    for i, (_method, joints, gripper, label) in enumerate(arm.targets):
        for a, b in zip(prev, joints, strict=True):
            assert abs(b - a) <= step + EPS, f"target {i} ({label}): a joint moves {abs(b - a):.3f} degrees in a tick"
        out, prev_out = _outside_by(joints, envelope), _outside_by(prev, envelope)
        if any(o > EPS for o in out):
            assert all(o <= p + EPS for o, p in zip(out, prev_out, strict=True)), \
                f"target {i} ({label}): further outside the envelope"
        assert not any(o > EPS for o in _outside_by(joints, urdf)), f"target {i} ({label}): outside the URDF limits"
        monitor.validate_call("move_joints", [[math.radians(v) for v in joints]], {})
        assert gripper is not None and 0.0 <= gripper <= 1.0
        assert abs(gripper - prev_gripper) <= 1.0 / rate_hz + EPS, f"target {i}: the gripper snaps"
        prev, prev_gripper = joints, gripper


# --------------------------------------------------------------------------- the simulated follower under run()


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def run_under_sdk(main: ModuleType, tmp_path: Path, *, until: Callable[[Any], bool],
                  timeout_s: float = 240.0) -> tuple[Any, int, dict[str, Any]]:
    """Run the app with the SDK's own ``run()`` on the simulated follower, in this process (its clock
    ``SIM_SPEEDUP`` times real time); ``until(app)``, checked from another thread, ends the run with ``finish()``.
    Returns ``(app, exit code, the simulated arm's state)``. Fails on a "single goal" or "was cut to" warning."""
    pytest.importorskip("monorobot.hal.adapters.sim_so101")
    from monorobot.sdk.app_config import AppConfig

    config = AppConfig.load(APP_DIR / "robot.yaml")
    config.robot.type = SIM
    config.robot.isolate = False
    config.robot.kwargs = {"robot_id": "sim-follower-1", "state_dir": str(tmp_path / "sim"), "time_scale": SIM_SPEEDUP}
    config.devices = []
    app = getattr(main, APP_CLASS)(config)
    done, timed_out = threading.Event(), threading.Event()

    def watch() -> None:
        deadline = time.monotonic() + timeout_s
        while not done.wait(0.02):
            if time.monotonic() > deadline:
                timed_out.set()
                app.finish()
                return
            try:
                if until(app):
                    app.finish()
                    return
            except AttributeError:      # setup() hasn't run yet
                pass

    records = _Records()
    sim_log = logging.getLogger("monorobot.hal.adapters.sim_so101")
    sim_log.addHandler(records)
    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        code = app.run()
    finally:
        done.set()
        watcher.join(timeout=1.0)
        sim_log.removeHandler(records)
    assert not timed_out.is_set(), f"the run took over {timeout_s} s"
    jumps = [m for m in records.messages if SINGLE_GOAL in m or CUT_GOAL in m]
    assert not jumps, jumps
    assert app.robot.big_goals == 0 and getattr(app.robot, "cut_goals", 0) == 0
    state = json.loads((tmp_path / "sim" / "sim-follower-1.json").read_text())
    return app, code, state


# --------------------------------------------------------------------------- build


def built_package(tmp_path: Path) -> tuple[dict[str, Any], list[str]]:
    """``monorobot build`` on a copy of the app folder, in a sandbox home with no tokens; the manifest and names."""
    copy = tmp_path / "build" / APP_DIR.name
    shutil.copytree(APP_DIR, copy, ignore=shutil.ignore_patterns(".git", "dist", "__pycache__", ".pytest_cache",
                                                                  ".ruff_cache", ".venv"))
    home = tmp_path / "build-home"
    (home / "gh").mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if k not in TOKEN_VARS}
    env.update({"HOME": str(home), "MONOROBOT_HOME": str(home / ".monorobot"), "GH_CONFIG_DIR": str(home / "gh")})
    env.update(SIM_ONLY_SWITCHES)
    out = tmp_path / "build" / "out"
    proc = subprocess.run([sys.executable, "-m", "monorobot", "build", str(copy), "--out-dir", str(out)],
                          cwd=copy, env=env, capture_output=True, text=True, timeout=180, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    packages = list(out.glob("*.mrbot"))
    assert len(packages) == 1, packages
    with tarfile.open(packages[0], "r:gz") as tar:
        names = tar.getnames()
        member = tar.extractfile("manifest.json")
        assert member is not None
        manifest = json.loads(member.read())
    return manifest, names
