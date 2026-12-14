"""The rehearsal: on the simulated SO-101 follower (no camera), and with the rehearse setting on the real arm, you
type your moves as points and the arm plays its moves with the same motion, with no picture, no calibration and
no model call: motion only. Then a rehearsed game on the SDK's own simulated follower under the SDK's own
``run()``."""

from __future__ import annotations

import json
from pathlib import Path
from types import ModuleType

import pytest
from conftest import SIM, Rig, assert_motion_ok, run_under_sdk, write_settings


def _no_models(app) -> None:
    def refuse() -> None:
        raise AssertionError("a rehearsal must not make a model client")

    app.make_models = refuse


@pytest.mark.parametrize("camera", [None, "front"])
def test_the_simulated_arm_rehearses_a_game(main: ModuleType, data_dir: Path, camera: str | None,
                                            caplog: pytest.LogCaptureFixture) -> None:
    r = Rig(main, data_dir, robot_type=SIM, camera=camera, calibrated=False)
    _no_models(r.app)
    try:
        assert r.ask("new game") == "started"
        assert r.play("your turn") == "needs a point"
        assert r.play("d4") == "played"
        assert r.play("c3") == "played"
    finally:
        r.close()
    app = r.app
    assert app.rehearsal and app.models is None and app.frames is None and app.cal is None
    if r.camera is not None:
        assert r.camera.reads == 0                     # a host webcam on the simulated arm is never read
    assert app.game.board[(3, 3)] == "you" and app.game.board[(2, 2)] == "you"
    assert list(app.game.board.values()).count("arm") == 2
    assert sorted(m["how"] for m in app.game.moves) == ["placed", "placed", "typed", "typed"]
    assert "Rehearsal (the simulated arm has no camera)" in caplog.text
    assert "Motion only: nothing is read from a board" in caplog.text
    assert not (data_dir / "arm-calibration.json").exists()
    assert (data_dir / "gomoku-mat-A3.pdf").exists() and (data_dir / "gomoku-mat-A3.svg").exists()
    labels = r.arm.labels()
    assert sum(1 for i, x in enumerate(labels) if x == "closing" and labels[i - 1] != "closing") == 2
    assert r.arm.joints_deg == pytest.approx(list(app.arm.park_deg))
    assert_motion_ok(r.arm, 30.0)


def test_the_rehearse_setting_on_the_real_arm(main: ModuleType, data_dir: Path) -> None:
    write_settings(data_dir, rehearse=True, arm_first=True, confirm_release=False)
    r = Rig(main, data_dir, camera=None, calibrated=False)          # no camera, no key, no calibration needed
    _no_models(r.app)
    try:
        assert r.ask("new game") == "played"
        assert r.app.game.board == {(3, 3): "arm"}
        assert not r.app.queue                                      # no calibration was queued
    finally:
        r.close()
    assert_motion_ok(r.arm, 30.0)


def test_a_rehearsed_game_to_the_end(main: ModuleType, data_dir: Path, caplog: pytest.LogCaptureFixture) -> None:
    write_settings(data_dir, confirm_release=False)
    r = Rig(main, data_dir, robot_type=SIM, camera=None, calibrated=False)
    order = ["a1", "g1", "a7", "g7", "a4", "g4", "d1", "d7", "b1", "f1", "b7", "f7", "c1", "e1"]
    try:
        r.ask("new game")
        for name in order:
            if r.app.game.over:
                break
            from modules.mat import parse_point

            if parse_point(name) in r.app.game.board:
                continue
            r.play(name)
    finally:
        r.close()
    assert r.app.game.over == "the arm won"
    assert "I win. Five in a row" in caplog.text
    assert_motion_ok(r.arm, 30.0)


def test_a_typed_stop_during_a_rehearsal(main: ModuleType, data_dir: Path) -> None:
    r = Rig(main, data_dir, robot_type=SIM, camera=None, calibrated=False)
    try:
        r.ask("new game")
        r.inbox.say("d4")
        r.run(lambda rig: "lowering" in rig.arm.labels())
        r.inbox.say("stop")
        r.run(lambda rig: rig.idle())
    finally:
        r.close()
    assert r.app.outcomes[-1] == "stopped"
    assert r.app.next_slot == 0                                      # the piece goes back to slot 1
    assert r.arm.joints_deg == pytest.approx(list(r.app.arm.park_deg))
    assert_motion_ok(r.arm, 30.0)


@pytest.mark.slow
def test_a_rehearsed_turn_on_the_simulated_follower_under_run(main: ModuleType, data_dir: Path, tmp_path: Path,
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    write_settings(data_dir, confirm_release=False)
    run_input = data_dir / "run.input.jsonl"
    lines = [{"seq": 1, "at": 1765670400000, "kind": "text", "text": "new game"},
             {"seq": 2, "at": 1765670400001, "kind": "text", "text": "d4"}]
    run_input.write_text("".join(json.dumps(line) + "\n" for line in lines))
    run_input.chmod(0o600)
    monkeypatch.setenv("MONOROBOT_RUN_INPUT", str(run_input))

    def done(a) -> bool:
        return a.outcomes[-2:] == ["started", "played"] and a.job is None and a._motion is None

    app, code, state = run_under_sdk(main, tmp_path, until=done)
    assert code == 0
    assert app.models is None and app.rehearsal
    assert app.game.board[(3, 3)] == "you" and len(app.game.board) == 2
    assert state
    assert app._at == pytest.approx(list(app.arm.park_deg))         # the last target sent was the park
