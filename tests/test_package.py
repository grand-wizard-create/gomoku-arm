"""The listing, robot.yaml, README and NOTICE say what the proposal and the house style ask, nothing names a third
party outside the credits, the copied modules carry their headers, and ``monorobot build`` packages the app."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest
from conftest import APP_DIR, built_package

FORBIDDEN = ("RUA", "Hebbian", "Unitree", "RobotSkills", "Navi", "Roomba")
CREDIT = (
    "Inspired by the g1d-gomoku skill in Unitree RobotSkills (github.com/unitreerobotics/unitree_robotskills, "
    "Apache-2.0, commit 8385ad7), where a Unitree G1-D plays 19x19 gomoku with four cameras and a human release "
    "confirmation. This app is an independent, simplified adaptation for small desktop arms on a 7x7 board; it is "
    "not made, tested or endorsed by Unitree. Move rule after skills/g1d-gomoku/src/gomoku_engine.py."
)
SHIPPED = ["main.py", "robot.yaml", "pyproject.toml", "README.md", "LICENSE", "NOTICE", ".gitignore",
           "modules/__init__.py", "modules/arms.py", "modules/effects.py", "modules/engine.py", "modules/frames.py",
           "modules/mat.py", "modules/reader.py", "modules/print/gomoku-mat-A3.pdf",
           "modules/print/gomoku-mat-A3.svg", "modules/print/gomoku-piece.stl"]


def text(name: str) -> str:
    return (APP_DIR / name).read_text(encoding="utf-8")


def flat(value: str) -> str:
    return " ".join(value.split())


def has_word(value: str, word: str) -> bool:
    return re.search(rf"\b{re.escape(word)}\b", value) is not None


def test_pyproject() -> None:
    data = tomllib.loads(text("pyproject.toml"))
    project, tool = data["project"], data["tool"]["monorobot"]
    assert project["name"] == "gomoku-arm" and project["version"] == "0.1.0"
    assert project["dependencies"] == ["monorobot"] and project["requires-python"] == ">=3.12"
    assert tool["author"] == "grand-wizard-create" and tool["license"] == "Apache-2.0"
    assert tool["network"] is True                      # it calls a model, for tiebreaks only
    assert tool["robots"] == ["hf_so101_follower"]
    assert tool["inputs"] == ["text"] and tool["whats_new"] == "First version."
    assert tool["description"] == project["description"]
    assert [k["name"] for k in tool["api_keys"]] == ["model"] and tool["api_keys"][0]["required"] is False
    description = tool["description"]
    for word in (*FORBIDDEN, "Claude", "OpenRouter", "Haiku", "Sonnet", "strong", "frontier"):
        assert not has_word(description, word), word
    assert "not yet run on a real robot" in description
    assert "simulated arm" in description and "stand-in model" in description and "motion only" in description
    assert "7x7" in description


def test_robot_yaml() -> None:
    from monorobot.sdk.app_config import AppConfig

    config = AppConfig.load(APP_DIR / "robot.yaml")
    assert config.rate_hz == 30 and config.robot.type == "hf_so101_follower" and config.robot.isolate is True
    assert config.robot.kwargs == {"use_default_calibration": True}
    assert [(d.name, d.type, d.required) for d in config.devices] == [("front", "camera", False)]


def test_the_simulated_follower_plays_the_so101_with_no_camera() -> None:
    from monorobot.sdk.app_config import AppConfig
    from monorobot.sdk.bindings import RunSettings, apply_run_settings

    out = apply_run_settings(AppConfig.load(APP_DIR / "robot.yaml"),
                             RunSettings(robot_type="sim_so101_follower", devices={}),
                             app_robots=["hf_so101_follower"])
    assert out.robot.type == "sim_so101_follower" and out.devices == []


def test_names_appear_only_in_the_credits() -> None:
    readme = text("README.md")
    body, credits = readme.split("## Credits", 1)
    assert readme.splitlines()[0] == "# Gomoku Player"
    for word in FORBIDDEN:
        assert not has_word(body, word), word
    assert CREDIT in flat(credits)
    assert "Not affiliated with or endorsed by Unitree." in credits
    assert "Tell It" in credits


def test_the_code_and_the_prints_name_no_one() -> None:
    paths = [APP_DIR / "main.py", APP_DIR / "robot.yaml", *sorted((APP_DIR / "modules").glob("*.py")),
             APP_DIR / "modules" / "print" / "gomoku-mat-A3.svg"]
    for path in paths:
        for word in FORBIDDEN:
            assert not has_word(path.read_text(encoding="utf-8"), word), (path.name, word)
    pdf = (APP_DIR / "modules" / "print" / "gomoku-mat-A3.pdf").read_bytes()
    assert not any(word.encode() in pdf for word in FORBIDDEN)


def test_readme_says_what_was_tested_and_no_more() -> None:
    readme = flat(text("README.md"))
    assert ("This app has not yet run on a real robot, a real camera, a printed mat or real pieces, and no game "
            "has been recorded.") in readme
    assert "The simulated SO-101 follower: motion only." in readme
    for section in ("## What it does, honestly", "## What it runs on", "## What was tested", "## What you need",
                    "## Set it up", "## Tell it things", "## Settings", "## What it costs", "## Safety",
                    "## Limits", "## Not measured yet", "## Stop it", "## Credits", "## License"):
        assert section in text("README.md"), section
    low = readme.lower()
    assert "works in simulation" not in low and "frontier" not in low and "skill app" not in low
    assert "port of" not in low and "watches for a change" not in low
    assert "the first player has a big edge" in low
    assert "not strong" in low
    assert "12 mm across and 30 mm tall" in readme and "25 mm apart" in readme
    assert "Claude Haiku via OpenRouter" in readme


def test_notice_and_copied_modules() -> None:
    notice = text("NOTICE")
    assert notice.startswith("Gomoku Player\n\nThis product is licensed under the Apache License, Version 2.0 "
                             "(see LICENSE).")
    assert "Move rule after the g1d-gomoku skill in Unitree RobotSkills (Apache-2.0)" in notice
    assert "Not affiliated with or endorsed by Unitree." in notice
    assert "Version 2.0, January 2004" in text("LICENSE")
    assert not (APP_DIR / "licenses").exists()          # nothing of theirs is copied, so no licence text to ship
    for name in ("effects.py", "frames.py"):
        assert text(f"modules/{name}").startswith(f"# Copied unchanged from Tell It (our own app, Apache-2.0), "
                                                  f"modules/{name} at commit e9da823.\n")


@pytest.mark.slow
def test_it_builds(tmp_path: Path) -> None:
    manifest, names = built_package(tmp_path)
    for name in SHIPPED:
        assert name in names, name
    assert not any(n.startswith("tests") for n in names)
    assert manifest["name"] == "gomoku-arm" and manifest["version"] == "0.1.0"
    assert manifest["permissions"]["network"] is True
    assert manifest["compat"]["robots"] == ["hf_so101_follower"]
    assert manifest["api_keys"][0]["name"] == "model" and manifest["api_keys"][0]["required"] is False
    assert manifest["inputs"] == ["text"]
