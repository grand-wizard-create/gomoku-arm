"""Whole turns and games on a recording fake arm, with the board drawn and seen by a simulated front camera, and the
SDK's stand-in OpenRouter on 127.0.0.1 for the tiebreak: your move read from the picture, the arm's move picked,
placed after your ok, put back after a no; a typed move; a win; the tiebreak (and with no key, being asked);
the budget refusing a tiebreak before it is sent; Stop and a typed stop during a tiebreak; a typed stop while
holding a piece; a read that doesn't add up; a piece of the arm's that went missing; an empty rack; an empty
grasp. No network, no real key, no camera."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

pytest.importorskip("cv2")
pytest.importorskip("monorobot.sdk.testing.openrouter")

from conftest import CHAT, FAKE_KEY, Rig, Table, assert_motion_ok, tiebreak_policy, write_settings  # noqa: E402
from monorobot.sdk.testing.openrouter import Reply, StandIn  # noqa: E402

from modules import mat  # noqa: E402


@pytest.fixture
def table() -> Table:
    return Table()


@pytest.fixture
def policy(table: Table) -> Any:
    return tiebreak_policy(table)


@pytest.fixture
def standin(fake_key: str, policy: Any) -> Iterator[StandIn]:
    server = StandIn(key=fake_key, policy=policy)
    try:
        yield server
    finally:
        server.close()


def make_rig(main: ModuleType, data_dir: Path, standin: StandIn | None, table: Table, **kw: Any) -> Rig:
    return Rig(main, data_dir, standin=standin, table=table, **kw)


def game_json(data_dir: Path) -> dict[str, Any]:
    files = sorted((data_dir / "games").glob("*/game.json"))
    assert files
    return json.loads(files[-1].read_text())


def p(name: str) -> tuple[int, int]:
    point = mat.parse_point(name)
    assert point is not None
    return point


def test_a_turn_read_from_the_picture_then_the_arm_places_its_piece(main: ModuleType, data_dir: Path,
                                                                    standin: StandIn, table: Table,
                                                                    caplog: pytest.LogCaptureFixture) -> None:
    r = make_rig(main, data_dir, standin, table)
    try:
        assert r.ask("new game") == "started"
        table.board[p("d4")] = "you"
        assert r.play("your turn") == "played"
    finally:
        r.close()
    game = r.app.game
    assert game.board == {p("d4"): "you", p("d3"): "arm"}
    assert table.board == game.board and table.rack == [False] + [True] * 14 and table.stray == []
    assert game.moves == [{"who": "you", "point": "D4", "how": "read"}, {"who": "arm", "point": "D3", "how": "placed"}]
    assert r.arm.joints_deg == pytest.approx(list(r.app.arm.park_deg))
    assert_motion_ok(r.arm, 30.0)
    labels = r.arm.labels()
    assert labels.index("closing") < labels.index("carrying") < labels.index("lowering") < labels.index("letting go")
    assert standin.calls_to(CHAT) == []                              # the colours decided: no tiebreak
    record = game_json(data_dir)
    assert record["board"] == {"D4": "you", "D3": "arm"} and record["to_move"] == "you"
    assert (data_dir / "games").glob("*/read-1.jpg")
    assert "My piece is over D3" in caplog.text and FAKE_KEY not in caplog.text


def test_no_puts_the_piece_back_in_its_slot_and_the_same_slot_is_used_next(main: ModuleType, data_dir: Path,
                                                                            standin: StandIn, table: Table) -> None:
    r = make_rig(main, data_dir, standin, table)
    try:
        r.ask("new game")
        table.board[p("c3")] = "you"
        assert r.play("your turn", confirm="no") == "put back"
        assert table.rack[0] and table.board == {p("c3"): "you"} and r.app.next_slot == 0
        assert r.app.game.to_move == "arm"
        assert r.play("your turn") == "played"                        # reads no new piece, then moves
        assert not table.rack[0] and len(table.board) == 2
    finally:
        r.close()
    assert_motion_ok(r.arm, 30.0)


def test_with_the_release_question_off_it_lets_go_at_once(main: ModuleType, data_dir: Path, standin: StandIn,
                                                          table: Table) -> None:
    write_settings(data_dir, confirm_release=False, arm_first=True)
    r = make_rig(main, data_dir, standin, table)
    try:
        assert r.ask("new game") == "played"                          # the arm goes first: the centre
        assert table.board == {p("d4"): "arm"}
    finally:
        r.close()


def test_a_typed_move_needs_no_read(main: ModuleType, data_dir: Path, standin: StandIn, table: Table) -> None:
    r = make_rig(main, data_dir, standin, table)
    try:
        r.ask("new game")
        reads = r.app.game.reads
        table.board[p("b2")] = "you"
        assert r.play("b2") == "played"
        assert r.app.game.reads == reads
        assert r.play("b2") == "point taken"
    finally:
        r.close()


def test_a_whole_game_the_arm_wins_and_says_so(main: ModuleType, data_dir: Path, standin: StandIn, table: Table,
                                               caplog: pytest.LogCaptureFixture) -> None:
    """You play the corners and edges, read from the picture each turn; the arm builds its line and wins."""
    order = ["a1", "g1", "a7", "g7", "a4", "g4", "d1", "d7", "b1", "f1", "b7", "f7"]
    r = make_rig(main, data_dir, standin, table)
    try:
        r.ask("new game")
        for name in order:
            if r.app.game.over:
                break
            if p(name) in table.board:
                continue
            table.board[p(name)] = "you"
            r.play("your turn")
    finally:
        r.close()
    game = r.app.game
    assert game.over == "the arm won"
    assert "I win. Five in a row" in caplog.text
    assert table.board == game.board and table.stray == []
    assert all(m["how"] in ("read", "placed") for m in game.moves)
    assert game_json(data_dir)["over"] == "the arm won"
    assert_motion_ok(r.arm, 30.0)


def test_your_win_is_announced_and_the_arm_does_not_move(main: ModuleType, data_dir: Path, standin: StandIn,
                                                         table: Table, caplog: pytest.LogCaptureFixture) -> None:
    r = make_rig(main, data_dir, standin, table)
    try:
        r.ask("new game")
        r.app.game.board.update({p(n): "you" for n in ("a1", "b1", "c1", "d1")})
        r.app.game.board.update({p(n): "arm" for n in ("a7", "b7", "c7", "g4")})
        table.board.update(r.app.game.board)
        sent = len(r.arm.targets)
        table.board[p("e1")] = "you"
        assert r.play("your turn") == "you won"
        assert len(r.arm.targets) == sent
        assert r.ask("your turn") == "no game"
    finally:
        r.close()
    assert "You win! Five in a row: A1 to E1." in caplog.text


def test_an_unsure_point_goes_to_the_tiebreak(main: ModuleType, data_dir: Path, standin: StandIn, table: Table,
                                              caplog: pytest.LogCaptureFixture) -> None:
    r = make_rig(main, data_dir, standin, table)
    try:
        r.ask("new game")
        table.board[p("c4")] = "pale"                                  # a pale piece: the colours can't tell
        assert r.play("your turn") == "played"
    finally:
        r.close()
    calls = standin.calls_to(CHAT)
    assert len(calls) == 1
    body = calls[0].body
    assert body["model"] == "anthropic/claude-haiku-5.5"
    assert body["max_tokens"] == 100 and body["response_format"]["type"] == "json_schema"
    assert r.app.game.moves[0] == {"who": "you", "point": "C4", "how": "read"}
    assert "a model says yes about a piece on C4" in caplog.text


def test_without_a_key_an_unsure_point_is_asked_of_you(main: ModuleType, data_dir: Path, table: Table,
                                                       caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    r = make_rig(main, data_dir, None, table)
    try:
        r.ask("new game")
        assert r.app.models is None
        table.board[p("c4")] = "pale"
        assert r.play("your turn") == "asked you"
        assert "Type the point you played" in caplog.text
        assert r.play("c4") == "played"
    finally:
        r.close()
    assert r.app.game.board[p("c4")] == "you"


def test_a_tiebreak_over_the_game_budget_is_not_sent(main: ModuleType, data_dir: Path, standin: StandIn,
                                                     table: Table, policy: Any,
                                                     caplog: pytest.LogCaptureFixture) -> None:
    """Each answer costs $0.0099 against a $0.01 budget: the first is sent, the next one's reservation would pass
    the budget, so it is refused before it is sent, and you are asked."""
    write_settings(data_dir, game_budget_usd=0.01)
    standin.policy = tiebreak_policy(table, cost=0.0099)
    r = make_rig(main, data_dir, standin, table)
    try:
        r.ask("new game")
        table.board[p("c4")] = "pale"
        assert r.play("your turn") == "played"
        table.board[p("e5")] = "pale"
        assert r.play("your turn") == "asked you"
    finally:
        r.close()
    assert len(standin.calls_to(CHAT)) == 1
    assert "could pass this game's budget of $0.01, so it was not sent" in caplog.text


def test_the_run_budget_stops_tiebreaks(main: ModuleType, data_dir: Path, standin: StandIn, table: Table,
                                        caplog: pytest.LogCaptureFixture) -> None:
    write_settings(data_dir, game_budget_usd=0.5, run_budget_usd=0.05)
    standin.policy = tiebreak_policy(table, cost=0.05)
    r = make_rig(main, data_dir, standin, table)
    try:
        r.ask("new game")
        table.board[p("c4")] = "pale"
        assert r.play("your turn") == "played"
        table.board[p("e5")] = "pale"
        assert r.play("your turn") == "asked you"
    finally:
        r.close()
    assert len(standin.calls_to(CHAT)) == 1
    assert "this run has spent its $0.05 for tiebreaks" in caplog.text


def test_a_game_never_takes_the_run_past_its_budget(main: ModuleType, data_dir: Path, standin: StandIn,
                                                    table: Table, caplog: pytest.LogCaptureFixture) -> None:
    """$0.0499 a call, $0.05 a run, $0.50 a game: after one call the run has $0.0001 left, so the next call's
    reservation would pass the run's budget and it is not sent (before, only "spent < run budget" was checked, and
    it was sent), even though the game's own budget is much bigger."""
    write_settings(data_dir, game_budget_usd=0.5, run_budget_usd=0.05)
    standin.policy = tiebreak_policy(table, cost=0.0499)
    r = make_rig(main, data_dir, standin, table)
    try:
        r.ask("new game")
        table.board[p("c4")] = "pale"
        assert r.play("your turn") == "played"
        table.board[p("e5")] = "pale"
        assert r.play("your turn") == "asked you"
    finally:
        r.close()
    assert len(standin.calls_to(CHAT)) == 1
    assert r.app.models.spent_usd <= 0.05
    assert "so it was not sent" in caplog.text


def _until_thinking(r: Rig, standin: StandIn, table: Table) -> None:
    """Set up, start a game, and a turn whose tiebreak answers only after 30 s."""
    r.ask("new game")
    table.board[p("c4")] = "pale"
    standin.script.append(Reply.content('{"piece": "yes"}', delay_s=30.0))
    r.hold = True
    r.inbox.say("your turn")
    r.run(lambda rig: rig.app._wait is not None)


def test_stop_during_a_tiebreak(main: ModuleType, data_dir: Path, standin: StandIn, table: Table) -> None:
    r = make_rig(main, data_dir, standin, table)
    _until_thinking(r, standin, table)
    pending = r.app._wait.pending
    time.sleep(0.2)
    assert not pending.done()
    sent = len(r.arm.targets)

    r.app.finish()                                                   # what Stop, Ctrl+C or the run ending sets
    started = time.monotonic()
    r.app.loop()
    assert time.monotonic() - started < 0.5                          # the loop doesn't wait for the call
    assert r.app._halted and pending.done()
    with pytest.raises(Exception, match="cancelled"):
        pending.result(0)
    for _ in range(30):
        r.app.loop()
        r.app.tick += 1
    assert len(r.arm.targets) == sent                                # nothing more is sent
    r.app.on_shutdown()
    assert r.app.models._closed
    assert len(standin.calls_to(CHAT)) == 1
    assert r.app.outcomes[-1] == "stopped"


def test_a_typed_stop_during_a_tiebreak(main: ModuleType, data_dir: Path, standin: StandIn, table: Table) -> None:
    r = make_rig(main, data_dir, standin, table)
    try:
        _until_thinking(r, standin, table)
        pending = r.app._wait.pending
        r.inbox.say("stop")
        r.hold = False
        r.run(lambda rig: rig.idle())
        assert pending.done()
        assert r.app.outcomes[-1] == "stopped"
        assert r.app.game.board == {}
    finally:
        r.close()


def test_a_typed_stop_while_holding_lets_go_and_keeps_the_slot(main: ModuleType, data_dir: Path,
                                                               standin: StandIn, table: Table,
                                                               caplog: pytest.LogCaptureFixture) -> None:
    r = make_rig(main, data_dir, standin, table)
    try:
        r.ask("new game")
        table.board[p("d4")] = "you"
        r.inbox.say("your turn")
        r.run(lambda rig: "carrying" in rig.arm.labels())
        r.inbox.say("stop")
        r.run(lambda rig: rig.idle())
        assert r.app.outcomes[-1] == "stopped"
        assert len(table.stray) == 1 and not table.rack[0]           # dropped where the arm was
        assert r.app.next_slot == 0 and r.app.game.to_move == "arm"
        assert "put it back in slot 1" in caplog.text
        assert r.arm.joints_deg == pytest.approx(list(r.app.arm.park_deg))
        table.stray.clear()
        table.rack[0] = True                                          # you put it back
        assert r.play("your turn") == "played"
        assert not table.rack[0] and r.app.game.board[p("d3")] == "arm"
    finally:
        r.close()
    assert_motion_ok(r.arm, 30.0)


def test_a_stop_while_the_piece_waits_over_its_point(main: ModuleType, data_dir: Path, standin: StandIn,
                                                     table: Table) -> None:
    r = make_rig(main, data_dir, standin, table)
    try:
        r.ask("new game")
        table.board[p("d4")] = "you"
        r.inbox.say("your turn")
        r.run(lambda rig: rig.waiting_for_you())
        r.inbox.say("stop")
        r.run(lambda rig: rig.idle())
        labels = r.arm.labels()
        assert labels[labels.index("letting go"):].count("rising") > 0   # opens, rises straight up, parks
        assert r.app.game.board == {p("d4"): "you"}
    finally:
        r.close()
    assert_motion_ok(r.arm, 30.0)


def test_two_new_pieces_read_twice_then_you_are_asked(main: ModuleType, data_dir: Path, standin: StandIn,
                                                      table: Table, caplog: pytest.LogCaptureFixture) -> None:
    r = make_rig(main, data_dir, standin, table)
    try:
        r.ask("new game")
        table.board[p("d4")] = "you"
        table.board[p("e4")] = "you"
        sent = len(r.arm.targets)
        assert r.play("your turn") == "asked you"
        assert r.app.game.reads == 2 and len(r.arm.targets) == sent
    finally:
        r.close()
    assert "I see 2 new pieces (D4, E4), not 1" in caplog.text
    assert "Reading once more" in caplog.text


def test_a_piece_of_the_arms_gone_missing_is_caught(main: ModuleType, data_dir: Path, standin: StandIn,
                                                    table: Table, caplog: pytest.LogCaptureFixture) -> None:
    r = make_rig(main, data_dir, standin, table)
    try:
        r.ask("new game")
        table.board[p("d4")] = "you"
        r.play("your turn")
        table.board.pop(p("d3"))                                      # it tipped over and rolled off
        table.board[p("c5")] = "you"
        assert r.play("your turn") == "asked you"
    finally:
        r.close()
    assert "I can't see the piece at D3" in caplog.text


def test_covered_markers_and_a_blank_camera(main: ModuleType, data_dir: Path, standin: StandIn, table: Table,
                                            caplog: pytest.LogCaptureFixture) -> None:
    r = make_rig(main, data_dir, standin, table)
    try:
        r.ask("new game")
        table.covered = {0, 1}
        table.board[p("d4")] = "you"
        assert r.play("your turn") == "asked you"
        assert "I can see 2 of the mat's 4 corner markers" in caplog.text
        r.camera.blank = True
        assert r.play("your turn") == "asked you"
        assert "the front camera sent no new picture" in caplog.text
    finally:
        r.close()


def test_a_board_not_empty_at_the_start(main: ModuleType, data_dir: Path, standin: StandIn, table: Table,
                                        caplog: pytest.LogCaptureFixture) -> None:
    table.board[p("f6")] = "you"
    r = make_rig(main, data_dir, standin, table)
    try:
        assert r.ask("new game") == "board not empty"
        assert r.app.game is None
    finally:
        r.close()
    assert "something is at F6" in caplog.text


def test_an_empty_grasp_tries_the_next_slot_then_gives_up(main: ModuleType, data_dir: Path, standin: StandIn,
                                                          table: Table, caplog: pytest.LogCaptureFixture) -> None:
    r = make_rig(main, data_dir, standin, table)
    try:
        r.ask("new game")
        r.arm.empty_slots = {0}
        assert r.play("d4") == "played"
        assert table.rack[0] and not table.rack[1] and r.app.next_slot == 2
        assert "closed on nothing at slot 1. Trying the next slot." in caplog.text
        r.arm.empty_slots = {2, 3}
        assert r.play("a1") == "pick failed"
        assert "couldn't pick a piece from two slots in a row" in caplog.text
    finally:
        r.close()
    assert_motion_ok(r.arm, 30.0)


def test_an_empty_rack_asks_for_a_refill(main: ModuleType, data_dir: Path, standin: StandIn, table: Table,
                                         caplog: pytest.LogCaptureFixture) -> None:
    write_settings(data_dir, confirm_release=False)
    r = make_rig(main, data_dir, standin, table)
    try:
        r.ask("new game")
        r.app.next_slot = 15
        table.rack = [False] * 15
        table.board[p("a1")] = "you"
        assert r.play("a1") == "pick failed"
        assert "The rack is empty" in caplog.text
        table.rack = [True] * 15
        r.inbox.say("refilled")
        assert r.play("your turn") == "played"
        assert r.app.next_slot == 1
    finally:
        r.close()


def test_a_refused_key_means_no_tiebreaks(main: ModuleType, data_dir: Path, standin: StandIn, table: Table,
                                          caplog: pytest.LogCaptureFixture) -> None:
    standin.script.append(Reply.error(401, "No auth credentials found"))
    r = make_rig(main, data_dir, standin, table)
    try:
        r.setup()
        assert r.app.models is None
    finally:
        r.close()
    assert "OpenRouter refused the key" in caplog.text


def test_the_front_camera_is_needed_to_play_for_real(main: ModuleType, data_dir: Path, table: Table) -> None:
    r = make_rig(main, data_dir, None, table, camera=None)
    with pytest.raises(RuntimeError, match="needs its front camera"):
        r.setup()
    assert r.arm.targets == []


def test_another_robot_is_refused(main: ModuleType, data_dir: Path, table: Table) -> None:
    r = make_rig(main, data_dir, None, table, robot_type="lynxmotion_al5d")
    with pytest.raises(RuntimeError, match="runs on the SO-101 follower"):
        r.setup()
