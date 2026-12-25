"""The app's own idle behaviour follows the robot's idle settings (Studio, Idle behaviours)."""

from __future__ import annotations
from typing import Any
from unittest.mock import MagicMock

import httpx
import numpy as np
import pytest

from reachy_mini_conversation_app import robot_idle
from reachy_mini_conversation_app.moves import BreathingMove


def _serve(monkeypatch: pytest.MonkeyPatch, response: httpx.Response | Exception) -> None:
    import io
    import json
    import urllib.error

    def urlopen(url: str, timeout: float = 0) -> Any:
        if isinstance(response, Exception):
            raise OSError(str(response))
        if response.status_code >= 400:
            raise urllib.error.HTTPError(url, response.status_code, "error", {}, None)  # type: ignore[arg-type]
        return io.BytesIO(json.dumps(response.json()).encode())

    monkeypatch.setattr(robot_idle.urllib.request, "urlopen", urlopen)


def test_switched_off_on_the_robot_means_still(monkeypatch: pytest.MonkeyPatch) -> None:
    """Idle behaviours off: no breathing, no antennas, no dances or expressions by itself."""
    _serve(monkeypatch, httpx.Response(200, json={"settings": {"enabled": False, "breathing": True, "moves": True}}))
    idle = robot_idle.RobotIdle()
    idle.refresh()
    assert not idle.choice.breathes and not idle.choice.plays_moves


def test_on_with_antennas_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """On, the robot's choices and its start time are used."""
    settings = {"enabled": True, "breathing": True, "antennas": False, "moves": False, "start_after_s": 120}
    _serve(monkeypatch, httpx.Response(200, json={"settings": settings}))
    idle = robot_idle.RobotIdle()
    idle.refresh()
    assert idle.choice.breathes and not idle.choice.antennas and not idle.choice.plays_moves
    assert idle.choice.start_after_s == 120


def test_pollen_robot_software_keeps_the_apps_own_behaviour(monkeypatch: pytest.MonkeyPatch) -> None:
    """No idle settings on the robot (404): the app does what Pollen's app does."""
    _serve(monkeypatch, httpx.Response(404))
    idle = robot_idle.RobotIdle()
    idle.refresh()
    assert idle.choice == robot_idle.POLLEN


def test_unreachable_keeps_the_last_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Still until the robot answers, and a dropped request changes nothing."""
    _serve(monkeypatch, httpx.ConnectError("down"))
    idle = robot_idle.RobotIdle()
    idle.refresh()
    assert not idle.choice.breathes


def test_resting_antennas_do_not_sway() -> None:
    """Antennas off: they stay where breathing puts them."""
    move = BreathingMove(np.eye(4, dtype=np.float32), (0.0, 0.0), interpolation_duration=0.0, sway_antennas=False)
    first = move.evaluate(0.3)[1]
    later = move.evaluate(1.1)[1]
    assert first is not None and later is not None
    assert np.allclose(first, later)


def test_the_app_never_plays_idle_moves_against_the_robots_settings() -> None:
    """The handler asks the robot's settings before an idle dance or expression."""
    from reachy_mini_conversation_app.conversation_handler import ConversationHandler

    handler = MagicMock(spec=ConversationHandler)
    handler.deps = MagicMock()
    handler.deps.movement_manager.robot_idle.choice = robot_idle.IdleChoice(enabled=False)
    assert ConversationHandler._idle_moves_allowed(handler) is False


def _manager(choice: robot_idle.IdleChoice) -> object:
    from reachy_mini_conversation_app.moves import MovementManager

    robot = MagicMock()
    robot.get_current_joint_positions.return_value = (None, (0.0, 0.0))
    robot.get_current_head_pose.return_value = np.eye(4, dtype=np.float32)
    manager = MovementManager(robot)
    manager.robot_idle._choice = choice
    return manager


def test_antennas_sway_while_listening_with_idle_off_until_the_time_limit() -> None:
    """Idle off: the antennas still sway while the app listens, the head doesn't breathe, and it rests at the limit."""
    manager: Any = _manager(robot_idle.IdleChoice(enabled=False, time_limit_min=30))
    start = manager._last_engaged
    manager._manage_breathing(start + 1)
    move = manager.move_queue[-1]
    assert move.antenna_sway_amplitude > 0 and move.breathing_z_amplitude == 0

    manager.state.current_move = manager.move_queue.popleft()
    manager._manage_breathing(start + 30 * 60 + 1)
    assert manager.state.current_move is None and not manager.move_queue
    manager._manage_breathing(start + 30 * 60 + 2)
    assert not manager.move_queue  # stays still until Reachy is used again


def test_one_antenna_at_a_time_while_listening_both_while_busy() -> None:
    """Listening: one antenna moves, a 5 s rest, then the other. Busy (the AI, a search...): both together."""
    mode = ["one"]
    move = BreathingMove(
        np.eye(4, dtype=np.float32), (0.0, 0.0), interpolation_duration=0.0, antenna_mode=lambda: mode[0]
    )
    for i in range(1, 380):  # nearly 4 s at 100 Hz: the first antenna's two swings
        move.evaluate(i / 100)
    assert move._gains[0] > 0.95 and move._gains[1] < 0.05  # one moves, the other rests
    for i in range(380, 850):  # into the 5 s rest
        move.evaluate(i / 100)
    assert np.all(move._gains < 0.05)  # both still
    for i in range(850, 1250):  # the other antenna's turn
        move.evaluate(i / 100)
    assert move._gains[0] < 0.05 and move._gains[1] > 0.95

    mode[0] = "both"
    for i in range(1250, 1450):
        move.evaluate(i / 100)
    assert np.all(move._gains > 0.9)  # both, eased in over a moment rather than jumping


def test_still_antennas_mean_say_my_name() -> None:
    """In the follow-up window they take turns without a rest; after it they are still; working goes first."""
    from types import SimpleNamespace

    from reachy_mini_conversation_app.moves import MovementManager, _antenna_targets

    assert all(_antenna_targets("turns", t / 10, 0.5).sum() == 1.0 for t in range(200))
    assert all(_antenna_targets("rest", t / 10, 0.5).sum() == 0.0 for t in range(200))
    for busy, open_now, mode in (
        (False, None, "one"),
        (False, True, "turns"),
        (False, False, "rest"),
        (True, False, "both"),
    ):
        manager = SimpleNamespace(_busy=busy, may_just_talk=lambda value=open_now: value)
        assert MovementManager._antenna_mode(manager) == mode  # type: ignore[arg-type]


def test_the_head_moves_with_the_voice_only_when_switched_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """Off or unknown: a still head. A change is followed once, both ways; Pollen's software keeps it on."""
    robot = MagicMock()
    head = robot_idle.HeadWithVoice(robot)
    for answer in (httpx.ConnectError("down"), httpx.Response(200, json={"enabled": False}), httpx.Response(500)):
        _serve(monkeypatch, answer)
        head.refresh()
    assert not robot.mock_calls

    _serve(monkeypatch, httpx.Response(200, json={"enabled": True}))
    head.refresh()
    head.refresh()
    robot.enable_wobbling.assert_called_once()
    _serve(monkeypatch, httpx.Response(200, json={"enabled": False}))
    head.refresh()
    robot.disable_wobbling.assert_called_once()

    _serve(monkeypatch, httpx.Response(404))
    head.refresh()
    assert robot.enable_wobbling.call_count == 2


def test_a_still_antenna_never_stands_straight_up() -> None:
    """Straight up an antenna trembles: at rest each leans out a little, and no change of mode jumps."""
    from reachy_mini_conversation_app.moves import REST_ANTENNAS

    mode = ["both"]
    move = BreathingMove(
        np.eye(4, dtype=np.float32), REST_ANTENNAS, interpolation_duration=0.0, antenna_mode=lambda: mode[0]
    )
    last = np.array(REST_ANTENNAS)
    for i in range(1, 1800):
        mode[0] = "both" if i < 300 else "rest" if i < 800 else "one"
        now = move.evaluate(i / 100)[1]
        assert now is not None and np.abs(now - last).max() < 0.05
        last = now
        if i == 799:
            np.testing.assert_allclose(now, REST_ANTENNAS, atol=0.002)
        if i == 1100:  # one antenna moves, the other rests
            assert min(np.abs(now - np.array(REST_ANTENNAS))) < 0.002
