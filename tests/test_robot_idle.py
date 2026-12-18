"""The app's own idle behaviour follows the robot's idle settings (Studio, Idle behaviours)."""

from __future__ import annotations
from unittest.mock import MagicMock

import httpx
import numpy as np
import pytest

from reachy_mini_conversation_app import robot_idle
from reachy_mini_conversation_app.moves import BreathingMove


def _serve(monkeypatch: pytest.MonkeyPatch, response: httpx.Response | Exception) -> None:
    def get(*_args: object, **_kwargs: object) -> httpx.Response:
        if isinstance(response, Exception):
            raise response
        response.request = httpx.Request("GET", robot_idle.IDLE_URL)
        return response

    monkeypatch.setattr(robot_idle.httpx, "get", get)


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
