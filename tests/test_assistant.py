"""Speaking up, timers and lists, not listening (local-first fork)."""

import time
import asyncio
from typing import Any
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from unittest.mock import MagicMock

import numpy as np
import pytest

from reachy_mini_conversation_app import assistant, local_first
from reachy_mini_conversation_app.tools import lists as lists_tool
from reachy_mini_conversation_app.tools import timers as timers_tool
from reachy_mini_conversation_app.assistant import Announcer, Listening, parse_when, may_speak_first
from reachy_mini_conversation_app.daemon_api import DaemonApiError
from reachy_mini_conversation_app.listening_pose import UP, FOLDED, FoldMove, pose_mover
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies
from reachy_mini_conversation_app.tools.stop_listening import StopListening


PARIS = ZoneInfo("Europe/Paris")
NOW = datetime(2026, 12, 23, 18, 30, tzinfo=PARIS)


@pytest.mark.parametrize(
    ("quiet", "speak", "at", "allowed"),
    [
        ("", "", "03:00", True),
        ("22:00-07:00", "", "23:00", False),
        ("22:00-07:00", "", "06:59", False),
        ("22:00-07:00", "", "07:00", True),
        ("13:00-14:00", "", "13:30", False),
        ("nonsense", "", "13:30", True),
        ("", "false", "13:30", False),
    ],
)
def test_speaking_first(monkeypatch: pytest.MonkeyPatch, quiet: str, speak: str, at: str, allowed: bool) -> None:
    """The switch and the quiet hours, also over midnight."""
    monkeypatch.setenv(assistant.QUIET_HOURS_ENV, quiet)
    monkeypatch.setenv(assistant.SPEAK_FIRST_ENV, speak)
    assert may_speak_first(datetime.strptime(f"2026-12-23 {at}", "%Y-%m-%d %H:%M")) is allowed


def test_when() -> None:
    """A bare time is the next one; days repeat; a date is once."""
    assert parse_when("19:00", [], NOW) == ("2026-12-23T19:00:00", [])
    assert parse_when("07:00", [], NOW) == ("2026-12-24T07:00:00", [])
    assert parse_when("7:05", ["mon", "Friday"], NOW) == ("07:05", [0, 4])
    assert parse_when("2026-12-24 07:00", [], NOW) == ("2026-12-24T07:00:00", [])
    assert parse_when("2026-12-24T06:00+00:00", [], NOW) == ("2026-12-24T07:00:00", [])
    for wrong in ("seven", "25:00", ""):
        with pytest.raises(ValueError):
            parse_when(wrong, [], NOW)
    with pytest.raises(ValueError):
        parse_when("07:00", ["someday"], NOW)


class FakeRobotSoftware:
    """Remembers requests and answers like /api/agenda."""

    def __init__(self) -> None:
        """Start with nothing set."""
        self.items: list[dict[str, Any]] = []
        self.lists: dict[str, list[dict[str, str]]] = {}
        self.calls: list[tuple[str, str, Any]] = []

    def __call__(self, _robot: Any, path: str, *, method: str = "GET", payload: Any = None, **_: Any) -> Any:
        """Answer one request."""
        self.calls.append((method, path, payload))
        if path.endswith("/lists/add"):
            entries = self.lists.setdefault(payload["name"], [])
            entries += [{"id": str(len(entries) + n), "text": t} for n, t in enumerate(payload["entries"])]
        elif path.endswith("/lists/remove"):
            before = self.lists.get(payload["name"], [])
            kept = [e for e in before if e["text"].casefold() != payload["entry"].casefold()]
            if len(kept) == len(before):
                raise DaemonApiError("no", status_code=404)
            self.lists[payload["name"]] = kept
        elif method == "DELETE":
            self.items = [i for i in self.items if i["id"] != path.rsplit("/", 1)[1]]
        elif path.endswith("/stop"):
            return {"stopped": [i for i in self.items if i["state"] == "ringing"]}
        elif path.endswith("/items"):
            due = time.time() + payload.get("seconds", 3600)
            item = {"id": str(len(self.items)), "state": "waiting", "due": due, "days": [], **payload}
            self.items.append(item)
            return dict(item)
        return {"items": [{**i, "seconds_left": i["due"] - time.time()} for i in self.items], "lists": self.lists}


@pytest.fixture
def robot(monkeypatch: pytest.MonkeyPatch) -> FakeRobotSoftware:
    """Give the tools a pretend robot, in Paris."""
    fake = FakeRobotSoftware()
    monkeypatch.setattr(timers_tool, "daemon_request", fake)
    monkeypatch.setattr(lists_tool, "daemon_request", fake)
    monkeypatch.setenv("TZ", "Europe/Paris")
    return fake


def _deps(**kwargs: Any) -> ToolDependencies:
    return ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), **kwargs)


async def _timers(**kwargs: Any) -> dict[str, Any]:
    return await timers_tool.Timers()(_deps(), **kwargs)


@pytest.mark.asyncio
async def test_set_timer(robot: FakeRobotSoftware) -> None:
    """A length adds up; zeros a model fills in don't matter."""
    said = await _timers(action="set", kind="timer", label="pasta", hours=0, minutes=10, seconds=30, at="", days=[])
    assert robot.calls[-1][2] == {"kind": "timer", "label": "pasta", "seconds": 630.0}
    assert said["set"].startswith('timer "pasta": 10 minutes 30 seconds')


@pytest.mark.asyncio
async def test_set_alarm_and_reminder(robot: FakeRobotSoftware) -> None:
    """Times carry the robot's time zone, and a time given to a timer makes it an alarm."""
    await _timers(action="set", kind="alarm", at="07:00", days=["mon", "tue"], minutes=0)
    assert robot.calls[-1][2] == {"kind": "alarm", "label": "", "at": "07:00", "tz": "Europe/Paris", "days": [0, 1]}
    await _timers(action="set", kind="timer", at="15:00")
    assert robot.calls[-1][2]["kind"] == "alarm" and robot.calls[-1][2]["at"].endswith("T15:00:00")
    await _timers(action="set", kind="reminder", label="oven", minutes=5)
    assert robot.calls[-1][2] == {"kind": "reminder", "label": "oven", "seconds": 300.0}


@pytest.mark.asyncio
async def test_unclear_times_go_back_to_the_ai(robot: FakeRobotSoftware) -> None:
    """Nothing is set from a guess."""
    assert "error" in await _timers(action="set", kind="timer")
    assert "error" in await _timers(action="set", kind="alarm", at="half past")
    assert "error" in await _timers(action="set", minutes="ten")
    assert robot.items == []


@pytest.mark.asyncio
async def test_cancel_asks_when_unsure(robot: FakeRobotSoftware) -> None:
    """One match goes; several are listed; all means all."""
    for label in ("pasta", "eggs", "egg timer"):
        await _timers(action="set", label=label, minutes=5)
    assert "error" in await _timers(action="cancel", label="egg")
    assert len(robot.items) == 3
    assert "cancelled" in await _timers(action="cancel", label="Eggs")
    assert "error" in await _timers(action="cancel", kind="timer") and "error" in await _timers(
        action="cancel", label="x"
    )
    assert len((await _timers(action="cancel", label="all"))["cancelled"]) == 2 and robot.items == []
    assert (await _timers(action="stop"))["result"] == "Nothing is ringing."


@pytest.mark.asyncio
async def test_lists(robot: FakeRobotSoftware) -> None:
    """Add, read, remove, with a plain word where a list was expected."""
    tool, deps = lists_tool.Lists(), _deps()
    assert (await tool(deps, action="add", entries=["milk", "eggs"]))["now_on_the_list"] == 2
    await tool(deps, action="add", entries="bread")
    assert (await tool(deps, action="read", list="Shopping"))["entries"] == ["milk", "eggs", "bread"]
    result = await tool(deps, action="remove", entries=["Milk", "beer"])
    assert result == {"removed": ["Milk"], "not_on_the_list": ["beer"], "entries": ["eggs", "bread"]}


class Talk:
    """A conversation an Announcer speaks into."""

    def __init__(self) -> None:
        """Start quiet, with nobody around."""
        self.agenda: dict[str, Any] = {"items": []}
        self.silent, self.heard, self.there = True, True, False
        self.said: list[str] = []
        self.told: list[str] = []
        self.now = 100.0
        self.announcer = Announcer(
            lambda: self.agenda,
            self.told.append,
            lambda gap: self.silent,
            self.speak,
            lambda: self.there,
            lambda: self.now,
        )

    async def speak(self, text: str) -> bool:
        """Note what was said."""
        self.said.append(text)
        return self.heard


def _item(state: str, **more: Any) -> dict[str, Any]:
    return {"id": "a", "kind": "timer", "label": "pasta", "state": state, "due": 1.0, "told": False, **more}


@pytest.mark.asyncio
async def test_announce_waits_for_silence_and_tries_again_when_talked_over() -> None:
    """Never over someone; said again when cut off; told once."""
    talk = Talk()
    talk.agenda["items"] = [_item("ringing")]
    talk.silent = False
    await talk.announcer.step()
    assert talk.said == []
    talk.silent, talk.heard = True, False
    await talk.announcer.step()
    await talk.announcer.step()
    assert len(talk.said) == 1 and "pasta" in talk.said[0] and talk.told == []
    talk.now, talk.heard = talk.now + 30, True
    await talk.announcer.step()
    assert talk.told == ["a"]
    talk.agenda["items"][0]["told"] = True
    talk.now += 30
    await talk.announcer.step()
    assert len(talk.said) == 2


@pytest.mark.asyncio
async def test_missed_ones_wait_for_someone() -> None:
    """Not told to an empty room."""
    talk = Talk()
    talk.agenda["items"] = [
        _item("missed", kind="reminder"),
        _item("missed", id="b", label="bins"),
        _item("waiting", id="c"),
    ]
    await talk.announcer.step()
    assert talk.said == []
    talk.there = True
    await talk.announcer.step()
    assert len(talk.said) == 1 and "pasta" in talk.said[0] and "bins" in talk.said[0] and talk.told == ["a", "b"]


def _wait_for(check: Any, seconds: float = 3.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(0.02)
    return False


def test_not_listening_until_a_touch_and_across_restarts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The pause survives a new start, and an antenna ends it."""
    monkeypatch.setattr(Listening, "SETTLE_S", 0.1)
    first = Listening(tmp_path)
    assert not first.paused
    first.pause(30)
    assert first.paused and first.status()["seconds_left"] > 1700

    antennas, poses = [-2.7, 2.7], []
    again = Listening(tmp_path, poses.append, lambda: antennas)
    assert again.paused
    again.begin()
    again.begin()
    assert _wait_for(lambda: poses == [True])
    time.sleep(0.5)
    assert again.paused
    antennas[0] = -2.0
    assert _wait_for(lambda: poses == [True, False]) and not again.paused
    assert not Listening(tmp_path).paused
    first.resume()


def test_not_listening_ends_by_itself() -> None:
    """When its time is up."""
    now = [1000.0]
    listening = Listening(None, clock=lambda: now[0])
    listening.pause(5)
    now[0] += 299
    assert listening.paused
    now[0] += 2
    assert not listening.paused


@pytest.mark.asyncio
async def test_stop_listening_tool() -> None:
    """The tool starts the pause, an hour unless told otherwise."""
    listening = MagicMock()
    result = await StopListening()(_deps(listening=listening), minutes="20")
    listening.pause.assert_called_once_with(20.0)
    assert result["not_listening_for_minutes"] == 20
    await StopListening()(_deps(listening=listening), minutes="a while")
    listening.pause.assert_called_with(60.0)
    assert "error" in await StopListening()(_deps())


def test_pose_is_smooth_and_restores_following() -> None:
    """It starts and ends where the antennas rest, and never jumps."""
    down, up = FoldMove(True), FoldMove(False)
    path = [down.evaluate(t)[1] for t in np.linspace(0, 3, 301)] + [up.evaluate(t)[1] for t in np.linspace(0, 2, 201)]
    assert np.allclose(path[0], UP) and np.allclose(path[300], FOLDED) and np.allclose(path[-1], UP)
    assert np.abs(np.diff(np.array(path), axis=0)).max() / 0.01 < 3.0  # rad/s
    manager = MagicMock(_head_tracking=True)
    move = pose_mover(manager)
    move(True)
    move(False)
    assert [c.args[0] for c in manager.set_head_tracking.call_args_list] == [False, True]


def test_tools_offered_only_with_robot_software_that_keeps_an_agenda(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pollen's robot software has no agenda."""
    monkeypatch.setattr(assistant, "_supported", True)
    assert {"timers", "lists"} <= set(local_first.offered_local_tools([], False))
    monkeypatch.setattr(assistant, "_supported", False)
    assert not {"timers", "lists"} & set(local_first.offered_local_tools([], False))


def test_loop_survives_a_robot_that_does_not_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """One failed look is not the end."""
    talk, looks = Talk(), []
    monkeypatch.setattr(assistant, "POLL_S", 0.01)

    def fetch() -> dict[str, Any]:
        looks.append(1)
        raise OSError("down")

    talk.announcer._fetch = fetch

    async def main() -> None:
        task = asyncio.create_task(talk.announcer.run())
        await asyncio.sleep(0.2)
        task.cancel()

    asyncio.run(main())
    assert len(looks) > 2


def test_an_unreachable_robot_is_not_asked_again_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Loading the tools must not wait for a refused connection every time; later it is asked again."""
    asked: list[str] = []

    def refuse(url: str, timeout: float) -> None:
        asked.append(url)
        raise ConnectionRefusedError

    monkeypatch.setattr(assistant, "_supported", None)
    monkeypatch.setattr(assistant, "_ask_again_at", 0.0)
    monkeypatch.setattr(assistant.urllib.request, "urlopen", refuse)
    assert not assistant.agenda_supported() and not assistant.agenda_supported()
    assert len(asked) == 1
    monkeypatch.setattr(assistant, "_ask_again_at", 0.0)
    assert not assistant.agenda_supported()
    assert len(asked) == 2
