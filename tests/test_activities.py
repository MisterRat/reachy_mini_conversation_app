"""Cooking, games and language practice (local-first fork)."""

import random
import asyncio
from typing import Any
from unittest.mock import MagicMock

import pytest

from reachy_mini_conversation_app.name_mode import NameGate, NameModeSettings
from reachy_mini_conversation_app.activities import SECRETS, ACTIVITIES_ENV, Activities, activities_on
from reachy_mini_conversation_app.tools.activity import Activity
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies


class Clock:
    """A clock to turn by hand."""

    now = 100.0

    def __call__(self) -> float:
        """Tell the time."""
        return self.now


@pytest.fixture
def clock() -> Clock:
    """Give a clock."""
    return Clock()


@pytest.fixture
def play(clock: Clock) -> Activities:
    """Give activities with a known chance."""
    return Activities(clock, random.Random(1))


def test_cooking_goes_step_by_step(play: Activities) -> None:
    """Nothing starts without a whole recipe; next and back move one step; the last next ends it."""
    assert "error" in play.do("start", {"kind": "cooking", "title": "Pancakes"})
    recipe = {
        "kind": "cooking",
        "title": "Pancakes",
        "ingredients": ["2 eggs"],
        "steps": "Mix.\n\nRest 10 minutes.\nBake.",
    }
    start = play.do("start", recipe)
    assert (start["step"], start["steps"], start["do"]) == (1, 3, "Mix.") and "one step at a time" in start["how"]
    assert play.do("next", {})["do"] == "Rest 10 minutes."
    assert play.do("back", {})["do"] == "Mix." and play.do("back", {})["step"] == 1
    play.do("next", {})
    play.do("next", {})
    assert play.do("status", {})["do"] == "Bake."
    assert "ready" in play.do("next", {})["result"] and play.running is None


def test_trivia_keeps_the_score(play: Activities) -> None:
    """For each player, up to the number of questions."""
    play.do("start", {"kind": "trivia", "rounds": 3, "topic": "space"})
    assert "error" in play.do("answer", {"correct": "yes"})
    play.do("answer", {"correct": True, "player": "ana"})
    play.do("answer", {"correct": False, "player": "Bob"})
    last = play.do("answer", {"correct": True, "player": "Ana"})
    assert last["score"] == {"Ana": 2, "Bob": 0} and "last question" in last["result"] and play.running is None


def test_twenty_questions(play: Activities) -> None:
    """The word stays the same for twenty questions, and the next game has another."""
    first = play.do("start", {"kind": "twenty_questions"})
    left = [play.do("asked", {}) for _ in range(20)]
    assert left[0]["questions_left"] == 19 and all(a["secret"] == first["secret"] for a in left[:19])
    assert first["secret"] in left[19]["result"] and play.running is None
    seen = [first["secret"]]
    for _ in range(20):
        seen.append(play.do("start", {"kind": "twenty_questions"})["secret"])
    assert len(set(seen)) == len(seen) and set(seen) <= set(SECRETS)


def test_rock_paper_scissors_is_fair(play: Activities) -> None:
    """The robot's hand doesn't depend on theirs, and the winner is right."""
    play.do("start", {"kind": "rock_paper_scissors"})
    beats = {("rock", "scissors"), ("scissors", "paper"), ("paper", "rock")}
    hands = {"rock": 0, "paper": 0, "scissors": 0}
    for _ in range(3000):
        got = play.do("play", {"move": "Scissors."})
        hands[got["yours"]] += 1
        won = (
            "them"
            if ("scissors", got["yours"]) in beats
            else "a draw"
            if got["yours"] == "scissors"
            else "you (the robot)"
        )
        assert got["winner"] == won
    assert all(900 < n < 1100 for n in hands.values())
    assert "error" in play.do("play", {"move": "lizard"})


def test_language_practice_says_when_the_robot_only_knows_one(play: Activities) -> None:
    """A robot set to one language can't hear another; Automatic, or that language itself, is fine."""
    ask = {"kind": "language_practice", "language": "Spanish"}
    assert "error" in play.do("start", {"kind": "language_practice"})
    assert "problem" not in play.do("start", ask)
    assert "problem" not in play.do("start", ask, "es")
    assert "English" in play.do("start", ask, "en")["problem"]


def test_wrong_moves_and_forgotten_games(play: Activities, clock: Clock) -> None:
    """An action for another activity changes nothing; a game nobody plays any more ends by itself."""
    assert "error" in play.do("next", {}) and "error" in play.do("start", {"kind": "chess"})
    play.do("start", {"kind": "trivia"})
    assert "trivia" in play.do("next", {})["error"] and "error" in play.do("jump", {})
    assert play.running == "trivia" and play.thinking_time() > 0
    clock.now += 1201
    assert play.running is None and play.thinking_time() == 0
    play.do("start", {"kind": "trivia"})
    assert play.do("stop", {})["score"] == {} and play.running is None


def test_the_tool_and_its_switch(play: Activities, monkeypatch: pytest.MonkeyPatch) -> None:
    """Off by default; bad numbers are explained, not raised."""
    monkeypatch.delenv(ACTIVITIES_ENV, raising=False)
    assert not activities_on()
    monkeypatch.setenv(ACTIVITIES_ENV, "true")
    assert activities_on()
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())

    def call(**kwargs: Any) -> dict[str, Any]:
        return dict(asyncio.run(Activity()(deps, **kwargs)))

    assert "error" in call(action="start", kind="trivia")
    deps.activities = play
    assert "error" in call(action="start", kind="trivia", rounds="many")
    assert call(action="start", kind="trivia")["of"] == 10


def test_a_game_leaves_time_to_think_without_the_name(clock: Clock) -> None:
    """With name mode on."""
    thinking = [0.0]
    gate = NameGate(NameModeSettings(enabled=True), clock, thinking_time=lambda: thinking[0])
    gate.reply_finished()
    clock.now += 20
    assert not gate.should_answer("is it an animal?")
    thinking[0] = 45.0
    gate.reply_finished()
    clock.now += 20
    assert gate.should_answer("is it an animal?")
