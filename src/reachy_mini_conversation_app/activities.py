"""Things to do together: cooking, games, language practice (local-first fork).

Off until switched on (``REACHY_MINI_ACTIVITIES=true``). One tool, ``activity``,
for all of them: the AI gets the rules of a game only while it is played, which
keeps small models from getting lost. The app, not the AI, keeps what an AI is
bad at: the steps of the recipe, the score, the secret word, and a fair hand at
rock paper scissors. It is all in memory only, and gone when the app stops.
"""

from __future__ import annotations
import os
import time
import random
import logging
import threading
from typing import Any
from dataclasses import field, dataclass
from collections.abc import Callable

from reachy_mini_conversation_app.config import HF_SPEECH_LANGUAGES


logger = logging.getLogger(__name__)

ACTIVITIES_ENV = "REACHY_MINI_ACTIVITIES"
ACTIVITY_TOOL = "activity"
COOKING, TRIVIA, TWENTY, RPS, PRACTICE = (
    "cooking",
    "trivia",
    "twenty_questions",
    "rock_paper_scissors",
    "language_practice",
)
KINDS = (COOKING, TRIVIA, TWENTY, RPS, PRACTICE)
LASTS_S = {COOKING: 4 * 3600.0, TRIVIA: 1200.0, TWENTY: 1200.0, RPS: 600.0, PRACTICE: 2700.0}
THINKING_S = 45.0  # with name mode on: this long to answer without saying the name
MAX_STEPS = 40
MAX_TEXT = 600
BEATS = {"rock": "scissors", "scissors": "paper", "paper": "rock"}
SECRETS = (
    "an elephant", "a penguin", "a giraffe", "an octopus", "a butterfly", "a hedgehog", "a dolphin", "an owl",
    "a crocodile", "a snail", "a banana", "a pineapple", "a carrot", "a pizza", "an ice cream", "a pancake", "honey",
    "a bicycle", "a train", "a hot-air balloon", "a submarine", "a helicopter", "a tractor", "a rocket", "an umbrella",
    "a toothbrush", "a mirror", "a candle", "a clock", "a pillow", "a ladder", "scissors", "a key", "a teapot",
    "a guitar", "a piano", "a drum", "a football", "a kite", "a snowman", "a sandcastle", "a jigsaw puzzle",
    "a lighthouse", "a castle", "a bridge", "a volcano", "the moon", "a rainbow", "a cactus", "a sunflower",
    "a treehouse", "a robot", "a camera", "a book", "a backpack", "a pair of glasses", "a wedding ring", "a magnet",
)  # fmt: skip

RULES = {
    COOKING: (
        "Help them cook, one step at a time. Say only the current step, in your own words but with every amount, time "
        "and temperature; then wait. When they say next, done, back or 'again', use this tool; never go on by "
        "yourself. When a step takes time, offer a timer named after it. For meat, fish and eggs, tell them to check "
        "that it is cooked through. If they lack something, suggest a swap."
    ),
    TRIVIA: (
        "You are the quizmaster. Ask one question at a time, only ones whose answer you are sure of, with one clear "
        "short answer. Wait for their answer, be generous with spelling, say whether it was right and the right "
        "answer, and report it with action 'answer' (correct true or false, player when several play). Don't keep "
        "the score yourself: say what this tool returns."
    ),
    TWENTY: (
        "They guess what you are thinking of: the secret below. Never say it, or part of it, before they guess it or "
        "give up. Answer each question truthfully with yes, no or 'sort of', and a few words at most. Report every "
        "question or wrong guess with action 'asked'; it tells you how many are left. When they guess it or give "
        "up: action 'stop'."
    ),
    RPS: (
        "Count 'rock, paper, scissors, shoot!' and let them say theirs. Then use action 'play' with move; the tool "
        "picks yours fairly. Say what you had and who won, with some drama, and the score when asked or after a few "
        "rounds."
    ),
    PRACTICE: (
        "Talk with them to practise the language, about the topic, at their level: short sentences, one question at a "
        "time. Speak mostly that language; explain in their own when they are lost. Correct at most one mistake at a "
        "time, kindly, by saying it the right way, and then go on talking. Now and then offer a useful new word. "
        "When they want to stop: action 'stop', then name two things that went well and one to practise."
    ),
}


def activities_on() -> bool:
    """Whether activities are switched on."""
    return os.environ.get(ACTIVITIES_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def _short(value: Any, limit: int = MAX_TEXT) -> str:
    return " ".join(str(value or "").split())[:limit]


def _texts(value: Any) -> list[str]:
    parts = value.splitlines() if isinstance(value, str) else value if isinstance(value, list) else []
    return [t for t in (_short(p) for p in parts) if t][:MAX_STEPS]


@dataclass
class _Now:
    kind: str
    used_at: float
    about: dict[str, Any]
    steps: list[str] = field(default_factory=list)
    step: int = 0
    count: int = 0
    limit: int = 0
    score: dict[str, int] = field(default_factory=dict)


class Activities:
    """The one activity going on, if any."""

    def __init__(self, clock: Callable[[], float] = time.monotonic, chance: random.Random | None = None) -> None:
        """Start with nothing going on."""
        self._clock, self._chance = clock, chance or random.SystemRandom()
        self._lock = threading.Lock()
        self._now: _Now | None = None
        self._last_secrets: list[str] = []

    def _current(self) -> _Now | None:
        now = self._now
        if now is not None and self._clock() - now.used_at > LASTS_S[now.kind]:
            logger.info("Activity %s ended by itself", now.kind)
            self._now = now = None
        return now

    @property
    def running(self) -> str | None:
        """The kind of activity going on."""
        with self._lock:
            now = self._current()
            return now.kind if now else None

    def thinking_time(self) -> float:
        """How long someone may think before answering without the robot's name (cooking: the usual)."""
        return THINKING_S if self.running not in (None, COOKING) else 0.0

    # ------------------------------------------------------------ actions

    def do(self, action: str, args: dict[str, Any], language: str = "auto") -> dict[str, Any]:
        """Do one action; *language* is the only one the robot is set to understand, or "auto"."""
        with self._lock:
            if action == "start":
                return self._start(args, language)
            now = self._current()
            if now is None:
                return {"error": f"Nothing is going on. Start one of: {', '.join(KINDS)}."}
            now.used_at = self._clock()
            if action == "stop":
                self._now = None
                return {"result": "Ended.", **self._where(now, ended=True)}
            if action == "status":
                return {**self._where(now), "how": RULES[now.kind]}
            fits = {
                "next": COOKING, "back": COOKING, "answer": TRIVIA, "asked": TWENTY, "play": RPS,
            }.get(action)  # fmt: skip
            if fits is None:
                return {"error": f"unknown action {action!r}"}
            if fits != now.kind:
                return {"error": f"{action} is for {fits}, but this is {now.kind}."}
            result: dict[str, Any] = getattr(self, f"_{action}")(now, args)
            return result

    def _start(self, args: dict[str, Any], language: str) -> dict[str, Any]:
        kind = str(args.get("kind") or "")
        if kind not in KINDS:
            return {"error": f"Which one? {', '.join(KINDS)}."}
        now = _Now(kind, self._clock(), {})
        extra: dict[str, Any] = {}
        if kind == COOKING:
            now.steps = _texts(args.get("steps"))
            ingredients = _texts(args.get("ingredients"))
            if not now.steps or not ingredients:
                return {
                    "error": "First agree on the dish: how many people, allergies, what they have. Then start again "
                    "with title, ingredients (with amounts) and steps, one thing to do in each step."
                }
            now.about = {"title": _short(args.get("title"), 100) or "the dish", "ingredients": ingredients}
            extra["first"] = "Go through the ingredients first; the first step when they are ready."
        elif kind == TRIVIA:
            now.limit = min(max(int(args.get("rounds") or 10), 1), 50)
            now.about = {"topic": _short(args.get("topic"), 100) or "a bit of everything"}
        elif kind == TWENTY:
            left = [s for s in SECRETS if s not in self._last_secrets]
            secret = self._chance.choice(left)
            self._last_secrets = [*self._last_secrets, secret][-len(SECRETS) // 2 :]
            now.limit, now.about = 20, {"secret": secret}
        elif kind == RPS:
            now.score = {"you (the robot)": 0, "them": 0, "draws": 0}
        else:
            wanted = _short(args.get("language"), 40)
            if not wanted:
                return {"error": "Ask which language they want to practise, and how well they speak it."}
            now.about = {
                "language": wanted,
                "level": _short(args.get("level"), 40) or "beginner",
                "topic": _short(args.get("topic"), 100) or "everyday life",
            }
            only = next((c.name for c in HF_SPEECH_LANGUAGES if c.code == language), language)
            if language != "auto" and wanted.casefold() not in {language.casefold(), only.casefold()}:
                extra["problem"] = (
                    f"This robot is set to understand and speak only {only}. Tell them to set the language to "
                    "Automatic in Studio, under Conversation app, and stop this activity."
                )
        self._now = now
        logger.info("Activity started: %s", kind)
        return {**self._where(now), "how": RULES[kind], **extra}

    def _where(self, now: _Now, ended: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {"activity": now.kind, **now.about}
        if now.kind == COOKING:
            out |= {"step": now.step + 1, "steps": len(now.steps), "do": now.steps[now.step]}
        elif now.kind == TWENTY:
            out["questions_left"] = now.limit - now.count
        elif now.kind == TRIVIA:
            out |= {"questions_done": now.count, "of": now.limit, "score": dict(now.score)}
        elif now.kind == RPS:
            out["score"] = dict(now.score)
        if ended and now.kind == COOKING:
            for key in ("ingredients", "do"):
                out.pop(key)
        return out

    def _next(self, now: _Now, _args: dict[str, Any]) -> dict[str, Any]:
        if now.step + 1 >= len(now.steps):
            self._now = None
            return {"result": f"That was the last step: {now.about['title']} is ready. Wish them a good meal."}
        now.step += 1
        return {"step": now.step + 1, "steps": len(now.steps), "do": now.steps[now.step]}

    def _back(self, now: _Now, _args: dict[str, Any]) -> dict[str, Any]:
        now.step = max(0, now.step - 1)
        return {"step": now.step + 1, "steps": len(now.steps), "do": now.steps[now.step]}

    def _answer(self, now: _Now, args: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(args.get("correct"), bool):
            return {"error": "Was it right? Give correct as true or false."}
        player = _short(args.get("player"), 30).title() or "Score"
        now.score[player] = now.score.get(player, 0) + bool(args["correct"])
        now.count += 1
        out = {"questions_done": now.count, "of": now.limit, "score": dict(now.score)}
        if now.count >= now.limit:
            self._now = None
            return {**out, "result": "That was the last question: say the final score, and offer another round."}
        return {**out, "next": "Ask the next question; don't repeat one."}

    def _asked(self, now: _Now, _args: dict[str, Any]) -> dict[str, Any]:
        now.count += 1
        left = now.limit - now.count
        if left <= 0:
            self._now = None
            return {"questions_left": 0, "result": f"No questions left: tell them it was {now.about['secret']}."}
        return {"questions_left": left, "secret": now.about["secret"], "remember": "Don't say the secret."}

    def _play(self, now: _Now, args: dict[str, Any]) -> dict[str, Any]:
        theirs = str(args.get("move") or "").strip().lower().rstrip("s.")
        theirs = "scissors" if theirs == "scissor" else theirs
        if theirs not in BEATS:
            return {"error": "Ask again: rock, paper or scissors?"}
        yours = self._chance.choice(sorted(BEATS))
        won = "draws" if yours == theirs else "you (the robot)" if BEATS[yours] == theirs else "them"
        now.score[won] += 1
        return {
            "theirs": theirs,
            "yours": yours,
            "winner": "a draw" if won == "draws" else won,
            "score": dict(now.score),
        }
