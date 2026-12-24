"""The everyday-helper side of Reachy (local-first fork): speaking up, timers and lists, not listening.

* The robot itself keeps timers, alarms, reminders and lists, and rings
  (``/api/agenda`` of the local-first robot software). This app sets them (the
  ``timers`` and ``lists`` tools) and says what they are for: :class:`Announcer`.
* Reachy may speak first (greet someone it knows, for example) unless switched
  off, or in quiet hours: :func:`may_speak_first`. What someone asked for, a
  timer or a reminder, is always said.
* ``stop_listening`` switches the microphone and the camera off in this app for
  a while: :class:`Listening`.

    REACHY_MINI_SPEAK_FIRST=false          # default: true
    REACHY_MINI_QUIET_HOURS=22:00-07:00    # default: none
"""

from __future__ import annotations
import os
import json
import math
import time
import asyncio
import logging
import threading
import urllib.error
import urllib.request
from typing import Any
from pathlib import Path
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from collections.abc import Callable, Awaitable


logger = logging.getLogger(__name__)

SPEAK_FIRST_ENV = "REACHY_MINI_SPEAK_FIRST"
QUIET_HOURS_ENV = "REACHY_MINI_QUIET_HOURS"
AGENDA_URL = "http://127.0.0.1:8000/api/agenda"
AGENDA_TOOLS = ("timers", "lists")
LISTENING_FILE = "listening.json"
DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")

POLL_S = 1.0
QUIET_GAP_S = 0.7  # silence before Reachy speaks up...
CONVERSATION_GAP_S = 2.0  # ...longer in the middle of a conversation: the next sentence may be on its way
CONVERSATION_S = 10.0
BOOK_GAP_S = 1.2  # between two passages of a book, to hear "stop"
SOMEONE_THERE_S = 60.0  # someone spoke this recently: they're there to hear what was missed
RETRY_S = 20.0
ANSWER_TIMEOUT_S = 30.0


# ---------------------------------------------------------------- when Reachy may speak first


def timezone() -> ZoneInfo:
    """Return the robot's time zone (TZ, which the local-first defaults always set)."""
    try:
        return ZoneInfo(os.environ.get("TZ", "").strip() or "UTC")
    except (ZoneInfoNotFoundError, ValueError, OSError):
        return ZoneInfo("UTC")


def quiet_now(now: datetime | None = None) -> bool:
    """Return True inside the quiet hours ("22:00-07:00"), if there are any."""
    try:
        start, end = (datetime.strptime(p.strip(), "%H:%M").time() for p in os.environ[QUIET_HOURS_ENV].split("-"))
    except (KeyError, ValueError):
        return False
    at = (now or datetime.now(timezone())).time()
    return start <= at < end if start <= end else at >= start or at < end


def may_speak_first(now: datetime | None = None) -> bool:
    """Whether Reachy may start talking by itself now. Never applies to what someone asked for."""
    wanted = os.environ.get(SPEAK_FIRST_ENV, "").strip().lower() not in {"0", "false", "no", "off"}
    return wanted and not quiet_now(now)


# ---------------------------------------------------------------- the robot's agenda

UNREACHABLE_S = 10.0  # don't ask again right away: a refused connection takes seconds on Windows
_supported: bool | None = None
_ask_again_at = -math.inf


def agenda_supported() -> bool:
    """Whether the robot software keeps an agenda (asked once; an older one, or Pollen's, does not)."""
    global _supported, _ask_again_at
    if _supported is None and time.monotonic() >= _ask_again_at:
        try:
            with urllib.request.urlopen(AGENDA_URL, timeout=2.0):  # noqa: S310 - the robot's own API
                _supported = True
        except urllib.error.HTTPError:
            _supported = False
        except OSError:  # not reachable just now
            _ask_again_at = time.monotonic() + UNREACHABLE_S
    return bool(_supported)


def parse_when(at: str, days: list[str], now: datetime) -> tuple[str, list[int]]:
    """Turn what the AI gave into what the robot takes: ("07:00", days) or a full local time once.

    A bare "07:00" with no days means the next time it is seven o'clock.
    """
    wanted: list[int] = []
    for day in days:
        key = str(day).strip().lower()[:3]
        if key not in DAYS:
            raise ValueError(f"unknown day {day!r}")
        wanted.append(DAYS.index(key))
    text = at.strip().replace(" ", "T") if "-" in at else at.strip()
    try:
        clock = datetime.strptime(text, "%H:%M").time()
    except ValueError:
        moment = datetime.fromisoformat(text)  # ValueError: the AI is told and tries again
        if wanted:
            return moment.strftime("%H:%M"), wanted
        if moment.tzinfo is not None:
            moment = moment.astimezone(now.tzinfo)
        return moment.replace(tzinfo=None).isoformat(timespec="seconds"), []
    if wanted:
        return clock.strftime("%H:%M"), wanted
    moment = now.replace(hour=clock.hour, minute=clock.minute, second=0, microsecond=0)
    if moment <= now:
        moment = (now + timedelta(days=1)).replace(hour=clock.hour, minute=clock.minute, second=0, microsecond=0)
    return moment.replace(tzinfo=None).isoformat(timespec="seconds"), []


def _span(seconds: float) -> str:
    left = max(0, round(seconds))
    parts = [
        (left // 86400, "day"),
        (left % 86400 // 3600, "hour"),
        (left % 3600 // 60, "minute"),
        (left % 60, "second"),
    ]
    shown = [f"{n} {unit}{'s' if n != 1 else ''}" for n, unit in parts if n][:2]
    return " ".join(shown) or "0 seconds"


def describe(item: dict[str, Any], now: datetime) -> str:
    """Say one timer, alarm or reminder in words, for the AI to repeat."""
    label = f' "{item["label"]}"' if item.get("label") else ""
    what = f"{item['kind']}{label}"
    due = datetime.fromtimestamp(float(item["due"]), now.tzinfo)
    if item["state"] == "ringing":
        return f"{what}: ringing now"
    if item["state"] == "missed":
        return f"{what}: was due {due:%A %H:%M} and nobody heard it"
    if item["kind"] == "timer":
        return f"{what}: {_span(item['seconds_left'])} left"
    days = item.get("days") or []
    every = "" if not days else " every day" if len(days) == 7 else " every " + ", ".join(DAYS[d] for d in days)
    return f"{what}: {due:%A %d %B, %H:%M}{every} (in {_span(item['seconds_left'])})"


# ---------------------------------------------------------------- speaking up


def due_prompt(item: dict[str, Any]) -> str:
    """Return what the conversation is told when something rings."""
    label = json.dumps(item["label"], ensure_ascii=False) if item.get("label") else "no name"
    stop = (
        ""
        if item["kind"] == "reminder"
        else " It keeps chiming until it is stopped: by touching an antenna, or, if they ask you, with the timers tool."
    )
    return (
        f"[System event: a {item['kind']} someone set is due now ({label}). Tell them in one short, friendly sentence "
        f"what it is for. Don't ask anything.{stop}]"
    )


def missed_prompt(items: list[dict[str, Any]], now: datetime) -> str:
    """Return what the conversation is told about what nobody heard."""
    listed = "; ".join(describe(i, now) for i in items)
    return (
        f"[System event: you owe someone this: {listed}. You were off, or nobody answered. "
        "Tell them now in one or two short sentences, with when it was due, and say sorry you missed it.]"
    )


class Announcer:
    """Watches the robot's agenda and says what is due, when Reachy can be heard."""

    def __init__(
        self,
        fetch: Callable[[], dict[str, Any]],
        told: Callable[[str], Any],
        can_speak: Callable[[float], bool],
        speak: Callable[[str], Awaitable[bool]],
        someone_there: Callable[[], bool],
        clock: Callable[[], float] = time.monotonic,
        remark: Callable[[Callable[[], bool]], Awaitable[tuple[str, Callable[[], None]] | None]] | None = None,
        read_on: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        """*speak* returns whether it was said to its end; *can_speak(gap)* whether it's been silent that long.

        *remark(may_start)* gives something for the person in view, and what to do once they heard it.
        *read_on(last_talk)* reads the next passage of a book, if one is being read.
        """
        self._read_on = read_on
        self._remark = remark
        self._fetch, self._told = fetch, told
        self._can_speak, self._speak, self._someone_there = can_speak, speak, someone_there
        self._clock = clock
        self._retry_at: dict[str, float] = {}
        self.last_talk = -math.inf  # when someone last talked with Reachy

    def _gap(self) -> float:
        return CONVERSATION_GAP_S if self._clock() - self.last_talk < CONVERSATION_S else QUIET_GAP_S

    async def step(self) -> None:
        """Look once, and say at most one thing."""
        agenda = await asyncio.to_thread(self._fetch)
        now = self._clock()
        waiting = [i for i in agenda.get("items", []) if not i.get("told") and self._retry_at.get(i["id"], now) <= now]
        ringing = [i for i in waiting if i["state"] == "ringing"]
        missed = [i for i in waiting if i["state"] == "missed"]
        if ringing:
            said, text = ringing[:1], due_prompt(ringing[0])
        elif missed and self._someone_there():
            said, text = missed, missed_prompt(missed, datetime.now(timezone()))
        else:
            if not await self._step_remark() and self._read_on is not None and self._can_speak(BOOK_GAP_S):
                await self._read_on(self.last_talk)
            return
        if not self._can_speak(self._gap()):
            return
        done = await self._speak(text)
        for item in said:
            if done:
                await asyncio.to_thread(self._told, item["id"])
            self._retry_at[item["id"]] = self._clock() + RETRY_S  # talked over, or no answer from the AI

    def _may_start(self) -> bool:
        """Whether Reachy may bring something up by itself: allowed now, and not in the middle of a conversation."""
        return may_speak_first() and self._clock() - self.last_talk >= CONVERSATION_S

    async def _step_remark(self) -> bool:
        """Give the person in view their messages, their briefing or a question; return whether there was one."""
        if self._remark is None or self._retry_at.get("remark", -math.inf) > self._clock():
            return False
        if not self._can_speak(self._gap()):
            return False
        found = await self._remark(self._may_start)
        if found is None or not self._can_speak(self._gap()):  # (gathering a briefing takes a moment)
            return False
        text, heard = found
        if await self._speak(text):
            await asyncio.to_thread(heard)
        else:
            self._retry_at["remark"] = self._clock() + RETRY_S
        return True

    async def run(self) -> None:
        """Keep looking until cancelled."""
        while True:
            try:
                await self.step()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - the robot chimes anyway; look again in a moment
                logger.debug("Agenda not looked at: %s", exc)
            await asyncio.sleep(POLL_S)


# ---------------------------------------------------------------- not listening


class Listening:
    """Whether this app may use the microphone and the camera.

    A pause outlives a restart of the app (kept in ``listening.json``: only
    until when), so Reachy never starts listening again by accident. It ends
    when its time is up, when an antenna is touched, or from Studio.
    """

    TOUCH_RAD = 0.35
    TOUCH_POLLS = 3
    SETTLE_S = 3.0

    def __init__(
        self,
        folder: str | Path | None,
        on_change: Callable[[bool], None] = lambda paused: None,
        antennas: Callable[[], Any] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """*on_change(paused)* moves the robot into or out of its pose; *antennas* reads where they are."""
        self._file = Path(folder).expanduser() / LISTENING_FILE if folder is not None else None
        self._on_change, self._antennas, self._clock = on_change, antennas, clock
        self._lock = threading.Lock()
        self._until = 0.0
        self._watching = False
        try:
            if self._file is not None:
                self._until = float(json.loads(self._file.read_text(encoding="utf-8"))["paused_until"])
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Unreadable %s (%s): listening", self._file, exc)

    @property
    def paused(self) -> bool:
        """Whether the microphone and camera are off in this app now."""
        return self._clock() < self._until

    def status(self) -> dict[str, Any]:
        """Return the state, for Studio."""
        return {"paused": self.paused, "seconds_left": max(0, round(self._until - self._clock()))}

    def pause(self, minutes: float) -> None:
        """Stop using the microphone and the camera for *minutes*."""
        with self._lock:
            self._until = self._clock() + min(max(float(minutes), 1.0), 24 * 60.0) * 60
            self._save()
        logger.info("Not listening for %.0f minutes", minutes)
        self.begin()

    def resume(self) -> None:
        """Listen again now."""
        with self._lock:
            self._until = 0.0
            self._save()

    def begin(self) -> None:
        """Take the pose and watch for the end, if paused (also called when the app starts)."""
        with self._lock:
            if self._watching or not self.paused:
                return
            self._watching = True
        threading.Thread(target=self._watch, name="not-listening", daemon=True).start()

    def _save(self) -> None:
        if self._file is None:
            return
        try:
            self._file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._file.with_suffix(".tmp")
            tmp.write_text(json.dumps({"paused_until": self._until}), encoding="utf-8")
            tmp.replace(self._file)
        except OSError as exc:
            logger.warning("Couldn't keep the listening pause: %s", exc)

    def _changed(self, paused: bool) -> None:
        try:
            self._on_change(paused)
        except Exception:  # noqa: BLE001 - the pose is only a sign; the microphone is off either way
            logger.exception("Couldn't move for the listening pause")

    def _watch(self) -> None:
        self._changed(True)
        settle = time.monotonic() + self.SETTLE_S
        rest: tuple[float, float] | None = None
        away = 0
        while self.paused:
            time.sleep(0.1)
            if self._antennas is None or time.monotonic() < settle:
                continue
            try:
                left, right = (float(a) for a in self._antennas())
            except Exception:  # noqa: BLE001 - one bad reading
                continue
            if rest is None:
                rest = (left, right)
            away = away + 1 if max(abs(left - rest[0]), abs(right - rest[1])) >= self.TOUCH_RAD else 0
            if away >= self.TOUCH_POLLS:
                logger.info("Listening again: an antenna was touched")
                self.resume()
        with self._lock:
            self._watching = False
        self._changed(False)
        self.begin()  # paused again meanwhile
