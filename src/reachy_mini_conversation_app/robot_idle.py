"""The robot's idle settings (Studio, Settings, Robots, Idle behaviours), followed by the app too.

The app has idle behaviour of its own: it breathes and sways its antennas between
replies, and now and then plays a dance or an expression by itself. With the
local-first robot software those follow the robot's own idle settings, so
switching idle behaviours off in Studio keeps Reachy still while the
conversation app runs as well. Pollen's robot software has no such settings
(no ``/api/idle``): the app then does what Pollen's app does.
"""

from __future__ import annotations
import json
import logging
import threading
import urllib.error
import urllib.request
from typing import Protocol
from dataclasses import dataclass


logger = logging.getLogger(__name__)

IDLE_URL = "http://127.0.0.1:8000/api/idle"
WOBBLING_URL = "http://127.0.0.1:8000/api/media/wobbling"
REFRESH_S = 10.0
WOBBLING_REFRESH_S = 2.0


@dataclass(frozen=True)
class IdleChoice:
    """What the app may do by itself while nobody talks to it."""

    enabled: bool = True
    breathing: bool = True
    antennas: bool = True
    moves: bool = True
    start_after_s: float | None = None  # None: the app's own timing
    time_limit_min: float = 0.0  # 0: no limit

    @classmethod
    def from_robot(cls, settings: dict[str, object]) -> "IdleChoice":
        """Read the robot's idle settings."""
        after = settings.get("start_after_s")
        return cls(
            enabled=bool(settings.get("enabled", False)),
            breathing=bool(settings.get("breathing", True)),
            antennas=bool(settings.get("antennas", True)),
            moves=bool(settings.get("moves", False)),
            start_after_s=float(after) if isinstance(after, (int, float)) else None,
            time_limit_min=float(settings.get("time_limit_min") or 0),  # type: ignore[arg-type]
        )

    @property
    def breathes(self) -> bool:
        """Whether the app's breathing move runs at all."""
        return self.enabled and (self.breathing or self.antennas)

    @property
    def plays_moves(self) -> bool:
        """Whether the app plays a dance or an expression by itself now and then."""
        return self.enabled and self.moves


POLLEN = IdleChoice()  # Pollen's robot software: the app's own idle behaviour, unchanged


class RobotIdle:
    """Keeps the robot's idle settings at hand, read every few seconds in the background."""

    def __init__(self, url: str = IDLE_URL, refresh_s: float = REFRESH_S) -> None:
        """Start with idle off until the robot answers (a still robot is the safe guess)."""
        self._url = url
        self._refresh_s = refresh_s
        self._choice = IdleChoice(enabled=False)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def choice(self) -> IdleChoice:
        """The latest idle settings."""
        return self._choice

    def refresh(self) -> None:
        """Read the settings once (quietly: this runs every few seconds)."""
        try:
            with urllib.request.urlopen(self._url, timeout=3.0) as r:  # noqa: S310 - the robot's own API
                payload = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                self._choice = POLLEN
            else:
                logger.debug("Idle settings not read: %s", exc)
            return
        except (OSError, ValueError) as exc:
            logger.debug("Idle settings not read: %s", exc)
            return  # keep the last ones
        try:
            self._choice = IdleChoice.from_robot(payload["settings"])
        except (KeyError, TypeError, ValueError) as exc:
            logger.debug("Idle settings unreadable: %s", exc)

    def start(self) -> None:
        """Keep the settings fresh in the background."""
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="robot-idle", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop refreshing."""
        self._stop.set()

    def _run(self) -> None:
        while True:
            self.refresh()
            if self._stop.wait(self._refresh_s):
                return


class MovesWithSound(Protocol):
    """The robot, as far as moving its head along with its voice goes."""

    def enable_wobbling(self) -> None:
        """Move the head along with sound."""

    def disable_wobbling(self) -> None:
        """Keep the head still while it talks."""


class HeadWithVoice:
    """Moves the head along with the app's voice only if that is switched on (Studio, Quick settings).

    The choice is kept by the robot software and followed within seconds. Pollen's robot
    software has no such choice: the head then always moves along, as in Pollen's app.
    """

    def __init__(self, robot: MovesWithSound, url: str = WOBBLING_URL, refresh_s: float = WOBBLING_REFRESH_S) -> None:
        """Start with a still head until the robot answers."""
        self._robot, self._url, self._refresh_s = robot, url, refresh_s
        self._on = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def refresh(self) -> None:
        """Read the choice once and follow it."""
        try:
            with urllib.request.urlopen(self._url, timeout=3.0) as r:  # noqa: S310 - the robot's own API
                wanted = json.loads(r.read().decode("utf-8"))["enabled"] is True
        except urllib.error.HTTPError as exc:
            if exc.code not in (404, 405):
                return
            wanted = True
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.debug("Head movement choice not read: %s", exc)
            return  # keep the last one
        if wanted == self._on:
            return
        try:
            if wanted:
                self._robot.enable_wobbling()
            else:
                self._robot.disable_wobbling()
        except Exception as exc:  # noqa: BLE001 - tried again in a moment; the conversation goes on
            logger.warning("Couldn't change the head movement while talking: %s", exc)
            return
        self._on = wanted

    def start(self) -> None:
        """Follow the choice in the background."""
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="head-with-voice", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """Stop following."""
        self._stop.set()

    def _run(self) -> None:
        while True:
            self.refresh()
            if self._stop.wait(self._refresh_s):
                return
