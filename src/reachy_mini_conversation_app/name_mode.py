"""Answer-when-it-hears-its-name mode (local-first fork).

Off by default. When on, the robot still hears and transcribes everything, but
only answers a sentence that contains its name, or any sentence said within
a short follow-up window after one of its replies. Talk that isn't for the
robot neither gets an answer nor cuts the robot off mid-sentence.

    REACHY_MINI_NAME_MODE=true              # default false
    REACHY_MINI_NAME=Reachy                 # the name it answers to
    REACHY_MINI_NAME_FOLLOW_UP_SECONDS=8    # 0: every sentence needs the name

The name is matched forgivingly, the way speech recognition spells it:
"Reachy", "Richie", "Ritchie", "Reachie", "Reechy" all count for "Reachy".
"""

import os
import re
import time
import logging
from dataclasses import dataclass
from collections.abc import Callable

from openai.types.realtime.realtime_audio_input_turn_detection_param import ServerVad


logger = logging.getLogger(__name__)

ENABLED_ENV = "REACHY_MINI_NAME_MODE"
NAME_ENV = "REACHY_MINI_NAME"
FOLLOW_UP_ENV = "REACHY_MINI_NAME_FOLLOW_UP_SECONDS"
DEFAULT_NAME = "Reachy"
DEFAULT_FOLLOW_UP_S = 8.0
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


@dataclass(frozen=True)
class NameModeSettings:
    """What the mode is set to."""

    enabled: bool = False
    name: str = DEFAULT_NAME
    follow_up_s: float = DEFAULT_FOLLOW_UP_S


def settings_from_env() -> NameModeSettings:
    """Read the mode's settings from the environment (the instance .env included)."""
    enabled = os.environ.get(ENABLED_ENV, "").strip().lower() in {"1", "true", "yes", "on"}
    name = os.environ.get(NAME_ENV, "").strip() or DEFAULT_NAME
    try:
        follow_up = max(0.0, float(os.environ.get(FOLLOW_UP_ENV, "") or DEFAULT_FOLLOW_UP_S))
    except ValueError:
        logger.warning("%s isn't a number; using %.0f s", FOLLOW_UP_ENV, DEFAULT_FOLLOW_UP_S)
        follow_up = DEFAULT_FOLLOW_UP_S
    return NameModeSettings(enabled=enabled, name=name, follow_up_s=follow_up)


def _sound_key(word: str) -> str:
    """Return a rough spelling-independent key: 'Reachy', 'Richie' and 'Ritchie' all give 'rachy'."""
    word = word.lower()
    word = re.sub(r"tch", "ch", word)
    word = re.sub(r"(ie|ee|ey|ea|i|y)$", "Y", word)  # the final "ee" sound, however it's spelled
    word = re.sub(r"ph", "f", word)
    word = re.sub(r"ck|q", "k", word)
    word = word.replace("v", "b")  # a "v" is often heard as "b": "Kiva" as "Kiba"
    word = re.sub(r"[aeiouy]+", "a", word)  # vowel sounds blur in transcripts
    word = re.sub(r"(.)\1+", r"\1", word)
    return word.replace("Y", "y")


def _words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


def _targets(wanted: list[str]) -> set[str]:
    target = _sound_key("".join(wanted))
    targets = {target}
    # A name ending in an unstressed "a" is often heard without it: "Gemma" as "Gem".
    if len(target) >= 4 and target.endswith("a") and not target.endswith("aa"):
        targets.add(target[:-1])
    return targets


def _name_spans(transcript: str, name: str) -> list[tuple[int, int]]:
    """Return the character spans of ``transcript`` that are the name, however it was spelled."""
    wanted = _words(name)
    if not wanted:
        return []
    targets = _targets(wanted)
    words = list(_WORD.finditer(transcript))
    spans: list[tuple[int, int]] = []
    i = 0
    while i < len(words):
        # Recognisers split or join names ("Rich y", "Misterat"), so compare runs of one word more or less.
        for size in range(len(wanted) + 1, max(1, len(wanted) - 1) - 1, -1):
            run = words[i : i + size]
            if len(run) == size and _sound_key("".join(w.group(0) for w in run)) in targets:
                spans.append((run[0].start(), run[-1].end()))
                i += size
                break
        else:
            i += 1
    return spans


def name_heard(transcript: str, name: str) -> bool:
    """Return True when ``transcript`` contains ``name``, allowing for how speech recognition spells it."""
    return bool(_name_spans(transcript, name))


def fix_name(transcript: str, name: str) -> str:
    """Spell the robot's name right in what was heard ("Kiba, hi" -> "Kiva, hi"), so the AI isn't misled."""
    name = name.strip()
    if not name:
        return transcript
    out = transcript
    for start, end in reversed(_name_spans(transcript, name)):
        out = out[:start] + name + out[end:]
    return out


class NameGate:
    """Decides which sentences the robot answers, and when someone may cut it off."""

    def __init__(self, settings: NameModeSettings, clock: Callable[[], float] = time.monotonic) -> None:
        """Start with no conversation going."""
        self.settings = settings
        self._clock = clock
        self._replying = False
        self._follow_up_until = 0.0

    @property
    def enabled(self) -> bool:
        """Whether the mode is on."""
        return self.settings.enabled

    def engaged(self) -> bool:
        """Return True while the robot is replying or inside the follow-up window after a reply."""
        return self._replying or self._clock() < self._follow_up_until

    def should_answer(self, transcript: str) -> bool:
        """Return True when the robot should answer this sentence (always, with the mode off)."""
        if not self.enabled:
            return True
        if name_heard(transcript, self.settings.name):
            return True
        if self.engaged():
            return True
        logger.info("Not answering (no %r, no conversation going): %s", self.settings.name, transcript)
        return False

    def may_interrupt(self) -> bool:
        """Return True when speech may cut the robot off: always with the mode off, else only someone it's talking with."""
        return not self.enabled or self.engaged()

    def reply_started(self) -> None:
        """Note that the robot started a reply."""
        self._replying = True

    def reply_finished(self) -> None:
        """Note that a reply finished: the follow-up window starts now."""
        self._replying = False
        if self.enabled:
            self._follow_up_until = self._clock() + self.settings.follow_up_s

    def server_vad(self, default: ServerVad) -> ServerVad:
        """Return the server-VAD settings: ``default``, or in the mode transcribe everything and answer only when asked."""
        if not self.enabled:
            return default
        # The app decides when to answer and when speech may interrupt, from the transcript.
        return ServerVad(type="server_vad", create_response=False, interrupt_response=False)
