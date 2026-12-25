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
Each personality can add other spellings it answers to (``answers_to`` in its
profile: "Zoe" for "Zoey"), and the sentences it didn't answer for want of
its name are kept (the last few) so Studio can offer to add one.
"""

import os
import re
import time
import logging
from collections import deque
from dataclasses import dataclass
from collections.abc import Callable, Sequence

from openai.types.realtime.realtime_audio_input_turn_detection_param import ServerVad


logger = logging.getLogger(__name__)

ENABLED_ENV = "REACHY_MINI_NAME_MODE"
NAME_ENV = "REACHY_MINI_NAME"
FOLLOW_UP_ENV = "REACHY_MINI_NAME_FOLLOW_UP_SECONDS"
DEFAULT_NAME = "Reachy"
DEFAULT_FOLLOW_UP_S = 8.0
# Said on their own, these end the follow-up window (see NameGate.ends_conversation). Apostrophes split words.
_END_FOLLOW_UP = {
    "end follow up",
    "end followup",
    "end the follow up",
    "end the followup",
    "end of follow up",
    "stop follow up",
}
_THATS_ALL = {
    "that s all",
    "thats all",
    "that is all",
    "that will be all",
    "that ll be all",
    "we re done",
    "were done",
    "we are done",
    "never mind",
    "nevermind",
}
_POLITE = {"thanks", "thank", "you", "okay", "ok", "alright", "no", "and", "well", "please", "for", "now", "hey"}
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
    word = re.sub(r"[aeiouy]+", "a", word)  # vowel sounds blur in transcripts
    word = re.sub(r"(.)\1+", r"\1", word)
    return word.replace("Y", "y")


def _words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


def heard_any(transcript: str, name: str, also: Sequence[str] = ()) -> bool:
    """Return True when ``transcript`` contains ``name`` or one of the personality's other spellings."""
    return any(name_heard(transcript, n) for n in (name, *also) if n.strip())


def suggestion(transcript: str, name: str) -> str | None:
    """Return the word in *transcript* most like *name* (to offer as another spelling), or None.

    Compared by how they sound (see _sound_key) and how they're spelled; a word
    has to be fairly close to be offered, so ordinary words aren't.
    """
    from difflib import SequenceMatcher

    target = "".join(_words(name))
    if not target:
        return None
    best, score = None, 0.0
    for w in set(_WORD.findall(transcript)):
        lw = w.lower()
        if len(lw) < 2 or lw == target:
            continue
        a, b = _sound_key(lw), _sound_key(target)
        if a[:1] != b[:1]:
            continue  # names are heard wrong in the middle and the end, rarely at the start
        s = max(SequenceMatcher(None, a, b).ratio(), SequenceMatcher(None, lw, target).ratio())
        if s > score:
            best, score = w, s
    return best if score >= 0.6 else None


def name_heard(transcript: str, name: str) -> bool:
    """Return True when ``transcript`` contains ``name``, allowing for how speech recognition spells it."""
    wanted = _words(name)
    heard = _words(transcript)
    if not wanted:
        return False
    target = _sound_key("".join(wanted))
    targets = {target}
    # A name ending in an unstressed "a" is often heard without it: "Gemma" as "Gem".
    if len(target) >= 4 and target.endswith("a") and not target.endswith("aa"):
        targets.add(target[:-1])
    # Recognisers split or join names ("Rich y", "Misterat"), so compare runs of one word more or less.
    for size in range(max(1, len(wanted) - 1), len(wanted) + 2):
        for start in range(len(heard) - size + 1):
            if _sound_key("".join(heard[start : start + size])) in targets:
                return True
    return False


# Talk not meant for the robot, this often in this long: a podcast, the TV or other people, not one stray word.
AROUND_S = 90.0
AROUND_SENTENCES = 2


class NameGate:
    """Decides which sentences the robot answers, and when someone may cut it off."""

    def __init__(
        self,
        settings: NameModeSettings,
        clock: Callable[[], float] = time.monotonic,
        speaking_until: Callable[[], float] | None = None,
        also: Callable[[], Sequence[str]] | None = None,
        thinking_time: Callable[[], float] | None = None,
    ) -> None:
        """Start with no conversation going.

        ``thinking_time`` gives a longer follow-up window while a game is being played.

        ``speaking_until`` gives the clock time at which the robot's audio finishes
        playing: a reply is made well before it has been heard, so the follow-up
        window starts when the robot stops talking, not when the reply was made.
        """
        self.settings = settings
        self._clock = clock
        self._also = also or (lambda: ())
        self._thinking_time = thinking_time or (lambda: 0.0)
        #: The last sentences not answered for want of the name (shown in Studio, to add a spelling).
        self.ignored: deque[dict[str, object]] = deque(maxlen=10)
        self._speaking_until = speaking_until
        self._replying = False
        self._replied = False
        self._follow_up_until = 0.0
        self._begun_in_time: deque[str] = deque(maxlen=10)  # sentences begun inside the window
        self._ignored_at: deque[float] = deque(maxlen=AROUND_SENTENCES)
        self._needs_name = False  # it spoke first with talk going on around it: that is no answer to it

    @property
    def enabled(self) -> bool:
        """Whether the mode is on."""
        return self.settings.enabled

    def _window(self) -> float:
        return max(self.settings.follow_up_s, self._thinking_time())

    def engaged(self) -> bool:
        """Return True while the robot is replying or inside the follow-up window after a reply."""
        if self._needs_name:
            return False
        if self._replying:
            return True
        now = self._clock()
        if now < self._follow_up_until:
            return True
        if self._replied and self._speaking_until is not None:
            return now < self._speaking_until() + self._window()
        return False

    def speaks_first(self) -> None:
        """Note that the robot is about to say something nobody asked for (a greeting, a reminder).

        In a quiet room that opens the follow-up window like any reply. With a podcast on or people
        talking, the next sentence is most likely theirs, and answering it would never stop: then the
        window stays shut, and whoever wants to answer says the name.
        """
        if not self.enabled or self.engaged():
            return
        around = len(self._ignored_at) == AROUND_SENTENCES and self._clock() - self._ignored_at[0] <= AROUND_S
        if around:
            logger.info("Speaking first with other talk going on: no follow-up without the name")
        self._needs_name = around

    def spoken_to(self) -> None:
        """Note that someone turned to the robot: from here on, what it says opens the window again."""
        self._needs_name = False
        self._ignored_at.clear()

    def may_just_talk(self) -> bool | None:
        """Whether a sentence begun now is answered without the name; None with the mode off."""
        return self.engaged() if self.enabled else None

    def names(self) -> list[str]:
        """Return everything it answers to right now: its name and the personality's other spellings."""
        try:
            return [self.settings.name, *self._also()]
        except Exception:  # noqa: BLE001 - a bad personality file never stops the robot listening
            return [self.settings.name]

    def hears_name(self, partial: str) -> bool:
        """Whether a sentence still being spoken already has the name in it (or another spelling of it)."""
        return self.enabled and heard_any(partial, self.settings.name, self.names()[1:])

    def speech_started(self, item_id: str | None) -> None:
        """Note that someone began to talk: what counts is that they began in time.

        The window may close while they are still talking, or while it is being recognised.
        """
        if item_id and self.enabled and self.engaged():
            self._begun_in_time.append(item_id)

    def in_time(self, item_id: str | None) -> bool:
        """Whether a sentence belongs to the conversation: one is going, or was when they began to talk."""
        return self.engaged() or (item_id is not None and item_id in self._begun_in_time)

    def should_answer(self, transcript: str, item_id: str | None = None) -> bool:
        """Return True when the robot should answer this sentence (always, with the mode off)."""
        if not self.enabled:
            return True
        if heard_any(transcript, self.settings.name, self.names()[1:]):
            self.spoken_to()
            return True
        if self.in_time(item_id):
            return True
        logger.info("Not answering: no %r in it, and no conversation going", self.settings.name)  # not what was said
        self._ignored_at.append(self._clock())
        self.ignored.append(
            {"text": transcript, "at": time.time(), "suggestion": suggestion(transcript, self.settings.name)}
        )
        return False

    def may_interrupt(self) -> bool:
        """Return True when speech may cut the robot off: always with the mode off, else only someone it's talking with."""
        return not self.enabled or self.engaged()

    def ends_conversation(self, transcript: str, item_id: str | None = None) -> bool:
        """Whether this sentence only says that the conversation is over ("That's all, thanks").

        Only with the mode on and a conversation going when they began to say it (or the name said), and
        only when it is the whole sentence.
        While a game or recipe is on, "we're done" is for that: then only "end follow-up" counts.
        """
        if not self.enabled:
            return False
        words = _words(transcript)
        names = {_sound_key("".join(_words(n))) for n in self.names()}
        named = heard_any(transcript, self.settings.name, self.names()[1:])
        kept = " ".join(w for w in words if w not in _POLITE and not (named and _sound_key(w) in names))
        ends = _END_FOLLOW_UP if self._thinking_time() > 0 else _END_FOLLOW_UP | _THATS_ALL
        return kept in ends and (named or self.in_time(item_id))

    def end_conversation(self) -> None:
        """Close the follow-up window now: the next sentence needs the name again."""
        self._replying = False
        self._replied = False
        self._follow_up_until = 0.0
        self._begun_in_time.clear()

    def reply_started(self) -> None:
        """Note that the robot started a reply."""
        self._replying = True

    def reply_finished(self) -> None:
        """Note that a reply finished: the follow-up window starts now."""
        self._replying = False
        if self.enabled:
            self._replied = True
            self._follow_up_until = self._clock() + self._window()

    def server_vad(self, default: ServerVad) -> ServerVad:
        """Return the server-VAD settings: ``default``, or in the mode transcribe everything and answer only when asked."""
        if not self.enabled:
            return default
        # The app decides when to answer and when speech may interrupt, from the transcript.
        return ServerVad(type="server_vad", create_response=False, interrupt_response=False)
