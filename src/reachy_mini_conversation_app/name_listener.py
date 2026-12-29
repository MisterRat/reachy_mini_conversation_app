"""Hears the robot's name in the microphone sound, on the robot itself (local-first fork).

The speech server only knows what was said once a sentence is over. This listens
for one thing, the robot's name, while you are still talking, so the antennas can
show at once that it heard you. Whether Reachy *answers* is still decided from the
speech server's text (name_mode.py): a miss here only means the antennas react
later, and a false alarm only moves them.

How it works: a small sound model (about 2 MB, taught once by us, see
scripts/name_listener) turns sound into speech sounds, fifty times a second, and a
scorer checks whether the sounds of a name just went by in the right order. Any
name works, with nothing to record or teach: its sounds come from a pronunciation
list, or are guessed from how similar words are said. How strict to be is worked
out from how easily ordinary talk runs into those sounds.

Nothing is stored and nothing leaves the robot. While it is quiet, it does nothing.

    REACHY_MINI_NAME_LISTENER=false    # default true; only used with name mode on
"""

from __future__ import annotations
import os
import re
import json
import lzma
import math
import time
import queue
import logging
import threading
from typing import Any
from pathlib import Path
from functools import lru_cache
from collections import Counter, deque, defaultdict
from dataclasses import dataclass
from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt


logger = logging.getLogger(__name__)

ENABLED_ENV = "REACHY_MINI_NAME_LISTENER"
ASSETS = Path(__file__).parent / "bundled" / "name_listener"
RATE = 16000
PHONES = (
    "<> AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH |"
).split()
WORD = PHONES.index("|")  # where a word begins
VOWELS = {PHONES.index(p) for p in "AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split()}
NEVER = -1e9
SETTLE_S = 1.0
POOR, FAIR = -0.4, -0.9  # strictness above which a name works badly, or less well in noise

Floats = npt.NDArray[np.float32]
Sounds = tuple[int, ...]


def enabled_from_env() -> bool:
    """Return whether the listener is on (it is, unless switched off)."""
    return os.environ.get(ENABLED_ENV, "").strip().lower() not in {"0", "false", "no", "off"}


# ---------------------------------------------------------------- a name's sounds


@lru_cache(maxsize=1)
def _word_list() -> str:
    """Return the pronunciation list: one word a line, its letters and the sounds each letter makes."""
    return lzma.decompress((ASSETS / "sounds.xz").read_bytes()).decode("ascii")


_CONTEXTS = (
    (0, 0),
    (0, 1),
    (1, 0),
    (1, 1),
    (0, 2),
    (1, 2),
    (2, 1),
    (2, 2),
    (1, 3),
    (3, 1),
    (2, 3),
    (3, 2),
    (3, 3),
    (4, 4),
)


def _guess(word: str, lines: Sequence[str]) -> Sounds:
    """Return the likeliest sounds of a word that isn't in the list, from words with the same letters around."""
    padded = f"####{word}####"
    spots = [(i, padded[i + 4 - 4 : i + 4 + 5]) for i in range(len(word))]
    found: list[list[Counter[str]]] = [[Counter() for _ in _CONTEXTS] for _ in spots]
    by_letter = defaultdict(list)
    for i, around in spots:
        by_letter[around[4]].append((i, around))
    for line in lines:
        other, _, said = line.partition(" ")
        if by_letter.keys().isdisjoint(other):
            continue
        parts, wide = said.split(","), f"####{other}####"
        for k, letter in enumerate(other):
            for i, around in by_letter.get(letter, ()):
                left = right = 0
                while left < 4 and wide[k + 3 - left] == around[3 - left]:
                    left += 1
                while right < 4 and wide[k + 5 + right] == around[5 + right]:
                    right += 1
                for c, (a, b) in enumerate(_CONTEXTS):
                    if a <= left and b <= right:
                        found[i][c][parts[k]] += 1
    beams: list[tuple[float, tuple[str, ...]]] = [(0.0, ())]
    for spot in found:
        chance: dict[str, float] = {}
        for seen in spot:
            if seen:
                n = sum(seen.values())
                trust = n / (n + 2.0 * len(seen))
                chance = {s: (1 - trust) * v for s, v in chance.items()}
                for s, times in seen.items():
                    chance[s] = chance.get(s, 0.0) + trust * times / n
        if not chance:
            continue
        likely = sorted(chance.items(), key=lambda x: -x[1])[:4]
        best: dict[tuple[str, ...], float] = {}
        for score, so_far in beams:
            for s, v in likely:
                said_now = so_far + tuple(s)
                best[said_now] = max(best.get(said_now, NEVER), score + math.log(v + 1e-9))
        beams = sorted(((v, s) for s, v in best.items()), reverse=True)[:12]
    return tuple(_CODE[c] for c in beams[0][1])


# In the list every sound is one character: A is sound 1, B sound 2, and so on.
_CODE = {chr(64 + i): i for i in range(1, WORD)}


@lru_cache(maxsize=64)
def sounds_of(name: str) -> Sounds:
    """Return the sounds of a name of one or more words, or () when it has no letters we can read."""
    import unicodedata

    plain = unicodedata.normalize("NFKD", name.replace("ß", "ss")).encode("ascii", "ignore").decode().lower()
    words = re.findall(r"[a-z]+", plain.replace("'", ""))[:4]
    if not words:
        return ()
    text = _word_list()
    lines: list[str] | None = None
    out: list[int] = []
    for word in (w[:16] for w in words):
        at = text.find(f"\n{word} ")
        if at >= 0:
            said = text[at + len(word) + 2 : text.index("\n", at + 1)]
            out += [_CODE[c] for c in said if c != ","]
        else:
            lines = text.strip().split("\n") if lines is None else lines
            out += _guess(word, lines)
    return tuple(out)


def spoken(sounds: Sounds) -> str:
    """Return sounds in readable form, for the log."""
    return " ".join(PHONES[s] for s in sounds)


# ---------------------------------------------------------------- how strict to be


class _Talk:
    """How ordinary talk runs from one sound to the next, and which sounds are easily mixed up."""

    def __init__(self) -> None:
        with np.load(ASSETS / "talk.npz") as z:
            self.three = z["three"].astype(np.float64) ** 2  # stored as square roots, to be small
            self.mixed, self.fit = z["mixed"].astype(np.float64), z["fit"].astype(np.float64)
        self.two = self.three.sum(0)
        one = self.two.sum(1)
        self.one = one / one.sum()

    def _next(self, before: int, last: int) -> npt.NDArray[np.float64]:
        a, b = self.three[before, last], self.two[last]
        usual = (b + self.one * 5) / (b.sum() + 5)
        return np.asarray((a + 20 * usual) / (a.sum() + 20))

    def _chance(self, sounds: Sounds, power: float) -> float:
        now = {(WORD, WORD): 1.0}
        for want in sounds:
            then: dict[tuple[int, int], float] = defaultdict(float)
            alike = np.where(np.arange(WORD + 1) == want, 1.0, self.mixed[:, want] ** power)
            alike[[0, WORD]] = 0
            alike[alike < 0.02] = 0
            for (before, last), v in now.items():
                steps = self._next(before, last)
                ways = [(last, steps, 1.0)]
                if last != WORD:
                    ways.append((WORD, self._next(last, WORD), float(steps[WORD])))
                for end, chance, share in ways:
                    for r in np.flatnonzero(alike):
                        then[end, int(r)] += v * share * float(chance[r] * alike[r])
            now = dict(sorted(then.items(), key=lambda x: -x[1])[:60])
        return math.log(sum(now.values()) + 1e-12)

    def strictness(self, sounds: Sounds) -> float:
        """Return the score a name has to reach, for about one false alarm an hour of steady talk."""
        n = len(sounds)
        a, b = self._chance(sounds, 1.0), self._chance(sounds, 0.5)
        features = np.array([1.0, a, b, a / n, b / n, 1 / n, n, sum(s in VOWELS for s in sounds) / n])
        return float(np.clip(features @ self.fit, -3.2, 0.2))


@dataclass(frozen=True)
class Heard:
    """A name to listen for."""

    name: str
    sounds: Sounds
    strictness: float

    @property
    def quality(self) -> str:
        """Return "good", "fair" (missed more often in noise) or "poor" (hardly ever heard in time)."""
        return "poor" if self.strictness > POOR else "fair" if self.strictness > FAIR else "good"


@lru_cache(maxsize=1)
def _talk() -> _Talk:
    return _Talk()


@lru_cache(maxsize=64)
def prepare(name: str) -> Heard | None:
    """Work out how to listen for a name; None when it has too few sounds to try."""
    sounds = sounds_of(name)
    if len(sounds) < 2 or len(sounds) > 24:
        return None
    return Heard(name, sounds, _talk().strictness(sounds))


# ---------------------------------------------------------------- sound to speech sounds


def _mel_table() -> Floats:
    def mel(f: float) -> float:
        return 2595 * math.log10(1 + f / 700)

    edges = 700 * (10 ** (np.linspace(mel(60), mel(7600), 42) / 2595) - 1)
    f = np.fft.rfftfreq(512, 1 / RATE)[None]
    up = (f - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    down = (edges[2:, None] - f) / (edges[2:] - edges[1:-1])[:, None]
    return np.maximum(0, np.minimum(up, down)).astype(np.float32)


_GELU_X = np.linspace(-6, 6, 4001)
_GELU_Y = np.array([0.5 * x * (1 + math.erf(x / math.sqrt(2))) for x in _GELU_X])


def _gelu(x: Floats) -> Floats:
    return np.where(x > 6, x, np.interp(x, _GELU_X, _GELU_Y)).astype(np.float32)


def _sigmoid(x: Floats) -> Floats:
    return np.asarray(1 / (1 + np.exp(-x)), dtype=np.float32)


class SoundModel:
    """The sound model, run piece by piece: feed it sound, get one line of 41 log-chances every 20 ms."""

    def __init__(self) -> None:
        """Unpack the model."""
        with np.load(ASSETS / "model.npz") as z:
            w: dict[str, Floats] = {}
            for k in z.files:
                if not k.endswith("/scale"):
                    v = z[k]
                    w[k] = (
                        (v.astype(np.float32) * z[f"{k}/scale"]).astype(np.float32)
                        if v.dtype == np.int8
                        else v.astype(np.float32)
                    )
        self._w = w
        self._mel = _mel_table().T
        self._window = np.asarray(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 399), dtype=np.float32)
        self._layers = [
            tuple(w[f"g.{i}.{k}"] for k in ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0"))
            for i in range(3)
        ]
        self._settled: tuple[Floats, Floats, Floats, list[Floats]] | None = None
        self.reset()
        # Begin as if a quiet room had been heard for a moment: it hears a first word much better then.
        quiet = np.random.default_rng(1).normal(size=int(SETTLE_S * RATE)) * 0.001
        self.feed(quiet.astype(np.float32))
        self._settled = (self._sound, self._f, self._h, list(self._state))

    def reset(self) -> None:
        """Forget everything heard so far."""
        if self._settled is not None:
            self._sound, self._f, self._h, state = self._settled
            self._state = list(state)
            return
        size = self._w["out.weight"].shape[1]
        self._sound = np.zeros(0, np.float32)
        self._f = np.zeros((4, 40), np.float32)  # sound features waiting for the first layer
        self._h = np.zeros((1, self._w["c1.weight"].shape[0]), np.float32)
        self._state = [np.zeros(size, np.float32) for _ in range(3)]

    def _norm(self, x: Floats, k: str) -> Floats:
        around = x - x.mean(-1, keepdims=True)
        even = around / np.sqrt((around * around).mean(-1, keepdims=True) + 1e-5)
        return np.asarray(even * self._w[f"{k}.weight"] + self._w[f"{k}.bias"])

    def _slide(self, x: Floats, k: str, stride: int) -> Floats:
        weight = self._w[f"{k}.weight"]  # out, in, 5
        n = (len(x) - 5) // stride + 1
        rows = np.lib.stride_tricks.sliding_window_view(x, 5, axis=0)[::stride][:n]  # n, in, 5
        return np.asarray(rows.reshape(n, -1) @ weight.reshape(len(weight), -1).T + self._w[f"{k}.bias"])

    def feed(self, sound: Floats) -> Floats:
        """Take the next piece of sound (16 kHz, -1 to 1) and return the lines that are ready."""
        self._sound = np.concatenate([self._sound, sound])
        n = (len(self._sound) - 400) // 160 + 1
        none = np.zeros((0, len(PHONES)), np.float32)
        if n < 1:
            return none
        frames = np.lib.stride_tricks.sliding_window_view(self._sound, 400)[: n * 160 : 160][:n] * self._window
        self._sound = self._sound[n * 160 :]
        s = np.fft.rfft(frames, 512)
        power = np.asarray(s.real**2 + s.imag**2, dtype=np.float32)
        self._f = np.concatenate([self._f, (np.log(power @ self._mel + 1e-6) + 5) / 4]).astype(np.float32)
        if len(self._f) < 5:
            return none
        h = _gelu(self._norm(self._slide(self._f, "c1", 2), "n1"))
        self._f = self._f[2 * len(h) :]
        self._h = np.concatenate([self._h, h])
        if len(self._h) < 5:
            return none
        x = _gelu(self._norm(self._slide(self._h, "c2", 1), "n2"))
        self._h = self._h[len(x) :]
        for i, (wi, wh, bi, bh) in enumerate(self._layers):
            size, state = wh.shape[1], self._state[i]
            into = self._norm(x, f"n.{i}") @ wi.T + bi
            out = np.empty_like(x)
            for t, now in enumerate(into):
                back = wh @ state + bh
                gate = _sigmoid(now[: 2 * size] + back[: 2 * size])
                new = np.tanh(now[2 * size :] + gate[:size] * back[2 * size :])
                state = out[t] = (1 - gate[size:]) * new + gate[size:] * state
            self._state[i] = state
            x = x + out
        y = x @ self._w["out.weight"].T + self._w["out.bias"]
        y = y - y.max(-1, keepdims=True)
        return np.asarray(y - np.log(np.exp(y).sum(-1, keepdims=True)), dtype=np.float32)


# ---------------------------------------------------------------- did the name just go by?


class Scorer:
    """Follows every name through the lines of the sound model, all of them at once."""

    def __init__(self, names: Sequence[Heard]) -> None:
        """Get ready to listen for these names."""
        self.names = list(names)
        size = max(len(n.sounds) for n in names) + 1
        self._want = np.zeros((len(names), size), np.int64)
        for row, n in enumerate(names):
            self._want[row, : len(n.sounds) + 1] = (WORD, *n.sounds)
        self._last = np.array([len(n.sounds) for n in names])
        self._rows = np.arange(len(names))
        self._longest = (12 + 9 * self._last)[:, None]  # 20 ms each: how slowly it may be said
        self._bar = np.array([n.strictness for n in names])
        self._again = np.zeros_like(self._want, dtype=bool)
        self._again[:, 1:] = self._want[:, 1:] == self._want[:, :-1]  # the same sound twice needs a gap
        self.reset()

    def reset(self) -> None:
        """Start again, as if at the beginning of a word."""
        shape = self._want.shape
        self._on, self._gap = np.full(shape, NEVER), np.full(shape, NEVER)
        self._on[:, 0] = self._gap[:, 0] = 0.0
        self._on_from, self._gap_from = np.zeros(shape, np.int64), np.zeros(shape, np.int64)
        self._t = 0

    def step(self, line: Floats) -> Heard | None:
        """Take one line; return a name when it has just been said."""
        fits = self.scores(line) > self._bar
        return self.names[int(np.argmax(fits))] if fits.any() else None

    def scores(self, line: Floats) -> npt.NDArray[np.float64]:
        """Take one line; return how well each name fits as ending right here (0 is perfect)."""
        t, on, gap = self._t, self._on, self._gap
        rel = line.astype(np.float64) - float(line.max())
        came_gap = np.full_like(on, NEVER)
        came_on = np.full_like(on, NEVER)
        came_gap[:, 1:] = gap[:, :-1]
        came_on[:, 1:] = np.where(self._again[:, 1:], NEVER, on[:, :-1])
        began = self._on_from.copy()
        first = came_gap > on
        began[:, 1:] = np.where(first[:, 1:], self._gap_from[:, :-1], began[:, 1:])
        best = np.maximum(on, came_gap)
        second = came_on > best
        began[:, 1:] = np.where(second[:, 1:], self._on_from[:, :-1], began[:, 1:])
        # The clock starts with the first sound, not with the "a word begins" mark: silence may lie between.
        entered = np.maximum(came_gap[:, 1], came_on[:, 1])
        began[:, 1] = np.where((on[:, 1] > NEVER / 2) & (on[:, 1] >= entered), self._on_from[:, 1], t)
        now = np.logaddexp(np.logaddexp(on, came_gap), came_on) + rel[self._want]
        now[:, 0] = rel[WORD]  # a name may begin at any word, not only at the first
        gap_from = np.where(on > gap, self._on_from, self._gap_from)
        rest = np.logaddexp(gap, on) + rel[0]
        now[:, 1:][(t - began > self._longest)[:, 1:]] = NEVER
        rest[:, 1:][(t - gap_from > self._longest)[:, 1:]] = NEVER
        self._on, self._gap = np.maximum(now, NEVER), np.maximum(rest, NEVER)
        self._on_from, self._gap_from, self._t = began, gap_from, t + 1
        return np.asarray(self._on[self._rows, self._last] / self._last)


# ---------------------------------------------------------------- listening


class NameListener:
    """Listens on its own thread and calls ``heard`` (from that thread) when a name goes by."""

    LEAD = int(0.4 * RATE)  # sound kept from before it got louder, so the start of a name isn't lost
    HOLD_S = 1.2  # keeps listening this long after it got quiet
    PIECE = int(0.06 * RATE)  # sound taken at a time while listening: smaller pieces cost far more work
    REST_S = 1.5  # after hearing a name, before it can be heard again

    def __init__(self, names: Callable[[], Sequence[str]], heard: Callable[[str], None]) -> None:
        """``names`` gives the names to listen for right now (they follow the personality)."""
        self._names_now, self._heard = names, heard
        self._queue: queue.Queue[tuple[int, npt.NDArray[np.int16]] | None] = queue.Queue(maxsize=200)
        self._thread: threading.Thread | None = None
        self._wanted: tuple[str, ...] | None = None
        self._scorer: Scorer | None = None
        self._checked = 0.0
        self.listening_for: list[Heard] = []

    def start(self) -> None:
        """Start listening; does nothing when already started."""
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="name-listener", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """Stop listening."""
        thread, self._thread = self._thread, None
        if thread is not None:
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                self._queue.get_nowait()
                self._queue.put_nowait(None)
            thread.join(timeout=2)

    def feed(self, sound: npt.NDArray[np.int16], rate: int) -> None:
        """Hand over the next piece of microphone sound. Never waits."""
        if self._thread is None:
            return
        try:
            self._queue.put_nowait((rate, sound))
        except queue.Full:
            logger.debug("Name listener is behind; skipping some sound")

    def _refresh(self) -> None:
        now = time.monotonic()
        if self._wanted is not None and now - self._checked < 2.0:
            return
        self._checked = now
        wanted = tuple(dict.fromkeys(n.strip() for n in self._names_now() if n.strip()))[:6]
        if wanted == self._wanted:
            return
        self._wanted = wanted
        ready = [h for h in map(prepare, wanted) if h is not None]
        self.listening_for = ready
        self._scorer = Scorer(ready) if ready else None
        for h in ready:
            logger.info("Listening for %r (%s), %s", h.name, spoken(h.sounds), h.quality)

    def _run(self) -> None:
        try:
            self._listen(SoundModel())
        except Exception:  # noqa: BLE001 - the robot works without it: the antennas just react later
            logger.exception("The name listener stopped; Reachy still answers to its name, only later")
            self.listening_for = []

    def _listen(self, model: SoundModel) -> None:
        lead: deque[Floats] = deque()
        kept, floor, quiet_for, awake, rest = 0, 0.003, 0.0, False, 0.0
        while (item := self._queue.get()) is not None:
            rate, raw = item
            # Behind? Take everything waiting in one go: that is much less work than piece by piece.
            pieces = [raw.reshape(-1)]
            waiting = len(pieces[0])
            while waiting < rate // 2 and (not self._queue.empty() or (awake and waiting * RATE < self.PIECE * rate)):
                more = self._queue.get()
                if more is None:
                    return
                if more[0] == rate:
                    pieces.append(more[1].reshape(-1))
                    waiting += len(pieces[-1])
            sound: Floats = np.asarray(np.concatenate(pieces) / 32768, dtype=np.float32)
            if rate != RATE:
                n = int(round(len(sound) * RATE / rate))
                sound = np.interp(np.arange(n) * rate / RATE, np.arange(len(sound)), sound).astype(np.float32)
            if not len(sound):
                continue
            self._refresh()
            if self._scorer is None:
                continue
            seconds = len(sound) / RATE
            level = float(np.sqrt((sound * sound).mean()))
            # The usual quiet of the room: drops at once, rises slowly.
            floor = max(1e-4, min(level, floor * 1.05 ** (seconds * 10)))
            loud = level > max(2.0 * floor, 4e-4)
            quiet_for = 0.0 if loud else quiet_for + seconds
            rest = max(0.0, rest - seconds)
            if not awake:
                lead.append(sound)
                kept += len(sound)
                while len(lead) > 1 and kept - len(lead[0]) >= self.LEAD:
                    kept -= len(lead.popleft())
                if not loud:
                    continue
                awake, sound = True, np.concatenate(lead)
                lead.clear()
                kept = 0
                model.reset()
                self._scorer.reset()
            for line in model.feed(sound):
                hit = self._scorer.step(line)
                if hit is not None and rest <= 0:
                    rest = self.REST_S
                    logger.debug("Sounds like its name (%s)", hit.name)
                    self._heard(hit.name)
            if quiet_for > self.HOLD_S:
                awake = False


# Speech recognition is known to write these when it is given a noise with nobody talking.
_PHANTOMS = {
    "thank you",
    "thanks",
    "thank you very much",
    "thank you so much",
    "thanks a lot",
    "thank you for watching",
    "thanks for watching",
    "thank you for listening",
    "please subscribe",
}
# Lenient on purpose: losing a real one is worse than keeping a made-up one. Said by 28 computer voices, with echo
# and noise, about 1 in 100 scored lower; of noises and scraps of other talk, more than 8 in 10 do.
_REALLY_SAID = -3.5


@lru_cache(maxsize=1)
def _second_model() -> SoundModel:
    return SoundModel()  # apart from the listening one, which runs on its own thread


def only_a_noise(text: str, sound: npt.NDArray[np.int16]) -> bool:
    """Return True when *text* is only a phrase speech recognition makes up from noise, and nobody said it.

    Only those phrases are doubted, and only when the whole text is one; the sound
    itself decides, so a real "thank you" is kept. Takes 16 kHz sound.
    """
    parts = [" ".join(re.findall(r"[a-z]+", part)) for part in re.split(r"[.!?,]+", text.lower())]
    said = [part for part in parts if part]
    if not said or not set(said) <= _PHANTOMS or len(sound) > 15 * RATE:
        return False
    model = _second_model()
    model.reset()
    # "Thanks" may be written as "Thank you" and the other way round: either will do.
    scorer = Scorer([Heard(p, sounds_of(p), 0.0) for p in dict.fromkeys((said[0], "thank you", "thanks"))])
    padded = np.concatenate([sound.reshape(-1), np.zeros(int(0.4 * RATE), np.int16)])
    lines = model.feed(np.asarray(padded / 32768, dtype=np.float32))
    best = max((float(scorer.scores(line).max()) for line in lines), default=NEVER)
    logger.info(
        "A thank-you phrase, %s: %.1f (%.1f or more is kept)",
        "said" if best >= _REALLY_SAID else "made up from a noise",
        best,
        _REALLY_SAID,
    )
    return best < _REALLY_SAID


def about(names: Sequence[str]) -> list[dict[str, Any]]:
    """Describe how well each name can be heard (Studio shows this next to the name)."""
    out = []
    for name in names:
        h = prepare(name)
        out.append({"name": name, "quality": h.quality if h else "poor", "sounds": spoken(h.sounds) if h else ""})
    return out


if __name__ == "__main__":  # python -m reachy_mini_conversation_app.name_listener Reachy Zoey
    import sys

    print(json.dumps(about(sys.argv[1:]), indent=2))
