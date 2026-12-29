"""Hearing the robot's name in the sound itself, for any name, without anything to teach."""

import math
import time
import asyncio
from typing import Any
from pathlib import Path

import numpy as np
import pytest

from reachy_mini_conversation_app import name_listener as nl
from reachy_mini_conversation_app.name_mode import NameGate, NameModeSettings


@pytest.fixture(scope="module")
def sound() -> dict[str, Any]:
    """Two computer-made recordings: "Reachy, what time is it?" and one about a kitchen counter."""
    with np.load(Path(__file__).with_name("name_listener_sound.npz")) as z:
        return {k: z[k] for k in z.files}


def _listen(names: list[str], *pieces: Any, size: int = 512, rate: int = 16000) -> tuple[list[str], float]:
    """Run the listener over sound as the microphone gives it; return what it heard and how far in."""
    got: list[str] = []
    listener = nl.NameListener(lambda: names, got.append)
    noise = np.random.default_rng(0)
    quiet = lambda s: (noise.normal(size=int(s * rate)) * 12).astype(np.int16)  # noqa: E731
    everything = np.concatenate([quiet(1), *[np.concatenate([p, quiet(1)]) for p in pieces]])
    model, at, queue = nl.SoundModel(), [0], listener._queue
    chunks = iter([everything[i : i + size] for i in range(0, len(everything), size)])
    first: list[int] = []

    class OneByOne:
        def get(self) -> Any:
            if got and not first:
                first.append(at[0])
            piece = next(chunks, None)
            if piece is None:
                return None
            at[0] += len(piece)
            return rate, piece

        def empty(self) -> bool:
            return True

    listener._queue = OneByOne()  # type: ignore[assignment]
    listener._listen(model)
    listener._queue = queue
    return got, (first[0] / rate if first else 0.0)


def test_any_name_gets_its_sounds() -> None:
    """Names in the list and made-up ones, with accents, several words or a hyphen."""
    said = {n: nl.spoken(nl.sounds_of(n)) for n in ("Rosie", "Reachy", "Zoey", "Yoda", "Zorbo")}
    assert said == {
        "Rosie": "R OW Z IY",
        "Reachy": "R IY CH IY",
        "Zoey": "Z OW IY",
        "Yoda": "Y OW D AH",
        "Zorbo": "Z AO R B OW",
    }
    assert nl.sounds_of("Chef Marco") == nl.sounds_of("chef") + nl.sounds_of("MARCO")
    assert nl.sounds_of("Zoë") == nl.sounds_of("Zoe")
    assert nl.sounds_of("42") == () and nl.prepare("42") is None and nl.prepare("") is None


def test_it_knows_which_names_will_work_badly() -> None:
    """Very short names are drowned in ordinary talk; longer ones aren't."""
    quality = {n["name"]: n["quality"] for n in nl.about(["Bo", "Hal", "Nova", "Reachy", "Doctor Quinn", "7"])}
    assert quality == {
        "Bo": "poor",
        "Hal": "poor",
        "Nova": "fair",
        "Reachy": "good",
        "Doctor Quinn": "good",
        "7": "poor",
    }


def test_hears_the_name_while_the_sentence_is_still_going(sound: dict[str, Any]) -> None:
    """It reacts well before the sentence is over, and only to the name."""
    got, after = _listen(["Reachy", "Winston"], sound["reachy"])
    assert got == ["Reachy"]
    assert after < 1 + len(sound["reachy"]) / 16000 - 0.4
    assert _listen(["Reachy", "Winston"], sound["kitchen"])[0] == []


def test_hears_a_name_that_is_not_the_first_word_heard(sound: dict[str, Any]) -> None:
    """Talk before the name doesn't hide it."""
    joined = np.concatenate([sound["kitchen"], sound["reachy"]])
    assert _listen(["Reachy"], joined)[0] == ["Reachy"]


def test_piece_size_and_rate_do_not_matter(sound: dict[str, Any]) -> None:
    """Microphones differ in how they hand over sound."""
    for size in (160, 777, 4000):
        assert _listen(["Reachy"], sound["reachy"], size=size)[0] == ["Reachy"]
    s = sound["reachy"].astype(np.float32)
    up = np.interp(np.arange(int(len(s) * 1.5)) / 1.5, np.arange(len(s)), s).astype(np.int16)
    assert _listen(["Reachy"], up, rate=24000)[0] == ["Reachy"]


def test_quiet_costs_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """In a quiet room the sound model doesn't run at all."""
    model = nl.SoundModel()
    monkeypatch.setattr(model, "feed", lambda _s: pytest.fail("ran in a quiet room"))
    monkeypatch.setattr(nl, "SoundModel", lambda: model)
    assert _listen(["Reachy"])[0] == []


def test_follows_the_personality() -> None:
    """The names are those the robot answers to right now."""
    also: list[str] = ["Zoe"]
    gate = NameGate(NameModeSettings(enabled=True, name="Zoey"), also=lambda: also)
    listener = nl.NameListener(gate.names, lambda _n: None)
    listener._refresh()
    assert [h.name for h in listener.listening_for] == ["Zoey", "Zoe"]
    also[:] = ["Rosie"]
    listener._checked = -100.0
    listener._refresh()
    assert [h.name for h in listener.listening_for] == ["Zoey", "Rosie"]


def test_runs_on_its_own_thread(sound: dict[str, Any]) -> None:
    """Feeding never waits, and stopping stops the thread."""
    got: list[str] = []
    listener = nl.NameListener(lambda: ["Reachy"], got.append)
    listener.start()
    listener.feed(np.zeros(8000, np.int16), 16000)
    for i in range(0, len(sound["reachy"]), 1600):
        listener.feed(sound["reachy"][i : i + 1600], 16000)
    end = time.monotonic() + 20
    while not got and time.monotonic() < end:
        time.sleep(0.05)
    thread = listener._thread
    listener.stop()
    assert got == ["Reachy"]
    assert thread is not None and not thread.is_alive()


def test_on_unless_switched_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """The listener is on by default."""
    monkeypatch.delenv(nl.ENABLED_ENV, raising=False)
    assert nl.enabled_from_env()
    monkeypatch.setenv(nl.ENABLED_ENV, "false")
    assert not nl.enabled_from_env()


@pytest.mark.asyncio
async def test_antennas_react_and_settle_when_nothing_follows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hearing the name moves both antennas at once; with no sentence after it, they stop again."""
    from reachy_mini_conversation_app import huggingface_realtime as hr

    monkeypatch.setattr(hr, "NAME_HEARD_HOLD_S", 0.05)
    handler = hr.HuggingFaceRealtimeHandler.__new__(hr.HuggingFaceRealtimeHandler)
    busy: list[bool] = []
    monkeypatch.setattr(handler, "_set_busy", busy.append)
    handler._name_heard_check, handler._someone_talking = None, True
    handler._voice_until, handler._name_sound_at = -math.inf, -math.inf
    handler._voice_started()
    handler._on_name_heard()
    assert busy == [True]
    await asyncio.sleep(0.12)
    assert busy == [True]  # someone is still talking
    handler._someone_talking = False
    await asyncio.sleep(0.12)
    assert busy == [True, False]


@pytest.mark.asyncio
async def test_a_heater_is_not_a_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """The listener may take a fan for a name: without a voice nothing moves. The voice may come just after."""
    from reachy_mini_conversation_app import huggingface_realtime as hr

    handler = hr.HuggingFaceRealtimeHandler.__new__(hr.HuggingFaceRealtimeHandler)
    busy: list[bool] = []
    monkeypatch.setattr(handler, "_set_busy", busy.append)
    handler._name_heard_check, handler._someone_talking = None, False
    handler._voice_until, handler._name_sound_at = -math.inf, -math.inf
    handler._on_name_heard()
    assert busy == []
    handler._name_sound_at -= 5  # a voice long after it is something else
    handler._voice_started()
    assert busy == []

    handler._voice_until = time.monotonic() - 5  # nobody talks any more
    handler._on_name_heard()
    assert busy == []
    handler._voice_started()  # the voice detector was a moment slower than the listener
    assert busy == [True]
    handler._voice_until = time.monotonic() - 0.2  # the name was the last thing said
    handler._on_name_heard()
    assert busy == [True, True]
    handler._forget_name_heard()


@pytest.mark.asyncio
async def test_microphone_to_antennas(monkeypatch: pytest.MonkeyPatch, sound: dict[str, Any]) -> None:
    """From the microphone to the antennas, in real time; with name mode off nothing listens."""
    from unittest.mock import MagicMock

    from reachy_mini_conversation_app import huggingface_realtime as hr
    from reachy_mini_conversation_app.tools.core_tools import ToolDependencies

    def app(on: bool) -> tuple[Any, list[bool]]:
        monkeypatch.setenv("REACHY_MINI_NAME_MODE", "true" if on else "false")
        monkeypatch.setenv("REACHY_MINI_NAME", "Reachy")
        handler = hr.HuggingFaceRealtimeHandler(
            ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())
        )
        busy: list[bool] = []
        monkeypatch.setattr(handler, "_set_busy", busy.append)
        return handler, busy

    handler, busy = app(on=False)
    await handler.receive((16000, sound["reachy"][:1600]))
    assert handler._name_listener is None

    handler, busy = app(on=True)
    await handler.receive((16000, np.zeros(1600, np.int16)))
    assert handler._name_listener is not None
    handler._voice_started()  # the voice detector's part (it is on the other side of the connection)
    for i in range(0, len(sound["reachy"]), 1600):
        await handler.receive((16000, sound["reachy"][i : i + 1600]))
        await asyncio.sleep(0.1)
    for _ in range(100):
        if busy:
            break
        await asyncio.sleep(0.05)
    assert busy == [True]
    await handler.shutdown()
    assert handler._name_listener is None and handler._name_heard_check is None


def test_a_made_up_thank_you_is_noticed(sound: dict[str, Any]) -> None:
    """Speech recognition writes "Thank you." for noises: the sound tells whether anyone said it."""
    noise = np.random.default_rng(4)
    t = np.arange(16000) / 16000
    knock = (noise.normal(size=16000) * np.exp(-t * 30) * 6000).astype(np.int16)
    fan = np.convolve(noise.normal(size=16000), np.ones(8) / 8, "same")
    for made_up in (knock, (fan * 2000).astype(np.int16), sound["kitchen"]):
        assert nl.only_a_noise("Thank you.", made_up)
        assert nl.only_a_noise(" Thank you. Thank you.", made_up)
        assert not nl.only_a_noise("Thank you, Reachy.", made_up)  # anything else is believed
        assert not nl.only_a_noise("Stop.", made_up)
    assert not nl.only_a_noise("Thank you.", sound["thanks"])
    assert not nl.only_a_noise("Thanks!", sound["thanks"])  # written the other way, said all the same
