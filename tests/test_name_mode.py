"""Tests for answer-when-it-hears-its-name mode."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, call

import pytest

from tests.test_huggingface_realtime import (
    _drain,
    _messages,
    _FakeEvent,
    _plain_handler,
    _session_handler,
)
from reachy_mini_conversation_app import name_mode
from reachy_mini_conversation_app.name_mode import NameGate, NameModeSettings, name_heard


ON = NameModeSettings(enabled=True, name="Reachy", follow_up_s=8.0)


class Clock:
    """A clock the test moves by hand."""

    def __init__(self) -> None:
        """Start at zero."""
        self.now = 0.0

    def __call__(self) -> float:
        """Return the current time."""
        return self.now


@pytest.mark.parametrize(
    "sentence",
    [
        "Reachy, what time is it?",
        "hey richie",
        "Ritchie turn left",
        "Reachie dance",
        "reechy look at me",
        "OK REACHY.",
        "Rich-y can you hear me",
    ],
)
def test_the_name_is_heard_however_it_is_spelled(sentence: str) -> None:
    """Speech recognition's usual spellings of the name count."""
    assert name_heard(sentence, "Reachy")


@pytest.mark.parametrize(
    "sentence",
    [
        "I'm going to reach the shelf",
        "that's a rich idea",
        "really?",
        "ready to go",
        "reaching out",
        "Richard called",
        "peachy",
    ],
)
def test_words_that_merely_sound_close_are_not_the_name(sentence: str) -> None:
    """Everyday words near the name don't wake the robot."""
    assert not name_heard(sentence, "Reachy")


def test_names_of_several_words_and_run_together() -> None:
    """A two-word name is heard as two words or run together, not in a near miss."""
    assert name_heard("hey mister rat come here", "Mister Rat")
    assert name_heard("Misterat hello", "Mister Rat")
    assert not name_heard("my sister ran", "Mister Rat")
    assert not name_heard("lunar eclipse", "Luna")


def test_settings_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Off by default; name, switch and follow-up come from the environment."""
    for env in (name_mode.ENABLED_ENV, name_mode.NAME_ENV, name_mode.FOLLOW_UP_ENV):
        monkeypatch.delenv(env, raising=False)
    assert name_mode.settings_from_env() == NameModeSettings(enabled=False, name="Reachy", follow_up_s=8.0)

    monkeypatch.setenv(name_mode.ENABLED_ENV, "true")
    monkeypatch.setenv(name_mode.NAME_ENV, "Luna")
    monkeypatch.setenv(name_mode.FOLLOW_UP_ENV, "3")
    assert name_mode.settings_from_env() == NameModeSettings(enabled=True, name="Luna", follow_up_s=3.0)

    monkeypatch.setenv(name_mode.FOLLOW_UP_ENV, "soon")
    assert name_mode.settings_from_env().follow_up_s == 8.0


def test_off_answers_everything() -> None:
    """With the mode off nothing changes."""
    gate = NameGate(NameModeSettings())

    assert gate.should_answer("what time is it")
    assert gate.may_interrupt()
    assert gate.server_vad({"type": "server_vad", "interrupt_response": True}) == {
        "type": "server_vad",
        "interrupt_response": True,
    }


def test_follow_up_window_after_a_reply() -> None:
    """After a reply, sentences without the name are answered until the window closes."""
    clock = Clock()
    gate = NameGate(ON, clock)

    assert not gate.should_answer("what time is it")
    assert not gate.may_interrupt()
    assert gate.should_answer("Reachy, what time is it")

    gate.reply_started()
    assert gate.may_interrupt()  # whoever it's answering can cut it off
    clock.now = 30.0  # however long the reply takes
    gate.reply_finished()

    clock.now = 37.9
    assert gate.should_answer("and tomorrow?")
    clock.now = 38.1
    assert not gate.should_answer("and the day after?")
    assert not gate.may_interrupt()


def test_zero_follow_up_needs_the_name_every_time() -> None:
    """A zero-second window means every sentence needs the name."""
    gate = NameGate(NameModeSettings(enabled=True, follow_up_s=0.0), Clock())
    gate.reply_started()
    gate.reply_finished()

    assert not gate.should_answer("and tomorrow?")


def test_the_server_transcribes_but_waits() -> None:
    """In the mode the server neither answers nor cancels by itself."""
    gate = NameGate(ON)

    assert gate.server_vad({"type": "server_vad", "interrupt_response": True}) == {
        "type": "server_vad",
        "create_response": False,
        "interrupt_response": False,
    }


def _name_mode_session(monkeypatch: pytest.MonkeyPatch, *events: _FakeEvent) -> Any:
    handler = _session_handler(monkeypatch, events)
    handler._name_gate = NameGate(ON)
    handler._safe_response_create = AsyncMock()
    handler._clear_queue = AsyncMock()
    return handler


@pytest.mark.asyncio
async def test_talk_not_for_the_robot_gets_no_answer(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A sentence without the name isn't answered, shown, logged or allowed to cut the robot off."""
    caplog.set_level("INFO")
    handler = _name_mode_session(
        monkeypatch,
        _FakeEvent("input_audio_buffer.speech_started"),
        _FakeEvent("conversation.item.input_audio_transcription.completed", transcript="pass the salt please"),
    )

    await handler._run_realtime_session()

    handler._safe_response_create.assert_not_called()
    handler._clear_queue.assert_not_called()
    assert not _messages(_drain(handler))
    assert "Not answering" in caplog.text and "salt" not in caplog.text


@pytest.mark.asyncio
async def test_saying_the_name_gets_an_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """A sentence with the name is shown and answered."""
    handler = _name_mode_session(
        monkeypatch,
        _FakeEvent("conversation.item.input_audio_transcription.completed", transcript="Reachy, what time is it?"),
    )

    await handler._run_realtime_session()

    handler._safe_response_create.assert_awaited_once()
    assert {"role": "user", "content": "Reachy, what time is it?"} in _messages(_drain(handler))


@pytest.mark.asyncio
async def test_a_follow_up_right_after_a_reply_is_answered(monkeypatch: pytest.MonkeyPatch) -> None:
    """A reply opens the follow-up window, so the next sentence needs no name."""
    handler = _name_mode_session(
        monkeypatch,
        _FakeEvent("response.created", response=SimpleNamespace(id="r1")),
        _FakeEvent("response.done", response=SimpleNamespace(id="r1", metadata=None)),
        _FakeEvent("input_audio_buffer.speech_started"),
        _FakeEvent("conversation.item.input_audio_transcription.completed", transcript="and tomorrow?"),
    )

    await handler._run_realtime_session()

    handler._safe_response_create.assert_awaited_once()
    handler._clear_queue.assert_awaited()  # the person it's talking with may interrupt


def test_the_session_asks_the_server_to_wait() -> None:
    """The realtime session is configured to transcribe without answering."""
    handler = _plain_handler()
    handler._name_gate = NameGate(ON)

    turn_detection = handler._get_session_config([])["audio"]["input"]["turn_detection"]

    assert turn_detection == {"type": "server_vad", "create_response": False, "interrupt_response": False}


def test_mode_off_leaves_pollens_session_config() -> None:
    """With the mode off, the session config is Pollen's."""
    handler = _plain_handler()
    handler._name_gate = NameGate(NameModeSettings())

    turn_detection = handler._get_session_config([])["audio"]["input"]["turn_detection"]

    assert turn_detection == {"type": "server_vad", "interrupt_response": True}


def test_a_name_heard_without_its_final_a() -> None:
    """Accept "Gem" for "Gemma", as speech recognition often writes it, but not just any word."""
    assert name_heard("Gem, what are you doing?", "Gemma")
    assert name_heard("hey gemma", "Gemma")
    assert not name_heard("good morning", "Gemma")
    assert not name_heard("lunar eclipse", "Luna")


def test_the_follow_up_time_starts_when_the_robot_stops_talking() -> None:
    """A reply is made long before it has been heard: the window counts from the end of the audio."""
    now = [0.0]
    audio_ends = [0.0]
    gate = name_mode.NameGate(
        name_mode.NameModeSettings(enabled=True, name="Gemma", follow_up_s=10.0),
        clock=lambda: now[0],
        speaking_until=lambda: audio_ends[0],
    )
    gate.reply_started()
    gate.reply_finished()  # the reply is made at 0 s...
    audio_ends[0] = 20.0  # ...but takes 20 s to say
    now[0] = 25.0
    assert gate.should_answer("is that it?")
    now[0] = 31.0
    assert not gate.should_answer("is that it?")


@pytest.mark.asyncio
async def test_talk_not_for_reachy_doesnt_make_it_listen(monkeypatch: pytest.MonkeyPatch) -> None:
    """In name mode, a voice nearby (or the TV) doesn't make Reachy stop and "listen"."""
    handler = _session_handler(monkeypatch, (_FakeEvent("input_audio_buffer.speech_started"),))
    handler._name_gate = NameGate(NameModeSettings(enabled=True, name="Gemma", follow_up_s=8.0))

    await handler._run_realtime_session()

    assert call(True) not in handler.deps.movement_manager.set_listening.call_args_list


def test_other_spellings_from_the_personality() -> None:
    """A personality's other spellings ("Zoe" for "Zoey") are answered to as well."""
    from reachy_mini_conversation_app.name_mode import NameGate, NameModeSettings

    spellings: list[str] = []
    gate = NameGate(NameModeSettings(enabled=True, name="Zoey"), clock=lambda: 0.0, also=lambda: spellings)
    assert not gate.should_answer("Zoe, how's the weather?")
    assert gate.ignored[-1]["suggestion"] == "Zoe"  # offered as another spelling
    spellings.append("Zoe")
    assert gate.should_answer("Zoe, how's the weather?")


def test_suggestions_are_only_names_alike() -> None:
    """An ordinary sentence offers nothing; the word most like the name is offered."""
    from reachy_mini_conversation_app.name_mode import suggestion

    assert suggestion("what's the weather for today", "Zoey") is None
    assert suggestion("hey Bova come here", "Gemma") is None
    assert suggestion("Kivah are you there", "Kiva") == "Kivah"


def test_other_spellings_are_her_name_to_the_model() -> None:
    """The model is told the other spellings are its name, so it doesn't correct anyone."""
    from reachy_mini_conversation_app.prompts import other_spellings_note

    note = other_spellings_note(("Zoe", "Zoee"), name="Zoey")
    assert '"Zoe", "Zoee"' in note and "(Zoey)" in note
    assert "never correct" in note


def test_hears_the_name_while_it_is_still_being_said() -> None:
    """Part of a sentence with the name (or another spelling) is enough to show it heard."""
    gate = NameGate(NameModeSettings(enabled=True, name="Zoey"), clock=lambda: 0.0, also=lambda: ["Zoe"])
    assert gate.hears_name("hey Zoe")
    assert gate.hears_name("Zoey, what")
    assert not gate.hears_name("what's the")
    off = NameGate(NameModeSettings(enabled=False, name="Zoey"), clock=lambda: 0.0)
    assert not off.hears_name("Zoey")


def test_a_follow_up_begun_in_time_is_answered_when_it_ends_late() -> None:
    """The window may close while someone is still talking; a sentence begun after it still needs the name."""
    now = [0.0]
    gate = name_mode.NameGate(
        name_mode.NameModeSettings(enabled=True, name="Gemma", follow_up_s=8.0), clock=lambda: now[0]
    )
    gate.reply_finished()
    now[0] = 6.0
    gate.speech_started("in-time")
    now[0] = 9.0
    gate.speech_started("late")
    now[0] = 12.0
    assert gate.should_answer("and what about the day after tomorrow?", "in-time")
    assert not gate.should_answer("pass me the salt", "late")
    assert not gate.should_answer("pass me the salt")


@pytest.mark.asyncio
async def test_the_session_remembers_when_a_sentence_began(monkeypatch: pytest.MonkeyPatch) -> None:
    """End to end: the window closes between the start of the speech and its transcript."""
    handler = _name_mode_session(
        monkeypatch,
        _FakeEvent("input_audio_buffer.speech_started", item_id="i1"),
        _FakeEvent("conversation.item.input_audio_transcription.completed", transcript="and tomorrow?", item_id="i1"),
    )
    open_now = iter([True])
    monkeypatch.setattr(handler._name_gate, "engaged", lambda: next(open_now, False))

    await handler._run_realtime_session()

    handler._safe_response_create.assert_awaited_once()


@pytest.mark.parametrize(
    "said",
    [
        "End follow-up.",
        "End followup",
        "That's all.",
        "That\u2019s all, thanks.",
        "No, that's all for now, thank you.",
        "We're done, Reachy.",
        "Okay, never mind.",
        "Nevermind",
    ],
)
def test_a_conversation_can_be_ended(said: str) -> None:
    """These say it's over, and after them the name is needed again."""
    gate = NameGate(ON)
    gate.reply_started()
    gate.reply_finished()
    assert gate.ends_conversation(said)
    gate.end_conversation()
    assert not gate.engaged()
    assert not gate.should_answer("and tomorrow?")
    assert gate.should_answer("Reachy, and tomorrow?")


def test_only_the_whole_sentence_ends_it() -> None:
    """The same words inside a sentence, or with no conversation going, are ordinary talk."""
    gate = NameGate(ON)
    assert not gate.ends_conversation("That's all.")  # nobody was talking with it
    assert gate.ends_conversation("Reachy, never mind.")
    gate.reply_started()
    gate.reply_finished()
    for said in (
        "That's all I need from the shop, add it.",
        "Never mind the weather, what time is it?",
        "Thank you.",
        "No.",
    ):
        assert not gate.ends_conversation(said)
    assert not NameGate(NameModeSettings(enabled=False)).ends_conversation("Never mind.")


def test_we_are_done_belongs_to_a_game_while_one_is_on() -> None:
    """During a game or recipe only "end follow-up" closes the window; the AI hears the rest."""
    gate = NameGate(ON, thinking_time=lambda: 45.0)
    gate.reply_started()
    gate.reply_finished()
    assert not gate.ends_conversation("We're done.")
    assert gate.ends_conversation("End follow-up.")


@pytest.mark.asyncio
async def test_thats_all_gets_no_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing goes to the AI, and the next sentence isn't answered either."""
    completed = "conversation.item.input_audio_transcription.completed"
    handler = _name_mode_session(
        monkeypatch,
        _FakeEvent("response.created", response=SimpleNamespace(id="r1")),
        _FakeEvent("response.done", response=SimpleNamespace(id="r1", metadata=None)),
        _FakeEvent(completed, transcript="That's all, thanks."),
        _FakeEvent(completed, transcript="did you see the match?"),
    )

    await handler._run_realtime_session()

    handler._safe_response_create.assert_not_called()
    assert not handler._name_gate.engaged()


def test_thats_all_begun_in_time_counts_however_long_it_takes_to_recognise() -> None:
    """What counts is that they began inside the window, as for any other sentence."""
    clock = Clock()
    gate = NameGate(ON, clock)
    gate.reply_started()
    gate.reply_finished()
    clock.now = 7.9
    gate.speech_started("a")
    clock.now = 12.0
    gate.speech_started("b")
    assert not gate.engaged()
    assert gate.ends_conversation("That's all.", "a")
    assert not gate.ends_conversation("That's all.", "b") and not gate.ends_conversation("That's all.")


@pytest.mark.asyncio
async def test_talk_that_is_not_for_the_robot_is_taken_out_of_the_conversation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Else the AI answers it later after all, at its next reply. What is for the robot stays."""
    completed = "conversation.item.input_audio_transcription.completed"
    handler = _name_mode_session(
        monkeypatch,
        _FakeEvent(completed, transcript="pass the salt please", item_id="i1"),
        _FakeEvent(completed, transcript="Reachy, what time is it?", item_id="i2"),
        _FakeEvent(completed, transcript="Reachy, that's all.", item_id="i3"),
    )
    handler._via_bridge = True
    left_out = []

    async def delete(item_id: str) -> None:
        left_out.append(item_id)

    leave_out = handler._leave_out

    async def watched(item_id: Any) -> None:
        handler.connection.conversation.item.delete = delete
        await leave_out(item_id)

    handler._leave_out = watched
    await handler._run_realtime_session()

    assert left_out == ["i1", "i3"]


def _greets(gate: NameGate) -> None:
    gate.speaks_first()
    gate.reply_started()
    gate.reply_finished()


def test_a_greeting_with_a_podcast_on_is_no_invitation_to_the_podcast() -> None:
    """With other talk going on, what it says by itself opens no window; saying the name does."""
    clock = Clock()
    gate = NameGate(ON, clock, speaking_until=lambda: 0.0)
    for clock.now in (10.0, 40.0):
        assert not gate.should_answer("and that is how they built the bridge")
    clock.now = 45.0
    gate.speaks_first()
    gate.reply_started()
    assert not gate.may_interrupt() and gate.may_just_talk() is False  # the podcast can't cut it off either
    gate.reply_finished()
    clock.now = 46.0
    assert not gate.should_answer("welcome back to the show")
    assert gate.should_answer("Reachy, good morning")
    gate.reply_started()
    gate.reply_finished()
    clock.now = 50.0
    assert gate.should_answer("and how are you?")  # an ordinary conversation again


def test_a_greeting_in_a_quiet_room_can_just_be_answered() -> None:
    """No other talk, one stray sentence, or talk of a while ago: the greeting opens the window as before."""
    for ignored in ((), (10.0,), (10.0, 20.0)):
        clock = Clock()
        gate = NameGate(ON, clock)
        for clock.now in ignored:
            gate.should_answer("hello")
        clock.now = 101.0 if len(ignored) == 2 else 15.0
        _greets(gate)
        assert gate.should_answer("good morning")


def test_a_greeting_during_a_conversation_changes_nothing() -> None:
    """Someone comes into view while it is talking with someone: they can go on without the name."""
    clock = Clock()
    gate = NameGate(ON, clock)
    gate.should_answer("one")
    gate.should_answer("two")
    assert gate.should_answer("Reachy, hello")
    gate.reply_started()
    gate.reply_finished()
    _greets(gate)
    assert gate.should_answer("and tomorrow?")


@pytest.mark.asyncio
async def test_only_what_it_says_by_itself_counts_as_speaking_first(monkeypatch: pytest.MonkeyPatch) -> None:
    """A greeting or reminder does; something put on its head, or text typed in Studio, doesn't."""
    handler = _name_mode_session(monkeypatch)
    handler.connection = SimpleNamespace(conversation=SimpleNamespace(item=SimpleNamespace(create=AsyncMock())))
    gate = handler._name_gate
    for text in ("one", "two"):
        gate.should_answer(text)
    await handler._inject_system_event("someone is here", speak=False, by_itself=True)
    assert not gate._needs_name  # it says nothing
    await handler._inject_system_event("someone is here", by_itself=True)
    assert gate._needs_name
    await handler._inject_system_event("a tag was put on your head")
    assert not gate._needs_name
    for text in ("one", "two"):
        gate.should_answer(text)
    gate.speaks_first()
    assert gate._needs_name
    await handler.say("tell a joke")
    assert not gate._needs_name
