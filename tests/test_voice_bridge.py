"""The built-in voice server, driven by the same realtime client the app uses."""

import io
import os
import json
import wave
import base64
import socket
import asyncio
from typing import Any
from pathlib import Path

import httpx
import numpy as np
import pytest
from openai import AsyncOpenAI

from reachy_mini_conversation_app import voice_bridge as vb


def _wav(rate: int, seconds: float) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.ones(int(rate * seconds)) * 1000).astype(np.int16).tobytes())
    return buf.getvalue()


class FakeServers:
    """Speech recognition, AI model and voice servers, as httpx sees them."""

    def __init__(self, replies: list[dict[str, Any]]) -> None:
        """Answer the AI model requests with *replies*, in order."""
        self.replies = replies
        self.requests: list[tuple[str, Any]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        """Play the server the request is for."""
        path = request.url.path
        if path.endswith("/audio/transcriptions"):
            self.requests.append(("stt", request.headers.get("authorization")))
            return httpx.Response(200, json={"text": "Hello Reachy, how are you?"})
        if path.endswith("/audio/speech"):
            body = json.loads(request.content)
            self.requests.append(("tts", body))
            return httpx.Response(200, content=_wav(24000, 0.5), headers={"content-type": "audio/wav"})
        if path.endswith("/chat/completions"):
            body = json.loads(request.content)
            self.requests.append(("llm", body))
            reply = self.replies.pop(0)
            lines = []
            for text in reply.get("text", []):
                lines.append({"choices": [{"delta": {"content": text}}]})
            for i, call in enumerate(reply.get("calls", [])):
                lines.append(
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": i,
                                            "id": f"call_{i}",
                                            "function": {"name": call[0], "arguments": call[1]},
                                        }
                                    ]
                                }
                            }
                        ]
                    }
                )
            sse = "".join(f"data: {json.dumps(x)}\n\n" for x in lines) + "data: [DONE]\n\n"
            return httpx.Response(200, content=sse.encode(), headers={"content-type": "text/event-stream"})
        return httpx.Response(404)


class LoudVAD:
    """Speech is anything louder than a whisper (the real one is Silero)."""

    def process(self, audio: Any, rate: int) -> bool:
        """Return whether this chunk is speech."""
        return bool(np.abs(audio).mean() > 500)

    def reset(self) -> None:
        """Nothing to reset."""


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _settings() -> vb.BridgeSettings:
    return vb.BridgeSettings(
        enabled=True,
        port=_free_port(),
        llm_url="http://ai.example/v1",
        llm_key="llm-key",
        llm_model="my-model",
        tts_url="http://voice.example/v1",
        tts_key="tts-key",
        tts_voice="am_fenrir",
    )


def _pcm(level: int, seconds: float) -> str:
    return base64.b64encode((np.ones(int(16000 * seconds)) * level).astype(np.int16).tobytes()).decode()


async def _events_until(conn: Any, kind: str, timeout: float = 10.0) -> list[Any]:
    seen = []

    async def collect() -> None:
        async for event in conn:
            seen.append(event)
            if event.type == kind:
                return

    await asyncio.wait_for(collect(), timeout)
    return seen


@pytest.mark.asyncio
async def test_a_spoken_turn_end_to_end() -> None:
    """Speech in, recognised, answered by the AI model, spoken in the chosen voice at the chosen speed."""
    servers = FakeServers([{"text": ["Howdy! I'm doing ", "just fine, thank you kindly. ", "And you?"]}])
    settings = _settings()
    bridge = vb.VoiceBridge(settings, vad_factory=LoudVAD, transport=httpx.MockTransport(servers.handler))
    await asyncio.to_thread(bridge.start)
    try:
        client = AsyncOpenAI(api_key="x", base_url="http://127.0.0.1/v1", websocket_base_url=settings.ws_url())
        async with client.realtime.connect(model="any") as conn:
            await conn.session.update(
                session={
                    "type": "realtime",
                    "instructions": "You are Reachy.",
                    "audio": {"output": {"voice": "am_fenrir", "speed": 1.3}},
                }
            )
            await conn.input_audio_buffer.append(audio=_pcm(0, 0.3))
            await conn.input_audio_buffer.append(audio=_pcm(3000, 1.0))
            await conn.input_audio_buffer.append(audio=_pcm(0, 0.5))
            events = await _events_until(conn, "response.done")
    finally:
        bridge.stop()

    kinds = [e.type for e in events]
    for expected in (
        "session.updated",
        "input_audio_buffer.speech_started",
        "input_audio_buffer.speech_stopped",
        "conversation.item.input_audio_transcription.completed",
        "response.created",
        "response.output_audio_transcript.delta",
        "response.output_audio.delta",
        "response.output_audio.done",
        "response.output_audio_transcript.done",
    ):
        assert expected in kinds, expected
    transcript = next(e for e in events if e.type == "conversation.item.input_audio_transcription.completed")
    assert transcript.transcript == "Hello Reachy, how are you?"
    spoken = next(e for e in events if e.type == "response.output_audio_transcript.done")
    assert "just fine" in spoken.transcript
    audio = b"".join(base64.b64decode(e.delta) for e in events if e.type == "response.output_audio.delta")
    assert len(audio) > 16000  # 16 kHz speech came back (resampled from the voice server's 24 kHz)
    llm = next(body for kind, body in servers.requests if kind == "llm")
    assert llm["model"] == "my-model" and llm["messages"][0] == {"role": "system", "content": "You are Reachy."}
    assert llm["messages"][-1] == {"role": "user", "content": "Hello Reachy, how are you?"}
    voices = [body for kind, body in servers.requests if kind == "tts"]
    assert voices and all(b["voice"] == "am_fenrir" and b["speed"] == 1.3 for b in voices)
    # Speech recognition used the AI server's key (no separate speech server was set).
    assert ("stt", "Bearer llm-key") in servers.requests


@pytest.mark.asyncio
async def test_tool_calls_round_trip() -> None:
    """A tool call reaches the app, and its result goes back to the AI model as a tool message."""
    sent: list[dict[str, Any]] = []

    async def send(event: dict[str, Any]) -> None:
        sent.append(event)

    servers = FakeServers([{"calls": [("play_emotion", '{"emotion": "cheerful"}')]}, {"text": ["All done."]}])
    async with httpx.AsyncClient(transport=httpx.MockTransport(servers.handler)) as client:
        session = vb.Session(send, vb.Backends(_settings(), client), LoudVAD)
        await session.start()
        await session.handle(
            {
                "type": "session.update",
                "session": {"tools": [{"type": "function", "name": "play_emotion", "parameters": {"type": "object"}}]},
            }
        )
        await session.handle(
            {
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Be happy"}]},
            }
        )
        await session.handle({"type": "response.create"})
        await session._response_task
        call = next(e for e in sent if e["type"] == "response.function_call_arguments.done")
        assert call["name"] == "play_emotion" and call["call_id"] == "call_0"
        await session.handle(
            {
                "type": "conversation.item.create",
                "item": {"type": "function_call_output", "call_id": "call_0", "output": '{"ok": true}'},
            }
        )
        await session.handle({"type": "response.create"})
        await session._response_task
        await session.close()
    second = [body for kind, body in servers.requests if kind == "llm"][1]
    assert second["tools"][0]["function"]["name"] == "play_emotion"
    roles = [m["role"] for m in second["messages"]]
    assert roles == ["user", "assistant", "tool"]
    assert second["messages"][1]["tool_calls"][0]["id"] == "call_0"


@pytest.mark.asyncio
async def test_talking_over_reachy_stops_the_reply() -> None:
    """New speech cancels the reply being made, and a second response.create while busy is refused."""
    sent: list[dict[str, Any]] = []

    async def send(event: dict[str, Any]) -> None:
        sent.append(event)

    class SlowLLM:
        async def chat(self, *_: Any) -> Any:
            yield {"text": "This is a long story that never ends"}
            await asyncio.sleep(30)

    session = vb.Session(send, vb.Backends(_settings()), LoudVAD)
    session.backends.chat = SlowLLM().chat  # type: ignore[method-assign]
    await session.start()
    await session.handle({"type": "response.create"})
    await asyncio.sleep(0.05)
    await session.handle({"type": "response.create"})
    assert sent[-1]["type"] == "error" and sent[-1]["error"]["code"] == "conversation_already_has_active_response"
    await session.handle({"type": "input_audio_buffer.append", "audio": _pcm(3000, 0.2)})
    done = [e for e in sent if e["type"] == "response.done"]
    assert done and done[-1]["response"]["status"] == "cancelled"
    await session.close()


def test_settings_keep_keys_private(tmp_path: Path) -> None:
    """Keys are stored only readable by the app, and never shown back."""
    s = vb.update_bridge_settings(tmp_path, {"enabled": True, "llm_url": "http://ai.example/v1", "llm_key": "secret"})
    assert s.llm_key == "secret"
    path = tmp_path / vb.SETTINGS_FILENAME
    if os.name == "posix":  # Windows has no owner-only file mode
        assert (path.stat().st_mode & 0o777) == 0o600
    public = vb.read_bridge_settings(tmp_path).public()
    assert "llm_key" not in public and public["keys_set"]["llm_key"] is True
    # Leaving a key out keeps it; the port is kept within range.
    s = vb.update_bridge_settings(tmp_path, {"tts_voice": "am_fenrir", "port": 80})
    assert s.llm_key == "secret" and s.port == vb.DEFAULT_PORT


def test_text_for_the_voice() -> None:
    """Markdown, emoji and [stage directions] are not read aloud; sentences split for a quick first word."""
    assert vb.speakable("**Howdy** [cheerful] partner! 🤠") == "Howdy partner!"
    parts, rest = vb.split_sentences("Well, hello there friend. How are you doing tod", final=False)
    assert parts == ["Well, hello there friend."] and rest == "How are you doing tod"


@pytest.mark.asyncio
async def test_a_voice_the_server_lacks_gives_way_to_the_chosen_voice() -> None:
    """A personality's stock voice ("Aiden") that the voice server doesn't have falls back, once and for all."""
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        voice = json.loads(request.content)["voice"]
        asked.append(voice)
        if voice == "Aiden":
            return httpx.Response(
                400, json={"detail": {"error": "validation_error", "message": "Voice 'Aiden' not found."}}
            )
        return httpx.Response(200, content=_wav(24000, 0.2))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backends = vb.Backends(_settings(), client)
        assert (await backends.speak("Howdy.", "Aiden", 1.0)).size > 0
        assert (await backends.speak("Again.", "Aiden", 1.0)).size > 0
    assert asked == ["Aiden", "am_fenrir", "am_fenrir"]


@pytest.mark.asyncio
async def test_speech_recognition_gets_the_name_as_a_spelling_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    """The robot's name goes to speech recognition as a prompt, so it is spelled right."""
    monkeypatch.setenv("REACHY_MINI_NAME", "Gemma")
    sent: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request.content)
        return httpx.Response(200, json={"text": "Gemma, hi"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backends = vb.Backends(_settings(), client)
        assert await backends.transcribe(np.zeros(16000, dtype=np.int16), None, vb._name_hint()) == "Gemma, hi"
    assert b'name="prompt"' in sent[0] and b"Gemma." in sent[0]


@pytest.mark.asyncio
async def test_reachy_does_not_hear_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    """While Reachy's voice plays, the microphone picking it up isn't taken for someone talking."""
    sent: list[dict[str, Any]] = []

    async def send(event: dict[str, Any]) -> None:
        sent.append(event)

    session = vb.Session(send, vb.Backends(_settings()), LoudVAD)
    clock = [100.0]
    monkeypatch.setattr(vb.time, "monotonic", lambda: clock[0])
    session._playing_until = 103.0  # Reachy is speaking for three more seconds
    await session.handle({"type": "input_audio_buffer.append", "audio": _pcm(3000, 0.2)})
    assert not [e for e in sent if e["type"] == "input_audio_buffer.speech_started"]
    clock[0] = 104.0  # it finished: someone talking now is heard
    await session.handle({"type": "input_audio_buffer.append", "audio": _pcm(3000, 0.2)})
    assert [e for e in sent if e["type"] == "input_audio_buffer.speech_started"]


def test_the_ai_is_told_its_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """With a name of its own (name mode), the AI model knows it: it isn't "Reachy" to the people around it."""

    async def send(_e: dict[str, Any]) -> None:
        pass

    monkeypatch.setenv("REACHY_MINI_NAME", "Gemma")
    session = vb.Session(send, vb.Backends(_settings()), LoudVAD)
    session.instructions = "You are a friendly robot."
    assert "Your name is Gemma" in session._messages({})[0]["content"]
    monkeypatch.delenv("REACHY_MINI_NAME")
    assert "Your name is" not in session._messages({})[0]["content"]


@pytest.mark.asyncio
async def test_the_ai_answers_without_thinking_first() -> None:
    """Thinking first keeps Reachy quiet for seconds: it is turned off, and dropped for a server that refuses it."""
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if "chat_template_kwargs" in body and len(bodies) == 1:
            return httpx.Response(400, json={"error": "unknown field chat_template_kwargs"})
        sse = 'data: {"choices": [{"delta": {"content": "Hi."}}]}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, content=sse.encode(), headers={"content-type": "text/event-stream"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backends = vb.Backends(_settings(), client)
        first = [p async for p in backends.chat([{"role": "user", "content": "hi"}], [])]
        again = [p async for p in backends.chat([{"role": "user", "content": "hi"}], [])]
    assert first == again == [{"text": "Hi."}]
    assert bodies[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert all("chat_template_kwargs" not in b for b in bodies[1:])


def test_what_was_heard_can_be_kept_to_check_the_mic(tmp_path: Path) -> None:
    """Off by default; on, the last few things heard are kept as sound files with their loudness."""
    assert vb.BridgeSettings().save_heard is False
    loud = (np.sin(np.linspace(0, 2000, 16000)) * 16000).astype(np.int16)  # about -6 dB peak
    for i in range(vb.HEARD_KEEP + 3):
        vb.save_heard(tmp_path, loud, "Hello Gemma", f"20261218-1200{i:02d}")
    assert len(list(tmp_path.glob("*.wav"))) == vb.HEARD_KEEP
    entry = json.loads((tmp_path / "heard.jsonl").read_text().splitlines()[-1])
    assert entry["text"] == "Hello Gemma" and entry["seconds"] == 1.0
    assert -8 < entry["peak_db"] < -4 and entry["average_db"] < entry["peak_db"]


def test_recordings_older_than_a_day_are_deleted(tmp_path: Path) -> None:
    """Recordings are for checking the mic: none is kept past 24 hours, and their notes go with them."""
    import os
    import time

    pcm = np.zeros(1600, dtype=np.int16)
    vb.save_heard(tmp_path, pcm, "old one", "20261201-100000-aaaa")
    two_days = time.time() - 48 * 3600
    os.utime(tmp_path / "20261201-100000-aaaa.wav", (two_days, two_days))
    vb.save_heard(tmp_path, pcm, "new one", "20261221-100000-bbbb")
    assert [p.name for p in tmp_path.glob("*.wav")] == ["20261221-100000-bbbb.wav"]
    assert "old one" not in (tmp_path / "heard.jsonl").read_text()


@pytest.mark.asyncio
async def test_a_book_is_read_word_for_word() -> None:
    """The text goes straight to the voice: the AI isn't asked, and doesn't find it in the conversation."""
    servers = FakeServers([])
    settings = _settings()
    bridge = vb.VoiceBridge(settings, vad_factory=LoudVAD, transport=httpx.MockTransport(servers.handler))
    await asyncio.to_thread(bridge.start)
    text = 'He read [the note] *twice*.\nThen he said: "It is signed by nobody at all."'
    try:
        api = AsyncOpenAI(api_key="x", base_url="http://127.0.0.1/v1", websocket_base_url=settings.ws_url())
        async with api.realtime.connect(model="m") as conn:
            await conn.response.create(response={"metadata": {vb.READ_ALOUD: text}})
            events = await _events_until(conn, "response.done")
    finally:
        bridge.stop()
    said = [body["input"] for kind, body in servers.requests if kind == "tts"]
    assert " ".join(said) == " ".join(text.split())
    assert not [kind for kind, _body in servers.requests if kind == "llm"]
    assert any(e.type == "response.output_audio.delta" for e in events)
    assert events[-1].response.status == "completed"


@pytest.mark.asyncio
async def test_talk_the_app_takes_out_never_reaches_the_ai() -> None:
    """The app may take a sentence out as soon as it hears of it; the AI then never sees it."""
    servers = FakeServers([{"text": ["Hi."]}])
    async with httpx.AsyncClient(transport=httpx.MockTransport(servers.handler)) as client:

        async def send(event: dict[str, Any]) -> None:
            if event["type"].endswith("input_audio_transcription.completed"):
                await session.handle({"type": "conversation.item.delete", "item_id": event["item_id"]})
                done.set()

        done = asyncio.Event()
        session = vb.Session(send, vb.Backends(_settings(), client), LoudVAD)
        session.create_response = False
        await session.start()
        await session._turns.put(("item-1", np.zeros(16000, dtype=np.int16)))
        await asyncio.wait_for(done.wait(), 5)
        await asyncio.sleep(0)
        assert session.items == []
        await session.close()


PICTURE = {
    "role": "user",
    "content": [
        {"type": "text", "text": "what is this"},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}},
    ],
}
CAMERA = {"type": "function", "function": {"name": "camera", "description": "", "parameters": {}}}
WAVE = {"type": "function", "function": {"name": "wave", "description": "", "parameters": {}}}


async def _ask_with_pictures(error: str, status: int, turns: int = 2) -> tuple[list[Any], list[dict[str, Any]]]:
    """Talk to an AI server that answers *error* whenever a message has a picture."""
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if any(isinstance(m["content"], list) for m in body["messages"]):
            return httpx.Response(status, json={"detail": error})
        sse = 'data: {"choices": [{"delta": {"content": "Hi."}}]}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, content=sse.encode(), headers={"content-type": "text/event-stream"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backends = vb.Backends(_settings(), client)
        messages = [{"role": "system", "content": "Be nice."}, PICTURE]
        answers = [[p async for p in backends.chat(messages, [CAMERA, WAVE])] for _ in range(turns)]
    return answers, bodies


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        "Multimodal data provided, but model does not support multimodal requests.",
        "expected string or bytes-like object, got 'list'",
    ],
)
async def test_a_model_that_cannot_see_still_answers(error: str) -> None:
    """It is asked again without the picture, and from then on gets no pictures and no camera."""
    answers, bodies = await _ask_with_pictures(error, 400)
    assert answers == [[{"text": "Hi."}]] * 2
    assert len(bodies) == 3  # refused, asked again in words, then in words at once
    assert "what is this" in bodies[1]["messages"][1]["content"]
    assert vb.CANT_SEE in bodies[2]["messages"][0]["content"]
    assert [t["function"]["name"] for t in bodies[2]["tools"]] == ["wave"]


@pytest.mark.asyncio
async def test_a_passing_picture_error_is_not_remembered() -> None:
    """The answer comes without the picture, but the next picture is tried again."""
    answers, bodies = await _ask_with_pictures("Internal error", 500)
    assert answers == [[{"text": "Hi."}]] * 2
    assert len(bodies) == 4
    assert "camera" in [t["function"]["name"] for t in bodies[3]["tools"]]


@pytest.mark.asyncio
async def test_a_wrong_key_is_still_an_error() -> None:
    """Leaving the picture out doesn't help there: say what is wrong."""
    with pytest.raises(vb.BridgeError, match="check the API key"):
        await _ask_with_pictures("no", 401, turns=1)


@pytest.mark.asyncio
async def test_a_thank_you_made_up_from_noise_is_dropped() -> None:
    """A noise that recognition writes as "Thank you." reaches neither the app nor the AI."""
    servers = FakeServers([])
    settings = _settings()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/audio/transcriptions"):
            return httpx.Response(200, json={"text": " Thank you."})
        return servers.handler(request)

    bridge = vb.VoiceBridge(settings, vad_factory=LoudVAD, transport=httpx.MockTransport(handler))
    await asyncio.to_thread(bridge.start)
    try:
        client = AsyncOpenAI(api_key="x", base_url="http://127.0.0.1/v1", websocket_base_url=settings.ws_url())
        async with client.realtime.connect(model="any") as conn:
            await conn.input_audio_buffer.append(audio=_pcm(0, 0.3))
            await conn.input_audio_buffer.append(audio=_pcm(3000, 1.0))
            await conn.input_audio_buffer.append(audio=_pcm(0, 0.5))
            events = await _events_until(conn, "conversation.item.input_audio_transcription.completed")
    finally:
        bridge.stop()
    assert events[-1].transcript == ""
    assert not [kind for kind, _body in servers.requests if kind == "llm"]
