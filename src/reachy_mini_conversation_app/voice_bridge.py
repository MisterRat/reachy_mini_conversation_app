"""Voice bridge: Reachy's own realtime voice server, running inside the app on the robot.

The conversation app talks to a "realtime" voice server over one websocket: it
streams the microphone in and gets the spoken reply back. Instead of a separate
server, the bridge does that job here and hands each step to the user's own
servers, which speak plain OpenAI-compatible HTTP:

    microphone --> speech detection (Silero, on the robot)
               --> speech recognition  (POST {stt}/audio/transcriptions)
               --> AI model + tools    (POST {llm}/chat/completions, streamed)
               --> voice               (POST {tts}/audio/speech, with speed)
               --> speaker

It implements the part of the realtime protocol this app uses (see
huggingface_realtime.py): session.update, input_audio_buffer.append/commit/clear,
conversation.item.create (text, images, tool results), response.create/cancel,
and the events the app reads back. Nothing here contacts anything but the
addresses the user configured.
"""

from __future__ import annotations
import io
import os
import re
import json
import time
import uuid
import wave
import base64
import asyncio
import logging
import threading
from typing import Any
from pathlib import Path
from dataclasses import asdict, fields, replace, dataclass
from collections.abc import AsyncIterator

import httpx
import numpy as np
from numpy.typing import NDArray


logger = logging.getLogger(__name__)

SETTINGS_FILENAME = "voice_bridge.json"
DEFAULT_PORT = 8770
SAMPLE_RATE = 16000  # what the app sends and plays
AUDIO_CHUNK_SAMPLES = 3200  # 200 ms per output_audio.delta
PRE_ROLL_SAMPLES = 8000  # 500 ms of audio kept from before speech was detected (the first syllable)
MIN_UTTERANCE_SAMPLES = 4800  # shorter sounds are not sent for recognition
MAX_UTTERANCE_SAMPLES = SAMPLE_RATE * 30
MAX_HISTORY_ITEMS = 60
MAX_IMAGES = 2
LEAD_SILENCE_S = 0.25  # before a reply's first word, while the speaker starts
TAIL_SILENCE_S = 0.3  # after its last word
PLAYBACK_DELAY_S = 0.3  # from sending audio to it coming out of the speaker
ECHO_TAIL_S = 0.6  # the room's echo after Reachy stops
HTTP_TIMEOUT = httpx.Timeout(120.0, connect=10.0)

# In a response.create's metadata: say this text word for word, without the AI (books.py).
READ_ALOUD = "read_aloud"

# Realtime voice names some clients send by default, mapped to similar Kokoro voices.
_VOICE_ALIASES = {
    "alloy": "af_alloy",
    "nova": "af_nova",
    "shimmer": "af_sky",
    "coral": "af_heart",
    "sage": "af_sarah",
    "echo": "am_echo",
    "ash": "am_adam",
    "ballad": "bm_fable",
    "verse": "am_michael",
    "marin": "af_bella",
    "cedar": "bm_george",
}


# ---------------------------------------------------------------- settings


@dataclass
class BridgeSettings:
    """Where the bridge finds the user's servers. Empty speech/voice URLs use the AI model's server."""

    enabled: bool = False
    port: int = DEFAULT_PORT
    llm_url: str = ""
    llm_key: str = ""
    llm_model: str = ""
    stt_url: str = ""
    stt_key: str = ""
    stt_model: str = "whisper-1"
    tts_url: str = ""
    tts_key: str = ""
    tts_model: str = "kokoro"
    tts_voice: str = ""
    # Keep the last few things heard as sound files (to check how the robot's mic sounds).
    save_heard: bool = False
    heard_dir: str = ""  # set when the bridge starts: <app settings>/heard

    def public(self) -> dict[str, Any]:
        """Return the settings without the keys, plus which keys are set."""
        out = {k: v for k, v in asdict(self).items() if not k.endswith("_key")}
        out["keys_set"] = {k: bool(getattr(self, k)) for k in ("llm_key", "stt_key", "tts_key")}
        return out

    def ws_url(self) -> str:
        """Return the address the app's realtime client connects to."""
        return f"ws://127.0.0.1:{self.port}/v1"

    def endpoint(self, part: str) -> tuple[str, str]:
        """Return (base URL, key) for "llm", "stt" or "tts"; speech and voice fall back to the AI server."""
        url = (getattr(self, f"{part}_url") or "").strip().rstrip("/")
        key = getattr(self, f"{part}_key") or ""
        if not url and part != "llm":
            url, key = self.llm_url.strip().rstrip("/"), key or self.llm_key
        return url, key


def settings_path(instance_path: str | Path | None) -> Path | None:
    """Return the bridge's settings file in the app's instance folder."""
    return None if instance_path is None else Path(instance_path) / SETTINGS_FILENAME


def read_bridge_settings(instance_path: str | Path | None) -> BridgeSettings:
    """Read the bridge settings, ignoring anything unreadable."""
    path = settings_path(instance_path)
    if path is None or not path.exists():
        return BridgeSettings()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("Ignoring unreadable voice bridge settings %s: %s", path, exc)
        return BridgeSettings()
    return _settings_from(payload if isinstance(payload, dict) else {}, BridgeSettings())


def _settings_from(payload: dict[str, Any], base: BridgeSettings) -> BridgeSettings:
    values = asdict(base)
    for f in fields(BridgeSettings):
        if f.name not in payload or payload[f.name] is None:
            continue
        value = payload[f.name]
        if f.name == "enabled":
            values[f.name] = bool(value)
        elif f.name == "port":
            try:
                port = int(value)
            except (TypeError, ValueError):
                continue
            if 1024 <= port <= 65535:
                values[f.name] = port
        elif isinstance(value, str):
            values[f.name] = value.strip()
    return BridgeSettings(**values)


def update_bridge_settings(instance_path: str | Path | None, changes: dict[str, Any]) -> BridgeSettings:
    """Merge *changes* into the stored settings (a key left out or None is kept) and save them."""
    merged = _settings_from(changes, read_bridge_settings(instance_path))
    path = settings_path(instance_path)
    if path is not None:
        temporary = path.with_suffix(".tmp")
        # The file holds API keys: only the app's user may read it.
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(merged), indent=2, sort_keys=True) + "\n")
        temporary.replace(path)
    return merged


# ---------------------------------------------------------------- audio helpers


HEARD_KEEP = 10  # sound files kept
HEARD_KEEP_S = 24 * 3600  # and none older than a day


def level_db(pcm: NDArray[np.int16]) -> tuple[float, float]:
    """Return (average, peak) loudness in dB below full scale; 0 dB is the loudest the mic can record."""
    if pcm.size == 0:
        return (-120.0, -120.0)
    x = pcm.astype(np.float64) / 32768.0
    rms = float(np.sqrt(np.mean(x * x)))
    peak = float(np.max(np.abs(x)))
    return (round(20 * np.log10(max(rms, 1e-6)), 1), round(20 * np.log10(max(peak, 1e-6)), 1))


def save_heard(folder: Path, pcm: NDArray[np.int16], text: str, stamp: str) -> Path:
    """Save one thing heard as <stamp>.wav, note it in heard.jsonl, and keep only the last few."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stamp}.wav"
    path.write_bytes(pcm_to_wav(pcm))
    average, peak = level_db(pcm)
    entry = {
        "file": path.name,
        "text": text,
        "seconds": round(pcm.size / SAMPLE_RATE, 2),
        "average_db": average,
        "peak_db": peak,
    }
    with (folder / "heard.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    for old in sorted(folder.glob("*.wav"))[:-HEARD_KEEP]:
        old.unlink(missing_ok=True)
    prune_heard(folder)
    return path


def prune_heard(folder: Path, now: float | None = None) -> None:
    """Delete recordings (and their notes) older than 24 hours: they are for checking the mic, not keeping."""
    cutoff = (time.time() if now is None else now) - HEARD_KEEP_S
    for wav in folder.glob("*.wav"):
        try:
            if wav.stat().st_mtime < cutoff:
                wav.unlink()
        except OSError:
            pass
    index = folder / "heard.jsonl"
    if index.is_file():
        names = {p.name for p in folder.glob("*.wav")}
        kept = [
            line for line in index.read_text(encoding="utf-8").splitlines() if any(f'"{n}"' in line for n in names)
        ]
        index.write_text("".join(f"{line}\n" for line in kept), encoding="utf-8")


def pcm_to_wav(pcm: NDArray[np.int16], rate: int = SAMPLE_RATE) -> bytes:
    """Mono 16-bit PCM as a WAV file."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.astype(np.int16).tobytes())
    return buffer.getvalue()


def wav_to_pcm16k(data: bytes) -> NDArray[np.int16]:
    """Decode a WAV file (any rate, mono or stereo, 16-bit) to 16 kHz mono PCM."""
    with wave.open(io.BytesIO(data), "rb") as w:
        rate, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        frames = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError(f"the voice server sent {8 * width}-bit audio; 16-bit WAV is needed")
    audio = np.frombuffer(frames, dtype=np.int16)
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1).astype(np.int16)
    return resample(audio, rate, SAMPLE_RATE)


def resample(audio: NDArray[np.int16], src: int, dst: int) -> NDArray[np.int16]:
    """Linear resampling, good enough for speech."""
    if src == dst or audio.size == 0:
        return audio.astype(np.int16)
    n = max(1, int(round(audio.size * dst / src)))
    x_new = np.linspace(0, audio.size - 1, n)
    return np.interp(x_new, np.arange(audio.size), audio.astype(np.float32)).astype(np.int16)


# ---------------------------------------------------------------- text helpers

_SENTENCE_END = re.compile(r"(?<=[.!?…])[\"')\]]*\s+|\n+")
_MARKDOWN = re.compile(r"[*_`#>]+|\[([^\]]*)\]\([^)]*\)")
_EMOJI = re.compile("[\U0001f300-\U0001faff\u2600-\u27bf\ufe0f]")
_TAG = re.compile(r"\[[^\]\n]{1,40}\]")


def speakable(text: str) -> str:
    """Text as it should be read aloud: no Markdown, emoji or [stage directions]."""
    text = _MARKDOWN.sub(lambda m: m.group(1) or "", text)
    text = _TAG.sub("", _EMOJI.sub("", text))
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(buffer: str, final: bool) -> tuple[list[str], str]:
    """Split off complete sentences from *buffer*; the rest waits for more text unless *final*."""
    parts: list[str] = []
    start = 0
    for m in _SENTENCE_END.finditer(buffer):
        piece = buffer[start : m.end()].strip()
        # Very short pieces ("Hi.") wait to be read with the next sentence, for a smoother voice.
        if len(piece) >= 12 or (parts and piece):
            parts.append(piece)
            start = m.end()
    rest = buffer[start:]
    if final and rest.strip():
        parts.append(rest.strip())
        rest = ""
    return parts, rest


# ---------------------------------------------------------------- AI models that can't see

# What takes a picture's place for a model that takes none.
NO_PICTURE = (
    "[A picture was here, but this AI model can't see pictures. If it matters, say that you can't see "
    "right now; never guess what was in it.]"
)
CANT_SEE = (
    "Right now you can't see: there is no camera tool, and no pictures reach you. If someone asks what "
    "you see, say that you can't see at the moment. Never guess."
)
CAMERA_TOOL = "camera"

_ABOUT_PICTURES = re.compile(r"multi-?modal|image|vision|picture", re.I)
_REFUSED = re.compile(
    r"(not|n't|no|un)[ -]?(currently )?(support|accept|allow|a (multimodal|vision))"
    r"|only (supports? |accepts? )?text|text[- ]only|no endpoints found"
    r"|at most 0 image|mmproj|not a (multimodal|vision)",
    re.I,
)


def refuses_pictures(text: str) -> bool:
    """Whether a server's error says that the model takes no pictures (not that one picture was wrong)."""
    if re.search(r"(expected|must be|should be|valid) (a )?(str|string)\b", text, re.I) and "list" in text.lower():
        return True  # a message with a picture is a list of parts; this one only knows plain text
    if re.search(r"format|too large|too big|size|resolution|decode|download|url", text, re.I) and not re.search(
        r"multi-?modal|model|mmproj|endpoints", text, re.I
    ):
        return False
    return bool(_ABOUT_PICTURES.search(text) and _REFUSED.search(text))


def _has_pictures(messages: list[dict[str, Any]]) -> bool:
    return any(isinstance(m.get("content"), list) for m in messages)


def _without_pictures(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the same conversation in words only."""
    out = []
    for m in messages:
        if isinstance(m.get("content"), list):
            words = [str(p.get("text") or "") for p in m["content"] if p.get("type") == "text"]
            m = {**m, "content": "\n".join([w for w in words if w] + [NO_PICTURE])}
        out.append(m)
    return out


# ---------------------------------------------------------------- the user's servers


class Backends:
    """HTTP calls to the user's speech recognition, AI model and voice servers."""

    def __init__(self, settings: BridgeSettings, client: httpx.AsyncClient | None = None) -> None:
        """Use *settings*; *client* is for tests."""
        self.settings = settings
        self.client = client or httpx.AsyncClient(timeout=HTTP_TIMEOUT, follow_redirects=True)
        self._refused_voices: set[str] = set()
        self._thinking_unsupported = False
        self._text_only: set[tuple[str, str]] = set()  # (server, model) that took no pictures; until a restart

    @staticmethod
    def _headers(key: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {key}"} if key else {}

    async def transcribe(self, pcm: NDArray[np.int16], language: str | None, hint: str = "") -> str:
        """Speech to text; *hint* (e.g. the robot's name) helps the recogniser spell it."""
        url, key = self.settings.endpoint("stt")
        if not url:
            raise BridgeError("No speech recognition server is set up.")
        data = {"model": self.settings.stt_model or "whisper-1"}
        if language and language != "auto":
            data["language"] = language
        if hint:
            data["prompt"] = hint
        r = await self.client.post(
            f"{url}/audio/transcriptions",
            headers=self._headers(key),
            data=data,
            files={"file": ("speech.wav", pcm_to_wav(pcm), "audio/wav")},
        )
        _raise_for(r, "Speech recognition")
        try:
            return str(r.json().get("text") or "").strip()
        except ValueError:
            return r.text.strip()

    async def speak(self, text: str, voice: str, speed: float) -> NDArray[np.int16]:
        """Text to 16 kHz speech. A voice the server refuses gives way to the bridge's own voice."""
        url, key = self.settings.endpoint("tts")
        if not url:
            raise BridgeError("No voice server is set up.")
        fallback = self.settings.tts_voice or "af_heart"
        if voice in self._refused_voices:
            voice = fallback
        payload: dict[str, Any] = {
            "model": self.settings.tts_model or "kokoro",
            "input": text,
            "voice": voice,
            "response_format": "wav",
        }
        if abs(speed - 1.0) >= 0.01:
            payload["speed"] = speed
        r = await self.client.post(f"{url}/audio/speech", headers=self._headers(key), json=payload)
        if r.status_code in (400, 404, 422) and voice != fallback and "voice" in r.text.lower():
            # A personality's stock voice name ("Aiden") the user's voice server doesn't have.
            logger.warning("The voice server has no voice %r; using %r instead", voice, fallback)
            self._refused_voices.add(voice)
            payload["voice"] = fallback
            r = await self.client.post(f"{url}/audio/speech", headers=self._headers(key), json=payload)
        _raise_for(r, "The voice server")
        return wav_to_pcm16k(r.content)

    async def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        """Stream the AI model's answer: {"text": ...} pieces, then {"tool_calls": [...]} if it called tools."""
        url, key = self.settings.endpoint("llm")
        if not url:
            raise BridgeError("No AI model server is set up.")
        model = (url, self.settings.llm_model)
        if model in self._text_only:
            messages = _without_pictures(messages)
            if messages and messages[0]["role"] == "system":
                messages = [{**messages[0], "content": f"{messages[0]['content']}\n\n{CANT_SEE}"}, *messages[1:]]
            else:
                messages = [{"role": "system", "content": CANT_SEE}, *messages]
            tools = [t for t in tools if (t.get("function") or {}).get("name") != CAMERA_TOOL]
        body: dict[str, Any] = {"model": self.settings.llm_model, "messages": messages, "stream": True}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if not self._thinking_unsupported:
            # A model that thinks before it answers keeps Reachy quiet for seconds (8 s
            # measured): a spoken conversation answers straight away.
            body["chat_template_kwargs"] = {"enable_thinking": False}
        calls: dict[int, dict[str, Any]] = {}
        async with self.client.stream("POST", f"{url}/chat/completions", headers=self._headers(key), json=body) as r:
            if r.status_code >= 400:
                text = (await r.aread()).decode("utf-8", "replace")
                if "chat_template_kwargs" in body and r.status_code in (400, 422) and "chat_template" in text:
                    # A server that refuses the setting: ask again without it, and stop sending it.
                    logger.info("The AI server doesn't take chat_template_kwargs; not sending it again")
                    self._thinking_unsupported = True
                    async for piece in self.chat(messages, tools):
                        yield piece
                    return
                if r.status_code not in (401, 403, 404, 429) and _has_pictures(messages):
                    # Ask again in words only. Remember it only when the server says that the model
                    # can't see, and only once it did answer without the picture.
                    logger.info("The AI server failed on a picture (HTTP %s); asking without it", r.status_code)
                    async for piece in self.chat(_without_pictures(messages), tools):
                        yield piece
                    if refuses_pictures(text):
                        logger.info("The AI model takes no pictures; not sending it any from now on")
                        self._text_only.add(model)
                    return
                _raise_for(r, "The AI model")
            if "text/event-stream" not in r.headers.get("content-type", ""):
                # A server that ignores "stream" and answers in one piece.
                data = json.loads(await r.aread())
                message = (data.get("choices") or [{}])[0].get("message") or {}
                if message.get("content"):
                    yield {"text": message["content"]}
                if message.get("tool_calls"):
                    yield {"tool_calls": message["tool_calls"]}
                return
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if not payload or payload == "[DONE]":
                    continue
                try:
                    chunk = json.loads(payload)
                except ValueError:
                    continue
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if delta.get("content"):
                        yield {"text": delta["content"]}
                    for tc in delta.get("tool_calls") or []:
                        slot = calls.setdefault(
                            int(tc.get("index", len(calls))), {"id": "", "name": "", "arguments": ""}
                        )
                        slot["id"] = tc.get("id") or slot["id"]
                        fn = tc.get("function") or {}
                        slot["name"] += fn.get("name") or ""
                        slot["arguments"] += fn.get("arguments") or ""
        if calls:
            yield {
                "tool_calls": [
                    {
                        "id": c["id"] or f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {"name": c["name"], "arguments": c["arguments"] or "{}"},
                    }
                    for _, c in sorted(calls.items())
                ]
            }


class BridgeError(RuntimeError):
    """A problem with one of the user's servers, worded for the user."""


def _raise_for(r: httpx.Response, what: str) -> None:
    if r.status_code < 400:
        return
    hint = " (check the API key)" if r.status_code in (401, 403) else ""
    raise BridgeError(f"{what} answered HTTP {r.status_code}{hint}: {r.text[:200]}")


# ---------------------------------------------------------------- one conversation


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:20]}"


class Session:
    """One realtime connection: the app's side of the conversation."""

    def __init__(self, send: Any, backends: Backends, vad_factory: Any) -> None:
        """*send* is an async callable taking one event dict; *vad_factory* makes a speech detector."""
        self._send = send
        self.backends = backends
        self._vad_factory = vad_factory
        self._vad: Any = None
        self.instructions = ""
        self.tools: list[dict[str, Any]] = []
        self.voice = ""
        self.speed = 1.0
        self.language: str | None = None
        self.create_response = True
        self.interrupt_response = True
        self.items: list[dict[str, Any]] = []
        self._audio: list[NDArray[np.int16]] = []
        self._pre_roll = np.empty(0, dtype=np.int16)
        self._speaking = False
        self._audio_ms = 0
        self._speech_item: str | None = None
        self._turns: asyncio.Queue[tuple[str, NDArray[np.int16]]] = asyncio.Queue()
        self._turn_task: asyncio.Task[None] | None = None
        self._response_task: asyncio.Task[None] | None = None
        self._response_id: str | None = None
        # Until when Reachy's own voice is coming out of its speaker (monotonic seconds).
        self._playing_until = 0.0

    async def send(self, event: dict[str, Any]) -> None:
        """Send one server event."""
        event.setdefault("event_id", _new_id("event"))
        await self._send(event)

    async def error(self, message: str, code: str = "bridge_error", kind: str = "server_error") -> None:
        """Report a problem to the app (it shows it in the transcript)."""
        await self.send({"type": "error", "error": {"type": kind, "code": code, "message": message}})

    def _session_json(self) -> dict[str, Any]:
        return {
            "type": "realtime",
            "id": "sess_bridge",
            "object": "realtime.session",
            "instructions": self.instructions,
            "audio": {"output": {"voice": self.voice, "speed": self.speed}},
        }

    async def start(self) -> None:
        """Greet the client and start the turn worker."""
        self._turn_task = asyncio.create_task(self._turn_worker(), name="bridge-turns")
        await self.send({"type": "session.created", "session": self._session_json()})

    async def close(self) -> None:
        """Stop everything this connection started."""
        for task in (self._response_task, self._turn_task):
            if task is not None and not task.done():
                task.cancel()
        for task in (self._response_task, self._turn_task):
            if task is not None:
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass

    # ---------------------------------------------------------- client events

    async def handle(self, event: dict[str, Any]) -> None:
        """Act on one client event."""
        kind = event.get("type")
        if kind == "session.update":
            self._update_session(event.get("session") or {})
            await self.send({"type": "session.updated", "session": self._session_json()})
        elif kind == "input_audio_buffer.append":
            await self._on_audio(event.get("audio") or "")
        elif kind == "input_audio_buffer.commit":
            await self._end_utterance(forced=True)
        elif kind == "input_audio_buffer.clear":
            self._audio, self._speaking = [], False
        elif kind == "conversation.item.create":
            item = dict(event.get("item") or {})
            item.setdefault("id", _new_id("item"))
            self._add_item(item)
        elif kind == "conversation.item.delete":
            self.items = [i for i in self.items if i.get("id") != event.get("item_id")]
        elif kind == "response.create":
            if self._response_task is not None and not self._response_task.done():
                await self.error(
                    "A response is already being made.",
                    "conversation_already_has_active_response",
                    "invalid_request_error",
                )
                return
            self._start_response(event.get("response") or {})
        elif kind == "response.cancel":
            await self.cancel_response()
        # Other events (item truncate, output buffer clears) need nothing from the bridge.

    def _update_session(self, session: dict[str, Any]) -> None:
        if isinstance(session.get("instructions"), str):
            self.instructions = session["instructions"]
        if isinstance(session.get("tools"), list):
            self.tools = session["tools"]
        audio = session.get("audio") or {}
        output = audio.get("output") or {}
        if output.get("voice"):
            self.voice = str(output["voice"])
        if isinstance(output.get("speed"), (int, float)) and not isinstance(output.get("speed"), bool):
            self.speed = min(2.0, max(0.5, float(output["speed"])))
        audio_in = audio.get("input") or {}
        transcription = audio_in.get("transcription") or {}
        if "language" in transcription:
            self.language = transcription.get("language") or None
        turn = audio_in.get("turn_detection")
        if isinstance(turn, dict):
            self.create_response = turn.get("create_response", True) is not False
            self.interrupt_response = turn.get("interrupt_response", True) is not False

    def _add_item(self, item: dict[str, Any]) -> None:
        self.items.append(item)
        if len(self.items) > MAX_HISTORY_ITEMS:
            # Keep the start of a tool exchange together with its result.
            del self.items[: len(self.items) - MAX_HISTORY_ITEMS]
            while self.items and self.items[0].get("type") == "function_call_output":
                del self.items[0]

    # ---------------------------------------------------------- listening

    async def _on_audio(self, b64: str) -> None:
        try:
            pcm = np.frombuffer(base64.b64decode(b64), dtype=np.int16)
        except (ValueError, TypeError):
            return
        if pcm.size == 0:
            return
        self._audio_ms += int(pcm.size * 1000 / SAMPLE_RATE)
        if not self._speaking and time.monotonic() < self._playing_until + ECHO_TAIL_S:
            # Reachy is talking: its microphone hears its own voice, which must not count as
            # someone talking (it would stop Reachy mid-sentence). Listening resumes after it.
            self._pre_roll = np.empty(0, dtype=np.int16)
            return
        if self._vad is None:
            self._vad = self._vad_factory()
        speaking = bool(self._vad.process(pcm, SAMPLE_RATE))
        if speaking and not self._speaking:
            self._speaking = True
            self._speech_item = _new_id("item")
            self._audio = [self._pre_roll, pcm]
            await self.send(
                {
                    "type": "input_audio_buffer.speech_started",
                    "audio_start_ms": self._audio_ms,
                    "item_id": self._speech_item,
                }
            )
            if self.interrupt_response and self.create_response:
                await self.cancel_response()
        elif self._speaking:
            self._audio.append(pcm)
            if not speaking or sum(a.size for a in self._audio) >= MAX_UTTERANCE_SAMPLES:
                await self._end_utterance()
        self._pre_roll = np.concatenate((self._pre_roll, pcm))[-PRE_ROLL_SAMPLES:]

    async def _end_utterance(self, forced: bool = False) -> None:
        if not self._speaking and not forced:
            return
        audio = np.concatenate(self._audio) if self._audio else np.empty(0, dtype=np.int16)
        item_id = self._speech_item or _new_id("item")
        self._speaking, self._audio, self._speech_item = False, [], None
        if self._vad is not None and hasattr(self._vad, "reset"):
            self._vad.reset()
        await self.send(
            {"type": "input_audio_buffer.speech_stopped", "audio_end_ms": self._audio_ms, "item_id": item_id}
        )
        if audio.size < MIN_UTTERANCE_SAMPLES:
            if forced:
                await self.error(
                    "Nothing to send: no speech heard.", "input_audio_buffer_commit_empty", "invalid_request_error"
                )
            return
        await self.send({"type": "input_audio_buffer.committed", "item_id": item_id, "previous_item_id": None})
        await self._turns.put((item_id, audio))

    async def _turn_worker(self) -> None:
        """Recognise each finished utterance in order, then answer it if the app wants that."""
        while True:
            item_id, audio = await self._turns.get()
            try:
                text = await self.backends.transcribe(audio, self.language, _name_hint())
                if self.backends.settings.heard_dir:
                    stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{item_id[-4:]}"
                    try:
                        await asyncio.to_thread(save_heard, Path(self.backends.settings.heard_dir), audio, text, stamp)
                    except OSError as exc:
                        logger.warning("Couldn't save what was heard: %s", exc)
                if text and await _made_up(text, audio):
                    text = ""
            except Exception as exc:  # noqa: BLE001 - reported to the app, the conversation goes on
                logger.warning("Speech recognition failed: %s", exc)
                await self.error(f"Speech recognition failed: {exc}")
                text = ""
            if text:
                await self.send(
                    {
                        "type": "conversation.item.input_audio_transcription.delta",
                        "item_id": item_id,
                        "content_index": 0,
                        "delta": text,
                    }
                )
            if text:  # before the app hears of it: the app may take it out again (talk that isn't for Reachy)
                self._add_item(
                    {
                        "id": item_id,
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": text}],
                    }
                )
            await self.send(
                {
                    "type": "conversation.item.input_audio_transcription.completed",
                    "item_id": item_id,
                    "content_index": 0,
                    "transcript": text,
                }
            )
            if not text:
                continue
            if self.create_response:
                if self._response_task is not None and not self._response_task.done():
                    await self.cancel_response()
                self._start_response({})

    # ---------------------------------------------------------- answering

    def _start_response(self, options: dict[str, Any]) -> None:
        self._response_id = _new_id("resp")
        self._response_task = asyncio.create_task(self._respond(self._response_id, options), name="bridge-response")

    async def cancel_response(self) -> None:
        """Stop the reply being made, if any."""
        task, response_id = self._response_task, self._response_id
        if task is None or task.done() or response_id is None:
            return
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass
        self._playing_until = 0.0  # the app stops playing a cancelled reply
        await self.send({"type": "response.done", "response": self._response_json(response_id, "cancelled")})

    @staticmethod
    def _response_json(response_id: str, status: str, output: list[Any] | None = None) -> dict[str, Any]:
        return {
            "id": response_id,
            "object": "realtime.response",
            "status": status,
            "output": output or [],
            "metadata": None,
        }

    async def _respond(self, response_id: str, options: dict[str, Any]) -> None:
        await self.send({"type": "response.created", "response": self._response_json(response_id, "in_progress")})
        item_id = _new_id("item")
        voice = self._voice(options)
        spoken: list[str] = []
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        aloud = str((options.get("metadata") or {}).get(READ_ALOUD) or "")
        speaker = asyncio.create_task(self._speak_worker(queue, response_id, item_id, voice, spoken, bool(aloud)))
        text_so_far, pending, tool_calls = "", "", []
        status = "completed"
        try:
            try:
                if aloud:  # a book: straight to the voice; the AI neither makes nor sees it
                    for s in split_sentences(aloud, final=True)[0]:
                        await queue.put(s)
                async for piece in (
                    _nothing() if aloud else self.backends.chat(self._messages(options), self._chat_tools(options))
                ):
                    if "text" in piece:
                        text_so_far += piece["text"]
                        pending += piece["text"]
                        sentences, pending = split_sentences(pending, final=False)
                        for s in sentences:
                            await queue.put(s)
                    if "tool_calls" in piece:
                        tool_calls = piece["tool_calls"]
                sentences, pending = split_sentences(pending, final=True)
                for s in sentences:
                    await queue.put(s)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - reported to the app
                logger.warning("AI model failed: %s", exc)
                await self.error(f"The AI model failed: {exc}")
                status = "failed"
            await queue.put(None)
            await speaker
        finally:
            if not speaker.done():
                speaker.cancel()
        output: list[dict[str, Any]] = []
        if text_so_far.strip() or aloud:
            await self.send(
                {
                    "type": "response.output_audio.done",
                    "response_id": response_id,
                    "item_id": item_id,
                    "output_index": 0,
                    "content_index": 0,
                }
            )
            await self.send(
                {
                    "type": "response.output_audio_transcript.done",
                    "response_id": response_id,
                    "item_id": item_id,
                    "output_index": 0,
                    "content_index": 0,
                    "transcript": " ".join(spoken) or speakable(text_so_far),
                }
            )
            message = {
                "id": item_id,
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text_so_far.strip() or aloud}],
            }
            if not aloud:
                self._add_item(message)
            output.append(message)
        for index, call in enumerate(tool_calls, start=len(output)):
            fn = call.get("function") or {}
            call_item = {
                "id": _new_id("item"),
                "type": "function_call",
                "call_id": call.get("id") or _new_id("call"),
                "name": fn.get("name") or "",
                "arguments": fn.get("arguments") or "{}",
            }
            self._add_item(call_item)
            output.append(call_item)
            await self.send(
                {
                    "type": "response.function_call_arguments.done",
                    "response_id": response_id,
                    "item_id": call_item["id"],
                    "output_index": index,
                    "call_id": call_item["call_id"],
                    "name": call_item["name"],
                    "arguments": call_item["arguments"],
                }
            )
        await self.send({"type": "response.done", "response": self._response_json(response_id, status, output)})

    async def _speak_worker(
        self,
        queue: asyncio.Queue[str | None],
        response_id: str,
        item_id: str,
        voice: str,
        spoken: list[str],
        word_for_word: bool = False,
    ) -> None:
        """Voice each sentence in order: its text first, then its audio (the app times gestures that way)."""
        base = {"response_id": response_id, "item_id": item_id, "output_index": 0, "content_index": 0}
        first = True
        while True:
            sentence = await queue.get()
            if sentence is None:
                if not first:
                    # A little silence after the last word, so the speaker doesn't clip it.
                    await self.send({"type": "response.output_audio.delta", **base, "delta": _silence(TAIL_SILENCE_S)})
                return
            text = " ".join(sentence.split()) if word_for_word else speakable(sentence)
            if not text:
                continue
            spoken.append(text)
            await self.send({"type": "response.output_audio_transcript.delta", **base, "delta": text + " "})
            try:
                audio = await self.backends.speak(text, voice, self.speed)
            except Exception as exc:  # noqa: BLE001 - say it once, keep the text
                logger.warning("Voice failed: %s", exc)
                await self.error(f"The voice server failed: {exc}")
                continue
            if first:
                # The speaker takes a moment to start: lead in with silence so the first word isn't lost.
                audio = np.concatenate((np.zeros(int(LEAD_SILENCE_S * SAMPLE_RATE), dtype=np.int16), audio))
                first = False
            now = time.monotonic()
            self._playing_until = max(now + PLAYBACK_DELAY_S, self._playing_until) + audio.size / SAMPLE_RATE
            for start in range(0, audio.size, AUDIO_CHUNK_SAMPLES):
                chunk = audio[start : start + AUDIO_CHUNK_SAMPLES]
                await self.send(
                    {
                        "type": "response.output_audio.delta",
                        **base,
                        "delta": base64.b64encode(chunk.tobytes()).decode(),
                    }
                )

    def _voice(self, options: dict[str, Any]) -> str:
        """Pick the voice for a reply: the app's choice; a stock realtime name gives way to the bridge's default."""
        output = (options.get("audio") or {}).get("output") or {}
        voice = str(output.get("voice") or self.voice or "").strip()
        default = self.backends.settings.tts_voice
        if not voice or (voice in _VOICE_ALIASES and default):
            voice = default or "af_heart"
        return _VOICE_ALIASES.get(voice, voice)

    def _chat_tools(self, options: dict[str, Any]) -> list[dict[str, Any]]:
        if options.get("tool_choice") == "none":
            return []
        given = options.get("tools")
        tools: list[dict[str, Any]] = given if isinstance(given, list) else self.tools
        out = []
        for tool in tools:
            if tool.get("type", "function") != "function" or not tool.get("name"):
                continue
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "description": tool.get("description", ""),
                        "parameters": tool.get("parameters") or {"type": "object", "properties": {}},
                    },
                }
            )
        return out

    def _messages(self, options: dict[str, Any]) -> list[dict[str, Any]]:
        """Return the conversation as chat messages for the AI model."""
        system = self.instructions
        name = _robot_name()
        if name and name.casefold() != "reachy":
            system = (
                f"{system}\n\nYour name is {name}. Wherever these instructions call you Reachy, that is only "
                f"the kind of robot you are (a Reachy Mini): your own name is {name}. Introduce yourself as "
                f"{name}, and answer to {name}."
            )
        if isinstance(options.get("instructions"), str) and options["instructions"].strip():
            system = f"{system}\n\n{options['instructions']}" if system else options["instructions"]
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}] if system else []
        image_items = [i for i, item in enumerate(self.items) if _has_image(item)]
        keep_images = set(image_items[-MAX_IMAGES:])
        for index, item in enumerate(self.items):
            kind = item.get("type")
            if kind == "message":
                role = item.get("role") or "user"
                parts = []
                for c in item.get("content") or []:
                    ctype = c.get("type")
                    if ctype in ("input_text", "output_text", "text") and c.get("text"):
                        parts.append({"type": "text", "text": c["text"]})
                    elif ctype == "input_image" and c.get("image_url") and index in keep_images:
                        parts.append({"type": "image_url", "image_url": {"url": c["image_url"]}})
                if not parts:
                    continue
                if role == "assistant" or all(p["type"] == "text" for p in parts):
                    content: Any = " ".join(p["text"] for p in parts if p["type"] == "text")
                else:
                    content = parts
                messages.append({"role": "system" if role == "system" else role, "content": content})
            elif kind == "function_call":
                call = {
                    "id": item.get("call_id"),
                    "type": "function",
                    "function": {"name": item.get("name"), "arguments": item.get("arguments") or "{}"},
                }
                last = messages[-1] if messages else None
                if last and last["role"] == "assistant" and "tool_calls" in last:
                    last["tool_calls"].append(call)
                elif last and last["role"] == "assistant":
                    last["tool_calls"] = [call]
                else:
                    messages.append({"role": "assistant", "content": None, "tool_calls": [call]})
            elif kind == "function_call_output":
                messages.append(
                    {"role": "tool", "tool_call_id": item.get("call_id"), "content": str(item.get("output") or "")}
                )
        return _drop_unanswered_tool_calls(messages)


async def _nothing() -> AsyncIterator[dict[str, Any]]:
    """Give no pieces of a reply."""
    none: list[dict[str, Any]] = []
    for piece in none:
        yield piece


def _silence(seconds: float) -> str:
    """Return *seconds* of silence as an output_audio.delta payload."""
    return base64.b64encode(np.zeros(int(seconds * SAMPLE_RATE), dtype=np.int16).tobytes()).decode()


def _robot_name() -> str:
    """Return the name the robot answers to (name mode's name), or "" if unknown."""
    try:
        from reachy_mini_conversation_app.name_mode import settings_from_env

        return str(settings_from_env().name or "")
    except Exception:  # noqa: BLE001 - only a hint
        return ""


async def _made_up(text: str, audio: NDArray[np.int16]) -> bool:
    """Whether *text* is a "Thank you." that recognition wrote for a noise (see name_listener)."""
    from reachy_mini_conversation_app import name_listener

    try:
        return await asyncio.to_thread(name_listener.only_a_noise, text, audio)
    except Exception as exc:  # noqa: BLE001 - when in doubt, believe the text
        logger.warning("Couldn't check %r against the sound: %s", text, exc)
        return False


def _name_hint() -> str:
    """Return the robot's name, so speech recognition spells it right (name mode listens for it)."""
    name = _robot_name()
    return f"{name}." if name else ""


def _has_image(item: dict[str, Any]) -> bool:
    return any(c.get("type") == "input_image" for c in item.get("content") or [] if isinstance(c, dict))


def _drop_unanswered_tool_calls(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """AI servers refuse a tool call with no result; a call still running is left out."""
    answered = {m.get("tool_call_id") for m in messages if m["role"] == "tool"}
    out = []
    for m in messages:
        if m.get("tool_calls"):
            calls = [c for c in m["tool_calls"] if c.get("id") in answered]
            if calls:
                out.append({**m, "tool_calls": calls})
            elif m.get("content"):
                out.append({k: v for k, v in m.items() if k != "tool_calls"})
            continue
        out.append(m)
    return out


# ---------------------------------------------------------------- the server


def _default_vad() -> Any:
    from reachy_mini_conversation_app.audio.local_vad import SileroVAD

    return SileroVAD()


class VoiceBridge:
    """The websocket server, on its own thread, listening only on the robot itself."""

    def __init__(
        self,
        settings: BridgeSettings,
        vad_factory: Any = _default_vad,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """Serve with *settings*; *vad_factory* and *transport* (stand-in servers) are for tests."""
        self.settings = settings
        self._vad_factory = vad_factory
        self._transport = transport
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._stop: asyncio.Event | None = None
        self._ready = threading.Event()
        self.error: str | None = None

    def start(self) -> None:
        """Start serving; returns once the port is open (or failed to open)."""
        self._thread = threading.Thread(target=self._run, name="voice-bridge", daemon=True)
        self._thread.start()
        self._ready.wait(10)
        if self.error:
            raise RuntimeError(self.error)

    def stop(self) -> None:
        """Stop serving and close every connection."""
        if self._loop is not None and self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
        if self._thread is not None:
            self._thread.join(5)

    def _run(self) -> None:
        self._loop = asyncio.new_event_loop()
        try:
            self._loop.run_until_complete(self._serve())
        except Exception as exc:  # noqa: BLE001
            self.error = f"Voice bridge stopped: {exc}"
            logger.exception("Voice bridge stopped")
        finally:
            self._ready.set()
            self._loop.close()

    async def _serve(self) -> None:
        from websockets.asyncio.server import serve

        self._stop = asyncio.Event()
        try:
            server = await serve(self._connection, "127.0.0.1", self.settings.port, max_size=16 * 1024 * 1024)
        except OSError as exc:
            self.error = f"Voice bridge could not open port {self.settings.port}: {exc}"
            self._ready.set()
            return
        logger.info("Voice bridge listening on %s", self.settings.ws_url())
        self._ready.set()
        async with server:
            await self._stop.wait()

    async def _connection(self, ws: Any) -> None:
        path = getattr(getattr(ws, "request", None), "path", "") or ""
        if not path.split("?")[0].rstrip("/").endswith("/realtime"):
            await ws.close(1008, "unknown path")
            return
        lock = asyncio.Lock()

        async def send(event: dict[str, Any]) -> None:
            async with lock:
                await ws.send(json.dumps(event))

        async with httpx.AsyncClient(timeout=HTTP_TIMEOUT, follow_redirects=True, transport=self._transport) as client:
            session = Session(send, Backends(self.settings, client), self._vad_factory)
            await session.start()
            started = time.monotonic()
            try:
                async for raw in ws:
                    try:
                        event = json.loads(raw)
                    except ValueError:
                        continue
                    if isinstance(event, dict):
                        await session.handle(event)
            except Exception as exc:  # noqa: BLE001 - a dropped client
                logger.debug("Voice bridge connection ended: %s", exc)
            finally:
                await session.close()
                logger.info("Voice bridge connection closed after %.0f s", time.monotonic() - started)


_running: VoiceBridge | None = None
_running_lock = threading.Lock()


def apply_bridge(instance_path: str | Path | None) -> str | None:
    """Start, restart or stop the bridge to match its settings. Returns the app's voice server address, or None."""
    global _running
    settings = read_bridge_settings(instance_path)
    with _running_lock:
        if _running is not None:
            _running.stop()
            _running = None
        if not settings.enabled:
            return None
        heard = Path(instance_path) / "heard" if instance_path is not None else None
        if heard is not None and heard.is_dir():
            prune_heard(heard)  # recordings older than a day go, whether recording is on or not
        if settings.save_heard and heard is not None:
            settings = replace(settings, heard_dir=str(heard))
        bridge = VoiceBridge(settings)
        _running = bridge
        bridge.start()
    return settings.ws_url()


def bridge_status() -> dict[str, Any]:
    """Whether the bridge is running, and its last start-up problem."""
    with _running_lock:
        bridge = _running
    return {"running": bridge is not None and bridge.error is None, "error": bridge.error if bridge else None}
