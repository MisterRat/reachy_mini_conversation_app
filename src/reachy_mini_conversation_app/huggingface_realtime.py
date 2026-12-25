import json
import math
import time
import uuid
import base64
import random
import asyncio
import logging
from typing import TYPE_CHECKING, Any, Final, Tuple, Optional
from collections import deque
from collections.abc import Callable

import httpx
import numpy as np
from openai import AsyncOpenAI
from pydantic import Field, BaseModel
from numpy.typing import NDArray
from huggingface_hub import get_token
from typing_extensions import Literal, TypedDict
from openai.types.realtime import (
    AudioTranscriptionParam,
    RealtimeAudioConfigParam,
    RealtimeToolsConfigParam,
    RealtimeFunctionToolParam,
    RealtimeAudioConfigInputParam,
    RealtimeAudioConfigOutputParam,
    RealtimeSessionCreateRequestParam,
)
from websockets.exceptions import ConnectionClosed, ConnectionClosedError
from openai.types.realtime.realtime_audio_input_turn_detection_param import ServerVad

from reachy_mini_conversation_app import household, name_listener
from reachy_mini_conversation_app.tools import core_tools
from reachy_mini_conversation_app.config import (
    HF_LOCAL_CONNECTION_MODE,
    config,
    get_default_voice,
    set_custom_profile,
    get_available_voices,
    get_hf_direct_ws_url,
    parse_hf_realtime_url,
    get_hf_connection_selection,
)
from reachy_mini_conversation_app.prompts import (
    get_session_voice,
    get_session_language,
    get_session_instructions,
    get_session_greeting_prompt,
)
from reachy_mini_conversation_app.gestures import (
    GestureKind,
    GestureLibrary,
    prepare_gesture_session,
    fetch_optimized_model_in_background,
)
from reachy_mini_conversation_app.assistant import (
    SOMEONE_THERE_S,
    ANSWER_TIMEOUT_S,
    Announcer,
    may_speak_first,
    agenda_supported,
)
from reachy_mini_conversation_app.name_mode import NameGate
from reachy_mini_conversation_app.name_mode import settings_from_env as name_mode_settings
from reachy_mini_conversation_app.streaming import AdditionalOutputs, audio_to_int16
from reachy_mini_conversation_app.daemon_api import daemon_request
from reachy_mini_conversation_app.personality import answers_to_for
from reachy_mini_conversation_app.voice_bridge import READ_ALOUD
from reachy_mini_conversation_app.audio.local_vad import SileroVAD
from reachy_mini_conversation_app.tools.core_tools import (
    ACCESSORY_PERSONALITY_TOOL_NAME,
    ToolSpec,
    ToolDependencies,
    get_tool_specs,
)
from reachy_mini_conversation_app.conversation_handler import (
    FINISH_SPEAKING_TIMEOUT_S,
    VADStatus,
    ConversationHandler,
)
from reachy_mini_conversation_app.tools.background_tool_manager import (
    ToolCallRoutine,
    ToolNotification,
    BackgroundToolManager,
)


if TYPE_CHECKING:
    from openai.resources.realtime.realtime import AsyncRealtimeConnection


logger = logging.getLogger(__name__)

_RESPONSE_DONE_TIMEOUT: Final[float] = 30.0
_RESPONSE_REJECTION_RETRY_DELAY: Final[float] = 0.5
# A microphone frame that cannot be sent for this long means a dead link.
NAME_WITH_VOICE_S = 1.0  # a name counts with a voice this close to it
NAME_HEARD_HOLD_S = 3.0  # antennas after hearing the name, when no sentence follows
AUDIO_SEND_TIMEOUT_S: Final[float] = 5.0
# The gesture model loads this long after the first reply has finished playing, checked at this interval.
_GESTURE_LOAD_MARGIN_S: Final[float] = 0.5
_GESTURE_LOAD_POLL_S: Final[float] = 0.25
# A gesture that follows another starts this long after it, so the movement loop has let the first one go.
_GESTURE_GAP_S: Final[float] = 0.15
# Server-measured stage timings the speech-to-speech backend attaches to response.done.
_TURN_LATENCY_METADATA_KEY: Final[str] = "speech_to_speech.turn_latency"


class InputTranscriptChunksByItem(BaseModel):
    """Current item_id and its accumulated deltas. Only one item at a time."""

    item_id: str | None = None
    deltas: list[str] = Field(default_factory=list)


def to_realtime_tools_config(tool_specs: list[ToolSpec]) -> RealtimeToolsConfigParam:
    """Convert app tool specs to the OpenAI-compatible realtime session shape."""
    realtime_tools: RealtimeToolsConfigParam = []
    for spec in tool_specs:
        realtime_tools.append(
            RealtimeFunctionToolParam(
                type="function",
                name=spec["name"],
                description=spec["description"],
                parameters=spec["parameters"],
            )
        )
    return realtime_tools


class HFNativeRateAudioPCM(TypedDict):
    """Hugging Face extension for native-rate PCM audio."""

    type: Literal["audio/pcm"]
    rate: None


BRIDGE_ECHO_TAIL_S = 0.5  # the room's echo after Reachy stops (built-in voice server only)


def _native_rate_audio_pcm() -> HFNativeRateAudioPCM:
    """Return the Hugging Face native-rate PCM config."""
    return {"type": "audio/pcm", "rate": None}


def _abort_realtime_connection(connection: Any) -> None:
    """Drop the realtime websocket's socket at once.

    A graceful close() would queue behind the stuck write. The session loop then
    sees the connection closed and takes its usual reconnect path.
    """
    try:
        # The OpenAI SDK keeps the websockets connection private.
        connection._connection.transport.abort()
    except Exception as e:
        logger.warning("Could not abort the realtime connection: %s", e)


def _parse_turn_latency(metadata: dict[str, str] | None) -> dict[str, int | str | None] | None:
    """Convert response.done turn-latency metadata to ms; None when absent or malformed."""
    raw = (metadata or {}).get(_TURN_LATENCY_METADATA_KEY)
    if raw is None:
        return None
    try:
        turn_latency = json.loads(raw)
    except (TypeError, ValueError) as e:
        logger.warning("Ignoring malformed turn latency metadata: %s", e)
        return None
    if not isinstance(turn_latency, dict):
        return None
    latency: dict[str, int | str | None] = {}
    for stage in ("vad_decision", "stt", "llm", "tts_ttfa", "e2e", "hold"):
        seconds = turn_latency.get(f"{stage}_s")
        if isinstance(seconds, (int, float)) and math.isfinite(seconds):
            latency[f"{stage}_ms"] = round(seconds * 1000)
        else:
            latency[f"{stage}_ms"] = None
    for field in ("smart_status", "status"):
        value = turn_latency.get(field)
        latency[field] = value if isinstance(value, str) else None
    return latency


def _build_openai_compatible_client_from_realtime_url(
    realtime_url: str,
    bearer_token: str | None,
) -> tuple[AsyncOpenAI, dict[str, str]]:
    """Build an OpenAI-compatible realtime client from a direct websocket/base URL."""
    parsed = parse_hf_realtime_url(realtime_url)
    client = AsyncOpenAI(
        api_key=bearer_token or "DUMMY",
        base_url=parsed.base_url,
        websocket_base_url=parsed.websocket_base_url,
    )
    return client, parsed.connect_query


class HuggingFaceRealtimeHandler(ConversationHandler):
    """Realtime stream handler for the Hugging Face OpenAI-compatible endpoint."""

    SAMPLE_RATE = 16000

    def __init__(
        self,
        deps: ToolDependencies,
        instance_path: Optional[str] = None,
    ):
        """Initialize the handler."""
        super().__init__()

        self.deps = deps

        self.client: AsyncOpenAI
        self.connection: "AsyncRealtimeConnection | None" = None
        self.output_queue: "asyncio.Queue[Tuple[int, NDArray[np.int16]] | AdditionalOutputs]" = asyncio.Queue()

        self.instance_path = instance_path
        self._voice_override: str | None = None
        self._realtime_connect_query: dict[str, str] = {}

        # Debouncing for partial transcripts
        self.partial_transcript_task: asyncio.Task[None] | None = None
        self.partial_debounce_delay = 0.5  # seconds
        self.input_transcript_chunks_by_item = InputTranscriptChunksByItem()

        # Internal lifecycle flags
        self._connected_event: asyncio.Event = asyncio.Event()

        # Background tool manager
        self.tool_manager = BackgroundToolManager()

        # Response-in-progress guard: the Realtime API only allows one active
        # response per conversation at a time.  A dedicated worker task
        # (_response_sender_loop) dequeues and sends one request at a time
        self._pending_responses: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._response_done_event: asyncio.Event = asyncio.Event()
        self._response_done_event.set()
        self._response_started_or_rejected_event: asyncio.Event = asyncio.Event()
        self._last_response_rejected: bool = False
        self._turn_user_done_at: float | None = None
        self._turn_response_created_at: float | None = None
        self._name_gate = NameGate(
            name_mode_settings(),
            speaking_until=self._audio_ends_at,
            also=lambda: answers_to_for(config.REACHY_MINI_CUSTOM_PROFILE),
            thinking_time=lambda: self.deps.activities.thinking_time() if self.deps.activities else 0.0,
        )
        self.deps.movement_manager.may_just_talk = self._name_gate.may_just_talk
        # Hears the name in the sound itself, so the antennas can react while you are still talking.
        self._name_listener: name_listener.NameListener | None = None
        self._name_heard_check: asyncio.TimerHandle | None = None
        self._voice_until = -math.inf  # when a voice was last heard; infinite while someone talks
        self._name_sound_at = -math.inf  # the listener took a sound for the name, with no voice yet
        self._someone_talking = False
        self._turn_first_audio_at: float | None = None
        self._startup_greeting_sent = False
        self._in_flight_tool_calls: set[str] = set()
        self._tool_batch_needs_response = False
        # Whether the reply in progress said anything. A model that answers with only
        # a tool call (an expression, say) and no words still owes the user an answer.
        self._reply_spoke = False
        self._reply_answers_later = False  # a tool it called speaks its result when done
        self._asked_to_speak = False
        self._local_vad: SileroVAD | None = None
        self._local_speech = False
        self._server_speech = False
        self._movement_listening = False
        self._local_audio_at: float | None = None
        self._last_vad_report_at = 0.0
        self._last_vad_flags: tuple[bool | float, ...] | None = None
        self._local_speech_timeout: asyncio.TimerHandle | None = None
        self.paced_playback = config.LOCAL_VAD_ENABLED and config.LOCAL_BARGE_IN_ENABLED
        self._active_response_id: str | None = None
        self._audio_response_id: str | None = None
        self._discarded_response_ids: deque[str] = deque(maxlen=32)
        self._playback_interrupted = False
        # Set once the robot is going to sleep: nothing may cut its last words short.
        self._finishing_speech = False
        self._gestures: GestureLibrary | None = None
        self._gestures_loading: asyncio.Task[None] | None = None
        self._gesture_task: asyncio.Task[None] | None = None
        self._gesture_epoch = 0  # bumped on every cancel; a match from an older epoch plays nothing
        self._pending_gesture: asyncio.TimerHandle | None = None
        self._gesture_ends_at = 0.0
        self._gesture_kind: GestureKind | None = None  # what the last scheduled gesture answered
        self._turn_had_reaction = False  # the user's latest turn got a gesture of its own
        self._reply_audio_ends_at = 0.0
        self._tool_call_response_id: str | None = None

        self._nfc_retry_task: asyncio.Task[None] | None = None
        self._nfc_watchdog_task: asyncio.Task[None] | None = None
        self._session_restart_requested = False
        # True from a successful tag write until the switch: blocks new responses.
        self._nfc_transition: bool = False
        self._explicit_response_pending: bool = False
        self._nfc_speech_done_event: asyncio.Event = asyncio.Event()
        self._nfc_speech_done_event.set()
        self._nfc_speech_start_time: float | None = None
        self._nfc_speech_samples: int = 0
        self._last_speech_start_time: float | None = None
        self._last_speech_samples: int = 0

    def _start_loading_gestures(self) -> None:
        """Load the gesture model once a reply, usually the greeting, has finished playing.

        Called after every reply, so turning gestures on in the settings takes effect without reconnecting.
        """
        if config.GESTURES_ENABLED and self._gestures_loading is None:
            self._gestures_loading = asyncio.create_task(self._load_gestures())

    async def _load_gestures(self) -> None:
        # The model's session was created before the conversation started. Reading the recorded moves still holds
        # Python's interpreter lock in short bursts, which can cut audio playing then. The conversation does not wait.
        while self.playback_pending_frames > 0 or self.playback_until > time.monotonic():
            await asyncio.sleep(_GESTURE_LOAD_POLL_S)
        await asyncio.sleep(_GESTURE_LOAD_MARGIN_S)
        try:
            self._gestures = await asyncio.to_thread(GestureLibrary)
        except Exception as exc:
            logger.warning("Gestures unavailable: %s", exc)
            return
        # Started with the original model, after an update: the optimized one is fetched for the next start.
        fetch_optimized_model_in_background()

    def _may_follow_reaction(self, kind: GestureKind) -> bool:
        """At "every_sentence", the robot's own confident gesture waits for the one answering the user to end."""
        return config.GESTURES_LEVEL == "every_sentence" and kind == "say" and self._gesture_kind == "react"

    def _play_gesture(self, text: str, kind: GestureKind, delay: float = 0.0) -> None:
        """Play the move matching ``text`` in ``delay`` seconds unless a gesture is already under way."""
        starts_at = time.monotonic() + delay
        if not config.GESTURES_ENABLED or self._gestures is None:
            return
        if starts_at < self._gesture_ends_at and not self._may_follow_reaction(kind):
            return
        # The reply's first sentence arrives while the user's is still being matched; it waits its turn.
        self._gesture_task = asyncio.create_task(
            self._match_gesture(self._gestures, text, kind, starts_at, self._gesture_epoch, after=self._gesture_task)
        )

    async def _match_gesture(
        self,
        gestures: GestureLibrary,
        text: str,
        kind: GestureKind,
        starts_at: float,
        epoch: int,
        after: asyncio.Task[None] | None = None,
    ) -> None:
        if after is not None:
            await asyncio.wait([after])  # waits even when that match was cancelled
            if epoch != self._gesture_epoch:
                return
            if starts_at < self._gesture_ends_at and not self._may_follow_reaction(kind):
                return
        # Matching takes tens of milliseconds on the robot, so it must not hold up the loop that forwards audio.
        try:
            move = await asyncio.to_thread(gestures.match, text, kind)
        except Exception as exc:
            logger.warning("Gesture matching failed: %s", exc)
            return
        if epoch != self._gesture_epoch:
            return
        if starts_at < self._gesture_ends_at:
            if move is None or not self._may_follow_reaction(kind):
                return
            # Both what the user said and this sentence called for a gesture: this one plays right after.
            starts_at = self._gesture_ends_at + _GESTURE_GAP_S
        elif move is None and kind == "say" and config.GESTURES_LEVEL == "every_sentence":
            # A calm move fills a sentence without a gesture, unless the robot already answered the user's turn.
            if self._turn_had_reaction:
                return
            move = gestures.calm_move()
        if move is None:
            return
        lead = starts_at - time.monotonic()  # negative when matching finished after the sentence started
        delay = max(0.0, lead)
        logger.info("Gesture %s for %s sentence starts in %+.2f s: %s", move.emotion_name, kind, lead, text)
        self._gesture_ends_at = time.monotonic() + delay + move.duration
        self._gesture_kind = kind
        if kind == "react":
            self._turn_had_reaction = True
        self._pending_gesture = asyncio.get_running_loop().call_later(
            delay, self.deps.movement_manager.play_gesture, move
        )

    def _cancel_gesture(self) -> None:
        self._gesture_epoch += 1
        if self._gesture_task is not None:
            self._gesture_task.cancel()
        if self._pending_gesture is not None:
            self._pending_gesture.cancel()
        self.deps.movement_manager.cancel_gesture()
        self._gesture_ends_at = 0.0

    async def _leave_out(self, item_id: str | None) -> None:
        """Take talk that wasn't for Reachy out of the conversation, so the AI doesn't answer it later after all."""
        if item_id and self.connection is not None and getattr(self, "_via_bridge", False):
            await self.connection.conversation.item.delete(item_id=item_id)

    def _set_busy(self, busy: bool) -> None:
        """Both antennas sway while Reachy works on an answer; one while it only listens."""
        set_busy = getattr(self.deps.movement_manager, "set_busy", None)
        if callable(set_busy):
            set_busy(busy)

    def _listen_for_name(self, rate: int, sound: NDArray[np.int16]) -> None:
        """Hand microphone sound to the name listener (name mode only), starting it the first time."""
        if self._name_listener is None:
            if not self._name_gate.enabled or not name_listener.enabled_from_env():
                return
            loop = asyncio.get_running_loop()

            def heard(_name: str) -> None:
                try:
                    loop.call_soon_threadsafe(self._on_name_heard)
                except RuntimeError:
                    pass  # the app is closing

            self._name_listener = name_listener.NameListener(self._name_gate.names, heard)
            self._name_listener.start()
        self._name_listener.feed(sound, rate)

    def _on_name_heard(self) -> None:
        """Show at once that Reachy heard its name. Whether it answers is still decided from the text.

        The listener takes a fan or a heater for a name now and then, so it only counts together with a voice.
        """
        now = time.monotonic()
        if now > self._voice_until + NAME_WITH_VOICE_S:
            self._name_sound_at = now  # the voice detector may need a moment more
            return
        self._show_name_heard()

    def _voice_started(self) -> None:
        self._voice_until = math.inf
        if time.monotonic() - self._name_sound_at <= NAME_WITH_VOICE_S:
            self._show_name_heard()

    def _show_name_heard(self) -> None:
        self._name_sound_at = -math.inf
        logger.info("Heard its name")
        self._set_busy(True)
        self._check_name_heard_later(NAME_HEARD_HOLD_S)

    def _check_name_heard_later(self, delay: float, checks: int = 10) -> None:
        self._forget_name_heard()

        def check() -> None:
            self._name_heard_check = None
            if self._someone_talking and checks > 0:
                self._check_name_heard_later(NAME_HEARD_HOLD_S, checks - 1)  # still talking, or being recognised
            else:
                self._set_busy(False)  # no sentence came of it

        self._name_heard_check = asyncio.get_running_loop().call_later(delay, check)

    def _forget_name_heard(self) -> None:
        if self._name_heard_check is not None:
            self._name_heard_check.cancel()
            self._name_heard_check = None

    def _set_listening(self, *, local: bool | None = None, server: bool | None = None) -> None:
        if local is not None:
            self._local_speech = local
            if not local:
                self.playback_gain = 1.0
        if server is not None:
            self._server_speech = server
        listening = self._local_speech or self._server_speech
        if listening != self._movement_listening:
            self._movement_listening = listening
            self.deps.movement_manager.set_listening(listening)

        self._report_vad()

    def _report_vad(self) -> None:
        observer = self._vad_observer
        if observer is None or not logger.isEnabledFor(logging.DEBUG):
            return
        detector = self._local_vad
        candidate = detector is not None and detector.barge_in_candidate
        flags = (
            detector is not None,
            self._local_speech,
            self._server_speech,
            self._movement_listening,
            candidate,
            self.playback_gain,
        )
        now = time.monotonic()
        if flags == self._last_vad_flags and now - self._last_vad_report_at < 0.1:
            return
        self._last_vad_flags = flags
        self._last_vad_report_at = now
        status: VADStatus = {
            "timestamp": time.time(),
            "available": detector is not None,
            "probability": detector.speech_probability if detector is not None else None,
            "local_speech": self._local_speech,
            "server_speech": self._server_speech,
            "listening": self._movement_listening,
            "barge_in_candidate": candidate,
            "playback_gain": self.playback_gain,
        }
        try:
            observer(status)
        except Exception as exc:
            logger.warning("VAD observer failed: %s", exc)

    def _reset_listening(self) -> None:
        if self._local_speech_timeout is not None:
            self._local_speech_timeout.cancel()
            self._local_speech_timeout = None
        if self._local_vad is not None:
            self._local_vad.reset()
        self._local_audio_at = None
        self._set_listening(local=False, server=False)

    async def _interrupt_playback(
        self, *, audio_response_id: str | None = None, cancel_response_id: str | None = None
    ) -> None:
        if self._finishing_speech:
            return
        if audio_response_id is not None and audio_response_id != self._audio_response_id:
            return
        self._cancel_gesture()
        self._reply_audio_ends_at = 0.0
        if self._playback_interrupted:
            return
        self._playback_interrupted = True
        self.playback_gain = 0.0
        self._report_vad()
        self.deps.movement_manager.set_speaking(False)
        response_ids = (
            (audio_response_id, cancel_response_id)
            if audio_response_id is not None
            else (self._audio_response_id, self._active_response_id)
        )
        for response_id in response_ids:
            if response_id is not None and response_id not in self._discarded_response_ids:
                self._discarded_response_ids.append(response_id)
        try:
            if (
                cancel_response_id is not None
                and cancel_response_id == self._active_response_id
                and self.connection is not None
            ):
                await self.connection.response.cancel(response_id=cancel_response_id)
        except (ConnectionClosed, httpx.HTTPError, OSError) as exc:
            logger.warning("Failed to cancel locally interrupted response: %s", exc)
        finally:
            if self._clear_queue is not None:
                await self._clear_queue()
            self.playback_gain = 1.0

    @staticmethod
    def _sanitize_tool_result_for_model(tool_name: str, tool_result: dict[str, Any]) -> dict[str, Any]:
        """Remove bulky transport-only fields before echoing tool output back to the model."""
        if tool_name == "camera" and "b64_im" in tool_result:
            sanitized = dict(tool_result)
            sanitized.pop("b64_im", None)
            sanitized["image_attached"] = True
            return sanitized
        return tool_result

    async def _wait_for_response_done_before_tool_result(self) -> bool:
        """Return whether the function-call response finished before sending tool output."""
        if self._response_done_event.is_set():
            return True

        try:
            await asyncio.wait_for(
                self._response_done_event.wait(),
                timeout=_RESPONSE_DONE_TIMEOUT,
            )
            return True
        except asyncio.TimeoutError:
            return False

    async def finish_speaking(self, timeout: float = FINISH_SPEAKING_TIMEOUT_S) -> None:
        """Let the response in progress be generated and played to its end, deaf to interruptions.

        The flag is never cleared: the only caller is the sleep sequence, which
        stops the app next, and hearing the room again would let a new turn
        start while the robot lies down.
        """
        self._finishing_speech = True
        self._reset_listening()
        deadline = time.monotonic() + timeout
        try:
            await asyncio.wait_for(self._response_done_event.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            logger.warning("Response still being generated after %.0f s; not waiting any longer", timeout)
            return
        await super().finish_speaking(max(0.0, deadline - time.monotonic()))

    def _audio_ends_at(self) -> float:
        """Return when the audio queued so far finishes playing (now while it is still being queued)."""
        if self.playback_pending_frames > 0:
            return time.monotonic()
        return float(self.playback_until)

    def _resolve_backend_voice(
        self,
        voice: str | None,
        *,
        source: str,
        fallback: str | None = None,
    ) -> str | None:
        """Return a backend-supported voice, optionally falling back when unsupported."""
        available_voices = get_available_voices()
        voice_value = (voice or "").strip()
        if not voice_value:
            return fallback

        voice_by_lowercase = {candidate.lower(): candidate for candidate in available_voices}
        normalized_voice = voice_by_lowercase.get(voice_value.lower())
        if normalized_voice is not None:
            return normalized_voice
        # Your own voice server knows its own voices (and mixes, e.g. Kokoro's
        # "af_bella(.1)+zf_xiaoni(.9)"): pass them on as written.
        try:
            own_server = get_hf_connection_selection().mode == HF_LOCAL_CONNECTION_MODE
        except RuntimeError:
            own_server = False
        if own_server:
            return voice_value

        if voice:
            logger.warning(
                "Ignoring unsupported %s %r; expected one of %s",
                source,
                voice,
                available_voices,
            )
        return fallback

    def _get_session_config(self, tool_specs: list[ToolSpec]) -> RealtimeSessionCreateRequestParam:
        """Return the Hugging Face OpenAI-compatible session config."""
        return RealtimeSessionCreateRequestParam(
            type="realtime",
            instructions=get_session_instructions(self.instance_path),
            audio=RealtimeAudioConfigParam(
                input=RealtimeAudioConfigInputParam(
                    # The OpenAI SDK type only includes 24 kHz PCM, but the HF
                    # compatible server uses rate=None for native 16 kHz mode.
                    format=_native_rate_audio_pcm(),  # type: ignore[typeddict-item]
                    transcription=AudioTranscriptionParam(
                        model="gpt-4o-transcribe",
                        language=get_session_language(),
                    ),
                    turn_detection=self._name_gate.server_vad(ServerVad(type="server_vad", interrupt_response=True)),
                ),
                output=RealtimeAudioConfigOutputParam(
                    format=_native_rate_audio_pcm(),  # type: ignore[typeddict-item]
                    voice=self.get_current_voice(),
                    speed=config.VOICE_SPEED,
                ),
            ),
            tools=to_realtime_tools_config(tool_specs),
            tool_choice="auto",
        )

    def _is_connected(self) -> bool:
        """Return whether the realtime connection is open."""
        return self.connection is not None

    def _idle_behavior_ready(self) -> bool:
        """Hold idle behavior while a model response is still active."""
        return self._response_done_event.is_set()

    async def _cancel_partial_transcript_task(self) -> None:
        if self.partial_transcript_task and not self.partial_transcript_task.done():
            self.partial_transcript_task.cancel()
            try:
                await self.partial_transcript_task
            except asyncio.CancelledError:
                pass

    async def change_voice(self, voice: str) -> str:
        """Change only the voice, updating the active session when possible."""
        default_voice = get_default_voice()
        resolved_voice = (
            self._resolve_backend_voice(voice, source="requested voice", fallback=default_voice) or default_voice
        )
        self._voice_override = resolved_voice
        if self.connection is not None:
            try:
                await self.connection.session.update(
                    session=RealtimeSessionCreateRequestParam(
                        type="realtime",
                        audio=RealtimeAudioConfigParam(
                            output=RealtimeAudioConfigOutputParam(
                                voice=resolved_voice,
                                speed=config.VOICE_SPEED,
                            ),
                        ),
                    ),
                )
                return f"Voice changed to {resolved_voice}."
            except Exception as e:
                logger.warning("Failed to update live session for voice change: %s", e)
                return "Voice change failed. Will take effect on next connection."
        return "Voice changed. Will take effect on next connection."

    async def change_speed(self, speed: float) -> str:
        """Change how fast the voice speaks (config.VOICE_SPEED is already set), live when possible."""
        if self.connection is not None:
            try:
                await self.connection.session.update(
                    session=RealtimeSessionCreateRequestParam(
                        type="realtime",
                        audio=RealtimeAudioConfigParam(
                            output=RealtimeAudioConfigOutputParam(
                                voice=self.get_current_voice(),
                                speed=speed,
                            ),
                        ),
                    ),
                )
                return f"Voice speed {speed:g}x."
            except Exception as e:
                logger.warning("Failed to update live session for speed change: %s", e)
                return "Saved. The new speed starts with the next conversation."
        return f"Voice speed {speed:g}x, from the next conversation."

    def get_current_voice(self) -> str:
        """Return the voice currently selected for this handler."""
        default_voice = get_default_voice()
        voice = self._voice_override or get_session_voice(default=default_voice)
        return self._resolve_backend_voice(voice, source="session voice", fallback=default_voice) or default_voice

    async def refresh_instructions(self) -> bool:
        """Push freshly built instructions to the live session, if there is one."""
        if self.connection is None:
            return False
        await self.connection.session.update(
            session=RealtimeSessionCreateRequestParam(
                type="realtime",
                instructions=get_session_instructions(self.instance_path),
            ),
        )
        logger.info("Refreshed session instructions")
        return True

    async def refresh_tools(self) -> bool:
        """Push the current tool list to the live session, if there is one."""
        if self.connection is None:
            return False
        tool_specs = get_tool_specs()
        await self.connection.session.update(
            session=RealtimeSessionCreateRequestParam(
                type="realtime",
                tools=to_realtime_tools_config(tool_specs),
                tool_choice="auto",
            ),
        )
        logger.info("Refreshed session tools: %s", [tool["name"] for tool in tool_specs])
        return True

    async def apply_personality(self, profile: str | None, on_applied: Callable[[], None] | None = None) -> str:
        """Apply a personality to the active or next realtime connection.

        ``on_applied`` runs once the personality is in effect, before the
        session restart that follows it, which can take several seconds: a
        caller showing the personality need not wait for that.
        """
        previous_profile = config.REACHY_MINI_CUSTOM_PROFILE
        previous_voice_override = self._voice_override
        set_custom_profile(profile)
        # A voice picked from Settings is stored against the personality it was
        # picked for, so dropping the in-session override here is what lets the
        # incoming personality speak with its own.
        self._voice_override = None
        try:
            instructions = get_session_instructions(self.instance_path)
            voice = self.get_current_voice()
            core_tools.initialize_tools(force=True)
        except Exception as exc:
            set_custom_profile(previous_profile)
            self._voice_override = previous_voice_override
            logger.error("Failed to resolve personality %r: %s", profile, exc)
            return f"Failed to apply personality: {exc}"

        if on_applied is not None:
            try:
                on_applied()
            except Exception as exc:
                logger.warning("Personality applied callback failed: %s", exc)

        # A personality introduces itself when its session opens. Picking one in
        # the panel rebuilds the whole backend, so it gets that for free; a live
        # swap — an accessory placed on the reader — reuses this handler, whose
        # gate is still closed from the session before.
        self._startup_greeting_sent = False

        if self.connection is not None:
            try:
                await self.connection.session.update(
                    session=RealtimeSessionCreateRequestParam(
                        type="realtime",
                        instructions=instructions,
                        audio=RealtimeAudioConfigParam(
                            output=RealtimeAudioConfigOutputParam(
                                voice=voice,
                                speed=config.VOICE_SPEED,
                            ),
                        ),
                    ),
                )
                logger.info("Applied personality via live update: %s", profile or "default")
            except Exception as exc:
                logger.warning("Live update failed; will restart session: %s", exc)

            try:
                await self._restart_session()
                return "Applied personality and restarted realtime session."
            except Exception as exc:
                logger.warning("Failed to restart session after apply: %s", exc)
                return "Applied personality. Will take effect on next connection."

        logger.info(
            "Applied personality recorded: %s (no live connection; will apply on next session)",
            profile or "default",
        )
        return "Applied personality. Will take effect on next connection."

    # ── NFC / RFID event injection methods ───────────────────────────────────

    def _start_faces(self) -> None:
        """Start face recognition for this session, when it is on and the camera may be used."""
        from reachy_mini_conversation_app import faces

        self._face_watcher: faces.FaceWatcher | None = getattr(self, "_face_watcher", None)
        if self._face_watcher is not None or not config.FACES_ENABLED:
            return
        if not self.deps.camera_enabled:
            logger.info("Face recognition is on but the camera is off: not watching")
            return
        folder = faces.models_dir(self.instance_path)
        store = faces.get_store(self.instance_path)
        if folder is None or store is None or not faces.models_ready(self.instance_path):
            logger.warning("Face recognition is on but its models aren't on the robot (Studio copies them)")
            return
        loop = asyncio.get_running_loop()

        def notify(text: str) -> None:
            # From the watcher's thread: queue the event on the conversation's loop.
            asyncio.run_coroutine_threadsafe(
                self._inject_system_event(text, speak=may_speak_first(), by_itself=True), loop
            )

        def get_frame() -> Any:
            listening = self.deps.listening
            return None if listening is not None and listening.paused else self.deps.reachy_mini.media.get_frame()

        watcher = faces.FaceWatcher(lambda: faces.FaceEngine(folder), store, get_frame, notify)
        self._face_watcher = watcher
        self.deps.faces = watcher
        watcher.start()

    def _stop_faces(self) -> None:
        """Stop face recognition with the session."""
        watcher = getattr(self, "_face_watcher", None)
        if watcher is not None:
            watcher.stop()
        self._face_watcher = None
        self.deps.faces = None

    def _start_announcer(self) -> None:
        """Say what the robot's timers, alarms and reminders are for, if the robot keeps them."""

        def fetch() -> dict[str, Any]:
            if not agenda_supported():
                return {}
            answer = daemon_request(self.deps.reachy_mini, "/api/agenda")
            return answer if isinstance(answer, dict) else {}

        def told(item_id: str) -> None:
            daemon_request(self.deps.reachy_mini, f"/api/agenda/items/{item_id}/told", method="POST", payload={})

        def someone_there() -> bool:
            faces = self.deps.faces
            seen = faces is not None and faces.current is not None
            return seen or time.monotonic() - announcer.last_talk < SOMEONE_THERE_S

        async def remark(may_start: Callable[[], bool]) -> tuple[str, Callable[[], None]] | None:
            busy = self.deps.activities is not None and self.deps.activities.running is not None
            return await household.next_remark(self.deps, lambda: not busy and may_start())

        async def read_on(last_talk: float) -> None:
            if self.deps.reader is not None and getattr(self, "_via_bridge", False):
                await self.deps.reader.step(self._read_aloud, last_talk)

        if self.deps.reader is not None:
            loop = asyncio.get_running_loop()
            self.deps.reader.on_touch = lambda: asyncio.run_coroutine_threadsafe(self.interrupt(), loop)
        announcer = Announcer(
            fetch, told, self._silent_for, self._announce, someone_there, remark=remark, read_on=read_on
        )
        self._announcer = announcer
        self._announcer_task: asyncio.Task[None] | None = asyncio.create_task(announcer.run(), name="announcer")

    def _stop_announcer(self) -> None:
        task = getattr(self, "_announcer_task", None)
        if task is not None:
            task.cancel()
        self._announcer_task = None

    def _silent_for(self, gap: float) -> bool:
        """Whether nobody has talked for *gap* seconds, Reachy included, and nothing is being answered."""
        now = time.monotonic()
        if self._local_speech or self._server_speech:
            self._last_sound_at = now
        quiet_since = max(getattr(self, "_last_sound_at", 0.0), self._audio_ends_at())
        idle = self._response_done_event.is_set() and self._pending_responses.empty() and not self._finishing_speech
        return idle and now - quiet_since >= gap

    async def _announce(self, text: str) -> bool:
        """Have the AI say something by itself; True once it was heard to the end."""
        if not self.connection:
            return False
        started = time.monotonic()
        self._reply_audio_ends_at = 0.0
        await self._inject_system_event(text, by_itself=True)
        return await self._heard_to_the_end(started)

    async def _read_aloud(self, text: str) -> bool:
        """Say *text* word for word (only the built-in voice can); True once it was heard to the end."""
        if not self.connection:
            return False
        started = time.monotonic()
        self._reply_audio_ends_at = 0.0
        await self._safe_response_create(response={"metadata": {READ_ALOUD: text}})
        return await self._heard_to_the_end(started)

    async def _heard_to_the_end(self, started: float) -> bool:
        while time.monotonic() - started < ANSWER_TIMEOUT_S:
            await asyncio.sleep(0.1)
            if self._reply_audio_ends_at > started:  # it is being said; back to 0 if someone talks over it
                while self._reply_audio_ends_at > 0.0:
                    if self._response_done_event.is_set() and time.monotonic() >= max(
                        self._reply_audio_ends_at, self._audio_ends_at()
                    ):
                        return True
                    await asyncio.sleep(0.1)
                return False
        return False

    async def _inject_system_event(
        self, text: str, response: dict[str, Any] | None = None, speak: bool = True, by_itself: bool = False
    ) -> None:
        """Tell the model about something that happened and ask it to respond.

        ``by_itself``: nobody did anything to Reachy; it speaks first (a greeting, a reminder).
        """
        if not self.connection:
            logger.debug("NFC event skipped, no active connection: %s", text)
            return
        await self.connection.conversation.item.create(
            item={
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": text}],
            },
        )
        if speak:  # else the AI knows, and brings it up when it is talked to
            if by_itself:
                self._name_gate.speaks_first()
            else:
                self._name_gate.spoken_to()
            await self._safe_response_create(response=response or {})

    async def inject_blank_nfc_tag(self) -> None:
        """Notify the LLM that a blank NFC tag has been detected."""
        logger.info("inject_blank_nfc_tag: injecting blank NFC tag event")
        event_text = (
            "[System event — follow this exact sequence, do not skip steps:\n"
            "STEP 1 (this turn): An unknown object is on your head. React with curiosity. "
            "Ask the user ONE question: would they like to give it a personality? Wait for their answer.\n"
            "STEP 2 (only if user says yes, next turn): Ask them to describe the personality they want. "
            "Do NOT call create_accessory_personality yet. Wait for their description.\n"
            "STEP 3 (only after user has described the personality): "
            "Express — spontaneously and joyfully — that you feel this new personality growing in this accessory.\n"
            "THEN and only then call create_accessory_personality with name, instructions "
            "(must include a rule that responses stay short), and voice. "
            "NEVER call create_accessory_personality before the user has answered yes "
            "AND described the personality in their own words.\n"
            "If user says no at any point: react naturally and drop the topic.]"
        )
        await self._inject_system_event(
            event_text,
            response={
                "instructions": (
                    "An unfamiliar object is on your head. React with curiosity. "
                    "Ask the user if they'd like to give it a personality. "
                    "One or two sentences, warm and playful. Do NOT call any tool yet."
                ),
            },
        )

    async def abort_nfc_collection(self) -> None:
        """Reset the NFC transition when the tag is removed mid-flow (before switch)."""
        self._nfc_transition = False
        self._nfc_speech_done_event.set()

    async def _cancel_responses(self) -> None:
        """Cancel the in-flight response and drop the queued ones."""
        if self.connection is not None:
            try:
                await self.connection.response.cancel()
            except Exception:
                pass
        while not self._pending_responses.empty():
            try:
                self._pending_responses.get_nowait()
            except asyncio.QueueEmpty:
                break

    async def stop_current_speech(self) -> None:
        """Cancel any in-flight LLM response and wait for buffered audio to finish playing."""
        await self._cancel_responses()
        try:
            await asyncio.wait_for(self._response_done_event.wait(), timeout=5.0)
        except asyncio.TimeoutError:
            logger.warning("stop_current_speech: timed out waiting for response.done")
        start = self._last_speech_start_time
        samples = self._last_speech_samples
        sr = self.SAMPLE_RATE
        if start is not None and samples > 0 and sr > 0:
            remaining = start + samples / sr + 0.3 - asyncio.get_running_loop().time()
            logger.info(
                "stop_current_speech: %.2fs of speech, waiting %.2fs for buffer to drain",
                samples / sr,
                max(0.0, remaining),
            )
            if remaining > 0:
                await asyncio.sleep(remaining)
        else:
            await asyncio.sleep(0.3)
        logger.info("stop_current_speech: audio buffer cleared, movement can start")

    async def cancel_nfc_retry(self) -> None:
        """Stop nudging the user once the blank tag for a pending write shows up."""
        if self._nfc_retry_task is not None and not self._nfc_retry_task.done():
            self._nfc_retry_task.cancel()
            self._nfc_retry_task = None

    async def inject_nfc_write_result(self, success: bool, detail: str = "") -> None:
        """Have the model react to the tag write result; on success, pause dialogue until the switch."""
        if not self.connection:
            logger.debug("inject_nfc_write_result: no active connection, skipping")
            return
        logger.info("inject_nfc_write_result: success=%s detail=%r", success, detail)

        if not success:
            await self._inject_system_event(
                f"[System event: Something went wrong and the object could not be linked ({detail}). "
                "Tell the user lightly that something didn't work and they could try again.]"
            )
            return

        await self._cancel_responses()
        self._nfc_speech_done_event.clear()
        self._nfc_speech_start_time = None
        self._nfc_speech_samples = 0
        await self._inject_system_event(
            "[System event: The new personality is now linked to this object. "
            "Say this new personality it's eager to express itself in one sentence.]"
        )
        self._nfc_transition = True
        logger.info("inject_nfc_write_result: NFC transition started — dialogue paused until personality switch")

        async def _nfc_transition_watchdog() -> None:
            await asyncio.sleep(20.0)
            if self._nfc_transition:
                logger.warning("inject_nfc_write_result: watchdog resetting stuck _nfc_transition after 20 s")
                self._nfc_transition = False
                self._nfc_speech_done_event.set()

        if self._nfc_watchdog_task is not None and not self._nfc_watchdog_task.done():
            self._nfc_watchdog_task.cancel()
        # Kept referenced so the task is not garbage-collected while it sleeps.
        self._nfc_watchdog_task = asyncio.create_task(_nfc_transition_watchdog(), name="nfc-transition-watchdog")

    async def _nfc_retry_loop(self) -> None:
        """Wait up to 10 s for a blank tag after the accessory tool returned 'waiting_for_tag'.

        - After 5 s with no tag: ask the user again.
        - After another 5 s: cancel the pending write.
        """
        try:
            await asyncio.sleep(5)
            if self.deps.pending_nfc_write is None:
                return
            await self._inject_system_event(
                "[System event: The object still hasn't appeared. "
                "Ask the user gently and without pressure to bring it close so the personality can take shape.]"
            )
            await asyncio.sleep(5)
            if self.deps.pending_nfc_write is None:
                return
            self.deps.pending_nfc_write = None
            await self._inject_system_event(
                "[System event: No object appeared after waiting a while. "
                "Tell the user lightly and naturally that you'll drop it for now — "
                "the personality idea is still there, it just isn't tied to any object yet.]"
            )
        except asyncio.CancelledError:
            pass

    async def _emit_debounced_partial(self, transcript: str, item_id: str, sequence_counter: int) -> None:
        """Emit partial transcript after debounce delay."""
        try:
            await asyncio.sleep(self.partial_debounce_delay)

            input_transcript = self.input_transcript_chunks_by_item
            if input_transcript.item_id == item_id and len(input_transcript.deltas) - 1 == sequence_counter:
                await self.output_queue.put(AdditionalOutputs({"role": "user_partial", "content": transcript}))
                self._emit_transcript("user", transcript, False)
                logger.debug(f"Debounced partial emitted: {transcript}")
        except asyncio.CancelledError:
            logger.debug("Debounced partial cancelled")
            raise

    def _record_partial_transcript_delta(
        self,
        input_transcript: InputTranscriptChunksByItem,
        item_id: str,
        delta: str,
    ) -> None:
        """Append an incremental partial transcript fragment for one item."""
        if input_transcript.item_id != item_id:
            input_transcript.item_id = item_id
            input_transcript.deltas = [delta]
            return
        input_transcript.deltas.append(delta)

    async def start_up(self) -> None:
        """Start the handler with minimal retries on unexpected websocket closure."""
        if config.LOCAL_VAD_ENABLED:
            try:
                self._local_vad = await asyncio.to_thread(SileroVAD)
            except Exception as exc:
                logger.warning("Local VAD unavailable; using server VAD for movement: %s", exc)
                self.paced_playback = False
        if config.GESTURES_ENABLED:
            await asyncio.to_thread(prepare_gesture_session)
        self.client = await self._build_realtime_client()

        self._session_restart_requested = False
        max_attempts = 3
        attempt = 1
        while True:
            try:
                await self._run_realtime_session()
            except ConnectionClosedError as e:
                if not self._session_restart_requested:
                    logger.warning(
                        "Realtime websocket closed unexpectedly (attempt %d/%d): %s", attempt, max_attempts, e
                    )
                    if attempt >= max_attempts:
                        raise
                    self.client = await self._build_realtime_client()
                    # exponential backoff with jitter
                    delay = 2 ** (attempt - 1) + random.uniform(0, 0.5)
                    attempt += 1
                    logger.info("Retrying in %.1f seconds...", delay)
                    await asyncio.sleep(delay)
                    continue
            finally:
                # never keep a stale reference
                self.connection = None
                try:
                    self._connected_event.clear()
                except Exception:
                    pass
            if not self._session_restart_requested:
                return
            self._session_restart_requested = False
            attempt = 1
            self.client = await self._build_realtime_client()

    async def _restart_session(self) -> None:
        """Close the session; start_up reopens it with the current personality."""
        if self.connection is None:
            return
        await self._interrupt_playback(cancel_response_id=self._active_response_id)
        await self._cancel_responses()
        while not self.output_queue.empty():
            try:
                self.output_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        self._session_restart_requested = True
        self._connected_event.clear()
        try:
            await self.connection.close()
        except Exception as e:
            logger.debug("connection.close() ignored during restart: %s", e)
        try:
            await asyncio.wait_for(self._connected_event.wait(), timeout=5.0)
            logger.info("Realtime session restarted and connected.")
        except asyncio.TimeoutError:
            logger.warning("Realtime session restart timed out; continuing in background.")

    async def _safe_response_create(self, **kwargs: Any) -> None:
        """Enqueue a response.create() kwargs for the sender worker _response_sender_loop().

        This method never blocks the caller.
        """
        if self._nfc_transition:
            logger.debug("_safe_response_create: NFC transition in progress, dropping")
            return
        await self._pending_responses.put(kwargs)

    async def interrupt(self) -> None:
        """Stop playback and cancel the response still being generated."""
        await self._interrupt_playback(cancel_response_id=self._active_response_id)

    async def say(self, text: str) -> None:
        """Inject ``text`` as a turn and have the model voice it now.

        Mirrors the startup-greeting path: create a user message item, then
        queue a ``response.create`` through the serial sender. Not verbatim TTS
        (speech-to-speech may rephrase). Raises if the session is closed.
        """
        text = (text or "").strip()
        if not text:
            raise ValueError("say: empty text")
        if not self.connection:
            raise RuntimeError("say: no active session")
        await self.connection.conversation.item.create(
            item={
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": text}],
            },
        )
        self._mark_activity("say")
        self._name_gate.spoken_to()
        await self._safe_response_create()

    async def _send_startup_greeting_prompt(self) -> None:
        """Prompt the model to open the conversation once the session is ready."""
        if self._startup_greeting_sent or not self.connection:
            return

        greeting_prompt = get_session_greeting_prompt().strip()
        if not greeting_prompt:
            self._startup_greeting_sent = True
            return

        try:
            await self.connection.conversation.item.create(
                item={
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": greeting_prompt,
                        },
                    ],
                },
            )
            self._startup_greeting_sent = True
            self._mark_activity("startup_greeting_prompt")
            await self._safe_response_create()
            logger.info("Queued startup greeting prompt")
        except Exception as e:
            logger.warning("Failed to queue startup greeting prompt: %s", e)

    async def _response_sender_loop(self) -> None:
        """Dedicated worker that sends ``response.create()`` calls serially.

        This logic was designed to comply with the response.create() docstring specification for event ordering:
        https://github.com/openai/openai-python/blob/3e0c05b84a2056870abf3bd6a5e7849020209cc3/src/openai/resources/realtime/realtime.py#L649C1-L651C30

        For each queued request the worker:
        1. Waits until no response is active (_response_done_event).
        2. Sends response.create().
        3. Waits until the receiver observes response.created or a rejection.
        4. Waits for the response cycle to complete (response.done).
        5. If the server rejected with active_response, retries from step 1.
        """
        while self.connection:
            try:
                kwargs = await self._pending_responses.get()
            except asyncio.CancelledError:
                return

            # Parallel tool calls enqueue duplicate empty requests; coalesce to one.
            while not kwargs and not self._pending_responses.empty():
                try:
                    self._pending_responses.get_nowait()
                except asyncio.QueueEmpty:
                    break

            sent = False
            max_retries = 5
            attempts = 0
            while not sent and self.connection and attempts < max_retries:
                try:
                    await asyncio.wait_for(
                        self._response_done_event.wait(),
                        timeout=_RESPONSE_DONE_TIMEOUT,
                    )
                except asyncio.TimeoutError:
                    logger.debug("Timed out waiting for previous response to finish; forcing ahead")
                    self._response_done_event.set()

                if not self.connection:
                    break

                self._last_response_rejected = False
                self._explicit_response_pending = True
                self._response_started_or_rejected_event.clear()
                try:
                    await self.connection.response.create(**kwargs)
                except Exception as e:
                    logger.debug("_response_sender_loop: send failed: %s", e)
                    self._response_done_event.set()
                    break

                try:
                    await asyncio.wait_for(
                        self._response_started_or_rejected_event.wait(),
                        timeout=_RESPONSE_DONE_TIMEOUT,
                    )
                except asyncio.TimeoutError:
                    logger.debug("Timed out waiting for response.created or response rejection")

                # Check if the receiver loop observed an asynchronous rejection.
                if self._last_response_rejected:
                    attempts += 1
                    if attempts >= max_retries:
                        logger.debug("response.create rejected %d times; giving up", attempts)
                        break
                    logger.debug("response.create was rejected; retrying (%d/%d)", attempts, max_retries)
                    await asyncio.sleep(_RESPONSE_REJECTION_RETRY_DELAY)
                    continue

                try:
                    await asyncio.wait_for(
                        self._response_done_event.wait(),
                        timeout=_RESPONSE_DONE_TIMEOUT,
                    )
                except asyncio.TimeoutError:
                    logger.debug("Timed out waiting for response.done; assuming response completed")
                    self._response_done_event.set()
                    break

                sent = True

    async def _handle_tool_result(self, completed_tool: ToolNotification) -> None:
        """Process the result of a tool call."""
        if completed_tool.error is not None:
            logger.error(
                "Tool '%s' (id=%s) failed with error: %s",
                completed_tool.tool_name,
                completed_tool.id,
                completed_tool.error,
            )
            tool_result = {"error": completed_tool.error}
            tool_result_for_model = tool_result
        elif completed_tool.result is not None:
            tool_result = completed_tool.result
            tool_result_for_model = (
                self._sanitize_tool_result_for_model(completed_tool.tool_name, tool_result)
                if isinstance(tool_result, dict)
                else tool_result
            )
            logger.info(
                "Tool '%s' (id=%s) executed successfully.",
                completed_tool.tool_name,
                completed_tool.id,
            )
            logger.debug("Tool '%s' model-visible result: %s", completed_tool.tool_name, tool_result_for_model)
        else:
            logger.warning(
                "Tool '%s' (id=%s) returned no result and no error", completed_tool.tool_name, completed_tool.id
            )
            tool_result = {"error": "No result returned from tool execution"}
            tool_result_for_model = tool_result

        # Connection may have closed while tool was running
        if not self.connection:
            logger.warning(
                "Connection closed during tool '%s' (id=%s) execution; cannot send result back",
                completed_tool.tool_name,
                completed_tool.id,
            )
            return

        try:
            send_result_to_model = not completed_tool.is_idle_tool_call
            if send_result_to_model:
                self._mark_activity("tool_result_ready")
            model_result_submitted = False
            if send_result_to_model and isinstance(completed_tool.id, str):
                if not await self._wait_for_response_done_before_tool_result():
                    send_result_to_model = False
                if not send_result_to_model:
                    logger.warning(
                        "Dropping realtime model result for tool '%s' (id=%s) because response.done was not observed",
                        completed_tool.tool_name,
                        completed_tool.id,
                    )
                elif not self.connection:
                    logger.warning(
                        "Connection closed before sending tool '%s' (id=%s) result back",
                        completed_tool.tool_name,
                        completed_tool.id,
                    )
                    return
                else:
                    await self.connection.conversation.item.create(
                        item={
                            "type": "function_call_output",
                            "call_id": completed_tool.id,
                            "output": json.dumps(tool_result_for_model),
                        },
                    )
                    model_result_submitted = True

            await self.output_queue.put(
                AdditionalOutputs(
                    {
                        "role": "assistant",
                        "content": json.dumps(tool_result_for_model),
                    },
                ),
            )

            if model_result_submitted and completed_tool.tool_name == "camera" and "b64_im" in tool_result:
                # use raw base64, don't json.dumps (which adds quotes)
                b64_im = tool_result["b64_im"]
                if not isinstance(b64_im, str):
                    logger.warning("Unexpected type for b64_im: %s", type(b64_im))
                    b64_im = str(b64_im)
                image_width = tool_result.get("image_width")
                image_height = tool_result.get("image_height")
                jpeg_bytes_value = tool_result.get("jpeg_bytes")
                jpeg_bytes = jpeg_bytes_value if isinstance(jpeg_bytes_value, int) else (len(b64_im) * 3) // 4
                await self.connection.conversation.item.create(
                    item={
                        "type": "message",
                        "role": "user",
                        "content": [
                            {
                                "type": "input_image",
                                "image_url": f"data:image/jpeg;base64,{b64_im}",
                            },
                        ],
                    },
                )
                if isinstance(image_width, int) and isinstance(image_height, int):
                    logger.info(
                        "Added camera image to conversation frame=%sx%s jpeg_bytes=%s",
                        image_width,
                        image_height,
                        jpeg_bytes,
                    )
                else:
                    logger.info(
                        "Added camera image to conversation jpeg_bytes=%s",
                        jpeg_bytes,
                    )

            if isinstance(completed_tool.id, str):
                self._in_flight_tool_calls.discard(completed_tool.id)

            if (
                completed_tool.tool_name == ACCESSORY_PERSONALITY_TOOL_NAME
                and isinstance(tool_result, dict)
                and tool_result.get("status") == "waiting_for_tag"
            ):
                if self._nfc_retry_task is not None and not self._nfc_retry_task.done():
                    self._nfc_retry_task.cancel()
                self._nfc_retry_task = asyncio.create_task(self._nfc_retry_loop())
                logger.info("_handle_tool_result: started NFC retry loop")

            # While the tag is being written the flow speaks from inject_nfc_write_result,
            # so suppress the generic spoken follow-up for that result.
            nfc_silent = (
                completed_tool.tool_name == ACCESSORY_PERSONALITY_TOOL_NAME
                and isinstance(tool_result, dict)
                and tool_result.get("status") == "writing"
            )
            tool = core_tools.get_tools().get(completed_tool.tool_name)
            # Always surface errors, skip the spoken follow-up for tools that opt out.
            if (
                model_result_submitted
                and not nfc_silent
                and (completed_tool.error is not None or tool is None or tool.needs_response)
            ):
                self._tool_batch_needs_response = True

            if not self._in_flight_tool_calls and self._active_response_id is None:
                self._set_busy(self._tool_batch_needs_response)  # answering the result, or done
            # Parallel tool calls in one turn: respond once every result is in, not per tool.
            if self._tool_batch_needs_response and not self._in_flight_tool_calls:
                self._tool_batch_needs_response = False
                await self._safe_response_create()

        except ConnectionClosedError:
            logger.warning("Connection closed while sending tool result")
            self.connection = None
            self._response_done_event.set()

    async def _run_realtime_session(self) -> None:
        """Establish and manage a single realtime session."""
        tool_specs = get_tool_specs()
        logger.info(
            "Tools to be used in conversation: %s",
            [tool["name"] for tool in tool_specs],
        )
        connect_kwargs: dict[str, Any] = {}
        if self._realtime_connect_query:
            connect_kwargs["extra_query"] = self._realtime_connect_query
        async with self.client.realtime.connect(**connect_kwargs) as conn:
            try:
                session_config = self._get_session_config(tool_specs)
                await conn.session.update(session=session_config)
                logger.info(
                    "Realtime session initialized with profile=%r voice=%r",
                    getattr(config, "REACHY_MINI_CUSTOM_PROFILE", None),
                    self.get_current_voice(),
                )
            except Exception:
                logger.exception("Realtime session.update failed; aborting startup")
                raise

            logger.info("Realtime session updated successfully")

            # Reset NFC state for each new session
            self._nfc_transition = False
            self._explicit_response_pending = False
            self._nfc_speech_done_event.set()  # ensure not blocking if restarted mid-transition

            # Reset the partial-transcript accumulator for each new session
            self.input_transcript_chunks_by_item = InputTranscriptChunksByItem()

            # Manage events received from the realtime server.
            self.connection = conn
            self._active_response_id = None
            self._audio_response_id = None
            self._discarded_response_ids.clear()
            self._playback_interrupted = False
            try:
                self._connected_event.set()
            except Exception:
                pass

            response_sender_task: asyncio.Task[None] | None = None
            self._start_faces()
            self._start_announcer()
            try:
                # Start the background tool manager
                self.tool_manager.start_up(tool_callbacks=[self._handle_tool_result])

                # Start the response sender worker
                response_sender_task = asyncio.create_task(self._response_sender_loop(), name="response-sender")
                await self._send_startup_greeting_prompt()

                async for event in self.connection:
                    logger.debug("Realtime event: %s", event.type)
                    if event.type == "input_audio_buffer.speech_started":
                        self._mark_activity("user_speech_started")
                        self._turn_user_done_at = None
                        self._turn_response_created_at = None
                        self._turn_first_audio_at = None
                        self._name_gate.speech_started(getattr(event, "item_id", None))
                        self._someone_talking = True
                        self._voice_started()
                        if not self._name_gate.enabled:
                            await self._interrupt_playback()
                        elif self._name_gate.may_interrupt():
                            # The server doesn't cancel by itself in name mode.
                            await self._interrupt_playback(cancel_response_id=self._active_response_id)
                        if not self._name_gate.enabled or self._name_gate.engaged():
                            # In name mode, talk around Reachy (or the TV) isn't for it until it hears its
                            # name: it doesn't stop and "listen" to every voice, which jerks it about.
                            self._set_listening(server=True)
                        logger.debug("User speech started")

                    if event.type == "input_audio_buffer.speech_stopped":
                        self._mark_activity("user_speech_stopped")
                        self._voice_until = time.monotonic()
                        self._set_listening(server=False)
                        if not self._name_gate.enabled or self._name_gate.in_time(getattr(event, "item_id", None)):
                            self._set_busy(True)  # working out what was said
                        logger.debug("User speech stopped - server will auto-commit with VAD")

                    if event.type == "response.output_audio.done":
                        if event.response_id in self._discarded_response_ids:
                            continue
                        self.deps.movement_manager.set_speaking(False)
                        logger.debug("response completed")

                    if event.type == "response.output_text.delta":
                        logger.debug("response text delta")

                    if event.type == "response.output_text.done":
                        logger.debug("response text done: %s", event.text)

                    if event.type == "response.created":
                        self._active_response_id = event.response.id
                        self._set_busy(True)
                        self._reply_spoke = False
                        self._reply_answers_later = False
                        self._playback_interrupted = False
                        self._mark_activity("response_created")
                        self._name_gate.reply_started()
                        self.deps.movement_manager.set_speaking(True)
                        self._response_done_event.clear()
                        self._response_started_or_rejected_event.set()
                        self._last_speech_start_time = None  # reset for new response
                        if self._nfc_transition and not self._explicit_response_pending:
                            logger.info("NFC transition: cancelling VAD auto-response")
                            try:
                                await self.connection.response.cancel()
                            except Exception as _ce:
                                logger.debug("NFC transition: response.cancel failed: %s", _ce)
                        self._explicit_response_pending = False
                        if self._turn_user_done_at is not None and self._turn_response_created_at is None:
                            self._turn_response_created_at = time.perf_counter()
                            delta_ms = (self._turn_response_created_at - self._turn_user_done_at) * 1000
                            logger.info("Turn latency: response.created %.0f ms after user transcript", delta_ms)
                        logger.debug("Response created (active)")

                    if event.type == "response.done":
                        if self._active_response_id is not None and event.response.id != self._active_response_id:
                            continue
                        if event.response.id == self._active_response_id:
                            self._active_response_id = None
                        # Doesn't mean the audio is done playing
                        # Resume tracking for responses that emit no audio (text-only / tool-only).
                        self.deps.movement_manager.set_speaking(False)
                        self._start_loading_gestures()
                        if not self._in_flight_tool_calls:
                            self._set_busy(False)
                        if (
                            not self._reply_spoke
                            and not self._reply_answers_later
                            and self._tool_call_response_id == event.response.id
                            and not self._asked_to_speak
                        ):
                            self._asked_to_speak = True  # once per turn: never a loop of silent replies
                            # Only a tool call (an expression, say), no words: ask for the spoken answer.
                            await self._safe_response_create()
                        self._name_gate.reply_finished()
                        self._response_done_event.set()
                        self._response_started_or_rejected_event.set()
                        if self._nfc_transition and not self._nfc_speech_done_event.is_set():
                            self._nfc_speech_done_event.set()
                            logger.info("NFC transition: welcome speech done, switch can proceed")
                        logger.debug("Response done")
                        latency = _parse_turn_latency(event.response.metadata)
                        if latency is not None:
                            self._emit_latency(latency)

                    if event.type == "conversation.item.input_audio_transcription.delta":
                        self._mark_activity("user_transcription_delta")
                        logger.debug(f"User partial transcript: {event.delta}")

                        item_id = event.item_id
                        delta = event.delta or ""

                        input_transcript = self.input_transcript_chunks_by_item
                        self._record_partial_transcript_delta(input_transcript, item_id, delta)

                        current_partial = "".join(input_transcript.deltas)
                        sequence_counter = len(input_transcript.deltas) - 1
                        if self._name_gate.hears_name(current_partial):
                            self._set_busy(True)  # it heard its name: both antennas, at once

                        await self._cancel_partial_transcript_task()

                        # Start new debounce timer with the last delta
                        self.partial_transcript_task = asyncio.create_task(
                            self._emit_debounced_partial(current_partial, item_id, sequence_counter)
                        )

                    # Handle completed transcription (user finished speaking)
                    if event.type == "conversation.item.input_audio_transcription.completed":
                        self._mark_activity("user_transcription_completed")
                        raw_transcript = event.transcript or ""
                        transcript = raw_transcript.strip()
                        logger.debug("User transcript: %s", raw_transcript)
                        self._someone_talking = False
                        self._forget_name_heard()  # from here on the text decides
                        self._set_listening(server=False)

                        await self._cancel_partial_transcript_task()

                        if not transcript:
                            logger.debug("Ignoring empty user transcript")
                            if self._name_gate.enabled:
                                self._set_busy(False)  # it may have seemed to hear its name
                            continue
                        said_id = getattr(event, "item_id", None)
                        if self._name_gate.ends_conversation(transcript, said_id):
                            # "That's all": no answer, the antennas go still, and it needs its name again.
                            logger.info("Conversation ended: %s", transcript)
                            self._emit_transcript("user", transcript, True)
                            if self._active_response_id is not None:
                                await self._interrupt_playback(cancel_response_id=self._active_response_id)
                            self._name_gate.end_conversation()
                            await self._leave_out(said_id)
                            self._set_busy(False)
                            continue
                        if not self._name_gate.should_answer(transcript, said_id):
                            await self._leave_out(said_id)
                            self._set_busy(False)
                            continue
                        self._set_busy(True)
                        self._announcer.last_talk = time.monotonic()

                        self._turn_user_done_at = time.perf_counter()
                        self._turn_response_created_at = None
                        self._turn_first_audio_at = None
                        self._in_flight_tool_calls.clear()
                        self._tool_batch_needs_response = False
                        self._asked_to_speak = False

                        await self.output_queue.put(AdditionalOutputs({"role": "user", "content": transcript}))
                        self._emit_transcript("user", transcript, True)
                        self._turn_had_reaction = False
                        self._play_gesture(transcript, "react")
                        if self._name_gate.enabled:
                            await self._safe_response_create()

                    if event.type == "response.output_audio_transcript.delta":
                        # A reply that moves the robot through a tool gets no gesture on top.
                        if event.response_id in (*self._discarded_response_ids, self._tool_call_response_id):
                            continue
                        # The backend sends each sentence's text right before its audio, so the
                        # gesture is held until the audio queued ahead of it has played.
                        self._play_gesture(
                            event.delta, "say", delay=max(0.0, self._reply_audio_ends_at - time.monotonic())
                        )

                    # Handle assistant transcription
                    if event.type == "response.output_audio_transcript.done":
                        if event.response_id in self._discarded_response_ids:
                            continue
                        self._mark_activity("assistant_transcript_done")
                        logger.debug(f"Assistant transcript: {event.transcript}")
                        await self.output_queue.put(
                            AdditionalOutputs({"role": "assistant", "content": event.transcript})
                        )
                        self._emit_transcript("assistant", event.transcript or "", True)

                    # Handle audio delta
                    if event.type == "response.output_audio.delta":
                        if event.response_id in self._discarded_response_ids:
                            continue
                        self._reply_spoke = True
                        self._set_busy(False)  # talking now
                        self._audio_response_id = event.response_id
                        decoded_pcm_bytes = base64.b64decode(event.delta)
                        decoded_pcm = np.frombuffer(decoded_pcm_bytes, dtype=np.int16).reshape(1, -1)
                        self._mark_activity("assistant_audio_delta")
                        now = asyncio.get_running_loop().time()
                        if self._nfc_transition:
                            if self._nfc_speech_start_time is None:
                                self._nfc_speech_start_time = now
                            self._nfc_speech_samples += decoded_pcm.shape[1]
                        if self._last_speech_start_time is None:
                            self._last_speech_start_time = now
                            self._last_speech_samples = 0
                        self._last_speech_samples += decoded_pcm.shape[1]
                        if self._turn_user_done_at is not None and self._turn_first_audio_at is None:
                            self._turn_first_audio_at = time.perf_counter()
                            delta_ms = (self._turn_first_audio_at - self._turn_user_done_at) * 1000
                            logger.info("Turn latency: first audio delta %.0f ms after user transcript", delta_ms)
                        self._reply_audio_ends_at = (
                            max(time.monotonic(), self._reply_audio_ends_at) + decoded_pcm.size / self.SAMPLE_RATE
                        )
                        self.playback_frame_epochs[id(decoded_pcm)] = self.playback_epoch
                        self.playback_pending_frames += 1
                        await self.output_queue.put(
                            (
                                self.SAMPLE_RATE,
                                decoded_pcm,
                            ),
                        )
                    # ---- tool-calling plumbing ----
                    if event.type == "response.function_call_arguments.done":
                        self._mark_activity("tool_call_received")
                        self._cancel_gesture()
                        self._tool_call_response_id = getattr(event, "response_id", None)
                        tool_name = getattr(event, "name", None)
                        args_json_str = getattr(event, "arguments", None)
                        call_id: str = str(getattr(event, "call_id", uuid.uuid4()))

                        logger.info(
                            "Tool call received — tool_name=%r, call_id=%s, args=%s",
                            tool_name,
                            call_id,
                            args_json_str,
                        )

                        if not isinstance(tool_name, str) or not isinstance(args_json_str, str):
                            logger.error(
                                "Invalid tool call: tool_name=%s (type=%s), args=%s (type=%s), call_id=%s",
                                tool_name,
                                type(tool_name).__name__,
                                args_json_str,
                                type(args_json_str).__name__,
                                call_id,
                            )
                            continue

                        self._in_flight_tool_calls.add(call_id)
                        called = core_tools.get_tools().get(tool_name)
                        if called is None or called.needs_response:
                            self._reply_answers_later = True
                        background_tool = await self.tool_manager.start_tool(
                            call_id=call_id,
                            tool_call_routine=ToolCallRoutine(
                                tool_name=tool_name,
                                args_json_str=args_json_str,
                                deps=self.deps,
                            ),
                            is_idle_tool_call=False,
                        )

                        await self.output_queue.put(
                            AdditionalOutputs(
                                {
                                    "role": "assistant",
                                    "content": f"🛠️ Used tool {tool_name} with args {args_json_str}. The tool is now running. Tool ID: {background_tool.tool_id}",
                                },
                            ),
                        )
                        logger.info(
                            "Started background tool: %s (id=%s, call_id=%s)",
                            tool_name,
                            background_tool.tool_id,
                            call_id,
                        )

                    # server error
                    if event.type == "error":
                        err = getattr(event, "error", None)
                        msg = getattr(err, "message", str(err) if err else "unknown error")
                        code = getattr(err, "code", "") or getattr(err, "type", "")

                        if code == "conversation_already_has_active_response":
                            # response.create was rejected.  The sender worker
                            # is waiting on _response_done_event; when the active
                            # response finishes it will wake up and see this flag.
                            self._last_response_rejected = True
                            self._response_started_or_rejected_event.set()
                            logger.debug("response.create rejected; worker will retry after active response finishes")
                        else:
                            self._response_started_or_rejected_event.set()
                            logger.error("Realtime error [%s]: %s (raw=%s)", code, msg, err)

                        if code == "input_audio_buffer_commit_empty":
                            self._set_listening(server=False)

                        # Only show user-facing errors, not internal state errors.
                        if code not in (
                            "input_audio_buffer_commit_empty",
                            "conversation_already_has_active_response",
                        ):
                            await self.output_queue.put(
                                AdditionalOutputs({"role": "assistant", "content": f"[error] {msg}"})
                            )
            finally:
                self._stop_faces()
                self._stop_announcer()
                self.connection = None
                self._reset_listening()
                self._active_response_id = None
                self._audio_response_id = None
                # Stop the response sender worker.
                if response_sender_task is not None:
                    response_sender_task.cancel()
                    try:
                        await response_sender_task
                    except asyncio.CancelledError:
                        pass

                # Stop background tool manager tasks (listener + cleanup) in all paths.
                await self.tool_manager.shutdown()

    # Microphone receive
    async def receive(self, frame: Tuple[int, NDArray[np.int16]]) -> None:
        """Receive audio frame from the microphone and send it to the realtime server.

        Handles both mono and stereo audio formats, converting to the expected
        mono format for the realtime API.

        Args:
            frame: A tuple containing (sample_rate, audio_data).

        """
        sample_rate, audio_frame = frame
        if audio_frame.size == 0:
            return
        if self._finishing_speech:
            # Neither server VAD nor local barge-in gets to hear anything.
            return
        if getattr(self, "_via_bridge", False) and (
            self.playback_pending_frames > 0 or self.playback_until + BRIDGE_ECHO_TAIL_S > time.monotonic()
        ):
            # The built-in voice server: while Reachy's own voice plays, the microphone mostly hears that,
            # and it would stop the reply. Listening resumes once the speaker has really finished.
            return

        # Reshape if needed
        if audio_frame.ndim == 2:
            # channels-last convention
            if audio_frame.shape[1] > audio_frame.shape[0]:
                audio_frame = audio_frame.T
            # Multiple channels -> Mono channel
            if audio_frame.shape[1] > 1:
                audio_frame = audio_frame[:, 0]

        # Cast if needed
        audio_frame = audio_to_int16(audio_frame)
        self._listen_for_name(sample_rate, audio_frame)

        connection = self.connection
        if connection:
            # Send to the realtime input buffer (guard against races during reconnect).
            try:
                audio_message = base64.b64encode(audio_frame.tobytes()).decode("utf-8")
                await asyncio.wait_for(connection.input_audio_buffer.append(audio=audio_message), AUDIO_SEND_TIMEOUT_S)
            except TimeoutError:
                # On a dead link the socket buffer fills, and every send, the websocket
                # keepalive ping included, then waits for it to drain: without this the
                # drop only surfaces once TCP gives up.
                logger.warning("Realtime audio send stuck for %.0f s; dropping the connection", AUDIO_SEND_TIMEOUT_S)
                _abort_realtime_connection(connection)
            except Exception as e:
                logger.debug("Dropping audio frame: connection not ready (%s)", e)

        # Through the built-in voice bridge the bridge already runs speech detection on
        # this audio (and tells us when someone talks): don't run a second detector.
        if self._local_vad is not None and not getattr(self, "_via_bridge", False):
            if self._local_speech_timeout is not None:
                self._local_speech_timeout.cancel()
                self._local_speech_timeout = None
            received_at = time.monotonic()
            if self._local_audio_at is not None and received_at - self._local_audio_at > 0.5:
                self._local_vad.reset()
            self._local_audio_at = received_at
            detect_barge_in = (
                self.paced_playback
                and not self._playback_interrupted
                and self._audio_response_id is not None
                and (self.playback_until > received_at or self.playback_pending_frames > 0)
                and self._name_gate.may_interrupt()
            )
            try:
                # Inline: ~2 ms per 32 ms chunk, cheaper than a thread hop on every frame.
                local_speech = self._local_vad.process(audio_frame, sample_rate, detect_barge_in=detect_barge_in)
            except Exception as exc:
                logger.warning("Local VAD failed; using server VAD for movement: %s", exc)
                self._local_vad = None
                self.paced_playback = False
                local_speech = False
            self._set_listening(local=local_speech and (not self._name_gate.enabled or self._name_gate.engaged()))
            if self.paced_playback and self._local_vad is not None and not self._playback_interrupted:
                # Only duck: stopping waits for server VAD, so loud background speech cannot drop the turn.
                self.playback_gain = 0.25 if detect_barge_in and self._local_vad.barge_in_candidate else 1.0
            self._report_vad()
            if local_speech:
                # Muting or losing the microphone must not leave a stale local vote.
                self._local_speech_timeout = asyncio.get_running_loop().call_later(
                    0.5, lambda: self._set_listening(local=False)
                )

    async def shutdown(self) -> None:
        """Shutdown the handler."""
        self._session_restart_requested = False
        self._reset_listening()
        self._forget_name_heard()
        listener, self._name_listener = self._name_listener, None
        if listener is not None:
            await asyncio.to_thread(listener.stop)
        self._local_vad = None
        # Unblock the response sender worker so it can exit
        self._response_done_event.set()

        # Stop background tool manager tasks (listener + cleanup)
        await self.tool_manager.shutdown()

        await self._cancel_partial_transcript_task()

        if self.connection:
            try:
                await self.connection.close()
            except ConnectionClosedError as e:
                logger.debug(f"Connection already closed during shutdown: {e}")
            except Exception as e:
                logger.debug(f"connection.close() ignored: {e}")
            finally:
                self.connection = None

        # Clear any remaining items in the output queue
        while not self.output_queue.empty():
            try:
                self.output_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    async def get_available_voices(self) -> list[str]:
        """Return the available Hugging Face voices."""
        return get_available_voices()

    async def _build_realtime_client(self) -> AsyncOpenAI:
        """Build the Hugging Face OpenAI-compatible realtime client."""
        configured_bearer_token = (config.HF_TOKEN or "").strip()
        connection_selection = get_hf_connection_selection()
        direct_realtime_url = get_hf_direct_ws_url()
        if connection_selection.mode == HF_LOCAL_CONNECTION_MODE:
            if not direct_realtime_url:
                raise RuntimeError("HF_REALTIME_WS_URL must be set when HF_REALTIME_CONNECTION_MODE=local")
            client, connect_query = _build_openai_compatible_client_from_realtime_url(
                direct_realtime_url,
                configured_bearer_token,
            )
            self._realtime_connect_query = connect_query
            logger.info("Using direct Hugging Face realtime endpoint %s", direct_realtime_url)
            from reachy_mini_conversation_app.voice_bridge import bridge_status

            self._via_bridge = bool(bridge_status()["running"]) and "127.0.0.1" in direct_realtime_url
            return client

        session_url = connection_selection.session_url
        if not session_url:
            raise RuntimeError("Built-in Hugging Face session proxy URL is unavailable")
        if direct_realtime_url:
            logger.info("HF_REALTIME_CONNECTION_MODE=deployed; ignoring HF_REALTIME_WS_URL.")

        bearer_token = configured_bearer_token or (get_token() or "").strip()
        allocator_headers = {"User-Agent": "reachy-mini-conversation-app"}
        if bearer_token:
            allocator_headers["X-Reachy-Mini-Authorization"] = f"Bearer {bearer_token}"
        allocator_payload: dict[str, str] = {}
        try:
            hardware_id = self.deps.reachy_mini.client.get_status(wait=False).hardware_id
        except (AssertionError, ConnectionError, TimeoutError) as e:
            logger.warning("Daemon status unavailable for realtime session allocation: %s", e)
        else:
            if hardware_id:
                allocator_payload["hardware_id"] = hardware_id

        async with httpx.AsyncClient(timeout=10.0) as http_client:
            response = await http_client.post(session_url, headers=allocator_headers, json=allocator_payload)
            response.raise_for_status()
            payload = response.json()

        connect_url = payload.get("connect_url")
        if not isinstance(connect_url, str) or not connect_url:
            raise RuntimeError(f"Session allocator response did not contain a valid connect_url: {payload!r}")

        parsed_connect_url = parse_hf_realtime_url(connect_url)
        if not parsed_connect_url.has_realtime_path:
            raise ValueError(f"Expected realtime connect URL ending with /realtime, got: {connect_url}")

        logger.info("Allocated realtime session %s", payload.get("session_id") or "<unknown>")
        client, connect_query = _build_openai_compatible_client_from_realtime_url(
            connect_url,
            bearer_token,
        )
        self._realtime_connect_query = connect_query
        return client
