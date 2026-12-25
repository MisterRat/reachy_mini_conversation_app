"""Local-first defaults of this fork: nothing reaches the internet unless the user turns it on.

Offline mode is on unless ``REACHY_MINI_OFFLINE`` is set to a falsy value (the
same switch as the local-first daemon). While it is on:

* the voice backend defaults to a local speech-to-speech server instead of
  Pollen's session allocator on Hugging Face,
* Hugging Face downloads come from the local cache only, without telemetry,
* ``get_time`` uses the robot's own timezone instead of a public-IP lookup,
* the Silero VAD model is copied from the package instead of downloaded,
* Pollen's coming conversation memory (transcripts and notes kept outside People
  Reachy knows, summarised by another AI service) is off: its tools are never
  offered and it has no service to send anything to,
* Pollen's tool Spaces (web search, weather, Pollen docs on Hugging Face) are
  skipped unless ``REACHY_MINI_POLLEN_CLOUD_TOOLS`` is truthy.

Explicit environment variables, the instance ``.env`` and saved settings still
win: these are defaults, not locks.

The settings page also requires the robot's access token from other devices,
whatever the offline mode (see :func:`protect_settings_app`).
"""

# No huggingface_hub import here: it reads HF_HUB_OFFLINE once, on first import, so it must come after the defaults.
import os
import hmac
import hashlib
import logging
from http import cookies
from typing import Any
from pathlib import Path
from urllib.parse import parse_qs, urlencode
from collections.abc import Callable, Awaitable, MutableMapping


logger = logging.getLogger(__name__)

OFFLINE_ENV = "REACHY_MINI_OFFLINE"
POLLEN_CLOUD_TOOLS_ENV = "REACHY_MINI_POLLEN_CLOUD_TOOLS"
TOKEN_ENV = "REACHY_MINI_ACCESS_TOKEN"
TOKEN_FILE_ENV = "REACHY_MINI_ACCESS_TOKEN_FILE"
DEFAULT_TOKEN_FILE = Path("~/.config/reachy_mini/access_token")
DEFAULT_LOCAL_REALTIME_URL = "ws://127.0.0.1:8765/v1/realtime"
SEARCH_URL_ENV = "REACHY_MINI_SEARCH_URL"
WEATHER_URL_ENV = "REACHY_MINI_WEATHER_URL"
WEATHER_LOCATION_ENV = "REACHY_MINI_WEATHER_LOCATION"
LOCAL_SEARCH_TOOL = "local_web_search"
LOCAL_WEATHER_TOOL = "local_weather"
FACE_TOOLS = ("remember_person", "update_person", "forget_person")
# Pollen's unreleased memory (branches of Dec 2026): these write or read notes about conversations.
CONVERSATION_MEMORY_TOOLS = frozenset({"recall_memory", "recall_memories", "note_topic", "save_topics", "save_scene"})
TOKEN_COOKIE = "reachy_token"
TOKEN_QUERY = "token"
POLLEN_SPACE_ALIAS_PREFIX = "pollen_robotics_"

_FALSY = {"0", "false", "no", "off"}
_TRUTHY = {"1", "true", "yes", "on"}
_BUNDLED_VAD_DIR = Path(__file__).parent / "bundled" / "vad"

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


def keep_numpy_to_one_thread() -> None:
    """Stop numpy from sharing its sums among all processors.

    Its helper threads wait for work by spinning, not sleeping: for the small sums done here
    all the time (hearing the name, gestures, faces) they kept the robot's four processors
    fully busy and made the work itself slower. Must run before numpy is first imported.
    """
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(name, "1")


def offline_mode() -> bool:
    """Return True unless ``REACHY_MINI_OFFLINE`` is set to a falsy value."""
    return os.environ.get(OFFLINE_ENV, "").strip().lower() not in _FALSY


def pollen_cloud_tools_enabled() -> bool:
    """Return True when Pollen's tool Spaces may be used."""
    if not offline_mode():
        return True
    return os.environ.get(POLLEN_CLOUD_TOOLS_ENV, "").strip().lower() in _TRUTHY


def tool_allowed(tool_name: str) -> bool:
    """Return False for a tool that is switched off here: Pollen's Spaces, Pollen's conversation memory."""
    if tool_name in CONVERSATION_MEMORY_TOOLS and offline_mode():
        return False
    # Space tools are named <space alias>__<tool>, and Pollen's aliases start with its owner name.
    return not tool_name.startswith(POLLEN_SPACE_ALIAS_PREFIX) or "__" not in tool_name or pollen_cloud_tools_enabled()


def offered_local_tools(listed: list[str], explicit_toolset: bool) -> list[str]:
    """Return the fork's search and weather tools to add: set up, not listed yet, and no hand-picked toolset."""
    if explicit_toolset:
        return []
    wanted = []
    if os.environ.get(SEARCH_URL_ENV, "").strip():
        wanted.append(LOCAL_SEARCH_TOOL)
    if os.environ.get(WEATHER_URL_ENV, "").strip() and os.environ.get(WEATHER_LOCATION_ENV, "").strip():
        wanted.append(LOCAL_WEATHER_TOOL)
    from reachy_mini_conversation_app.config import config

    if getattr(config, "FACES_ENABLED", False):
        wanted.extend(FACE_TOOLS)
    from reachy_mini_conversation_app.assistant import AGENDA_TOOLS, agenda_supported

    if agenda_supported():
        wanted.extend(AGENDA_TOOLS)
    from reachy_mini_conversation_app.household import offered_tools

    wanted.extend(offered_tools())
    from reachy_mini_conversation_app.books import BOOK_TOOL, books_ready

    if books_ready(config.INSTANCE_PATH):
        wanted.append(BOOK_TOOL)
    from reachy_mini_conversation_app.activities import ACTIVITY_TOOL, activities_on

    if activities_on():
        wanted.append(ACTIVITY_TOOL)
    return [name for name in wanted if name not in listed]


def system_timezone() -> str | None:
    """Return the robot's configured IANA timezone, if the system names one."""
    timezone_file = Path("/etc/timezone")
    try:
        name = timezone_file.read_text(encoding="utf-8").strip()
    except OSError:
        name = ""
    if name:
        return name
    try:
        target = os.readlink("/etc/localtime")
    except OSError:
        return None
    marker = "zoneinfo/"
    return target.split(marker, 1)[1] if marker in target else None


def seed_bundled_vad_model(target: Path, checksums: dict[str, str]) -> None:
    """Copy each packaged Silero VAD file matching its pinned SHA-256 into ``target``, so the VAD needn't download it."""
    for filename, checksum in checksums.items():
        source = _BUNDLED_VAD_DIR / filename
        destination = target / filename
        if destination.is_file() or not source.is_file():
            continue
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != checksum:
            logger.warning(
                "Bundled Silero VAD file %s doesn't match the pinned version; it will be downloaded", filename
            )
            continue
        try:
            destination.write_bytes(data)
        except OSError as exc:
            logger.warning("Could not copy the bundled Silero VAD file %s: %s", filename, exc)


def apply_offline_defaults() -> None:
    """Set the local-first environment defaults; a value already set always wins."""
    if not offline_mode():
        return
    os.environ.setdefault("HF_REALTIME_CONNECTION_MODE", "local")
    os.environ.setdefault("HF_REALTIME_WS_URL", DEFAULT_LOCAL_REALTIME_URL)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("DO_NOT_TRACK", "1")
    os.environ.setdefault("MEMORY_DREAMER_HF_MODEL", "off")
    os.environ.setdefault("TZ", system_timezone() or "UTC")


# --------------------------------------------------------------------------- access token


def access_token() -> str | None:
    """Return the robot's access token, or None when the robot has none (Pollen's daemon)."""
    token = os.environ.get(TOKEN_ENV, "").strip()
    if token:
        return token
    path = Path(os.environ.get(TOKEN_FILE_ENV) or DEFAULT_TOKEN_FILE).expanduser()
    try:
        return path.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def is_loopback(host: str | None) -> bool:
    """Return True for a client on the robot itself."""
    if not host:
        return False
    return host in {"localhost", "::1"} or host.startswith("127.")


def _presented_token(scope: Scope) -> tuple[str | None, bool]:
    """Return (token presented by the request, whether it came from the query string)."""
    headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
    authorization = headers.get("authorization", "")
    if authorization.lower().startswith("bearer "):
        return authorization[7:].strip(), False
    if headers.get("x-reachy-token"):
        return headers["x-reachy-token"].strip(), False
    query = parse_qs(scope.get("query_string", b"").decode("latin-1"))
    if query.get(TOKEN_QUERY):
        return query[TOKEN_QUERY][0].strip(), True
    jar = cookies.SimpleCookie()
    try:
        jar.load(headers.get("cookie", ""))
    except cookies.CookieError:
        return None, False
    morsel = jar.get(TOKEN_COOKIE)
    return (morsel.value if morsel else None), False


class TokenGuard:
    """ASGI wrapper: requests from other devices need the robot's access token."""

    def __init__(self, app: ASGIApp, token_source: Callable[[], str | None] = access_token) -> None:
        """Wrap ``app``; ``token_source`` is read on every request so a new token applies at once."""
        self.app = app
        self.token_source = token_source

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Pass the request on, refuse it, or turn a ``?token=`` visit into a cookie."""
        if scope.get("type") not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return
        expected = self.token_source()
        client = scope.get("client")
        if expected is None or is_loopback(client[0] if client else None):
            await self.app(scope, receive, send)
            return
        presented, from_query = _presented_token(scope)
        if presented is None or not hmac.compare_digest(presented.encode(), expected.encode()):
            await _refuse(scope, receive, send)
            return
        if from_query and scope["type"] == "http" and scope.get("method") == "GET":
            await _store_cookie_and_redirect(scope, send, presented)
            return
        await self.app(scope, receive, send)


async def _refuse(scope: Scope, receive: Receive, send: Send) -> None:
    if scope["type"] == "websocket":
        await receive()
        await send({"type": "websocket.close", "code": 4401})
        return
    body = b"This robot needs its access token. Open this page from Studio, or add ?token=<access token>."
    await send(
        {
            "type": "http.response.start",
            "status": 401,
            "headers": [(b"content-type", b"text/plain; charset=utf-8"), (b"www-authenticate", b"Bearer")],
        }
    )
    await send({"type": "http.response.body", "body": body})


async def _store_cookie_and_redirect(scope: Scope, send: Send, token: str) -> None:
    """Keep the token in a cookie and drop it from the address bar."""
    query = {k: v for k, v in parse_qs(scope.get("query_string", b"").decode("latin-1")).items() if k != TOKEN_QUERY}
    location = scope.get("root_path", "") + scope.get("path", "/")
    if query:
        location += "?" + urlencode(query, doseq=True)
    cookie = f"{TOKEN_COOKIE}={token}; Path=/; HttpOnly; SameSite=Strict"
    await send(
        {
            "type": "http.response.start",
            "status": 303,
            "headers": [(b"location", location.encode("latin-1")), (b"set-cookie", cookie.encode("latin-1"))],
        }
    )
    await send({"type": "http.response.body", "body": b""})


def protect_settings_app(app: Any) -> None:
    """Require the access token for other devices on every route of ``app``, even once it is serving."""
    # The router, not middleware: the framework starts the settings server before the app adds its routes.
    router = getattr(app, "router", None)
    if router is None or isinstance(getattr(router, "middleware_stack", None), TokenGuard):
        return
    router.middleware_stack = TokenGuard(router.middleware_stack)
