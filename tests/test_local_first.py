"""Tests for the fork's local-first defaults and the settings-page access token."""

import os
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from reachy_mini_conversation_app import local_first
from reachy_mini_conversation_app.audio import local_vad


TOKEN = "s3cret-token"
LAN = ("192.168.1.40", 51000)
ROBOT = ("127.0.0.1", 51000)
DEFAULTED = (
    "HF_REALTIME_CONNECTION_MODE",
    "HF_REALTIME_WS_URL",
    "HF_HUB_OFFLINE",
    "HF_HUB_DISABLE_TELEMETRY",
    "DO_NOT_TRACK",
    "MEMORY_DREAMER_HF_MODEL",
    "TZ",
)


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """Remove every variable the local-first defaults touch."""
    for name in (*DEFAULTED, local_first.OFFLINE_ENV, local_first.POLLEN_CLOUD_TOOLS_ENV):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_offline_defaults_point_at_a_local_voice_server(clean_env: pytest.MonkeyPatch) -> None:
    """Offline mode points the backend at a local voice server and fixes the timezone."""
    local_first.apply_offline_defaults()

    assert os.environ["HF_REALTIME_CONNECTION_MODE"] == "local"
    assert os.environ["HF_REALTIME_WS_URL"] == local_first.DEFAULT_LOCAL_REALTIME_URL
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TZ"]  # never empty, so get_time skips the public-IP lookup


def test_offline_defaults_never_override_the_user(clean_env: pytest.MonkeyPatch) -> None:
    """Values the user set stay as they are."""
    clean_env.setenv("HF_REALTIME_CONNECTION_MODE", "deployed")
    clean_env.setenv("TZ", "Europe/Paris")

    local_first.apply_offline_defaults()

    assert os.environ["HF_REALTIME_CONNECTION_MODE"] == "deployed"
    assert os.environ["TZ"] == "Europe/Paris"


def test_online_mode_sets_nothing(clean_env: pytest.MonkeyPatch) -> None:
    """With offline mode off, no default is set."""
    clean_env.setenv(local_first.OFFLINE_ENV, "0")

    local_first.apply_offline_defaults()

    assert not any(name in os.environ for name in DEFAULTED)


def test_conversation_memory_is_off(clean_env: pytest.MonkeyPatch) -> None:
    """Pollen's coming memory of conversations is never offered, and has no AI service to send them to."""
    local_first.apply_offline_defaults()
    assert os.environ["MEMORY_DREAMER_HF_MODEL"] == "off"
    for tool in ("recall_memory", "recall_memories", "note_topic", "save_topics", "save_scene"):
        assert not local_first.tool_allowed(tool)
    assert local_first.tool_allowed("remember")  # kept with the person it is about
    clean_env.setenv("REACHY_MINI_OFFLINE", "0")
    assert local_first.tool_allowed("save_topics")


def test_pollen_space_tools_wait_for_the_switch(clean_env: pytest.MonkeyPatch) -> None:
    """Pollen's Space tools are skipped until the user switches them on."""
    pollen_tool = "pollen_robotics_reachy_mini_search_tool__search_web"

    assert not local_first.tool_allowed(pollen_tool)
    assert local_first.tool_allowed("dance")
    assert local_first.tool_allowed("someone_else_weather__get_weather")

    clean_env.setenv(local_first.POLLEN_CLOUD_TOOLS_ENV, "1")
    assert local_first.tool_allowed(pollen_tool)


def test_vad_model_comes_from_the_package(tmp_path: Path) -> None:
    """The Silero VAD files are copied from the package into the cache."""
    local_first.seed_bundled_vad_model(
        tmp_path, {name: checksum for name, (_, checksum) in local_vad._MODEL_FILES.items()}
    )

    assert (tmp_path / local_vad._MODEL_FILENAME).stat().st_size > 1_000_000
    assert (tmp_path / "LICENSE").is_file()


def test_vad_files_with_another_checksum_are_not_copied(tmp_path: Path) -> None:
    """A bundled file that isn't the pinned version is left for the normal download."""
    local_first.seed_bundled_vad_model(tmp_path, {local_vad._MODEL_FILENAME: "0" * 64})

    assert not (tmp_path / local_vad._MODEL_FILENAME).exists()


def _protected_app(token: str | None) -> FastAPI:
    """Build an app with one route behind the token guard."""
    app = FastAPI()

    @app.get("/status")
    def status() -> dict[str, bool]:
        return {"ok": True}

    app.router.middleware_stack = local_first.TokenGuard(app.router.middleware_stack, lambda: token)
    return app


def test_other_devices_need_the_token() -> None:
    """Another device is refused without the right token, let in with it."""
    client = TestClient(_protected_app(TOKEN), client=LAN)

    assert client.get("/status").status_code == 401
    assert client.get("/status", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/status", headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 200
    assert client.get("/status", headers={"X-Reachy-Token": TOKEN}).status_code == 200


def test_the_robot_itself_needs_no_token() -> None:
    """A client on the robot itself needs no token."""
    assert TestClient(_protected_app(TOKEN), client=ROBOT).get("/status").status_code == 200


def test_robot_without_a_token_stays_open() -> None:
    """A robot with no token configured (Pollen's daemon) stays open."""
    assert TestClient(_protected_app(None), client=LAN).get("/status").status_code == 200


def test_token_link_becomes_a_cookie() -> None:
    """Opening a ?token= link stores the token in a cookie and drops it from the address."""
    client = TestClient(_protected_app(TOKEN), client=LAN)

    first = client.get(f"/status?token={TOKEN}", follow_redirects=False)
    assert first.status_code == 303
    assert first.headers["location"] == "/status"
    assert "HttpOnly" in first.headers["set-cookie"]

    assert client.get("/status").status_code == 200


def test_protection_applies_to_an_app_already_serving() -> None:
    """The guard applies to an app that is already serving, and only once."""
    app = FastAPI()
    client = TestClient(app, client=LAN)
    client.get("/")  # the framework starts serving before the routes exist

    @app.get("/late")
    def late() -> dict[str, bool]:
        return {"ok": True}

    local_first.protect_settings_app(app)
    local_first.protect_settings_app(app)  # idempotent

    assert isinstance(app.router.middleware_stack, local_first.TokenGuard)
    app.router.middleware_stack.token_source = lambda: TOKEN
    assert client.get("/late").status_code == 401
    assert client.get("/late", headers={"X-Reachy-Token": TOKEN}).status_code == 200


def test_numpy_keeps_to_one_thread() -> None:
    """Its helper threads wait by spinning, which kept all four processors of the robot busy."""
    import sys
    import subprocess

    code = (
        "import reachy_mini_conversation_app, os, sys\n"
        "assert 'numpy' not in sys.modules\n"
        "print(os.environ['OPENBLAS_NUM_THREADS'], os.environ['OMP_NUM_THREADS'])"
    )
    env = {k: v for k, v in os.environ.items() if not k.endswith("_NUM_THREADS")}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True).stdout
    assert out.split() == ["1", "1"]
