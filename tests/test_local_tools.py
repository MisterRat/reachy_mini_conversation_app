"""Tests for the fork's own web search and weather tools."""

import asyncio
from typing import Any
from pathlib import Path
from unittest.mock import MagicMock
from collections.abc import Callable

import httpx
import pytest

import reachy_mini_conversation_app.config as config_mod
from reachy_mini_conversation_app import local_first
from reachy_mini_conversation_app.tools import local_weather, local_web_search
from reachy_mini_conversation_app.profile_store import write_profile
from reachy_mini_conversation_app.profile_toolsets import write_profile_tool_override
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies, _read_profile_tool_names


SETTINGS = (
    local_first.SEARCH_URL_ENV,
    local_first.WEATHER_URL_ENV,
    local_first.WEATHER_LOCATION_ENV,
    local_weather.PLACE_ENV,
    local_weather.UNITS_ENV,
    local_weather.GEOCODING_URL_ENV,
)

FORECAST = {
    "current": {
        "temperature_2m": 28.4,
        "apparent_temperature": 21.0,
        "relative_humidity_2m": 71,
        "precipitation": 0.0,
        "weather_code": 3,
        "wind_speed_10m": 12.5,
    },
    "daily": {
        "time": ["2026-12-13", "2026-12-14", "2026-12-15"],
        "weather_code": [3, 71, 0],
        "temperature_2m_max": [31.0, 27.5, 24.1],
        "temperature_2m_min": [22.3, 18.0, 12.9],
        "precipitation_probability_max": [10, 80, 0],
    },
}


@pytest.fixture(autouse=True)
def _no_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test with nothing set up."""
    for name in SETTINGS:
        monkeypatch.delenv(name, raising=False)


def _deps() -> ToolDependencies:
    return ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())


def _serve(
    monkeypatch: pytest.MonkeyPatch, module: Any, handler: Callable[[httpx.Request], httpx.Response]
) -> list[httpx.Request]:
    """Route the tool's HTTP calls to ``handler`` and return the list of requests it saw."""
    seen: list[httpx.Request] = []
    real_client = httpx.AsyncClient

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    monkeypatch.setattr(
        module.httpx, "AsyncClient", lambda **kwargs: real_client(transport=httpx.MockTransport(record), **kwargs)
    )
    return seen


@pytest.fixture
def profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Build a profile that lists neither tool."""
    name = "local_tools_probe"
    write_profile(name, tmp_path / name, "hello", ["dance"])
    monkeypatch.setattr(config_mod.config, "REACHY_MINI_CUSTOM_PROFILE", name)
    monkeypatch.setattr(config_mod.config, "PROFILES_DIRECTORY", tmp_path)
    monkeypatch.setattr(config_mod.config, "INSTANCE_PATH", tmp_path)
    monkeypatch.setattr(config_mod.config, "TOOLS_DIRECTORY", None)
    monkeypatch.setattr(config_mod.config, "AUTOLOAD_EXTERNAL_TOOLS", False)
    return name


def test_nothing_set_up_offers_nothing(profile: str, tmp_path: Path) -> None:
    """Off by default: no address, no tool."""
    names = _read_profile_tool_names(tmp_path)

    assert local_first.LOCAL_SEARCH_TOOL not in names
    assert local_first.LOCAL_WEATHER_TOOL not in names


def test_setting_an_address_offers_the_tool(profile: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Search needs its server; weather needs its server and home."""
    monkeypatch.setenv(local_first.SEARCH_URL_ENV, "http://search-server.local:8888")
    monkeypatch.setenv(local_first.WEATHER_URL_ENV, "https://weather.example")
    assert local_first.LOCAL_SEARCH_TOOL in _read_profile_tool_names(tmp_path)
    assert local_first.LOCAL_WEATHER_TOOL not in _read_profile_tool_names(tmp_path)

    monkeypatch.setenv(local_first.WEATHER_LOCATION_ENV, "48.85,2.35")
    assert local_first.LOCAL_WEATHER_TOOL in _read_profile_tool_names(tmp_path)


def test_search_is_offered_once_set_up_whatever_the_personality(
    profile: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Personalities don't limit tools: an old hand-picked list neither hides nor doubles it."""
    monkeypatch.setenv(local_first.SEARCH_URL_ENV, "http://search-server.local:8888")

    write_profile_tool_override(profile, ["dance"], tmp_path)
    assert local_first.LOCAL_SEARCH_TOOL in _read_profile_tool_names(tmp_path)

    write_profile_tool_override(profile, ["dance", local_first.LOCAL_SEARCH_TOOL], tmp_path)
    assert _read_profile_tool_names(tmp_path).count(local_first.LOCAL_SEARCH_TOOL) == 1


def test_search_returns_the_top_results(monkeypatch: pytest.MonkeyPatch) -> None:
    """The query goes to the configured server only, and the results come back trimmed."""
    monkeypatch.setenv(local_first.SEARCH_URL_ENV, "http://search-server.local:8888/")
    payload = {
        "answers": ["42"],
        "results": [{"title": f"t{i}", "content": "x" * 500, "url": f"https://r{i}"} for i in range(8)],
    }
    seen = _serve(monkeypatch, local_web_search, lambda request: httpx.Response(200, json=payload))

    result = asyncio.run(local_web_search.LocalWebSearch()(_deps(), query="reachy mini battery"))

    assert [str(r.url) for r in seen] == ["http://search-server.local:8888/search?q=reachy+mini+battery&format=json"]
    assert len(result["results"]) == 5
    assert len(result["results"][0]["snippet"]) == 300
    assert result["answers"] == ["42"]


def test_search_explains_a_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    """SearXNG refuses JSON unless allowed; the model hears why."""
    monkeypatch.setenv(local_first.SEARCH_URL_ENV, "http://search-server.local:8888")
    _serve(monkeypatch, local_web_search, lambda request: httpx.Response(403))

    result = asyncio.run(local_web_search.LocalWebSearch()(_deps(), query="news"))

    assert "JSON format" in result["error"]


def test_search_without_a_server_reaches_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Called without an address (a hand-picked toolset), it says so instead of calling anyone."""
    seen = _serve(monkeypatch, local_web_search, lambda request: httpx.Response(200, json={}))

    result = asyncio.run(local_web_search.LocalWebSearch()(_deps(), query="news"))

    assert "isn't set up" in result["error"]
    assert not seen


def test_weather_for_home(monkeypatch: pytest.MonkeyPatch) -> None:
    """Home's coordinates and the chosen units go to the server; conditions come back in words."""
    monkeypatch.setenv(local_first.WEATHER_URL_ENV, "https://weather.example")
    monkeypatch.setenv(local_first.WEATHER_LOCATION_ENV, "48.85,2.35")
    monkeypatch.setenv(local_weather.PLACE_ENV, "Paris")
    monkeypatch.setenv(local_weather.UNITS_ENV, "fahrenheit")
    seen = _serve(monkeypatch, local_weather, lambda request: httpx.Response(200, json=FORECAST))

    result = asyncio.run(local_weather.LocalWeather()(_deps()))

    params = seen[0].url.params
    assert seen[0].url.host == "weather.example"
    assert (params["latitude"], params["longitude"], params["temperature_unit"]) == ("48.85", "2.35", "fahrenheit")
    assert result["place"] == "Paris"
    assert result["now"]["conditions"] == "overcast"
    assert [day["conditions"] for day in result["forecast"]] == ["overcast", "light snow", "clear sky"]
    assert result["units"]["temperature"] == "°F"


def test_other_places_need_the_geocoding_address(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a place-name lookup, a place name never leaves the robot."""
    monkeypatch.setenv(local_first.WEATHER_URL_ENV, "https://weather.example")
    monkeypatch.setenv(local_first.WEATHER_LOCATION_ENV, "48.85,2.35")
    seen = _serve(monkeypatch, local_weather, lambda request: httpx.Response(200, json=FORECAST))

    result = asyncio.run(local_weather.LocalWeather()(_deps(), place="Paris"))

    assert "Only home" in result["error"]
    assert not seen


def test_other_places_through_the_geocoding_address(monkeypatch: pytest.MonkeyPatch) -> None:
    """With a geocoding server, the place is looked up there, then its weather fetched."""
    monkeypatch.setenv(local_first.WEATHER_URL_ENV, "https://weather.example")
    monkeypatch.setenv(local_first.WEATHER_LOCATION_ENV, "48.85,2.35")
    monkeypatch.setenv(local_weather.GEOCODING_URL_ENV, "https://geo.example")

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.host == "geo.example":
            return httpx.Response(
                200, json={"results": [{"name": "Paris", "country": "France", "latitude": 48.85, "longitude": 2.35}]}
            )
        return httpx.Response(200, json=FORECAST)

    seen = _serve(monkeypatch, local_weather, answer)

    result = asyncio.run(local_weather.LocalWeather()(_deps(), place="Paris"))

    assert [r.url.host for r in seen] == ["geo.example", "weather.example"]
    assert seen[1].url.params["latitude"] == "48.85"
    assert result["place"] == "Paris, France"


@pytest.mark.parametrize("location", ["", "paris", "48.85", "91,0", "1,2,3"])
def test_a_bad_home_location_means_no_weather(location: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Home must be latitude,longitude in range."""
    monkeypatch.setenv(local_first.WEATHER_LOCATION_ENV, location)

    assert local_weather.home_location() is None
